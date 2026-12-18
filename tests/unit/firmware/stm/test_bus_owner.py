"""The bus owner (``firmware.stm.bus_owner``) on a fake clock, with scripted boards.

The SDK is the real ``KrabbyMCUCANSDK`` with recording buses in place of CAN: board frames are
codec-encoded and fed to its receive callback, so ``robot_state`` reads them as it does on the
robot. Each scripted board acts on the SET_DUTY frames the owner sends as the firmware does
(``firmware/stm/core/safety.c``): the newest grid row is applied, CMD_TIMEOUT sets 250 ms after
the last SET_DUTY and the duty drops to zero, and a board fresh from boot never shows
CMD_TIMEOUT. Boards send TELEMETRY and STATUS every 50 ms; the owner ticks every 20 ms.

Each board also answers CONFIG_REQUEST at once, as ``firmware/stm/core/config.c`` does in the
parts the owner relies on: SET of a joint's VREF (1..3000 mV) changes its STATUS DAC code and
echoes the value; a SET clears the latches; SAVE, LOAD and DEFAULTS answer BUSY unless every
applied duty is 0; LOAD without a saved image answers NO_SAVED_CONFIG; SAVE clears NO_CONFIG.
The boards start configured (NO_CONFIG clear) at the default 100 mV, and the owner's
calibration store (``FixedCal``) lists all 18 joints at 100 mV, so nothing is masked unless a
test says so.
"""

from __future__ import annotations

import copy
import math
import os
import signal
import struct
import time
from types import SimpleNamespace
from typing import Any

import pytest

from firmware.stm import bus_owner as bo
from firmware.stm import calibration_file as calfile
from firmware.stm import codec, ids, mcu_can
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.routines import REGISTRY, ZERO_GRID, Routine, ZeroHold

CAP = 0.3
STEP_MS = 5
VREF = bo.VREF_FIELD
DAC_100 = calfile.vref_dac_code(100)  # 125: the boards' default 100 mV


# --- scripted hardware ----------------------------------------------------------------------


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _msg(frame_id: int, data: bytes) -> SimpleNamespace:
    return SimpleNamespace(arbitration_id=frame_id, data=data, timestamp=1.0e9, is_error_frame=False)


def _encode(name: str, **signals: Any) -> SimpleNamespace:
    message = codec.load_database().get_message_by_name(name)
    values = message.decode(bytes(message.length), decode_choices=False)
    for key, value in signals.items():
        if key.endswith("_POSITION"):
            value = struct.unpack("<Q", struct.pack("<d", value))[0]
        values[key] = value
    return _msg(message.frame_id, message.encode(values))


def grid_of(data: bytes) -> tuple[tuple[float, float, float], ...]:
    name, values = codec.decode_frame(ids.CAN_ID_SET_DUTY, data)
    assert name == "SET_DUTY"
    return tuple(
        tuple(round(float(values[f"L{leg}_J{j}"]), 4) for j in ids.JOINT_IDS) for leg in ids.LEG_IDS
    )


def set_duty_data(grid) -> bytes:
    flat = tuple(float(v) for row in grid for v in row)
    _, data = codec.encode_set_duty(codec.set_duty_values_flat(flat))
    return bytes(data)


class FakeBus:
    """Records each frame the SDK sends on one channel, stamped on the fake clock."""

    def __init__(self, channel: str, clock: Clock) -> None:
        self.channel = channel
        self.clock = clock
        self.frames: list[tuple[float, int, bytes]] = []
        self.fail = False

    def send(self, msg, timeout=None) -> None:
        if self.fail:
            raise OSError(f"{self.channel} is down")
        self.frames.append((self.clock(), int(msg.arbitration_id), bytes(msg.data)))

    @property
    def sent(self) -> list[tuple[float, bytes]]:
        """The SET_DUTY frames."""
        return [(mono, data) for mono, frame_id, data in self.frames if frame_id == ids.CAN_ID_SET_DUTY]

    def config_requests(self) -> list[tuple[float, dict[str, Any]]]:
        out = []
        for mono, frame_id, data in self.frames:
            leg = ids.config_request_leg_id_from_frame(frame_id)
            if leg is not None:
                out.append((mono, {"leg_id": leg, **codec.decode_config_request(leg, data)}))
        return out


class Board:
    """One scripted board on one channel (see the module docstring)."""

    def __init__(self, leg: int, channel: str, boot: float, phase_ms: int) -> None:
        self.leg = leg
        self.channel = channel
        self.boot = boot
        self.phase_ms = phase_ms
        self.frozen = False
        self.silent = True  # sends nothing until the sim starts it
        self.driver_fault = [False, False, False]
        self.sensor_error = False
        self.fault_latched = False
        self.pot_stuck = [False, False, False]
        # Config (config.c): configured at the default 100 mV, a saved image to LOAD.
        self.no_config = False
        self.vref_mv = [100, 100, 100]
        self.saved_vref: list[int] | None = [100, 100, 100]
        self.dac_override: list[int | None] = [None, None, None]  # a DAC code that doesn't follow VREF
        self.mute_config = False  # takes requests, answers nothing
        self.reply_result: int | None = None  # answers every request with this result
        self.config_seen: list[tuple[float, dict[str, Any]]] = []
        self.emits: list[tuple[float, tuple[float, float, float]]] = []  # (when, applied duty) sent
        self.status_lag_ms = 0  # STATUS this long after TELEMETRY (0: together)
        self.status_emits: list[float] = []
        # Broken boards, for confirmed-off's per-board reasons.
        self.stuck_duty: tuple[float, float, float] | None = None  # reports this duty regardless
        self.never_times_out = False  # CMD_TIMEOUT never sets (watchdog off)
        self.always_timed_out = False  # CMD_TIMEOUT never clears (never acknowledges)
        self.last_set_duty: tuple[float, tuple[float, float, float]] | None = None

    def receive(self, mono: float, grid) -> None:
        if not self.frozen:
            self.last_set_duty = (mono, tuple(grid[self.leg - 1]))

    def reboot(self, now: float) -> None:
        self.boot = now
        self.last_set_duty = None

    def applied(self, now: float) -> tuple[tuple[float, float, float], bool]:
        """The applied duty and CMD_TIMEOUT, as the board would report them now."""
        last = self.last_set_duty
        timed_out = last is not None and now - last[0] >= 0.250
        duty = (0.0, 0.0, 0.0) if last is None or timed_out else last[1]
        if self.never_times_out:
            timed_out = False
        if self.always_timed_out:
            timed_out = True
        if self.stuck_duty is not None:
            duty = self.stuck_duty
        return duty, timed_out

    def dac(self, j: int) -> int:
        override = self.dac_override[j - 1]
        return calfile.vref_dac_code(self.vref_mv[j - 1]) if override is None else override

    def emit(self, sdk: KrabbyMCUCANSDK, now: float, *, telemetry: bool = True, status: bool = True) -> None:
        if self.frozen or self.silent:
            return
        duty, timed_out = self.applied(now)
        if telemetry:
            self.emits.append((now, tuple(duty)))
        if status:
            self.status_emits.append(now)
        tel = {}
        status_fields = {
            "uptime_ms": max(1, int((now - self.boot) * 1000)),
            "READY": 1,
            "NO_CONFIG": int(self.no_config),
            "CMD_TIMEOUT": int(timed_out),
            "FAULT_LATCHED": int(self.fault_latched),
            "SENSOR_ERROR": int(self.sensor_error),
        }
        for j in ids.JOINT_IDS:
            tel[f"J{j}_DUTY"] = duty[j - 1]
            tel[f"J{j}_FAULT"] = int(self.driver_fault[j - 1])
            status_fields[f"J{j}_DRIVER_FAULT"] = int(self.driver_fault[j - 1])
            status_fields[f"J{j}_POT_STUCK"] = int(self.pot_stuck[j - 1])
            status_fields[f"J{j}_DAC_CODE"] = self.dac(j)
        if telemetry:
            sdk._on_message(_encode(f"TELEMETRY_{self.leg}", **tel), channel=self.channel)
        if status:
            sdk._on_message(_encode(f"STATUS_{self.leg}", **status_fields), channel=self.channel)

    def config(self, sdk: KrabbyMCUCANSDK, now: float, req: dict[str, Any]) -> None:
        """Answer one CONFIG_REQUEST (see the module docstring)."""
        if self.frozen or self.silent:
            return
        self.config_seen.append((now, dict(req)))
        if self.mute_config:
            return
        op, page, field, value = (int(req[k]) for k in ("op", "page", "field", "value"))
        duty_zero = all(d == 0.0 for d in self.applied(now)[0])
        result, out = ids.CONFIG_RESULT_OK, 0
        if op == ids.CONFIG_OP_GET:
            out = self.vref_mv[page - 1] if page in ids.JOINT_IDS and field == VREF else 0
        elif op == ids.CONFIG_OP_SET:
            if page in ids.JOINT_IDS and field == VREF and not 1 <= value <= 3000:
                result = ids.CONFIG_RESULT_RANGE_MODE
            else:
                if page in ids.JOINT_IDS and field == VREF:
                    self.vref_mv[page - 1] = value
                out = value
                self.fault_latched = self.sensor_error = False
                self.pot_stuck = [False, False, False]
        elif not duty_zero:
            result = ids.CONFIG_RESULT_BUSY_ARMED
        elif op == ids.CONFIG_OP_SAVE:
            self.saved_vref, self.no_config = list(self.vref_mv), False
        elif op == ids.CONFIG_OP_LOAD:
            if self.saved_vref is None:
                result = ids.CONFIG_RESULT_NO_SAVED_CONFIG
            else:
                self.vref_mv = list(self.saved_vref)
        elif op == ids.CONFIG_OP_DEFAULTS:
            self.vref_mv = [100, 100, 100]
        if self.reply_result is not None:
            result = self.reply_result
        frame_id, data = codec.encode_config_reply(self.leg, int(req["seq"]), op, page, field, result, out)
        sdk._on_message(_msg(frame_id, data), channel=self.channel)


class FakeLog:
    def __init__(self, state: str = "up", reason: str | None = None) -> None:
        self.events: list[tuple[str, bool, dict[str, Any]]] = []
        self.state = state
        self.reason = reason
        self.manifest: dict[str, Any] = {}

    def event(self, kind: str, /, *, sync: bool = False, **fields: Any) -> int:
        self.events.append((kind, sync, fields))
        return len(self.events)

    def health(self) -> dict[str, Any]:
        return {"state": self.state, "reason": self.reason}

    def update_manifest(self, **fields: Any) -> None:
        self.manifest.update(fields)

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [fields for k, _sync, fields in self.events if k == kind]

    def synced(self, kind: str) -> list[bool]:
        return [sync for k, sync, _ in self.events if k == kind]


def cal_doc(joints=None, vref_mv: int = 100) -> dict[str, Any]:
    """A calibration document listing *joints* ((leg, joint) pairs; default all 18) at *vref_mv*."""
    keys = [(leg, j) for leg in ids.LEG_IDS for j in ids.JOINT_IDS] if joints is None else joints
    stamp = {"date": "2026-12-17T00:00:00+00:00", "commit": "test", "run_log": None}
    return {
        "schema": calfile.SCHEMA,
        "joints": {calfile.joint_key(leg, j): {**stamp, "saved_vref_mv": vref_mv} for leg, j in keys},
        "types": {},
        "units": {},
    }


class FixedCal:
    """The owner's calibration store, with no file: ``set`` swaps what it holds."""

    def __init__(self, doc: dict[str, Any] | None = None) -> None:
        self.version = 0
        self.closed = False
        self.set(cal_doc() if doc is None else doc)

    def set(self, doc: dict[str, Any] | None) -> None:
        if doc is None:
            self.current = calfile.Loaded("unset", None)
        else:
            self.current = calfile.Loaded("ok", "/test/calibration.json", calfile.check(doc), sha256="0" * 64)
        self.version += 1

    def close(self, timeout_s: float = 5.0) -> None:
        self.closed = True


class Pulse(Routine):
    """A test-only routine: +1.0 on joint 1 and -1.0 on joint 2 of every leg, NaN on cue.

    It first sets VREF (``vref_mv``, default 100) on joints 1 and 2 of each board it drives,
    one request at a time per board, and sends zero until the owner says each is ready; with
    ``vref_mv`` None it drives at once. ``config``: a list of extra (leg, op, page, field,
    value) requests sent first, their replies kept in ``replies``."""

    name = "pulse"
    max_limit_s = 60.0

    def __init__(self, args) -> None:
        super().__init__(args)
        self.hold_s = float(args.get("hold_s", 10.0))
        self.nan_at = args.get("nan_at")
        self.raise_at = args.get("raise_at")
        self.bad_shape_at = args.get("bad_shape_at")
        self.vref_mv = args.get("vref_mv", 100)
        self.extra = list(args.get("config", ()))
        self.handles: list[int] | None = None
        self.replies: dict[int, Any] = {}
        self.ready_at: float | None = None

    def tick(self, now, elapsed, state):
        if self.raise_at is not None and elapsed >= self.raise_at:
            raise RuntimeError("pulse broke")
        if self.nan_at is not None and elapsed >= self.nan_at:
            return [(math.nan, 0.0, 0.0)] * 6
        if self.bad_shape_at is not None and elapsed >= self.bad_shape_at:
            return [(0.0, 0.0)] * 6
        if elapsed >= self.hold_s:
            return None
        if self.handles is None:
            self.handles = [self.ctx.config(*req) for req in self.extra]
            if self.vref_mv is not None:
                for leg in self.ctx.boards:
                    for j in (1, 2):
                        self.handles.append(self.ctx.config(leg, ids.CONFIG_OP_SET, j, VREF, self.vref_mv))
        for handle in self.handles:
            if handle not in self.replies:
                reply = self.ctx.reply(handle)
                if reply is not None:
                    self.replies[handle] = reply
        if len(self.replies) < len(self.handles):
            return ZERO_GRID
        if self.vref_mv is not None and not all(
            self.ctx.vref_ready(leg, j) for leg in self.ctx.boards for j in (1, 2)
        ):
            return ZERO_GRID
        if self.ready_at is None:
            self.ready_at = now
        return [(1.0, -1.0, 0.0)] * 6


DRIVE = ((CAP, -CAP, 0.0),)  # Pulse's row on a driven board, at the cap
# Teleop's NONZERO on the one-board layout: board 1 at the cap, and zero for legs 2..6, which
# have shown no STATUS (so no NO_CONFIG flag to read: masked, A4).
TELEOP_CAP_1 = ((CAP, CAP, CAP),) + ((0.0, 0.0, 0.0),) * 5


class Sim:
    """The owner, the SDK on recording buses, and scripted boards, on one fake clock."""

    def __init__(
        self,
        clock: Clock,
        *,
        layout: dict[str, tuple[int, ...]] | None = None,
        teleop: list | None = None,
        allowed=("zero_hold", "pulse"),
        log: FakeLog | None = None,
        forward_signal_fd: int | None = None,
        calibration: Any = None,
        routine_cap: float | None = None,
        registry: dict | None = None,
    ) -> None:
        layout = layout or {"can0": (1,)}
        self.clock = clock
        self.t0 = clock.t
        self.ms = 0
        self.sdk = KrabbyMCUCANSDK(interfaces=list(layout))
        self.buses: dict[str, FakeBus] = {}
        for channel in layout:
            bus = FakeBus(channel, clock)
            self.sdk._buses.append(bus)
            self.sdk._buses_by_channel[channel] = bus
            self.buses[channel] = bus
        self.boards: dict[int, Board] = {}
        for channel, legs in layout.items():
            for n, leg in enumerate(legs):
                self.boards[leg] = Board(leg, channel, clock.t - 20.0, (10 * leg) % 50)
        self.delivered = {channel: 0 for channel in layout}
        self.teleop_queue: list = list(teleop or [])
        self.teleop_calls = 0
        self.log = log or FakeLog()
        self.fatal: list[BaseException] = []
        self.foreign: dict[str, Any] = {}
        self.cal = FixedCal() if calibration is None else calibration
        self.owner = bo.BusOwner(
            self.sdk,
            cap=CAP,
            routine_cap=routine_cap,
            calibration=self.cal,
            teleop_source=self._teleop,
            run_log=self.log,
            allowed=allowed,
            registry={**REGISTRY, "pulse": Pulse, **(registry or {})},
            on_fatal=self.fatal.append,
            forward_signal_fd=forward_signal_fd,
        )

    # the teleop source: the newest command, as the HAL's PULL socket gives it
    def _teleop(self):
        self.teleop_calls += 1
        if not self.teleop_queue:
            return None
        item = self.teleop_queue[0]
        if isinstance(item, tuple) and item and item[0] == "repeat":
            return item[1]
        return self.teleop_queue.pop(0)

    @property
    def now(self) -> float:
        return self.clock.t

    def start_boards(self, *legs: int) -> None:
        for leg in legs or tuple(self.boards):
            self.boards[leg].silent = False

    def deliver(self) -> None:
        for channel, bus in self.buses.items():
            for mono, frame_id, data in bus.frames[self.delivered[channel] :]:
                if frame_id == ids.CAN_ID_SET_DUTY:
                    grid = grid_of(data)
                    for board in self.boards.values():
                        if board.channel == channel:
                            board.receive(mono, grid)
                    continue
                leg = ids.config_request_leg_id_from_frame(frame_id)
                if leg is not None and leg in self.boards:
                    self.boards[leg].config(self.sdk, mono, codec.decode_config_request(leg, data))
            self.delivered[channel] = len(bus.frames)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * 1000 / STEP_MS))):
            self.ms += STEP_MS
            self.clock.t = self.t0 + self.ms / 1000.0
            for channel, grid in self.foreign.items():
                if self.ms % 20 == 10:
                    self.foreign_frame(channel, grid)
            self._emit()
            if self.ms % 20 == 0:
                self.owner.step(self.now)
                self.deliver()

    def held(self, seconds: float) -> None:
        """The owner's thread held up: the clock runs and the boards send, with no wake."""
        for _ in range(int(round(seconds * 1000 / STEP_MS))):
            self.ms += STEP_MS
            self.clock.t = self.t0 + self.ms / 1000.0
            self._emit()

    def _emit(self) -> None:
        for board in self.boards.values():
            together = board.status_lag_ms == 0
            if self.ms % 50 == board.phase_ms:
                board.emit(self.sdk, self.now, status=together)
            if not together and self.ms % 50 == (board.phase_ms + board.status_lag_ms) % 50:
                board.emit(self.sdk, self.now, telemetry=False)

    def until(self, predicate, limit_s: float = 3.0) -> float:
        start = self.now
        while not predicate():
            assert self.now - start < limit_s, "condition not met in time"
            self.run(STEP_MS / 1000.0)
        return self.now

    def cmd(self, future_fn):
        """Call the API, then let the owner wake on it (as its thread would), and return the Ack."""
        future = future_fn()
        self.owner.step(self.now, tick=False)
        self.deliver()
        if future is None:
            return None
        return future.result(timeout=0)

    def foreign_frame(self, channel: str, grid=ZERO_GRID, can_id: int = ids.CAN_ID_SET_DUTY) -> None:
        data = set_duty_data(grid) if can_id == ids.CAN_ID_SET_DUTY else bytes(8)
        if can_id == ids.CAN_ID_SET_DUTY:
            for board in self.boards.values():
                if board.channel == channel:
                    board.receive(self.now, grid_of(data))
        self.sdk._on_message(_msg(can_id, data), channel=channel)

    # reading what went out
    def sent(self, channel: str = "can0", since: float = -math.inf):
        return [(mono, grid_of(data)) for mono, data in self.buses[channel].sent if mono >= since]

    def config_sent(self, channel: str = "can0", since: float = -math.inf):
        return [(mono, req) for mono, req in self.buses[channel].config_requests() if mono >= since]

    def pulse(self) -> Pulse:
        run = self.owner._routine
        assert run is not None and isinstance(run.routine, Pulse)
        return run.routine

    def start_pulse(self, limit_s: float = 5.0, **args):
        ack = self.cmd(lambda: self.owner.routine_start("pulse", args, limit_s=limit_s, owner="o", source="t"))
        assert ack.ok, ack
        return self.pulse()

    def driving(self) -> bool:
        frames = self.sent()
        return bool(frames) and frames[-1][1] != ZERO_GRID

    def confirmed(self) -> str:
        return self.owner.status()["confirmed_off"]["state"]

    def mode(self) -> str:
        return self.owner.status()["mode"]

    def release_and_override(self) -> None:
        ack = self.cmd(lambda: self.owner.release("test"))
        assert ack.ok, ack
        self.cmd(lambda: self.owner.teleop_override(False))

    def start_zero_hold(self, hold_s: float = 30.0, limit_s: float = 60.0, owner: str = "tool-1"):
        ack = self.cmd(
            lambda: self.owner.routine_start(
                "zero_hold", {"hold_s": hold_s}, limit_s=limit_s, owner=owner, source="test"
            )
        )
        assert ack.ok, ack  # every case that starts one needs it running
        return ack


@pytest.fixture
def clock(monkeypatch) -> Clock:
    fake = Clock(1000.0)
    monkeypatch.setattr(mcu_can, "_monotonic", fake)
    return fake


def ready_sim(clock, **kwargs) -> Sim:
    """Boards up and heard, the owner released, the override seen off: teleop, nothing sent."""
    sim = Sim(clock, **kwargs)
    sim.start_boards()
    sim.run(0.2)
    sim.release_and_override()
    return sim


NONZERO = (0.5,) * 18
ZEROS = (0.0,) * 18


# --- start and the latch --------------------------------------------------------------------


def test_starts_stopped_sends_nothing_and_refuses(clock):
    sim = Sim(clock, teleop=[("repeat", NONZERO)])
    sim.start_boards()
    sim.run(1.0)
    status = sim.owner.status()
    assert status["mode"] == "stopped"
    assert status["latch"]["reason"] == "HAL started"
    assert status["confirmed_off"]["state"] == "nothing_sent"
    assert sim.sent() == []
    assert status["teleop"]["dropped"] >= 40  # drained every tick, dropped while stopped
    ack = sim.cmd(lambda: sim.owner.routine_start("zero_hold", {"hold_s": 5}, limit_s=10, owner="o", source="t"))
    assert not ack.ok and "only in teleop" in ack.reason
    assert sim.sent() == []


def test_release_then_fresh_override_rule(clock):
    sim = Sim(clock)
    sim.start_boards()
    sim.run(0.2)
    assert sim.cmd(lambda: sim.owner.release("page")).ok
    assert sim.mode() == "teleop"
    sim.teleop_queue = [NONZERO] * 5
    sim.run(0.2)
    assert sim.sent() == [], "commands before the override is seen off are dropped"
    assert sim.owner.status()["teleop"]["dropped"] == 5
    sim.cmd(lambda: sim.owner.teleop_override(False))
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    frames = sim.sent()
    assert len(frames) == 1
    assert frames[0][1] == TELEOP_CAP_1, "teleop duty clamped to the cap"


def test_override_off_drains_a_command_pushed_before_it(clock):
    """B4b's page pushes a frame's command, then reports that frame's override (same handler,
    push first). A held stick's command that becomes visible just after a wake's first drain,
    with the override off queued behind it, must not count: the override off drains first."""
    sim = Sim(clock)
    sim.start_boards()
    sim.run(0.2)
    assert sim.cmd(lambda: sim.owner.release("page")).ok
    # The wake's own drain finds nothing; the held command is there for the next read.
    sim.teleop_queue = [None, NONZERO]
    sim.cmd(lambda: sim.owner.teleop_override(False))
    sim.run(0.2)
    assert sim.sent() == [], "the held stick's command counted after the override was seen off"
    assert sim.owner.status()["teleop"]["dropped"] == 1


def test_teleop_idle_zero_and_confirmed(clock):
    sim = ready_sim(clock)
    sim.teleop_queue = [(0.1,) * 18 for _ in range(5)]
    sim.run(0.1)
    last_cmd = sim.now
    sim.run(0.4)
    frames = sim.sent()
    zeros = [f for f in frames if f[1] == ZERO_GRID]
    assert len(zeros) == 1, "exactly one idle zero after 0.2 s of silence"
    assert 0.2 <= zeros[0][0] - (last_cmd - 0.02) <= 0.24
    sim.until(lambda: sim.confirmed() == "confirmed")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_teleop_non_finite_dropped_as_malformed(clock, value):
    sim = ready_sim(clock)
    bad = (0.1,) * 17 + (value,)
    sim.teleop_queue = [bad, (0.1,) * 5, ("x",) * 18, 7]
    sim.run(0.1)
    assert sim.sent() == []
    assert sim.owner.status()["teleop"]["malformed"] == 4


def test_stop_from_teleop_streaming_latches_and_sends_zero_at_once(clock):
    sim = ready_sim(clock, teleop=[("repeat", NONZERO)])
    sim.run(0.3)
    arrival = sim.now
    ack = sim.cmd(lambda: sim.owner.stop("page", arrival=arrival))
    assert ack.ok
    last = sim.sent()[-1]
    assert last[1] == ZERO_GRID and last[0] - arrival <= 0.040
    sim.run(1.0)
    assert sim.sent()[-1][0] == last[0], "nothing after STOP's zero"
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "STOP"
    assert sim.confirmed() == "confirmed"
    stops = sim.log.kinds("stop")
    assert stops[-1]["reason"] == "STOP" and sim.log.synced("stop")[-1] is True


def test_release_refused_until_confirmed(clock):
    sim = ready_sim(clock, teleop=[("repeat", NONZERO)])
    sim.run(0.2)
    sim.cmd(lambda: sim.owner.stop("page"))
    ack = sim.cmd(lambda: sim.owner.release("page"))
    assert not ack.ok and "pending" in ack.reason and "board 1" in ack.reason
    sim.until(lambda: sim.confirmed() == "confirmed", 0.5)
    assert sim.cmd(lambda: sim.owner.release("page")).ok


def test_stop_twice_then_release(clock):
    sim = ready_sim(clock, teleop=[("repeat", NONZERO)])
    sim.run(0.2)
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.until(lambda: sim.confirmed() == "confirmed")
    before = len(sim.sent())
    sim.cmd(lambda: sim.owner.stop("page", reason="again"))
    frames = sim.sent()
    assert len(frames) == before + 1 and frames[-1][1] == ZERO_GRID, "the second STOP's one zero"
    assert sim.confirmed() in ("streaming", "pending")
    sim.run(0.02)
    assert sim.confirmed() == "pending"
    assert not sim.cmd(lambda: sim.owner.release("page")).ok
    sim.until(lambda: sim.confirmed() == "confirmed", 0.5)
    assert sim.owner.status()["latch"]["reason"] == "again"
    assert sim.cmd(lambda: sim.owner.release("page")).ok


def test_release_stop_without_driving_release(clock):
    sim = ready_sim(clock)
    assert sim.sent() == []
    sim.cmd(lambda: sim.owner.stop("page"))
    assert len(sim.sent()) == 1
    sim.run(0.02)
    assert sim.confirmed() == "pending"
    assert not sim.cmd(lambda: sim.owner.release("page")).ok
    sim.until(lambda: sim.confirmed() == "confirmed", 0.5)
    assert sim.cmd(lambda: sim.owner.release("page")).ok


def test_board_frozen_before_stream_is_never_confirmed(clock):
    sim = ready_sim(clock, layout={"can0": (1, 2)})
    sim.boards[2].frozen = True
    sim.run(0.3)
    end_arrival = sim.now
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.until(lambda: sim.confirmed() == "not_confirmed", 0.6)
    assert sim.now - end_arrival >= bo.CONFIRM_WINDOW_S
    status = sim.owner.status()["confirmed_off"]
    assert status["warning"] == bo.NOT_CONFIRMED_WARNING
    by_leg = {b["leg_id"]: b for b in status["boards"]}
    assert by_leg[1]["confirmed"] and not by_leg[2]["confirmed"] and by_leg[2]["reason"] == "silent"
    ack = sim.cmd(lambda: sim.owner.release("page"))
    assert not ack.ok and "board 2 (silent)" in ack.reason
    confirmed = sim.log.kinds("confirmed")
    assert confirmed[-1]["state"] == "not_confirmed" and sim.log.synced("confirmed")[-1] is True


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("stuck_duty", "duty nonzero"),
        ("never_times_out", "CMD_TIMEOUT clear"),
        ("always_timed_out", "never acknowledged the stream"),
    ],
)
def test_per_board_not_confirmed_reasons(clock, fault, reason):
    sim = ready_sim(clock)
    if fault == "stuck_duty":
        sim.boards[1].stuck_duty = (0.1, 0.0, 0.0)
    else:
        setattr(sim.boards[1], fault, True)
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.until(lambda: sim.confirmed() == "not_confirmed", 0.6)
    assert sim.owner.status()["confirmed_off"]["boards"][0]["reason"] == reason


def test_release_only_from_stopped(clock):
    sim = ready_sim(clock)
    ack = sim.cmd(lambda: sim.owner.release("page"))
    assert not ack.ok and "not stopped" in ack.reason


def test_dropped_foreign_frames_latch(clock, monkeypatch):
    sim = ready_sim(clock)
    real = sim.sdk.foreign_frames_since
    monkeypatch.setattr(
        sim.sdk, "foreign_frames_since", lambda seq: mcu_can.ForeignFrames(events=[], dropped=3, last_seq=seq + 3)
    )
    sim.run(0.04)
    monkeypatch.setattr(sim.sdk, "foreign_frames_since", real)
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "second sender: 3 frames (not kept)"


def test_no_boards(clock):
    sim = Sim(clock)
    sim.run(0.2)
    assert sim.cmd(lambda: sim.owner.release("page")).ok  # nothing_sent
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.run(0.1)
    assert sim.confirmed() == "no_boards"
    assert sim.cmd(lambda: sim.owner.release("page")).ok


def test_confirmed_turns_not_confirmed_when_a_board_goes_silent(clock):
    sim = ready_sim(clock)
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.until(lambda: sim.confirmed() == "confirmed")
    sim.boards[1].frozen = True
    sim.until(lambda: sim.confirmed() == "not_confirmed", 0.3)


# --- routines -------------------------------------------------------------------------------


def test_routine_start_refusals(clock):
    sim = ready_sim(clock, allowed=("zero_hold",), layout={"can0": (1, 2)})
    start = sim.owner.routine_start

    def refused(fn, text):
        ack = sim.cmd(fn)
        assert not ack.ok and text in ack.reason, ack

    refused(lambda: start("pulse", {}, limit_s=1, owner="o", source="t"), "not on the allow-list")
    refused(lambda: start("nope", {}, limit_s=1, owner="o", source="t"), "unknown routine")
    refused(lambda: start("zero_hold", {}, limit_s=1, owner="o", source="t"), "missing argument")
    refused(lambda: start("zero_hold", {"hold_s": -1}, limit_s=1, owner="o", source="t"), "above 0")
    refused(lambda: start("zero_hold", {"hold_s": 1, "x": 2}, limit_s=1, owner="o", source="t"), "unknown argument")
    for limit in (0, -1, 901, math.nan, True, "5"):
        refused(lambda: start("zero_hold", {"hold_s": 1}, limit_s=limit, owner="o", source="t"), "limit_s")
    refused(lambda: start("zero_hold", {"hold_s": 1}, limit_s=1, owner="", source="t"), "no owner")
    sim.boards[2].driver_fault[1] = True
    sim.run(0.1)
    refused(lambda: start("zero_hold", {"hold_s": 1}, limit_s=1, owner="o", source="t"), "board 2: J2 fault")
    sim.boards[1].frozen = True
    sim.boards[2].frozen = True
    sim.run(0.3)
    refused(lambda: start("zero_hold", {"hold_s": 1}, limit_s=1, owner="o", source="t"), "no board is present and fresh")
    assert sim.mode() == "teleop" and sim.sent() == []


def test_log_down_start_runs_with_warning(clock):
    sim = ready_sim(clock, log=FakeLog(state="down", reason="disk full"))
    ack = sim.start_zero_hold(hold_s=0.5, limit_s=1.0)
    assert ack.ok and ack.warnings == ("run log down: disk full",)
    assert sim.owner.status()["run_log"] == {"state": "down", "reason": "disk full"}
    sim.run(0.6)
    assert sim.mode() == "teleop", "ran to its planned end"


def test_zero_hold_streams_then_planned_end_rearms_override(clock):
    sim = ready_sim(clock, teleop=[("repeat", NONZERO)])
    sim.run(0.1)
    arrival = sim.now
    ack = sim.start_zero_hold(hold_s=1.0, limit_s=2.0)
    assert ack.ok and sim.mode() == "routine"
    sim.run(1.2)
    during = [f for f in sim.sent(since=arrival + 0.040)]
    assert during and all(grid == ZERO_GRID for _, grid in during), "teleop never interleaved"
    periods = [b[0] - a[0] for a, b in zip(during, during[1:])]
    assert max(periods) <= 0.0201
    assert sim.mode() == "teleop"
    end = sim.log.kinds("routine_end")[-1]
    assert end["reason"] == "planned end" and end["latched"] is False
    count = len(sim.sent())
    sim.run(0.5)
    assert len(sim.sent()) == count, "no teleop duty until the override is seen off again"
    sim.cmd(lambda: sim.owner.teleop_override(False))
    sim.run(0.04)
    assert sim.sent()[-1][1] == TELEOP_CAP_1


def test_time_limit(clock):
    sim = ready_sim(clock)
    arrival = sim.now
    assert sim.start_zero_hold(hold_s=3.0, limit_s=1.01).ok  # between two ticks
    routine, ticked = sim.owner._routine.routine, []

    def tick(now, elapsed, state, _tick=routine.tick):
        ticked.append(now)
        return _tick(now, elapsed, state)

    routine.tick = tick
    sim.run(1.5)
    frames = sim.sent()
    assert frames[-1][1] == ZERO_GRID
    assert arrival + 1.01 <= frames[-1][0] <= arrival + 1.01 + 0.040
    # The limit is checked before the routine runs: the tick that sees it runs no routine and
    # sends no routine row, so the stop's zero is the only SET_DUTY from the limit on. (The rig
    # test can't tell a row sent on that tick from one sent on the tick before it.)
    assert ticked and max(ticked) < arrival + 1.01, "the routine ran on the limit's tick"
    assert [grid for _, grid in sim.sent(since=arrival + 1.01)] == [ZERO_GRID], "the stop's zero, then silence"
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "time limit (1.01 s)"
    assert sim.log.kinds("stop")[-1]["arrival"] == pytest.approx(arrival + 1.01, abs=1e-9), "the limit's moment"
    end = sim.log.kinds("routine_end")[-1]
    assert end["latched"] is True and sim.log.synced("routine_end")[-1] is True


def test_routine_stop_latches(clock):
    sim = ready_sim(clock)
    assert not sim.cmd(lambda: sim.owner.routine_stop("tool-1")).ok
    sim.start_zero_hold(owner="tool-1")
    sim.run(0.2)
    arrival = sim.now
    n = len(sim.sent())
    assert sim.cmd(lambda: sim.owner.routine_stop("tool-1", arrival=arrival)).ok
    assert sim.mode() == "stopped"
    latch = sim.sent()[n:]
    assert len(latch) == 1 and latch[0][1] == ZERO_GRID and arrival <= latch[0][0] <= arrival + 0.040


def test_routine_stop_from_another_owner_is_refused_and_ends_nothing(clock):
    """B5 round 2, item 2: a commander that missed its own routine's end (its downlink stalled)
    must not end the next owner's routine with its routine_stop. STOP still stops any."""
    sim = ready_sim(clock)
    sim.start_zero_hold(owner="tool-2")
    sim.run(0.2)
    ack = sim.cmd(lambda: sim.owner.routine_stop("tool-1"))
    assert not ack.ok and ack.reason == "the routine is tool-2's, not tool-1's", ack
    sim.run(0.2)
    assert sim.mode() == "routine" and not sim.log.kinds("stop")
    assert sim.cmd(lambda: sim.owner.stop("tool-1")).ok
    assert sim.mode() == "stopped"


def nested(depth: int) -> dict:
    """A dict *depth* levels deep (``json.loads`` on the socket's reader thread makes up to about a
    thousand from one line on Python 3.12)."""
    top = inner = {}
    for _ in range(depth - 1):
        inner["a"] = {}
        inner = inner["a"]
    return top


def test_fields_nested_too_deep_are_refused_and_the_owner_stays_up(clock):
    """B4a's crash: routine arguments nested a thousand deep parse on the socket thread, then
    overflowed the stack copying them for the log on the owner's thread, and the owner failed.
    They are refused now, logged without them, and the owner carries on."""
    sim = ready_sim(clock)
    deep_list: list = []
    for _ in range(3000):
        deep_list = [deep_list]
    for x in (nested(15), nested(998), deep_list, (deep_list,)):  # 17 and 1000 levels; lists, tuples
        args = {"hold_s": 5, "x": x}  # the fields are level 1, args level 2
        ack = sim.cmd(lambda: sim.owner.routine_start("zero_hold", args, limit_s=10, owner="o", source="t"))
        assert not ack.ok and ack.reason == "fields nested deeper than 16 levels", ack
        assert sim.mode() == "teleop"
    assert sim.log.kinds("cmd")[-1]["refused"] == "fields nested deeper than 16 levels"
    ok = {"hold_s": 5, "x": nested(14)}  # 16 levels in all: taken (zero_hold refuses the extra key)
    ack = sim.cmd(lambda: sim.owner.routine_start("zero_hold", ok, limit_s=10, owner="o", source="t"))
    assert "nested" not in (ack.reason or ""), ack
    sim.start_zero_hold()
    assert sim.mode() == "routine"


def test_owner_gone(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold(owner="page-7")
    sim.run(0.2)
    ack = sim.cmd(lambda: sim.owner.owner_gone("page-8", "closed"))
    assert ack.ok and ack.warnings and sim.mode() == "routine"
    arrival = sim.now
    n = len(sim.sent())
    assert sim.cmd(lambda: sim.owner.owner_gone("page-7", "channel closed", arrival=arrival)).ok
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "owner gone: page-7 (channel closed)"
    latch = sim.sent()[n:]
    assert len(latch) == 1 and latch[0][1] == ZERO_GRID and arrival <= latch[0][0] <= arrival + 0.040


def test_stop_ends_routine_from_nonzero_duty(clock):
    sim = ready_sim(clock)
    assert sim.cmd(lambda: sim.owner.routine_start("pulse", {}, limit_s=5, owner="o", source="t")).ok
    sim.run(0.3)
    assert sim.sent()[-1][1] == ((CAP, -CAP, 0.0),) + ((0.0, 0.0, 0.0),) * 5, "1.0 goes out at the cap"
    arrival = sim.now
    sim.cmd(lambda: sim.owner.stop("page", arrival=arrival))
    zero_index = len(sim.sent()) - 1
    zero_at = sim.sent()[-1][0]
    assert sim.sent()[-1][1] == ZERO_GRID and zero_at <= arrival + 0.040
    sim.run(1.0)
    assert all(grid == ZERO_GRID for _, grid in sim.sent()[zero_index:])
    assert sim.confirmed() == "confirmed"


def test_rows_of_boards_not_driven_are_zero(clock):
    sim = ready_sim(clock, layout={"can0": (1, 3)})
    sim.boards[3].frozen = True
    sim.run(0.3)
    assert sim.cmd(lambda: sim.owner.routine_start("pulse", {}, limit_s=5, owner="o", source="t")).ok
    sim.until(sim.driving, 0.5)  # after Pulse has set its VREFs
    grid = sim.sent()[-1][1]
    assert grid[0] == (CAP, -CAP, 0.0)
    assert all(row == (0.0, 0.0, 0.0) for n, row in enumerate(grid) if n != 0)


def test_stale_driven_board_ends_routine(clock):
    sim = ready_sim(clock, layout={"can0": (1, 2)})
    sim.start_zero_hold()
    sim.run(0.3)
    sim.boards[2].frozen = True
    stamps = sim.sdk.rx_snapshot().stamps
    last_heard = min(stamps[(2, "telemetry")].mono, stamps[(2, "status")].mono)
    sim.until(lambda: sim.mode() == "stopped", 0.5)
    end = sim.sent()[-1][0]
    assert end <= last_heard + bo.STALE_S + 0.040
    assert sim.owner.status()["latch"]["reason"] == "board 2 stale"
    stop = sim.log.kinds("stop")[-1]
    assert stop["arrival"] == pytest.approx(last_heard + bo.STALE_S), "stamped when it went stale"
    sim.until(lambda: sim.confirmed() == "not_confirmed", bo.CONFIRM_WINDOW_S + 0.05)


@pytest.mark.parametrize("injection", ["driver_fault", "sensor_error"])
def test_faulted_driven_board_ends_routine_then_confirmed_with_fault(clock, injection):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.3)
    injected = sim.now
    if injection == "driver_fault":
        sim.boards[1].driver_fault[0] = True
    else:
        sim.boards[1].sensor_error = True
    # The first STATUS after the injection is the first frame that shows the fault.
    sim.until(lambda: sim.sdk.rx_snapshot().stamps[(1, "status")].mono > injected, 0.1)
    shown_at = sim.sdk.rx_snapshot().stamps[(1, "status")].mono
    sim.until(lambda: sim.mode() == "stopped", 0.2)
    assert sim.sent()[-1][0] <= shown_at + 0.040
    assert sim.log.kinds("stop")[-1]["arrival"] == pytest.approx(shown_at), "stamped by that frame"
    assert "board 1 faulted" in sim.owner.status()["latch"]["reason"]
    sim.until(lambda: sim.confirmed() == "confirmed", 0.6)
    board = sim.owner.status()["confirmed_off"]["boards"][0]
    assert board["faults"], "the fault is shown beside confirmed"


def test_rebooted_driven_board_ends_routine_and_confirms_by_reboot(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.3)
    rebooted = sim.now
    sim.boards[1].reboot(rebooted)
    # The first STATUS after the reboot is the frame whose uptime went back.
    sim.until(lambda: sim.sdk.rx_snapshot().stamps[(1, "status")].mono > rebooted, 0.1)
    shown_at = sim.sdk.rx_snapshot().stamps[(1, "status")].mono
    sim.until(lambda: sim.mode() == "stopped", 0.2)
    assert sim.owner.status()["latch"]["reason"] == "board 1 rebooted"
    assert sim.log.kinds("stop")[-1]["arrival"] == pytest.approx(shown_at, abs=1e-9), "stamped by that frame"
    sim.until(lambda: sim.confirmed() == "confirmed", 0.6)


def test_reboot_after_stop_confirms_without_cmd_timeout(clock):
    sim = ready_sim(clock, teleop=[("repeat", NONZERO)])
    sim.run(0.2)
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.run(0.06)
    sim.boards[1].reboot(sim.now)  # fresh from boot: never shows CMD_TIMEOUT
    sim.until(lambda: sim.confirmed() == "confirmed", 0.4)


def test_board_appearing_mid_routine_ends_it(clock):
    sim2 = Sim(clock, layout={"can0": (1, 2)})
    sim2.start_boards(1)
    sim2.run(0.2)
    sim2.release_and_override()
    assert sim2.start_zero_hold().ok
    assert sim2.owner.status()["routine"]["boards"] == [1]
    sim2.run(0.2)
    sim2.boards[2].phase_ms = 25  # its frames fall between ticks
    sim2.start_boards(2)
    sim2.until(lambda: (2, "status") in sim2.sdk.rx_snapshot().stamps, 0.1)
    first = sim2.sdk.rx_snapshot().stamps[(2, "status")].mono  # its TELEMETRY came with it
    sim2.until(lambda: sim2.mode() == "stopped", 0.3)
    assert sim2.owner.status()["latch"]["reason"] == "board 2 appeared"
    assert sim2.log.kinds("stop")[-1]["arrival"] == pytest.approx(first, abs=1e-9), "stamped by its first frame"


@pytest.mark.parametrize("trigger", ["fault", "appeared"])
def test_a_late_tick_never_reads_shorter_in_the_log(clock, trigger):
    """Two frames showing the trigger before the owner looks: the stamp is its last tick."""
    if trigger == "fault":
        sim = ready_sim(clock)
        board = sim.boards[1]
    else:
        sim = Sim(clock, layout={"can0": (1, 2)})
        sim.start_boards(1)
        sim.run(0.2)
        sim.release_and_override()
        board = sim.boards[2]
    sim.start_zero_hold()
    sim.run(0.3)
    last_tick = sim.owner._last_tick
    if trigger == "fault":
        board.driver_fault[0] = True
    else:
        sim.start_boards(2)
    first = None
    for _ in range(26):  # held for 130 ms: two or three frames go by
        sim.held(STEP_MS / 1000.0)
        stamp = sim.sdk.rx_snapshot().stamps.get((board.leg, "status"))
        if first is None and stamp is not None and stamp.mono > last_tick:
            first = stamp.mono
    sim.owner.step(sim.now)
    assert sim.mode() == "stopped"
    stop = sim.log.kinds("stop")[-1]
    assert stop["arrival"] == pytest.approx(last_tick, abs=1e-9) and stop["arrival"] < first
    assert stop["sent"] - stop["arrival"] >= stop["sent"] - first, "the log never shortens the delay"


@pytest.mark.parametrize(
    "args,text",
    [({"raise_at": 0.1}, "pulse broke"), ({"nan_at": 0.1}, "finite"), ({"bad_shape_at": 0.1}, "6 rows of 3")],
)
def test_routine_error_ends_it_latched(clock, args, text):
    sim = ready_sim(clock)
    assert sim.cmd(lambda: sim.owner.routine_start("pulse", args, limit_s=5, owner="o", source="t")).ok
    sim.run(0.3)
    assert sim.mode() == "stopped"
    reason = sim.owner.status()["latch"]["reason"]
    assert reason.startswith("error in routine") and text in reason
    assert sim.sent()[-1][1] == ZERO_GRID
    assert all(all(math.isfinite(v) for row in g for v in row) for _, g in sim.sent())


# --- the second sender ----------------------------------------------------------------------


def test_second_sender_during_zero_hold(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.3)
    count = len(sim.sent())
    sim.foreign["can0"] = ZERO_GRID
    sim.until(lambda: sim.mode() == "stopped", 0.1)
    first = sim.sdk.foreign_frames_since(0).events[0].mono
    assert sim.sent()[-1][0] <= first + 0.040
    assert len(sim.sent()) == count + 1, "one zero frame from the latch"
    assert sim.owner.status()["latch"]["reason"] == "second sender: SET_DUTY on can0"
    sim.run(1.0)
    assert len(sim.sent()) == count + 1, "no more zeros while it keeps sending"
    assert sim.confirmed() == "not_confirmed"
    assert len(sim.log.kinds("stop")) == 1 + 0  # one latch, no stop event per tick
    assert len(sim.log.kinds("confirmed")) <= 2, "confirmed events on changes, not per frame"
    assert not sim.cmd(lambda: sim.owner.release("page")).ok
    del sim.foreign["can0"]
    sim.until(lambda: sim.confirmed() == "confirmed", 0.6)


def test_second_sender_before_anything_sent(clock):
    sim = Sim(clock)
    sim.start_boards()
    sim.run(0.2)
    sim.foreign["can0"] = ZERO_GRID
    sim.run(0.1)
    assert sim.confirmed() in ("pending", "not_confirmed")
    assert len(sim.sent()) == 1
    sim.run(0.6)
    assert sim.confirmed() == "not_confirmed"
    del sim.foreign["can0"]
    sim.until(lambda: sim.confirmed() == "confirmed", 0.6)


def test_foreign_calibrate_before_any_send_latches_without_a_stream(clock):
    sim = Sim(clock)
    sim.start_boards()
    sim.run(0.2)
    sim.foreign_frame("can0", can_id=ids.CAN_ID_CALIBRATE_BASE + 1)
    sim.run(0.1)
    assert sim.owner.status()["latch"]["reason"].startswith("second sender: CALIBRATE")
    assert sim.confirmed() == "nothing_sent" and sim.sent() == []


# --- signals, failure, close ----------------------------------------------------------------


def test_sigterm_latches_and_forwards(clock):
    r, w = os.pipe()
    os.set_blocking(r, False)
    sim = ready_sim(clock, forward_signal_fd=w)
    sim.start_zero_hold()
    sim.run(0.2)
    stamp = sim.now
    os.write(sim.owner.signal_fd, bytes([signal.SIGTERM]))
    sim.owner.step(sim.now, tick=False)
    sim.deliver()
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "signal SIGTERM"
    assert sim.sent()[-1][1] == ZERO_GRID and sim.sent()[-1][0] <= stamp + 0.040
    assert os.read(r, 16) == bytes([signal.SIGTERM])
    count = len(sim.sent())
    os.write(sim.owner.signal_fd, bytes([signal.SIGHUP]))
    sim.run(0.04)
    assert os.read(r, 16) == bytes([signal.SIGHUP]) and len(sim.sent()) == count
    os.close(r)
    os.close(w)


def test_after_sigterm_nothing_can_drive_again(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.2)
    os.write(sim.owner.signal_fd, bytes([signal.SIGTERM]))
    sim.owner.step(sim.now, tick=False)
    sim.until(lambda: sim.confirmed() == "confirmed", 0.8)
    ack = sim.cmd(lambda: sim.owner.release("page"))
    assert not ack.ok and ack.reason == "the HAL is stopping (signal SIGTERM)"
    ack = sim.cmd(lambda: sim.owner.routine_start("zero_hold", {"hold_s": 1}, limit_s=2, owner="o", source="t"))
    assert not ack.ok and ack.reason == "the HAL is stopping (signal SIGTERM)"
    assert sim.mode() == "stopped"


@pytest.mark.parametrize(
    "frame,boards",
    [("SET_DUTY", True), ("CALIBRATE_1", True), ("CONFIG_REQUEST_1", True), ("SET_DUTY", False)],
)
def test_release_sees_a_foreign_frame_since_the_last_tick(clock, frame, boards):
    if boards:
        sim = ready_sim(clock)
        sim.cmd(lambda: sim.owner.stop("page"))
        sim.until(lambda: sim.confirmed() == "confirmed", 0.8)
    else:
        sim = Sim(clock)  # no board ever heard: release would be accepted (nothing_sent)
        sim.run(0.2)
    can_id = {
        "SET_DUTY": ids.CAN_ID_SET_DUTY,
        "CALIBRATE_1": ids.CAN_ID_CALIBRATE_BASE + 1,
        "CONFIG_REQUEST_1": ids.CAN_ID_CONFIG_REQUEST_BASE + 1,
    }[frame]
    sim.foreign_frame("can0", ((0.1, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 5, can_id=can_id)  # no tick since
    ack = sim.cmd(lambda: sim.owner.release("page"))
    assert not ack.ok and ack.reason == f"second sender: {frame} on can0 (since the last tick)"
    assert sim.owner.status()["latch"]["reason"] == f"second sender: {frame} on can0"
    sim.run(0.1)
    assert sim.mode() == "stopped", "and no later tick lets it through"


@pytest.mark.parametrize("where", ["limit_s", "hold_s"])
@pytest.mark.parametrize("digits", [400, 5000])  # 5000: past Python's digit limit for str()
def test_a_huge_integer_argument_is_refused_not_fatal(clock, where, digits):
    sim = ready_sim(clock)
    big = 10**digits
    args, limit_s = ({"hold_s": 5.0}, big) if where == "limit_s" else ({"hold_s": big}, 10.0)
    ack = sim.cmd(lambda: sim.owner.routine_start("zero_hold", args, limit_s=limit_s, owner="o", source="t"))
    assert not ack.ok and not sim.owner.failed and sim.mode() == "teleop"


def test_commands_queued_behind_close_are_refused(clock):
    sim = ready_sim(clock)
    sim.cmd(lambda: sim.owner.stop("page"))
    sim.until(lambda: sim.confirmed() == "confirmed", 0.8)
    count = len(sim.sent())
    sim.owner._submit("close", None, reason="HAL closing", want_future=False)  # as close() queues it
    behind = [sim.owner.release("page"), sim.owner.stop("page")]
    sim.owner.step(sim.now, tick=False)
    assert all(not f.result(timeout=0).ok for f in behind)
    assert sim.mode() == "stopped" and len(sim.sent()) == count


def test_status_reads_failed_when_a_failing_command_resolves(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.1)
    sim.buses["can0"].fail = True
    seen = []
    future = sim.owner.stop("page")
    future.add_done_callback(lambda f: seen.append((f.result().ok, sim.owner.status()["mode"])))
    sim.owner.step(sim.now, tick=False)
    assert seen == [(False, "failed")]


def test_status_is_published_before_the_ack_resolves(clock):
    sim = ready_sim(clock)
    seen = []
    future = sim.owner.stop("page")
    future.add_done_callback(lambda _f: seen.append(sim.owner.status()["mode"]))
    sim.owner.step(sim.now, tick=False)
    assert seen == ["stopped"]


def test_dead_bus_is_fatal_and_zero_goes_out_on_the_other(clock):
    sim = ready_sim(clock, layout={"can0": (1,), "can1": (2,)})
    sim.start_zero_hold()
    sim.run(0.2)
    sim.buses["can0"].fail = True
    count1 = len(sim.sent("can1"))
    sim.run(0.04)
    assert sim.owner.failed and len(sim.fatal) == 1
    assert isinstance(sim.fatal[0], mcu_can.CanSendError)
    after = sim.sent("can1")[count1:]
    assert after and after[-1][1] == ZERO_GRID
    n = len(sim.sent("can1"))
    sim.run(0.5)
    assert len(sim.sent("can1")) == n, "a failed owner sends nothing more"
    ack = sim.owner.release("page").result(timeout=0)
    assert not ack.ok and "failed" in ack.reason
    assert sim.log.kinds("bus_owner")[-1]["what"] == "failed" and sim.log.synced("bus_owner")[-1]


def test_failed_stop_zero_is_fatal(clock):
    sim = ready_sim(clock, layout={"can0": (1,), "can1": (2,)})
    sim.buses["can1"].fail = True
    sim.cmd(lambda: sim.owner.stop("page"))
    assert sim.owner.failed
    assert sim.sent("can0")[-1][1] == ZERO_GRID


def test_close_stops_once_and_refuses_after(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold()
    sim.run(0.2)
    sim.owner.close()
    assert sim.mode() == "stopped"
    assert sim.owner.status()["latch"]["reason"] == "HAL closing"
    count = len(sim.sent())
    ack = sim.owner.stop("page").result(timeout=0)
    assert not ack.ok and "closed" in ack.reason
    sim.owner.close()
    assert len(sim.sent()) == count


def test_close_while_stopped_sends_nothing(clock):
    sim = ready_sim(clock)
    sim.cmd(lambda: sim.owner.stop("page"))
    count = len(sim.sent())
    sim.owner.close()
    assert len(sim.sent()) == count


def test_events_and_status(clock):
    sim = ready_sim(clock)
    sim.start_zero_hold(hold_s=0.2, limit_s=1.0)
    sim.run(0.3)
    kinds = {k for k, _s, _f in sim.log.events}
    assert {"cmd", "ack", "mode", "routine_start", "routine_end", "teleop"} <= kinds
    status = sim.owner.status()
    assert status["cap"] == CAP and status["allowed_routines"] == ["pulse", "zero_hold"]
    assert status["routine_cap"] == CAP, "the ceiling defaults to the sticks' cap"
    assert status["calibration"]["state"] == "ok" and len(status["calibration"]["commissioned"]) == 18
    assert status["calibration"]["masked"] == {}
    assert status["ticks"]["count"] > 0 and status["ticks"]["worst_period_s"] <= 0.0201
    start = sim.log.kinds("routine_start")[-1]
    assert start["boards"] == [1] and start["args"] == {"hold_s": 0.2}


def test_allow_list_from_env(monkeypatch):
    monkeypatch.setenv(bo.ALLOWED_ROUTINES_ENV, " zero_hold, ,pulse ")
    assert bo.allowed_from_env() == ("pulse", "zero_hold")
    monkeypatch.delenv(bo.ALLOWED_ROUTINES_ENV)
    assert bo.allowed_from_env() == ()


def test_zero_hold_args():
    assert ZeroHold({"hold_s": 2}).hold_s == 2.0
    for bad in ({}, {"hold_s": 0}, {"hold_s": math.inf}, {"hold_s": True}, {"hold_s": "1"}):
        with pytest.raises(ValueError):
            ZeroHold(bad)


# --- P3a: config through the owner (A1, A2), the two caps, the commissioned mask (A4) --------

SET, GET, LOAD = ids.CONFIG_OP_SET, ids.CONFIG_OP_GET, ids.CONFIG_OP_LOAD


def scripted(fn, *, commissioning=None):
    """A test routine whose tick is ``fn(routine, now, elapsed, state)`` (``routine.mem`` is
    its scratch). *commissioning*: the joints it commissions, which makes it a commissioning
    routine."""

    class Scripted(Routine):
        name = "scripted"
        max_limit_s = 60.0

        def __init__(self, args) -> None:
            super().__init__(args)
            self.mem: dict[str, Any] = {}

        def commissioning_joints(self):
            return frozenset(commissioning or ())

        def tick(self, now, elapsed, state):
            return fn(self, now, elapsed, state)

    Scripted.commissioning = commissioning is not None
    return Scripted


def scripted_sim(clock, fn, *, commissioning=None, **kw) -> Sim:
    return ready_sim(
        clock,
        allowed=("zero_hold", "pulse", "scripted"),
        registry={"scripted": scripted(fn, commissioning=commissioning)},
        **kw,
    )


def start_scripted(sim: Sim, limit_s: float = 5.0):
    ack = sim.cmd(lambda: sim.owner.routine_start("scripted", {}, limit_s=limit_s, owner="o", source="t"))
    assert ack.ok, ack
    return sim.owner._routine.routine


def config_events(sim: Sim, what: str | None = None) -> list[dict[str, Any]]:
    return [f for f in sim.log.kinds("config_request") if what is None or f["what"] == what]


def latch_reason(sim: Sim) -> str:
    return sim.owner.status()["latch"]["reason"]


def set_vref_then(drive, joints=((1, 1),), vref_mv=100, *, wait_ready=True):
    """A scripted tick: SET VREF on *joints* (one request each), wait for the replies (and,
    with *wait_ready*, for ``vref_ready``), then return ``drive(routine, now)``."""

    def fn(r, now, elapsed, state):
        m = r.mem
        if "vref" not in m:
            m["vref"] = [r.ctx.config(leg, SET, j, VREF, vref_mv) for leg, j in joints]
        for h in m["vref"]:
            if h not in m.setdefault("replies", {}):
                reply = r.ctx.reply(h)
                if reply is not None:
                    m["replies"][h] = reply
                    m["replied_at"] = now
        if len(m["replies"]) < len(m["vref"]):
            return ZERO_GRID
        if wait_ready and not m.get("ready"):
            if not all(r.ctx.vref_ready(leg, j) for leg, j in joints):
                return ZERO_GRID
            m["ready"] = True  # once: what comes after may change it
        return drive(r, now)

    return fn


def test_vref_set_goes_out_after_a_zero_row_and_fresh_frames_then_the_routine_drives(clock):
    sim = ready_sim(clock)
    start = sim.now
    pulse = sim.start_pulse()
    sim.until(sim.driving, 0.5)
    reqs = sim.config_sent()
    assert [(r["op"], r["page"], r["field"], r["value"]) for _, r in reqs] == [(SET, 1, VREF, 100), (SET, 2, VREF, 100)]
    first_zero = sim.sent(since=start)[0]
    assert first_zero[1] == ZERO_GRID
    # The first request waited for the board's TELEMETRY and STATUS received after that zero row.
    assert any(first_zero[0] < t <= reqs[0][0] for t, _duty in sim.boards[1].emits)
    assert [f["what"] for f in config_events(sim)] == ["queued", "queued", "sent", "sent"]
    replies = sim.log.kinds("config_reply")
    assert [(f["result"], f["reply_value"]) for f in replies] == [("OK", 100), ("OK", 100)]
    assert all(0.0 <= f["latency_s"] <= 0.021 for f in replies)
    # Drive only once a STATUS after the second reply showed the DAC code.
    assert pulse.ready_at is not None and pulse.ready_at > reqs[1][0]
    assert sim.sent()[-1][1] == DRIVE + ((0.0, 0.0, 0.0),) * 5


def test_config_waits_for_a_status_after_the_zero_row_too(clock):
    """TELEMETRY alone after the zero row isn't enough: STATUS shows the latches."""
    sim = ready_sim(clock)
    sim.boards[1].status_lag_ms = 10  # TELEMETRY at 10 ms past each 50, STATUS at 20
    sim.run(0.1)
    start = sim.now
    sim.start_pulse()
    sim.until(lambda: bool(sim.config_sent()), 0.3)
    first_zero = sim.sent(since=start)[0][0]
    sent_at = sim.config_sent()[0][0]
    tel = [t for t, _d in sim.boards[1].emits if first_zero < t <= sent_at]
    status = [t for t in sim.boards[1].status_emits if first_zero < t <= sent_at]
    assert tel and status and min(tel) < min(status), "a TELEMETRY came first after the zero row"
    assert sent_at - min(tel) >= 0.0199, "the tick after that TELEMETRY didn't send: it waited for the STATUS"


def test_config_waits_for_a_telemetry_after_the_zero_row_too(clock):
    """STATUS alone after the zero row isn't enough: TELEMETRY shows the applied duty."""
    sim = ready_sim(clock)
    sim.boards[1].status_lag_ms = 25  # TELEMETRY at 10 ms past each 50, STATUS at 35
    sim.run(0.1)
    start = sim.now
    sim.start_pulse()
    sim.until(lambda: bool(sim.config_sent()), 0.3)
    first_zero = sim.sent(since=start)[0][0]
    sent_at = sim.config_sent()[0][0]
    tel = [t for t, _d in sim.boards[1].emits if first_zero < t]
    status = [t for t in sim.boards[1].status_emits if first_zero < t]
    assert min(status) < min(tel) and min(tel) - min(status) > 0.020, "a STATUS came first, a tick before TELEMETRY"
    assert sent_at >= min(tel), "the request waited for the TELEMETRY"


def test_a_board_with_config_pending_gets_a_zero_row_while_the_other_keeps_driving(clock):
    def drive(r, now):
        m = r.mem
        m.setdefault("drove_at", now)
        if now - m["drove_at"] >= 0.1 and "get" not in m:
            m["get"], m["get_at"] = r.ctx.config(2, GET, 1, VREF), now
        if "get" in m and "got_at" not in m and r.ctx.reply(m["get"]) is not None:
            m["got_at"] = now
        return [(1.0, 0.0, 0.0)] * 6

    sim = scripted_sim(clock, set_vref_then(drive, joints=((1, 1), (2, 1))), layout={"can0": (1, 2)})
    r = start_scripted(sim)
    sim.until(lambda: "got_at" in r.mem, 1.0)
    sim.run(0.1)
    m = r.mem
    frames = sim.sent(since=m["drove_at"])
    before = [g for t, g in frames if t < m["get_at"]]
    pending = [(t, g) for t, g in frames if m["get_at"] <= t < m["got_at"]]
    after = [g for t, g in frames if t >= m["got_at"]]
    assert before and all(g[0] == g[1] == (CAP, 0.0, 0.0) for g in before)
    assert pending and all(g[0] == (CAP, 0.0, 0.0) and g[1] == (0.0, 0.0, 0.0) for _, g in pending), "row 2 zero"
    assert after and all(g[1] == (CAP, 0.0, 0.0) for g in after), "driven again once the reply is taken"
    (get_sent,) = [t for t, req in sim.config_sent() if req["op"] == GET]
    # Sent only after board 2's frames, received after its zero row, showed duty 0.
    shown = [duty for t, duty in sim.boards[2].emits if m["get_at"] < t <= get_sent]
    assert shown and shown[-1] == (0.0, 0.0, 0.0)


def test_config_refused_when_applied_duty_never_reads_zero(clock):
    sim = ready_sim(clock)
    sim.boards[1].stuck_duty = (0.1, 0.0, 0.0)
    sim.start_pulse()
    sim.until(lambda: sim.mode() == "stopped", 1.0)
    (queued,) = [f for f in config_events(sim, "queued") if f["page"] == 1]
    assert "not sent within 0.5 s: applied duty not 0" in latch_reason(sim)
    assert sim.config_sent() == [], "never sent"
    stop = sim.log.kinds("stop")[-1]
    assert queued["queued"] + 0.5 <= stop["arrival"] <= queued["queued"] + 0.5 + 0.021
    assert config_events(sim, "refused") and len(config_events(sim, "dropped")) == 2


def test_no_config_refuses_config_at_once_and_zero_hold_still_runs(clock):
    sim = ready_sim(clock)
    sim.boards[1].no_config = True
    sim.run(0.1)
    sim.start_zero_hold(hold_s=0.2, limit_s=1.0)  # P2's gate routine sends no config
    sim.run(0.3)
    assert sim.mode() == "teleop" and sim.log.kinds("routine_end")[-1]["reason"] == "planned end"
    sim.cmd(lambda: sim.owner.teleop_override(False))
    sim.start_pulse()
    sim.until(lambda: sim.mode() == "stopped", 0.3)
    assert "the board shows NO_CONFIG" in latch_reason(sim)
    assert sim.config_sent() == []


@pytest.mark.parametrize("latch", ["fault_latched", "sensor_error", "pot_stuck", "driver_fault"])
def test_a_latch_while_config_is_pending_ends_the_routine_and_nothing_is_sent(clock, latch):
    sim = ready_sim(clock)
    sim.start_pulse()
    sim.until(lambda: bool(sim.owner._routine.config.get(1)), 0.1)  # queued, not yet sent
    assert sim.config_sent() == []
    board = sim.boards[1]
    if latch in ("pot_stuck", "driver_fault"):
        getattr(board, latch)[0] = True
    else:
        setattr(board, latch, True)
    sim.until(lambda: sim.mode() == "stopped", 0.3)
    assert "board 1 faulted" in latch_reason(sim)
    assert sim.config_sent() == [], "a write would have cleared the latch"
    assert len(config_events(sim, "dropped")) == 2


@pytest.mark.parametrize("latch", ["FAULT_LATCHED", "SENSOR_ERROR", "pot_stuck", "driver_fault"])
def test_config_ready_refuses_a_latch_in_the_frames_read_just_before_the_send(clock, latch):
    """The owner reads the state again just before sending; a latch there refuses at once."""
    sim = ready_sim(clock)
    sim.start_pulse()
    sim.run(0.02)
    run = sim.owner._routine
    req = run.config[1][0]
    req.zero_sent = sim.now - 0.1
    board = copy.deepcopy(next(b for b in sim.owner._read_state(sim.now)["boards"] if b["leg_id"] == 1))
    assert sim.owner._config_ready(run, req, board, sim.now) == ("go", None)
    if latch.isupper():
        board["node_flags"][latch] = True
    else:
        board["joints"][0][latch] = True
    verdict, why = sim.owner._config_ready(run, req, board, sim.now)
    assert verdict == "refuse" and "a write would clear it" in why


def test_no_reply_within_half_a_second_ends_the_routine_latched(clock):
    sim = ready_sim(clock)
    sim.boards[1].mute_config = True
    sim.start_pulse()
    sim.until(lambda: sim.mode() == "stopped", 1.0)
    ((sent_at, _req),) = sim.config_sent()
    assert latch_reason(sim) == "no CONFIG_REPLY from board 1 to SET page 1 field 4 within 0.5 s"
    stop = sim.log.kinds("stop")[-1]
    assert sent_at + 0.5 <= stop["arrival"] <= sent_at + 0.5 + 0.021
    assert not sim.sdk.config_in_flight(1), "given up: the leg is free"
    assert [f["what"] for f in config_events(sim)][-2:] == ["abandoned in flight", "dropped"]


def test_a_non_ok_reply_goes_to_the_routine(clock):
    sim = ready_sim(clock)
    start = sim.now
    pulse = sim.start_pulse(vref_mv=5000, hold_s=0.5)
    sim.until(lambda: sim.mode() == "teleop", 1.0)
    assert sim.log.kinds("routine_end")[-1]["reason"] == "planned end"
    assert [r.result_name for r in pulse.replies.values()] == ["RANGE_MODE", "RANGE_MODE"]
    assert [f["result"] for f in sim.log.kinds("config_reply")] == ["RANGE_MODE", "RANGE_MODE"]
    assert all(g == ZERO_GRID for _, g in sim.sent(since=start)), "no VREF, so no drive"


@pytest.mark.parametrize(
    "request_,text",
    [
        ((2, SET, 1, VREF, 100), "doesn't drive"),
        ((1, 9, 1, VREF, 100), "unknown config op"),
        ((1, SET, 7, VREF, 100), "page"),
        ((1, SET, 1, 14, 100), "field"),
        ((1, SET, 1, VREF, 2**31), "int32"),
        ((True, SET, 1, VREF, 100), "integer"),
        ((1, SET, 1, VREF, 1.5), "integer"),
    ],
)
def test_a_bad_config_request_is_an_error_in_the_routine(clock, request_, text):
    def fn(r, now, elapsed, state):
        r.ctx.config(*request_)
        return ZERO_GRID

    sim = scripted_sim(clock, fn)
    start_scripted(sim)
    sim.run(0.04)
    assert sim.mode() == "stopped"
    assert latch_reason(sim).startswith("error in routine: ValueError(") and text in latch_reason(sim)
    assert sim.config_sent() == []


def test_driving_before_setting_vref_is_an_error_in_the_routine(clock):
    sim = ready_sim(clock)
    start = sim.now
    sim.start_pulse(vref_mv=None)
    sim.run(0.04)
    assert sim.mode() == "stopped"
    assert "joint 1.1 driven before this routine set its VREF" in latch_reason(sim)
    assert all(g == ZERO_GRID for _, g in sim.sent(since=start)), "the grid never went out"


def test_a_vref_set_on_one_joint_doesnt_let_another_joint_of_its_board_drive(clock):
    """Decision 4 is per joint: VREF on 1.1 only, then 1.1 and 1.2 driven."""
    sim = scripted_sim(clock, set_vref_then(lambda r, now: [(1.0, 1.0, 0.0)] * 6, joints=((1, 1),)))
    start = sim.now
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "stopped", 0.5)
    assert "joint 1.2 driven before this routine set its VREF" in latch_reason(sim)
    assert all(g == ZERO_GRID for _, g in sim.sent(since=start)), "the grid never went out"


def test_driving_on_the_reply_before_a_status_shows_the_dac_code_is_an_error(clock):
    sim = scripted_sim(clock, set_vref_then(lambda r, now: [(1.0, 0.0, 0.0)] * 6, wait_ready=False))
    start = sim.now
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "stopped", 0.5)
    assert "joint 1.1 driven before" in latch_reason(sim)
    assert all(g == ZERO_GRID for _, g in sim.sent(since=start))


def test_a_dac_code_that_doesnt_follow_the_vref_is_never_ready(clock):
    def drive(r, now):
        if now - r.mem["replied_at"] < 0.2:
            assert not r.ctx.vref_ready(1, 1)
            return ZERO_GRID
        return [(1.0, 0.0, 0.0)] * 6

    sim = scripted_sim(clock, set_vref_then(drive, wait_ready=False))
    sim.boards[1].dac_override[0] = 300
    sim.run(0.1)
    sim.cmd(lambda: sim.owner.teleop_override(False))
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "stopped", 1.0)
    assert "joint 1.1 driven before" in latch_reason(sim)


def test_load_forgets_the_vref_this_run_set(clock):
    def drive(r, now):
        m = r.mem
        if "load" not in m:
            m["load"] = r.ctx.config(1, LOAD)
        if r.ctx.reply(m["load"]) is None and "loaded" not in m:
            return ZERO_GRID
        m["loaded"] = True
        assert not r.ctx.vref_ready(1, 1)
        return [(1.0, 0.0, 0.0)] * 6

    sim = scripted_sim(clock, set_vref_then(drive))
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "stopped", 1.0)
    assert "joint 1.1 driven before" in latch_reason(sim)


def test_teleop_sends_zero_to_joints_the_calibration_file_doesnt_list(clock):
    sim = ready_sim(clock, calibration=FixedCal(cal_doc([(1, 1), (1, 3)])))
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ((CAP, 0.0, CAP),) + ((0.0, 0.0, 0.0),) * 5
    calibration = sim.owner.status()["calibration"]
    assert calibration["state"] == "ok" and calibration["commissioned"] == ["1.1", "1.3"]
    assert calibration["masked"] == {"1.2": "not commissioned"}
    assert sim.log.kinds("mask")[-1]["masked"] == {"1.2": "not commissioned"}


def test_a_routine_sends_zero_to_joints_the_calibration_file_doesnt_list(clock):
    sim = ready_sim(clock, calibration=FixedCal(cal_doc([(1, 1)])))
    sim.start_pulse()  # drives +1.0 on joint 1 and -1.0 on joint 2
    sim.until(sim.driving, 0.5)
    sim.run(0.1)
    assert sim.sent()[-1][1] == ((CAP, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 5
    assert sim.mode() == "routine", "masked, not an error"


def test_no_calibration_file_masks_every_joint(clock):
    sim = ready_sim(clock, calibration=calfile.CalibrationStore(None))
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ZERO_GRID
    calibration = sim.owner.status()["calibration"]
    assert calibration["state"] == "unset" and calibration["commissioned"] == []
    assert set(calibration["masked"].values()) == {"not commissioned"}
    assert sim.log.kinds("calibration")[0]["state"] == "unset"


def test_teleop_masks_a_board_showing_no_config(clock):
    sim = ready_sim(clock)
    sim.boards[1].no_config = True
    sim.run(0.1)
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ZERO_GRID
    assert sim.owner.status()["calibration"]["masked"] == {f"1.{j}": "board shows NO_CONFIG" for j in (1, 2, 3)}


def test_teleop_masks_a_joint_whose_dac_code_isnt_the_saved_vref(clock):
    sim = ready_sim(clock)
    sim.boards[1].dac_override[0] = 300
    sim.run(0.1)
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ((0.0, CAP, CAP),) + ((0.0, 0.0, 0.0),) * 5
    masked = sim.owner.status()["calibration"]["masked"]
    assert masked == {"1.1": f"DAC code 300, not {DAC_100} (the 100 mV commissioning saved)"}


def test_a_vref_a_routine_left_behind_masks_teleop_until_it_matches_again(clock):
    sim = ready_sim(clock)
    sim.start_pulse(vref_mv=150, hold_s=0.4)
    sim.until(lambda: sim.mode() == "teleop", 1.0)
    sim.cmd(lambda: sim.owner.teleop_override(False))
    sim.run(0.06)
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ((0.0, 0.0, CAP),) + ((0.0, 0.0, 0.0),) * 5
    code = calfile.vref_dac_code(150)
    assert sim.owner.status()["calibration"]["masked"]["1.1"] == f"DAC code {code}, not {DAC_100} (the 100 mV commissioning saved)"
    sim.boards[1].vref_mv = [100, 100, 100]  # LOAD at the next boot, say
    sim.run(0.1)
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == TELEOP_CAP_1


def test_a_calibration_change_is_logged_and_read_at_the_next_tick(clock):
    cal = FixedCal(cal_doc([(1, 1)]))
    sim = ready_sim(clock, calibration=cal)
    assert len(sim.log.kinds("calibration")) == 1
    cal.set(cal_doc([(1, 2)]))
    sim.run(0.02)
    assert sim.log.kinds("calibration")[-1]["commissioned"] == ["1.2"]
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == ((0.0, CAP, 0.0),) + ((0.0, 0.0, 0.0),) * 5


def test_a_commissioning_routine_configures_and_drives_its_own_joint_only(clock):
    """The one exception (A4): NO_CONFIG board, nothing commissioned."""
    sim = scripted_sim(
        clock,
        set_vref_then(lambda r, now: [(1.0, 1.0, 1.0)] * 6, joints=((1, 3),)),
        commissioning={(1, 3)},
        calibration=FixedCal(cal_doc([])),
    )
    sim.boards[1].no_config = True
    sim.run(0.1)
    start_scripted(sim)
    sim.until(sim.driving, 0.5)
    assert sim.sent()[-1][1] == ((0.0, 0.0, CAP),) + ((0.0, 0.0, 0.0),) * 5
    assert [r["page"] for _, r in sim.config_sent()] == [3]


def test_a_routine_sends_zero_to_a_listed_joint_on_a_board_showing_no_config(clock):
    """A4 inside a routine: 1.1 is listed, but its board shows NO_CONFIG; only the commissioned
    1.3 drives."""
    sim = scripted_sim(
        clock,
        set_vref_then(lambda r, now: [(1.0, 0.0, 1.0)] * 6, joints=((1, 1), (1, 3))),
        commissioning={(1, 3)},
        calibration=FixedCal(cal_doc([(1, 1)])),
    )
    sim.boards[1].no_config = True
    sim.run(0.1)
    start_scripted(sim)
    sim.until(sim.driving, 0.5)
    assert sim.sent()[-1][1] == ((0.0, 0.0, CAP),) + ((0.0, 0.0, 0.0),) * 5
    assert sim.owner.status()["calibration"]["masked"]["1.1"] == "board shows NO_CONFIG"
    assert sim.mode() == "routine"


def test_an_error_in_commissioning_joints_ends_the_routine_latched(clock):
    class Boom(scripted(lambda r, now, elapsed, state: ZERO_GRID, commissioning={(1, 3)})):
        def commissioning_joints(self):
            raise RuntimeError("boom")

    sim = ready_sim(clock, allowed=("scripted",), registry={"scripted": Boom})
    start_scripted(sim)
    sim.run(0.04)
    assert sim.mode() == "stopped" and sim.fatal == []
    assert latch_reason(sim) == "error in routine: RuntimeError('boom')"
    assert sim.log.kinds("routine_end")[-1]["latched"] is True


def test_a_request_queued_from_bind_goes_out_after_the_first_zero_row(clock):
    """``ctx`` comes before the first tick, so a routine may queue from ``bind``."""

    class FromBind(scripted(lambda r, now, elapsed, state: None if r.ctx.reply(r.mem["h"]) else ZERO_GRID)):
        def bind(self, ctx) -> None:
            super().bind(ctx)
            self.mem["h"] = ctx.config(1, GET, 1, VREF)

    sim = ready_sim(clock, allowed=("scripted",), registry={"scripted": FromBind})
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "teleop", 0.5)
    assert [(r["op"], r["page"], r["field"]) for _, r in sim.config_sent()] == [(GET, 1, VREF)]
    assert sim.log.kinds("routine_end")[-1]["reason"] == "planned end"


def test_a_commissioning_routine_may_not_configure_a_no_config_board_it_doesnt_commission(clock):
    sim = scripted_sim(
        clock,
        set_vref_then(lambda r, now: ZERO_GRID, joints=((2, 1),)),
        commissioning={(1, 3)},
        layout={"can0": (1, 2)},
    )
    sim.boards[2].no_config = True
    sim.run(0.1)
    start_scripted(sim)
    sim.until(lambda: sim.mode() == "stopped", 0.3)
    assert "the board shows NO_CONFIG" in latch_reason(sim)


def test_the_sticks_cap_and_the_routine_ceiling(clock):
    sim = ready_sim(clock, routine_cap=0.6)
    sim.teleop_queue = [NONZERO]
    sim.run(0.04)
    assert sim.sent()[-1][1] == TELEOP_CAP_1, "0.5 from the sticks goes out at 0.3"
    sim.run(0.3)
    sim.start_pulse()
    sim.until(sim.driving, 0.5)
    assert sim.sent()[-1][1] == ((0.6, -0.6, 0.0),) + ((0.0, 0.0, 0.0),) * 5, "1.0 from a routine at 0.6"
    status = sim.owner.status()
    assert status["cap"] == CAP and status["routine_cap"] == 0.6


def test_routine_cap_defaults_to_the_sticks_cap_and_is_checked():
    sdk = KrabbyMCUCANSDK(interfaces=["can0"])
    assert bo.BusOwner(sdk, cap=0.3, calibration=FixedCal()).routine_cap == 0.3
    assert bo.BusOwner(sdk, cap=0.3, routine_cap=1.0, calibration=FixedCal()).routine_cap == 1.0
    for bad in (1.5, -0.1, math.nan):
        with pytest.raises(ValueError, match="routine_cap"):
            bo.BusOwner(sdk, cap=0.3, routine_cap=bad, calibration=FixedCal())


@pytest.mark.parametrize("pending", ["in_flight", "waiting"])
@pytest.mark.parametrize("end", ["stop", "owner_gone", "time_limit", "routine_stop", "planned_end"])
def test_config_pending_at_the_end_is_abandoned(clock, end, pending):
    sim = ready_sim(clock)
    if pending == "in_flight":
        sim.boards[1].mute_config = True
    else:
        sim.boards[1].stuck_duty = (0.1, 0.0, 0.0)
    limit_s = 0.2 if end == "time_limit" else 5.0
    hold_s = 0.2 if end == "planned_end" else 10.0
    started = sim.now
    sim.start_pulse(limit_s=limit_s, hold_s=hold_s)
    sim.run(0.1)
    assert sim.owner.status()["routine"]["config_pending"] == {"1": 2}
    assert (len(sim.config_sent()) == 1) == (pending == "in_flight")
    n_before = len(sim.sent())
    if end == "stop":
        sim.cmd(lambda: sim.owner.stop("page"))
    elif end == "owner_gone":
        sim.cmd(lambda: sim.owner.owner_gone("o", "channel closed"))
    elif end == "routine_stop":
        assert sim.cmd(lambda: sim.owner.routine_stop("o")).ok  # from the routine's owner
    else:
        sim.until(lambda: sim.mode() != "routine", 0.3)
    n_frames, n_config = len(sim.sent()), len(sim.config_sent())
    assert sim.sent()[-1][1] == ZERO_GRID
    if end in ("stop", "owner_gone", "routine_stop"):
        assert n_frames == n_before + 1, "STOP is one zero frame"
    if end == "time_limit":
        assert len(sim.sent(since=started + limit_s)) == 1, "the limit's stop is one zero frame"
    sim.run(1.0)
    assert len(sim.sent()) == n_frames, "then silence"
    assert len(sim.config_sent()) == n_config, "no CONFIG_REQUEST after the end"
    assert not sim.sdk.config_in_flight(1)
    whats = [f["what"] for f in config_events(sim)][-2:]
    assert whats == (["abandoned in flight", "dropped"] if pending == "in_flight" else ["dropped", "dropped"])
    assert sim.mode() == ("teleop" if end == "planned_end" else "stopped")


def test_a_failed_owner_abandons_config_in_flight(clock):
    sim = ready_sim(clock)
    sim.boards[1].mute_config = True
    sim.start_pulse()
    sim.run(0.1)
    assert sim.sdk.config_in_flight(1)
    sim.buses["can0"].fail = True
    sim.run(0.04)
    assert sim.owner.failed
    assert not sim.sdk.config_in_flight(1)
    assert "abandoned in flight" in [f["what"] for f in config_events(sim)]


# --- the thread, on the real clock ----------------------------------------------------------


def test_thread_ticks_and_answers_on_the_real_clock():
    sdk = KrabbyMCUCANSDK(interfaces=["can0"])
    bus = FakeBus("can0", time.monotonic)  # type: ignore[arg-type]
    sdk._buses.append(bus)
    sdk._buses_by_channel["can0"] = bus
    log = FakeLog()
    owner = bo.BusOwner(sdk, cap=CAP, run_log=log, allowed=())
    owner.start()
    try:
        assert log.manifest["control_core"]["tick_s"] == bo.TICK_S
        assert log.manifest["control_core"]["routine_cap"] == CAP
        assert log.manifest["control_core"]["calibration"]["state"] in ("unset", "missing", "ok", "bad")
        t0 = time.monotonic()
        ack = owner.stop("test").result(timeout=1.0)
        assert ack.ok and time.monotonic() - t0 < 0.040
        assert bus.sent and grid_of(bus.sent[-1][1]) == ZERO_GRID
        time.sleep(0.25)
        assert owner.status()["ticks"]["count"] >= 8
    finally:
        owner.close()
    assert not owner._thread.is_alive()
    assert not owner.stop("x").result(timeout=0).ok


@pytest.mark.parametrize("pairs", [{(1.9, 3.7)}, {("1", "3")}, {(1, 3, 0)}, {(True, 3)}, {(1, 4)}, {7}])
def test_a_malformed_commissioning_pair_ends_the_routine_latched(clock, pairs):
    """PR 1 minor 1: ``int(1.9)`` would have exempted joint 1.1; a pair must be two ids. The
    routine drives 1.3 from its first tick; nothing reaches it."""
    drive = tuple((0.0, 0.0, CAP) if leg == 0 else (0.0, 0.0, 0.0) for leg in range(6))

    class Bad(scripted(lambda r, now, elapsed, state: drive, commissioning={(1, 3)})):
        def commissioning_joints(self):
            return frozenset(pairs)

    sim = ready_sim(clock, allowed=("scripted",), registry={"scripted": Bad})
    start_scripted(sim)
    sim.run(0.04)
    assert sim.mode() == "stopped" and sim.fatal == []
    assert latch_reason(sim).startswith("error in routine: ValueError(")
    assert "commissioning_joints" in latch_reason(sim), "the pair check, not the VREF-before-drive rule"
    assert sim.log.kinds("routine_end")[-1]["latched"] is True
    assert all(rows[0][2] == 0.0 for _, rows in sim.sent()), "no duty reached joint 1.3"


def test_an_error_in_bind_refuses_the_start_and_drops_what_it_queued(clock):
    """PR 1 minor 3: the start is refused; the owner isn't failed and nothing goes out."""

    class Boom(scripted(lambda r, now, elapsed, state: ZERO_GRID)):
        def bind(self, ctx) -> None:
            super().bind(ctx)
            ctx.config(1, GET, 1, VREF)
            raise RuntimeError("boom")

    sim = ready_sim(clock, allowed=("scripted",), registry={"scripted": Boom})
    before = sim.mode()
    ack = sim.cmd(lambda: sim.owner.routine_start("scripted", {}, limit_s=5.0, owner="o", source="t"))
    assert not ack.ok and ack.reason == "error in routine: RuntimeError('boom')"
    sim.run(0.2)
    assert sim.fatal == [] and sim.owner._routine is None
    assert sim.mode() == before
    assert sim.config_sent() == []


def test_a_config_request_to_a_missing_board_from_bind_refuses_the_start(clock):
    """A ``bind`` that asks a board the run doesn't have: refused, not a failed owner."""

    class Elsewhere(scripted(lambda r, now, elapsed, state: ZERO_GRID)):
        def bind(self, ctx) -> None:
            super().bind(ctx)
            ctx.config(2, GET, 1, VREF)

    sim = ready_sim(clock, allowed=("scripted",), registry={"scripted": Elsewhere})
    ack = sim.cmd(lambda: sim.owner.routine_start("scripted", {}, limit_s=5.0, owner="o", source="t"))
    assert not ack.ok and ack.reason.startswith('error in routine: ValueError("config to board 2')
    sim.run(0.2)
    assert sim.fatal == [] and sim.owner._routine is None and sim.config_sent() == []
