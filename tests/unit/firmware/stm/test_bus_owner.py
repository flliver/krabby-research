"""The bus owner (``firmware.stm.bus_owner``) on a fake clock, with scripted boards.

The SDK is the real ``KrabbyMCUCANSDK`` with recording buses in place of CAN: board frames are
codec-encoded and fed to its receive callback, so ``robot_state`` reads them as it does on the
robot. Each scripted board acts on the SET_DUTY frames the owner sends as the firmware does
(``firmware/stm/core/safety.c``): the newest grid row is applied, CMD_TIMEOUT sets 250 ms after
the last SET_DUTY and the duty drops to zero, and a board fresh from boot never shows
CMD_TIMEOUT. Boards send TELEMETRY and STATUS every 50 ms; the owner ticks every 20 ms.
"""

from __future__ import annotations

import math
import os
import signal
import struct
import time
from types import SimpleNamespace
from typing import Any

import pytest

from firmware.stm import bus_owner as bo
from firmware.stm import codec, ids, mcu_can
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.routines import REGISTRY, ZERO_GRID, Routine, ZeroHold

CAP = 0.3
STEP_MS = 5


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
        self.sent: list[tuple[float, bytes]] = []
        self.fail = False

    def send(self, msg, timeout=None) -> None:
        if self.fail:
            raise OSError(f"{self.channel} is down")
        self.sent.append((self.clock(), bytes(msg.data)))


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

    def emit(self, sdk: KrabbyMCUCANSDK, now: float) -> None:
        if self.frozen or self.silent:
            return
        last = self.last_set_duty
        timed_out = last is not None and now - last[0] >= 0.250
        duty = (0.0, 0.0, 0.0) if last is None or timed_out else last[1]
        if self.never_times_out:
            timed_out = False
        if self.always_timed_out:
            timed_out = True
        if self.stuck_duty is not None:
            duty = self.stuck_duty
        tel = {}
        status = {
            "uptime_ms": max(1, int((now - self.boot) * 1000)),
            "READY": 1,
            "CMD_TIMEOUT": int(timed_out),
            "SENSOR_ERROR": int(self.sensor_error),
        }
        for j in ids.JOINT_IDS:
            tel[f"J{j}_DUTY"] = duty[j - 1]
            tel[f"J{j}_FAULT"] = int(self.driver_fault[j - 1])
            status[f"J{j}_DRIVER_FAULT"] = int(self.driver_fault[j - 1])
        sdk._on_message(_encode(f"TELEMETRY_{self.leg}", **tel), channel=self.channel)
        sdk._on_message(_encode(f"STATUS_{self.leg}", **status), channel=self.channel)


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


class Pulse(Routine):
    """A test-only routine: +1.0 on joint 1 and -1.0 on joint 2 of every leg, NaN on cue."""

    name = "pulse"
    max_limit_s = 60.0

    def __init__(self, args) -> None:
        super().__init__(args)
        self.hold_s = float(args.get("hold_s", 10.0))
        self.nan_at = args.get("nan_at")
        self.raise_at = args.get("raise_at")
        self.bad_shape_at = args.get("bad_shape_at")

    def tick(self, now, elapsed, state):
        if self.raise_at is not None and elapsed >= self.raise_at:
            raise RuntimeError("pulse broke")
        if self.nan_at is not None and elapsed >= self.nan_at:
            return [(math.nan, 0.0, 0.0)] * 6
        if self.bad_shape_at is not None and elapsed >= self.bad_shape_at:
            return [(0.0, 0.0)] * 6
        if elapsed >= self.hold_s:
            return None
        return [(1.0, -1.0, 0.0)] * 6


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
        self.owner = bo.BusOwner(
            self.sdk,
            cap=CAP,
            teleop_source=self._teleop,
            run_log=self.log,
            allowed=allowed,
            registry={**REGISTRY, "pulse": Pulse},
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
            for mono, data in bus.sent[self.delivered[channel] :]:
                grid = grid_of(data)
                for board in self.boards.values():
                    if board.channel == channel:
                        board.receive(mono, grid)
            self.delivered[channel] = len(bus.sent)

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * 1000 / STEP_MS))):
            self.ms += STEP_MS
            self.clock.t = self.t0 + self.ms / 1000.0
            for channel, grid in self.foreign.items():
                if self.ms % 20 == 10:
                    self.foreign_frame(channel, grid)
            for board in self.boards.values():
                if self.ms % 50 == board.phase_ms:
                    board.emit(self.sdk, self.now)
            if self.ms % 20 == 0:
                self.owner.step(self.now)
                self.deliver()

    def held(self, seconds: float) -> None:
        """The owner's thread held up: the clock runs and the boards send, with no wake."""
        for _ in range(int(round(seconds * 1000 / STEP_MS))):
            self.ms += STEP_MS
            self.clock.t = self.t0 + self.ms / 1000.0
            for board in self.boards.values():
                if self.ms % 50 == board.phase_ms:
                    board.emit(self.sdk, self.now)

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
    assert frames[0][1] == ((CAP, CAP, CAP),) * 6, "teleop duty clamped to the cap"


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
    assert sim.sent()[-1][1] == ((CAP,) * 3,) * 6


def test_time_limit(clock):
    sim = ready_sim(clock)
    arrival = sim.now
    assert sim.start_zero_hold(hold_s=3.0, limit_s=1.01).ok  # between two ticks
    sim.run(1.5)
    frames = sim.sent()
    assert frames[-1][1] == ZERO_GRID
    assert arrival + 1.01 <= frames[-1][0] <= arrival + 1.01 + 0.040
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
    sim.run(0.1)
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
