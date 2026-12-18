"""The bus owner's thread on the in-process desk rig (the boards' real firmware core), judged
by the stop list's bounds (P2 B4a).

Every bound is timed from the HAL's own stamp of the trigger: the API's arrival stamp, or the
receive stamp of the frame that showed the trigger, read back from the run log's
``frames.log``. The stream's end is the last SET_DUTY before at least 0.6 s with none, read from
an independent capture (``run_log_helpers.Capture``: a second virtual bus on each rig channel,
stamped with ``time.monotonic()``, the clock the SDK stamps with).

P3a: before the owner starts, the bench SAVEs every board's config (the rig's boards boot with
an erased page, so NO_CONFIG, until a SAVE) and gives the owner a calibration file listing every
joint of the layout at the boards' default 100 mV, so nothing is masked unless a test says so.
Pulse sets each driven joint's VREF before it drives (A2).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import can
import pytest

from firmware.sim.desk_rig import LAYOUTS, _open_virtual, in_process_rig
from firmware.stm import calibration_file as calfile
from firmware.stm import codec, ids
from firmware.stm.bus_owner import CONFIRM_WINDOW_S, NOT_CONFIRMED_WARNING, STALE_S, VREF_FIELD, BusOwner
from firmware.stm.mcu_can import CanSendError, KrabbyMCUCANSDK
from firmware.stm.robot_state import robot_state
from firmware.stm.routines import REGISTRY, ZERO_GRID, Routine
from firmware.stm.run_log import RunLog, open_run_log
from firmware.stm.run_log_reader import read_run

from tests.unit.firmware.stm.run_log_helpers import Capture, CapRow, wait_for

CAP = 0.3
BOUND_S = 0.040  # P2's stop bound: two 20 ms ticks
GAP_S = 0.6  # a stream ends at the last SET_DUTY before at least this long with none
STEP_S = 0.001  # the codec's duty step


def _foreign_payload() -> bytes:
    """A SET_DUTY another sender puts on the bus: tiny duty on one joint, so it's distinctive."""
    values = [0.0] * 18
    values[17] = -0.007
    _, data = codec.encode_set_duty(codec.set_duty_values_flat(tuple(values)))
    return bytes(data)


FOREIGN = _foreign_payload()


class Pulse(Routine):
    """Test-only: +1.0 on joint 1 and -1.0 on joint 2 of every leg, so the cap shows.

    It first sets VREF (``vref_mv``, default 100) on joints 1 and 2 of each board it drives and
    sends zero until the owner says each is ready (A2). ``drove_at``: its first nonzero tick."""

    name = "pulse"
    max_limit_s = 60.0

    def __init__(self, args) -> None:
        super().__init__(args)
        self.hold_s = float(args.get("hold_s", 30.0))
        self.vref_mv = int(args.get("vref_mv", 100))
        self.handles: list[int] | None = None
        self.replies: dict[int, Any] = {}
        self.drove_at: float | None = None

    def tick(self, now, elapsed, state):
        if elapsed >= self.hold_s:
            return None
        ctx = self.ctx
        if self.handles is None:
            self.handles = [
                ctx.config(leg, ids.CONFIG_OP_SET, j, VREF_FIELD, self.vref_mv) for leg in ctx.boards for j in (1, 2)
            ]
        for h in self.handles:
            if h not in self.replies and ctx.reply(h) is not None:
                self.replies[h] = ctx.reply(h)
        if len(self.replies) < len(self.handles) or not all(
            ctx.vref_ready(leg, j) for leg in ctx.boards for j in (1, 2)
        ):
            return ZERO_GRID
        if self.drove_at is None:
            self.drove_at = now
        return [(1.0, -1.0, 0.0)] * 6


def calibration_doc(joints, vref_mv: int = 100) -> dict[str, Any]:
    stamp = {"date": "2026-12-17T00:00:00Z", "commit": "rig", "run_log": None}
    return {
        "schema": calfile.SCHEMA,
        "joints": {calfile.joint_key(n, j): {**stamp, "saved_vref_mv": vref_mv} for n, j in joints},
        "types": {},
        "units": {},
    }


def all_joints(layout: str) -> list[tuple[int, int]]:
    return [(n, j) for n in LAYOUTS[layout].nodes for j in ids.JOINT_IDS]


@dataclass
class Bench:
    rig: Any
    cap: Capture
    sdk: KrabbyMCUCANSDK
    log: RunLog
    owner: BusOwner
    fatal: list = field(default_factory=list)
    teleop: dict = field(default_factory=lambda: {"cmd": None})
    t0: float = 0.0  # when the owner started (the bench's own SAVEs are before it)

    # -- driving --

    def release_and_override(self) -> None:
        ack = self.owner.release("test").result(timeout=1.0)
        assert ack.ok, ack
        self.owner.teleop_override(False)
        wait_for(lambda: self.owner.status()["teleop"]["override_seen_off"], 1.0)

    def start(self, name: str = "zero_hold", args=None, *, limit_s: float = 60.0, owner: str = "tool-1"):
        args = {"hold_s": 30.0} if args is None else args
        arrival = time.monotonic()
        ack = self.owner.routine_start(
            name, args, limit_s=limit_s, owner=owner, source="test", arrival=arrival
        ).result(timeout=1.0)
        return ack, arrival

    def stop(self, reason: str = "STOP"):
        arrival = time.monotonic()
        ack = self.owner.stop("test", reason=reason, arrival=arrival).result(timeout=1.0)
        assert ack.ok, ack
        return arrival

    def mode(self) -> str:
        return self.owner.status()["mode"]

    def confirmed(self) -> str:
        return self.owner.status()["confirmed_off"]["state"]

    def watch_confirmed(self, seconds: float) -> dict[str, float]:
        """Poll confirmed-off for *seconds*; the first time each state was seen."""
        seen: dict[str, float] = {}
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            state = self.confirmed()
            seen.setdefault(state, time.monotonic())
            time.sleep(0.002)
        return seen

    # -- reading the capture --

    def duty_rows(self, bus: str | None = None) -> list[CapRow]:
        return [
            r
            for r in self.cap.snapshot()
            if r.can_id == ids.CAN_ID_SET_DUTY and r.direction == "tx" and (bus is None or r.bus == bus)
        ]

    def buses(self) -> list[str]:
        return list(self.rig.channels)

    def config_rows(self) -> list[CapRow]:
        """The owner's CONFIG_REQUEST frames (the bench's own SAVEs went before it started)."""
        return [
            r
            for r in self.cap.snapshot()
            if ids.config_request_leg_id_from_frame(r.can_id) is not None and r.mono >= self.t0
        ]

    def routine(self) -> Any:
        run = self.owner._routine
        return None if run is None else run.routine


def grid(row) -> tuple[tuple[float, float, float], ...]:
    _, values = codec.decode_frame(ids.CAN_ID_SET_DUTY, row.data)
    return tuple(tuple(float(values[f"L{leg}_J{j}"]) for j in ids.JOINT_IDS) for leg in ids.LEG_IDS)


def is_zero(row) -> bool:
    return all(v == 0 for r in grid(row) for v in r)


def stream_end(rows: list[CapRow], since: float) -> CapRow:
    """The last SET_DUTY at or after *since* that is followed by at least GAP_S with none."""
    rows = sorted((r for r in rows if r.mono >= since), key=lambda r: r.mono)
    assert rows, "no SET_DUTY since the trigger"
    for a, b in zip(rows, rows[1:]):
        if b.mono - a.mono >= GAP_S:
            return a
    assert time.monotonic() - rows[-1].mono >= GAP_S, "the stream hasn't ended"
    return rows[-1]


def log_frames(log_dir: Path, name: str, direction: str = "rx"):
    rows = read_run(log_dir).frames(decode_rows=True)
    return [r for r in rows if r.name == name and r.direction == direction]


def log_events(log_dir: Path, kind: str) -> list[dict[str, Any]]:
    return [e for e in read_run(log_dir).events() if e.get("kind") == kind]


@contextlib.contextmanager
def bench(
    tmp_path: Path,
    layout: str = "one",
    *,
    allowed=("zero_hold", "pulse"),
    run_log: RunLog | None = None,
    calibration: Any = "all",
    save: bool | tuple[int, ...] = True,
    routine_cap: float | None = None,
    registry: dict | None = None,
) -> Iterator[Bench]:
    """*calibration*: ``"all"`` (a file listing every joint of the layout at 100 mV), a document
    (written to a file), a ``CalibrationStore``, or None (unset). *save*: SAVE every board's
    config before the owner starts (True), only these nodes (a tuple), or none (False)."""
    if calibration == "all":
        calibration = calibration_doc(all_joints(layout))
    if isinstance(calibration, dict):
        tmp_path.mkdir(parents=True, exist_ok=True)  # callers may name a folder still to make
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps(calibration))
        calibration = calfile.CalibrationStore(str(path))
    elif calibration is None:
        calibration = calfile.CalibrationStore(None)
    with in_process_rig(layout) as rig:
        cap = Capture(rig, exclude=[FOREIGN])
        log = run_log if run_log is not None else open_run_log(tmp_path, argv=["b4a-rig"], floor_bytes=0)
        channels = tuple(name for name, _ in rig.boards.layout.buses)
        nodes = [n for _, legs in rig.boards.layout.buses for n in legs]
        sdk = KrabbyMCUCANSDK(interfaces=channels)
        log.attach_sdk(sdk)
        sdk.connect()
        log.sdk_connected(channels)
        teleop: dict = {"cmd": None}
        fatal: list = []
        owner = BusOwner(
            sdk,
            cap=CAP,
            routine_cap=routine_cap,
            calibration=calibration,
            teleop_source=lambda: teleop["cmd"],
            run_log=log,
            allowed=allowed,
            registry={**REGISTRY, "pulse": Pulse, **(registry or {})},
            on_fatal=fatal.append,
        )
        b = Bench(rig, cap, sdk, log, owner, fatal, teleop)
        try:
            wait_for(
                lambda: all(
                    robot_state(sdk)["boards"][n - 1]["present"] and not robot_state(sdk)["boards"][n - 1]["stale"]
                    for n in nodes
                ),
                3.0,
            )
            time.sleep(0.1)  # every board's STATUS too
            for n in nodes if save is True else (save or ()):
                reply = sdk.config_save(n, timeout_s=1.0)  # before the owner: nothing else sends
                assert reply.ok, reply
            wait_for(
                lambda: all(
                    robot_state(sdk)["boards"][n - 1]["node_flags"]["NO_CONFIG"] is False
                    for n in nodes
                    if save is True or n in (save or ())
                ),
                1.0,
            )
            b.t0 = time.monotonic()
            owner.start()
            yield b
        finally:
            owner.close()
            cap.stop()
            sdk.close()
            log.close()
            # The owner and the run log keep their signal pipes open after close, in case one is
            # still the process's wakeup fd. No test installs one, so close them here: three fds a
            # bench otherwise, and the unit suite's one process passes select()'s 1024.
            # A thread that outlived its join may still select on its pipe: leave that one open.
            alive = lambda *ts: any(t is not None and t.is_alive() for t in ts)  # noqa: E731
            leftovers = [] if alive(owner._thread) else [owner._sig_w]
            if run_log is None and not alive(log._writer, log._syncer):
                leftovers += [log._sig_r, log._sig_w]
            for fd in leftovers:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass


# --- STOP -----------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["six", "bench", "robot"])
def test_stop_during_zero_hold(tmp_path, layout):
    with bench(tmp_path, layout) as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok, ack
        time.sleep(0.3)
        arrival = b.stop()
        seen = b.watch_confirmed(0.7)
        assert b.mode() == "stopped"
        for bus in b.buses():
            end = stream_end(b.duty_rows(bus), arrival - 0.1)
            assert end.mono <= arrival + BOUND_S, (bus, end.mono - arrival)
            assert is_zero(end)
        assert "confirmed" in seen and seen["confirmed"] - end.mono <= CONFIRM_WINDOW_S
        log_dir = b.log.dir
    stops = log_events(log_dir, "stop")
    assert [s["reason"] for s in stops] == ["STOP"]
    ends = log_events(log_dir, "routine_end")
    assert ends and ends[-1]["latched"] is True


def test_stop_from_nonzero_duty_and_the_cap(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.routine().drove_at is not None, 1.0)
        time.sleep(0.1)
        driving = b.duty_rows()[-1]
        row = grid(driving)[0]
        assert abs(row[0] - CAP) <= STEP_S and abs(row[1] + CAP) <= STEP_S, row
        assert all(v == 0 for r in grid(driving)[1:] for v in r), "rows of boards not driven are zero"
        arrival = b.stop()
        time.sleep(0.7)
        rows = b.duty_rows()
        zero_at = min(r.mono for r in rows if r.mono >= arrival - 0.02 and is_zero(r))
        assert zero_at <= arrival + BOUND_S
        assert all(is_zero(r) for r in rows if r.mono >= zero_at), "nothing nonzero after the zero"


# --- mode switch, time limit, owner gone ----------------------------------------------------


def test_mode_switch_never_interleaves_teleop(tmp_path):
    with bench(tmp_path, "one") as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.3)
        assert not is_zero(b.duty_rows()[-1]), "teleop drives nonzero duty"
        ack, arrival = b.start(args={"hold_s": 1.0}, limit_s=5.0)
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "teleop", 2.0)  # the planned end
        time.sleep(0.5)
        assert b.owner.status()["teleop"]["override_seen_off"] is False
        after = [r for r in b.duty_rows() if r.mono > arrival + BOUND_S]
        assert after and all(is_zero(r) for r in after), "no nonzero SET_DUTY after the start"
        t_off = time.monotonic()
        b.owner.teleop_override(False)
        time.sleep(0.1)
        resumed = [r for r in b.duty_rows() if r.mono > t_off and not is_zero(r)]
        assert resumed and resumed[0].mono <= t_off + BOUND_S
        log_dir = b.log.dir
    assert [e["name"] for e in log_events(log_dir, "routine_start")] == ["zero_hold"]
    ends = log_events(log_dir, "routine_end")
    assert [(e["reason"], e["latched"]) for e in ends] == [("planned end", False)]
    assert [e["reason"] for e in log_events(log_dir, "stop")] == ["HAL closing"], "only the bench's close"


def test_time_limit(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, arrival = b.start(args={"hold_s": 3.0}, limit_s=1.0)
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "stopped", 2.0)
        assert b.owner.status()["latch"]["reason"] == "time limit (1 s)"
        time.sleep(0.7)
        end = stream_end(b.duty_rows(), arrival)
        assert arrival + 1.0 - 0.021 <= end.mono <= arrival + 1.0 + BOUND_S, end.mono - arrival
        log_dir = b.log.dir
    ends = log_events(log_dir, "routine_end")
    assert ends[-1]["reason"] == "time limit (1 s)" and ends[-1]["latched"] is True


def test_owner_gone(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start(owner="page-1")
        assert ack.ok, ack
        time.sleep(0.2)
        arrival = time.monotonic()
        assert b.owner.owner_gone("page-1", "channel closed", arrival=arrival).result(timeout=1.0).ok
        time.sleep(0.7)
        end = stream_end(b.duty_rows(), arrival - 0.1)
        assert end.mono <= arrival + BOUND_S and is_zero(end)
        assert b.owner.status()["latch"]["reason"] == "owner gone: page-1 (channel closed)"
        log_dir = b.log.dir
    (stop,) = log_events(log_dir, "stop")
    assert stop["reason"] == "owner gone: page-1 (channel closed)" and stop["arrival"] == arrival
    assert stop["sent"] <= arrival + BOUND_S
    assert log_events(log_dir, "routine_end")[-1]["latched"] is True


# --- the guards -----------------------------------------------------------------------------


def test_stale_driven_board(tmp_path):
    with bench(tmp_path, "six") as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok and b.owner.status()["routine"]["boards"] == [1, 2, 3, 4, 5, 6]
        time.sleep(0.3)
        b.rig.boards.freeze(3)
        wait_for(lambda: b.mode() == "stopped", 1.0)
        assert b.owner.status()["latch"]["reason"] == "board 3 stale"
        seen = b.watch_confirmed(0.8)
        end = stream_end(b.duty_rows(), time.monotonic() - 1.5)
        log_dir = b.log.dir
        status = b.owner.status()["confirmed_off"]
    last_tel = max(r.mono for r in log_frames(log_dir, "TELEMETRY_3"))
    assert end.mono <= last_tel + STALE_S + BOUND_S, end.mono - last_tel
    (stop,) = log_events(log_dir, "stop")
    assert stop["reason"] == "board 3 stale" and stop["arrival"] <= last_tel + STALE_S + 1e-6
    assert stop["sent"] - stop["arrival"] <= BOUND_S, "the log shows the bound"
    assert log_events(log_dir, "routine_end")[-1]["reason"] == "board 3 stale"
    assert "not_confirmed" in seen and seen["not_confirmed"] - end.mono <= CONFIRM_WINDOW_S + BOUND_S
    assert status["warning"] == NOT_CONFIRMED_WARNING
    assert {b_["leg_id"]: b_["reason"] for b_ in status["boards"]}[3] == "silent"


@pytest.mark.parametrize("injection", ["driver_fault", "sensor_error"])
def test_faulted_driven_board(tmp_path, injection):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok, ack
        time.sleep(0.3)
        injected = time.monotonic()
        if injection == "driver_fault":
            b.rig.boards.set_driver_fault(1, 0)
        else:
            b.rig.boards.set_sensor_error(1)
        wait_for(lambda: b.mode() == "stopped", 1.0)
        assert "board 1 faulted" in b.owner.status()["latch"]["reason"]
        seen = b.watch_confirmed(0.7)
        end = stream_end(b.duty_rows(), injected - 0.1)
        board = b.owner.status()["confirmed_off"]["boards"][0]
        log_dir = b.log.dir
    assert "confirmed" in seen and board["confirmed"] and board["faults"], board
    shown = []
    for name in ("STATUS_1", "TELEMETRY_1"):
        for r in log_frames(log_dir, name):
            fields = r.fields or {}
            if r.mono >= injected and (
                fields.get("SENSOR_ERROR")
                or fields.get("FAULT_LATCHED")
                or any(fields.get(f"J{j}_DRIVER_FAULT") or fields.get(f"J{j}_FAULT") for j in ids.JOINT_IDS)
            ):
                shown.append(r.mono)
    first = min(shown)
    assert end.mono <= first + BOUND_S, end.mono - first
    (stop,) = log_events(log_dir, "stop")
    # Stamped by the first frame showing it, or by the last tick if a late tick let two go by:
    # never later than that frame, so the log never reads shorter than the real delay.
    assert stop["reason"].startswith("board 1 faulted")
    assert first - 0.060 < stop["arrival"] <= first + 1e-4, stop["arrival"] - first
    assert stop["sent"] - stop["arrival"] <= BOUND_S, "the log shows the bound"
    assert log_events(log_dir, "routine_end")[-1]["latched"] is True


def test_board_appearing_mid_routine(tmp_path):
    with bench(tmp_path, "six") as b:
        b.rig.boards.freeze(3)
        wait_for(lambda: robot_state(b.sdk)["boards"][2]["stale"], 1.0)
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok and 3 not in b.owner.status()["routine"]["boards"]
        time.sleep(0.3)
        thawed = time.monotonic()
        b.rig.boards.freeze(3, frozen=False)
        wait_for(lambda: b.mode() == "stopped", 1.0)
        assert b.owner.status()["latch"]["reason"] == "board 3 appeared"
        time.sleep(0.7)
        end = stream_end(b.duty_rows(), thawed - 0.1)
        log_dir = b.log.dir
    # It counts as present and fresh once both its TELEMETRY and its STATUS have come back.
    back = max(min(r.mono for r in log_frames(log_dir, name) if r.mono >= thawed) for name in ("TELEMETRY_3", "STATUS_3"))
    assert end.mono <= back + BOUND_S and is_zero(end), end.mono - back
    (stop,) = log_events(log_dir, "stop")
    assert stop["reason"] == "board 3 appeared" and stop["sent"] - stop["arrival"] <= BOUND_S
    assert back - 0.060 < stop["arrival"] <= back + 1e-4, stop["arrival"] - back


# --- confirmed-off's edge cases -------------------------------------------------------------


def test_board_frozen_before_the_stream(tmp_path):
    with bench(tmp_path, "six") as b:
        b.rig.boards.freeze(2)
        wait_for(lambda: robot_state(b.sdk)["boards"][1]["stale"], 1.0)
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok and 2 not in b.owner.status()["routine"]["boards"]
        time.sleep(0.2)
        b.stop()
        wait_for(lambda: b.confirmed() == "not_confirmed", 1.0)
        status = b.owner.status()["confirmed_off"]
        assert [x["leg_id"] for x in status["boards"] if not x["confirmed"]] == [2]
        ack = b.owner.release("test").result(timeout=1.0)
        assert not ack.ok and "board 2 (silent)" in ack.reason


def test_stop_twice_then_release(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok, ack
        time.sleep(0.2)
        assert b.duty_rows(), "zero-hold streams before the first STOP"
        b.stop()
        wait_for(lambda: b.confirmed() == "confirmed", 1.0)
        before = len(b.duty_rows())
        second = b.stop(reason="again")
        assert b.confirmed() in ("streaming", "pending")
        assert not b.owner.release("test").result(timeout=1.0).ok
        seen = b.watch_confirmed(0.6)
        assert "pending" in seen and "confirmed" in seen and seen["pending"] < seen["confirmed"]
        rows = b.duty_rows()[before:]
        assert len(rows) == 1 and is_zero(rows[0]) and rows[0].mono <= second + BOUND_S
        assert b.owner.release("test").result(timeout=1.0).ok


def test_release_stop_without_driving_release(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        assert b.duty_rows() == []
        arrival = b.stop()
        assert not b.owner.release("test").result(timeout=1.0).ok
        seen = b.watch_confirmed(0.6)
        rows = b.duty_rows()
        assert len(rows) == 1 and is_zero(rows[0]) and rows[0].mono <= arrival + BOUND_S
        assert "pending" in seen and "confirmed" in seen and seen["pending"] < seen["confirmed"]
        assert b.owner.release("test").result(timeout=1.0).ok


def test_second_sender_during_zero_hold(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok, ack
        time.sleep(0.2)
        assert b.duty_rows(), "zero-hold streams before the other sender starts"
        stop = threading.Event()
        sent: list[float] = []

        def sender() -> None:
            other = _open_virtual(b.rig.channels["vcan0"])
            try:
                while not stop.is_set():
                    other.send(
                        can.Message(arbitration_id=ids.CAN_ID_SET_DUTY, data=FOREIGN, is_fd=True, is_extended_id=False)
                    )
                    sent.append(time.monotonic())
                    time.sleep(0.02)
            finally:
                other.shutdown()

        thread = threading.Thread(target=sender, daemon=True)
        thread.start()
        try:
            wait_for(lambda: b.mode() == "stopped", 1.0)
            assert b.owner.status()["latch"]["reason"] == "second sender: SET_DUTY on vcan0"
            first_foreign = b.sdk.foreign_frames_since(0).events[0].mono
            time.sleep(0.8)
            assert b.confirmed() == "not_confirmed"
            assert not b.owner.release("test").result(timeout=1.0).ok
        finally:
            stop.set()
            thread.join(1.0)
        seen = b.watch_confirmed(0.7)
        assert "confirmed" in seen
        end = stream_end(b.duty_rows(), first_foreign - 0.1)
        assert end.mono <= first_foreign + BOUND_S and is_zero(end)
        late = [r for r in b.duty_rows() if r.mono > first_foreign + BOUND_S]
        assert late == [], "the latch's zero, then nothing of ours while it keeps sending"
        log_dir = b.log.dir
    stops = log_events(log_dir, "stop")
    assert len(stops) == 1 and stops[0]["source"] == "second sender"


# --- a dead bus, the allow-list, the log down -----------------------------------------------


def test_dead_bus_mid_routine(tmp_path):
    with bench(tmp_path, "bench") as b:
        b.release_and_override()
        ack, _ = b.start()
        assert ack.ok, ack
        time.sleep(0.2)
        b.rig.boards.kill_bus("can0")
        wait_for(lambda: b.owner.failed, 1.0)
        time.sleep(0.3)
        assert len(b.fatal) == 1 and isinstance(b.fatal[0], CanSendError)
        last_can0 = b.duty_rows("can0")[-1].mono
        after = [r for r in b.duty_rows("can1") if r.mono > last_can0 + 0.010]
        assert len(after) == 1 and is_zero(after[0]), "only the other bus's best-effort zero"
        assert b.owner.status()["mode"] == "failed"
        assert not b.owner.release("test").result(timeout=1.0).ok
        log_dir = b.log.dir
    failed = [e for e in log_events(log_dir, "bus_owner") if e.get("what") == "failed"]
    assert failed and "can0" in failed[0]["error"]


def test_allow_list(tmp_path):
    with bench(tmp_path, "one", allowed=("zero_hold",)) as b:
        b.release_and_override()
        ack, _ = b.start("pulse", {})
        assert not ack.ok and "not on the allow-list" in ack.reason
        ack, _ = b.start("nope", {})
        assert not ack.ok and "unknown routine" in ack.reason
        assert b.duty_rows() == []


def test_log_down_start_runs_with_warning(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    log = open_run_log(blocker / "logs", floor_bytes=0)
    assert log.state == "down"
    with bench(tmp_path, "one", run_log=log) as b:
        b.release_and_override()
        ack, _ = b.start(args={"hold_s": 0.3}, limit_s=1.0)
        assert ack.ok and ack.warnings and ack.warnings[0].startswith("run log down: ")
        assert b.owner.status()["run_log"]["state"] == "down"
        wait_for(lambda: b.mode() == "teleop", 1.0)
        assert len(b.duty_rows()) >= 10
