"""The HAL with ``--control-core`` (P2 B4a): main's portal HAL in a process of its own, on B2's
in-process rig, with the bus owner making every send (``control_core_child.py``).

Bounds are timed from the HAL's own stamps (the driver's arrival stamps, the run log's
``frames.log`` and ``stop`` events) or from this process's ``time.monotonic()`` just before a
signal; ``CLOCK_MONOTONIC`` is one clock across processes on Linux. Frames are cross-checked
against the child's independent capture.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from firmware.stm import codec, ids
from firmware.stm.run_log_reader import read_run
from tests.unit.firmware.stm.run_log_helpers import parse_cap_line

REPO_ROOT = Path(__file__).resolve().parents[5]
CHILD = Path(__file__).with_name("control_core_child.py")
BOUND_S = 0.040
GAP_S = 0.6
PORTAL = ["--control-source", "portal", "--teleop-ip", "127.0.0.1", "--stm", "--stm-max-duty", "0.3"]
INTERFACES = {"one": "vcan0", "six": "vcan0", "bench": "can0,can1", "vcan0": "vcan0"}


class Child:
    _n = 0

    def __init__(
        self,
        tmp_path: Path,
        *,
        layout: str = "one",
        hal_args: list[str] | None = None,
        camera: str = "block_ms=10",
        extra_env: dict[str, str] | None = None,
    ) -> None:
        Child._n += 1
        self.cap_path = tmp_path / f"capture-{Child._n}.txt"
        self.root = tmp_path / "runs"
        env = dict(os.environ)
        env.update(
            PYTHONPATH=os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
            KRABBY_CAN_INTERFACES=INTERFACES[layout],
            KRABBY_CAN_BRS="0",
            KRABBY_RIG_CAMERA=camera,
            KRABBY_ALLOWED_ROUTINES="zero_hold",
            KRABBY_RUN_LOG_DIR=str(self.root),
            CC_HAL_ARGS=json.dumps(PORTAL + ["--control-core"] if hal_args is None else hal_args),
        )
        env.pop("CC_FAIL_OWNER", None)
        env.update(extra_env or {})
        self.proc = subprocess.Popen(
            [sys.executable, str(CHILD), str(REPO_ROOT), str(self.cap_path), layout],
            cwd=REPO_ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.lines: list[str] = []
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.rstrip()
            self.lines.append(line)
            if line.startswith("DRIVER "):
                self.replies.put(json.loads(line[len("DRIVER "):]))

    def tail(self) -> str:
        return "\n".join(self.lines[-60:])

    def said(self, text: str) -> bool:
        return any(text in line for line in self.lines)

    def wait_for(self, predicate, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.02)
        self.kill()
        raise AssertionError("HAL child never got there:\n" + self.tail())

    def ready(self) -> "Child":
        self.wait_for(lambda: self.said("Starting production loop"))
        return self

    def call(self, op: str, timeout_s: float = 10.0, **fields) -> dict:
        self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                reply = self.replies.get(timeout=0.1)
            except queue.Empty:
                continue
            if reply.get("op") == op:
                assert "error" not in reply, reply
                return reply
        raise AssertionError(f"no reply to {op}:\n" + self.tail())

    def reply(self, op: str, timeout_s: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                reply = self.replies.get(timeout=0.1)
            except queue.Empty:
                continue
            if reply.get("op") == op:
                return reply
        raise AssertionError(f"no {op}:\n" + self.tail())

    def sent(self, op: str) -> dict:
        """The child's own ``DRIVER`` line for *op* (one it sent unasked), read once it exited."""
        for line in self.lines:
            if line.startswith("DRIVER ") and json.loads(line[len("DRIVER "):]).get("op") == op:
                return json.loads(line[len("DRIVER "):])
        raise AssertionError(f"no {op}:\n" + self.tail())

    def zero_hold(self, hold_s: float = 30.0) -> None:
        assert self.call("release")["ack"]["ok"]
        self.call("override_off")
        ack = self.call("start", name="zero_hold", args={"hold_s": hold_s}, limit_s=60.0)["ack"]
        assert ack["ok"], ack

    def wait(self, timeout_s: float = 30.0) -> int:
        try:
            return self.proc.wait(timeout=timeout_s)
        finally:
            self.kill()

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(5)

    # -- reading what it left --

    def duty_rows(self, bus: str | None = None):
        rows = []
        if self.cap_path.exists():
            for text in self.cap_path.read_text().splitlines():
                try:
                    row = parse_cap_line(text)
                except ValueError:
                    continue  # a line torn by a kill
                if row.can_id == ids.CAN_ID_SET_DUTY and (bus is None or row.bus == bus):
                    rows.append(row)
        return sorted(rows, key=lambda r: r.mono)

    def run(self):
        folders = sorted(p for p in self.root.iterdir() if not p.name.startswith("."))
        return read_run(folders[-1])


def is_zero(row) -> bool:
    _, values = codec.decode_frame(ids.CAN_ID_SET_DUTY, row.data)
    return all(v == 0 for v in values.values())


def stream_end(rows, since: float, not_before: float):
    """The last SET_DUTY of the stream running at *since*: the first row from it that is followed
    by a gap of ``GAP_S``, else the last row. It must not be before *not_before*, the trigger's
    stamp: a stop's own zero goes out after its trigger, so an end before it is a stall of the
    HAL's that only looked like the end (the stream came back), or a capture missing the zero."""
    rows = [r for r in rows if r.mono >= since]
    assert rows, "no SET_DUTY since the trigger"
    end = next((a for a, b in zip(rows, rows[1:]) if b.mono - a.mono >= GAP_S), rows[-1])
    assert end.mono >= not_before, f"the stream's end is {not_before - end.mono:.3f} s before the trigger"
    return end


def test_stream_end_refuses_an_end_before_the_trigger():
    """B5 round 1, M2's hole in this helper: a HAL stall 20 ms before the trigger left a 0.6 s
    gap that was taken for the stream's end, though the stream came back after it. The end must
    not be before the trigger."""
    from types import SimpleNamespace

    trigger = 10.0
    stalled = [SimpleNamespace(mono=trigger - 0.1 + 0.02 * i) for i in range(5)]  # to trigger - 0.02
    resumed = [SimpleNamespace(mono=trigger + 0.7 + 0.02 * i) for i in range(5)]
    with pytest.raises(AssertionError, match="before the trigger"):
        stream_end(stalled + resumed, trigger - 0.2, trigger)
    ended = stalled + [SimpleNamespace(mono=trigger + 0.01)]
    assert stream_end(ended, trigger - 0.2, trigger).mono == trigger + 0.01


def _stop_events(run, reason: str):
    return [e for e in run.events() if e["kind"] == "stop" and e["reason"] == reason]


# --- signals --------------------------------------------------------------------------------


def test_sigterm_mid_stall_ends_the_stream_then_one_closing_zero(tmp_path):
    hal = Child(tmp_path, camera="block_ms=33,stall_at_s=2.5,stall_s=1.5").ready()
    hal.zero_hold()
    hal.wait_for(lambda: hal.said("stand-in camera stall begins"), 10.0)
    time.sleep(0.3)  # the main thread is in the camera's C wait
    stamp = time.monotonic()
    hal.proc.send_signal(signal.SIGTERM)
    assert hal.wait(25.0) == 0, hal.tail()
    run = hal.run()
    (stop,) = _stop_events(run, "signal SIGTERM")
    tx = [f for f in run.frames(decode_rows=True) if f.direction == "tx" and f.name == "SET_DUTY"]
    latch = max((f for f in tx if f.mono <= stop["sent"]), key=lambda f: f.mono)
    assert latch.mono <= stamp + BOUND_S, latch.mono - stamp
    after = [f for f in tx if f.mono > latch.mono]
    assert len(after) == 1 and set(after[0].data) == {0}, "exactly one more SET_DUTY: the close's zero"
    # The independent capture agrees: it saw the same frames (all zero frames look alike, so
    # they are matched by position), and the latch's zero is its second-to-last.
    rows = hal.duty_rows()
    assert len(rows) == len(tx), (len(rows), len(tx))
    cap_latch, cap_close = rows[-2], rows[-1]
    assert cap_latch.mono <= stamp + BOUND_S, cap_latch.mono - stamp
    assert is_zero(cap_latch) and is_zero(cap_close)
    assert any(e["kind"] == "signal" and e["signum"] == signal.SIGTERM for e in run.events())
    wake = hal.sent("wakeup_fd_at_log_close")
    assert wake["fd"] == wake["run_log"] != wake["owner"], "the owner closed: the run log has it back"


def test_a_held_owner_keeps_the_signal_pipe_and_latches_when_it_resumes(tmp_path):
    hal = Child(tmp_path, extra_env={"CC_CLOSE_JOIN_S": "0.2"}).ready()
    hal.zero_hold()
    time.sleep(0.2)
    hal.call("hold")  # the owner's thread is held in its teleop drain from its next wake
    time.sleep(0.1)
    hal.proc.send_signal(signal.SIGTERM)
    assert hal.wait(25.0) == 0, hal.tail()
    assert hal.sent("close") == {"op": "close", "ended": False, "alive": True}
    assert hal.said("bus owner thread did not end within")
    wake = hal.sent("wakeup_fd_at_log_close")
    assert wake["fd"] == wake["owner"] != wake["run_log"], "a held owner keeps the signal pipe"
    run = hal.run()
    (stop,) = _stop_events(run, "HAL closing")
    assert stop["source"] == "close" and stop["sent"] is not None, "its queued close latched"
    closed = [e for e in run.events() if e["kind"] == "bus_owner" and e.get("what") == "closed"]
    assert closed and closed[0]["mode"] == "stopped"


def test_sigkill_then_a_restarted_hal_comes_up_stopped(tmp_path):
    hal = Child(tmp_path).ready()
    hal.zero_hold()
    time.sleep(0.3)
    stamp = time.monotonic()
    hal.proc.send_signal(signal.SIGKILL)
    hal.wait(10.0)
    # The capture died with the process, so it can only show the stream ran up to the kill; that
    # the bus goes quiet is judged from an outside capture on vcan0 (test_control_core_vcan.py).
    rows = hal.duty_rows()
    assert rows and rows[-1].mono >= stamp - 0.05, "zero-hold streamed up to the kill"

    again = Child(tmp_path).ready()
    try:
        status = again.call("status")["status"]
        assert status["mode"] == "stopped" and status["latch"]["reason"] == "HAL started"
        assert status["confirmed_off"]["state"] == "nothing_sent"
        ack = again.call("start", name="zero_hold", args={"hold_s": 5}, limit_s=10.0)["ack"]
        assert not ack["ok"] and "only in teleop" in ack["reason"]
        time.sleep(1.0)
        assert again.duty_rows() == [], "nothing on the bus"
    finally:
        again.proc.send_signal(signal.SIGTERM)
        assert again.wait(25.0) == 0, again.tail()


# --- the camera stall, a dead bus, an exception in main's loop ------------------------------


def test_zero_hold_ticks_through_a_camera_stall_and_stop_lands_mid_stall(tmp_path):
    hal = Child(tmp_path, camera="block_ms=33,stall_at_s=2.5,stall_s=2").ready()
    hal.zero_hold()
    hal.wait_for(lambda: hal.said("stand-in camera stall begins"), 10.0)
    stall = hal.call("camera")["stall_started_mono"]
    assert stall is not None
    time.sleep(max(0.0, stall + 1.3 - time.monotonic()))
    stop = hal.call("stop")
    assert stop["ack"]["ok"]
    time.sleep(0.8)
    rows = hal.duty_rows()
    window = [r.mono for r in rows if stall <= r.mono <= stall + 1.0]
    assert len(window) >= 45, len(window)
    gaps = [b - a for a, b in zip(window, window[1:])]
    assert max(gaps) <= BOUND_S, max(gaps)
    end = stream_end(rows, stop["arrival"] - 0.1, stop["arrival"])
    assert end.mono <= stop["arrival"] + BOUND_S and is_zero(end)
    assert stop["arrival"] < stall + 2.0, "the STOP landed during the stall"
    hal.proc.send_signal(signal.SIGTERM)
    assert hal.wait(25.0) == 0, hal.tail()
    # A stall starting just after the trigger would leave a zero-hold frame in bound as the end:
    # the HAL's own log of sending the stop's zero must be in bound too.
    (logged,) = [e for e in hal.run().events() if e["kind"] == "stop" and e["arrival"] == stop["arrival"]]
    assert logged["sent"] - stop["arrival"] <= BOUND_S, logged


def test_a_dead_bus_mid_routine_exits_the_hal_with_1(tmp_path):
    hal = Child(tmp_path, layout="bench").ready()
    hal.zero_hold()
    time.sleep(0.2)
    hal.call("kill_bus", bus="can0")
    assert hal.wait(40.0) == 1, hal.tail()
    assert hal.said("Bus owner failed")
    failed = [e for e in hal.run().events() if e["kind"] == "bus_owner" and e.get("what") == "failed"]
    assert failed and "can0" in failed[0]["error"]

    again = Child(tmp_path, layout="bench").ready()
    try:
        status = again.call("status")["status"]
        assert status["mode"] == "stopped" and status["latch"]["reason"] == "HAL started"
        assert status["confirmed_off"]["state"] == "nothing_sent"
    finally:
        again.proc.send_signal(signal.SIGTERM)
        assert again.wait(25.0) == 0, again.tail()


def test_an_exception_in_mains_loop_stops_the_stream_before_the_joins(tmp_path):
    hal = Child(tmp_path).ready()
    hal.zero_hold()
    time.sleep(0.2)
    hal.call("break_observation")
    raised = hal.reply("raised")["at"]
    assert hal.wait(40.0) == 1, hal.tail()
    run = hal.run()
    (stop,) = _stop_events(run, "HAL closing")
    assert stop["sent"] <= raised + BOUND_S, stop["sent"] - raised
    tx = [f for f in run.frames(decode_rows=True) if f.direction == "tx" and f.name == "SET_DUTY"]
    assert len([f for f in tx if f.mono > stop["sent"]]) == 1, "then only the close's zero"


# --- the command socket, the flag off, usage errors, a failed owner -------------------------


def test_the_command_socket_is_drained_while_stopped(tmp_path):
    hal = Child(tmp_path).ready()
    try:
        pushed = hal.call("push", n=50, timeout_s=15.0)
        assert pushed["blocked"] == 0, pushed
        status = hal.call("status")["status"]
        assert status["mode"] == "stopped" and status["teleop"]["dropped"] > 0
        assert hal.duty_rows() == []
    finally:
        hal.proc.send_signal(signal.SIGTERM)
        assert hal.wait(25.0) == 0, hal.tail()


def test_without_the_flag_there_is_no_owner(tmp_path):
    hal = Child(tmp_path, hal_args=PORTAL).ready()
    try:
        status = hal.call("status")
        assert status["has_hal"] and not status["has_owner"]
        assert not hal.said("control core")
    finally:
        hal.proc.send_signal(signal.SIGTERM)
        assert hal.wait(25.0) == 0, hal.tail()


@pytest.mark.parametrize(
    "args",
    [
        ["--control-source", "inference", "--checkpoint", "x.pt", "--stm", "--control-core"],
        ["--control-source", "portal", "--teleop-ip", "127.0.0.1", "--control-core"],
    ],
    ids=["inference", "no-stm"],
)
def test_the_flag_is_a_usage_error_off_portal_and_stm(tmp_path, args):
    hal = Child(tmp_path, hal_args=args)
    assert hal.wait(30.0) == 2
    assert hal.said("--control-core needs --control-source portal and --stm")


# --- P3a: the routine ceiling and the calibration file reach the owner -----------------------


def test_the_routine_ceiling_and_the_calibration_file_reach_the_owner(tmp_path):
    hal = Child(
        tmp_path,
        hal_args=PORTAL + ["--control-core", "--stm-routine-max-duty", "1.0"],
        extra_env={"CC_COMMISSION": "1"},
    ).ready()
    try:
        status = hal.call("status")["status"]
        assert status["cap"] == 0.3 and status["routine_cap"] == 1.0
        calibration = status["calibration"]
        assert calibration["state"] == "ok" and calibration["path"] == str(tmp_path / "calibration.json")
        assert calibration["commissioned"] == ["1.1", "1.2", "1.3"]
        assert hal.said("routine ceiling 1.00") and hal.said("commissioned ['1.1', '1.2', '1.3']")
    finally:
        hal.proc.send_signal(signal.SIGTERM)
        assert hal.wait(25.0) == 0, hal.tail()
    manifest = hal.run().manifest
    assert manifest["control_core"]["routine_cap"] == 1.0
    assert manifest["control_core"]["calibration"]["state"] == "ok"


def test_without_the_flag_the_ceiling_is_the_sticks_cap_and_no_file_commissions_nothing(tmp_path):
    hal = Child(tmp_path, extra_env={"KRABBY_CALIBRATION_FILE": ""}).ready()
    try:
        status = hal.call("status")["status"]
        assert status["cap"] == 0.3 and status["routine_cap"] == 0.3
        assert status["calibration"]["state"] == "unset" and status["calibration"]["commissioned"] == []
    finally:
        hal.proc.send_signal(signal.SIGTERM)
        assert hal.wait(25.0) == 0, hal.tail()


@pytest.mark.parametrize("value", ["0", "1.5", "nan", "x"])
def test_a_bad_routine_ceiling_is_a_usage_error(tmp_path, value):
    hal = Child(tmp_path, hal_args=PORTAL + ["--control-core", "--stm-routine-max-duty", value])
    assert hal.wait(30.0) == 2
    assert hal.said("--stm-routine-max-duty")


def test_an_owner_that_fails_to_build_exits_1_and_drives_nothing(tmp_path):
    hal = Child(tmp_path, extra_env={"CC_FAIL_OWNER": "1"})
    assert hal.wait(40.0) == 1, hal.tail()
    assert hal.said("building the bus owner failed")
    assert not hal.said("Starting production loop")
    rows = hal.duty_rows()
    assert len(rows) <= 1 and all(is_zero(r) for r in rows), "at most the close's one zero frame"
