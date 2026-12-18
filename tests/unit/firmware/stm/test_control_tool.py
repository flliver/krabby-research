"""The SSH tool's own parts (P2 B5): the relay's byte pipe, the ssh command line, the usage
errors that must send nothing, and what ``status`` and ``watch`` print for a given state.
The tool against a live HAL is ``tests/unit/hal/server/jetson/test_control_tool_link.py``."""

from __future__ import annotations

import ast
import copy
import json
import select
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from firmware.stm import control_tool as tool
from tests.unit.firmware.stm.run_log_helpers import repo_env

REPO_ROOT = Path(__file__).resolve().parents[4]
LIMIT_S = "30"  # every child process here runs under timeout


def tool_cmd(*args: str) -> list[str]:
    return ["timeout", LIMIT_S, sys.executable, "-m", "firmware.stm.control_tool", *args]


class Listener:
    """A Unix socket that accepts connections and keeps what they send."""

    def __init__(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="kct-")
        self.path = os.path.join(self.dir, "s.sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.path)
        self.server.listen(4)
        self.server.settimeout(0.2)
        self.connections: list[socket.socket] = []
        self.received = bytearray()
        self.eof_at: float | None = None
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._accept, daemon=True)]
        self._threads[0].start()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.server.accept()
            except (socket.timeout, OSError):
                continue
            self.connections.append(conn)
            thread = threading.Thread(target=self._read, args=(conn,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def _read(self, conn: socket.socket) -> None:
        while True:
            try:
                data = conn.recv(65536)
            except OSError:
                return
            if not data:
                self.eof_at = time.monotonic()
                return
            self.received += data

    def close(self) -> None:
        self._stop.set()
        for conn in self.connections:
            conn.close()
        self.server.close()
        shutil.rmtree(self.dir, ignore_errors=True)


@pytest.fixture
def listener():
    lst = Listener()
    yield lst
    lst.close()


def wait_for(predicate, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError("condition not met in time")


# --- the relay --------------------------------------------------------------------------------


def test_relay_pipes_bytes_both_ways_and_closes_the_socket_when_stdin_ends(listener):
    proc = subprocess.Popen(
        tool_cmd("relay", "--socket", listener.path),
        cwd=REPO_ROOT,
        env=repo_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for(lambda: listener.connections)
        up = b'{"type":"x"}\n\x00\xff partial line, no newline'  # not JSON: the relay doesn't look
        proc.stdin.write(up)
        proc.stdin.flush()
        wait_for(lambda: bytes(listener.received) == up)
        down = b"\x00\x01down\n\xfe tail"
        listener.connections[0].sendall(down)
        got = b""
        while len(got) < len(down):
            got += os.read(proc.stdout.fileno(), 65536)
        assert got == down
        closed = time.monotonic()
        proc.stdin.close()  # ssh's end went away: the socket must close at once
        wait_for(lambda: listener.eof_at is not None, 1.0)
        assert listener.eof_at - closed < 0.1, listener.eof_at - closed
        assert proc.wait(5) == 0
        assert proc.stdout.read() == b""  # it added nothing
    finally:
        proc.kill()
        proc.wait(5)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()


def test_relay_exits_when_the_socket_closes(listener):
    proc = subprocess.Popen(
        tool_cmd("relay", "--socket", listener.path),
        cwd=REPO_ROOT,
        env=repo_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        wait_for(lambda: listener.connections)
        listener.connections[0].shutdown(socket.SHUT_RDWR)  # close() alone leaves a blocked recv holding it
        assert proc.wait(5) == 0
    finally:
        proc.kill()
        proc.wait(5)
        proc.stdin.close()
        proc.stdout.close()


def test_relay_without_a_socket_says_so_and_exits_1(tmp_path):
    proc = subprocess.run(
        tool_cmd("relay", "--socket", str(tmp_path / "none.sock")),
        cwd=REPO_ROOT,
        env=repo_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert proc.returncode == 1 and "none.sock" in proc.stderr and proc.stdout == ""


# --- the ssh command --------------------------------------------------------------------------


def test_ssh_command_line_defaults_to_the_benchs():
    argv = tool.ssh_argv("bench-orin", None, None, None, {})
    assert argv[:5] == ["ssh", "-T", "-o", "BatchMode=yes", "bench-orin"]
    assert len(argv) == 6
    assert argv[5] == (
        "cd /home/nicks-bench-orin/krabby-hal/krabby-research && exec "
        "/home/nicks-bench-orin/krabby-hal/venv/bin/python -m firmware.stm.control_tool "
        "relay --socket /run/krabby-bench-hal/control.sock"
    )
    assert tool.DEFAULT_SOCKET == "/run/krabby-bench-hal/control.sock"


def test_ssh_command_line_takes_overrides_and_quotes_paths():
    argv = tool.ssh_argv("localhost", "/home/me/my repo", "/venv/bin/python3.10", "/run/it's/c.sock", {})
    assert argv[4] == "localhost"
    assert argv[5] == (
        "cd '/home/me/my repo' && exec /venv/bin/python3.10 -m firmware.stm.control_tool "
        "relay --socket '/run/it'\"'\"'s/c.sock'"
    )


def test_the_ssh_command_can_be_swapped_by_the_environment():
    argv = tool.ssh_argv("h", None, None, None, {tool.SSH_ENV: "python /x/fake_ssh.py --flag"})
    assert argv[:3] == ["python", "/x/fake_ssh.py", "--flag"] and argv[3] == "h" and len(argv) == 5


# --- usage errors send nothing ----------------------------------------------------------------


def run_tool(listener: Listener, *args: str) -> subprocess.CompletedProcess:
    env = repo_env()
    env["KRABBY_CONTROL_SOCKET"] = listener.path
    return subprocess.run(
        tool_cmd(*args),
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=40,
    )


def test_run_without_host_or_local_is_refused_and_sends_nothing(listener):
    proc = run_tool(listener, "run", "zero-hold", "--duration", "5")
    assert proc.returncode == 2, proc
    assert "--local" in proc.stderr and "--host" in proc.stderr
    time.sleep(0.3)
    assert listener.connections == [] and not listener.received


@pytest.mark.parametrize("duration", ["0", "-1", "nan", "inf", "899", "abc"])
def test_run_refuses_a_duration_zero_hold_cannot_take(listener, duration):
    proc = run_tool(listener, "run", "zero-hold", "--local", "--duration", duration)
    assert proc.returncode == 2, proc
    time.sleep(0.3)
    assert listener.connections == [] and not listener.received


def test_other_usage_errors_exit_2(listener):
    for args in (("frobnicate",), ("run", "walk", "--duration", "5"), ("run", "zero-hold"), ()):
        proc = run_tool(listener, *args)
        assert proc.returncode == 2, (args, proc)
    assert listener.connections == []


def test_a_missing_socket_is_a_refusal_not_a_traceback(tmp_path):
    env = repo_env()
    env["KRABBY_CONTROL_SOCKET"] = str(tmp_path / "nope.sock")
    proc = subprocess.run(
        tool_cmd("status"), cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=40
    )
    assert proc.returncode == 1 and "nope.sock" in proc.stderr and "Traceback" not in proc.stderr


# --- what status and watch print --------------------------------------------------------------


def joint(name: str, **over):
    base = {
        "joint_id": 1,
        "name": name,
        "position": 0.5,
        "duty": 0.0,
        "current_ma": 0,
        "fault": False,
        "driver_fault": False,
        "pot_stuck": False,
    }
    base.update(over)
    return base


def board(leg_id: int, **over):
    base = {
        "leg_id": leg_id,
        "present": True,
        "bus": "vcan0",
        "stale": False,
        "telemetry_age_s": 0.02,
        "rebooted": False,
        "reboots": 0,
        "uptime_ms": 12345,
        "node_flags": {
            "READY": True,
            "NO_CONFIG": False,
            "CMD_TIMEOUT": False,
            "FAULT_LATCHED": False,
            "SENSOR_ERROR": False,
            "NODE_INVALID": False,
        },
        "joints": [joint("A"), joint("B"), joint("C")],
    }
    base.update(over)
    return base


def state(boards=None, **core_over):
    core = {
        "mode": "stopped",
        "latch": {"reason": "STOP from tool:1", "source": "tool:1", "age_s": 3.2},
        "failed": None,
        "routine": None,
        "confirmed_off": {"state": "confirmed", "boards": []},
        "cap": 0.3,
        "run_log": {"state": "up", "reason": None},
    }
    core.update(core_over)
    return {
        "type": "state",
        "v": 1,
        "you": "tool:2",
        "core": core,
        "robot": {"boards": boards if boards is not None else [board(n) for n in range(1, 7)]},
        "log": {"state": "up", "reason": None, "dir": "/runs/2026-12-17_x", "events_written": 40, "events_dropped": 0,
                "frames_dropped": 0},
        "owners": [],
        "freshness_dropped": 0,
    }


def row_of(lines: list[str], leg_id: int) -> str:
    (row,) = [l for l in lines if l.lstrip().startswith(f"leg {leg_id} ")]
    return row


def test_grid_has_a_row_for_every_board_and_marks_each_trouble():
    boards = [board(n) for n in range(1, 7)]
    boards[0]["node_flags"] = {**boards[0]["node_flags"], "READY": False, "SENSOR_ERROR": True}
    boards[1].update(stale=True, telemetry_age_s=2.34)
    boards[2].update(rebooted=True, reboots=2)
    boards[3]["joints"][1].update(fault=True, driver_fault=True)
    boards[4].update(present=False, stale=True, telemetry_age_s=None, bus=None)
    lines = tool.grid_lines(state(boards), state_age_s=0.05)
    assert [row_of(lines, n) for n in range(1, 7)]
    assert "SENSOR_ERROR" in row_of(lines, 1) and "STALE" not in row_of(lines, 1)
    assert "STALE 2.3s" in row_of(lines, 2)
    assert "REBOOTED x2" in row_of(lines, 3)
    assert "B:driver_fault" in row_of(lines, 4) and "B:fault" in row_of(lines, 4)
    assert "ABSENT" in row_of(lines, 5)
    for clean in (row_of(lines, 6),):
        assert not any(w in clean for w in ("STALE", "REBOOTED", "ABSENT", "FAULT", "SENSOR_ERROR"))
    assert "stopped" in lines[0]


def test_grid_with_the_control_core_off_and_no_robot_state():
    s = state()
    s["core"] = None
    s["robot"] = None
    text = "\n".join(tool.grid_lines(s, state_age_s=None))
    assert "control core off" in text and "no robot state" in text


def test_status_lines_name_every_field_the_brief_lists():
    s = state(
        mode="routine",
        latch=None,
        routine={"name": "zero_hold", "args": {"hold_s": 10.0}, "owner": "tool:1", "limit_s": 12.0,
                 "time_left_s": 5.0, "boards": [1, 2], "source": "tool:1"},
    )
    text = "\n".join(tool.status_lines(s))
    assert "mode: routine" in text
    assert "tool:1" in text and "zero_hold" in text
    assert "3.0 s" in text and "limit" in text  # hold_s 10 - elapsed (12 - 5) = 3 s of the plan left
    assert "latch: none" in text
    assert "confirmed-off: confirmed" in text
    assert "log: up" in text and "/runs/2026-12-17_x" in text
    assert text.count("leg ") >= 6

    stopped = "\n".join(tool.status_lines(state()))
    assert "mode: stopped" in stopped and "STOP from tool:1" in stopped and "routine: none" in stopped


def test_status_shows_a_down_log_and_a_failed_core():
    s = state(failed="bus owner died")
    s["log"] = {"state": "down", "reason": "disk full", "dir": None, "events_written": 0}
    text = "\n".join(tool.status_lines(s))
    assert "log: down" in text and "disk full" in text
    assert "failed: bus owner died" in text


def test_formatting_never_mutates_the_state():
    s = state()
    before = copy.deepcopy(s)
    tool.status_lines(s)
    tool.grid_lines(s, state_age_s=0.1)
    assert s == before


def test_the_tool_imports_only_the_standard_library_and_the_schema():
    code = (
        "import sys; import firmware.stm.control_tool; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "('can','numpy','cantools','aiortc','aiohttp','zmq','yaml')); print(bad); "
        "mods = sorted(m for m in sys.modules if m.startswith('firmware')); print(mods)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=repo_env(), capture_output=True, text=True, timeout=40
    )
    lines = proc.stdout.strip().splitlines()
    assert lines[0] == "[]", proc
    assert set(ast.literal_eval(lines[1])) <= {"firmware", "firmware.stm", "firmware.stm.version", "firmware.stm.control_msgs",
                                   "firmware.stm.control_tool"}, lines[1]


def test_an_idle_boards_flags_are_not_a_fault_and_the_hals_faults_are():
    """FAULT is the HAL's own list (bus_owner._FAULT_FLAGS and the joint faults). An idle rig board
    has NO_CONFIG and CMD_TIMEOUT set (CMD_TIMEOUT whenever no stream runs): no FAULT for those."""
    idle = board(1)
    idle["node_flags"] = {**idle["node_flags"], "READY": False, "NO_CONFIG": True, "CMD_TIMEOUT": True}
    row = tool.board_line(idle)
    assert "FAULT" not in row and "CMD_TIMEOUT" not in row, row
    assert "(NO_CONFIG, not READY)" in row, row
    for flag in ("FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID"):
        faulty = board(2)
        faulty["node_flags"] = {**faulty["node_flags"], "NO_CONFIG": True, flag: True}
        assert f"FAULT {flag}" in tool.board_line(faulty)


def test_status_and_watch_show_each_owner_and_a_local_ones_missing_link_watch():
    """The plan: the status shows each owner (the page, or the tool's process and terminal) and
    its worst gap; answer 3: a local tool's says "local: no link watch, ends at its time limit"."""
    s = state()
    s["owners"] = [
        {"owner": "tool:2", "kind": "tool", "info": {"pid": 4242, "tty": "/dev/pts/3", "host": "desk", "via": "local"},
         "connected_s": 12.3, "frames": 120, "last_frame_age_s": 0.05, "worst_gap_s": 0.123, "watching": True,
         "late_s": 0.0},
        {"owner": "page:1", "kind": "page", "info": {}, "connected_s": 40.0, "frames": 2000,
         "last_frame_age_s": 0.02, "worst_gap_s": 0.061, "watching": False, "late_s": 0.0},
    ]
    for text in ("\n".join(tool.status_lines(s)), "\n".join(tool.grid_lines(s, state_age_s=0.1))):
        assert "owner tool:2 (you): local, host desk, pid 4242, tty /dev/pts/3" in text, text
        assert "worst gap 0.12 s" in text and "local: no link watch, ends at its time limit" in text, text
        assert "owner page:1; connected 40 s, worst gap 0.06 s" in text, text
    s["owners"] = []
    assert "owners: none" in "\n".join(tool.status_lines(s))


# --- run's end, Ctrl-C and a stalled link, against a scripted HAL --------------------------------


def ack_for(cmd, ok=True, reason=None):
    return tool.msgs.ack(cmd["id"], cmd["name"], ok, reason)


def running(left_s: float, hold_s: float = 30.0):
    """A state that shows our routine (zero-hold, *hold_s* planned) with *left_s* of the plan left."""
    limit = hold_s + tool.LIMIT_MARGIN_S
    return state(
        mode="routine",
        latch=None,
        routine={"name": "zero_hold", "args": {"hold_s": hold_s}, "owner": "tool:2", "source": "tool:2",
                 "boards": [1], "limit_s": limit, "time_left_s": limit - (hold_s - left_s)},
    )


def stopped(reason: str = "owner gone: tool:2 (silent for 0.5 s)"):
    return state(mode="stopped", latch={"reason": reason, "source": "routine", "age_s": 0.1}, routine=None)


def teleop():
    return state(mode="teleop", latch=None, routine=None)


class ScriptedHal:
    """The HAL's end of a socketpair. It reads the tool's lines (``cmds`` keeps the commands) and
    answers each command with ``answer(self, cmd)``'s messages, written in one go (a burst)."""

    def __init__(self, answer=None, *, read: bool = True) -> None:
        self.ours, self.theirs = socket.socketpair()
        self.cmds: list[tuple[float, dict]] = []
        self.answer = answer or (lambda hal, cmd: [ack_for(cmd)])
        self.reading = threading.Event()
        if read:
            self.reading.set()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def link(self):
        return tool.Link.over_socket(self.ours, "local").start()

    def names(self) -> list[str]:
        return [c["name"] for _, c in self.cmds]

    def send(self, *msgs) -> None:
        self.theirs.sendall(b"".join((tool.msgs.dumps(m) + "\n").encode() for m in msgs))

    def _read(self) -> None:
        self.reading.wait()
        try:
            for line in self.theirs.makefile("rb"):
                msg = json.loads(line)
                if msg.get("type") != "cmd":
                    continue
                self.cmds.append((time.monotonic(), msg))
                out = self.answer(self, msg)
                if out:
                    self.send(*out)
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        for s in (self.ours, self.theirs):
            try:
                s.close()
            except OSError:
                pass


@pytest.fixture
def hals():
    made = []
    yield made
    for hal in made:
        hal.close()


def finishes(fn, limit_s: float):
    """*fn*'s result, run on a thread that must finish within *limit_s* (the old code hung)."""
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("value", fn()), daemon=True)
    thread.start()
    thread.join(limit_s)
    assert not thread.is_alive(), f"still running after {limit_s} s"
    return out["value"]


def keep_sending(hal, msg, period_s: float = 0.1, for_s: float = 3.0) -> None:
    def loop():
        end = time.monotonic() + for_s
        while time.monotonic() < end:
            try:
                hal.send(msg)
            except OSError:
                return
            time.sleep(period_s)

    threading.Thread(target=loop, daemon=True).start()


def run_with(hals, after_start, duration_s: float = 30.0, then=None):
    """``run`` against a HAL that acks everything and, after routine_start's ack, sends
    *after_start* in the same write (then *then*, every 0.1 s)."""

    def answer(hal, cmd):
        if cmd["name"] == "routine_start":
            if then is not None:
                keep_sending(hal, then)
            return [ack_for(cmd), *after_start]
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    try:
        return finishes(lambda: tool.cmd_run_zero_hold(link, duration_s), 10.0), hal
    finally:
        link.close()


def test_run_reads_every_state_so_a_burst_cannot_hide_a_latched_end(hals, capsys):
    """Round 1, M1: the routine is stopped (latched), someone releases, and the tool, stalled
    meanwhile, gets the running, stopped and teleop states in one burst. The stopped one decides."""
    code, _ = run_with(hals, [running(29.0)] * 3 + [stopped()] * 10 + [teleop()] * 10, then=teleop())
    err = capsys.readouterr().err
    assert code == 1, err
    assert "Stopped: owner gone: tool:2 (silent for 0.5 s)" in err and "planned end" not in err, err


def test_a_latched_end_before_any_state_showed_the_routine_still_counts(hals, capsys):
    """Stopped within one state period of starting, then released: no state ever showed the
    routine, and the Stopped states that came first say how it ended."""
    code, _ = run_with(hals, [stopped("stop from page:1")] * 3, then=teleop())
    err = capsys.readouterr().err
    assert code == 1 and "Stopped: stop from page:1" in err, err


def test_a_return_to_teleop_long_before_the_planned_end_is_not_the_planned_end(hals, capsys):
    """The HAL drops states a stalled client doesn't read: the tool may see the routine running
    with 29 s to go, then teleop. That isn't the planned end (exit 1)."""
    code, _ = run_with(hals, [running(29.0)] * 3, then=teleop())
    err = capsys.readouterr().err
    assert code == 1, err
    assert "29.0 s before its planned end" in err, err


def test_a_return_to_teleop_at_the_planned_end_is_exit_0(hals, capsys):
    code, _ = run_with(hals, [running(1.2), running(0.15)], then=teleop())
    assert code == 0
    assert "zero_hold: planned end" in capsys.readouterr().out


def test_run_gives_up_once_no_state_comes_and_the_time_limit_has_passed(hals, capsys, monkeypatch):
    """Round 1, m2: a frozen link (no state, the pipe still open) ends ``run`` with exit 1 once
    the routine's time limit has passed, saying no state came."""
    monkeypatch.setattr(tool, "GIVE_UP_S", 0.5)
    started = time.monotonic()
    code, _ = run_with(hals, [running(0.25, hold_s=0.3)], duration_s=0.3)
    err = capsys.readouterr().err
    assert code == 1, err
    assert "no state from the HAL" in err and "time limit has passed" in err, err
    assert time.monotonic() - started < 6.0


def test_timed_retries_once_on_no_baseline_yet_and_not_on_other_refusals(hals):
    refusals = {"release": ["no baseline yet (needs 250 ms of timed messages first)"],
                "routine_start": ["routines start only in teleop (mode stopped)"]}

    def answer(hal, cmd):
        queue = refusals.get(cmd["name"])
        if queue:
            return [ack_for(cmd, ok=False, reason=queue.pop(0))]
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    try:
        assert link.timed("release")["ok"]
        times = [t for t, c in hal.cmds if c["name"] == "release"]
        assert len(times) == 2 and times[1] - times[0] >= tool.BASELINE_WAIT_S, times
        ack = link.timed("routine_start", routine="zero_hold", args={"hold_s": 1.0}, limit_s=3.0)
        assert ack["ok"] is False and hal.names().count("routine_start") == 1
    finally:
        link.close()


@pytest.mark.parametrize("when", ["during the baseline wait", "before routine_start's ack"])
def test_ctrl_c_before_routine_start_is_answered_sends_nothing_more(hals, capsys, when, monkeypatch):
    """Round 1, m4: Ctrl-C before routine_start's ack sends nothing more (the tool's link
    closing ends its own routine, if it started). routine_stop then ended whoever's routine ran;
    since B5's follow-ups the HAL takes it only from the routine's owner."""

    def ctrl_c_in(delay_s: float) -> None:
        threading.Timer(delay_s, lambda: os.kill(os.getpid(), signal.SIGINT)).start()

    def answer(hal, cmd):
        if cmd["name"] == "routine_start":
            ctrl_c_in(0.05)
            time.sleep(0.3)  # the ack comes after the Ctrl-C
        return [ack_for(cmd)]

    # Baseline wait: raise KeyboardInterrupt in the tool thread instead of a HAL-thread Timer
    # (Timer slip under xdist load looked like a 35 s zero-hold timeout).
    if when == "during the baseline wait":
        real_sleep = time.sleep
        baseline_sleeps = [0]

        def sleep_interrupt(sec: float) -> None:
            # BASELINE_WAIT_S is 0.3 s; only the first one in timed() is the pre-release wait.
            if sec == tool.BASELINE_WAIT_S and baseline_sleeps[0] == 0:
                baseline_sleeps[0] += 1
                raise KeyboardInterrupt
            real_sleep(sec)

        monkeypatch.setattr(tool.time, "sleep", sleep_interrupt)

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    try:
        assert tool.cmd_run_zero_hold(link, 30.0) == 1
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        link.close()
    time.sleep(0.3)
    assert "routine_stop" not in hal.names(), hal.names()
    assert "before routine_start was answered" in capsys.readouterr().err


def test_ctrl_c_after_the_routine_ended_sends_no_routine_stop(hals, capsys):
    hal = ScriptedHal()
    hals.append(hal)
    link = hal.link()
    watch = tool.RoutineWatch()
    watch.started_rx, watch.running, watch.end = time.monotonic(), running(0.1), teleop()
    try:
        assert tool._ctrl_c(link, watch, 30.0) == 0
    finally:
        link.close()
    assert "routine_stop" not in hal.names()
    assert "after the routine ended: planned end" in capsys.readouterr().out


def test_ctrl_c_stops_waiting_for_the_ended_state_after_a_second(hals, capsys):
    """After Ctrl-C the tool ignores further Ctrl-Cs while it reports how the routine ended. If
    no state shows it stopped (someone released at once, so the states say teleop... and the
    watch takes that as the end), it says routine_stop ended it, within about a second."""

    def answer(hal, cmd):
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    watch = tool.RoutineWatch()
    link.watch(watch.feed)
    watch.started_rx, watch.running = time.monotonic(), running(20.0)
    try:
        started = time.monotonic()
        assert finishes(lambda: tool._ctrl_c(link, watch, 30.0), 3.0) == 1
        assert time.monotonic() - started < 2.0
    finally:
        link.close()
    assert hal.names() == ["routine_stop"]
    assert "routine_stop accepted; the routine ended, routine_stop from this tool" in capsys.readouterr().err


def fill_socket(sock) -> None:
    """Fill *sock*'s send buffer until not even a byte fits (a big send failing leaves room for a
    small one)."""
    for size in (4096, 256, 16, 1):
        try:
            while True:
                sock.send(b"x" * size, socket.MSG_DONTWAIT)
        except BlockingIOError:
            pass


def test_ctrl_c_on_a_stalled_socket_gives_up_and_close_returns(hals, capsys):
    """Round 1, m3: with the HAL not reading and the socket's buffer full, a blocked write held
    the send lock for good, so Ctrl-C's routine_stop and close() hung. Now each write has a
    deadline: routine_stop gives up within CTRL_C_ACK_S and close() returns."""
    hal = ScriptedHal(read=False)
    hals.append(hal)
    link = hal.link()
    fill_socket(hal.ours)
    time.sleep(0.3)  # a heartbeat or two blocked meanwhile
    fill_socket(hal.ours)
    watch = tool.RoutineWatch()
    watch.started_rx, watch.running = time.monotonic(), running(20.0)
    assert finishes(lambda: tool._ctrl_c(link, watch, 30.0), 3.0) == 1
    assert "no answer to routine_stop" in capsys.readouterr().err
    finishes(link.close, 3.0)


def test_ctrl_c_on_a_stopped_ssh_gives_up_and_close_kills_it(capsys):
    """The same through a process's stdin: ssh stopped (SIGSTOP) with its stdin pipe full."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        link = tool.Link.over_process(proc, "relay").start()
        fd = proc.stdin.fileno()
        try:
            while True:
                os.write(fd, b"x" * 65536)
        except BlockingIOError:
            pass
        os.kill(proc.pid, signal.SIGSTOP)
        watch = tool.RoutineWatch()
        watch.started_rx, watch.running = time.monotonic(), running(20.0)
        assert finishes(lambda: tool._ctrl_c(link, watch, 30.0), 3.0) == 1
        finishes(link.close, 4.0)
        assert proc.poll() is not None  # killed: a stopped ssh doesn't see its stdin close
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# --- B5's round-2 items, and the rules round 2 found no test deciding -----------------------------


def failed(reason: str = "bus owner failed: boom"):
    """A failed bus owner's state, which can still show our routine."""
    msg = running(28.0)
    msg["core"].update(mode="failed", failed=reason)
    return msg


def test_a_bus_owner_failing_mid_routine_ends_run_with_its_reason(hals, capsys):
    """Round 2, item 3: the failed owner's state still shows our routine. That is its end, not a
    routine still running (which waited out the time limit, then said "past its time limit")."""
    code, _ = run_with(hals, [running(29.0), failed()], then=failed())
    err = capsys.readouterr().err
    assert code == 1, err
    assert "zero_hold ended: failed: bus owner failed: boom" in err, err


@pytest.mark.parametrize("end_comes", [True, False])
def test_ctrl_c_refused_because_the_routine_just_ended_reports_that_end(hals, capsys, end_comes):
    """Round 2, item 1: Ctrl-C in the moment after the routine ended, before its state came. The
    HAL refuses routine_stop ("no routine running"), and the tool waits for the state and reports
    the end (here the planned one: exit 0), not the refusal. With no such state, the refusal."""

    def answer(hal, cmd):
        if cmd["name"] == "routine_stop":
            if end_comes:
                threading.Timer(0.2, lambda: hal.send(teleop())).start()
            return [ack_for(cmd, ok=False, reason="no routine running (mode teleop)")]
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    watch = tool.RoutineWatch()
    link.watch(watch.feed)
    watch.started_rx, watch.running = time.monotonic(), running(0.1)
    try:
        code = finishes(lambda: tool._ctrl_c(link, watch, 30.0), 3.0)
    finally:
        link.close()
    out = capsys.readouterr()
    assert hal.names() == ["routine_stop"]
    if end_comes:
        assert code == 0, out
        assert "Ctrl-C after the routine ended: planned end" in out.out, out
    else:
        assert code == 1, out
        assert "routine_stop refused: no routine running (mode teleop)" in out.err, out


@pytest.mark.parametrize("duration_s, planned", [(30.0, False), (0.3, True)])
def test_with_no_state_showing_the_routine_its_duration_decides_the_planned_end(
    hals, capsys, duration_s, planned
):
    """Round 2, item 5: no state ever showed the routine, then teleop. With no time left to read,
    the duration itself must be within PLANNED_END_SLACK_S for that to be the planned end."""
    code, _ = run_with(hals, [], duration_s=duration_s, then=teleop())
    out = capsys.readouterr()
    if planned:
        assert code == 0 and "zero_hold: planned end" in out.out, out
    else:
        assert code == 1 and "30.0 s before its planned end" in out.err, out


def test_a_stale_teleop_state_right_after_the_ack_is_not_the_end(hals, capsys):
    """Round 2, item 5: a state built just before the routine started can follow its ack. It is
    skipped, so the routine's later states, and its planned end, decide."""
    code, _ = run_with(hals, [teleop(), running(29.0), running(0.1)], then=teleop())
    assert code == 0, capsys.readouterr()


def test_until_the_routine_shows_a_teleop_state_counts_only_a_second_after_the_ack(hals, capsys):
    """Round 2, item 5: with only teleop states after the ack, the first one a second on is the
    end, not an earlier one and not one much later."""
    acked = {}

    def answer(hal, cmd):
        if cmd["name"] == "routine_start":
            acked["at"] = time.monotonic()
            keep_sending(hal, teleop(), period_s=0.05)
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    try:
        code = finishes(lambda: tool.cmd_run_zero_hold(link, 30.0), 10.0)
        took = time.monotonic() - acked["at"]
    finally:
        link.close()
    assert code == 1, capsys.readouterr()
    assert 1.0 <= took <= 1.5, took


def test_run_says_so_and_exits_1_when_the_connection_closes_mid_routine(hals, capsys):
    """Round 2, item 5: ``_follow``'s closed-link exit."""

    def answer(hal, cmd):
        if cmd["name"] == "routine_start":
            threading.Timer(0.3, lambda: hal.theirs.shutdown(socket.SHUT_RDWR)).start()
            return [ack_for(cmd), running(29.0)]
        return [ack_for(cmd)]

    hal = ScriptedHal(answer)
    hals.append(hal)
    link = hal.link()
    try:
        code = finishes(lambda: tool.cmd_run_zero_hold(link, 30.0), 5.0)
    finally:
        link.close()
    err = capsys.readouterr().err
    assert code == 1, err
    assert "run: the connection closed" in err, err


def test_a_message_cut_part_way_raises():
    """Round 2, item 5: a write that stalls after part of a message went out would break the line
    protocol, so it raises (the link then counts as closed); one where none went returns False."""
    a, b = socket.socketpair()
    try:
        a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        a.setblocking(False)
        write = tool.deadline_writer(a.send, lambda t: select.select([], [a], [], t))
        with pytest.raises(OSError, match="part-way"):
            write(b"x" * (4 * 1024 * 1024), time.monotonic() + 0.3)
        assert write(b"y" * 64, time.monotonic() + 0.1) is False  # full now: nothing goes
    finally:
        a.close()
        b.close()
