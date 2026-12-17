"""The SSH tool's own parts (P2 B5): the relay's byte pipe, the ssh command line, the usage
errors that must send nothing, and what ``status`` and ``watch`` print for a given state.
The tool against a live HAL is ``tests/unit/hal/server/jetson/test_control_tool_link.py``."""

from __future__ import annotations

import ast
import copy
import os
import shutil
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


def test_ctrl_c_stops_waiting_for_the_ended_state_after_a_second():
    """After Ctrl-C the tool ignores further Ctrl-Cs while it reports how the routine ended. If
    no state shows it stopped (someone released in the meantime, so the states say teleop), it
    gives up within about a second instead of hanging."""

    class Teleop:
        seq = 0

        def request(self, name, timeout=5.0, **fields):
            return {"ok": True, "_rx": time.monotonic()}

        def wait_state(self, after_seq, timeout):
            time.sleep(0.05)
            self.seq += 1
            return self.seq, {"core": {"mode": "teleop", "routine": None}}, time.monotonic()

    started = time.monotonic()
    assert tool._ctrl_c(Teleop()) == 1
    assert time.monotonic() - started < 2.0
