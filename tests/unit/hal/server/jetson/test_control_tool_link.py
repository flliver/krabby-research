"""The SSH tool against the HAL (P2 B5): ``python -m firmware.stm.control_tool`` as a process of
its own, through a relay that stands in for ssh (``fake_ssh.py``: the tool's ``KRABBY_CONTROL_SSH``
swaps the ssh command for it; it runs ``control_tool relay`` as a process, no shell), to the HAL's
control socket, on B2's in-process rig as in ``test_control_commanders.py``, whose helpers these
tests use. Bounds are timed from the HAL's own stamps.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("aiortc")
pytest.importorskip("av")

from firmware.stm import control_tool as tool  # noqa: E402
from tests.unit.firmware.stm.run_log_helpers import repo_env  # noqa: E402
from tests.unit.firmware.stm.test_stop_check import load_stop_check  # noqa: E402
from tests.unit.hal.server.jetson.test_control_commanders import (  # noqa: E402,F401  (fixtures included)
    BOUND_S,
    WINDOW_S,
    ends_within,
    event,
    events,
    gone_event,
    open_hal,
    opened,
    portal,
    routine_owner,
    socket_path,
    status,
    wait_until,
)
from tests.unit.hal.server.jetson.test_control_core_hal import REPO_ROOT, is_zero, stream_end  # noqa: E402

FAKE_SSH = Path(__file__).with_name("fake_ssh.py")
# The tool, with a time limit of its own (60 s): as ``python -m firmware.stm.control_tool``.
LAUNCH = (
    "import os, runpy, sys, threading\n"
    "t = threading.Timer(60.0, lambda: os._exit(3)); t.daemon = True; t.start()\n"
    "sys.argv = ['control_tool'] + sys.argv[1:]\n"
    "runpy.run_module('firmware.stm.control_tool', run_name='__main__', alter_sys=True)\n"
)
REDRAW = "\x1b[H\x1b[J"
HOST = "bench-orin"


class ToolProc:
    """A tool process, through the fake ssh unless given ``--local``."""

    _n = 0

    def __init__(
        self, tmp_path: Path, *args: str, socket: bool = True, own_group: bool = False, extra_env: dict | None = None
    ) -> None:
        ToolProc._n += 1
        self.pidfile = tmp_path / f"fake-ssh-{ToolProc._n}.pid"
        self.ssh_log = tmp_path / f"fake-ssh-{ToolProc._n}.json"
        env = repo_env()
        env.update(
            {
                tool.SSH_ENV: f"{sys.executable} {FAKE_SSH}",
                "FAKE_SSH_REPO": str(REPO_ROOT),
                "FAKE_SSH_PIDFILE": str(self.pidfile),
                "FAKE_SSH_LOG": str(self.ssh_log),
                **(extra_env or {}),
            }
        )
        extra = ["--socket", str(socket_path(tmp_path))] if socket else []
        self.proc = subprocess.Popen(
            [sys.executable, "-c", LAUNCH, *args, *extra],
            cwd=REPO_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=own_group,  # a group of its own, as a terminal's foreground job
        )
        self.chunks: list[str] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.chunks.append(line)

    def output(self) -> str:
        return "".join(self.chunks)

    def ssh_pid(self) -> int:
        return int(wait_until(lambda: self.pidfile.exists() and self.pidfile.read_text() or None, 5.0))

    def wait(self, timeout_s: float = 20.0) -> int:
        try:
            code = self.proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            raise AssertionError("the tool didn't exit:\n" + self.output())
        self._reader.join(2.0)
        return code

    def kill(self) -> None:
        if self.pidfile.exists():
            try:
                pid = int(self.pidfile.read_text())
                os.kill(pid, signal.SIGCONT)
                os.kill(pid, signal.SIGKILL)
            except (OSError, ValueError):
                pass
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGCONT)
            self.proc.kill()
            self.proc.wait(5)


def open_tool(opened, tmp_path: Path, *args: str, **kwargs) -> ToolProc:
    t = ToolProc(tmp_path, *args, **kwargs)
    opened[2].append(t)
    return t


def run_tool(opened, tmp_path: Path, *args: str, timeout_s: float = 20.0, **kwargs) -> tuple[int, str]:
    t = open_tool(opened, tmp_path, *args, **kwargs)
    code = t.wait(timeout_s)
    return code, t.output()


def via(*args: str) -> tuple[str, ...]:
    return (*args, "--host", HOST)


def commands(hal) -> list[str]:
    """The commands that reached the bus owner (a closed connection's owner_gone is not one)."""
    return [e["name"] for e in events(hal, "cmd") if e["name"] != "owner_gone"]


def settled(hal) -> None:
    wait_until(lambda: status(hal)["confirmed_off"]["state"] in ("nothing_sent", "confirmed"), 5.0, hal.tail)


def released(hal, opened, tmp_path) -> None:
    settled(hal)
    code, out = run_tool(opened, tmp_path, *via("release"))
    assert code == 0, out
    assert status(hal)["mode"] == "teleop"


def start_run(hal, opened, tmp_path, duration: float = 30.0) -> tuple[ToolProc, str]:
    released(hal, opened, tmp_path)
    t = open_tool(opened, tmp_path, *via("run", "zero-hold", "--duration", str(duration)))
    owner = wait_until(
        lambda: (status(hal)["routine"] or {}).get("owner"), 5.0, lambda: hal.tail() + "\n" + t.output()
    )
    assert owner.startswith("tool:")
    time.sleep(0.3)  # zero-hold streaming
    return t, owner


# --- the stand-in for ssh ---------------------------------------------------------------------


def test_the_tool_runs_the_relay_through_the_ssh_command(tmp_path, portal, opened):
    open_hal(opened, tmp_path, portal)
    t = open_tool(opened, tmp_path, *via("status", "--remote-checkout", "/some/checkout", "--remote-python", "/some/py"))
    assert t.wait() == 0, t.output()
    argv = json.loads(t.ssh_log.read_text())
    assert len(argv) == 2 and argv[0] == HOST, argv  # the swapped command replaces ``ssh -T -o BatchMode=yes``
    assert argv[-1].startswith("cd /some/checkout && exec /some/py -m firmware.stm.control_tool relay --socket ")
    assert argv[-1].endswith(str(socket_path(tmp_path)))


# --- status, log, watch -----------------------------------------------------------------------


def test_status_and_log_through_the_relay(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal, layout="six")
    code, out = run_tool(opened, tmp_path, *via("status"))
    assert code == 0, out
    assert "mode: stopped" in out and "routine: none" in out and "confirmed-off:" in out
    assert [n for n in range(1, 7) if re.search(rf"^\s*leg {n} ", out, re.M)] == [1, 2, 3, 4, 5, 6], out
    assert "log: up" in out
    code, out = run_tool(opened, tmp_path, *via("log"))
    assert code == 0 and out.strip() == str(hal.run().dir), out


def test_watch_shows_every_board_with_a_fault_a_frozen_board_and_a_reboot(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal, layout="six")
    t = open_tool(opened, tmp_path, *via("watch"))

    def frames() -> list[str]:
        return t.output().split(REDRAW)[1:]

    def full(text: str) -> bool:
        return all(re.search(rf"^\s*leg {n} .*\bok\b", text, re.M) for n in range(1, 7))

    wait_until(lambda: any(full(f) for f in frames()), 5.0, lambda: t.output()[-1500:])
    hal.call("inject", what="sensor_error", node=1)
    hal.call("inject", what="freeze", node=2)
    hal.call("inject", what="reboot", node=3)

    def row(text: str, n: int) -> str:
        found = re.search(rf"^\s*leg {n} .*$", text, re.M)
        return found.group(0) if found else ""

    def shown(text: str) -> bool:
        return (
            "SENSOR_ERROR" in row(text, 1)
            and re.search(r"STALE \d+\.\ds", row(text, 2)) is not None
            and "REBOOTED" in row(text, 3)
        )

    wait_until(lambda: any(shown(f) for f in frames()), 8.0, lambda: t.output()[-2500:])
    frame = next(f for f in reversed(frames()) if shown(f))
    for n in (4, 5, 6):
        assert re.search(r"\bok\b", row(frame, n)), row(frame, n)
    # The frozen board's age grows from one frame to the next.
    def ages() -> list[float]:
        return [float(m.group(1)) for f in frames() if (m := re.search(r"STALE (\d+\.\d)s", row(f, 2)))]

    wait_until(lambda: len(set(ages())) >= 3, 5.0, lambda: str(ages()))
    assert ages()[-1] > ages()[0], ages()

    t.proc.send_signal(signal.SIGINT)  # watch owns nothing: Ctrl-C just ends it
    assert t.wait() == 0, t.output()
    sent = commands(hal)
    assert not sent, f"watch sent commands to the bus owner: {sent}"
    assert status(hal)["mode"] == "stopped"


# --- stop, release, run -----------------------------------------------------------------------


def test_release_is_accepted_on_its_first_try_straight_after_connecting(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    settled(hal)
    code, out = run_tool(opened, tmp_path, *via("release"))
    assert code == 0 and "release: ok" in out, out
    assert status(hal)["mode"] == "teleop"
    assert not events(hal, "cmd_refused"), events(hal, "cmd_refused")
    assert commands(hal) == ["release"]


def test_release_through_a_slow_ssh_is_still_accepted_on_its_first_try(tmp_path, portal, opened):
    """ssh takes a second to connect: hello, the heartbeats and the state command wait in the pipe
    and reach the HAL at once. The tool's wait counts from the state's ack, so the release still
    comes 0.3 s after the HAL's first timed message (a wait from the tool's own start wouldn't)."""
    hal = open_hal(opened, tmp_path, portal)
    settled(hal)
    t = open_tool(opened, tmp_path, *via("release"), extra_env={"FAKE_SSH_DELAY_S": "1.0"})
    assert t.wait() == 0 and "release: ok" in t.output(), t.output()
    assert not events(hal, "cmd_refused"), events(hal, "cmd_refused")
    assert commands(hal) == ["release"]


def test_stop_and_a_refusal_through_the_relay(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    released(hal, opened, tmp_path)
    code, out = run_tool(opened, tmp_path, *via("stop"))
    assert code == 0 and "stop: ok" in out, out
    assert status(hal)["mode"] == "stopped"
    # A routine can only start in teleop: the refusal's reason is shown as it came, exit 1.
    code, out = run_tool(opened, tmp_path, *via("run", "zero-hold", "--duration", "2"))
    assert code == 1, out
    assert "routines start only in teleop (mode stopped)" in out, out
    assert status(hal)["mode"] == "stopped"


def test_run_zero_hold_ends_at_its_planned_end_with_exit_0(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    released(hal, opened, tmp_path)
    started = time.monotonic()
    code, out = run_tool(opened, tmp_path, *via("run", "zero-hold", "--duration", "2"), timeout_s=30.0)
    took = time.monotonic() - started
    assert code == 0, out
    assert 1.9 <= took <= 6.0, took
    assert "left" in out, out  # the time left, as it runs
    start = event(hal, "routine_start")
    assert start["name"] == "zero_hold" and start["args"] == {"hold_s": 2.0} and start["limit_s"] == 4.0
    end = event(hal, "routine_end")
    assert end["reason"] == "planned end" and end["latched"] is False
    assert status(hal)["mode"] == "teleop"
    assert not events(hal, "cmd_refused"), events(hal, "cmd_refused")


def test_run_local_says_there_is_no_link_watch(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    released(hal, opened, tmp_path)
    code, out = run_tool(
        opened, tmp_path, "run", "zero-hold", "--duration", "1", "--local", "--socket", str(socket_path(tmp_path)),
        socket=False, timeout_s=30.0,
    )
    assert code == 0, out
    assert out.splitlines()[0] == "local: no link watch, ends at its time limit", out
    assert event(hal, "owner", what="hello")["info"]["via"] == "local"


def test_a_run_a_relay_started_says_it_came_through_the_relay(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    code, out = run_tool(opened, tmp_path, *via("status"))
    assert code == 0, out
    info = event(hal, "owner", what="hello")["info"]
    assert info["via"] == "relay" and info["pid"] and "host" in info


# --- the link cases, through the relay --------------------------------------------------------


def test_the_tool_killed_ends_its_routine_within_40_ms_of_the_socket_closing(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    t, owner = start_run(hal, opened, tmp_path)
    at = time.monotonic()
    t.proc.kill()
    gone = gone_event(hal, owner)
    assert gone["reason"] == "socket closed", gone
    assert 0.0 <= gone["arrival"] - at <= 0.5
    ends_within(hal, owner, gone["arrival"], BOUND_S)
    assert t.wait() == -signal.SIGKILL
    check_stop_check(hal, owner)


def test_the_tool_stopped_ends_its_routine_within_the_window_plus_40_ms(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    t, owner = start_run(hal, opened, tmp_path)
    t.proc.send_signal(signal.SIGSTOP)
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("silent"), gone
    live = event(hal, "liveness", owner=owner)
    assert gone["arrival"] == pytest.approx(live["last_on_time"] + WINDOW_S, abs=1e-6)
    ends_within(hal, owner, gone["arrival"], BOUND_S)
    check_stop_check(hal, owner)


def test_the_relays_ssh_client_stopped_ends_its_routine_within_the_window_plus_40_ms(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    t, owner = start_run(hal, opened, tmp_path)
    os.kill(t.ssh_pid(), signal.SIGSTOP)
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("silent"), gone
    live = event(hal, "liveness", owner=owner)
    assert gone["arrival"] == pytest.approx(live["last_on_time"] + WINDOW_S, abs=1e-6)
    ends_within(hal, owner, gone["arrival"], BOUND_S)
    check_stop_check(hal, owner)


def check_stop_check(hal, owner: str) -> None:
    """``stop_check report`` on this recorded run gives the figures the test just checked."""
    stop_check = load_stop_check()
    (report,) = [r for r in stop_check.report(hal.cap_path, hal.run().dir) if owner in r.cause]
    assert report.passed, report
    stop = next(e for e in events(hal, "stop") if owner in e["reason"])
    assert report.stamp == stop["arrival"]
    assert 0.0 <= report.elapsed_s <= BOUND_S and report.last_is_zero
    assert report.bound_s == pytest.approx(BOUND_S)


# --- Ctrl-C during run ------------------------------------------------------------------------


def test_ctrl_c_during_run_sends_routine_stop_and_exits_1_with_the_reason(tmp_path, portal, opened):
    """A terminal's Ctrl-C goes to its whole foreground group: twice here, 30 ms apart. ssh runs
    in a session of its own, so it outlives them and carries routine_stop; the second Ctrl-C
    doesn't cut the tool short."""
    hal = open_hal(opened, tmp_path, portal)
    released(hal, opened, tmp_path)
    t = open_tool(opened, tmp_path, *via("run", "zero-hold", "--duration", "30"), own_group=True)
    owner = wait_until(lambda: (status(hal)["routine"] or {}).get("owner"), 5.0, lambda: hal.tail() + t.output())
    time.sleep(0.3)
    at = time.monotonic()
    os.killpg(t.proc.pid, signal.SIGINT)
    time.sleep(0.03)
    os.killpg(t.proc.pid, signal.SIGINT)
    code = t.wait(5.0)
    assert time.monotonic() - at < 3.0
    assert code == 1, t.output()
    stop = event(hal, "stop")
    assert f"routine_stop from {owner}" in stop["reason"], stop
    assert "routine_stop accepted; the routine ended, Stopped: routine_stop from" in t.output(), t.output()
    assert status(hal)["mode"] == "stopped" and "routine_stop" in status(hal)["latch"]["reason"]
    time.sleep(0.7)
    end = stream_end(hal.duty_rows(), stop["arrival"] - 0.2, stop["arrival"])
    assert end.mono <= stop["arrival"] + BOUND_S and is_zero(end)
    check_stop_check(hal, owner)


def test_run_that_ends_any_other_way_prints_the_reason_and_exits_1(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    t, owner = start_run(hal, opened, tmp_path)
    code, out = run_tool(opened, tmp_path, *via("stop"))  # another commander's STOP
    assert code == 0, out
    assert t.wait(5.0) == 1, t.output()
    reason = status(hal)["latch"]["reason"]
    assert reason in t.output() and "planned end" not in t.output(), t.output()
