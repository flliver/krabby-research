"""The two commanders (P2 B4b): the local page over WebRTC and the tool's Unix socket, wired to
B4a's bus owner, judged by P2's stop bounds.

The HAL runs as its own process on B2's in-process rig (``control_core_child.py``) and dials a
real local portal relay on loopback (``teleop.portal``, in this process). Scripted pages
(``page_client.py``: aiortc, as the local page's ``teleop_session.js``) connect through the
relay's ``/ws/browser``; scripted tools (``socket_client_child.py``) are processes of their own,
so they can be killed and stopped. Bounds are timed from the HAL's own stamps (the run log's
``owner`` and ``stop`` events); the stream's end is read from the child's independent capture.
``CLOCK_MONOTONIC`` is one clock across processes on Linux.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("aiortc")
pytest.importorskip("av")

from aiohttp import web  # noqa: E402

from firmware.stm import control_msgs as msgs  # noqa: E402
from teleop.portal.ice_config import BrowserIceConfig  # noqa: E402
from teleop.portal.relay import create_portal_app  # noqa: E402
from teleop.portal.settings import PortalAuthSettings  # noqa: E402
from tests.unit.hal.server.jetson.page_client import PageClient, stick  # noqa: E402
from tests.unit.hal.server.jetson.test_control_core_hal import (  # noqa: E402
    REPO_ROOT,
    Child,
    is_zero,
    stream_end,
)

BOUND_S = 0.040  # P2's stop bound: two 20 ms ticks
WINDOW_S = 0.5  # decision 3's liveness window
BASELINE_S = 0.4  # the 250 ms freshness baseline release and routine_start need, with margin


class Portal:
    """The local portal's relay on an ephemeral loopback port, on a loop of its own."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="portal", daemon=True)
        self._thread.start()
        self.port = asyncio.run_coroutine_threadsafe(self._start(), self.loop).result(10.0)

    async def _start(self) -> int:
        app = create_portal_app(
            browser_ice=BrowserIceConfig(stun_turn_servers=[]),
            portal_auth_settings=PortalAuthSettings(http_token=None),
        )
        # A robot socket still waiting for a browser never ends on its own: don't wait it out.
        self._runner = web.AppRunner(app, shutdown_timeout=0.5)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        return site._server.sockets[0].getsockname()[1]

    @property
    def robot_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws/robot"

    @property
    def browser_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws/browser"

    def close(self) -> None:
        try:
            asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self.loop).result(5.0)
        except concurrent.futures.TimeoutError:  # not the builtin one before 3.11
            pass  # the loop's thread is a daemon
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5.0)


@pytest.fixture
def portal():
    p = Portal()
    yield p
    p.close()


_SOCKETS: dict[str, Path] = {}


def socket_path(tmp_path: Path) -> Path:
    """A short path for the test's control socket (a Unix socket path is at most 107 bytes,
    and pytest's tmp_path can be longer); the ``opened`` fixture removes it."""
    key = str(tmp_path)
    if key not in _SOCKETS:
        _SOCKETS[key] = Path(tempfile.gettempdir()) / f"kcs-{os.getpid()}-{len(_SOCKETS)}.sock"
    return _SOCKETS[key]


def hal_child(tmp_path: Path, portal: Portal, *, control_core: bool = True, **kwargs) -> Child:
    args = ["--control-source", "portal", "--teleop-ip", portal.robot_url, "--stm", "--stm-max-duty", "0.3"]
    if control_core:
        args.append("--control-core")
    # CC_COMMISSION: SAVEd boards and a calibration file, so the sticks aren't masked (P3a A4).
    env = {"CC_LOCAL_ICE": "1", "CC_COMMISSION": "1", "KRABBY_CONTROL_SOCKET": str(socket_path(tmp_path))}
    env.update(kwargs.pop("extra_env", {}))
    return Child(tmp_path, hal_args=args, extra_env=env, **kwargs).ready()


class Tool:
    """``socket_client_child.py``: a scripted tool on the HAL's control socket."""

    def __init__(self, path: Path, *, heartbeat: bool = True) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("socket_client_child.py")), str(REPO_ROOT), str(path)],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
                "KCS_HEARTBEAT": "1" if heartbeat else "0",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.lines: list[str] = []
        self.sent: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        ready = self.heartbeats if heartbeat else lambda: any(l.startswith("CONNECTED ") for l in list(self.lines))
        wait_until(ready, 10.0, lambda: "\n".join(self.lines))

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            self.lines.append(line)
            if line.startswith("SENT "):
                self.sent.put(json.loads(line[5:]))

    def request(self, op: str, **fields) -> None:
        self.proc.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self.proc.stdin.flush()

    def cmd(self, name: str, **fields) -> dict:
        """Send one command; returns ``{"id", "name", "mono"}`` once it is on the socket."""
        self.request("cmd", name=name, **fields)
        return self.sent.get(timeout=5.0)

    def messages(self, kind: str | None = None) -> list[tuple[float, dict]]:
        out = []
        for line in list(self.lines):
            if line.startswith("RECV "):
                _, mono, text = line.split(" ", 2)
                msg = json.loads(text)
                if kind is None or msg.get("type") == kind:
                    out.append((float(mono), msg))
        return out

    def ack(self, cmd_id: str, timeout_s: float = 3.0) -> dict:
        found = wait_until(
            lambda: next((m for _, m in self.messages("ack") if m.get("id") == cmd_id), None),
            timeout_s,
            lambda: "\n".join(self.lines[-20:]),
        )
        return found

    def heartbeats(self) -> list[tuple[float, float]]:
        return [(float(a), float(b)) for a, b in (l.split()[1:] for l in list(self.lines) if l.startswith("HB "))]

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGCONT)
            self.proc.kill()
            self.proc.wait(5)


@pytest.fixture
def opened(tmp_path):
    """Closes every page, tool and HAL child a test opened, pages first."""
    pages: list[PageClient] = []
    hals: list[Child] = []
    tools: list[Tool] = []
    yield pages, hals, tools
    for page in pages:
        page.close()
    for tool in tools:
        tool.kill()
    for hal in hals:
        hal.kill()
    path = _SOCKETS.pop(str(tmp_path), None)
    if path is not None and path.exists():
        path.unlink()


def open_page(opened, portal: Portal) -> PageClient:
    page = PageClient(portal.browser_url)
    opened[0].append(page)
    return page


def open_hal(opened, tmp_path: Path, portal: Portal, **kwargs) -> Child:
    hal = hal_child(tmp_path, portal, **kwargs)
    opened[1].append(hal)
    return hal


def open_tool(opened, tmp_path: Path, **kwargs) -> Tool:
    tool = Tool(socket_path(tmp_path), **kwargs)
    opened[2].append(tool)
    return tool


def wait_until(predicate, timeout_s: float = 5.0, why=lambda: ""):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError(f"condition not met within {timeout_s} s\n{why()}")


def events(hal: Child, kind: str, **match) -> list[dict]:
    return [
        e for e in hal.run().events() if e.get("kind") == kind and all(e.get(k) == v for k, v in match.items())
    ]


def event(hal: Child, kind: str, timeout_s: float = 3.0, **match) -> dict:
    return wait_until(lambda: (events(hal, kind, **match) or [None])[-1], timeout_s, hal.tail)


def status(hal: Child) -> dict:
    return hal.call("status")["status"]


def routine_owner(hal: Child) -> str:
    routine = status(hal)["routine"]
    assert routine is not None, status(hal)
    return routine["owner"]


def page_starts_zero_hold(page: PageClient, hold_s: float = 30.0, limit_s: float = 60.0) -> None:
    """The page streams control frames, releases and starts zero-hold, as the panel will."""
    page.sending = True
    time.sleep(BASELINE_S)
    ack = page.ack(page.cmd("release"))
    assert ack["ok"], ack
    ack = page.ack(page.cmd("routine_start", routine="zero_hold", args={"hold_s": hold_s}, limit_s=limit_s))
    assert ack["ok"], ack
    time.sleep(0.3)  # zero-hold streaming


def tool_starts_zero_hold(tool: Tool, hold_s: float = 30.0, limit_s: float = 60.0) -> None:
    time.sleep(BASELINE_S)
    ack = tool.ack(tool.cmd("release")["id"])
    assert ack["ok"], ack
    ack = tool.ack(tool.cmd("routine_start", routine="zero_hold", args={"hold_s": hold_s}, limit_s=limit_s)["id"])
    assert ack["ok"], ack
    time.sleep(0.3)


def ends_within(hal: Child, owner: str, stamp: float, bound_s: float) -> None:
    """The routine's stream ended within *bound_s* of the HAL's *stamp* and not before it, with
    its zero last; the HAL logged sending that zero within the bound too; and confirmed-off
    follows within the confirm window."""
    stop = wait_until(lambda: next((e for e in events(hal, "stop") if owner in e["reason"]), None), 3.0, hal.tail)
    assert stop["sent"] - stamp <= bound_s, (stop["sent"] - stamp, stop)
    time.sleep(0.7)
    end = stream_end(hal.duty_rows(), stamp - 0.2, stamp)
    assert end.mono <= stamp + bound_s, (end.mono - stamp, stop)
    assert is_zero(end)
    assert status(hal)["mode"] == "stopped"
    wait_until(lambda: status(hal)["confirmed_off"]["state"] == "confirmed", 1.0, lambda: str(status(hal)))


def gone_event(hal: Child, owner: str) -> dict:
    return event(hal, "owner", owner=owner, what="gone")


# --- the premise -----------------------------------------------------------------------------


def test_premise_a_scripted_page_reaches_the_hal_through_the_portal(tmp_path, portal, opened):
    """aiortc peers connect on this host's own interfaces, through the real relay: if this
    fails in CI, the page cases can't run there (stop and tell Nick; don't fake the transport).
    Telemetry is main's: every message is ``json.dumps`` of main's payload, unchanged."""
    from teleop.edge.telemetry import build_telemetry_payload
    import numpy as np

    open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    wait_until(lambda: len(page.messages("telemetry")) >= 5, 5.0)
    keys = set(
        build_telemetry_payload(
            timestamp_ns=0, base_quat_w=np.array([1.0, 0, 0, 0]), base_ang_vel_b=np.zeros(3), base_lin_vel_b=np.zeros(3)
        )
    )
    for _, text in page.received:
        msg = json.loads(text)
        if msg.get("type") == "telemetry":
            assert text == json.dumps(msg) and set(msg) == keys


# --- STOP from each commander ----------------------------------------------------------------


def test_stop_from_the_page_and_the_tool(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    tool = open_tool(opened, tmp_path)
    page_starts_zero_hold(page)
    owner = routine_owner(hal)
    assert owner.startswith("page:")
    ack = page.ack(page.cmd("stop", sent_ms=None))  # STOP is never gated
    assert ack["ok"], ack
    stop = event(hal, "stop", source=owner)
    time.sleep(0.7)
    end = stream_end(hal.duty_rows(), stop["arrival"] - 0.2, stop["arrival"])
    assert end.mono <= stop["arrival"] + BOUND_S and is_zero(end)
    assert stop["sent"] - stop["arrival"] <= BOUND_S, stop

    tool_starts_zero_hold(tool)
    owner = routine_owner(hal)
    assert owner.startswith("tool:")
    ack = tool.ack(tool.cmd("stop", sent_ms=None)["id"])
    assert ack["ok"], ack
    stop = event(hal, "stop", source=owner)
    time.sleep(0.7)
    end = stream_end(hal.duty_rows(), stop["arrival"] - 0.2, stop["arrival"])
    assert end.mono <= stop["arrival"] + BOUND_S and is_zero(end)
    assert stop["sent"] - stop["arrival"] <= BOUND_S, stop


# --- the page gone: within 40 ms of the HAL's stamp ------------------------------------------


@pytest.mark.parametrize(
    "how, reasons",
    [
        ("page closed", {"channel closed", "peer closed", "signalling closed"}),
        ("channel closed", {"channel closed"}),
        ("second offer", {"new offer"}),
        ("signalling closed", {"signalling closed"}),
    ],
)
def test_page_gone_ends_its_routine(tmp_path, portal, opened, how, reasons):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page_starts_zero_hold(page)
    owner = routine_owner(hal)
    if how == "page closed":
        at = page.close_pc()
        page.close_ws()
    elif how == "channel closed":
        at = page.close_channel()
    elif how == "second offer":
        at = page.reoffer()
    else:
        at = page.close_ws()
    gone = gone_event(hal, owner)
    assert gone["reason"] in reasons, gone
    assert 0.0 <= gone["arrival"] - at <= 0.5, gone["arrival"] - at  # the HAL saw this trigger
    ends_within(hal, owner, gone["arrival"], BOUND_S)
    if how == "second offer":
        assert routine_owner_or_none(hal) is None
        assert page.messages("telemetry")[-1][0] > at, "the new session works"


def routine_owner_or_none(hal: Child):
    routine = status(hal)["routine"]
    return None if routine is None else routine["owner"]


# --- silent or late: within the window + 40 ms of the last on-time frame ---------------------


def test_page_silent_with_its_channel_open(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page_starts_zero_hold(page)
    owner = routine_owner(hal)
    page.sending = False
    last_sent, _ = page.last_sent()
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("silent"), gone
    live = event(hal, "liveness", owner=owner)
    assert 0.0 <= live["last_on_time"] - last_sent <= 0.1, live
    assert gone["arrival"] == pytest.approx(live["last_on_time"] + WINDOW_S, abs=1e-6)
    ends_within(hal, owner, gone["arrival"], BOUND_S)
    assert page.control.readyState == "open"


def test_page_late_but_steady(tmp_path, portal, opened):
    """Send times step 0.6 s back mid-routine while frames keep coming at 50 Hz."""
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page_starts_zero_hold(page)
    owner = routine_owner(hal)
    before = len(page.sent)
    page.shift_ms = 600.0
    last_on_time_sent = page.sent[before - 1][0] if len(page.sent) >= before else None
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("late"), gone
    live = event(hal, "liveness", owner=owner)
    assert live["last_on_time"] <= gone["arrival"] - WINDOW_S + 1e-6
    assert last_on_time_sent is not None and live["last_on_time"] - last_on_time_sent <= 0.1, live
    late_frames = [s for s, _ in page.sent[before:] if s < gone["arrival"]]
    assert len(late_frames) >= 15, "the page kept sending through the window"
    ends_within(hal, owner, gone["arrival"], BOUND_S)


def test_socket_client_stopped(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    tool = open_tool(opened, tmp_path)
    tool_starts_zero_hold(tool)
    owner = routine_owner(hal)
    tool.proc.send_signal(signal.SIGSTOP)
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("silent"), gone
    last_hb = tool.heartbeats()[-1][0]  # its stdout as it was when it stopped
    live = event(hal, "liveness", owner=owner)
    # The last heartbeat the HAL got is the last one printed, or one more if the tool stopped
    # between sending it and printing it.
    assert 0.0 <= live["last_on_time"] - last_hb <= 2 * msgs.HEARTBEAT_PERIOD_S, live
    ends_within(hal, owner, gone["arrival"], BOUND_S)


def test_socket_client_late_but_steady(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    tool = open_tool(opened, tmp_path)
    tool_starts_zero_hold(tool)
    owner = routine_owner(hal)
    before = len(tool.heartbeats())
    tool.request("shift", ms=600.0)
    gone = gone_event(hal, owner)
    assert gone["reason"].startswith("late"), gone
    late = [a for a, _ in tool.heartbeats()[before:] if a < gone["arrival"]]
    assert len(late) >= 3, "the tool kept heartbeating through the window"
    ends_within(hal, owner, gone["arrival"], BOUND_S)


def test_socket_client_killed(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    tool = open_tool(opened, tmp_path)
    tool_starts_zero_hold(tool)
    owner = routine_owner(hal)
    at = time.monotonic()
    tool.proc.kill()
    gone = gone_event(hal, owner)
    assert gone["reason"] == "socket closed", gone
    assert 0.0 <= gone["arrival"] - at <= 0.5
    ends_within(hal, owner, gone["arrival"], BOUND_S)


# --- freshness drift --------------------------------------------------------------------------


def _drive(page: PageClient) -> None:
    """Released, override seen off, then the stick held with the override on."""
    page.sending = True
    time.sleep(BASELINE_S)
    assert page.ack(page.cmd("release"))["ok"]
    page.override = False
    time.sleep(0.1)
    page.state = stick()
    page.override = True


def test_freshness_drift_stops_teleop_duty(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    _drive(page)
    wait_until(lambda: any(not is_zero(r) for r in hal.duty_rows()), 2.0, hal.tail)
    page.shift_ms = 300.0  # stale for the 250 ms gate, on time for the 0.5 s window
    shifted = time.monotonic()
    time.sleep(0.8)
    rows = hal.duty_rows()
    nonzero = [r for r in rows if not is_zero(r)]
    assert nonzero[-1].mono <= shifted + 0.05, nonzero[-1].mono - shifted
    assert any(is_zero(r) and r.mono > nonzero[-1].mono for r in rows), "the idle zero"
    assert page.ack(page.cmd("state"))["ok"]
    _, state = wait_until(lambda: (page.messages("state") or [None])[-1], 2.0)
    assert state["freshness_dropped"] > 0, state
    assert status(hal)["mode"] == "teleop"


def test_freshness_drift_leaves_a_routine_running(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page_starts_zero_hold(page)
    page.shift_ms = 300.0
    time.sleep(1.5)
    assert status(hal)["mode"] == "routine"
    assert not events(hal, "owner", what="gone")
    rows = hal.duty_rows()
    assert rows[-1].mono > time.monotonic() - 0.1, "still streaming"


# --- refusals ---------------------------------------------------------------------------------


def test_page_refusals(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    # No control frames yet: the release is the session's first timed message.
    ack = page.ack(page.cmd("release"))
    assert not ack["ok"] and ack["reason"].startswith("no baseline yet"), ack
    page.sending = True
    time.sleep(BASELINE_S)
    for name in ("release", "routine_start"):
        ack = page.ack(page.cmd(name, sent_ms=None, routine="zero_hold", args={}, limit_s=5.0))
        assert not ack["ok"] and ack["reason"] == "no send time", ack
    assert page.ack(page.cmd("release"))["ok"]
    ack = page.ack(
        page.cmd("routine_start", sent_ms=page.now_ms() - 400.0, routine="zero_hold", args={}, limit_s=5.0)
    )
    assert not ack["ok"] and ack["reason"].startswith("stale"), ack
    ack = page.ack(page.cmd("dance"))
    assert not ack["ok"] and ack["reason"] == "unknown cmd 'dance'", ack
    ack = page.ack(page.cmd("stop", v=2))
    assert not ack["ok"] and ack["reason"].startswith("unsupported version 2"), ack
    assert status(hal)["mode"] == "teleop", "the refusals changed nothing"
    assert page.ack(page.cmd("stop", sent_ms=None))["ok"]


def test_socket_refusals(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    tool = open_tool(opened, tmp_path, heartbeat=False)
    for name in ("release", "routine_start"):
        ack = tool.ack(tool.cmd(name, sent_ms=None, routine="zero_hold", args={}, limit_s=5.0)["id"])
        assert not ack["ok"] and ack["reason"] == "no send time", ack
    # No heartbeat yet: this routine_start is the connection's first timed message.
    ack = tool.ack(tool.cmd("routine_start", routine="zero_hold", args={}, limit_s=5.0)["id"])
    assert not ack["ok"] and ack["reason"].startswith("no baseline yet"), ack
    tool.request("heartbeat", on=True)
    time.sleep(BASELINE_S)
    assert tool.ack(tool.cmd("release")["id"])["ok"]
    sent = time.time() * 1000.0 - 400.0
    ack = tool.ack(tool.cmd("routine_start", sent_ms=sent, routine="zero_hold", args={}, limit_s=5.0)["id"])
    assert not ack["ok"] and ack["reason"].startswith("stale"), ack
    ack = tool.ack(tool.cmd("dance")["id"])
    assert not ack["ok"] and ack["reason"] == "unknown cmd 'dance'", ack
    assert status(hal)["mode"] == "teleop"


# --- the override order -----------------------------------------------------------------------


def test_held_stick_never_drives_across_a_release(tmp_path, portal, opened):
    """The override on and the stick held through a release; then the override goes off in the
    frame right after a held one. Nothing from that stick reaches the bus. Then a fresh override
    drives (so the check can fail)."""
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page.state = stick()
    page.override = True
    page.sending = True
    time.sleep(BASELINE_S)  # held while Stopped
    assert page.ack(page.cmd("release"))["ok"]
    time.sleep(0.3)  # held after the release
    page.sending = False
    # The last held frame and the first override-off frame back to back, as a backlog delivers
    # them. (The race itself, a push read just after the owner's drain, is pinned by
    # test_bus_owner.py's test_override_off_drains_a_command_pushed_before_it.)
    held = {"type": "control", "operator_override": True, "state": stick()}
    off = {"type": "control", "operator_override": False, "state": stick()}
    page.call(page._send({**held, "sent_browser_ms": page.now_ms()}))
    page.call(page._send({**off, "sent_browser_ms": page.now_ms()}))
    page.override = False
    page.sending = True
    time.sleep(0.3)
    assert all(is_zero(r) for r in hal.duty_rows()), "the held stick drove"
    assert status(hal)["teleop"]["override_seen_off"]
    page.override = True
    wait_until(lambda: any(not is_zero(r) for r in hal.duty_rows()), 2.0, hal.tail)


def test_a_stale_override_off_is_not_seen_off(tmp_path, portal, opened):
    """Only a frame main's freshness gate admits reports its override to the bus owner: a stale
    override-off frame (dropped by the gate) must not count as the fresh override after a
    release, or a held stick would drive without the operator toggling it."""
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page.state = stick()
    page.override = True
    page.sending = True
    time.sleep(BASELINE_S)
    assert page.ack(page.cmd("release"))["ok"]
    time.sleep(0.3)
    stale = {"type": "control", "operator_override": False, "state": stick(on=False)}
    page.call(page._send({**stale, "sent_browser_ms": page.now_ms() - 1000.0}))
    time.sleep(0.3)
    assert status(hal)["teleop"]["override_seen_off"] is False
    assert all(is_zero(r) for r in hal.duty_rows()), "the held stick drove"


def test_a_replaced_page_session_starts_nothing():
    """What a page session had in flight when a newer offer replaced it (its old connection
    still delivers while it closes) starts nothing and drives nothing; a STOP still stops."""
    from firmware.stm.bus_owner import Ack
    from firmware.stm.control_link import Commanders
    from hal.server.teleop_portal_signaling import _PageSession

    calls: list = []

    class Owner:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                calls.append(name)
                future = concurrent.futures.Future()
                future.set_result(Ack(True))
                return future

            return call

    applied: list = []
    commanders = Commanders(Owner())
    class Fresh:
        dropped = 0

        def judge_ms(self, sent_ms):
            return None

        def since_first_ms(self):
            return 1000.0

    session = _PageSession(commanders, lambda payload: applied.append(payload) or True, Fresh())
    session.on_gone("new offer", 1.0)
    assert calls == ["owner_gone"]
    session.on_message({"type": "control", "sent_browser_ms": 5.0, "operator_override": True, "state": stick()}, 2.0)
    session.on_message(msgs.cmd("routine_start", "a", sent_ms=5.0, routine="zero_hold"), 2.0)
    session.on_message(msgs.cmd("release", "b", sent_ms=5.0), 2.0)
    assert applied == [] and calls == ["owner_gone"]
    session.on_message(msgs.cmd("stop", "c"), 2.0)
    session.on_message(msgs.cmd("routine_stop", "d"), 2.0)
    assert calls == ["owner_gone", "stop", "routine_stop"]


# --- the state message ------------------------------------------------------------------------


def test_state_only_for_pages_that_ask(tmp_path, portal, opened):
    hal = open_hal(opened, tmp_path, portal)
    page = open_page(opened, portal)
    page.sending = True
    time.sleep(1.0)
    assert not page.messages("state")
    asked = time.monotonic()
    assert page.ack(page.cmd("state"))["ok"]
    time.sleep(1.0)
    states = [(a, m) for a, m in page.messages("state") if a > asked]
    assert 7 <= len(states) <= 13, len(states)
    msg = states[-1][1]
    assert msg["v"] == 1 and msg["you"].startswith("page:")
    assert msg["core"]["mode"] == "stopped"
    assert msg["robot"]["boards"][0]["present"]
    assert msg["log"]["state"] == "up" and msg["log"]["events_written"] > 0, msg["log"]  # the child's run log
    owners = {o["owner"]: o for o in msg["owners"]}
    assert msg["you"] in owners and "worst_gap_s" in owners[msg["you"]]
    assert page.ack(page.cmd("state", on=False))["ok"]
    time.sleep(0.3)
    count = len(page.messages("state"))
    time.sleep(0.5)
    assert len(page.messages("state")) == count


# --- the control core off ---------------------------------------------------------------------


def test_control_core_off_refuses_every_command(tmp_path, portal, opened):
    open_hal(opened, tmp_path, portal, control_core=False)
    page = open_page(opened, portal)
    tool = open_tool(opened, tmp_path)
    page.sending = True
    time.sleep(0.3)
    for name in ("stop", "release", "routine_start", "routine_stop"):
        ack = page.ack(page.cmd(name, routine="zero_hold", args={}, limit_s=5.0))
        assert not ack["ok"] and ack["reason"] == "control core off", ack
        ack = tool.ack(tool.cmd(name, routine="zero_hold", args={}, limit_s=5.0)["id"])
        assert not ack["ok"] and ack["reason"] == "control core off", ack
    assert page.ack(page.cmd("state"))["ok"]
    _, state = wait_until(lambda: (page.messages("state") or [None])[-1], 2.0)
    assert state["core"] is None and state["robot"]["boards"][0]["present"]
    assert tool.ack(tool.cmd("state")["id"])["ok"]
    _, state = wait_until(lambda: (tool.messages("state") or [None])[-1], 2.0)
    assert state["core"] is None and state["you"].startswith("tool:")
