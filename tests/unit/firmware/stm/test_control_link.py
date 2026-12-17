"""The commanders' link (P2 B4b): the liveness rules on a fake clock, the command dispatch and
its refusals against a stand-in bus owner, the schema, and the control socket's file handling.
The transports end to end are ``tests/unit/hal/server/jetson/test_control_commanders.py``."""

from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import stat
import tempfile
import time
from pathlib import Path

import pytest

from firmware.stm import control_msgs as msgs
from firmware.stm.bus_owner import Ack
from firmware.stm.control_link import Commanders, Freshness, Liveness
from firmware.stm.control_socket import ControlSocket, start_from_env


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class Watch:
    """A Liveness on a fake clock, with *owner* holding the routine."""

    def __init__(self, owner: str = "page:1") -> None:
        self.clock = Clock()
        self.gone: list[tuple[str, str, float]] = []
        self.routine_owner = owner
        self.live = Liveness(
            owner_gone=lambda o, r, a: self.gone.append((o, r, a)),
            routine_owner=lambda: self.routine_owner,
            clock=self.clock,
        )
        self.live.connected(owner, "page")
        self.owner = owner
        self.skew_ms = 7_000_000.0  # the sender's clock: any epoch

    def frame(self, late_s: float = 0.0, sent: bool = True) -> None:
        sent_ms = (self.clock.t - late_s) * 1000.0 + self.skew_ms if sent else None
        self.live.frame(self.owner, self.clock.t, sent_ms)

    def run(self, seconds: float, *, every: float = 0.02, late_s: float = 0.0, sent: bool = True) -> None:
        end = self.clock.t + seconds
        while self.clock.t < end - 1e-9:
            self.clock.t += every
            self.frame(late_s, sent)
            self.live.check(self.clock.t)

    def idle(self, seconds: float, step: float = 0.001) -> None:
        end = self.clock.t + seconds
        while self.clock.t < end - 1e-9:
            self.clock.t += step
            self.live.check(self.clock.t)


def test_on_time_frames_keep_a_routine_and_silence_ends_it_at_the_window():
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(5.0)
    assert w.gone == []
    last = w.clock.t
    w.idle(0.6)
    assert len(w.gone) == 1
    owner, reason, arrival = w.gone[0]
    assert owner == w.owner and reason.startswith("silent")
    assert arrival == pytest.approx(last + msgs.WINDOW_S)


def test_late_but_steady_ends_it_at_the_last_on_time_frame_plus_the_window():
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(1.0)
    last_on_time = w.clock.t
    w.run(1.0, late_s=0.6)  # frames keep arriving at 50 Hz, each 0.6 s late
    assert len(w.gone) == 1
    _, reason, arrival = w.gone[0]
    assert reason.startswith("late")
    assert arrival == pytest.approx(last_on_time + msgs.WINDOW_S)


def test_lateness_under_the_window_is_on_time():
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(1.0)
    w.run(3.0, late_s=0.45)
    assert w.gone == []


def test_the_baseline_is_the_running_minimum_since_the_routine_started():
    """A first frame that was itself delayed doesn't slacken the rule: a fresher frame lowers
    the baseline, and lateness counts from there."""
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(0.1, late_s=0.4)  # delayed first frames set a high baseline
    w.run(0.5)  # fresh frames lower it by 0.4
    w.run(1.0, late_s=0.45)  # on time against the fresh baseline
    assert w.gone == []
    w.run(1.0, late_s=0.55)  # late against it (would be on time against the first frame)
    assert len(w.gone) == 1 and w.gone[0][1].startswith("late")


def test_drift_before_the_routine_does_not_count():
    """The baseline is taken at the routine's start: drift already there doesn't end it."""
    w = Watch()
    w.run(1.0, late_s=0.0)
    w.run(1.0, late_s=2.0)  # no routine: nothing is watched
    w.live.routine_started(w.owner, w.clock.t)
    w.run(2.0, late_s=2.0)
    assert w.gone == []


def test_frames_without_a_send_time_never_refresh_a_routine():
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(0.2)
    last_on_time = w.clock.t
    w.run(1.0, sent=False)
    assert len(w.gone) == 1
    assert w.gone[0][2] == pytest.approx(last_on_time + msgs.WINDOW_S)


def test_the_window_counts_from_the_routine_start():
    w = Watch()
    started = w.clock.t
    w.live.routine_started(w.owner, started)
    w.idle(0.6)
    assert [g[2] for g in w.gone] == [pytest.approx(started + msgs.WINDOW_S)]


def test_a_routine_that_ended_otherwise_is_not_reported():
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(0.5)
    w.routine_owner = None  # its routine ended (STOP, time limit, planned end)
    w.idle(1.0)
    assert w.gone == []
    assert w.live.table()[0]["watching"] is False


def test_worst_gap_is_kept_for_every_owner_routine_or_not():
    w = Watch()
    w.run(0.5)
    w.idle(0.3)
    w.run(0.5)
    (row,) = w.live.table()
    assert row["worst_gap_s"] == pytest.approx(0.32, abs=0.005)
    assert row["frames"] == 50


def test_each_routine_gets_its_own_baseline():
    """A second routine's lateness counts from its own start, not from the first routine's
    baseline: drift between the two routines doesn't end the second."""
    w = Watch()
    w.live.routine_started(w.owner, w.clock.t)
    w.run(1.0)
    w.routine_owner = None  # the first routine ended
    w.idle(0.6)
    w.routine_owner = w.owner
    w.run(1.0, late_s=2.0)  # the link drifted 2 s while nothing was watched
    w.live.routine_started(w.owner, w.clock.t)
    w.run(2.0, late_s=2.0)
    assert w.gone == []


def test_a_routine_started_while_the_watchdog_checks_is_still_watched():
    """A routine_started that lands after a check found nothing to watch, but before the watchdog
    waits, still gets its window (no lost wakeup)."""
    gone: list = []

    class Racy(Liveness):
        injected = False

        def check(self, now):
            nxt = super().check(now)
            if not self.injected:
                self.injected = True
                started.append(time.monotonic())
                self.routine_started("tool:1", started[0])
            return nxt

    started: list = []
    live = Racy(owner_gone=lambda o, r, a: gone.append(a), routine_owner=lambda: "tool:1")
    live.connected("tool:1", "tool")
    live.start()
    try:
        deadline = time.monotonic() + 2.0
        while not gone and time.monotonic() < deadline:
            time.sleep(0.005)
        assert gone == [pytest.approx(started[0] + msgs.WINDOW_S)]
    finally:
        live.close()


def test_the_watchdog_thread_reports_on_time():
    live_gone: list = []
    live = Liveness(owner_gone=lambda o, r, a: live_gone.append((time.monotonic(), a)), routine_owner=lambda: "tool:1")
    live.start()
    try:
        live.connected("tool:1", "tool")
        started = time.monotonic()
        live.routine_started("tool:1", started)
        deadline = time.monotonic() + 2.0
        while not live_gone and time.monotonic() < deadline:
            time.sleep(0.005)
        (fired, arrival), = live_gone
        assert arrival == pytest.approx(started + msgs.WINDOW_S)
        assert 0.0 <= fired - arrival <= 0.02
    finally:
        live.close()


def test_freshness_is_main_rule_on_the_arrival_stamp():
    f = Freshness()
    assert f.judge(10.0, 1_000_000.0) is None
    assert f.judge(10.1, 1_000_100.0 - 250.0) is None  # exactly 250 ms: kept
    age = f.judge(10.2, 1_000_200.0 - 300.0)
    assert age == pytest.approx(300.0) and f.dropped == 1
    assert f.judge(10.3, 1_000_300.0 + 50.0) is None  # fresher: a new minimum


def test_freshness_counts_from_its_first_timed_message():
    f = Freshness()
    assert f.since_first_ms(10.0) is None
    f.judge(10.0, 1_000_000.0)
    f.judge(10.1, 1_000_100.0)
    assert f.since_first_ms(10.3) == pytest.approx(300.0)


# --- the dispatch -----------------------------------------------------------------------------


class FakeOwner:
    """B4a's API: every call returns a future with an Ack (ok unless told otherwise)."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.routine: dict | None = None
        self.result = Ack(True, seq=7)

    def _done(self, *call):
        self.calls.append(call)
        future = concurrent.futures.Future()
        future.set_result(self.result)
        return future

    def stop(self, source, reason="STOP", arrival=None):
        return self._done("stop", source, arrival)

    def release(self, source, arrival=None):
        return self._done("release", source, arrival)

    def routine_start(self, name, args, *, limit_s, owner, source, arrival=None):
        return self._done("routine_start", name, args, limit_s, owner, arrival)

    def routine_stop(self, source, arrival=None):
        return self._done("routine_stop", source, arrival)

    def owner_gone(self, owner, reason, arrival=None):
        return self._done("owner_gone", owner, reason, arrival)

    def status(self):
        return {"mode": "teleop", "routine": self.routine}


def handle(commanders, owner, msg, *, arrival=5.0, age=None, since=1000.0):
    replies, subs = [], []
    commanders.handle(
        owner,
        msg,
        arrival,
        judge=lambda sent: age,
        since_first=lambda: since,
        reply=replies.append,
        subscribe=subs.append,
    )
    return replies, subs


def test_every_command_gets_one_ack_with_its_id():
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("tool")
    for name, extra in [
        ("stop", {}),
        ("release", {"sent_ms": 1.0}),
        ("routine_start", {"sent_ms": 1.0, "routine": "zero_hold", "args": {"hold_s": 1}, "limit_s": 2}),
        ("routine_stop", {}),
        ("state", {}),
        ("dance", {}),
    ]:
        replies, _ = handle(c, owner, msgs.cmd(name, f"id-{name}", **extra))
        assert len(replies) == 1 and replies[0]["id"] == f"id-{name}" and replies[0]["type"] == "ack"
    assert [call[0] for call in bus.calls] == ["stop", "release", "routine_start", "routine_stop"]
    assert bus.calls[2] == ("routine_start", "zero_hold", {"hold_s": 1}, 2, owner, 5.0)
    assert all(call[-1] == 5.0 for call in bus.calls), "the transport's arrival stamp goes through"


@pytest.mark.parametrize(
    "msg, reason",
    [
        (msgs.cmd("release", "a"), "no send time"),
        (msgs.cmd("routine_start", "a", routine="zero_hold"), "no send time"),
        (msgs.cmd("release", "a", sent_ms=float("nan")), "no send time"),
        (msgs.cmd("release", "a", sent_ms=True), "no send time"),
        ({**msgs.cmd("stop", "a"), "v": 2}, "unsupported version 2 (this HAL speaks 1)"),
        ({**msgs.cmd("stop", "a"), "v": True}, "unsupported version True (this HAL speaks 1)"),
        (msgs.cmd("dance", "a"), "unknown cmd 'dance'"),
        (msgs.cmd("routine_start", "a", sent_ms=1.0), "malformed: routine_start needs a routine name"),
    ],
)
def test_refusals_before_the_bus_owner(msg, reason):
    bus = FakeOwner()
    c = Commanders(bus)
    replies, _ = handle(c, c.open("page"), msg)
    assert replies == [msgs.ack("a", msg.get("name"), False, reason)]
    assert bus.calls == []


def test_stale_gated_commands_are_refused_and_stop_never_is():
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("page")
    replies, _ = handle(c, owner, msgs.cmd("release", "r", sent_ms=1.0), age=400.0)
    assert replies[0]["ok"] is False and replies[0]["reason"] == "stale by 400 ms (limit 250 ms)"
    replies, _ = handle(c, owner, msgs.cmd("stop", "s", sent_ms=1.0), age=400.0)
    assert replies[0]["ok"] is True
    assert [call[0] for call in bus.calls] == ["stop"]


def test_gated_commands_need_a_baseline_and_stop_never_does():
    """A running minimum can't judge the message that starts it, so release and routine_start
    are refused until the connection's first timed message arrived at least FRESHNESS_MS
    earlier. STOP and routine_stop never wait for one."""
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("tool")
    gated = [msgs.cmd("release", "r", sent_ms=1.0), msgs.cmd("routine_start", "s", sent_ms=1.0, routine="zero_hold")]
    for since in (None, 0.0, msgs.FRESHNESS_MS - 0.1):
        for msg in gated:
            replies, _ = handle(c, owner, msg, since=since)
            assert replies[0]["ok"] is False and replies[0]["reason"].startswith("no baseline yet"), (since, replies)
    assert bus.calls == []
    for msg in gated:
        replies, _ = handle(c, owner, msg, since=msgs.FRESHNESS_MS)
        assert replies[0]["ok"] is True, replies
    for name in ("stop", "routine_stop"):
        replies, _ = handle(c, owner, msgs.cmd(name, "x"), since=None)
        assert replies[0]["ok"] is True, replies
    assert [call[0] for call in bus.calls] == ["release", "routine_start", "stop", "routine_stop"]


def test_a_command_that_opens_the_connection_is_its_own_first_timed_message():
    """A tool connects and at once sends release over a link stalled 3 s: that release is the
    first message the freshness check sees, so nothing could show it late. It is refused, and it
    starts the baseline, so the same command FRESHNESS_MS later runs."""
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("tool")
    f = Freshness()

    def release(arrival: float, sent_ms: float) -> dict:
        replies: list = []
        c.handle(
            owner,
            msgs.cmd("release", "r", sent_ms=sent_ms),
            arrival,
            judge=lambda sent: f.judge(arrival, sent),
            since_first=lambda: f.since_first_ms(arrival),
            reply=replies.append,
            subscribe=lambda on: None,
        )
        return replies[0]

    assert release(10.0, 1_000_000.0 - 3000.0)["reason"].startswith("no baseline yet")
    assert release(10.2, 1_000_200.0)["reason"].startswith("no baseline yet")
    assert release(10.25, 1_000_250.0)["ok"] is True
    assert [call[0] for call in bus.calls] == ["release"]


def test_control_core_off_refuses_all_but_state():
    c = Commanders(None, robot_state=lambda: {"boards": []})
    owner = c.open("tool")
    for name in ("stop", "release", "routine_start", "routine_stop"):
        replies, _ = handle(c, owner, msgs.cmd(name, "x", sent_ms=1.0, routine="zero_hold"))
        assert replies[0]["reason"] == "control core off"
    replies, subs = handle(c, owner, msgs.cmd("state", "s"))
    assert replies[0]["ok"] and subs == [True]
    state = c.state(owner, 3)
    assert state["core"] is None and state["robot"] == {"boards": []} and state["freshness_dropped"] == 3
    assert [o["owner"] for o in state["owners"]] == [owner]


def test_a_started_routine_is_watched_from_its_arrival():
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("page")
    handle(c, owner, msgs.cmd("routine_start", "a", sent_ms=1.0, routine="zero_hold"), arrival=42.0)
    (row,) = c.liveness.table()
    assert row["watching"] is True
    bus.result = Ack(False, "refused")
    other = c.open("tool")
    handle(c, other, msgs.cmd("routine_start", "b", sent_ms=1.0, routine="zero_hold"))
    assert {r["owner"]: r["watching"] for r in c.liveness.table()}[other] is False


def test_gone_reports_to_the_bus_owner_with_its_stamp():
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("page")
    c.gone(owner, "channel closed", 12.5)
    assert bus.calls == [("owner_gone", owner, "channel closed", 12.5)]
    assert c.liveness.table() == []


def test_a_gone_owners_commands_are_refused_but_the_stops():
    """What a session had in flight when it was reported gone starts nothing (nothing would
    watch it); a STOP or routine_stop it sent is passed on (the bus owner takes a routine_stop
    only from the routine's owner, whose routine owner_gone has already ended)."""
    bus = FakeOwner()
    c = Commanders(bus)
    owner = c.open("page")
    c.gone(owner, "new offer", 1.0)
    bus.calls.clear()
    for name in ("release", "routine_start", "state"):
        replies, subs = handle(c, owner, msgs.cmd(name, "x", sent_ms=1.0, routine="zero_hold"))
        assert replies == [msgs.ack("x", name, False, "owner gone")] and subs == []
    for name in ("stop", "routine_stop"):
        replies, _ = handle(c, owner, msgs.cmd(name, "s"))
        assert replies[0]["ok"] is True, replies
    assert [call[0] for call in bus.calls] == ["stop", "routine_stop"]


def test_owner_ids_count_per_kind():
    c = Commanders(None)
    assert [c.open("page"), c.open("page"), c.open("tool")] == ["page:1", "page:2", "tool:1"]


def test_dumps_never_writes_nan():
    text = msgs.dumps({"a": float("nan"), "b": [1.0, float("inf")]})
    assert json.loads(text) == {"a": None, "b": [1.0, None]}
    assert "NaN" not in text and "Infinity" not in text


# --- the socket's file --------------------------------------------------------------------------


@pytest.fixture
def sock_dir():
    d = Path(tempfile.mkdtemp(prefix="kcs-"))
    yield d
    for p in d.iterdir():
        p.unlink()
    d.rmdir()


def test_socket_is_owner_only_and_removed_at_close(sock_dir):
    path = sock_dir / "c.sock"
    server = ControlSocket(str(path), Commanders(None)).start()
    try:
        mode = os.stat(path).st_mode
        assert stat.S_ISSOCK(mode) and stat.S_IMODE(mode) == 0o600
    finally:
        server.close()
    assert not path.exists()


def test_socket_replaces_a_stale_socket_and_refuses_anything_else(sock_dir):
    path = sock_dir / "c.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    stale.close()  # nobody listening
    server = ControlSocket(str(path), Commanders(None)).start()
    try:
        with pytest.raises(RuntimeError, match="another process is listening"):
            ControlSocket(str(path), Commanders(None)).start()
    finally:
        server.close()
    path.write_text("not a socket")
    with pytest.raises(RuntimeError, match="not a socket"):
        ControlSocket(str(path), Commanders(None)).start()
    assert path.read_text() == "not a socket"


def test_socket_only_when_configured(sock_dir):
    assert start_from_env(Commanders(None), {}) is None
    assert start_from_env(Commanders(None), {"KRABBY_CONTROL_SOCKET": "  "}) is None
    server = start_from_env(Commanders(None), {"KRABBY_CONTROL_SOCKET": str(sock_dir / "c.sock")})
    assert server is not None
    server.close()


def test_socket_answers_deeply_nested_json_and_keeps_reading(sock_dir):
    path = sock_dir / "c.sock"
    bus = FakeOwner()
    server = ControlSocket(str(path), Commanders(bus)).start()
    try:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(str(path))
        client.settimeout(2.0)
        client.sendall(b"[" * 50000 + b"\n" + msgs.dumps(msgs.cmd("stop", "s")).encode() + b"\n")
        lines = b""
        while lines.count(b"\n") < 2:
            data = client.recv(65536)
            if not data:
                break  # the HAL closed the connection
            lines += data
        assert lines.count(b"\n") >= 2, f"the connection closed after {lines!r}"
        first, second = (json.loads(line) for line in lines.splitlines()[:2])
        assert first["ok"] is False and first["reason"] == "not a JSON object"
        assert second["id"] == "s" and second["ok"] is True
        assert [call[0] for call in bus.calls] == ["stop"]
        client.close()
    finally:
        server.close()


def test_socket_closes_a_connection_on_an_overlong_line(sock_dir):
    path = sock_dir / "c.sock"
    bus = FakeOwner()
    commanders = Commanders(bus)
    server = ControlSocket(str(path), commanders).start()
    try:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(str(path))
        client.sendall(b"x" * (msgs.MAX_LINE_BYTES + 10))
        client.settimeout(2.0)
        assert client.recv(10) == b""  # closed by the HAL
        deadline = time.monotonic() + 2.0
        while not bus.calls and time.monotonic() < deadline:
            time.sleep(0.005)
        (call,) = bus.calls
        assert call[0] == "owner_gone" and "over" in call[2]
    finally:
        server.close()
