"""The commanders' link to the bus owner (P2 B4b): commands, liveness and the state message, the
same for the local page (``hal/server/teleop_portal_signaling.py``) and the control socket
(``firmware.stm.control_socket``). Messages are ``firmware.stm.control_msgs``.

``Commanders`` gives each page session (one offer) and each socket connection an owner id
(``page:<n>``, ``tool:<n>``), passes its commands to B4a's bus owner with the transport's arrival
stamp, answers every command with an ``ack``, and builds the ``state`` message. With the control
core off (no bus owner) every command but ``state`` is refused with "control core off".

``Liveness`` (decision 3) runs on its own watchdog thread, not on the page's event loop, so a
stalled loop ends a routine instead of keeping it alive. Every liveness frame (a page's
``control`` frame, a tool's heartbeat) is stamped on ``mcu_can._monotonic`` when it arrives,
before any freshness check. While a commander owns a routine, a frame refreshes it only when it
is on time: its arrival minus its send time no more than ``WINDOW_S`` past the running minimum of
that difference since the routine started. A frame with no usable send time never refreshes it.
``WINDOW_S`` after the last on-time frame the watchdog reports the owner gone, stamped at that
moment, and the bus owner ends the routine (latched). Every connected commander's frame gaps are
kept, so the state shows each one's worst gap (G3 records it).

``release`` and ``routine_start`` (decision 2) need a send time, are refused when stale, and are
refused with "no baseline yet" until the connection's first timed message (a heartbeat, a
control frame, or a ``release`` or ``routine_start`` with a send time) arrived at least
``FRESHNESS_MS`` before them: a running minimum can't show the message that starts it late, so a
command sent at connect over a stalled link would otherwise pass. The tool heartbeats that long
before sending one; the page streams control frames.

Clock: ``time.monotonic`` is ``mcu_can._monotonic`` (B1's receive stamps); this module doesn't
import ``mcu_can``, so the tool's side never needs python-can.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from firmware.stm import calibration_file
from firmware.stm import control_msgs as msgs

logger = logging.getLogger(__name__)

Reply = Callable[[dict[str, Any]], None]


class Freshness:
    """Main's freshness rule for one connection (``CONTROL_MAX_AGE_MS``, the page's
    ``_ControlFreshnessGate``), on the arrival stamp: a send time is stale when its arrival minus
    send time is more than 250 ms past the running minimum of that difference. It also keeps when
    the first timed message arrived (the baseline's age, ``Commanders.handle``)."""

    def __init__(self, max_age_ms: float = msgs.FRESHNESS_MS) -> None:
        self._max_age_ms = max_age_ms
        self._lock = threading.Lock()
        self._min_offset_ms: float | None = None
        self._first_arrival_s: float | None = None
        self.dropped = 0

    def judge(self, arrival_s: float, sent_ms: float) -> float | None:
        """None if fresh, else the age in ms (and counted as dropped)."""
        offset_ms = arrival_s * 1000.0 - sent_ms
        with self._lock:
            if self._first_arrival_s is None:
                self._first_arrival_s = arrival_s
            if self._min_offset_ms is None or offset_ms < self._min_offset_ms:
                self._min_offset_ms = offset_ms
            age_ms = offset_ms - self._min_offset_ms
            if age_ms > self._max_age_ms:
                self.dropped += 1
                return age_ms
        return None

    def since_first_ms(self, arrival_s: float) -> float | None:
        """How long before *arrival_s* the first timed message arrived (None if none has)."""
        with self._lock:
            first = self._first_arrival_s
        return None if first is None else (arrival_s - first) * 1000.0


@dataclass
class _Link:
    owner: str
    kind: str
    info: dict[str, Any]
    since: float
    frames: int = 0
    last_frame: float | None = None
    worst_gap_s: float = 0.0
    watching: bool = False  # owns a routine (as far as this link knows)
    min_offset_s: float | None = None
    last_on_time: float = 0.0
    late_s: float = 0.0
    after_on_time: int = 0  # frames since the last on-time one (late, or no send time)
    extra: dict[str, Any] = field(default_factory=dict)


class Liveness:
    """Decision 3's window, on its own watchdog thread (see the module docstring).

    *owner_gone(owner, reason, arrival)* is called from the watchdog thread when a watched
    owner's window runs out and *routine_owner()* still names it. *clock* is for tests."""

    def __init__(
        self,
        *,
        owner_gone: Callable[[str, str, float], Any],
        routine_owner: Callable[[], str | None],
        run_log: Any = None,
        window_s: float = msgs.WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._owner_gone = owner_gone
        self._routine_owner = routine_owner
        self._log = run_log
        self.window_s = window_s
        self._clock = clock
        self._links: dict[str, _Link] = {}
        self._cv = threading.Condition()
        self._closed = False
        self._thread: threading.Thread | None = None

    def start(self) -> "Liveness":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="commander-liveness", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(2.0)

    # -- from the transports (any thread) --

    def connected(self, owner: str, kind: str, info: dict[str, Any] | None = None) -> None:
        with self._cv:
            self._links[owner] = _Link(owner, kind, dict(info or {}), self._clock())

    def update_info(self, owner: str, info: dict[str, Any]) -> None:
        with self._cv:
            link = self._links.get(owner)
            if link is not None:
                link.info.update(info)

    def disconnected(self, owner: str) -> None:
        with self._cv:
            self._links.pop(owner, None)
            self._cv.notify_all()

    def frame(self, owner: str, arrival: float, sent_ms: float | None) -> None:
        """One liveness frame from *owner*, stamped *arrival*, with its send time (or None)."""
        with self._cv:
            link = self._links.get(owner)
            if link is None:
                return
            link.frames += 1
            if link.last_frame is not None:
                link.worst_gap_s = max(link.worst_gap_s, arrival - link.last_frame)
            link.last_frame = arrival
            if not link.watching:
                return
            if sent_ms is None:
                link.after_on_time += 1
                return
            offset = arrival - sent_ms / 1000.0
            if link.min_offset_s is None or offset < link.min_offset_s:
                link.min_offset_s = offset
            link.late_s = offset - link.min_offset_s
            if link.late_s <= self.window_s:
                link.last_on_time = max(link.last_on_time, arrival)
                link.after_on_time = 0
            else:
                link.after_on_time += 1
            self._cv.notify_all()

    def routine_started(self, owner: str, arrival: float) -> None:
        """*owner* started a routine at *arrival*: watch it from there, with a fresh baseline."""
        with self._cv:
            link = self._links.get(owner)
            if link is None:
                return
            link.watching = True
            link.min_offset_s = None
            link.last_on_time = arrival
            link.late_s = 0.0
            link.after_on_time = 0
            self._cv.notify_all()

    def table(self) -> list[dict[str, Any]]:
        now = self._clock()
        with self._cv:
            return [
                {
                    "owner": link.owner,
                    "kind": link.kind,
                    "info": dict(link.info),
                    "connected_s": now - link.since,
                    "frames": link.frames,
                    "last_frame_age_s": None if link.last_frame is None else now - link.last_frame,
                    "worst_gap_s": link.worst_gap_s,
                    "watching": link.watching,
                    "late_s": link.late_s,
                }
                for link in self._links.values()
            ]

    # -- the watchdog --

    def check(self, now: float) -> float | None:
        """One watchdog pass at *now*: report each watched owner whose window ran out. Returns
        the next deadline (None when nothing is watched)."""
        with self._cv:
            due = [l for l in self._links.values() if l.watching and now >= l.last_on_time + self.window_s]
        for link in due:
            routine_owner = self._routine_owner()  # outside the lock: it reads the bus owner's
            with self._cv:
                if not link.watching or now < link.last_on_time + self.window_s:
                    continue  # refreshed meanwhile
                link.watching = False
                if routine_owner != link.owner:
                    continue  # its routine ended some other way
                deadline = link.last_on_time + self.window_s
                if link.after_on_time:
                    reason = f"late: nothing on time for {self.window_s:g} s (late by {link.late_s:.2f} s)"
                else:
                    reason = f"silent for {self.window_s:g} s"
                record = {
                    "owner": link.owner,
                    "reason": reason,
                    "last_on_time": link.last_on_time,
                    "gone_at": deadline,
                    "late_s": link.late_s,
                    "frames_after": link.after_on_time,
                    "worst_gap_s": link.worst_gap_s,
                }
            if self._log is not None:
                self._log.event("liveness", **record)
            logger.warning("commander %s gone: %s", link.owner, reason)
            self._owner_gone(link.owner, reason, deadline)
        with self._cv:
            return self._next_deadline()

    def _next_deadline(self) -> float | None:
        """The earliest watched deadline (call with the lock held)."""
        deadlines = [l.last_on_time + self.window_s for l in self._links.values() if l.watching]
        return min(deadlines) if deadlines else None

    def _run(self) -> None:
        while True:
            with self._cv:
                if self._closed:
                    return
            failed = False
            try:
                self.check(self._clock())
            except Exception:  # noqa: BLE001 - the watchdog must keep watching
                logger.exception("commander liveness check failed")
                failed = True
            with self._cv:
                if self._closed:
                    return
                # Read the deadline under the lock the wait releases: a routine_started after
                # check() returned is either seen here or notifies the wait (no lost wakeup).
                next_deadline = self._next_deadline()
                if failed:
                    retry = self._clock() + 0.01
                    next_deadline = retry if next_deadline is None else min(next_deadline, retry)
                timeout = None if next_deadline is None else max(0.0, next_deadline - self._clock())
                if timeout is None or timeout > 0:
                    self._cv.wait(timeout)


class Commanders:
    """Owner ids, commands and the state message for both transports (see the module docstring).

    *bus_owner* is B4a's ``BusOwner``, or None with the control core off. *robot_state* returns
    the robot state (or None without an SDK); *run_log* is the HAL's run log (or None)."""

    def __init__(
        self,
        bus_owner: Any = None,
        *,
        robot_state: Callable[[], dict[str, Any] | None] | None = None,
        run_log: Any = None,
    ) -> None:
        self.bus_owner = bus_owner
        self._robot_state = robot_state
        self._log = run_log
        self._numbers = {"page": itertools.count(1), "tool": itertools.count(1)}
        self._live: set[str] = set()
        self._live_lock = threading.Lock()
        self.liveness = Liveness(owner_gone=self._timed_out, routine_owner=self._routine_owner, run_log=run_log)

    def start(self) -> "Commanders":
        self.liveness.start()
        return self

    def close(self) -> None:
        self.liveness.close()

    # -- owners --

    def open(self, kind: str, info: dict[str, Any] | None = None) -> str:
        """A new page session or socket connection: its owner id."""
        with self._live_lock:
            owner = f"{kind}:{next(self._numbers[kind])}"
            self._live.add(owner)
        self.liveness.connected(owner, kind, info)
        self._event("owner", owner=owner, what="connected", info=dict(info or {}))
        return owner

    def update_info(self, owner: str, info: dict[str, Any]) -> None:
        self.liveness.update_info(owner, info)
        self._event("owner", owner=owner, what="hello", info=dict(info))

    def gone(self, owner: str, reason: str, arrival: float) -> None:
        """The transport saw *owner* go (closed, replaced): any routine it owns ends, and its
        later commands, other than ``stop`` and ``routine_stop``, are refused."""
        with self._live_lock:
            self._live.discard(owner)
        self.liveness.disconnected(owner)
        self._report_gone(owner, reason, arrival)

    def _timed_out(self, owner: str, reason: str, arrival: float) -> None:
        self._report_gone(owner, reason, arrival)

    def _report_gone(self, owner: str, reason: str, arrival: float) -> None:
        if self.bus_owner is not None:
            self.bus_owner.owner_gone(owner, reason, arrival=arrival)  # it logs the owner event
        else:
            self._event("owner", owner=owner, what="gone", reason=reason, arrival=arrival)

    def _routine_owner(self) -> str | None:
        if self.bus_owner is None:
            return None
        routine = self.bus_owner.status().get("routine")
        return None if not routine else routine.get("owner")

    # -- commands --

    def handle(
        self,
        owner: str,
        msg: dict[str, Any],
        arrival: float,
        *,
        judge: Callable[[float], float | None],
        since_first: Callable[[], float | None],
        reply: Reply,
        subscribe: Callable[[bool], None],
    ) -> None:
        """One ``cmd`` from *owner*, stamped *arrival*. *judge(sent_ms)* is the transport's
        freshness rule (None if fresh, else the age in ms); *since_first()* is how long before
        this command the connection's first timed message arrived, in ms (None if none has),
        read after *judge* so a command can be its own first; *reply* gets the ``ack`` (from any
        thread, never blocking); *subscribe* turns the state message on or off."""
        cmd_id = msg.get("id")
        name = msg.get("name")

        def refuse(reason: str) -> None:
            self._event("cmd_refused", owner=owner, id=cmd_id, name=name, reason=reason, arrival=arrival)
            reply(msgs.ack(cmd_id, name, False, reason))

        bad = msgs.check_cmd(msg)
        if bad is not None:
            refuse(bad)
            return
        with self._live_lock:
            live = owner in self._live
        if not live and name not in ("stop", "routine_stop"):
            # A session already reported gone (a page replaced by a newer offer still delivers
            # what was in flight while its connection closes): nothing it starts would be watched.
            # Its STOP still counts. Its routine_stop is let through too, though it can do nothing
            # now: owner_gone ended its routine, and routine_stop ends only its owner's.
            refuse("owner gone")
            return
        if name == "state":
            reply(msgs.ack(cmd_id, name, True))
            subscribe(bool(msg.get("on", True)))
            return
        owner_api = self.bus_owner
        if owner_api is None:
            refuse("control core off")
            return
        if name in msgs.NEEDS_SEND_TIME:
            sent = msgs.send_time(msg.get("sent_ms"))
            if sent is None:
                refuse("no send time")
                return
            age = judge(sent)
            if age is not None:
                refuse(f"stale by {age:.0f} ms (limit {msgs.FRESHNESS_MS:.0f} ms)")
                return
            since = since_first()
            if since is None or since < msgs.FRESHNESS_MS:
                # The running minimum can't show a connection's first messages late: judge only
                # against a baseline at least FRESHNESS_MS old.
                refuse(f"no baseline yet (needs {msgs.FRESHNESS_MS:.0f} ms of timed messages first)")
                return
        if name == "calibration":
            self._calibration_show(owner_api, cmd_id, name, reply)
            return
        if name == "calibration_void":
            self._calibration_void(owner_api, owner, msg, arrival, refuse, reply)
            return
        if name == "calibration_record":
            self._calibration_record(owner_api, owner, msg, arrival, refuse, reply)
            return
        if name == "routine_results":
            results = owner_api.routine_results(msg["runs"])
            reply(msgs.ack(cmd_id, name, True, data={"results": results}))
            return
        if name == "stop":
            future = owner_api.stop(owner, arrival=arrival)
        elif name == "release":
            future = owner_api.release(owner, arrival=arrival)
        elif name == "routine_stop":
            future = owner_api.routine_stop(owner, arrival=arrival)
        else:
            future = owner_api.routine_start(
                msg["routine"],
                msg.get("args") or {},
                limit_s=msg.get("limit_s"),
                owner=owner,
                source=owner,
                arrival=arrival,
            )

        def answered(done) -> None:
            try:
                result = done.result()
            except Exception as exc:  # noqa: BLE001 - every command gets an ack
                reply(msgs.ack(cmd_id, name, False, f"error: {exc}"))
                return
            if name == "routine_start" and result.ok:
                self.liveness.routine_started(owner, arrival)
            data = getattr(result, "data", None)
            reply(msgs.ack(cmd_id, name, result.ok, result.reason, result.warnings, result.seq, None if data is None else dict(data)))

        future.add_done_callback(answered)

    # -- the calibration file (P3a A6): read on this thread, written on the store's own --

    @staticmethod
    def _calibration_show(owner_api: Any, cmd_id: Any, name: Any, reply: Reply) -> None:
        loaded = owner_api.calibration.current  # one attribute read: never blocks the owner
        masked = (owner_api.status().get("calibration") or {}).get("masked") or {}
        data = {"file": loaded.as_dict(), "doc": calibration_file.plain(loaded.calibration.doc), "masked": masked}
        reply(msgs.ack(cmd_id, name, True, data=data))

    def _calibration_void(
        self, owner_api: Any, owner: str, msg: dict[str, Any], arrival: float, refuse: Callable[[str], None], reply: Reply
    ) -> None:
        key = calibration_file.joint_key(msg["leg"], msg["joint"])
        loaded = owner_api.calibration.current
        if (msg["leg"], msg["joint"]) not in loaded.calibration.joints:
            refuse(f"joint {key} has no record (the file is {loaded.state})")
            return
        self._calibration_write(
            owner_api, owner, msg, arrival, refuse, reply, calibration_file.Change("joints", key, None), f"void {key}"
        )

    def _calibration_record(
        self, owner_api: Any, owner: str, msg: dict[str, Any], arrival: float, refuse: Callable[[str], None], reply: Reply
    ) -> None:
        """P3a A8's ``record``: one ``types`` or ``units`` record, sent after the operator's yes."""
        section, key = msg["section"], msg["key"]
        record = {k: v for k, v in msg["record"].items() if k not in calibration_file.PROVENANCE}
        about = f"record {section}.{key}"
        self._calibration_write(
            owner_api, owner, msg, arrival, refuse, reply, calibration_file.Change(section, key, record), about
        )

    def _calibration_write(
        self,
        owner_api: Any,
        owner: str,
        msg: dict[str, Any],
        arrival: float,
        refuse: Callable[[str], None],
        reply: Reply,
        change: Any,
        about: str,
    ) -> None:
        """Propose *change* and confirm it (the commander's command is the confirm); acked once
        the store's writer thread has written it, or refused."""
        cmd_id, name = msg.get("id"), msg.get("name")
        store = owner_api.calibration
        try:
            proposal = store.propose([change], what=about, source=owner)
            future = store.confirm(proposal)
        except (RuntimeError, ValueError) as exc:
            refuse(f"can't {about}: {exc}")
            return
        self._event("calibration_write", what="confirmed", proposal=proposal, about=about, source=owner, arrival=arrival)

        def written(done) -> None:
            try:
                result = done.result()
            except Exception as exc:  # noqa: BLE001 - every command gets an ack
                reply(msgs.ack(cmd_id, name, False, f"error: {exc}"))
                return
            self._event("calibration_write", what="written" if result.ok else "failed", proposal=proposal, reason=result.reason, backup=result.backup)
            reply(msgs.ack(cmd_id, name, result.ok, result.reason, data={"path": result.path, "backup": result.backup}))

        future.add_done_callback(written)

    # -- the state message --

    def state(self, owner: str, freshness_dropped: int) -> dict[str, Any]:
        robot = None
        if self._robot_state is not None:
            try:
                robot = self._robot_state()
            except Exception:  # noqa: BLE001 - the state still goes out
                logger.debug("robot state failed", exc_info=True)
        return {
            "type": "state",
            "v": msgs.VERSION,
            "you": owner,
            "core": None if self.bus_owner is None else self.bus_owner.status(),
            "robot": robot,
            "log": None if self._log is None else self._log.health(),
            "owners": self.liveness.table(),
            "freshness_dropped": freshness_dropped,
        }

    def _event(self, kind: str, **fields: Any) -> None:
        if self._log is not None:
            self._log.event(kind, **fields)
