"""The bus owner (P2 B4a, decision 1): the one sender of SET_DUTY, on its own 50 Hz thread.

Behind the HAL's ``--control-core`` flag (off by default), this object makes every SET_DUTY
send. It holds one of four states:

- ``stopped``: the latch. The owner starts here ("HAL started", nothing sent). STOP ends any
  routine, sends one zero frame on every bus, and then nothing, so the boards stop on their own
  250 ms timeout as the backstop. Teleop duty and routine starts are refused until ``release``,
  which is itself refused until confirmed-off reads ``confirmed``, ``nothing_sent`` or
  ``no_boards`` (Nick, 12-16).
- ``teleop``: duty from the teleop source (the HAL's command socket), clamped to the sticks' cap
  (``--stm-max-duty``). Nothing is sent when nothing arrives; one zero frame goes out after
  0.2 s of silence. After start, a release and a routine's end, commands are dropped until the
  page's override is seen off.
- ``routine``: one host-side routine (``firmware.stm.routines``) owns the grid, ticked at 50 Hz,
  clamped to the routine ceiling (``--stm-routine-max-duty``, whose default is the sticks' cap).
  Teleop commands are drained and dropped. Every end but the routine's planned end latches
  Stopped: its time limit, ``routine_stop`` from its owner (Nick, 12-16; only from its owner since
  12-17, so a commander that missed its own routine's end can't stop another's; STOP stops any),
  its owner gone, a driven board stale, faulted or rebooted, a board that wasn't driven appearing,
  a config request refused or unanswered, or an error in the routine.
- ``failed``: after any exception on the owner's thread, a failed send included. A best-effort
  zero goes out, everything is refused, and ``on_fatal`` tells the HAL to exit (decision 9).

Confirmed-off (decision 1, as restated in B4a's plan §5): a stream of SET_DUTY starts at our
first frame after the last stream ended, or at a foreign SET_DUTY when nothing is pending, and
ends at our last frame (STOP's zero, the idle zero, a routine's end, the second-sender latch's
zero). Every board present at the end is covered. A covered board is confirmed off when it is
fresh and either it acknowledged the stream (a STATUS after the stream's first frame showed
CMD_TIMEOUT clear) and its newest STATUS and TELEMETRY, both received after the evidence time
(the later of our last frame and the last foreign one), show CMD_TIMEOUT set and every applied
duty 0; or it rebooted after the evidence time and reports zero duty. Otherwise the state is
``pending`` for 0.5 s, then ``not_confirmed`` with "NOT CONFIRMED OFF: CUT MAIN POWER".

Commissioned joints only (P3a A4): teleop and routine grids are sent with zero for every joint
the calibration file (``firmware.stm.calibration_file``) doesn't list. A listed joint counts as
not commissioned too while its board shows NO_CONFIG, or, outside a routine, while its STATUS
DAC code isn't the code for the VREF its record says commissioning saved. Both checks only
listen. A commissioning routine's own joints are the one exception.

Config writes (P3a A1, A2): only a routine asks, through its context, and the owner sends the
CONFIG_REQUEST between ticks without ever waiting (``mcu_can.config_send``/``config_poll``), one
per board at a time. From the tick a request is queued until its reply is taken, the owner
sends that board's row as zero. It sends the request only once the board's newest TELEMETRY and
STATUS, both received after a zero row went out, show every applied duty 0 and no fault or
latch (a write clears FAULT_LATCHED, the sensor latch and POT_STUCK), and no NO_CONFIG unless the
routine is commissioning a joint of that board. NO_CONFIG or a latch refuses at once; not sent
within 0.5 s, or no reply within 0.5 s of the send, ends the routine, latched. Every request and
reply goes in the run log. A routine drives a joint only after it has set that joint's VREF
in this run and the board's STATUS shows the DAC code for it.

Every age, window and limit is on ``mcu_can._monotonic``, the clock B1's receive stamps use.

The in-process API (any thread, never blocking) stands in for both commanders: B4b's page
channel and socket server call it. Each call is stamped with its arrival time (the transport's
own stamp when given), queued, and answered by the owner's thread through a
``concurrent.futures.Future`` holding an ``Ack``.
"""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import math
import os
import select
import signal
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from firmware.stm import calibration_file as calfile
from firmware.stm import ids, mcu_can, routines as routines_mod
from firmware.stm import run_log as run_log_mod
from firmware.stm.robot_state import STALE_AFTER_S, robot_state

logger = logging.getLogger(__name__)

TICK_S = 0.020  # 50 Hz
STALE_S = STALE_AFTER_S  # TELEMETRY or STATUS older than this: the board is silent
CONFIRM_WINDOW_S = 0.5  # NOT CONFIRMED OFF this long after a stream ends
IDLE_ZERO_S = 0.2  # main's IDLE_ZERO_S: one zero frame after this much teleop silence
FATAL_EXIT_GRACE_S = 30.0  # the HAL's hard exit if it hasn't exited this long after a failure
CLOSE_JOIN_S = 2.0
NOT_CONFIRMED_WARNING = "NOT CONFIRMED OFF: CUT MAIN POWER"
ALLOWED_ROUTINES_ENV = "KRABBY_ALLOWED_ROUTINES"
CONFIG_SEND_WITHIN_S = 0.5  # a config request not sent this long after it could have been: refused
CONFIG_REPLY_WITHIN_S = 0.5  # no CONFIG_REPLY this long after the send: refused (A1)
VREF_FIELD = ids.config_field_index(1, "current_vref_mv")
MAX_FIELD_DEPTH = 16  # a command's fields nested deeper are refused (the log copy recurses)
HISTORY_RUNS = 64  # routine ends kept for ``routine_results`` (P3a's record reads its strokes')
MAX_RESULT_DEPTH = 8  # a routine's result and args are kept to this depth

_STOP_SIGNALS = {int(signal.SIGTERM), int(signal.SIGINT)}
_FAULT_FLAGS = ("FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID")
_JOINT_FAULTS = ("fault", "driver_fault", "pot_stuck")
# Confirmed-off states in which a release is accepted, and in which a foreign SET_DUTY starts a
# new stream.
_SETTLED = ("nothing_sent", "confirmed", "no_boards")

Grid = Sequence[Sequence[float]]


def allowed_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The routine allow-list: ``KRABBY_ALLOWED_ROUTINES``, comma-separated, empty by default."""
    raw = (os.environ if environ is None else environ).get(ALLOWED_ROUTINES_ENV, "")
    return tuple(sorted({name.strip() for name in raw.split(",") if name.strip()}))


@dataclass(frozen=True)
class Ack:
    """The owner's answer to one command."""

    ok: bool
    reason: str | None = None
    warnings: tuple[str, ...] = ()
    seq: int | None = None  # the command's event seq in the run log
    data: Mapping[str, Any] | None = None  # a routine_start's run number, ``{"run": n}``

    def as_dict(self) -> dict[str, Any]:
        out = {"ok": self.ok, "reason": self.reason, "warnings": list(self.warnings), "seq": self.seq}
        if self.data is not None:
            out["data"] = dict(self.data)
        return out


@dataclass
class _Cmd:
    name: str
    arrival: float
    fields: dict[str, Any]
    future: concurrent.futures.Future | None
    seq: int | None = None


@dataclass
class _Stream:
    first: float
    last_ours: float | None = None
    end: float | None = None
    covered: tuple[int, ...] | None = None
    acked: set[int] = field(default_factory=set)


@dataclass
class _ConfigReq:
    """One config request a routine queued (A1)."""

    handle: int
    leg_id: int
    op: int
    page: int
    field: int
    value: int
    queued: float
    head_since: float | None = None  # when it became the first unsent request for its board
    zero_sent: float | None = None  # the first SET_DUTY with its board's row zero after queueing
    ticket: mcu_can.ConfigTicket | None = None
    reply: mcu_can.ConfigReply | None = None
    taken: float | None = None
    waiting: str = "the zero row hasn't gone out"

    def describe(self) -> dict[str, Any]:
        return {
            "handle": self.handle,
            "leg_id": self.leg_id,
            "op": ids.CONFIG_OP_NAMES.get(self.op, self.op),
            "page": self.page,
            "field": self.field,
            "value": self.value,
            "queued": self.queued,
        }


@dataclass
class _RoutineRun:
    routine: routines_mod.Routine
    owner: str
    run: int  # this owner's count of routine starts: the routine's id in the state
    source: str
    start: float  # the routine_start's arrival stamp: the time limit counts from here
    limit_s: float
    boards: tuple[int, ...]
    reboots: dict[int, int]
    # Config requests, per board, oldest first (the first one is the one sent or about to go).
    config: dict[int, deque] = field(default_factory=dict)
    handles: dict[int, _ConfigReq] = field(default_factory=dict)
    next_handle: int = 1
    # (leg, joint) -> (VREF mV this run set with an OK reply, when the owner took that reply)
    vref: dict[tuple[int, int], tuple[int, float]] = field(default_factory=dict)
    state: dict[str, Any] | None = None  # the robot state of the current tick
    tick_now: float = 0.0  # the current tick's time (the start's, until the first tick)
    # A commissioning routine's own joints, read from it once per tick (A4's one exception).
    commissioning: frozenset = frozenset()

    def pending_boards(self) -> set[int]:
        return {leg for leg, q in self.config.items() if q}


class _RoutineContext:
    """``Routine.ctx`` (``routines.RoutineContext``): the routine's way to config, on the owner's
    thread. Every call returns at once."""

    def __init__(self, owner: "BusOwner", run: _RoutineRun) -> None:
        self._owner = owner
        self._run = run

    @property
    def boards(self) -> tuple[int, ...]:
        return self._run.boards

    @property
    def owner(self) -> str:
        return self._run.owner

    @property
    def previous(self) -> dict[str, Any] | None:
        """How the routine before this one ended (``last_routine`` in the state), or None."""
        return self._owner._last_routine_view(_now())

    @property
    def calibration(self) -> calfile.Calibration:
        """The calibration file as loaded now (empty when it's missing, bad or unset)."""
        return self._owner.calibration.current.calibration

    @property
    def calibration_state(self) -> str:
        """The calibration file's state now: ``unset``, ``missing``, ``bad`` or ``ok``."""
        return self._owner.calibration.current.state

    def write_calibration(self, changes: Iterable[calfile.Change], what: str) -> concurrent.futures.Future:
        return self._owner._write_calibration(self._run, changes, what)

    def config(self, leg_id: int, op: int, page: int = 0, field: int = 0, value: int = 0) -> int:
        return self._owner._queue_config(self._run, leg_id, op, page, field, value)

    def reply(self, handle: int) -> mcu_can.ConfigReply | None:
        req = self._run.handles.get(handle)
        if req is None:
            raise KeyError(f"no config request with handle {handle!r}")
        return req.reply

    def vref_ready(self, leg_id: int, joint_id: int) -> bool:
        return self._owner._vref_ok(self._run, self._run.state or {}, leg_id, joint_id)


def _fresh(board: dict[str, Any]) -> bool:
    t_age, s_age = board.get("telemetry_age_s"), board.get("status_age_s")
    return t_age is not None and s_age is not None and t_age <= STALE_S and s_age <= STALE_S


def _stale_since(board: dict[str, Any], now: float) -> float:
    """When a board went stale: its newest TELEMETRY or STATUS stamp + 150 ms, the earlier."""
    stamps = [
        now - age + STALE_S
        for age in (board.get("telemetry_age_s"), board.get("status_age_s"))
        if age is not None and age > STALE_S
    ]
    return min(stamps, default=now)


def _first_after(board: dict[str, Any], kind: str, now: float, since: float) -> float | None:
    """B1's receive stamp of the first *kind* frame (``telemetry`` or ``status``) after *since*,
    the owner's last tick: the newest frame's when the one before it came at or before *since*,
    and *since* itself when more than one came after it (it bounds the first from below, so a
    late tick never reads shorter in the log than it was). None when none came after *since*."""
    age = board.get(f"{kind}_age_s")
    if age is None or now - age <= since:
        return None
    newest = now - age
    period = board.get(f"{kind}_period_s")
    return newest if period is None or newest - period <= since else since


def _fault_shown(board: dict[str, Any], now: float, since: float) -> float:
    """When a fault first showed: the earlier of STATUS's (node flags, ``driver_fault``,
    ``pot_stuck``) and TELEMETRY's (a joint's ``fault`` bit) first frame after *since*."""
    joints = board.get("joints") or []
    kinds = []
    if any((board.get("node_flags") or {}).get(f) for f in _FAULT_FLAGS) or any(
        j.get("driver_fault") or j.get("pot_stuck") for j in joints
    ):
        kinds.append("status")
    if any(j.get("fault") for j in joints):
        kinds.append("telemetry")
    stamps = []
    for kind in kinds:
        first = _first_after(board, kind, now, since)
        if first is None and board.get(f"{kind}_age_s") is not None:
            first = now - board[f"{kind}_age_s"]  # no frame since the last tick: the newest
        if first is not None:
            stamps.append(first)
    return min(stamps, default=now)


def _appeared_at(board: dict[str, Any], now: float, since: float) -> float:
    """When a board became present and fresh: the later of its frame kinds' first frame after a
    gap of more than 150 ms. A kind already fresh at *since* didn't gate it, and *since* (the
    last tick, when it wasn't present and fresh) bounds it from below."""
    out = since
    for kind in ("telemetry", "status"):
        first = _first_after(board, kind, now, since)
        if first is None or first == since:
            continue
        period = board.get(f"{kind}_period_s")
        if period is None or since - (first - period) > STALE_S:  # stale at *since*: it gated
            out = max(out, first)
    return out


def _faults(board: dict[str, Any]) -> list[str]:
    """What a board reports as a fault: node flags, and each joint's fault bits."""
    out = [flag for flag in _FAULT_FLAGS if (board.get("node_flags") or {}).get(flag)]
    for joint in board.get("joints") or []:
        for key in _JOINT_FAULTS:
            if joint.get(key):
                out.append(f"J{joint.get('joint_id')} {key}")
    return out


def _all_duty_zero(board: dict[str, Any]) -> bool:
    duties = [joint.get("duty") for joint in board.get("joints") or []]
    return bool(duties) and all(d is not None and d == 0 for d in duties)


class _ConfirmedOff:
    """Confirmed-off (see the module docstring). Fed by the owner's sends and foreign frames,
    evaluated from the robot state."""

    def __init__(self) -> None:
        self.stream: _Stream | None = None
        self.last_foreign: float | None = None
        self.state = "nothing_sent"
        self.boards: list[dict[str, Any]] = []

    def on_ours(self, mono: float, ending: bool, present: Iterable[int]) -> None:
        stream = self.stream
        if stream is None or stream.end is not None:
            stream = self.stream = _Stream(first=mono)
            self.state = "streaming"
        stream.last_ours = mono
        if ending:
            stream.end = mono
            stream.covered = tuple(sorted(present))
            self.state = "pending"

    def on_foreign(self, mono: float, set_duty: bool) -> bool:
        """Note a foreign frame. True if it started a stream or fell inside one of ours: the
        second-sender latch then sends its one zero frame (§6)."""
        if self.stream is not None and self.stream.end is None:
            if set_duty:
                self.last_foreign = mono if self.last_foreign is None else max(self.last_foreign, mono)
            return True
        if not set_duty:
            return False
        self.last_foreign = mono if self.last_foreign is None else max(self.last_foreign, mono)
        if self.state in _SETTLED:
            self.stream = _Stream(first=mono)
            self.state = "streaming"
            return True
        return False

    def evaluate(self, now: float, state: dict[str, Any]) -> str:
        stream = self.stream
        boards_by_leg = {b["leg_id"]: b for b in state.get("boards", [])}
        if stream is None:
            self.state, self.boards = "nothing_sent", []
            return self.state
        # Acknowledgement: a STATUS received after the stream's first frame with CMD_TIMEOUT clear.
        for leg_id, board in boards_by_leg.items():
            s_age = board.get("status_age_s")
            if s_age is None or leg_id in stream.acked:
                continue
            if now - s_age > stream.first and (board.get("node_flags") or {}).get("CMD_TIMEOUT") is False:
                stream.acked.add(leg_id)
        if stream.end is None:
            self.state, self.boards = "streaming", []
            return self.state
        if not stream.covered:
            self.state, self.boards = "no_boards", []
            return self.state
        evidence = stream.last_ours if stream.last_ours is not None else stream.end
        if self.last_foreign is not None:
            evidence = max(evidence, self.last_foreign)
        results = []
        for leg_id in stream.covered:
            ok, reason = self._board_off(boards_by_leg.get(leg_id) or {}, now, stream, evidence)
            results.append(
                {
                    "leg_id": leg_id,
                    "confirmed": ok,
                    "reason": reason,
                    "faults": _faults(boards_by_leg.get(leg_id) or {}),
                }
            )
        self.boards = results
        if all(r["confirmed"] for r in results):
            self.state = "confirmed"
        elif now - stream.end < CONFIRM_WINDOW_S:
            self.state = "pending"
        else:
            self.state = "not_confirmed"
        return self.state

    @staticmethod
    def _board_off(
        board: dict[str, Any], now: float, stream: _Stream, evidence: float
    ) -> tuple[bool, str | None]:
        if not board.get("present") or not _fresh(board):
            return False, "silent"
        t_stamp = now - board["telemetry_age_s"]
        s_stamp = now - board["status_age_s"]
        zero = _all_duty_zero(board)
        reboot_age = board.get("last_reboot_age_s")
        if reboot_age is not None and now - reboot_age > evidence and t_stamp > evidence and zero:
            return True, None  # a board fresh from boot doesn't drive before a SET_DUTY
        if board["leg_id"] not in stream.acked:
            return False, "never acknowledged the stream"
        if not (s_stamp > evidence and t_stamp > evidence):
            return False, "no TELEMETRY and STATUS since the stop yet"
        if not (board.get("node_flags") or {}).get("CMD_TIMEOUT"):
            return False, "CMD_TIMEOUT clear"
        if not zero:
            return False, "duty nonzero"
        return True, None

    def as_dict(self) -> dict[str, Any]:
        stream = self.stream
        out: dict[str, Any] = {"state": self.state, "boards": copy.deepcopy(self.boards)}
        if self.state == "not_confirmed":
            out["warning"] = NOT_CONFIRMED_WARNING
        if stream is not None:
            out["stream"] = {
                "first": stream.first,
                "end": stream.end,
                "covered": list(stream.covered) if stream.covered is not None else None,
            }
        return out


class BusOwner:
    """The one sender of SET_DUTY (see the module docstring).

    *sdk* is a connected ``KrabbyMCUCANSDK``; nothing else may send on it while the owner runs.
    *cap* is the sticks' duty cap (``--stm-max-duty``): every teleop grid is clamped to it.
    *routine_cap* is the routines' ceiling (``--stm-routine-max-duty``; default *cap*): every
    routine grid is clamped to it.
    *calibration* is the calibration file's store (default: ``$KRABBY_CALIBRATION_FILE``); its
    joints are the commissioned ones.
    *teleop_source* returns the newest teleop command's 18 wire duties (leg 1..6, joint 1..3), or
    None; it is called on every wake, so the command socket is drained in every state.
    *allowed* is the routine allow-list (default: ``KRABBY_ALLOWED_ROUTINES``).
    *on_fatal* is called once, from the owner's thread, after a fatal error.
    *fatal_exit_grace_s*: if set, a daemon timer calls ``os._exit(1)`` that long after a fatal
    error (the HAL sets it; tests leave it None).
    """

    def __init__(
        self,
        sdk: Any,
        *,
        cap: float,
        routine_cap: float | None = None,
        calibration: calfile.CalibrationStore | None = None,
        teleop_source: Callable[[], Sequence[float] | None] | None = None,
        run_log: Any = None,
        allowed: Iterable[str] | None = None,
        registry: Mapping[str, type[routines_mod.Routine]] | None = None,
        on_fatal: Callable[[BaseException], None] | None = None,
        fatal_exit_grace_s: float | None = None,
        forward_signal_fd: int | None = None,
    ) -> None:
        cap = float(cap)
        if not math.isfinite(cap) or not 0.0 <= cap <= 1.0:
            raise ValueError(f"cap must be within 0..1, got {cap!r}")
        routine_cap = cap if routine_cap is None else float(routine_cap)
        if not math.isfinite(routine_cap) or not 0.0 <= routine_cap <= 1.0:
            raise ValueError(f"routine_cap must be within 0..1, got {routine_cap!r}")
        self._sdk = sdk
        self.cap = cap
        self.routine_cap = routine_cap
        self.calibration = calibration if calibration is not None else calfile.CalibrationStore.from_env()
        self._calibration_seen: int | None = None
        self._mask_now: dict[tuple[int, int], str] = {}
        self._mask_logged: tuple | None = None
        self._teleop_source = teleop_source
        self._log = run_log if run_log is not None else run_log_mod.off()
        self.allowed = tuple(sorted(set(allowed_from_env() if allowed is None else allowed)))
        self._registry = dict(routines_mod.REGISTRY if registry is None else registry)
        self._on_fatal = on_fatal
        self._fatal_exit_grace_s = fatal_exit_grace_s
        self._forward_fd = forward_signal_fd

        self._queue: deque[_Cmd] = deque()
        self._wake_r, self._wake_w = os.pipe()
        self._sig_r, self._sig_w = os.pipe()
        for fd in (self._wake_r, self._wake_w, self._sig_r, self._sig_w):
            os.set_blocking(fd, False)

        self.mode = "stopped"
        self._latch: dict[str, Any] = {"reason": "HAL started", "source": "start", "arrival": _now()}
        self._routine: _RoutineRun | None = None
        self._confirm = _ConfirmedOff()
        self._override_seen_off = False
        self._teleop_pending: tuple[float, ...] | None = None
        self._teleop_streaming = False
        self._teleop_last_cmd: float | None = None
        self._teleop_dropped = 0
        self._teleop_malformed = 0
        self._foreign_seq = 0
        self._failed_reason: str | None = None
        # Set by SIGTERM or SIGINT: the process is going down, so nothing may drive again.
        self._terminating: str | None = None
        self._closing = False
        self._closed = False
        self._stop_flag = False
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._status: dict[str, Any] = {}
        self._last_tick: float | None = None
        self._worst_period = 0.0
        self._worst_duration = 0.0
        self._ticks = 0
        self._last_confirm_logged: tuple | None = None
        self._last_state: dict[str, Any] | None = None
        self._current: _Cmd | None = None  # the command being processed, for _fatal
        self._runs = 0  # routine starts accepted
        self._last_routine: dict[str, Any] | None = None  # how the last routine ended
        # The last HISTORY_RUNS routine ends, oldest first: a tuple replaced, never changed in
        # place, so another thread reads it with one attribute read (``routine_results``).
        self._history: tuple[dict[str, Any], ...] = ()
        self._publish_status(_now())

    # -- the API: any thread, never blocking --

    @property
    def signal_fd(self) -> int:
        """A non-blocking pipe for ``signal.set_wakeup_fd``: a signal wakes the owner at once."""
        return self._sig_w

    @property
    def failed(self) -> bool:
        return self.mode == "failed"

    def stop(self, source: str, reason: str = "STOP", arrival: float | None = None) -> concurrent.futures.Future:
        return self._submit("stop", arrival, source=source, reason=reason)

    def release(self, source: str, arrival: float | None = None) -> concurrent.futures.Future:
        return self._submit("release", arrival, source=source)

    def routine_start(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
        *,
        limit_s: float,
        owner: str,
        source: str,
        arrival: float | None = None,
    ) -> concurrent.futures.Future:
        return self._submit(
            "routine_start",
            arrival,
            routine=name,
            args=dict(args or {}),
            limit_s=limit_s,
            owner=owner,
            source=source,
        )

    def routine_stop(self, source: str, arrival: float | None = None) -> concurrent.futures.Future:
        """End the running routine, latched, if *source* is its owner."""
        return self._submit("routine_stop", arrival, source=source)

    def owner_gone(self, owner: str, reason: str, arrival: float | None = None) -> concurrent.futures.Future:
        return self._submit("owner_gone", arrival, owner=owner, reason=reason)

    def teleop_override(self, on: bool, arrival: float | None = None) -> None:
        self._submit("teleop_override", arrival, on=bool(on), want_future=False)

    def status(self) -> dict[str, Any]:
        """The owner's state as plain JSON types (for B4b's state message)."""
        with self._state_lock:
            return copy.deepcopy(self._status)

    def start(self) -> "BusOwner":
        if self._thread is None:
            loaded = self.calibration.current
            self._log.update_manifest(
                control_core={
                    "cap": self.cap,
                    "routine_cap": self.routine_cap,
                    "allowed_routines": list(self.allowed),
                    "tick_s": TICK_S,
                    "calibration": loaded.as_dict(),
                }
            )
            self._log.event(
                "bus_owner",
                what="started",
                cap=self.cap,
                routine_cap=self.routine_cap,
                allowed_routines=list(self.allowed),
            )
            self._note_calibration()
            self._thread = threading.Thread(target=self._run, name="bus-owner", daemon=True)
            self._thread.start()
        return self

    def close(self, reason: str = "HAL closing") -> bool:
        """STOP if not already stopped, end the thread and join it (2 s). Idempotent.

        Returns False if the thread is still running after the join: its queued close stays
        queued, so the thread latches Stopped and ends when it resumes, and its signal pipe
        must stay the process's wakeup fd until then."""
        if self._closed:
            return self._thread is None or not self._thread.is_alive()
        self._closing = True
        if self._thread is not None and self._thread.is_alive():
            self._submit("close", None, reason=reason, want_future=False)
            self._thread.join(CLOSE_JOIN_S)
            if self._thread.is_alive():
                logger.error("bus owner thread did not end within %.1f s", CLOSE_JOIN_S)
        elif self.mode != "failed":
            try:
                self._process(_Cmd("close", _now(), {"reason": reason}, None))
                self._publish_status(_now())
            except Exception as exc:  # noqa: BLE001 - close must not raise
                self._fatal(exc)
        self._closed = True
        self._refuse_queued("bus owner closed")
        try:
            self.calibration.close()  # a write in progress finishes first (it was confirmed)
        except Exception:  # noqa: BLE001 - close must not raise
            logger.exception("bus owner: closing the calibration store failed")
        if self._thread is None or not self._thread.is_alive():
            for fd in (self._wake_r, self._wake_w, self._sig_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
        # The signal pipe's write end stays open: it may still be the process's wakeup fd.
        return self._thread is None or not self._thread.is_alive()

    # -- one wake's work, on the owner's thread (``step`` drives it in tests) --

    def step(self, now: float | None = None, *, signals: Iterable[int] = (), tick: bool = True) -> None:
        """Do one wake's work at *now* (default: the clock), as the owner's thread does."""
        self._drain_fd(self._wake_r)
        signals = list(signals) + self._drain_fd(self._sig_r)
        self._wake(_now() if now is None else now, signals, tick)

    def _run(self) -> None:
        next_tick = _now()
        try:
            while not self._stop_flag:
                timeout = max(0.0, next_tick - _now())
                ready, _, _ = select.select([self._wake_r, self._sig_r], [], [], timeout)
                signals = self._drain_fd(self._sig_r) if self._sig_r in ready else []
                if self._wake_r in ready:
                    self._drain_fd(self._wake_r)
                now = _now()
                tick = now >= next_tick
                self._wake(now, signals, tick)
                if tick:
                    next_tick += TICK_S
                    after = _now()
                    if next_tick < after:  # fell behind: resync, no catch-up burst
                        next_tick = after + TICK_S
        except Exception as exc:  # noqa: BLE001 - the loop itself must never die quietly
            self._fatal(exc)

    def _wake(self, now: float, signals: list[int], tick: bool) -> None:
        if self.mode == "failed":
            self._refuse_queued(f"bus owner failed: {self._failed_reason}")
            return
        try:
            started = _now()
            self._drain_teleop(now)
            for signum in signals:
                self._on_signal(signum, now)
            while self._queue:
                self._process(self._queue.popleft())
                if self._stop_flag:  # closed: nothing queued behind the close is carried out
                    self._refuse_queued("bus owner closed")
                    break
            if tick and not self._stop_flag:
                self._tick(now)
                self._ticks += 1
                if self._last_tick is not None:
                    self._worst_period = max(self._worst_period, now - self._last_tick)
                self._last_tick = now
                self._worst_duration = max(self._worst_duration, _now() - started)
            self._publish_status(now)
        except Exception as exc:  # noqa: BLE001 - any error here is fatal (decision 9)
            self._fatal(exc)

    # -- commands --

    def _submit(self, name: str, arrival: float | None, *, want_future: bool = True, **fields: Any):
        arrival = _now() if arrival is None else float(arrival)
        future: concurrent.futures.Future | None = concurrent.futures.Future() if want_future else None
        if self.mode == "failed" or self._closed:
            if future is not None:
                why = f"bus owner failed: {self._failed_reason}" if self.mode == "failed" else "bus owner closed"
                future.set_result(Ack(False, why))
            return future
        self._queue.append(_Cmd(name, arrival, fields, future))
        if self.mode == "failed" or self._closed:
            # It failed or closed while this was queued: nothing will process the queue now.
            self._refuse_queued("bus owner failed" if self.mode == "failed" else "bus owner closed")
            return future
        try:
            os.write(self._wake_w, b"\x00")
        except (BlockingIOError, OSError):
            pass  # the pipe is full or closed: the owner is awake (or gone) anyway
        return future

    def _process(self, cmd: _Cmd) -> None:
        handler = getattr(self, f"_cmd_{cmd.name}")
        if _nested_over(cmd.fields, MAX_FIELD_DEPTH):
            # A routine's arguments come from a commander as parsed JSON, which can nest about a
            # thousand deep: copying them for the log would overflow the stack on this thread.
            too_deep = f"fields nested deeper than {MAX_FIELD_DEPTH} levels"
            cmd.seq = self._log.event("cmd", name=cmd.name, arrival=cmd.arrival, refused=too_deep)
            handler = lambda _cmd: Ack(False, too_deep)  # noqa: E731
        elif cmd.name != "teleop_override":
            cmd.seq = self._log.event("cmd", name=cmd.name, arrival=cmd.arrival, **_jsonable(cmd.fields))
        self._current = cmd
        ack = handler(cmd)
        self._current = None
        if ack is None:
            return
        ack = Ack(ack.ok, ack.reason, ack.warnings, cmd.seq, ack.data)
        self._log.event("ack", cmd_seq=cmd.seq, name=cmd.name, ok=ack.ok, reason=ack.reason, warnings=list(ack.warnings))
        if cmd.future is not None and not cmd.future.done():
            self._publish_status(_now())  # a caller reading status after its Ack sees the change
            cmd.future.set_result(ack)

    def _cmd_stop(self, cmd: _Cmd) -> Ack:
        reason = str(cmd.fields.get("reason") or "STOP")
        self._latch_stop(reason, str(cmd.fields.get("source")), cmd.arrival)
        return Ack(True)

    def _cmd_close(self, cmd: _Cmd) -> None:
        if self.mode not in ("stopped", "failed"):
            self._latch_stop(str(cmd.fields.get("reason") or "HAL closing"), "close", cmd.arrival)
        self._stop_flag = True
        self._log.event("bus_owner", what="closed", mode=self.mode)
        return None

    def _cmd_release(self, cmd: _Cmd) -> Ack:
        if self._terminating:
            return Ack(False, f"the HAL is stopping ({self._terminating})")
        if self.mode != "stopped":
            return Ack(False, f"not stopped (mode {self.mode})")
        now = _now()
        state = self._read_state(now)
        # A foreign frame since the last tick latches (and restarts the stream), and refuses.
        found = self._check_foreign(state, [b["leg_id"] for b in state["boards"] if b["present"]])
        if found is not None:
            return Ack(False, f"{found} (since the last tick)")
        confirmed = self._confirm.evaluate(now, state)
        if confirmed not in _SETTLED:
            unconfirmed = [b for b in self._confirm.boards if not b["confirmed"]]
            names = ", ".join(f"board {b['leg_id']} ({b['reason']})" for b in unconfirmed)
            return Ack(False, f"not confirmed off ({confirmed})" + (f": {names}" if names else ""))
        self._set_mode("teleop", f"release from {cmd.fields.get('source')}")
        self._arm_override()
        return Ack(True)

    def _cmd_routine_start(self, cmd: _Cmd) -> Ack:
        f = cmd.fields
        name = str(f.get("routine"))
        if self._terminating:
            return Ack(False, f"the HAL is stopping ({self._terminating})")
        if self.mode != "teleop":
            return Ack(False, f"routines start only in teleop (mode {self.mode})")
        cls = self._registry.get(name)
        if cls is None:
            return Ack(False, f"unknown routine {name!r}")
        if name not in self.allowed:
            return Ack(False, f"routine {name!r} is not on the allow-list ({ALLOWED_ROUTINES_ENV})")
        try:
            routine = cls(f.get("args") or {})
        except (ValueError, TypeError, OverflowError) as exc:
            return Ack(False, f"bad arguments: {exc}")
        limit_s = f.get("limit_s")
        try:
            limit_ok = (
                not isinstance(limit_s, bool)
                and isinstance(limit_s, (int, float))
                and math.isfinite(float(limit_s))
                and 0.0 < float(limit_s) <= cls.max_limit_s
            )
        except OverflowError:  # an int too big for a float
            limit_ok = False
        if not limit_ok:
            try:
                got = repr(limit_s)
            except ValueError:  # an int past Python's digit limit for str()
                got = f"an int of {limit_s.bit_length()} bits"
            return Ack(False, f"limit_s must be in (0, {cls.max_limit_s:g}], got {got}")
        owner = f.get("owner")
        if not isinstance(owner, str) or not owner:
            return Ack(False, "no owner given")
        now = _now()
        state = self._read_state(now)
        fresh = [b for b in state["boards"] if b["present"] and _fresh(b)]
        if not fresh:
            return Ack(False, "no board is present and fresh")
        faulted = [f"board {b['leg_id']}: {', '.join(_faults(b))}" for b in fresh if _faults(b)]
        if faulted:
            return Ack(False, "faulted: " + "; ".join(faulted))
        warnings = []
        if self._log.state == "down":
            warnings.append(f"run log down: {self._log.health().get('reason')}")
        boards = tuple(b["leg_id"] for b in fresh)
        run = self._routine = _RoutineRun(
            routine=routine,
            owner=owner,
            run=self._runs + 1,
            source=str(f.get("source")),
            start=cmd.arrival,
            limit_s=float(limit_s),
            boards=boards,
            reboots={b["leg_id"]: int(b.get("reboots") or 0) for b in fresh},
            tick_now=cmd.arrival,  # a request queued from bind() counts its wait from the start
        )
        try:
            routine.bind(_RoutineContext(self, run))
        except Exception as exc:  # noqa: BLE001 - an error in bind() refuses the start (nothing was sent)
            logger.exception("routine %s failed in bind", name)
            self._routine = None
            self._abandon_config(run, "error in routine's bind")
            return Ack(False, f"error in routine: {exc!r}")
        self._runs = run.run
        self._teleop_pending = None
        self._teleop_streaming = False
        self._set_mode("routine", f"routine_start {name} from {f.get('source')}")
        self._log.event(
            "routine_start",
            name=name,
            args=routine.describe(),
            owner=owner,
            source=str(f.get("source")),
            limit_s=float(limit_s),
            boards=list(boards),
            run=run.run,
            warnings=warnings,
        )
        return Ack(True, warnings=tuple(warnings), data={"run": run.run})

    def _cmd_routine_stop(self, cmd: _Cmd) -> Ack:
        if self.mode != "routine":
            return Ack(False, f"no routine running (mode {self.mode})")
        source = cmd.fields.get("source")
        if self._routine is not None and source != self._routine.owner:
            return Ack(False, f"the routine is {self._routine.owner}'s, not {source}'s")
        self._end_routine(f"routine_stop from {cmd.fields.get('source')}", latch=True, arrival=cmd.arrival)
        return Ack(True)

    def _cmd_owner_gone(self, cmd: _Cmd) -> Ack:
        owner = cmd.fields.get("owner")
        reason = cmd.fields.get("reason")
        self._log.event("owner", owner=owner, what="gone", reason=reason, arrival=cmd.arrival)
        if self.mode == "routine" and self._routine is not None and self._routine.owner == owner:
            self._end_routine(f"owner gone: {owner} ({reason})", latch=True, arrival=cmd.arrival)
            return Ack(True)
        return Ack(True, warnings=(f"{owner} owned no routine",))

    def _cmd_teleop_override(self, cmd: _Cmd) -> None:
        if not cmd.fields.get("on") and not self._override_seen_off:
            # The page pushes a frame's command before it reports that frame's override (B4b).
            # Drain first, so a command pushed while the override was on, but not yet read at
            # this wake's start, is dropped here instead of counting after the override is off.
            self._drain_teleop(_now())
            self._override_seen_off = True
            self._log.event("teleop", what="override seen off", dropped=self._teleop_dropped)
        return None

    # -- signals --

    def _on_signal(self, signum: int, now: float) -> None:
        if self._forward_fd is not None:
            try:
                os.write(self._forward_fd, bytes([signum & 0xFF]))
            except OSError:
                pass  # the run log's pipe is full or gone: its own handler path still logs it
        if signum in _STOP_SIGNALS:
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            self._terminating = f"signal {name}"
            self._latch_stop(f"signal {name}", "signal", now)

    # -- teleop --

    def _arm_override(self) -> None:
        self._override_seen_off = False
        self._teleop_pending = None
        self._teleop_streaming = False
        self._teleop_last_cmd = None

    def _drain_teleop(self, now: float) -> None:
        if self._teleop_source is None:
            return
        duties = self._teleop_source()
        if duties is None:
            return
        try:
            values = tuple(float(v) for v in duties)
        except (TypeError, ValueError):
            values = ()
        if len(values) != 18 or not all(math.isfinite(v) for v in values):
            self._teleop_malformed += 1
            if self._teleop_malformed in (1, 10, 100) or self._teleop_malformed % 1000 == 0:
                logger.warning("teleop command dropped as malformed (%d so far)", self._teleop_malformed)
            return
        if self.mode != "teleop" or not self._override_seen_off:
            self._teleop_dropped += 1
            return
        self._teleop_pending = values
        self._teleop_last_cmd = now

    def _tick_teleop(self, now: float, present: Iterable[int]) -> None:
        if self._teleop_pending is not None:
            values, self._teleop_pending = self._teleop_pending, None
            grid = [
                tuple(0.0 if (leg, j) in self._mask_now else values[(leg - 1) * 3 + j - 1] for j in ids.JOINT_IDS)
                for leg in ids.LEG_IDS
            ]
            self._send(grid, ending=False, present=present)
            self._teleop_streaming = True
        elif (
            self._teleop_streaming
            and self._teleop_last_cmd is not None
            and now - self._teleop_last_cmd >= IDLE_ZERO_S
        ):
            self._send(routines_mod.ZERO_GRID, ending=True, present=present)
            self._teleop_streaming = False

    # -- the tick --

    def _tick(self, now: float) -> None:
        state = self._read_state(now)
        present = [b["leg_id"] for b in state["boards"] if b["present"]]
        self._check_foreign(state, present)
        self._note_calibration()
        run = self._routine if self.mode == "routine" else None
        if run is not None and not self._read_commissioning(run, now):
            run = None  # the routine ended, latched
        self._mask_now = self._mask(state, run)
        self._note_mask(state)
        if self.mode == "routine":
            self._tick_routine(now, state, present)
        elif self.mode == "teleop":
            self._tick_teleop(now, present)
        self._confirm.evaluate(now, state)
        self._log_confirmed()

    def _tick_routine(self, now: float, state: dict[str, Any], present: list[int]) -> None:
        run = self._routine
        assert run is not None
        by_leg = {b["leg_id"]: b for b in state["boards"]}
        # Each guard's stop is stamped with its trigger: the limit's moment, or B1's receive
        # stamp of the first frame that showed it since the last tick (bounded by that tick).
        since = run.start if self._last_tick is None else max(self._last_tick, run.start)
        reason, trigger = None, now
        if now >= run.start + run.limit_s:
            reason, trigger = f"time limit ({run.limit_s:g} s)", run.start + run.limit_s
        for leg_id in run.boards:
            if reason:
                break
            board = by_leg.get(leg_id) or {}
            if not _fresh(board):
                reason, trigger = f"board {leg_id} stale", _stale_since(board, now)
            elif _faults(board):
                reason = f"board {leg_id} faulted: {', '.join(_faults(board))}"
                trigger = _fault_shown(board, now, since)
            elif int(board.get("reboots") or 0) > run.reboots.get(leg_id, 0):
                reason = f"board {leg_id} rebooted"
                reboot_age = board.get("last_reboot_age_s")
                trigger = now if reboot_age is None else now - reboot_age
        if reason is None:
            for board in state["boards"]:
                if board["leg_id"] not in run.boards and board["present"] and _fresh(board):
                    reason = f"board {board['leg_id']} appeared"
                    trigger = _appeared_at(board, now, since)
                    break
        if reason is not None:
            self._end_routine(reason, latch=True, arrival=trigger)
            return
        run.state, run.tick_now = state, now
        refused = self._service_config(run, now)
        if refused is not None:
            self._end_routine(refused, latch=True, arrival=now)
            return
        try:
            grid = run.routine.tick(now, now - run.start, state)
            if grid is not None:
                grid = self._routine_grid(grid, run, state)
        except routines_mod.RoutineLatch as exc:  # a limit the routine watches: latched, not an error
            self._end_routine(str(exc), latch=True, arrival=now)
            return
        except Exception as exc:  # noqa: BLE001 - an error in the routine ends it, latched
            logger.exception("routine %s failed", run.routine.name)
            self._end_routine(f"error in routine: {exc!r}", latch=True, arrival=now)
            return
        if grid is None:
            self._end_routine("planned end", latch=False, arrival=now)
            return
        sent_at = self._send(grid, ending=False, present=present, cap=self.routine_cap)
        refused = self._send_config(run, sent_at)
        if refused is not None:
            self._end_routine(refused, latch=True, arrival=_now())

    def _routine_grid(self, grid: Grid, run: _RoutineRun, state: dict[str, Any]) -> list[tuple[float, float, float]]:
        """The grid as it goes out: zero for boards not driven or with config pending, and for
        joints not commissioned; and every nonzero duty on a joint whose VREF this run set and
        read back (else ``ValueError``: an error in the routine)."""
        rows = [tuple(float(v) for v in row) for row in grid]
        if len(rows) != 6 or any(len(row) != 3 for row in rows):
            raise ValueError("a routine grid must be 6 rows of 3 duties")
        if not all(math.isfinite(v) for row in rows for v in row):
            raise ValueError("a routine grid value isn't a finite number")
        driven = set(run.boards) - run.pending_boards()
        out = []
        for leg_id in ids.LEG_IDS:
            if leg_id not in driven:
                out.append((0.0, 0.0, 0.0))
                continue
            row = []
            for joint_id in ids.JOINT_IDS:
                value = rows[leg_id - 1][joint_id - 1]
                if (leg_id, joint_id) in self._mask_now:
                    value = 0.0
                elif value != 0.0 and not self._vref_ok(run, state, leg_id, joint_id):
                    raise ValueError(
                        f"joint {leg_id}.{joint_id} driven before this routine set its VREF and "
                        "the board's STATUS showed it"
                    )
                row.append(value)
            out.append((row[0], row[1], row[2]))
        return out

    def _end_routine(self, reason: str, *, latch: bool, arrival: float) -> None:
        run = self._routine
        self._routine = None
        name = run.routine.name if run is not None else None
        if latch:
            self._latch_stop(reason, "routine", arrival, routine_end=(name, run))
        else:
            self._send(routines_mod.ZERO_GRID, ending=True)
            self._abandon_config(run, reason)
            result = self._note_end(run, reason, latched=False)
            self._log.event("routine_end", name=name, run=run.run if run else None, reason=reason, latched=False, result=result)
            self._set_mode("teleop", f"routine {name}: {reason}")
            self._arm_override()

    def _latch_stop(self, reason: str, source: str, arrival: float, routine_end: tuple | None = None) -> None:
        """STOP: end any routine, one zero frame on every bus (best effort), latch Stopped."""
        if routine_end is None and self.mode == "routine" and self._routine is not None:
            routine_end = (self._routine.routine.name, self._routine)
            self._routine = None
        try:
            failed = self._sdk.stop()
        finally:
            if routine_end is not None:  # after the zero went out, even if sending it raised
                self._abandon_config(routine_end[1], reason)
        sent_at = _now()
        if routine_end is not None:
            result = self._note_end(routine_end[1], reason, latched=True)
            run_no = routine_end[1].run if routine_end[1] is not None else None
            self._log.event("routine_end", name=routine_end[0], run=run_no, reason=reason, latched=True, result=result, sync=True)
        self._confirm.on_ours(sent_at, True, self._present_now(sent_at))
        self._teleop_pending = None
        self._teleop_streaming = False
        self._latch = {"reason": reason, "source": source, "arrival": arrival}
        self._log.event("stop", reason=reason, source=source, arrival=arrival, sent=sent_at, sync=True)
        if self.mode != "stopped":
            self._set_mode("stopped", reason)
        if failed:
            # Every bus that works got its zero; a failed send still exits the HAL (decision 9).
            raise mcu_can.CanSendError(failed[0], OSError("STOP's zero frame failed"))

    def _check_foreign(self, state: dict[str, Any], present: list[int]) -> str | None:
        """Latch on any frame from another sender since the last look; its reason, or None."""
        found = self._sdk.foreign_frames_since(self._foreign_seq)
        self._foreign_seq = found.last_seq
        if not found.events and not found.dropped:
            return None
        zero = False
        for event in found.events:
            if self._confirm.on_foreign(event.mono, event.name == "SET_DUTY"):
                zero = True
        if found.dropped and not found.events:
            zero = zero or self._confirm.on_foreign(_now(), True)
        first = found.events[0] if found.events else None
        what = f"{first.name} on {first.channel}" if first else f"{found.dropped} frames (not kept)"
        reason = f"second sender: {what}"
        arrival = first.mono if first else _now()
        if zero or self.mode != "stopped":
            self._latch_stop(reason, "second sender", arrival)
        elif not str(self._latch.get("reason", "")).startswith("second sender"):
            self._latch = {"reason": reason, "source": "second sender", "arrival": arrival}
            self._log.event("stop", reason=reason, source="second sender", arrival=arrival, sent=None, sync=True)
        return reason

    # -- config requests (A1, A2) --

    def _queue_config(self, run: _RoutineRun, leg_id: Any, op: Any, page: Any, field: Any, value: Any) -> int:
        """``ctx.config``: check and queue one request; its handle. Raises on a bad request."""
        if run is not self._routine:
            raise RuntimeError("the routine has ended")
        for name, v in (("leg_id", leg_id), ("op", op), ("page", page), ("field", field), ("value", value)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"config {name} must be an integer, got {v!r}")
        if leg_id not in run.boards:
            raise ValueError(f"config to board {leg_id}, which this routine doesn't drive {list(run.boards)}")
        if op not in ids.CONFIG_OPS:
            raise ValueError(f"unknown config op {op!r}")
        if page not in ids.CONFIG_PAGES and not (op == ids.CONFIG_OP_DEFAULTS and page == ids.CONFIG_PAGE_ALL):
            raise ValueError(f"config page {page!r} out of range")
        if not 0 <= field <= ids.CONFIG_FIELD_MAX:
            raise ValueError(f"config field {field!r} out of range")
        if not -(2**31) <= value < 2**31:
            raise ValueError(f"config value {value!r} isn't an int32")
        req = _ConfigReq(run.next_handle, leg_id, op, page, field, value, queued=run.tick_now)
        run.next_handle += 1
        queue = run.config.setdefault(leg_id, deque())
        if not queue:
            req.head_since = run.tick_now
        queue.append(req)
        run.handles[req.handle] = req
        self._log.event("config_request", what="queued", **req.describe())
        return req.handle

    def _service_config(self, run: _RoutineRun, now: float) -> str | None:
        """Before the routine's tick: take arrived replies; a refusal's reason on a timeout."""
        for leg_id, queue in run.config.items():
            if not queue:
                continue
            req = queue[0]
            if req.ticket is not None:
                reply = self._sdk.config_poll(req.ticket)
                if reply is not None:
                    queue.popleft()
                    req.reply, req.taken = reply, now
                    self._note_vref(run, req, now)
                    self._log.event(
                        "config_reply",
                        **req.describe(),
                        seq=reply.seq,
                        result=reply.result_name,
                        reply_value=reply.value,
                        latency_s=now - req.ticket.sent_mono,
                    )
                    if queue:
                        queue[0].head_since = now
                elif now - req.ticket.sent_mono >= CONFIG_REPLY_WITHIN_S:
                    op = ids.CONFIG_OP_NAMES.get(req.op, req.op)
                    return f"no CONFIG_REPLY from board {leg_id} to {op} page {req.page} field {req.field} within {CONFIG_REPLY_WITHIN_S:g} s"
            elif req.head_since is not None and now - req.head_since >= CONFIG_SEND_WITHIN_S:
                self._log.event("config_request", what="refused", reason=req.waiting, **req.describe())
                return f"config request to board {leg_id} not sent within {CONFIG_SEND_WITHIN_S:g} s: {req.waiting}"
        return None

    def _send_config(self, run: _RoutineRun, zero_sent: float) -> str | None:
        """After the grid went out: send each board's next request whose conditions hold."""
        unsent = False
        for queue in run.config.values():
            for req in queue:
                if req.zero_sent is None:
                    req.zero_sent = zero_sent  # every board with a request pending got a zero row
            unsent = unsent or bool(queue and queue[0].ticket is None)
        if not unsent:
            return None
        now = _now()
        state = self._read_state(now)  # the newest frames: this tick's may be 20 ms old
        by_leg = {b["leg_id"]: b for b in state["boards"]}
        for leg_id, queue in run.config.items():
            if not queue or queue[0].ticket is not None:
                continue
            req = queue[0]
            verdict, why = self._config_ready(run, req, by_leg.get(leg_id) or {}, now)
            if verdict == "refuse":
                self._log.event("config_request", what="refused", reason=why, **req.describe())
                return f"config request to board {leg_id} refused: {why}"
            if verdict == "wait":
                req.waiting = why
                continue
            req.ticket = self._sdk.config_send(leg_id, req.op, req.page, req.field, req.value)
            self._log.event(
                "config_request", what="sent", seq=req.ticket.seq, sent=req.ticket.sent_mono, **req.describe()
            )
        return None

    def _config_ready(self, run: _RoutineRun, req: _ConfigReq, board: dict[str, Any], now: float) -> tuple[str, str | None]:
        """``("go", None)``, ``("wait", why)`` or ``("refuse", why)`` for the board's next request."""
        if req.zero_sent is None:
            return "wait", "the zero row hasn't gone out"
        t_age, s_age = board.get("telemetry_age_s"), board.get("status_age_s")
        if not board.get("present") or t_age is None or now - t_age <= req.zero_sent:
            return "wait", "no TELEMETRY since the zero row went out"
        if s_age is None or now - s_age <= req.zero_sent:
            return "wait", "no STATUS since the zero row went out"
        faults = _faults(board)
        if faults:
            return "refuse", "the board shows " + ", ".join(faults) + " (a write would clear it)"
        flags = board.get("node_flags") or {}
        if flags.get("NO_CONFIG") is not False and not self._commissions_board(run, req.leg_id):
            return "refuse", "the board shows NO_CONFIG (only commissioning configures it)"
        if not _all_duty_zero(board):
            duties = [j.get("duty") for j in board.get("joints") or []]
            return "wait", f"applied duty not 0 ({duties})"
        return "go", None

    def _read_commissioning(self, run: _RoutineRun, now: float) -> bool:
        """Read a commissioning routine's joints for this tick; an error there is an error in the
        routine (ended latched, False)."""
        if not run.routine.commissioning:
            run.commissioning = frozenset()
            return True
        try:
            run.commissioning = _commissioning_pairs(run.routine.commissioning_joints())
        except Exception as exc:  # noqa: BLE001 - an error in the routine ends it, latched
            logger.exception("routine %s failed", run.routine.name)
            self._end_routine(f"error in routine: {exc!r}", latch=True, arrival=now)
            return False
        return True

    @staticmethod
    def _commissions_board(run: _RoutineRun, leg_id: int) -> bool:
        return any(leg == leg_id for leg, _ in run.commissioning)

    @staticmethod
    def _note_vref(run: _RoutineRun, req: _ConfigReq, now: float) -> None:
        reply = req.reply
        if req.op == ids.CONFIG_OP_SET and req.page in ids.JOINT_IDS and req.field == VREF_FIELD:
            if reply is not None and reply.ok and reply.value == req.value:
                run.vref[(req.leg_id, req.page)] = (req.value, now)
            else:
                run.vref.pop((req.leg_id, req.page), None)
        elif req.op in (ids.CONFIG_OP_LOAD, ids.CONFIG_OP_DEFAULTS):
            for joint_id in ids.JOINT_IDS:
                run.vref.pop((req.leg_id, joint_id), None)

    @staticmethod
    def _vref_ok(run: _RoutineRun, state: dict[str, Any], leg_id: int, joint_id: int) -> bool:
        """This run set the joint's VREF (OK reply) and a STATUS received after the owner took
        that reply shows its DAC code."""
        record = run.vref.get((leg_id, joint_id))
        if record is None:
            return False
        vref_mv, taken = record
        board = next((b for b in state.get("boards", []) if b.get("leg_id") == leg_id), None)
        if board is None or board.get("status_age_s") is None or "now" not in state:
            return False
        if state["now"] - board["status_age_s"] <= taken:
            return False
        joints = board.get("joints") or []
        code = joints[joint_id - 1].get("dac_code") if len(joints) >= joint_id else None
        return code == calfile.vref_dac_code(vref_mv)

    def _abandon_config(self, run: _RoutineRun | None, reason: str) -> None:
        """The routine ended: nothing more of its config goes out, and a late reply is dropped."""
        if run is None:
            return
        for queue in run.config.values():
            for req in queue:
                if req.ticket is not None:
                    self._sdk.config_cancel(req.ticket)
                    what = "abandoned in flight"
                else:
                    what = "dropped"
                self._log.event("config_request", what=what, reason=reason, **req.describe())
            queue.clear()

    # -- routine results and the calibration file (P3a A6) --

    def _note_end(self, run: _RoutineRun | None, reason: str, *, latched: bool) -> Any:
        """Keep how *run* ended, with its ``result()``, for the state's ``last_routine`` and the
        next routine's ``ctx.previous``; the result (or the error reading it)."""
        if run is None:
            return None
        try:
            result = _jsonable_value(run.routine.result(), MAX_RESULT_DEPTH)
        except Exception as exc:  # noqa: BLE001 - a broken result() can't stop the end
            logger.exception("routine %s: result() failed", run.routine.name)
            result = {"error": f"result() failed: {exc!r}"}
        try:
            args = run.routine.describe()
        except Exception as exc:  # noqa: BLE001
            args = {"error": repr(exc)}
        self._last_routine = {
            "run": run.run,
            "name": run.routine.name,
            "owner": run.owner,
            "args": _jsonable_value(args, MAX_RESULT_DEPTH),
            "reason": reason,
            "latched": latched,
            "planned": not latched and reason == "planned end",
            "result": result,
            "ended": _now(),
        }
        self._history = (*self._history[-(HISTORY_RUNS - 1):], self._last_routine)
        return result

    def routine_results(self, runs: Iterable[int] | None = None) -> list[dict[str, Any]]:
        """Any thread: the kept routine ends (the last ``HISTORY_RUNS``), oldest first, or only
        those whose run number is in *runs*; each as ``last_routine``, with ``ended_age_s``."""
        history, now = self._history, _now()  # one attribute read; the records are never changed
        wanted = None if runs is None else set(runs)
        out = []
        for record in history:
            if wanted is None or record["run"] in wanted:
                view = copy.deepcopy({k: v for k, v in record.items() if k != "ended"})
                view["ended_age_s"] = now - record["ended"]
                out.append(view)
        return out

    def _last_routine_view(self, now: float, *, deep: bool = True) -> dict[str, Any] | None:
        """``last_routine`` with its age. The kept record is replaced, never changed in place, so
        the status (which ``status()`` deep-copies) may share it (*deep* False)."""
        last = self._last_routine
        if last is None:
            return None
        out = {k: v for k, v in last.items() if k != "ended"}
        if deep:
            out = copy.deepcopy(out)
        out["ended_age_s"] = now - last["ended"]
        return out

    def _write_calibration(self, run: _RoutineRun, changes: Iterable[calfile.Change], what: str) -> concurrent.futures.Future:
        """``ctx.write_calibration``: propose *changes* and confirm them at once (the routine
        runs only after its operator confirmed); a Future of the ``WriteResult``. The write is on
        the store's writer thread: this returns at once."""
        if run is not self._routine:
            raise RuntimeError("the routine has ended")
        changes = tuple(changes)
        source = f"routine {run.routine.name} run {run.run} ({run.owner})"
        proposal = self.calibration.propose(changes, what=what, source=source)
        self._log.event(
            "calibration_write",
            what="confirmed",
            proposal=proposal,
            about=what,
            source=source,
            changes=[{"section": c.section, "key": c.key, "remove": c.record is None} for c in changes],
        )
        return self.calibration.confirm(proposal)

    # -- the commissioned mask (A4) --

    def _mask(self, state: dict[str, Any], run: _RoutineRun | None) -> dict[tuple[int, int], str]:
        """(leg, joint) -> why it gets zero. *run*: the routine, when one runs (no DAC check)."""
        joints = self.calibration.current.calibration.joints
        exempt = run.commissioning if run is not None else frozenset()
        out: dict[tuple[int, int], str] = {}
        by_leg = {b["leg_id"]: b for b in state.get("boards", [])}
        for leg_id in ids.LEG_IDS:
            board = by_leg.get(leg_id) or {}
            no_config = (board.get("node_flags") or {}).get("NO_CONFIG")
            for joint_id in ids.JOINT_IDS:
                key = (leg_id, joint_id)
                if key in exempt:
                    continue
                record = joints.get(key)
                if record is None:
                    out[key] = "not commissioned"
                elif no_config is None:
                    out[key] = "no STATUS yet"
                elif no_config:
                    out[key] = "board shows NO_CONFIG"
                elif run is None:
                    code = (board.get("joints") or [{}] * 3)[joint_id - 1].get("dac_code")
                    want = calfile.vref_dac_code(record.saved_vref_mv)
                    if code != want:
                        out[key] = f"DAC code {code}, not {want} (the {record.saved_vref_mv} mV commissioning saved)"
        return out

    def _note_mask(self, state: dict[str, Any]) -> None:
        """Log the mask on present boards when it changes."""
        present = {b["leg_id"] for b in state.get("boards", []) if b.get("present")}
        masked = {calfile.joint_key(*k): why for k, why in sorted(self._mask_now.items()) if k[0] in present}
        key = tuple(masked.items())
        if key != self._mask_logged:
            self._mask_logged = key
            self._log.event("mask", mode=self.mode, masked=masked)

    def _note_calibration(self) -> None:
        version = self.calibration.version
        if version != self._calibration_seen:
            self._calibration_seen = version
            self._log.event("calibration", **self.calibration.current.as_dict())

    # -- sending and reading --

    def _send(
        self, grid: Grid, *, ending: bool, present: Iterable[int] | None = None, cap: float | None = None
    ) -> float:
        """Send *grid* clamped to *cap* (default: the sticks' cap); when it went."""
        cap = self.cap if cap is None else cap
        flat = []
        for row in grid:
            for value in row:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("refusing to send a duty that isn't a finite number")
                flat.append(max(-cap, min(cap, value)))
        self._sdk.set_duties(flat)  # a failed send raises: fatal (decision 9)
        sent_at = _now()
        if ending and present is None:
            present = self._present_now(sent_at)
        self._confirm.on_ours(sent_at, ending, present or ())
        return sent_at

    def _read_state(self, now: float) -> dict[str, Any]:
        state = robot_state(self._sdk, now)
        self._last_state = state
        return state

    def _present_now(self, now: float) -> list[int]:
        return [b["leg_id"] for b in self._read_state(now)["boards"] if b["present"]]

    # -- state, events, failure --

    def _set_mode(self, mode: str, reason: str) -> None:
        old = self.mode
        self.mode = mode
        self._log.event("mode", old=old, new=mode, reason=reason, teleop_dropped=self._teleop_dropped)

    def _log_confirmed(self) -> None:
        # Keyed on state and each board's confirmed flag, not its reason: while another sender
        # keeps sending, the reasons flip every frame.
        key = (self._confirm.state, tuple((b["leg_id"], b["confirmed"]) for b in self._confirm.boards))
        if key == self._last_confirm_logged:
            return
        self._last_confirm_logged = key
        state = self._confirm.state
        if state in ("streaming", "pending"):
            return  # the stream's start and end are already in the stop and mode events
        self._log.event(
            "confirmed",
            state=state,
            boards=copy.deepcopy(self._confirm.boards),
            warning=NOT_CONFIRMED_WARNING if state == "not_confirmed" else None,
            sync=state == "not_confirmed",
        )

    def _publish_status(self, now: float) -> None:
        run = self._routine
        health = self._log.health()
        last = self._last_state or {}
        present = {b["leg_id"] for b in last.get("boards", []) if b.get("present")}
        status = {
            "mode": self.mode,
            "latch": None
            if self.mode != "stopped"
            else {
                "reason": self._latch.get("reason"),
                "source": self._latch.get("source"),
                "age_s": now - float(self._latch.get("arrival") or now),
            },
            "failed": self._failed_reason,
            "routine": None
            if run is None
            else {
                "name": run.routine.name,
                "run": run.run,
                "args": run.routine.describe(),
                "owner": run.owner,
                "source": run.source,
                "boards": list(run.boards),
                "limit_s": run.limit_s,
                "time_left_s": max(0.0, run.start + run.limit_s - now),
                "config_pending": {str(leg): len(q) for leg, q in run.config.items() if q},
            },
            "last_routine": self._last_routine_view(now, deep=False),
            "teleop": {
                "override_seen_off": self._override_seen_off,
                "streaming": self._teleop_streaming,
                "dropped": self._teleop_dropped,
                "malformed": self._teleop_malformed,
            },
            "confirmed_off": self._confirm.as_dict(),
            "cap": self.cap,
            "routine_cap": self.routine_cap,
            "calibration": {
                **self.calibration.current.as_dict(),
                "masked": {calfile.joint_key(*k): why for k, why in sorted(self._mask_now.items()) if k[0] in present},
            },
            "allowed_routines": list(self.allowed),
            "run_log": {"state": health.get("state"), "reason": health.get("reason")},
            "ticks": {
                "count": self._ticks,
                "worst_period_s": self._worst_period,
                "worst_duration_s": self._worst_duration,
            },
        }
        with self._state_lock:
            self._status = status

    def _refuse_queued(self, reason: str) -> None:
        """Refuse every queued command but a close, which is kept: if close() gave up on a
        held thread, the thread still latches Stopped when it resumes."""
        kept = []
        while True:
            try:
                cmd = self._queue.popleft()
            except IndexError:
                break
            if cmd.name == "close":
                kept.append(cmd)
            elif cmd.future is not None and not cmd.future.done():
                cmd.future.set_result(Ack(False, reason))
        self._queue.extend(kept)

    def _fatal(self, exc: BaseException) -> None:
        if self.mode == "failed":
            return
        self._failed_reason = repr(exc)
        self.mode = "failed"
        self._stop_flag = True
        try:
            self._sdk.stop()
        except Exception:  # noqa: BLE001 - best effort, the HAL is exiting anyway
            logger.exception("bus owner: best-effort zero after a failure also failed")
        try:
            self._abandon_config(self._routine, f"bus owner failed: {self._failed_reason}")
        except Exception:  # noqa: BLE001
            logger.exception("bus owner: dropping config requests after a failure failed")
        logger.error("bus owner failed: %r (the HAL exits)", exc, exc_info=exc)
        self._log.event("bus_owner", what="failed", error=repr(exc), sync=True)
        self._publish_status(_now())  # before any Ack resolves
        current, self._current = self._current, None
        if current is not None and current.future is not None and not current.future.done():
            current.future.set_result(Ack(False, f"bus owner failed: {self._failed_reason}", seq=current.seq))
        self._refuse_queued(f"bus owner failed: {self._failed_reason}")
        if self._fatal_exit_grace_s is not None:
            timer = threading.Timer(self._fatal_exit_grace_s, _hard_exit)
            timer.daemon = True
            timer.start()
        if self._on_fatal is not None:
            try:
                self._on_fatal(exc)
            except Exception:  # noqa: BLE001
                logger.exception("bus owner: on_fatal raised")

    @staticmethod
    def _drain_fd(fd: int) -> list[int]:
        out: list[int] = []
        while True:
            try:
                data = os.read(fd, 512)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            if not data:
                break
            out.extend(data)
        return out


def _now() -> float:
    return mcu_can._monotonic()  # noqa: SLF001 - B1's stamp clock, one clock for every age


def _hard_exit() -> None:
    logger.critical("bus owner failed and the HAL hasn't exited after %.0f s: exiting now", FATAL_EXIT_GRACE_S)
    os._exit(1)


def _commissioning_pairs(pairs: Any) -> frozenset:
    """A commissioning routine's ``commissioning_joints()`` as a set of (leg, joint): each one a
    pair of real ints (not bools) in range, or ``ValueError`` (an error in the routine)."""
    out = set()
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"commissioning_joints: {pair!r} is not a (leg, joint) pair")
        leg, joint = pair
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (leg, joint)):
            raise ValueError(f"commissioning_joints: {pair!r} is not a pair of integers")
        if leg not in ids.LEG_IDS or joint not in ids.JOINT_IDS:
            raise ValueError(f"commissioning_joints: {pair!r} is out of range")
        out.add((leg, joint))
    return frozenset(out)


def _jsonable_value(value: Any, depth: int) -> Any:
    """*value* as plain JSON types for the state and the log: mappings and sequences copied,
    other non-JSON values as their repr, anything nested past *depth* as a note."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if depth <= 0:
        return "(nested too deeply)"
    if isinstance(value, Mapping):
        return {str(k): _jsonable_value(v, depth - 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_value(v, depth - 1) for v in value]
    return repr(value)


def _nested_over(value: Any, depth: int) -> bool:
    """Whether *value*'s dicts, lists and tuples nest more than *depth* levels (recursing at most
    *depth* + 1 deep)."""
    if isinstance(value, dict):
        value = list(value.values())
    elif not isinstance(value, (list, tuple)):
        return False
    return depth <= 0 or any(_nested_over(v, depth - 1) for v in value)


def _jsonable(fields: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in fields.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, dict):
            out[key] = _jsonable(value)
        else:
            out[key] = repr(value)
    return out
