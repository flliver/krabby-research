"""Host-side routines the bus owner runs (P2 B4a, decision 1).

A routine is a small state machine on the bus owner's thread: its constructor checks the
arguments (``ValueError`` refuses the start), and ``tick`` returns the next 6x3 grid of wire
duties, or ``None`` at its own planned end. A tick must never block: it runs on the thread
that makes every stop.

The bus owner, not the routine, enforces the time limit, the stale, fault and reboot guards,
the boards the routine may drive (every other board's row is sent as zero) and the duty cap.
A grid with a value that isn't a finite number counts as an error in the routine.

P3a adds (A1 to A4):

- **Config, through the owner.** Before its first tick a routine gets ``self.ctx``, a small
  context: ``ctx.config(leg, op, page, field, value)`` queues one CONFIG_REQUEST and returns a
  handle, and ``ctx.reply(handle)`` returns its ``ConfigReply`` once it has arrived (None until
  then). Both return at once. ``ctx.boards`` names the boards the routine drives. The owner
  sends the request between ticks, one per board at a time, and sends that board's row as zero
  from the tick the request is queued until its reply is taken. A request the owner refuses (the board showing NO_CONFIG to a routine that isn't
  commissioning it, a latch, applied duty not 0 within 0.5 s, no reply within 0.5 s) ends the
  routine, latched. A non-OK reply (BUSY_ARMED, RANGE_MODE, ...) is the routine's to handle.
- **VREF before drive.** A routine drives a joint only once it has, in this run, SET that
  joint's ``current_vref_mv`` with an OK reply and the board's STATUS, received after the
  reply, shows the DAC code for it: ``ctx.vref_ready(leg, joint)``. The owner checks it on
  every nonzero duty it sends, and a grid that breaks it is an error in the routine.
- **Commissioned joints only.** Every routine grid is sent with zero for any joint the
  calibration file doesn't list, or whose board shows NO_CONFIG. The one exception is a
  commissioning routine (``commissioning = True``) on the joints its ``commissioning_joints``
  names; it may also send config to a board showing NO_CONFIG that holds one of them.
- **Two caps.** Routine grids are clamped to the routine ceiling (``--stm-routine-max-duty``),
  not the sticks' cap.

- **How it ended.** ``result()`` is read once at the routine's end, whatever ended it, and kept
  as the state's ``last_routine`` (with the run number, the reason and whether it latched) and as
  the next routine's ``ctx.previous``. ``ctx.calibration`` is the calibration file as loaded
  (``ctx.calibration_state`` its state), and
  ``ctx.write_calibration(changes, what)`` proposes and confirms a change on the store's writer
  thread, returning a Future at once: only a routine whose operator has already confirmed may
  call it (P3a A5, A6).

P2 ships zero-hold: it sends zero duty, proves the stops, and is the template for P3's and P4's
routines. P3a adds ``commission`` (A6) and ``stroke`` (A7's strokes and A8's seek search), below.
A routine may raise ``RoutineLatch`` from ``tick`` to end itself latched (a stroke's distance
limit).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Iterable, Iterator, Mapping, Protocol, Sequence

from firmware.stm import calibration_file as calfile
from firmware.stm import ids

Grid = Sequence[Sequence[float]]

ZERO_GRID: tuple[tuple[float, float, float], ...] = tuple((0.0, 0.0, 0.0) for _ in range(6))


class RoutineContext(Protocol):
    """What the bus owner gives a routine (``Routine.ctx``); every call returns at once."""

    @property
    def boards(self) -> tuple[int, ...]:
        """The boards this routine drives (present and fresh at its start)."""

    def config(self, leg_id: int, op: int, page: int = 0, field: int = 0, value: int = 0) -> Any:
        """Queue one CONFIG_REQUEST to *leg_id* (a board the routine drives); a handle."""

    def reply(self, handle: Any) -> Any:
        """The handle's ``mcu_can.ConfigReply`` once it has arrived, else None."""

    def vref_ready(self, leg_id: int, joint_id: int) -> bool:
        """True once this run has set the joint's VREF and the board's STATUS shows its code."""

    @property
    def owner(self) -> str:
        """The commander that started this routine."""

    @property
    def previous(self) -> dict[str, Any] | None:
        """How the routine before this one ended (the state's ``last_routine``), or None."""

    @property
    def calibration(self) -> calfile.Calibration:
        """The calibration file as loaded now."""

    @property
    def calibration_state(self) -> str:
        """The calibration file's state: ``unset``, ``missing``, ``bad`` or ``ok``."""

    def write_calibration(self, changes: Iterable[calfile.Change], what: str) -> Any:
        """Propose and confirm *changes*; a Future of the ``WriteResult``, at once."""


class Routine:
    """Base class. Subclasses set ``name`` and ``max_limit_s`` and implement ``tick``."""

    name: ClassVar[str] = ""
    # The longest time limit a start may ask for, in seconds.
    max_limit_s: ClassVar[float] = 0.0
    # Only a commissioning routine may drive a joint that isn't commissioned (the ones
    # ``commissioning_joints`` names) and send config to a board showing NO_CONFIG.
    commissioning: ClassVar[bool] = False

    def __init__(self, args: Mapping[str, Any]) -> None:
        self.args = dict(args)
        self.ctx: RoutineContext | None = None

    def bind(self, ctx: RoutineContext) -> None:
        """Called once by the bus owner, before the first tick."""
        self.ctx = ctx

    def commissioning_joints(self) -> frozenset[tuple[int, int]]:
        """(leg_id, joint_id) this routine commissions; read only when ``commissioning``."""
        return frozenset()

    def tick(self, now: float, elapsed: float, state: dict[str, Any]) -> Grid | None:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """The arguments as plain JSON types, for the state and the run log."""
        return dict(self.args)

    def result(self) -> Any:
        """What the routine found, as plain JSON types: read once when it ends (any end)."""
        return None


class RoutineLatch(Exception):
    """Raised from a routine's ``tick`` to end it latched with this reason (not "an error in the
    routine"): a limit the routine itself watches, such as a stroke's distance limit (P3a A7)."""


def _positive_seconds(args: Mapping[str, Any], key: str) -> float:
    if key not in args:
        raise ValueError(f"missing argument {key!r}")
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number of seconds, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be a finite number above 0, got {value!r}")
    return value


class ZeroHold(Routine):
    """Streams zero duty for ``hold_s`` seconds, then ends (its planned end, no latch)."""

    name = "zero_hold"
    max_limit_s = 900.0  # G6's 10-minute holds fit

    def __init__(self, args: Mapping[str, Any]) -> None:
        unknown = set(args) - {"hold_s"}
        if unknown:
            raise ValueError(f"unknown argument(s) {sorted(unknown)}")
        super().__init__(args)
        self.hold_s = _positive_seconds(args, "hold_s")

    def tick(self, now: float, elapsed: float, state: dict[str, Any]) -> Grid | None:
        if elapsed >= self.hold_s:
            return None
        return ZERO_GRID


# --- commissioning (P3a A6, decision 2) -----------------------------------------------------

# Each actuator type's feedback (``feedback_source``: 0 the pot, 1 the hall count).
COMMISSION_TYPES: dict[str, tuple[str, int]] = {"sla08": ("pot", 0), "yh8": ("hall", 1)}
COMMISSION_VREF_DEFAULT_MV = 500
COMMISSION_VREF_MAX_MV = 1000  # A6's cap (and A7's)
PULSE_DUTY = 0.3
PULSE_S = 0.4
SETTLE_S = 0.3  # zero after each pulse, still watching, so a coast shows
STILL_COUNTS = {"pot": 3, "hall": 1}  # a count that stays within this of its start is still (A7)
VREF_READY_WITHIN_S = 1.0  # the board's STATUS shows a new DAC code within 50 ms
PREVIOUS_WITHIN_S = 600.0  # a save follows its pulse within this
COMMISSION_FIELDS = ("feedback_source", "output_reversed", "travel_limits_enabled", "current_vref_mv")
TRACE_COLUMNS = ("t_s", "pot", "hall", "current_ma", "duty")

_SET, _GET = ids.CONFIG_OP_SET, ids.CONFIG_OP_GET


def _field(name: str) -> int:
    return ids.config_field_index(1, name)


def _int_arg(args: Mapping[str, Any], key: str, allowed: Iterable[int], default: int | None = None) -> int:
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value not in allowed:
        if isinstance(allowed, range):
            raise ValueError(f"{key} must be an integer {allowed.start}..{allowed.stop - 1}, got {value!r}")
        raise ValueError(f"{key} must be one of {sorted(allowed)}, got {value!r}")
    return value


def record_fields(record: calfile.JointRecord) -> dict[str, int]:
    """The board fields a joint's record says commissioning saved: its ``fields`` (name ->
    value), or for a record without them only ``current_vref_mv`` (its ``saved_vref_mv``)."""
    fields = record.record.get("fields")
    if fields is None:
        return {"current_vref_mv": record.saved_vref_mv}
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError(f"joint {record.leg_id}.{record.joint_id}'s record: 'fields' is not a field map")
    out = {}
    for name, value in fields.items():
        if name not in ids.CONFIG_MOTOR_FIELD_NAMES or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"joint {record.leg_id}.{record.joint_id}'s record: field {name!r} = {value!r}")
        out[name] = value
    return out


class Commission(Routine):
    """Commission one joint (P3a A6), in two phases the tool runs with the operator between
    them (one registered name, so the allow-list needs only ``commission``):

    - ``phase: "pulse"`` sets the type's feedback source, the reversal asked for, travel limits
      off and the commissioning VREF (``vref_mv``, default 500, at most 1000), waits for the
      board's STATUS to show its DAC code, pulses +0.3 for 0.4 s and -0.3 for 0.4 s (each then
      0.3 s at zero), and puts the board's config back with a LOAD (decision 4). Its result holds
      the pot, hall and current through each pulse, whether each left the feedback count still,
      and which way the count went.
    - ``phase: "save"``, after the operator named the joint that moved and said + extended
      (``moved``, ``plus_extends``) and confirmed the boot VREF the tool showed
      (``boot_vref_mv``, refused if the file now gives another), follows a clean pulse of the same joint, type, VREF and
      reversal by the same commander, with no reboot between. It takes the board back to what it
      boots with (LOAD, or DEFAULTS on a board showing NO_CONFIG), checks the board's other
      joints match their records (an uncommissioned one is as it boots), sets the fields, SAVEs,
      LOADs the saved page back and GETs each field, and refuses unless each is the value it
      set. Only then does it write the joint's record. The boot-default VREF it saves is the
      type's ``seek_vref_mv`` if the file records one, else the commissioning VREF.

    Both phases refuse a joint that has a record (void it first: ``cal void``), and a calibration
    file that is unset or bad (the record couldn't be written). So a joint being commissioned is
    always uncommissioned and masked to the sticks, whatever its RAM config is left as when a
    routine is stopped. A refusal is the routine's planned end with ``ok`` false and the reason in
    its result; one after the routine's first SET LOADs the board's config back first. A pulse
    refusal leaves nothing saved, and a save refusal leaves the joint without a record.
    """

    name = "commission"
    max_limit_s = 60.0
    commissioning = True

    def __init__(self, args: Mapping[str, Any]) -> None:
        unknown = set(args) - {"phase", "leg", "joint", "type", "vref_mv", "reversed", "moved", "plus_extends", "boot_vref_mv"}
        if unknown:
            raise ValueError(f"unknown argument(s) {sorted(unknown)}")
        super().__init__(args)
        self.phase = args.get("phase")
        if self.phase not in ("pulse", "save"):
            raise ValueError(f"phase must be 'pulse' or 'save', got {self.phase!r}")
        self.leg = _int_arg(args, "leg", ids.LEG_IDS)
        self.joint = _int_arg(args, "joint", ids.JOINT_IDS)
        self.type = args.get("type")
        if self.type not in COMMISSION_TYPES:
            raise ValueError(f"type must be one of {sorted(COMMISSION_TYPES)}, got {self.type!r}")
        self.feedback, self.feedback_source = COMMISSION_TYPES[self.type]
        self.vref_mv = _int_arg(args, "vref_mv", range(1, COMMISSION_VREF_MAX_MV + 1), COMMISSION_VREF_DEFAULT_MV)
        self.reversed = _int_arg(args, "reversed", (0, 1), 0)
        self.key = calfile.joint_key(self.leg, self.joint)
        if self.phase == "save":
            if args.get("moved") != self.key:
                raise ValueError(f"save: the joint the operator saw move must be {self.key!r}, got {args.get('moved')!r}")
            if args.get("plus_extends") is not True:
                raise ValueError("save: the operator must have seen + extend (plus_extends true)")
            self.boot_vref_mv = _int_arg(args, "boot_vref_mv", range(1, COMMISSION_VREF_MAX_MV + 1))
        elif {"moved", "plus_extends", "boot_vref_mv"} & set(args):
            raise ValueError("moved, plus_extends and boot_vref_mv belong to the save phase")
        self._result: dict[str, Any] = {"ok": False, "phase": self.phase, "joint": self.key, "reason": "not run"}
        self._program: Iterator[Grid] | None = None
        self._now = 0.0
        self._state: dict[str, Any] = {}

    def commissioning_joints(self) -> frozenset[tuple[int, int]]:
        return frozenset({(self.leg, self.joint)})

    def bind(self, ctx: RoutineContext) -> None:
        super().bind(ctx)
        if self.leg not in ctx.boards:
            raise ValueError(f"board {self.leg} isn't present and fresh (boards {list(ctx.boards)})")
        self._program = self._pulse() if self.phase == "pulse" else self._save()

    def tick(self, now: float, elapsed: float, state: dict[str, Any]) -> Grid | None:
        self._now, self._state = now, state
        assert self._program is not None, "bind() first"
        try:
            return next(self._program)
        except StopIteration:
            return None

    def result(self) -> dict[str, Any]:
        return self._result

    # -- helpers (generators yield the grid to send while they wait) --

    def _fail(self, reason: str) -> None:
        self._result.update(ok=False, reason=reason)

    def _refuse_start(self) -> str | None:
        """Why this joint can't be commissioned now, before any config request; or None."""
        state = self.ctx.calibration_state
        if state in ("unset", "bad"):
            return f"the calibration file is {state}, so no record could be written (cal show)"
        if (self.leg, self.joint) in self.ctx.calibration.joints:
            return (
                f"joint {self.key} has a record: void it first (cal void {self.leg} {self.joint}), "
                "so it stays masked while it is commissioned"
            )
        return None

    def _put_back(self, why: str) -> Iterator[Grid]:
        """Refuse with *why* after LOADing the board's config back (a refusal after a SET)."""
        reply = yield from self._ask(ids.CONFIG_OP_LOAD)
        self._result["put_back"] = reply.result_name
        return self._fail(why)

    def _ask(self, op: int, page: int = 0, field: int = 0, value: int = 0) -> Iterator[Grid]:
        assert self.ctx is not None
        handle = self.ctx.config(self.leg, op, page, field, value)
        while (reply := self.ctx.reply(handle)) is None:
            yield ZERO_GRID
        return reply

    def _set_fields(self, fields: Mapping[str, int]) -> Iterator[Grid]:
        """SET each field on this joint; the first failure's reason, or None."""
        for name, value in fields.items():
            reply = yield from self._ask(_SET, self.joint, _field(name), value)
            if not reply.ok or reply.value != value:
                return f"SET {name} {value} on joint {self.key}: {reply.result_name} (the board has {reply.value})"
        return None

    def _board(self) -> dict[str, Any]:
        return next((b for b in self._state.get("boards", []) if b.get("leg_id") == self.leg), {})

    def _sample(self, t0: float) -> list[Any]:
        joints = self._board().get("joints") or []
        joint = joints[self.joint - 1] if len(joints) >= self.joint else {}
        return [round(self._now - t0, 3), joint.get("pot"), joint.get("hall"), joint.get("current_ma"), joint.get("duty")]

    def _grid(self, duty: float) -> Grid:
        rows = [[0.0, 0.0, 0.0] for _ in range(6)]
        rows[self.leg - 1][self.joint - 1] = duty
        return rows

    # -- phase 1: pulse --

    def _pulse(self) -> Iterator[Grid]:
        self._result.update(
            type=self.type, feedback=self.feedback, vref_mv=self.vref_mv, reversed=self.reversed,
            trace_columns=list(TRACE_COLUMNS), reason="setting the config",
        )
        why = self._refuse_start()
        if why:
            return self._fail(why)
        fields = {
            "feedback_source": self.feedback_source,
            "output_reversed": self.reversed,
            "travel_limits_enabled": 0,
            "current_vref_mv": self.vref_mv,
        }
        why = yield from self._set_fields(fields)
        if why:
            return (yield from self._put_back(why))
        waited_from = self._now
        while not self.ctx.vref_ready(self.leg, self.joint):
            if self._now - waited_from >= VREF_READY_WITHIN_S:
                return (yield from self._put_back(f"the board's STATUS didn't show the DAC code for {self.vref_mv} mV"))
            yield ZERO_GRID
        pulses = []
        for sign in (1, -1):
            self._result["reason"] = f"pulsing {'+' if sign > 0 else '-'}"
            pulse = yield from self._one_pulse(sign)
            pulses.append(pulse)
        self._result["pulses"] = pulses
        reply = yield from self._ask(ids.CONFIG_OP_LOAD)  # put the board's config back (decision 4)
        self._result["put_back"] = reply.result_name
        tol = STILL_COUNTS[self.feedback]
        still = [p["sign"] for p in pulses if not p["moved"]]
        plus, minus = pulses[0]["delta"][self.feedback], pulses[1]["delta"][self.feedback]
        self._result.update(
            still=still,
            plus_feedback="rises" if plus > tol else "falls" if plus < -tol else "still",
            minus_feedback="falls" if minus < -tol else "rises" if minus > tol else "still",
            reboots=int(self._board().get("reboots") or 0),
        )
        if reply.result not in (ids.CONFIG_RESULT_OK, ids.CONFIG_RESULT_NO_SAVED_CONFIG):
            return self._fail(f"LOAD to put the config back: {reply.result_name}")
        self._result.update(ok=True, reason="pulsed")

    def _one_pulse(self, sign: int) -> Iterator[Grid]:
        t0 = self._now
        trace = [self._sample(t0)]  # the newest reading before the drive
        while self._now - t0 < PULSE_S:
            yield self._grid(sign * PULSE_DUTY)
            trace.append(self._sample(t0))
        while self._now - t0 < PULSE_S + SETTLE_S:
            yield ZERO_GRID
            trace.append(self._sample(t0))
        column = {"pot": 1, "hall": 2}
        fb = column[self.feedback]
        rows = [r for r in trace if r[fb] is not None]
        start, end = (rows[0], rows[-1]) if rows else (trace[0], trace[-1])
        excursion = max((abs(r[fb] - start[fb]) for r in rows), default=0)
        currents = [r[3] for r in trace if r[3] is not None]
        delta = {
            name: (end[i] - start[i]) if end[i] is not None and start[i] is not None else 0
            for name, i in column.items()
        }
        return {
            "sign": sign,
            "duty": sign * PULSE_DUTY,
            "start": {"pot": start[1], "hall": start[2]},
            "end": {"pot": end[1], "hall": end[2]},
            "delta": delta,
            "excursion": excursion,
            "moved": excursion > STILL_COUNTS[self.feedback],
            "peak_ma": max(currents, default=None),
            "trace": trace,
        }

    # -- phase 2: save --

    def _previous_mismatch(self) -> str | None:
        """Why the routine before this one isn't the clean pulse this save follows, or None."""
        prev = self.ctx.previous
        if prev is None:
            return "no commissioning pulse came before this save"
        args, res = prev.get("args") or {}, prev.get("result") or {}
        want = {"phase": "pulse", "leg": self.leg, "joint": self.joint, "type": self.type, "vref_mv": self.vref_mv, "reversed": self.reversed}
        got = {k: args.get(k, {"vref_mv": COMMISSION_VREF_DEFAULT_MV, "reversed": 0}.get(k)) for k in want}
        if prev.get("name") != self.name or got != want:
            return f"the routine before this save wasn't its pulse ({prev.get('name')} {got}, not {want})"
        if not prev.get("planned") or not res.get("ok"):
            return f"its pulse didn't end cleanly ({prev.get('reason')}; {res.get('reason')})"
        if prev.get("owner") != self.ctx.owner:
            return f"its pulse was {prev.get('owner')}'s, not {self.ctx.owner}'s"
        if res.get("still"):
            return "its pulse left the count still"
        if res.get("plus_feedback") != "rises" or res.get("minus_feedback") != "falls":
            return f"its pulse's feedback didn't rise on + and fall on - ({res.get('plus_feedback')}, {res.get('minus_feedback')})"
        if prev.get("ended_age_s", math.inf) > PREVIOUS_WITHIN_S:
            return f"its pulse ended more than {PREVIOUS_WITHIN_S:g} s ago"
        if res.get("reboots") != int(self._board().get("reboots") or 0):
            return f"board {self.leg} rebooted since its pulse"
        return None

    def _saved_vref(self, calibration: calfile.Calibration) -> int:
        """The boot-default VREF to save: the type's seek VREF if recorded, else the commissioning
        VREF (decision 2)."""
        record = calibration.doc.get("types", {}).get(self.type) or {}
        if "seek_vref_mv" not in record:
            return self.vref_mv
        value = record["seek_vref_mv"]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= COMMISSION_VREF_MAX_MV:
            raise ValueError(f"types[{self.type!r}].seek_vref_mv must be an integer 1..{COMMISSION_VREF_MAX_MV}, got {value!r}")
        return value

    def _save(self) -> Iterator[Grid]:
        self._result.update(type=self.type, feedback=self.feedback, reason="checking its pulse")
        why = self._refuse_start() or self._previous_mismatch()
        if why:
            return self._fail(why)
        previous = self.ctx.previous or {}
        calibration = self.ctx.calibration
        try:
            saved_vref = self._saved_vref(calibration)
            others = {
                k: record_fields(calibration.joints[(self.leg, k)])
                for k in ids.JOINT_IDS
                if k != self.joint and (self.leg, k) in calibration.joints
            }
        except ValueError as exc:
            return self._fail(f"the calibration file: {exc}")
        if saved_vref != self.boot_vref_mv:
            return self._fail(
                f"the boot VREF to save is now {saved_vref} mV, not the {self.boot_vref_mv} mV you confirmed "
                "(the file changed): run commission again"
            )
        # 1. Back to what the board boots with, so an uncommissioned joint SAVEs as it was.
        no_config = (self._board().get("node_flags") or {}).get("NO_CONFIG")
        self._result["reason"] = "resetting the board's config to what it boots with"
        if no_config:
            reply = yield from self._ask(ids.CONFIG_OP_DEFAULTS, ids.CONFIG_PAGE_ALL)
        else:
            reply = yield from self._ask(ids.CONFIG_OP_LOAD)
        if not reply.ok:
            return self._fail(f"{'DEFAULTS' if no_config else 'LOAD'} before the save: {reply.result_name}")
        # 2. The board's other joints match their records (a SAVE writes the whole page).
        self._result["reason"] = "checking the board's other joints"
        for k, want in others.items():
            for name, value in want.items():
                reply = yield from self._ask(_GET, k, _field(name))
                if not reply.ok:
                    return self._fail(f"GET {name} on joint {self.leg}.{k}: {reply.result_name}")
                if reply.value != value:
                    return self._fail(
                        f"joint {self.leg}.{k}'s {name} is {reply.value} on the board but {value} in its "
                        f"record, and a SAVE writes the whole board: void its record (cal void {self.leg} {k}) "
                        "and commission it again"
                    )
        # 3. Set, SAVE, and read the saved page back.
        fields = {
            "feedback_source": self.feedback_source,
            "output_reversed": self.reversed,
            "travel_limits_enabled": 0,
            "current_vref_mv": saved_vref,
        }
        self._result.update(fields=fields, saved_vref_mv=saved_vref, reason="setting the config")
        why = yield from self._set_fields(fields)
        if why:
            return (yield from self._put_back(why))
        self._result["reason"] = "saving"
        reply = yield from self._ask(ids.CONFIG_OP_SAVE)
        if not reply.ok:
            return self._fail(f"SAVE: {reply.result_name}")
        reply = yield from self._ask(ids.CONFIG_OP_LOAD)
        if not reply.ok:
            return self._fail(f"LOAD after the SAVE: {reply.result_name}")
        readback, wrong = {}, []
        for name, value in fields.items():
            reply = yield from self._ask(_GET, self.joint, _field(name))
            readback[name] = reply.value if reply.ok else None
            if not reply.ok or reply.value != value:
                wrong.append(f"{name} reads {readback[name]} ({reply.result_name}), set {value}")
        self._result["readback"] = readback
        if wrong:
            return self._fail("read-back after the SAVE: " + "; ".join(wrong) + " (no record written)")
        # 4. The record.
        pulse = previous.get("result") or {}
        record = {
            "type": self.type,
            "feedback": self.feedback,
            "saved_vref_mv": saved_vref,
            "commissioning_vref_mv": self.vref_mv,
            "fields": fields,
            "operator": {"moved": self.key, "plus_extends": True},
            "pulse_run": previous.get("run"),
            "pulses": [
                {k: p.get(k) for k in ("sign", "duty", "start", "end", "delta", "peak_ma")}
                for p in pulse.get("pulses") or []
            ],
        }
        self._result["reason"] = "writing the record"
        future = self.ctx.write_calibration(
            [calfile.Change("joints", self.key, record)], what=f"commission {self.key} ({self.type})"
        )
        while not future.done():
            yield ZERO_GRID
        written = future.result()
        self._result.update(path=written.path, backup=written.backup)
        if not written.ok:
            return self._fail(f"the record wasn't written: {written.reason}")
        self._result.update(ok=True, reason="saved", record=record)


# --- strokes and the seek search (P3a A7, A8) -----------------------------------------------

STROKE_VREF_MAX_MV = COMMISSION_VREF_MAX_MV  # A7: P3a refuses a stroke VREF above 1000 mV
STALL_S = 0.3  # a count still (STILL_COUNTS) this long is a stall
DWELL_S = 1.0  # the stall-dwell limit: driven this long at a stall that isn't an end
FLOOR_S = 0.3  # at zero before each stroke, reading the channel's no-drive current floor
SWITCH_MARGIN_MA = 150  # an end's current at most the floor plus this is a switch end
STUCK_FRACTION = 0.9  # a + stall short of this share of the expected span is "stuck"
DISTANCE_LIMIT = 1.1  # a leg past this share of the expected span latches (A7)
SEEK_DUTY = 0.5  # A8: fw3's validated speed
SEEK_VREFS_MV = tuple(range(200, 1000, 100))  # 200..900: a pair needs its lower step by 800 mV
SEEK_MARGIN_MV = 200  # the seek VREF is the lowest clean step of a clean pair plus this
CLEAN_TRAVEL = 0.02  # a clean step's travel is within this share of the reference stroke's
# Answer 20 (12-18): a pot reading 0 reached from at most this many counts (about 10 mm on the
# bench SLA08), or with no reading before it, is the pot's dead zone at the - end, not an open wiper.
POT_ZERO_FROM = 30
END_CLASSES = ("switch", "mechanical")
STROKE_TYPES = {"sla08": "pot", "yh8": "hall"}  # COMMISSION_TYPES' feedback


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def type_span_counts(calibration: calfile.Calibration, type_name: str) -> int | None:
    """The type's expected end-to-end count from its recorded scale (``counts_per_mm`` times
    the nameplate ``stroke_mm``), or None if it has no scale yet; ``ValueError`` if malformed."""
    record = calibration.doc.get("types", {}).get(type_name) or {}
    if "counts_per_mm" not in record and "stroke_mm" not in record:
        return None
    scale, stroke = record.get("counts_per_mm"), record.get("stroke_mm")
    for key, value in (("counts_per_mm", scale), ("stroke_mm", stroke)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"types[{type_name!r}].{key} must be a number above 0, got {value!r}")
    return int(round(float(scale) * float(stroke)))


class Stroke(Routine):
    """A7's strokes and A8's seek search, under one registered name (sitting 1's allow-list is
    ``commission,stroke,zero_hold``). The joint must be commissioned: its record gives the type
    and the feedback count (the pot for an SLA08, the hall count for a YH8).

    ``mode: "stroke"`` (``vref_mv`` 1..1000, ``duty`` above 0 to 1.0, at most one of ``to_count``
    and ``minus_only``, optional ``span_counts``): SETs the joint's VREF and waits for the board's
    STATUS to show it, reads the channel's no-drive current for 0.3 s (its floor), drives - to its
    end, then + to its end, or + until the count reaches ``to_count``, or (``minus_only``) stops at
    the - end. At a normal end it LOADs the board's saved config back, which puts the VREF back.

    ``mode: "seek"`` (``ref``: the reference stroke's run, travel, end classes and + end count):
    from the reference stroke's + end, at duty 0.5, steps the VREF 200, 300, ... mV, one stroke
    each way per step (- then +), and scores each step clean when both legs reach their far end
    with the reference's end classes and travel within 2% of the reference's. The seek VREF is the
    lowest clean step whose next step is also clean, plus 200 mV; with no such pair by 800 mV it
    proposes nothing (stop and ask). It stops at the first pair, or once none can come.

    Each leg (A7):
    - **An end** is a position stall, the count still (pot +-3, hall +-1) for 0.3 s, classed by
      the median current over that 0.3 s: a switch end at most the floor plus 150 mA, a
      mechanical end above it.
    - **Not an end:** a + leg that never left its start "did not move"; a + stall short of 90% of
      the expected span is "stuck". The routine keeps driving it until 1 s at the stall (the
      stall-dwell limit): if it frees, the leg goes on. A - leg that never left its start (at
      once at a switch's current, else after 1 s) may be the joint already at its - end: a
      provisional end (``at_start``), accepted only if the + leg then leaves its start, so a
      joint that moves neither way (no current, a blown fuse, below its no-load current) is
      "did not move", never "end to end".
      The - leg starts wherever the joint is, so only the + leg (from the - end) can be judged
      short; the expected span is ``span_counts``, else the type's recorded scale times its
      nameplate stroke, or the seek's reference travel. With none, a + stall after moving is an
      end.
    - **Limits:** a leg past 110% of the expected span latches (``RoutineLatch``); the owner's
      time limit latches. A pot reading 0 (an open wiper; nothing inhibits a - drive then) ends
      the stroke at once, unless the routine's reading before it was at most ``POT_ZERO_FROM``
      (30) counts, or there was none (a stroke that starts at 0): that is the pot's dead zone at
      the - end (the bench SLA08's reads 0 over the rod's last 1 to 6 mm; answer 20), and the leg
      goes on to the stall rule above. The reading before is the routine's last, whichever leg
      took it, so a + leg that starts at 0 after a - leg that ended high is a drop: pot reads 0.
      Known limit, held until the bench SLA08's pot is investigated (Nick, 12-18): the board
      filters the pot (shift 3 on 1 ms samples), so a real drop passes through 1..30 for about
      30 ms, and on about 60% of drops a 50 ms TELEMETRY frame lands there. The rule then takes
      the open wiper for the dead zone, and the leg drives on to a stall and an end at 0. The
      rig's pot has no filter, so its drops are always caught.
      An end at pot 0 is marked ``dead_zone`` (the stroke's ``low_dead_zone``).
      The board latches POT_STUCK after 1 s of + drive with the pot at 0, so a + leg that can't
      leave 0 ends at that latch or at its own 1 s dwell, whichever comes first.

    A did-not-move, stuck or pot-0 leg ends a stroke (the routine's planned end, its result saying
    so); in the seek search it scores the step not clean and the search goes on. The result holds
    the floor and threshold, each leg's start and end count, travel, outcome, end class and
    current, speed and its span on the run log's clock (``t0``, ``t1``), and the seek's steps and
    proposal. Its traces are in the run log (``run_log_reader <dir> stroke``).
    """

    name = "stroke"
    max_limit_s = 1800.0  # the seek search's ~16 strokes at duty 0.5

    def __init__(self, args: Mapping[str, Any]) -> None:
        super().__init__(args)
        self.mode = args.get("mode", "stroke")
        common = {"mode", "leg", "joint"}
        allowed = common | ({"vref_mv", "duty", "to_count", "minus_only", "span_counts"} if self.mode == "stroke" else {"ref"})
        if self.mode not in ("stroke", "seek"):
            raise ValueError(f"mode must be 'stroke' or 'seek', got {self.mode!r}")
        unknown = set(args) - allowed
        if unknown:
            raise ValueError(f"unknown argument(s) for mode {self.mode!r}: {sorted(unknown)}")
        self.leg = _int_arg(args, "leg", ids.LEG_IDS)
        self.joint = _int_arg(args, "joint", ids.JOINT_IDS)
        self.key = calfile.joint_key(self.leg, self.joint)
        self.to_count: int | None = None
        self.minus_only = False
        self.span: int | None = None
        self.ref: dict[str, Any] | None = None
        if self.mode == "stroke":
            vref = args.get("vref_mv")
            if isinstance(vref, bool) or not isinstance(vref, int) or not 1 <= vref <= STROKE_VREF_MAX_MV:
                raise ValueError(f"vref_mv must be an integer 1..{STROKE_VREF_MAX_MV} (P3a's stroke cap), got {vref!r}")
            self.vref_mv = vref
            duty = args.get("duty")
            if isinstance(duty, bool) or not isinstance(duty, (int, float)) or not math.isfinite(duty) or not 0.0 < duty <= 1.0:
                raise ValueError(f"duty must be a number above 0 and at most 1.0, got {duty!r}")
            self.duty = float(duty)
            if "to_count" in args:
                self.to_count = _int_arg(args, "to_count", range(-1_000_000, 1_000_001))
            minus_only = args.get("minus_only", False)
            if not isinstance(minus_only, bool):
                raise ValueError(f"minus_only must be true or false, got {minus_only!r}")
            self.minus_only = minus_only
            if self.minus_only and self.to_count is not None:
                raise ValueError("to_count and minus_only exclude each other")
            if "span_counts" in args:
                self.span = _int_arg(args, "span_counts", range(1, 1_000_001))
        else:
            self.duty = SEEK_DUTY
            self.ref = self._check_ref(args.get("ref"))
            self.span = self.ref["travel"]
        self._result: dict[str, Any] = {"ok": False, "mode": self.mode, "joint": self.key, "reason": "not run"}
        self._program: Iterator[Grid] | None = None
        self._now = 0.0
        self._state: dict[str, Any] = {}
        self._last_reading: int | None = None  # the routine's last count reading, whichever leg took it
        self.feedback = "hall"
        self.tol = STILL_COUNTS["hall"]

    @staticmethod
    def _check_ref(ref: Any) -> dict[str, Any]:
        if not isinstance(ref, Mapping):
            raise ValueError(f"seek: ref must be the reference stroke's summary, got {ref!r}")
        out = {}
        for key in ("run", "travel", "high_count"):
            value = ref.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"seek: ref.{key} must be an integer, got {value!r}")
            out[key] = value
        if out["travel"] <= 0:
            raise ValueError(f"seek: ref.travel must be above 0, got {out['travel']}")
        for key in ("low_class", "high_class"):
            if ref.get(key) not in END_CLASSES:
                raise ValueError(f"seek: ref.{key} must be one of {END_CLASSES}, got {ref.get(key)!r}")
            out[key] = ref[key]
        unknown = set(ref) - {"run", "travel", "high_count", "low_class", "high_class"}
        if unknown:
            raise ValueError(f"seek: unknown ref key(s) {sorted(unknown)}")
        return out

    def bind(self, ctx: RoutineContext) -> None:
        super().bind(ctx)
        if self.leg not in ctx.boards:
            raise ValueError(f"board {self.leg} isn't present and fresh (boards {list(ctx.boards)})")
        record = ctx.calibration.joints.get((self.leg, self.joint))
        if record is None:
            raise ValueError(f"joint {self.key} isn't commissioned (commission it first)")
        self.type = record.record.get("type")
        if self.type not in STROKE_TYPES:
            raise ValueError(f"joint {self.key}'s record has type {self.type!r}, not one of {sorted(STROKE_TYPES)}")
        self.feedback = STROKE_TYPES[self.type]
        self.tol = STILL_COUNTS[self.feedback]
        if self.span is None:
            self.span = type_span_counts(ctx.calibration, self.type)
        self._program = self._stroke() if self.mode == "stroke" else self._seek()

    def tick(self, now: float, elapsed: float, state: dict[str, Any]) -> Grid | None:
        self._now, self._state = now, state
        assert self._program is not None, "bind() first"
        try:
            return next(self._program)
        except StopIteration:
            return None

    def result(self) -> dict[str, Any]:
        return self._result

    # -- helpers --

    def _joint_reading(self) -> dict[str, Any]:
        board = next((b for b in self._state.get("boards", []) if b.get("leg_id") == self.leg), {})
        joints = board.get("joints") or []
        return joints[self.joint - 1] if len(joints) >= self.joint else {}

    def _count(self) -> int:
        value = self._joint_reading().get(self.feedback)
        if value is None:
            raise ValueError(f"joint {self.key} has no {self.feedback} reading")
        return int(value)

    def _current(self) -> float:
        value = self._joint_reading().get("current_ma")
        return 0.0 if value is None else float(value)

    def _grid(self, duty: float) -> Grid:
        rows = [[0.0, 0.0, 0.0] for _ in range(6)]
        rows[self.leg - 1][self.joint - 1] = duty
        return rows

    def _ask(self, op: int, page: int = 0, field: int = 0, value: int = 0) -> Iterator[Grid]:
        handle = self.ctx.config(self.leg, op, page, field, value)
        while (reply := self.ctx.reply(handle)) is None:
            yield ZERO_GRID
        return reply

    def _zero_for(self, seconds: float) -> Iterator[Grid]:
        t0 = self._now
        while self._now - t0 < seconds:
            yield ZERO_GRID

    def _set_vref(self, vref_mv: int) -> Iterator[Grid]:
        """SET the joint's VREF and wait for the board's STATUS to show it; why not, or None."""
        reply = yield from self._ask(_SET, self.joint, _field("current_vref_mv"), vref_mv)
        if not reply.ok or reply.value != vref_mv:
            return f"SET current_vref_mv {vref_mv} on joint {self.key}: {reply.result_name} (the board has {reply.value})"
        waited_from = self._now
        while not self.ctx.vref_ready(self.leg, self.joint):
            if self._now - waited_from >= VREF_READY_WITHIN_S:
                return f"the board's STATUS didn't show the DAC code for {vref_mv} mV"
            yield ZERO_GRID
        return None

    def _floor(self) -> Iterator[Grid]:
        """The channel's no-drive current: the highest reading over FLOOR_S at zero."""
        t0, readings = self._now, []
        while True:
            readings.append(self._current())
            if self._now - t0 >= FLOOR_S:
                break
            yield ZERO_GRID
        return max(readings)

    def _put_back(self) -> Iterator[Grid]:
        """LOAD the board's saved config back (decision 4): the joint's VREF is the saved one."""
        reply = yield from self._ask(ids.CONFIG_OP_LOAD)
        self._result["put_back"] = reply.result_name
        if not reply.ok:
            self._result["reason"] = f"{self._result.get('reason')}; LOAD to put the VREF back: {reply.result_name}"

    def _leg(self, sign: int, threshold: float, target: int | None = None) -> Iterator[Grid]:
        """Drive one way until an end, a not-an-end at the dwell limit, or *target*; the leg's
        summary. Raises ``RoutineLatch`` past the distance limit."""
        t0 = self._now
        start = self._count()
        samples: list[tuple[float, int, float]] = []
        anchor_count, anchor_t = start, t0
        left_start = at_start = False
        outcome, end_class, end_ma, still = None, None, None, 0.0
        while True:
            count, current = self._count(), self._current()
            samples.append((self._now, count, current))
            previous, self._last_reading = self._last_reading, count
            # A pot reading 0 is an open wiper (nothing inhibits a - drive then), unless it came
            # from near 0 or is the routine's first reading: the - end's dead zone (answer 20),
            # where the leg goes on to the stall rule.
            if self.feedback == "pot" and count == 0 and previous is not None and previous > POT_ZERO_FROM:
                self._last_reading = previous  # a later leg's 0 is still this drop
                outcome = "pot reads 0"
                break
            moved = abs(count - start)
            left_start = left_start or moved > self.tol
            if self.span is not None and moved > DISTANCE_LIMIT * self.span:
                raise RoutineLatch(
                    f"distance limit: joint {self.key} went {moved} counts {'+' if sign > 0 else '-'}, past "
                    f"{DISTANCE_LIMIT:.0%} of its expected {self.span}"
                )
            if target is not None and count >= target:
                outcome = "to count"
                break
            if abs(count - anchor_count) > self.tol:
                anchor_count, anchor_t = count, self._now
            still = self._now - anchor_t
            if still >= STALL_S:
                window = [i for t, _c, i in samples if t >= self._now - STALL_S]
                end_ma = _median(window)
                end_class = "switch" if end_ma <= threshold else "mechanical"
                if not left_start:
                    # Never left its start. On the - leg that may be the joint already at its -
                    # end (at once at a switch's current, after the dwell at a stop's): a
                    # provisional end, which the stroke accepts only if the + leg then moves. A
                    # + leg starts at the - end, so there it is "did not move".
                    if sign < 0 and (end_class == "switch" or still >= DWELL_S):
                        outcome, at_start = "end", True
                    elif still >= DWELL_S:
                        outcome = "did not move"
                elif sign > 0 and self.span is not None and moved < STUCK_FRACTION * self.span:
                    if still >= DWELL_S:
                        outcome = "stuck"
                else:
                    outcome = "end"
                if outcome is not None:
                    break
            yield self._grid(sign * self.duty)
        end = samples[-1][1]
        leg = {
            "sign": sign,
            "duty": sign * self.duty,
            "outcome": outcome,
            "start": start,
            "end": end,
            "travel": end - start,
            "left_start": left_start,
            "end_class": end_class if outcome == "end" else None,
            "end_ma": None if end_ma is None else round(end_ma, 1),
            "peak_ma": max((i for _t, _c, i in samples), default=None),
            "speed_cps": self._speed(samples),
            "stalled_s": round(still, 3),
            "t0": round(t0, 6),
            "t1": round(self._now, 6),
        }
        if outcome != "end" and end_ma is not None:
            leg["stall_class"] = end_class  # the current class where it stalled, for the record
        if at_start:
            leg["at_start"] = True  # an end only if the + leg then leaves its start
        if self.feedback == "pot" and outcome == "end" and end == 0:
            leg["dead_zone"] = True  # an end at pot 0: in the dead zone, not at a pot reading of its own
        return leg

    @staticmethod
    def _speed(samples: list[tuple[float, int, float]]) -> float | None:
        """Counts per second between 10% and 90% of the leg's travel, or None if it barely moved."""
        if len(samples) < 3:
            return None
        start, end = samples[0][1], samples[-1][1]
        travel = end - start
        if abs(travel) < 20:
            return None
        lo, hi = start + 0.1 * travel, start + 0.9 * travel
        crossed = lambda level: next((t for t, c, _i in samples if (c - level) * travel >= 0), None)  # noqa: E731
        t_lo, t_hi = crossed(lo), crossed(hi)
        if t_lo is None or t_hi is None or t_hi <= t_lo:
            return None
        return round(0.8 * abs(travel) / (t_hi - t_lo), 1)

    # -- mode: stroke --

    def _stroke(self) -> Iterator[Grid]:
        self._result.update(
            type=self.type, feedback=self.feedback, vref_mv=self.vref_mv, duty=self.duty,
            to_count=self.to_count, minus_only=self.minus_only, span_counts=self.span, reason="setting the VREF",
        )
        why = yield from self._set_vref(self.vref_mv)
        if why:
            self._result["reason"] = why
            return (yield from self._put_back())
        self._result["reason"] = "reading the floor"
        floor = yield from self._floor()
        threshold = floor + SWITCH_MARGIN_MA
        self._result.update(floor_ma=round(floor, 1), threshold_ma=round(threshold, 1), reason="driving -")
        legs = []
        self._result["legs"] = legs
        minus = yield from self._leg(-1, threshold)
        legs.append(minus)
        if minus["outcome"] == "end" and not self.minus_only:
            yield from self._zero_for(SETTLE_S)
            self._result["reason"] = "driving +"
            plus = yield from self._leg(1, threshold, self.to_count)
            legs.append(plus)
        yield from self._zero_for(SETTLE_S)
        self._result["final_count"] = self._count()  # after any coast
        ends = [leg for leg in legs if leg["outcome"] == "end"]
        # A provisional - end (at_start) is confirmed only by a + leg that left its start.
        confirmed = not minus.get("at_start") or (
            len(legs) > 1 and legs[1]["left_start"] and abs(legs[1]["travel"]) > self.tol
        )
        if minus["outcome"] != "end":
            self._result.update(reason=f"- leg: {minus['outcome']}")
        elif self.minus_only and minus.get("at_start"):
            self._result.update(
                reason=f"- leg didn't leave its start ({minus['end_ma']} mA): already at the - end, or not driving"
            )
        elif self.minus_only:
            self._result.update(
                ok=True, reason="at the - end", low_end=minus["end"], low_class=minus["end_class"],
                low_dead_zone=bool(minus.get("dead_zone")),
            )
        else:
            plus = legs[1]
            self._result.update(low_end=minus["end"], low_class=minus["end_class"], low_dead_zone=bool(minus.get("dead_zone")))
            if not confirmed:
                why = "+ leg: pot reads 0" if plus["outcome"] == "pot reads 0" else "did not move: neither leg left its start"
                self._result.update(reason=why, low_end=None, low_class=None, low_dead_zone=None)
            elif plus["outcome"] == "end":
                self._result.update(
                    ok=True, reason="end to end", high_end=plus["end"], high_class=plus["end_class"],
                    travel=plus["end"] - minus["end"],
                )
                if self.to_count is not None:
                    self._result["reason"] = f"reached the + end before count {self.to_count}"
            elif plus["outcome"] == "to count":
                self._result.update(ok=True, reason=f"at count {self.to_count}")
            else:
                self._result.update(reason=f"+ leg: {plus['outcome']}")
        if not confirmed:
            ends = []  # a + leg that ends without travel past the tolerance isn't an end either
        self._result["ends"] = len(ends)
        yield from self._put_back()

    # -- mode: seek --

    def _seek(self) -> Iterator[Grid]:
        ref = self.ref
        assert ref is not None
        self._result.update(type=self.type, feedback=self.feedback, duty=self.duty, ref=ref, steps=[], reason="checking the start")
        start = self._last_reading = self._count()
        near = max(self.tol, int(CLEAN_TRAVEL * ref["travel"]))
        if abs(start - ref["high_count"]) > near:
            self._result["reason"] = (
                f"the joint is at count {start}, not at the reference stroke's + end ({ref['high_count']} +-{near}): "
                "stroke it to its + end first (a board reboot also moves the hall count's zero)"
            )
            return
        steps = self._result["steps"]
        for vref in SEEK_VREFS_MV:
            self._result["reason"] = f"step {vref} mV"
            why = yield from self._set_vref(vref)
            if why:
                self._result["reason"] = why
                return (yield from self._put_back())
            floor = yield from self._floor()
            threshold = floor + SWITCH_MARGIN_MA
            minus = yield from self._leg(-1, threshold)
            yield from self._zero_for(SETTLE_S)
            plus = yield from self._leg(1, threshold)
            yield from self._zero_for(SETTLE_S)
            why_not = self._unclean(minus, plus)
            steps.append({
                "vref_mv": vref, "floor_ma": round(floor, 1), "threshold_ma": round(threshold, 1),
                "clean": why_not is None, "why_not": why_not,
                "legs": [minus, plus],
            })
            proposal = self._proposal(steps)
            if proposal is not None:
                self._result.update(ok=True, seek_vref_mv=proposal, reason=f"seek VREF {proposal} mV")
                break
            if vref >= SEEK_VREFS_MV[-2] and why_not is not None:
                break  # no pair can still come by 800 mV
        if not self._result["ok"]:
            self._result.update(
                seek_vref_mv=None,
                reason=f"no two clean steps by {SEEK_VREFS_MV[-2]} mV: stop and ask (the seek VREF would pass {STROKE_VREF_MAX_MV} mV)",
            )
        yield from self._put_back()

    def _unclean(self, minus: dict[str, Any], plus: dict[str, Any]) -> str | None:
        ref = self.ref
        assert ref is not None
        for leg, want in ((minus, ref["low_class"]), (plus, ref["high_class"])):
            side = "-" if leg["sign"] < 0 else "+"
            if leg.get("at_start"):
                return f"{side} leg: did not move"
            if leg["outcome"] != "end":
                return f"{side} leg: {leg['outcome']}"
            if leg["end_class"] != want:
                return f"{side} end {leg['end_class']}, the reference's is {want}"
            off = abs(abs(leg["travel"]) - ref["travel"]) / ref["travel"]
            if off > CLEAN_TRAVEL:
                return f"{side} travel {abs(leg['travel'])}, {off:.1%} off the reference's {ref['travel']}"
        return None

    @staticmethod
    def _proposal(steps: list[dict[str, Any]]) -> int | None:
        """The lowest clean step whose next step is also clean, plus 200 mV, if at most 1000."""
        clean = {s["vref_mv"] for s in steps if s["clean"]}
        for vref in SEEK_VREFS_MV:
            if vref in clean and vref + 100 in clean and vref + SEEK_MARGIN_MV <= STROKE_VREF_MAX_MV:
                return vref + SEEK_MARGIN_MV
        return None


# Every routine the bus owner knows, by name. Starting one also needs its name on the
# allow-list (``KRABBY_ALLOWED_ROUTINES``), which is empty by default.
REGISTRY: dict[str, type[Routine]] = {ZeroHold.name: ZeroHold, Commission.name: Commission, Stroke.name: Stroke}
