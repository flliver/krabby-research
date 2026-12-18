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
routines. P3a adds ``commission`` (A6, below).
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


# Every routine the bus owner knows, by name. Starting one also needs its name on the
# allow-list (``KRABBY_ALLOWED_ROUTINES``), which is empty by default.
REGISTRY: dict[str, type[Routine]] = {ZeroHold.name: ZeroHold, Commission.name: Commission}
