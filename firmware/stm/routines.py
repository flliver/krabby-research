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

P2 ships one routine, zero-hold. It sends zero duty, proves the stops, and is the template for
P3's and P4's routines.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Mapping, Protocol, Sequence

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


# Every routine the bus owner knows, by name. Starting one also needs its name on the
# allow-list (``KRABBY_ALLOWED_ROUTINES``), which is empty by default.
REGISTRY: dict[str, type[Routine]] = {ZeroHold.name: ZeroHold}
