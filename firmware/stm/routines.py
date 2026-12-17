"""Host-side routines the bus owner runs (P2 B4a, decision 1).

A routine is a small state machine on the bus owner's thread: its constructor checks the
arguments (``ValueError`` refuses the start), and ``tick`` returns the next 6x3 grid of wire
duties, or ``None`` at its own planned end. A tick must never block: it runs on the thread
that makes every stop.

The bus owner, not the routine, enforces the time limit, the stale, fault and reboot guards,
the boards the routine may drive (every other board's row is sent as zero) and the duty cap.
A grid with a value that isn't a finite number counts as an error in the routine.

P2 ships one routine, zero-hold. It sends zero duty, proves the stops, and is the template for
P3's and P4's routines.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Mapping, Sequence

Grid = Sequence[Sequence[float]]

ZERO_GRID: tuple[tuple[float, float, float], ...] = tuple((0.0, 0.0, 0.0) for _ in range(6))


class Routine:
    """Base class. Subclasses set ``name`` and ``max_limit_s`` and implement ``tick``."""

    name: ClassVar[str] = ""
    # The longest time limit a start may ask for, in seconds.
    max_limit_s: ClassVar[float] = 0.0

    def __init__(self, args: Mapping[str, Any]) -> None:
        self.args = dict(args)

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
