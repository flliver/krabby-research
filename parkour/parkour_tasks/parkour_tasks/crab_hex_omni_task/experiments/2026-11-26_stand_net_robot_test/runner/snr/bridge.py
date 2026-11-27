"""Action bridge: the executed stand action -> T values (PLAN A1 "Action bridge").

* policy columns 6-17 -> FLHL..RRHL, FLKL..RRKL; the 6 cam columns are dropped (T never moves a yaw);
* hip T = hip counts / 1069; knee T = 1 - c_sim / S with that knee's own recorded stroke S;
* a finite check runs before anything reaches the SDK (its clamp turns NaN into 1.0 = full extend);
* the stage envelope: on the table a commanded hip above 560 counts is CLAMPED to 560 and logged (a measured hip
  above 560 + margin is an abort, in the monitor); on the floor a commanded hip outside 337-594 is an ABORT
  (D6). There is no knee envelope (D6 sets none);
* a per-step change limit (counts per send, provisional until B3) moves a large jump over several sends.

The firmware's target arithmetic is mirrored in :func:`fw_target` for the monitors and the A3 oracle check: the SDK
sends T to 3 decimals, the firmware takes ``minStop + (long)(v * range)`` and clamps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import layout as L
from .kin import HIP_FULL_COUNTS

HIP_T_MIN, HIP_T_MAX = 8, 1059            # firmware clamp of a hall hip's T target (switch / extend insets)
KNEE_C_MIN, KNEE_C_INSET = 25, 8           # knee c clamp [25, S - 8]


class BridgeAbort(RuntimeError):
    """A command the bridge must not send (non-finite, outside the floor envelope)."""


def fw_target(joint: str, t_value: float, S: float | None = None) -> int:
    """The firmware's integer target in counts from the curl end (hip counts, knee c) for a T value."""
    v = round(max(0.0, min(1.0, float(t_value))), 3)
    if joint.endswith("HL"):
        return int(min(max(int(v * HIP_FULL_COUNTS), HIP_T_MIN), HIP_T_MAX))
    s = int(S)
    x = -s + int(v * s)                     # frame -S..0, (long) truncation toward zero of a positive product
    c = -x
    return int(min(max(c, KNEE_C_MIN), s - KNEE_C_INSET))


def counts_from_pos(joint: str, pos: float, S: float | None = None) -> float:
    """Telemetry pos (0-1) -> hip counts from the curl switch / knee c from the curl stop."""
    if joint.endswith("HL"):
        return float(pos) * HIP_FULL_COUNTS
    return float(S) * (1.0 - float(pos))


def counts_from_t(joint: str, t_value: float, S: float | None = None) -> float:
    """A T value -> hip counts / knee c (the inverse of :func:`t_from_counts`, before the firmware's truncation)."""
    if joint.endswith("HL"):
        return float(t_value) * HIP_FULL_COUNTS
    return float(S) * (1.0 - float(t_value))


def t_from_counts(joint: str, counts: float, S: float | None = None) -> float:
    if joint.endswith("HL"):
        return float(counts) / HIP_FULL_COUNTS
    return 1.0 - float(counts) / float(S)


@dataclass
class BridgeOut:
    counts: dict                 # desired counts per joint (hip counts, knee c_sim) before limits
    sent_counts: dict            # after envelope + change limit
    t_values: dict               # what goes to the SDK (finite, in [0, 1])
    clamped: list = field(default_factory=list)
    limited: list = field(default_factory=list)


class Bridge:
    def __init__(self, kin, strokes: dict, *, table_hip_max: float = 560.0, floor_hip_band=(337.0, 594.0),
                 max_step_counts: float | None = 25.0):
        self.kin = kin
        self.S = {k: float(v) for k, v in strokes.items()}
        missing = [k for k in L.KNEES if k not in self.S]
        if missing:
            raise ValueError(f"knee strokes missing for {missing}")
        self.table_hip_max = float(table_hip_max)
        self.floor_hip_band = (float(floor_hip_band[0]), float(floor_hip_band[1]))
        self.max_step_counts = None if max_step_counts is None else float(max_step_counts)
        self.last_sent: dict = {}

    def reset_limit(self, current_counts: dict | None = None) -> None:
        """Start the change limit from ``current_counts`` (the joints' targets now), or from nothing."""
        self.last_sent = dict(current_counts or {})

    def desired_counts(self, a_stand18) -> dict:
        vals = [float(x) for x in a_stand18]
        if len(vals) != 18 or not all(math.isfinite(x) for x in vals):
            raise BridgeAbort(f"non-finite or malformed stand action: {vals}")
        out = {}
        for i, leg in enumerate(L.LEGS):
            hip, c_sim = self.kin.action_to_counts(vals[6 + i], vals[12 + i] * L.SIDE[i])
            out[L.HIPS[i]] = hip
            out[L.KNEES[i]] = c_sim
        for k, v in out.items():
            if not math.isfinite(v):
                raise BridgeAbort(f"non-finite rod target {k}={v}")
        return out

    def check_floor_envelope(self, counts: dict, *, what: str = "commanded") -> None:
        lo, hi = self.floor_hip_band
        bad = {k: round(v, 1) for k, v in counts.items() if k.endswith("HL") and not lo <= v <= hi}
        if bad:
            raise BridgeAbort(f"{what} hip outside the floor envelope {lo:g}-{hi:g} counts: {bad}")

    def to_t(self, counts: dict, *, stage: str, limit: bool = True, commit: bool = True) -> BridgeOut:
        """Envelope, change limit, T values. ``limit=False``: C1's raw loaded step (past the change limit).
        ``commit=False`` (shadow): the change limit's memory is not advanced."""
        clamped, limited = [], []
        sent = {}
        for k, v in counts.items():
            x = float(v)
            if stage == "table" and k.endswith("HL") and x > self.table_hip_max:
                clamped.append((k, round(x, 1)))
                x = self.table_hip_max
            if limit and self.max_step_counts is not None and k in self.last_sent:
                prev = self.last_sent[k]
                d = x - prev
                if abs(d) > self.max_step_counts:
                    limited.append((k, round(d, 1)))
                    x = prev + math.copysign(self.max_step_counts, d)
            sent[k] = x
        if stage == "floor":
            self.check_floor_envelope(sent)
        t = {}
        for k, x in sent.items():
            v = t_from_counts(k, x, self.S.get(k))
            if not math.isfinite(v):
                raise BridgeAbort(f"non-finite T for {k}")
            t[k] = max(0.0, min(1.0, v))
        if commit:
            self.last_sent.update(sent)
        return BridgeOut(dict(counts), sent, t, clamped, limited)

    def fw_targets(self, t_values: dict) -> dict:
        return {k: fw_target(k, v, self.S.get(k)) for k, v in t_values.items()}
