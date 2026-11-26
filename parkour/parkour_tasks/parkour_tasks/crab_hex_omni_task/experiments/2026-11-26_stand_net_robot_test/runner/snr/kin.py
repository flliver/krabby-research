"""Hall counts <-> the sim's joint angles, and the stand action -> rod counts.

* Counts -> angles (the observation): the refit-v4 maps ``crab_hex_dimensions.hw_hip_deg`` /
  ``hw_knee_interior_deg`` (stdlib), hip counts from the curl switch, knee counts ``c`` from the curl stop.
  The sim's knee angle (left convention) is ``90 deg - interior``; right knees carry ``SIDE``.
* Action -> counts (the bridge): the trainer's ``sh_kin.angles_from_action`` (rod windows clamped), then the rod's
  fraction of its stroke: hip counts = fraction x 1069, knee ``c_sim`` = (1 - fraction) x 779 (the sim's knee stroke).
  A real knee keeps the sim's rod length, so its T is ``1 - c_sim / S`` with its own measured stroke S.

Both are the same linkage (checked to 1e-4 deg at 0, 396.9, 534.5, 800, 1069 hip counts and 0-779 knee counts).
"""
from __future__ import annotations

import math

from . import layout

HIP_FULL_COUNTS = 1069
KNEE_SIM_COUNTS = 779


class Kin:
    """Wraps the trainer's ``sh_kin`` (loaded through sh_core, so the plant variables are already checked)."""

    def __init__(self, sh_core):
        self.K = sh_core._kin()
        self.dims = self.K.dims
        self.TH0 = float(self.K.TH0)
        self.TK0 = float(self.K.TK0)
        self._hs = float(self.K.HIP_LEN_MAX_M - self.K.HIP_LEN_MIN_M)
        self._ks = float(self.K.KNEE_LEN_MAX_M - self.K.KNEE_LEN_MIN_M)
        if abs(self._hs * 1e3 * float(self.dims.HW_FIT_2026_11_24["hip_cpm"]) - HIP_FULL_COUNTS) > 0.5:
            raise RuntimeError("hip stroke in counts is not 1069 on this plant")
        if abs(self._ks * 1e3 * float(self.dims.HALL_COUNTS_PER_MM) - KNEE_SIM_COUNTS) > 0.5:
            raise RuntimeError("knee stroke in counts is not 779 on this plant")

    # ---- counts -> joint angles (rad, sim convention)
    def hip_angle(self, counts: float) -> float:
        return math.radians(self.dims.hw_hip_deg(float(counts)))

    def knee_left_angle(self, c: float) -> float:
        return math.radians(90.0 - self.dims.hw_knee_interior_deg(float(c)))

    def joint_obs(self, hip_counts, knee_c) -> tuple[list[float], list[float]]:
        """Observation columns 29-34 and 35-40: angle minus default; right knees x SIDE."""
        hips = [self.hip_angle(x) - self.TH0 for x in hip_counts]
        knees = [layout.SIDE[i] * (self.knee_left_angle(c) - self.TK0) for i, c in enumerate(knee_c)]
        return hips, knees

    # ---- action -> rod counts
    def action_to_counts(self, a_hip: float, a_knee_left: float) -> tuple[float, float]:
        """``(hip counts from the curl switch, knee c_sim from the curl stop)`` for raw hip / knee actions."""
        K = self.K
        th, tk = K.angles_from_action(float(a_hip), float(a_knee_left))
        hip = (float(K.hip_len(th)) - K.HIP_LEN_MIN_M) / self._hs * HIP_FULL_COUNTS
        frac_k = (float(K.knee_len(th, tk)) - K.KNEE_LEN_MIN_M) / self._ks
        return hip, (1.0 - frac_k) * KNEE_SIM_COUNTS

    # ---- inverse (tests, the A3 plant oracle)
    def counts_from_obs(self, hip_obs: float, knee_obs: float, leg: int) -> tuple[float, float]:
        K = self.K
        th = self.TH0 + float(hip_obs)
        tk = self.TK0 + layout.SIDE[leg] * float(knee_obs)
        hip = (float(K.hip_len(th)) - K.HIP_LEN_MIN_M) / self._hs * HIP_FULL_COUNTS
        frac_k = (float(K.knee_len(th, tk)) - K.KNEE_LEN_MIN_M) / self._ks
        return hip, (1.0 - frac_k) * KNEE_SIM_COUNTS
