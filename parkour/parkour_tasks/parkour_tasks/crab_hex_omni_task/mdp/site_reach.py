# SPDX-License-Identifier: BSD-3-Clause
"""Plant caps for the site terrain: the FK reach check (site teacher, ``experiments/2026-10-28_site_teacher/
DESIGN.md`` §3.9).

Model: ``crab_hex_forward_task/mdp/crab_hex_foot_fk.leg_points`` (A15+B mount, the left-leg sim
convention, ``sy`` for right legs), ``crab_hex_linkage`` (rod windows 0.45-0.65 m;
``hip_angle_from_length``, ``knee_angle_from_length(lambda_k, theta_h)``) and ``crab_hex_dimensions``
(yaw throw +-25 deg, sim joint limits), all path-loaded. Body level at h0 = 1.05 m above the support
(``GROUND_OFFSET_FROM_ROOT_M``); grid yaw 11 x hip rod 41 x knee rod 41 per leg, clipped to the joint
limits.

Per leg (rho = horizontal toe distance from the mount, rho0 at the default pose; z = toe height above
the support): ``rise_max`` = max z over samples with ``|rho - rho0| <= 0.25``, minus 0.05; ``drop_max``
= -min z over the same band, minus 0.05; ``step_over_max`` = max z over all samples, minus 0.05;
``gap_lateral_max`` = span of rho over samples with ``|z| <= 0.02``, minus 0.06 (pad width);
``gap_fore_aft_max`` = span of toe x over the same samples, minus 0.06.

:func:`reach_limits` returns them per leg and as the min over legs, plus ``toe_envelope = (max |x|,
max |y|)`` of the toe from the chassis centre over the whole grid, all legs (W5's blocked-path slack
envelope, DESIGN §1.1 / §7.4). The CLI (``python site_reach.py``) writes :data:`FK_REACH_JSON` (``h0``,
``grid``, ``per_leg``, ``min``, ``toe_envelope``, ``caps``, ``inputs_sha256``); ``site_terrains.py``
copies the caps from it as literals (:func:`caps_from_limits`: a ladder top above its limit is clamped,
and the clamp is recorded in the JSON's ``caps`` block). Caps are kinematic; payload does not enter.

Numpy, plus torch only because ``crab_hex_linkage`` is torch (float64 tensors in, numpy out); no isaaclab,
CPU only. The forward-task modules are path-loaded under a private package name (:data:`_PKG`), so
nothing is registered under a real dotted name.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

__all__ = [
    "H0_M", "YAW_SAMPLES", "HIP_ROD_SAMPLES", "KNEE_ROD_SAMPLES", "ROD_WINDOW_M", "RHO_BAND_M", "Z_MARGIN_M",
    "FLAT_Z_TOL_M", "PAD_WIDTH_M", "LIMIT_KEYS", "FK_REACH_JSON", "INPUT_FILES", "CAP_RULES", "reach_limits",
    "caps_from_limits", "inputs_sha256", "main",
]

#: Body level above the support (m): ``-GROUND_OFFSET_FROM_ROOT_M``.
H0_M = 1.05
YAW_SAMPLES = 11
HIP_ROD_SAMPLES = 41
KNEE_ROD_SAMPLES = 41
#: Linear-actuator rod window (m), hip and knee.
ROD_WINDOW_M = (0.45, 0.65)
#: The "near the default pose" band for rise / drop: ``|rho - rho0| <= RHO_BAND_M``.
RHO_BAND_M = 0.25
#: Margin taken off every height limit (m).
Z_MARGIN_M = 0.05
#: Toe heights within this of the support count as "on the ground" for the gap spans (m).
FLAT_Z_TOL_M = 0.02
#: Footpad width taken off every gap span (m).
PAD_WIDTH_M = 0.06
#: The per-leg limits, in the JSON's order.
LIMIT_KEYS = ("rise_max", "drop_max", "step_over_max", "gap_lateral_max", "gap_fore_aft_max")

_FWD_MDP = Path(__file__).resolve().parents[2] / "crab_hex_forward_task" / "mdp"
#: Where the CLI writes the limits and caps (the campaign directory).
FK_REACH_JSON = Path(__file__).resolve().parents[1] / "experiments" / "2026-10-28_site_teacher" / "fk_reach.json"
#: The three model files the limits are computed from (their sha256 goes into the JSON).
INPUT_FILES = ("crab_hex_foot_fk.py", "crab_hex_linkage.py", "crab_hex_dimensions.py")
#: The private package the forward-task modules are path-loaded under (``crab_hex_linkage``'s relative
#: ``from . import crab_hex_dimensions`` resolves inside it).
_PKG = "_crab_hex_site_reach_fwd"

#: Each plant cap: ``(name, PLAN ladder top, limit keys (min over them), extra margin)`` -- DESIGN §3.9:
#: ``DROP = min(0.35, drop_max)``, ``RISE = min(0.30, rise_max)``, ``GAP = min(0.45, gap_lateral_max,
#: gap_fore_aft_max)``, ``STRADDLE = min(0.70, step_over_max - 0.05)``.
CAP_RULES = (
    ("DROP_CAP_M", 0.35, ("drop_max",), 0.0),
    ("RISE_CAP_M", 0.30, ("rise_max",), 0.0),
    ("GAP_CAP_M", 0.45, ("gap_lateral_max", "gap_fore_aft_max"), 0.0),
    ("STRADDLE_CAP_M", 0.70, ("step_over_max",), 0.05),
)


def _fwd_modules():
    """``(foot_fk, linkage, dims)`` path-loaded from :data:`_FWD_MDP` under :data:`_PKG` (cached)."""
    if _PKG not in sys.modules:
        spec = importlib.machinery.ModuleSpec(_PKG, loader=None, is_package=True)
        spec.submodule_search_locations = [str(_FWD_MDP)]
        sys.modules[_PKG] = importlib.util.module_from_spec(spec)
    return tuple(importlib.import_module(f"{_PKG}.{name}")
                 for name in ("crab_hex_foot_fk", "crab_hex_linkage", "crab_hex_dimensions"))


def _leg_grid(fk, lk, dims, leg: str) -> dict[str, np.ndarray]:
    """Toe samples of one leg over the yaw x hip-rod x knee-rod grid (flattened, body frame, float64).

    Rod lengths -> angles through the linkage (the knee solved at each sample's hip angle: the action
    term's coupling), each clipped to the sim joint limits (left-leg convention; ``leg_points`` mirrors
    right legs by ``sy``). ``z`` is the toe height above the support with the body level at :data:`H0_M`.
    """
    yaw_lim = math.radians(dims.YAW_THROW_DEG)
    hip_lo, hip_hi = (math.radians(v) for v in dims.HIP_SIM_LIMITS_DEG)
    knee_lo, knee_hi = (math.radians(v) for v in dims.KNEE_SIM_LIMITS_LEFT_DEG)
    yaws = np.linspace(-yaw_lim, yaw_lim, YAW_SAMPLES)
    lam_h = torch.linspace(ROD_WINDOW_M[0], ROD_WINDOW_M[1], HIP_ROD_SAMPLES, dtype=torch.float64)
    lam_k = torch.linspace(ROD_WINDOW_M[0], ROD_WINDOW_M[1], KNEE_ROD_SAMPLES, dtype=torch.float64)
    th_t = lk.hip_angle_from_length(lam_h)                                  # (H,)
    tk = np.clip(lk.knee_angle_from_length(lam_k[None, :], th_t[:, None]).numpy(), knee_lo, knee_hi)  # (H, K)
    th = np.clip(th_t.numpy(), hip_lo, hip_hi)
    toes = np.empty((YAW_SAMPLES, HIP_ROD_SAMPLES, KNEE_ROD_SAMPLES, 3))
    for a, yaw in enumerate(yaws):
        for i in range(HIP_ROD_SAMPLES):
            for j in range(KNEE_ROD_SAMPLES):
                toes[a, i, j] = fk.leg_points(leg, float(yaw), float(th[i]), float(tk[i, j]))["toe"]
    mount = fk.mount_point(leg)
    toes = toes.reshape(-1, 3)
    return {"x": toes[:, 0], "y": toes[:, 1], "z": toes[:, 2] + H0_M,
            "rho": np.hypot(toes[:, 0] - mount[0], toes[:, 1] - mount[1])}


def _default_rho(fk, lk, leg: str) -> float:
    """rho0: horizontal toe distance from the mount at the default pose (both rods mid-stroke, yaw 0)."""
    toe = fk.leg_points(leg, 0.0, lk.hip_default_rad(), lk.knee_default_left_rad())["toe"]
    mount = fk.mount_point(leg)
    return float(math.hypot(toe[0] - mount[0], toe[1] - mount[1]))


def _span(values: np.ndarray) -> float:
    return float(values.max() - values.min()) if values.size else 0.0


def reach_limits() -> dict:
    """``{"h0": H0_M, "per_leg": {leg: {LIMIT_KEYS..., "rho0"}}, "min": {LIMIT_KEYS...}, "toe_envelope":
    (ax_m, ay_m)}`` from the FK grid (module docstring). Deterministic (no draw)."""
    fk, lk, dims = _fwd_modules()
    per_leg: dict[str, dict[str, float]] = {}
    ax = ay = 0.0
    for leg in fk.LEG_NAMES:
        g = _leg_grid(fk, lk, dims, leg)
        rho0 = _default_rho(fk, lk, leg)
        band = np.abs(g["rho"] - rho0) <= RHO_BAND_M
        flat = np.abs(g["z"]) <= FLAT_Z_TOL_M
        if not band.any() or not flat.any():
            raise RuntimeError(f"site_reach: leg {leg} has no grid sample in the rho band / on the support")
        per_leg[leg] = {
            "rise_max": float(g["z"][band].max()) - Z_MARGIN_M,
            "drop_max": -float(g["z"][band].min()) - Z_MARGIN_M,
            "step_over_max": float(g["z"].max()) - Z_MARGIN_M,
            "gap_lateral_max": _span(g["rho"][flat]) - PAD_WIDTH_M,
            "gap_fore_aft_max": _span(g["x"][flat]) - PAD_WIDTH_M,
            "rho0": rho0,
        }
        ax = max(ax, float(np.abs(g["x"]).max()))
        ay = max(ay, float(np.abs(g["y"]).max()))
    return {
        "h0": H0_M,
        "per_leg": per_leg,
        "min": {key: min(per_leg[leg][key] for leg in per_leg) for key in LIMIT_KEYS},
        "toe_envelope": (ax, ay),
    }


def caps_from_limits(limits: dict) -> dict:
    """The DESIGN §3.9 caps from :func:`reach_limits`' ``min`` block (:data:`CAP_RULES`):
    ``{name: {"cap", "ladder_top", "limit", "limit_keys", "clamped"}}`` with ``limit`` the min of the
    named limits minus the rule's extra margin, ``cap = min(ladder_top, limit)`` and ``clamped`` True
    where the plant, not the PLAN, sets the ladder top."""
    out = {}
    for name, top, keys, extra in CAP_RULES:
        limit = min(float(limits["min"][k]) for k in keys) - extra
        cap = min(top, limit)
        out[name] = {"cap": cap, "ladder_top": top, "limit": limit, "limit_keys": list(keys), "clamped": cap < top}
    return out


def inputs_sha256() -> dict:
    """sha256 of each :data:`INPUT_FILES` source and of their concatenation in that order (``"all"``)."""
    out, h_all = {}, hashlib.sha256()
    for name in INPUT_FILES:
        data = (_FWD_MDP / name).read_bytes()
        out[name] = hashlib.sha256(data).hexdigest()
        h_all.update(data)
    out["all"] = h_all.hexdigest()
    return out


def main(argv=None) -> int:
    """CLI: compute :func:`reach_limits`, the clamped caps and the inputs' sha256, write :data:`FK_REACH_JSON`."""
    parser = argparse.ArgumentParser(description="Site terrain plant caps: the FK reach check (DESIGN §3.9).")
    parser.add_argument("--out", type=Path, default=FK_REACH_JSON, help="JSON path (default: the campaign dir)")
    args = parser.parse_args(argv)
    limits = reach_limits()
    caps = caps_from_limits(limits)
    record = {
        "h0": limits["h0"],
        "grid": {"yaw": YAW_SAMPLES, "hip_rod": HIP_ROD_SAMPLES, "knee_rod": KNEE_ROD_SAMPLES,
                 "rod_window_m": list(ROD_WINDOW_M)},
        "per_leg": limits["per_leg"],
        "min": limits["min"],
        "toe_envelope": list(limits["toe_envelope"]),
        "caps": caps,
        "inputs_sha256": inputs_sha256(),
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.out}")
    for name, c in caps.items():
        print(f"  {name} = {c['cap']:.4f}  (ladder top {c['ladder_top']}, limit {c['limit']:.4f}"
              f"{', CLAMPED' if c['clamped'] else ''})")
    print(f"  toe_envelope = ({limits['toe_envelope'][0]:.4f}, {limits['toe_envelope'][1]:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
