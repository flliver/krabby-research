#!/usr/bin/env python3
"""Static rod forces to hold the robot up on the FITTED leg (numpy; no sim).

For every (hip, knee) hall-count pair the fitted FL leg (../../2026-11-24_leg_geometry_fit/fitted_leg.py) gives the
toe (tibia tip), knee and pivot in its leg plane and the two rods' moment arms (finite differences of angle vs rod
length). With the body level on a flat floor and the weight shared evenly by n feet (6 = all feet, 3 = tripod), each
foot carries Fz = m g / n; a horizontal floor force Fx (|Fx| <= mu Fz, inward or outward) is allowed per foot since the
left and right legs' horizontal forces cancel. The rod forces are |torque| / moment arm at the hip pivot and at the
knee. For each body-centre height (toe depth below the root, +/- 1 cm) the posture that minimises the LARGER of the two
rod forces is reported. Leg masses are ignored (they add a little), and the foot is the tibia tip (no pad).

  python statics_fitted_leg.py --out results/statics_fitted_leg.json
  python statics_fitted_leg.py --refit results/refit_leg.json --out results/statics_refit.json   # the refit leg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2026-11-24_leg_geometry_fit"))
import fitted_leg as F  # noqa: E402

IN = 0.0254
G = 9.81
LB = 0.45359237
LEG_KG = 11.884120094  # crab_hex_dimensions.LEG_MASS_KG (measured 26.2 lb leg)
HEIGHTS = (0.70, 0.80, 0.90, 1.00, 1.064, 1.15, 1.25, 1.35)


def _angle_fns(refit: dict | None):
    """(hip_deg(counts), knee_interior_deg(counts), params) of the first fit, or of a refit_leg.py result."""
    if refit is None:
        return F.hip_angle_deg, F.knee_interior_deg, None, F.COUNTS_PER_MM
    import refit_leg as R  # same directory
    p = R.params([refit["params"][k] for k in R.NAMES])
    return (lambda c: R.hip_deg(c, p)), (lambda c: R.knee_deg(c, p)[0]), p, p["hip_cpm"]


def arm_m_per_rad(counts, angle_fn, counts_per_mm=F.COUNTS_PER_MM):
    d = 1.0
    a1, a0 = np.radians(angle_fn(counts + d)), np.radians(angle_fn(counts - d))
    return np.abs((2 * d / counts_per_mm / 1000.0) / (a1 - a0))


def table(body_lb: float, mus=(0.0, 0.3, 0.5), refit: dict | None = None) -> dict:
    mass = body_lb * LB + 6 * LEG_KG
    hip_fn, knee_fn, p, hip_cpm = _angle_fns(refit)
    hc, kc = np.meshgrid(np.arange(0, 1070, 4.0), np.arange(0, 780, 4.0), indexing="ij")
    hc, kc = hc.ravel(), kc.ravel()
    g = F.plane_geometry(hip_fn(hc), knee_fn(kc), p, parts=())
    toe, knee, piv = g["toe_tip"], g["knee"], g["pivot"]
    ah, ak = arm_m_per_rad(hc, hip_fn, hip_cpm), arm_m_per_rad(kc, knee_fn)
    root_h = (-toe[:, 1] + 6.25) * IN
    reach = toe[:, 0] * IN  # toe outboard of the side wall, leg plane
    lev_h, lev_k = (toe[:, 0] - piv[0]) * IN, (toe[:, 0] - knee[:, 0]) * IN
    dz_h, dz_k = (piv[1] - toe[:, 1]) * IN, (knee[:, 1] - toe[:, 1]) * IN
    out = {"mass_kg": mass, "rows": []}
    for mu in mus:
        for nfeet in (6, 3):
            fz = mass * G / nfeet
            best = np.full(len(hc), np.inf)
            for fx in np.linspace(-mu, mu, 81) * fz:
                w = np.maximum(np.abs(fz * lev_h + fx * dz_h) / ah, np.abs(fz * lev_k + fx * dz_k) / ak)
                best = np.minimum(best, w)
            for h0 in HEIGHTS:
                m = (np.abs(root_h - h0) < 0.01) & (reach > 0.10)
                if not m.any():
                    continue
                i = np.flatnonzero(m)[np.argmin(best[m])]
                out["rows"].append({"mu": mu, "feet": nfeet, "height_m": h0, "min_max_rod_force_n": float(best[i]),
                                    "hip_counts": float(hc[i]), "knee_counts": float(kc[i]), "reach_m": float(reach[i])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--refit", default=None, help="a refit_leg.py result JSON (default: the first fit)")
    a = ap.parse_args()
    refit = json.loads(Path(a.refit).read_text()) if a.refit else None
    if refit is not None:
        sys.path.insert(0, str(HERE))
    res = {"leg": a.refit or "fitted_leg.FITTED", "body_194lb": table(194.0, refit=refit),
           "body_150lb_no_batteries": table(150.0, refit=refit)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name, t in res.items():
        if name == "leg":
            continue
        print(f"{name}: {t['mass_kg']:.1f} kg")
        for mu in (0.0, 0.5):
            for feet in (6, 3):
                rows = [r for r in t["rows"] if r["mu"] == mu and r["feet"] == feet]
                print(f"  mu {mu} {feet} feet: " + "  ".join(f"{r['height_m']:.2f}:{r['min_max_rod_force_n']:.0f}N" for r in rows))


if __name__ == "__main__":
    main()
