#!/usr/bin/env python3
"""Refit the FL leg model on the DIRECT measurements (pivot, hip triangle, ...) taken after the 2026-11-24 ruler fit.

The first fit (``../2026-11-24_leg_geometry_fit/fitted_leg.py``) held the femur pivot at the CAD position (2.5 in
outboard, 3.25 in below the belly) and left the hip linkage free. The robot says otherwise (DATA p1: 3.75 in outboard,
2.5 in ABOVE the belly; DATA h1: plate anchor 15.75 in and femur pin 4.75 in from the pivot, 13.0 in pin-to-pin at hip
count 0). This script refits the same model family (fitted_leg's geometry and conventions: leg-plane (u, h) inches,
u from the side wall, h from the belly plane) with:

* the hip linkage written as the measured triangle (anchor distance + direction, pin radius + phase, rod at count 0)
  and its own hall scale (counts/mm; the knee's 5.33 is a direct measurement, the hip's 5.5 a rough one);
* every direct measurement in ``results/refit_data.json`` as a weighted residual (value, sigma);
* the toe poses A-D, the belly-contact fact (knee at its curl end: first belly contact at hip 941-1003) and the
  no-contact fact (knee 157-175: full hip sweep clear);
* hard physics: the hip rod must not pass dead centre before count 1069 (A + PF >= rod at 1069).

Multi-start Levenberg-Marquardt (scipy). Writes results/refit_leg.json: parameters, residuals, angle maps, contact
predictions, and the parameter spread over the starts that reach the best cost (+5 %).

  python refit_leg.py --data results/refit_data.json --out results/refit_leg.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "2026-11-24_leg_geometry_fit"))
import fitted_leg as F  # noqa: E402

MM = 25.4
HIP_FULL, KNEE_FULL = F.HIP_FULL_COUNTS, F.KNEE_FULL_COUNTS

# free parameters (inches / degrees / counts per mm) and their starting values
NAMES = ("a_f", "dp", "A", "A_dir", "Lh0", "hip_cpm", "r", "dk", "D", "b0", "psi", "ta", "tb", "pu", "ph")
X0 = {"a_f": 4.75, "dp": 0.0, "A": 15.9, "A_dir": 5.0, "Lh0": 13.0, "hip_cpm": 5.4, "r": 3.2, "dk": 40.0,
      "D": 18.3, "b0": 8.0, "psi": -6.4, "ta": 31.3, "tb": 0.0, "pu": 3.75, "ph": 2.5}
LO = {"a_f": 3.5, "dp": -60, "A": 6.0, "A_dir": -40, "Lh0": 4.0, "hip_cpm": 4.8, "r": 2.0, "dk": -20, "D": 8.0,
      "b0": 0.0, "psi": -40, "ta": 28.0, "tb": -2.5, "pu": 2.0, "ph": -1.0}
HI = {"a_f": 12.0, "dp": 60, "A": 30.0, "A_dir": 40, "Lh0": 25.0, "hip_cpm": 6.2, "r": 5.0, "dk": 90, "D": 24.0,
      "b0": 20.0, "psi": 30, "ta": 33.0, "tb": 2.5, "pu": 5.5, "ph": 4.5}


def params(x) -> dict:
    p = dict(zip(NAMES, map(float, x)))
    # fitted_leg's hip anchor is (uA outboard, zA up) from the pivot; A_dir = angle of P->A from vertical-up, + outboard
    p["uA"] = p["A"] * math.sin(math.radians(p["A_dir"]))
    p["zA"] = p["A"] * math.cos(math.radians(p["A_dir"]))
    return p


def hip_rod(counts, p):
    return p["Lh0"] + np.asarray(counts, float) / p["hip_cpm"] / MM


def hip_cos(counts, p):
    L = hip_rod(counts, p)
    return (p["A"] ** 2 + p["a_f"] ** 2 - L * L) / (2.0 * p["A"] * p["a_f"])


def hip_deg(counts, p):
    """Femur angle below horizontal (deg), fitted_leg.hip_angle_deg's convention."""
    g = np.arccos(np.clip(hip_cos(counts, p), -1.0, 1.0))
    return np.degrees(g - math.atan2(p["zA"], p["uA"]) + math.radians(p["dp"]))


def knee_deg(counts, p):
    """Interior femur-tibia angle (deg); the knee's 5.33 counts/mm is the direct measurement."""
    rod0 = math.sqrt(p["D"] ** 2 + p["r"] ** 2 + 2 * p["r"] * p["D"] * math.cos(math.radians(p["b0"] + p["dk"])))
    L = rod0 - np.asarray(counts, float) / F.COUNTS_PER_MM / MM
    c = (L * L - p["D"] ** 2 - p["r"] ** 2) / (2.0 * p["r"] * p["D"])
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0))) - p["dk"], c


def toe_measures(hc, kc, p):
    g = F.plane_geometry(hip_deg(hc, p), knee_deg(kc, p)[0], p, parts=())
    cps = math.cos(math.radians(p["psi"]))
    return g["toe"][:, 0] * cps, g["toe"][:, 1]


def belly_gap(hc, kc, p):
    hc, kc = np.broadcast_arrays(np.asarray(hc, float), np.asarray(kc, float))
    g = F.plane_geometry(hip_deg(hc.ravel(), p), knee_deg(kc.ravel(), p)[0], p, dense=True, parts=("tibia",))
    cps = math.cos(math.radians(p["psi"]))
    sh = np.stack([g["tibia"][..., 0] * cps, g["tibia"][..., 1]], -1)
    return (-F.max_height_inboard(sh, 0.0)).reshape(hc.shape)


def first_contact(kc, p, step=2.0):
    c = np.arange(0.0, HIP_FULL + 1e-9, step)
    gap = belly_gap(c, kc, p)
    hit = np.nonzero(gap <= 0.0)[0]
    if not len(hit):
        return float("nan")
    i = hit[0]
    if i == 0 or not np.isfinite(gap[i - 1]):
        return float(c[i])
    return float(c[i - 1] + step * gap[i - 1] / (gap[i - 1] - gap[i]))


def residuals(x, data, with_facts=True):
    p = params(x)
    r = []
    # toe poses
    names = list(data["poses"])
    hc = np.array([data["poses"][n]["counts"][0] for n in names], float)
    kc = np.array([data["poses"][n]["counts"][1] for n in names], float)
    s, h = toe_measures(hc, kc, p)
    for i, n in enumerate(names):
        sig = data["poses"][n].get("sigma_in", 1.0)
        r += [(s[i] - data["poses"][n]["side_in"]) / sig, (h[i] - data["poses"][n]["height_in"]) / sig]
    # direct measurements: value, sigma
    m = data["direct"]
    for key, fn in (
        # the ruler measured the pivot's horizontal distance from the side wall: the leg plane is yawed by psi about the
        # yaw axis on the wall (fitted_leg.to_body), so that distance is pu * cos(psi), like every other "side" reading
        ("pivot_outboard_in", lambda: p["pu"] * math.cos(math.radians(p["psi"]))), ("pivot_above_belly_in", lambda: p["ph"]),
        ("hip_PA_in", lambda: p["A"]), ("hip_PF_in", lambda: p["a_f"]), ("hip_L0_in", lambda: p["Lh0"]),
        ("hip_anchor_u_rel_pivot_in", lambda: p["uA"]),
        ("knee_anchor_from_knee_in", lambda: p["D"]),
    ):
        if key in m:
            r.append((fn() - m[key][0]) / m[key][1])
    for c, (L, sig) in m.get("hip_L_at_counts_in", {}).items():
        r.append((float(hip_rod(float(c), p)) - L) / sig)
    for key, (dl, sig) in m.get("hip_rod_travel_in_between_counts", {}).items():
        c1, c2 = (float(v) for v in key.split(","))
        r.append((float(hip_rod(c2, p) - hip_rod(c1, p)) - dl) / sig)
    for c, (deg, sig) in m.get("femur_deg_below_horizontal_at_hip_counts", {}).items():
        r.append((float(hip_deg(float(c), p)) - deg) / sig)
    for c, (deg, sig) in m.get("knee_interior_deg_at_knee_counts", {}).items():
        r.append((float(knee_deg(float(c), p)[0]) - deg) / sig)
    # tibia direction (knee -> toe) against gravity, degrees CCW from outboard-horizontal in the leg plane (toe straight
    # down = 270): = 180 - hip_deg + knee_interior. Independent of any femur inclinometer reading.
    for key, (deg, sig) in m.get("tibia_dir_deg_at_hip_knee_counts", {}).items():
        hc_, kc_ = (float(v) for v in key.split(","))
        model = 180.0 - float(hip_deg(hc_, p)) + float(knee_deg(kc_, p)[0])
        r.append((model - deg) / sig)
    # soft priors for parameters the data leave loose
    for key, val in data["priors"].items():
        if not key.startswith("_"):
            r.append((p[key] - val[0]) / val[1])
    # hard physics: no hip dead centre before the extend switch (1 mm margin), no knee dead centre at full counts
    over = float(hip_rod(HIP_FULL, p)) - (p["A"] + p["a_f"]) + 1.0 / MM
    r.append(max(0.0, over) * 50.0)
    kc_end = knee_deg(KNEE_FULL, p)[1]
    r.append(max(0.0, -0.98 - float(kc_end)) * 50.0)
    if with_facts:
        lo, hi = data["facts"]["belly_contact_knee0_hip_counts"]
        fc = first_contact(0.0, p)
        if not np.isfinite(fc):
            r.append(5.0)
        else:
            r.append(max(0.0, lo - fc, fc - hi) / 20.0)
        for kc_clear in data["facts"]["no_contact_knee_counts"]:
            g = float(np.min(belly_gap(np.arange(0.0, HIP_FULL + 1e-9, 8.0), kc_clear, p)))
            r.append(max(0.0, 0.5 - g) / 0.25)
    return np.array(r, float)


def fit(data, n_starts=60, seed=1):
    rng = np.random.default_rng(seed)
    lo = np.array([LO[k] for k in NAMES]); hi = np.array([HI[k] for k in NAMES])
    x0 = np.array([X0[k] for k in NAMES])
    sols = []
    for i in range(n_starts):
        start = x0 if i == 0 else np.clip(x0 + rng.normal(0, 0.15, len(x0)) * (hi - lo), lo + 1e-6, hi - 1e-6)
        try:
            # smooth stage without the step-like contact facts, then the full objective
            s1 = least_squares(residuals, start, bounds=(lo, hi), args=(data, False), max_nfev=400)
            s2 = least_squares(residuals, s1.x, bounds=(lo, hi), args=(data, True), max_nfev=200, diff_step=1e-3)
            sols.append((float(0.5 * np.sum(s2.fun ** 2)), s2.x))
        except Exception as e:  # pragma: no cover
            print(f"start {i}: {e!r}", file=sys.stderr)
            continue
    sols.sort(key=lambda t: t[0])
    return sols


def report(x, data) -> dict:
    p = params(x)
    out = {"params": {k: p[k] for k in NAMES + ("uA", "zA")}}
    names = list(data["poses"])
    hc = np.array([data["poses"][n]["counts"][0] for n in names], float)
    kc = np.array([data["poses"][n]["counts"][1] for n in names], float)
    s, h = toe_measures(hc, kc, p)
    out["poses"] = {n: {"model_in": [float(s[i]), float(h[i])],
                        "measured_in": [data["poses"][n]["side_in"], data["poses"][n]["height_in"]],
                        "resid_in": [float(s[i] - data["poses"][n]["side_in"]), float(h[i] - data["poses"][n]["height_in"])]}
                    for i, n in enumerate(names)}
    out["hip_deg_at_counts"] = {c: float(hip_deg(c, p)) for c in (0, 100, 200, 300, 400, 475, 500, 600, 700, 800, 900, 1000, 1069)}
    out["knee_interior_deg_at_counts"] = {c: float(knee_deg(c, p)[0]) for c in (0, 24, 100, 157, 175, 200, 300, 400, 500, 600, 700, 779)}
    out["hip_rod_in"] = [float(hip_rod(0, p)), float(hip_rod(HIP_FULL, p))]
    out["hip_dead_centre_margin_mm"] = float((p["A"] + p["a_f"] - hip_rod(HIP_FULL, p)) * MM)
    out["first_belly_contact_knee0"] = first_contact(0.0, p)
    out["first_belly_contact_knee24"] = first_contact(24.0, p)
    out["min_belly_gap_in"] = {kc_: float(np.min(belly_gap(np.arange(0.0, HIP_FULL + 1e-9, 4.0), kc_, p)))
                               for kc_ in (157, 175, 300)}
    out["cost"] = float(0.5 * np.sum(residuals(x, data) ** 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--starts", type=int, default=60)
    a = ap.parse_args()
    data = json.loads(Path(a.data).read_text())
    sols = fit(data, a.starts)
    best_cost, best_x = sols[0]
    res = report(best_x, data)
    near = [x for c, x in sols if c <= best_cost * 1.05 + 1e-9]
    spread = {}
    for c in (0, 300, 600, 800, 1000, 1069):
        v = [float(hip_deg(c, params(x))) for x in near]
        spread[f"hip_deg@{c}"] = [min(v), max(v)]
    for c in (157, 300, 500, 700, 779):
        v = [float(knee_deg(c, params(x))[0]) for x in near]
        spread[f"knee_int@{c}"] = [min(v), max(v)]
    res["spread_over_near_best_starts"] = {"n": len(near), **spread}
    res["data"] = data
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("cost", "hip_rod_in", "hip_dead_centre_margin_mm", "first_belly_contact_knee0",
                                          "first_belly_contact_knee24", "min_belly_gap_in")}, indent=0))
    print("params", {k: round(v, 3) for k, v in res["params"].items()})
    for n, v in res["poses"].items():
        print(n, [round(t, 2) for t in v["model_in"]], "resid", [round(t, 2) for t in v["resid_in"]])
    print("hip", {k: round(v, 1) for k, v in res["hip_deg_at_counts"].items()})
    print("knee", {k: round(v, 1) for k, v in res["knee_interior_deg_at_counts"].items()})
    print("spread", res["spread_over_near_best_starts"])


if __name__ == "__main__":
    main()
