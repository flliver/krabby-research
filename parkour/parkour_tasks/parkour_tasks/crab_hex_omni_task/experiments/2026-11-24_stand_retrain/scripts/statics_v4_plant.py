#!/usr/bin/env python3
"""Static rod forces to hold the robot up on the PLANT the stand fine-tune ran on (A15+B_hw1124, refit v4).

Replaces statics_fitted_leg.py for the record: that script used the first fit / the preliminary refit, put the
whole weight at the bare tibia tip, ignored the legs' own weight and split a tripod evenly. This one uses the sim's
own code and asset, so it describes exactly the plant the sim runs:

* joint angles and rod moment arms: crab_hex_linkage on the measured leg (KRABBY_LEG_GEOMETRY=hw_2026_11_24), hall
  counts -> rod length by crab_hex_dimensions.hw_hip_rod_in / hw_knee_rod_in, arms by finite differences of counts;
* leg geometry: crab_hex_foot_fk constants (pivot, femur, tibia, mounts, 15 deg splay);
* masses, link COMs and the footpad box: read from the plant USD (FL_Femur / FL_Tibia / FL_Footpad). The hip link
  (plate + both actuator bodies, as the sim books them) and the cam rotor ride on the yaw joint and do not load the
  pitch rods; femur, tibia and pad do;
* the load point is the footpad box's lowest corner (the sim's contact), not the bare tibia tip.

Statics, body level on a flat floor, every leg in the same posture:
* six feet, even load: each foot carries Fz = M g / 6 and a horizontal force |Fx| <= mu Fz in its leg plane (left
  and right legs' horizontal forces cancel);
* alternating tripod (vertical forces only): the loads follow from force and moment balance about the robot's COM
  (taken at the body centre: the legs are symmetric), so the lone middle foot carries about half the weight; once
  with every leg in the same posture, and once with the middle leg free to take its own posture (per-leg search).
Rod force = |joint torque| / moment arm, the larger of hip and knee. For each body height (+/- 1 cm, the body
centre's height above the floor) the posture that minimises it is reported; the toe contact must be at least
0.10 m outboard of the side wall (as statics_fitted_leg.py).

  KRABBY_LEG_GEOMETRY=hw_2026_11_24 KRABBY_HIP_ACTUATOR=yh8_500 python statics_v4_plant.py --out results/statics_v4_plant.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

for k, v in (("KRABBY_LEG_GEOMETRY", "hw_2026_11_24"), ("KRABBY_HIP_ACTUATOR", "yh8_500")):
    if os.environ.setdefault(k, v) != v:
        raise SystemExit(f"{k}={os.environ[k]!r}: this script describes the measured-leg plant ({k}={v})")

HERE = Path(__file__).resolve().parent
TASKS = HERE.parents[3]
sys.path.insert(0, str(TASKS / "crab_hex_forward_task" / "mdp"))
import torch  # noqa: E402

import crab_hex_foot_fk as FK  # noqa: E402
import crab_hex_linkage as L  # noqa: E402

D = L.dims
assert L.LEG_GEOMETRY == D.LEG_GEOMETRY_HW_2026_11_24 and FK.dims.LEG_GEOMETRY_NAME == D.LEG_GEOMETRY_HW_2026_11_24
USD = HERE.parents[6] / "assets" / "variants" / "crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
G = 9.81
HEIGHTS = (0.60, 0.65, 0.70, 0.74, 0.80, 0.90, 0.913, 1.00, 1.064, 1.15, 1.25, 1.289, 1.35)
MUS = (0.0, 0.45, 0.8)  # 0.45 = the sim's plywood static friction; 0.8 for comparison
REACH_MIN_M = 0.10
LEGS = FK.LEG_NAMES


def usd_link(name: str) -> dict:
    """mass, centerOfMass and scale of one prim in the plant USD (text parse)."""
    txt = USD.read_text()
    i = txt.index(f'"{name}"')
    blk = txt[i:txt.index("\n        }", i)]
    num = r"(-?[0-9.eE+-]+)"
    out = {"mass": float(re.search(r"physics:mass = " + num, blk).group(1))}
    m = re.search(r"centerOfMass = \(" + ", ".join([num] * 3) + r"\)", blk)
    out["com"] = tuple(float(x) for x in m.groups()) if m else (0.0, 0.0, 0.0)
    m = re.search(r"xformOp:scale = \(" + ", ".join([num] * 3) + r"\)", blk)
    out["scale"] = tuple(float(x) for x in m.groups()) if m else (1.0, 1.0, 1.0)
    return out


def postures(step: float = 2.0) -> dict:
    """Every (hip, knee) count pair on a grid: angles, arms, leg-plane points (relative to the pivot)."""
    hc, kc = np.meshgrid(np.arange(0.0, D.HW_HIP_FULL_COUNTS + 0.5, step),
                         np.arange(0.0, D.HW_KNEE_FULL_COUNTS + 0.5, step), indexing="ij")
    hc, kc = hc.ravel(), kc.ravel()
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64)  # noqa: E731
    hip_len = lambda c: t(D.hw_hip_rod_in(c) * D.IN_TO_M)  # noqa: E731
    knee_len = lambda c: t(D.hw_knee_rod_in(c) * D.IN_TO_M)  # noqa: E731
    th = L.hip_angle_from_length(hip_len(hc)).numpy()
    tk = L.knee_angle_from_length(knee_len(kc), t(th)).numpy()
    d = 1.0  # counts
    ah = np.abs((2 * d / D.HW_FIT_2026_11_24["hip_cpm"] / 1000.0)
                / (L.hip_angle_from_length(hip_len(hc + d)).numpy() - L.hip_angle_from_length(hip_len(hc - d)).numpy()))
    ak = np.abs((2 * d / D.HALL_COUNTS_PER_MM / 1000.0)
                / (L.knee_angle_from_length(knee_len(kc + d), t(th)).numpy()
                   - L.knee_angle_from_length(knee_len(kc - d), t(th)).numpy()))
    # cross-check the finite-difference arms against the linkage's analytic ones
    ah_l = L.hip_moment_arm(t(th)).numpy()
    ak_l = L.knee_moment_arm(t(th), t(tk)).numpy()
    ok = (hc > 2) & (hc < D.HW_HIP_FULL_COUNTS - 2) & (kc > 2) & (kc < D.HW_KNEE_FULL_COUNTS - 2)
    arm_err = float(max(np.max(np.abs(ah - ah_l)[ok] / ah_l[ok]), np.max(np.abs(ak - ak_l)[ok] / ak_l[ok])))
    knee = np.stack([FK.FEMUR_LEN_M * np.cos(th), -FK.FEMUR_LEN_M * np.sin(th)], 1)
    a = np.stack([-np.sin(th + tk), -np.cos(th + tk)], 1)  # unit along the tibia, knee -> toe
    n = np.stack([np.cos(th + tk), -np.sin(th + tk)], 1)  # in-plane normal to the tibia
    toe = knee + FK.TIBIA_LEN_M * a
    return {"hc": hc, "kc": kc, "th": th, "tk": tk, "ah": ah, "ak": ak, "knee": knee, "a": a, "n": n, "toe": toe,
            "arm_rel_err_max": arm_err}


def leg_loads(P: dict, pad_corner: bool, leg_weight: bool) -> dict:
    """Contact point, root height and the leg's own gravity moments about the hip pivot and the knee."""
    fem, tib, pad = usd_link("FL_Femur"), usd_link("FL_Tibia"), usd_link("FL_Footpad")
    tibia_len = D.TIBIA_PART_LENGTH_IN * D.IN_TO_M
    knee_above_centre = tibia_len / 2.0 - D.TIBIA_ABOVE_KNEE_IN * D.IN_TO_M
    tib_com_below_knee = knee_above_centre - tib["com"][2]  # tibia local z = up the part
    toe, a, n, knee = P["toe"], P["a"], P["n"], P["knee"]
    if pad_corner:  # pad box centred on the toe tip: half extents along the tibia (local z) and across (local y)
        hz, hy = pad["scale"][2] / 2.0, pad["scale"][1] / 2.0
        corners = [toe + sz * hz * a + sy * hy * n for sz in (-1, 1) for sy in (-1, 1)]
        zs = np.stack([c[:, 1] for c in corners], 1)
        pick = np.argmin(zs, 1)
        contact = np.stack(corners, 1)[np.arange(len(toe)), pick]
    else:
        contact = toe
    fem_com = knee / 2.0  # femur prim origin = mid-hinge; its authored COM offset is ~1e-6 m
    tib_com = knee + tib_com_below_knee * a
    m_f, m_t, m_p = (fem["mass"], tib["mass"], pad["mass"]) if leg_weight else (0.0, 0.0, 0.0)
    g_h = G * (m_f * fem_com[:, 0] + m_t * tib_com[:, 0] + m_p * toe[:, 0])  # gravity moment about the pivot
    g_k = G * (m_t * (tib_com[:, 0] - knee[:, 0]) + m_p * (toe[:, 0] - knee[:, 0]))
    root_h = -(FK.PIVOT_Z_M + contact[:, 1])
    r_out = FK.PIVOT_OUTBOARD_M + contact[:, 0]  # contact outboard of the yaw axis / side wall, leg plane
    return {"contact": contact, "root_h": root_h, "r_out": r_out, "g_h": g_h, "g_k": g_k,
            "masses_kg": {"femur": m_f, "tibia": m_t, "pad": m_p}, "tib_com_below_knee_m": tib_com_below_knee,
            "pad_half_m": [pad["scale"][2] / 2.0, pad["scale"][1] / 2.0]}


def rod_force(P: dict, Lg: dict, fz: np.ndarray, fx: np.ndarray | float = 0.0) -> np.ndarray:
    c, knee = Lg["contact"], P["knee"]
    tau_h = c[:, 0] * fz - c[:, 1] * fx - Lg["g_h"]
    tau_k = (c[:, 0] - knee[:, 0]) * fz - (c[:, 1] - knee[:, 1]) * fx - Lg["g_k"]
    return np.maximum(np.abs(tau_h) / P["ah"], np.abs(tau_k) / P["ak"])


def foot_xy(r_out: np.ndarray) -> np.ndarray:
    """(n_postures, 6, 2) body-frame contact xy of every leg (yaw joint at 0, A15+B mounts)."""
    out = []
    for leg in LEGS:
        sy = FK.side_sign(leg)
        p = FK.mount_point(leg)
        psi = FK.mount_yaw(leg, FK.DEFAULT_SPLAY_DEG)
        out.append(np.stack([p[0] - math.sin(psi) * sy * r_out, p[1] + math.cos(psi) * sy * r_out], 1))
    return np.stack(out, 1)


def best_at_heights(force: np.ndarray, Lg: dict, P: dict) -> list:
    rows = []
    for h0 in HEIGHTS:
        m = (np.abs(Lg["root_h"] - h0) < 0.01) & (Lg["r_out"] > REACH_MIN_M) & np.isfinite(force)
        if not m.any():
            rows.append({"height_m": h0, "rod_force_n": None})
            continue
        i = np.flatnonzero(m)[np.argmin(force[m])]
        rows.append({"height_m": h0, "rod_force_n": float(force[i]), "hip_counts": float(P["hc"][i]),
                     "knee_counts": float(P["kc"][i]), "contact_out_of_wall_m": float(Lg["r_out"][i])})
    return rows


def body_table(P: dict, Lg: dict, mass: float) -> dict:
    W = mass * G
    out = {"mass_kg": mass, "six_feet": {}, "three_feet": {}}
    fz = np.full(len(P["hc"]), W / 6.0)
    for mu in MUS:
        best = np.full(len(fz), np.inf)
        for f in np.linspace(-mu, mu, 41):
            best = np.minimum(best, rod_force(P, Lg, fz, f * fz))
        out["six_feet"][f"mu_{mu}"] = best_at_heights(best, Lg, P)
    # alternating tripod FL+MR+RL (FR+ML+RR is its mirror), every leg in the same posture
    xy = foot_xy(Lg["r_out"])
    tri = (LEGS.index("FL"), LEGS.index("MR"), LEGS.index("RL"))
    A = np.stack([np.ones((len(fz), 3)), xy[:, tri, 0], xy[:, tri, 1]], 1)  # rows: sum F, sum F x, sum F y
    F = np.linalg.solve(A, np.tile(np.array([W, 0.0, 0.0]), (len(fz), 1))[..., None])[..., 0]
    F[(F < 0).any(1)] = np.nan  # COM outside the support triangle
    worst = np.max(np.stack([rod_force(P, Lg, F[:, j]) for j in range(3)], 1), 1)
    worst[~np.isfinite(worst)] = np.inf
    rows = best_at_heights(worst, Lg, P)
    for r in rows:  # the load split at the chosen posture
        if r["rod_force_n"] is not None:
            i = np.flatnonzero((P["hc"] == r["hip_counts"]) & (P["kc"] == r["knee_counts"]))[0]
            r["foot_load_fraction_FL_MR_RL"] = [float(x) for x in F[i] / W]
    out["three_feet"]["tripod_same_posture"] = rows
    out["three_feet"]["tripod_per_leg_posture"] = tripod_per_leg(P, Lg, W)
    return out


def tripod_per_leg(P: dict, Lg: dict, W: float, sub_step: int = 4, chunk: int = 256) -> list:
    """Alternating tripod with the two corner feet (FL, RL: mirror images) in one posture and the lone middle foot
    (MR) in its own, both at the same body height: by symmetry the corner pair balances the pitch moment, and the
    roll moment gives F_MR = W |y_c| / (|y_c| + y_m) (y = contact distance from the body's centre line)."""
    s = math.radians(FK.DEFAULT_SPLAY_DEG)
    sel = (P["hc"] % sub_step == 0) & (P["kc"] % sub_step == 0)
    rows = []
    for h0 in HEIGHTS:
        m = np.flatnonzero(sel & (np.abs(Lg["root_h"] - h0) < 0.01) & (Lg["r_out"] > REACH_MIN_M))
        if not len(m):
            rows.append({"height_m": h0, "rod_force_n": None})
            continue
        r = Lg["r_out"][m]
        cu, ku = Lg["contact"][m, 0], P["knee"][m, 0]
        gh, gk, ah, ak = Lg["g_h"][m], Lg["g_k"][m], P["ah"][m], P["ak"][m]
        yc, ym = FK.WALL_Y_M + math.cos(s) * r, FK.WALL_Y_M + r

        def f(idx, load):
            return np.maximum(np.abs(cu[idx] * load - gh[idx]) / ah[idx], np.abs((cu[idx] - ku[idx]) * load - gk[idx]) / ak[idx])

        best, arg = np.inf, None
        for a0 in range(0, len(m), chunk):
            ia = np.arange(a0, min(a0 + chunk, len(m)))[:, None]
            ib = np.arange(len(m))[None, :]
            f_m = W * yc[ia] / (yc[ia] + ym[ib])
            f_c = (W - f_m) / 2.0
            val = np.maximum(f(ia, f_c), f(ib, f_m))
            j = np.unravel_index(np.argmin(val), val.shape)
            if val[j] < best:
                best, arg = float(val[j]), (int(ia[j[0], 0]), int(ib[0, j[1]]), float(f_c[j] / W), float(f_m[j] / W))
        ia, ib, fc, fm = arg
        rows.append({"height_m": h0, "rod_force_n": best,
                     "corner_counts": [float(P["hc"][m[ia]]), float(P["kc"][m[ia]])],
                     "middle_counts": [float(P["hc"][m[ib]]), float(P["kc"][m[ib]])],
                     "foot_load_fraction_corner_middle": [fc, fm]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=2.0)
    a = ap.parse_args()
    P = postures(a.step)
    bodies = {"body_194lb": D.BODY_MASS_KG + 6 * D.LEG_MASS_KG,
              "body_150lb_no_batteries": D.BODY_NO_BATTERY_MASS_LB * D.LB_TO_KG + 6 * D.LEG_MASS_KG}
    res = {"plant": "A15+B_hw1124", "usd": USD.name, "leg_geometry": L.LEG_GEOMETRY, "grid_step_counts": a.step,
           "arm_fd_vs_linkage_rel_err_max": P["arm_rel_err_max"], "reach_min_m": REACH_MIN_M}
    variants = {"pad_corner+leg_weight": (True, True), "bare_toe+leg_weight": (False, True),
                "pad_corner+no_leg_weight": (True, False)}
    for vname, (pad, lw) in variants.items():
        Lg = leg_loads(P, pad, lw)
        if vname == "pad_corner+leg_weight":
            res["model"] = {k: Lg[k] for k in ("masses_kg", "tib_com_below_knee_m", "pad_half_m")}
        res[vname] = {b: body_table(P, Lg, m) for b, m in bodies.items()}
    # the zero-action (mid-stroke) posture: the settle test's stance, six feet, mu 0
    th0, tk0 = L.hip_default_rad(), L.knee_default_left_rad()
    P0 = postures(a.step)
    i0 = int(np.argmin((P0["th"] - th0) ** 2 + (P0["tk"] - tk0) ** 2))
    Lg = leg_loads(P0, True, True)
    m0 = bodies["body_194lb"]
    res["neutral_pose"] = {"hip_counts": float(P0["hc"][i0]), "knee_counts": float(P0["kc"][i0]),
                           "root_h_m": float(Lg["root_h"][i0]),
                           "rod_force_six_feet_mu0_n": float(rod_force(P0, Lg, np.full(len(P0["hc"]), m0 * G / 6.0))[i0])}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"arm finite-difference vs linkage: max rel err {P['arm_rel_err_max']:.2e}; model {json.dumps(res['model'])}")
    for vname in variants:
        for b in bodies:
            t = res[vname][b]
            print(f"== {vname} {b} ({t['mass_kg']:.1f} kg)")
            for key, rows in list(t["six_feet"].items()) + list(t["three_feet"].items()):
                print(f"  {key:22s} " + " ".join(
                    f"{r['height_m']:.3g}:{r['rod_force_n']:.0f}" if r["rod_force_n"] is not None else f"{r['height_m']:.3g}:-"
                    for r in rows))
    print("neutral pose:", json.dumps(res["neutral_pose"]))
    for r in res["pad_corner+leg_weight"]["body_194lb"]["three_feet"]["tripod_per_leg_posture"]:
        if r["rod_force_n"] is not None:
            print(f"  per-leg tripod at {r['height_m']}: {r['rod_force_n']:.0f} N corner {r['corner_counts']} middle "
                  f"{r['middle_counts']} loads {[round(x, 3) for x in r['foot_load_fraction_corner_middle']]}")


if __name__ == "__main__":
    main()
