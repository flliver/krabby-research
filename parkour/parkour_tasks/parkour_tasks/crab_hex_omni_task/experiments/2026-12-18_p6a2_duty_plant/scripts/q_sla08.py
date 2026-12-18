#!/usr/bin/env python3
"""P6a2 PR A: the posture map q(h) of the SLA08-hip measured leg (plant ``A15+B_hw1124_sla08``) at NOMINAL pins, for P4,
and the hip lever / stance rod forces along it. numpy only (``sh_kin``, loaded by path under the plant's env).

For every root height h on a 5 mm grid: ``sh_kin.stance_angles(h)`` (toe at the default reach, body level, flat floor;
anchored to the plant's settled height), the hip and knee rod lengths, whether each sits inside its rod window and the
joint inside its USD stops, the hip lever |dL/dtheta|, and the static rod forces holding the 159.3 kg robot evenly on six
feet with the legs' own weight (``sh_kin.stance_joint_torques`` -> ``rod_forces``; + = the rod pushes). Flags:

* ``hip_over_rating``: |F_hip| > 200 N, the robot's hip as labelled (SLA08-24-100-200-450: 200 N load force, 100 mm/s;
  ``crab_hex_dimensions.HIP_ACTUATOR_SLA08_24_100_200``, Nick 12-18). Every row also carries the margin
  ``hip_margin_n`` = 200 - |F_hip| (negative = over) and ``hip_force_over_rating_x`` = |F_hip| / 200. No self-lock
  flag: the label gives no holding force, and the 2800 N of ``realized_plant.SELF_LOCK_N["sla08"]`` belonged to a
  2000 N variant that does not exist (a 100 mm/s screw may well be backdrivable);
* ``hip_lever_low``: lever < :data:`LEVER_MIN_M` (50 mm, ~0.43 x the mid-stroke lever: the rod force per N m of hip
  torque, and the hip's angle per mm of rod, more than 2.3 x mid-stroke's);
* ``knee_over_rating``: |F_knee| > 500 N (the YH8-523D's rating; the knee is the measured leg's, unchanged).

Each row carries the same forces on a TRIPOD (three feet loaded: ``*_tripod_n``), and the forces split so any robot mass M
can be read off: F(M) = ``*_per_100kg_n`` x M / 100 + ``*_leg_only_n`` (the toe-load share per 100 kg of robot, and the
legs' own weight with no toe load; six feet and tripod). ``TOTAL_MASS_KG`` is 159.3 kg today; the legacy model was
230.06 kg; the 2026-11-16 estimate of the robot without batteries was ~128 kg (``*_128kg_n`` columns).

``neutral_check``: the hip rod force at the neutral pose (both rods mid-stroke) and with the femur 10 deg up, six feet and
tripod, at 128 kg and per 100 kg, on THIS leg and on the LEGACY leg (``sh_kin`` in a clean child process with no
KRABBY_* set: the leg the 2026-11-16 static estimate used: 425-460 N six feet / 870-940 N tripod at neutral, 670 / 1320 N
femur 10 deg up, ~128 kg; it left out the legacy knee rod's pull on the hip -- ``at_128kg_without_knee_coupling_n``
reproduces it).

These are STATIC holding forces: what the screw must hold at duty 0 to keep the pose (the holding / self-lock force,
which the label does not give), and the least the motor must push to rise through the pose slowly (its stall force
must exceed it, plus friction and acceleration) -- ONLY with zero toe shear: every table assumes vertical foot loads.
A horizontal toe force enters the hip torque with about twice the vertical load's lever, so the hip rod force depends
strongly on it. ``shear_sensitivity``: the hip / knee rod forces at shear f_u = s x the foot load (+ outboard), six
feet, 159.3 kg; and the toe forces Isaac's settle implies, solved per leg from its PD hip and knee torques
(``results/settle_hw1124_sla08.json``, knee in the left convention, legs FL FR ML MR RL RR).

A second table walks the hip's whole rod window (450..650 mm, 10 mm steps): angle and lever, independent of h.

  python3 q_sla08.py [--out results/q_sla08_nominal.json]
  python3 q_sla08.py --neutral-json      # (internal) the neutral check of whatever plant the env selects
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
OMNI = CAMPAIGN.parents[1]                                  # crab_hex_omni_task
SH_KIN = OMNI / "experiments/2026-10-13_stand_height/scripts/sh_kin.py"
PHASES = OMNI.parent / "crab_hex_forward_task/config/crab_hex/crab_hex_phases.py"
PLANT = "A15+B_hw1124_sla08"
LEVER_MIN_M = 0.050
HIP_RATING_N = 200.0                                        # the label; build() checks sh_kin's HIP_FORCE_N equals it
KNEE_RATING_N = 500.0                                       # YH8-523D
H_GRID = (0.40, 1.50, 0.005)                                # m: lo, hi, step
#: sn3's table scenario (S/scripts/sn3_kit.compose): h = table_in * 0.0254 + 0.15875 (belly on the table), rise 2-4 in
TABLE_H_M = (22.5 * 0.0254 + 0.15875, (24.0 + 4.0) * 0.0254 + 0.15875)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def plant_kin():
    """``sh_kin`` under the plant's environment (``crab_hex_phases.PLANT_ENV``), with nothing else of KRABBY_* set."""
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    ph = _load("_q_sla08_phases", PHASES)
    os.environ.update({"KRABBY_PLANT": PLANT, **ph.PLANT_ENV[PLANT]})
    return _load("_q_sla08_sh_kin", SH_KIN)


def _split(K, th, tk) -> dict:
    """{n_feet: (hip per 100 kg, hip legs-only, knee per 100 kg, knee legs-only)} rod forces (signed, N): F(M) is linear in
    the robot mass M through the toe load M g / n; the legs' own weight is the constant part."""
    import numpy as np

    out = {}
    for n in (6, 3):
        a = K.rod_forces(th, tk, *K.stance_joint_torques(th, tk, 100.0 * K.G / n, leg_weight=False))
        b = K.rod_forces(th, tk, *K.stance_joint_torques(th, tk, 0.0, leg_weight=True))
        out[n] = (np.asarray(a[0]), np.asarray(b[0]), np.asarray(a[1]), np.asarray(b[1]))
    return out


def neutral(K) -> dict:
    """Hip rod force (N, |.|) at the neutral pose (both rods mid-stroke) and with the femur 10 deg up, six feet / tripod,
    per 100 kg + legs-only, at 128 kg and at the plant's TOTAL_MASS_KG."""
    import numpy as np

    out = {"leg_geometry": K.dims.LEG_GEOMETRY_NAME, "total_mass_kg": K.TOTAL_MASS_KG,
           "hip_lever_neutral_m": float(abs(K.dLh_dth(K.TH0)))}
    for name, th in (("neutral", K.TH0), ("femur_10deg_up", K.TH0 - math.radians(10.0))):
        th_a, tk_a = np.array([th]), np.array([K.TK0])
        sp = _split(K, th_a, tk_a)
        row = {"hip_deg": math.degrees(th), "hip_lever_m": float(abs(K.dLh_dth(th_a))[0])}
        for n, tag in ((6, "six"), (3, "tripod")):
            a, b = float(sp[n][0][0]), float(sp[n][1][0])
            # without the knee rod's pull on the hip (dLk/dth F_knee; zero on a femur-mounted knee, ~half the hip force
            # on the legacy hip-plate knee): the 2026-11-16 estimate's convention, which it reproduces
            unc = K.rod_forces_uncoupled(th_a, tk_a, *K.stance_joint_torques(th_a, tk_a, 128.0 * K.G / n))
            row[tag] = {"per_100kg_n": a, "leg_only_n": b, "at_128kg_n": abs(a * 1.28 + b),
                        "at_total_mass_n": abs(a * K.TOTAL_MASS_KG / 100.0 + b),
                        "at_128kg_without_knee_coupling_n": abs(float(unc[0][0]))}
        row["knee_coupling_dlk_dth"] = float(K.dLk_dth(th_a, tk_a)[0])
        out[name] = row
    return out


def _max_kg(rows, ka, kb):
    """{"robot_kg", "h_m"}: max over rows of the mass M with |a M / 100 + b| <= the hip rating (a > 0)."""
    best = None
    for r in rows:
        a, b = r[ka], r[kb]
        if a <= 0:
            continue
        m = (HIP_RATING_N - b) * 100.0 / a
        if m > 0 and (best is None or m > best["robot_kg"]):
            best = {"robot_kg": m, "h_m": r["h_m"]}
    return best


SHEARS = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.2, 0.55)
SETTLE_JSON = CAMPAIGN / "results/settle_hw1124_sla08.json"


def shear_sensitivity(K, h_grid) -> dict:
    """Hip / knee rod forces (signed N, + pushes) vs toe shear s (f_u = s x foot load, + outboard), six feet, 159.3 kg:
    at the band's low end, its zero-shear minimum (0.81 m) and the settled height, plus the band minimum |F_hip| per s;
    and Isaac's settle back-solved for each leg's toe forces from its PD torques."""
    import numpy as np

    n6 = K.foot_load_n(6)
    th, tk, ok = K.stance_angles(h_grid)
    rows_ok = np.zeros(len(h_grid), dtype=bool)
    for i in range(len(h_grid)):
        hi = K.HIP_LEN_MIN_M - 1e-9 <= K.hip_len(th[i]) <= K.HIP_LEN_MAX_M + 1e-9
        ki = K.KNEE_LEN_MIN_M - 1e-9 <= K.knee_len(th[i], tk[i]) <= K.KNEE_LEN_MAX_M + 1e-9
        st = (K.HIP_STOP_LO - 1e-9 <= th[i] <= K.HIP_STOP_HI + 1e-9 and K.KNEE_STOP_LO - 1e-9 <= tk[i] <= K.KNEE_STOP_HI + 1e-9)
        rows_ok[i] = bool(ok[i] and hi and ki and st)
    out = {"shears": list(SHEARS), "at_h": {}, "band_min_abs_hip_n": {}}
    for s in SHEARS:
        fh, fk = K.rod_forces(th, tk, *K.stance_joint_torques(th, tk, n6, f_u=s * n6))
        j = int(np.argmin(np.where(rows_ok, np.abs(fh), np.inf)))
        out["band_min_abs_hip_n"][str(s)] = {"h_m": float(h_grid[j]), "hip_n": float(abs(fh[j]))}
        for hq in (0.5, 0.81, K.H_SETTLED):
            i = int(np.argmin(np.abs(h_grid - hq)))
            out["at_h"].setdefault(f"{h_grid[i]:.3f}", {})[str(s)] = {"hip_n": float(fh[i]), "knee_n": float(fk[i])}
    st = json.loads(SETTLE_JSON.read_text())
    th_s, tk_s, _ = K.stance_angles(np.array([st["h_settled_m"] + 0.0037]))
    t0 = [float(x[0]) for x in K.stance_joint_torques(th_s, tk_s, 0.0, f_u=0.0)]
    tn = [float(x[0]) - b for x, b in zip(K.stance_joint_torques(th_s, tk_s, 1.0, f_u=0.0), t0)]
    tu = [float(x[0]) - b for x, b in zip(K.stance_joint_torques(th_s, tk_s, 0.0, f_u=1.0), t0)]
    A = np.array([[tn[0], tu[0]], [tn[1], tu[1]]])
    legs = []
    for i, (tau_h, tau_k) in enumerate(zip(st["hip_torque_nm"], st["knee_torque_nm"])):
        tau_k_left = tau_k if i % 2 == 0 else -tau_k                  # FL FR ML MR RL RR: right legs mirror the knee
        n, fu = np.linalg.solve(A, np.array([tau_h - t0[0], tau_k_left - t0[1]]))
        legs.append({"hip_torque_nm": tau_h, "knee_torque_left_nm": tau_k_left, "foot_load_n": float(n),
                     "shear_n": float(fu), "shear_over_load": float(fu / n)})
    m0 = [float(x[0]) for x in K.stance_joint_torques(th_s, tk_s, n6, f_u=0.0)]
    out["isaac_settle"] = {"legs": legs, "sum_load_over_weight": sum(l["foot_load_n"] for l in legs) / (6 * n6),
                           "model_zero_shear_torques_nm": {"hip": m0[0], "knee_left": m0[1]}}
    return out


def _rise_bound(feas, h_settled, total_kg) -> dict:
    """The robot rose from its belly under power on these hips (Nick 12-18), so the hip motors pushed at least the static
    stance force of some pose it rose through: a LOWER bound on what they drove (pose, mass, duty and VREF unknown), and
    only if the toe shear during the rise was zero or outboard (inboard shear lowers the hip force; ``shear_sensitivity``).
    ``any_stand``: the least six-foot force of any feasible stance (it ended standing somewhere in the band);
    ``q_low_end_to_settled``: the most six-foot force along q(h) from the band's low end to the settled height (if the
    rise followed this posture map there). Each at 159.3 kg, per 100 kg + legs only, and at 128 kg."""
    def pack(r):
        a, b = r["hip_rod_force_per_100kg_n"], r["hip_rod_force_leg_only_n"]
        return {"h_m": r["h_m"], "at_total_mass_n": abs(r["hip_rod_force_n"]), "total_mass_kg": total_kg,
                "per_100kg_n": a, "leg_only_n": b, "at_128kg_n": abs(a * 1.28 + b),
                "tripod_at_total_mass_n": abs(r["hip_rod_force_tripod_n"])}
    if not feas:
        return None
    rise = [r for r in feas if r["h_m"] <= h_settled + 1e-9]
    return {"any_stand": pack(min(feas, key=lambda r: abs(r["hip_rod_force_n"]))),
            "q_low_end_to_settled": pack(max(rise, key=lambda r: abs(r["hip_rod_force_n"]))) if rise else None}


def _legacy_neutral() -> dict:
    """:func:`neutral` on the legacy leg: this script in a child process with no KRABBY_* set (sh_kin's plant is read at
    import, so it cannot share this process)."""
    import subprocess

    env = {k: v for k, v in os.environ.items() if not k.startswith("KRABBY_")}
    out = subprocess.run([sys.executable, "-B", __file__, "--neutral-json"], env=env, capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def build(K) -> dict:
    import numpy as np

    if (K.HIP_FORCE_N, K.KNEE_FORCE_N) != (HIP_RATING_N, KNEE_RATING_N):
        raise SystemExit(f"plant ratings {K.HIP_FORCE_N} / {K.KNEE_FORCE_N} N != this report's {HIP_RATING_N} / "
                         f"{KNEE_RATING_N} N")
    lo, hi, step = H_GRID
    h = np.round(np.arange(lo, hi + step / 2, step), 6)
    th, tk, ok = K.stance_angles(h)
    lh, lk = K.hip_len(th), K.knee_len(th, tk)
    lever = np.abs(K.dLh_dth(th))
    tau_h, tau_k = K.stance_joint_torques(th, tk, K.foot_load_n(6))
    fh, fk = K.rod_forces(th, tk, tau_h, tau_k)
    fh3, fk3 = K.rod_forces(th, tk, *K.stance_joint_torques(th, tk, K.foot_load_n(3)))
    split = _split(K, th, tk)
    for n, (a_h, b_h, a_k, b_k) in split.items():       # the split reproduces the full model at TOTAL_MASS_KG
        full_h, full_k = (fh, fk) if n == 6 else (fh3, fk3)
        m = K.TOTAL_MASS_KG / 100.0
        assert np.allclose(a_h * m + b_h, full_h, atol=1e-6) and np.allclose(a_k * m + b_k, full_k, atol=1e-6)
    eps = 1e-9
    rows = []
    for i in range(len(h)):
        hip_in = bool(K.HIP_LEN_MIN_M - eps <= lh[i] <= K.HIP_LEN_MAX_M + eps)
        knee_in = bool(K.KNEE_LEN_MIN_M - eps <= lk[i] <= K.KNEE_LEN_MAX_M + eps)
        stops = bool(K.HIP_STOP_LO - eps <= th[i] <= K.HIP_STOP_HI + eps and K.KNEE_STOP_LO - eps <= tk[i] <= K.KNEE_STOP_HI + eps)
        rows.append({
            "h_m": float(h[i]), "reachable": bool(ok[i]), "feasible": bool(ok[i] and hip_in and knee_in and stops),
            "hip_rad": float(th[i]), "knee_left_rad": float(tk[i]),
            "hip_deg": math.degrees(th[i]), "knee_interior_deg": 90.0 - math.degrees(tk[i]),
            "hip_rod_m": float(lh[i]), "knee_rod_m": float(lk[i]), "hip_rod_in_window": hip_in, "knee_rod_in_window": knee_in,
            "joints_in_stops": stops, "hip_lever_m": float(lever[i]),
            "hip_torque_nm": float(tau_h[i]), "knee_torque_nm": float(tau_k[i]),
            "hip_rod_force_n": float(fh[i]), "knee_rod_force_n": float(fk[i]),
            "hip_margin_n": HIP_RATING_N - abs(float(fh[i])), "hip_force_over_rating_x": abs(float(fh[i])) / HIP_RATING_N,
            "hip_torque_at_rating_nm": HIP_RATING_N * float(lever[i]),
            "knee_margin_n": KNEE_RATING_N - abs(float(fk[i])),
            "hip_rod_force_tripod_n": float(fh3[i]), "knee_rod_force_tripod_n": float(fk3[i]),
            "hip_margin_tripod_n": HIP_RATING_N - abs(float(fh3[i])),
            "hip_rod_force_per_100kg_n": float(split[6][0][i]), "hip_rod_force_leg_only_n": float(split[6][1][i]),
            "hip_rod_force_tripod_per_100kg_n": float(split[3][0][i]),
            "hip_rod_force_tripod_leg_only_n": float(split[3][1][i]),
            "hip_rod_force_128kg_n": float(split[6][0][i] * 1.28 + split[6][1][i]),
            "hip_rod_force_tripod_128kg_n": float(split[3][0][i] * 1.28 + split[3][1][i]),
            "flags": [f for f, on in (("hip_over_rating", abs(fh[i]) > HIP_RATING_N),
                                      ("hip_lever_low", lever[i] < LEVER_MIN_M),
                                      ("knee_over_rating", abs(fk[i]) > KNEE_RATING_N)) if on],
        })
    window = []
    for L in np.round(np.arange(K.HIP_LEN_MIN_M, K.HIP_LEN_MAX_M + 1e-9, 0.010), 6):
        t = float(K.hip_angle(L))
        window.append({"hip_rod_m": float(L), "hip_deg": math.degrees(t), "hip_lever_m": float(abs(K.dLh_dth(t)))})
    feas = [r for r in rows if r["feasible"]]
    flagged = {f: [r["h_m"] for r in feas if f in r["flags"]] for f in
               ("hip_over_rating", "hip_lever_low", "knee_over_rating")}
    fits = [r["h_m"] for r in feas if abs(r["hip_rod_force_n"]) <= HIP_RATING_N]
    fits_any = {k: [r["h_m"] for r in rows if r["reachable"] and abs(r[k]) <= HIP_RATING_N]
                for k in ("hip_rod_force_n", "hip_rod_force_128kg_n", "hip_rod_force_leg_only_n")}
    fmin = min(feas, key=lambda r: abs(r["hip_rod_force_n"])) if feas else None
    def at(hq):
        r = min(rows, key=lambda r: abs(r["h_m"] - hq))
        return {k: r[k] for k in ("h_m", "hip_deg", "knee_interior_deg", "hip_rod_m", "knee_rod_m", "hip_lever_m",
                                  "hip_rod_force_n", "knee_rod_force_n", "hip_margin_n", "hip_force_over_rating_x",
                                  "hip_torque_nm", "hip_torque_at_rating_nm", "hip_rod_force_tripod_n",
                                  "hip_rod_force_per_100kg_n", "hip_rod_force_leg_only_n", "hip_rod_force_128kg_n",
                                  "hip_rod_force_tripod_128kg_n", "feasible", "flags")}
    return {
        "plant": PLANT, "leg_geometry": K.dims.LEG_GEOMETRY_NAME, "pins": "nominal (legacy SLA08: body 0 / -21 in, femur "
        "4.74 in, phase 0)", "h_settled_m": K.H_SETTLED, "h_offset_m": K.H_OFFSET, "toe_reach_u0_m": K.U0,
        "robot_kg": K.TOTAL_MASS_KG, "foot_load_n": K.foot_load_n(6),
        "hip_window_m": [K.HIP_LEN_MIN_M, K.HIP_LEN_MAX_M], "knee_window_m": [K.KNEE_LEN_MIN_M, K.KNEE_LEN_MAX_M],
        "hip_stops_deg": [math.degrees(K.HIP_STOP_LO), math.degrees(K.HIP_STOP_HI)],
        "knee_stops_left_deg": [math.degrees(K.KNEE_STOP_LO), math.degrees(K.KNEE_STOP_HI)],
        "defaults_deg": {"hip": math.degrees(K.TH0), "knee_interior": 90.0 - math.degrees(K.TK0)},
        "hip_actuator": {"item": "SLA08-24-100-200-450", "force_n": K.HIP_FORCE_N, "speed_m_s": K.HIP_SPEED_M_S,
                         "self_lock_n": None},
        "thresholds": {"hip_rating_n": HIP_RATING_N, "hip_lever_min_m": LEVER_MIN_M, "knee_rating_n": KNEE_RATING_N},
        "feasible_h_m": [feas[0]["h_m"], feas[-1]["h_m"]] if feas else None,
        "flagged_feasible_h_m": flagged,
        "hip_fits_under_rating_h_m": fits,
        "hip_fits_under_rating_any_reachable_h_m": fits_any,
        "least_hip_force_in_feasible": {k: min(abs(r[k]) for r in feas) for k in
                                        ("hip_rod_force_n", "hip_rod_force_tripod_n", "hip_rod_force_128kg_n",
                                         "hip_rod_force_tripod_128kg_n", "hip_rod_force_per_100kg_n",
                                         "hip_rod_force_leg_only_n")} if feas else None,
        # the heaviest robot whose static stance fits under the rating somewhere in the feasible band (F = a M / 100 + b,
        # a > 0 the toe-load share, b the legs' own weight; signed)
        "max_robot_kg_under_rating": {tag: _max_kg(feas, ka, kb) for tag, ka, kb in
                                      (("six_feet", "hip_rod_force_per_100kg_n", "hip_rod_force_leg_only_n"),
                                       ("tripod", "hip_rod_force_tripod_per_100kg_n", "hip_rod_force_tripod_leg_only_n"))},
        "rise_lower_bound": _rise_bound(feas, K.H_SETTLED, K.TOTAL_MASS_KG),
        "shear_sensitivity": shear_sensitivity(K, h),
        "neutral_check": {"this_leg": neutral(K), "legacy_leg": _legacy_neutral(),
                          "note_2026_11_16": {"robot_kg": 128, "six_feet_n": [425, 460], "tripod_n": [870, 940],
                                              "femur_10deg_up_six_tripod_n": [670, 1320]}},
        "hip_least_force_in_feasible": None if fmin is None else
            {k: fmin[k] for k in ("h_m", "hip_rod_force_n", "hip_margin_n", "hip_force_over_rating_x")},
        "headline": {"settled": at(K.H_SETTLED), "table_lo": at(TABLE_H_M[0]), "table_hi": at(TABLE_H_M[1])},
        "hip_lever_at_window_ends_m": [window[0]["hip_lever_m"], window[-1]["hip_lever_m"]],
        "rows": rows, "hip_window_walk": window,
        "source": {"script": str(Path(__file__).relative_to(OMNI.parents[2])), "sh_kin": str(SH_KIN.relative_to(OMNI.parents[2]))},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(CAMPAIGN / "results/q_sla08_nominal.json"))
    ap.add_argument("--neutral-json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.neutral_json:                      # the child of _legacy_neutral: the env it was given selects the plant
        print(json.dumps(neutral(_load("_q_sla08_sh_kin_child", SH_KIN))))
        return
    res = build(plant_kin())
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    hd = res["headline"]
    print(json.dumps({"feasible_h_m": res["feasible_h_m"], "hip_fits_under_rating_h_m": res["hip_fits_under_rating_h_m"],
                      "hip_least_force_in_feasible": res["hip_least_force_in_feasible"],
                      "lever_window_ends_m": res["hip_lever_at_window_ends_m"], "headline": hd}, indent=1))


if __name__ == "__main__":
    main()
