#!/usr/bin/env python3
"""Before/after numbers of the leg geometry (legacy plant vs the measured A15+B_hw1124) and the FK pose check.

Runs each geometry in a fresh interpreter (KRABBY_LEG_GEOMETRY is read at import) through the sim's own linkage
(crab_hex_linkage) and foot FK (crab_hex_foot_fk), so it checks the code the env runs, without Isaac. Writes JSON.

  python geometry_table.py --out results/geometry_table.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parents[3]
MDP = TASKS / "crab_hex_forward_task" / "mdp"
FIT = TASKS / "crab_hex_omni_task" / "experiments" / "2026-11-24_leg_geometry_fit"
REFIT = HERE.parent / "results" / "refit_leg_v2.json"

PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import torch
import crab_hex_linkage as L, crab_hex_foot_fk as FK
D = L.dims
t = lambda x: torch.tensor(x, dtype=torch.float64)
hw = L.LEG_GEOMETRY == D.LEG_GEOMETRY_HW_2026_11_24
def arm_h(th): return 1000 * float(L.hip_moment_arm(t(th)))
def arm_k(tk): return 1000 * float(L.knee_moment_arm(t(L.hip_default_rad()), t(tk)))
hip_lo = float(L.hip_angle_from_length(t(L.HIP_LEN_MIN_M))); hip_hi = float(L.hip_angle_from_length(t(L.HIP_LEN_MAX_M)))
th0 = t(L.hip_default_rad())
k_a = float(L.knee_angle_from_length(t(L.KNEE_LEN_MIN_M), th0)); k_b = float(L.knee_angle_from_length(t(L.KNEE_LEN_MAX_M), th0))
h0, k0 = L.hip_default_rad(), L.knee_default_left_rad()
pts = FK.leg_points("ML", 0.0, h0, k0)
out = {
  "geometry": L.LEG_GEOMETRY, "knee_mount": L.DEFAULT_KNEE_MOUNT,
  "hip_joint_limits_deg": list(D.HIP_SIM_LIMITS_DEG), "knee_joint_limits_left_deg": list(D.KNEE_SIM_LIMITS_LEFT_DEG),
  "knee_interior_rom_deg": list(D.KNEE_INTERIOR_ROM_DEG),
  "hip_rod_window_mm": [1000 * L.HIP_LEN_MIN_M, 1000 * L.HIP_LEN_MAX_M],
  "hip_angle_at_rod_window_deg": [math.degrees(hip_lo), math.degrees(hip_hi)],
  "knee_rod_window_mm": [1000 * L.KNEE_LEN_MIN_M, 1000 * L.KNEE_LEN_MAX_M],
  "knee_interior_at_rod_window_deg": sorted([90 - math.degrees(k_a), 90 - math.degrees(k_b)]),
  "hip_pin_radius_in": L.FEMUR_ATTACH_R_M / D.IN_TO_M, "hip_pin_phase_deg": math.degrees(L.HIP_PIN_PHASE_RAD),
  "hip_anchor_u_d_in": [L.HIP_ANCHOR_U_M / D.IN_TO_M, L.HIP_ANCHOR_D_M / D.IN_TO_M],
  "knee_lever_in": L.KNEE_LEVER_M / D.IN_TO_M,
  "knee_femur_anchor_s_n_in": [L.KNEE_FEMUR_ANCHOR_S_M / D.IN_TO_M, L.KNEE_FEMUR_ANCHOR_N_M / D.IN_TO_M],
  "knee_lever_phase_deg": math.degrees(L.KNEE_FEMUR_LEVER_PHASE_RAD),
  "hip_force_n": L.HIP_FORCE_N, "knee_force_n": L.KNEE_FORCE_N, "hip_speed_mm_s": 1000 * L.HIP_SPEED_M_S,
  "knee_speed_mm_s": 1000 * L.KNEE_SPEED_M_S,
  "default_hip_deg": math.degrees(h0), "default_knee_interior_deg": 90 - math.degrees(k0),
  "hip_arm_mm_per_rad": {"lo": arm_h(hip_lo + 0.02), "default": arm_h(h0), "hi": arm_h(hip_hi - 0.02)},
  "knee_arm_mm_per_rad_default": arm_k(k0),
  "hip_max_joint_speed_deg_s_at_default": math.degrees(L.HIP_SPEED_M_S / (arm_h(h0) / 1000)),
  "hip_max_torque_nm_at_default": L.HIP_FORCE_N * arm_h(h0) / 1000,
  "default_toe_z_below_root_m": -float(pts["toe"][2]),
  "default_toe_out_of_wall_m": abs(float(pts["toe"][1])) - D.LEG_MOUNT_Y_M,
  "knee_hip_coupling_m_per_rad_default": float(L.knee_hip_coupling(t(h0), t(k0))),
}
if hw:
    import fitted_leg as F
    sys.path.insert(0, sys.argv[3])
    import refit_leg as R
    RF = json.load(open(sys.argv[4]))
    RP = R.params([RF["params"][k] for k in R.NAMES])
    meas = {"A": (0, 0, 5.0, -10.0), "B": (0, 157, 16.0, -13.0), "C": (475, 157, 5.0, -19.0), "D": (1069, 157, -16.5, -6.0)}
    psi = math.radians(abs(RP["psi"]))
    poses = {}
    for name, (hc, kc, s, h) in meas.items():
        th = float(L.hip_angle_from_length(t(D.hw_hip_rod_in(hc) * D.IN_TO_M)))
        tk = float(L.knee_angle_from_length(t(D.hw_knee_rod_in(kc) * D.IN_TO_M), t(th)))
        p = FK.leg_points("FL", 0.0, th, tk, splay_deg=0.0)  # leg plane unyawed: u = |y| - wall, then side = u cos(psi)
        pv = FK.leg_points("FL", 0.0, th, tk, splay_deg=0.0)["pivot"]
        knee = p["knee"]; toe = p["toe"]
        u_tip = abs(float(toe[1])) - D.LEG_MOUNT_Y_M; z_tip = float(toe[2]) + D.BODY_SIZE_M[2] / 2
        d = (toe - knee) / float(((toe - knee) ** 2).sum() ** 0.5)
        ref = knee + RP["ta"] * D.IN_TO_M * d
        u_ref = abs(float(ref[1])) - D.LEG_MOUNT_Y_M; z_ref = float(ref[2]) + D.BODY_SIZE_M[2] / 2
        fs, fh = (float(v[0]) for v in R.toe_measures([hc], [kc], RP))
        poses[name] = {"counts": [hc, kc], "measured_in": [s, h],
                       "sim_tip_in": [u_tip / D.IN_TO_M * math.cos(psi), z_tip / D.IN_TO_M],
                       "sim_ref_in": [u_ref / D.IN_TO_M * math.cos(psi), z_ref / D.IN_TO_M],
                       "fit_in": [fs, fh]}
    out["fk_poses"] = poses
    out["fit_clearance"] = {"first_belly_contact_hip_counts_knee0": RF["first_belly_contact_knee0"],
                            "first_belly_contact_hip_counts_knee24": RF["first_belly_contact_knee24"],
                            "min_belly_gap_in": RF["min_belly_gap_in"]}
print(json.dumps(out))
"""


def run(env_extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR")}
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", PROBE, str(MDP), str(FIT), str(HERE), str(REFIT)], env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads(r.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"legacy": run({}), "hw_2026_11_24": run({"KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"})}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k in res["legacy"]:
        if k in res["hw_2026_11_24"] and k not in ("fk_poses",):
            print(f"{k:40s} {json.dumps(res['legacy'][k])[:60]:62s} {json.dumps(res['hw_2026_11_24'][k])[:70]}")
    for n, p in res["hw_2026_11_24"]["fk_poses"].items():
        print(n, json.dumps(p))
    print(json.dumps(res["hw_2026_11_24"]["fit_clearance"]))


if __name__ == "__main__":
    main()
