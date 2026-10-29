"""Probe C (2b): the blind walker's footfall geometry on flat ground, from the eval rows' raw npz (CPU, read-only).

Flat-ground steps only: rows whose hazard starts at r >= 2.0 m (site_ramps, site_rubble, site_pits, site_trench at
eval d: inner edge >= 2.18 m), steps with the root within R_ROOT = 0.85 m of the tile centre (spawn feet sit at
0.98-1.06 m from the root, so every foot is inside ~1.95 m, on the flat pad), and a moving command
(|cmd_applied_xy| >= 0.15 m/s). Per foot: stance = foot_force_norm > F_ON; a swing = a contiguous non-stance run of
>= 3 steps bounded by stance on both sides. Reported:
  step_m       xy distance between consecutive touchdowns of the same foot (one swing)
  apex_m       swing apex clearance = max over the swing of (foot_pos_w z - terrain_z) minus that foot's median
               stance value (foot origin above the ground in stance), i.e. how high the foot origin lifts
  swing_s      swing duration
Writes ../gait_footfall.json.
"""
import glob
import json
from pathlib import Path

import numpy as np

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = Path(__file__).resolve().parents[1] / "gait_footfall.json"
R_ROOT, F_ON, V_MIN = 0.85, 5.0, 0.15
SCEN = ("site_ramps__omni", "site_rubble__omni", "site_pits__omni", "site_trench__omni")


def q(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), **{f"p{p}": round(float(np.percentile(v, p)), 4) for p in (10, 25, 50, 75, 90)}} \
        if v.size else {"n": 0}


def main():
    out = {}
    for arm in ("SITE6_tstar", "SITE7_pilot"):
        step, apex, swing = [], [], []
        for scen in SCEN:
            for sd in sorted(glob.glob(str(ROWS / arm / scen / "seed*"))):
                stamps = [p for p in sorted(glob.glob(sd + "/*/")) if Path(p, "scenario_metrics.json").exists()]
                if not stamps:
                    continue
                st = Path(stamps[-1])
                lay = np.load(st / "site_rec" / "layers.npz", allow_pickle=True)
                org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
                sm = json.loads((st / "scenario_metrics.json").read_text())
                for e in sm["episodes"]:
                    n = int(e["n_steps"])
                    if n < 60:
                        continue
                    with np.load(st / "raw" / f"episode_{int(e['env_index']):02d}.npz") as z:
                        root = z["root_pos_w"][:n, :2].astype(np.float64)
                        fz = z["foot_pos_w"][:n].astype(np.float64)
                        tz = z["terrain_z"][:n].astype(np.float64)
                        ff = z["foot_force_norm"][:n].astype(np.float64)
                        cmd = z["cmd_applied"][:n, :2].astype(np.float64)
                        dt = float(z["dt"])
                    o = org[np.argmin(np.linalg.norm(org - root[0], axis=1))]
                    ok = (np.linalg.norm(root - o, axis=1) < R_ROOT) & (np.linalg.norm(cmd, axis=1) >= V_MIN)
                    for f in range(6):  # noqa: B007
                        stc = ff[:, f] > F_ON
                        h = fz[:, f, 2] - tz[:, f]
                        if stc.sum() < 10:
                            continue
                        base = np.median(h[stc])
                        d = np.diff(np.concatenate([[1], stc.astype(np.int8), [1]]))
                        s0, s1 = np.where(d == -1)[0], np.where(d == 1)[0]     # swing [s0, s1)
                        for a, b in zip(s0, s1):
                            if a == 0 or b >= n or b - a < 3 or not ok[a:b].all():
                                continue
                            step.append(float(np.linalg.norm(fz[b, f, :2] - fz[a - 1, f, :2])))
                            apex.append(float(h[a:b].max() - base))
                            swing.append((b - a) * dt)
        out[arm] = {"step_m": q(step), "apex_m": q(apex), "swing_s": q(swing),
                    "share_apex_lt": {str(t): round(float((np.asarray(apex) < t).mean()), 4) if apex else None
                                      for t in (0.03, 0.05, 0.08, 0.10, 0.15)},
                    "share_step_lt": {str(t): round(float((np.asarray(step) < t).mean()), 4) if step else None
                                      for t in (0.10, 0.15, 0.20, 0.30)}}
        sw = np.asarray(swing) >= 0.2              # real swings (the < 0.2 s runs are contact flicker / taps)
        sa, ss = np.asarray(apex)[sw], np.asarray(step)[sw]
        out[arm]["swings_ge_0.2s"] = {
            "share_of_runs": round(float(sw.mean()), 4), "step_m": q(ss), "apex_m": q(sa),
            "share_apex_lt": {str(t): round(float((sa < t).mean()), 4) for t in (0.03, 0.05, 0.08, 0.10, 0.15)},
            "share_step_lt": {str(t): round(float((ss < t).mean()), 4) for t in (0.10, 0.15, 0.20, 0.30)}}
        print(arm, json.dumps(out[arm]))
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
