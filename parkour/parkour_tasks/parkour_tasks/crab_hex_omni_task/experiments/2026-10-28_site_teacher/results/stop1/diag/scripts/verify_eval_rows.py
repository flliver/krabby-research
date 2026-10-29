"""Verifier: re-derive from raw/episode_XX.npz (root_pos_w, crab_failure, done, dt) the eval-row facts the report
cites: fall fraction, radial distance from the spawn (= tile centre, spawn offset 0) at the fall, time of the fall,
r_max, and the crossed fraction (r_max >= cross_r). Rows: pilot + T* trench / ledge_down, T* pits / ramps.
Writes diag/verify_eval_rows.json."""
import glob
import json

import numpy as np

BASE = "/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr"
OUT = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/stop1/diag/verify_eval_rows.json"
# cross_r per kind at eval d 0.6-1.0 (site_terrains.py): trench 2.4 + w/2 + 0.5, w = 0.15 + 0.30 d -> 3.065-3.125;
# ledge pad_r + 1.5 = 3.2; pits 4.1; ramps 4.1
CROSS = {"site_trench__omni": 3.125, "site_ledge_down__omni": 3.2, "site_pits__omni": 4.1, "site_ramps__omni": 4.1}
out = {}
for arm in ("SITE7_pilot", "SITE6_tstar"):
    for sc in CROSS:
        dirs = sorted(glob.glob(f"{BASE}/{arm}/{sc}/seed*/*/"))
        if not dirs:
            continue
        rec = {"n": 0, "falls": 0, "crossed": 0, "r_fall": [], "t_fall": [], "r_max": [], "len_s": [], "crossed_and_not_fall": 0}
        for d in dirs:
            for f in sorted(glob.glob(d + "raw/episode_*.npz")):
                z = np.load(f)
                p = z["root_pos_w"][:, :2]
                r = np.linalg.norm(p - p[0], axis=1)
                dt = float(z["dt"])
                cf = z["crab_failure"]
                fell = bool(cf.any())
                rmax = float(r.max())
                rec["n"] += 1
                rec["falls"] += fell
                rec["r_max"].append(rmax)
                rec["len_s"].append(len(r) * dt)
                crossed = rmax >= CROSS[sc]
                rec["crossed"] += crossed
                rec["crossed_and_not_fall"] += (crossed and not fell)
                if fell:
                    i = int(np.argmax(cf))
                    rec["r_fall"].append(float(r[i]))
                    rec["t_fall"].append(i * dt)
        q = lambda a: [float(np.percentile(a, p)) for p in (10, 50, 90)] if a else None  # noqa: E731
        summ = {"n": rec["n"], "fall_frac": rec["falls"] / rec["n"], "crossed_frac": rec["crossed"] / rec["n"],
                "crossed_not_fall_frac": rec["crossed_and_not_fall"] / rec["n"],
                "r_fall_p10_50_90": q(rec["r_fall"]), "t_fall_p10_50_90": q(rec["t_fall"]), "r_max_p10_50_90": q(rec["r_max"]),
                "len_s_p10_50_90": q(rec["len_s"]), "dirs": dirs}
        out[f"{arm}/{sc}"] = summ
        print(arm, sc, {k: v for k, v in summ.items() if k != "dirs"})
json.dump(out, open(OUT, "w"), indent=1)
