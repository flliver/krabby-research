"""Foot radii at spawn and at the fall step on T*'s / the pilot's site eval rows (CPU, read-only).

Per episode: radial distance of each foot from the tile origin at the first recorded step (the stance the robot
spawns in) and the root radius / time / segment at the last step of falling episodes. Answers: does the robot's
spawn stance already reach the hazard (pad edge 1.7 m; trench inner edge 2.4 - w/2; pit band 2.0 m)?
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
out = {}
for who in ("SITE6_tstar", "SITE7_pilot"):
    for sc in ("site_ledge_down__omni", "site_ledge_up__omni", "site_trench__omni", "site_pits__omni",
               "site_straddle__omni", "site_terraces__omni"):
        for st in sorted((ROOT / who / sc).glob("seed001/*")):
            if not (st / "scenario_metrics.json").exists():
                continue
            m = json.loads((st / "scenario_metrics.json").read_text())
            with np.load(st / "site_rec" / "layers.npz", allow_pickle=True) as z:
                org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
            f0, fmax, rfall, tfall = [], [], [], []
            for e in m["episodes"]:
                i = int(e["env_index"])
                with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
                    root = np.asarray(z["root_pos_w"], np.float64)[:, :2]
                    feet = np.asarray(z["foot_pos_w"], np.float64)[:, :, :2]
                    dt = float(z["dt"]) if "dt" in z.files else 0.02
                k = int(np.argmin(np.linalg.norm(org - root[0], axis=1)))
                rf = np.linalg.norm(feet - org[k], axis=-1)            # (T, 6)
                f0.append(rf[0])
                fmax.append(rf[0].max())
                if e["termination_reason"] == "fall":
                    rfall.append(float(np.linalg.norm(root[-1] - org[k])))
                    tfall.append(len(root) * dt)
            f0 = np.array(f0)
            rec = {"foot_r_at_spawn_p10_50_90": np.percentile(f0, [10, 50, 90]).round(3).tolist(),
                   "max_foot_r_at_spawn_p50": float(np.median(fmax)),
                   "n_fall": len(rfall),
                   "root_r_at_fall_p10_50_90": (np.percentile(rfall, [10, 50, 90]).round(3).tolist() if rfall else None),
                   "t_fall_s_p10_50_90": (np.percentile(tfall, [10, 50, 90]).round(2).tolist() if tfall else None)}
            out[f"{who}/{sc}"] = rec
            print(f"{who}/{sc}", json.dumps(rec))
(Path(__file__).resolve().parents[1] / "curriculum_spawn_feet.json").write_text(json.dumps(out, indent=1))
