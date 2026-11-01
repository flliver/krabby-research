import json
from collections import Counter
from pathlib import Path
import numpy as np
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
for who in ("SITE9_new", "SITE9_tstar"):
    for row in ("site_blockers__omni", "site_terraces__omni"):
        agg = Counter()
        hipF = []
        for es in (1, 2):
            st = sorted((LR / who / row / f"seed{es:03d}").iterdir())[0]
            sm = json.loads((st / "scenario_metrics.json").read_text())
            c = np.load(st / "site_rec" / sorted(p.name for p in (st / "site_rec").glob("crash_w*.npz"))[0])
            names = [str(s) for s in c["body_names"]]
            hips = [i for i, s in enumerate(names) if s.endswith("_Hip")]
            f = c["f_xy"]
            for e in sm["episodes"]:
                i, n = int(e["env_index"]), int(e["n_steps"])
                if e["termination_reason"] != "fall" or n <= 1:
                    continue
                z = np.load(st / "raw" / f"episode_{i:02d}.npz")
                q = z["root_quat_w"][:n].astype(float)
                w, x, y, zz = q[-1]
                tilt = float(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
                # recorder steps for env i: up to n (+1 maybe)
                fh = f[max(0, n - 3):min(f.shape[0], n + 2), i][:, hips].astype(float)
                fb = f[max(0, n - 3):min(f.shape[0], n + 2), i].astype(float)
                lc = z["leg_contact_force"][:n].astype(float)
                tdone = np.flatnonzero(c["term_crab_failure"][:, i])
                hipF.append(float(fh.max()))
                cls = "tilt" if tilt > 0.45 else ("hip_xy>500" if fh.max() > 500 else "other")
                agg[cls] += 1
                if cls == "other" and agg[cls] <= 3:
                    print("   other", who, row, es, i, n, "tilt", round(tilt, 3), "fh", fh.max(), "body max", fb.max(axis=0).round(0).tolist(),
                          "crab_fail_steps", tdone[:3].tolist(), "lc last max", lc[-3:].max().round(1))
        print(who, row, dict(agg), "hip|Fxy| last steps p50", np.median(hipF) if hipF else None)
