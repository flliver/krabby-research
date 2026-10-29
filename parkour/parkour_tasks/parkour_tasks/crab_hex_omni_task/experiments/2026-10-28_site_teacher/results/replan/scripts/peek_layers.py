import json, sys
import numpy as np
from pathlib import Path
ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
for p in sorted(ROOT.glob("*/*/seed00*/*/site_rec/layers.npz")):
    with np.load(p, allow_pickle=False) as z:
        kind = z["kind"]; vs = float(z["vs"]); hf = z["height_field"].astype(np.float64) * vs
        u, c = np.unique(kind, return_counts=True)
        names = np.unique(z["terrain_names"])
        stamp = p.parent.parent
        rm = json.loads((stamp / "run_meta.json").read_text())
        has_crash = (p.parent / "crash_w00.npz").exists()
        print(str(p.parent.parent).replace(str(ROOT) + "/", ""), "site", bool(z["site"]), "mix", str(z["mix"]),
              "d", z["site_d_range"].tolist(), "kinds", dict(zip(u.tolist(), c.tolist())), "names", names.tolist()[:6],
              "hf range", round(hf.min(), 2), round(hf.max(), 2), "crash", has_crash, "ckpt", str(rm.get("checkpoint"))[-60:])
