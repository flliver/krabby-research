import json
from collections import Counter
from pathlib import Path
import numpy as np
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
ROWS = ["site_trench__omni", "site_ledge_down__omni", "site_trench_d00_03__omni", "site_trench_d03_06__omni",
        "site_ledge_down_d00_03__omni", "site_ledge_down_d03_06__omni", "site_blockers__omni", "site_terraces__omni"]
for row in ROWS:
    for who in ("SITE9_new", "SITE9_tstar"):
        for es in (1, 2):
            d = LR / who / row / f"seed{es:03d}"
            if not d.exists():
                print(who, row, es, "MISSING"); continue
            st = sorted(p for p in d.iterdir() if p.is_dir())
            s = st[-1]
            rm = json.loads((s / "run_meta.json").read_text())
            sm = json.loads((s / "scenario_metrics.json").read_text())
            n = np.array([e["n_steps"] for e in sm["episodes"]]) * 0.02
            c = Counter(e["termination_reason"] for e in sm["episodes"])
            print(f"{who:12s} {row:30s} es{es} nst={len(st)} {s.name} {dict(c)} t_end p10/50/90 "
                  f"{np.percentile(n,10):.1f}/{np.median(n):.1f}/{np.percentile(n,90):.1f} "
                  f"env={rm.get('env_vars_manifest')} labels={rm['hold_labels']} speeds={rm['hold_speeds']}"
                  f" rec={sorted(p.name for p in (s/'site_rec').iterdir()) if (s/'site_rec').exists() else None}")
