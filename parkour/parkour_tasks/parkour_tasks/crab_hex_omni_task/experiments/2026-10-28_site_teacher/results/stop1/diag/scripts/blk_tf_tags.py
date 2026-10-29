"""List every tfevents scalar tag of the pilot run (CPU, read-only) and summarise each series.

Writes ../blk_tf.json: per tag n, first/last step, mean of first 100 / middle 100 / last 100 logged values, min, max.
"""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parents[1] / "blk_tf.json"
files = sorted(RUN.glob("events.out.tfevents.*"))
res = {"files": [str(f) for f in files], "series": {}}
for f in files:
    ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
    ea.Reload()
    for t in ea.Tags()["scalars"]:
        ev = ea.Scalars(t)
        s = np.array([e.step for e in ev])
        v = np.array([e.value for e in ev], float)
        o = np.argsort(s)
        s, v = s[o], v[o]
        n = len(v)

        def w(a, b):
            return float(np.nanmean(v[a:b])) if b > a else None

        res["series"][t] = {"n": n, "first_step": int(s[0]), "last_step": int(s[-1]),
                            "first100": w(0, min(100, n)), "mid100": w(max(0, n // 2 - 50), n // 2 + 50),
                            "last100": w(max(0, n - 100), n), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
OUT.write_text(json.dumps(res, indent=1))
for t, r in res["series"].items():
    if "site_level/" in t or "site_track_p50/" in t:
        continue
    print(f"{t:70s} n={r['n']:5d} f100={r['first100']:.5g} mid={r['mid100']:.5g} l100={r['last100']:.5g}")
