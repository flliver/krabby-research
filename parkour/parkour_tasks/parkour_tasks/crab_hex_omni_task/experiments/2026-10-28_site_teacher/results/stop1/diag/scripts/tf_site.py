"""Pilot tfevents: per-kind site curriculum scalars (level, crossed / fail fractions, track p50) over training.

Usage: python tf_site.py  -> writes ../tf_site.json and prints the tag list.
"""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parents[1] / "tf_site.json"
out = {}
for f in sorted(RUN.glob("events.out.tfevents.*")):
    ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
    ea.Reload()
    for tag in ea.Tags().get("scalars", []):
        if "site" in tag or "level" in tag.lower():
            ev = ea.Scalars(tag)
            out[tag] = ([e.step for e in ev], [e.value for e in ev])
tags = sorted(out)
print("n tags", len(tags))
res = {}
for t in tags:
    s, v = np.asarray(out[t][0]), np.asarray(out[t][1], float)
    o = np.argsort(s)
    s, v = s[o], v[o]
    bins = {}
    for lo in range(int(s.min()), int(s.max()) + 1, 250):
        m = (s >= lo) & (s < lo + 250)
        if m.any():
            bins[f"{lo}-{lo + 249}"] = round(float(np.nanmean(v[m])), 4)
    res[t] = {"n": int(len(s)), "first": float(v[0]), "last100_mean": float(np.nanmean(v[s >= s.max() - 99])),
              "max": float(np.nanmax(v)), "min": float(np.nanmin(v)), "bins250": bins,
              "steps": [int(s.min()), int(s.max())]}
    print(t, len(s), round(res[t]["first"], 4), round(res[t]["last100_mean"], 4), round(res[t]["max"], 4))
OUT.write_text(json.dumps(res, indent=1))
