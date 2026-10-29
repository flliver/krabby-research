"""Independent re-dump of the pilot tfevents (verifier): every scalar tag -> {tag: [(step, value), ...]}.

Writes diag/verify_tb.json. Uses tensorboard's EventAccumulator directly (not the reporter's dump).
"""
import glob
import json
import os
import sys

RUN = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot"
OUT = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/stop1/diag/verify_tb.json"

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

files = sorted(glob.glob(os.path.join(RUN, "events.out.tfevents.*")))
print("event files:", files)
out = {}
for f in files:
    ea = EventAccumulator(f, size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    tags = ea.Tags()
    for t in tags.get("scalars", []):
        out.setdefault(t, [])
        out[t] += [(e.step, float(e.value)) for e in ea.Scalars(t)]
    for t in tags.get("tensors", []):
        if t in out:
            continue
        try:
            import numpy as np
            from tensorboard.util import tensor_util
            vals = []
            for e in ea.Tensors(t):
                arr = tensor_util.make_ndarray(e.tensor_proto)
                if arr.size == 1:
                    vals.append((e.step, float(arr.reshape(-1)[0])))
            if vals:
                out[t] = vals
        except Exception as ex:  # noqa: BLE001
            print("skip tensor tag", t, ex)
print("n tags:", len(out))
site = sorted(t for t in out if "site_" in t or "terrain" in t or "promote" in t or "demote" in t)
print("site/terrain tags (%d):" % len(site))
for t in site:
    v = out[t]
    print("  %-60s n=%d first=(%d,%.4g) last=(%d,%.4g)" % (t, len(v), v[0][0], v[0][1], v[-1][0], v[-1][1]))
other = sorted(t for t in out if t not in site)
print("other tags:", other)
json.dump(out, open(OUT, "w"))
print("wrote", OUT)
