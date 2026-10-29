"""Verifier: T*'s own training tfevents (F19 p3b run), last-200-iteration means of the fall / level tags, so the
pilot's flat-column fall rate (0.23) can be compared with T*'s own training-time flat fall rate. Read-only."""
import glob
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB"
TAGS = ["Metrics/base_parkour/crab_failure_flat", "Metrics/base_parkour/crab_failure_obst",
        "Metrics/base_parkour/terrain_levels", "Metrics/base_parkour/terrain_levels_obst",
        "Train/mean_episode_length", "Episode_Termination/crab_failure", "Episode_Termination/total_terminates",
        "Metrics/base_parkour/track_ratio_mean", "Metrics/base_parkour/r_max_mean", "Payload/kg_mean"]
files = sorted(glob.glob(os.path.join(RUN, "events.out.tfevents.*")))
print("files", files)
for f in files:
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    for t in TAGS:
        if t not in tags:
            print("%-50s MISSING" % t)
            continue
        ev = ea.Scalars(t)
        steps = np.array([e.step for e in ev])
        vals = np.array([e.value for e in ev])
        last = steps >= steps.max() - 199
        first = steps <= steps.min() + 199
        print("%-50s steps %d..%d n=%d first200 %.4g last200 %.4g" % (t, steps.min(), steps.max(), len(steps), vals[first].mean(), vals[last].mean()))
    flat = [t for t in tags if "site_" in t]
    print("site tags in T* run:", len(flat))
