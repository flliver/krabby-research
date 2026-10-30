#!/usr/bin/env python3
"""STOP-1b trench_regression: dump every scalar tag of pilot-1 / pilot-2 tfevents to a pickle (scratchpad) so the
other trench scripts can read them fast.  CPU only, read-only on the runs.  Usage: trench_tb_dump.py OUT.pkl"""
import pickle
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    "pilot1": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
              "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot",
    "pilot2": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
              "crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2",
}
OUT = Path(sys.argv[1])
res = {}
for who, d in RUNS.items():
    out = {}
    for f in sorted(Path(d).glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            ev = ea.Scalars(tag)
            s, v = out.setdefault(tag, ([], []))
            s += [e.step for e in ev]
            v += [e.value for e in ev]
    res[who] = {k: (np.asarray(s), np.asarray(v, float)) for k, (s, v) in out.items()}
    print(who, len(res[who]), "tags")
OUT.write_bytes(pickle.dumps(res))
