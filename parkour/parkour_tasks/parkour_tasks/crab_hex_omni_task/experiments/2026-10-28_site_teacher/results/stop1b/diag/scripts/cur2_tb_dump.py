"""Dump every tfevents scalar of pilot-1 and pilot-2 to npz (CPU only). Usage: cur2_tb_dump.py OUT_DIR"""
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOGS = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
            "crab_hex_omni_teacher")
RUNS = {"pilot1": LOGS / "2026-10-29_03-14-29_SITE7_pilot", "pilot2": LOGS / "2026-10-29_21-14-18_SITE7b_pilot2"}
out = Path(sys.argv[1])
for name, d in RUNS.items():
    data = {}
    for f in sorted(d.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            ev = ea.Scalars(tag)
            data[tag] = np.array([[e.step, e.value] for e in ev], float)
    np.savez_compressed(out / f"{name}_tb.npz", **{k.replace("/", "|"): v for k, v in data.items()})
    print(name, len(data))
