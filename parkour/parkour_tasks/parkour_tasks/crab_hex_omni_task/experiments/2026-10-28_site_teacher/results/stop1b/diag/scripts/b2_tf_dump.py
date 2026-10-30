"""Dump every scalar tag of a run's tfevents to an npz (CPU only). argv: run_dir out.npz"""
import glob
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run, out = sys.argv[1], sys.argv[2]
d = {}
for f in sorted(glob.glob(run + "/events.out.tfevents.*")):
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    for t in ea.Tags()["scalars"]:
        ev = ea.Scalars(t)
        d[t] = np.array([[e.step, e.value] for e in ev], dtype=np.float64)
np.savez_compressed(out, **{k.replace("/", "|"): v for k, v in d.items()})
print(len(d), "tags")
