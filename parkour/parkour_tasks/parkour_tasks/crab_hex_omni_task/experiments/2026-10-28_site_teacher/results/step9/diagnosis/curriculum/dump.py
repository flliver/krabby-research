import sys, os, pickle
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
out = {}
OUT = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/curriculum")
for name, d in [("site", sys.argv[1]), ("p3a", sys.argv[2]), ("p3b", sys.argv[3])]:
    sc = {}
    for f in sorted(Path(d).glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0}); ea.Reload()
        for t in ea.Tags()["scalars"]:
            ev = ea.Scalars(t)
            sc[t] = (np.array([e.step for e in ev]), np.array([e.value for e in ev], float))
    out[name] = sc
    print(name, len(sc))
pickle.dump(out, open(OUT / "scalars.pkl", "wb"))
with open(OUT / "tags.txt", "w") as fh:
    for n, sc in out.items():
        for t, (s, v) in sorted(sc.items()):
            fh.write(f"{n}\t{t}\t{len(s)}\t{s.min() if len(s) else ''}\t{s.max() if len(s) else ''}\n")
