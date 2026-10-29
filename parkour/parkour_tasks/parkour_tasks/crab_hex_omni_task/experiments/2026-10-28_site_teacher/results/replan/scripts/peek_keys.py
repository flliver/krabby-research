import json, sys
import numpy as np
from pathlib import Path
for p in sys.argv[1:]:
    p = Path(p)
    print("==", p)
    with np.load(p / "raw" / "episode_00.npz") as z:
        for k in z.files:
            print("  raw", k, z[k].shape, z[k].dtype)
    rm = json.loads((p / "run_meta.json").read_text())
    print("  run_meta keys", list(rm.keys()))
    print("  holds", rm.get("hold_labels"))
    sr = p / "site_rec"
    if sr.exists():
        with np.load(sr / "layers.npz", allow_pickle=False) as z:
            for k in z.files:
                print("  layers", k, z[k].shape, z[k].dtype)
        with np.load(sr / "crash_w00.npz", allow_pickle=False) as z:
            for k in z.files:
                print("  crash", k, z[k].shape, z[k].dtype)
        print("  meta", (sr / "meta.json").read_text()[:600])
