"""PROBE K helper: run_meta fields needed by probe_stand.py (joint / link names, holds, dt)."""
import json
import sys
from pathlib import Path

import numpy as np

for p in sys.argv[1:]:
    p = Path(p)
    rm = json.loads((p / "run_meta.json").read_text())
    print("==", p)
    for k in ("joint_names", "action_joint_names", "leg_link_names", "foot_body_names", "hold_labels", "hold_speeds",
              "hold_dirs", "hold_faces", "dt", "ang_vel_max", "command_frame", "payload", "n_steps_per_env"):
        print(" ", k, rm.get(k))
    with np.load(p / "raw" / "episode_00.npz") as z:
        seg = z["segment_id"]
        print("  seg values", np.unique(seg), "first steps per seg",
              [int(np.argmax(seg == s)) for s in np.unique(seg)])
        st = z["steady_mask"]
        print("  steady share", float(st.mean()))
        print("  cmd per seg", {int(s): np.round(z["cmd_applied"][seg == s].mean(0), 3).tolist() for s in np.unique(seg)})
