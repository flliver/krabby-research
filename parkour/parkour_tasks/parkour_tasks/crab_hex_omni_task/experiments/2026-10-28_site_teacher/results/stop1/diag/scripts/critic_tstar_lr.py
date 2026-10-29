"""CRITIC check: T*'s own p3b learning-rate / KL / failure tags over its last 200 iterations, to anchor the
pilot's 'LR is low' (Loss/learning_rate 1.24e-5, PPO/lr_applied 2.08e-5). Read-only on T*'s tfevents. Prints only
and writes critic_tstar_lr.json."""
import glob
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB"
files = sorted(glob.glob(RUN + "/events.out.tfevents.*"))
out = {"run": RUN, "files": files, "tags": {}}
want = ("Loss/learning_rate", "PPO/lr_applied", "Loss/kl", "Loss/mean_kl", "Train/mean_episode_length",
        "Metrics/base_parkour/crab_failure_flat", "Metrics/base_parkour/crab_failure_obst",
        "Metrics/base_parkour/r_max_mean", "Episode_Reward/reward_collision", "Episode_Reward/track_lin_vel_xy_exp")
for f in files:
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    for t in tags:
        if t in want or "learning_rate" in t or "lr_" in t or "kl" in t.lower():
            ev = ea.Scalars(t)
            st = np.array([e.step for e in ev]); v = np.array([e.value for e in ev])
            o = np.argsort(st); st, v = st[o], v[o]
            rec = out["tags"].setdefault(t, {})
            rec.update({"n": int(len(v)), "step_min": int(st.min()), "step_max": int(st.max()),
                        "first100_mean": float(v[:100].mean()), "last200_mean": float(v[-200:].mean()),
                        "last200_min": float(v[-200:].min()), "last200_max": float(v[-200:].max())})
for t, r in sorted(out["tags"].items()):
    print(t, json.dumps(r))
Path(__file__).resolve().parents[1].joinpath("critic_tstar_lr.json").write_text(json.dumps(out, indent=1))
