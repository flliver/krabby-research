"""Verifier: independent tfevents read of the pilot run (event_accumulator), blocker-related tags only.
Writes ../blk_verify_tf.json. CPU only."""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parent.parent / "blk_verify_tf.json"
KEYS = ("blocker", "crash", "slack", "chests", "walls", "collision", "track_lin_vel_xy_exp", "tracking_error_l1",
        "learning_rate", "lr_applied", "episode_length", "track_ang", "tracking_yaw", "site_level", "site_promote",
        "site_demote", "forward_progress", "blocked", "mean_reward", "site_track", "site_fail")


def main():
    ea = EventAccumulator(str(RUN), size_guidance={"scalars": 0})
    ea.Reload()
    tags = sorted(ea.Tags()["scalars"])
    want = [t for t in tags if any(k in t.lower() for k in KEYS)]
    res = {"n_tags": len(tags), "all_tags": tags, "sel": {}}
    for t in want:
        ev = ea.Scalars(t)
        steps = np.array([e.step for e in ev])
        vals = np.array([e.value for e in ev], float)
        n = len(vals)

        def m(sl):
            v = vals[sl]
            return float(np.mean(v)) if len(v) else None

        r = {"n": n, "step_first": int(steps[0]), "step_last": int(steps[-1]), "first100": m(slice(0, 100)),
             "mid100": m(slice(n // 2 - 50, n // 2 + 50)), "last100": m(slice(n - 100, n)),
             "last500": m(slice(n - 500, n)), "min": float(vals.min()), "max": float(vals.max())}
        if n > 100:
            k = min(1000, n)
            r["slope_per_it_last1000"] = float(np.polyfit(steps[-k:], vals[-k:], 1)[0])
        res["sel"][t] = r
        print(f"{t}: n={n} first100={r['first100']} mid={r['mid100']} last100={r['last100']} "
              f"min={vals.min():.4g} max={vals.max():.4g}")
    OUT.write_text(json.dumps(res, indent=1))
    print(len(tags), "tags total")


if __name__ == "__main__":
    main()
