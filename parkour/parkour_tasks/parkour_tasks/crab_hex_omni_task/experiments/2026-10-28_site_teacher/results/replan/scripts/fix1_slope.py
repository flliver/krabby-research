"""Plan-fixer pass 1, finding B2: share of 1000-it sliding OLS windows of site_level/<kind> with slope >= 5e-4 on
pilot-1 (results/stop1/diag/curriculum_tb.json). CPU, read-only."""
import json
import numpy as np

D = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"
d = json.load(open(D + "/results/stop1/diag/curriculum_tb.json"))
keys = [k for k in d if "site_level/" in k]
for k in keys:
    v = d[k]
    if isinstance(v, dict):
        s = np.array(v.get("steps") or v.get("step")); y = np.array(v.get("values") or v.get("value"))
    else:
        a = np.array(v); s, y = a[:, 0], a[:, -1]
    o = np.argsort(s); s, y = s[o].astype(float), y[o].astype(float)
    sl = []
    for i in range(0, len(s) - 999):
        sl.append(np.polyfit(s[i:i + 1000], y[i:i + 1000], 1)[0])
    sl = np.array(sl)
    if len(sl) == 0:
        print(k, "n", len(s)); continue
    print(f"{k.split('/')[-1]:14s} n_win {len(sl):5d} frac>=5e-4 {np.mean(sl >= 5e-4):.3f} max {sl.max():.2e} "
          f"frac>=1.5e-3 {np.mean(sl >= 1.5e-3):.3f} last100 {y[-100:].mean():.2f} first500 {y[:500].mean():.2f} max_roll100 {np.convolve(y, np.ones(100)/100, 'valid').max():.2f}")
