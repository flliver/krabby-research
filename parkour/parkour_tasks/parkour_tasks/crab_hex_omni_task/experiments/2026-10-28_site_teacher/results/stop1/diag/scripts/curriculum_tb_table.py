"""Windowed table of the pilot's per-kind site telemetry (reads curriculum_tb.json from curriculum_tb_dump.py)."""
import json
from pathlib import Path

import numpy as np

D = json.loads((Path(__file__).resolve().parents[1] / "curriculum_tb.json").read_text())
P = "Metrics/base_parkour/"
KINDS = ["pits", "trench", "straddle", "terraces", "ledge_up", "snags", "rubble", "ledge_down", "ramps",
         "walls", "chests", "flat", "field_sparse", "field_dense"]
WINS = [(0, 1), (1, 5), (5, 20), (20, 100), (100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 1900),
        (1900, 2000)]


def arr(tag):
    if P + tag not in D:
        return None
    a = np.array(D[P + tag])
    return a


def win_stat(tag, fn=np.mean):
    a = arr(tag)
    if a is None:
        return ["-"] * len(WINS)
    s0 = a[:, 0].min()
    out = []
    for lo, hi in WINS:
        m = (a[:, 0] - s0 >= lo) & (a[:, 0] - s0 < hi)
        out.append(f"{fn(a[m, 1]):.3g}" if m.any() else "-")
    return out


def table(stem, fn=np.mean, title=None):
    print(f"\n### {title or stem}  (windows = iterations since pilot start)")
    print("| kind | " + " | ".join(f"{lo}-{hi}" for lo, hi in WINS) + " |")
    print("|---|" + "---|" * len(WINS))
    for k in KINDS:
        print(f"| {k} | " + " | ".join(win_stat(f"{stem}/{k}", fn)) + " |")


table("site_level", title="site_level/<kind> mean")
table("site_promote", fn=np.sum, title="site_promote/<kind> SUM over window (applied promotions)")
table("site_demote", fn=np.sum, title="site_demote/<kind> SUM over window (applied demotions)")
table("site_crossed_frac", title="site_crossed_frac/<kind> mean (rolling 1024-ep window)")
table("site_fail_frac", title="site_fail_frac/<kind> mean")
table("site_track_p50", title="site_track_p50/<kind> mean")
table("site_crash_frac", title="site_crash_frac/<kind> mean")

# totals
print("\n### totals over all 2000 its")
print("| kind | promotions | demotions | up/(up+down) | first-it level | last-100 level |")
print("|---|---|---|---|---|---|")
for k in KINDS:
    up, dn, lv = arr(f"site_promote/{k}"), arr(f"site_demote/{k}"), arr(f"site_level/{k}")
    u, d = up[:, 1].sum(), dn[:, 1].sum()
    print(f"| {k} | {u:.0f} | {d:.0f} | {u / max(u + d, 1):.3f} | {lv[0, 1]:.3f} | {lv[-100:, 1].mean():.3f} |")
for t in ["Train/mean_episode_length", "Train/mean_episode_length/time", "Episode_Termination/crab_failure",
          "Episode_Termination/total_terminates"]:
    if t in D:
        a = np.array(D[t])
        print(t, "first", a[:5, 1], "last-100 mean", a[-100:, 1].mean())
for t in ["r_max_mean", "track_ratio_mean", "terrain_levels", "promote_count", "demote_count"]:
    a = arr(t)
    print(t, "first5", np.round(a[:5, 1], 3), "last-100 mean", round(float(a[-100:, 1].mean()), 4))
