"""Verifier tables from diag/verify_tb.json (independent of the reporter's curriculum_tb_table.py).

Windows are iterations since pilot start (step - 25992). Prints:
  * site_level/<kind> windowed means (incl. 0-1, 1-5, 5-20, 20-100)
  * site_crossed_frac / site_fail_frac / site_track_p50 at the last 100 its, plus their value at it 1000
  * up / (up + down) shares from site_promote / site_demote (sum over all its, and over the last 500)
  * Train/mean_episode_length, Episode_Termination/* windows
  * iteration at which each column first reached its max/min; the earliest non-zero promote/demote per kind
"""
import json
import numpy as np

D = json.load(open("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/stop1/diag/verify_tb.json"))
BASE = 25992
P = "Metrics/base_parkour/"
KINDS = ["pits", "trench", "straddle", "terraces", "ledge_up", "snags", "rubble", "ledge_down", "ramps",
         "walls", "chests", "flat", "field_sparse", "field_dense"]
WINDOWS = [(0, 1), (1, 5), (5, 20), (20, 100), (100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 1900), (1900, 2000)]


def series(tag):
    v = D.get(tag)
    if v is None:
        return None, None
    a = np.array(v, dtype=float)
    return a[:, 0] - BASE, a[:, 1]


def wmean(tag, lo, hi):
    it, val = series(tag)
    if it is None:
        return float("nan")
    m = (it >= lo) & (it < hi)
    return float(val[m].mean()) if m.any() else float("nan")


print("== site_level/<kind> windowed means (iterations since pilot start) ==")
print("%-13s" % "kind" + "".join("%11s" % ("%d-%d" % w) for w in WINDOWS))
for k in KINDS:
    print("%-13s" % k + "".join("%11.3f" % wmean(P + "site_level/" + k, *w) for w in WINDOWS))

print("\n== per-kind ledger values: last-100 mean | value at it 500 | at it 1000 | at it 1500 ==")
print("%-13s %8s %8s %8s %8s | %8s %8s %8s %8s | %8s %8s" % ("kind", "cross", "c@500", "c@1000", "c@1500", "fail", "f@500", "f@1000", "f@1500", "trk", "t@1000"))
for k in KINDS:
    row = [k]
    for stem in ("site_crossed_frac", "site_fail_frac"):
        it, val = series(P + stem + "/" + k)
        if it is None:
            row += [float("nan")] * 4
            continue
        row.append(float(val[it >= 1900].mean()))
        for at in (500, 1000, 1500):
            j = np.searchsorted(it, at)
            row.append(float(val[min(j, len(val) - 1)]))
    it, val = series(P + "site_track_p50/" + k)
    row.append(float(val[it >= 1900].mean()))
    j = np.searchsorted(it, 1000)
    row.append(float(val[min(j, len(val) - 1)]))
    print("%-13s %8.3f %8.3f %8.3f %8.3f | %8.3f %8.3f %8.3f %8.3f | %8.3f %8.3f" % tuple(row))

print("\n== promote / demote share up/(up+down): sum over all its | last 500 | first 100 | first nonzero it ==")
for k in KINDS:
    iu, u = series(P + "site_promote/" + k)
    idn, d = series(P + "site_demote/" + k)
    su, sd = u.sum(), d.sum()
    m5 = iu >= 1500
    su5, sd5 = u[m5].sum(), d[m5].sum()
    m1 = iu < 100
    su1, sd1 = u[m1].sum(), d[m1].sum()
    nz_u = iu[u > 0][0] if (u > 0).any() else -1
    nz_d = idn[d > 0][0] if (d > 0).any() else -1
    print("%-13s all %.3f (u %.1f d %.1f) | last500 %.3f (u %.1f d %.1f) | first100 u %.2f d %.2f | first nonzero up it %d down it %d"
          % (k, su / max(su + sd, 1e-9), su, sd, su5 / max(su5 + sd5, 1e-9), su5, sd5, su1, sd1, nz_u, nz_d))

print("\n== global tags ==")
for tag in ("Train/mean_episode_length", "Episode_Termination/crab_failure", "Episode_Termination/total_terminates",
            P + "terrain_levels", P + "terrain_levels_obst", P + "r_max_mean", P + "track_ratio_mean",
            P + "crab_failure_obst", P + "crab_failure_flat", P + "promote_count", P + "demote_count",
            "Metrics/base_velocity/pool_stand_frac", "Metrics/base_velocity/pool_turn_frac", "Metrics/base_velocity/pool_fwd_frac",
            "Metrics/base_velocity/pool_omni_frac", "Metrics/base_velocity/pool_side_l_frac", "Metrics/base_velocity/pool_side_r_frac",
            "Metrics/base_velocity/pool_back_frac", "Metrics/base_velocity/pool_fwd_turn_frac", "Metrics/base_velocity/pool_omni_turn_frac",
            "Metrics/base_velocity/pool_side_l_turn_frac", "Metrics/base_velocity/pool_side_r_turn_frac",
            "Metrics/base_velocity/stand_frac_actual", "Metrics/base_velocity/move_frac_actual", "Metrics/base_velocity/turn_frac_actual",
            "Metrics/base_velocity/error_vel_xy"):
    it, val = series(tag)
    if it is None:
        print(tag, "MISSING")
        continue
    print("%-50s it0 %.4g | 0-100 %.4g | 100-500 %.4g | 500-1000 %.4g | 1000-1500 %.4g | 1500-2000 %.4g | last100 %.4g"
          % (tag, val[0], wmean(tag, 0, 100), wmean(tag, 100, 500), wmean(tag, 500, 1000), wmean(tag, 1000, 1500), wmean(tag, 1500, 2000), wmean(tag, 1900, 2000)))

# episode-count estimate: steps per env per it = 24; total = 48000 steps/env
it, L = series("Train/mean_episode_length")
print("\nmean episode length over run (mean of per-it values) %.1f steps; 48000/that = %.1f episodes per env" % (L.mean(), 48000 / L.mean()))
# crab_failure termination tag: per-reset mean of the term flag over resetting envs?
