"""STOP 1b diagnosis, angle "curriculum": per-kind level / metres trajectories and promotion counts from pilot-2's
tfevents (A2 zero-filled count tags, count = sum x 24), pilot-1's levels (old ladder), the T1 null replay and the
loc F* table. CPU only. Usage: cur2_telemetry.py TB_DIR OUT_JSON   (TB_DIR holds cur2_tb_dump.py's npz files)"""
import json
import sys
from pathlib import Path

import numpy as np

CAMP = Path(__file__).resolve().parents[4]                          # 2026-10-28_site_teacher
sys.path.insert(0, str(CAMP / "scripts"))
import readout as RO  # noqa: E402

TB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PRE = "Metrics|base_parkour|"
NS = 24
HAZ = ("pits", "trench", "ledge_down", "ledge_up", "terraces", "snags", "straddle", "rubble", "ramps")
BLK = ("chests", "walls")
LEG = ("flat", "field_sparse", "field_dense")
KINDS = HAZ + BLK + LEG
WIN = [(0, 20), (20, 100), (100, 300), (300, 500), (500, 750), (750, 1000), (1000, 1250), (1250, 1500),
       (1500, 1750), (1750, 1900), (1900, 2000)]
W500 = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000), (0, 2000)]


def load(name):
    z = np.load(TB / f"{name}_tb.npz")
    out = {}
    for k in z.files:
        a = z[k]
        o = np.argsort(a[:, 0], kind="stable")
        out[k] = (a[o, 0] - a[:, 0].min(), a[o, 1])
    return out


P2, P1 = load("pilot2"), load("pilot1")


def ser(d, stem, kind):
    return d.get(PRE + f"{stem}|{kind}")


def wmean(d, stem, kind, lo, hi):
    s = ser(d, stem, kind)
    if s is None:
        return None
    m = (s[0] >= lo) & (s[0] < hi)
    return float(s[1][m].mean()) if m.any() else None


def wcount(d, stem, kind, lo, hi):
    s = ser(d, stem, kind)
    if s is None:
        return None
    m = (s[0] >= lo) & (s[0] < hi)
    return float(np.round(s[1][m].sum() * NS, 3))


N_ENV_KNOWN = {"flat": 52, "field_sparse": 25, "field_dense": 26}   # STOP-1 diag curriculum.md §2 (column rule)


def n_env(kind):
    if kind in N_ENV_KNOWN:
        return N_ENV_KNOWN[kind]
    v = float(ser(P2, "site_level", kind)[1][0])
    for n in (12, 13, 25, 26, 52):
        if abs(v * n - round(v * n)) < 1e-4:
            return n
    return None


out = {"inputs": {"tb_dir": str(TB), "num_steps_per_env": NS,
                  "pilot2": "logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2",
                  "pilot1": "logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot"},
       "n_env_first_match": {k: n_env(k) for k in KINDS}}

# ---- 1. trajectories
traj = {}
for k in KINDS:
    row = {"windows": [f"{a}-{b}" for a, b in WIN],
           "p2_level": [wmean(P2, "site_level", k, a, b) for a, b in WIN],
           "p1_level": [wmean(P1, "site_level", k, a, b) for a, b in WIN]}
    if k in RO.metred_kinds():
        row["p2_metres"] = [wmean(P2, "site_metres", k, a, b) for a, b in WIN]
        f = RO.level_to_m(k)
        row["p1_metres_oldladder"] = [None if v is None else f(v) for v in row["p1_level"]]
        row["b4_metres_by_level"] = [RO.ladder_m(k, L / 9, "b4") for L in range(10)]
        row["old_metres_by_level"] = [RO.ladder_m(k, L / 9) for L in range(10)]
    s = ser(P2, "site_level", k)
    row["p2_level_max_iter"] = float(s[1].max())
    row["p2_level_first"] = float(s[1][0])
    s1 = ser(P1, "site_level", k)
    row["p1_level_max_iter"] = float(s1[1].max()) if s1 is not None else None
    traj[k] = row
out["trajectories"] = traj

# ---- 2. counts per kind per window (pilot-2)
cnt = {}
for k in KINDS:
    rows = {}
    for a, b in W500:
        c = {st: wcount(P2, f"site_cnt_{st}", k, a, b) for st in ("end", "crossed", "failed", "up", "down", "held")}
        e = c["end"] or float("nan")
        lv0, lv1 = wmean(P2, "site_level", k, a, min(a + 5, b)), wmean(P2, "site_level", k, max(b - 5, a), b)
        c.update({
            "fail_rate": c["failed"] / e, "cross_rate": c["crossed"] / e, "up_rate": c["up"] / e,
            "down_rate": c["down"] / e, "held_rate": c["held"] / e,
            "vote_rate": (c["up"] + c["down"]) / e,
            "up_share": c["up"] / (c["up"] + c["down"]) if c["up"] + c["down"] else None,
            "drift_per_episode": (c["up"] - c["down"]) / e,
            "down_per_fall": c["down"] / c["failed"] if c["failed"] else None,
            "mean_level": wmean(P2, "site_level", k, a, b),
            "level_start5": lv0, "level_end5": lv1,
        })
        n = out["n_env_first_match"][k]
        if n and lv0 is not None:
            # level-sum change vs net applied votes: the gap is down votes clipped at level 0 (and loop-backs at 9)
            c["net_votes"] = c["up"] - c["down"]
            c["level_sum_change"] = (lv1 - lv0) * n
            c["clipped_or_looped_net"] = c["level_sum_change"] - c["net_votes"]
        rows[f"{a}-{b}"] = c
    cnt[k] = rows
out["counts_pilot2"] = cnt

# ---- 3. pilot-1 shares (pre-clip, stale-averaged masks: shares only) and end-of-run rings
p1 = {}
for k in KINDS:
    r = {}
    for a, b in W500:
        up, dn = wmean(P1, "site_promote", k, a, b), wmean(P1, "site_demote", k, a, b)
        r[f"{a}-{b}"] = {"up_share": up / (up + dn) if up is not None and dn is not None and up + dn > 0 else None,
                         "fail_frac_ring_end": wmean(P1, "site_fail_frac", k, b - 100, b),
                         "crossed_frac_ring_end": wmean(P1, "site_crossed_frac", k, b - 100, b),
                         "mean_level": wmean(P1, "site_level", k, a, b)}
    p1[k] = r
out["pilot1_shares"] = p1

# ---- 4. ecological per-level-band reads (pilot-2): iterations binned by the column's mean level
BANDS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 10.0)]
eco = {}
for k in HAZ:
    s_l = ser(P2, "site_level", k)
    res = {}
    for half, (a, b) in (("its_0_1000", (0, 1000)), ("its_1000_2000", (1000, 2000)), ("all", (0, 2000))):
        rr = {}
        for lo, hi in BANDS:
            m_it = (s_l[0] >= a) & (s_l[0] < b) & (s_l[1] >= lo) & (s_l[1] < hi)
            its = set(s_l[0][m_it].tolist())
            c = {}
            for st in ("end", "crossed", "failed", "up", "down", "held"):
                s = ser(P2, f"site_cnt_{st}", k)
                c[st] = float(s[1][np.isin(s[0], list(its))].sum() * NS)
            if c["end"] >= 5:
                c.update({"fail_rate": c["failed"] / c["end"], "cross_rate": c["crossed"] / c["end"],
                          "up_rate": c["up"] / c["end"], "down_rate": c["down"] / c["end"],
                          "n_iters": len(its)})
            rr[f"{lo}-{hi}"] = c
        res[half] = rr
    eco[k] = res
out["ecological_level_bands_pilot2"] = eco

# ---- 5. blocker per-level (exact tags): ends, crash by level, whole run and halves
blk = {}
for k in BLK:
    r = {}
    for a, b in ((0, 1000), (1000, 2000), (0, 2000)):
        r[f"{a}-{b}"] = {f"L{L}": {"end": wcount(P2, f"site_cnt_end_l{L}", k, a, b),
                                   "crash": wcount(P2, f"site_cnt_crash_l{L}", k, a, b)} for L in range(10)}
    blk[k] = r
out["blocker_by_level_pilot2"] = blk

# ---- 6. null replay vs real (trench, ledge_down), F* (loc, q 0.85) vs flat fall rate
nr = json.loads((CAMP / "results/replan/t1_null_replay.json").read_text())
fs = json.loads((CAMP / "results/replan/fstar_rules_product.json").read_text())
cmp = {}
for k in ("trench", "ledge_down"):
    pin = nr["kinds"][k]["pinned"]
    cs = {n: {q: pin["column_sizes"][n][q] for q in ("t1_last100_mean_m", "last100_mean_level", "up_share_last300",
                                                     "votes_last300")}
          for n in pin["column_sizes"]}
    cmp[k] = {"null_levels": [{q: g[q] for q in ("level", "x_m", "F_total_realised", "p_up", "p_down", "vote_frac")}
                              for g in pin["levels"]],
              "null_column": cs,
              "null_share_meeting_M": {n: pin["column_sizes"][n]["share_meeting_M"] for n in pin["column_sizes"]},
              "null_share_meeting_T1_line": {n: pin["column_sizes"][n]["share_meeting_plan_line"]
                                             for n in pin["column_sizes"]},
              "real_last100_metres": wmean(P2, "site_metres", k, 1900, 2000),
              "real_last100_level": wmean(P2, "site_level", k, 1900, 2000),
              "real_votes_last300": (wcount(P2, "site_cnt_up", k, 1700, 2000) or 0)
              + (wcount(P2, "site_cnt_down", k, 1700, 2000) or 0),
              "real_up_share_last300": wcount(P2, "site_cnt_up", k, 1700, 2000)
              / ((wcount(P2, "site_cnt_up", k, 1700, 2000) or 0) + (wcount(P2, "site_cnt_down", k, 1700, 2000) or 0))}
    for n in cs:
        t = cs[n]["t1_last100_mean_m"]
        cmp[k][f"real_metres_z_vs_null_{n}"] = (cmp[k]["real_last100_metres"] - t["mean"]) / t["sd"]
        lvl = cs[n]["last100_mean_level"]
        cmp[k][f"real_level_z_vs_null_{n}"] = (cmp[k]["real_last100_level"] - lvl["mean"]) / lvl["sd"]
out["null_vs_real"] = cmp

fst = {}
flat_fail = cnt["flat"]["0-2000"]["fail_rate"]
for k, v in fs["kinds"].items():
    q = v.get("q0.85", {})
    if "LOC" in q:
        fst[k] = {"F_star_loc_q085": q["LOC"]["F_star"], "at_flat_0227": q["LOC"]["at_F0.227"],
                  "pilot2_flat_fail_rate_run": flat_fail,
                  "margin_vs_flat": q["LOC"]["F_star"] - flat_fail,
                  "pilot2_kind_fail_rate_run": cnt[k]["0-2000"]["fail_rate"] if k in cnt else None,
                  "pilot2_kind_up_rate_run": cnt[k]["0-2000"]["up_rate"] if k in cnt else None,
                  "pilot2_kind_down_rate_run": cnt[k]["0-2000"]["down_rate"] if k in cnt else None,
                  "pilot2_kind_vote_rate_run": cnt[k]["0-2000"]["vote_rate"] if k in cnt else None}
out["fstar_loc"] = fst

# ---- 7. training-dynamics context
ctx = {}
for tag in ("PPO|lr_applied", "Loss|learning_rate", "Policy|mean_noise_std", "Metrics|base_parkour|crab_failure_flat",
            "Train|mean_episode_length", "Episode_Reward|penalty_site_void"):
    for nm, d in (("pilot2", P2), ("pilot1", P1)):
        if tag in d:
            s = d[tag]
            ctx[f"{nm}:{tag}"] = {f"{a}-{b}": float(s[1][(s[0] >= a) & (s[0] < b)].mean()) for a, b in W500}
out["context"] = ctx

OUT.write_text(json.dumps(out, indent=1, default=float))
print("wrote", OUT)
