"""Q1: per-iteration trends of the blocker telemetry, blocker / slack-twin reward terms and PPO health, pilot-2 vs
pilot-1 (CPU only). Reads the npz dumps of b2_tf_dump.py. Count tags are logged per env step as count / 24
(readout: count = logged x 24); ratios are formed from window SUMS (never means of ratios).

argv: pilot2.npz pilot1.npz out.json
"""
import json
import sys

import numpy as np

P2, P1, OUT = sys.argv[1:4]
STEPS = 24.0


def load(p):
    z = np.load(p)
    return {k.replace("|", "/"): z[k] for k in z.files}


def series(d, tag):
    a = d.get(tag)
    if a is None:
        return None
    return a[:, 0].astype(int), a[:, 1]


def rel(it):
    return it - it.min()


def ols(x, y):
    """slope and its OLS SE on bin means (bins absorb within-bin autocorrelation)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return None
    X = np.vstack([np.ones_like(x), x]).T
    b, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = (r @ r) / (len(x) - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    return {"slope_per_1000it": float(b[1] * 1000), "se_per_1000it": float(np.sqrt(cov[1, 1]) * 1000),
            "t": float(b[1] / np.sqrt(cov[1, 1])) if cov[1, 1] > 0 else None}


WIN = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000)]
BIN = 100


def ratio_windows(d, num, den, kinds=("chests", "walls")):
    out = {}
    for k in kinds:
        sn = series(d, f"Metrics/base_parkour/{num}/{k}")
        sd = series(d, f"Metrics/base_parkour/{den}/{k}")
        if sn is None or sd is None:
            out[k] = None
            continue
        r = rel(sn[0])
        n, dd = sn[1] * STEPS, sd[1] * STEPS
        w = {f"{a}-{b}": float(n[(r >= a) & (r < b)].sum() / max(dd[(r >= a) & (r < b)].sum(), 1e-9)) for a, b in WIN}
        bins = np.arange(0, 2000, BIN)
        bm = [n[(r >= a) & (r < a + BIN)].sum() / max(dd[(r >= a) & (r < a + BIN)].sum(), 1e-9) for a in bins]
        out[k] = {"windows": w, "bins100": [float(x) for x in bm], "trend": ols(bins + BIN / 2, bm),
                  "num_total": float(n.sum()), "den_total": float(dd.sum())}
    return out


def mean_windows(d, tag):
    s = series(d, tag)
    if s is None:
        return None
    r = rel(s[0])
    v = s[1]
    w = {f"{a}-{b}": float(np.nanmean(v[(r >= a) & (r < b)])) for a, b in WIN}
    bins = np.arange(0, 2000, BIN)
    bm = [float(np.nanmean(v[(r >= a) & (r < a + BIN)])) for a in bins]
    return {"windows": w, "first50": float(np.nanmean(v[r < 50])), "last50": float(np.nanmean(v[r >= 1950])),
            "bins100": bm, "trend": ols(bins + BIN / 2, bm)}


res = {}
for name, path in (("pilot2", P2), ("pilot1", P1)):
    d = load(path)
    R = {}
    if name == "pilot2":
        R["blocked_share"] = ratio_windows(d, "site_blk_blocked", "site_blk_steps")
        R["latched_only_share"] = ratio_windows(d, "site_blk_latched_only", "site_blk_steps")
        R["yaw_share"] = ratio_windows(d, "site_blk_yaw", "site_blk_steps")
        R["crash_given_blocked"] = ratio_windows(d, "site_blk_blocked_crash", "site_blk_blocked")
        R["onsets_per_1000_steps"] = {k: (None if v is None else {
            "windows": {w: x * 1000 for w, x in v["windows"].items()}, "trend": v["trend"] and {
                kk: (vv * 1000 if (vv is not None and kk != "t") else vv) for kk, vv in v["trend"].items()}})
            for k, v in ratio_windows(d, "site_blk_onsets", "site_blk_steps").items()}
        R["t4"] = ratio_windows(d, "site_blk_t4_blocked", "site_blk_t4_steps")
        R["onset_xtrack_m"] = ratio_windows(d, "site_blk_onset_xtrack_m", "site_blk_onsets")
        # crash episodes / ends over all levels (count tags)
        ce = {}
        for k in ("chests", "walls"):
            num = sum(series(d, f"Metrics/base_parkour/site_cnt_crash_l{lv}/{k}")[1] for lv in range(10)) * STEPS
            den = sum(series(d, f"Metrics/base_parkour/site_cnt_end_l{lv}/{k}")[1] for lv in range(10)) * STEPS
            r = rel(series(d, f"Metrics/base_parkour/site_cnt_end/{k}")[0])
            ce[k] = {f"{a}-{b}": [float(num[(r >= a) & (r < b)].sum()), float(den[(r >= a) & (r < b)].sum()),
                                   float(num[(r >= a) & (r < b)].sum() / max(den[(r >= a) & (r < b)].sum(), 1e-9))]
                     for a, b in WIN}
        R["crash_episodes_over_ends_[crash,ends,frac]"] = ce
    for tag in ("Metrics/base_parkour/site_crash_frac/chests", "Metrics/base_parkour/site_crash_frac/walls",
                "Metrics/base_parkour/site_level/chests", "Metrics/base_parkour/site_level/walls",
                "Metrics/base_parkour/site_fail_frac/chests", "Metrics/base_parkour/site_fail_frac/walls",
                "Episode_Reward/penalty_site_blocker_contact", "Episode_Reward/track_lin_vel_xy_exp",
                "Episode_Reward/penalty_tracking_error_l1", "Episode_Reward/track_ang_vel_z_exp",
                "Episode_Reward/reward_forward_progress_along_command", "Episode_Reward/penalty_lin_vel_y",
                "Episode_Reward/reward_feet_air_time_positive", "Episode_Reward/reward_stride_length",
                "Episode_Reward/penalty_foot_idle_when_forward", "Episode_Reward/penalty_excess_feet_contact_forward",
                "Episode_Reward/reward_yaw_progress", "Episode_Reward/reward_tracking_yaw",
                "Episode_Reward/reward_collision", "Episode_Reward/penalty_site_void",
                "Loss/value_function", "Loss/entropy", "Loss/surrogate", "Loss/learning_rate", "PPO/lr_applied",
                "Policy/mean_noise_std", "PPO/effective_std", "PPO/kl_mean", "PPO/explained_var", "PPO/clip_frac",
                "PPO/grad_norm", "Train/mean_reward", "Train/mean_episode_length"):
        R[tag] = mean_windows(d, tag)
    res[name] = R

json.dump(res, open(OUT, "w"), indent=1)


def fmt(x):
    return "None" if x is None else f"{x:.4g}"


for name in res:
    print("=====", name)
    for k, v in res[name].items():
        if v is None:
            print(k, None)
            continue
        if k.startswith("crash_episodes"):
            print(k, v)
            continue
        if isinstance(v, dict) and "windows" in v:
            t = v["trend"]
            print(f"{k:60s}", " ".join(fmt(x) for x in v["windows"].values()),
                  "| slope/1k", fmt(t and t["slope_per_1000it"]), "se", fmt(t and t["se_per_1000it"]))
        else:
            for kk, vv in v.items():
                if vv is None:
                    continue
                t = vv["trend"]
                print(f"{k + '/' + kk:60s}", " ".join(fmt(x) for x in vv["windows"].values()),
                      "| slope/1k", fmt(t and t["slope_per_1000it"]), "se", fmt(t and t["se_per_1000it"]))
