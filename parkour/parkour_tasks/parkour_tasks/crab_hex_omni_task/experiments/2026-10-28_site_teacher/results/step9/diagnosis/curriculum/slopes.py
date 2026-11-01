import pickle, json
import numpy as np
D = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/curriculum/"
S = pickle.load(open(D + "scalars.pkl", "rb"))
P = "Metrics/base_parkour/"
KN = ("pits", "trench", "ledge_down", "ledge_up", "terraces", "snags", "straddle", "rubble", "ramps")
rng = np.random.default_rng(0)

def fit(s, v, lo, hi, first):
    r = s - first
    m = (r >= lo) & (r < hi)
    x, y = r[m].astype(float), v[m]
    b = np.polyfit(x, y, 1)[0] * 1000
    # moving-block bootstrap, block 250 its
    n = len(x); B = 250; nb = max(1, n // B); bs = []
    for _ in range(1000):
        idx = np.concatenate([np.arange(st, st + B) for st in rng.integers(0, n - B, nb)])
        bs.append(np.polyfit(x[idx], y[idx], 1)[0] * 1000)
    lo95, hi95 = np.percentile(bs, [2.5, 97.5])
    return b, lo95, hi95

res = {}
for stage, wins in (("site", [(0, 8000), (2000, 8000), (4000, 8000), (6000, 8000)]),
                    ("p3a", [(0, 3000), (500, 3000)]), ("p3b", [(0, 3000), (500, 3000), (1500, 3000)])):
    sc = S[stage]
    first = int(sc[P + "site_level/trench"][0].min())
    res[stage] = {}
    for k in KN:
        s, v = sc[P + f"site_level/{k}"]
        res[stage][k] = {}
        for a, b in wins:
            sl, l, h = fit(s, v, a, b, first)
            res[stage][k][f"{a}-{b}"] = [round(sl, 4), round(l, 4), round(h, 4)]
        print(stage, f"{k:11s}", " ".join(f"{w}: {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for w, x in res[stage][k].items()))
# reward terms magnitude per stage (mean over last 1000 its / 500)
for stage in ("site", "p3a", "p3b"):
    sc = S[stage]
    for t in ("Episode_Reward/penalty_site_void", "Episode_Reward/reward_feet_edge", "Episode_Reward/track_lin_vel_xy_exp",
              "Episode_Termination/crab_failure", "Episode_Termination/time_out", "Train/mean_episode_length"):
        if t in sc:
            s, v = sc[t]
            print(stage, t, f"first500 {v[:500].mean():.4f} last500 {v[-500:].mean():.4f}")
json.dump(res, open(D + "slopes.json", "w"), indent=1)
