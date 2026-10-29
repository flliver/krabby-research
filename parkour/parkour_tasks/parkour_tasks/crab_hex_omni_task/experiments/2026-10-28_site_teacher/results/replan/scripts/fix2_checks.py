"""Plan fixer pass 2: CPU checks for the A2-1/P2-2 (T3 level bands) and A2-3 (R4 refusal statistic) fixes.

(1) T3 under B2: the audit2_t3_bins.py column model (B2: up = not failed, down = failed, loop-back >= 10 -> U{0..9},
    start U{0,1,2}, 12-13 envs, ~60 its per episode, falls half as long), windows [500, 1250) vs [1250, 2000),
    level bands 0-2 / 3-5 / 6-9. Reports per-band counts (mean, p10) and P(>= 1 band has >= N ends in both windows).
(2) R4: share of moving holds whose vx tracking ratio < 0.10 (a stop) on T*'s SITE6_tstar straddle / ledge_up rows,
    all episodes with a hold ratio and completed only, and the counterfactual where every hold < 0.5 reads 0
    (a full refusal of every hold that meets the hazard). CPU only, numpy only.
"""
import json
import sys
from pathlib import Path

import numpy as np

BANDS = ((0, 3), (3, 6), (6, 10))


def sim(F, n_env, seed, its=2000, ep=60.0, w1=(500, 1250), w2=(1250, 2000), p_up=None, p_down=None):
    rng = np.random.default_rng(seed)
    c1 = np.zeros(10, int)
    c2 = np.zeros(10, int)
    for _ in range(n_env):
        lvl = int(rng.integers(0, 3))
        t = float(rng.uniform(0, ep))
        while t < its:
            if p_up is None:
                failed = rng.random() < F
                up, down = (not failed), failed
            else:
                u = rng.random()
                up, down = u < p_up, p_up <= u < p_up + p_down
                failed = down
            if w1[0] <= t < w1[1]:
                c1[lvl] += 1
            if w2[0] <= t < w2[1]:
                c2[lvl] += 1
            lvl = lvl + 1 if up else (max(lvl - 1, 0) if down else lvl)
            if lvl >= 10:
                lvl = int(rng.integers(0, 10))
            t += ep * (0.5 if failed else 1.0) * rng.uniform(0.8, 1.2)
    b1 = np.array([c1[a:b].sum() for a, b in BANDS])
    b2 = np.array([c2[a:b].sum() for a, b in BANDS])
    return b1, b2


def t3():
    out = {}
    cases = [(F, None, None) for F in (0.09, 0.15, 0.24, 0.35, 0.45)] + [(None, 0.05, 0.55)]
    for F, pu, pd in cases:
        for n_env in (12, 13):
            B1, B2 = [], []
            for s in range(400):
                b1, b2 = sim(F, n_env, s, p_up=pu, p_down=pd)
                B1.append(b1)
                B2.append(b2)
            B1, B2 = np.array(B1), np.array(B2)
            key = f"F{F}_env{n_env}" if F is not None else f"stuck_pup{pu}_pdown{pd}_env{n_env}"
            out[key] = {"band_mean_w1": B1.mean(0).round(1).tolist(), "band_mean_w2": B2.mean(0).round(1).tolist(),
                        "band_p10_w1": np.quantile(B1, 0.1, axis=0).tolist(),
                        "band_p10_w2": np.quantile(B2, 0.1, axis=0).tolist(),
                        "p_any_band_ge20_both": float(np.mean(((B1 >= 20) & (B2 >= 20)).any(1))),
                        "p_any_band_ge10_both": float(np.mean(((B1 >= 10) & (B2 >= 10)).any(1))),
                        "p_all_bands_ge20_both": float(np.mean(((B1 >= 20) & (B2 >= 20)).all(1)))}
    return out


ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/SITE6_tstar")


def r4_one(stamp):
    rm = json.loads((stamp / "run_meta.json").read_text())
    labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
    eps = json.loads((stamp / "scenario_metrics.json").read_text())["episodes"]
    allr, done_r = [], []
    for e in eps:
        p = stamp / "metrics" / f"episode_{int(e['env_index']):02d}.json"
        if not p.is_file():
            continue
        ep = json.loads(p.read_text())
        rs = [((ep["holds"].get(lab) or {}).get("tracking") or {}).get("vx", {}).get("ratio") for lab in labels]
        rs = [float(r) for r in rs if r is not None]
        allr += rs
        if e["termination_reason"] == "schedule_complete":
            done_r += rs
    res = {}
    for name, r in (("all", np.array(allr)), ("completed", np.array(done_r))):
        cf = np.where(r < 0.5, 0.0, r)
        n = len(r)
        s = float(np.mean(r < 0.10))
        res[name] = {"n_holds": n, "share_lt_0.10": round(s, 3),
                     "se": round(float(np.sqrt(s * (1 - s) / max(n, 1))), 3),
                     "cf_full_refusal_share_lt_0.10": round(float(np.mean(cf < 0.10)), 3),
                     "mean_ratio": round(float(r.mean()), 3), "cf_mean_ratio": round(float(cf.mean()), 3)}
    return res


def r4():
    out = {}
    for row in ("site_straddle__omni", "site_ledge_up__omni"):
        for es in ("seed001", "seed002"):
            d = ROOT / row / es
            for stamp in sorted(p for p in d.iterdir() if p.is_dir()):
                out[f"{row}/{es}/{stamp.name}"] = r4_one(stamp)
    return out


if __name__ == "__main__":
    json.dump({"t3_bands": t3(), "r4_refusal": r4()}, sys.stdout, indent=1)
