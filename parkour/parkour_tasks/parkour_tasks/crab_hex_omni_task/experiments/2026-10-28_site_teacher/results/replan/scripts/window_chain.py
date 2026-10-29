"""Probe C (1b, B3'): what a k-of-n vote window does to the break-even flat fall rate and to decision speed.

Window (per env, reset on every level change; HOLD episodes are not entered): after each vote, look at the last n
votes; promote if #up >= k_up, else demote if #down >= k_dn. P(promote first) is simulated as a function of the
per-vote odds p = p_up / (p_up + p_down). With the MC vote rates of fstar_rules.py (facing model, q 0.85) this gives
F*(window) = the flat fall rate at which P(promote first) = 0.5, and the mean number of EPISODES per level change.
Writes ../window_chain.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fstar_rules as FR  # noqa: E402

WINDOWS = {"single (current)": (1, 1, 1), "B3' sym 3-of-4": (4, 3, 3), "B3' sym 2-of-3": (3, 2, 2),
           "B3' asym up 2-of-4 / down 3-of-4": (4, 2, 3)}


def p_promote(p, n, ku, kd, trials=40000, rng=None):
    rng = rng or np.random.default_rng(3)
    v = rng.uniform(0, 1, (trials, 64)) < p            # True = up vote
    res = np.full(trials, -1)
    steps = np.full(trials, 64)
    for t in range(64):
        lo = max(0, t - n + 1)
        w = v[:, lo:t + 1]
        nu, nd = w.sum(1), (~w).sum(1)
        und = res < 0
        pro = und & (nu >= ku)
        dem = und & ~pro & (nd >= kd)
        res[pro], res[dem] = 1, 0
        steps[pro | dem] = t + 1
    res[res < 0] = (v.mean(1) > 0.5)[res < 0]
    return float(res.mean()), float(steps.mean())


def main():
    pts, sp = FR.ghost_paths(np.random.default_rng(0), "facing")
    P = FR.precompute(pts, sp, np.random.default_rng(1))
    out = {"p_curve": {}, "kinds": {}}
    for name, (n, ku, kd) in WINDOWS.items():
        out["p_curve"][name] = {f"{p:.2f}": p_promote(p, n, ku, kd)[0] for p in np.arange(0.3, 0.71, 0.05)}
    for kind in ("trench", "ledge_down", "terraces", "pits"):
        R, rh = FR.KINDS[kind]
        cur = "CUR_VOID" if kind in FR.VOID else "CUR_CROSS"
        rec = {}
        for rule in (cur, "B3loc"):
            for name, (n, ku, kd) in WINDOWS.items():
                def g(F):
                    u, d = FR.votes(P, F, 0.85, R, rh)[rule]
                    pu, pd = u.mean(), d.mean()
                    pp, nv = p_promote(pu / (pu + pd), n, ku, kd)
                    return pp, nv / (pu + pd)          # votes per change / vote rate = episodes per change
                lo, hi = 0.0, 1.0
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if g(mid)[0] > 0.5 else (lo, mid)
                fs = 0.5 * (lo + hi)
                pp, epc = g(0.227)
                rec[f"{rule} | {name}"] = {"F_star": round(fs, 3), "P_promote_at_F0.227": round(pp, 3),
                                          "episodes_per_level_change_at_F0.227": round(epc, 2)}
                print(kind, rule, name, rec[f"{rule} | {name}"], flush=True)
        out["kinds"][kind] = rec
    (HERE.parent / "window_chain.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
