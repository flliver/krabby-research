"""Verifier: independent simulation of the level chain (start U{0,1,2}; +1 / -1 per decision; clip at 0; a level
>= 10 loops back to U{0..9}) for constant per-decision (p_up, p_down), plus the exact stationary distribution of the
birth-death chain with loop-back, and the F* algebra re-derived numerically. Writes diag/verify_chain.json."""
import json

import numpy as np

OUT = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/stop1/diag/verify_chain.json"
rng = np.random.default_rng(0)
N_LEVELS = 10


def simulate(p_up, p_down, n_dec, n_env=200000):
    lv = rng.integers(0, 3, n_env)
    trace = []
    for _ in range(n_dec):
        u = rng.random(n_env)
        up = u < p_up
        down = (u >= p_up) & (u < p_up + p_down)
        lv = lv + up.astype(int) - down.astype(int)
        lb = lv >= N_LEVELS
        lv[lb] = rng.integers(0, N_LEVELS, lb.sum())
        lv = np.clip(lv, 0, None)
        trace.append(lv.mean())
    return float(lv.mean()), float((lv >= 6).mean()), trace


def stationary(p_up, p_down):
    """Exact stationary distribution via the transition matrix with loop-back."""
    P = np.zeros((N_LEVELS, N_LEVELS))
    for L in range(N_LEVELS):
        hold = 1 - p_up - p_down
        if L == 0:
            P[L, 0] += p_down + hold
        else:
            P[L, L - 1] += p_down
            P[L, L] += hold
        if L + 1 < N_LEVELS:
            P[L, L + 1] += p_up
        else:
            P[L, :] += p_up / N_LEVELS
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    pi = pi / pi.sum()
    return pi


cases = {"legacy 0.65/0.25": (0.65, 0.25), "zero drift 0.30/0.30": (0.30, 0.30), "trench-like 0.20/0.42": (0.20, 0.42),
         "pits-like 0.07/0.56": (0.07, 0.56), "straddle-like 0.005/0.66": (0.005, 0.66),
         "ledge_down obs-share 0.33/0.44": (0.33, 0.44), "ramps obs 0.30/0.28": (0.30, 0.28)}
out = {}
for name, (pu, pd) in cases.items():
    m34, s34, tr = simulate(pu, pd, 34)
    m190, s190, tr2 = simulate(pu, pd, 190)
    pi = stationary(pu, pd)
    out[name] = {"p_up": pu, "p_down": pd, "mean_34": m34, "mean_190": m190, "ge6_190": s190,
                 "stationary_mean": float((pi * np.arange(N_LEVELS)).sum()), "stationary_ge6": float(pi[6:].sum()),
                 "trace_first_10": [round(x, 3) for x in tr[:10]]}
    print("%-32s mean@34 %.2f mean@190 %.2f P(>=6)@190 %.3f | stationary mean %.2f P(>=6) %.3f | first decisions %s"
          % (name, m34, m190, s190, out[name]["stationary_mean"], out[name]["stationary_ge6"], out[name]["trace_first_10"][:6]))

# F* algebra: CROSS p_up = C q (1-F), p_down = F  ->  F* = Cq / (1 + Cq); VOID p_down = F (1-C) -> F* = Cq/(Cq + 1 - C)
print("\nF* check (C, q) -> F*_CROSS, F*_VOID:")
fs = {}
for C in (0.39, 0.41, 0.54, 0.61, 0.65):
    for q in (0.7, 0.85, 1.0):
        Fc = C * q / (1 + C * q)
        Fv = C * q / (C * q + 1 - C)
        # numeric: find F where p_up == p_down
        F = np.linspace(0, 1, 100001)
        fc_num = F[np.argmin(np.abs(C * q * (1 - F) - F))]
        fv_num = F[np.argmin(np.abs(C * q * (1 - F) - F * (1 - C)))]
        fs["C%.2f_q%.2f" % (C, q)] = {"F_cross": Fc, "F_void": Fv, "F_cross_num": float(fc_num), "F_void_num": float(fv_num)}
        print("  C %.2f q %.2f  F*_CROSS %.3f (num %.3f)  F*_VOID %.3f (num %.3f)" % (C, q, Fc, fc_num, Fv, fv_num))
out["fstar"] = fs
json.dump(out, open(OUT, "w"), indent=1)
