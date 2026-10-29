"""The per-env level chain of the site promotion rule, with constant per-episode (p_up, p_down) (CPU).

Mechanics copied from OmniParkourEvent._resample_command: level += up - down; level >= 10 -> U{0..9}; clip >= 0;
initial level U{0,1,2} (TerrainImporter: randint(0, max_init_terrain_level + 1), max_init 2). Decisions per env:
pilot 2000 its x 24 steps / ~1400 steps per hazard-column episode ~= 34; step 8's 11000 site its ~= 190.
(The ~1400-step mean hazard episode is inferred from the last-100-it Train/mean_episode_length 1514 with the
non-hazard columns at ~1700: see curriculum.md.) Also: the critical failure rate F* at which p_up = p_down for
the CROSS and VOID rows, given the command-protocol crossing ceiling C (curriculum_reach_mc.py) and q =
P(ratio > 0.7 | crossed, not failed), under the simplifying assumption that falls are independent of crossing.
"""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(1)


def chain(p_up, p_down, k, n=20000, levels=10):
    lv = rng.integers(0, 3, n)
    hi = np.zeros(n)
    for _ in range(k):
        u = rng.uniform(size=n)
        up, dn = u < p_up, (u >= p_up) & (u < p_up + p_down)
        lv = lv + up.astype(int) - dn.astype(int)
        top = lv >= levels
        lv = np.where(top, rng.integers(0, levels, n), np.clip(lv, 0, None))
        hi += lv >= 6
    return float(lv.mean()), float((hi / k).mean())


cases = {
    "legacy-like (up .65 down .25)": (0.65, 0.25),
    "zero drift (up .30 down .30)": (0.30, 0.30),
    "trench-like (up .20 down .42)": (0.20, 0.42),
    "pits-like (up .07 down .56)": (0.07, 0.56),
    "straddle-like (up .005 down .66)": (0.005, 0.66),
}
out = {"chain": {}, "critical": {}}
print("| case | mean level after 34 decisions | after 190 | share of decisions at level >= 6 (190) |")
print("|---|---|---|---|")
for name, (pu, pd) in cases.items():
    m34, _ = chain(pu, pd, 34)
    m190, h190 = chain(pu, pd, 190)
    out["chain"][name] = {"p_up": pu, "p_down": pd, "mean_34": m34, "mean_190": m190, "hi_share_190": h190}
    print(f"| {name} | {m34:.2f} | {m190:.2f} | {h190:.3f} |")

mc = json.loads((Path(__file__).resolve().parents[1] / "curriculum_reach_mc.json").read_text())["rho0.8_40s"]
print("\n| cross_r | C = P(r_max >= R), rho 0.8 | q | F* CROSS (C q / (1 + C q)) | F* VOID (C q / (C q + 1 - C)) |")
print("|---|---|---|---|---|")
for R in ("3.0", "3.2", "3.5", "4.0", "4.1"):
    C = mc["P(r_max>=R)"][R]
    for q in (0.7, 0.85, 1.0):
        fc, fv = C * q / (1 + C * q), C * q / (C * q + 1 - C)
        out["critical"][f"{R}_{q}"] = {"C": C, "q": q, "F_cross": fc, "F_void": fv}
        print(f"| {R} | {C:.3f} | {q} | {fc:.3f} | {fv:.3f} |")
(Path(__file__).resolve().parents[1] / "curriculum_chain.json").write_text(json.dumps(out, indent=1))
