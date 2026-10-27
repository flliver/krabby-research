"""Secondary analysis (LOG.md amendment 1): paired per-episode comparisons of the geometric baseline between rigs and
resolutions on the TEST split (hazard and ring MAE), with recon_lib.compare (one deterministic "seed": no seed
spread). Read at the final read-out, after every learned net was final.

    python -B geom_pairwise.py > results/geom_pairwise.md
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

import recon_lib as RL

RIGS = ("R_S2_E1", "R_S3_E1", "R_S4_E1", "C0")


def tab(path: Path, metric: str):
    z = np.load(path, allow_pickle=True)
    m = z["split"] == "test"
    return RL.per_episode(z[metric][m], z["row"][m].astype(str), z["episode"][m])


def line(name, a, b):
    keys = sorted(k for k in set(a) & set(b) if np.isfinite(a[k]) and np.isfinite(b[k]))
    r = RL.compare({0: {k: a[k] for k in keys}}, {0: {k: b[k] for k in keys}}, n_boot=10000)
    d, lo, hi = 100 * r["D"], 100 * r["ci95"][0], 100 * r["ci95"][1]
    return f"| {name} | {len(keys)} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"


def main():
    base = Path("results")
    print("# Geometric baseline: paired test-split comparisons (secondary)\n")
    print("D = MAE(Y) - MAE(X) in cm (> 0: X better), row-balanced, 95 % bootstrap over episodes within rows; one "
          "deterministic predictor per arm, so no seed spread. Hazard = cells with |gt| > 5 cm (field_hard and holes "
          "rows only).\n")
    for metric in ("hazard_mae", "ring_mae"):
        print(f"## {metric}\n\n| X vs Y | episodes | D | CI95 |\n|---|---|---|---|")
        t100 = {r: tab(base / "geom_phaseC" / "pred" / f"{r}@100.npz", metric) for r in RIGS}
        t50 = {r: tab(base / "geom_phaseC_50" / "pred" / f"{r}@50.npz", metric) for r in RIGS}
        for x, y in itertools.combinations(RIGS, 2):
            print(line(f"{x} vs {y} (100 px)", t100[x], t100[y]))
        for r in RIGS:
            print(line(f"{r}: 100 vs 50 px", t100[r], t50[r]))
        print()


if __name__ == "__main__":
    main()
