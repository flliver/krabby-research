"""Phase C amendment 2 (LOG.md): per metric, pick the ZERO / SHUF training procedure (beta 10 cm vs 2 cm) with the
lower pooled row-balanced VALIDATION MAE, then assemble one read dir per metric (symlinks: the rigs from the main
training dir, ZERO and SHUF from the chosen dir) for s81_recon_read.py. Uses val.npz only; never opens test.npz.

    python -B select_comparator.py --main train/phaseC --alt train/phaseC_b02 --out train
-> train/read_ring_mae/, train/read_hazard_mae/ and train/comparator_choice.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import recon_lib as RL

METRICS = ("ring_mae", "hazard_mae")


def pooled_val(net_dir: Path, metric: str):
    z = np.load(net_dir / "val.npz", allow_pickle=True)
    t = RL.per_episode(z[metric], z["row"].astype(str), z["episode"])
    keys = sorted(k for k, v in t.items() if np.isfinite(v))
    return RL.balanced_mean({k: t[k] for k in keys}, keys) if keys else float("nan")


def arm_pooled(train: Path, arm: str, metric: str):
    dirs = sorted((train / "nets").glob(f"{arm}__100__s*"))
    vals = [pooled_val(d, metric) for d in dirs if (d / "val.npz").exists()]
    return float(np.mean(vals)) if vals else float("nan"), [d.name for d in dirs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--alt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main_d, alt_d, out = Path(a.main).resolve(), Path(a.alt).resolve(), Path(a.out).resolve()
    choice = {}
    for m in METRICS:
        choice[m] = {}
        for arm in ("ZERO", "SHUF"):
            vm, _ = arm_pooled(main_d, arm, m)
            va, _ = arm_pooled(alt_d, arm, m)
            src = main_d if not (np.isfinite(va) and va < vm) else alt_d
            choice[m][arm] = {"val_pooled_main_cm": vm * 100, "val_pooled_alt_cm": va * 100, "chosen": str(src)}
        rd = out / f"read_{m}"
        (rd / "nets").mkdir(parents=True, exist_ok=True)
        for d in sorted((main_d / "nets").iterdir()):
            arm = d.name.split("__")[0]
            if arm in ("ZERO", "SHUF"):
                continue
            link = rd / "nets" / d.name
            if not link.exists():
                os.symlink(d, link)
        for arm in ("ZERO", "SHUF"):
            src = Path(choice[m][arm]["chosen"])
            for d in sorted((src / "nets").glob(f"{arm}__100__s*")):
                link = rd / "nets" / d.name
                if link.is_symlink() or link.exists():
                    link.unlink()
                os.symlink(d, link)
        meta = main_d / "train_meta.json"
        if meta.exists() and not (rd / "train_meta.json").exists():
            os.symlink(meta, rd / "train_meta.json")
    (out / "comparator_choice.json").write_text(json.dumps(choice, indent=1))
    print(json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
