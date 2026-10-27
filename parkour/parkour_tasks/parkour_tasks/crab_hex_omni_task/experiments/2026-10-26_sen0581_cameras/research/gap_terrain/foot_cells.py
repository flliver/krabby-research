#!/usr/bin/env python3
"""Scan cells within r of any foot (where holes/trenches matter) and how many each rig sees, per H."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_probe as tp  # re-runs the probe (cheap enough) and reuses its rigs
out = {}
for H in tp.HEIGHTS:
    ft = tp.feet(H)
    d = np.min(np.linalg.norm(tp.SCAN[:, None, :] - ft[None], axis=-1), axis=1)
    for r in (0.45, 0.65):
        m = d <= r
        row = {"n_cells": int(m.sum())}
        for rk, cams in tp.RIG_CAMS.items():
            v = tp.visible(tp.ground3(tp.SCAN[m], H), cams)
            row[rk] = int(v.sum())
        out[f"H{H}_r{r}"] = row
# difficulty -> heights table for the three recal2b2 strings (omni_terrains_cfg.py:91-93)
tab = {}
for dd in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0):
    tab[dd] = dict(bar=(round(0.02 + 0.05 * dd, 3), round(0.03 + 0.06 * dd, 3)), slab=round(0.02 + 0.06 * dd, 3),
                   pit=round(0.02 + 0.06 * dd, 3))
out["diff_table"] = tab
print(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "foot_cells.json").write_text(json.dumps(out, indent=1))
