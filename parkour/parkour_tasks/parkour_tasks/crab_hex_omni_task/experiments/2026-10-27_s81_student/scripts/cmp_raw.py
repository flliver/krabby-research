"""Bitwise compare of two eval stamps' raw/episode_*.npz (every array, dtype, shape, bytes).

usage: cmp_raw.py SAVED_STAMP NEW_STAMP
"""
import sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
fa = sorted(p.name for p in (a / "raw").glob("episode_*.npz"))
fb = sorted(p.name for p in (b / "raw").glob("episode_*.npz"))
print(f"episodes saved={len(fa)} new={len(fb)} same_names={fa == fb}")
bad = 0
for name in fa:
    if name not in fb:
        print("MISSING", name); bad += 1; continue
    za, zb = np.load(a / "raw" / name, allow_pickle=True), np.load(b / "raw" / name, allow_pickle=True)
    ka, kb = set(za.files), set(zb.files)
    if ka != kb:
        print(name, "key diff", sorted(ka ^ kb)); bad += 1
    for k in sorted(ka & kb):
        x, y = za[k], zb[k]
        same = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        if not same:
            bad += 1
            msg = f"{name}:{k} dtype {x.dtype}/{y.dtype} shape {x.shape}/{y.shape}"
            if x.shape == y.shape and x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
                d = np.abs(x.astype(np.float64) - y.astype(np.float64))
                idx = np.argwhere(d > 0)
                msg += f" max|d|={d.max():.3e} n_diff={len(idx)} first={idx[0].tolist() if len(idx) else None}"
            print("DIFF", msg)
print("BITWISE_EQUAL" if bad == 0 else f"NOT_EQUAL ({bad} differences)")
