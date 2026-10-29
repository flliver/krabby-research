"""Pits level 0 / 1: stamped count and band cover over 20 seeds (current ladder), CPU (helper for stamp_levels)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stamp_levels as S  # noqa: E402

out = {}
for L in (0, 1):
    n, cov = [], []
    for seed in range(20):
        lay = S.st.site_layout(np.random.RandomState(seed), L / 9, S.cfg("pits"))
        n.append(lay.n_placed)
        r = np.hypot(*np.meshgrid((np.arange(124) + 0.5) * S.HS - 4.96, (np.arange(124) + 0.5) * S.HS - 4.96,
                                  indexing="ij"))
        bm = (r >= 2.0) & (r <= 3.6)
        cov.append(float(((lay.kind == S.K.KIND_PIT) & bm).sum() / bm.sum()))
    out[f"L{L}"] = {"n_target": lay.n_placed + lay.n_skipped, "n_placed_min_med_max": [min(n), float(np.median(n)), max(n)],
                    "band_cover_min_med_max": [min(cov), float(np.median(cov)), max(cov)]}
print(json.dumps(out))
(Path(__file__).resolve().parents[1] / "pits_count_seeds.json").write_text(json.dumps(out, indent=1))
