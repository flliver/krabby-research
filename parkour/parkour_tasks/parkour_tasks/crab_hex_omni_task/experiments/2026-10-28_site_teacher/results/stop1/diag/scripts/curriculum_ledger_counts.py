"""Recover the per-kind episode counts behind the SiteKindLedger means (CPU, reads curriculum_tb.json).

The ledger (omni_exposure.SiteKindLedger, RingMean capacity 1024) reports k/N while N < 1024 -- so a logged value v
of site_fail_frac/<kind> or site_crossed_frac/<kind> is an exact fraction with denominator N = episodes of that
kind pushed so far. For each iteration we look for the smallest N >= previous N (<= 1024) for which v * N is an
integer (tol 1e-4) for BOTH crossed and fail; where found, k_fail = round(v_fail * N), k_cross = round(v_cross * N).
Differencing (k, N) between iteration windows gives the episode-weighted fail / cross rate INSIDE each window.
Iterations whose logged value is a mean over several ledger states (no consistent N) are skipped.
"""
import json
from pathlib import Path

import numpy as np

D = json.loads((Path(__file__).resolve().parents[1] / "curriculum_tb.json").read_text())
P = "Metrics/base_parkour/"
KINDS = ["pits", "trench", "straddle", "terraces", "ledge_up", "snags", "rubble", "ledge_down", "ramps"]
WINS = [0, 20, 100, 300, 600, 1000, 1500, 1900, 2000]
TOL = 2e-4  # absolute, in count units (float32 tb value x N <= 1024 errs <= ~6e-5)


def series(tag):
    a = np.array(D[P + tag])
    return {int(s): float(v) for s, v in a}


def frac_n(vals, n_lo):
    for n in range(max(1, n_lo), 1025):
        if all(abs(v * n - round(v * n)) < TOL for v in vals):
            return n
    return None


out = {}
for k in KINDS:
    fail, cro = series(f"site_fail_frac/{k}"), series(f"site_crossed_frac/{k}")
    lv = series(f"site_level/{k}")
    steps = sorted(set(fail) & set(cro))
    s0 = min(D[P + "site_level/flat"])[0]
    n_prev, pts = 1, []
    for s in steps:
        n = frac_n([fail[s], cro[s]], n_prev)
        if n is None:
            continue
        # guard against a spurious small N far below the running count
        pts.append((s - s0, n, round(fail[s] * n), round(cro[s] * n)))
        n_prev = n
    pts = np.array(pts)
    rows = []
    for lo, hi in zip(WINS[:-1], WINS[1:]):
        m_lo = pts[pts[:, 0] < lo]
        m_hi = pts[pts[:, 0] < hi]
        a = m_lo[-1] if len(m_lo) else np.array([0, 0, 0, 0])
        b = m_hi[-1] if len(m_hi) else np.array([0, 0, 0, 0])
        dn = int(b[1] - a[1])
        lvl = np.mean([v for st, v in lv.items() if lo <= st - s0 < hi])
        rows.append({"win": f"{lo}-{hi}", "episodes": dn,
                     "fail_rate": (b[2] - a[2]) / dn if dn > 0 else None,
                     "cross_rate": (b[3] - a[3]) / dn if dn > 0 else None,
                     "mean_level": float(lvl)})
    out[k] = {"n_total": int(pts[-1, 1]), "k_fail_total": int(pts[-1, 2]), "k_cross_total": int(pts[-1, 3]),
              "resolved_iterations": int(len(pts)), "windows": rows}
    print(f"\n## {k}: N={out[k]['n_total']} episodes, fail {out[k]['k_fail_total']}, crossed {out[k]['k_cross_total']} "
          f"(resolved {len(pts)} of {len(steps)} its)")
    print("| window | episodes | fail rate | cross rate | mean level |")
    print("|---|---|---|---|---|")
    for r in rows:
        f = "-" if r["fail_rate"] is None else f"{r['fail_rate']:.3f}"
        c = "-" if r["cross_rate"] is None else f"{r['cross_rate']:.3f}"
        print(f"| {r['win']} | {r['episodes']} | {f} | {c} | {r['mean_level']:.2f} |")
(Path(__file__).resolve().parents[1] / "curriculum_ledger_counts.json").write_text(json.dumps(out, indent=1))
