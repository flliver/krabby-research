"""Rollout neutrality check: are two stamps of the same row (probe cameras ON vs a camera-free run) bitwise equal?

    python compare_rollouts.py STAMP_A STAMP_B [--out results/rollout_neutrality.json]
Compares every raw npz array of every episode (and run_meta n_steps_per_env / termination_reason). Exit 0 = bitwise.
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    A, B = Path(o.a), Path(o.b)
    ma, mb = (json.loads((p / "run_meta.json").read_text()) for p in (A, B))
    lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v  # noqa: E731
    res = {"a": str(A), "b": str(B), "meta_equal": {}, "episodes": 0, "arrays_differ": {}, "max_abs_diff": {}}
    for k in ("n_steps_per_env", "termination_reason", "num_envs", "n_steps_planned"):
        res["meta_equal"][k] = lit(ma.get(k)) == lit(mb.get(k))
    fa = sorted((A / "raw").glob("episode_*.npz"))
    fb = sorted((B / "raw").glob("episode_*.npz"))
    res["files_equal"] = [f.name for f in fa] == [f.name for f in fb]
    for f in fa:
        g = B / "raw" / f.name
        if not g.exists():
            continue
        za, zb = np.load(f), np.load(g)
        res["episodes"] += 1
        for k in za.files:
            x, y = za[k], zb[k] if k in zb.files else None
            if y is None or x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                res["arrays_differ"][k] = res["arrays_differ"].get(k, 0) + 1
                if y is not None and x.shape == y.shape and x.dtype.kind in "fc":
                    d = float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0
                    res["max_abs_diff"][k] = max(res["max_abs_diff"].get(k, 0.0), d)
    res["bitwise_equal"] = bool(res["files_equal"] and all(res["meta_equal"].values()) and not res["arrays_differ"])
    txt = json.dumps(res, indent=1)
    print(txt)
    if o.out:
        Path(o.out).write_text(txt)
    sys.exit(0 if res["bitwise_equal"] else 1)


if __name__ == "__main__":
    main()
