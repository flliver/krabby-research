"""Floor-margin proxy: the camera envelope's lowest point above the median foot terrain height.

Per recorded step: margin = min over the envelope (camera box + 10 mm bracket slab + any extra bracket plate) of the
world z of the point, minus median(terrain_z of the six feet). The envelope is body-fixed, so only the root pose
matters (no FK); the minimum over a convex point set is taken over its hull vertices (exact).
Steps: every VALID step (data.valid_steps: after the 0.6 s settle, before done / crab_failure) of every saved
episode, at stride 2, of
  walk  = tstar + c28000 (F19 walking envelope)   and   stand = s19 + s19z (stand net, also per stance bin);
plus the exact step-7 probed walk frames. Caveat (as step 7): the ground is the feet's median terrain height, so an
obstacle under the camera but not under the feet is not seen by this proxy.
Writes results/floor_margin.json.  Run: CUDA_VISIBLE_DEVICES= python -B floor.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0, str(PROBE))
sys.path.insert(0, str(HERE))
import data  # noqa: E402
import positions  # noqa: E402
from usd_model import qmat_batch  # noqa: E402

STRIDE = 2
STEP7_MAN = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/probe_cpu/raw/manifest.json")


def _load(f):
    d = np.load(f)
    st = data.valid_steps(d)[::STRIDE]
    if len(st) == 0:
        return None
    zg = np.median(d["terrain_z"][st].astype(np.float64), axis=1)
    return (d["root_pos_w"][st, 2].astype(np.float64), d["root_quat_w"][st].astype(np.float64), zg)


def gather(groups, procs):
    files = [f for g in groups for run in data.runs(g) for _, f in data.episodes(run)]
    with get_context("fork").Pool(procs) as pool:
        parts = [p for p in pool.map(_load, files, chunksize=4) if p is not None]
    z = np.concatenate([p[0] for p in parts])
    q = np.concatenate([p[1] for p in parts])
    zg = np.concatenate([p[2] for p in parts])
    g = qmat_batch(q)[:, 2, :]          # world-z row of R0: world z of a body point p = root_z + g . p
    return dict(rz=z, g=g, zg=zg, h=z - zg, n_files=len(files))


def margins(S, V):
    """(N,) lowest envelope point above the median foot terrain."""
    out = np.empty(len(S["rz"]))
    for k0 in range(0, len(out), 500_000):
        sl = slice(k0, k0 + 500_000)
        out[sl] = S["rz"][sl] + (S["g"][sl] @ V.T).min(1) - S["zg"][sl]
    return out


def stats(m):
    return dict(n=int(len(m)), min_mm=round(float(m.min()) * 1000, 1), p0p1_mm=round(float(np.percentile(m, 0.1)) * 1000, 1),
                p1_mm=round(float(np.percentile(m, 1)) * 1000, 1), median_mm=round(float(np.median(m)) * 1000, 1))


def main():
    t0 = time.time()
    procs = int(os.environ.get("NPROC", "24"))
    cams, info = positions.build()
    sets = {"walk": gather(data.WALK_GROUPS, procs), "stand": gather(data.STAND_GROUPS, procs)}
    man = json.loads(STEP7_MAN.read_text())
    fr, _, _ = data.load_frames([r for r in man if r["group"] in data.WALK_GROUPS])
    sets["walk_probed"] = dict(rz=fr["root_pos"][:, 2], g=qmat_batch(fr["root_quat"])[:, 2, :],
                               zg=np.median(fr["terrain_z"], axis=1), n_files=0)
    sets["walk_probed"]["h"] = sets["walk_probed"]["rz"] - sets["walk_probed"]["zg"]
    print({k: len(v["rz"]) for k, v in sets.items()}, "%.0f s" % (time.time() - t0), flush=True)
    sb = data.stance_bin(sets["stand"]["h"])
    out = {}
    for c in cams:
        key = f"{c.mount}|{c.side}|t{c.toe:g}|p{c.pitch:g}"
        plate = positions.extra_plate(c)
        P = np.concatenate([c.env, plate]) if len(plate) else c.env
        V = P[ConvexHull(P).vertices]
        rec = {"body_zmin_mm": round(float(P[:, 2].min()) * 1000, 1)}
        for nm, S in sets.items():
            m = margins(S, V)
            rec[nm] = stats(m)
            if nm == "stand":
                for b, hb in enumerate(data.STANCE_BINS):
                    if (sb == b).any():
                        rec[f"stand@{hb}"] = stats(m[sb == b])
        out[key] = rec
    res = dict(method=__doc__, n_steps={k: int(len(v["rz"])) for k, v in sets.items()},
               n_files={k: v["n_files"] for k, v in sets.items()},
               root_height_m={k: dict(min=round(float(v["h"].min()), 4), p0p1=round(float(np.percentile(v["h"], 0.1)), 4),
                                      median=round(float(np.median(v["h"])), 4)) for k, v in sets.items()},
               stand_bin_counts={str(hb): int((sb == b).sum()) for b, hb in enumerate(data.STANCE_BINS)},
               summary=out)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "floor_margin.json").write_text(json.dumps(res, indent=1))
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
