"""Bucket aggregation of the per-frame probe arrays (run_probe.py output).

Bucket = (group, row, category, stance bin). Per bucket: frame count, sums of every single-camera metric, foot-class
one-hot counts, the travel-direction ground band of the leading face, rig sums, and clearance minima.
Leading face = the body face the commanded body-frame travel direction exits (spec revision 01:26); frames without a
translation command (stand, turn) have no leading face and get the 4-face mean ("surround") instead.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FACE_N = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)


def load_raw(raw):
    raw = Path(raw)
    meta = json.loads((raw / "meta.json").read_text())
    man = json.loads((raw / "manifest.json").read_text())
    cams = json.loads((raw / "cams.json").read_text())
    sh = meta["shapes"]
    N = sh["N"]
    M = np.memmap(raw / "M.f16", dtype=np.float16, mode="r", shape=(N,) + tuple(sh["M"]))
    RIG = np.memmap(raw / "RIG.f16", dtype=np.float16, mode="r", shape=(N,) + tuple(sh["RIG"]))
    CLR = np.memmap(raw / "CLR.f32", dtype=np.float32, mode="r", shape=(N,) + tuple(sh["CLR"]))
    return meta, man, cams, M, RIG, CLR


BX, BY = 0.3556, 0.6096


def lead_weights(man):
    """one-hot leading face = the body face the commanded travel direction exits (ray from the body centre along u);
    frames without a translation command get 0.25 on each face (surround)."""
    u = np.array([[r["ux"], r["uy"]] for r in man])
    has = np.linalg.norm(u, axis=1) > 1e-9
    with np.errstate(divide="ignore"):
        tx = BX / np.abs(u[:, 0])
        ty = BY / np.abs(u[:, 1])
    xface = tx <= ty
    w = np.zeros((len(u), 4))
    idx = np.where(xface, np.where(u[:, 0] >= 0, 0, 1), np.where(u[:, 1] >= 0, 2, 3))
    w[np.arange(len(u)), idx] = 1.0
    w[~has] = 0.25
    return w, has


def bucketize(raw, chunk=256):
    meta, man, cams, M, RIG, CLR = load_raw(raw)
    mi = {n: i for i, n in enumerate(meta["M_NAMES"])}
    ri = {n: i for i, n in enumerate(meta["RIG_NAMES"])}
    bands = [mi[f"band_{f}"] for f in ("+x", "-x", "+y", "-y")]
    rbands = [ri[f"band_{f}"] for f in ("+x", "-x", "+y", "-y")]
    cls_cols = [mi[f"footcls_{t}"] for t in ("FL", "FR", "ML", "MR", "RL", "RR")]
    W, has = lead_weights(man)
    keys = [(r["group"], r["row"], r["cat"], r["sbin"]) for r in man]
    uk = sorted(set(keys))
    kid = np.array([uk.index(k) for k in keys])
    N, C, V, NM = M.shape
    R = RIG.shape[1]
    B = len(uk)
    acc = dict(n=np.zeros(B), n_lead=np.zeros(B), M=np.zeros((B, C, V, NM)), cls=np.zeros((B, C, V, 6, 6)),
               lead=np.zeros((B, C, V)), RIG=np.zeros((B, R, V, RIG.shape[-1])), rlead=np.zeros((B, R, V)),
               clr_min=np.full((B, C, CLR.shape[-1]), np.inf))
    for k0 in range(0, N, chunk):
        k1 = min(N, k0 + chunk)
        m = np.asarray(M[k0:k1], dtype=np.float32)
        rg = np.asarray(RIG[k0:k1], dtype=np.float32)
        cl = np.asarray(CLR[k0:k1], dtype=np.float32)
        w = W[k0:k1]
        bl = np.einsum("ncvf,nf->ncv", m[..., bands], w)
        rbl = np.einsum("nrvf,nf->nrv", rg[..., rbands], w)
        cls = m[..., cls_cols].astype(np.int64)                         # (n, C, V, 6)
        oh = np.stack([(cls == k) for k in range(6)], -1).astype(np.float32)
        for b in np.unique(kid[k0:k1]):
            s = kid[k0:k1] == b
            acc["n"][b] += s.sum()
            acc["n_lead"][b] += has[k0:k1][s].sum()
            acc["M"][b] += m[s].sum(0)
            acc["cls"][b] += oh[s].sum(0)
            acc["lead"][b] += bl[s].sum(0)
            acc["RIG"][b] += rg[s].sum(0)
            acc["rlead"][b] += rbl[s].sum(0)
            acc["clr_min"][b] = np.minimum(acc["clr_min"][b], np.nan_to_num(cl[s], nan=np.inf).min(0))
    return dict(meta=meta, man=man, cams=cams, keys=uk, acc=acc, raw=str(raw))


def select(agg, group=None, cat=None, sbin=None, row=None):
    sel = np.array([(group is None or (k[0] in group if isinstance(group, (tuple, list, set)) else k[0] == group))
                    and (cat is None or k[2] == cat) and (sbin is None or k[3] == sbin)
                    and (row is None or k[1] == row) for k in agg["keys"]])
    return sel


def reduce(agg, sel):
    a = agg["acc"]
    n = a["n"][sel].sum()
    if n == 0:
        return None
    return dict(n=int(n), n_lead=int(a["n_lead"][sel].sum()), M=a["M"][sel].sum(0) / n, cls=a["cls"][sel].sum(0) / n,
                lead=a["lead"][sel].sum(0) / n, RIG=a["RIG"][sel].sum(0) / n, rlead=a["rlead"][sel].sum(0) / n,
                clr_min=a["clr_min"][sel].min(0))
