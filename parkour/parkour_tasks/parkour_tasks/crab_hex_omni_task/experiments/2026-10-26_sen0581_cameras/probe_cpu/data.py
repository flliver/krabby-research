"""Saved-episode discovery, command categories, stance bins and the frame sampler for the CPU probe.

Groups (never pooled with the rest of the F19 lineage -- payload-180 rows are out of envelope):
  tstar   = task4/F19/lr/T4F19_sel_tstar      (F19 teacher T*, walking envelope)
  c28000  = task4/F19/lr/T4F19_sel_c28000     (F19 student/teacher c28000 checkpoint, walking envelope)
  s19     = phase2/lr/SH_T4F19_sh_s19         (stand net, reported separately)
  s19z    = phase2/lr/SH_T4F19_sh_s19z        (stand net, reported separately)
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

ROOT = "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan"
GROUPS = {
    "tstar": f"{ROOT}/task4/F19/lr/T4F19_sel_tstar",
    "c28000": f"{ROOT}/task4/F19/lr/T4F19_sel_c28000",
    "s19": f"{ROOT}/phase2/lr/SH_T4F19_sh_s19",
    "s19z": f"{ROOT}/phase2/lr/SH_T4F19_sh_s19z",
}
WALK_GROUPS = ("tstar", "c28000")
STAND_GROUPS = ("s19", "s19z")
CATS = ("stand", "fwd", "back", "side", "diag", "turn", "move_turn")
STANCE_BINS = (0.72, 1.09, 1.35)
SKIP_START = 30          # steps (0.6 s): spawn drop / settle transient


def runs(group):
    out = []
    for r in sorted(glob.glob(GROUPS[group] + "/*/seed*/*/")):
        parts = r.rstrip("/").split("/")
        row = parts[-3].replace("__omni", "")
        out.append(dict(group=group, row=row, seed=parts[-2], path=r.rstrip("/")))
    return out


def episodes(run):
    fs = glob.glob(run["path"] + "/raw/episode_*.npz")
    return sorted((int(re.search(r"episode_(\d+)\.npz", f).group(1)), f) for f in fs)


def meta(run):
    return json.load(open(run["path"] + "/run_meta.json"))


def categorize(cmd):
    """cmd_applied (T,3) body-frame (vx, vy, wz) -> category index into CATS and unit travel dir (T,2)."""
    v = np.linalg.norm(cmd[:, :2], axis=1)
    wz = np.abs(cmd[:, 2])
    ang = np.degrees(np.arctan2(cmd[:, 1], cmd[:, 0]))
    a = np.abs(ang)
    cat = np.full(len(cmd), -1)
    mov = v >= 0.03
    trn = wz >= 0.05
    cat[~mov & ~trn] = 0
    cat[~mov & trn] = 5
    cat[mov & trn] = 6
    tr = mov & ~trn
    cat[tr & (a < 22.5)] = 1
    cat[tr & (a > 157.5)] = 2
    cat[tr & (a >= 67.5) & (a <= 112.5)] = 3
    cat[tr & (((a >= 22.5) & (a < 67.5)) | ((a > 112.5) & (a <= 157.5)))] = 4
    u = np.where(mov[:, None], cmd[:, :2] / np.maximum(v, 1e-9)[:, None], 0.0)
    return cat, u


def stance_bin(h):
    return np.argmin(np.abs(np.asarray(h)[..., None] - np.array(STANCE_BINS)), -1)


def valid_steps(d):
    T = len(d["joint_pos"])
    stop = T
    bad = np.flatnonzero(d["done"] | d["crab_failure"])
    if len(bad):
        stop = int(bad[0])
    return np.arange(SKIP_START, stop)


def sample(group, eps_per_label=4, eps_per_run=8, stride=10, cap=60, seed=0):
    """Frame manifest for one group: list of dict(run, ep, steps) + per-frame labels.
    suite rows: eps_per_label episodes per suite label per run; other rows: eps_per_run per run.
    Every `stride`-th valid step; then at most `cap` frames per (row, category) bucket (random, fixed seed)."""
    rng = np.random.default_rng(seed)
    rows = []
    for run in runs(group):
        m = meta(run)
        if m.get("payload") not in (None, 0, 0.0):
            raise RuntimeError(f"payload row in {run['path']}: {m.get('payload')}")
        eps = episodes(run)
        if "env_index_map" in m and run["row"] == "suite":
            lab = {e["env_index"]: e["label"] for e in m["env_index_map"]}
            byl = {}
            for i, f in eps:
                byl.setdefault(lab.get(i, "?"), []).append((i, f))
            pick = []
            for L, lst in sorted(byl.items()):
                sel = rng.choice(len(lst), size=min(eps_per_label, len(lst)), replace=False)
                pick += [lst[j] for j in sorted(sel)]
        else:
            sel = rng.choice(len(eps), size=min(eps_per_run, len(eps)), replace=False)
            pick = [eps[j] for j in sorted(sel)]
        for i, f in pick:
            d = np.load(f)
            st = valid_steps(d)
            off = int(rng.integers(stride))
            st = st[off::stride]
            if len(st) == 0:
                continue
            cat, u = categorize(d["cmd_applied"][st].astype(np.float64))
            zg = np.median(d["terrain_z"][st].astype(np.float64), axis=1)
            h = d["root_pos_w"][st, 2].astype(np.float64) - zg
            for k, t in enumerate(st):
                if cat[k] < 0:
                    continue
                rows.append(dict(group=group, row=run["row"], seed=run["seed"], run=run["path"], ep=i, file=f,
                                 step=int(t), cat=int(cat[k]), ux=float(u[k, 0]), uy=float(u[k, 1]),
                                 h=float(h[k]), sbin=int(stance_bin(h[k]))))
    # cap per (row, cat, sbin) bucket
    out = []
    buckets = {}
    for r in rows:
        buckets.setdefault((r["row"], r["cat"], r["sbin"]), []).append(r)
    for key, lst in sorted(buckets.items()):
        if len(lst) > cap:
            sel = rng.choice(len(lst), size=cap, replace=False)
            lst = [lst[j] for j in sorted(sel)]
        out += lst
    return out


def load_frames(manifest):
    """group manifest rows by file and pull the per-frame arrays needed by the probe."""
    byf = {}
    for k, r in enumerate(manifest):
        byf.setdefault(r["file"], []).append(k)
    N = len(manifest)
    out = dict(joint_pos=np.zeros((N, 24)), root_pos=np.zeros((N, 3)), root_quat=np.zeros((N, 4)),
               terrain_z=np.zeros((N, 6)), body_pos_w=np.zeros((N, 31, 3)), foot_pos_w=np.zeros((N, 6, 3)))
    jn = bn = None
    for f, ks in byf.items():
        run = os.path.dirname(os.path.dirname(f))
        m = json.load(open(run + "/run_meta.json"))
        if jn is None:
            jn, bn = m["joint_names"], m["body_names"]
        assert m["joint_names"] == jn and m["body_names"] == bn
        d = np.load(f)
        st = np.array([manifest[k]["step"] for k in ks])
        out["joint_pos"][ks] = d["joint_pos"][st]
        out["root_pos"][ks] = d["root_pos_w"][st]
        out["root_quat"][ks] = d["root_quat_w"][st]
        out["terrain_z"][ks] = d["terrain_z"][st]
        out["body_pos_w"][ks] = d["body_pos_w"][st]
        out["foot_pos_w"][ks] = d["foot_pos_w"][st]
    return out, jn, bn
