"""SEN0581 campaign Phase C, SECONDARY analysis (LOG.md amendment, 2026-10-27) -- a NON-LEARNED geometric
reconstruction baseline of the foot-ring ground truth, per rig (CPU / small-GPU torch; NO Isaac / Kit).

For one rig (4 cameras) and one sample it predicts the 12 x 113 foot-ring heights (``recon_lib.RingLayout``) from that
rig's delivered images ALONE plus deploy-available state, and scores them with the SAME definitions as
``s81_recon_read.py`` / ``s81_recon_train.evaluate`` (per-sample mean |error| over the ring points, per-episode mean of
that, row-balanced pooling).

Inputs (deploy-available only)
------------------------------
* the rig's images (``img100`` or ``img50``; uint8 contract ``recon_lib.pack_u8``: 0 invalid, ``1 + round(254 dn)``,
  ``d = 0.15 + 1.35 dn`` m RADIAL ('distance_to_camera'));
* the rig's NOMINAL extrinsics -- the pose source the collector used (``recon_meta.json`` ``cameras`` = the step-8 set
  via ``probe_lib.build_rigs``; cross-checked here against ``recon_lib.load_camera_spec`` and the registry). The D7
  jitter actually applied (``ext``) is NOT used (except by the explicitly labelled oracle diagnostic);
* the s81 pinhole intrinsics: 70 x 60 deg (``omni_camera_s81.FOVS_DEG['nominal']``), pixel centres exactly as
  IsaacLab's ``pinhole_camera_pattern`` (row = image down, col = image right, row-major ``reshape(H, W)``); the 50 px
  image is the 2 x 2 binned grid of the same lens (its pixel centres are the 2 x 2 block centres);
* body roll / pitch from ``root_quat`` (an IMU gives it): only the tilt ``R_tilt = Rz(-yaw) R(q) = Ry(pitch) Rx(roll)``
  is used -- the result is yaw-invariant (tested);
* joint angles -> ``probe_cpu/usd_model.CrabModel`` forward kinematics: footpad positions (foot-ring centres, the
  height reference) and every leg link's box (self-hit removal);
* the command (``cmd``, body frame; the anchor rings' direction -- the policy's own input).
NOT used: root position, terrain, the scan, the GT, the D4 / D7 draws.

Method
------
1. Decode -> radial depth on valid pixels; unproject ``p_b = lens + d * dir_b`` (body frame); drop points inside any
   robot link box (chassis + 24 leg links from FK, dilated by ``--self-margin``) AND every pixel within
   ``--self-dilate`` px of such a self-hit pixel (the D4 mixed / flying pixels of a leg silhouette lie on the leg's
   rays anywhere between leg and ground; default 2 px at 100 px, 1 px at 50 px, chosen on a TRAIN subset: C0 ring MAE
   4.6 -> 1.9 cm with the oracle reference); rotate by ``R_tilt`` into the
   gravity-aligned, yaw-free frame about the root (``z_y``: height relative to the root).
2. Reference: ``ref = median over the 6 footpads of the FK sole height`` (lowest box corner, gravity frame) -- the GT
   uses the median TERRAIN height under the 6 footpads; the residual ``ref - (zref - root_z)`` is reported (on the
   evaluated splits; root_z is read only to score it). Variant ``low3`` = mean of the 3 lowest soles.
3. Cells: ring r's 113 points lie on a 0.05 m body-yaw grid about its centre (FK footpad xy, or the fixed anchor
   ``NOMINAL_STANCE_B + 0.15 u_cmd``); a point belongs to the cell whose grid point is nearest (|dx|, |dy| <= 2.5 cm).
   Per cell: count, median, mean, max, min of ``z_y``; prediction = stat - ref; cells with fewer than ``n_min`` points
   predict 0 (the flat prior). Optional dead band ``tau``: |pred| < tau -> 0.
4. Metrics (same as the reader): ``ring_mae``, ``feet_mae`` (rings 0-5), ``anchor_mae`` (6-11), ``hazard_mae`` (cells
   with |gt| > 5 cm; NaN for a sample with none), ``flat_*`` (predict 0), plus ``coverage`` = share of the 1356 cells
   with >= 1 point. Per episode = mean over its samples; pooled = row-balanced.

Variants: PRIMARY (declared before any number was read) = median, ref median6, n_min 1, tau 0. The variant grid is
scored on TRAIN episodes; the train-best variant is then reported on VALIDATION (selection never sees the reported
split). Nothing is fitted to data otherwise.

Splits (``recon_lib.split_of``, identical to the trainer / reader). Default ``--splits train,val``. The TEST split is
computed only with ``--include-test``, which writes ``geom_test.json`` (+ its own markdown) and prints NOTHING about it.

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B s81_recon_geom.py --data runs/phaseC --rows holes \
        --rigs R_S2_E1,R_S3_E1,R_S4_E1,C0 --out results/geom_pilot [--res 100] [--device cpu] [--oracle]

Writes ``<out>/geom_read.json``, ``<out>/summary.md``, ``<out>/validation.json``, ``<out>/pred/<rig>@<res>.npz``
(per-sample primary-variant predictions (float16, NaN = no point -> prior), cell counts, refs, split / row / episode).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(HERE))
import recon_lib as RL  # noqa: E402

UM = RL.load_path("s81geom_usd_model", CAMP / "probe_cpu" / "usd_model.py")
HAZARD_M = 0.05                                   # = s81_recon_train.HAZARD_M (asserted in the tests)
N_CELLS = RL.N_RINGS * 113
STATS = ("median", "mean", "max", "min")
REFS = ("median6", "low3")
PRIMARY = {"stat": "median", "ref": "median6", "n_min": 1, "tau": 0.0}
GRID_N_MIN = (1, 3)
GRID_TAU = (0.0, 0.02, 0.03, 0.05)


# ============================================================================================ camera geometry
def s81():
    return RL.s81_spec()


def pixel_dirs(n: int, hfov_deg: float, vfov_deg: float) -> np.ndarray:
    """(n*n, 3) UNIT ray directions in the (forward, right, down) camera basis, row-major (row = down, col = right).

    IsaacLab ``pinhole_camera_pattern``: pixel (u, v) centre (u + .5, v + .5), fx = W f / h_ap = W / (2 tan(h/2)),
    cx = W / 2 -> x_right = ((u + .5) / W * 2 - 1) tan(h / 2); same for rows with the vertical FOV."""
    th, tv = math.tan(math.radians(hfov_deg) / 2.0), math.tan(math.radians(vfov_deg) / 2.0)
    u = ((np.arange(n) + 0.5) / n * 2.0 - 1.0) * th
    v = ((np.arange(n) + 0.5) / n * 2.0 - 1.0) * tv
    V, U = np.meshgrid(v, u, indexing="ij")                                        # (row, col)
    d = np.stack([np.ones_like(U), U, V], -1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def camera_axes_body(yaw_deg: float, pitch_down_deg: float) -> np.ndarray:
    """(3, 3) rows = forward, right, down in the BODY frame (``omni_student_spec.expected_axes``)."""
    ax = s81().expected_axes(float(yaw_deg), float(pitch_down_deg))
    return np.array([ax["forward"], ax["right"], ax["down"]], dtype=np.float64)


def rig_geometry(cams: list[dict], res: int, fov=None):
    """For 4 camera rows (``lens``, ``yaw_deg``, ``pitch_deg``): lens (4, 3) and body-frame unit dirs (4, res*res, 3)."""
    hf, vf = fov or s81().FOVS_DEG["nominal"]
    pd = pixel_dirs(res, hf, vf)
    lens = np.array([c["lens"] for c in cams], np.float64)
    dirs = np.stack([pd @ camera_axes_body(c["yaw_deg"], c["pitch_deg"]) for c in cams], 0)
    return lens, dirs


def euler_xyz_mat(ang: np.ndarray) -> np.ndarray:
    """(..., 3) roll, pitch, yaw -> R = Rz(yaw) Ry(pitch) Rx(roll) (= isaaclab ``quat_from_euler_xyz``)."""
    r, p, y = ang[..., 0], ang[..., 1], ang[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                  sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                  -sp, cp * sr, cp * cr], -1)
    return R.reshape(ang.shape[:-1] + (3, 3))


def decode_depth(code: torch.Tensor):
    """uint8 contract -> (radial depth m, valid bool)."""
    sp = s81()
    x = code.to(torch.float32)
    valid = x > 0
    dn = ((x - 1.0) / 254.0).clamp(0.0, 1.0)
    d = sp.DEPTH_NORM_FLOOR_M + (sp.FAR_RUN_DEFAULT_M - sp.DEPTH_NORM_FLOOR_M) * dn
    return d, valid


def tilt_matrix(quat: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz root quats -> (N, 3, 3) ``Rz(-yaw) R``, yaw = atan2(R10, R00) (``probe_lib.yaw_of``): roll / pitch
    only (gravity-aligned, yaw-free body frame)."""
    R = UM.qmat_batch(np.asarray(quat, np.float64))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rz = np.zeros_like(R)
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    return Rz @ R


# ============================================================================================ robot model
class Robot:
    """FK of the footpads + every link box (body frame), from ``usd_model.CrabModel``."""

    def __init__(self):
        self.m = UM.CrabModel()
        self.links = list(UM.LINKS)                                      # body + 24 leg links
        lo, hi = [], []
        for n in self.links:
            V, _ = self.m.geom[n]
            lo.append(V.min(0))
            hi.append(V.max(0))
        self.box_lo, self.box_hi = np.array(lo), np.array(hi)            # (25, 3) link-local
        self.pad_ids = [self.links.index(f"{t}_Footpad") for t in RL.FEET]
        ph = np.abs(self.m.geom["FL_Footpad"][0]).max(0)
        self.pad_half = ph                                                 # (3,) = (0.03, 0.03, 0.02)

    def fk(self, joint_pos: np.ndarray, jn: list[str]):
        """-> R (N, 25, 3, 3), p (N, 25, 3) in the body frame (link order ``usd_model.LINKS``)."""
        P = self.m.fk_body(joint_pos, list(jn))
        R = np.stack([P[n][0] for n in self.links], 1)
        p = np.stack([P[n][1] for n in self.links], 1)
        return R, p


# ============================================================================================ ring cells
def ring_lut(layout: RL.RingLayout) -> np.ndarray:
    """(2n+1, 2n+1) int: grid index (i, j) offset by n -> ring point k, -1 outside the disk."""
    n = int(round(RL.RING_R / RL.RING_DX))
    lut = -np.ones((2 * n + 1, 2 * n + 1), np.int64)
    ij = np.round(layout.offsets / RL.RING_DX).astype(int) + n
    lut[ij[:, 0], ij[:, 1]] = np.arange(layout.K)
    return lut


def ring_centres_y(pads_y: np.ndarray, cmd: np.ndarray, layout: RL.RingLayout) -> np.ndarray:
    """(N, 12, 2) ring centres in the yaw-free frame about the root: FK footpad xy, then the fixed anchors
    ``NOMINAL_STANCE_B + STEP_M u_cmd_b`` (``RingLayout.centres`` with root xy = 0, yaw = 0)."""
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    N = len(cmd)
    c = layout.centres(torch.zeros(N, 2, dtype=torch.float64), torch.zeros(N, dtype=torch.float64),
                       t(pads_y[:, :, :2]), t(cmd[:, :2]))
    return c.numpy()


def cell_stats(xyz: torch.Tensor, ok: torch.Tensor, centres: torch.Tensor, lut: torch.Tensor):
    """Per-sample, per-cell statistics of the point heights.

    xyz (B, M, 3) yaw-frame points, ok (B, M) bool, centres (B, 12, 2). Returns dict of (B, 1356) tensors: count,
    median, mean, max, min (NaN where count == 0)."""
    B, M, _ = xyz.shape
    dev = xyz.device
    n = (lut.shape[0] - 1) // 2
    keys, vals = [], []
    bidx = torch.arange(B, device=dev)[:, None].expand(B, M)
    for r in range(RL.N_RINGS):
        loc = (xyz[..., :2] - centres[:, r, None, :]) / RL.RING_DX
        ij = torch.round(loc).long() + n
        inb = ok & (ij >= 0).all(-1) & (ij <= 2 * n).all(-1)
        k = torch.full((B, M), -1, dtype=torch.long, device=dev)
        k[inb] = lut[ij[..., 0][inb], ij[..., 1][inb]]
        sel = k >= 0
        keys.append((bidx[sel] * RL.N_RINGS + r) * 113 + k[sel])
        vals.append(xyz[..., 2][sel])
    keys = torch.cat(keys)
    vals = torch.cat(vals)
    T = B * N_CELLS
    cnt = torch.bincount(keys, minlength=T)
    out = {"count": cnt.reshape(B, N_CELLS)}
    nan = torch.full((T,), float("nan"), dtype=vals.dtype, device=dev)
    has = cnt > 0
    s = torch.zeros(T, dtype=vals.dtype, device=dev).index_add_(0, keys, vals)
    out["mean"] = torch.where(has, s / cnt.clamp_min(1), nan).reshape(B, N_CELLS)
    mx = torch.full((T,), -float("inf"), dtype=vals.dtype, device=dev).scatter_reduce(0, keys, vals, "amax")
    mn = torch.full((T,), float("inf"), dtype=vals.dtype, device=dev).scatter_reduce(0, keys, vals, "amin")
    out["max"] = torch.where(has, mx, nan).reshape(B, N_CELLS)
    out["min"] = torch.where(has, mn, nan).reshape(B, N_CELLS)
    if len(vals):
        o1 = torch.argsort(vals)
        k1 = keys[o1]
        o2 = torch.sort(k1, stable=True).indices
        sv = vals[o1][o2]
        start = torch.cumsum(cnt, 0) - cnt
        lo = (start + (cnt - 1).clamp_min(0) // 2).clamp_max(len(sv) - 1)
        hi = (start + cnt // 2).clamp_max(len(sv) - 1)
        med = 0.5 * (sv[lo] + sv[hi])
    else:
        med = nan
    out["median"] = torch.where(has, med, nan).reshape(B, N_CELLS)
    return out


# ============================================================================================ the per-rig pass
class GeomPass:
    """Unproject one rig's images and reduce them to per-cell statistics, batch by batch."""

    def __init__(self, cams, res, robot: Robot, device, self_margin=0.03, fov=None, dilate=None):
        self.res = int(res)
        # self-mask dilation in px: 2 at 100 px, 1 at 50 px (the same ~1.4 deg either way)
        self.dilate = (2 if self.res == 100 else 1) if dilate is None else int(dilate)
        self.dev = torch.device(device)
        lens, dirs = rig_geometry(cams, res, fov)
        self.lens_np, self.dirs_np = lens, dirs
        self.lens = torch.as_tensor(lens, dtype=torch.float32, device=self.dev)
        self.dirs = torch.as_tensor(dirs, dtype=torch.float32, device=self.dev)               # (4, P, 3)
        self.robot = robot
        self.lo = torch.as_tensor(robot.box_lo - self_margin, dtype=torch.float32, device=self.dev)
        self.hi = torch.as_tensor(robot.box_hi + self_margin, dtype=torch.float32, device=self.dev)
        self.layout = RL.RingLayout()
        self.lut = torch.as_tensor(ring_lut(self.layout), device=self.dev)

    def batch(self, img, Rt, LR, Lp, centres, ext=None, keep_points=False):
        """img (B, 4, H, W) uint8; Rt (B, 3, 3) tilt; LR / Lp (B, 25, 3, 3) / (B, 25, 3) link poses (body);
        centres (B, 12, 2) yaw-frame ring centres; ext (B, 4, 6) OPTIONAL true D7 draws (oracle only)."""
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)  # noqa: E731
        img = torch.as_tensor(img, device=self.dev)
        B = img.shape[0]
        d, v = decode_depth(img.reshape(B, 4, -1))                                              # (B, 4, P)
        if ext is None:
            lens = self.lens[None].expand(B, -1, -1)
            dirs = self.dirs[None].expand(B, -1, -1, -1)
        else:
            Rj = f32(euler_xyz_mat(np.asarray(ext[..., 3:], np.float64)))                      # (B, 4, 3, 3)
            lens = self.lens[None] + f32(ext[..., :3])
            dirs = torch.einsum("bcij,cpj->bcpi", Rj, self.dirs)
        pts = lens[:, :, None, :] + d[..., None] * dirs                                          # (B, 4, P, 3)
        pts = pts.reshape(B, -1, 3)
        ok = v.reshape(B, -1).clone()
        LR, Lp = f32(LR), f32(Lp)
        self_hit = torch.zeros_like(ok)
        for li in range(LR.shape[1]):
            q = torch.einsum("bji,bmj->bmi", LR[:, li], pts - Lp[:, li, None, :])              # R^T (p - c)
            self_hit |= ((q >= self.lo[li]) & (q <= self.hi[li])).all(-1)
        n_valid = ok.sum(-1)
        if self.dilate > 0:
            # the D4 mixed pixels sit within the 3 x 3 edge mask of a leg silhouette, ON the leg's ray but anywhere
            # between leg and background -> drop every pixel within ``dilate`` px of a self-hit pixel
            k = int(self.dilate)
            m = (self_hit & v.reshape(B, -1)).reshape(B * 4, 1, self.res, self.res).float()
            m = torch.nn.functional.max_pool2d(m, 2 * k + 1, stride=1, padding=k) > 0
            self_hit = self_hit | m.reshape(B, -1)
        ok &= ~self_hit
        xyz = torch.einsum("bij,bmj->bmi", f32(Rt), pts)
        st = cell_stats(xyz, ok, f32(centres), self.lut)
        st["n_valid"] = n_valid
        st["n_self"] = (self_hit & v.reshape(B, -1)).sum(-1)
        if keep_points:
            st["xyz"], st["ok"] = xyz, ok
        return st


# ============================================================================================ data
def load_row(row_dir: Path, cam_ids: list[int], res: int):
    """Kept samples of one row (the trainer's own join + split) + the extra arrays this baseline reads."""
    import s81_recon_train as TR
    D, keep, meta, rep = TR.load_row(row_dir)
    key = "img100" if res == 100 else "img50"
    extra = {k: [] for k in ("root_quat", "root_pos", "ext", key)}
    for f in sorted((row_dir / "recon").glob("part_w*.npz")):
        z = np.load(f)
        for k in ("root_quat", "root_pos", "ext"):
            extra[k].append(z[k])
        extra[key].append(z[key][:, list(cam_ids)])
    extra = {k: np.concatenate(v, 0)[keep] for k, v in extra.items()}
    D["root_quat"] = extra["root_quat"]
    D["root_pos"] = extra["root_pos"]                       # SCORING ONLY (the reference residual / oracle)
    D["ext"] = extra["ext"][:, list(cam_ids)].astype(np.float32)   # ORACLE DIAGNOSTIC ONLY
    rm = json.loads((Path(rep["stamp"]) / "run_meta.json").read_text())
    jn = rm["joint_names"]
    if isinstance(jn, str):
        import ast
        jn = ast.literal_eval(jn)
    return D, extra[key], meta, rep, list(jn)


def resolve_rig_cams(meta: dict, rig: str, cams_json: Path | None):
    """The rig's 4 nominal camera rows from ``recon_meta`` (the collector's pose source), cross-checked against
    ``recon_lib.load_camera_spec`` on the camera list (lens <= 1e-9 m, angles exact)."""
    ids = meta["rigs"][rig]
    rows = [meta["cameras"][i] for i in ids]
    roles = [r["role"] for r in rows]
    if tuple(roles) != tuple(RL.K_ORDER):
        # a camera shared by two rigs keeps the role of its first rig; the K order is positional either way
        if sorted(roles) != sorted(RL.K_ORDER):
            raise RuntimeError(f"{rig}: unexpected camera roles {roles}")
    check = None
    if cams_json is not None and Path(cams_json).exists():
        spec = RL.load_camera_spec(cams_json)
        if rig in spec["rigs"]:
            srows = [spec["cameras"][i] for i in spec["rigs"][rig]]
            dl = max(float(np.abs(np.subtract(a["lens"], b["lens"])).max()) for a, b in zip(rows, srows))
            da = max(max(abs(a["yaw_deg"] - b["yaw_deg"]), abs(a["pitch_deg"] - b["pitch_deg"]))
                     for a, b in zip(rows, srows))
            check = {"max_lens_m": dl, "max_angle_deg": da, "ok": dl <= 1e-9 and da <= 1e-9,
                     "registry": spec["registry_check"].get(rig)}
            if not check["ok"]:
                raise RuntimeError(f"{rig}: recon_meta cameras differ from {cams_json}: {check}")
    return ids, rows, check


# ============================================================================================ metrics
def nanmean_rows(e):
    m = np.isfinite(e)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m.sum(-1) > 0, np.where(m, e, 0).sum(-1) / np.maximum(m.sum(-1), 1), np.nan)


def sample_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred / gt (N, 1356) (pred finite; gt NaN = missing) -> per-sample metrics, ``s81_recon_train`` definitions."""
    e = np.where(np.isfinite(gt), np.abs(pred - np.nan_to_num(gt)), np.nan).reshape(len(gt), RL.N_RINGS, 113)
    flat = np.abs(gt).reshape(len(gt), RL.N_RINGS, 113)
    haz = np.abs(gt).reshape(e.shape) > HAZARD_M
    N = len(gt)
    return {"ring_mae": nanmean_rows(e.reshape(N, -1)), "feet_mae": nanmean_rows(e[:, :6].reshape(N, -1)),
            "anchor_mae": nanmean_rows(e[:, 6:].reshape(N, -1)),
            "hazard_mae": nanmean_rows(np.where(haz, e, np.nan).reshape(N, -1)),
            "flat_ring_mae": nanmean_rows(flat.reshape(N, -1)), "flat_feet_mae": nanmean_rows(flat[:, :6].reshape(N, -1)),
            "flat_anchor_mae": nanmean_rows(flat[:, 6:].reshape(N, -1)),
            "flat_hazard_mae": nanmean_rows(np.where(haz, flat, np.nan).reshape(N, -1))}


def predict(stats: dict, ref: np.ndarray, stat="median", n_min=1, tau=0.0) -> np.ndarray:
    """(N, 1356) prediction: stat - ref where count >= n_min (|.| < tau -> 0), else 0 (flat prior)."""
    p = stats[stat] - ref[:, None]
    p = np.where(stats["count"] >= n_min, p, 0.0)
    p = np.nan_to_num(p, nan=0.0)
    if tau > 0:
        p = np.where(np.abs(p) >= tau, p, 0.0)
    return p


def episode_summary(values: np.ndarray, rows: np.ndarray, eps: np.ndarray) -> dict:
    """{"pooled": row-balanced mean of per-episode means, "per_row": {...}, "episodes": n} (reader definitions)."""
    t = RL.per_episode(values, rows, eps)
    keys = sorted(t)
    if not keys:
        return {"pooled": None, "per_row": {}, "episodes": 0}
    rws = sorted({k[0] for k in keys})
    return {"pooled": RL.balanced_mean(t, keys),
            "per_row": {r: float(np.mean([t[k] for k in keys if k[0] == r])) for r in rws},
            "episodes": len(keys)}


METRICS = ("ring_mae", "feet_mae", "anchor_mae", "hazard_mae", "coverage")


def split_report(m: dict, cover: np.ndarray, rows, eps, mask) -> dict:
    out = {}
    for k in ("ring_mae", "feet_mae", "anchor_mae", "hazard_mae"):
        out[k] = episode_summary(m[k][mask], rows[mask], eps[mask])
        out["flat_" + k] = episode_summary(m["flat_" + k][mask], rows[mask], eps[mask])
    out["coverage"] = episode_summary(cover[mask], rows[mask], eps[mask])
    out["samples"] = int(mask.sum())
    return out


def vs_flat(m: dict, rows, eps, mask) -> dict:
    """Paired per-episode comparison geometric (X) vs flat prior (Y) with ``recon_lib.compare`` (one 'seed' each, so
    the seed spread is 0 -- NOT the pre-registered two-seed rule): D > 0 = the geometric baseline is better."""
    out = {}
    for k in ("ring_mae", "hazard_mae"):
        X = {1: RL.per_episode(m[k][mask], rows[mask], eps[mask])}
        Y = {1: RL.per_episode(m["flat_" + k][mask], rows[mask], eps[mask])}
        c = RL.compare(X, Y, n_boot=10000)
        out[k] = {kk: c.get(kk) for kk in ("n_episodes", "D", "ci95", "mae_X", "mae_Y", "verdict")}
    return out


# ============================================================================================ main
def run_rig(rig, row_dirs, a, robot, cams_json, out: Path, splits_eval):
    t0 = time.time()
    data, imgs_all, metas = [], [], []
    jn0 = None
    cams = None
    for rd in row_dirs:
        meta = json.loads((rd / "recon" / "recon_meta.json").read_text())
        ids, rows, chk = resolve_rig_cams(meta, rig, cams_json)
        if cams is None:
            cams, cam_check = rows, chk
        elif any(c["lens"] != r["lens"] or c["yaw_deg"] != r["yaw_deg"] or c["pitch_deg"] != r["pitch_deg"]
                 for c, r in zip(cams, rows)):
            raise RuntimeError(f"{rig}: camera poses differ between rows")
        D, imgs, meta, rep, jn = load_row(rd, ids, a.res)
        if jn0 is None:
            jn0 = jn
        elif jn != jn0:
            raise RuntimeError("joint names differ between rows")
        sel = np.isin(D["split"], splits_eval)
        D = {k: v[sel] for k, v in D.items()}
        data.append(D)
        imgs_all.append(imgs[sel])
    D = {k: np.concatenate([d[k] for d in data], 0) for k in data[0]}
    imgs = np.concatenate(imgs_all, 0)
    N = len(D["idx"])
    t_load = time.time() - t0
    # ---- deploy-available state: tilt, FK, ring centres, references
    Rt = tilt_matrix(D["root_quat"])
    LR, Lp = robot.fk(D["joint_pos"].astype(np.float64), jn0)
    pads_b = Lp[:, robot.pad_ids]
    pads_y = np.einsum("nij,nkj->nki", Rt, pads_b)
    Rpad_y = np.einsum("nij,nkjl->nkil", Rt, LR[:, robot.pad_ids])
    sole = pads_y[..., 2] - (np.abs(Rpad_y[:, :, 2, :]) * robot.pad_half[None, None]).sum(-1)
    refs = {"median6": np.median(sole, 1), "low3": np.sort(sole, 1)[:, :3].mean(1)}
    ref_true = D["zref"].astype(np.float64) - D["root_pos"][:, 2].astype(np.float64)        # SCORING ONLY
    centres = ring_centres_y(pads_y, D["cmd"].astype(np.float64), RL.RingLayout())
    # ---- the pass
    gp = GeomPass(cams, a.res, robot, a.device, self_margin=a.self_margin, dilate=a.self_dilate)
    keys = ("count", "median", "mean", "max", "min")
    S = {k: np.zeros((N, N_CELLS), np.float32) for k in keys}
    S["count"] = np.zeros((N, N_CELLS), np.int32)
    n_valid = np.zeros(N, np.int64)
    n_self = np.zeros(N, np.int64)
    oracle = {k: np.zeros((N, N_CELLS), np.float32) for k in ("count", "median")} if a.oracle else None
    t1 = time.time()
    for b0 in range(0, N, a.batch):
        sl = slice(b0, min(N, b0 + a.batch))
        st = gp.batch(imgs[sl], Rt[sl], LR[sl], Lp[sl], centres[sl])
        for k in keys:
            S[k][sl] = st[k].cpu().numpy()
        n_valid[sl] = st["n_valid"].cpu().numpy()
        n_self[sl] = st["n_self"].cpu().numpy()
        if oracle is not None:
            so = gp.batch(imgs[sl], Rt[sl], LR[sl], Lp[sl], centres[sl], ext=D["ext"][sl])
            oracle["count"][sl] = so["count"].cpu().numpy()
            oracle["median"][sl] = so["median"].cpu().numpy()
    t_pass = time.time() - t1
    gt = D["ring"].astype(np.float32).reshape(N, -1)
    rows_, eps_, split_ = D["row"].astype(str), D["episode"], D["split"]
    cover = (S["count"] >= 1).mean(1)
    res = {"rig": rig, "res": a.res, "cameras": cams, "camera_check": cam_check, "samples": N,
           "t_load_s": t_load, "t_pass_s": t_pass,
           "valid_px_frac": float(n_valid.mean() / (4 * a.res * a.res)),
           "self_hit_frac_of_valid": float(n_self.sum() / max(1, n_valid.sum()))}
    # ---- reference residual (scoring only)
    res["ref_residual_m"] = {}
    for rn, rv in refs.items():
        e = rv - ref_true
        res["ref_residual_m"][rn] = {s: {"median": float(np.median(e[split_ == s])),
                                         "mean": float(np.mean(e[split_ == s])),
                                         "mad": float(np.median(np.abs(e[split_ == s]))),
                                         "p90_abs": float(np.percentile(np.abs(e[split_ == s]), 90))}
                                     for s in splits_eval if (split_ == s).any()}
    # ---- primary variant, per split
    pred = predict(S, refs[PRIMARY["ref"]], PRIMARY["stat"], PRIMARY["n_min"], PRIMARY["tau"])
    m = sample_metrics(pred, gt)
    res["primary"] = {"variant": PRIMARY, "splits": {s: split_report(m, cover, rows_, eps_, split_ == s)
                                                     for s in splits_eval if (split_ == s).any()},
                      "vs_flat": {s: vs_flat(m, rows_, eps_, split_ == s)
                                  for s in splits_eval if (split_ == s).any() and s != "test"}}
    # ---- variant grid scored on TRAIN; the train-best reported on VAL
    grid = []
    if "train" in splits_eval:
        tr = split_ == "train"
        for stat, ref, nmin, tau in itertools.product(STATS, REFS, GRID_N_MIN, GRID_TAU):
            p = predict({k: v[tr] for k, v in S.items()}, refs[ref][tr], stat, nmin, tau)
            mm = sample_metrics(p, gt[tr])
            grid.append({"stat": stat, "ref": ref, "n_min": nmin, "tau": tau,
                         "train_ring_mae": episode_summary(mm["ring_mae"], rows_[tr], eps_[tr])["pooled"],
                         "train_hazard_mae": episode_summary(mm["hazard_mae"], rows_[tr], eps_[tr])["pooled"]})
        best = min(grid, key=lambda g: g["train_ring_mae"])
        best_h = min(grid, key=lambda g: g["train_hazard_mae"])
        best_0 = min((g for g in grid if g["tau"] == 0.0), key=lambda g: g["train_ring_mae"])
        res["grid_train"] = grid
        res["train_best"] = {"variant": {k: best[k] for k in ("stat", "ref", "n_min", "tau")}, "splits": {}}
        res["train_best_hazard"] = {"variant": {k: best_h[k] for k in ("stat", "ref", "n_min", "tau")}, "splits": {}}
        res["train_best_tau0"] = {"variant": {k: best_0[k] for k in ("stat", "ref", "n_min", "tau")}, "splits": {}}
        for tag, g in (("train_best", best), ("train_best_hazard", best_h), ("train_best_tau0", best_0)):
            p = predict(S, refs[g["ref"]], g["stat"], g["n_min"], g["tau"])
            mm = sample_metrics(p, gt)
            res[tag]["splits"] = {s: split_report(mm, cover, rows_, eps_, split_ == s)
                                  for s in splits_eval if (split_ == s).any() and s != "test"}
            res[tag]["vs_flat"] = {s: vs_flat(mm, rows_, eps_, split_ == s)
                                   for s in splits_eval if (split_ == s).any() and s != "test"}
    # ---- unprojection validation (scoring-only oracle reference = true zref - root z)
    p_or = predict(S, ref_true, "median", 1, 0.0)
    cov = S["count"] >= 1
    err = np.where(cov & np.isfinite(gt), p_or - gt, np.nan)
    # the hole field's open ground is never exactly flat (every sample has some ring cell > 2 cm; median max |gt| about
    # 2.9 cm), so: FLAT FRAMES = max |gt| < 3 cm (no pit in any ring); FLAT CELLS = covered cells with |gt| < 1 cm
    flat_s = np.nanmax(np.abs(gt), 1) < 0.03
    flat_c = cov & (np.abs(np.nan_to_num(gt, nan=1.0)) < 0.01)
    val = {}
    for s in splits_eval:
        if s == "test":
            continue
        ms = split_ == s
        e_all = err[ms][np.isfinite(err[ms])]
        e_flat = err[ms & flat_s][np.isfinite(err[ms & flat_s])]
        hz = (np.abs(gt) > HAZARD_M) & cov
        e_h = np.where(hz, p_or - gt, np.nan)[ms]
        e_h = e_h[np.isfinite(e_h)]
        g_h = gt[ms][hz[ms]]
        p_h = p_or[ms][hz[ms]]
        e_fc = (p_or - gt)[ms[:, None] & flat_c]
        val[s] = {"covered_cells": int(len(e_all)),
                  "flat_cells": int(len(e_fc)),
                  "median_err_flat_cells_m": float(np.median(e_fc)) if len(e_fc) else None,
                  "median_abs_err_flat_cells_m": float(np.median(np.abs(e_fc))) if len(e_fc) else None,
                  "p90_abs_err_flat_cells_m": float(np.percentile(np.abs(e_fc), 90)) if len(e_fc) else None,
                  "median_err_all_m": float(np.median(e_all)) if len(e_all) else None,
                  "median_abs_err_all_m": float(np.median(np.abs(e_all))) if len(e_all) else None,
                  "flat_samples": int((ms & flat_s).sum()),
                  "median_err_flat_m": float(np.median(e_flat)) if len(e_flat) else None,
                  "median_abs_err_flat_m": float(np.median(np.abs(e_flat))) if len(e_flat) else None,
                  "p90_abs_err_flat_m": float(np.percentile(np.abs(e_flat), 90)) if len(e_flat) else None,
                  "hazard_cells_covered": int(len(e_h)),
                  "hazard_cells_total": int(((np.abs(gt) > HAZARD_M) & ms[:, None]).sum()),
                  "median_abs_err_hazard_m": float(np.median(np.abs(e_h))) if len(e_h) else None,
                  "hazard_corr": float(np.corrcoef(p_h, g_h)[0, 1]) if len(e_h) > 2 else None,
                  "hazard_gt_median_m": float(np.median(g_h)) if len(g_h) else None,
                  "hazard_pred_median_m": float(np.median(p_h)) if len(p_h) else None}
        # oracle reference metric (decomposes the error into unprojection vs reference)
        mo = sample_metrics(p_or, gt)
        val[s]["oracle_ref_ring_mae"] = episode_summary(mo["ring_mae"][ms], rows_[ms], eps_[ms])["pooled"]
        val[s]["oracle_ref_hazard_mae"] = episode_summary(mo["hazard_mae"][ms], rows_[ms], eps_[ms])["pooled"]
        if oracle is not None:
            p_oe = predict(oracle, ref_true, "median", 1, 0.0)
            moe = sample_metrics(p_oe, gt)
            e2 = np.where((oracle["count"] >= 1) & np.isfinite(gt), p_oe - gt, np.nan)
            e2f = e2[ms & flat_s]
            e2f = e2f[np.isfinite(e2f)]
            val[s]["oracle_ext_ref_ring_mae"] = episode_summary(moe["ring_mae"][ms], rows_[ms], eps_[ms])["pooled"]
            val[s]["oracle_ext_ref_hazard_mae"] = episode_summary(moe["hazard_mae"][ms], rows_[ms], eps_[ms])["pooled"]
            val[s]["oracle_ext_median_abs_err_flat_m"] = float(np.median(np.abs(e2f))) if len(e2f) else None
    res["validation"] = val
    # ---- per-sample predictions (primary variant)
    pd_ = out / "pred"
    pd_.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pd_ / f"{rig}@{a.res}.npz", pred=np.where(S["count"] >= 1, pred, np.nan).astype(np.float16),
                        count=np.minimum(S["count"], 65535).astype(np.uint16), ref_median6=refs["median6"],
                        ref_low3=refs["low3"], row=rows_, episode=eps_, split=split_, t=D["t"], idx=D["idx"],
                        ring_mae=m["ring_mae"], hazard_mae=m["hazard_mae"], coverage=cover)
    print(f"[geom] {rig}@{a.res}: {N} samples, load {t_load:.0f} s, pass {t_pass:.0f} s", flush=True)
    return res


def fmt(x, scale=100.0, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * scale:.{nd}f}"


def markdown(report: dict, splits) -> str:
    L = ["# SEN0581 Phase C: non-learned geometric baseline (secondary analysis, LOG.md amendment)", "",
         f"Data `{report['data']}`, rows {', '.join(report['rows'])}, image {report['res']} px, splits "
         f"{', '.join(splits)}; written {report['written_utc']}.", "",
         "Per-episode MAE (cm), same definitions as `s81_recon_read.py`; pooled = row-balanced. Coverage = share of "
         "the 1356 ring cells with >= 1 point (%). PRIMARY variant = median of point heights per cell, reference = "
         "median FK footpad sole, n_min 1, no dead band (declared before any number). Cells without points predict 0.",
         ""]
    for s in splits:
        if s == "test":
            continue
        L += [f"## {s} split", "",
              "| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | "
              "hazard D vs flat [CI95] |", "|---|---|---|---|---|---|---|---|---|---|"]
        first = None
        for rig, r in report["rigs"].items():
            for tag in ("primary", "train_best_tau0", "train_best", "train_best_hazard"):
                if tag not in r or s not in r[tag]["splits"]:
                    continue
                if tag != "primary" and s == "train":
                    continue
                e = r[tag]["splits"][s]
                v = r[tag]["variant"]
                vs = f"{tag}: {v['stat']}/{v['ref']}/n{v['n_min']}/tau{v['tau']}"
                cf = r[tag].get("vs_flat", {}).get(s, {})
                dd = lambda c: (f"{fmt(c['D'])} [{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}]"  # noqa: E731
                                if c and c.get("D") is not None else "n/a")
                L.append(f"| {rig} | {vs} | {fmt(e['ring_mae']['pooled'])} | {fmt(e['feet_mae']['pooled'])} | "
                         f"{fmt(e['anchor_mae']['pooled'])} | {fmt(e['hazard_mae']['pooled'])} | "
                         f"{fmt(e['coverage']['pooled'], 100, 1)} | {e['ring_mae']['episodes']} | "
                         f"{dd(cf.get('ring_mae'))} | {dd(cf.get('hazard_mae'))} |")
                first = first or e
        if first:
            L.append(f"| flat prior | predict 0 | {fmt(first['flat_ring_mae']['pooled'])} | "
                     f"{fmt(first['flat_feet_mae']['pooled'])} | {fmt(first['flat_anchor_mae']['pooled'])} | "
                     f"{fmt(first['flat_hazard_mae']['pooled'])} | - | {first['ring_mae']['episodes']} | | |")
        L.append("")
    L += ["D = MAE(flat) - MAE(geometric), > 0 = geometric better; paired per-episode bootstrap (one net, no seed "
          "spread: NOT the pre-registered two-seed rule). train_best* variants are selected on TRAIN and shown on "
          "validation only.", ""]
    L += ["## Validation of the unprojection (oracle reference = true zref - root z; scoring only)", "",
          "Flat cells = covered cells with |gt| < 1 cm; flat frames = samples with max |gt| < 3 cm (no pit in any ring). "
          "cm.", "",
          "| rig | split | median err all covered | flat cells: median err / median abs / p90 abs | median abs err flat "
          "frames | p90 abs flat frames | hazard cells covered / total | hazard median abs err | hazard corr | ring MAE "
          "w/ oracle ref | + oracle D7 ext | flat-frame abs err oracle ext |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rig, r in report["rigs"].items():
        for s, v in r["validation"].items():
            L.append(f"| {rig} | {s} | {fmt(v['median_err_all_m'])} | {fmt(v['median_err_flat_cells_m'])} / "
                     f"{fmt(v['median_abs_err_flat_cells_m'])} / {fmt(v['p90_abs_err_flat_cells_m'])} | "
                     f"{fmt(v['median_abs_err_flat_m'])} | "
                     f"{fmt(v['p90_abs_err_flat_m'])} | {v['hazard_cells_covered']} / {v['hazard_cells_total']} | "
                     f"{fmt(v['median_abs_err_hazard_m'])} | {v['hazard_corr'] if v['hazard_corr'] is None else round(v['hazard_corr'], 3)} | "
                     f"{fmt(v['oracle_ref_ring_mae'])} | {fmt(v.get('oracle_ext_ref_ring_mae'))} | "
                     f"{fmt(v.get('oracle_ext_median_abs_err_flat_m'))} |")
    L += ["", "## Reference residual (FK sole reference - true zref, m; scoring only; the same for every rig)", "",
          "| rig | ref | split | median | mean | median abs | p90 abs |", "|---|---|---|---|---|---|---|"]
    for rig, r in report["rigs"].items():
        for rn, d in r["ref_residual_m"].items():
            for s, v in d.items():
                if s == "test":
                    continue
                L.append(f"| {rig} | {rn} | {s} | {v['median']:+.4f} | {v['mean']:+.4f} | {v['mad']:.4f} | {v['p90_abs']:.4f} |")
        break
    L += ["", "Other: " + "; ".join(f"{rig} valid px {r['valid_px_frac']:.3f}, self-hit share of valid "
                                    f"{r['self_hit_frac_of_valid']:.3f}" for rig, r in report["rigs"].items()), ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Phase C non-learned geometric baseline (secondary analysis).")
    ap.add_argument("--data", required=True, help="runs/<tag>")
    ap.add_argument("--rows", default=None, help="comma list (default: every complete row)")
    ap.add_argument("--rigs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=100, choices=(100, 50))
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--include-test", action="store_true",
                    help="ALSO compute the test split -> geom_test.json / summary_test.md only (never printed)")
    ap.add_argument("--cameras-json", default=str(HERE / "cameras" / "phaseC.json"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--self-margin", type=float, default=0.03)
    ap.add_argument("--self-dilate", type=int, default=None, help="px (default 2 at 100 px, 1 at 50 px)")
    ap.add_argument("--oracle", action="store_true", help="diagnostic: also unproject with the TRUE D7 draws")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac)
    import s81_recon_train as TR
    rows = None if a.rows is None else [r for r in a.rows.split(",") if r]
    row_dirs = TR.find_rows(Path(a.data), rows)
    splits = [s for s in a.splits.split(",") if s]
    if "test" in splits and not a.include_test:
        raise SystemExit("the test split needs --include-test (written to geom_test.json, never printed)")
    if a.include_test and "test" not in splits:
        splits.append("test")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot()
    rigs = [r for r in a.rigs.split(",") if r]
    report = {"tool": "s81_recon_geom.py", "written_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
              "data": a.data, "rows": [d.name for d in row_dirs], "res": a.res, "splits": splits,
              "primary": PRIMARY, "self_margin_m": a.self_margin, "self_dilate_px": a.self_dilate, "usd": str(UM.USD), "rigs": {}}
    for rig in rigs:
        report["rigs"][rig] = run_rig(rig, row_dirs, a, robot, Path(a.cameras_json), out, splits)
    if a.include_test:
        # the test numbers go to their own files and are NOT printed; the train/val files never contain them
        test_rep = {k: v for k, v in report.items() if k != "rigs"}
        test_rep["rigs"] = {rig: {"primary": {"variant": r["primary"]["variant"],
                                              "splits": {"test": r["primary"]["splits"].get("test")}}}
                            for rig, r in report["rigs"].items()}
        (out / "geom_test.json").write_text(json.dumps(test_rep, indent=1, default=str))
        for r in report["rigs"].values():
            r["primary"]["splits"].pop("test", None)
            for d in r["ref_residual_m"].values():
                d.pop("test", None)
        print(f"[geom] test-split metrics written to {out / 'geom_test.json'} (not printed)", flush=True)
    splits_shown = [s for s in splits if s != "test"]
    (out / "geom_read.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "validation.json").write_text(json.dumps({rig: {"validation": r["validation"],
                                                           "ref_residual_m": r["ref_residual_m"],
                                                           "camera_check": r["camera_check"]}
                                                     for rig, r in report["rigs"].items()}, indent=1, default=str))
    md = markdown(report, splits_shown)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
