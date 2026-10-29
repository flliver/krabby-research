"""PROBE S (re-plan): blocker incentive geometry for a redesigned blocked-path slack (synthesis option B1).

CPU only, read-only on the eval rows. Replays candidate blocked-path predicates on the eval rows' raw root paths,
headings, applied commands and the site_rec layers dumps, and compares them with today's predicate
(``site_task_math.blocked_probe_points`` / ``blocked_from_kinds``).

Candidate predicate (all variants), body-yaw frame, c = unit planar command, n = its left normal, phi = atan2(c):
  planar P_raw = |cmd_xy| >= 0.05 and some blocker-kind cell lies in the corridor
                 a = p.c in [h_chassis(c), r_K(phi) + DIL + lead],  |p.n| <= w
                 h_chassis(c) = 0.3556 |c_x| + 0.6096 |c_y|   (chassis rectangle's support along c)
                 r_K(phi)     = knee ellipse (KX, KY) radius along phi (tibia-origin p99 extents, measured below)
  latch   L_t  = P_raw_t or (L_{t-1} and same hold and |cmd_xy| >= 0.05 and a blocker cell within R_rel of the root),
                 R_rel = KR + DIL + lead (knee radial max + dilation + lead)
  yaw twin Y_t = |cmd_wz| >= 0.05 and a blocker cell within R_y = KR + DIL + yaw_margin of the root
  P = L | Y.
Today's predicate (G0) is the product function, unlatched, planar only.

Writes ../probe_slack.json. Run:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour <venv>/python probe_slack.py

PRODUCT MODE (PLAN_rev1 C3; ``--product``, or :func:`use_product` from probe_graded / probe_stand / readout.py):
:data:`predicate` becomes :func:`product_predicate`, whose raw / active / yaw come from
``site_task_math.corridor_flags`` (the function the env term calls), the latch from ``latch_sequence`` (``latch_update``
scanned from a cleared latch, a new hold at every ``segment_id`` change), the in-reach test from
``blocker_distance_field`` (the product's nearest-blocker field, not scipy's EDT) and the yaw / latched-only trigger
discs from ``disc_points``; the knee extents are the product's constants (``KNEE_AX_M`` / ``KNEE_AY_M`` / ``KNEE_R_M``,
probe S's p99 at full precision) instead of a re-measurement. The scan containment read-outs (trig / ray) keep this
probe's arithmetic on the product's own sample points. Only the variants the product expresses run (GB, and GA through
the half-width knob); the output is ``../probe_slack_product.json`` with every numeric leaf compared with
``probe_slack.json`` (C3: within +-0.005), T4 through the product's nearest-cell direction, and the distance field's
agreement with the EDT. The default run (no flag) is unchanged and still writes ``../probe_slack.json``.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPLAN = HERE.parent
CAMP = HERE.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
import attribution as AT  # noqa: E402

stm = AT.site_task_math()
sr = AT.site_raster()
OL = AT.obs_layout()

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
BLOCKER_STAMPS = {
    "pilot_es1": ROWS / "SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29",
    "tstar_es1": ROWS / "SITE6_tstar/site_blockers__omni/seed001/2026-10-29_05-14-56",
    "tstar_es2": ROWS / "SITE6_tstar/site_blockers__omni/seed002/2026-10-29_05-20-42",
}
FP_STAMPS = {
    "straddle_es1": ROWS / "SITE6_tstar/site_straddle__omni/seed001/2026-10-29_04-48-45",
    "straddle_es2": ROWS / "SITE6_tstar/site_straddle__omni/seed002/2026-10-29_04-53-28",
    "ledge_up_es1": ROWS / "SITE6_tstar/site_ledge_up__omni/seed001/2026-10-29_04-22-57",
    "ledge_up_es2": ROWS / "SITE6_tstar/site_ledge_up__omni/seed002/2026-10-29_04-27-11",
    "terraces_es1": ROWS / "SITE6_tstar/site_terraces__omni/seed001/2026-10-29_04-31-21",
    "terraces_es2": ROWS / "SITE6_tstar/site_terraces__omni/seed002/2026-10-29_04-36-02",
    "snags_es1": ROWS / "SITE6_tstar/site_snags__omni/seed001/2026-10-29_04-40-41",
    "snags_es2": ROWS / "SITE6_tstar/site_snags__omni/seed002/2026-10-29_04-44-44",
    # field_hard: T*'s own rows have no layers dump; SITE6_nrec is the recorder-on replica of T* es1 (checked below).
    "field_hard_es1_nrec": ROWS / "SITE6_nrec/field_hard__omni/seed001/2026-10-29_03-58-38",
}
FIELD_HARD_TSTAR_ES1 = ROWS / "SITE6_tstar/field_hard__omni/seed001/2026-10-29_03-46-49"

CRASH_N = 50.0
MIN_SPEED = 0.05
MIN_WZ = 0.05
DIL = AT.BLOCKER_DILATE_PX * 0.08          # 0.16 m: the crash test's "near" band
CH_HX, CH_HY = 0.5 * 0.7112, 0.5 * 1.2192   # chassis half extents (site_task_math.CHASSIS_SIZE_M)
GRID = 0.08                                 # corridor / disc sample pitch (= raster hs)
V1 = (-1.2, 1.2, -1.7, 1.6)                 # obs_layout v1 scan rectangle (x_min, x_max, y_min, y_max)
V2 = (-1.65, 1.65, -2.25, 2.25)
W_TRACK, STD, W_L1 = 1.25, 0.2, -2.0        # pilot env.yaml:1548-1553, :2605
W_ANG, STD_ANG, W_FACE = 1.0, 0.5, 0.2      # pilot env.yaml:1554-1559 (track_ang_vel_z_exp), :2254-2282 (facing)
H_THR = (0.3, 0.5, 0.6)                     # height-shadow thresholds (m above the feet's median terrain z)

# knee (tibia-origin) extents: filled by measure_knee() from the three blocker rows
KNEE = {}


def variants():
    kx, ky, kr = KNEE["kx"], KNEE["ky"], KNEE["kr"]
    return {
        "GA_w1.2_lead0.5": dict(w=("fixed", 1.2), lead=0.5, yaw_margin=0.15),
        "GB_w1.4_lead0.5": dict(w=("fixed", 1.4), lead=0.5, yaw_margin=0.15),
        "GC_swept_lead0.5": dict(w=("swept", DIL), lead=0.5, yaw_margin=0.15),
        "GD_w1.4_lead0.9": dict(w=("fixed", 1.4), lead=0.9, yaw_margin=0.15),
    }


# ------------------------------------------------------------------------------------------------ raster
class Ras:
    """kind / height lookups on a layers dump (site or field); kind is all-ground on a field dump."""

    def __init__(self, path: Path):
        d = sr.load_layers_dump(path)
        self.d = d
        self.frame = d["frame"]
        self.origins = np.asarray(d["terrain_origins"], np.float64)
        self.hf = np.asarray(d["height_field"], np.float64) * d["vs"]
        self.site = d["site"]
        self.kind = np.asarray(d["kind"]) if self.site else np.zeros(self.hf.shape, np.int8)
        self.blk = np.isin(self.kind, (7, 8))
        from scipy import ndimage
        self.dist_blk = (ndimage.distance_transform_edt(~self.blk) * d["hs"]) if self.blk.any() else np.full(
            self.blk.shape, np.inf)
        self.near = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(self.kind), px=AT.BLOCKER_DILATE_PX).numpy(),
                               bool)

    def px(self, x, y):
        gx, gy, on = sr.world_pixel(torch.as_tensor(np.asarray(x, np.float64)),
                                    torch.as_tensor(np.asarray(y, np.float64)), self.frame, self.origins)
        gx = gx.clamp(0, self.hf.shape[0] - 1).numpy()
        gy = gy.clamp(0, self.hf.shape[1] - 1).numpy()
        return gx, gy, on.numpy()

    def at(self, arr, x, y, off):
        gx, gy, on = self.px(x, y)
        return np.where(on, arr[gx, gy], off)


# ------------------------------------------------------------------------------------------------ geometry
def knee_r(phi, kx, ky):
    c, s = np.cos(phi), np.sin(phi)
    return 1.0 / np.sqrt(c * c / kx ** 2 + s * s / ky ** 2)


def corridor_local(cmd_xy, v):
    """Body-frame corridor samples (n, P, 2) and the (a, b) bounds per step. Unit grid mapped per step."""
    kx, ky = KNEE["kx"], KNEE["ky"]
    sp = np.linalg.norm(cmd_xy, axis=1)
    c = np.where(sp[:, None] > 1e-9, cmd_xy / np.maximum(sp, 1e-9)[:, None], np.array([1.0, 0.0]))
    nrm = np.stack([-c[:, 1], c[:, 0]], -1)
    phi = np.arctan2(c[:, 1], c[:, 0])
    a0 = CH_HX * np.abs(c[:, 0]) + CH_HY * np.abs(c[:, 1])
    a1 = knee_r(phi, kx, ky) + DIL + v["lead"]
    if v["w"][0] == "fixed":
        w = np.full_like(phi, v["w"][1])
    else:
        w = knee_r(phi + 0.5 * math.pi, kx, ky) + v["w"][1]
    na = int(math.ceil((ky + DIL + 0.9 - CH_HX) / GRID)) + 1
    nb = int(math.ceil(2 * max(1.4, ky + DIL) / GRID)) + 1
    u = np.linspace(0.0, 1.0, na)
    vv = np.linspace(-1.0, 1.0, nb)
    U, VV = np.meshgrid(u, vv, indexing="ij")
    U, VV = U.reshape(-1), VV.reshape(-1)
    a = a0[:, None] + U[None] * (a1 - a0)[:, None]
    b = VV[None] * w[:, None]
    pts = a[..., None] * c[:, None, :] + b[..., None] * nrm[:, None, :]
    return pts, c, nrm, a0, a1, w


def disc_local(radius):
    r = np.arange(-radius, radius + 1e-9, GRID)
    X, Y = np.meshgrid(r, r, indexing="ij")
    m = np.hypot(X, Y) <= radius
    return np.stack([X[m], Y[m]], -1)


def to_world(pl, root, hd):
    c, s = np.cos(hd)[:, None], np.sin(hd)[:, None]
    if pl.ndim == 2:
        pl = np.broadcast_to(pl[None], (len(hd),) + pl.shape)
    return np.stack([c * pl[..., 0] - s * pl[..., 1] + root[:, None, 0],
                     s * pl[..., 0] + c * pl[..., 1] + root[:, None, 1]], -1)


def in_rect(pl, rect):
    return (pl[..., 0] >= rect[0]) & (pl[..., 0] <= rect[1]) & (pl[..., 1] >= rect[2]) & (pl[..., 1] <= rect[3])


def latch(raw, active, seg, inreach):
    out = np.zeros_like(raw)
    prev = False
    for t in range(len(raw)):
        cont = prev and active[t] and inreach[t] and t > 0 and seg[t] == seg[t - 1]
        prev = bool(raw[t] or cont)
        out[t] = prev
    return out


def today_blocked(R, root, hd, cmd_xy):
    pp, act = stm.blocked_probe_points(torch.as_tensor(root, dtype=torch.float64),
                                       torch.as_tensor(hd, dtype=torch.float64),
                                       torch.as_tensor(cmd_xy, dtype=torch.float64))
    pp = pp.numpy()
    pk = R.at(R.kind, pp[..., 0], pp[..., 1], 0)
    hit = np.isin(pk, (7, 8)) & act.numpy()[:, None]
    return hit.any(1), pp, hit


# ------------------------------------------------------------------------------------------------ per episode
def episode_arrays(stamp, ep, crash):
    n, ei = ep["n_steps"], ep["env_index"]
    with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
        cmd = z["cmd_applied"][:n].astype(np.float64)
        vb = z["root_lin_vel_b"][:n].astype(np.float64)
        wb = z["root_ang_vel_b"][:n, 2].astype(np.float64)
        he = z["heading_err"][:n].astype(np.float64)
        tz = z["terrain_z"][:n].astype(np.float64)
        seg = z["segment_id"][:n].astype(int)
    root = ep["root_pos_w"][:n, :2].astype(np.float64)
    if crash is not None:
        hd = crash["heading"][:n, ei].astype(np.float64)
    else:
        hd = AT.quat_yaw(ep["root_quat_w"][:n])
    return dict(n=n, ei=ei, cmd=cmd, vb=vb, wb=wb, he=he, tz=tz, seg=seg, root=root, hd=hd)


def crash_bodysteps(ep, R, crash, n):
    """(n, B) official crash body-steps (attribution.crash_steps per body), before the fall window."""
    ei = ep["env_index"]
    names = [str(s) for s in crash["body_names"]]
    xy = crash["xy"][:n, ei].astype(np.float64)
    f = crash["f_xy"][:n, ei].astype(np.float64)
    hd = crash["heading"][:n, ei].astype(np.float64)
    near = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
    ci = names.index("body")
    pts = stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                             torch.as_tensor(hd, dtype=torch.float32)).numpy()
    near[:, ci] = R.at(R.near, pts[..., 0], pts[..., 1], False).astype(bool).any(1)
    hit = near & (f > CRASH_N)
    a = AT.fall_window(ep)[0] if AT.is_fall(ep) else n
    hit[a:] = False
    return hit


def planar(c, v):
    e = np.linalg.norm(c - v, axis=-1)
    return W_TRACK * np.exp(-(e * e) / (STD * STD)) + W_L1 * e


def yawval(cwz, w, err):
    return W_ANG * np.exp(-((cwz - w) ** 2) / (STD_ANG ** 2)) + W_FACE * np.exp(-np.abs(err))


def predicate(R, A, v, shadow_h=None, floor=None):
    """Candidate predicate on one episode. Returns dict of per-step arrays (+ trigger geometry stats)."""
    n = A["n"]
    cmd_xy, wz = A["cmd"][:, :2], A["cmd"][:, 2]
    active = np.linalg.norm(cmd_xy, axis=1) >= MIN_SPEED
    yact = np.abs(wz) >= MIN_WZ
    kr = KNEE["kr"]
    r_rel = kr + DIL + v["lead"]
    r_y = kr + DIL + v["yaw_margin"]
    out = {k: np.zeros(n, bool) for k in ("raw", "lat", "yaw", "trig_v1", "trig_v2", "ray_v1", "ray_v2")}
    sh = {h: np.zeros(n, bool) for h in (shadow_h or ())}
    disc_y = disc_local(r_y)
    disc_rel = disc_local(r_rel)
    rays = {k: OL.scan_grid_points(k) for k in ("v1", "v2")}
    CH = 800
    for s0 in range(0, n, CH):
        sl = slice(s0, min(n, s0 + CH))
        root, hd = A["root"][sl], A["hd"][sl]
        pl, c, nrm, a0, a1, w = corridor_local(cmd_xy[sl], v)
        pw = to_world(pl, root, hd)
        k = R.at(R.kind, pw[..., 0], pw[..., 1], 0)
        hitc = np.isin(k, (7, 8)) & active[sl, None]
        out["raw"][sl] = hitc.any(1)
        dy = to_world(disc_y, root, hd)
        ky_ = R.at(R.kind, dy[..., 0], dy[..., 1], 0)
        hity = np.isin(ky_, (7, 8)) & yact[sl, None]
        out["yaw"][sl] = hity.any(1)
        if shadow_h:
            fl = floor[sl][:, None]
            hc = R.at(R.hf, pw[..., 0], pw[..., 1], 0.0) - fl
            hy = R.at(R.hf, dy[..., 0], dy[..., 1], 0.0) - fl
            for h in shadow_h:
                sh[h][sl] = ((hc >= h) & active[sl, None]).any(1) | ((hy >= h) & yact[sl, None]).any(1)
        # trigger cells inside the scan rectangles (body frame)
        dl = np.broadcast_to(disc_y[None], (len(hd),) + disc_y.shape)
        out["trig_v1"][sl] = (hitc & in_rect(pl, V1)).any(1) | (hity & in_rect(dl, V1)).any(1)
        out["trig_v2"][sl] = (hitc & in_rect(pl, V2)).any(1) | (hity & in_rect(dl, V2)).any(1)
        # rays on a trigger cell: ray inside the corridor (planar) or the yaw disc, and on a blocker cell
        for key in ("v1", "v2"):
            rl = rays[key]
            rw = to_world(rl, root, hd)
            rk = np.isin(R.at(R.kind, rw[..., 0], rw[..., 1], 0), (7, 8))
            ra = rl[None, :, 0] * c[:, None, 0] + rl[None, :, 1] * c[:, None, 1]
            rb = rl[None, :, 0] * nrm[:, None, 0] + rl[None, :, 1] * nrm[:, None, 1]
            inc = (ra >= a0[:, None]) & (ra <= a1[:, None]) & (np.abs(rb) <= w[:, None]) & active[sl, None]
            iny = (np.hypot(rl[:, 0], rl[:, 1])[None] <= r_y) & yact[sl, None]
            out[f"ray_{key}"][sl] = (rk & (inc | iny)).any(1)
    inreach = R.at(R.dist_blk, A["root"][:, 0], A["root"][:, 1], np.inf) <= r_rel
    out["lat"] = latch(out["raw"], active, A["seg"], inreach)
    out["P"] = out["lat"] | out["yaw"]
    # latched-only steps: trigger = blocker cells within R_rel (scan-rect containment of those cells)
    lo = out["lat"] & ~out["raw"]
    if lo.any():
        idx = np.where(lo)[0]
        dw = to_world(disc_rel, A["root"][idx], A["hd"][idx])
        kk = np.isin(R.at(R.kind, dw[..., 0], dw[..., 1], 0), (7, 8))
        dl = np.broadcast_to(disc_rel[None], (len(idx),) + disc_rel.shape)
        out["trig_v1"][idx] |= (kk & in_rect(dl, V1)).any(1)
        out["trig_v2"][idx] |= (kk & in_rect(dl, V2)).any(1)
        for key in ("v1", "v2"):
            rl = rays[key]
            rw = to_world(rl, A["root"][idx], A["hd"][idx])
            rk = np.isin(R.at(R.kind, rw[..., 0], rw[..., 1], 0), (7, 8))
            out[f"ray_{key}"][idx] |= (rk & (np.hypot(rl[:, 0], rl[:, 1])[None] <= r_rel)).any(1)
    out["active"], out["yact"] = active, yact
    out["shadow"] = sh
    return out


# ------------------------------------------------------------------------------------------------ product mode (C3)
#: The product's own figures for the PRODUCT MODE comparison: the distance field's worst |field - EDT| (m) and its
#: in-reach decision mismatches (pixels), over every raster the product predicate read.
FIELD_CHECK = {}
PRODUCT_VARIANTS = ("GB_w1.4_lead0.5", "GA_w1.2_lead0.5")


def product_field(R):
    """``(dist_m, off_x, off_y)`` of ``stm.blocker_distance_field`` on the raster (cached on ``R``; float64 / int16),
    with its agreement with this probe's scipy EDT recorded in :data:`FIELD_CHECK`."""
    f = getattr(R, "_product_field", None)
    if f is None:
        d, ox, oy = stm.blocker_distance_field(torch.as_tensor(R.kind), R.d["hs"])
        f = (d.numpy().astype(np.float64), ox.numpy(), oy.numpy())
        R._product_field = f
        fin = np.isfinite(f[0])
        FIELD_CHECK["in_reach_pixel_mismatch"] = FIELD_CHECK.get("in_reach_pixel_mismatch", 0) + int(
            ((f[0] <= stm.LATCH_RADIUS_M) != (R.dist_blk <= stm.LATCH_RADIUS_M)).sum())
        FIELD_CHECK["max_abs_dist_diff_m"] = max(FIELD_CHECK.get("max_abs_dist_diff_m", 0.0), float(
            np.abs(f[0][fin] - R.dist_blk[fin]).max()) if fin.any() else 0.0)
    return f


def product_predicate(R, A, v, shadow_h=None, floor=None):
    """:func:`predicate` through the PRODUCT functions (module docstring, PRODUCT MODE): same keys, same scan
    read-outs. Only a fixed half-width with the product's lead and yaw margin is expressible (GB, GA)."""
    if v["w"][0] != "fixed" or v["lead"] != stm.CORRIDOR_LEAD_M or v["yaw_margin"] != stm.YAW_MARGIN_M:
        raise ValueError(f"the product predicate takes a fixed half-width, lead {stm.CORRIDOR_LEAD_M} and yaw margin "
                         f"{stm.YAW_MARGIN_M}; got {v}")
    halfw = v["w"][1]
    n = A["n"]
    cmd = A["cmd"]
    out = {k: np.zeros(n, bool) for k in ("raw", "yaw", "trig_v1", "trig_v2", "ray_v1", "ray_v2")}
    sh = {h: np.zeros(n, bool) for h in (shadow_h or ())}
    active_all = np.zeros(n, bool)
    disc_y = stm.disc_points(stm.YAW_RADIUS_M, dtype=torch.float64).numpy()
    disc_rel = stm.disc_points(stm.LATCH_RADIUS_M, dtype=torch.float64).numpy()
    rays = {k: OL.scan_grid_points(k) for k in ("v1", "v2")}
    yact = np.abs(cmd[:, 2]) >= stm.YAW_MIN_RATE

    def kind_at(x, y):
        return torch.as_tensor(R.at(R.kind, x.numpy(), y.numpy(), 0))

    CH = 800
    for s0 in range(0, n, CH):
        sl = slice(s0, min(n, s0 + CH))
        root, hd = A["root"][sl], A["hd"][sl]
        c_t = torch.as_tensor(cmd[sl])
        raw, active, yaw = stm.corridor_flags(kind_at, torch.as_tensor(root), torch.as_tensor(hd), c_t, halfw=halfw,
                                              lead=v["lead"])
        raw, active, yaw = raw.numpy(), active.numpy(), yaw.numpy()
        out["raw"][sl], out["yaw"][sl], active_all[sl] = raw, yaw, active
        pl = stm.corridor_points(c_t[:, :2], halfw=halfw, lead=v["lead"])[0].numpy()     # the product's samples
        pw = to_world(pl, root, hd)
        hitc = np.isin(R.at(R.kind, pw[..., 0], pw[..., 1], 0), (7, 8)) & active[:, None]
        dy = to_world(disc_y, root, hd)
        hity = np.isin(R.at(R.kind, dy[..., 0], dy[..., 1], 0), (7, 8)) & yact[sl, None]
        if not (np.array_equal(hitc.any(1), raw) and np.array_equal(hity.any(1), yaw)):
            raise AssertionError("product samples disagree with corridor_flags")       # the read-outs share its points
        if shadow_h:
            fl = floor[sl][:, None]
            hc = R.at(R.hf, pw[..., 0], pw[..., 1], 0.0) - fl
            hy = R.at(R.hf, dy[..., 0], dy[..., 1], 0.0) - fl
            for h in shadow_h:
                sh[h][sl] = ((hc >= h) & active[:, None]).any(1) | ((hy >= h) & yact[sl, None]).any(1)
        dl = np.broadcast_to(disc_y[None], (len(hd),) + disc_y.shape)
        out["trig_v1"][sl] = (hitc & in_rect(pl, V1)).any(1) | (hity & in_rect(dl, V1)).any(1)
        out["trig_v2"][sl] = (hitc & in_rect(pl, V2)).any(1) | (hity & in_rect(dl, V2)).any(1)
        _p, c, nrm, a0, a1, w = corridor_local(cmd[sl, :2], v)          # this probe's ray-in-corridor bounds
        for key in ("v1", "v2"):
            rl = rays[key]
            rw = to_world(rl, root, hd)
            rk = np.isin(R.at(R.kind, rw[..., 0], rw[..., 1], 0), (7, 8))
            ra = rl[None, :, 0] * c[:, None, 0] + rl[None, :, 1] * c[:, None, 1]
            rb = rl[None, :, 0] * nrm[:, None, 0] + rl[None, :, 1] * nrm[:, None, 1]
            inc = (ra >= a0[:, None]) & (ra <= a1[:, None]) & (np.abs(rb) <= w[:, None]) & active[:, None]
            iny = (np.hypot(rl[:, 0], rl[:, 1])[None] <= stm.YAW_RADIUS_M) & yact[sl, None]
            out[f"ray_{key}"][sl] = (rk & (inc | iny)).any(1)
    dist = product_field(R)[0]
    inreach = R.at(dist, A["root"][:, 0], A["root"][:, 1], np.inf) <= stm.LATCH_RADIUS_M
    out["lat"] = stm.latch_sequence(torch.as_tensor(out["raw"]), torch.as_tensor(active_all), torch.as_tensor(inreach),
                                    stm.hold_starts(torch.as_tensor(A["seg"]))).numpy()
    out["P"] = out["lat"] | out["yaw"]
    lo = out["lat"] & ~out["raw"]
    if lo.any():
        idx = np.where(lo)[0]
        dw = to_world(disc_rel, A["root"][idx], A["hd"][idx])
        kk = np.isin(R.at(R.kind, dw[..., 0], dw[..., 1], 0), (7, 8))
        dl = np.broadcast_to(disc_rel[None], (len(idx),) + disc_rel.shape)
        out["trig_v1"][idx] |= (kk & in_rect(dl, V1)).any(1)
        out["trig_v2"][idx] |= (kk & in_rect(dl, V2)).any(1)
        for key in ("v1", "v2"):
            rl = rays[key]
            rw = to_world(rl, A["root"][idx], A["hd"][idx])
            rk = np.isin(R.at(R.kind, rw[..., 0], rw[..., 1], 0), (7, 8))
            out[f"ray_{key}"][idx] |= (rk & (np.hypot(rl[:, 0], rl[:, 1])[None] <= stm.LATCH_RADIUS_M)).any(1)
    out["active"], out["yact"] = active_all, yact
    out["shadow"] = sh
    return out


def product_knee() -> dict:
    """The product's knee extents (``site_task_math`` constants) in :data:`KNEE`'s keys."""
    return {"kx": stm.KNEE_AX_M, "ky": stm.KNEE_AY_M, "kr": stm.KNEE_R_M}


def use_product() -> None:
    """Switch this module to PRODUCT MODE (module docstring): :data:`predicate` -> :func:`product_predicate` and the
    knee extents -> the product's (``measure_knee`` then sets them too, so a caller's re-measure cannot drift)."""
    global predicate, measure_knee
    predicate = product_predicate
    measure_knee = lambda: KNEE.update(product_knee())  # noqa: E731
    KNEE.update(product_knee())


def t4_product(R, A, crash, ep, pr):
    """``(denominator, TRUE)`` step counts of T4 on one episode through the product: moving command, a non-foot link
    within the crash recorder's 2-px near mask of a blocker, and the command pointing at the nearest blocker cell
    (``stm.points_at_blocker`` with ``blocker_distance_field``'s offset at the root); TRUE = GB's ``P``."""
    n = A["n"]
    ei = ep["env_index"]
    names = [str(s) for s in crash["body_names"]]
    xy = crash["xy"][:n, ei].astype(np.float64)
    near = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
    ci = names.index("body")
    pts = stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                             torch.as_tensor(A["hd"], dtype=torch.float32)).numpy()
    near[:, ci] = R.at(R.near, pts[..., 0], pts[..., 1], False).astype(bool).any(1)
    _d, ox, oy = product_field(R)
    to = np.stack([R.at(ox, A["root"][:, 0], A["root"][:, 1], 0), R.at(oy, A["root"][:, 0], A["root"][:, 1], 0)],
                  -1).astype(np.float64) * R.d["hs"]
    at = stm.points_at_blocker(torch.as_tensor(A["cmd"][:, :2]), torch.as_tensor(A["hd"]), torch.as_tensor(to)).numpy()
    m4 = (np.linalg.norm(A["cmd"][:, :2], axis=1) >= MIN_SPEED) & near.any(1) & at
    return int(m4.sum()), int((m4 & pr["P"]).sum())


def numeric_leaves(d, prefix=""):
    """``{path: float}`` of every int / float leaf (bools and None skipped)."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(numeric_leaves(v, f"{prefix}/{k}"))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix] = float(d)
    return out


def leaf_compare(mine, ref, tol=0.005) -> dict:
    """Every numeric leaf both trees hold (finite in both): the worst |difference| and the leaves beyond ``tol``.
    Counts (step / body-step / episode numbers) are compared like shares, so a count off by one shows here."""
    a, b = numeric_leaves(mine), numeric_leaves(ref)
    rows = [(k, a[k], b[k], abs(a[k] - b[k])) for k in sorted(set(a) & set(b))
            if np.isfinite(a[k]) and np.isfinite(b[k])]
    return {"leaves": len(rows), "max_abs_diff": max((r[3] for r in rows), default=0.0),
            "over_tol": [{"key": k, "product": x, "reference": y, "abs_diff": d} for k, x, y, d in rows if d > tol],
            "tol": tol}


# ------------------------------------------------------------------------------------------------ helpers
def q(v, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs}}


def measure_knee():
    xs, ys, rs = [], [], []
    for stamp in BLOCKER_STAMPS.values():
        eps = AT.load_episodes(stamp)
        cr = AT.load_crash(stamp / "site_rec")
        names = [str(s) for s in cr["body_names"]]
        ti = [i for i, nm in enumerate(names) if nm.endswith("Tibia")]
        for ep in eps:
            n, ei = ep["n_steps"], ep["env_index"]
            if n <= 1:
                continue
            xy = cr["xy"][:n:5, ei][:, ti].astype(np.float64)
            hd = cr["heading"][:n:5, ei].astype(np.float64)
            root = ep["root_pos_w"][:n:5, :2].astype(np.float64)
            d = xy - root[:, None]
            c, s = np.cos(-hd)[:, None], np.sin(-hd)[:, None]
            bx, by = c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]
            xs.append(np.abs(bx).ravel())
            ys.append(np.abs(by).ravel())
            rs.append(np.hypot(bx, by).ravel())
    xs, ys, rs = np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)
    KNEE.update(kx=float(np.quantile(xs, 0.99)), ky=float(np.quantile(ys, 0.99)), kr=float(np.quantile(rs, 0.99)),
                kx_max=float(xs.max()), ky_max=float(ys.max()), kr_max=float(rs.max()), n=int(xs.size))


# ------------------------------------------------------------------------------------------------ blocker rows
def blocker_row(label, stamp, V):
    rm = json.loads((stamp / "run_meta.json").read_text())
    holds = rm["hold_labels"]
    turn_ids = {i for i, h in enumerate(holds) if h.startswith("turn")}
    eps = AT.load_episodes(stamp)
    R = Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    AT.attach_crash(eps, crash)
    off = AT.crash_attribution(eps, AT.Raster.from_dump(stamp / "site_rec" / "layers.npz"), CRASH_N)["per_episode"]
    acc = {name: {"bs_total": 0, "bs_true": 0, "bs_moving": 0, "bs_moving_true": 0, "bs_turn": 0, "bs_turn_true": 0,
                  "bs_planar_true": 0, "bs_yaw_true": 0,
                  "P_steps": 0, "trig_v1": 0, "trig_v2": 0, "ray_v1": 0, "ray_v2": 0,
                  "first_n": 0, "first_true": 0, "lead_s": [], "lead_m": [], "first_moving_n": 0, "first_moving_true": 0,
                  "first_turn_n": 0, "first_turn_true": 0,
                  "onsets": 0, "onsets_tp": 0, "live_steps": 0, "mov_steps": 0, "mov_true": 0,
                  "turn_steps": 0, "turn_true": 0, "noncrash_ep_steps": 0, "noncrash_ep_true": 0,
                  "band": {}, "pay": {k: [] for k in ("push", "stop", "nb", "blocked")},
                  "pay_turn": {k: [] for k in ("push", "stop", "nb", "blocked")},
                  "pre": {k: [] for k in ("cont", "stop")}} for name in ["G0_today"] + list(V)}
    bands = [(0.0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4)]
    n_live = 0
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        n_live += 1
        A = episode_arrays(stamp, ep, crash)
        hit = crash_bodysteps(ep, R, crash, n)
        st = hit.any(1)
        assert bool(st.any()) == bool(off[A["ei"]]["crash"]), (label, A["ei"])
        nb = hit.sum(1)
        tt = np.where(nb > 0)[0]
        turn = np.isin(A["seg"], list(turn_ids))
        rd = R.at(R.dist_blk, A["root"][:, 0], A["root"][:, 1], np.inf)
        closing = np.zeros(n, bool)
        closing[25:] = (rd[25:] - rd[:-25]) < -0.02
        preds = {}
        b0, _pp, _h = today_blocked(R, A["root"], A["hd"], A["cmd"][:, :2])
        preds["G0_today"] = {"P": b0, "lat": b0, "yaw": np.zeros(n, bool), "raw": b0,
                             "active": np.linalg.norm(A["cmd"][:, :2], axis=1) >= MIN_SPEED}
        # today's trigger-in-scan for reference (probe points inside rects)
        for name, v in V.items():
            preds[name] = predicate(R, A, v)
        t_first = int(np.argmax(st)) if st.any() else None
        for name, pr in preds.items():
            a = acc[name]
            P = pr["P"]
            a["live_steps"] += n
            mv = pr["active"]
            a["mov_steps"] += int(mv.sum())
            a["mov_true"] += int((mv & P).sum())
            a["turn_steps"] += int(turn.sum())
            a["turn_true"] += int((turn & P).sum())
            if not st.any():
                a["noncrash_ep_steps"] += n
                a["noncrash_ep_true"] += int(P.sum())
            # (a) body-steps
            w_ = nb[tt]
            a["bs_total"] += int(w_.sum())
            a["bs_true"] += int((w_ * P[tt]).sum())
            a["bs_planar_true"] += int((w_ * pr["lat"][tt]).sum())
            a["bs_yaw_true"] += int((w_ * pr["yaw"][tt]).sum())
            m_mv = mv[tt]
            a["bs_moving"] += int(w_[m_mv].sum())
            a["bs_moving_true"] += int((w_ * P[tt])[m_mv].sum())
            m_tn = turn[tt]
            a["bs_turn"] += int(w_[m_tn].sum())
            a["bs_turn_true"] += int((w_ * P[tt])[m_tn].sum())
            # (b) scan
            if name != "G0_today":
                a["P_steps"] += int(P.sum())
                for k in ("trig_v1", "trig_v2", "ray_v1", "ray_v2"):
                    a[k] += int((pr[k] & P).sum())
            # (c) lead
            if t_first is not None:
                a["first_n"] += 1
                if turn[t_first]:
                    a["first_turn_n"] += 1
                elif mv[t_first]:
                    a["first_moving_n"] += 1
                if P[t_first]:
                    a["first_true"] += 1
                    if turn[t_first]:
                        a["first_turn_true"] += 1
                    elif mv[t_first]:
                        a["first_moving_true"] += 1
                    on = t_first
                    while on > 0 and P[on - 1]:
                        on -= 1
                    a["lead_s"].append((t_first - on) * ep["dt"])
                    a["lead_m"].append(float(np.linalg.norm(np.diff(A["root"][on:t_first + 1], axis=0), axis=1).sum()))
                else:
                    a["lead_s"].append(np.nan)
                    a["lead_m"].append(np.nan)
            # precision: rising edges followed by a crash step before the hold ends
            rise = np.where(P & ~np.r_[False, P[:-1]])[0]
            for r0 in rise:
                sg = A["seg"][r0]
                end = r0
                while end < n and A["seg"][end] == sg:
                    end += 1
                a["onsets"] += 1
                a["onsets_tp"] += int(st[r0:end].any())
            # closing bands
            for lo, hi in bands:
                m = closing & mv & (rd >= lo) & (rd < hi)
                bk = f"{lo}-{hi}"
                a["band"].setdefault(bk, [0, 0])
                a["band"][bk][0] += int(m.sum())
                a["band"][bk][1] += int((m & pr["lat"]).sum())
            # (e) payoff at crash steps (moving cmd): planar terms + blocker term; slack zeroes the planar target
            if tt.size:
                c = A["cmd"][tt, :2]
                vv = A["vb"][tt, :2]
                bl = pr["lat"][tt]
                ceff = np.where(bl[:, None], 0.0, c)
                mm = mv[tt]
                a["pay"]["push"].append(planar(ceff, vv)[mm])
                a["pay"]["stop"].append(planar(ceff, np.zeros_like(vv))[mm])
                a["pay"]["nb"].append(nb[tt][mm].astype(float))
                a["pay"]["blocked"].append(bl[mm].astype(float))
                # turn holds: yaw terms; yaw slack -> target rate 0 and facing error 0 (static)
                tm = turn[tt]
                if tm.any():
                    ti = tt[tm]
                    yb = pr["yaw"][ti]
                    cw = np.where(yb, 0.0, A["cmd"][ti, 2])
                    er = np.where(yb, 0.0, A["he"][ti])
                    a["pay_turn"]["push"].append(yawval(cw, A["wb"][ti], er))
                    a["pay_turn"]["stop"].append(yawval(cw, 0.0, er))
                    a["pay_turn"]["nb"].append(nb[ti].astype(float))
                    a["pay_turn"]["blocked"].append(yb.astype(float))
            # pre-contact: P TRUE, before the first crash, moving cmd: continue as done vs stop
            if t_first is not None:
                pre = np.where(P[:t_first] & mv[:t_first] & ~st[:t_first])[0]
                if pre.size:
                    bl = pr["lat"][pre]
                    c = np.where(bl[:, None], 0.0, A["cmd"][pre, :2])
                    a["pre"]["cont"].append(planar(c, A["vb"][pre, :2]))
                    a["pre"]["stop"].append(planar(c, np.zeros((pre.size, 2))))
    res = {"n_live": n_live}
    for name, a in acc.items():
        r = {"crash_bodysteps": a["bs_total"],
             "a_share_bodysteps_P_true": a["bs_true"] / max(1, a["bs_total"]),
             "a_share_bodysteps_planar_latched_true": a["bs_planar_true"] / max(1, a["bs_total"]),
             "a_share_bodysteps_yaw_true": a["bs_yaw_true"] / max(1, a["bs_total"]),
             "a_moving_hold_bodysteps": a["bs_moving"],
             "a_share_moving_bodysteps_P_true": a["bs_moving_true"] / max(1, a["bs_moving"]),
             "a_turn_hold_bodysteps": a["bs_turn"],
             "a_share_turn_bodysteps_P_true": a["bs_turn_true"] / max(1, a["bs_turn"]),
             "first_crash_n": a["first_n"], "first_crash_P_true": a["first_true"] / max(1, a["first_n"]),
             "first_crash_moving": [a["first_moving_true"], a["first_moving_n"]],
             "first_crash_turn": [a["first_turn_true"], a["first_turn_n"]],
             "c_lead_s": q(a["lead_s"]), "c_lead_m": q(a["lead_m"]),
             "c_share_lead_ge_0.5s_of_first_crashes": float(np.mean(np.nan_to_num(np.array(a["lead_s"]), nan=-1) >= 0.5))
             if a["lead_s"] else None,
             "c_share_lead_ge_1s_of_first_crashes": float(np.mean(np.nan_to_num(np.array(a["lead_s"]), nan=-1) >= 1.0))
             if a["lead_s"] else None,
             "c_share_lead_ge_2s_of_first_crashes": float(np.mean(np.nan_to_num(np.array(a["lead_s"]), nan=-1) >= 2.0))
             if a["lead_s"] else None,
             "precision_onsets": [a["onsets_tp"], a["onsets"]],
             "precision_onset_crash_in_hold": a["onsets_tp"] / max(1, a["onsets"]),
             "exposure_moving_steps_P": a["mov_true"] / max(1, a["mov_steps"]),
             "exposure_turn_steps_P": a["turn_true"] / max(1, a["turn_steps"]),
             "exposure_noncrash_episode_steps_P": a["noncrash_ep_true"] / max(1, a["noncrash_ep_steps"]),
             "noncrash_episode_steps": a["noncrash_ep_steps"],
             "closing_band_latched_share": {k: (v[1] / v[0] if v[0] else None) for k, v in a["band"].items()}}
        if name != "G0_today":
            r["b_P_steps"] = a["P_steps"]
            for k in ("trig_v1", "trig_v2", "ray_v1", "ray_v2"):
                r[f"b_share_{k}"] = a[k] / max(1, a["P_steps"])
        if a["pay"]["push"]:
            push = np.concatenate(a["pay"]["push"])
            stop = np.concatenate(a["pay"]["stop"])
            nbb = np.concatenate(a["pay"]["nb"])
            blk = np.concatenate(a["pay"]["blocked"])
            pe = {"n_steps": int(len(push)), "blocked_share": float(blk.mean()), "bodies_per_step": float(nbb.mean()),
                  "planar_push_as_done": float(push.mean()), "planar_stop": float(stop.mean())}
            for W in (-0.5, -1.0):
                pe[f"W{W}"] = {"push": float((push + W * nbb).mean()), "stop": float(stop.mean()),
                               "stop_minus_push": float(stop.mean() - (push + W * nbb).mean()),
                               "share_steps_stop_beats_push": float((stop > push + W * nbb).mean())}
            pe["breakeven_W"] = float((stop.mean() - push.mean()) / -nbb.mean())
            r["e_payoff_moving_crash_steps_per_s"] = pe
        if a["pay_turn"]["push"]:
            push = np.concatenate(a["pay_turn"]["push"])
            stop = np.concatenate(a["pay_turn"]["stop"])
            nbb = np.concatenate(a["pay_turn"]["nb"])
            blk = np.concatenate(a["pay_turn"]["blocked"])
            pe = {"n_steps": int(len(push)), "yaw_blocked_share": float(blk.mean()),
                  "yaw_push_as_done": float(push.mean()), "yaw_stop": float(stop.mean())}
            for W in (-0.5, -1.0):
                pe[f"W{W}"] = {"push": float((push + W * nbb).mean()), "stop": float(stop.mean()),
                               "stop_minus_push": float(stop.mean() - (push + W * nbb).mean())}
            r["e_payoff_turn_crash_steps_per_s"] = pe
        if a["pre"]["cont"]:
            cont = np.concatenate(a["pre"]["cont"])
            stp = np.concatenate(a["pre"]["stop"])
            r["e_precontact_P_true_moving_per_s"] = {"n_steps": int(len(cont)), "continue_as_done": float(cont.mean()),
                                                      "stop": float(stp.mean()), "stop_minus_continue": float(
                                                          stp.mean() - cont.mean())}
        res[name] = r
    return res


# ------------------------------------------------------------------------------------------------ FP rows
def fp_row(label, stamp, V, stride=2):
    eps = AT.load_episodes(stamp)
    R = Ras(stamp / "site_rec" / "layers.npz")
    crash = None
    res = {"site_dump": R.site, "blocker_cells_in_raster": int(R.blk.sum()),
           "hf_max_m": float(R.hf.max()), "hf_p999_m": float(np.quantile(R.hf, 0.999))}
    acc = {name: {"steps": 0, "P": 0, "mov": 0, "mov_P": 0, "sh": {h: 0 for h in H_THR}, "sh_mov": {h: 0 for h in H_THR},
                  "sh_eps": {h: 0 for h in H_THR}, "eps": 0} for name in V}
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = episode_arrays(stamp, ep, crash)
        idx = np.arange(0, n, stride)
        B = {k: (A[k][idx] if isinstance(A[k], np.ndarray) and A[k].shape[:1] == (n,) else A[k]) for k in A}
        B["n"] = len(idx)
        floor = np.median(B["tz"], axis=1)
        for name, v in V.items():
            pr = predicate(R, B, v, shadow_h=H_THR, floor=floor)
            a = acc[name]
            a["eps"] += 1
            a["steps"] += B["n"]
            a["P"] += int(pr["P"].sum())
            a["mov"] += int(pr["active"].sum())
            a["mov_P"] += int((pr["active"] & pr["P"]).sum())
            for h in H_THR:
                a["sh"][h] += int(pr["shadow"][h].sum())
                a["sh_mov"][h] += int((pr["shadow"][h] & pr["active"]).sum())
                a["sh_eps"][h] += int(pr["shadow"][h].any())
    for name, a in acc.items():
        res[name] = {"episodes": a["eps"], "steps_sampled": a["steps"], "stride": stride,
                     "d_share_steps_P_true": a["P"] / max(1, a["steps"]),
                     "d_share_moving_steps_P_true": a["mov_P"] / max(1, a["mov"]),
                     "height_shadow_share_steps": {str(h): a["sh"][h] / max(1, a["steps"]) for h in H_THR},
                     "height_shadow_share_moving_steps": {str(h): a["sh_mov"][h] / max(1, a["mov"]) for h in H_THR},
                     "height_shadow_share_episodes_any": {str(h): a["sh_eps"][h] / max(1, a["eps"]) for h in H_THR}}
    return res


def blocker_shadow(label, stamp, V, stride=2):
    """Height-shadow vs kind predicate agreement on a blocker row (raw, unlatched): is "tall" = "blocker" there?"""
    eps = AT.load_episodes(stamp)
    R = Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    out = {}
    for name, v in V.items():
        cnt = {"raw_or_yaw": 0, **{f"sh{h}": 0 for h in H_THR}, **{f"both{h}": 0 for h in H_THR}, "steps": 0}
        for ep in eps:
            n = ep["n_steps"]
            if n <= 1:
                continue
            A = episode_arrays(stamp, ep, crash)
            idx = np.arange(0, n, stride)
            B = {k: (A[k][idx] if isinstance(A[k], np.ndarray) and A[k].shape[:1] == (n,) else A[k]) for k in A}
            B["n"] = len(idx)
            floor = np.median(B["tz"], axis=1)
            pr = predicate(R, B, v, shadow_h=H_THR, floor=floor)
            kp = pr["raw"] | pr["yaw"]
            cnt["steps"] += B["n"]
            cnt["raw_or_yaw"] += int(kp.sum())
            for h in H_THR:
                cnt[f"sh{h}"] += int(pr["shadow"][h].sum())
                cnt[f"both{h}"] += int((pr["shadow"][h] & kp).sum())
        out[name] = {"steps": cnt["steps"], "kind_raw_or_yaw_share": cnt["raw_or_yaw"] / max(1, cnt["steps"]),
                     **{f"shadow{h}_share": cnt[f"sh{h}"] / max(1, cnt["steps"]) for h in H_THR},
                     **{f"kind_true_given_shadow{h}": cnt[f"both{h}"] / max(1, cnt[f"sh{h}"]) for h in H_THR},
                     **{f"shadow{h}_true_given_kind": cnt[f"both{h}"] / max(1, cnt["raw_or_yaw"]) for h in H_THR}}
        break   # one variant is enough for the agreement check (geometry is shared)
    return out


def check_nrec():
    a, b = FP_STAMPS["field_hard_es1_nrec"], FIELD_HARD_TSTAR_ES1
    ra = json.loads((a / "run_meta.json").read_text())
    rb = json.loads((b / "run_meta.json").read_text())
    same = []
    for e in range(0, 100, 7):
        with np.load(a / "raw" / f"episode_{e:02d}.npz") as za, np.load(b / "raw" / f"episode_{e:02d}.npz") as zb:
            n = min(len(za["root_pos_w"]), len(zb["root_pos_w"]))
            same.append(bool(np.array_equal(za["root_pos_w"][:n], zb["root_pos_w"][:n])))
    return {"nrec_ckpt_sha": ra.get("checkpoint_sha256"), "tstar_ckpt_sha": rb.get("checkpoint_sha256"),
            "root_pos_bitwise_equal_sampled_eps": f"{sum(same)}/{len(same)}"}


def product_args(argv):
    """``--product [--out PATH] [LABEL ...]`` -> ``(labels or None, out path)`` (shared by the three probes)."""
    rest = [a for a in argv if a != "--product"]
    out = None
    if "--out" in rest:
        i = rest.index("--out")
        out = Path(rest[i + 1])
        rest = rest[:i] + rest[i + 2:]
    return (rest or None), out


def product_main(labels=None, out_path=None) -> dict:
    """PRODUCT MODE (module docstring): probe S's GB / GA numbers through the product functions, compared leaf by
    leaf with ``probe_slack.json``; T4 through the product. ``labels``: the blocker rows to run (default all three,
    then the 9 false-positive rows). Writes ``out_path`` (default ``../probe_slack_product.json``)."""
    t0 = time.time()
    use_product()
    ref = json.loads((REPLAN / "probe_slack.json").read_text())
    V = {k: v for k, v in variants().items() if k in PRODUCT_VARIANTS}
    out = {"mode": "product", "knee": dict(KNEE), "variants": sorted(V), "blocker_rows": {}, "t4_product": {},
           "compare": {}, "fp_rows": {}}
    for label, stamp in BLOCKER_STAMPS.items():
        if labels and label not in labels:
            continue
        res = blocker_row(label, stamp, V)
        out["blocker_rows"][label] = res
        out["compare"][label] = {k: leaf_compare(res[k], ref["blocker_rows"][label][k]) for k in V}
        eps = AT.load_episodes(stamp)
        R = Ras(stamp / "site_rec" / "layers.npz")
        crash = AT.load_crash(stamp / "site_rec")
        n4 = t4 = 0
        for ep in eps:
            if ep["n_steps"] <= 1:
                continue
            A = episode_arrays(stamp, ep, crash)
            a, b = t4_product(R, A, crash, ep, predicate(R, A, V["GB_w1.4_lead0.5"]))
            n4, t4 = n4 + a, t4 + b
        out["t4_product"][label] = {"n": n4, "P_true": t4 / max(1, n4)}
        print(label, f"{time.time() - t0:.0f}s", json.dumps({k: [c["leaves"], c["max_abs_diff"], len(c["over_tol"])]
                                                            for k, c in out["compare"][label].items()}),
              json.dumps(out["t4_product"][label]), flush=True)
    if not labels:
        for label, stamp in FP_STAMPS.items():
            r = fp_row(label, stamp, {"GB_w1.4_lead0.5": V["GB_w1.4_lead0.5"]})
            out["fp_rows"][label] = {"blocker_cells_in_raster": r["blocker_cells_in_raster"],
                                     **{k: r["GB_w1.4_lead0.5"][k] for k in ("d_share_steps_P_true",
                                                                             "d_share_moving_steps_P_true")}}
            print("fp", label, json.dumps(out["fp_rows"][label]), flush=True)
    out["field_check"] = dict(FIELD_CHECK)
    out["max_abs_diff_all_rows"] = max((c["max_abs_diff"] for r in out["compare"].values() for c in r.values()),
                                       default=0.0)
    (out_path or REPLAN / "probe_slack_product.json").write_text(json.dumps(out, indent=1, default=float))
    print("PROBE_SLACK_PRODUCT", f"max |product - reference| {out['max_abs_diff_all_rows']:.3g}",
          f"field {out['field_check']}", f"{time.time() - t0:.0f}s", flush=True)
    return out


def main():
    if "--product" in sys.argv[1:]:
        product_main(*product_args(sys.argv[1:]))
        return
    t0 = time.time()
    measure_knee()
    V = variants()
    out = {"knee": dict(KNEE), "consts": {"DIL": DIL, "chassis_half": [CH_HX, CH_HY], "grid": GRID, "v1": V1, "v2": V2,
                                          "min_speed": MIN_SPEED, "min_wz": MIN_WZ, "H_THR": H_THR},
           "variants": {k: {**v, "w": list(v["w"]), "R_rel": KNEE["kr"] + DIL + v["lead"],
                            "R_yaw": KNEE["kr"] + DIL + v["yaw_margin"]} for k, v in V.items()}}
    print("knee", KNEE, flush=True)
    out["nrec_check"] = check_nrec()
    print(out["nrec_check"], flush=True)
    out["blocker_rows"] = {}
    for label, stamp in BLOCKER_STAMPS.items():
        out["blocker_rows"][label] = blocker_row(label, stamp, V)
        print(label, f"{time.time() - t0:.0f}s", json.dumps({k: {kk: vv for kk, vv in v.items() if kk.startswith(
            ("a_share_bodysteps_P", "b_share", "first_crash_P"))} for k, v in out["blocker_rows"][label].items()
            if isinstance(v, dict)}), flush=True)
        (REPLAN / "probe_slack.json").write_text(json.dumps(out, indent=1, default=float))
    out["blocker_shadow"] = {}
    for label, stamp in BLOCKER_STAMPS.items():
        out["blocker_shadow"][label] = blocker_shadow(label, stamp, V)
        print("shadow", label, json.dumps(out["blocker_shadow"][label]), flush=True)
    out["fp_rows"] = {}
    for label, stamp in FP_STAMPS.items():
        out["fp_rows"][label] = fp_row(label, stamp, V)
        print("fp", label, f"{time.time() - t0:.0f}s", json.dumps(out["fp_rows"][label])[:600], flush=True)
        (REPLAN / "probe_slack.json").write_text(json.dumps(out, indent=1, default=float))
    (REPLAN / "probe_slack.json").write_text(json.dumps(out, indent=1, default=float))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
