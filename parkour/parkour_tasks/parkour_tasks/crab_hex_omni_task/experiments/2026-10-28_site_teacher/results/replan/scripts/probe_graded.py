"""PROBE G (re-plan): the literature review's two-field blocker incentive (OA rec 1, rec 9, rec 4) against GB.

CPU only, read-only on the eval rows. A NEW script (probe_slack.py is imported, never modified). It replays, on the
rows probe S used (pilot es1, T* es1 / es2 blocker rows; the same 9 false-positive rows), with probe S's crash
body-step definition, scan rectangles / rays, payoff weights and GB predicate (PS.predicate, unchanged):

  GB      probe S's corridor + hold-long latch (1.96 m) + yaw disc (1.61 m); whole planar target zeroed when TRUE.
  TF_*    two-field variants (body-yaw frame, c = planar command, c_hat its unit vector, phi = atan2(c_hat)):
            corridor   = blocker-kind cells with a = p.c_hat >= h_chassis(c_hat), |p.n_hat| <= 1.4 m (GB's corridor)
            gap g      = a - r_K(phi) - 0.16       (distance past the dilated knee ellipse along the command)
            d          = min g over corridor cells
            D_out      = 0.5 m ("gb": GB's reach, knee + 0.16 + 0.5) or 1.96 - r_K(phi) - 0.16 ("196": a <= 1.96 m)
            s_raw      = clip((d - d_stop) / (D_out - d_stop), 0, 1)          (1 when no corridor cell)
            normal     = unit vector root -> nearest (Euclidean) corridor blocker cell inside the field
            target     = c - (1 - s) * max(c.normal, 0) * normal             (tangential / receding parts free)
            hold       = "db T": s_eff = min of s_raw over the last T s of the same hold while |c| >= 0.05
                                (the normal of the arg-min step is kept, re-expressed in the current body frame)
                         "hyst h": engaged once s_raw <= 0.1; stays engaged (s 0) while the hold and |c| >= 0.05
                                persist and some blocker cell lies within the dilated knee ellipse + d_stop + h
                                (any direction); normal = root -> nearest such cell
            yaw        = per-direction swept test: refuse the commanded direction sigma = sign(wz) when rotating the
                         dilated knee ellipse (+ margin m) by sigma * theta, theta in (0, |wz| H], drives it deeper
                         into, or onto, a blocker cell (penetration rises above max(pen(0), 0) + 1 mm); same hold
                         mechanism (debounce) as the planar part.
  (a) TRUE := s_eff <= 0.1 (target <= 10 % of the command's approach component) or yaw refused.

Also: GB's yaw disc vs the swept test over H in {0.5, 1.0, 1.5} s and m in {0, 0.15} m; FS / FU labels per onset /
crash event; T*'s planar stopping distance from back -> turn_l90 hold switches (planar command 0) on every
standard-schedule T* row. Writes ../probe_graded.json.

Run:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour <venv>/python probe_graded.py

PRODUCT MODE (PLAN_rev1 C3; ``--product [--out PATH] [LABEL ...]``): probe S's PRODUCT MODE (``PS.use_product``: GB
through ``site_task_math``'s corridor, latch, distance field and discs), GB only (the two-field variants are not
product functions, so :data:`VARIANTS` is emptied); the rec-4 FS / FU labels, T4 and the yaw comparison of GB on the
three blocker rows, every numeric leaf compared with ``probe_graded.json`` (C3: within +-0.005). Writes
``../probe_graded_product.json``; the default run (no flag) is unchanged.
"""
from __future__ import annotations

import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_slack as PS  # noqa: E402

AT = PS.AT
OL = PS.OL
REPLAN = PS.REPLAN
DIL = PS.DIL
GBKEY = "GB_w1.4_lead0.5"
W_HALF = 1.4
GRID_R = 2.45          # dense body-frame sample disc (covers the a <= 1.96, |b| <= 1.4 corridor corner, 2.41 m)
CAND_R = 2.5           # steps with no blocker cell within this radius of the root have nothing to evaluate
YAW_H = (0.5, 1.0, 1.5)
YAW_M = (0.0, 0.15)
YAW_PRIMARY = (1.0, 0.15)
YAW_NTH = 6
YAW_EPS = 1e-3
HYST_E = 0.40          # TF hysteresis: d_stop 0.25 + band 0.15 (ellipse gap)
E_HELD = 0.5           # trigger set on held steps: blocker cells within the dilated knee ellipse + 0.5 m
ENGAGED = 0.1          # s <= 0.1 counts as TRUE for (a)
DT = 0.02
FU_H = (1.0, 2.0, 4.0)
FS_WIN = 1.0
EVENT_GAP = 0.5

VARIANTS = {
    "TF_s15_gGB_db0.5": dict(d_stop=0.15, out="gb", hold=("db", 0.5)),
    "TF_s25_gGB_db1.0": dict(d_stop=0.25, out="gb", hold=("db", 1.0)),
    "TF_s40_g196_db1.0": dict(d_stop=0.40, out="196", hold=("db", 1.0)),
    "TF_s25_gGB_hyst0.15": dict(d_stop=0.25, out="gb", hold=("hyst", 0.15)),
}


def knee_r(phi):
    return PS.knee_r(phi, PS.KNEE["kx"], PS.KNEE["ky"])


def grid_disc(radius, pitch=0.08):
    r = np.arange(-radius, radius + 1e-9, pitch)
    X, Y = np.meshgrid(r, r, indexing="ij")
    m = np.hypot(X, Y) <= radius
    return np.stack([X[m], Y[m]], -1)


# ------------------------------------------------------------------------------------------------ scan
class PointSet:
    def __init__(self, pts):
        self.p = np.asarray(pts, np.float64)
        self.r = np.hypot(self.p[:, 0], self.p[:, 1])
        self.al = np.arctan2(self.p[:, 1], self.p[:, 0])
        self.e = self.r - knee_r(self.al) - DIL
        self.in_v1 = PS.in_rect(self.p, PS.V1)
        self.in_v2 = PS.in_rect(self.p, PS.V2)
        self.ymask = self.r <= PS.KNEE["ky"] + DIL + max(YAW_M) + 0.02


def yaw_flags(PSet, blk, wz, yact, H, m, want_cells=False):
    """Swept test for the commanded direction. blk (m, K) on PSet; returns (m,) refused [, (m, Ky) trigger cells]."""
    ym = PSet.ymask
    al, r = PSet.al[ym], PSet.r[ym]
    sig = np.sign(wz)
    th = np.abs(wz)[:, None] * H * np.linspace(0.0, 1.0, YAW_NTH + 1)[None, 1:]          # (m, k)
    rk0 = knee_r(al)                                                                       # (Ky,)
    rkt = knee_r(al[None, :, None] - (sig[:, None] * th)[:, None, :])                     # (m, Ky, k)
    pen0 = rk0 + DIL + m - r                                                               # (Ky,)
    penk = rkt + DIL + m - r[None, :, None]
    deeper = (penk > np.maximum(pen0, 0.0)[None, :, None] + YAW_EPS).any(-1)              # (m, Ky)
    cells = blk[:, ym] & deeper & yact[:, None]
    ref = cells.any(1)
    return (ref, cells) if want_cells else ref


def scan(R, A, PSet, idx, full):
    """Evaluate one fixed body-frame point set on steps idx. full: dense-grid summaries; else set flags only."""
    root, hd = A["root"][idx], A["hd"][idx]
    cxy, wz = A["cmd"][idx, :2], A["cmd"][idx, 2]
    sp = np.linalg.norm(cxy, axis=1)
    act = sp >= PS.MIN_SPEED
    yact = np.abs(wz) >= PS.MIN_WZ
    pw = PS.to_world(PSet.p, root, hd)
    blk = np.isin(R.at(R.kind, pw[..., 0], pw[..., 1], 0), (7, 8))
    c = np.where(sp[:, None] > 1e-9, cxy / np.maximum(sp, 1e-9)[:, None], np.array([1.0, 0.0]))
    nc = np.stack([-c[:, 1], c[:, 0]], -1)
    phi = np.arctan2(c[:, 1], c[:, 0])
    a = PSet.p[None, :, 0] * c[:, 0:1] + PSet.p[None, :, 1] * c[:, 1:2]
    b = PSet.p[None, :, 0] * nc[:, 0:1] + PSet.p[None, :, 1] * nc[:, 1:2]
    h = PS.CH_HX * np.abs(c[:, 0]) + PS.CH_HY * np.abs(c[:, 1])
    rk = knee_r(phi)
    g = a - rk[:, None] - DIL
    corr = blk & act[:, None] & (a >= h[:, None]) & (np.abs(b) <= W_HALF)
    sets = {"T05": corr & (g <= 0.5), "T196": corr & (a <= 1.96),
            "E05": blk & (PSet.e[None] <= E_HELD), "R196": blk & (PSet.r[None] <= 1.96)}
    yref, ycells = yaw_flags(PSet, blk, wz, yact, *YAW_PRIMARY, want_cells=True)
    out = {}
    if full:
        out["d"] = np.where(corr, g, np.inf).min(1)
        rr = np.broadcast_to(PSet.r[None], corr.shape)

        def nearest(mask):
            v = np.where(mask, rr, np.inf)
            j = v.argmin(1)
            ok = np.isfinite(v[np.arange(len(j)), j])
            xy = pw[np.arange(len(j)), j]
            return np.where(ok[:, None], xy, np.nan)

        out["cell05"] = nearest(sets["T05"])
        out["cell196"] = nearest(sets["T196"])
        out["cellH"] = nearest(blk & (PSet.e[None] <= HYST_E))
        out["cellN"] = nearest(blk)
        out["e_min"] = np.where(blk, PSet.e[None], np.inf).min(1)
        for H in YAW_H:
            for m in YAW_M:
                out[f"yaw_{H}_{m}"] = yref if (H, m) == YAW_PRIMARY else yaw_flags(PSet, blk, wz, yact, H, m)
        out["raw_gb_equiv"] = (out["d"] <= 0.5) & act
        rect = {}
        for k, s in sets.items():
            rect[f"{k}_v1"] = (s & PSet.in_v1[None]).any(1)
            rect[f"{k}_v2"] = (s & PSet.in_v2[None]).any(1)
        rect["Y_v1"] = (ycells & PSet.in_v1[PSet.ymask][None]).any(1)
        rect["Y_v2"] = (ycells & PSet.in_v2[PSet.ymask][None]).any(1)
        out["rect"] = rect
    else:
        out["any"] = {k: s.any(1) for k, s in sets.items()}
        out["any"]["Y"] = ycells.any(1)
    return out


def summarize(R, A, GRID, RAYS):
    n = A["n"]
    rd = R.at(R.dist_blk, A["root"][:, 0], A["root"][:, 1], np.inf)
    cand = np.where(rd <= CAND_R)[0]
    S = {"d": np.full(n, np.inf), "e_min": np.full(n, np.inf), "raw_gb_equiv": np.zeros(n, bool)}
    for k in ("cell05", "cell196", "cellH", "cellN"):
        S[k] = np.full((n, 2), np.nan)
    for H in YAW_H:
        for m in YAW_M:
            S[f"yaw_{H}_{m}"] = np.zeros(n, bool)
    setk = ("T05", "T196", "E05", "R196", "Y")
    S["rect"] = {f"{k}_{v}": np.zeros(n, bool) for k in setk for v in ("v1", "v2")}
    S["ray"] = {f"{k}_{v}": np.zeros(n, bool) for k in setk for v in ("v1", "v2")}
    CH = 300
    for s0 in range(0, len(cand), CH):
        idx = cand[s0:s0 + CH]
        o = scan(R, A, GRID, idx, True)
        for k in ("d", "e_min", "raw_gb_equiv", "cell05", "cell196", "cellH", "cellN"):
            S[k][idx] = o[k]
        for H in YAW_H:
            for m in YAW_M:
                S[f"yaw_{H}_{m}"][idx] = o[f"yaw_{H}_{m}"]
        for k, v in o["rect"].items():
            S["rect"][k][idx] = v
        for key in ("v1", "v2"):
            o2 = scan(R, A, RAYS[key], idx, False)
            for k, v in o2["any"].items():
                S["ray"][f"{k}_{key}"][idx] = v
    return S


# ------------------------------------------------------------------------------------------------ variants
def run_starts(ok, seg):
    n = len(ok)
    st = np.full(n, -1)
    cur = -1
    for t in range(n):
        if not ok[t]:
            cur = -1
            continue
        if cur < 0 or seg[t] != seg[t - 1]:
            cur = t
        st[t] = cur
    return st


def debounce_min(x, ok, seg, k):
    """causal min of x over the last k steps of the same run (ok & same seg); returns (value, arg)."""
    n = len(x)
    st = run_starts(ok, seg)
    val, arg = x.copy(), np.arange(n)
    for t in range(n):
        if st[t] < 0:
            continue
        lo = max(st[t], t - k + 1)
        j = lo + int(np.argmin(x[lo:t + 1]))
        val[t], arg[t] = x[j], j
    return val, arg


def debounce_bool(x, ok, seg, k):
    v, _ = debounce_min((~x).astype(float), ok, seg, k)
    return (v < 0.5) & ok


def body_dir(cell_w, root, hd):
    d = cell_w - root
    c, s = np.cos(-hd), np.sin(-hd)
    bx, by = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
    nr = np.hypot(bx, by)
    ok = np.isfinite(nr) & (nr > 1e-6)
    u = np.stack([bx, by], -1) / np.where(ok, nr, 1.0)[:, None]
    return np.where(ok[:, None], u, np.nan)


def apply_variant(S, A, v):
    n = A["n"]
    cxy, wz = A["cmd"][:, :2], A["cmd"][:, 2]
    sp = np.linalg.norm(cxy, axis=1)
    act = sp >= PS.MIN_SPEED
    yact = np.abs(wz) >= PS.MIN_WZ
    seg = A["seg"]
    c = np.where(sp[:, None] > 1e-9, cxy / np.maximum(sp, 1e-9)[:, None], np.array([1.0, 0.0]))
    phi = np.arctan2(c[:, 1], c[:, 0])
    dstop = v["d_stop"]
    dout = np.full(n, 0.5) if v["out"] == "gb" else 1.96 - knee_r(phi) - DIL
    dout = np.maximum(dout, dstop + 0.05)
    s_raw = np.where(act & np.isfinite(S["d"]), np.clip((S["d"] - dstop) / (dout - dstop), 0.0, 1.0), 1.0)
    cell_raw = S["cell05"] if v["out"] == "gb" else S["cell196"]
    trig_key = "T05" if v["out"] == "gb" else "T196"
    held_key = "E05" if v["out"] == "gb" else "R196"
    kind, par = v["hold"]
    held = np.zeros(n, bool)
    if kind == "db":
        k = int(round(par / DT))
        s_eff, arg = debounce_min(s_raw, act, seg, k)
        cell = cell_raw[arg]
        held = (arg != np.arange(n)) & (s_eff < s_raw)
        yk = k
    else:
        s_eff = s_raw.copy()
        cell = cell_raw.copy()
        eng = False
        for t in range(n):
            if not act[t] or (t > 0 and seg[t] != seg[t - 1]):
                eng = False
            if act[t] and s_raw[t] <= ENGAGED:
                eng = True
            elif eng and act[t] and S["e_min"][t] <= dstop + par and np.isfinite(S["cellH"][t, 0]):
                s_eff[t] = 0.0
                cell[t] = S["cellH"][t]
                held[t] = True
            else:
                eng = False
        yk = int(round(1.0 / DT))
    nh = body_dir(cell, A["root"], A["hd"])
    cn = np.nansum(cxy * nh, axis=1)
    has = np.isfinite(nh[:, 0])
    cnp = np.where(has, np.maximum(cn, 0.0), 0.0)
    red = (1.0 - s_eff) * cnp
    ceff = cxy - red[:, None] * np.where(has[:, None], nh, 0.0)
    any_red = act & has & (red > 1e-9)
    state = act & (s_eff <= ENGAGED) & has            # stop field engaged, whatever the command's direction
    engaged = state & (cn > 0)                        # ... and it removes >= 90 % of a positive approach component
    yraw = S[f"yaw_{YAW_PRIMARY[0]}_{YAW_PRIMARY[1]}"]
    yaw = debounce_bool(yraw, yact, seg, yk)
    # trigger flags for (b): planar part (raw set or held set) | yaw part
    out = {"s_eff": s_eff, "ceff": ceff, "any_red": any_red, "engaged": engaged, "held": held & any_red,
           "yaw": yaw, "P_true": engaged | yaw, "P_any": any_red | yaw, "P_state": state | yaw, "lat": engaged,
           "active": act,
           "frac_app": np.where(act & has & (cn > 0), 1.0 - s_eff, 0.0),
           "frac_planar": np.where(act, np.linalg.norm(cxy - ceff, axis=1) / np.maximum(sp, 1e-9), 0.0)}
    for key in ("v1", "v2"):
        pl_r = np.where(held, S["rect"][f"{held_key}_{key}"], S["rect"][f"{trig_key}_{key}"])
        pl_y = np.where(held, S["ray"][f"{held_key}_{key}"], S["ray"][f"{trig_key}_{key}"])
        out[f"trig_{key}"] = (any_red & pl_r) | (yaw & S["rect"][f"Y_{key}"])
        out[f"ray_{key}"] = (any_red & pl_y) | (yaw & S["ray"][f"Y_{key}"])
    return out


def gb_as_variant(pr, A):
    cxy = A["cmd"][:, :2]
    sp = np.linalg.norm(cxy, axis=1)
    act = sp >= PS.MIN_SPEED
    ceff = np.where(pr["lat"][:, None], 0.0, cxy)
    return {"s_eff": np.where(pr["lat"], 0.0, 1.0), "ceff": ceff, "any_red": pr["lat"], "engaged": pr["lat"],
            "held": pr["lat"] & ~pr["raw"], "yaw": pr["yaw"], "P_true": pr["P"], "P_any": pr["P"], "P_state": pr["P"],
            "lat": pr["lat"],
            "active": act, "frac_app": pr["lat"].astype(float), "frac_planar": pr["lat"].astype(float),
            "trig_v1": pr["trig_v1"] & pr["P"], "trig_v2": pr["trig_v2"] & pr["P"],
            "ray_v1": pr["ray_v1"] & pr["P"], "ray_v2": pr["ray_v2"] & pr["P"]}


# ------------------------------------------------------------------------------------------------ metrics
def new_acc():
    return {"bs_total": 0, "bs_true": 0, "bs_planar_true": 0, "bs_yaw_true": 0, "bs_moving": 0, "bs_moving_true": 0,
            "bs_turn": 0, "bs_turn_true": 0, "bs_any": 0, "bs_state": 0, "bs_resid_all": 0, "bs_moving_resid": 0,
            "bs_moving_full": 0,
            "first_n": 0, "first_true": 0, "first_moving": [0, 0], "first_turn": [0, 0], "first_any": 0,
            "lead_s": [], "lead_m": [], "lead_any_s": [], "P_any_steps": 0, "P_true_steps": 0,
            "trig_v1": 0, "trig_v2": 0, "ray_v1": 0, "ray_v2": 0, "held_steps": 0,
            "mov_steps": 0, "mov_any": 0, "mov_true": 0, "mov_frac_app": 0.0, "mov_frac_planar": 0.0,
            "turn_steps": 0, "turn_any": 0, "noncrash_steps": 0, "noncrash_any": 0,
            "onsets": {"true": 0, "any": 0},
            "fu": {f"{w}_{h}": 0 for w in ("true", "any") for h in list(FU_H) + ["hold"]},
            "events": 0, "fs": {"true": 0, "any": 0}, "fs_at_crash": {"true": 0, "any": 0},
            "t4": [0, 0, 0],
            "miss": {"no_field": 0, "graded_only": 0, "engaged_not_approaching": 0, "other": 0},
            "pay": {k: [] for k in ("push", "stop", "nb", "ceff")},
            "pay_turn": {k: [] for k in ("push", "stop", "nb")},
            "pre": {z: {k: [] for k in ("cont", "stop")} for z in ("engaged", "graded")}}


def onsets(P):
    return np.where(P & ~np.r_[False, P[:-1]])[0]


def crash_events(st):
    ts = np.where(st)[0]
    gap = int(round(EVENT_GAP / DT))
    ev = []
    last = -10 ** 9
    for t in ts:
        if t - last > gap:
            ev.append(t)
        last = t
    return np.asarray(ev, int)


def accumulate(a, V, A, hit, turn, near_any, cellN, dt):
    n = A["n"]
    nb = hit.sum(1)
    st = nb > 0
    tt = np.where(st)[0]
    P, Pa = V["P_true"], V["P_any"]
    mv = V["active"]
    cxy = A["cmd"][:, :2]
    sp = np.linalg.norm(cxy, axis=1)
    ceff = V["ceff"]
    # residual target toward the nearest blocker cell (any direction) <= 10 % of |c|
    nN = body_dir(cellN, A["root"], A["hd"])
    toward = np.nansum(ceff * nN, axis=1)
    resid_ok = ~np.isfinite(nN[:, 0]) | (toward <= 0.1 * sp + 1e-12)
    full_ok = np.linalg.norm(ceff, axis=1) <= 0.1 * sp + 1e-12
    w_ = nb[tt]
    a["bs_total"] += int(w_.sum())
    a["bs_true"] += int((w_ * P[tt]).sum())
    a["bs_any"] += int((w_ * Pa[tt]).sum())
    a["bs_state"] += int((w_ * V["P_state"][tt]).sum())
    a["bs_resid_all"] += int((w_ * (resid_ok[tt] | P[tt])).sum())
    a["bs_planar_true"] += int((w_ * V["lat"][tt]).sum())
    a["bs_yaw_true"] += int((w_ * V["yaw"][tt]).sum())
    m_mv = mv[tt]
    a["bs_moving"] += int(w_[m_mv].sum())
    a["bs_moving_true"] += int((w_ * P[tt])[m_mv].sum())
    a["bs_moving_resid"] += int((w_ * resid_ok[tt])[m_mv].sum())
    a["bs_moving_full"] += int((w_ * full_ok[tt])[m_mv].sum())
    miss = m_mv & ~P[tt]
    if miss.any():
        se = V["s_eff"][tt][miss]
        stt = V["P_state"][tt][miss]
        ww = w_[miss]
        a["miss"]["no_field"] += int(ww[se >= 1.0 - 1e-9].sum())
        a["miss"]["graded_only"] += int(ww[(se < 1.0 - 1e-9) & (se > ENGAGED)].sum())
        a["miss"]["engaged_not_approaching"] += int(ww[stt & (se <= ENGAGED)].sum())
        a["miss"]["other"] += int(ww[~stt & (se <= ENGAGED)].sum())
    m_tn = turn[tt]
    a["bs_turn"] += int(w_[m_tn].sum())
    a["bs_turn_true"] += int((w_ * P[tt])[m_tn].sum())
    t_first = int(tt[0]) if tt.size else None
    if t_first is not None:
        a["first_n"] += 1
        cls = "first_turn" if turn[t_first] else ("first_moving" if mv[t_first] else None)
        if cls:
            a[cls][1] += 1
        if Pa[t_first]:
            a["first_any"] += 1
            on = t_first
            while on > 0 and Pa[on - 1]:
                on -= 1
            a["lead_any_s"].append((t_first - on) * dt)
        else:
            a["lead_any_s"].append(np.nan)
        if P[t_first]:
            a["first_true"] += 1
            if cls:
                a[cls][0] += 1
            on = t_first
            while on > 0 and P[on - 1]:
                on -= 1
            a["lead_s"].append((t_first - on) * dt)
            a["lead_m"].append(float(np.linalg.norm(np.diff(A["root"][on:t_first + 1], axis=0), axis=1).sum()))
        else:
            a["lead_s"].append(np.nan)
            a["lead_m"].append(np.nan)
    # (b)
    a["P_any_steps"] += int(Pa.sum())
    a["P_true_steps"] += int(P.sum())
    for k in ("trig_v1", "trig_v2", "ray_v1", "ray_v2"):
        a[k] += int((V[k] & Pa).sum())
    a["held_steps"] += int((V["held"] & Pa).sum())
    # exposure
    a["mov_steps"] += int(mv.sum())
    a["mov_any"] += int((mv & Pa).sum())
    a["mov_true"] += int((mv & P).sum())
    a["mov_frac_app"] += float(V["frac_app"][mv].sum())
    a["mov_frac_planar"] += float(V["frac_planar"][mv].sum())
    a["turn_steps"] += int(turn.sum())
    a["turn_any"] += int((turn & Pa).sum())
    if not st.any():
        a["noncrash_steps"] += n
        a["noncrash_any"] += int(Pa.sum())
    # FU per onset
    seg = A["seg"]
    for wkey, X in (("true", P), ("any", Pa)):
        for r0 in onsets(X):
            a["onsets"][wkey] += 1
            end = r0
            while end < n and seg[end] == seg[r0]:
                end += 1
            a["fu"][f"{wkey}_hold"] += int(not st[r0:end].any())
            for h in FU_H:
                e2 = min(end, r0 + int(round(h / dt)) + 1)
                a["fu"][f"{wkey}_{h}"] += int(not st[r0:e2].any())
    # FS per crash event
    k = int(round(FS_WIN / dt))
    for t in crash_events(st):
        a["events"] += 1
        lo = max(0, t - k)
        for wkey, X in (("true", P), ("any", Pa)):
            a["fs"][wkey] += int(not X[lo:t + 1].any())
            a["fs_at_crash"][wkey] += int(not X[t])
    # T4: moving, a non-foot link near a blocker, command points at the nearest blocker cell
    pts = np.nansum(cxy * nN, axis=1) > 0
    m4 = mv & near_any & pts
    a["t4"][0] += int(m4.sum())
    a["t4"][1] += int((m4 & P).sum())
    a["t4"][2] += int((m4 & Pa).sum())
    # (e) payoff at crash steps with a moving command
    if tt.size:
        mm = mv[tt]
        c_ = ceff[tt][mm]
        vv = A["vb"][tt, :2][mm]
        a["pay"]["push"].append(PS.planar(c_, vv))
        a["pay"]["stop"].append(PS.planar(c_, np.zeros_like(vv)))
        a["pay"]["nb"].append(nb[tt][mm].astype(float))
        a["pay"]["ceff"].append(np.linalg.norm(c_, axis=1))
        tm = turn[tt]
        if tm.any():
            ti = tt[tm]
            yb = V["yaw"][ti]
            cw = np.where(yb, 0.0, A["cmd"][ti, 2])
            er = np.where(yb, 0.0, A["he"][ti])
            a["pay_turn"]["push"].append(PS.yawval(cw, A["wb"][ti], er))
            a["pay_turn"]["stop"].append(PS.yawval(cw, 0.0, er))
            a["pay_turn"]["nb"].append(nb[ti].astype(float))
    if t_first is not None:
        pre = np.where(Pa[:t_first] & mv[:t_first] & ~st[:t_first])[0]
        if pre.size:
            eng = V["engaged"][pre]
            for z, msk in (("engaged", eng), ("graded", ~eng)):
                ii = pre[msk]
                if ii.size:
                    a["pre"][z]["cont"].append(PS.planar(ceff[ii], A["vb"][ii, :2]))
                    a["pre"][z]["stop"].append(PS.planar(ceff[ii], np.zeros((ii.size, 2))))


def finish(a):
    q = PS.q
    bs = max(1, a["bs_total"])
    r = {"crash_bodysteps": a["bs_total"],
         "a_share_bodysteps_P_true": a["bs_true"] / bs,
         "a_share_bodysteps_any_reduction": a["bs_any"] / bs,
         "a_share_bodysteps_field_state_engaged_any_direction": a["bs_state"] / bs,
         "a_share_bodysteps_P_true_or_target_not_toward_nearest": a["bs_resid_all"] / bs,
         "a_share_bodysteps_planar_true": a["bs_planar_true"] / bs,
         "a_share_bodysteps_yaw_true": a["bs_yaw_true"] / bs,
         "a_moving_hold_bodysteps": a["bs_moving"],
         "a_share_moving_bodysteps_P_true": a["bs_moving_true"] / max(1, a["bs_moving"]),
         "a_share_moving_bodysteps_resid_toward_nearest_le_10pct": a["bs_moving_resid"] / max(1, a["bs_moving"]),
         "a_share_moving_bodysteps_full_planar_le_10pct": a["bs_moving_full"] / max(1, a["bs_moving"]),
         "a_moving_miss_bodysteps_by_cause": a["miss"],
         "a_turn_hold_bodysteps": a["bs_turn"],
         "a_share_turn_bodysteps_P_true": a["bs_turn_true"] / max(1, a["bs_turn"]),
         "first_crash_n": a["first_n"], "first_crash_P_true": a["first_true"] / max(1, a["first_n"]),
         "first_crash_any_reduction": a["first_any"] / max(1, a["first_n"]),
         "first_crash_moving": a["first_moving"], "first_crash_turn": a["first_turn"],
         "c_lead_s": q(a["lead_s"]), "c_lead_m": q(a["lead_m"]), "c_lead_any_s": q(a["lead_any_s"]),
         "c_share_lead_ge_1s_of_first_crashes": float(np.mean(np.nan_to_num(np.array(a["lead_s"]), nan=-1) >= 1.0))
         if a["lead_s"] else None,
         "c_share_lead_ge_0.5s_of_first_crashes": float(np.mean(np.nan_to_num(np.array(a["lead_s"]), nan=-1) >= 0.5))
         if a["lead_s"] else None,
         "b_P_any_steps": a["P_any_steps"], "b_P_true_steps": a["P_true_steps"],
         "b_held_share_of_P_any": a["held_steps"] / max(1, a["P_any_steps"]),
         **{f"b_share_{k}": a[k] / max(1, a["P_any_steps"]) for k in ("trig_v1", "trig_v2", "ray_v1", "ray_v2")},
         "exposure_moving_steps_any_reduction": a["mov_any"] / max(1, a["mov_steps"]),
         "exposure_moving_steps_P_true": a["mov_true"] / max(1, a["mov_steps"]),
         "exposure_moving_mean_frac_approach_removed": a["mov_frac_app"] / max(1, a["mov_steps"]),
         "exposure_moving_mean_frac_planar_target_removed": a["mov_frac_planar"] / max(1, a["mov_steps"]),
         "exposure_turn_steps_any": a["turn_any"] / max(1, a["turn_steps"]),
         "exposure_noncrash_episode_steps_any": a["noncrash_any"] / max(1, a["noncrash_steps"]),
         "onsets": a["onsets"],
         "FU_share": {k: v / max(1, a["onsets"][k.split("_")[0]]) for k, v in a["fu"].items()},
         "crash_events": a["events"],
         "FS_share_P_false_whole_preceding_1s": {k: v / max(1, a["events"]) for k, v in a["fs"].items()},
         "FS_share_P_false_at_event_step": {k: v / max(1, a["events"]) for k, v in a["fs_at_crash"].items()},
         "T4_near_blocker_moving_cmd_points_at_blocker": {"n": a["t4"][0], "P_true": a["t4"][1] / max(1, a["t4"][0]),
                                                          "any_reduction": a["t4"][2] / max(1, a["t4"][0])}}
    if a["pay"]["push"]:
        push = np.concatenate(a["pay"]["push"])
        stop = np.concatenate(a["pay"]["stop"])
        nbb = np.concatenate(a["pay"]["nb"])
        ce = np.concatenate(a["pay"]["ceff"])
        pe = {"n_steps": int(len(push)), "planar_push_as_done": float(push.mean()), "planar_stop": float(stop.mean()),
              "planar_comply": PS.W_TRACK, "mean_target_speed": float(ce.mean()),
              "share_target_zero": float((ce < 1e-6).mean())}
        for W in (-0.5, -1.0):
            pe[f"W{W}"] = {"push": float((push + W * nbb).mean()), "stop_minus_push": float(
                stop.mean() - (push + W * nbb).mean()), "comply_minus_push": float(
                PS.W_TRACK - (push + W * nbb).mean()), "share_steps_stop_beats_push": float(
                (stop > push + W * nbb).mean())}
        r["e_payoff_moving_crash_steps_per_s"] = pe
    if a["pay_turn"]["push"]:
        push = np.concatenate(a["pay_turn"]["push"])
        stop = np.concatenate(a["pay_turn"]["stop"])
        nbb = np.concatenate(a["pay_turn"]["nb"])
        r["e_payoff_turn_crash_steps_per_s"] = {
            "n_steps": int(len(push)), **{f"W{W}": {"push": float((push + W * nbb).mean()), "stop": float(stop.mean()),
                                                    "stop_minus_push": float(stop.mean() - (push + W * nbb).mean())}
                                          for W in (-0.5, -1.0)}}
    r["e_precontact_per_s"] = {}
    for z, d in a["pre"].items():
        if d["cont"]:
            cont = np.concatenate(d["cont"])
            stp = np.concatenate(d["stop"])
            r["e_precontact_per_s"][z] = {"n_steps": int(len(cont)), "continue_as_done": float(cont.mean()),
                                          "stop": float(stp.mean()), "comply": PS.W_TRACK,
                                          "stop_minus_continue": float(stp.mean() - cont.mean()),
                                          "comply_minus_continue": float(PS.W_TRACK - cont.mean())}
    return r


def near_any_link(ep, R, crash, n):
    ei = ep["env_index"]
    names = [str(s) for s in crash["body_names"]]
    xy = crash["xy"][:n, ei].astype(np.float64)
    hd = crash["heading"][:n, ei].astype(np.float64)
    near = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
    ci = names.index("body")
    import torch
    pts = PS.stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                                torch.as_tensor(hd, dtype=torch.float32)).numpy()
    near[:, ci] = R.at(R.near, pts[..., 0], pts[..., 1], False).astype(bool).any(1)
    return near.any(1)


# ------------------------------------------------------------------------------------------------ blocker rows
def blocker_row(label, stamp, GRID, RAYS, gbref):
    rm = json.loads((stamp / "run_meta.json").read_text())
    holds = rm["hold_labels"]
    turn_ids = [i for i, h in enumerate(holds) if h.startswith("turn")]
    eps = AT.load_episodes(stamp)
    R = PS.Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    GB = PS.variants()[GBKEY]
    names = ["GB"] + list(VARIANTS)
    acc = {k: new_acc() for k in names}
    ycmp = {f"{k}": {"bs_turn": 0, "bs_turn_true": 0, "turn_steps": 0, "turn_true": 0, "onsets": 0, "tp": 0,
                     "mov_yact_steps": 0, "mov_yact_true": 0}
            for k in ["GB_disc1.61"] + [f"swept_H{H}_m{m}{d}" for H in YAW_H for m in YAW_M for d in ("", "_db1.0")]}
    agree = [0, 0, 0]
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(stamp, ep, crash)
        hit = PS.crash_bodysteps(ep, R, crash, n)
        st = hit.any(1)
        nb = hit.sum(1)
        tt = np.where(st)[0]
        turn = np.isin(A["seg"], turn_ids)
        near = near_any_link(ep, R, crash, n)
        pr = PS.predicate(R, A, GB)
        S = summarize(R, A, GRID, RAYS)
        act = np.linalg.norm(A["cmd"][:, :2], axis=1) >= PS.MIN_SPEED
        agree[0] += int(act.sum())
        agree[1] += int((act & (pr["raw"] == S["raw_gb_equiv"])).sum())
        agree[2] += int((act & pr["raw"]).sum())
        Vs = {"GB": gb_as_variant(pr, A)}
        for k, v in VARIANTS.items():
            Vs[k] = apply_variant(S, A, v)
        for k, V in Vs.items():
            accumulate(acc[k], V, A, hit, turn, near, S["cellN"], ep["dt"])
        # yaw comparison
        yact = np.abs(A["cmd"][:, 2]) >= PS.MIN_WZ
        ymaps = {"GB_disc1.61": pr["yaw"]}
        for H in YAW_H:
            for m in YAW_M:
                y = S[f"yaw_{H}_{m}"]
                ymaps[f"swept_H{H}_m{m}"] = y
                ymaps[f"swept_H{H}_m{m}_db1.0"] = debounce_bool(y, yact, A["seg"], 50)
        w_ = nb[tt]
        for k, y in ymaps.items():
            c = ycmp[k]
            c["bs_turn"] += int(w_[turn[tt]].sum())
            c["bs_turn_true"] += int((w_ * y[tt])[turn[tt]].sum())
            c["turn_steps"] += int(turn.sum())
            c["turn_true"] += int((turn & y).sum())
            mvy = act & yact & ~turn
            c["mov_yact_steps"] += int(mvy.sum())
            c["mov_yact_true"] += int((mvy & y).sum())
            for r0 in onsets(y & turn):
                e = r0
                while e < n and A["seg"][e] == A["seg"][r0]:
                    e += 1
                c["onsets"] += 1
                c["tp"] += int(st[r0:e].any())
    res = {"n_live": sum(1 for e in eps if e["n_steps"] > 1),
           "sampler_check_raw_corridor_agreement_vs_probe_slack_on_moving_steps": agree[1] / max(1, agree[0]),
           "sampler_check_moving_steps": agree[0]}
    for k in names:
        res[k] = finish(acc[k])
    res["yaw_compare"] = {k: {"turn_bodystep_share": c["bs_turn_true"] / max(1, c["bs_turn"]),
                              "turn_step_exposure": c["turn_true"] / max(1, c["turn_steps"]),
                              "moving_steps_with_wz_cmd_exposure": c["mov_yact_true"] / max(1, c["mov_yact_steps"]),
                              "turn_onsets": c["onsets"], "turn_onset_crash_in_hold": c["tp"] / max(1, c["onsets"])}
                          for k, c in ycmp.items()}
    # GB reproduction check against probe_slack.json
    g, ref = res["GB"], gbref.get(GBKEY, {})
    res["GB_vs_probe_slack"] = {k: [g.get(k2), ref.get(k)] for k, k2 in (
        ("a_share_bodysteps_P_true", "a_share_bodysteps_P_true"), ("first_crash_P_true", "first_crash_P_true"),
        ("b_share_trig_v1", "b_share_trig_v1"), ("b_share_trig_v2", "b_share_trig_v2"),
        ("b_share_ray_v1", "b_share_ray_v1"), ("b_share_ray_v2", "b_share_ray_v2"),
        ("exposure_moving_steps_P", "exposure_moving_steps_any_reduction"),
        ("exposure_turn_steps_P", "exposure_turn_steps_any"))}
    return res


def fp_row(label, stamp, GRID, RAYS, stride=2):
    eps = AT.load_episodes(stamp)
    R = PS.Ras(stamp / "site_rec" / "layers.npz")
    res = {"blocker_cells_in_raster": int(R.blk.sum())}
    cnt = {k: [0, 0, 0, 0] for k in VARIANTS}
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(stamp, ep, None)
        idx = np.arange(0, n, stride)
        B = {k: (A[k][idx] if isinstance(A[k], np.ndarray) and A[k].shape[:1] == (n,) else A[k]) for k in A}
        B["n"] = len(idx)
        S = summarize(R, B, GRID, RAYS)
        for k, v in VARIANTS.items():
            V = apply_variant(S, B, v)
            cnt[k][0] += B["n"]
            cnt[k][1] += int(V["P_any"].sum())
            cnt[k][2] += int(V["active"].sum())
            cnt[k][3] += int((V["active"] & V["P_any"]).sum())
    for k, c in cnt.items():
        res[k] = {"steps_sampled": c[0], "d_share_steps_P_any": c[1] / max(1, c[0]),
                  "d_share_moving_steps_P_any": c[3] / max(1, c[2])}
    return res


# ------------------------------------------------------------------------------------------------ stopping distance
def stopping():
    root = PS.ROWS / "SITE6_tstar"
    rows = sorted(p for p in glob.glob(str(root / "*" / "seed00*" / "*")) if "suite" not in p)
    out = {"rows": len(rows), "per_family": {}, "fwd_to_lat_l_x": {}}
    fam_of = lambda s: ("blockers" if "blockers" in s else "field_light" if "field_light" in s else
                        "field_hard" if "field_hard" in s else "site_nonblocker")
    rec = {}
    rec2 = {}
    curve_t = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    for p in rows:
        p = Path(p)
        rm = json.loads((p / "run_meta.json").read_text())
        hl = rm["hold_labels"]
        ib, it, i_f, il = hl.index("back"), hl.index("turn_l90"), hl.index("fwd"), hl.index("lat_l")
        sm = json.loads((p / "scenario_metrics.json").read_text())
        fam = fam_of(str(p))
        for e in sm["episodes"]:
            ei, n = int(e["env_index"]), int(e["n_steps"])
            if n < 2400:
                continue
            with np.load(p / "raw" / f"episode_{ei:02d}.npz") as z:
                seg = z["segment_id"][:n].astype(int)
                pos = z["root_pos_w"][:n, :2].astype(np.float64)
                q = z["root_quat_w"][:n]
                cmd = z["cmd_applied"][:n].astype(np.float64)
                done = z["done"][:n]
                vb = z["root_lin_vel_b"][:n, :2].astype(np.float64)
            hd = AT.quat_yaw(q)
            for (i_old, i_new, store, key) in ((ib, it, rec, fam), (i_f, il, rec2, fam)):
                ts = np.where((seg[1:] == i_new) & (seg[:-1] == i_old))[0]
                if not ts.size:
                    continue
                t0 = int(ts[0]) + 1
                w = int(round(3.0 / DT))
                if t0 + w >= n or done[t0 - 50:t0 + w].any():
                    continue
                cb = cmd[t0 - 1, :2]
                if np.linalg.norm(cb) < 0.1:
                    continue
                if i_new == it and np.linalg.norm(cmd[t0, :2]) > 0.02:
                    continue
                ch, sh = math.cos(hd[t0 - 1]), math.sin(hd[t0 - 1])
                cw = np.array([ch * cb[0] - sh * cb[1], sh * cb[0] + ch * cb[1]])
                cw /= np.linalg.norm(cw)
                seg_p = pos[t0:t0 + w + 1] - pos[t0]
                xpar = seg_p @ cw
                vel = np.diff(pos[t0 - 26:t0 + w + 1], axis=0) / DT
                ker = np.ones(5) / 5
                spd = np.convolve(np.linalg.norm(vel, axis=1), ker, mode="same")[25:]
                vpar = np.convolve(vel @ cw, ker, mode="same")[25:]
                v0 = float(np.linalg.norm(vel[:25], axis=1).mean())
                v0par = float((vel[:25] @ cw).mean())
                jp = int(np.argmax(xpar))
                below = np.where(spd < 0.05)[0]
                ts_ = int(below[0]) if below.size else None
                path = np.linalg.norm(np.diff(pos[t0:t0 + w + 1], axis=0), axis=1)
                store.setdefault(key, []).append({
                    "v0": v0, "v0_par": v0par, "stop_dist_par_m": float(xpar[jp]), "t_par_peak_s": jp * DT,
                    "t_speed_lt_0.05_s": (ts_ * DT) if ts_ is not None else np.nan,
                    "path_until_speed_lt_0.05_m": float(path[:ts_].sum()) if ts_ is not None else np.nan,
                    "curve_speed": [float(spd[min(len(spd) - 1, int(round(t / DT)))]) for t in curve_t],
                    "curve_vpar": [float(vpar[min(len(vpar) - 1, int(round(t / DT)))]) for t in curve_t],
                    "vb_speed_at_t0": float(np.linalg.norm(vb[t0 - 1]))})

    def summ(lst):
        if not lst:
            return {"n": 0}
        o = {"n": len(lst)}
        for k in ("v0", "v0_par", "stop_dist_par_m", "t_par_peak_s", "t_speed_lt_0.05_s",
                  "path_until_speed_lt_0.05_m"):
            v = np.array([d[k] for d in lst], float)
            o[k] = {**PS.q(v, (0.1, 0.5, 0.9)), "n_nan": int(np.isnan(v).sum())}
        cs = np.array([d["curve_speed"] for d in lst])
        cp = np.array([d["curve_vpar"] for d in lst])
        o["curve_t_s"] = list(curve_t)
        o["curve_speed_p50"] = [float(x) for x in np.median(cs, 0)]
        o["curve_speed_p90"] = [float(x) for x in np.quantile(cs, 0.9, 0)]
        o["curve_vpar_p50"] = [float(x) for x in np.median(cp, 0)]
        o["curve_vpar_p90"] = [float(x) for x in np.quantile(cp, 0.9, 0)]
        return o

    out["back_to_turn_l90"] = {k: summ(v) for k, v in rec.items()}
    out["back_to_turn_l90"]["pooled_excl_blockers"] = summ([d for k, v in rec.items() if k != "blockers" for d in v])
    out["fwd_to_lat_l_along_old_x"] = {k: summ(v) for k, v in rec2.items()}
    out["fwd_to_lat_l_along_old_x"]["pooled_excl_blockers"] = summ(
        [d for k, v in rec2.items() if k != "blockers" for d in v])
    return out


def main():
    t0 = time.time()
    PS.measure_knee()
    GRID = PointSet(grid_disc(GRID_R))
    RAYS = {k: PointSet(OL.scan_grid_points(k)) for k in ("v1", "v2")}
    ref = json.loads((REPLAN / "probe_slack.json").read_text())
    out = {"knee": dict(PS.KNEE), "variants": {k: {**v, "hold": list(v["hold"])} for k, v in VARIANTS.items()},
           "consts": {"grid_r": GRID_R, "grid_pts": int(len(GRID.p)), "W_half": W_HALF, "yaw_H": YAW_H,
                      "yaw_m": YAW_M, "yaw_primary": YAW_PRIMARY, "hyst_e": HYST_E, "engaged": ENGAGED,
                      "fu_h": FU_H, "fs_win": FS_WIN}}
    print("knee", PS.KNEE, "grid", len(GRID.p), flush=True)
    out["stopping"] = stopping()
    print("stopping", f"{time.time() - t0:.0f}s", json.dumps(out["stopping"]["back_to_turn_l90"].get(
        "pooled_excl_blockers", {}))[:800], flush=True)
    (REPLAN / "probe_graded.json").write_text(json.dumps(out, indent=1, default=float))
    out["blocker_rows"] = {}
    for label, stamp in PS.BLOCKER_STAMPS.items():
        out["blocker_rows"][label] = blocker_row(label, stamp, GRID, RAYS, ref["blocker_rows"][label])
        r = out["blocker_rows"][label]
        print(label, f"{time.time() - t0:.0f}s", json.dumps({k: {kk: vv for kk, vv in r[k].items() if kk in (
            "a_share_bodysteps_P_true", "first_crash_P_true", "b_share_trig_v1", "b_share_trig_v2",
            "exposure_moving_steps_any_reduction", "exposure_turn_steps_any")} for k in ["GB"] + list(VARIANTS)}),
              flush=True)
        print("  gbcheck", json.dumps(r["GB_vs_probe_slack"]), r[
            "sampler_check_raw_corridor_agreement_vs_probe_slack_on_moving_steps"], flush=True)
        (REPLAN / "probe_graded.json").write_text(json.dumps(out, indent=1, default=float))
    out["fp_rows"] = {}
    for label, stamp in PS.FP_STAMPS.items():
        out["fp_rows"][label] = fp_row(label, stamp, GRID, RAYS)
        print("fp", label, f"{time.time() - t0:.0f}s", json.dumps(out["fp_rows"][label])[:400], flush=True)
    (REPLAN / "probe_graded.json").write_text(json.dumps(out, indent=1, default=float))
    print("done", f"{time.time() - t0:.0f}s", flush=True)


def product_main(labels=None, out_path=None) -> dict:
    """PRODUCT MODE (module docstring): GB's rec-4 labels, T4 and yaw comparison through the product functions."""
    global VARIANTS
    t0 = time.time()
    PS.use_product()
    VARIANTS = {}
    GRID = PointSet(grid_disc(GRID_R))
    RAYS = {k: PointSet(OL.scan_grid_points(k)) for k in ("v1", "v2")}
    sref = json.loads((REPLAN / "probe_slack.json").read_text())
    gref = json.loads((REPLAN / "probe_graded.json").read_text())
    out = {"mode": "product", "knee": dict(PS.KNEE), "blocker_rows": {}, "compare": {}}
    for label, stamp in PS.BLOCKER_STAMPS.items():
        if labels and label not in labels:
            continue
        r = blocker_row(label, stamp, GRID, RAYS, sref["blocker_rows"][label])
        mine = {"GB": r["GB"], "yaw_compare_GB": r["yaw_compare"]["GB_disc1.61"]}
        out["blocker_rows"][label] = mine
        ref = gref["blocker_rows"][label]
        out["compare"][label] = {"GB": PS.leaf_compare(mine["GB"], ref["GB"]),
                                 "yaw_compare_GB": PS.leaf_compare(mine["yaw_compare_GB"],
                                                                   ref["yaw_compare"]["GB_disc1.61"])}
        print(label, f"{time.time() - t0:.0f}s", json.dumps({k: [c["leaves"], c["max_abs_diff"], len(c["over_tol"])]
                                                            for k, c in out["compare"][label].items()}), flush=True)
    out["field_check"] = dict(PS.FIELD_CHECK)
    out["max_abs_diff_all_rows"] = max((c["max_abs_diff"] for r in out["compare"].values() for c in r.values()),
                                       default=0.0)
    (out_path or REPLAN / "probe_graded_product.json").write_text(json.dumps(out, indent=1, default=float))
    print("PROBE_GRADED_PRODUCT", f"max |product - reference| {out['max_abs_diff_all_rows']:.3g}",
          f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    if "--product" in sys.argv[1:]:
        product_main(*PS.product_args(sys.argv[1:]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        PS.measure_knee = lambda: PS.KNEE.update(kx=0.6991992220108582, ky=1.2278764677178204,
                                                 kr=1.2990228371775552)
        PS.measure_knee()
        GRID = PointSet(grid_disc(GRID_R))
        RAYS = {k: PointSet(OL.scan_grid_points(k)) for k in ("v1", "v2")}
        stamp = PS.BLOCKER_STAMPS["tstar_es1"]
        eps = AT.load_episodes(stamp)[:6]
        R = PS.Ras(stamp / "site_rec" / "layers.npz")
        crash = AT.load_crash(stamp / "site_rec")
        t1 = time.time()
        for ep in eps:
            if ep["n_steps"] <= 1:
                continue
            A = PS.episode_arrays(stamp, ep, crash)
            S = summarize(R, A, GRID, RAYS)
            for k, v in VARIANTS.items():
                V = apply_variant(S, A, v)
                print(ep["env_index"], k, int(V["P_true"].sum()), int(V["P_any"].sum()), A["n"])
        print("smoke s", time.time() - t1)
    else:
        main()
