#!/usr/bin/env python3
"""Gap 2, part B: per-pixel image composition over the sensor-envelope grid.

Renders each candidate (fixed orientation) once per FOV at a 200x200 super-sampled pinhole grid (pixel-centre
sampling, tan-linear), first-hit per sub-ray against: 1-in thick leg links (plate/femur/tibia SDF from
cam_geometry), actuator capsules, footpad boxes (0.06x0.06x0.04, leg-plane aligned: guess), the body box and flat
ground.  Then classifies for every near/far/radial-planar and aggregates 2x2 -> 100x100, 4x4 -> 50x50
(binning modelled as area averaging of sub-rays: guess; iToF mixes in phasor space weighted by amplitude).
Run: ~/krabby/isaac_venv/bin/python compose_grid.py
"""
from __future__ import annotations
import itertools, json, math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geometry"))
import cam_geometry as g  # noqa: E402

OUT = Path(__file__).resolve().parent
SS = 200
FOVS = {"70x60": (70.0, 60.0), "66.6sq": (66.6, 66.6)}
NEARS = (0.15, 0.20)
FARS = (1.5, 2.0, 2.5)
MODELS = ("radial", "planar")
GRIDS = (100, 50)
SMAX = 3.0
STEP = 0.003
TOL = 0.0015
SLAB = 0.07
PAD_H = (0.03, 0.03, 0.02)
A_TOE = g.TIB_KNEE_A - g.L2
COMP = ["plate", "femur", "tibia_up", "tibia_low", "hip_act", "knee_act", "pad"]
LEGIDX = {lg: i for i, lg in enumerate(g.LEGS)}

# orientations: original best (baseline) and alternatives
CASES = {
    "F1_top": [(-20, 70, True), (-20, 50, True), (-20, 40, True)],
    "F1_mid": [(-20, 70, True), (-20, 50, True)],
    "F1_bot": [(-20, 70, True), (-20, 50, True)],
    "F2_y500": [(0, 60, False), (0, 50, False)],
    "F2_y550": [(0, 60, False)],
    "F3_y550": [(-20, 60, False), (-20, 50, False)],
    "F3_y590": [(-20, 60, False)],
    "F4b_drop_inboard": [(0, 60, False)],
    "F5_front_bot": [(0, 60, False), (0, 40, False), (0, 30, False)],
    "F5_front_top": [(0, 60, False), (0, 40, False)],
    "F5F6_rear_bot": [(0, 60, False), (0, 40, False)],
    "F6_rear_bot_y300": [(-20, 60, False), (-30, 50, False)],
}


def rays(f, r, dn, hf, vf):
    c = (np.arange(SS) + 0.5) / SS * 2 - 1
    th = np.tan(np.radians(hf / 2)) * c
    tv = np.tan(np.radians(vf / 2)) * c
    TH, TV = np.meshgrid(th, tv, indexing="xy")  # rows = image v (down), cols = image u (right)
    d = f[None, None] + TH[..., None] * r + TV[..., None] * dn
    cosax = 1.0 / np.linalg.norm(d, axis=-1)
    return (d * cosax[..., None]).reshape(-1, 3), cosax.ravel()


def box_hit(L0, D, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - L0) / D
        t2 = (hi - L0) / D
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0)) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0), np.inf)


def leg_hits(lens, D, tg, poses):
    """returns s_first (R,) and label (R,) = leg*10 + comp index, for leg hits only."""
    R = len(D)
    best = np.full(R, np.inf)
    lab = np.full(R, -1)
    for lg, (yw, h, k) in poses.items():
        Lg = g.LEGS[lg]
        gm = Lg["alpha"] + yw
        nrm = g.rotz(gm) @ np.array([1.0, 0, 0])
        M = np.array([Lg["mx"], Lg["sy"] * g.WALL, 0.0])
        t0 = (lens - M) @ nrm
        dt = D @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            sa = (-SLAB - t0) / dt
            sb = (SLAB - t0) / dt
        lo = np.where(np.abs(dt) < 1e-9, 0.0 if abs(t0) < SLAB else np.inf, np.minimum(sa, sb))
        hi = np.where(np.abs(dt) < 1e-9, SMAX if abs(t0) < SLAB else -np.inf, np.maximum(sa, sb))
        lo = np.maximum(lo, 0.0)
        hi = np.minimum(np.minimum(hi, tg), SMAX)
        m = np.maximum(np.ceil((hi - lo) / STEP).astype(int) + 1, 0)
        m = np.where(hi > lo, m, 0)
        idx = np.repeat(np.arange(R), m)
        if len(idx) == 0:
            continue
        start = np.repeat(np.cumsum(m) - m, m)
        j = np.arange(len(idx)) - start
        s = lo[idx] + j * STEP
        P = lens[None] + s[:, None] * D[idx]
        t, u, z = g.to_leg_plane(P, lg, yw)
        tz = np.maximum(np.abs(t) - g.HALF_T, 0.0)
        dist = {}
        a, b = g.link_local("plate", u, z, h, k)
        dist["plate"] = np.sqrt(np.maximum(g.SDFS["plate"](a, b), 0) ** 2 + tz ** 2)
        a, b = g.link_local("femur", u, z, h, k)
        dist["femur"] = np.sqrt(np.maximum(g.SDFS["femur"](a, b), 0) ** 2 + tz ** 2)
        a, b = g.link_local("tibia", u, z, h, k)
        dtib = np.sqrt(np.maximum(g.SDFS["tibia"](a, b), 0) ** 2 + tz ** 2)
        low = a < A_TOE + 0.30
        dist["tibia_up"] = np.where(low, np.inf, dtib)
        dist["tibia_low"] = np.where(low, dtib, np.inf)
        (hA, hB, hr), (kA, kB, kr) = g.actuator_segments(h, k)
        dist["hip_act"] = np.sqrt(np.maximum(g.pt_seg2(u, z, hA, hB) - hr, 0) ** 2 + np.maximum(np.abs(t) - hr, 0) ** 2)
        dist["knee_act"] = np.sqrt(np.maximum(g.pt_seg2(u, z, kA, kB) - kr, 0) ** 2 + np.maximum(np.abs(t) - kr, 0) ** 2)
        toe = g.leg_points(lg, yw, h, k)["toe"]
        _, ut, zt = g.to_leg_plane(toe[None], lg, yw)
        dist["pad"] = np.where((np.abs(t) <= PAD_H[0]) & (np.abs(u - ut[0]) <= PAD_H[1]) & (np.abs(z - zt[0]) <= PAD_H[2]), 0.0, np.inf)
        for ci, cn in enumerate(COMP):
            hit = dist[cn] <= TOL
            if not hit.any():
                continue
            sh = np.full(R, np.inf)
            np.minimum.at(sh, idx[hit], s[hit])
            upd = sh < best
            best[upd] = sh[upd]
            lab[upd] = LEGIDX[lg] * 10 + ci
    return best, lab


def render(lens, D, H, poses):
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (-H - lens[2]) / D[:, 2]
    tg = np.where(tg > 0, tg, np.inf)
    tb = box_hit(lens, D, np.array([-g.BX, -g.BY, -g.BZ]), np.array([g.BX, g.BY, g.BZ]))
    tl, lab = leg_hits(lens, D, np.minimum(tg, tb), poses)
    s = np.minimum(np.minimum(tl, tb), tg)
    kind = np.where(s == tl, 1, np.where(s == tb, 2, np.where(np.isfinite(tg), 0, 3)))  # 0 ground 1 leg 2 body 3 none
    return s, kind, lab


def classify(s, kind, lab, cosax, near, far, model, grid, tl_idx):
    d = s if model == "radial" else s * cosax
    valid = np.isfinite(d) & (d >= near) & (d <= far)
    # sub-ray class: 0 ground-valid 1 leg-valid 2 leg-near-invalid 3 body 4 far/none 5 ground-near-invalid
    c = np.full(len(s), 4)
    c[(kind == 0) & valid] = 0
    c[(kind == 0) & np.isfinite(d) & (d < near)] = 5
    c[(kind == 1) & valid] = 1
    c[(kind == 1) & (d < near)] = 2
    c[(kind == 1) & (d > far)] = 4
    c[kind == 2] = 3
    b = SS // grid
    C = c.reshape(SS, SS).reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(grid, grid, b * b)
    counts = np.stack([(C == k).sum(-1) for k in range(6)], -1)
    maj = counts.argmax(-1)
    legcov = (counts[..., 1] + counts[..., 2]) / (b * b)
    DD = np.where(np.isfinite(s), s, SMAX).reshape(SS, SS).reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(grid, grid, b * b)
    spread = DD.max(-1) - DD.min(-1)
    out = {nm: round(float((maj == k).mean()), 4) for k, nm in enumerate(
        ["ground", "leg", "leg_near_invalid", "body", "far_wasted", "ground_near_invalid"])}
    out["leg_any_px_frac"] = round(float((legcov > 0).mean()), 4)
    out["leg_clean_px_frac"] = round(float((counts[..., 1] == b * b).mean()), 4)
    out["mixed_edge_px_frac"] = round(float(((legcov > 0) & (legcov < 1) & (spread > 0.05)).mean()), 4)
    # per target leg: pad px (pad majority) and lower-tibia px (any >=50% coverage, valid)
    L = lab.reshape(SS, SS).reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(grid, grid, b * b)
    Vl = (c == 1).reshape(SS, SS).reshape(grid, b, grid, b).transpose(0, 2, 1, 3).reshape(grid, grid, b * b)
    per = {}
    for lg in tl_idx:
        li = LEGIDX[lg]
        padc = ((L == li * 10 + COMP.index("pad")) & Vl).sum(-1) / (b * b)
        tibc = ((L == li * 10 + COMP.index("tibia_low")) & Vl).sum(-1) / (b * b)
        per[g.LEGS[lg]["label"]] = dict(pad_px50=int((padc >= 0.5).sum()), pad_px_any=int((padc > 0).sum()),
                                        pad_px_eq=round(float(padc.sum()), 2),
                                        tiblow_px50=int((tibc >= 0.5).sum()), tiblow_px_eq=round(float(tibc.sum()), 1),
                                        tiblow_cols_max=int(((tibc >= 0.5).sum(1)).max()))
    out["per_leg"] = per
    return out


def scen_poses(H):
    hh, kk, _ = g.stance_ik(H)
    S = {"all_yaw0": {lg: (0.0, hh, kk) for lg in g.LEGS}}
    if H == 1.09:
        r25 = math.radians(25)
        S["mid_yaw+25"] = {lg: ((r25 if lg == "MR" else 0.0), hh, kk) for lg in g.LEGS}
        S["mid_yaw-25"] = {lg: ((-r25 if lg == "MR" else 0.0), hh, kk) for lg in g.LEGS}
        S["rear_yaw+25_mid-25"] = {lg: ((r25 if lg == "FR" else (-r25 if lg == "MR" else 0.0)), hh, kk) for lg in g.LEGS}
    return S


def job(arg):
    cn, orient, fvname = arg
    c = g.CANDS[cn]
    yaw, pitch, por = orient
    H_F, V_F = FOVS[fvname]
    hf, vf = (V_F, H_F) if por else (H_F, V_F)
    f, r, dn = g.cam_frame(c["base"], yaw, pitch, por)
    _, lens, _, _ = g.place_camera(np.array(c["S"], float), np.array(c["n"], float), f, r, dn, por)
    D, cosax = rays(f, r, dn, hf, vf)
    tl = g.target_legs(c["fam"]) if c["fam"] == "side" else ["FR", "MR", "RR", "FL", "ML", "RL"]
    res = {}
    for H in (0.72, 1.09, 1.35):
        for sn, poses in scen_poses(H).items():
            s, kind, lab = render(lens, D, H, poses)
            for near, far, md, grid in itertools.product(NEARS, FARS, MODELS, GRIDS):
                o = classify(s, kind, lab, cosax, near, far, md, grid, tl)
                res[f"{H}|{sn}|{near}|{far}|{md}|{grid}"] = o
    return f"{cn}|{yaw},{pitch},{'POR' if por else 'LAN'}|{fvname}", res


if __name__ == "__main__":
    jobs = [(cn, o, fv) for cn, os_ in CASES.items() for o in os_ for fv in FOVS]
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        import time
        t = time.time(); k, r = job(("F3_y550", (-20, 60, False), "70x60")); print(time.time() - t)
        for kk in ("1.09|all_yaw0|0.15|1.5|radial|100", "1.09|all_yaw0|0.15|1.5|radial|50", "0.72|all_yaw0|0.15|1.5|radial|100"):
            print(kk, json.dumps(r[kk]))
        sys.exit()
    with Pool(16) as p:
        out = dict(p.map(job, jobs, chunksize=1))
    (OUT / "compose_grid.json").write_text(json.dumps(out))
    print("done")
