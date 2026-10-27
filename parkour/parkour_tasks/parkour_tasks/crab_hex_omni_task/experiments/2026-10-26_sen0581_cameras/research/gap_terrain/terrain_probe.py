#!/usr/bin/env python3
"""gap0: which candidate terrain features land in the teacher scan AND inside the SEN0581 rig frusta.

CPU-only, read-only on the repo. Reuses the geometry domain's body/leg/camera model
(../geometry/cam_geometry.py: body frame x fwd, y left, z up, ground at z = -H for root height H).

Scan (repo facts): GridPatternCfg size [2.4, 3.4] res 0.3, ray_alignment yaw, offset (0,0,20) on chassis/body
-> x in arange(-1.2, 1.2, 0.3) (9), y in arange(-1.7, 1.7, 0.3) (12) = 108 points, yaw-aligned body frame.
scan value = body_z - hit_z - 0.3 clipped to [-1, 1] (parkour_isaaclab/envs/mdp/observations.py:191-198).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

GEO = Path(__file__).resolve().parent.parent / "geometry"
sys.path.insert(0, str(GEO))
import cam_geometry as cg  # noqa: E402

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(20261026)

SX = np.arange(-1.2, 1.2 + 1e-9, 0.3)
SY = np.arange(-1.7, 1.7 + 1e-9, 0.3)
SCAN = np.stack(np.meshgrid(SX, SY, indexing="ij"), -1).reshape(-1, 2)  # 108 x 2
assert len(SCAN) == 108

REP = json.loads((GEO / "cam_geometry_report.json").read_text())


def cam_from_report(name, mirror=False):
    c = cg.CANDS[name]
    t = REP["candidates"][name]["top"][0]
    yaw, pitch, por = t["yaw"], t["pitch_down"], t["portrait"]
    f, r, dn = cg.cam_frame(c["base"], yaw, pitch, por)
    S = np.array(c["S"], float)
    n = np.array(c["n"], float)
    C, lens, env, ext = cg.place_camera(S, n, f, r, dn, por)
    if mirror:  # reflect through y = 0
        M = np.diag([1.0, -1.0, 1.0])
        lens, f, r, dn = M @ lens, M @ f, M @ r, M @ dn
    return dict(name=name + ("_R" if mirror else "_L" if c["fam"] == "side" else ""), lens=lens, f=f, r=r, dn=dn,
                por=por, yaw=yaw, pitch=pitch)


RIGS = {
    "RA_F3+ends": [("F3_y550", False), ("F3_y550", True), ("F5_front_bot", False), ("F5F6_rear_bot", False)],
    "RB_F1bot+ends": [("F1_bot", False), ("F1_bot", True), ("F5_front_bot", False), ("F5F6_rear_bot", False)],
    "RC_F2y500+ends": [("F2_y500", False), ("F2_y500", True), ("F5_front_bot", False), ("F5F6_rear_bot", False)],
    "RD_F3+F2_noends": [("F3_y550", False), ("F3_y550", True), ("F2_y500", False), ("F2_y500", True)],
}
RIG_CAMS = {k: [cam_from_report(n, m) for n, m in v] for k, v in RIGS.items()}


def visible(P, cams):
    """P (N,3) body frame -> bool (N,) inside the valid frustum (FOV + 0.15-1.5 m radial) of any camera.
    No self-occlusion (the geometry domain measured legs fill 23-26 % of F3 images; see its report)."""
    out = np.zeros(len(P), bool)
    for c in cams:
        _, ok, _ = cg.in_view(P, c["lens"], c["f"], c["r"], c["dn"], c["por"])
        out |= ok
    return out


def feet(H):
    h, k, _ = cg.stance_ik(H)
    return np.array([cg.leg_points(lg, 0.0, h, k)["toe"][:2] for lg in cg.LEGS])


def approach_zone(H, theta, d0, d1, half_w=0.10, step=0.02):
    """ground points d0..d1 m ahead of each foot along travel direction theta, +-half_w lateral."""
    u = np.array([math.cos(theta), math.sin(theta)])
    v = np.array([-u[1], u[0]])
    a = np.arange(d0, d1 + 1e-9, step)
    b = np.arange(-half_w, half_w + 1e-9, step)
    A, B = np.meshgrid(a, b, indexing="ij")
    pts = []
    for ft in feet(H):
        pts.append(ft + A.reshape(-1, 1) * u + B.reshape(-1, 1) * v)
    return np.concatenate(pts)


def ground3(xy, H, z_feat=0.0):
    return np.column_stack([xy, np.full(len(xy), -H + z_feat)])


HEIGHTS = (0.72, 1.09, 1.35)
DIRS = {"fwd": 0.0, "diag": math.pi / 4, "side_l": math.pi / 2, "back": math.pi, "side_r": -math.pi / 2}

report = {"feet_xy": {H: feet(H).round(3).tolist() for H in HEIGHTS}, "rigs": {}, "features": {}}

# ------------------------------------------------------------------ 1. rig coverage of scan cells + foot zones
for rk, cams in RIG_CAMS.items():
    rr = {}
    for H in HEIGHTS:
        row = {}
        for zf in (0.0, 0.20, -0.30):
            row[f"scan_cells_visible_z{zf:+.2f}"] = int(visible(ground3(SCAN, H, zf), cams).sum())
        for dn_, th in DIRS.items():
            near = approach_zone(H, th, 0.05, 0.60)
            far = approach_zone(H, th, 0.60, 1.20)
            row[f"near_{dn_}"] = round(float(visible(ground3(near, H), cams).mean()), 3)
            row[f"far_{dn_}"] = round(float(visible(ground3(far, H), cams).mean()), 3)
            row[f"near_{dn_}_top0.20"] = round(float(visible(ground3(near, H, 0.20), cams).mean()), 3)
        rr[H] = row
    report["rigs"][rk] = dict(cams=[(c["name"], c["yaw"], c["pitch"], bool(c["por"])) for c in cams], per_H=rr)

# ------------------------------------------------------------------ 2. features: scan hits + rig visibility
# footprint generators: (length, width) samplers. Placement: the footprint must overlap a random FOOT
# approach point (feature relevant to the next step), random yaw.


def box_contains(pts, cx, cy, yaw, L, W):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(lx) <= L / 2) & (np.abs(ly) <= W / 2)


def sample_box_pts(cx, cy, yaw, L, W, step=0.03):
    a = np.arange(-L / 2, L / 2 + 1e-9, step)
    b = np.arange(-W / 2, W / 2 + 1e-9, step)
    A, B = np.meshgrid(a, b, indexing="ij")
    c, s = math.cos(yaw), math.sin(yaw)
    x = cx + c * A.ravel() - s * B.ravel()
    y = cy + s * A.ravel() + c * B.ravel()
    return np.column_stack([x, y])


FEATS = {
    # today's field kinds (omni_terrains_cfg.py:85-87), any height
    "bar_default_1-2x0.16-0.32": lambda: (rng.uniform(1.0, 2.0), rng.uniform(0.16, 0.32)),
    "slab_or_pit_default_0.6-1.2sq": lambda: (lambda a: (a, a))(rng.uniform(0.6, 1.2)),
    # KRABBY_FIELD_SIZE_SCALE (0.25, 1.5] applied to all three ranges (omni_terrain_knobs.py:448-456, :577-580)
    "bar_x1.5_1.5-3x0.24-0.48": lambda: (rng.uniform(1.5, 3.0), rng.uniform(0.24, 0.48)),
    "pit_x0.5_0.3-0.6sq": lambda: (lambda a: (a, a))(rng.uniform(0.3, 0.6)),
    "pit_x0.6_0.36-0.72sq": lambda: (lambda a: (a, a))(rng.uniform(0.36, 0.72)),
    # code change: a bar-shaped PIT (trench / gap) -- not a kind today
    "trench_1.5-3x0.30-0.45": lambda: (rng.uniform(1.5, 3.0), rng.uniform(0.30, 0.45)),
    "trench_1.5-3x0.20-0.30": lambda: (rng.uniform(1.5, 3.0), rng.uniform(0.20, 0.30)),
}

N = 4000
for fk, gen in FEATS.items():
    hits = []
    vis = {rk: {H: [] for H in HEIGHTS} for rk in RIG_CAMS}
    for i in range(N):
        L, W = gen()
        yaw = rng.uniform(0, math.pi)
        H = 1.09
        # anchor: a random point in a random foot's near approach zone, any direction
        th = rng.uniform(-math.pi, math.pi)
        zone = approach_zone(H, th, 0.05, 0.60)
        p = zone[rng.integers(len(zone))]
        # feature centre = anchor offset by a random point inside the footprint
        ox, oy = rng.uniform(-L / 2, L / 2), rng.uniform(-W / 2, W / 2)
        c, s = math.cos(yaw), math.sin(yaw)
        cx, cy = p[0] - (c * ox - s * oy), p[1] - (s * ox + c * oy)
        hits.append(int(box_contains(SCAN, cx, cy, yaw, L, W).sum()))
        if i < 600:
            fp = sample_box_pts(cx, cy, yaw, L, W)
            for rk, cams in RIG_CAMS.items():
                for Hh in HEIGHTS:
                    vis[rk][Hh].append(float(visible(ground3(fp, Hh), cams).mean()))
    hits = np.array(hits)
    report["features"][fk] = dict(
        scan_hits_mean=round(float(hits.mean()), 2), p_scan_ge1=round(float((hits >= 1).mean()), 3),
        p_scan_ge2=round(float((hits >= 2).mean()), 3),
        rig_vis={rk: {H: dict(mean_frac=round(float(np.mean(v)), 3), p_any=round(float(np.mean(np.array(v) > 0)), 3),
                               p_ge50=round(float(np.mean(np.array(v) >= 0.5)), 3))
                      for H, v in d.items()} for rk, d in vis.items()})

# ------------------------------------------------------------------ 3. scan saturation per body height
sat = {}
for H in (0.72, 0.85, 1.0, 1.09, 1.2, 1.35):
    flat = H - 0.3
    sat[H] = dict(flat_value=round(flat, 3), clipped_on_flat=flat >= 1.0,
                  max_resolvable_pit_depth_m=round(max(0.0, 1.0 - flat), 3),
                  max_resolvable_obstacle_h_m=round(flat + 1.0, 3))
report["scan_saturation"] = sat

# ------------------------------------------------------------------ 4. kinematic toe-lift headroom (stance IK, toe at height dz)
lift = {}
for H in (0.72, 1.09, 1.35):
    row = {}
    for dz in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        h, k, _ = cg.stance_ik(H - dz)
        inbox = cg.HIP_LIM[0] <= h <= cg.HIP_LIM[1] and cg.KNEE_LIM[0] <= k <= cg.KNEE_LIM[1]
        row[dz] = dict(hip_deg=round(math.degrees(h), 1), knee_deg=round(math.degrees(k), 1), in_sim_limits=bool(inbox),
                       linkage_reachable=bool(cg.reachable(h, k)))
    lift[H] = row
report["toe_lift_static_ik"] = lift

(OUT / "terrain_probe.json").write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str))
