#!/usr/bin/env python3
"""Crab hex depth-camera mount geometry probe (CPU numpy only, read-only on the repo).

Body frame = chassis/body = articulation root: x forward (+x = travel), y left, z up, origin at the
body centre (cameras.yaml v0 convention). NOTE the USD leg NAMES are flipped vs this frame: USD row
"F" sits at -x (body-frame REAR), row "R" at +x (body-frame FRONT); USD "L" legs at -y (body RIGHT),
"R" legs at +y (body LEFT).  So the body-LEFT (+y) side carries USD FR (x=-0.292, rear-left),
MR (x=0, mid-left), RR (x=+0.292, front-left).

Run:  ~/krabby/isaac_venv/bin/python cam_geometry.py  (needs numpy + torch for the linkage module)
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

MDP = Path("/home/nickmagus/krabby/krabby-research/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp")
sys.path.insert(0, str(MDP))
import crab_hex_dimensions as dims  # noqa: E402
import crab_hex_leg_profiles as prof  # noqa: E402

try:
    import torch  # noqa: E402
    import crab_hex_linkage as link  # noqa: E402
except Exception:  # pragma: no cover
    link = None

OUT = Path(__file__).resolve().parent
IN = dims.IN_TO_M
BX, BY, BZ = (s / 2.0 for s in dims.BODY_SIZE_M)  # half sizes 0.3556, 0.6096, 0.15875
WALL = dims.LEG_MOUNT_Y_M
PZ = dims.FEMUR_PIVOT_Z_M
PU = dims.FEMUR_PIVOT_OUTBOARD_M
L1 = dims.FEMUR_HINGE_TO_HINGE_M
L2 = dims.TIBIA_KNEE_TO_TOE_M
HALF_T = dims.PLY_THICKNESS_IN * IN / 2.0
PAD_HALF_Z = 0.02  # footpad Cube size 1, scale (0.06, 0.06, 0.04) -> bottom 0.02 below the toe point
SPLAY = math.radians(dims.OUTER_ROW_SPLAY_DEG)
OUTER_X = (dims.BODY_LENGTH_X_IN / 2.0 - dims.OUTER_LEG_AXIS_FROM_BODY_END_IN) * IN  # 0.2921

# sensor (DFRobot SEN0581 per the product page): 100x100 depth, 70 H x 60 V, 0.15-1.5 m
HFOV, VFOV = 70.0, 60.0
RMIN, RMAX = 0.15, 1.5
PIX = 100
BOX = (0.04070, 0.02325, 0.01050)  # (camera-right, camera-down, optical axis) for LANDSCAPE; guess
BRACKET = 0.010

# ---------------------------------------------------------------- legs
ROWX = {"F": -OUTER_X, "M": 0.0, "R": OUTER_X}
ROWS = {"F": -1.0, "M": 0.0, "R": 1.0}
LEGS = {}
for nm in ("FL", "FR", "ML", "MR", "RL", "RR"):
    sy = -1.0 if nm[1] == "L" else 1.0
    alpha = -ROWS[nm[0]] * sy * SPLAY
    body_lbl = {"F": "rear", "M": "mid", "R": "front"}[nm[0]] + "-" + ("right" if sy < 0 else "left")
    LEGS[nm] = dict(mx=ROWX[nm[0]], sy=sy, alpha=alpha, label=body_lbl)

HIP_DEF = link.hip_default_rad() if link else 0.02717
KNEE_DEF = link.knee_default_left_rad() if link else 0.31021
HIP_LIM = tuple(math.radians(v) for v in dims.HIP_SIM_LIMITS_DEG)
KNEE_LIM = tuple(math.radians(v) for v in dims.KNEE_SIM_LIMITS_LEFT_DEG)
YAW_THROW = math.radians(dims.YAW_THROW_DEG)


def rotz(g):
    c, s = np.cos(g), np.sin(g)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- link polygons + SDF grids
def poly_m(raw):
    return np.array([(a * IN, b * IN) for a, b in raw], dtype=np.float64)


POLY = {"plate": poly_m(prof.HIP_OUTLINE_IN), "femur": poly_m(prof.FEMUR_OUTLINE_IN),
        "tibia": poly_m(prof.TIBIA_OUTLINE_IN)}
TIB_KNEE_A = 12.835 * IN
FEM_PIVOT_A = -11.5 * IN


def seg_dist(px, py, poly):
    d = np.full(px.shape, np.inf)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0.0, 1.0)
        d = np.minimum(d, np.hypot(px - ax - t * vx, py - ay - t * vy))
    return d


def inside(px, py, poly):
    res = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        res ^= cond & (px < xint)
    return res


class SDF:
    def __init__(self, poly, res=0.003, margin=0.35):
        self.lo = poly.min(0) - margin
        hi = poly.max(0) + margin
        self.res = res
        self.n = np.ceil((hi - self.lo) / res).astype(int) + 1
        ga = self.lo[0] + res * np.arange(self.n[0])
        gb = self.lo[1] + res * np.arange(self.n[1])
        A, B = np.meshgrid(ga, gb, indexing="ij")
        d = seg_dist(A, B, poly)
        d[inside(A, B, poly)] *= -1.0
        self.g = d
        self.margin = margin

    def __call__(self, a, b):
        fa = (a - self.lo[0]) / self.res
        fb = (b - self.lo[1]) / self.res
        out = (fa < 0) | (fb < 0) | (fa > self.n[0] - 1) | (fb > self.n[1] - 1)
        ia = np.clip(fa, 0, self.n[0] - 1.001)
        ib = np.clip(fb, 0, self.n[1] - 1.001)
        i0, j0 = ia.astype(int), ib.astype(int)
        ta, tb = ia - i0, ib - j0
        g = self.g
        v = (g[i0, j0] * (1 - ta) * (1 - tb) + g[i0 + 1, j0] * ta * (1 - tb)
             + g[i0, j0 + 1] * (1 - ta) * tb + g[i0 + 1, j0 + 1] * ta * tb)
        return np.where(out, np.maximum(v, self.margin), v)


SDFS = {k: SDF(v) for k, v in POLY.items()}


def densify(poly, step=0.01):
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        m = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + (b - a) * j / m for j in range(m))
    return np.array(out)


DENSE = {k: densify(v) for k, v in POLY.items()}


def link_to_plane(name, a, b, h, k):
    """link-polygon (a,b) -> leg-plane (u,z) (inverse of link_local)."""
    if name == "femur":
        al = a - FEM_PIVOT_A
        return PU + al * np.cos(h) + b * np.sin(h), PZ - al * np.sin(h) + b * np.cos(h)
    if name == "tibia":
        uk, zk = PU + L1 * np.cos(h), PZ - L1 * np.sin(h)
        ph = h + k
        sl = a - TIB_KNEE_A
        return uk + sl * np.sin(ph) - b * np.cos(ph), zk + sl * np.cos(ph) + b * np.sin(ph)
    raise KeyError(name)


def penetrates_body(leg, yaw, h, k, tol=0.005):
    for nm in ("femur", "tibia"):
        P = DENSE[nm]
        u, z = link_to_plane(nm, P[:, 0], P[:, 1], h, k)
        X = from_leg_plane(np.zeros_like(u), u, z, leg, yaw)
        if np.any((np.abs(X[:, 0]) < BX - tol) & (np.abs(X[:, 1]) < BY - tol) & (np.abs(X[:, 2]) < BZ - tol)):
            return True
    return False


# leg-plane coordinates: (t, u, z): t along the plane normal (rotated x), u outboard from the wall, z body z
def to_leg_plane(q, leg, yaw):
    """q (...,3) body points -> (t,u,z) in the leg plane for joint yaw `yaw` (scalar)."""
    L = LEGS[leg]
    g = L["alpha"] + yaw
    rel = q - np.array([L["mx"], L["sy"] * WALL, 0.0])
    R = rotz(-g)
    r = rel @ R.T
    return r[..., 0], L["sy"] * r[..., 1], r[..., 2]


def from_leg_plane(t, u, z, leg, yaw):
    L = LEGS[leg]
    g = L["alpha"] + yaw
    loc = np.stack([t, L["sy"] * u, z], -1)
    return loc @ rotz(g).T + np.array([L["mx"], L["sy"] * WALL, 0.0])


def link_local(name, u, z, h, k):
    """leg-plane (u,z) -> link-polygon (a,b)."""
    if name == "plate":
        return z, 2.5 * IN - u
    if name == "femur":
        du, dz = u - PU, z - PZ
        along = du * np.cos(h) - dz * np.sin(h)
        b = du * np.sin(h) + dz * np.cos(h)
        return along + FEM_PIVOT_A, b
    if name == "tibia":
        uk, zk = PU + L1 * np.cos(h), PZ - L1 * np.sin(h)
        ph = h + k
        du, dz = u - uk, z - zk
        s = du * np.sin(ph) + dz * np.cos(ph)
        b = -du * np.cos(ph) + dz * np.sin(ph)
        return s + TIB_KNEE_A, b
    raise KeyError(name)


def actuator_segments(h, k):
    """(u,z) endpoints of the hip and knee linear actuators in the leg plane (estimates; radius guessed)."""
    hipA = np.array([PU + link.HIP_ANCHOR_U_M, PZ - link.HIP_ANCHOR_D_M]) if link else np.array([PU, PZ + 0.5334])
    fa = 0.1204
    hipB = np.array([PU + fa * np.cos(h), PZ - fa * np.sin(h)])
    kA = np.array([PU + 2.333 * IN, PZ + 2.5 * IN])
    uk, zk = PU + L1 * np.cos(h), PZ - L1 * np.sin(h)
    ph = h + k
    kB = np.array([uk + 0.0762 * np.sin(ph), zk + 0.0762 * np.cos(ph)])
    return (hipA, hipB, 0.030), (kA, kB, 0.025)


def pt_seg2(pu, pz, A, B):
    v = B - A
    t = np.clip(((pu - A[0]) * v[0] + (pz - A[1]) * v[1]) / (v @ v), 0, 1)
    return np.hypot(pu - A[0] - t * v[0], pz - A[1] - t * v[1])


def leg_points(leg, yaw, h, k):
    """pivot, knee, toe (footpad centre) body positions for a pose (left-convention angles)."""
    uk, zk = PU + L1 * math.cos(h), PZ - L1 * math.sin(h)
    ph = h + k
    ut, zt = uk - L2 * math.sin(ph), zk - L2 * math.cos(ph)
    P = from_leg_plane(np.zeros(3), np.array([PU, uk, ut]), np.array([PZ, zk, zt]), leg, yaw)
    return dict(pivot=P[0], knee=P[1], toe=P[2])


def tibia_line(leg, yaw, h, k, lengths):
    """points on the tibia centreline at distances `lengths` above the toe."""
    uk, zk = PU + L1 * math.cos(h), PZ - L1 * math.sin(h)
    ph = h + k
    s = L2 - np.asarray(lengths)
    u = uk - s * math.sin(ph)
    z = zk - s * math.cos(ph)
    return from_leg_plane(np.zeros_like(u), u, z, leg, yaw)


def stance_ik(H, lateral=None):
    """(hip, knee) left-convention with the footpad centre on flat ground at root height H and the toe
    `lateral` outboard of the femur pivot (default = the default pose's value)."""
    if lateral is None:
        uk = PU + L1 * math.cos(HIP_DEF)
        lateral = uk - L2 * math.sin(HIP_DEF + KNEE_DEF) - PU
    tz = -(H - PAD_HALF_Z) - PZ  # toe z rel pivot
    tu = lateral
    d = math.hypot(tu, tz)
    c_int = (L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2)
    interior = math.acos(max(-1, min(1, c_int)))
    k = math.pi / 2 - interior
    ang_t = math.atan2(-tz, tu)  # below horizontal
    c_p = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d)
    h = ang_t - math.acos(max(-1, min(1, c_p)))  # knee-up branch
    return h, k, lateral


def reachable(h, k):
    if link is None:
        return True
    th = torch.tensor(h, dtype=torch.float64)
    tk = torch.tensor(k, dtype=torch.float64)
    lh = float(link.hip_actuator_length(th))
    lk = float(link.knee_actuator_length(th, tk))
    return (link.HIP_LEN_MIN_M - 1e-6 <= lh <= link.HIP_LEN_MAX_M + 1e-6) and (
        link.KNEE_LEN_MIN_M - 1e-6 <= lk <= link.KNEE_LEN_MAX_M + 1e-6)


# ---------------------------------------------------------------- camera
def cam_frame(base_dir, yaw_deg, pitch_deg, portrait):
    """ROS axes (fwd, right, down) for a camera whose horizontal heading is base_dir rotated by yaw
    (positive = counter-clockwise seen from above) then pitched down by pitch."""
    b = rotz(math.radians(yaw_deg)) @ np.asarray(base_dir, float)
    p = math.radians(pitch_deg)
    f = math.cos(p) * b + math.sin(p) * np.array([0, 0, -1.0])
    up = np.array([0, 0, 1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    if portrait:  # rotate the sensor 90 deg about the optical axis
        r, dn = dn, -r
    return f, r, dn


def fovs(portrait):
    return (VFOV, HFOV) if portrait else (HFOV, VFOV)


def place_camera(S, n, f, r, dn, portrait):
    """box centre + lens + envelope points for a camera on surface point S with outward normal n."""
    dims_rdf = (BOX[0], BOX[1], BOX[2])  # sizes along (r, dn, f) in the camera's own frame
    if portrait:
        pass  # box is rigid with the sensor; r/dn already rotated
    axes = (r, dn, f)
    ext_n = sum(0.5 * s * abs(np.dot(a, n)) for s, a in zip(dims_rdf, axes))
    C = S + n * (BRACKET + ext_n)
    lens = C + f * 0.5 * BOX[2]
    # envelope sample points: box surface grid + bracket (box points projected to the surface plane)
    g = [np.linspace(-0.5, 0.5, max(2, int(s / 0.004) + 1)) * s for s in dims_rdf]
    pts = []
    for i, j, kk in itertools.product(*g):
        if (abs(abs(i) - dims_rdf[0] / 2) < 1e-9 or abs(abs(j) - dims_rdf[1] / 2) < 1e-9
                or abs(abs(kk) - dims_rdf[2] / 2) < 1e-9):
            pts.append(C + i * r + j * dn + kk * f)
    pts = np.array(pts)
    proj = pts - np.outer((pts - S) @ n, n)
    br = np.concatenate([proj + np.outer(np.full(len(pts), s), n) for s in (0.0, BRACKET / 2)])
    env = np.concatenate([pts, br])
    return C, lens, env, ext_n


def in_view(P, lens, f, r, dn, portrait):
    """mask + radial range for points P (...,3)."""
    h, v = fovs(portrait)
    rel = P - lens
    fc = rel @ f
    rc = rel @ r
    dc = rel @ dn
    rng = np.linalg.norm(rel, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (fc > 1e-6) & (np.abs(rc / fc) <= math.tan(math.radians(h / 2))) & (
            np.abs(dc / fc) <= math.tan(math.radians(v / 2)))
    return ok, ok & (rng >= RMIN) & (rng <= RMAX), rng


# ---------------------------------------------------------------- occlusion (thin-plate legs + body box + actuators)
def body_hit(L0, P):
    """segment L0->P (P (...,3)) intersects the body box?"""
    d = P - L0
    lo = np.array([-BX, -BY, -BZ]) + 1e-4
    hi = -lo
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - L0) / d
        t2 = (hi - L0) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    return (tmax >= np.maximum(tmin, 1e-6)) & (tmin <= 1 - 1e-6)


def legs_hit(L0, P, poses, exclude_leg=None):
    """segment L0->P blocked by any leg link (thin plates at the leg plane) or actuator capsule."""
    blocked = np.zeros(P.shape[:-1], dtype=bool)
    d = P - L0
    for leg, (yw, h, k) in poses.items():
        if leg == exclude_leg:
            continue
        Lg = LEGS[leg]
        g = Lg["alpha"] + yw
        nrm = rotz(g) @ np.array([1.0, 0, 0])
        M = np.array([Lg["mx"], Lg["sy"] * WALL, 0.0])
        den = d @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((M - L0) @ nrm) / den
        valid = (s > 1e-4) & (s < 1 - 1e-3)
        X = L0 + s[..., None] * d
        _, u, z = to_leg_plane(X, leg, yw)
        hit = np.zeros_like(valid)
        for nm in ("plate", "femur", "tibia"):
            a, b = link_local(nm, u, z, h, k)
            hit |= SDFS[nm](a, b) <= 0.0
        for A, B, rad in actuator_segments(h, k):
            hit |= pt_seg2(u, z, A, B) <= rad
        blocked |= valid & hit
    return blocked


# ---------------------------------------------------------------- candidates (body-LEFT side; right mirrors)
ZT, ZB = BZ - 0.03, -BZ + 0.03  # 30 mm in from the top/bottom edges
X12 = -OUTER_X / 2.0  # -0.146: midway between the mid (x=0) and rear-left (x=-0.292) hinges
CANDS = {
    "F1_top": dict(S=(X12, WALL, ZT), n=(0, 1, 0), base=(0, 1, 0), fam="side"),
    "F1_mid": dict(S=(X12, WALL, 0.0), n=(0, 1, 0), base=(0, 1, 0), fam="side"),
    "F1_bot": dict(S=(X12, WALL, ZB), n=(0, 1, 0), base=(0, 1, 0), fam="side"),
    "F2_y550": dict(S=(0.0, 0.55, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    "F2_y590": dict(S=(0.0, 0.59, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    "F2_y450": dict(S=(0.0, 0.45, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    "F2_y500": dict(S=(0.0, 0.50, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    "F3_y550": dict(S=(X12, 0.55, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    "F3_y590": dict(S=(X12, 0.59, -BZ), n=(0, 0, -1), base=(0, 1, 0), fam="side"),
    # F4: bracket hanging below the middle femur pivot (body-fixed) -- flagged for clearance
    "F4a_under_pivot": dict(S=(0.0, WALL + PU, -BZ - 0.17), n=(0, 0, -1), base=(0, 1, 0), fam="side",
                             note="body-fixed bracket ~0.17 m below the body bottom at the pivot's (x, y)"),
    "F4b_drop_inboard": dict(S=(0.0, 0.57, -BZ - 0.08), n=(0, 0, -1), base=(0, 1, 0), fam="side",
                              note="80 mm drop bracket inboard of the wall line under the mid hip"),
    "F5_front_top": dict(S=(BX, 0.0, ZT), n=(1, 0, 0), base=(1, 0, 0), fam="front"),
    "F5_front_bot": dict(S=(BX, 0.0, ZB), n=(1, 0, 0), base=(1, 0, 0), fam="front"),
    "F5_rear_top": dict(S=(-BX, 0.0, ZT), n=(-1, 0, 0), base=(-1, 0, 0), fam="rear"),
    "F5F6_rear_bot": dict(S=(-BX, 0.0, ZB), n=(-1, 0, 0), base=(-1, 0, 0), fam="rear"),
    "F6_rear_bot_y300": dict(S=(-BX, 0.30, ZB), n=(-1, 0, 0), base=(-1, 0, 0), fam="rear",
                              note="rear face, between centre and the rear-left leg"),
}
YAWS = (-30, -20, -10, 0, 10, 20, 30)
PITCHES = tuple(range(0, 81, 10))
ROLLS = (False, True)
HEIGHTS = (0.72, 1.09, 1.35)

# zones on flat ground (body frame, left side / front / rear)
SIDE_FEET_ZONE = dict(x=(-0.65, 0.65), y=(0.75, 1.30))
NEAR_STRIP = dict(x=(-0.45, 0.45), y=(WALL, 0.75))
FRONT_ZONE = dict(x=(BX + 0.14, BX + 0.84), y=(-0.6, 0.6))
REAR_ZONE = dict(x=(-BX - 0.84, -BX - 0.14), y=(-0.6, 0.6))

GRID_RES = 0.02
gx = np.arange(-2.4, 2.4 + 1e-9, GRID_RES)
GX, GY = np.meshgrid(gx, gx, indexing="ij")
GXY = np.stack([GX.ravel(), GY.ravel()], -1)


def zone_mask(z):
    return ((GXY[:, 0] >= z["x"][0]) & (GXY[:, 0] <= z["x"][1]) & (GXY[:, 1] >= z["y"][0]) & (GXY[:, 1] <= z["y"][1]))


ZM = {"feet": zone_mask(SIDE_FEET_ZONE), "near": zone_mask(NEAR_STRIP), "front": zone_mask(FRONT_ZONE),
      "rear": zone_mask(REAR_ZONE)}
UNDER_BODY = (np.abs(GXY[:, 0]) <= BX) & (np.abs(GXY[:, 1]) <= BY)


def stance_poses(H, yaw=0.0):
    h, k, lat = stance_ik(H)
    return {lg: (yaw, h, k) for lg in LEGS}, (h, k, lat)


def target_legs(fam):
    if fam == "side":
        return ["FR", "MR", "RR"]  # body-left: rear-left, mid-left, front-left
    if fam == "front":
        return ["RL", "RR"]
    return ["FL", "FR"]


def eval_view(cname, c, H, poses, yaw, pitch, portrait, lens, f, r, dn):
    fam = c["fam"]
    res = {}
    # feet
    feet = {}
    for lg in LEGS:
        yw, h, k = poses[lg]
        toe = leg_points(lg, yw, h, k)["toe"]
        toe_ground = toe.copy()
        toe_ground[2] = -H + PAD_HALF_Z  # same thing (IK puts it there)
        fov, ok, rng = in_view(toe, lens, f, r, dn, portrait)
        tib = tibia_line(lg, yw, h, k, np.linspace(0.0, 0.30, 7))
        _, okt, _ = in_view(tib, lens, f, r, dn, portrait)
        px = (0.06 / max(float(rng), 1e-3)) / math.radians(fovs(portrait)[0] / PIX)
        feet[lg] = dict(in_fov=bool(fov), in_range=bool(ok), slant=round(float(rng), 3),
                        lower_tibia_frac=round(float(okt.mean()), 2), pad_px=round(px, 1))
    res["feet"] = feet
    tl = target_legs(fam)
    res["n_target_feet"] = int(sum(feet[lg]["in_range"] for lg in tl))
    res["lower_tibia_mean"] = round(float(np.mean([feet[lg]["lower_tibia_frac"] for lg in tl])), 3)
    # ground
    G = np.concatenate([GXY, np.full((len(GXY), 1), -H)], -1)
    fov, ok, rng = in_view(G, lens, f, r, dn, portrait)
    area = ok.sum() * GRID_RES ** 2
    res["ground_area_m2"] = round(float(area), 3)
    res["ground_fov_area_m2"] = round(float(fov.sum() * GRID_RES ** 2), 3)
    if ok.any():
        sel = GXY[ok]
        if fam == "side":
            off = sel[:, 1] - BY
        elif fam == "front":
            off = sel[:, 0] - BX
        else:
            off = -sel[:, 0] - BX
        res["ground_near_m"] = round(float(off.min()), 3)
        res["ground_far_m"] = round(float(off.max()), 3)
        res["under_body_m2"] = round(float((ok & UNDER_BODY).sum() * GRID_RES ** 2), 3)
    else:
        res["ground_near_m"] = res["ground_far_m"] = None
        res["under_body_m2"] = 0.0
    for zn, zmask in ZM.items():
        res[f"cov_{zn}"] = round(float((ok & zmask).sum() / zmask.sum()), 3)
    # where the 1.5 m range binds: fraction of in-FOV ground beyond 1.5 m
    fov_ground = fov.sum()
    res["fov_ground_beyond_rmax_frac"] = round(float(((rng > RMAX) & fov).sum() / max(fov_ground, 1)), 3)
    res["fov_ground_below_rmin_frac"] = round(float(((rng < RMIN) & fov).sum() / max(fov_ground, 1)), 3)
    res["lens_height_m"] = round(float(lens[2] + H), 3)
    return res, ok


def score_side(rows):
    # robust across heights: min #target feet, then mean feet-zone coverage, then lower-tibia
    nmin = min(r["n_target_feet"] for r in rows)
    cov = np.mean([r["cov_feet"] for r in rows])
    tib = np.mean([r["lower_tibia_mean"] for r in rows])
    near = np.mean([r["cov_near"] for r in rows])
    return (nmin, round(cov + 0.5 * tib + 0.25 * near, 4))


def score_end(rows, zone):
    cov = np.mean([r[f"cov_{zone}"] for r in rows])
    covmin = min(r[f"cov_{zone}"] for r in rows)
    nmin = min(r["n_target_feet"] for r in rows)
    return (round(covmin, 3), round(cov + 0.2 * nmin, 4))


# ---------------------------------------------------------------- clearance
YAW_GRID = np.radians(np.arange(-25, 25.1, 5))
HIP_GRID = np.radians(np.arange(dims.HIP_SIM_LIMITS_DEG[0], dims.HIP_SIM_LIMITS_DEG[1] + 0.1, 5))
KNEE_GRID = np.radians(np.arange(dims.KNEE_SIM_LIMITS_LEFT_DEG[0], dims.KNEE_SIM_LIMITS_LEFT_DEG[1] + 0.1, 5))
REACH = np.array([[reachable(h, k) for k in KNEE_GRID] for h in HIP_GRID])


def clearance(env, legs=None):
    """min distance from envelope points to each leg's links over the ROM grid.
    returns dict leg -> {link: (min_box_rom, min_reachable, argpose_deg)}"""
    out = {}
    for lg in (legs or LEGS):
        rec = {}
        best = {}
        for yw in YAW_GRID:
            t, u, z = to_leg_plane(env, lg, yw)
            tz = np.maximum(np.abs(t) - HALF_T, 0.0)
            # plate (yaw only)
            a, b = link_local("plate", u, z, 0, 0)
            d = np.sqrt(np.maximum(SDFS["plate"](a, b), 0) ** 2 + tz ** 2).min()
            _upd(best, "plate", d, d, (yw, None, None))
            for hi, h in enumerate(HIP_GRID):
                a, b = link_local("femur", u, z, h, 0)
                d = np.sqrt(np.maximum(SDFS["femur"](a, b), 0) ** 2 + tz ** 2).min()
                _upd(best, "femur", d, d, (yw, h, None))
                (hA, hB, hr), _k = actuator_segments(h, 0.0)
                dha = np.sqrt(np.maximum(pt_seg2(u, z, hA, hB) - hr, 0) ** 2 + np.maximum(np.abs(t) - hr, 0) ** 2).min()
                _upd(best, "hip_act", dha, dha, (yw, h, None))
                for ki, k in enumerate(KNEE_GRID):
                    feas = REACH[hi, ki] and not penetrates_body(lg, yw, h, k)
                    a, b = link_local("tibia", u, z, h, k)
                    d = np.sqrt(np.maximum(SDFS["tibia"](a, b), 0) ** 2 + tz ** 2).min()
                    _, (kA, kB, kr) = actuator_segments(h, k)
                    dka = np.sqrt(np.maximum(pt_seg2(u, z, kA, kB) - kr, 0) ** 2 + np.maximum(np.abs(t) - kr, 0) ** 2).min()
                    ok = feas
                    _upd(best, "tibia", d, d if ok else np.inf, (yw, h, k))
                    _upd(best, "knee_act", dka, dka if ok else np.inf, (yw, h, k))
        for nm, (d0, d1, arg, arg1) in best.items():
            rec[nm] = dict(min_rom=round(float(d0), 4), min_reachable=round(float(d1), 4),
                           at_deg=[None if v is None else round(math.degrees(v)) for v in arg],
                           at_deg_reachable=None if arg1 is None else [None if v is None else round(math.degrees(v)) for v in arg1])
        out[lg] = rec
    return out


def _upd(best, nm, d_rom, d_reach, arg):
    cur = best.get(nm, (np.inf, np.inf, None, None))
    best[nm] = (min(cur[0], d_rom), min(cur[1], d_reach), arg if d_rom < cur[0] else cur[2],
                arg if d_reach < cur[1] else cur[3])


# ---------------------------------------------------------------- occlusion Monte Carlo
def occlusion_mc(c, lens, f, r, dn, portrait, H, n=200, seed=0):
    rng_ = np.random.default_rng(seed)
    h, k, _ = stance_ik(H)
    tl = target_legs(c["fam"])
    vis = {lg: 0 for lg in tl}
    tibvis = {lg: 0.0 for lg in tl}
    for _ in range(n):
        poses = {lg: (float(rng_.uniform(-YAW_THROW, YAW_THROW)), h, k) for lg in LEGS}
        for lg in tl:
            yw = poses[lg][0]
            toe = leg_points(lg, yw, h, k)["toe"]
            _, ok, _ = in_view(toe, lens, f, r, dn, portrait)
            if ok:
                blk = legs_hit(lens, toe[None], poses, exclude_leg=lg)[0] or body_hit(lens, toe[None])[0]
                vis[lg] += int(not blk)
            tib = tibia_line(lg, yw, h, k, np.linspace(0.0, 0.30, 7))
            _, okt, _ = in_view(tib, lens, f, r, dn, portrait)
            blk = legs_hit(lens, tib, poses, exclude_leg=lg) | body_hit(lens, tib)
            tibvis[lg] += float((okt & ~blk).mean())
    return ({LEGS[lg]["label"]: round(vis[lg] / n, 3) for lg in tl},
            {LEGS[lg]["label"]: round(tibvis[lg] / n, 3) for lg in tl})


def ground_occlusion(c, lens, ok_mask, H):
    poses, _ = stance_poses(H)
    G = np.concatenate([GXY[ok_mask], np.full((ok_mask.sum(), 1), -H)], -1)
    if len(G) == 0:
        return None, None
    bl = legs_hit(lens, G, poses)
    bb = body_hit(lens, G)
    return round(float(bl.mean()), 3), round(float(bb.mean()), 3)


# ---------------------------------------------------------------- main
def main():
    report = {"meta": {}, "stance": {}, "legs_default": {}, "candidates": {}}
    report["meta"] = dict(hip_default_deg=round(math.degrees(HIP_DEF), 2), knee_default_deg=round(math.degrees(KNEE_DEF), 2),
                          hip_lim_deg=dims.HIP_SIM_LIMITS_DEG, knee_lim_deg=dims.KNEE_SIM_LIMITS_LEFT_DEG,
                          reachable_frac_of_box=round(float(REACH.mean()), 3))
    for H in HEIGHTS:
        h, k, lat = stance_ik(H)
        toes = {LEGS[lg]["label"] + f" ({lg})": [round(v, 3) for v in leg_points(lg, 0.0, h, k)["toe"]] for lg in LEGS}
        knees = {LEGS[lg]["label"]: [round(v, 3) for v in leg_points(lg, 0.0, h, k)["knee"]] for lg in LEGS}
        report["stance"][H] = dict(hip_deg=round(math.degrees(h), 1), knee_deg=round(math.degrees(k), 1),
                                   toe_lateral_from_pivot=round(lat, 3), reachable=reachable(h, k),
                                   in_box=HIP_LIM[0] <= h <= HIP_LIM[1] and KNEE_LIM[0] <= k <= KNEE_LIM[1],
                                   toes=toes, knees=knees)
    # leg geometry summary
    p = leg_points("MR", 0.0, HIP_DEF, KNEE_DEF)
    report["legs_default"] = {k_: [round(v, 4) for v in v_] for k_, v_ in p.items()}
    # swept extents of the mid-left leg plate over yaw +-25: x extent at the outboard edge
    report["plate_sweep"] = dict(
        mid_outer_edge_dx=round(5 * IN * math.sin(YAW_THROW), 4),
        outer_row_max_total_yaw_deg=dims.YAW_THROW_DEG + dims.OUTER_ROW_SPLAY_DEG,
        outer_outer_edge_dx=round(5 * IN * math.sin(YAW_THROW + SPLAY), 4),
        plate_z_span=[round(float(POLY["plate"][:, 0].min()), 4), round(float(POLY["plate"][:, 0].max()), 4)])
    # lowest leg-geometry z over ROM (belly-down skid analysis): plate bottom is pose-independent
    report["belly"] = dict(plate_bottom_z=round(float(POLY["plate"][:, 0].min()), 4), body_bottom_z=-BZ)

    for cname, c in CANDS.items():
        S = np.array(c["S"], float)
        n = np.array(c["n"], float)
        rows_by = {}
        oks = {}
        for yaw, pitch, portrait in itertools.product(YAWS, PITCHES, ROLLS):
            f, r, dn = cam_frame(c["base"], yaw, pitch, portrait)
            C, lens, env, ext = place_camera(S, n, f, r, dn, portrait)
            rows = []
            for H in HEIGHTS:
                poses, _ = stance_poses(H)
                res, okm = eval_view(cname, c, H, poses, yaw, pitch, portrait, lens, f, r, dn)
                rows.append(res)
                oks[(yaw, pitch, portrait, H)] = okm
            rows_by[(yaw, pitch, portrait)] = rows
        if c["fam"] == "side":
            ranked = sorted(rows_by, key=lambda key: score_side(rows_by[key]), reverse=True)
            sc = {kk: score_side(v) for kk, v in rows_by.items()}
        else:
            zone = c["fam"]
            ranked = sorted(rows_by, key=lambda key: score_end(rows_by[key], zone), reverse=True)
            sc = {kk: score_end(v, zone) for kk, v in rows_by.items()}
        top = []
        seen = set()
        for key in ranked:
            if len(top) >= 5:
                break
            top.append(key)
        entries = []
        for key in top:
            yaw, pitch, portrait = key
            f, r, dn = cam_frame(c["base"], yaw, pitch, portrait)
            C, lens, env, ext = place_camera(S, n, f, r, dn, portrait)
            per_h = {}
            for H, res in zip(HEIGHTS, rows_by[key]):
                occ_leg, occ_body = ground_occlusion(c, lens, oks[(yaw, pitch, portrait, H)], H)
                res = dict(res)
                res["ground_occl_by_legs"] = occ_leg
                res["ground_occl_by_body"] = occ_body
                if H == 1.09:
                    res["mc_toe_visible_unoccluded"], res["mc_lower_tibia_visible"] = occlusion_mc(
                        c, lens, f, r, dn, portrait, H, n=120)
                # shrink feet output to target legs + labels
                res["feet"] = {LEGS[lg]["label"]: v for lg, v in res["feet"].items()
                               if lg in target_legs(c["fam"]) or v["in_range"]}
                per_h[H] = res
            entries.append(dict(yaw=yaw, pitch_down=pitch, portrait=portrait, score=sc[key],
                                lens=[round(v, 4) for v in lens], standoff=round(BRACKET + ext, 4), per_height=per_h))
        # clearance for the best orientation + a sphere-envelope worst case is implicit in env
        yaw, pitch, portrait = top[0]
        f, r, dn = cam_frame(c["base"], yaw, pitch, portrait)
        C, lens, env, ext = place_camera(S, n, f, r, dn, portrait)
        near_legs = ["FR", "MR", "RR"] if c["fam"] == "side" else (["RL", "RR"] if c["fam"] == "front" else ["FL", "FR"])
        clr = clearance(env, near_legs)
        lowest = float(env[:, 2].min())
        # pitch sweep summary at yaw 0 landscape (for the trade-off table)
        sweep = {}
        for pitch in PITCHES:
            for portrait in ROLLS:
                rows = rows_by[(0, pitch, portrait)]
                sweep[f"p{pitch}_{'por' if portrait else 'lan'}"] = [
                    dict(H=H, nfeet=rw["n_target_feet"], cov_feet=rw["cov_feet"], cov_near=rw["cov_near"],
                         cov_front=rw["cov_front"], cov_rear=rw["cov_rear"], area=rw["ground_area_m2"],
                         near=rw["ground_near_m"], far=rw["ground_far_m"], beyond=rw["fov_ground_beyond_rmax_frac"],
                         tib=rw["lower_tibia_mean"])
                    for H, rw in zip(HEIGHTS, rows)]
        report["candidates"][cname] = dict(
            S=c["S"], normal=c["n"], family=c["fam"], note=c.get("note", ""), top=entries,
            clearance_best_orientation=clr, envelope_lowest_z=round(lowest, 4),
            skid_margin_to_plate_bottom=round(lowest - float(POLY["plate"][:, 0].min()), 4),
            yaw0_sweep=sweep)
        print(cname, "done", flush=True)
    (OUT / "cam_geometry_report.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
