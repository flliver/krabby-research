"""Per-pixel composition of the 100x100 (sub-sampled 50x50) depth image: ray-march with thick (1-in) leg links,
the body box and flat ground. Classifies each pixel by its FIRST hit: ground in range, leg in range, leg nearer than
0.15 m (invalid on the real iToF), body, or nothing within 1.5 m. Default stance at H, with leg-yaw scenarios."""
import math, json
import numpy as np
import cam_geometry as g

NPIX = 50
STEP = 0.01
RMAXM = 1.6

def rays(f, r, dn, portrait):
    h, v = g.fovs(portrait)
    th = np.tan(np.radians(h / 2)) * np.linspace(-1, 1, NPIX)
    tv = np.tan(np.radians(v / 2)) * np.linspace(-1, 1, NPIX)
    TH, TV = np.meshgrid(th, tv, indexing="xy")
    d = f[None, None] + TH[..., None] * r + TV[..., None] * dn
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)

def link_sdf3(P, leg, yaw, h, k):
    t, u, z = g.to_leg_plane(P, leg, yaw)
    tz = np.maximum(np.abs(t) - g.HALF_T, 0.0)
    best = np.full(P.shape[:-1], np.inf)
    for nm in ("plate", "femur", "tibia"):
        a, b = g.link_local(nm, u, z, h, k)
        best = np.minimum(best, np.sqrt(np.maximum(g.SDFS[nm](a, b), 0) ** 2 + tz ** 2))
    for A, B, rad in g.actuator_segments(h, k):
        best = np.minimum(best, np.sqrt(np.maximum(g.pt_seg2(u, z, A, B) - rad, 0) ** 2 + np.maximum(np.abs(t) - rad, 0) ** 2))
    return best

def compose(lens, D, H, poses):
    s = np.arange(0.0, RMAXM, STEP)
    P = lens[None, None] + s[None, :, None] * D[:, None, :]  # (R, S, 3)
    leg = np.zeros(P.shape[:2], bool)
    for lg, (yw, h, k) in poses.items():
        leg |= link_sdf3(P, lg, yw, h, k) <= 0.004
    body = (np.abs(P[..., 0]) <= g.BX) & (np.abs(P[..., 1]) <= g.BY) & (np.abs(P[..., 2]) <= g.BZ)
    # ground: analytic
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (-H - lens[2]) / D[:, 2]
    tg = np.where(tg > 0, tg, np.inf)
    def first(mask):
        idx = np.where(mask.any(1), mask.argmax(1), -1)
        return np.where(idx >= 0, s[np.maximum(idx, 0)], np.inf)
    tl, tb = first(leg), first(body)
    tmin = np.minimum(np.minimum(tl, tb), tg)
    cls = np.full(len(D), "none", dtype=object)
    cls[(tmin == tg) & (tg <= g.RMAX) & (tg >= g.RMIN)] = "ground"
    cls[(tmin == tg) & (tg > g.RMAX)] = "far"
    cls[(tmin == tl) & (tl < g.RMIN)] = "leg_near_invalid"
    cls[(tmin == tl) & (tl >= g.RMIN) & (tl <= g.RMAX)] = "leg"
    cls[(tmin == tb)] = "body"
    out = {c: round(float((cls == c).mean()), 3) for c in ("ground", "leg", "leg_near_invalid", "body", "far", "none")}
    return out

CASES = {  # best orientations from cam_geometry_report.json (yaw, pitch, portrait); yaw<0 = toward +x (front)
    "F1_top": (-20, 70, True), "F1_mid": (-20, 70, True), "F1_bot": (-20, 70, True),
    "F2_y550": (0, 60, False), "F2_y500": (0, 60, False), "F3_y550": (-20, 60, False), "F3_y590": (-20, 60, False),
    "F4b_drop_inboard": (0, 60, False),
}
res = {}
for H in (0.72, 1.09):
    hh, kk, _ = g.stance_ik(H)
    scen = {"all_yaw0": {lg: (0.0, hh, kk) for lg in g.LEGS},
            "mid_yaw+25": {lg: ((math.radians(25) if lg == "MR" else 0.0), hh, kk) for lg in g.LEGS},
            "mid_yaw-25": {lg: ((math.radians(-25) if lg == "MR" else 0.0), hh, kk) for lg in g.LEGS},
            "rear_yaw+25_mid-25": {lg: ((math.radians(25) if lg == "FR" else (math.radians(-25) if lg == "MR" else 0.0)), hh, kk) for lg in g.LEGS}}
    for cn, (yaw, pitch, por) in CASES.items():
        c = g.CANDS[cn]
        f, r, dn = g.cam_frame(c["base"], yaw, pitch, por)
        C, lens, env, ext = g.place_camera(np.array(c["S"], float), np.array(c["n"], float), f, r, dn, por)
        D = rays(f, r, dn, por)
        for sn, poses in scen.items():
            out = compose(lens, D, H, poses)
            res.setdefault(cn, {}).setdefault(str(H), {})[sn] = out
            print(H, cn, sn, out, flush=True)
json.dump(res, open("image_composition.json", "w"), indent=1)
