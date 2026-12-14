"""Per-rig coverage of the teacher's 108 height-scan cell centres (CPU numpy; read-only on the repo).

Cell centres: body-yaw frame x = -1.2 + 0.3 ix (9), y = -1.7 + 0.3 iy (12), idx = iy*9+ix
(isaaclab grid_pattern 'xy' ordering, size [2.4, 3.4], res 0.3; omni offset (0, 0, 20)), on flat
ground at z = -H (body level, root height H). A cell is COVERED by a camera if its centre is inside
the 70 x 60 deg frustum, radial range in [near, far], and the segment lens->cell is not blocked by the
body box or any leg (thin plates + actuators at the stance-IK pose for H, all leg yaws 0), using the
geometry-domain model (../geometry/cam_geometry.py). Weights = T* per-cell mean |d mu/d h_i| (sens.json,
field_hard, LOCAL sensitivity only).
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "geometry"))
import cam_geometry as cg  # noqa: E402

BX, BY, BZ = cg.BX, cg.BY, cg.BZ
cells = np.array([(-1.2 + 0.3 * (i % 9), -1.7 + 0.3 * (i // 9)) for i in range(108)])
UB = (np.abs(cells[:, 0]) <= BX) & (np.abs(cells[:, 1]) <= BY)
sens = json.load(open(os.path.join(HERE, "sens.json")))
W = np.array(sens["field_hard"]["grad_l2_mean"]); W = W / W.sum()


def side_cam(S, n, base, yaw_front, pitch, name):
    """left-side definition (+y); yaw_front = deg toward +x (front). Returns left + mirrored right."""
    out = []
    for sgn, tag in ((1, "L"), (-1, "R")):
        S2 = np.array([S[0], sgn * S[1], S[2]]); n2 = np.array([n[0], sgn * n[1], n[2]])
        b2 = np.array([base[0], sgn * base[1], base[2]])
        # rotz(+a) turns +y toward -x; toward front on the left = negative yaw; mirrored on the right
        yaw = -sgn * yaw_front
        out.append(dict(name=f"{name}_{tag}", S=S2, n=n2, base=b2, yaw=yaw, pitch=pitch))
    return out


def end_cam(sx, S_y, S_z, pitch, name, yaw=0.0):
    return dict(name=name, S=np.array([sx * BX, S_y, S_z]), n=np.array([sx, 0, 0.0]),
                base=np.array([sx, 0, 0.0]), yaw=yaw, pitch=pitch)


def belly_down(x, y, name, base=(1, 0, 0), pitch=90):
    return dict(name=name, S=np.array([x, y, -BZ]), n=np.array([0, 0, -1.0]), base=np.array(base, float),
                yaw=0.0, pitch=pitch)


ZB, ZT = cg.ZB, cg.ZT
X12 = cg.X12  # -0.146 (between body-left mid and rear legs)
RIGS = {
    # v0 placeholder poses (cameras.yaml) re-specced to 4 x SEN0581
    "R0_v0poses": [end_cam(1, 0, 0.10, 55, "front")] + side_cam((0.0, 0.625, 0.10), (0, 1, 0), (0, 1, 0), 0, 54, "side")
                  + [end_cam(-1, 0, 0.10, 54, "rear")],
    # user family 1 (side face between the two rear legs, low) + end-face bottoms
    "R1_F1bot+ends": side_cam((X12, cg.WALL, ZB), (0, 1, 0), (0, 1, 0), 20, 70, "F1bot")
                     + [end_cam(1, 0, ZB, 60, "front_bot"), end_cam(-1, 0, ZB, 60, "rear_bot")],
    # belly near the side edge between the rear two legs
    "R2_F3belly+ends": side_cam((X12, 0.55, -BZ), (0, 0, -1), (0, 1, 0), 20, 60, "F3")
                       + [end_cam(1, 0, ZB, 60, "front_bot"), end_cam(-1, 0, ZB, 60, "rear_bot")],
    # user family 2 (below the centre hip, inboard of the hinge)
    "R3_F2underhip+ends": side_cam((0.0, 0.50, -BZ), (0, 0, -1), (0, 1, 0), 0, 60, "F2")
                          + [end_cam(1, 0, ZB, 60, "front_bot"), end_cam(-1, 0, ZB, 60, "rear_bot")],
    # four belly cameras, two per side (rear-gap toward front, front-gap toward rear)
    "R4_4belly": side_cam((X12, 0.55, -BZ), (0, 0, -1), (0, 1, 0), 20, 60, "F3rear")
                 + side_cam((-X12, 0.55, -BZ), (0, 0, -1), (0, 1, 0), -20, 60, "F3front"),
    # user family 2 + family 1 (both leg-view mounts, no end cameras)
    "R5_F2+F1bot": side_cam((0.0, 0.50, -BZ), (0, 0, -1), (0, 1, 0), 0, 60, "F2")
                   + side_cam((X12, cg.WALL, ZB), (0, 1, 0), (0, 1, 0), 20, 70, "F1bot"),
    # outward-looking contrast: face centres, pitch 45
    "R6_outward45": [end_cam(1, 0, 0.0, 45, "front_mid"), end_cam(-1, 0, 0.0, 45, "rear_mid")]
                    + side_cam((0.0, cg.WALL, 0.0), (0, 1, 0), (0, 1, 0), 0, 45, "side_mid"),
    # F1bot sides + two belly-centre nadir cameras (under-body cells)
    "R7_F1bot+2nadir": side_cam((X12, cg.WALL, ZB), (0, 1, 0), (0, 1, 0), 20, 70, "F1bot")
                       + [belly_down(0.2, 0.0, "nadir_f"), belly_down(-0.2, 0.0, "nadir_r")],
}

HEIGHTS = (0.72, 1.09, 1.35)
RANGES = {"0.15-1.5": (0.15, 1.5), "0.20-1.5": (0.20, 1.5), "0.15-2.5": (0.15, 2.5), "0.20-2.5": (0.20, 2.5)}


def cam_cov(c, H, poses):
    f, r, dn = cg.cam_frame(c["base"], c["yaw"], c["pitch"], False)
    C, lens, env, ext = cg.place_camera(c["S"], c["n"], f, r, dn, False)
    P = np.c_[cells, np.full(108, -H)]
    fov, _, rng = cg.in_view(P, lens, f, r, dn, False)
    occ_body = cg.body_hit(lens, P)
    Pj = P + np.array([1.3e-3, 0.7e-3, 0.0])  # avoid segments exactly parallel to a leg plane (NaN in the SDF lookup)
    occ_leg = cg.legs_hit(lens, Pj, poses)
    return fov, rng, occ_body, occ_leg, lens


res = {"weights_source": "sens.json field_hard grad_l2_mean (normalised)", "rigs": {}}
for rig, cams in RIGS.items():
    res["rigs"][rig] = {}
    for H in HEIGHTS:
        poses, _ = cg.stance_poses(H)
        per = [cam_cov(c, H, poses) for c in cams]
        for rk, (near, far) in RANGES.items():
            cov = np.zeros(108, bool); cov_noocc = np.zeros(108, bool); per_cam = {}
            for c, (fov, rng, ob, ol, lens) in zip(cams, per):
                ok = fov & (rng >= near) & (rng <= far)
                cov_noocc |= ok
                okv = ok & ~ob & ~ol
                cov |= okv
                per_cam[c["name"]] = int(okv.sum())
            res["rigs"][rig].setdefault(f"H{H}", {})[rk] = dict(
                cells=int(cov.sum()), cells_ignoring_occlusion=int(cov_noocc.sum()),
                weighted=round(float(W[cov].sum()), 3), underbody=int((cov & UB).sum()),
                per_cam=per_cam, lens_h=[round(float(p[4][2] + H), 3) for p in per],
                covered_idx=np.flatnonzero(cov).tolist())
json.dump(res, open(os.path.join(HERE, "cover.json"), "w"), indent=1)

print(f"{'rig':22s} {'H':>5s} | " + " | ".join(f"{k:>18s}" for k in RANGES))
for rig in RIGS:
    for H in HEIGHTS:
        row = res["rigs"][rig][f"H{H}"]
        print(f"{rig:22s} {H:5.2f} | " + " | ".join(
            f"{row[k]['cells']:3d}/{row[k]['cells_ignoring_occlusion']:3d} w{row[k]['weighted']:.2f} ub{row[k]['underbody']:2d}"
            for k in RANGES))
