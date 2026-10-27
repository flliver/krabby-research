"""CPU checks of the non-learned geometric baseline (``s81_recon_geom.py``).

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/test_recon_geom.py
Exit 0 = every check passes (prints one line per check). Synthetic data only (no recorded sample is read).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PR = HERE.parent
sys.path.insert(0, str(PR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import recon_lib as RL  # noqa: E402
import s81_recon_geom as G  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        FAILS.append(name)


def quat_from_euler(r, p, y):
    """isaaclab ``quat_from_euler_xyz`` (wxyz)."""
    cy, sy, cr, sr, cp, sp = math.cos(y / 2), math.sin(y / 2), math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2)
    return np.array([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                     sy * cr * cp - cy * sr * sp])


def rig_rows(rig):
    spec = RL.load_camera_spec(PR / "cameras" / "phaseC.json")
    return [spec["cameras"][i] for i in spec["rigs"][rig]]


def far_links(robot, n):
    """Link poses far from everything (no self-hit) for synthetic scenes."""
    LR = np.broadcast_to(np.eye(3), (n, len(robot.links), 3, 3)).copy()
    Lp = np.full((n, len(robot.links), 3), 100.0)
    return LR, Lp


def render(cams, res, quat, ground_fn, plane_zs):
    """Analytic radial depth (B=1) of a piecewise-flat scene: for each pixel, the nearest plane hit z = zk (yaw frame
    about the root) accepted by ``ground_fn(x, y, zk)``. Returns uint8 images (1, 4, res, res)."""
    s = G.s81()
    lens, dirs = G.rig_geometry(cams, res)
    Rt = G.tilt_matrix(quat[None])[0]
    o = lens @ Rt.T                                           # (4, 3) yaw frame
    dv = np.einsum("ij,cpj->cpi", Rt, dirs)                   # (4, P, 3)
    best = np.full(dv.shape[:2], np.inf)
    for zk in plane_zs:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (zk - o[:, None, 2]) / dv[..., 2]
        hit = o[:, None, :] + t[..., None] * dv
        ok = (t > 0) & ground_fn(hit[..., 0], hit[..., 1], zk)
        best = np.where(ok & (t < best), t, best)
    valid = np.isfinite(best) & (best >= 0.15) & (best <= s.FAR_RUN_DEFAULT_M)
    dn = np.clip((np.nan_to_num(best, posinf=0) - s.DEPTH_NORM_FLOOR_M) / (s.FAR_RUN_DEFAULT_M - s.DEPTH_NORM_FLOOR_M), 0, 1)
    u8 = RL.pack_u8(torch.as_tensor(dn, dtype=torch.float32), torch.as_tensor(valid))
    return u8.numpy().reshape(1, 4, res, res)


def main():
    s = G.s81()
    # 1. constants agree with the trainer / reader definitions
    import s81_recon_train as TR
    check("HAZARD_M == trainer's", G.HAZARD_M == TR.HAZARD_M)
    check("nominal FOV 70 x 60", tuple(s.FOVS_DEG["nominal"]) == (70.0, 60.0))
    # 2. pixel directions: IsaacLab pinhole layout
    for n in (100, 50):
        d = G.pixel_dirs(n, 70.0, 60.0).reshape(n, n, 3)
        r = d[..., 1] / d[..., 0]
        v = d[..., 2] / d[..., 0]
        check(f"{n} px: unit rays", np.allclose(np.linalg.norm(d, axis=-1), 1.0))
        check(f"{n} px: col -> right, row -> down", (np.diff(r, axis=1) > 0).all() and (np.diff(v, axis=0) > 0).all()
              and np.allclose(np.diff(r, axis=0), 0) and np.allclose(np.diff(v, axis=1), 0))
        check(f"{n} px: edge pixel centres at (1 - 1/n) tan(fov/2)",
              abs(r[0, -1] - (1 - 1 / n) * math.tan(math.radians(35))) < 1e-12
              and abs(v[-1, 0] - (1 - 1 / n) * math.tan(math.radians(30))) < 1e-12 and abs(r[0, 0] + r[0, -1]) < 1e-12)
    # 50 px centres = 2 x 2 block centres of the 100 px grid
    d100 = G.pixel_dirs(100, 70, 60).reshape(100, 100, 3)
    d50 = G.pixel_dirs(50, 70, 60).reshape(50, 50, 3)
    t100 = d100[..., 1:] / d100[..., :1]
    blk = t100.reshape(50, 2, 50, 2, 2).mean((1, 3))
    check("50 px pixel centres = 2x2 block centres of 100 px", np.allclose(blk, d50[..., 1:] / d50[..., :1]))
    # 3. camera axes = the ROS offset quaternion's body axes (omni_student_spec.camera_quat / body_axes)
    worst = 0.0
    for rig in ("R_S2_E1", "R_S3_E1", "R_S4_E1", "C0"):
        for c in rig_rows(rig):
            A = G.camera_axes_body(c["yaw_deg"], c["pitch_deg"])
            ba = s.body_axes(s.camera_quat(c["yaw_deg"], c["pitch_deg"]))
            B = np.array([ba["forward"], ba["right"], ba["down"]])
            worst = max(worst, float(np.abs(A - B).max()))
    check("camera axes == body_axes(camera_quat) for all 12 phaseC cameras", worst < 1e-9, f"{worst:.2e}")
    # 4. round trip through the step-8 (Isaac-validated) projection probe_lib.project_points: every pixel's own ray
    PL = RL.probe_lib()
    for rig in ("R_S3_E1", "C0"):
        cams = rig_rows(rig)
        lens, dirs = G.rig_geometry(cams, 100)
        ok_all = True
        for k, c in enumerate(cams):
            A = G.camera_axes_body(c["yaw_deg"], c["pitch_deg"])
            pts = torch.as_tensor(lens[k] + 0.9 * dirs[k])[None]                       # (1, P, 3)
            T = lambda x: torch.as_tensor(x)[None, None]  # noqa: E731
            cand, rad, pix = PL.project_points(pts, torch.as_tensor(lens[k])[None, None], T(A[0]), T(A[1]), T(A[2]),
                                               math.tan(math.radians(35)), math.tan(math.radians(30)))
            ok_all &= bool((pix[0, 0].numpy() == np.arange(10000)).all()) and bool(np.allclose(rad[0, 0].numpy(), 0.9))
        check(f"{rig}: every pixel ray re-projects to its own pixel (probe_lib.project_points)", ok_all)
    # 5. tilt matrix: yaw-free, = Ry(pitch) Rx(roll)
    q = quat_from_euler(0.08, -0.05, 0.0)
    Rt0 = G.tilt_matrix(q[None])[0]
    yaw_inv = max(float(np.abs(G.tilt_matrix(quat_from_euler(0.08, -0.05, y)[None])[0] - Rt0).max())
                  for y in (0.7, -2.0, 3.1))
    check("tilt matrix invariant to yaw", yaw_inv < 1e-12, f"{yaw_inv:.1e}")
    check("tilt matrix = Ry(pitch) Rx(roll)", np.allclose(Rt0, G.euler_xyz_mat(np.array([0.08, -0.05, 0.0]))))
    check("euler_xyz_mat = isaaclab quat_from_euler_xyz", np.allclose(G.euler_xyz_mat(np.array([0.1, -0.2, 0.3])),
                                                                      G.UM.qmat(quat_from_euler(0.1, -0.2, 0.3))))
    # 6. ring centres in the yaw frame = RingLayout.centres in the world, rotated back
    L = RL.RingLayout()
    rng = np.random.default_rng(0)
    N = 5
    root = rng.normal(size=(N, 2))
    yaw = rng.uniform(-3, 3, N)
    pads_y = np.concatenate([RL.NOMINAL_STANCE_B[None] + 0.05 * rng.normal(size=(N, 6, 2)), np.zeros((N, 6, 1))], -1)
    cmd = np.concatenate([rng.normal(size=(N, 2)) * 0.3, np.zeros((N, 1))], -1)
    cmd[0, :2] = 0.01                                                              # below MOVE_EPS
    c, s_ = np.cos(yaw), np.sin(yaw)
    pads_w = root[:, None] + np.stack([c[:, None] * pads_y[..., 0] - s_[:, None] * pads_y[..., 1],
                                       s_[:, None] * pads_y[..., 0] + c[:, None] * pads_y[..., 1]], -1)
    T64 = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    cw = L.centres(T64(root), T64(yaw), T64(pads_w), T64(cmd[:, :2])).numpy() - root[:, None]
    back = np.stack([c[:, None] * cw[..., 0] + s_[:, None] * cw[..., 1], -s_[:, None] * cw[..., 0] + c[:, None] * cw[..., 1]], -1)
    check("ring centres (yaw frame) == recon_lib world centres rotated back", np.allclose(back, G.ring_centres_y(pads_y, cmd, L)))
    # 7. cell statistics vs brute force
    lut = torch.as_tensor(G.ring_lut(L))
    check("ring LUT covers the 113 points once", sorted(G.ring_lut(L)[G.ring_lut(L) >= 0].tolist()) == list(range(113)))
    B, M = 3, 4000
    xyz = torch.as_tensor(np.concatenate([rng.uniform(-1.6, 1.6, (B, M, 2)), rng.normal(size=(B, M, 1)) * 0.1], -1))
    ok = torch.as_tensor(rng.uniform(size=(B, M)) > 0.2)
    cen = torch.as_tensor(np.broadcast_to(np.concatenate([RL.NOMINAL_STANCE_B, RL.NOMINAL_STANCE_B + [0.15, 0.0]]),
                                          (B, 12, 2)).copy())
    st = G.cell_stats(xyz, ok, cen, lut)
    X = xyz.numpy()
    worst = 0.0
    cnt_ok = True
    for b in range(B):
        for r in range(12):
            for k in range(0, 113, 7):
                pt = cen[b, r].numpy() + L.offsets[k]
                m = ok[b].numpy() & (np.abs(X[b, :, 0] - pt[0]) < 0.025) & (np.abs(X[b, :, 1] - pt[1]) < 0.025)
                j = r * 113 + k
                cnt_ok &= int(st["count"][b, j]) == int(m.sum())
                if m.any():
                    z = X[b, m, 2]
                    worst = max(worst, abs(float(st["median"][b, j]) - float(np.median(z))),
                                abs(float(st["mean"][b, j]) - float(z.mean())), abs(float(st["max"][b, j]) - float(z.max())),
                                abs(float(st["min"][b, j]) - float(z.min())))
                else:
                    cnt_ok &= bool(torch.isnan(st["median"][b, j]))
    check("cell count / median / mean / max / min == brute force", cnt_ok and worst < 1e-9, f"{worst:.1e}")
    # 8. predict + metrics
    stats = {"count": np.array([[0, 1, 5, 2]]), "median": np.array([[np.nan, 0.31, 0.29, 0.21]])}
    p = G.predict(stats, np.array([0.3]), "median", n_min=1, tau=0.0)
    check("predict: stat - ref, empty cell -> 0", np.allclose(p, [[0.0, 0.01, -0.01, -0.09]]))
    p = G.predict(stats, np.array([0.3]), "median", n_min=3, tau=0.0)
    check("predict: n_min", np.allclose(p, [[0.0, 0.0, -0.01, 0.0]]))
    p = G.predict(stats, np.array([0.3]), "median", n_min=1, tau=0.05)
    check("predict: dead band", np.allclose(p, [[0.0, 0.0, 0.0, -0.09]]))
    gt = rng.normal(size=(7, G.N_CELLS)).astype(np.float32) * 0.05
    gt[0, :5] = np.nan
    pr = rng.normal(size=(7, G.N_CELLS)).astype(np.float32) * 0.05
    m = G.sample_metrics(pr, gt)
    e = np.where(np.isfinite(gt), np.abs(pr - np.nan_to_num(gt)), np.nan).reshape(7, 12, 113)
    haz = np.abs(gt).reshape(7, 12, 113) > TR.HAZARD_M
    same = (np.allclose(m["ring_mae"], TR.nanmean_rows(e.reshape(7, -1)))
            and np.allclose(m["feet_mae"], TR.nanmean_rows(e[:, :6].reshape(7, -1)))
            and np.allclose(m["anchor_mae"], TR.nanmean_rows(e[:, 6:].reshape(7, -1)))
            and np.allclose(m["hazard_mae"], TR.nanmean_rows(np.where(haz, e, np.nan).reshape(7, -1)), equal_nan=True)
            and np.allclose(m["flat_ring_mae"], TR.nanmean_rows(np.abs(gt).reshape(7, -1))))
    check("sample metrics == s81_recon_train.train_one definitions", same)
    # 9. synthetic flat ground through the whole pass (tilted, yawed body): heights recovered to the depth quantum
    robot = G.Robot()
    for rig in ("R_S3_E1", "C0"):
        cams = rig_rows(rig)
        q = quat_from_euler(0.06, -0.09, 1.1)
        zg = -0.62
        img = render(cams, 100, q, lambda x, y, z: np.ones_like(x, bool), [zg])
        gp = G.GeomPass(cams, 100, robot, "cpu")
        LR, Lp = far_links(robot, 1)
        cen1 = torch.as_tensor(np.concatenate([RL.NOMINAL_STANCE_B, RL.NOMINAL_STANCE_B])[None])
        st = gp.batch(img, G.tilt_matrix(q[None]), LR, Lp, cen1.numpy(), keep_points=True)
        z = st["xyz"][0, :, 2][st["ok"][0]].numpy()
        cov = (st["count"][0] > 0).float().mean().item()
        check(f"{rig}: flat ground at -0.62 m recovered (max |dz| <= 3 mm over {len(z)} points)",
              len(z) > 1000 and float(np.abs(z - zg).max()) <= 3e-3, f"max {np.abs(z - zg).max() * 1000:.2f} mm, "
              f"ring coverage {cov:.2f}")
    # 10. an asymmetric step: +8 cm for y < -1.0 (the robot's -y = hwleft side) -- the left camera's cells see it
    cams = rig_rows("R_S3_E1")
    q = quat_from_euler(0.0, 0.0, 0.4)
    zg = -0.62

    def scene(x, y, z):
        return np.where(np.isclose(z, zg + 0.08), y < -1.0, y >= -1.0)
    img = render(cams, 100, q, scene, [zg, zg + 0.08])
    gp = G.GeomPass(cams, 100, robot, "cpu")
    LR, Lp = far_links(robot, 1)
    cen_np = np.concatenate([RL.NOMINAL_STANCE_B, RL.NOMINAL_STANCE_B])[None]
    st = gp.batch(img, G.tilt_matrix(q[None]), LR, Lp, cen_np)
    pts_y = (cen_np[0][:, None, :] + L.offsets[None]).reshape(-1, 2)[:, 1]
    med = st["median"][0].numpy() - zg
    hi = (pts_y < -1.04) & np.isfinite(med)
    lo = (pts_y > -0.96) & np.isfinite(med)
    check("step scene: cells beyond the step read +8 cm, cells before it read 0",
          hi.sum() > 20 and lo.sum() > 20 and np.abs(med[hi] - 0.08).max() < 0.004 and np.abs(med[lo]).max() < 0.004,
          f"{hi.sum()} high / {lo.sum()} low cells")
    # 11. self-hit removal: points on a footpad / tibia are dropped, a ground point is not
    jn = [f"{t}_{j}" for t in ("FL", "FR", "ML", "MR", "RL", "RR") for j in ("Body_Hip_RevoluteJoint",
                                                                          "Hip_Femur_RevoluteJoint",
                                                                          "Femur_Tibia_RevoluteJoint")]
    LR, Lp = robot.fk(np.zeros((1, len(jn))), jn)
    pad = Lp[0, robot.pad_ids[0]]
    tib = Lp[0, robot.links.index("FL_Tibia")]
    pts = np.stack([pad, tib, pad + np.array([0.0, 0.0, -0.3])])
    lo_, hi_ = robot.box_lo - 0.03, robot.box_hi + 0.03
    hit = [any(((LR[0, li].T @ (p - Lp[0, li]) >= lo_[li]) & (LR[0, li].T @ (p - Lp[0, li]) <= hi_[li])).all()
               for li in range(len(robot.links))) for p in pts]
    check("self boxes: footpad and tibia points hit, a point 30 cm below the pad does not", hit == [True, True, False])
    # 12. self-mask dilation: a footpad box placed on the visible ground removes its pixels plus a 2-px rim
    cams = rig_rows("R_S3_E1")
    q = quat_from_euler(0.0, 0.0, 0.0)
    zg = -0.62
    img = render(cams, 100, q, lambda x, y, z: np.ones_like(x, bool), [zg])
    LR, Lp = far_links(robot, 1)
    Lp[0, robot.pad_ids[2]] = [0.0, 1.0, zg + 0.01]                    # a pad on the ground in the hwright camera
    st0 = G.GeomPass(cams, 100, robot, "cpu", dilate=0).batch(img, np.eye(3)[None], LR, Lp, cen_np, keep_points=True)
    st2 = G.GeomPass(cams, 100, robot, "cpu", dilate=2).batch(img, np.eye(3)[None], LR, Lp, cen_np, keep_points=True)
    k0 = (~st0["ok"][0]).reshape(4, 100, 100)[1].numpy()
    k2 = (~st2["ok"][0]).reshape(4, 100, 100)[1].numpy()
    seed = k0 & (img[0, 1] > 0)
    dil = np.zeros_like(seed)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            dil |= np.roll(np.roll(seed, dr, 0), dc, 1)
    check("self-mask dilation = 5 x 5 max filter of the self-hit pixels", seed.sum() > 0 and (k2 == (dil | (img[0, 1] == 0))).all(),
          f"{int(seed.sum())} hit px -> {int(k2.sum())} dropped")
    print(f"\n{len(FAILS)} FAILED: {FAILS}" if FAILS else "\nALL PASS")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
