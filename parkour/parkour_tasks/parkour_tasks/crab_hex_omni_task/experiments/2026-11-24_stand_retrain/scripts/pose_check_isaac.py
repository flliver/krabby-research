# SPDX-License-Identifier: BSD-3-Clause
"""Pose check of the measured-leg plant (A15+B_hw1124) IN ISAAC against the 2026-11-24 robot measurements.

Loads the generated USD through the training scene's own robot cfg, pins the root in the air (its pose and zero
velocity rewritten every physics step: the USD's articulation root is an Xform, so fix_root_link is refused) with
gravity off,
and drives the FL leg from hall counts through the plant's own linkage (crab_hex_linkage, KRABBY_LEG_GEOMETRY):

* poses A-D: FL toe (the footpad centre = the tibia's tip) and the fit's ruler reference point (31.35 in down the
  tibia axis from the knee) in the ruler convention -- side = horizontal distance from the side wall (+ out),
  height = distance below the belly plane (- below) -- against the ruler values and the fit;
* contact facts: the hip swept from count 0 to 1069 under PD (target stepped by angle, 12.5 deg/s, settled at the
  end) with the knee held at 0 / 24 (the robot's tibia hits the belly at hip 941-1003) and at 157 / 175 (no belly
  contact on the robot): first count with tibia-chassis contact force (filtered contact sensor; also the tibia's
  unfiltered net contact force), the GEOMETRIC belly gap of the tibia's own USD hull (its mesh points posed by the
  sim; > 0 = clear), and the hip's tracking lag.

Run (headless; plant env set by the launcher before any crab_hex import):
  KRABBY_PLANT=A15+B_hw1124 KRABBY_LEG_GEOMETRY=hw_2026_11_24 KRABBY_HIP_ACTUATOR=yh8_500 \
    python pose_check_isaac.py --headless --out <json>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", required=True)
parser.add_argument("--sweep-step-deg", type=float, default=0.25, help="hip target increment per 20 ms (deg)")
parser.add_argument("--refit", required=True, help="refit_leg.py result JSON: toe reference point, |psi|, residuals")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

out: dict = {}
try:
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    from parkour_tasks.crab_hex_forward_task.config.crab_hex.crab_hex_scene_cfg import _crab_robot_cfg
    from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_dimensions as D
    from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_foot_fk as FK
    from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_linkage as L

    IN = D.IN_TO_M
    MEASURED = {"A": (0, 0, 5.0, -10.0), "B": (0, 157, 16.0, -13.0), "C": (475, 157, 5.0, -19.0),
                "D": (1069, 157, -16.5, -6.0)}
    REFIT = json.load(open(args.refit))
    FIT_RESID = {n: tuple(REFIT["poses"][n]["resid_in"]) for n in MEASURED}  # refit - ruler, in
    TOE_TA = REFIT["params"]["ta"]  # the ruler's toe reference point, inches down the tibia axis from the knee
    PSI_DEG = abs(REFIT["params"]["psi"])
    out.update({
        "leg_geometry": L.LEG_GEOMETRY, "knee_mount": L.DEFAULT_KNEE_MOUNT, "usd": os.environ.get("KRABBY_HEX_USD_PATH"),
        "linkage_file": L.__file__, "plant": os.environ.get("KRABBY_PLANT"), "refit": args.refit,
    })
    if L.LEG_GEOMETRY != D.LEG_GEOMETRY_HW_2026_11_24:
        raise RuntimeError(f"needs the measured leg, got {L.LEG_GEOMETRY!r}")

    def _usd_points(prim: str) -> torch.Tensor:
        text = open(os.environ["KRABBY_HEX_USD_PATH"]).read()
        blk = text[text.index(f'def Mesh "{prim}"'):]
        arr = blk[blk.index("point3f[] points = [") + len("point3f[] points = ["):]
        arr = arr[: arr.index("]")]
        vals = [float(v) for v in arr.replace("(", " ").replace(")", " ").replace(",", " ").split()]
        return torch.tensor(vals, dtype=torch.float32).reshape(-1, 3)

    TIBIA_PTS = _usd_points("FL_Tibia")

    def hip_rad(counts: float) -> float:
        return float(L.hip_angle_from_length(torch.tensor(D.hw_hip_rod_in(counts) * IN, dtype=torch.float64)))

    def knee_rad(counts: float) -> float:  # left-leg sim convention (FL)
        rod = torch.tensor(D.hw_knee_rod_in(counts) * IN, dtype=torch.float64)
        return float(L.knee_angle_from_length(rod, torch.tensor(0.0, dtype=torch.float64)))

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 200.0, gravity=(0.0, 0.0, 0.0), device="cuda:0"))
    cfg = _crab_robot_cfg().replace(prim_path="/World/Robot")
    cfg.init_state.pos = (0.0, 0.0, 2.5)
    robot = Articulation(cfg)
    contact = ContactSensor(ContactSensorCfg(
        prim_path="/World/Robot/Leg_FL/FL_Tibia", filter_prim_paths_expr=["/World/Robot/chassis/body"],
        update_period=0.0, history_length=1,
    ))
    sim.reset()
    dt = sim.get_physics_dt()
    names = robot.joint_names
    bodies = robot.body_names
    out["bodies"], out["joints"] = bodies, names
    j_yaw, j_hip, j_knee = (names.index(f"FL_{n}_RevoluteJoint") for n in ("Body_Hip", "Hip_Femur", "Femur_Tibia"))
    b_root = bodies.index("body") if "body" in bodies else 0
    b_tib, b_pad = bodies.index("FL_Tibia"), bodies.index("FL_Footpad")
    q0 = robot.data.default_joint_pos.clone()
    lo, hi = robot.data.joint_pos_limits[0, :, 0], robot.data.joint_pos_limits[0, :, 1]
    out["fl_limits_deg"] = {n: [math.degrees(float(lo[j])), math.degrees(float(hi[j]))]
                            for n, j in (("hip", j_hip), ("knee", j_knee), ("yaw", j_yaw))}
    # leg-plane yaw: keep the fit's |psi| (6.43 deg) with the splay's sign; the ruler measures depend only on |psi|
    m_yaw = FK.mount_yaw("FL", D.OUTER_ROW_SPLAY_DEG)
    yaw_joint = math.copysign(math.radians(PSI_DEG), m_yaw) - m_yaw
    out["yaw_joint_deg"] = math.degrees(yaw_joint)

    root_pose0 = robot.data.default_root_state[:, :7].clone()
    root_vel0 = torch.zeros_like(robot.data.default_root_state[:, 7:])

    def step(n: int = 1) -> None:
        for _ in range(n):
            robot.write_root_pose_to_sim(root_pose0)
            robot.write_root_velocity_to_sim(root_vel0)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(dt)
            contact.update(dt)

    def place(h: float, k: float, teleport: bool = True) -> None:
        q = q0.clone()
        q[0, j_yaw], q[0, j_hip], q[0, j_knee] = yaw_joint, h, k
        if teleport:
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)

    def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Rotate v (..., 3) by the unit quaternion q = (w, x, y, z)."""
        q = q.to(v.dtype)
        w, qv = q[0], q[1:].expand_as(v)
        t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
        return v + w * t + torch.linalg.cross(qv, t, dim=-1)

    def quat_inv_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return quat_apply(q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device, dtype=q.dtype), v)

    def tibia_belly_gap_in() -> float:
        """Belly plane minus the highest tibia-hull point that is inboard of the FL side wall (in); +inf if none."""
        tq, tp = robot.data.body_quat_w[0, b_tib], robot.data.body_pos_w[0, b_tib]
        pts = TIBIA_PTS.to(tp.device)
        w = quat_apply(tq, pts) + tp
        rel = quat_inv_apply(robot.data.body_quat_w[0, b_root], w - robot.data.body_pos_w[0, b_root])
        inboard = rel[:, 1].abs() < D.LEG_MOUNT_Y_M
        if not bool(inboard.any()):
            return float("inf")
        belly = -D.BODY_SIZE_M[2] / 2.0
        return float((belly - rel[inboard, 2].max()) / IN)

    def ruler(p_w: torch.Tensor) -> tuple[float, float]:
        rel = quat_inv_apply(robot.data.body_quat_w[0, b_root], p_w - robot.data.body_pos_w[0, b_root]).tolist()
        side = (abs(rel[1]) - D.LEG_MOUNT_Y_M) / IN
        height = (rel[2] + D.BODY_SIZE_M[2] / 2.0) / IN
        return side, height

    poses = {}
    for name, (hc, kc, s_meas, h_meas) in MEASURED.items():
        h, k = hip_rad(hc), knee_rad(kc)
        place(h, k)
        step(5)
        got_h, got_k = float(robot.data.joint_pos[0, j_hip]), float(robot.data.joint_pos[0, j_knee])
        pad = robot.data.body_pos_w[0, b_pad]
        # the fit's ruler reference point: TOE_TA in down the tibia axis from the knee (tibia local +z = up the part,
        # knee at local z = +0.326 m; the outline's a-axis)
        tq = robot.data.body_quat_w[0, b_tib]
        knee_w = robot.data.body_pos_w[0, b_tib] + quat_apply(tq, torch.tensor([0.0, 0.0, 12.835 * IN], device=pad.device))
        down = quat_apply(tq, torch.tensor([0.0, 0.0, -1.0], device=pad.device))
        ref_w = knee_w + TOE_TA * IN * down
        s_tip, h_tip = ruler(pad)
        s_ref, h_ref = ruler(ref_w)
        poses[name] = {
            "counts": [hc, kc], "hip_deg_cmd": math.degrees(h), "hip_deg_got": math.degrees(got_h),
            "knee_interior_cmd": 90.0 - math.degrees(k), "knee_interior_got": 90.0 - math.degrees(got_k),
            "measured_in": [s_meas, h_meas], "tip_in": [s_tip, h_tip], "ref_in": [s_ref, h_ref],
            "ref_minus_measured_in": [s_ref - s_meas, h_ref - h_meas], "tip_minus_measured_in": [s_tip - s_meas, h_tip - h_meas],
            "fit_resid_in": list(FIT_RESID[name]),
            "tibia_belly_force_n": float(contact.data.force_matrix_w[0].norm(dim=-1).max()),
            "tibia_net_contact_n": float(contact.data.net_forces_w[0].norm(dim=-1).max()),
            "tibia_belly_gap_in": tibia_belly_gap_in(),
        }
    out["poses"] = poses
    out["root_drift_m"] = float((robot.data.body_pos_w[0, b_root] - root_pose0[0, :3]).norm())

    # sweeps: hip target walks -68 -> +70.7 deg (counts 0 -> 1069) by angle under the plant's PD, knee held
    h_lo, h_hi = hip_rad(0.0), hip_rad(float(D.HW_HIP_FULL_COUNTS))

    def counts_of(h: float) -> float:
        rod = float(L.hip_actuator_length(torch.tensor(h, dtype=torch.float64)))
        return (rod / IN - D.hw_hip_rod_in(0.0)) * 25.4 * D.HW_FIT_2026_11_24["hip_cpm"]  # the HIP's counts/mm

    sweeps = {}
    for kc in (0, 24, 157, 175):
        k = knee_rad(kc)
        place(h_lo, k)
        step(20)
        rec = {"first_contact_count": None, "first_net_contact_count": None, "first_gap_le0_count": None,
               "first_lag_gt_1deg_count": None, "max_contact_n": 0.0, "max_net_contact_n": 0.0, "max_lag_deg": 0.0,
               "min_gap_in": float("inf"), "min_gap_at_count": None, "max_knee_dev_deg": 0.0, "trace": []}
        n_inc = int(math.ceil(math.degrees(h_hi - h_lo) / args.sweep_step_deg))
        for i in range(n_inc + 1 + 50):  # + 1 s settled at the end
            tgt = min(h_hi, h_lo + math.radians(args.sweep_step_deg) * i)
            place(tgt, k, teleport=False)
            step(4)
            got = float(robot.data.joint_pos[0, j_hip])
            c_got = counts_of(got)
            lag = math.degrees(tgt - got)
            f = float(contact.data.force_matrix_w[0].norm(dim=-1).max())
            fn = float(contact.data.net_forces_w[0].norm(dim=-1).max())
            gap = tibia_belly_gap_in()
            rec["max_contact_n"], rec["max_net_contact_n"] = max(rec["max_contact_n"], f), max(rec["max_net_contact_n"], fn)
            rec["max_lag_deg"] = max(rec["max_lag_deg"], lag)
            rec["max_knee_dev_deg"] = max(rec["max_knee_dev_deg"], abs(math.degrees(float(robot.data.joint_pos[0, j_knee]) - k)))
            if i % 20 == 0:  # coarse trace: hip counts, hip target counts, knee deviation (deg), knee velocity, contact, gap
                rec["trace"].append([round(c_got, 1), round(counts_of(tgt), 1),
                                     round(math.degrees(float(robot.data.joint_pos[0, j_knee]) - k), 2),
                                     round(math.degrees(float(robot.data.joint_vel[0, j_knee])), 2),
                                     round(float(robot.data.applied_torque[0, j_knee]), 1), round(fn, 1), round(gap, 2)])
            if gap < rec["min_gap_in"]:
                rec["min_gap_in"], rec["min_gap_at_count"] = gap, c_got
            for key, hit in (("first_contact_count", f > 1.0), ("first_net_contact_count", fn > 1.0),
                             ("first_gap_le0_count", gap <= 0.0), ("first_lag_gt_1deg_count", lag > 1.0)):
                if rec[key] is None and hit:
                    rec[key] = c_got
        rec.update({"knee_interior_deg": 90.0 - math.degrees(k), "hip_deg_reached": math.degrees(got),
                    "hip_counts_reached": c_got})
        sweeps[str(kc)] = rec
    out["sweeps"] = sweeps
    out["ok"] = True
except Exception as e:  # print before close: Kit can hang in close() on an uncaught error
    traceback.print_exc()
    out.update({"ok": False, "error": repr(e)})
finally:
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("POSE_CHECK_DONE", json.dumps(out.get("ok")), flush=True)
    sys.stdout.flush()
    # Kit sometimes spins in close() after the work is done (seen twice on 2026-11-24); results are already on disk, so
    # bound the shutdown instead of leaving a hung Kit sharing the DerivedDataCache with the next run.
    import threading

    threading.Timer(60.0, lambda: os._exit(0)).start()
    app.close()
