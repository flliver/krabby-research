# SPDX-License-Identifier: BSD-3-Clause
"""Pose check of the measured-leg plant (A15+B_hw1124) IN ISAAC against the 2026-11-24 robot measurements.

Loads the generated USD through the training scene's own robot cfg, pins the root in the air (its pose and zero
velocity rewritten every physics step: the USD's articulation root is an Xform, so fix_root_link is refused) with
gravity off,
and drives the FL leg from hall counts through the plant's own linkage (crab_hex_linkage, KRABBY_LEG_GEOMETRY):

* poses A-D: FL toe (the footpad centre = the tibia's tip) and the fit's ruler reference point (31.35 in down the
  tibia axis from the knee) in the ruler convention -- side = horizontal distance from the side wall (+ out),
  height = distance below the belly plane (- below) -- against the ruler values and the fit;
* contact facts: the hip swept from count 0 to 1069 under PD with the knee held at 0 / 24 (the robot's tibia hits
  the belly at hip 941-1003) and at 157 / 175 (no belly contact on the robot): first count with tibia-chassis
  contact force, from a filtered contact sensor, and the hip's tracking lag.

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
parser.add_argument("--sweep-step", type=float, default=4.0, help="hip counts per sweep increment")
parser.add_argument("--psi-deg", type=float, default=6.43152, help="|leg-plane yaw| of the fit (deg)")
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
    FIT_RESID = {"A": (-1.32, -2.38), "B": (0.92, 0.29), "C": (-0.46, -1.46), "D": (1.93, 0.28)}  # fit - ruler, in
    out.update({
        "leg_geometry": L.LEG_GEOMETRY, "knee_mount": L.DEFAULT_KNEE_MOUNT, "usd": os.environ.get("KRABBY_HEX_USD_PATH"),
        "linkage_file": L.__file__, "plant": os.environ.get("KRABBY_PLANT"),
    })
    if L.LEG_GEOMETRY != D.LEG_GEOMETRY_HW_2026_11_24:
        raise RuntimeError(f"needs the measured leg, got {L.LEG_GEOMETRY!r}")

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
    yaw_joint = math.copysign(math.radians(args.psi_deg), m_yaw) - m_yaw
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
        w, x, y, z = q.tolist()
        qv = torch.tensor([x, y, z], dtype=v.dtype, device=v.device)
        t = 2.0 * torch.linalg.cross(qv, v)
        return v + w * t + torch.linalg.cross(qv, t)

    def quat_inv_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        w, x, y, z = q.tolist()
        return quat_apply(torch.tensor([w, -x, -y, -z], device=v.device), v)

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
        # the fit's ruler reference point: 31.35 in down the tibia axis from the knee (tibia local +z = up the part,
        # knee at local z = +0.326 m; the outline's a-axis)
        tq = robot.data.body_quat_w[0, b_tib]
        knee_w = robot.data.body_pos_w[0, b_tib] + quat_apply(tq, torch.tensor([0.0, 0.0, 12.835 * IN], device=pad.device))
        down = quat_apply(tq, torch.tensor([0.0, 0.0, -1.0], device=pad.device))
        ref_w = knee_w + 31.3488 * IN * down
        s_tip, h_tip = ruler(pad)
        s_ref, h_ref = ruler(ref_w)
        poses[name] = {
            "counts": [hc, kc], "hip_deg_cmd": math.degrees(h), "hip_deg_got": math.degrees(got_h),
            "knee_interior_cmd": 90.0 - math.degrees(k), "knee_interior_got": 90.0 - math.degrees(got_k),
            "measured_in": [s_meas, h_meas], "tip_in": [s_tip, h_tip], "ref_in": [s_ref, h_ref],
            "ref_minus_measured_in": [s_ref - s_meas, h_ref - h_meas], "tip_minus_measured_in": [s_tip - s_meas, h_tip - h_meas],
            "fit_resid_in": list(FIT_RESID[name]),
            "tibia_belly_force_n": float(contact.data.force_matrix_w[0].norm(dim=-1).max()),
        }
    out["poses"] = poses
    out["root_drift_m"] = float((robot.data.body_pos_w[0, b_root] - root_pose0[0, :3]).norm())

    # sweeps: hip target walks 0 -> 1069 counts under the plant's PD, knee held; tibia-chassis contact + hip lag
    sweeps = {}
    for kc in (0, 24, 157, 175):
        k = knee_rad(kc)
        place(hip_rad(0.0), k)
        step(20)
        first_contact, first_lag, max_force, max_lag = None, None, 0.0, 0.0
        c = 0.0
        while c <= D.HW_HIP_FULL_COUNTS + 1e-9:
            place(hip_rad(c), k, teleport=False)
            step(4)  # 4 x 5 ms per step of `sweep-step` counts: ~0.2 rad/s, well under the PD bandwidth
            lag = math.degrees(hip_rad(c) - float(robot.data.joint_pos[0, j_hip]))
            f = float(contact.data.force_matrix_w[0].norm(dim=-1).max())
            max_force, max_lag = max(max_force, f), max(max_lag, lag)
            if first_contact is None and f > 1.0:
                first_contact = c
            if first_lag is None and lag > 1.0:
                first_lag = c
            c += args.sweep_step
        sweeps[str(kc)] = {"knee_interior_deg": 90.0 - math.degrees(k), "first_contact_count": first_contact,
                           "first_lag_gt_1deg_count": first_lag, "max_contact_n": max_force, "max_lag_deg": max_lag,
                           "hip_deg_reached": math.degrees(float(robot.data.joint_pos[0, j_hip]))}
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
    app.close()
