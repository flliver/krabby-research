# SPDX-License-Identifier: BSD-3-Clause
"""Settled stance height of a plant at its neutral pose (the stand campaign's H_SETTLED), in Isaac.

Spawns the training scene's robot (plant from KRABBY_PLANT / the PLANT_ENV the launcher exports) over a flat ground plane
with gravity on, holds every joint's PD target at the plant's default pose (the zero action: both pitch actuators at
mid-stroke, cams still), and reports the root (chassis body) height above the floor after it settles, plus the six toe
heights and the spread over the last second. ``h_geom`` (sh_kin's rigid tilted-pad model) is printed beside it so the
anchor ``H_OFFSET = H_SETTLED - h_geom(defaults)`` can be checked (the legacy plant: 1.064 vs 1.0649).

  KRABBY_PLANT=A15+B_hw1124 KRABBY_LEG_GEOMETRY=hw_2026_11_24 KRABBY_HIP_ACTUATOR=yh8_500 KRABBY_HEX_SPAWN_Z=0.940 \
    python settle_isaac.py --headless --out <json> [--seconds 6]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", required=True)
parser.add_argument("--seconds", type=float, default=6.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

out: dict = {}
try:
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    from parkour_tasks.crab_hex_forward_task.config.crab_hex.crab_hex_scene_cfg import _crab_robot_cfg
    from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_linkage as L

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 200.0, device="cuda:0"))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    cfg = _crab_robot_cfg().replace(prim_path="/World/Robot")
    robot = Articulation(cfg)
    sim.reset()
    dt = sim.get_physics_dt()
    q0 = robot.data.default_joint_pos.clone()
    b_root = robot.body_names.index("body") if "body" in robot.body_names else 0
    pads = [robot.body_names.index(f"{leg}_Footpad") for leg in ("FL", "FR", "ML", "MR", "RL", "RR")]
    n = int(args.seconds / dt)
    zs = []
    for i in range(n):
        robot.set_joint_position_target(q0)
        robot.set_joint_velocity_target(torch.zeros_like(q0))
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        zs.append(float(robot.data.body_pos_w[0, b_root, 2]))
    last = zs[-int(1.0 / dt):]
    pos = robot.data.body_pos_w[0]
    quat = robot.data.body_quat_w[0, b_root].tolist()
    out.update({
        "ok": True, "plant": os.environ.get("KRABBY_PLANT"), "leg_geometry": L.LEG_GEOMETRY, "linkage_file": L.__file__,
        "spawn_z": float(cfg.init_state.pos[2]), "seconds": args.seconds,
        "h_settled_m": sum(last) / len(last), "h_spread_last_s_m": max(last) - min(last),
        "root_quat_wxyz": quat, "toe_z_m": [float(pos[j, 2]) for j in pads],
        "joint_err_max_rad": float((robot.data.joint_pos[0] - q0).abs().max()),
        "default_hip_rad": L.hip_default_rad(), "default_knee_left_rad": L.knee_default_left_rad(),
    })
    # the rod forces the (force-free) sim uses to hold this stance: |applied joint torque| / moment arm, per leg
    names = robot.joint_names
    tau = robot.data.applied_torque[0]
    qn = robot.data.joint_pos[0]
    hips = [names.index(f"{leg}_Hip_Femur_RevoluteJoint") for leg in ("FL", "FR", "ML", "MR", "RL", "RR")]
    knees = [names.index(f"{leg}_Femur_Tibia_RevoluteJoint") for leg in ("FL", "FR", "ML", "MR", "RL", "RR")]
    sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=qn.device)
    th = qn[hips].double()
    tk = (qn[knees] * sign).double()
    arm_h = L.hip_moment_arm(th)
    arm_k = L.knee_moment_arm(th, tk, mount=L.DEFAULT_KNEE_MOUNT)
    out["hip_torque_nm"] = [float(x) for x in tau[hips]]
    out["knee_torque_nm"] = [float(x) for x in tau[knees]]
    out["hip_rod_force_n"] = [float(x) for x in (tau[hips].double().abs() / arm_h)]
    out["knee_rod_force_n"] = [float(x) for x in (tau[knees].double().abs() / arm_k)]
except Exception as e:  # print before close: Kit can hang in close() on an uncaught error
    traceback.print_exc()
    out.update({"ok": False, "error": repr(e)})
finally:
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("SETTLE_DONE", json.dumps(out.get("ok")), json.dumps(out.get("h_settled_m")), flush=True)
    sys.stdout.flush()
    threading.Timer(60.0, lambda: os._exit(0)).start()
    app.close()
