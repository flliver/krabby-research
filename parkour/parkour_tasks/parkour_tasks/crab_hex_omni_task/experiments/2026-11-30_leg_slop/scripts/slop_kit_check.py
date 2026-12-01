#!/usr/bin/env python3
"""Leg slop, PLAN step 3: the implementation check in Kit (~0.3 GPU-h). Units and mechanism, not a fit.

One process, N envs, the H19 eval env (plant A15+B_hw1124) plus the slop knobs given with ``--set``. Per env:

1. HANG (0-3 s): the robot's belly rests on a kinematic table high enough that every toe hangs free; the legs are
   commanded to run 8's per-leg stand counts (encoder frame). Check: the live hip / knee angle equals the physical
   target, and physical - encoder equals the drawn hidden offsets (+ the rest angle), i.e. a hanging leg sits at the
   map angle.
2. YAW (3-9 s, still hanging): a feed-forward torque +T, -T, +T on every Body_Hip joint, 2 s each. Check: the swing
   between the +T and -T holds equals the drawn yaw band (full width) plus 2 T / kp.
3. LOWER (from 9 s): the table goes down at 1 cm/s to below the floor. Per leg: first contact = the table height at
   which its foot load first exceeds 5 N; belly free = the table height at which the belly first clears the table by
   2 mm (held 10 steps); delta_i = contact_i - belly free (run 8's measure). Check: delta_i lies inside the bracket
   [F_i / S_zz, F_i * C_zz] (+-0.25 in) that the drawn joint stiffness predicts at the leg's live pose with the foot
   load F_i at belly free (C = J K^-1 J^T; C_zz = toe free to slide, 1/S_zz = toe pinned).
4. STAND (10 s on the floor). Check: no env tips (|roll|, |pitch| <= 10 deg, belly >= 5 cm above the floor).

The tolerances are pre-registered in CHARTER.md before the run.

    python -I -B slop_kit_check.py --out DIR [--envs 24] [--set KRABBY_DR_SLOP_KV=2500:10000 ...] --headless
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
EXPS = CAMP.parent
PKG = EXPS.parent
REPO = EXPS.parents[4]
PARKOUR = REPO / "parkour"
SH_SCRIPTS = EXPS / "2026-10-13_stand_height" / "scripts"
EVAL_ENV = EXPS / "2026-11-25_hw1124_full_retrain" / "results" / "H19" / "bake" / "student_play_hw1124.env"
PARAMS = CAMP / "results" / "slop_params_v0.json"
TASK_ID = "Isaac-Crab-Hex-Omni-Walk-Play-v0"
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
SIDE = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
IN = 0.0254

TABLE_TOP0_M = 0.80          # belly on the table, every toe free (sim toes hang ~21-27 in below the belly)
LOWER_M_S = 0.01
HANG_S, YAW_HOLD_S = 3.0, 2.0
STAND_S = 10.0
YAW_T_NM = 15.0
CONTACT_N = 5.0
BELLY_CLEAR_M = 0.002
BELLY_HOLD_STEPS = 10
TABLE_X_M, TABLE_Y_M, TABLE_H_M = 0.90, 0.70, 2.0
BELLY_HALF_Z_M = 0.15875


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_env_file(p: Path) -> dict:
    out = {}
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k] = v
    return out


def parse_args(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], help="KEY=VALUE (KRABBY_DR_SLOP_* / KRABBY_DR_MASS only)")
    ap.add_argument("--dose", action="store_true", help="PLAN step 4: read every knob's dose back (after HANG), then stop")
    return ap.parse_known_args(argv)


def main(argv=None) -> int:
    o, rest = parse_args(sys.argv[1:] if argv is None else argv)
    want = read_env_file(EVAL_ENV)
    for kv in o.set:
        k, v = kv.split("=", 1)
        if not (k.startswith("KRABBY_DR_SLOP_") or k == "KRABBY_DR_MASS"):
            raise SystemExit(f"--set {k}: only KRABBY_DR_SLOP_* / KRABBY_DR_MASS")
        want[k] = v
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    os.environ.update(want)
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap)
    app_args = ap.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[SKC] Kit up in {time.time() - t0:.1f}s", flush=True)
    try:
        return run(o, app_args, want)
    except BaseException as exc:  # noqa: BLE001  (print before close: close() can hang on an exception)
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[SKC][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        app.close()


def run(o, app_args, want: dict) -> int:  # noqa: C901 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    for p in (str(REPO), str(PARKOUR), str(PARKOUR / "parkour_tasks")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import isaaclab.sim as sim_utils  # noqa: PLC0415
    import parkour_isaaclab  # noqa: PLC0415
    import parkour_tasks  # noqa: F401,PLC0415

    for mod in (parkour_tasks, parkour_isaaclab):
        where = [str(Path(x).resolve()) for x in (getattr(mod, "__path__", None) or [mod.__file__])]
        if not where[0].startswith(str(REPO)):          # a namespace package: this checkout must come first
            raise SystemExit(f"{mod.__name__} imported from {where}, not this checkout {REPO}")
        print(f"[SKC] {mod.__name__} from {where}", flush=True)
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415
    from isaaclab.envs.mdp import time_out as il_time_out  # noqa: PLC0415
    from isaaclab.managers import EventTermCfg, TerminationTermCfg  # noqa: PLC0415
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415

    import parkour_isaaclab.envs.mdp.observations as _pio  # noqa: PLC0415
    from parkour_tasks.crab_hex_forward_task.mdp import parkour_actions as _pa  # noqa: PLC0415

    for f in (_pio.__file__, _pa.__file__):
        if not str(Path(f).resolve()).startswith(str(REPO)):
            raise SystemExit(f"{f} is not from this checkout {REPO}")
    K = _load(SH_SCRIPTS / "sh_kin.py", "_skc_sh_kin")
    D = K.dims
    params = json.loads(PARAMS.read_text())
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    N = int(o.envs)
    krabby_now = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}
    if krabby_now != dict(sorted(want.items())):
        raise SystemExit(f"KRABBY_* changed after the task import: {set(krabby_now.items()) ^ set(want.items())}")

    # ---------------------------------------------------------------- the command pose (run 8's per-leg counts)
    sz = params["stiffness"]["run8_pose_deg"]

    # ---------------------------------------------------------------- env cfg
    env_cfg = parse_env_cfg(TASK_ID, device=app_args.device, num_envs=N)
    ep_s = HANG_S + 3 * YAW_HOLD_S + (TABLE_TOP0_M + 0.10) / LOWER_M_S + STAND_S + 10.0
    env_cfg.episode_length_s = ep_s
    term = env_cfg.terminations
    for name in list(vars(term)):
        if getattr(term, name) is not None:
            setattr(term, name, None)
    term.total_terminates = TerminationTermCfg(func=il_time_out, time_out=True)
    ev = env_cfg.events
    dropped = []
    for name, t in list(vars(ev).items()):
        if t is None:
            continue
        mode = getattr(t, "mode", None)
        if name in ("reset_robot_joints",) or mode == "interval" or name.startswith(("randomize_", "random_", "push",
                                                                                     "rsi")):
            if name == "randomize_rigid_body_mass" and "KRABBY_DR_MASS" in want:
                continue
            dropped.append(name)
            setattr(ev, name, None)
    env_cfg.scene.skc_table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SkcTable",
        spawn=sim_utils.CuboidCfg(
            size=(TABLE_X_M, TABLE_Y_M, TABLE_H_M),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -5.0)),
    )
    env_cfg.commands.base_velocity.debug_vis = False
    print(f"[SKC] events dropped {dropped}", flush=True)
    env = gym.make(TASK_ID, cfg=env_cfg).unwrapped
    env.reset()
    dev = env.device
    robot = env.scene["robot"]
    table = env.scene["skc_table"]
    term_a = env.action_manager.get_term("joint_pos")
    jn = list(robot.joint_names)
    hip_ids = [jn.index(f"{l}_Hip_Femur_RevoluteJoint") for l in LEGS]
    knee_ids = [jn.index(f"{l}_Femur_Tibia_RevoluteJoint") for l in LEGS]
    yaw_ids = [jn.index(f"{l}_Body_Hip_RevoluteJoint") for l in LEGS]
    knee_sign = torch.tensor(SIDE, device=dev)
    foot_ids = feet_body_ids(robot)
    csens = contact_sensor(env)
    foot_sids = foot_sensor_ids(csens, robot, foot_ids)
    print(f"[SKC] feet {[robot.body_names[i] for i in foot_ids]} (sensor ids {foot_sids})", flush=True)
    origin = env.scene.env_origins.clone()
    dt = env.step_dt

    def place_table(top_z):
        tpos = origin.clone()
        tpos[:, 2] = top_z - 0.5 * TABLE_H_M
        q = torch.zeros((N, 4), device=dev)
        q[:, 0] = 1.0
        table.write_root_pose_to_sim(torch.cat([tpos, q], dim=-1))   # (GPU kinematic targets: not implemented)

    # spawn: belly on the table, joints at the command pose (physical = written; the rods re-sync, PLAN step 2 §3.7)
    # ONE pose for all six legs = run 8's per-leg stand pose averaged: run 8's own per-leg counts encode the real
    # robot's per-leg geometry errors (the sim's legs are identical), so they leave the sim's toes 0.6-1.7 in apart
    # (rigid plumbing run, 2026-11-30) and the table-lowering delta would measure geometry, not compliance
    th_m = sum(math.radians(sz[l][0]) for l in LEGS) / 6.0
    tk_m = sum(math.radians(sz[l][1]) for l in LEGS) / 6.0
    th = torch.full((6,), th_m, device=dev)
    tk = torch.full((6,), tk_m, device=dev) * knee_sign
    jp = robot.data.default_joint_pos.clone()
    jp[:, hip_ids] = th
    jp[:, knee_ids] = tk
    pos = origin.clone()
    pos[:, 2] = TABLE_TOP0_M + BELLY_HALF_Z_M + 0.003
    q = torch.zeros((N, 4), device=dev)
    q[:, 0] = 1.0
    robot.write_root_pose_to_sim(torch.cat([pos, q], dim=-1))
    robot.write_root_velocity_to_sim(torch.zeros((N, 6), device=dev))
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    place_table(TABLE_TOP0_M)
    if hasattr(term_a, "_rod_sync_needed"):
        term_a._rod_sync_needed[:] = True
    # the action that commands that pose: target = default + scale * raw (the env's own default and scale, checked)
    scale = float(K.ROD_SCALE)
    d0 = robot.data.default_joint_pos[0]
    a_h = [(float(th[i]) - float(d0[hip_ids[i]])) / scale for i in range(6)]
    a_k = [(float(tk[i]) - float(d0[knee_ids[i]])) / scale for i in range(6)]
    action = torch.tensor([0.0] * 6 + a_h + a_k, device=dev).expand(N, 18).clone()
    if max(abs(x) for x in a_h + a_k) > 4.8:
        raise SystemExit(f"command pose outside the +-4.8 raw clip: {a_h} {a_k}")
    rec_action = action[0].cpu().tolist()

    rec = {"knobs": {k: v for k, v in want.items() if k.startswith(("KRABBY_DR_SLOP", "KRABBY_DR_MASS"))},
           "envs": N, "dt": dt, "pose_deg_mean": [math.degrees(th_m), math.degrees(tk_m)], "action18": rec_action}

    def step(top_z=None, ff=None):
        if top_z is not None:
            place_table(top_z)
        if ff is not None:
            robot.set_joint_effort_target(ff, joint_ids=yaw_ids)
        env.step(action)

    # ---- 1. HANG
    for _ in range(int(HANG_S / dt)):
        step()
    toe_b0 = toe_z_body(robot, foot_ids)                 # (N, 6) hanging toe height in the body frame
    live_h = robot.data.joint_pos[:, hip_ids]
    live_k = robot.data.joint_pos[:, knee_ids] * knee_sign
    tgt_h = robot.data.joint_pos_target[:, hip_ids]
    tgt_k = robot.data.joint_pos_target[:, knee_ids] * knee_sign
    enc_h = getattr(term_a, "hip_rod_angle", None)
    enc_k = getattr(term_a, "knee_rod_angle", None)
    rec["hang"] = {
        "live_minus_target_deg": {"hip_absmax": deg_absmax(live_h - tgt_h), "knee_absmax": deg_absmax(live_k - tgt_k)},
        "phys_minus_enc_deg": None if enc_h is None else {
            "hip": (tgt_h - enc_h).mul(180 / math.pi).cpu().tolist(),
            "knee": (tgt_k - enc_k * knee_sign).mul(180 / math.pi).cpu().tolist()},
        "stiffness": {"hip": robot.data.joint_stiffness[:, hip_ids].cpu().tolist(),
                      "knee": robot.data.joint_stiffness[:, knee_ids].cpu().tolist()},
        "damping": {"hip": robot.data.joint_damping[:, hip_ids].cpu().tolist(),
                    "knee": robot.data.joint_damping[:, knee_ids].cpu().tolist()},
        "slop_draws": slop_draws(term_a),
        "pred_phys_err_deg": pred_phys_err(term_a, tgt_h, tgt_k),
        "per_leg_deg": {"live_h": (live_h * 180 / math.pi).cpu().tolist(), "live_k": (live_k * 180 / math.pi).cpu().tolist(),
                        "tgt_h": (tgt_h * 180 / math.pi).cpu().tolist(), "tgt_k": (tgt_k * 180 / math.pi).cpu().tolist(),
                        "enc_h": None if enc_h is None else (enc_h * 180 / math.pi).cpu().tolist(),
                        "enc_k": None if enc_k is None else (enc_k * knee_sign * 180 / math.pi).cpu().tolist()},
        "enc_minus_cmd_deg": None if enc_h is None else {
            "hip_absmax": deg_absmax(enc_h - th[None, :]),
            "knee_absmax": deg_absmax(enc_k * knee_sign - tk_m)},
    }
    if o.dose:
        rec["dose"] = dose_phases(env, robot, term_a, action, hip_ids, knee_ids, knee_sign, step, dt, N, dev)
        (out / "slop_kit_check.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"[SKC] wrote {out / 'slop_kit_check.json'} (dose)", flush=True)
        env.close()
        return 0
    # ---- 2. YAW
    yaw_at = []
    for sgn in (1.0, -1.0, 1.0):
        ff = torch.full((N, 6), sgn * YAW_T_NM, device=dev)
        for _ in range(int(YAW_HOLD_S / dt)):
            step(ff=ff)
        yaw_at.append(robot.data.joint_pos[:, yaw_ids].clone())
    step(ff=torch.zeros((N, 6), device=dev))
    kp_yaw = yaw_kp(robot, yaw_ids, N, dev)
    swing = 0.5 * ((yaw_at[0] - yaw_at[1]) + (yaw_at[2] - yaw_at[1]))
    rec["yaw"] = {"swing_deg": (swing * 180 / math.pi).cpu().tolist(),
                  "two_T_over_kp_deg": (2 * YAW_T_NM / kp_yaw.clamp_min(1e-6) * 180 / math.pi).cpu().tolist(),
                  "torque_nm": YAW_T_NM}
    # ---- 3. LOWER
    top = TABLE_TOP0_M
    contact = torch.full((N, 6), float("nan"), device=dev)
    above = torch.zeros((N, 6), dtype=torch.long, device=dev)
    free_at = torch.full((N,), float("nan"), device=dev)
    free_run = torch.zeros((N,), dtype=torch.long, device=dev)
    f_free = torch.full((N, 6), float("nan"), device=dev)
    comp = torch.full((N, 6), float("nan"), device=dev)
    q_free = {"hip": torch.full((N, 6), float("nan"), device=dev), "knee": torch.full((N, 6), float("nan"), device=dev)}
    while top > -0.10:
        top -= LOWER_M_S * dt
        step(top_z=top)
        fz = foot_normal(csens, foot_sids)                                  # (N, 6)
        above = torch.where(fz > CONTACT_N, above + 1, torch.zeros_like(above))
        first = torch.isnan(contact) & (above >= 3)
        contact = torch.where(first, torch.full_like(contact, top + 3 * LOWER_M_S * dt), contact)
        belly = lowest_belly_z(robot)
        clear = (belly - top) > BELLY_CLEAR_M
        free_run = torch.where(clear, free_run + 1, torch.zeros_like(free_run))
        newly = torch.isnan(free_at) & (free_run >= BELLY_HOLD_STEPS)
        if bool(newly.any()):
            free_at = torch.where(newly, torch.full_like(free_at, top + BELLY_HOLD_STEPS * LOWER_M_S * dt), free_at)
            f_free[newly] = fz[newly]
            q_free["hip"][newly] = robot.data.joint_pos[newly][:, hip_ids]
            q_free["knee"][newly] = (robot.data.joint_pos[newly][:, knee_ids] * knee_sign)
            comp[newly] = (toe_z_body(robot, foot_ids) - toe_b0)[newly]
    delta = (contact - free_at[:, None]) / IN
    kh = robot.data.joint_stiffness[:, hip_ids]
    kk = robot.data.joint_stiffness[:, knee_ids]
    br_lo, br_hi = compliance_bracket(K, q_free["hip"], q_free["knee"], kh, kk)    # m/N
    pred_lo = f_free * br_lo / IN
    pred_hi = f_free * br_hi / IN
    rec["lower"] = {"contact_m": contact.cpu().tolist(), "belly_free_m": free_at.cpu().tolist(),
                    "delta_in": delta.cpu().tolist(), "compression_in": (comp / IN).cpu().tolist(),
                    "foot_load_n": f_free.cpu().tolist(),
                    "pred_pinned_in": pred_lo.cpu().tolist(), "pred_free_in": pred_hi.cpu().tolist()}
    # ---- 4. STAND
    roll_max = torch.zeros(N, device=dev)
    pitch_max = torch.zeros(N, device=dev)
    belly_min = torch.full((N,), 9.0, device=dev)
    for _ in range(int(STAND_S / dt)):
        step(top_z=-0.10)
        r, p = roll_pitch(robot.data.root_quat_w)
        roll_max = torch.maximum(roll_max, r.abs())
        pitch_max = torch.maximum(pitch_max, p.abs())
        belly_min = torch.minimum(belly_min, lowest_belly_z(robot) - origin[:, 2])
    rec["stand"] = {"roll_max_deg": (roll_max * 180 / math.pi).cpu().tolist(),
                    "pitch_max_deg": (pitch_max * 180 / math.pi).cpu().tolist(),
                    "belly_min_m": belly_min.cpu().tolist(),
                    "root_z_end_m": (robot.data.root_pos_w[:, 2] - origin[:, 2]).cpu().tolist()}
    (out / "slop_kit_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[SKC] wrote {out / 'slop_kit_check.json'}", flush=True)
    env.close()
    return 0


# ===================================================================================== helpers
def dose_phases(env, robot, term, action, hip_ids, knee_ids, knee_sign, step, dt, N, dev):  # noqa: C901
    """PLAN step 4: read each armed knob's dose back from the sim, legs hanging.

    * gains: PhysX hip / knee stiffness and damping == the drawn k / d (per env, per joint);
    * mass: the articulation's total mass == plant + the drawn body-mass delta;
    * rod obs: policy obs columns 29-40 == the encoder-frame angle - default (24-col joint block from col 17);
    * play: a +-T feed-forward on hip and knee, swing - 2T/k == the drawn full band;
    * dead zone / breakaway: a rod command step of 0.5 x dz moves nothing; 3 x dz starts after ~delay, stops in the band.
    """
    import torch  # noqa: PLC0415

    s = getattr(term, "_slop", None)
    d = {}
    if s is None:
        return {"slop": None}
    view = robot.root_physx_view
    st_ = view.get_dof_stiffnesses().to(dev)
    dm_ = view.get_dof_dampings().to(dev)
    if s.k[0] is not None:
        d["gains_err_rel"] = {
            "k_hip": float(((st_[:, hip_ids] - s.k[0]) / s.k[0]).abs().max()),
            "k_knee": float(((st_[:, knee_ids] - s.k[1]) / s.k[1]).abs().max()),
            "d_hip": float(((dm_[:, hip_ids] - s.d[0]) / s.d[0]).abs().max()),
            "d_knee": float(((dm_[:, knee_ids] - s.d[1]) / s.d[1]).abs().max())}
    m = view.get_masses().to(dev)
    d["mass_total_kg"] = m.sum(dim=1).cpu().tolist()
    obs = env.obs_buf["policy"] if isinstance(env.obs_buf, dict) else env.obs_buf
    if s.rod_obs and term.hip_rod_angle is not None:
        dflt = robot.data.default_joint_pos
        d["rod_obs_err_deg"] = {
            "hip": float((obs[:, 17 + torch.tensor(hip_ids, device=dev)] - (term.hip_rod_angle - dflt[:, hip_ids])).abs().max()) * 57.29578,
            "knee": float((obs[:, 17 + torch.tensor(knee_ids, device=dev)] - (term.knee_rod_angle - dflt[:, knee_ids])).abs().max()) * 57.29578,
            "obs_minus_live_hip_absmax_deg": float((obs[:, 17 + torch.tensor(hip_ids, device=dev)] - (robot.data.joint_pos[:, hip_ids] - dflt[:, hip_ids])).abs().max()) * 57.29578}
    if s.band[0] is not None:
        th_ff, tk_ff = 40.0, 6.0          # above the hanging leg's gravity torque (hip 17, knee 1 N*m) so the band is crossed
        at = []
        for sgn in (1.0, -1.0, 1.0):
            ff = torch.zeros((N, len(robot.joint_names)), device=dev)
            ff[:, hip_ids] = sgn * th_ff
            ff[:, knee_ids] = sgn * tk_ff * knee_sign
            for _ in range(int(2.0 / dt)):
                robot.set_joint_effort_target(ff)
                step()
            at.append((robot.data.joint_pos[:, hip_ids].clone(), robot.data.joint_pos[:, knee_ids].clone() * knee_sign))
        robot.set_joint_effort_target(torch.zeros((N, len(robot.joint_names)), device=dev))
        step()
        for j, (name, T, k, b) in enumerate((("hip", th_ff, st_[:, hip_ids], s.band[0]),
                                            ("knee", tk_ff, st_[:, knee_ids], s.band[1]))):
            sw = 0.5 * ((at[0][j] - at[1][j]) + (at[2][j] - at[1][j]))
            free = sw - 2.0 * T / k
            d[f"play_{name}"] = {"swing_minus_2T_over_k_deg": (free * 57.29578).cpu().tolist(),
                                  "band_full_deg": (2.0 * b * 57.29578).cpu().tolist()}
    if s.gate_on:
        from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_linkage as lk  # noqa: PLC0415

        res = {}
        for j, (name, ids, cols) in enumerate((("hip", hip_ids, slice(6, 12)), ("knee", knee_ids, slice(12, 18)))):
            mount = getattr(term, "knee_mount", lk.DEFAULT_KNEE_MOUNT)
            dflt = robot.data.default_joint_pos
            dz = s.dz[j]
            for tag, mult, hold_s in (("small", 0.5, 1.5), ("large", 3.0, 3.0)):
                # the command = the rod's ACTUAL position +- mult x dz (the rod stopped anywhere inside its band, so a
                # step relative to the old command could cross the dead zone), through the linkage's own inverse
                a = action.clone()
                if name == "hip":
                    rod_t = (term._hip_rod_len + mult * dz).clamp(lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M)
                    th_c = lk.hip_angle_from_length(rod_t)
                    a[:, cols] = (th_c - dflt[:, hip_ids]) / 0.25
                else:
                    rod_t = (term._knee_rod_len + mult * dz).clamp(lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M)
                    th_h0 = dflt[:, hip_ids]                             # the knee command is read at the default hip
                    tk_c = lk.knee_angle_from_length(rod_t, th_h0, mount=mount)
                    a[:, cols] = (tk_c * knee_sign - dflt[:, knee_ids]) / 0.25
                enc0 = (term.hip_rod_angle if name == "hip" else term.knee_rod_angle * knee_sign).clone()
                t_move = torch.full_like(enc0, float("nan"))
                rod_len = term._hip_rod_len if name == "hip" else term._knee_rod_len
                rod0 = rod_len.clone()
                for i in range(int(hold_s / dt)):
                    env.step(a)
                    rl = term._hip_rod_len if name == "hip" else term._knee_rod_len
                    moved = (rl - rod0).abs() > 1e-6
                    t_move = torch.where(torch.isnan(t_move) & moved, torch.full_like(t_move, (i + 1) * dt), t_move)
                rl = term._hip_rod_len if name == "hip" else term._knee_rod_len
                res[f"{name}_{tag}"] = {"rod_moved_m_absmax": float((rl - rod0).abs().max()),
                                        "t_first_move_s": t_move.cpu().tolist(),
                                        "rod_travel_over_dz": ((rl - rod0).abs() / dz).cpu().tolist()}
                for _ in range(int(1.5 / dt)):                           # back to the hold pose
                    env.step(action)
            res[f"{name}_draws"] = {"dz_m": s.dz[j].cpu().tolist(), "delay_s": s.delay[j].cpu().tolist(),
                                    "ramp_s": s.ramp[j].cpu().tolist(), "stop_frac": s.stop_frac[j].cpu().tolist()}
        d["gate"] = res
    return d


def pred_phys_err(term, tgt_h, tgt_k):
    """|joint target - an independent prediction| (deg): the hip / knee angle of the ENCODER rod plus the drawn home
    offset in rod metres (DESIGN 3.1: rod + counts / cpm, clamped to the window), plus the drawn toe + rest offsets."""
    s = getattr(term, "_slop", None)
    if s is None:
        return None
    from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_linkage as lk  # noqa: PLC0415

    dl_h = s.dL[0] if s.dL[0] is not None else 0.0
    dl_k = s.dL[1] if s.dL[1] is not None else 0.0
    th = lk.hip_angle_from_length((term._hip_rod_len + dl_h).clamp(lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M))
    if s.off[0] is not None:
        th = th + s.off[0]
    mount = getattr(term, "knee_mount", lk.DEFAULT_KNEE_MOUNT)
    tk = lk.knee_angle_from_length((term._knee_rod_len + dl_k).clamp(lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M), th,
                                   mount=mount)
    if s.off[1] is not None:
        tk = tk + s.off[1]
    return {"hip_absmax": deg_absmax(tgt_h - th), "knee_absmax": deg_absmax(tgt_k - tk)}


def yaw_kp(robot, yaw_ids, n, dev):
    """The Body_Hip follower's kp from its (explicit) actuator cfg; PhysX reads 0 for an explicit drive."""
    import torch  # noqa: PLC0415

    for act in robot.actuators.values():
        ids = list(act.joint_indices) if not isinstance(act.joint_indices, slice) else []
        if ids and set(yaw_ids) <= set(int(i) for i in ids):
            st = act.stiffness
            cols = [ids.index(i) for i in yaw_ids]
            return st[:, cols].to(dev)
    return torch.full((n, 6), 2000.0, device=dev)


def toe_z_body(robot, foot_ids):
    """Each foot's height in the body frame (m): z of R^T (p_foot - p_root). Up the leg = larger."""
    from isaaclab.utils import math as M  # noqa: PLC0415

    inv = getattr(M, "quat_apply_inverse", None) or M.quat_rotate_inverse
    rel = robot.data.body_pos_w[:, foot_ids, :] - robot.data.root_pos_w[:, None, :]
    q = robot.data.root_quat_w[:, None, :].expand(-1, len(foot_ids), -1)
    return inv(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(rel.shape)[:, :, 2]


def deg_absmax(t) -> float:
    return float(t.abs().max()) * 180.0 / math.pi


def slop_draws(term) -> dict | None:
    """The action term's realized per-env slop draws (whatever tensors builder A exposes), as lists."""
    s = getattr(term, "_slop", None) or getattr(term, "slop", None)
    if s is None:
        return None
    out = {}
    for k, v in vars(s).items():
        if hasattr(v, "detach") and v.ndim >= 1 and v.numel() <= 100000:
            out[k] = v.detach().float().cpu().tolist()
    return out


def feet_body_ids(robot) -> list:
    names = list(robot.body_names)
    ids = []
    for l in LEGS:
        cand = [i for i, n in enumerate(names) if n.startswith(l) and ("Foot" in n or "Pad" in n or "Toe" in n)]
        if not cand:
            cand = [i for i, n in enumerate(names) if n.startswith(l) and "Tibia" in n]
        if not cand:
            raise SystemExit(f"no foot body for {l} in {names}")
        ids.append(cand[0])
    return ids


def contact_sensor(env):
    for name, s in env.scene.sensors.items():
        if "contact" in name.lower():
            return s
    raise SystemExit(f"no contact sensor in {list(env.scene.sensors)}")


def foot_sensor_ids(sensor, robot, foot_ids) -> list:
    """The contact sensor's own indices of the robot's foot bodies (by name)."""
    snames = list(sensor.body_names)
    rnames = list(robot.body_names)
    out = []
    for b in foot_ids:
        n = rnames[b]
        if n not in snames:
            raise SystemExit(f"foot body {n} is not in the contact sensor's bodies {snames}")
        out.append(snames.index(n))
    return out


def foot_normal(sensor, sensor_ids):
    return sensor.data.net_forces_w[:, sensor_ids, 2].clamp_min(0.0)


def lowest_belly_z(robot):
    import torch  # noqa: PLC0415

    # belly corners in the body frame (the 28 x 48 in footprint is irrelevant for the clearance; the four +-0.3 m corners)
    pts = torch.tensor([[0.3, 0.3, -BELLY_HALF_Z_M], [0.3, -0.3, -BELLY_HALF_Z_M], [-0.3, 0.3, -BELLY_HALF_Z_M],
                        [-0.3, -0.3, -BELLY_HALF_Z_M]], device=robot.device)
    from isaaclab.utils.math import quat_apply  # noqa: PLC0415

    q = robot.data.root_quat_w[:, None, :].expand(-1, 4, -1)
    w = quat_apply(q.reshape(-1, 4), pts.repeat(q.shape[0], 1)).reshape(-1, 4, 3)
    return robot.data.root_pos_w[:, 2] + w[:, :, 2].min(dim=1).values


def roll_pitch(quat):
    from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi  # noqa: PLC0415

    r, p, _ = euler_xyz_from_quat(quat)
    return wrap_to_pi(r), wrap_to_pi(p)


def compliance_bracket(K, th, tk, kh, kk):
    """Per leg: (1/S_zz, C_zz) in m/N at the live pose -- the toe pinned / free to slide (C = J K^-1 J^T)."""
    phi = th + tk
    du_dth = -K.FEMUR_LEN_M * th.sin() - K.TIBIA_LEN_M * phi.cos()
    du_dtk = -K.TIBIA_LEN_M * phi.cos()
    dz_dth = -K.FEMUR_LEN_M * th.cos() + K.TIBIA_LEN_M * phi.sin()
    dz_dtk = K.TIBIA_LEN_M * phi.sin()
    cuu = du_dth ** 2 / kh + du_dtk ** 2 / kk
    czz = dz_dth ** 2 / kh + dz_dtk ** 2 / kk
    cuz = du_dth * dz_dth / kh + du_dtk * dz_dtk / kk
    pinned = czz - cuz ** 2 / cuu          # 1 / S_zz (Schur complement)
    return pinned, czz


if __name__ == "__main__":
    sys.exit(main())
