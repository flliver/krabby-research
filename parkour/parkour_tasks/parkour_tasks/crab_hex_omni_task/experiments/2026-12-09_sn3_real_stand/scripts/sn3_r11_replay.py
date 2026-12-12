#!/usr/bin/env python3
"""sn3r1: OPEN-LOOP replay of a robot step N (run 11, or 8b's posture-only runs) in the L1 sim plant.

Input: a ``robot_*.json`` from sn3_r11_inputs.py (the robot's own T-line goal sets at their logged times from step N's
start, the start out counts, the start IMU 1-s median, the 20-Hz logged out / PWM / EN series).

Start (sn3_res0's run-like start, nominal L1 cell): the table at the run's typed height, tilted so the body's
firmware-frame attitude at rest = the robot's step-N start reading less the design's IMU zero; belly on it; the joints
at the robot's step-N start counts; settle 0.8 s; the six floor pads at ``floor_clear_in(clear, table)`` below the
settled toes (``L1_CELL['clear']`` unless the design overrides it); 0.3 s more. Then step N, two arms:

* ``S`` (servo): the goal sets go into ``sn3_wrapper.LeadServo`` at their logged times (L 150, the nominal L-150
  speeds of sn3_res0); the envs of one design differ only in the servo's delay / coast draws.
* ``K`` (kinematic): the joints follow the robot's own logged out counts (linear interpolation, NaN held), bypassing
  the servo -- separates the actuator model from geometry / floors / table / IMU zero. The current-sense model runs on
  the robot's logged PWM / EN.

Design keys (json list, each one design x ``reps`` envs; every key optional, default = today's plant):
``arm`` S | K, ``reps``, ``label``, ``clear`` (6, in, 23.5-in basis, legs FL FR ML MR RL RR), ``home_h`` / ``home_k``
(6, counts, robot convention), ``table_rise_in`` (A: the table top sits A x (1 - belly load fraction, low-passed
0.3 s) above the typed loaded height; 0 = today's rigid table), ``imu_zero_deg`` ([roll, pitch] firmware frame: the
IMU reads the body attitude + this).

No force stall, no IMU sway, no training draws: the plant is today's L1 plant (sn3_wrapper's known gap stays).

    sn3 kit runner: python -B sn3_r11_replay.py --out DIR --robot robot_run11.json [--designs designs.json] --headless
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
IN = 0.0254
SETTLE_S = 0.8
PRE_S = 0.3
RISE_TAU_S = 0.3
DEFAULT_DESIGNS = [{"arm": "S", "reps": 16, "label": "S_nominal"}, {"arm": "K", "reps": 2, "label": "K_nominal"}]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--designs", help="json file: a list of designs (module doc); default S x16 + K x2 nominal")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--a-type", default="0.19,0.19", help="IS gain a_type hip,knee (sn3_res0's default)")
    ap.add_argument("--t-after", type=float, default=1.5, help="s past the robot's last drive tick / step-N end")
    o, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    KIT = _load(HERE / "sn3_kit.py", "sn3_kit")
    want = KIT.prepare_process_env()
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[SN3RR] Kit up in {time.time() - t0:.1f}s", flush=True)
    try:
        return run(o, app_args, want, KIT)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[SN3RR][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        app.close()


def run(o, app_args, want, KIT) -> int:  # noqa: C901, PLR0915 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    roots = KIT.import_roots()
    print(f"[SN3RR] import roots {roots}", flush=True)
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415

    W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
    ISM = _load(HERE / "sn3_is.py", "sn3_is")
    RP = _load(HERE / "sn3_replay.py", "sn3_replay_mod")
    Z = _load(HERE / "sn3_res0.py", "sn3_res0_mod")
    OB = _load(HERE / "sn3_obs.py", "sn3_obs_mod")
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    R = json.loads(Path(o.robot).read_text())
    if list(R["joints"]) != list(W.JOINTS):
        raise ValueError(f"robot joint order {R['joints']} != {W.JOINTS}")
    designs = json.loads(Path(o.designs).read_text()) if o.designs else DEFAULT_DESIGNS
    env_d = [d for d in designs for _ in range(int(d.get("reps", 1)))]
    N = len(env_d)
    table_in = float(R["table_in"])
    t_stop = max(R["t_last_drive_tick"], R.get("t_step_N_end") or 0.0) + float(o.t_after)

    env_cfg = parse_env_cfg(KIT.TASK_ID, device=app_args.device, num_envs=N)
    env_cfg.seed = int(o.seed)
    notes = KIT.compose(env_cfg, episode_s=600.0)
    env = gym.make(KIT.TASK_ID, cfg=env_cfg).unwrapped
    dev = env.device
    maps = W.CountMaps(device=dev)
    sc = KIT.Scene(env, maps)
    env.reset()
    front = sc.calibrate_front()
    terr = sc.ground_reference()
    dt = float(env.step_dt)
    print(f"[SN3RR] {R['run']} N={N} designs={[d.get('label') for d in designs]} dt={dt} front={front} "
          f"t_stop={t_stop:.2f}", flush=True)

    # ------------------------------------------------------------------ per-env plant (nominal L1 cell + the design)
    L1 = Z.L1_CELL

    def per_env6(key, default):
        return torch.tensor([[float(x) for x in d.get(key, default)] for d in env_d], device=dev)

    is_K = torch.tensor([d.get("arm", "S") == "K" for d in env_d], device=dev)
    mass = torch.full((N,), float(L1["mass"]), device=dev)
    clear = per_env6("clear", L1["clear"])
    home_h = per_env6("home_h", [0.0] * 6)
    home_k = per_env6("home_k", [0.0] * 6)
    rise_A = torch.tensor([float(d.get("table_rise_in", 0.0)) * IN for d in env_d], device=dev)
    imu0 = torch.tensor([[float(x) for x in d.get("imu_zero_deg", [0.0, 0.0])] for d in env_d], device=dev)
    # the body's TRUE fw attitude at rest = the reading - the IMU zero; table tilt from it (sim -> fw: (x, y) -> (-x, -y);
    # roll_fw = -sim roll, pitch_fw = -sim pitch; table_quat takes pitch_up_front, roll(left up) and applies the signs)
    roll_fw_true = float(R["imu_ref_start"][0]) - imu0[:, 0]
    pitch_fw_true = float(R["imu_ref_start"][1]) - imu0[:, 1]
    pitch_up_front = pitch_fw_true * sc.front_sign
    roll_left_up = -roll_fw_true * sc.left_sign
    kv = torch.tensor(L1["kv"], device=dev).expand(N, 6).clone()
    play = torch.full((N, 6), float(L1["play"]), device=dev)
    draws = {"kv": kv, "ratio": torch.ones(N, 6), "zeta_h": torch.full((N, 6), 0.5),
             "zeta_k": torch.full((N, 6), 0.5), "play_h": play, "play_k": play, "home_h": home_h, "home_k": home_k,
             "yaw": torch.full((N, 6), 27.0), "cam": sc.cam_angles(torch.zeros(N, 6))}
    hover = torch.tensor(R["start_out"], device=dev, dtype=torch.float32).expand(N, 12).clone()
    jp = sc.physical_joints(hover, draws)
    KIT.START.update({
        "z_ground": sc.z_ground.clone(),
        "q_table": sc.table_quat(pitch_up_front, roll_left_up),
        "top_rel": torch.full((N,), table_in * IN, device=dev),
        "joint_pos": jp,
        "body_mass": (mass - (KIT.PLANT_MASS_KG - KIT.BODY_MASS_KG)),
    })
    KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
    servo = W.LeadServo(N, device=dev, seed=o.seed)
    env.step(sc.env_action(hover))
    KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
    sc.override_slop(torch.arange(N, device=dev), draws)
    servo.reset(slice(None), hover)

    # ------------------------------------------------------------------ servo speeds: sn3_res0's nominal at L 150
    hip = W.IS_HIP.to(dev)
    rated = torch.where(hip, torch.full((12,), W.HIP_RATED_CPS, device=dev), torch.full((12,), W.KNEE_RATED_CPS, device=dev))
    up_lo = torch.where(hip, torch.full((12,), W.LOADED_UP_FRAC["hip"][0], device=dev), torch.full((12,), W.LOADED_UP_FRAC["knee"][0], device=dev))
    up_hi = torch.where(hip, torch.full((12,), W.LOADED_UP_FRAC["hip"][1], device=dev), torch.full((12,), W.LOADED_UP_FRAC["knee"][1], device=dev))
    a150_lo = torch.where(hip, torch.full((12,), W.AIR_FRAC_L150["hip"][0], device=dev), torch.full((12,), W.AIR_FRAC_L150["knee"][0], device=dev))
    a150_hi = torch.where(hip, torch.full((12,), W.AIR_FRAC_L150["hip"][1], device=dev), torch.full((12,), W.AIR_FRAC_L150["knee"][1], device=dev))
    rls = RP.robot_loaded_speeds()
    v_up_nom = torch.minimum(torch.maximum(torch.tensor([rls[150][j] for j in W.JOINTS], device=dev), up_lo * rated), up_hi * rated)
    v_air_nom = torch.minimum(torch.maximum(torch.tensor([RP.V_AIR[j] * 150.0 / 110.0 for j in W.JOINTS], device=dev),
                                            a150_lo * rated), a150_hi * rated)
    dn_mid = torch.where(hip, torch.full((12,), sum(W.LOADED_DOWN_FRAC["hip"]) / 2, device=dev),
                         torch.full((12,), sum(W.LOADED_DOWN_FRAC["knee"]) / 2, device=dev)) * rated
    servo.set_params(slice(None), L=torch.full((N, 12), 150.0), v_air=v_air_nom.expand(N, 12),
                     v_up=v_up_nom.expand(N, 12), v_down=dn_mid.expand(N, 12))

    # ------------------------------------------------------------------ current sense (sn3_res0's nominal set-up)
    a_type = tuple(float(x) for x in o.a_type.split(","))
    isg = ISM.ISGenerator(N, dev, seed=o.seed + 7)
    isg.draw(torch.arange(N, device=dev), nominal=True, a_type=a_type)
    tcs = ISM.TorchCS(N, dev)
    gen_imu = torch.Generator(device=dev).manual_seed(int(o.seed) + 3)

    # ------------------------------------------------------------------ the K arm's logged drive
    cs_t = np.asarray(R["csv"]["t"], dtype=np.float64)
    c_out = np.asarray(R["csv"]["out"], dtype=np.float64)
    c_pwm = np.nan_to_num(np.asarray(R["csv"]["pwm"], dtype=np.float64))
    c_en = np.nan_to_num(np.asarray(R["csv"]["en"], dtype=np.float64))
    for c in range(12):                                        # hold NaN (a missing frame) at the last value
        col = c_out[:, c]
        ok = np.isfinite(col)
        idx = np.where(ok, np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        col[:] = np.where(ok | (idx > 0), col[idx], R["start_out"][c])
    out_sign = isg.out_sign.float()

    def robot_at(tn):
        """(12,) out, pwm_fw, en at step-N time tn (out interpolated, pwm / en the last CSV row at or before tn)."""
        o_ = np.array([np.interp(tn, cs_t, c_out[:, c]) for c in range(12)]) if tn >= 0 else np.asarray(R["start_out"])
        i = int(np.searchsorted(cs_t, tn, side="right")) - 1
        if tn < 0 or i < 0:
            return o_, np.zeros(12), np.zeros(12)
        return o_, c_pwm[i], c_en[i]

    # ------------------------------------------------------------------ the table rise (kinematic, load-driven)
    z_top0 = [None]
    bf_lp = torch.ones(N, device=dev)

    def table_update():
        if z_top0[0] is None:
            return torch.zeros(N, device=dev)
        bf = (1.0 - sc.foot_force().sum(dim=1) / (mass * 9.81)).clamp(0.0, 1.0)
        bf_lp.copy_(bf_lp + (bf - bf_lp) * (1.0 - math.exp(-dt / RISE_TAU_S)))
        dz = rise_A * (1.0 - bf_lp)
        pos = z_top0[0].clone()
        pos[:, 2] = pos[:, 2] + dz
        sc.table.write_root_pose_to_sim(torch.cat([pos, sc.table.data.root_quat_w], dim=-1))
        return dz

    t_sim = [0.0]
    t_N = [None]
    goal_ptr = [0]
    upd_t = [u["t"] for u in R["upd"]]
    upd_g = torch.tensor([u["goals"] for u in R["upd"]], device=dev, dtype=torch.float32)
    ser = {k: [] for k in ("t", "roll_fw", "pitch_fw", "lf", "out", "goal", "pwm", "dir", "driven", "cs_leg",
                           "cs_value", "f_over", "gaps", "z", "table_dz", "belly_frac")}
    imu_g = torch.zeros(N, 3, device=dev)

    def fw_attitude():
        """What the robot's IMU would read (deg, firmware frame, 1-s-median-like: gravity only): the body's true fw
        attitude (sn3_obs.imu_fw_from_sim, no mount bias, no noise) + the design's IMU zero."""
        a = OB.imu_fw_from_sim(torch, sc.robot.data.root_quat_w, sc.robot.data.root_ang_vel_b,
                               torch.zeros(N, 2, device=dev), torch.ones(N, device=dev), imu_g, gen_imu, noise=False)
        ax, ay, az = a[:, 0], a[:, 1], a[:, 2]
        return (torch.atan2(ay, az) * 180 / math.pi + imu0[:, 0],
                torch.atan2(-ax, torch.sqrt(ay * ay + az * az)) * 180 / math.pi + imu0[:, 1])

    def tick():
        lf = sc.load_frac(mass)
        tn = None if t_N[0] is None else t_sim[0] - t_N[0]
        if tn is not None:
            while goal_ptr[0] < len(upd_t) and upd_t[goal_ptr[0]] <= tn + 1e-9:
                g = upd_g[goal_ptr[0]].expand(N, 12)
                servo.set_goals(g, ~is_K, lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED)
                goal_ptr[0] += 1
        servo.step(dt, lf)
        out = servo.out.clone()
        p = servo.pwm.clone()
        sgn = servo.dir.float().clone()
        drv = servo.driven()
        if tn is not None and bool(is_K.any()):
            ro, rp, re = robot_at(tn + dt)
            ro_t = torch.tensor(ro, device=dev, dtype=torch.float32)
            out = torch.where(is_K[:, None], ro_t.expand(N, 12), out)
            servo.out = torch.where(is_K[:, None], ro_t.expand(N, 12), servo.out)
            rp_t = torch.tensor(rp, device=dev, dtype=torch.float32)
            re_t = torch.tensor(re, device=dev, dtype=torch.float32)
            k_p = rp_t.abs().expand(N, 12)
            k_s = (torch.sign(rp_t) * out_sign).expand(N, 12)
            k_d = ((re_t > 0) & (rp_t.abs() >= 60)).expand(N, 12)
            p = torch.where(is_K[:, None], k_p, p)
            sgn = torch.where(is_K[:, None], k_s, sgn)
            drv = torch.where(is_K[:, None], k_d, drv)
        env.step(sc.env_action(out))
        t_sim[0] += dt
        dz = table_update()
        f_over = sc.force_along_over_rated(sgn)
        tt = torch.full((N,), t_sim[0], device=dev)
        fired, is_, pwm_fw, en = isg.step(tt, dt, p, sgn, drv, f_over)
        tcs.update(fired, tt, is_, pwm_fw, en)
        if tn is not None:
            r_fw, p_fw = fw_attitude()
            ser["t"].append(t_sim[0] - t_N[0])
            ser["roll_fw"].append(r_fw.cpu().numpy().astype(np.float32))
            ser["pitch_fw"].append(p_fw.cpu().numpy().astype(np.float32))
            ser["lf"].append(lf.cpu().numpy().astype(np.float32))
            ser["out"].append(out.cpu().numpy().astype(np.float32))
            ser["goal"].append(servo.goal.cpu().numpy().astype(np.float32))
            ser["pwm"].append(p.cpu().numpy().astype(np.float32))
            ser["dir"].append(sgn.cpu().numpy().astype(np.int8))
            ser["driven"].append(drv.cpu().numpy())
            ser["cs_leg"].append(tcs.leg_values().cpu().numpy().astype(np.float32))
            ser["cs_value"].append(tcs.value.cpu().numpy().astype(np.float32))
            ser["f_over"].append(f_over.cpu().numpy().astype(np.float32))
            ser["gaps"].append(sc.corner_gaps().cpu().numpy().astype(np.float32))
            ser["z"].append(sc.robot.data.root_pos_w[:, 2].cpu().numpy().astype(np.float32))
            ser["table_dz"].append(dz.cpu().numpy().astype(np.float32))
            ser["belly_frac"].append(bf_lp.cpu().numpy().astype(np.float32))

    # ------------------------------------------------------------------ settle, seeds, floors (sn3_res0 order)
    for _ in range(int(round(SETTLE_S / dt))):
        tick()
    f_air = sc.force_along_over_rated(torch.ones((N, 12), device=dev))
    u_air = (isg.a_type * f_air).clamp_min(ISM.U_MIN)
    tcs.b_out = ((isg.b100 * (110.0 / 100.0) ** isg.alpha * (1.0 + u_air) - 0.5)).clamp_min(0.5)
    tcs.p_out = torch.full_like(tcs.b_out, 110.0)
    tcs.b_in, tcs.p_in = Z.seed_in(torch, sc, isg, ISM, torch.ones((N, 12), device=dev))
    toe0 = sc.toe_bottom_z()
    clear_eff = Z.floor_clear_in(clear, table_in)
    floors = toe0 - clear_eff * IN
    sc.place_pads(torch.arange(N, device=dev), floors)
    for _ in range(int(round(PRE_S / dt))):
        tick()
    tpos = sc.table.data.root_pos_w.clone()
    z_top0[0] = tpos
    r0, p0 = fw_attitude()
    lf0 = sc.load_frac(mass).clone()
    gaps0 = sc.corner_gaps().clone()
    print(f"[SN3RR] start fw attitude env0 roll {float(r0[0]):.2f} pitch {float(p0[0]):.2f} (robot reading "
          f"{R['imu_ref_start']}, imu zero env0 {imu0[0].tolist()}); clear_eff env0 {clear_eff[0].tolist()}; "
          f"lf0 env0 {[round(x, 2) for x in lf0[0].tolist()]}", flush=True)
    # the table-tilt sign convention, checked: the settled body reads the robot's start attitude (belly on the table)
    d_att = torch.stack([r0 - float(R["imu_ref_start"][0]), p0 - float(R["imu_ref_start"][1])], dim=1).abs()
    if float(d_att.max()) > 1.0:
        raise RuntimeError(f"start attitude off the robot's reading by up to {float(d_att.max()):.2f} deg: the table "
                           f"tilt signs are wrong (roll/pitch env0 {float(r0[0]):.2f}/{float(p0[0]):.2f})")

    # ------------------------------------------------------------------ step N
    t_N[0] = t_sim[0]
    n_steps = int(math.ceil(t_stop / dt))
    for i in range(n_steps):
        tick()
        if i % 125 == 124:
            pf = np.asarray(ser["pitch_fw"][-1])
            print(f"[SN3RR] t={ser['t'][-1]:.2f} dpitch_fw S median {float(np.median(pf[~is_K.cpu().numpy()] - p0.cpu().numpy()[~is_K.cpu().numpy()])) if bool((~is_K).any()) else float('nan'):.2f} "
                  f"K {[round(float(x), 2) for x in (pf - p0.cpu().numpy())[is_K.cpu().numpy()]]} goals sent {goal_ptr[0]}",
                  flush=True)
    if goal_ptr[0] != len(upd_t):
        raise RuntimeError(f"sent {goal_ptr[0]} of {len(upd_t)} goal sets")

    rec = {
        "schema": "sn3r1-replay-v0", "what": "open-loop replay of a robot step N in the L1 plant (arms S / K)",
        "robot_run": R["run"], "robot_json": str(Path(o.robot).resolve()), "env_vars": want, "import_roots": roots,
        "compose_notes": notes, "front": front, "terrain": terr, "corner_labels": sc.corner_labels, "dt": dt, "N": N,
        "seed": o.seed, "a_type": list(a_type), "joints": list(W.JOINTS), "designs": designs,
        "env_design": [d.get("label") for d in env_d], "env_arm": ["K" if bool(k) else "S" for k in is_K.tolist()],
        "l1_cell": L1, "table_in": table_in, "t_stop": t_stop, "goal_sets_sent": goal_ptr[0],
        "clear_in_basis_23p5": clear.cpu().tolist(), "clear_eff_in": clear_eff.cpu().tolist(),
        "start_fw_roll_deg": r0.cpu().tolist(), "start_fw_pitch_deg": p0.cpu().tolist(),
        "table_tilt": {"pitch_up_front_deg": pitch_up_front.cpu().tolist(), "roll_left_up_deg": roll_left_up.cpu().tolist()},
        "lf_start": lf0.cpu().tolist(), "gaps_start_in": (gaps0 / IN).cpu().tolist(),
        "speeds": {"v_up": servo.v_up.cpu().tolist(), "v_air": servo.v_air.cpu().tolist(),
                   "v_down": servo.v_down.cpu().tolist()},
        "stats": {k: v.cpu().tolist() for k, v in servo.stats.items()}, "plant_stop": servo.stop_flag.cpu().tolist(),
    }
    (out_dir / "replay.json").write_text(json.dumps(rec) + "\n")
    np.savez_compressed(out_dir / "replay_series.npz", **{k: np.asarray(v) for k, v in ser.items()})
    print(f"[SN3RR] wrote {out_dir / 'replay.json'}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
