#!/usr/bin/env python3
"""sn3 step 5: the stand-net FINE-TUNE on the simulated real robot (L1), its eval, the N0 band and the golden
sequences -- one episode loop, so training, eval and the exports run the same path.

Episode (PLAN section 3, SIM-MATCH rows 17-20; the same start as step 4's residual-0 stream):
  reset on the tilted table at the measured hover (per-env draws) -> 0.8 s settle -> the current-sense seeds (the
  sim's step U) -> the floor pads -> a 0.12-s pre-roll (the runner's builder and the shared function reset, boards
  send frames) -> [eval: N0, 1 s, network shadow with h_lim held at h_start, no goals, then reset + pre-roll again]
  -> step N at 50 Hz net ticks: h_lim_k = min(h_start + 0.005 x 0.02 (k + 1), h_cmd) (step-first); the runner's 1149 row
  (sn3_obs.TorchRunnerObs); a_stand_k = q18(h_lim_k) + deadband(clamp(residual, +-1), 0.25), cams 0; each T line
  (every 0.109 s) sends the PREVIOUS tick's a_stand as goals to the lead servo (sn3_wrapper, L 150); an env's step N
  ends (h_cmd - h_start) / rate + T_end (5 s) from its first tick, then J0 (PWM 0) -> [eval: the 60-s hold].

Executors per env: ``res0`` (residual 0), ``teacher`` (the privileged closed-loop teacher, Nick 2026-12-10: per-leg
floor offset + homes ramped in over 1 s after each leg's touchdown + an integral on the tilt-induced hip-pivot heights
once the belly is off the table, +-40 mm, gain 0.3 per T line), ``net`` (the student, StandForward = the ONNX).
DAgger: every env-tick of step N is labelled with the teacher's residual at that state (pre-deadband, clamped +-1);
beta 1 -> 0 over the first third (teacher-executed share), plus a fixed 5 % teacher and 5 % res0 control slice.
Plant draws: 5 % nominal, 25 % fitted plant (--fit-plant-share, Nick 3b: the L1 cell's mass / kv / play, the rest
spread), the rest the box.
Rows (compacted E 0-206 + 399-1148, label hips/knees, phase) go to a reservoir; loss = phase-weighted MSE on the
12 hip/knee entries (equal loss share per phase: hover / lift-off / rise / hold; weights capped at 20x), Adam 3e-4,
clip 1.0, on actor.actor_backbone + scan_encoder + history_encoder (round 2).

    kit_run.sh <tmo> <out> sn3_train.py --mode train --iters 150 --num-envs 1024 [--smoke]
    kit_run.sh <tmo> <out> sn3_train.py --mode eval --ckpt model.pt --n-nominal 16 --n-fit 16 --n-spread 112
    kit_run.sh <tmo> <out> sn3_train.py --mode probe
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875
SETTLE_S, PADS_S, PREROLL_S, N0_S = 0.8, 0.18, 0.12, 1.0
GOAL_DT = 0.109
EXEC = {"res0": 0, "teacher": 1, "net": 2}
PHASES = ("hover", "liftoff", "rise", "hold")
HOME_JSON = EXP / "exports" / "step5" / "bodyhip_cam_home.json"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("train", "eval", "probe"), required=True)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt", default=None, help="eval / resume: a checkpoint of this trainer (default: the warm start)")
    ap.add_argument("--n-nominal", type=int, default=16)
    ap.add_argument("--n-spread", type=int, default=112)
    ap.add_argument("--n-fit", type=int, default=16, help="eval: fitted-plant draws (kv / play / mass at the fit, the "
                    "rest spread), after the nominal ones (Nick 2026-12-10: G2 is scored on nominal + these)")
    ap.add_argument("--executors", default="res0,teacher,net", help="eval: paired executors")
    ap.add_argument("--table-lo", type=float, default=22.5)
    ap.add_argument("--table-hi", type=float, default=24.0)
    ap.add_argument("--rise-lo", type=float, default=2.0)
    ap.add_argument("--rise-hi", type=float, default=4.0)
    ap.add_argument("--eval-rise", type=float, default=3.0)
    ap.add_argument("--rate", type=float, default=0.005)
    ap.add_argument("--t-end", type=float, default=5.0)
    ap.add_argument("--hold", type=float, default=60.0)
    ap.add_argument("--deadband", type=float, default=0.25)
    ap.add_argument("--cl-gain", type=float, default=0.3)
    ap.add_argument("--cl-max", type=float, default=0.04)
    ap.add_argument("--td-ramp", type=float, default=1.0)
    ap.add_argument("--a-type", default="0.19,0.19")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--mb-per-iter", type=int, default=64)
    ap.add_argument("--keep", type=float, default=0.25, help="share of env-ticks stored")
    ap.add_argument("--buffer-rows", type=int, default=1_500_000)
    ap.add_argument("--buffer-device", default="cpu")
    ap.add_argument("--w-max", type=float, default=20.0)
    ap.add_argument("--ctl-share", type=float, default=0.05, help="each of the teacher / res0 control slices")
    ap.add_argument("--nominal-share", type=float, default=0.05, help="train: share of L1-cell draws (run-like)")
    ap.add_argument("--fit-plant-share", type=float, default=0.25,
                    help="train: share with the fitted cell's kv / play / mass, other draws spread (Nick 3b)")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--n-golden", type=int, default=20)
    ap.add_argument("--record-imu", action="store_true", help="eval only: save every tick's FRONT IMU accel and its "
                    "fired flag for all envs to imu_all.pt (the runner's 1-s-median IMU stop is scored from it, "
                    "sn3_g5_runner.py); draws no random numbers, so the eval replays unchanged")
    ap.add_argument("--golden-ticks", type=int, default=50)
    o, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    KIT = _load(HERE / "sn3_kit.py", "sn3_kit")
    want = KIT.prepare_process_env()
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[SN3T] Kit up in {time.time() - t0:.1f}s", flush=True)
    try:
        return run(o, app_args, want, KIT)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[SN3T][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        app.close()


class Reservoir:
    """Algorithm R over rows (obs compacted to E 0-206 + 399-1148, label (12), phase, executor)."""

    def __init__(self, torch, cap, device, gen):
        self.t, self.cap, self.dev, self.gen = torch, int(cap), device, gen
        self.obs = torch.zeros((self.cap, 207 + 750), dtype=torch.float32, device=device)
        self.lab = torch.zeros((self.cap, 12), dtype=torch.float32, device=device)
        self.ph = torch.zeros(self.cap, dtype=torch.long, device=device)
        self.ex = torch.zeros(self.cap, dtype=torch.long, device=device)
        self.n = 0
        self.seen = 0

    @staticmethod
    def compact(torch, row):
        return torch.cat([row[:, :207], row[:, 399:]], dim=1)

    @staticmethod
    def expand(torch, c):
        n = c.shape[0]
        return torch.cat([c[:, :207], torch.zeros((n, 399 - 207), device=c.device), c[:, 207:]], dim=1)

    def add(self, obs_c, lab, ph, ex):
        t = self.t
        m = obs_c.shape[0]
        if m == 0:
            return
        obs_c, lab, ph, ex = (x.to(self.dev) for x in (obs_c, lab, ph, ex))
        free = self.cap - self.n
        k = min(free, m)
        if k > 0:
            sl = slice(self.n, self.n + k)
            self.obs[sl], self.lab[sl], self.ph[sl], self.ex[sl] = obs_c[:k], lab[:k], ph[:k], ex[:k]
            self.n += k
        self.seen += k
        r = m - k
        if r > 0:
            cnt = self.seen + 1 + t.arange(r, dtype=t.float64)
            acc = t.rand(r, generator=self.gen, dtype=t.float64) < (self.cap / cnt)
            slots = t.randint(0, self.cap, (r,), generator=self.gen)
            idx = t.nonzero(acc).squeeze(-1)
            if idx.numel():
                s = slots[idx].to(self.dev)
                i2 = (idx + k).to(self.dev)
                self.obs[s], self.lab[s], self.ph[s], self.ex[s] = obs_c[i2], lab[i2], ph[i2], ex[i2]
            self.seen += r

    def phase_weights(self, w_max):
        t = self.t
        cnt = t.bincount(self.ph[:self.n], minlength=len(PHASES)).double()
        w = t.where(cnt > 0, cnt.sum() / (len(PHASES) * cnt.clamp_min(1.0)), t.zeros_like(cnt))
        pos = w[w > 0]
        if pos.numel():
            w = t.minimum(w, pos.min() * float(w_max))
        return w.float(), cnt.long().tolist()

    def sample(self, b):
        t = self.t
        i = t.randint(0, self.n, (int(b),), generator=self.gen).to(self.dev)
        return self.obs[i], self.lab[i], self.ph[i]


def run(o, app_args, want, KIT) -> int:  # noqa: C901, PLR0915 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: PLC0415

    roots = KIT.import_roots()
    print(f"[SN3T] import roots {roots}", flush=True)
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415

    W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
    ISM = _load(HERE / "sn3_is.py", "sn3_is")
    RP = _load(HERE / "sn3_replay.py", "sn3_replay_mod")
    R0 = _load(HERE / "sn3_res0.py", "sn3_res0_mod")
    OB = _load(HERE / "sn3_obs.py", "sn3_obs")
    NET = _load(HERE / "sn3_net.py", "sn3_net")
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ envs and executors
    if o.mode == "eval":
        execs = [x.strip() for x in o.executors.split(",")]
        n_draw = int(o.n_nominal) + int(o.n_fit) + int(o.n_spread)
        N = n_draw * len(execs)
    elif o.mode == "probe":
        execs, n_draw, N = ["res0"], 8, 8
    else:
        execs, n_draw, N = None, int(o.num_envs), int(o.num_envs)
    env_cfg = parse_env_cfg(KIT.TASK_ID, device=app_args.device, num_envs=N)
    env_cfg.seed = int(o.seed)
    notes = KIT.compose(env_cfg, episode_s=600.0)
    env = gym.make(KIT.TASK_ID, cfg=env_cfg).unwrapped
    dev = env.device
    maps = W.CountMaps(device=dev)
    qmap = R0.QMap(torch, dev)
    H_Q_LO = float(qmap.lo)                  # the q table's lower end (0.70 m); QMap clamps h there
    H_Q_HI = float(qmap.hi)                  # and its top (0.90 m)
    sc = KIT.Scene(env, maps)
    obs_env, _ = env.reset()
    front = sc.calibrate_front()
    terr = sc.ground_reference()
    dt = float(env.step_dt)
    ids_all = torch.arange(N, device=dev)
    gen = torch.Generator().manual_seed(int(o.seed))
    gen_dev = torch.Generator(device=dev).manual_seed(int(o.seed) + 101)
    print(f"[SN3T] mode {o.mode} N={N} dt={dt} q range {qmap.lo}..{qmap.hi} front={front}", flush=True)

    # ------------------------------------------------------------------ networks
    pol, est, net_rec = NET.build(dev)
    start_iter = 0
    opt_state = None
    if o.ckpt:
        ck = torch.load(o.ckpt, map_location="cpu", weights_only=False)
        pol.load_state_dict(ck["model_state_dict"], strict=True)
        net_rec["loaded_ckpt"] = {"path": o.ckpt, "sha256": NET.sha256_file(o.ckpt), "iter": ck.get("iter")}
        if o.mode == "train":
            start_iter = int(ck.get("iter", 0))
            opt_state = ck.get("optimizer_state_dict")
    fwd = NET.forward_module(pol, est).to(dev)
    fwd.eval()

    if o.mode != "probe" and not HOME_JSON.is_file():
        raise SystemExit(f"{HOME_JSON} missing: run --mode probe first")
    home17_28 = json.loads(HOME_JSON.read_text())["E17_28"] if HOME_JSON.is_file() else [0.0] * 12
    robs = OB.TorchRunnerObs(N, dev, maps, home17_28)
    hover0 = torch.tensor([RP.HOVER[j] for j in W.JOINTS], device=dev, dtype=torch.float32)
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
    a_type = tuple(float(x) for x in o.a_type.split(","))
    servo = W.LeadServo(N, device=dev, seed=o.seed)
    isg = ISM.ISGenerator(N, dev, seed=o.seed + 7)
    tcs = ISM.TorchCS(N, dev)
    bn = list(sc.robot.body_names)
    fem_ids = [bn.index(f"{l}_Femur") if f"{l}_Femur" in bn else bn.index(f"{l}_Hip") for l in W.LEGS]
    li = torch.arange(6, device=dev)
    db = float(o.deadband)
    side18 = None  # noqa: F841

    # ------------------------------------------------------------------ the episode
    def episode(D, ex, table_in, rise_in, *, record_rows=False, n0=False, hold_s=0.0, golden_ids=None,
                cur_it=0):
        """Run one synchronous episode for all N envs. D: per-env plant draws (sn3_res0.draw_plant); ex: (N,) executor
        codes; table_in / rise_in: (N,) inches. Returns a dict of per-env results (+ rows when record_rows)."""
        nonlocal tcs
        t_sim = [0.0]
        nom = D["nominal"]
        hover = hover0[None, :] + D["hover_d"]
        draws = {"kv": D["kv"], "ratio": torch.ones(N, 6), "zeta_h": torch.full((N, 6), 0.5),
                 "zeta_k": torch.full((N, 6), 0.5), "play_h": D["play_h"], "play_k": D["play_k"],
                 "home_h": D["home_h"], "home_k": D["home_k"], "yaw": torch.full((N, 6), 27.0),
                 "cam": sc.cam_angles(torch.zeros(N, 6))}
        jp = sc.physical_joints(hover, draws)
        KIT.START.update({"z_ground": sc.z_ground.clone(), "q_table": sc.table_quat(D["tilt_pitch"], D["tilt_roll"]),
                          "top_rel": table_in * IN, "joint_pos": jp,
                          "body_mass": (D["mass"] - (KIT.PLANT_MASS_KG - KIT.BODY_MASS_KG))})
        KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
        env.step(sc.env_action(hover))
        KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
        sc.override_slop(ids_all, draws)
        servo.reset(slice(None), hover)
        servo.draw_params(slice(None), L=150.0)
        nid = torch.nonzero(nom).squeeze(-1)
        k = int(nid.numel())
        if k:
            servo.set_params(nid, L=torch.full((k, 12), 150.0), v_air=v_air_nom.expand(k, 12),
                             v_up=v_up_nom.expand(k, 12), v_down=dn_mid.expand(k, 12))
        sid = torch.nonzero(~nom).squeeze(-1)
        if k:
            isg.draw(nid, nominal=True, a_type=a_type)
        if sid.numel():
            isg.draw(sid, nominal=False, a_type=a_type)
        tcs = ISM.TorchCS(N, dev)
        # IMU draws: mount bias +-1 deg roll / pitch, gravity +2.7 %, gyro z bias about -0.21 deg/s
        imu_bias = (torch.rand((N, 2), generator=gen) * 2.0 - 1.0).to(dev) * math.radians(1.0)
        imu_bias[nom] = 0.0
        g_scale = torch.full((N,), 1.027, device=dev)
        gyro_bias = torch.zeros((N, 3), device=dev)
        gyro_bias[:, 2] = math.radians(-0.21) + (torch.rand(N, generator=gen).to(dev) - 0.5) * math.radians(0.2)
        last_fired = [None]
        rec_frames = {"t": [], "fired": [], "out": [], "is": [], "pwm": [], "en": [], "imu": []} if golden_ids is not None else None
        imu_all = {"t": [], "acc": [], "fired": []} if (n0 and getattr(o, "record_imu", False)) else None

        def tick(goal=None, goal_mask=None):
            lf = sc.load_frac(D["mass"])
            if goal is not None:
                servo.set_goals(goal, goal_mask, lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED)
            servo.step(dt, lf)
            env.step(sc.env_action(servo.out))
            t_sim[0] += dt
            drv = servo.driven()
            f_over = sc.force_along_over_rated(servo.dir)
            tt = torch.full((N,), t_sim[0], device=dev)
            fired, is_, pwm_fw, en = isg.step(tt, dt, servo.pwm, servo.dir, drv, f_over)
            pwm_q = torch.round(pwm_fw)
            t_rx = tt - 0.001
            tcs.update(fired, t_rx, is_, pwm_q, en)
            fired_b = fired[:, [W.JOINTS.index("FLHL"), W.JOINTS.index("MLHL"), W.JOINTS.index("MRHL")]]
            imu = OB.imu_fw_from_sim(torch, sc.robot.data.root_quat_w, sc.robot.data.root_ang_vel_b, imu_bias,
                                     g_scale, gyro_bias, gen_dev, noise=True)
            out_q = servo.quantised()
            robs.frames(fired_b, t_rx, out_q, imu)
            last_fired[0] = fired_b
            if imu_all is not None:
                imu_all["t"].append(float(t_rx[0]))
                imu_all["acc"].append(imu[:, :3].cpu())
                imu_all["fired"].append(fired_b[:, 0].cpu())
            if rec_frames is not None:
                g = golden_ids
                rec_frames["t"].append(float(t_rx[0]))
                rec_frames["fired"].append(fired_b[g].cpu().numpy())
                rec_frames["out"].append(out_q[g].cpu().numpy())
                rec_frames["is"].append(is_[g].cpu().numpy())
                rec_frames["pwm"].append(pwm_q[g].cpu().numpy())
                rec_frames["en"].append(en[g].cpu().numpy())
                rec_frames["imu"].append(imu[g].cpu().numpy())
            return lf

        for _ in range(int(round(SETTLE_S / dt))):
            tick()
        f_air = sc.force_along_over_rated(torch.ones((N, 12), device=dev))
        u_air = (isg.a_type * f_air).clamp_min(ISM.U_MIN)
        tcs.b_out = ((isg.b100 * (110.0 / 100.0) ** isg.alpha * (1.0 + u_air) - 0.5) * D["b_err"]).clamp_min(0.5)
        tcs.p_out = torch.full_like(tcs.b_out, 110.0)
        tcs.b_in, tcs.p_in = R0.seed_in(torch, sc, isg, ISM, D["b_err_in"])
        toe0 = sc.toe_bottom_z()
        clear_eff = R0.floor_clear_in(D["clear_in"], table_in)    # world floors (Nick round 3a)
        floors = toe0 - clear_eff * IN
        f_leg = floors.mean(dim=1, keepdim=True) - floors
        sc.place_pads(ids_all, floors)
        for _ in range(int(round(PADS_S / dt))):
            tick()

        def preroll():
            robs.reset(ids_all)
            tcs.reset(ids_all)
            if rec_frames is not None:
                for v in rec_frames.values():
                    v.clear()
            for _ in range(int(round(PREROLL_S / dt))):
                tick()

        h_start = table_in * IN + ROOT_ABOVE_BELLY_M
        h_cmd = h_start + rise_in * IN
        res = {"f_leg_m": f_leg, "h_start": h_start, "h_cmd": h_cmd}
        last_a = torch.zeros((N, 18), device=dev)
        if n0:
            preroll()
            q0 = qmap(h_start)
            n0_vals = []
            for _ in range(int(round(N0_S / dt))):
                row = robs.build(h_start, tcs.leg_values(), last_a)
                with torch.no_grad():
                    a_net = fwd(row)
                r = a_net[:, 6:].clamp(-1.0, 1.0)
                r = torch.where(r.abs() < db, torch.zeros_like(r), r)
                a_st = torch.zeros((N, 18), device=dev)
                a_st[:, 6:] = q0 + r
                n0_vals.append((a_st[:, 6:] - q0).cpu())
                last_a = a_st
                tick()
            res["n0_resid"] = torch.stack(n0_vals, dim=1)                       # (N, T, 12)
            last_a = torch.zeros((N, 18), device=dev)
        preroll()

        # ------------------------------------------------------------ step N
        res["t_N0"] = t_sim[0]
        gaps0 = sc.corner_gaps()
        r0_, p0_ = sc.roll_pitch()
        z0 = sc.robot.data.root_pos_w[:, 2].clone()
        t_ramp = (h_cmd - h_start) / float(o.rate)
        t_end_env = t_ramp + float(o.t_end)
        n_ticks = int(math.ceil(float(t_end_env.max()) / dt)) + 1
        t_td = torch.full((N, 6), float("inf"), device=dev)
        I_cl = torch.zeros((N, 6), device=dev)
        home12 = torch.cat([D["home_h"], D["home_k"]], dim=1)
        is_t = ex == EXEC["teacher"]
        is_n = ex == EXEC["net"]
        active = torch.ones(N, dtype=torch.bool, device=dev)
        a_prev = None
        next_goal = 0.02
        rows = {"obs": [], "lab": [], "ph": [], "ex": []}
        sat_run = torch.zeros(N, device=dev)
        sat_max = torch.zeros(N, device=dev)
        crouch = torch.ones(N, dtype=torch.bool, device=dev)
        a_net_first2 = []
        tilt_dev = torch.zeros(N, device=dev)
        paused_at_end = torch.zeros((N, 12), dtype=torch.bool, device=dev)
        unl_run = torch.zeros((N, 6), device=dev)       # time since the leg last carried >= 0.05 of its share
        unl_max = torch.zeros((N, 6), device=dev)       # longest such run after the leg's touchdown
        tilt_abs_max = torch.zeros(N, device=dev)
        z_min_rel_top = torch.full((N,), float('inf'), device=dev)
        hleg_lo_ticks = torch.zeros((N, 6), device=dev)   # step-N ticks with the teacher's h_leg below q's 0.70 m floor
        hleg_min = torch.full((N, 6), float('inf'), device=dev)
        hleg_hi_ticks = torch.zeros((N, 6), device=dev)   # ... above q's 0.90 m top
        hleg_max = torch.full((N, 6), float('-inf'), device=dev)
        act_ticks = torch.zeros(N, device=dev)
        hip_out_end = torch.full((N, 6), float('nan'), device=dev)  # hip out counts at J0 (end of step N)
        hip_cap_ticks = torch.zeros((N, 6), device=dev)    # step-N ticks with the hip goal on the 755 - L rising cap

        def track_legs(lf_x):
            nonlocal unl_run, unl_max, tilt_abs_max, z_min_rel_top
            after = torch.isfinite(t_td)
            unl_run = torch.where(after & (lf_x < 0.05), unl_run + dt, torch.zeros_like(unl_run))
            unl_max = torch.maximum(unl_max, unl_run)
            r_, p_ = sc.roll_pitch()
            tilt_abs_max = torch.maximum(tilt_abs_max, torch.maximum(r_.abs(), p_.abs()))
            z_min_rel_top = torch.minimum(z_min_rel_top, sc.corner_gaps().min(dim=1).values)

        nan_any = torch.zeros(N, dtype=torch.bool, device=dev)
        lab_hip_min = torch.full((N,), float("inf"), device=dev)
        lab_hip_all = []
        phase_cnt = torch.zeros((N, 4), device=dev)
        golden_ticks = []
        e83_rows = []
        lf_rows = []
        label_end = torch.zeros((N, 12), device=dev)
        for kt in range(n_ticks):
            tn = kt * dt
            h_lim = torch.minimum(h_start + float(o.rate) * (tn + dt), h_cmd)    # step-first (fix r1 item 11)
            cs_legs = tcs.leg_values()
            row = robs.build(h_lim, cs_legs, last_a)
            with torch.no_grad():
                a_net = fwd(row)
            # ---- the teacher's label at this state
            lf_now = sc.load_frac(D["mass"])
            track_legs(lf_now)
            t_td = torch.where((lf_now >= W.LOAD_FRAC_LOADED) & torch.isinf(t_td), torch.full_like(t_td, tn), t_td)
            w = torch.nan_to_num(((tn - t_td) / float(o.td_ramp)).clamp(0.0, 1.0), nan=0.0)
            gaps_now = sc.corner_gaps()
            lifted = (gaps_now > 0.1 * IN).all(dim=1)
            goal_tick = tn + 1e-9 >= next_goal
            if goal_tick:
                rq = sc.robot.data.root_quat_w[:, None, :].expand(-1, 6, -1).reshape(-1, 4)
                rel = (sc.robot.data.body_pos_w[:, fem_ids, :] - sc.robot.data.root_pos_w[:, None, :]).reshape(-1, 3)
                pb = quat_apply_inverse(rq, rel)
                e = (quat_apply(rq, pb)[:, 2] - pb[:, 2]).reshape(N, 6)
                e = e - e.mean(dim=1, keepdim=True)
                upd = lifted[:, None] & torch.isfinite(t_td)
                I_cl = torch.where(upd, (I_cl - float(o.cl_gain) * e).clamp(-o.cl_max, o.cl_max), I_cl)
            base = qmap(h_lim)
            h_leg = h_lim[:, None] + w * f_leg + I_cl
            qa = qmap(h_leg.reshape(-1)).reshape(N, 6, 12)
            hleg_lo_ticks += (active[:, None] & (h_leg < H_Q_LO)).float()
            hleg_min = torch.where(active[:, None], torch.minimum(hleg_min, h_leg), hleg_min)
            hleg_hi_ticks += (active[:, None] & (h_leg > H_Q_HI)).float()
            hleg_max = torch.where(active[:, None], torch.maximum(hleg_max, h_leg), hleg_max)
            act_ticks += active.float()
            hip_cap_ticks += (active[:, None] & (servo.goal[:, :6] >= W.HIP_RISE_TOP - servo.L[:, :6] - 1e-3)).float()
            tact = torch.cat([qa[:, li, li], qa[:, li, 6 + li]], dim=1)
            tout = maps.action_to_out(tact) + home12 * torch.cat([w, w], dim=1)
            label = (maps.out_to_action(tout) - base).clamp(-1.0, 1.0)
            # ---- executed residual
            r_net = a_net[:, 6:].clamp(-1.0, 1.0)
            res_x = torch.where(is_t[:, None], label, torch.where(is_n[:, None], r_net, torch.zeros_like(label)))
            res_x = torch.where(res_x.abs() < db, torch.zeros_like(res_x), res_x)
            a_st = torch.zeros((N, 18), device=dev)
            a_st[:, 6:] = base + res_x
            # ---- phase and bookkeeping
            touched = torch.isfinite(t_td).all(dim=1)
            ph = torch.where(h_lim >= h_cmd - 1e-9, torch.full((N,), 3, device=dev, dtype=torch.long),
                             torch.where(lifted, torch.full((N,), 2, device=dev, dtype=torch.long),
                                         torch.where(touched, torch.full((N,), 1, device=dev, dtype=torch.long),
                                                     torch.zeros(N, device=dev, dtype=torch.long))))
            phase_cnt += torch.nn.functional.one_hot(ph, 4).float() * active[:, None].float()
            lab_hip_min = torch.where(active, torch.minimum(lab_hip_min, label[:, :6].min(dim=1).values), lab_hip_min)
            if not record_rows and kt % 5 == 0:
                lab_hip_all.append(torch.where(active[:, None], label[:, :6], torch.full_like(label[:, :6], float('nan'))).cpu())
            if record_rows:
                keep = active & (torch.rand(N, generator=gen_dev, device=dev) < float(o.keep))
                kk = torch.nonzero(keep).squeeze(-1)
                if kk.numel():
                    rows["obs"].append(Reservoir.compact(torch, row[kk]))
                    rows["lab"].append(label[kk])
                    rows["ph"].append(ph[kk])
                    rows["ex"].append(ex[kk])
            sat = (a_net[:, 6:].abs() >= 1.0).any(dim=1) & is_n & active
            sat_run = torch.where(sat, sat_run + dt, torch.zeros_like(sat_run))
            sat_max = torch.maximum(sat_max, sat_run)
            nan_any |= ~torch.isfinite(a_net).all(dim=1)
            if tn < 2.0:
                a_net_first2.append(a_net[:, 6:12].cpu())
            rr, pp = sc.roll_pitch()
            tilt_dev = torch.where(active, torch.maximum(tilt_dev, torch.maximum((rr - r0_).abs(), (pp - p0_).abs())),
                                   tilt_dev)
            if kt % 25 == 0:
                e83_rows.append(row[:, 83:89].cpu())
                lf_rows.append(lf_now.cpu())
            label_end = torch.where(active[:, None], label, label_end)
            if golden_ids is not None and kt < int(o.golden_ticks):
                golden_ticks.append({"t": tn, "obs": row[golden_ids].cpu(), "a_net": a_net[golden_ids].cpu(),
                                     "a_stand": a_st[golden_ids].cpu(), "h_lim": h_lim[golden_ids].cpu()})
            # ---- T line: the previous tick's a_stand
            goal = None
            if goal_tick and a_prev is not None:
                goal = maps.action_to_out(a_prev[:, 6:])
                next_goal += GOAL_DT
            elif goal_tick:
                next_goal = tn + dt                  # first T line on the next tick (a_stand_0 exists then)
            last_a = a_st
            a_prev = a_st
            # ---- per-env end of step N: J0
            ending = active & (tn >= t_end_env)
            if bool(ending.any()):
                paused_at_end |= ending[:, None] & (servo.state == W.PAUSED)
                hip_out_end = torch.where(ending[:, None], servo.out[:, :6], hip_out_end)
                servo.state = torch.where(ending[:, None], torch.full_like(servo.state, W.IDLE), servo.state)
                servo.pwm = torch.where(ending[:, None], torch.zeros_like(servo.pwm), servo.pwm)
                active = active & ~ending
            tick(goal, active if goal is not None else None)
            if not bool(active.any()):
                break
        gaps_N = sc.corner_gaps()
        rN, pN = sc.roll_pitch()
        zN = sc.robot.data.root_pos_w[:, 2].clone()
        res.update({"gaps_N": gaps_N, "roll_N": rN, "pitch_N": pN, "rise_N": zN - z0, "gaps0": gaps0,
                    "stats_N": {k_: v.clone() for k_, v in servo.stats.items()},
                    "stop_N": servo.stop_flag.clone(), "sat_max_s": sat_max, "nan": nan_any,
                    "tilt_dev_N": tilt_dev, "lab_hip_min": lab_hip_min, "phase_ticks": phase_cnt,
                    "lab_hip_samples": (torch.stack(lab_hip_all, dim=1) if lab_hip_all else None),
                    "paused_at_end": paused_at_end.clone(), "unl_max_N": unl_max.clone(), "tilt_abs_max_N": tilt_abs_max.clone(),
                    "corner_gap_min_N": z_min_rel_top.clone(),
                    "hleg_lo_ticks": hleg_lo_ticks, "hleg_min": hleg_min, "act_ticks": act_ticks,
                    "hleg_hi_ticks": hleg_hi_ticks, "hleg_max": hleg_max,
                    "hip_out_end": hip_out_end, "hip_cap_ticks": hip_cap_ticks,
                    "I_cl": I_cl, "t_td": t_td, "e83_samples": torch.stack(e83_rows, dim=1),
                    "lf_samples": torch.stack(lf_rows, dim=1), "label_end": label_end})
        a2 = torch.stack(a_net_first2, dim=1)                                       # (N, T, 6) hips
        res["onset_crouch"] = ((a2 <= -0.08).all(dim=2)).any(dim=1)
        if hold_s > 0:
            servo.state[:] = W.IDLE
            servo.pwm[:] = 0.0
            n_h = int(round(hold_s / dt))
            ser_r, ser_p = [], []
            for i in range(n_h):
                track_legs(tick())
                if i >= n_h - int(round(1.0 / dt)):
                    r_, p_ = sc.roll_pitch()
                    ser_r.append(r_)
                    ser_p.append(p_)
            lf_h = sc.load_frac(D["mass"])
            res.update({"unl_max_all": unl_max, "tilt_abs_max_all": tilt_abs_max, "corner_gap_min_all": z_min_rel_top,
                        "roll_hold_last1s": torch.stack(ser_r).mean(0), "pitch_hold_last1s": torch.stack(ser_p).mean(0),
                        "gaps_hold": sc.corner_gaps(), "lf_hold_end": lf_h})
        if record_rows and rows["obs"]:
            res["rows"] = {k_: torch.cat(v) for k_, v in rows.items()}
        if golden_ids is not None:
            res["golden"] = {"ticks": golden_ticks, "frames": rec_frames, "t_N0": res["t_N0"], "dt": dt}
        if imu_all is not None:
            res["imu_all"] = {"t": torch.tensor(imu_all["t"], dtype=torch.float64), "acc": torch.stack(imu_all["acc"]),
                              "fired": torch.stack(imu_all["fired"]), "t_N0": res["t_N0"]}
        return res

    def draws_train(n_nom):
        D = R0.draw_plant(torch, N, n_nom, gen, dev, n_fit=int(round(o.fit_plant_share * N)))
        tab = (o.table_lo + (o.table_hi - o.table_lo) * torch.rand(N, generator=gen)).to(dev)
        rise = (o.rise_lo + (o.rise_hi - o.rise_lo) * torch.rand(N, generator=gen)).to(dev)
        tab = torch.where(D["nominal"], torch.full_like(tab, 23.0), tab)
        rise = torch.where(D["nominal"], torch.full_like(rise, 3.0), rise)
        return D, tab, rise

    # ================================================================== probe
    if o.mode == "probe":
        D, tab, rise = draws_train(N)
        ex = torch.zeros(N, dtype=torch.long, device=dev)
        # the env's own obs at cam home (corners at phi 0 in the plant): E 11-12, 17-28, 41-52
        hover = hover0[None, :] + D["hover_d"]
        obs_e, *_ = env.step(sc.env_action(hover))
        pol_obs = obs_e["policy"] if isinstance(obs_e, dict) else obs_e
        jn = sc.joint_names
        dj = sc.robot.data.default_joint_pos[0]
        info = {"env_obs_E11_12": pol_obs[:, 11:13].cpu().tolist(), "env_obs_E17_28": pol_obs[:, 17:29].cpu().tolist(),
                "env_obs_E41_52": pol_obs[:, 41:53].cpu().tolist(),
                "default_yaw": [float(dj[i]) for i in sc.yaw_ids], "default_cam": [float(dj[i]) for i in sc.cam_ids],
                "joint_pos_yaw": sc.robot.data.joint_pos[:, sc.yaw_ids].cpu().tolist(),
                "joint_pos_cam": sc.robot.data.joint_pos[:, sc.cam_ids].cpu().tolist(), "joint_names": jn,
                "action_joint_names": sc.action_joint_names}
        print("[SN3T] probe " + json.dumps({k_: v for k_, v in info.items() if k_ != "joint_names"})[:3000], flush=True)
        (out_dir / "probe.json").write_text(json.dumps(info, indent=1) + "\n")
        # an IMU frame check (no noise, no bias): the runner rule [-roll_fw, -pitch_fw] vs the sim's euler
        q = sc.robot.data.root_quat_w
        imu = OB.imu_fw_from_sim(torch, q, sc.robot.data.root_ang_vel_b, torch.zeros((N, 2), device=dev),
                                 torch.ones(N, device=dev), torch.zeros((N, 3), device=dev), gen_dev, noise=False)
        ax, ay, az = imu[:, 0], imu[:, 1], imu[:, 2]
        rr, pp = sc.roll_pitch()
        chk = {"E3_minus_sim_roll": (-torch.atan2(ay, az) - rr).abs().max().item(),
               "E4_minus_sim_pitch": (-torch.atan2(-ax, torch.sqrt(ay * ay + az * az)) - pp).abs().max().item(),
               "sim_roll_deg": torch.rad2deg(rr).cpu().tolist(), "sim_pitch_deg": torch.rad2deg(pp).cpu().tolist(),
               "gyro_E0_2_minus_simx025": (torch.stack([-0.25 * imu[:, 3], -0.25 * imu[:, 4], 0.25 * imu[:, 5]], 1)
                                           - 0.25 * sc.robot.data.root_ang_vel_b).abs().max().item()}
        print("[SN3T] imu check " + json.dumps(chk), flush=True)
        (out_dir / "imu_check.json").write_text(json.dumps(chk, indent=1) + "\n")
        env.close()
        return 0

    # ================================================================== eval
    if o.mode == "eval":
        D0 = R0.draw_plant(torch, n_draw, int(o.n_nominal), gen, dev, n_fit=int(o.n_fit))
        tab0 = (o.table_lo + (o.table_hi - o.table_lo) * torch.rand(n_draw, generator=gen)).to(dev)
        tab0 = torch.where(D0["nominal"], torch.full_like(tab0, 23.0), tab0)
        D = {k_: v.repeat(len(execs), *([1] * (v.dim() - 1))) for k_, v in D0.items()}
        tab = tab0.repeat(len(execs))
        rise = torch.full((N,), float(o.eval_rise), device=dev)
        ex = torch.tensor([EXEC[execs[i // n_draw]] for i in range(N)], device=dev)
        net_ids = torch.nonzero(ex == EXEC["net"]).squeeze(-1)
        g_ids = (net_ids[torch.linspace(0, net_ids.numel() - 1, min(int(o.n_golden), net_ids.numel()),
                                        device=dev).round().long()] if net_ids.numel() else None)
        t0e = time.time()
        res = episode(D, ex, tab, rise, n0=True, hold_s=float(o.hold), golden_ids=g_ids)
        print(f"[SN3T] eval episode {time.time() - t0e:.0f}s", flush=True)

        def c(x):
            return x.cpu().tolist() if hasattr(x, "cpu") else x

        rec = {"schema": "sn3-eval-v0", "env_vars": want, "import_roots": roots, "compose_notes": notes,
               "front": front, "terrain": terr, "N": N, "n_draw": n_draw, "executors": execs, "args": vars(o),
               "env_executor": [execs[i // n_draw] for i in range(N)], "net": net_rec,
               "draws": {k_: c(v) for k_, v in D.items()}, "table_in": c(tab), "rise_in": c(rise),
               "h_start": c(res["h_start"]), "h_cmd": c(res["h_cmd"]), "f_leg_m": c(res["f_leg_m"]),
               "gaps0_in": c(res["gaps0"] / IN), "gaps_N_in": c(res["gaps_N"] / IN),
               "gaps_hold_in": c(res["gaps_hold"] / IN), "rise_N_in": c(res["rise_N"] / IN),
               "roll_N_deg": c(torch.rad2deg(res["roll_N"])), "pitch_N_deg": c(torch.rad2deg(res["pitch_N"])),
               "roll_hold_last1s_deg": c(torch.rad2deg(res["roll_hold_last1s"])),
               "pitch_hold_last1s_deg": c(torch.rad2deg(res["pitch_hold_last1s"])),
               "lf_hold_end": c(res["lf_hold_end"]), "stats_N": {k_: c(v) for k_, v in res["stats_N"].items()},
               "plant_stop_N": c(res["stop_N"]), "sat_max_s": c(res["sat_max_s"]), "nan": c(res["nan"]),
               "tilt_dev_N_deg": c(torch.rad2deg(res["tilt_dev_N"])), "onset_crouch": c(res["onset_crouch"]),
               "paused_at_T_end": c(res["paused_at_end"]), "unloaded_max_s_N": c(res["unl_max_N"]), "unloaded_max_s_all": c(res["unl_max_all"]),
               "tilt_abs_max_deg_N": c(torch.rad2deg(res["tilt_abs_max_N"])),
               "tilt_abs_max_deg_all": c(torch.rad2deg(res["tilt_abs_max_all"])),
               "corner_gap_min_in_all": c(res["corner_gap_min_all"] / IN),
               "t_end_N_s": c((res["h_cmd"] - res["h_start"]) / float(o.rate) + float(o.t_end)),
               "lab_hip_min": c(res["lab_hip_min"]), "phase_ticks": c(res["phase_ticks"]),
               "t_touchdown_s": c(res["t_td"]), "I_cl_end_m": c(res["I_cl"]),
               "teacher_hleg_below_q_floor": {"what": "the teacher's per-leg height h_lim + w f_leg + I_cl below q's 0.70 m floor (QMap clamps it there): step-N ticks per env x leg (FL..RR), the active-tick count, the per-leg minimum h_leg (m); computed for every env whoever executes (host train-check item 1)", "q_floor_m": H_Q_LO,
                                              "ticks": c(res["hleg_lo_ticks"]), "active_ticks": c(res["act_ticks"]),
                                              "hleg_min_m": c(res["hleg_min"])},
               "teacher_hleg_above_q_top": {"what": "the same height above q's 0.90 m top (QMap clamps it there too): "
                                            "step-N ticks per env x leg and the per-leg maximum h_leg (m) (host STEP4 check item 13)",
                                            "q_top_m": H_Q_HI, "ticks": c(res["hleg_hi_ticks"]), "hleg_max_m": c(res["hleg_max"])},
               "q_table": {"path": str(R0.Q_JSON), "sha256": hashlib.sha256(Path(R0.Q_JSON).read_bytes()).hexdigest(),
                           "knee_S_q_table": json.loads(Path(R0.Q_JSON).read_text()).get("knee_S"),
                           "knee_S_wrapper": dict(W.S_KNEE), "note": "host STEP4 check item 12; the checkpoint-dict copy "
                           "and the S_KNEE assert are deferred to the next training launch"},
               "hip_headroom": {"what": "hip out counts at J0 per env x leg (FL..RR), headroom = (755 - L) - out, and step-N ticks with the hip goal on the rising cap (host train-check item 2)", "cap": c(W.HIP_RISE_TOP - servo.L[0, :6]),
                                "hip_out_end": c(res["hip_out_end"]), "cap_ticks": c(res["hip_cap_ticks"])}}
        n0r = res["n0_resid"]
        rec["n0_band"] = {"what": "a_stand - q18(h_start) per joint over the first 1 s of N0 (motors off, h_lim held at "
                                  "h_start), net envs", "joints": list(W.JOINTS),
                          "lo": c(n0r[net_ids.cpu()].amin(dim=(0, 1))) if net_ids.numel() else None,
                          "hi": c(n0r[net_ids.cpu()].amax(dim=(0, 1))) if net_ids.numel() else None}
        (out_dir / "eval.json").write_text(json.dumps(rec) + "\n")
        lh = res["lab_hip_samples"]
        lhv = lh[torch.isfinite(lh)]
        rec["hip_label_teacher"] = {"what": "the teacher's hip labels (action units, pre-deadband, clamped +-1) at every 5th step-N tick, all envs (the label is computed whoever executes)", "n": int(lhv.numel()), "min": float(lhv.min()),
                                    "p0_1": float(torch.quantile(lhv, 0.001)), "p1": float(torch.quantile(lhv, 0.01)),
                                    "p5": float(torch.quantile(lhv, 0.05)), "median": float(lhv.median()),
                                    "share_at_minus1": float((lhv <= -0.999).float().mean())}
        (out_dir / "eval.json").write_text(json.dumps(rec) + "\n")
        torch.save({"e83_samples": res["e83_samples"].cpu(), "n0_resid": n0r, "lab_hip_samples": lh}, out_dir / "eval_extra.pt")
        if "imu_all" in res:
            torch.save(res["imu_all"], out_dir / "imu_all.pt")
        if g_ids is not None:
            torch.save({"golden": res["golden"], "draws": {k_: v[g_ids].cpu() for k_, v in D.items()},
                        "ids": g_ids.cpu(), "table_in": tab[g_ids].cpu(), "rise_in": rise[g_ids].cpu(),
                        "seeds": {"b_out": tcs.b_out[g_ids].cpu(), "p_out": tcs.p_out[g_ids].cpu(),
                                  "b_in": tcs.b_in[g_ids].cpu(), "p_in": tcs.p_in[g_ids].cpu()}},
                       out_dir / "golden_raw.pt")
        print(f"[SN3T] wrote {out_dir / 'eval.json'}", flush=True)
        env.close()
        return 0

    # ================================================================== train
    torch.manual_seed(int(o.seed))
    opt = torch.optim.Adam(pol.parameters(), lr=float(o.lr))
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    params = [p for p in pol.parameters() if p.requires_grad]
    buf = Reservoir(torch, o.buffer_rows, o.buffer_device, gen)
    iters = int(o.iters)
    log = open(out_dir / "train_log.jsonl", "a")
    hip_lab_min_all = float("inf")
    for it in range(start_iter, iters):
        t_it = time.time()
        beta = max(0.0, 1.0 - it / max(1.0, iters / 3.0))
        n_nom = int(round(o.nominal_share * N))
        D, tab, rise = draws_train(n_nom)
        u = torch.rand(N, generator=gen).to(dev)
        ex = torch.where(u < o.ctl_share, torch.full((N,), EXEC["res0"], device=dev),
                         torch.where(u < 2 * o.ctl_share, torch.full((N,), EXEC["teacher"], device=dev),
                                     torch.where(torch.rand(N, generator=gen).to(dev) < beta,
                                                 torch.full((N,), EXEC["teacher"], device=dev),
                                                 torch.full((N,), EXEC["net"], device=dev))))
        fwd.eval()
        res = episode(D, ex, tab, rise, record_rows=True, cur_it=it)
        t_roll = time.time() - t_it
        rw = res.get("rows")
        if rw is not None:
            buf.add(rw["obs"], rw["lab"], rw["ph"], rw["ex"])
        hip_lab_min_all = min(hip_lab_min_all, float(res["lab_hip_min"].min()))
        # ---- train
        pw, pcnt = buf.phase_weights(o.w_max)
        pw = pw.to(dev)
        fwd.train()
        losses = []
        for _ in range(int(o.mb_per_iter)):
            ob, lb, ph = buf.sample(o.minibatch)
            x = Reservoir.expand(torch, ob.to(dev))
            mu = fwd(x)[:, 6:]
            wr = pw[ph.to(dev)]
            loss = ((mu - lb.to(dev)) ** 2).mean(dim=1)
            loss = (wr * loss).sum() / wr.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss))
        fwd.eval()
        # ---- monitor
        rN, pN = torch.rad2deg(res["roll_N"]).abs(), torch.rad2deg(res["pitch_N"]).abs()
        gN = res["gaps_N"].mean(dim=1) / IN
        mon = {}
        for name, code in EXEC.items():
            m = ex == code
            if bool(m.any()):
                mon[name] = {"n": int(m.sum()), "abs_roll_med": float(rN[m].median()), "abs_pitch_med": float(pN[m].median()),
                             "abs_pitch_p90": float(torch.quantile(pN[m], 0.9)),
                             "gap_err_med_in": float((gN[m] - rise[m]).abs().median()),
                             "pauses": float(res["stats_N"]["pauses"][m].sum(1).float().mean()),
                             "clamps": float(res["stats_N"]["clamps"][m].sum(1).float().mean()),
                             "stops": int(res["stop_N"][m].sum()), "sat_gt1s": int((res["sat_max_s"][m] > 1.0).sum())}
        line = {"it": it, "beta": beta, "loss": float(np.mean(losses)), "buf": buf.n, "seen": buf.seen,
                "phase_counts": pcnt, "phase_w": pw.cpu().tolist(), "t_rollout_s": t_roll,
                "t_iter_s": time.time() - t_it, "lab_hip_min": hip_lab_min_all, "mon": mon}
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(f"[SN3T] it {it} beta {beta:.2f} loss {line['loss']:.4f} buf {buf.n} t {line['t_iter_s']:.0f}s "
              + " ".join(f"{k_}:p{v['abs_pitch_med']:.2f}/r{v['abs_roll_med']:.2f}/g{v['gap_err_med_in']:.2f}"
                         f"/pa{v['pauses']:.1f}/st{v['stops']}" for k_, v in mon.items()), flush=True)
        if o.smoke and it == start_iter:
            smoke_checks(o, res, D, ex, rw, out_dir, torch, fwd, Reservoir, net_rec, W)
        if (it + 1) % int(o.ckpt_every) == 0 or it + 1 == iters or (o.smoke and it + 1 >= start_iter + 2):
            ck = {"model_state_dict": pol.state_dict(), "estimator_state_dict": est.state_dict(), "iter": it + 1,
                  "optimizer_state_dict": opt.state_dict(),
                  "infos": {"sn3": {"net": net_rec, "args": vars(o), "lab_hip_min": hip_lab_min_all,
                                    "home17_28": home17_28, "env_vars": want}}}
            p = out_dir / f"model_{it + 1}.pt"
            torch.save(ck, str(p) + ".tmp")
            Path(str(p) + ".tmp").replace(p)
            print(f"[SN3T] saved {p}", flush=True)
        if o.smoke and it + 1 >= start_iter + 2:
            break
    log.close()
    print("[SN3T] train done", flush=True)
    env.close()
    return 0


def smoke_checks(o, res, D, ex, rw, out_dir, torch, fwd, Reservoir, net_rec, W):
    """PLAN step 5's pre-GPU asserts that one rollout can show (the rest: eval + the CPU unit checks)."""
    out = {}
    e83 = res["e83_samples"]                                    # (N, T, 6) E 83-88 every 25 ticks
    out["e83_88_unique_values"] = int(torch.unique(e83).numel())
    out["e83_88_std"] = float(e83.std())
    m = D["mass"].cpu()
    lift_c = (e83.clamp_min(-0.5) + 0.5).mean(dim=(1, 2))
    rk = lambda x: x.argsort().argsort().float()  # noqa: E731
    out["spearman_e83mean_vs_mass"] = float(torch.corrcoef(torch.stack([rk(lift_c), rk(m)]))[0, 1])
    lfs = res["lf_samples"]
    drv = e83 > -0.5 + 1e-6
    ld = lfs >= W.LOAD_FRAC_LOADED
    out["e83_driven_loaded_mean"] = float(e83[drv & ld].mean()) if bool((drv & ld).any()) else None
    out["e83_driven_unloaded_mean"] = float(e83[drv & ~ld].mean()) if bool((drv & ~ld).any()) else None
    out["e83_driven_loaded_minus_unloaded_by_leg"] = [
        (float(e83[:, :, i][(drv & ld)[:, :, i]].mean() - e83[:, :, i][(drv & ~ld)[:, :, i]].mean())
         if bool((drv & ld)[:, :, i].any()) and bool((drv & ~ld)[:, :, i].any()) else None) for i in range(6)]
    fl = res["f_leg_m"].cpu().reshape(-1)
    le = res["label_end"][:, :6].cpu().reshape(-1)
    out["spearman_label_end_hip_vs_f_leg"] = float(torch.corrcoef(torch.stack([rk(le), rk(fl)]))[0, 1])
    big = fl.abs() > 0.03
    out["sign_agree_label_end_hip_f_leg_gt30mm"] = float(((le[big] > 0) == (fl[big] > 0)).float().mean()) if bool(big.any()) else None
    # the network's own input copy: E 83-88 un-masked in the current step and all 10 history frames; E 65-82 masked
    ob = rw["obs"][:256]
    x = Reservoir.expand(torch, ob)
    xm = x * fwd.mask
    cols_cur = list(range(83, 89))
    cols_hist = [259 + 89 * j + c for j in range(10) for c in range(83, 89)]
    out["copy_e83_88_equal_row"] = bool(torch.equal(xm[:, cols_cur + cols_hist], x[:, cols_cur + cols_hist]))
    cols_la = [c for c in range(65, 83)] + [259 + 89 * j + c for j in range(10) for c in range(65, 83)]
    out["copy_e65_82_all_zero"] = bool((xm[:, cols_la] == 0).all())
    out["row_e65_70_all_zero"] = bool((x[:, 65:71] == 0).all())
    out["row_e17_28"] = x[0, 17:29].tolist()
    out["row_e206"] = float(x[0, 206])
    # compacted == full forward (E 207-398 never reach the output)
    with torch.no_grad():
        full = x.clone()
        full[:, 216:399] = torch.randn_like(full[:, 216:399])
        out["compaction_forward_max_abs"] = float((fwd(full) - fwd(x)).abs().max())
    # teacher sign: per leg, mean hip label over hold rows vs f_leg (lower floor -> longer leg -> hip label up)
    lab = rw["lab"]
    out["label_hip_abs_mean"] = float(lab[:, :6].abs().mean())
    out["label_knee_abs_mean"] = float(lab[:, 6:].abs().mean())
    f = res["f_leg_m"]
    out["f_leg_range_mm"] = [float(f.min() * 1000), float(f.max() * 1000)]
    out["deadband"] = float(o.deadband)
    out["limiter_rate_m_s"] = float(o.rate)
    st = res["stats_N"]
    sl = st["starts_loaded"].sum().item()
    out["starts_loaded"] = int(sl)
    out["mean_delay_s_per_start"] = float(st["delay_sum"].sum().item() / max(1, int(st["starts"].sum().item())))
    out["pauses_per_loaded_start"] = float(st["pauses"].sum().item() / max(1, sl))
    out["far_hip_pause_share"] = float(st["pauses_far_hip"].sum().item() / max(1, st["pauses"].sum().item()))
    out["far_hip_pause_share_denominator"] = "all pauses (0 of 0 reads 0.0 = n/a)"
    out["onset_crouch_envs"] = int(res["onset_crouch"].sum())
    out["sat_gt1s_envs"] = int((res["sat_max_s"] > 1.0).sum())
    out["net"] = net_rec
    (out_dir / "smoke_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print("[SN3T] smoke " + json.dumps({k: v for k, v in out.items() if k != "net"}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
