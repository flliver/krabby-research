#!/usr/bin/env python3
"""sn3 step 4: the RESIDUAL-0 STREAM (SIM-MATCH section 2; PLAN step 8b's bands, step 5's plant-stop baseline).

Goals = q18(h_lim) only (the re-anchored hw1124 posture map, exports/step4/q_table.json; no network), through the
height limiter, the L1 lead servo (sn3_wrapper: envelope clamp, skip zone, delays, coast, the no-progress pause rule of
row 10) at L 150 on all twelve, from the run-like start, exactly as PLAN section 3 runs step N:

* start: table 23.0 in, tilted (FL/FR end high), belly on it, the joints at the measured hover (RUN-SU stand_zero),
  the floors fixed in the WORLD from the 23.5-in L1 fit: clearance = fit - (23.5 - table) in, clamped at the env's
  hover toe (Nick 2026-12-10 3a; the L1 fit: STEP4_REPLAY.md 3b);
* step N: h_lim starts at h_start = table + 0.15875 m root and ramps at 0.005 m/s to h_cmd = table + 3 in belly
  (+ 0.15875 m); the runner's goal tick is 9.2 Hz
  (limiter step-first per 0.02-s net tick: tick k uses h_lim = min(h_start + 0.005 x 0.02 (k + 1), h_cmd); a goal
  tick sends q18 of that tick's h_lim); step N ends (h_cmd - h_start) / rate + T_end (5 s, Nick) after its first tick;
* then J0 (every joint stops, PWM 0) and the 60-s hold.

Envs: ``--n-nominal`` at the accepted L1 cell (159.3 kg, play 7 mm, per-leg kv, fitted clearances, tilt 2.6 / 0, homes
0, the hover exactly, the robot's own L-150 loaded speeds, the shared function's nominal B_j); ``--n-spread`` with the
L1 training draws (SIM-MATCH rows 2, 5-8, 11, 14, 17, 18, 20; table fixed at the run's 23.0 in): mass U(128, 159.3) kg,
kv U(4, 8) kN/m and play U(0, 7) mm per leg, clearance = the world floor + U(-25, +25) mm (clamped at the hover toe), hover
+ U(-10, 10) counts, homes U(-3, 3) hips / U(-20, 5) knees, tilt U(1.5, 3.5) pitch / U(-1, 1) roll, speeds per rows
5-6, B_j(100) U(6, 14) with a_type x U(0.7, 1.3); the function's OUT seeds = the sim's step-U measurement (the plant
level at L 110 and the hanging rod load, less the integer frames' floor bias) x U(0.85, 1.15); the IN seeds the same
way at P0 150 along IN (seed_in) x their own U(0.85, 1.15).

Writes ``res0.json`` (per-env scalars) and ``res0_series.npz`` (0.1-s samples). Bands: sn3_res0_read.py.

    sn3 kit runner: python -B sn3_res0.py --out DIR [--n-nominal 16 --n-spread 112] --headless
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
Q_JSON = HERE.parent / "exports" / "step4" / "q_table.json"
IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875          # PLAN section 3: h = table + 0.15875 m root with the belly on the table
#: the accepted L1 cell (Nick 2026-12-10, STEP4_REPLAY.md 3b first row); legs FL FR ML MR RL RR
L1_CELL = {"mass": 159.3, "play": 7.0, "kv": [4000.0, 4000.0, 4000.0, 4000.0, 4000.0, 5522.0],
           "clear": [0.235, 1.562, 2.5, 2.125, 1.036, 0.0]}
TILT_NOMINAL = (2.6, 0.0)             # pitch FL/FR end up, roll (MEM-IMU:17)
SETTLE_S = 0.8


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class QMap:
    """q18(h): the exported q(h) table (0.5-mm grid, h clamped to its range), torch."""

    def __init__(self, torch, device, path: Path = Q_JSON):
        d = json.loads(Path(path).read_text())
        if d.get("schema") != "sn3-q-v0":
            raise ValueError(f"{path}: schema {d.get('schema')!r}")
        rows = torch.tensor(d["rows"], dtype=torch.float64, device=device)
        self.torch = torch
        self.h = rows[:, 0]
        self.qh = rows[:, 1]
        self.qk = rows[:, 2]
        self.lo, self.hi = float(self.h[0]), float(self.h[-1])
        self.step = float(d["grid_step_m"])

    def __call__(self, h):
        """(N,) root heights (m) -> (N, 12) raw stand actions for cols 6-17 (hips, then knees; right knees negated)."""
        torch = self.torch
        x = ((h.to(torch.float64).clamp(self.lo, self.hi) - self.lo) / self.step)
        n = self.h.numel() - 1
        i0 = x.floor().clamp(max=n - 1).long()
        f = x - i0.to(x.dtype)
        qh = self.qh[i0] * (1 - f) + self.qh[i0 + 1] * f
        qk = self.qk[i0] * (1 - f) + self.qk[i0 + 1] * f
        side = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float64, device=h.device)
        return torch.cat([qh[:, None].expand(-1, 6), qk[:, None] * side[None, :]], dim=1).float()


FIT_TABLE_IN = 23.5      # the L1 floor fit's table (sn3_replay TABLE_IN): its clearances are from the 23.5-in hover
P_SEED_IN = 150.0        # the IN seeds' P0 (sn3_cs SEED_IN_DEFAULT: the robot's C SEEK 150)


def floor_clear_in(clear_fit_in, table_in):
    """World-fixed floors (Nick round 3a, 2026-12-10): the clearance below the hover toes at table ``table_in`` (in,
    scalar or (N,)) = the 23.5-in-basis clearance - (23.5 - table), clamped at 0 (a toe at or inside its floor rests
    exactly on it). (N, 6) inches."""
    import torch  # noqa: PLC0415

    t = torch.as_tensor(table_in, dtype=clear_fit_in.dtype, device=clear_fit_in.device)
    if t.dim() == 1:
        t = t[:, None]
    return (clear_fit_in - (FIT_TABLE_IN - t)).clamp_min(0.0)


def seed_in(torch, sc, isg, ISM, b_err_in):
    """IN seeds like the OUT seeds (fix list r1 item 4): the sim's own level at P0 150 at the hanging rod load along IN,
    less the 0.5-count integer-frame floor bias, times the env's own U(0.85, 1.15) error (SIM-MATCH row 20)."""
    f_in = sc.force_along_over_rated(-torch.ones_like(isg.b100))
    u_in = (isg.a_type * f_in).clamp_min(ISM.U_MIN)
    b = ((isg.b100 * (P_SEED_IN / 100.0) ** isg.alpha * (1.0 + u_in) - 0.5) * b_err_in).clamp_min(0.5)
    return b, torch.full_like(b, P_SEED_IN)


def draw_plant(torch, N, n_nom, gen, device, n_fit=0):
    """Per-env plant draws (see the module doc). Returns a dict of (N, ...) tensors + the nominal mask. ``n_fit`` envs
    after the nominal ones keep the FITTED cell's kv / play / mass with every other draw spread (Nick round 3b,
    2026-12-10: the fitted cell sits at the box's corner, outside the spread's rise)."""
    def U(shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=gen)

    nom = torch.zeros(N, dtype=torch.bool)
    nom[:n_nom] = True
    nm = nom[:, None]
    kv_n = torch.tensor(L1_CELL["kv"]).expand(N, 6)
    clr_n = torch.tensor(L1_CELL["clear"]).expand(N, 6)
    d = {
        "nominal": nom,
        "mass": torch.where(nom, torch.full((N,), L1_CELL["mass"]), U((N,), 128.0, 159.3)),
        "kv": torch.where(nm, kv_n, U((N, 6), 4000.0, 8000.0)),
        "play_h": torch.where(nm, torch.full((N, 6), L1_CELL["play"]), U((N, 6), 0.0, 7.0)),
        "play_k": torch.where(nm, torch.full((N, 6), L1_CELL["play"]), U((N, 6), 0.0, 7.0)),
        # floor clearances on the 23.5-in fit basis (the world floor; Nick round 3a): unclamped here, placed by
        # floor_clear_in() at the env's own table (clamped at 0 there)
        "clear_in": torch.where(nm, clr_n, clr_n + U((N, 6), -25.0, 25.0) / 25.4),
        "hover_d": torch.where(nom[:, None], torch.zeros(N, 12), U((N, 12), -10.0, 10.0)),
        "home_h": torch.where(nm, torch.zeros(N, 6), U((N, 6), -3.0, 3.0)),
        "home_k": torch.where(nm, torch.zeros(N, 6), U((N, 6), -20.0, 5.0)),
        "tilt_pitch": torch.where(nom, torch.full((N,), TILT_NOMINAL[0]), U((N,), 1.5, 3.5)),
        "tilt_roll": torch.where(nom, torch.full((N,), TILT_NOMINAL[1]), U((N,), -1.0, 1.0)),
        "b_err": torch.where(nom[:, None], torch.ones(N, 12), U((N, 12), 0.85, 1.15)),
        "b_err_in": torch.where(nom[:, None], torch.ones(N, 12), U((N, 12), 0.85, 1.15)),
    }
    fp = torch.zeros(N, dtype=torch.bool)
    fp[n_nom:n_nom + int(n_fit)] = True
    if bool(fp.any()):
        d["mass"] = torch.where(fp, torch.full((N,), L1_CELL["mass"]), d["mass"])
        d["kv"] = torch.where(fp[:, None], kv_n, d["kv"])
        d["play_h"] = torch.where(fp[:, None], torch.full((N, 6), L1_CELL["play"]), d["play_h"])
        d["play_k"] = torch.where(fp[:, None], torch.full((N, 6), L1_CELL["play"]), d["play_k"])
    d["fit_plant"] = fp
    return {k: v.to(device) for k, v in d.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-nominal", type=int, default=16)
    ap.add_argument("--n-spread", type=int, default=112)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--table-in", type=float, default=23.0)
    ap.add_argument("--rise-in", type=float, default=3.0)
    ap.add_argument("--rate", type=float, default=0.005, help="limiter, m/s")
    ap.add_argument("--goal-hz", type=float, default=9.2)
    ap.add_argument("--t-end", type=float, default=5.0)
    ap.add_argument("--hold", type=float, default=60.0)
    ap.add_argument("--a-type", default="0.19,0.19")
    ap.add_argument("--executors", default="res0",
                    help="comma list; every plant draw runs once per executor (paired): res0 = q18(h_lim) only; "
                         "ol = the privileged open-loop teacher (per-leg floor offset + homes); olr = ol with each "
                         "leg's correction ramped in over 1 s after its touchdown; clr = olr + closed-loop tilt "
                         "feedback once the belly is off the table. '@d' sets the deadband on the teacher's residual "
                         "(default --deadband), e.g. clr@0")
    ap.add_argument("--deadband", type=float, default=0.25, help="action units, on the teacher's residual")
    ap.add_argument("--cl-gain", type=float, default=0.3, help="clr: integral gain per goal tick (m per m)")
    ap.add_argument("--cl-max", type=float, default=0.04, help="clr: integral limit (m)")
    ap.add_argument("--td-ramp", type=float, default=1.0, help="olr / clr: ramp after touchdown (s)")
    o, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    KIT = _load(HERE / "sn3_kit.py", "sn3_kit")
    want = KIT.prepare_process_env()
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[SN3Z] Kit up in {time.time() - t0:.1f}s", flush=True)
    try:
        return run(o, app_args, want, KIT)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[SN3Z][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        app.close()


def run(o, app_args, want, KIT) -> int:  # noqa: C901 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    roots = KIT.import_roots()
    print(f"[SN3Z] import roots {roots}", flush=True)
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415

    W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
    ISM = _load(HERE / "sn3_is.py", "sn3_is")
    RP = _load(HERE / "sn3_replay.py", "sn3_replay_mod")
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    execs = []
    for x in o.executors.split(","):
        name, _, d = x.strip().partition("@")
        if name not in ("res0", "ol", "olr", "clr"):
            raise ValueError(f"executor {name!r}")
        execs.append((name, float(d) if d else float(o.deadband)))
    n_draw = int(o.n_nominal) + int(o.n_spread)
    N = n_draw * len(execs)
    env_cfg = parse_env_cfg(KIT.TASK_ID, device=app_args.device, num_envs=N)
    env_cfg.seed = int(o.seed)
    notes = KIT.compose(env_cfg, episode_s=600.0)
    env = gym.make(KIT.TASK_ID, cfg=env_cfg).unwrapped
    dev = env.device
    maps = W.CountMaps(device=dev)
    qmap = QMap(torch, dev)
    sc = KIT.Scene(env, maps)
    env.reset()
    front = sc.calibrate_front()
    terr = sc.ground_reference()
    dt = float(env.step_dt)
    gen = torch.Generator().manual_seed(int(o.seed))
    D0 = draw_plant(torch, n_draw, int(o.n_nominal), gen, dev)
    D = {k_: v.repeat(len(execs), *([1] * (v.dim() - 1))) for k_, v in D0.items()}   # env e: draw e % n_draw
    nom = D["nominal"]
    ex_id = torch.arange(N, device=dev) // n_draw
    ex_name = [execs[int(i)][0] for i in ex_id]
    ex_db = torch.tensor([execs[int(i)][1] for i in ex_id], device=dev)
    is_t = torch.tensor([n != "res0" for n in ex_name], device=dev)
    is_ramp = torch.tensor([n in ("olr", "clr") for n in ex_name], device=dev)
    is_cl = torch.tensor([n == "clr" for n in ex_name], device=dev)
    print(f"[SN3Z] N={N} (nominal {int(nom.sum())}) dt={dt} front={front} terrain={terr} q range "
          f"{qmap.lo}..{qmap.hi}", flush=True)

    hover0 = torch.tensor([RP.HOVER[j] for j in W.JOINTS], device=dev, dtype=torch.float32)
    hover = hover0[None, :] + D["hover_d"]
    draws = {"kv": D["kv"], "ratio": torch.ones(N, 6), "zeta_h": torch.full((N, 6), 0.5),
             "zeta_k": torch.full((N, 6), 0.5), "play_h": D["play_h"], "play_k": D["play_k"],
             "home_h": D["home_h"], "home_k": D["home_k"], "yaw": torch.full((N, 6), 27.0),
             "cam": sc.cam_angles(torch.zeros(N, 6))}
    jp = sc.physical_joints(hover, draws)
    KIT.START.update({
        "z_ground": sc.z_ground.clone(),
        "q_table": sc.table_quat(D["tilt_pitch"], D["tilt_roll"]),
        "top_rel": torch.full((N,), o.table_in * IN, device=dev),
        "joint_pos": jp,
        "body_mass": (D["mass"] - (KIT.PLANT_MASS_KG - KIT.BODY_MASS_KG)),
    })
    KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
    servo = W.LeadServo(N, device=dev, seed=o.seed)
    env.step(sc.env_action(hover))
    KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
    sc.override_slop(torch.arange(N, device=dev), draws)
    servo.reset(slice(None), hover)

    # ------------------------------------------------------------------ speeds (rows 5-6) at L 150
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
    servo.draw_params(slice(None), L=150.0)
    nid = torch.nonzero(nom).squeeze(-1)
    k = int(nid.numel())
    servo.set_params(nid, L=torch.full((k, 12), 150.0), v_air=v_air_nom.expand(k, 12), v_up=v_up_nom.expand(k, 12),
                     v_down=dn_mid.expand(k, 12))

    # ------------------------------------------------------------------ current sense (row 20)
    a_type = tuple(float(x) for x in o.a_type.split(","))
    isg = ISM.ISGenerator(N, dev, seed=o.seed + 7)
    sid = torch.nonzero(~nom).squeeze(-1)
    if k:
        isg.draw(nid, nominal=True, a_type=a_type)
    if sid.numel():
        isg.draw(sid, nominal=False, a_type=a_type)
    tcs = ISM.TorchCS(N, dev)
    t_sim = [0.0]

    def tick(goal=None):
        lf = sc.load_frac(D["mass"])
        if goal is not None:
            servo.set_goals(goal, torch.ones(N, dtype=torch.bool, device=dev),
                            lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED)
        servo.step(dt, lf)
        env.step(sc.env_action(servo.out))
        t_sim[0] += dt
        drv = servo.driven()
        f_over = sc.force_along_over_rated(servo.dir)
        tt = torch.full((N,), t_sim[0], device=dev)
        fired, is_, pwm_fw, en = isg.step(tt, dt, servo.pwm, servo.dir, drv, f_over)
        tcs.update(fired, tt, is_, pwm_fw, en)
        return lf

    for _ in range(int(round(SETTLE_S / dt))):
        tick()
    # the function's OUT seeds = what the robot's step U measures (PLAN section 3 step 2): each joint's single-joint
    # uncurl in the air with the legs hanging, so the plant's level at that joint's hanging rod load (no FRONT group
    # drop: one joint at a time), times the seed's error draw (row 20). The IN seeds follow the same rule (seed_in,
    # fix list r1). F along OUT at the settled hover stands in for the uncurl's load.
    # Step U runs at L 110 (P0 = 110) and its seed is the mean of the INTEGER IS frames, so it carries the frames' floor
    # bias (about -0.5 count; the sim's IS is floored like fw3's): B = level(110) x (1 + u_air) - 0.5.
    f_air = sc.force_along_over_rated(torch.ones((N, 12), device=dev))
    u_air = (isg.a_type * f_air).clamp_min(ISM.U_MIN)
    P_SEED = 110.0
    tcs.b_out = ((isg.b100 * (P_SEED / 100.0) ** isg.alpha * (1.0 + u_air) - 0.5) * D["b_err"]).clamp_min(0.5)
    tcs.p_out = torch.full_like(tcs.b_out, P_SEED)
    tcs.b_in, tcs.p_in = seed_in(torch, sc, isg, ISM, D["b_err_in"])
    toe0 = sc.toe_bottom_z()
    clear_eff = floor_clear_in(D["clear_in"], o.table_in)
    floors = toe0 - clear_eff * IN
    # the teacher's privileged per-leg offset: a leg over a lower floor follows a higher h (a longer leg); zero-mean,
    # so the commanded rise is unchanged on average
    f_leg = floors.mean(dim=1, keepdim=True) - floors
    bn = list(sc.robot.body_names)
    fem_ids = [bn.index(f"{l}_Femur") if f"{l}_Femur" in bn else bn.index(f"{l}_Hip") for l in W.LEGS]
    home12 = torch.cat([D["home_h"], D["home_k"]], dim=1)
    t_td = torch.full((N, 6), float("inf"), device=dev)
    I_cl = torch.zeros((N, 6), device=dev)
    sc.place_pads(torch.arange(N, device=dev), floors)
    for _ in range(int(round(0.3 / dt))):
        tick()

    # ------------------------------------------------------------------ step N
    h_start = o.table_in * IN + ROOT_ABOVE_BELLY_M
    h_cmd = (o.table_in + o.rise_in) * IN + ROOT_ABOVE_BELLY_M
    if not (qmap.lo <= h_start and h_cmd <= qmap.hi):
        raise ValueError(f"q(h) range {qmap.lo}..{qmap.hi} does not cover {h_start}..{h_cmd}")
    g_dt = 1.0 / float(o.goal_hz)
    t_ramp = (h_cmd - h_start) / float(o.rate)
    t_N = t_ramp + float(o.t_end)
    n_steps_N = int(math.ceil(t_N / dt))
    n_steps_H = int(round(float(o.hold) / dt))
    gaps0 = sc.corner_gaps()
    r0, p0 = sc.roll_pitch()
    lf_start = sc.load_frac(D["mass"]).clone()               # starting toe loads (FL / RR on floors)
    z0 = sc.robot.data.root_pos_w[:, 2].clone()
    out_start = servo.out.clone()
    goal0 = maps.action_to_out(qmap(torch.full((N,), h_start, device=dev)))
    ser = {k_: [] for k_ in ("t", "phase", "h_lim", "gaps", "roll", "pitch", "z", "lf", "out", "goal", "pwm", "state",
                             "E", "c", "gate", "value")}

    def sample(phase, h_lim):
        ser["t"].append(t_sim[0])
        ser["phase"].append(phase)
        ser["h_lim"].append(h_lim)
        r, p = sc.roll_pitch()
        ser["gaps"].append(sc.corner_gaps().cpu().numpy().astype(np.float32))
        ser["roll"].append(r.cpu().numpy().astype(np.float32))
        ser["pitch"].append(p.cpu().numpy().astype(np.float32))
        ser["z"].append(sc.robot.data.root_pos_w[:, 2].cpu().numpy().astype(np.float32))
        ser["lf"].append(sc.load_frac(D["mass"]).cpu().numpy().astype(np.float32))
        ser["out"].append(servo.out.cpu().numpy().astype(np.float32))
        ser["goal"].append(servo.goal.cpu().numpy().astype(np.float32))
        ser["pwm"].append(servo.pwm.cpu().numpy().astype(np.float32))
        ser["state"].append(servo.state.cpu().numpy().astype(np.int8))
        ser["E"].append(tcs.leg_values().cpu().numpy().astype(np.float32))
        ser["c"].append(tcs.c.cpu().numpy().astype(np.float32))
        ser["gate"].append(tcs.gate.cpu().numpy().astype(np.float32))
        ser["value"].append(tcs.value.cpu().numpy().astype(np.float32))

    # full-rate accumulators for the gate share (step N)
    gate_on = torch.zeros((N, 12), device=dev)
    leg_gate_on = torch.zeros((N, 6), device=dev)
    t_start_N = t_sim[0]
    res_log = []
    k_goal = -1
    h_lim = h_start
    t_reach = None
    for i in range(n_steps_N):
        tn = t_sim[0] - t_start_N
        kk = int(math.floor(tn / g_dt + 1e-9))
        goal = None
        h_lim = min(h_start + float(o.rate) * dt * (i + 1), h_cmd)       # per net tick, step-first (fix r1 item 11)
        if h_lim >= h_cmd and t_reach is None:
            t_reach = tn
        if kk != k_goal:
            k_goal = kk
            base = qmap(torch.full((N,), h_lim, device=dev))
            goal = maps.action_to_out(base)
            if bool(is_t.any()):
                lf_now = sc.load_frac(D["mass"])
                t_td = torch.where((lf_now >= W.LOAD_FRAC_LOADED) & torch.isinf(t_td), torch.full_like(t_td, tn), t_td)
                w = torch.where(is_ramp[:, None], ((tn - t_td) / float(o.td_ramp)).clamp(0.0, 1.0),
                                torch.ones_like(t_td))
                w = torch.nan_to_num(w, nan=0.0)
                gaps_now = sc.corner_gaps()
                lifted = (gaps_now > 0.1 * IN).all(dim=1)
                # tilt-induced height of each hip pivot: (R p)_z - p_z, p = the pivot in the body frame (the mounts'
                # own height differences cancel); a level body gives e = 0
                from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: PLC0415
                rq = sc.robot.data.root_quat_w[:, None, :].expand(-1, 6, -1).reshape(-1, 4)
                rel = (sc.robot.data.body_pos_w[:, fem_ids, :] - sc.robot.data.root_pos_w[:, None, :]).reshape(-1, 3)
                pb = quat_apply_inverse(rq, rel)
                e = (quat_apply(rq, pb)[:, 2] - pb[:, 2]).reshape(N, 6)
                e = e - e.mean(dim=1, keepdim=True)
                upd = is_cl[:, None] & lifted[:, None] & torch.isfinite(t_td)
                I_cl = torch.where(upd, (I_cl - float(o.cl_gain) * e).clamp(-o.cl_max, o.cl_max), I_cl)
                h_leg = h_lim + w * f_leg + I_cl                               # (N, 6)
                qa = qmap(h_leg.reshape(-1)).reshape(N, 6, 12)
                li = torch.arange(6, device=dev)
                tact = torch.cat([qa[:, li, li], qa[:, li, 6 + li]], dim=1)   # each leg's own hip / knee
                tout = maps.action_to_out(tact) + home12 * torch.cat([w, w], dim=1)
                res = (maps.out_to_action(tout) - base).clamp(-1.0, 1.0)
                res = torch.where(res.abs() < ex_db[:, None], torch.zeros_like(res), res)
                tgoal = maps.action_to_out(base + res)
                goal = torch.where(is_t[:, None], tgoal, goal)
                if is_t.any():
                    res_log.append(res[is_t].abs().mean().item())
        tick(goal)
        gate_on += (tcs.gate >= 1.0).float()
        leg_gate_on += ((tcs.gate[:, :6] >= 1.0) | (tcs.gate[:, 6:] >= 1.0)).float()
        if i % 5 == 4:
            sample(1, h_lim)
        if i % 250 == 249:
            print(f"[SN3Z] N t={tn:.1f}s h_lim {h_lim:.4f} gap median "
                  f"{float(sc.corner_gaps().mean(1).median() / IN):.2f} in pauses {int(servo.stats['pauses'].sum())}",
                  flush=True)
    gaps_N = sc.corner_gaps()
    rN, pN = sc.roll_pitch()
    zN = sc.robot.data.root_pos_w[:, 2].clone()
    stats_N = {k_: v.clone() for k_, v in servo.stats.items()}
    stop_N = servo.stop_flag.clone()
    # J0 + the hold: every joint stops, PWM 0
    servo.state[:] = W.IDLE
    servo.pwm[:] = 0.0
    for i in range(n_steps_H):
        tick()
        if i % 5 == 4:
            sample(2, h_lim)
    gaps_H = sc.corner_gaps()
    rH, pH = sc.roll_pitch()

    def deg(x):
        return (x * 180.0 / math.pi).cpu().tolist()

    rec = {
        "schema": "sn3-res0-v0", "what": "SIM-MATCH section 2 residual-0 stream (q18(h_lim) only)",
        "env_vars": want, "import_roots": roots, "compose_notes": notes, "front": front, "terrain": terr,
        "corner_labels": sc.corner_labels, "dt": dt, "N": N, "seed": o.seed, "joints": list(W.JOINTS),
        "args": vars(o), "l1_cell": L1_CELL, "h_start": h_start, "h_cmd": h_cmd, "t_ramp_s": t_ramp,
        "t_reach_s": t_reach, "t_N_s": t_N, "goal_hz": o.goal_hz, "limiter_step_first": True,
        "draws": {k_: v.cpu().tolist() for k_, v in D.items()},
        "clear_eff_in": clear_eff.cpu().tolist(), "fit_table_in": FIT_TABLE_IN, "lf_start_N": lf_start.cpu().tolist(),
        "executors": execs, "env_executor": ex_name, "env_deadband": ex_db.cpu().tolist(), "n_draw": n_draw,
        "f_leg_m": f_leg.cpu().tolist(), "I_cl_end_m": I_cl.cpu().tolist(), "t_touchdown_s": t_td.cpu().tolist(),
        "teacher_res_absmean_by_tick": res_log[::10],
        "speeds": {"v_up": servo.v_up.cpu().tolist(), "v_air": servo.v_air.cpu().tolist(),
                   "v_down": servo.v_down.cpu().tolist()},
        "is": {"f_air_over_rated_hover": f_air.cpu().tolist(), "u_air_hover": u_air.cpu().tolist(),
               "b100": isg.b100.cpu().tolist(), "a_type": isg.a_type.cpu().tolist(),
               "seed_b_out": tcs.b_out.cpu().tolist(), "seed_p_out": tcs.p_out.cpu().tolist()},
        "first_jump_counts": (goal0 - out_start).cpu().tolist(),
        "gaps_start_in": (gaps0 / IN).cpu().tolist(), "gaps_N_in": (gaps_N / IN).cpu().tolist(),
        "gaps_hold_end_in": (gaps_H / IN).cpu().tolist(),
        "root_rise_N_in": ((zN - z0) / IN).cpu().tolist(),
        "d_roll_fw_N_deg": [-x for x in deg(rN - r0)], "d_pitch_fw_N_deg": [-x for x in deg(pN - p0)],
        "d_roll_fw_hold_end_deg": [-x for x in deg(rH - r0)], "d_pitch_fw_hold_end_deg": [-x for x in deg(pH - p0)],
        "stats_N": {k_: v.cpu().tolist() for k_, v in stats_N.items()},
        "plant_stop_N": stop_N.cpu().tolist(),
        "gate_share_N": (gate_on / n_steps_N).cpu().tolist(),
        "leg_gate_share_N": (leg_gate_on / n_steps_N).cpu().tolist(),
    }
    (out_dir / "res0.json").write_text(json.dumps(rec) + "\n")
    np.savez_compressed(out_dir / "res0_series.npz", **{k_: np.asarray(v) for k_, v in ser.items()})
    print(f"[SN3Z] wrote {out_dir / 'res0.json'}; N gap median {float(gaps_N.mean(1).median() / IN):.2f} in; "
          f"pauses {int(stats_N['pauses'].sum())}; clamps {int(stats_N['clamps'].sum())}; plant stops "
          f"{int(stop_N.sum())}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
