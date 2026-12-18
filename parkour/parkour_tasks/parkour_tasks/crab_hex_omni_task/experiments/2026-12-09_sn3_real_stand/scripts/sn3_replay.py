#!/usr/bin/env python3
"""sn3 step 4: SIM-MATCH section 2 -- replay the 12-07 scripted stand-up (RUN-SU) in the sim-real plant, open loop.

Start: table 23.5 in, tilted 2.6 deg (FL/FR end high, 0 roll: MEM-IMU:17), the robot's belly on it, the joints at RUN-SU's
``stand_zero`` hover counts (homes 0), legs hanging; after a settle the six floor pads go under the toes 1.0 in below each
toe (row 17's fit: toes ~1 in above their own floor at the hover). Then the six B2 increments of CLIMB-SU's goals (the
``plan_goal`` column of climb_increments.csv), each as one T line, with 12-07's L per joint and attempt (FLKL 150 from
up 1, FLHL 150 from up 5, RRHL 150 on up 6, 110 elsewhere), through the L1 lead servo (sn3_wrapper); the next increment
when every joint has stopped plus a 0.5-s hold. Then the downs (5..0) for the current-sense traces.

Per joint speeds = the robot's own (air: up 1; loaded: the median of ups 4-6), clamped into SIM-MATCH rows 5-6's ranges;
delays and coasts drawn (rows 8-9). The PLANT knobs inside their stated ranges form the grid (one env per cell x rep):
total mass (128-159.3 kg, row 2), the slop spring kv (4-8 kN/m, row 11), pin play (0-7 mm, leg slop). Each cell is
judged on section 2's rows (computed by sn3_replay_read.py from the json this writes).

    sn3 kit runner: python -B sn3_replay.py --out DIR [--reps 2] [--grid ...] --headless
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUNDLE = Path("/home/nickmagus/krabby/sn3-data/bundle")
CLIMB_CSV = BUNDLE / "derived" / "climb_increments.csv"
RUN_SU = "standdrive-standup-20261207-164438"
IN = 0.0254
#: RUN-SU stand_zero (SIM-MATCH row 18), out counts, joint order sn3_wrapper.JOINTS
HOVER = {"FLHL": 283, "FLKL": 198, "MLHL": 255, "MLKL": 205, "RLHL": 304, "RLKL": 224,
         "FRHL": 326, "FRKL": 224, "MRHL": 343, "MRKL": 246, "RRHL": 355, "RRKL": 255}
#: robot speeds (moves.csv RUN-SU): air = up 1 (L 110; FLKL L 150), loaded = median of ups 4-6 (sn3 CHARTER)
V_AIR = {"FLHL": 79.1, "FLKL": 120.0, "MLHL": 91.4, "MLKL": 95.7, "RLHL": 88.5, "RLKL": 75.6,
         "FRHL": 85.3, "FRKL": 96.0, "MRHL": 77.7, "MRKL": 101.6, "RRHL": 101.7, "RRKL": 84.0}
V_UP = {"FLHL": 21.4, "FLKL": 57.9, "MLHL": 82.3, "MLKL": 30.6, "RLHL": 32.0, "RLKL": 37.2,
        "FRHL": 34.4, "FRKL": 49.6, "MRHL": 44.3, "MRKL": 57.0, "RRHL": 25.4, "RRKL": 49.45}
MOVES_CSV = BUNDLE / "derived" / "moves.csv"


def robot_loaded_speeds():
    """{L: {joint: c/s}}: the robot's loaded rise speeds (moves.csv `speed`, RUN-SU ups 4-6) per joint at each L,
    median over that joint's moves at that L; a joint with no move at an L takes its other L's value (L1 has one loaded
    scale per joint, SIM-MATCH row 5)."""
    import statistics  # noqa: PLC0415

    by = {}
    for r in csv.DictReader(open(MOVES_CSV)):
        if r["run_id"] != RUN_SU or not r["label"].startswith("S climb up") or not r["speed"]:
            continue
        if int(r["label"].split()[-1]) < 4:
            continue
        by.setdefault((int(float(r["L"])), r["joint"]), []).append(float(r["speed"]))
    out = {110: {}, 150: {}}
    for j in V_UP:
        a = by.get((110, j))
        b = by.get((150, j))
        v110 = statistics.median(a) if a else (statistics.median(b) if b else V_UP[j])
        v150 = statistics.median(b) if b else v110
        out[110][j], out[150][j] = v110, v150
    return out


TABLE_IN = 23.5
TILT_FRONT_UP_DEG = 2.6
FLOOR_CLEAR_IN = 1.0
SETTLE_S = 0.8
HOLD_S = 0.5
UP_TIMEOUT_S = 10.0
DEFAULT_GRID = "mass=128,143.6,159.3;kv=4000,5000,6000,8000;play=0,3.5,7"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RUN_Q = "standdrive-20261207-095008"


def climb_plan(run=RUN_SU):
    """{(direction, level): {joint: (goal, L_last)}} for a run's B2 climb (climb_increments.csv). For RUN-Q also
    ('start', 0): each joint's start count of up 1 (the standing pose the climb began from)."""
    out = {}
    for r in csv.DictReader(open(CLIMB_CSV)):
        if r["run_id"] != run:
            continue
        out.setdefault((r["direction"], int(r["level"])), {})[r["joint"]] = (float(r["plan_goal"]), float(r["L"]))
        if run == RUN_Q and r["direction"] == "up" and int(r["level"]) == 1:
            out.setdefault(("start", 0), {})[r["joint"]] = (float(r["start"]), float(r["L"]))
    return out


def L_for(joint: str, direction: str, level: int) -> float:
    """12-07's L per joint and attempt, first attempt (SIM-MATCH section 2): FLKL 150 from up 1, FLHL 150 from up 5's
    retry, RRHL 150 on up 6's retry, 110 elsewhere. The sim has no record-level retry, so FLHL runs 150 from up 5 and
    RRHL on up 6 (where the robot's moves at those joints actually happened)."""
    if direction != "up":
        return 110.0
    if joint == "FLKL":
        return 150.0
    if joint == "FLHL" and level >= 5:
        return 150.0
    if joint == "RRHL" and level == 6:
        return 150.0
    return 110.0


def parse_grid(text: str) -> dict:
    g = {}
    for part in text.split(";"):
        k, v = part.split("=")
        g[k.strip()] = [float(x) for x in v.split(",")]
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--crn", action="store_true",
                    help="sn3r1: common random numbers -- every combo's env of rep r gets rep r's servo draws (delays, "
                         "coasts), so designs differ only by their keys (paired finite differences)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grid", default=DEFAULT_GRID)
    ap.add_argument("--no-downs", action="store_true")
    ap.add_argument("--run-q", action="store_true",
                    help="after RUN-SU's ups (no downs): park the table, go to RUN-Q's start pose, run RUN-Q's ups 1-5 "
                         "and downs 4-0 (SIM-MATCH section 2: 'the same check for RUN-Q's 0.85 in per up')")
    ap.add_argument("--clear", default="sens",
                    help="per-leg toe clearance designs (in, legs FL FR ML MR RL RR): 'sens' = base 1.0 + each leg "
                         "+1.0 + all +1.0; or a json list of 6-lists")
    ap.add_argument("--clear-base", type=float, default=FLOOR_CLEAR_IN)
    ap.add_argument("--a-type", default="1.0,1.0", help="sim-only IS gain a_type: hip,knee (SIM-MATCH row 20)")
    ap.add_argument("--combos", help="json file: a list of {kv, mass, play, clear: [6]} (overrides --grid / --clear)")
    o, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    KIT = _load(HERE / "sn3_kit.py", "sn3_kit")
    want = KIT.prepare_process_env()
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[SN3R] Kit up in {time.time() - t0:.1f}s", flush=True)
    try:
        return run(o, app_args, want, KIT)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[SN3R][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        app.close()


def run(o, app_args, want, KIT) -> int:  # noqa: C901 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import torch  # noqa: PLC0415

    roots = KIT.import_roots()
    print(f"[SN3R] import roots {roots}", flush=True)
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415

    W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
    CS = _load(HERE / "sn3_cs.py", "sn3_cs")
    ISM = _load(HERE / "sn3_is.py", "sn3_is")
    import numpy as np  # noqa: PLC0415
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = parse_grid(o.grid)
    keys = sorted(grid)
    cells = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    if o.clear == "sens":
        b = float(o.clear_base)
        designs = [[b] * 6] + [[b + (1.0 if j == i else 0.0) for j in range(6)] for i in range(6)] + [[b + 1.0] * 6]
    else:
        designs = [list(map(float, d)) for d in json.loads(o.clear)]
    combos = [(c, d) for c in cells for d in designs]
    if o.combos:
        lst = json.loads(Path(o.combos).read_text())
        combos = [({k: ([float(x) for x in v] if isinstance(v, list) else float(v)) for k, v in c.items() if k != "clear"},
                   [float(x) for x in c["clear"]]) for c in lst]
        cells = [c for c, _ in combos]
        designs = [d for _, d in combos]
    N = len(combos) * int(o.reps)
    env_cell = [dict(combos[i % len(combos)][0]) for i in range(N)]
    env_clear = [combos[i % len(combos)][1] for i in range(N)]
    for e in range(N):
        env_cell[e]["clear"] = env_clear[e]
    plan = climb_plan()
    downs = [] if (o.no_downs or o.run_q) else [("down", k) for k in (5, 4, 3, 2, 1, 0)]
    seq = [("up", k) for k in range(1, 7)] + downs
    plan_q = climb_plan(RUN_Q) if o.run_q else {}
    if o.run_q:
        seq += [("park", 0), ("Qstart", 0)] + [("Qup", k) for k in range(1, 6)] + [("Qdown", k) for k in (4, 3, 2, 1, 0)]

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
    print(f"[SN3R] N={N} cells={len(cells)} dt={dt} front={front} terrain={terr}", flush=True)

    # ------------------------------------------------------------------ per-env draws (the plant knobs of the cell)
    mass = torch.tensor([c["mass"] for c in env_cell], device=dev)
    def per_leg(key):   # a cell value is one number (all legs) or six (FL FR ML MR RL RR)
        return torch.tensor([(c[key] if isinstance(c[key], list) else [c[key]] * 6) for c in env_cell], device=dev)

    kv = per_leg("kv")
    play = per_leg("play")
    # sn3r1 (run-11 refit): optional per-cell homes, table rise and IMU zero; absent = the original replay exactly
    def per_leg_opt(key):
        if not any(key in c for c in env_cell):
            return torch.zeros(N, 6)
        return torch.tensor([(c.get(key, 0.0) if isinstance(c.get(key, 0.0), list) else [c.get(key, 0.0)] * 6)
                             for c in env_cell], device=dev)

    home_h_d, home_k_d = per_leg_opt("home_h"), per_leg_opt("home_k")
    rise_A = torch.tensor([float(c.get("table_rise_in", 0.0)) * IN for c in env_cell], device=dev)
    rise_on = bool((rise_A != 0).any())
    if any("imu_zero_deg" in c for c in env_cell):
        iz = torch.tensor([[float(x) for x in c.get("imu_zero_deg", [0.0, 0.0])] for c in env_cell], device=dev)
        tilt_p = TILT_FRONT_UP_DEG - iz[:, 1] * sc.front_sign     # reading pitch_fw = 2.6 x front_sign; true = reading - zero
        tilt_r = iz[:, 0] * sc.left_sign                          # reading roll_fw = 0
    else:
        tilt_p, tilt_r = torch.full((N,), TILT_FRONT_UP_DEG), torch.zeros(N)
    draws = {"kv": kv, "ratio": torch.ones(N, 6), "zeta_h": torch.full((N, 6), 0.5), "zeta_k": torch.full((N, 6), 0.5),
             "play_h": play, "play_k": play, "home_h": home_h_d, "home_k": home_k_d,
             "yaw": torch.full((N, 6), 27.0), "cam": sc.cam_angles(torch.zeros(N, 6))}
    hover = torch.tensor([HOVER[j] for j in W.JOINTS], device=dev, dtype=torch.float32).expand(N, 12).clone()
    jp = sc.physical_joints(hover, draws)
    KIT.START.update({
        "z_ground": sc.z_ground.clone(),
        "q_table": sc.table_quat(tilt_p, tilt_r),
        "top_rel": torch.full((N,), TABLE_IN * IN, device=dev),
        "joint_pos": jp,
        "body_mass": (mass - (KIT.PLANT_MASS_KG - KIT.BODY_MASS_KG)),
    })
    KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
    if o.crn:      # sn3r1: the wrapper's (N, ...) draws -> (reps, ...) indexed by each env's rep (combo-major layout)
        _real = torch
        _rep = torch.arange(N) // len(combos)

        class _CRN:
            def __getattr__(self, k):
                return getattr(_real, k)

            def _draw(self, fn, shape, **kw):
                shape = tuple(shape)
                if shape and shape[0] == N:
                    return fn((int(o.reps),) + shape[1:], **kw)[_rep]
                return fn(shape, **kw)

            def rand(self, shape, **kw):
                return self._draw(_real.rand, shape, **kw)

            def randn(self, shape, **kw):
                return self._draw(_real.randn, shape, **kw)

        W.torch = _CRN()
    servo = W.LeadServo(N, device=dev, seed=o.seed)
    hold_act = sc.env_action(hover)
    env.step(hold_act)                                   # every env resets into the start (sn3_start_event)
    KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
    sc.override_slop(torch.arange(N, device=dev), draws)
    servo.reset(slice(None), hover)
    v_air = torch.tensor([V_AIR[j] for j in W.JOINTS], device=dev)
    v_up = torch.tensor([V_UP[j] for j in W.JOINTS], device=dev)
    hip = W.IS_HIP.to(dev)
    rated = torch.where(hip, torch.full((12,), W.HIP_RATED_CPS, device=dev), torch.full((12,), W.KNEE_RATED_CPS, device=dev))
    air_lo = torch.where(hip, torch.full((12,), W.AIR_FRAC_L110[0], device=dev), torch.full((12,), W.AIR_FRAC_L110[0], device=dev))
    air_hi = torch.where(hip, torch.full((12,), W.AIR_FRAC_L110[1], device=dev), torch.full((12,), W.AIR_FRAC_L110[1], device=dev))
    fl_kl = W.JOINTS.index("FLKL")
    air_lo[fl_kl], air_hi[fl_kl] = W.AIR_FRAC_L150["knee"]
    up_lo = torch.where(hip, torch.full((12,), W.LOADED_UP_FRAC["hip"][0], device=dev), torch.full((12,), W.LOADED_UP_FRAC["knee"][0], device=dev))
    up_hi = torch.where(hip, torch.full((12,), W.LOADED_UP_FRAC["hip"][1], device=dev), torch.full((12,), W.LOADED_UP_FRAC["knee"][1], device=dev))
    v_air_c = torch.minimum(torch.maximum(v_air, air_lo * rated), air_hi * rated)
    v_up_c = torch.minimum(torch.maximum(v_up, up_lo * rated), up_hi * rated)
    rls = robot_loaded_speeds()
    v_up_L = {L: torch.minimum(torch.maximum(torch.tensor([rls[L][j] for j in W.JOINTS], device=dev), up_lo * rated),
                               up_hi * rated) for L in (110, 150)}
    dn_mid = torch.where(hip, torch.full((12,), sum(W.LOADED_DOWN_FRAC["hip"]) / 2, device=dev),
                         torch.full((12,), sum(W.LOADED_DOWN_FRAC["knee"]) / 2, device=dev)) * rated
    servo.set_params(slice(None), v_air=v_air_c.expand(N, 12), v_up=v_up_c.expand(N, 12), v_down=dn_mid.expand(N, 12))
    speeds = {"v_air": dict(zip(W.JOINTS, v_air_c.tolist())),
              "v_up_by_L": {str(L): dict(zip(W.JOINTS, v.tolist())) for L, v in v_up_L.items()},
              "robot_loaded_speeds": {str(k): v for k, v in rls.items()},
              "v_down": dict(zip(W.JOINTS, dn_mid.tolist()))}

    # checks right after the reset
    enc_err = None
    m_total = mass
    a_type = tuple(float(x) for x in o.a_type.split(","))
    isg = ISM.ISGenerator(N, dev, seed=o.seed + 7)
    isg.draw(torch.arange(N, device=dev), nominal=True, a_type=a_type)
    tcs = ISM.TorchCS(N, dev)
    t_sim = [0.0]
    inc_id = [-1]
    cs_rec = {k: [] for k in ("t", "inc", "fired", "value", "gate", "c", "u", "f_over", "driven", "pwm", "dir", "is_")}

    # sn3r1: the hydraulic table (load-driven kinematic rise; only when a cell sets table_rise_in)
    rise_z0 = sc.table.data.root_pos_w.clone()
    rise_bf = torch.ones(N, device=dev)

    def table_rise():
        bf = (1.0 - sc.foot_force().sum(dim=1) / (m_total * 9.81)).clamp(0.0, 1.0)
        rise_bf.copy_(rise_bf + (bf - rise_bf) * (1.0 - math.exp(-dt / 0.3)))
        pos = rise_z0.clone()
        pos[:, 2] = pos[:, 2] + rise_A * (1.0 - rise_bf)
        sc.table.write_root_pose_to_sim(torch.cat([pos, sc.table.data.root_quat_w], dim=-1))

    def tick(goal_line=None, cs=None):
        lf = sc.load_frac(m_total)
        if goal_line is not None:
            g, em = goal_line
            servo.set_goals(g, em, (lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED))
        out = servo.step(dt, lf)
        env.step(sc.env_action(out))
        if rise_on:
            table_rise()
        t_sim[0] += dt
        drv = servo.driven()
        f_over = sc.force_along_over_rated(servo.dir)
        tt = torch.full((N,), t_sim[0], device=dev)
        fired, is_, pwm_fw, en = isg.step(tt, dt, servo.pwm, servo.dir, drv, f_over)
        tcs.update(fired, tt, is_, pwm_fw, en)
        if inc_id[0] >= 0:
            cs_rec["t"].append(t_sim[0])
            cs_rec["inc"].append(inc_id[0])
            cs_rec["fired"].append(fired.cpu().numpy())
            cs_rec["value"].append(tcs.value.cpu().numpy().astype(np.float32))
            cs_rec["gate"].append(tcs.gate.cpu().numpy().astype(np.float32))
            cs_rec["c"].append(tcs.c.cpu().numpy().astype(np.float32))
            cs_rec["u"].append(tcs.u.cpu().numpy().astype(np.float32))
            cs_rec["f_over"].append(f_over.cpu().numpy().astype(np.float32))
            cs_rec["driven"].append(drv.cpu().numpy())
            cs_rec["pwm"].append(servo.pwm.cpu().numpy().astype(np.float32))
            cs_rec["dir"].append(servo.dir.cpu().numpy().astype(np.int8))
            cs_rec["is_"].append(is_.cpu().numpy().astype(np.float32))
        if cs is not None:
            cs(out)
        return lf

    # ------------------------------------------------------------------ settle, then the floors
    for _ in range(int(round(SETTLE_S / dt))):
        tick()
    enc_h = getattr(sc.term, "hip_rod_angle", None)
    enc_k = getattr(sc.term, "knee_rod_angle", None)
    ang = maps.angles_left(servo.out).to(dev)
    if enc_h is not None:
        enc_err = {"hip_deg_absmax": float((enc_h - ang[:, :6]).abs().max() * 180 / math.pi),
                   "knee_deg_absmax": float((enc_k * sc.knee_sign - ang[:, 6:]).abs().max() * 180 / math.pi)}
    toe0 = sc.toe_bottom_z()
    floors = toe0 - torch.tensor(env_clear, device=dev) * IN
    sc.place_pads(torch.arange(N, device=dev), floors)
    belly0 = sc.corner_gaps()
    r0, p0 = sc.roll_pitch()
    floors_rel = (floors - sc.z_ground[:, None])
    print(f"[SN3R] settled: encoder check {enc_err}; floors rel ground (in) env0 "
          f"{[round(x / IN, 2) for x in floors_rel[0].tolist()]}; belly gaps env0 {belly0[0].tolist()}", flush=True)
    for _ in range(int(round(0.3 / dt))):
        tick()

    # current sense: the robot-side function on the sim's drive (IS generated later; here the drive record only)
    rec_steps = {"t": [], "gap_mean": [], "roll": [], "pitch": [], "lf": [], "out": [], "pwm": [], "driven": []}
    t_now = [0.0]

    def log_tick(out):
        t_now[0] += dt
        if int(round(t_now[0] / dt)) % 5 == 0:
            g = sc.corner_gaps().mean(dim=1)
            r, p = sc.roll_pitch()
            rec_steps["t"].append(round(t_now[0], 3))
            rec_steps["gap_mean"].append([round(x, 5) for x in g.tolist()])
            rec_steps["roll"].append([round(x, 5) for x in r.tolist()])
            rec_steps["pitch"].append([round(x, 5) for x in p.tolist()])
            rec_steps["lf"].append([[round(v, 3) for v in row] for row in sc.load_frac(m_total).tolist()])
            rec_steps["out"].append([[round(v, 2) for v in row] for row in out.tolist()])
            rec_steps["pwm"].append([[round(v, 1) for v in row] for row in servo.pwm.tolist()])
            rec_steps["driven"].append(servo.driven().long().tolist())

    per_inc = []
    for k_inc, (direction, level) in enumerate(seq):
        inc_id[0] = k_inc
        if direction == "park":                       # RUN-Q stands belly-free: take the table away, settle 1 s
            tq = sc.table.data.root_quat_w.clone()
            tp = sc.table.data.root_pos_w.clone()
            tp[:, 2] = KIT.PARK_Z
            sc.table.write_root_pose_to_sim(torch.cat([tp, tq], dim=-1))
            for _ in range(int(round(1.0 / dt))):
                tick(cs=log_tick)
            continue
        if direction.startswith("Q"):
            key = {"Qstart": ("start", 0), "Qup": ("up", level), "Qdown": ("down", level)}[direction]
            goals_d = plan_q[key]
            L = torch.tensor([goals_d[j][1] for j in W.JOINTS], device=dev).expand(N, 12).clone()
        else:
            goals_d = plan[(direction, level)]
            L = torch.tensor([L_for(j, direction, level) for j in W.JOINTS], device=dev).expand(N, 12).clone()
        goal = torch.tensor([goals_d[j][0] for j in W.JOINTS], device=dev).expand(N, 12).clone()
        v_up_now = torch.where(L >= 150, v_up_L[150].expand(N, 12), v_up_L[110].expand(N, 12))
        servo.set_params(slice(None), L=L, v_up=v_up_now)
        s0 = {k: v.clone() for k, v in servo.stats.items()}
        t_on = torch.zeros((N, 12), device=dev)
        lf_at_start = sc.load_frac(m_total).clone()
        tick((goal, torch.ones(N, dtype=torch.bool, device=dev)), cs=log_tick)
        t_inc = dt
        while t_inc < UP_TIMEOUT_S:
            busy = (servo.state != W.IDLE)
            t_on += ((servo.state == W.WAIT) | (servo.state == W.MOVE)).float() * dt
            if not bool(busy.any()):
                break
            tick(cs=log_tick)
            t_inc += dt
        for _ in range(int(round(HOLD_S / dt))):
            tick(cs=log_tick)
        gaps = sc.corner_gaps()
        r, p = sc.roll_pitch()
        d = {k: (servo.stats[k] - s0[k]) for k in s0}
        per_inc.append({
            "direction": direction, "level": level, "seconds": round(t_inc, 3),
            "busy_at_timeout": (servo.state != W.IDLE).sum(dim=1).tolist(),
            "gap_mean_in": (gaps.mean(dim=1) / IN).tolist(),
            "gaps_in": (gaps / IN).tolist(), "corner_labels": sc.corner_labels,
            "root_z_rel_ground_in": ((sc.robot.data.root_pos_w[:, 2] - sc.z_ground) / IN).tolist(),
            "d_roll_deg": ((r - r0) * 180 / math.pi).tolist(),
            "d_pitch_deg": ((p - p0) * 180 / math.pi).tolist(),
            "t_on_s": t_on.tolist(),
            "skips": d["skips"].tolist(),
            "starts": d["starts"].tolist(),
            "pauses": d["pauses"].tolist(),
            "redrives": d["redrives"].tolist(),
            "clamps": d["clamps"].tolist(),
            "end_minus_goal": (servo.out - servo.goal).tolist(),
            "lf_at_start": lf_at_start.tolist(),
            "lf_end": sc.load_frac(m_total).tolist(),
        })
        print(f"[SN3R] {direction} {level}: {t_inc:.2f}s gap mean (in) env0..3 "
              f"{[round(x / IN, 3) for x in gaps.mean(dim=1)[:4].tolist()]} median "
              f"{float(gaps.mean(dim=1).median() / IN):.3f}; pauses {int(d['pauses'].sum())} skips {int(d['skips'].sum())}",
              flush=True)

    rec = {
        "schema": "sn3-replay-v0", "what": "SIM-MATCH section 2 replay of RUN-SU (open loop)",
        "env_vars": want, "import_roots": roots, "compose_notes": notes, "front": front, "terrain": terr,
        "dt": dt, "N": N, "cells": cells, "env_cell": env_cell, "reps": o.reps, "seed": o.seed,
        "joints": list(W.JOINTS), "speeds": speeds, "hover": HOVER, "table_in": TABLE_IN,
        "tilt_front_up_deg": TILT_FRONT_UP_DEG, "clear_designs_in": designs, "env_clear_in": env_clear,
        "corner_labels": sc.corner_labels,
        "encoder_check": enc_err, "floors_rel_ground_in": (floors_rel / IN).tolist(),
        "toe0_rel_ground_in": ((toe0 - sc.z_ground[:, None]) / IN).tolist(),
        "belly0_gaps_in": (belly0 / IN).tolist(), "roll0_deg": (r0 * 180 / math.pi).tolist(),
        "pitch0_deg": (p0 * 180 / math.pi).tolist(),
        "joint_names": sc.joint_names, "action_joint_names": sc.action_joint_names,
        "realized_mass_kg": mass.tolist(),
        "slop_realized": {"k_hip": sc.slop.k[0].tolist(), "k_knee": sc.slop.k[1].tolist(),
                          "band_hip": sc.slop.band[0].tolist(), "band_knee": sc.slop.band[1].tolist(),
                          "dL_hip": sc.slop.dL[0].tolist(), "dL_knee": sc.slop.dL[1].tolist()},
        "increments": per_inc, "series": rec_steps,
    }
    rec["cs"] = {"seq": [list(x) for x in seq], "a_type": list(a_type), "npz": "cs_series.npz",
                 "is_nominal_b100": isg.b100[0].tolist(), "joints": list(ISM.JOINTS)}
    np.savez_compressed(out_dir / "cs_series.npz", **{k: np.asarray(v) for k, v in cs_rec.items()})
    (out_dir / "replay.json").write_text(json.dumps(rec) + "\n")
    print(f"[SN3R] wrote {out_dir / 'replay.json'}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
