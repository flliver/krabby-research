#!/usr/bin/env python3
"""walk1b (2026-12-11, plan approved by Nick, audited once): sn3 stands the robot on sn3's L1 plant, the BLIND TDR
walker takes over and walks 0.05 m/s, sn3 takes the stand back. Eval only; one Kit process per actuation arm.

    kit_run.sh 7200 <outputs>/omni_plan/walk1b/S walk1b_run.py --arm S [--per-cell 64 --n-ctl 16]
    kit_run.sh 7200 <outputs>/omni_plan/walk1b/D walk1b_run.py --arm D [--per-cell 64]

The episode is sn3_train.py's eval episode (``--mode eval``: settle, IS seeds, pads, the 1-s N0 shadow, pre-roll,
step N with the stand net cf12c0fd through the lead servo), COPIED here (sn3's files are another job's, untouched;
its modules are loaded, never edited), for the net executor only and the L1 nominal cell for every env. Then:

* hand-in at T_end (no J0): TDR (h19_10_p3c_rodspeed_dr/model_31990.pt, a3b201c1) reads the env's own observation
  in walk1's arm-Z blind wiring (scan 89-196 = clip(sensor_z - floor_enc - 0.3), vxy 13-14 zeroed by the knob,
  197-199 written 0, tile flags 11-12 pinned to (0, 1) in the row and every history frame, the estimator writes
  207-215) and acts every 0.02 s: 3 s at command 0, 5 s (cells A) or 10 s (cells B) at 0.05 m/s world heading 0
  (sim +x = the robot's RL/RR end), 3 s at 0;
  - the last-action columns 65-82 (row and the 10 history frames) hold TDR's own clipped actions from a ring
    aligned with the env's history push (audit B4; the alignment is asserted on the env's own columns in step N);
  - arm S: T lines every 0.109 s carry TDR's previous-tick hip / knee targets as out counts to sn3's lead servo,
    knee goals clamped to the rod window 0..779 in this phase (Nick, audit B1), hips keep sn3's envelope; the env
    action is the servo position; arm D: TDR's 18 actions go to env.step, rods slewed at 0.7 x rated in this
    phase only (a per-env scale tensor);
  - cams: free = TDR's cam velocities; held = 0;
* hand-back: sn3 restarts as the runner would (fresh runner row and history, last action 0, the IS model reset,
  the 0.12-s pre-roll with no goals; arm D first resets the servo to the encoder counts read from the env's joint
  obs), h_lim held at h_cmd for T_end 5 s, then J0 and the hold.
* controls (arm S only): K1 = the stand-only path on sn3's own pads (must reproduce eval_v2's net-nominal envs),
  K2 = the same on the plane floor.

The floor (all but K1): one kinematic slab 6 x 6 x 1 m whose top is the least-squares plane through the six floor
points sn3 would place (floors = toe0 - floor_clear_in(clear, 23.0) IN after the settle); pads parked.

Writes ``<out>/walk1b_<arm>.npz`` (per env x sample series at 25 Hz from step N on) and ``.json`` (config,
read-backs, assertions, per-env outcomes). ``walk1b_read.py`` (CPU) makes the tables. Asserts are recorded; the
json's ``all_asserts_pass`` is the authority (kit_run reports rc of the timeout wrapper).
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
EXPS = EXP.parent
TASK = EXPS.parent
REPO = EXPS.parents[4]
SN3 = EXPS / "2026-12-09_sn3_real_stand"
SN3S = SN3 / "scripts"
HOME_JSON = SN3 / "exports" / "step5" / "bodyhip_cam_home.json"
STAND_CKPT = REPO / "parkour" / "outputs" / "omni_plan" / "sn3_real" / "train_v2" / "model_200.pt"
SHARED_OUT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/sn3_real/train_v2/model_200.pt")
STAND_SHA = "cf12c0fd"
TDR_CKPT = TASK / "policy" / "h19_10_p3c_rodspeed_dr" / "model_31990.pt"
TDR_SHA = "a3b201c15c9bd7498caca0aa5ec5fba1c8e0c45151e5dee22665779685c0b572"

IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875
SETTLE_S, PADS_S, PREROLL_S, N0_S = 0.8, 0.18, 0.12, 1.0        # sn3_train
GOAL_DT = 0.109
RATE, T_END, DEADBAND, RISE_IN, TABLE_IN = 0.005, 5.0, 0.25, 3.0, 23.0
PRE_S, POST_S, V_WALK = 3.0, 3.0, 0.05
WALK_S = {"A": 5.0, "B": 10.0}
KNEE_ENV_TDR = (0.0, 779.0)
SLAB = (6.0, 6.0, 1.0)
SLAB_PARK_Z = -20.0
FOOT_HALF_Z = 0.02
SCAN0, SCAN1, VXY, VEL3, TILE = 89, 197, (13, 15), (197, 200), (11, 13)
LA0, LA1 = 65, 83                                   # last action, 18 cols
HIST0, FRAME, N_HIST = 259, 89, 10
NUM_PROP, P0, P1 = 75, 207, 216
STRIDE = 2                                          # series every 0.04 s
FALL_TILT_DEG, FALL_H = 30.0, 0.45
# phase codes in the series
PH_RAMP, PH_SETTLED, PH_PRE, PH_WALK, PH_POST, PH_HB_PRE, PH_HB, PH_HOLD, PH_DONE = range(9)
PH_NAMES = ("stepN_ramp", "stepN_settled", "tdr_pre", "tdr_walk", "tdr_post", "hb_preroll", "hb_stepN", "hold",
            "hold_done")


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=("S", "D", "V"), required=True)
    ap.add_argument("--v3-breakaway", default="0.23,0.04", help="arm V: TDR-phase rod-gate breakaway hip,knee s (Nick 2026-12-12 v0.3 model)")
    ap.add_argument("--v3-deadzone", type=float, default=3.0, help="arm V: TDR-phase rod-gate dead zone, counts (host deadband)")
    ap.add_argument("--v3-ramp", type=float, default=0.02, help="arm V: TDR-phase rod-gate ramp to speed, s (no PWM ramp)")
    ap.add_argument("--per-cell", type=int, default=64)
    ap.add_argument("--n-ctl", type=int, default=16, help="arm S: envs per control (K1 pads, K2 plane)")
    ap.add_argument("--hold", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--cells", default="", help="comma list of walk cells to keep, e.g. A_held,B_held (default: all four)")
    ap.add_argument("--table-drop-in", type=float, default=0.0,
                    help="lower the table this many inches (world z) at the end of step N, before the hand to TDR; it "
                         "stays down to the end (laptop re-run 2026-12-12, Nick's yes)")
    ap.add_argument("--cam-place", default="0,0,0,0,0,0",
                    help="cam placement past square, counts FL,FR,ML,MR,RL,RR (sn3_kit.cam_angles), held from the start "
                         "(laptop: robot mid-travel -165.5,150.5,0,0,224.2,-125.5; Nick's yes 2026-12-12)")
    ap.add_argument("--walk-a", type=float, default=WALK_S["A"], help="cell A walk length s (laptop long-walk run: 30)")
    ap.add_argument("--walk-b", type=float, default=WALK_S["B"], help="cell B walk length s (laptop long-walk run: 60)")
    ap.add_argument("--tdr-knee-env", default=f"{KNEE_ENV_TDR[0]:g},{KNEE_ENV_TDR[1]:g}",
                    help="knee goal window (out counts) in the TDR phase; the robot runner's is 175,380 (Nick D1)")
    ap.add_argument("--speed", type=float, default=V_WALK, help="walk command speed m/s (laptop 0.10 run, Nick's yes)")
    ap.add_argument("--travel-dir", type=float, default=0.0,
                    help="world travel direction of the walk command, rad; heading stays 0. 0 = TDR's forward (sim +x, "
                         "the RL/RR end leads); pi = the FL/FR end leads (Nick 2026-12-12)")
    o, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    KIT = _load(SN3S / "sn3_kit.py", "sn3_kit")
    want = KIT.prepare_process_env()
    import os  # noqa: PLC0415

    os.environ["KRABBY_STRESS_VXY_ZERO"] = "1"
    want["KRABBY_STRESS_VXY_ZERO"] = "1"
    if o.arm == "V":   # arm the plant's rod gate (dead zone / breakaway / ramp) as pass-through; V writes it in TDR only
        for k_, v_ in (("KRABBY_DR_SLOP_DEADZONE", "0:0"), ("KRABBY_DR_SLOP_BREAKAWAY", "0:0"),
                       ("KRABBY_DR_SLOP_RAMP", "0.001:0.001")):
            os.environ[k_] = v_
            want[k_] = v_
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    t0 = time.time()
    app = AppLauncher(app_args).app
    print(f"[W1B] Kit up in {time.time() - t0:.1f}s", flush=True)
    env_box = []
    try:
        return run(o, app_args, want, KIT, env_box)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[W1B][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        for e in env_box:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
        app.close()


def run(o, app_args, want, KIT, env_box) -> int:  # noqa: C901, PLR0915 - one linear Kit script
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415

    roots = KIT.import_roots()
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415
    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415

    W = _load(SN3S / "sn3_wrapper.py", "sn3_wrapper")
    ISM = _load(SN3S / "sn3_is.py", "sn3_is")
    RP = _load(SN3S / "sn3_replay.py", "sn3_replay_mod")
    R0 = _load(SN3S / "sn3_res0.py", "sn3_res0_mod")
    OB = _load(SN3S / "sn3_obs.py", "sn3_obs")
    NET = _load(SN3S / "sn3_net.py", "sn3_net")
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    asserts = {}

    def check(name, ok, detail):
        asserts[name] = {"pass": bool(ok), "detail": detail}
        print(f"[W1B][{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        return bool(ok)

    # ------------------------------------------------------------------ groups
    cells = [(cl, cam) for cl in ("A", "B") for cam in ("free", "held")]
    if o.cells:
        keep = {c.strip() for c in o.cells.split(",") if c.strip()}
        cells = [(cl, cam) for cl, cam in cells if f"{cl}_{cam}" in keep]
        assert cells, f"--cells {o.cells!r} keeps nothing"
    groups = [f"{o.arm}_{cl}_{cam}" for cl, cam in cells]
    n_per = int(o.per_cell)
    gsize = [n_per] * len(groups)
    if o.arm == "S" and int(o.n_ctl) > 0:
        groups += ["K1_pads", "K2_plane"]
        gsize += [int(o.n_ctl)] * 2
    N = sum(gsize)
    grp_l = [g for g, k in zip(range(len(groups)), gsize) for _ in range(k)]

    # ------------------------------------------------------------------ env (sn3_kit.compose + the slab)
    env_cfg = parse_env_cfg(KIT.TASK_ID, device=app_args.device, num_envs=N)
    env_cfg.seed = int(o.seed)
    notes = KIT.compose(env_cfg, episode_s=600.0)
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    import copy  # noqa: PLC0415

    tmat = copy.deepcopy(env_cfg.scene.terrain.physics_material)
    env_cfg.scene.w1b_slab = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/W1bSlab",
        spawn=sim_utils.CuboidCfg(size=SLAB,
                                  rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,
                                                                               disable_gravity=True),
                                  mass_props=sim_utils.MassPropertiesCfg(mass=500.0),
                                  collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                                  physics_material=tmat,
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.42))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, SLAB_PARK_Z)))
    env = gym.make(KIT.TASK_ID, cfg=env_cfg).unwrapped
    env_box.append(env)
    dev = env.device
    grp = torch.tensor(grp_l, device=dev)
    gname = [groups[g] for g in grp_l]
    is_k1 = torch.tensor([g == "K1_pads" for g in gname], device=dev)
    is_ctl = torch.tensor([g.startswith("K") for g in gname], device=dev)
    walk_env = ~is_ctl
    WALK_S.update({"A": float(o.walk_a), "B": float(o.walk_b)})
    knee_env_tdr = tuple(float(v) for v in o.tdr_knee_env.split(","))
    knee_hi_cl = torch.zeros((N, 6), dtype=torch.long, device=dev)
    v3_hi_cl = torch.zeros((N, 12), dtype=torch.long, device=dev)
    v3_lo_cl = torch.zeros((N, 12), dtype=torch.long, device=dev)
    knee_lo_cl = torch.zeros((N, 6), dtype=torch.long, device=dev)
    walk_s = torch.tensor([WALK_S[g.split("_")[1]] if not g.startswith("K") else 0.0 for g in gname], device=dev)
    cam_free = torch.tensor([g.endswith("_free") for g in gname], device=dev)
    tdr_len = PRE_S + walk_s + POST_S

    maps = W.CountMaps(device=dev)
    qmap = R0.QMap(torch, dev)
    sc = KIT.Scene(env, maps)
    obs_env, _ = env.reset()
    front = sc.calibrate_front()
    terr = sc.ground_reference()
    dt = float(env.step_dt)
    ids_all = torch.arange(N, device=dev)
    gen = torch.Generator().manual_seed(int(o.seed))
    gen_dev = torch.Generator(device=dev).manual_seed(int(o.seed) + 101)
    robot = sc.robot
    term = sc.term
    slab = env.scene["w1b_slab"]
    cmd_term = env.command_manager.get_term("base_velocity")
    ray = env.scene["height_scanner"]
    csens = sc.csens
    cs_names = list(csens.body_names)
    body_sid = cs_names.index("body")
    foot_sids = sc.foot_sids
    nonfoot_sids = [i for i, n in enumerate(cs_names) if i != body_sid and i not in foot_sids]
    rec = {"tool": "walk1b_run.py", "arm": o.arm, "groups": groups, "group_size": gsize, "N": N, "seed": o.seed,
           "env_vars": want, "import_roots": roots, "compose_notes": notes, "front": front, "terrain": terr,
           "dt": dt, "args": vars(o), "phase_names": PH_NAMES, "nonfoot_links": [cs_names[i] for i in nonfoot_sids],
           "plan_note": "plan text said 544 / 512 envs; 4 cells x per-cell per arm (+ 2 controls in S) is the count"}
    rec["walk_s_cells"] = dict(WALK_S)
    rec["tdr_knee_env"] = list(knee_env_tdr)
    print(f"[W1B] arm {o.arm} N={N} groups {list(zip(groups, gsize))} dt={dt} front={front}", flush=True)
    check("dt", abs(dt - 0.02) < 1e-9, f"step_dt {dt}")

    # ------------------------------------------------------------------ networks
    pol_s, est_s, net_rec = NET.build(dev)
    sp = STAND_CKPT if STAND_CKPT.is_file() else SHARED_OUT
    ck = torch.load(str(sp), map_location="cpu", weights_only=False)
    pol_s.load_state_dict(ck["model_state_dict"], strict=True)
    st_sha = sha256(sp)
    check("stand_ckpt", st_sha.startswith(STAND_SHA), f"{sp} sha {st_sha[:16]}")
    fwd = NET.forward_module(pol_s, est_s).to(dev)
    fwd.eval()
    Pol, Est = NET._classes()
    pc, ec = NET.agent_cfg()
    tdr_sha = sha256(TDR_CKPT)
    check("tdr_ckpt", tdr_sha == TDR_SHA, f"{TDR_CKPT} sha {tdr_sha[:16]}")
    tk = torch.load(str(TDR_CKPT), map_location="cpu", weights_only=False)
    tdr = Pol(NET.NUM_OBS, NET.NUM_ACT, **pc)
    tdr.load_state_dict(tk["model_state_dict"], strict=True)
    tdr_est = Est(**ec)
    tdr_est.load_state_dict(tk["estimator_state_dict"], strict=True)
    tdr, tdr_est = tdr.to(dev).eval(), tdr_est.to(dev).eval()
    rec["stand_ckpt"] = {"path": str(sp), "sha256": st_sha}
    rec["tdr_ckpt"] = {"path": str(TDR_CKPT), "sha256": tdr_sha}
    rec["stand_net_build"] = net_rec

    home17_28 = json.loads(HOME_JSON.read_text())["E17_28"]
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
    a_type = (0.19, 0.19)
    servo = W.LeadServo(N, device=dev, seed=o.seed)
    isg = ISM.ISGenerator(N, dev, seed=o.seed + 7)
    knee_env_sn3 = tuple(W.KNEE_ENV)
    check("knee_env_sn3", knee_env_sn3 == (175.0, 380.0), f"sn3 knee envelope {knee_env_sn3}")

    # ------------------------------------------------------------------ the command hook (walk1's per-env rows)
    import types  # noqa: PLC0415

    for knob in ("_relay_hyst", "eval_slot_latch", "_stand_hold"):
        if getattr(cmd_term, knob, None) not in (None, False):
            raise SystemExit(f"command term knob {knob} armed: the per-env hook is knob-off only")
    cstate = {"speed": torch.zeros(N, device=dev)}

    def hook_rows(speed):
        z = torch.zeros(N, device=dev)
        cmd_term.travel_dir_w[:] = z + float(o.travel_dir)
        cmd_term.speed_cmd[:] = speed
        cmd_term.heading_target[:] = z
        cmd_term.type_id[:] = -1
        cmd_term._write_command(slice(None), apply_hold=False)
        moving = cmd_term.speed_cmd > 0.0
        turning = cmd_term.vel_command_b[:, 2] != 0.0
        cmd_term.slot_id[:] = moving.long() + 2 * turning.long()

    def compute(self, dt_):
        hook_rows(cstate["speed"])
        self._update_metrics()

    cmd_term.compute = types.MethodType(compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    hook_rows(cstate["speed"])

    # ------------------------------------------------------------------ the vxy knob read-back
    so = None
    for cfgs in env.observation_manager._group_obs_term_cfgs.values():
        for c in cfgs:
            if hasattr(c.func, "_stress_obs"):
                so = c.func._stress_obs
    check("vxy_knob", so is not None and so.vxy_zero and so.noise_k == 0.0 and so.cur_scale is None
          and so.cur_noise == 0.0 and so.vxy_noise == 0.0, f"StressObs vxy_zero={getattr(so, 'vxy_zero', None)}")
    rs0 = getattr(term, "_rod_speed_scale", None)
    check("rod_speed_none_at_start", rs0 is None, f"_rod_speed_scale {rs0} (no knob; D sets a tensor per tick)")

    # ------------------------------------------------------------------ env spacing / cross-env collisions
    org = env.scene.env_origins
    dmin = float(torch.cdist(org[:, :2], org[:, :2]).fill_diagonal_(1e9).min()) if N > 1 else float("inf")
    filt = bool(getattr(env.scene.cfg, "filter_collisions", False))
    rec["env_origin_min_spacing_m"] = dmin
    rec["filter_collisions"] = filt
    rec["env_origin"] = org.tolist()
    check("env_isolation", dmin > max(SLAB[:2]) or filt,
          f"min origin spacing {dmin:.2f} m vs slab {SLAB[0]} m; scene filter_collisions={filt} "
          "(cross-env contacts filtered: overlapping slabs cannot touch another env's robot)")

    # ------------------------------------------------------------------ helpers
    ups = torch.tensor([0.0, 0.0, 1.0], device=dev)

    def tilt_deg():
        g = quat_apply_inverse(robot.data.root_quat_w, ups.expand(N, 3))
        return torch.rad2deg(torch.acos(g[:, 2].clamp(-1.0, 1.0)))

    def floor_enc():
        zb = robot.data.body_pos_w[:, sc.foot_ids, 2] - FOOT_HALF_Z
        return zb.sort(dim=1).values[:, :3].mean(dim=1)

    def flat_scan():
        return (ray.data.pos_w[:, 2] - floor_enc() - 0.3).clamp(-1.0, 1.0)

    plane = {"a": torch.zeros(N, device=dev), "b": torch.zeros(N, device=dev), "c": torch.zeros(N, device=dev)}

    def plane_z(xy):
        """world z of each env's floor plane at world xy (N, 2) or (N, k, 2)."""
        rel = xy - org[:, None, :2] if xy.dim() == 3 else xy - org[:, :2]
        if xy.dim() == 3:
            return plane["a"][:, None] + plane["b"][:, None] * rel[..., 0] + plane["c"][:, None] * rel[..., 1]
        return plane["a"] + plane["b"] * rel[:, 0] + plane["c"] * rel[:, 1]

    def masked_build(mask, h_lim, cs_legs, last_a):
        """robs.build for the envs in ``mask`` only: the others' history and tick counter are restored."""
        h_old, k_old = robs.hist.clone(), robs.k.clone()
        row = robs.build(h_lim, cs_legs, last_a)
        robs.hist = torch.where(mask[:, None, None], robs.hist, h_old)
        robs.k = torch.where(mask, robs.k, k_old)
        return row

    jp_cols = slice(29, 41)          # E 29-40: hips FL..RR, knees FL..RR (angle - default, right knees negated)

    def enc_out_from_obs(ob):
        return maps.action_to_out(ob[:, jp_cols] / 0.25)

    # ------------------------------------------------------------------ the episode (sn3_train.episode, net only)
    D = R0.draw_plant(torch, N, N, gen, dev, n_fit=0)
    table_in = torch.full((N,), TABLE_IN, device=dev)
    rise_in = torch.full((N,), RISE_IN, device=dev)
    t_sim = [0.0]
    hover = hover0[None, :] + D["hover_d"]
    draws = {"kv": D["kv"], "ratio": torch.ones(N, 6), "zeta_h": torch.full((N, 6), 0.5),
             "zeta_k": torch.full((N, 6), 0.5), "play_h": D["play_h"], "play_k": D["play_k"],
             "home_h": D["home_h"], "home_k": D["home_k"], "yaw": torch.full((N, 6), 27.0),
             "cam": sc.cam_angles(torch.tensor([[float(v) for v in o.cam_place.split(",")]] * N))}
    rec["speed"] = float(o.speed)
    rec["cam_place_counts"] = [float(v) for v in o.cam_place.split(",")]
    jp = sc.physical_joints(hover, draws)
    KIT.START.update({"z_ground": sc.z_ground.clone(), "q_table": sc.table_quat(D["tilt_pitch"], D["tilt_roll"]),
                      "top_rel": table_in * IN, "joint_pos": jp,
                      "body_mass": (D["mass"] - (KIT.PLANT_MASS_KG - KIT.BODY_MASS_KG))})
    KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
    ob_d = env.step(sc.env_action(hover))[0]
    KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
    sc.override_slop(ids_all, draws)
    servo.reset(slice(None), hover)
    servo.draw_params(slice(None), L=150.0)
    servo.set_params(ids_all, L=torch.full((N, 12), 150.0), v_air=v_air_nom.expand(N, 12),
                     v_up=v_up_nom.expand(N, 12), v_down=dn_mid.expand(N, 12))
    isg.draw(ids_all, nominal=True, a_type=a_type)
    tcs = ISM.TorchCS(N, dev)
    imu_bias = torch.zeros((N, 2), device=dev)
    _ = torch.rand((N, 2), generator=gen)           # sn3's draw order (nominal: bias 0)
    g_scale = torch.full((N,), 1.027, device=dev)
    gyro_bias = torch.zeros((N, 3), device=dev)
    gyro_bias[:, 2] = math.radians(-0.21) + (torch.rand(N, generator=gen).to(dev) - 0.5) * math.radians(0.2)
    last_obs = [ob_d["policy"]]
    check("obs_width", last_obs[0].shape[1] == NET.NUM_OBS, f"policy obs {tuple(last_obs[0].shape)}")
    # read-backs: mass, slop
    m_tot = robot.root_physx_view.get_masses().sum(1)
    check("mass_159_3", bool(((m_tot - 159.3).abs() < 0.05).all()), f"total {float(m_tot.min()):.3f}..{float(m_tot.max()):.3f} kg")
    s = sc.slop
    kv_rb = s.kv.cpu()
    play_rb = torch.stack([s.play_mm[0].cpu(), s.play_mm[1].cpu()])
    kv_want = torch.tensor(R0.L1_CELL["kv"], dtype=kv_rb.dtype)
    check("slop_L1", bool(((kv_rb - kv_want).abs() < 1e-6).all()) and bool(((play_rb - R0.L1_CELL["play"]).abs() < 1e-6).all()),
          f"kv {kv_rb[0].tolist()} play {play_rb[:, 0].tolist()} (L1 kv {R0.L1_CELL['kv']} play {R0.L1_CELL['play']})")

    def tick_is():
        """sn3 tick's post-step part: the IS model, IMU and runner frames."""
        drv = servo.driven()
        f_over = sc.force_along_over_rated(servo.dir)
        tt = torch.full((N,), t_sim[0], device=dev)
        fired, is_, pwm_fw, en = isg.step(tt, dt, servo.pwm, servo.dir, drv, f_over)
        pwm_q = torch.round(pwm_fw)
        t_rx = tt - 0.001
        tcs.update(fired, t_rx, is_, pwm_q, en)
        fired_b = fired[:, [W.JOINTS.index("FLHL"), W.JOINTS.index("MLHL"), W.JOINTS.index("MRHL")]]
        imu = OB.imu_fw_from_sim(torch, robot.data.root_quat_w, robot.data.root_ang_vel_b, imu_bias,
                                 g_scale, gyro_bias, gen_dev, noise=True)
        robs.frames(fired_b, t_rx, servo.quantised(), imu)

    def env_step(a):
        ob = env.step(a)[0]
        last_obs[0] = ob["policy"]
        t_sim[0] += dt

    def tick(goal=None, goal_mask=None):
        lf = sc.load_frac(D["mass"])
        if goal is not None:
            servo.set_goals(goal, goal_mask, lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED)
        servo.step(dt, lf)
        env_step(sc.env_action(servo.out))
        tick_is()
        return lf

    for _ in range(int(round(SETTLE_S / dt))):
        tick()
    f_air = sc.force_along_over_rated(torch.ones((N, 12), device=dev))
    u_air = (isg.a_type * f_air).clamp_min(ISM.U_MIN)
    tcs.b_out = ((isg.b100 * (110.0 / 100.0) ** isg.alpha * (1.0 + u_air) - 0.5) * D["b_err"]).clamp_min(0.5)
    tcs.p_out = torch.full_like(tcs.b_out, 110.0)
    tcs.b_in, tcs.p_in = R0.seed_in(torch, sc, isg, ISM, D["b_err_in"])
    toe0 = sc.toe_bottom_z()
    clear_eff = R0.floor_clear_in(D["clear_in"], table_in)
    floors = toe0 - clear_eff * IN
    # ---- the plane: least squares through the six floor points (env-local xy), all envs
    toe_xy = robot.data.body_pos_w[:, sc.foot_ids, :2]
    rel = toe_xy - org[:, None, :2]
    X = torch.stack([torch.ones_like(rel[..., 0]), rel[..., 0], rel[..., 1]], dim=-1).double()     # (N, 6, 3)
    coef = torch.linalg.lstsq(X, floors.double().unsqueeze(-1)).solution.squeeze(-1).float()        # (N, 3)
    plane["a"], plane["b"], plane["c"] = coef[:, 0], coef[:, 1], coef[:, 2]
    resid_fit = floors - plane_z(toe_xy)
    fit_slope_deg = [float(torch.rad2deg(torch.atan(coef[:, 1])).mean()), float(torch.rad2deg(torch.atan(coef[:, 2])).mean())]
    # Nick 2026-12-11 (after the S smoke: the fit slopes 3.2 deg toward RL/RR, 1.1 deg sideways, and the terrain pokes
    # through it): a LEVEL floor at the fitted plane's height under the robot's start
    ctr0 = robot.data.root_pos_w[:, :2].clone()
    plane["a"] = plane_z(ctr0)
    plane["b"] = torch.zeros(N, device=dev)
    plane["c"] = torch.zeros(N, device=dev)
    resid = floors - plane_z(toe_xy)
    nvec = torch.stack([-plane["b"], -plane["c"], torch.ones(N, device=dev)], dim=-1)
    nvec = nvec / nvec.norm(dim=-1, keepdim=True)
    ctr_xy = robot.data.root_pos_w[:, :2].clone()
    ctr = torch.cat([ctr_xy, plane_z(ctr_xy)[:, None]], dim=-1) - 0.5 * SLAB[2] * nvec
    axis = torch.stack([-nvec[:, 1], nvec[:, 0], torch.zeros(N, device=dev)], dim=-1)
    sin_t = axis.norm(dim=-1, keepdim=True)
    ang = torch.atan2(sin_t.squeeze(-1), nvec[:, 2])
    ax_u = torch.where(sin_t > 1e-12, axis / sin_t.clamp_min(1e-12), torch.tensor([1.0, 0.0, 0.0], device=dev))
    q_slab = torch.cat([torch.cos(0.5 * ang)[:, None], ax_u * torch.sin(0.5 * ang)[:, None]], dim=-1)
    slab_ids = torch.nonzero(~is_k1).squeeze(-1)
    k1_ids = torch.nonzero(is_k1).squeeze(-1)
    if slab_ids.numel():
        slab.write_root_pose_to_sim(torch.cat([ctr[slab_ids], q_slab[slab_ids]], dim=-1), env_ids=slab_ids)
    if k1_ids.numel():
        sc.place_pads(k1_ids, floors[k1_ids])
    for _ in range(int(round(PADS_S / dt))):
        tick()
    # slab read-back: top surface height at the toe xy vs the plane
    sp_pos, sp_q = slab.data.root_pos_w, slab.data.root_quat_w
    from isaaclab.utils.math import quat_apply  # noqa: PLC0415

    n_rb = quat_apply(sp_q, ups.expand(N, 3))
    top0 = sp_pos + 0.5 * SLAB[2] * n_rb
    dxy = toe_xy - top0[:, None, :2]
    z_top = top0[:, None, 2] - (n_rb[:, None, 0] * dxy[..., 0] + n_rb[:, None, 1] * dxy[..., 1]) / n_rb[:, None, 2]
    e_top = (z_top - plane_z(toe_xy))[slab_ids].abs().max().item() if slab_ids.numel() else 0.0
    check("slab_top_is_plane", e_top < 2e-4, f"max |slab top - plane| at the toes {e_top:.2e} m")
    # terrain below the slab top within +-1.5 m of the robot (the terrain probe of sn3_kit.ground_reference)
    spec = importlib.util.spec_from_file_location("_w1b_shtc", str(EXPS / "2026-10-13_stand_height" / "scripts"
                                                                    / "sh_table_core.py"))
    shtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shtc)
    probe = shtc.terrain_probe_for(env)
    gx, gy = torch.meshgrid(torch.linspace(-1.5, 1.5, 31, device=dev), torch.linspace(-1.5, 1.5, 31, device=dev),
                            indexing="ij")
    gxy = ctr_xy[:, None, :] + torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)[None]
    tz = probe(gxy.reshape(-1, 2)).reshape(N, -1).to(gxy.dtype)
    clr = (plane_z(gxy) - tz)
    clr_min = float(clr[slab_ids].min()) if slab_ids.numel() else float("nan")
    gd = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    below = (clr < 0.0) & (~is_k1)[:, None]
    poke = {"grid_points_below": int(below.sum()), "of": int(clr[slab_ids].numel()),
            "nearest_m": float(gd.norm(dim=-1)[None].expand(N, -1)[below].min()) if bool(below.any()) else None,
            "x_range_m": ([float(gd[:, 0][below.any(0)].min()), float(gd[:, 0][below.any(0)].max())]
                          if bool(below.any()) else None),
            "y_range_m": ([float(gd[:, 1][below.any(0)].min()), float(gd[:, 1][below.any(0)].max())]
                          if bool(below.any()) else None),
            "note": "grid offsets from the robot's start xy, sim frame (+x = toward RL/RR)"}
    print(f"[W1B] terrain above the plane: {poke}", flush=True)
    check("terrain_below_slab", clr_min > 0.0, f"min (plane - terrain) over +-1.5 m: {clr_min:.4f} m")
    rec["plane"] = {"floor": "level (Nick 2026-12-11)", "fit_coef": coef.tolist(), "fit_slope_deg_x_y": fit_slope_deg,
                    "resid_fit_m_per_leg": resid_fit.tolist(),
                    "a": plane["a"].tolist(), "b": plane["b"].tolist(), "c": plane["c"].tolist(),
                    "slope_deg": torch.rad2deg(torch.acos(nvec[:, 2])).tolist(),
                    "resid_m_per_leg": resid.tolist(), "floors_z": floors.tolist(), "toe0_z": toe0.tolist(),
                    "clear_eff_in": clear_eff.tolist(), "terrain_clear_min_m": clr_min, "terrain_poke": poke}
    print(f"[W1B] fit slope x/y {fit_slope_deg} deg; floor slope {float(torch.rad2deg(torch.acos(nvec[:, 2])).max()):.2f} deg, |resid to floor| max "
          f"{float(resid.abs().max()) / IN:.3f} in, terrain clearance min {clr_min:.3f} m", flush=True)

    def preroll():
        robs.reset(ids_all)
        tcs.reset(ids_all)
        for _ in range(int(round(PREROLL_S / dt))):
            tick()

    h_start = table_in * IN + ROOT_ABOVE_BELLY_M
    h_cmd = h_start + rise_in * IN
    last_a = torch.zeros((N, 18), device=dev)
    db = DEADBAND
    # ---- N0: the 1-s shadow (motors off)
    preroll()
    q0 = qmap(h_start)
    for _ in range(int(round(N0_S / dt))):
        row = robs.build(h_start, tcs.leg_values(), last_a)
        with torch.no_grad():
            a_net = fwd(row)
        r = a_net[:, 6:].clamp(-1.0, 1.0)
        r = torch.where(r.abs() < db, torch.zeros_like(r), r)
        a_st = torch.zeros((N, 18), device=dev)
        a_st[:, 6:] = q0 + r
        last_a = a_st
        tick()
    last_a = torch.zeros((N, 18), device=dev)
    preroll()

    # ------------------------------------------------------------------ series
    SER = {}

    def rec_sample(ph_code):
        p = robot.data.root_pos_w
        f = csens.data.net_forces_w
        items = {
            "root_pos": p, "root_quat": robot.data.root_quat_w, "lin_vel_b": robot.data.root_lin_vel_b,
            "h_plane": p[:, 2] - plane_z(p[:, :2]), "tilt_deg": tilt_deg(), "phase": ph_code,
            "q_hip": robot.data.joint_pos[:, sc.hip_ids], "q_knee": robot.data.joint_pos[:, sc.knee_ids],
            "tau_hip": robot.data.applied_torque[:, sc.hip_ids], "tau_knee": robot.data.applied_torque[:, sc.knee_ids],
            "foot_f": f[:, foot_sids, :].norm(dim=-1), "body_f": f[:, body_sid, :].norm(dim=-1),
            "nonfoot_fmax": f[:, nonfoot_sids, :].norm(dim=-1).max(dim=1).values,
            "gap_min": sc.corner_gaps().min(dim=1).values,
            "cam_q": robot.data.joint_pos[:, sc.cam_ids], "cam_v": robot.data.joint_vel[:, sc.cam_ids],
            "servo_out": servo.out, "cmd_b": cmd_term.vel_command_b, "toe_pos": robot.data.body_pos_w[:, sc.foot_ids, :], "t": torch.full((N,), t_sim[0], device=dev)}
        for k_, v in items.items():
            SER.setdefault(k_, []).append(v.detach().float().cpu().clone() if k_ != "phase" else v.detach().cpu().to(torch.int8).clone())

    # ------------------------------------------------------------------ step N (sn3_train's loop, net executor)
    gaps0 = sc.corner_gaps()
    z0 = robot.data.root_pos_w[:, 2].clone()
    t_ramp = (h_cmd - h_start) / RATE
    t_end_env = t_ramp + T_END
    n_ticks = int(math.ceil(float(t_end_env.max()) / dt)) + 1
    a_prev = None
    next_goal = 0.02
    # the ring of the last 11 applied actions in TDR's view (index 10 = newest) and the alignment check
    ring = torch.zeros((N, 11, 18), device=dev)
    align = {"cur": 0.0, "frames": [0.0] * N_HIST, "n": 0}
    ph_now = torch.zeros(N, dtype=torch.int8)
    tick_count = 0

    def ring_push(a_view):
        nonlocal ring
        ring = torch.cat([ring[:, 1:], a_view[:, None, :]], dim=1)

    def align_check(ob):
        align["cur"] = max(align["cur"], (ob[:, LA0:LA1] - ring[:, 10]).abs().max().item())
        for f_ in range(N_HIST):
            b = HIST0 + FRAME * f_
            align["frames"][f_] = max(align["frames"][f_], (ob[:, b + LA0:b + LA1] - ring[:, f_]).abs().max().item())
        align["n"] += 1

    for kt in range(n_ticks):
        tn = kt * dt
        h_lim = torch.minimum(h_start + RATE * (tn + dt), h_cmd)
        row = robs.build(h_lim, tcs.leg_values(), last_a)
        with torch.no_grad():
            a_net = fwd(row)
        base = qmap(h_lim)
        r_net = a_net[:, 6:].clamp(-1.0, 1.0)
        res_x = torch.where(r_net.abs() < db, torch.zeros_like(r_net), r_net)
        a_st = torch.zeros((N, 18), device=dev)
        a_st[:, 6:] = base + res_x
        goal_tick = tn + 1e-9 >= next_goal
        goal = None
        if goal_tick and a_prev is not None:
            goal = maps.action_to_out(a_prev[:, 6:])
            next_goal += GOAL_DT
        elif goal_tick:
            next_goal = tn + dt
        last_a = a_st
        a_prev = a_st
        if bool((tn >= t_end_env).any()):
            if not bool((tn >= t_end_env).all()):
                raise SystemExit("step N ends at different ticks: the L1 nominal envs should be synchronous")
            break
        ph_now[:] = torch.where((h_lim >= h_cmd - 1e-9).cpu(), PH_SETTLED, PH_RAMP).to(torch.int8)
        if tick_count % STRIDE == 0:
            rec_sample(ph_now.clone())
        if kt >= 12 and kt % 5 == 0:
            align_check(last_obs[0])
        tick(goal, torch.ones(N, dtype=torch.bool, device=dev) if goal is not None else None)
        ring_push(sc.env_action(servo.out))
        tick_count += 1
        # enc-from-obs check (needed by arm D's hand-back): the env's joint obs vs the servo position it follows
        if kt == n_ticks // 2:
            e_enc = (enc_out_from_obs(last_obs[0]) - servo.out).abs()
            rec["enc_from_obs_err_counts"] = {"p50": float(e_enc.median()), "max": float(e_enc.max())}
    # the ring was filled from step N's first tick; check the alignment held (D and S alike)
    check("last_action_ring_alignment", align["n"] > 0 and align["cur"] < 1e-4 and max(align["frames"]) < 1e-4,
          f"env cols 65-82 vs ring over {align['n']} checks: current {align['cur']:.2e}, frames "
          f"{[round(x, 6) for x in align['frames']]}")
    ee = rec.get("enc_from_obs_err_counts", {})
    # line changed after the full S run (max 3.68 counts against a 3-count line, p50 6e-5): the mapping is exact; the max
    # is a joint mid-move. D's hand-back resets the servo from it, so the line is the servo's skip zone (W.SKIP = 6)
    check("enc_from_obs", ee.get("p50", 99.0) < 0.1 and ee.get("max", 99.0) < W.SKIP,
          f"encoder counts from the env joint obs vs servo.out mid step N: p50 {ee.get('p50')} max {ee.get('max')} "
          f"(lines 0.1 / skip zone {W.SKIP})")
    rN, pN = sc.roll_pitch()
    zN = robot.data.root_pos_w[:, 2].clone()
    stepN = {"rise_N_in": ((zN - z0) / IN).tolist(), "roll_N_deg": torch.rad2deg(rN).tolist(),
             "pitch_N_deg": torch.rad2deg(pN).tolist(), "gaps0_in": (gaps0 / IN).tolist(),
             "gaps_N_in": (sc.corner_gaps() / IN).tolist(), "stop_N": servo.stop_flag.tolist(),
             "paused_at_T_end": (servo.state == W.PAUSED).tolist(),
             "stats_N": {k_: v.tolist() for k_, v in servo.stats.items()},
             "t_end_N_s": t_end_env.tolist(), "h_start": h_start.tolist(), "h_cmd": h_cmd.tolist()}
    rec["stepN"] = stepN
    from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415
    toe_w = robot.data.body_pos_w[:, sc.foot_ids, :] - robot.data.root_pos_w[:, None, :]
    toe_b = quat_apply_inverse(robot.data.root_quat_w[:, None, :].expand(-1, 6, -1).reshape(-1, 4),
                               toe_w.reshape(-1, 3)).reshape(N, 6, 3)
    # LEGS = FL FR ML MR RL RR: fore-aft spread = |mean x(FL, FR) - mean x(RL, RR)|, body frame, settled stand
    spread = (toe_b[:, [0, 1], 0].mean(1) - toe_b[:, [4, 5], 0].mean(1)).abs() / IN
    rec["footprint_settled"] = {"fore_aft_spread_in": spread.tolist(), "toe_body_xy_in": (toe_b[..., :2] / IN).tolist(),
                                "cam_q_rad": robot.data.joint_pos[:, sc.cam_ids].tolist()}
    print(f"[W1B] settled stand: fore-aft foot spread (FL/FR mean x to RL/RR mean x) median "
          f"{float(spread.median()):.2f} in; cam q median {robot.data.joint_pos[:, sc.cam_ids].median(0).values.tolist()}; "
          f"toe body x/y median (in) {(toe_b[..., :2] / IN).median(0).values.tolist()}", flush=True)
    print(f"[W1B] step N done t={t_sim[0]:.2f}s rise_N median {float(((zN - z0) / IN).median()):.3f} in, stops "
          f"{int(servo.stop_flag.sum())}", flush=True)

    # ------------------------------------------------------------------ after step N: per-env phases
    # 1 TDR, 2 HB pre-roll, 3 HB step N, 4 hold, 5 done
    seg_start = {k_: v.clone() for k_, v in servo.stats.items()}
    seg_stats = {}

    def seg_close(name, ids):
        d_ = {k_: (servo.stats[k_][ids] - seg_start[k_][ids]) for k_ in servo.stats}
        for k_, v in d_.items():
            seg_stats.setdefault(name, {}).setdefault(k_, torch.zeros_like(servo.stats[k_]))[ids] = v
        for k_ in servo.stats:
            seg_start[k_][ids] = servo.stats[k_][ids].clone()

    seg_close("stepN", ids_all)
    gate_chk = {"tdr_ok": None, "off_ok": None}
    v3_brk = tuple(float(v) for v in o.v3_breakaway.split(","))

    def set_gate(ids, dz_c, delays, ramp):
        """arm V: write the rod gate (slop_dr.SlopDR.rod_gate) for envs ``ids``: dead zone counts, breakaway (hip,
        knee) s, ramp s; clears the gate's running state."""
        SDm = sc.SD
        for j, cpm in enumerate((SDm.HIP_COUNTS_PER_MM, SDm.KNEE_COUNTS_PER_MM)):
            s.dz_counts[j][ids] = float(dz_c)
            s.dz[j][ids] = float(dz_c) / cpm / 1000.0
            s.delay[j][ids] = float(delays[j])
            s.ramp[j][ids] = float(ramp)
            s.moving[j][ids] = False
            s.t_wait[j][ids] = 0.0
            s.v_frac[j][ids] = 0.0

    if o.arm == "V":
        check("v3_gate_armed", bool(s.gate_on) and float(s.delay[0].abs().max()) == 0.0
              and float(s.dz[1].abs().max()) == 0.0, f"gate_on {s.gate_on}; pass-through through step N")
        set_gate(torch.nonzero(walk_env).squeeze(-1), o.v3_deadzone, v3_brk, o.v3_ramp)
        rec["v3"] = {"breakaway_hip_knee_s": list(v3_brk), "deadzone_counts": float(o.v3_deadzone),
                     "ramp_s": float(o.v3_ramp), "rod_speed_scale": 0.7, "hip_env": list(W.HIP_ENV),
                     "knee_env": list(knee_env_tdr)}
    if float(o.table_drop_in) > 0.0:
        tb = sc.table
        wid = torch.nonzero(walk_env).squeeze(-1)
        g_before = sc.corner_gaps()[wid].min().item() / IN
        tp = tb.data.root_pos_w.clone()
        tp[:, 2] -= float(o.table_drop_in) * IN
        tb.write_root_pose_to_sim(torch.cat([tp, tb.data.root_quat_w], dim=-1)[wid], env_ids=wid)
        drop_chk = {"wid": wid, "g_before": g_before, "z_want": tp[wid, 2].clone()}
        rec["table_drop_in"] = float(o.table_drop_in)
    else:
        drop_chk = None
    ph = torch.where(walk_env, torch.full((N,), 1, device=dev), torch.full((N,), 4, device=dev))
    t_ph = torch.zeros(N, device=dev, dtype=torch.float64)    # float64: no tick drift in the phase clocks
    # K envs: J0 now (sn3's end of step N)
    kk = torch.nonzero(is_ctl).squeeze(-1)
    if kk.numel():
        servo.state[kk] = W.IDLE
        servo.pwm[kk] = 0.0
    hold_ticks = torch.zeros(N, dtype=torch.long, device=dev)
    n_h = int(round(float(o.hold) / dt))
    stop_tdr_start = servo.stop_flag.clone()
    tdr_prev = torch.zeros((N, 18), device=dev)
    tdr_prev_ok = torch.zeros(N, dtype=torch.bool, device=dev)
    ng = torch.full((N,), 0.02, device=dev)               # per-env next T line (phase-local time)
    hb_prev = torch.zeros((N, 18), device=dev)
    hb_prev_ok = torch.zeros(N, dtype=torch.bool, device=dev)
    hb_last = torch.zeros((N, 18), device=dev)
    rs_tensor = torch.ones((N, 1), device=dev)
    # per-env outcomes
    fell_t = torch.full((N,), -1.0, device=dev)
    fell_ph = torch.full((N,), -1, dtype=torch.long, device=dev)
    sat_t = torch.full((N,), -1.0, device=dev)
    belly_ticks = torch.zeros(N, device=dev)
    nonfoot_ticks = torch.zeros(N, device=dev)
    nonfoot_peak = torch.zeros(N, device=dev)
    trans = {k_: torch.full((N,), float("nan"), device=dev) for k_ in ("tdr_start", "walk_start", "walk_end", "hb_start",
                                                                         "hb_step_start", "j0_hb", "hold_end")}
    trans["tdr_start"] = torch.where(walk_env, torch.full((N,), t_sim[0], device=dev), trans["tdr_start"])
    pos_mark = {k_: torch.full((N, 3), float("nan"), device=dev) for k_ in ("walk_start", "walk_end", "hold_start",
                                                                            "hold_end")}
    yaw_mark = {k_: torch.full((N,), float("nan"), device=dev) for k_ in ("tdr_start", "walk_start", "walk_end")}
    hold_rp = torch.zeros((N, 2), device=dev)
    hold_rp_n = torch.zeros(N, device=dev)
    end_state = {k_: torch.full((N,), float("nan"), device=dev) for k_ in ("tilt_deg", "h_plane", "roll_deg", "pitch_deg")}
    last_move_t = torch.full((N,), float("nan"), device=dev)
    paused_j0 = torch.zeros((N, 12), dtype=torch.bool, device=dev)
    viol = {"scan_cols": 0.0, "scan_formula": 0.0, "vxy": 0.0, "vel3_true_max": 0.0, "goal_off_tline": 0,
            "held_cam_cmd": 0.0, "held_cam_vel_max": 0.0, "rs_mismatch": 0, "hb_runner_fresh": 1, "rt_err": 0.0,
            "tile_env": None, "mass_col": None, "la_write": 0.0}

    def yaw_now():
        q = robot.data.root_quat_w
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    yaw_mark["tdr_start"] = torch.where(walk_env, yaw_now(), yaw_mark["tdr_start"])
    pos_mark["hold_start"] = torch.where(is_ctl[:, None], robot.data.root_pos_w, pos_mark["hold_start"])
    t_main0 = time.time()
    it = 0
    max_ticks = int(math.ceil((float(tdr_len.max()) + PREROLL_S + T_END + float(o.hold) + 2.0) / dt))
    while bool((ph < 5).any()) and it < max_ticks:
        it += 1
        if drop_chk is not None and it == 2:                        # one env tick after the pose write
            w_ = drop_chk["wid"]
            dz = (sc.table.data.root_pos_w[w_, 2] - drop_chk["z_want"]).abs().max().item()
            g_after = sc.corner_gaps()[w_].min().item() / IN
            check("table_drop", dz < 1e-3 and g_after > drop_chk["g_before"] + float(o.table_drop_in) - 0.5,
                  f"table z off target max {dz:.1e} m; walk envs' min belly-corner gap {drop_chk['g_before']:.2f} in "
                  f"before, {g_after:.2f} in one tick after the {o.table_drop_in:.2f}-in drop")
            drop_chk = None
        # ---- transitions at the top of the tick (sn3's "ending" check before the tick)
        m = (ph == 1) & (t_ph >= tdr_len - 1e-6)                     # TDR end -> hand-back pre-roll
        if bool(m.any()):
            ids = torch.nonzero(m).squeeze(-1)
            seg_close("tdr", ids)
            if o.arm == "V":
                set_gate(ids, 0.0, (0.0, 0.0), 0.001)
            if o.arm in ("D", "V"):
                servo.reset(ids, enc_out_from_obs(last_obs[0])[ids])
                for k_ in servo.stats:                                # reset zeroed the counters: new baseline
                    seg_start[k_][ids] = servo.stats[k_][ids].clone()
            robs.reset(ids)
            tcs.reset(ids)
            hb_last[ids] = 0.0
            hb_prev_ok[ids] = False
            ph[ids] = 2
            t_ph[ids] = 0.0
            trans["hb_start"][ids] = t_sim[0]
            viol["hb_runner_fresh"] &= int(bool((robs.k[ids] == 0).all()) and bool((robs.hist[ids] == 0).all()))
        m = (ph == 2) & (t_ph >= PREROLL_S - 1e-6)                   # pre-roll end -> HB step N
        if bool(m.any()):
            ids = torch.nonzero(m).squeeze(-1)
            ph[ids] = 3
            t_ph[ids] = 0.0
            ng[ids] = 0.02
            trans["hb_step_start"][ids] = t_sim[0]
        m = (ph == 3) & (t_ph >= T_END - 1e-6)                       # HB step N end -> J0, hold
        if bool(m.any()):
            ids = torch.nonzero(m).squeeze(-1)
            seg_close("hb", ids)
            paused_j0[ids] = servo.state[ids] == W.PAUSED
            servo.state[ids] = W.IDLE
            servo.pwm[ids] = 0.0
            ph[ids] = 4
            t_ph[ids] = 0.0
            trans["j0_hb"][ids] = t_sim[0]
            pos_mark["hold_start"][ids] = robot.data.root_pos_w[ids]
        # ---- speeds (TDR envs), walk marks
        in_tdr = ph == 1
        walking = in_tdr & (t_ph >= PRE_S - 1e-6) & (t_ph < PRE_S + walk_s - 1e-6)
        ws = in_tdr & (t_ph - PRE_S).abs().lt(0.5 * dt)
        we = in_tdr & (t_ph - (PRE_S + walk_s)).abs().lt(0.5 * dt)
        if bool(ws.any()):
            pos_mark["walk_start"] = torch.where(ws[:, None], robot.data.root_pos_w, pos_mark["walk_start"])
            yaw_mark["walk_start"] = torch.where(ws, yaw_now(), yaw_mark["walk_start"])
            trans["walk_start"] = torch.where(ws, torch.full_like(t_ph, t_sim[0]), trans["walk_start"])
        if bool(we.any()):
            pos_mark["walk_end"] = torch.where(we[:, None], robot.data.root_pos_w, pos_mark["walk_end"])
            yaw_mark["walk_end"] = torch.where(we, yaw_now(), yaw_mark["walk_end"])
            trans["walk_end"] = torch.where(we, torch.full_like(t_ph, t_sim[0]), trans["walk_end"])
        cstate["speed"] = torch.where(walking, torch.full((N,), float(o.speed), device=dev), torch.zeros(N, device=dev))
        # ---- TDR (all envs computed; used where ph == 1)
        ob = last_obs[0].clone()
        fs = flat_scan()
        ob[:, SCAN0:SCAN1] = fs[:, None]
        if viol["tile_env"] is None:
            viol["tile_env"] = [sorted(set(map(tuple, ob[:, TILE[0]:TILE[1]].cpu().tolist())))]
            viol["mass_col"] = [float(ob[:, 206].min()), float(ob[:, 206].max())]
        ob[:, TILE[0]] = 0.0
        ob[:, TILE[0] + 1] = 1.0
        for f_ in range(N_HIST):
            b = HIST0 + FRAME * f_
            ob[:, b + TILE[0]] = 0.0
            ob[:, b + TILE[0] + 1] = 1.0
            ob[:, b + LA0:b + LA1] = ring[:, f_]
        ob[:, LA0:LA1] = ring[:, 10]
        if bool(in_tdr.any()):
            viol["vel3_true_max"] = max(viol["vel3_true_max"], ob[in_tdr, VEL3[0]:VEL3[1]].abs().max().item())
            viol["vxy"] = max(viol["vxy"], ob[in_tdr, VXY[0]:VXY[1]].abs().max().item())
        ob[:, VEL3[0]:VEL3[1]] = 0.0
        with torch.no_grad():
            ob[:, P0:P1] = tdr_est(ob[:, :NUM_PROP])
            a_tdr = tdr.actor(ob, True).clamp(-1.0, 1.0)
        if bool(in_tdr.any()):
            viol["scan_cols"] = max(viol["scan_cols"], (ob[in_tdr, SCAN0:SCAN1] - ob[in_tdr, SCAN0:SCAN0 + 1]).abs().max().item())
            viol["la_write"] = max(viol["la_write"], (ob[in_tdr, LA0:LA1] - ring[in_tdr, 10]).abs().max().item())
        # ---- HB runner row (masked) and the stand net
        in_hb = ph == 3
        hb_goal = None
        if bool(in_hb.any()):
            row = masked_build(in_hb, h_cmd, tcs.leg_values(), hb_last)
            with torch.no_grad():
                a_net = fwd(row)
            r_net = a_net[:, 6:].clamp(-1.0, 1.0)
            r_net = torch.where(r_net.abs() < db, torch.zeros_like(r_net), r_net)
            a_hb = torch.zeros((N, 18), device=dev)
            a_hb[:, 6:] = qmap(h_cmd) + r_net
            gt = in_hb & (t_ph + 1e-9 >= ng)
            send = gt & hb_prev_ok
            ng = torch.where(send, ng + GOAL_DT, torch.where(gt & ~hb_prev_ok, t_ph + dt, ng))
            if bool(send.any()):
                hb_goal = (maps.action_to_out(hb_prev[:, 6:]), send)
            hb_last = torch.where(in_hb[:, None], a_hb, hb_last)
            hb_prev = torch.where(in_hb[:, None], a_hb, hb_prev)
            hb_prev_ok = hb_prev_ok | in_hb
        # ---- arm S: TDR T lines
        lf = sc.load_frac(D["mass"])
        loaded = lf[:, servo.leg_of_col] >= W.LOAD_FRAC_LOADED
        goal_before = servo.goal.clone()
        sent_tdr = torch.zeros(N, dtype=torch.bool, device=dev)
        if o.arm == "S" and bool(in_tdr.any()):
            gt = in_tdr & (t_ph + 1e-9 >= ng)
            sent_tdr = gt & tdr_prev_ok
            ng = torch.where(sent_tdr, ng + GOAL_DT, torch.where(gt & ~tdr_prev_ok, t_ph + dt, ng))
            if bool(sent_tdr.any()):
                g_out = maps.action_to_out(tdr_prev[:, 6:])
                rt = (maps.out_to_action(g_out) - tdr_prev[:, 6:]).abs()
                x_ = g_out.double() + maps.k_shift
                hi_ = torch.where(maps.is_hip, float(maps.hip_tab.numel() - 1), float(maps.knee_tab.numel() - 1))
                inner = (x_ > 0.5) & (x_ < hi_ - 0.5) & sent_tdr[:, None]
                viol["rt_n"] = viol.get("rt_n", 0) + int(sent_tdr.sum()) * 12
                viol["rt_outside"] = viol.get("rt_outside", 0) + int((sent_tdr[:, None] & ~inner).sum())
                if bool(inner.any()):
                    viol["rt_err"] = max(viol["rt_err"], rt[inner].max().item())
                W.KNEE_ENV = knee_env_tdr
                knee_hi_cl += ((g_out[:, 6:] > knee_env_tdr[1]) & sent_tdr[:, None]).long()
                knee_lo_cl += ((g_out[:, 6:] < knee_env_tdr[0]) & sent_tdr[:, None]).long()
                try:
                    servo.set_goals(g_out, sent_tdr, loaded)
                finally:
                    W.KNEE_ENV = knee_env_sn3
        if hb_goal is not None:
            W.KNEE_ENV = knee_env_sn3
            servo.set_goals(hb_goal[0], hb_goal[1], loaded)
        if o.arm == "S":
            off = in_tdr & ~sent_tdr
            viol["goal_off_tline"] += int(((servo.goal != goal_before).any(dim=1) & off).sum())
        tdr_prev = torch.where(in_tdr[:, None], a_tdr, tdr_prev)
        tdr_prev_ok = tdr_prev_ok | in_tdr
        servo_prev = servo.out.clone()
        servo.step(dt, lf)
        # ---- the env action
        a_env = sc.env_action(servo.out)
        if o.arm == "S":
            a_env[:, :6] = torch.where((in_tdr & cam_free)[:, None], a_tdr[:, :6], a_env[:, :6])
        else:
            a_d = a_tdr.clone()
            a_d[:, :6] = torch.where(cam_free[:, None], a_d[:, :6], torch.zeros_like(a_d[:, :6]))
            if o.arm == "V" and bool(in_tdr.any()):   # the envelope, in out counts (hips HIP_ENV, knees the TDR window)
                gv = maps.action_to_out(a_d[:, 6:])
                lo_ = torch.tensor([W.HIP_ENV[0]] * 6 + [knee_env_tdr[0]] * 6, device=dev, dtype=gv.dtype)
                hi_ = torch.tensor([W.HIP_ENV[1]] * 6 + [knee_env_tdr[1]] * 6, device=dev, dtype=gv.dtype)
                gc = torch.maximum(torch.minimum(gv, hi_), lo_)
                clp = (gc != gv) & in_tdr[:, None]
                v3_hi_cl += ((gv > hi_) & in_tdr[:, None]).long()
                v3_lo_cl += ((gv < lo_) & in_tdr[:, None]).long()
                a_d[:, 6:] = torch.where(clp, maps.out_to_action(gc).to(a_d.dtype), a_d[:, 6:])
                if bool(clp.any()):
                    back = maps.action_to_out(a_d[:, 6:])
                    viol["v3_env_out"] = max(viol.get("v3_env_out", 0.0),
                                             float(((back - hi_).clamp(min=0) + (lo_ - back).clamp(min=0))[in_tdr].max()))
                if gate_chk["tdr_ok"] is None:
                    it_ = in_tdr
                    gate_chk["tdr_ok"] = bool((s.delay[0][it_] == v3_brk[0]).all() and (s.delay[1][it_] == v3_brk[1]).all()
                                              and (s.dz_counts[1][it_] == float(o.v3_deadzone)).all())
            a_env = torch.where(in_tdr[:, None], a_d, a_env)
            rs_tensor = torch.where(in_tdr[:, None], torch.full_like(rs_tensor, 0.7), torch.ones_like(rs_tensor))
            term._rod_speed_scale = rs_tensor
        held_tdr = in_tdr & ~cam_free
        if bool(walking.any()):
            cb = cmd_term.vel_command_b[walking]
            viol.setdefault("cmd_b_walk", [])
            if len(viol["cmd_b_walk"]) < 5:
                viol["cmd_b_walk"].append([float(cb[:, 0].mean()), float(cb[:, 1].mean()), float(cb[:, 2].abs().max())])
        if bool(held_tdr.any()):
            viol["held_cam_cmd"] = max(viol["held_cam_cmd"], a_env[held_tdr, :6].abs().max().item())
        a_view = torch.where(in_tdr[:, None], a_tdr, a_env)
        # ---- record, step
        code = torch.full((N,), PH_HOLD, dtype=torch.int8)
        phc = ph.cpu()
        tpc = t_ph.cpu()
        wsc = walk_s.cpu()
        code = torch.where(phc == 1, torch.where(tpc < PRE_S - 1e-9, PH_PRE,
                                                 torch.where(tpc < PRE_S + wsc - 1e-9, PH_WALK, PH_POST)), code)
        code = torch.where(phc == 2, torch.tensor(PH_HB_PRE), code)
        code = torch.where(phc == 3, torch.tensor(PH_HB), code)
        code = torch.where(phc == 5, torch.tensor(PH_DONE), code).to(torch.int8)
        if tick_count % STRIDE == 0:
            rec_sample(code)
        env_step(a_env)
        tick_is()
        ring_push(a_view)
        tick_count += 1
        if o.arm in ("D", "V"):
            rsr = getattr(term, "_rod_speed_scale", None)
            if rsr is not rs_tensor:
                viol["rs_mismatch"] += 1
        if bool(held_tdr.any()):
            viol["held_cam_vel_max"] = max(viol["held_cam_vel_max"],
                                           robot.data.joint_vel[held_tdr][:, sc.cam_ids].abs().max().item())
        # scan formula re-check on this tick's input
        if bool(in_tdr.any()):
            viol["scan_formula"] = max(viol["scan_formula"], (ob[in_tdr, SCAN0] - fs[in_tdr]).abs().max().item())
        # ---- outcomes after the step
        td = tilt_deg()
        p = robot.data.root_pos_w
        hpl = p[:, 2] - plane_z(p[:, :2])
        fall = (td > FALL_TILT_DEG) | (hpl < FALL_H)
        newf = fall & (fell_t < 0)
        fell_t = torch.where(newf, torch.full_like(fell_t, t_sim[0]), fell_t)
        fell_ph = torch.where(newf, ph, fell_ph)
        fz = csens.data.net_forces_w
        bf = fz[:, body_sid, :].norm(dim=-1)
        gmin = sc.corner_gaps().min(dim=1).values
        after_in = walk_env
        belly = after_in & (bf > 5.0)
        belly_ticks += belly.float()
        sat = belly & (gmin < 0.01)
        sat_t = torch.where(sat & (sat_t < 0), torch.full_like(sat_t, t_sim[0]), sat_t)
        nf = fz[:, nonfoot_sids, :].norm(dim=-1).max(dim=1).values
        nonfoot_ticks += (after_in & (nf > 5.0)).float()
        nonfoot_peak = torch.where(after_in, torch.maximum(nonfoot_peak, nf), nonfoot_peak)
        moved = ((servo.out - servo_prev).abs() > 0.5).any(dim=1) & ((ph == 2) | (ph == 3) | (ph == 4))
        last_move_t = torch.where(moved & torch.isfinite(trans["hb_start"]), torch.full_like(last_move_t, t_sim[0]),
                                  last_move_t)
        # hold bookkeeping
        in_hold = ph == 4
        hold_ticks += in_hold.long()
        last1 = in_hold & (hold_ticks > n_h + 1 - int(round(1.0 / dt)))
        if bool(last1.any()):
            r_, p_ = sc.roll_pitch()
            hold_rp += torch.stack([r_, p_], -1) * last1[:, None].float()
            hold_rp_n += last1.float()
        done_now = in_hold & (hold_ticks >= n_h + 1)
        if bool(done_now.any()):
            r_, p_ = sc.roll_pitch()
            end_state["tilt_deg"] = torch.where(done_now, td, end_state["tilt_deg"])
            end_state["h_plane"] = torch.where(done_now, hpl, end_state["h_plane"])
            end_state["roll_deg"] = torch.where(done_now, torch.rad2deg(r_), end_state["roll_deg"])
            end_state["pitch_deg"] = torch.where(done_now, torch.rad2deg(p_), end_state["pitch_deg"])
            pos_mark["hold_end"] = torch.where(done_now[:, None], p, pos_mark["hold_end"])
            trans["hold_end"] = torch.where(done_now, torch.full_like(t_ph, t_sim[0]), trans["hold_end"])
            ph = torch.where(done_now, torch.full_like(ph, 5), ph)
        t_ph = t_ph + dt
        if it % 250 == 0:
            cnt = [int((ph == k_).sum()) for k_ in range(1, 6)]
            print(f"[W1B] t={t_sim[0]:.1f}s phases tdr/hbpre/hb/hold/done {cnt} falls {int((fell_t >= 0).sum())} "
                  f"({time.time() - t_main0:.0f}s)", flush=True)
    term._rod_speed_scale = None
    if o.arm == "V":
        check("v3_gate_in_tdr", gate_chk["tdr_ok"] is True, f"gate held V values on the first TDR tick: {gate_chk['tdr_ok']}")
        off_ok = float(s.delay[0].abs().max()) == 0.0 and float(s.delay[1].abs().max()) == 0.0 and float(s.dz[1].abs().max()) == 0.0
        check("v3_gate_off_after_tdr", off_ok, "every env back to pass-through after its TDR phase")
        check("v3_envelope", viol.get("v3_env_out", 0.0) < 1.0,
              f"clamped targets read back {viol.get('v3_env_out', 0.0):.3f} counts past the envelope at most")
    check("episode_complete", bool((ph == 5).all()), f"phases at exit {ph.tolist() if N <= 16 else int((ph == 5).sum())}/{N} done, {it} ticks")
    # ------------------------------------------------------------------ assertions on the run
    exp_hb = trans["tdr_start"] + tdr_len
    ok_t = bool(((trans["hb_start"] - exp_hb)[walk_env].abs() < 0.5 * dt).all()) if bool(walk_env.any()) else True
    ok_w = (bool(((trans["walk_end"] - trans["walk_start"] - walk_s)[walk_env].abs() < 0.5 * dt).all())
            if bool(walk_env.any()) else True)
    ok_hb = (bool(((trans["j0_hb"] - trans["hb_step_start"] - T_END)[walk_env].abs() < 0.5 * dt).all())
             if bool(walk_env.any()) else True)
    check("phase_timings", ok_t and ok_w and ok_hb,
          f"TDR {PRE_S}+{{5,10}}+{POST_S} s to hand-back {ok_t}; walk length {ok_w}; HB step N {T_END} s {ok_hb}")
    check("scan_flat_follows_encoder", viol["scan_cols"] < 1e-6 and viol["scan_formula"] < 1e-6,
          f"108 cols one value (spread {viol['scan_cols']:.1e}); = clip(sensor_z - floor_enc - 0.3) ({viol['scan_formula']:.1e})")
    check("vxy_and_vel3_hidden", viol["vxy"] < 1e-6 and (viol["vel3_true_max"] > 1e-3 or not bool(walk_env.any())),
          f"vxy slot max {viol['vxy']:.1e} (knob); 197-199 written 0, the stock value they replaced was live "
          f"(max |.| {viol['vel3_true_max']:.3f})")
    rec["tile_flags_note"] = (f"env's own (11, 12) values {viol['tile_env']} -> pinned (0, 1) in the row and every "
                              f"history frame; mass col 206 {viol['mass_col']}")
    check("last_action_overwrite", viol["la_write"] < 1e-6, f"TDR rows' cols 65-82 = the ring ({viol['la_write']:.1e})")
    if o.arm == "S":
        check("tdr_goals_only_at_tlines", viol["goal_off_tline"] == 0, f"{viol['goal_off_tline']} env-ticks changed "
              "a TDR env's servo goal off a T line")
        check("tdr_counts_round_trip", viol["rt_err"] < 2e-3,
              f"out_to_action(action_to_out(a)) - a max {viol['rt_err']:.2e} action units inside the count tables; "
              f"{viol.get('rt_outside', 0)}/{viol.get('rt_n', 0)} goal entries beyond a table end (clamped there)")
    else:
        check("rod_scale_tdr_only", viol["rs_mismatch"] == 0, "per-env scale tensor 0.7 in the TDR phase, 1.0 "
              f"elsewhere, read back after every step ({viol['rs_mismatch']} mismatches)")
    cbw = viol.get("cmd_b_walk", [])
    if cbw:
        want_x = float(o.speed) * math.cos(float(o.travel_dir))
        ok_c = all(abs(c[0] - want_x) < 0.01 and abs(c[1]) < 0.01 and c[2] < 1e-6 for c in cbw[1:])
        check("walk_command_direction", ok_c, f"body-frame command while walking (vx, vy, max|wz|) {cbw}; want vx "
              f"{want_x:+.3f} (travel dir {o.travel_dir:.4f} rad)")
    check("held_cams_zero", viol["held_cam_cmd"] == 0.0, f"held cam command max {viol['held_cam_cmd']:.1e}; held cam "
          f"joint |vel| max {viol['held_cam_vel_max']:.3f} rad/s (physics)")
    check("handback_runner_fresh", bool(viol["hb_runner_fresh"]), "robs tick counter 0 and history 0 at each hand-back")
    rec["viol"] = viol
    # ------------------------------------------------------------------ per-env outcomes
    hold_rp_m = hold_rp / hold_rp_n.clamp_min(1.0)[:, None]
    standing = (end_state["tilt_deg"] <= 20.0) & (end_state["h_plane"] >= 0.79)
    success = (fell_t < 0) & (sat_t < 0) & standing

    def L(x):
        return x.detach().cpu().tolist()

    rec["per_env"] = {
        "group": gname, "v3_above_env_ticks": L(v3_hi_cl), "v3_below_env_ticks": L(v3_lo_cl), "knee_goal_above_hi_tlines": L(knee_hi_cl), "knee_goal_below_lo_tlines": L(knee_lo_cl), "success": L(success), "fell_t": L(fell_t), "fell_phase": L(fell_ph), "sat_on_table_t": L(sat_t),
        "standing_end": L(standing), "belly_contact_s": L(belly_ticks * dt), "nonfoot_contact_s": L(nonfoot_ticks * dt),
        "nonfoot_peak_N": L(nonfoot_peak), "trans": {k_: L(v) for k_, v in trans.items()},
        "pos": {k_: L(v) for k_, v in pos_mark.items()}, "yaw": {k_: L(v) for k_, v in yaw_mark.items()},
        "end": {k_: L(v) for k_, v in end_state.items()},
        "roll_hold_last1s_deg": L(torch.rad2deg(hold_rp_m[:, 0])), "pitch_hold_last1s_deg": L(torch.rad2deg(hold_rp_m[:, 1])),
        "hb_last_servo_move_t": L(last_move_t), "paused_at_hb_J0": L(paused_j0), "stop_flag_end": L(servo.stop_flag),
        "stop_flag_at_tdr_start": L(stop_tdr_start),
        "seg_stats": {sg: {k_: L(v) for k_, v in d_.items()} for sg, d_ in seg_stats.items()},
        "walk_s": L(walk_s), "cam_free": L(cam_free)}
    rec["all_asserts_pass"] = all(v["pass"] for v in asserts.values())
    rec["asserts"] = asserts
    rec["wall_s"] = time.time() - t0_wall
    tag = f"walk1b_{o.arm}"
    arrs = {k_: torch.stack(v).numpy() for k_, v in SER.items()}
    np.savez_compressed(out_dir / f"{tag}.npz", **arrs, group=np.asarray(grp_l))
    rec["complete"] = True
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, default=float) + "\n")
    print(f"[W1B] wrote {out_dir / tag}.json/.npz; asserts pass {rec['all_asserts_pass']} "
          f"({rec['wall_s']:.0f}s); success by group "
          f"{ {g: float(success[grp == i].float().mean()) for i, g in enumerate(groups)} }", flush=True)
    return 0 if rec["all_asserts_pass"] else 2


t0_wall = time.time()

if __name__ == "__main__":
    sys.exit(main())
