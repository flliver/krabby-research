#!/usr/bin/env python3
"""walk1 (2026-12-11, plan approved by Nick): can the CURRENT robot (no depth, no velocity sensor, rods at the PWM-150
cap, no batteries, starting from the sn3 stand net's held posture) take a few steps forward on a slightly uneven stone
driveway with TDR, the walker of record? Eval only, one Kit process per terrain; the CELLS are env groups.

Run under ``kit_run.sh`` (it strips KRABBY_*; this script composes the whole process env BEFORE Kit starts):

    kit_run.sh 3600 <out> walk1_sweep.py --terrain gravel|flat --mode sweep|smoke|anchor [--per-cell 64]

The process env = the H19 eval env (``2026-11-25_hw1124_full_retrain/results/H19/bake/student_play_hw1124.env``) minus
its four plant-expansion keys (``KRABBY_PLANT=A15+B_hw1124`` stays and the config package expands it from THIS
checkout) and minus ``KRABBY_FLAT_TERRAIN_GEOM=ring``, plus the rough-terrain kind-row site block
(``rt_gravel_b1__omni``: geom site, ladder rt, mix gravel=20, diff 0:0.3) WITHOUT ``KRABBY_RT_FRICTION`` (normal
friction); the flat control is the same block with mix ``flat=20`` (the site generator's parkour_flat tiles: no blocks,
the stock 0.02 m roughness). Sweep and smoke add ``KRABBY_STRESS_ROD_SPEED=0.7`` and ``KRABBY_STRESS_VXY_ZERO=1``;
the anchor adds nothing (stock TDR on flat).

Cells (sweep): arm Z (vxy slot zeroed, the knob) and arm C (vxy slot = the body-frame command, the knob's StressObs
replaced in-process by a per-env wrapper) x v_x in {0.05 .. 0.25}: 10 groups of ``--per-cell`` envs. Every sweep env:
* body link 87.997 -> 56.697 kg (total 128.0 kg, no batteries), written once after the env is built (sn3_kit's way);
* a 2.0 s HOLD of the sn3 posture q(0.819) (``exports/step5/q_table.json``; cams 0) through the env's own action term
  (rods slew there at the knob's speed), command 0; then TDR takes over: 3 s at 0, 10 s at v forward (world dir 0 =
  the pinned spawn yaw), 3 s at 0;
* the height scan (obs 89-196) overwritten every step with ONE flat value, clip(sensor_z - floor_enc - 0.3, -1, 1),
  floor_enc = the mean of the three lowest foot-pad bottoms (what leg-encoder kinematics + the IMU give; perfect
  encoders here, no slop);
* TDR's network reads obs 0-74 (prop), 75-206 (its "scan" slice: prop tail 75-88, heights 89-196, the env's
  priv_explicit 197-205 = 2 x body velocity at 197-199, body mass at 206), 207-215 (written by the estimator), 216-256
  and the last 750 columns as history. The TRUE body velocity at 197-199 is not touched by the VXY_ZERO knob, so a
  "no velocity sensor" robot also needs it hidden: arm Z writes 0 there, arm C writes 2 x the body-frame command
  (x, y) and 0 for z, matching what each arm puts in the 13-14 slot;
* the estimator writes 207-215 and the policy acts (eval_crab_hex_gait's teacher step).
Anchor: one group at 0.15 m/s, stock inputs, stock plant (159.3 kg, nominal rods), no hold (the walker from reset).

Writes ``<out>/walk1_<terrain>_<mode>.npz`` (per env x step series) and ``.json`` (config, read-backs, assertions,
per-env outcomes). ``walk1_read.py`` (CPU) turns them into the table. Hard asserts fail the run (rc 2).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPS = EXP.parent
TASK = EXPS.parent
REPO = EXPS.parents[4]
PARKOUR = REPO / "parkour"
SN3 = EXPS / "2026-12-09_sn3_real_stand"
EVAL_ENV = EXPS / "2026-11-25_hw1124_full_retrain" / "results" / "H19" / "bake" / "student_play_hw1124.env"
Q_JSON = SN3 / "exports" / "step5" / "q_table.json"
CKPT = TASK / "policy" / "h19_10_p3c_rodspeed_dr" / "model_31990.pt"
CKPT_SHA = "a3b201c15c9bd7498caca0aa5ec5fba1c8e0c45151e5dee22665779685c0b572"
TASK_ID = "Isaac-Crab-Hex-Omni-Walk-Play-v0"

PLANT_EXPANDED_KEYS = ("KRABBY_HEX_USD_PATH", "KRABBY_HEX_SPAWN_Z", "KRABBY_HIP_ACTUATOR", "KRABBY_LEG_GEOMETRY")
SITE_BLOCK = {   # rt_gravel_b1__omni's manifest env block minus KRABBY_RT_FRICTION (normal friction)
    "KRABBY_FLAT_TERRAIN_MODE": "light",
    "KRABBY_FLAT_TERRAIN_FLAT_FRAC": "0.0",
    "KRABBY_FLAT_TERRAIN_GEOM": "site",
    "KRABBY_SITE_LADDER": "rt",
    "KRABBY_SITE_MIX": "gravel=20",
    "KRABBY_SITE_DIFF": "0:0.3",
    "KRABBY_FLAT_TERRAIN_DIFF": "0.20:1.0",
}
TERRAIN_MIX = {"gravel": "gravel=20", "flat": "flat=20"}
TILE_NAME = {"gravel": "rt_gravel", "flat": "parkour_flat"}
#: the site code refuses gravel columns without the friction contract; NORMAL friction on gravel = the contract at
#: TDR's own effective-mu range, (b + 1) / 2 for b ~ U(0.6, 2.0) = 0.8..1.5 (not the low-mu 0.2:0.5 row value)
GRAVEL_NORMAL_FRICTION = "gravel:0.8:1.5"
ROD_SPEED = "0.7"
SPEEDS = (0.05, 0.10, 0.15, 0.20, 0.25)
ANCHOR_SPEED = 0.15
H_CMD = 0.819
BODY_MASS_DEFAULT_KG = 87.99691772460938       # sn3_kit.BODY_MASS_KG (the hw1124 USD body link)
BATTERY_KG = 31.3
TOTAL_TARGET_KG = 128.0
HOLD_S, PRE_S, WALK_S, POST_S = 2.0, 3.0, 10.0, 3.0
SMOKE_WALK_S = 2.0
FOOT_HALF_Z = 0.02
NET_PROP, NET_SCAN = 75, 132            # TDR's slicing of the 1149-wide env obs (crab_hex_rl_cfg)
SCAN0, SCAN1, VXY, VEL3 = 89, 197, (13, 15), (197, 200)   # env columns: heights, vxy slot, 2 x body velocity
HIST0, FRAME, N_HIST = 259, 89, 10


def read_env_file(p: Path) -> dict:
    out = {}
    for ln in Path(p).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k] = v
    return out


def compose_env(terrain: str, mode: str) -> dict:
    want = read_env_file(EVAL_ENV)
    for k in PLANT_EXPANDED_KEYS:
        want.pop(k, None)
    if want.get("KRABBY_PLANT") != "A15+B_hw1124" or want.get("KRABBY_OMNI_CLOCK_HIDE") != "1":
        raise SystemExit(f"{EVAL_ENV}: plant / clock-hide not as expected")
    want.pop("KRABBY_FLAT_TERRAIN_GEOM")
    want.update(SITE_BLOCK)
    want["KRABBY_SITE_MIX"] = TERRAIN_MIX[terrain]
    if terrain == "gravel":
        want["KRABBY_RT_FRICTION"] = GRAVEL_NORMAL_FRICTION
    if mode != "anchor":
        want["KRABBY_STRESS_ROD_SPEED"] = ROD_SPEED
        want["KRABBY_STRESS_VXY_ZERO"] = "1"
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    os.environ.update(want)
    return want


def import_roots() -> dict:
    """This checkout first (the venv's editable .pth points at the shared checkout); sn3_kit.import_roots' rule."""
    shared = "/home/nickmagus/krabby/krabby-research/"
    dropped = [p for p in sys.path if p.startswith(shared) and not p.startswith(str(REPO))]
    for p in dropped:
        sys.path.remove(p)
    for p in (str(PARKOUR / "scripts"), str(PARKOUR / "scripts" / "rsl_rl")):
        while p in sys.path:
            sys.path.remove(p)
    for p in (str(PARKOUR / "parkour_tasks"), str(PARKOUR), str(REPO)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if any(m == "parkour_isaaclab" or m.startswith(("parkour_isaaclab.", "parkour_tasks")) for m in sys.modules):
        raise SystemExit("import trap: parkour modules imported before import_roots()")
    import parkour_isaaclab  # noqa: PLC0415
    import parkour_tasks  # noqa: PLC0415

    out = {n: [str(Path(x).resolve()) for x in (getattr(m, "__path__", None) or [m.__file__])]
           for n, m in (("parkour_isaaclab", parkour_isaaclab), ("parkour_tasks", parkour_tasks))}
    bad = [f"{k}: {v}" for k, v in out.items() if not all(x.startswith(str(REPO)) for x in v)]
    if bad:
        raise SystemExit("import trap: " + "; ".join(bad))
    out["dropped"] = dropped
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def q_at(h: float):
    rows = json.loads(Q_JSON.read_text())["rows"]
    r = [x for x in rows if abs(x[0] - h) < 1e-9]
    if len(r) != 1:
        raise SystemExit(f"q_table has no single row at {h}")
    return float(r[0][1]), float(r[0][2])


_OPEN_ENVS: list = []


def cells_for(mode: str, n: int):
    if mode == "anchor":
        return [("A", ANCHOR_SPEED)]
    if mode == "smoke":
        return [("Z", 0.15), ("C", 0.15)]
    return [(arm, v) for arm in ("Z", "C") for v in SPEEDS]


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--terrain", choices=("gravel", "flat"), required=True)
    ap.add_argument("--mode", choices=("sweep", "smoke", "anchor"), required=True)
    ap.add_argument("--per-cell", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    o, rest = ap.parse_known_args()
    if o.mode == "anchor" and o.terrain != "flat":
        raise SystemExit("the anchor cell is flat only")
    want = compose_env(o.terrain, o.mode)
    from isaaclab.app import AppLauncher  # noqa: PLC0415

    ap2 = argparse.ArgumentParser(allow_abbrev=False)
    AppLauncher.add_app_launcher_args(ap2)
    app_args = ap2.parse_args(rest)
    app = AppLauncher(app_args).app
    try:
        return run(o, app_args, want)
    except BaseException as exc:  # noqa: BLE001
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        print(f"[WALK1][FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        for e in _OPEN_ENVS:  # an env left open makes app.close() hang (smoke attempt 2)
            try:
                e.close()
            except BaseException:  # noqa: BLE001
                pass
        app.close()


def run(o, app_args, want) -> int:  # noqa: C901 - one linear Kit script
    t_start = time.time()
    roots = import_roots()
    import gymnasium as gym  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse  # noqa: PLC0415
    from isaaclab_tasks.utils import parse_env_cfg  # noqa: PLC0415
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: PLC0415

    import parkour_tasks  # noqa: F401,PLC0415
    from parkour_tasks.crab_hex_omni_task.mdp import site_raster  # noqa: PLC0415
    from scripts.rsl_rl.runner_factory import agent_cfg_to_train_dict, make_on_policy_runner  # noqa: PLC0415
    from scripts.rsl_rl.vecenv_wrapper import ParkourRslRlVecEnvWrapper  # noqa: PLC0415

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"walk1_{o.terrain}_{o.mode}"
    cells = cells_for(o.mode, o.per_cell)
    n_per = int(o.per_cell)
    N = n_per * len(cells)
    rec = {"tool": "walk1_sweep.py", "terrain": o.terrain, "mode": o.mode, "per_cell": n_per, "seed": o.seed,
           "cells": [{"arm": a, "v": v} for a, v in cells], "env_vars": want, "import_roots": roots,
           "checkpoint": str(CKPT), "q_table": str(Q_JSON), "q_table_sha256": sha256(Q_JSON),
           "eval_env_file": str(EVAL_ENV), "eval_env_sha256": sha256(EVAL_ENV), "asserts": {}, "notes": []}
    ck_sha = sha256(CKPT)
    if ck_sha != CKPT_SHA:
        raise SystemExit(f"checkpoint sha {ck_sha} != TDR {CKPT_SHA}")
    rec["checkpoint_sha256"] = ck_sha

    # ------------------------------------------------------------------ env cfg (eval_crab_hex_gait's determinism)
    env_cfg = parse_env_cfg(TASK_ID, device=app_args.device, num_envs=N)
    env_cfg.seed = int(o.seed)
    env_cfg.episode_length_s = 60.0
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.debug_vis = False
    env_cfg.curriculum = None
    if getattr(env_cfg, "parkours", None) is not None:
        env_cfg.parkours.base_parkour.freeze_terrain_levels = True
        env_cfg.parkours.base_parkour.debug_vis = False
    ev = env_cfg.events
    if getattr(ev, "push_by_setting_velocity", None) is not None:
        ev.push_by_setting_velocity = None
    ev.reset_root_state.params["yaw_range"] = (0.0, 0.0)
    rsi = getattr(ev, "rsi_reference_reset", None)
    if rsi is not None and "yaw_range" in (rsi.params or {}):
        rsi.params["yaw_range"] = (0.0, 0.0)
    rec["events"] = {k: (getattr(v, "mode", None), getattr(getattr(v, "func", None), "__name__", str(getattr(v, "func", None))))
                     for k, v in vars(ev).items() if v is not None}
    pm = getattr(ev, "physics_material", None)
    rec["physics_material_params"] = {k: (list(v) if isinstance(v, tuple) else v)
                                      for k, v in (getattr(pm, "params", None) or {}).items()
                                      if isinstance(v, (int, float, str, tuple, list))}
    agent_cfg = load_cfg_from_registry(TASK_ID, "rsl_rl_cfg_entry_point")
    env = ParkourRslRlVecEnvWrapper(gym.make(TASK_ID, cfg=env_cfg, render_mode=None),
                                    clip_actions=agent_cfg.clip_actions)
    _OPEN_ENVS.append(env)
    u = env.unwrapped
    dev = u.device
    dt = float(u.step_dt)
    rec["step_dt"] = dt
    rec["clip_actions"] = agent_cfg.clip_actions
    robot = u.scene["robot"]
    term = u.action_manager.get_term("joint_pos")
    cmd_term = u.command_manager.get_term("base_velocity")
    csens = u.scene.sensors["contact_forces"]
    ray = u.scene["height_scanner"]
    usd = str(getattr(getattr(robot.cfg, "spawn", None), "usd_path", ""))
    rec["usd_path"] = usd
    rec["usd_sha256"] = sha256(Path(usd)) if usd and Path(usd).is_file() else None
    asserts = rec["asserts"]

    def check(name, ok, detail):
        asserts[name] = {"pass": bool(ok), "detail": detail}
        print(f"[WALK1][{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        return bool(ok)

    check("usd_from_this_checkout", usd.startswith(str(REPO)) and usd.endswith("_hw1124.usda"), usd)

    # ------------------------------------------------------------------ runner (teacher: estimator + policy)
    runner = make_on_policy_runner(env, agent_cfg_to_train_dict(agent_cfg), log_dir=None, device=dev)
    runner.load(str(CKPT))
    policy = runner.get_inference_policy(device=dev)
    estimator = runner.get_estimator_inference_policy(device=dev)
    est = agent_cfg.to_dict()["estimator"]
    num_prop, num_scan, num_pe = int(est["num_prop"]), int(est["num_scan"]), int(est["num_priv_explicit"])
    if (num_prop, num_scan) != (NET_PROP, NET_SCAN) or not (num_prop <= SCAN0 and VEL3[1] <= num_prop + num_scan):
        raise SystemExit(f"estimator layout {num_prop}/{num_scan} != {NET_PROP}/{NET_SCAN}")
    P0, P1 = num_prop + num_scan, num_prop + num_scan + num_pe

    # ------------------------------------------------------------------ indices, groups
    jn = list(robot.joint_names)
    bn = list(robot.body_names)
    legs = ("FL", "FR", "ML", "MR", "RL", "RR")
    hip_ids = [jn.index(f"{l}_Hip_Femur_RevoluteJoint") for l in legs]
    knee_ids = [jn.index(f"{l}_Femur_Tibia_RevoluteJoint") for l in legs]
    foot_ids = [bn.index(f"{l}_Footpad") for l in legs]
    foot_sids = [list(csens.body_names).index(f"{l}_Footpad") for l in legs]
    body_id = bn.index("body")
    side = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=dev)
    grp = torch.arange(N, device=dev) // n_per
    v_env = torch.tensor([cells[int(g)][1] for g in grp.tolist()], device=dev)
    arm_c = torch.tensor([cells[int(g)][0] == "C" for g in grp.tolist()], device=dev)
    anchor = o.mode == "anchor"

    # ------------------------------------------------------------------ read-backs: rod knob, terrain
    rs = getattr(term, "_rod_speed_scale", None)
    if anchor:
        check("rod_speed_knob", rs is None, f"_rod_speed_scale {rs} (anchor: nominal)")
    else:
        check("rod_speed_knob", rs is not None and abs(float(rs) - 0.7) < 1e-9, f"_rod_speed_scale {rs}")
    terr = u.scene.terrain
    lv = terr.terrain_levels.detach().cpu().numpy().astype(int)
    ty = terr.terrain_types.detach().cpu().numpy().astype(int)
    names = np.asarray(terr.terrain_generator_class.terrain_names)
    names = names[..., 0] if names.ndim == 3 else names
    env_tiles = [str(names[lv[i], ty[i]]) for i in range(N)]
    layers = site_raster.site_layers(u)
    tile_d = [float(layers.tile_d[lv[i], ty[i]]) if layers is not None else None for i in range(N)]
    mu = getattr(u, "_krabby_rt_mu_eff", None)
    mats = robot.root_physx_view.get_material_properties()
    rec["friction"] = {"rt_mu_eff_attr": (None if mu is None else [float(mu.min()), float(mu.max())]),
                       "shape_mu_min_max": [float(mats[:, :, 0].min()), float(mats[:, :, 0].max())]}
    if o.terrain == "gravel":
        check("gravel_normal_friction", mu is not None and float(mu.min()) >= 0.8 - 1e-6
              and float(mu.max()) <= 1.5 + 1e-6, f"mu_eff {rec['friction']}")
    rec["tiles"] = {"names": sorted(set(env_tiles)), "levels": lv.tolist(), "types": ty.tolist(), "d": tile_d}
    want_tile = TILE_NAME[o.terrain]
    ok_t = all(t == want_tile for t in env_tiles)
    if o.terrain == "gravel":
        ok_t = ok_t and all(d is not None and -1e-9 <= d <= 0.3 + 1e-9 for d in tile_d)
    check("terrain_realised", ok_t, f"tiles {sorted(set(env_tiles))}, d range "
          f"{(min(tile_d), max(tile_d)) if tile_d and tile_d[0] is not None else None}")

    # ------------------------------------------------------------------ mass (sn3_kit.Scene's write: body link, CPU view)
    view = robot.root_physx_view
    masses = view.get_masses()
    m0 = masses[:, body_id].clone()
    rec["body_mass_before_kg"] = [float(m0.min()), float(m0.max())]
    rec["total_mass_before_kg"] = [float(masses.sum(1).min()), float(masses.sum(1).max())]
    def write_mass():
        masses = view.get_masses()
        if not torch.allclose(masses[:, body_id], torch.full_like(m0, BODY_MASS_DEFAULT_KG), atol=1e-3):
            raise SystemExit(f"body link mass {m0.min()}..{m0.max()} != {BODY_MASS_DEFAULT_KG}")
        inert = view.get_inertias()
        ids_cpu = torch.arange(N)
        m_new = torch.full((N,), BODY_MASS_DEFAULT_KG - BATTERY_KG, dtype=masses.dtype)
        ratio = (m_new / masses[:, body_id]).unsqueeze(-1)
        masses[:, body_id] = m_new
        inert[:, body_id] = inert[:, body_id] * ratio
        view.set_masses(masses, ids_cpu)
        view.set_inertias(inert, ids_cpu)
        return total_mass()

    def total_mass():
        m = view.get_masses().sum(1)
        return float(m.min()), float(m.max())

    # ------------------------------------------------------------------ observation term: the vxy hook
    obs_term = None
    for cfgs in u.observation_manager._group_obs_term_cfgs.values():
        for c in cfgs:
            if hasattr(c.func, "_stress_obs"):
                obs_term = c.func
    if obs_term is None:
        raise SystemExit("no observation term with _stress_obs")
    so = obs_term._stress_obs
    if anchor:
        check("vxy_knob", so is None, "anchor: no stress obs (stock vxy)")
    else:
        check("vxy_knob", so is not None and so.vxy_zero and so.noise_k == 0.0 and so.cur_scale is None
              and so.cur_noise == 0.0 and so.vxy_noise == 0.0, f"StressObs vxy_zero={getattr(so, 'vxy_zero', None)}")

        class VxyArms:
            """arm Z rows: the knob's zero; arm C rows: the body-frame command (m/s, before the x2 scale)."""

            def __call__(self, ang_vel, imu, lin_vel_xy, jp, jv, cf):
                cmd = u.command_manager.get_command("base_velocity")[:, :2]
                lin = torch.where(arm_c[:, None], cmd, torch.zeros_like(lin_vel_xy))
                return ang_vel, imu, lin, jp, jv, cf

        obs_term._stress_obs = VxyArms()

    # ------------------------------------------------------------------ commands: per-env world rows (the eval twin)
    import types  # noqa: PLC0415

    state = {"speed": torch.zeros(N, device=dev)}

    def hook_rows(speed):
        z = torch.zeros(N, device=dev)
        cmd_term.travel_dir_w[:] = z
        cmd_term.speed_cmd[:] = speed
        cmd_term.heading_target[:] = z
        cmd_term.type_id[:] = -1
        cmd_term._write_command(slice(None), apply_hold=False)
        moving = cmd_term.speed_cmd > 0.0
        turning = cmd_term.vel_command_b[:, 2] != 0.0
        cmd_term.slot_id[:] = moving.long() + 2 * turning.long()

    for knob in ("_relay_hyst", "eval_slot_latch", "_stand_hold"):
        if getattr(cmd_term, knob, None) not in (None, False):
            raise SystemExit(f"command term knob {knob} armed: the per-env hook twin is knob-off only")

    def compute(self, dt_):
        hook_rows(state["speed"])
        self._update_metrics()

    cmd_term.compute = types.MethodType(compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9

    # ------------------------------------------------------------------ hold action q(0.819)
    q_hip, q_knee_left = q_at(H_CMD)
    hold_a = torch.zeros((N, term.action_dim), device=dev)
    hold_a[:, term._pitch_action_cols] = q_hip
    hold_a[:, term._knee_action_cols] = q_knee_left * term._knee_sign.reshape(1, -1)
    rec["q_hold"] = {"h_cmd": H_CMD, "q_hip_action": q_hip, "q_knee_left_action": q_knee_left,
                     "pitch_cols": list(term._pitch_action_cols), "knee_cols": list(term._knee_action_cols),
                     "knee_sign": term._knee_sign.reshape(-1).tolist()}
    dflt = robot.data.default_joint_pos
    exp_hip = dflt[:, term._pitch_joint_ids] + 0.25 * q_hip
    exp_knee = dflt[:, term._knee_joint_ids] + 0.25 * hold_a[:, term._knee_action_cols]

    # ------------------------------------------------------------------ helpers
    ups = torch.tensor([0.0, 0.0, 1.0], device=dev)

    def tilt_deg():
        g = quat_apply_inverse(robot.data.root_quat_w, ups.expand(N, 3))
        return torch.rad2deg(torch.acos(g[:, 2].clamp(-1.0, 1.0)))

    def floor_enc():
        zb = robot.data.body_pos_w[:, foot_ids, 2] - FOOT_HALF_Z
        return zb.sort(dim=1).values[:, :3].mean(dim=1)

    def flat_scan():
        return (ray.data.pos_w[:, 2] - floor_enc() - 0.3).clamp(-1.0, 1.0)

    def surf_root():
        p = robot.data.root_pos_w
        return site_raster.surface_under(u, p[:, 0], p[:, 1]).to(p.dtype)

    # ------------------------------------------------------------------ timeline
    n_hold = 0 if anchor else int(round(HOLD_S / dt))
    walk_s = SMOKE_WALK_S if o.mode == "smoke" else WALK_S
    post_s = 0.5 if o.mode == "smoke" else POST_S
    pre_s = 1.0 if o.mode == "smoke" else PRE_S
    n_pre, n_walk, n_post = (int(round(x / dt)) for x in (pre_s, walk_s, post_s))
    T = n_pre + n_walk + n_post
    rec["timeline_steps"] = {"hold": n_hold, "pre": n_pre, "walk": n_walk, "post": n_post}

    def speed_at(t):
        return v_env if n_pre <= t < n_pre + n_walk else torch.zeros_like(v_env)

    # ------------------------------------------------------------------ reset, hold
    env.reset()
    if not anchor:
        rec["total_mass_written_kg"] = write_mass()
    state["speed"] = torch.zeros(N, device=dev)
    hook_rows(state["speed"])
    obs, extras = env.get_observations()
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell_hold = torch.zeros(N, dtype=torch.bool, device=dev)
    rec["total_mass_after_reset_kg"] = total_mass()

    def is_fail():
        try:
            return u.termination_manager.get_term("crab_failure").bool().reshape(-1)
        except (KeyError, AttributeError):
            return torch.zeros(N, dtype=torch.bool, device=dev)

    with torch.inference_mode():
        for _ in range(n_hold):
            obs, _, dones, extras = env.step(hold_a)
            d = dones.bool().reshape(-1)
            fell_hold |= alive & d
            alive &= ~d
    mmin, mmax = total_mass()
    if anchor:
        check("total_mass", abs(mmin - 159.3) < 0.2 and abs(mmax - 159.3) < 0.2, f"{mmin:.3f}..{mmax:.3f} kg (stock)")
    else:
        check("total_mass", abs(mmin - TOTAL_TARGET_KG) < 0.05 and abs(mmax - TOTAL_TARGET_KG) < 0.05,
              f"{mmin:.3f}..{mmax:.3f} kg")
    if not anchor:
        tgt = robot.data.joint_pos_target
        e_h = (tgt[:, term._pitch_joint_ids] - exp_hip).abs().max().item()
        e_k = (tgt[:, term._knee_joint_ids] - exp_knee).abs().max().item()
        live_h = (robot.data.joint_pos[:, term._pitch_joint_ids] - exp_hip).abs()
        live_k = (robot.data.joint_pos[:, term._knee_joint_ids] - exp_knee).abs()
        jv = robot.data.joint_vel[:, hip_ids + knee_ids].abs().max().item()
        check("start_pose_q0819", e_h < 2e-3 and e_k < 2e-3 and not bool(fell_hold.any()),
              f"rod targets vs q(0.819): hip {e_h:.2e} knee {e_k:.2e} rad; live dev p50/max hip "
              f"{live_h.median():.4f}/{live_h.max():.4f} knee {live_k.median():.4f}/{live_k.max():.4f} rad; "
              f"|joint vel| max {jv:.3f}; fell in hold {int(fell_hold.sum())}")
        rec["handover_root_h_above_surface_m"] = (robot.data.root_pos_w[:, 2] - surf_root()).tolist()
        rec["handover_root_h_enc_m"] = (robot.data.root_pos_w[:, 2] - floor_enc()).tolist()

    # ------------------------------------------------------------------ the walker
    x0 = robot.data.root_pos_w[:, :2].clone()
    S = {k: np.zeros((T, N) + s, dtype=np.float32) for k, s in (
        ("root_pos", (3,)), ("tilt_deg", ()), ("h_surf", ()), ("h_enc", ()), ("cmd_b", (3,)), ("lin_vel_b", (2,)),
        ("vxy_obs", (2,)), ("vel3_true", (3,)), ("vel3_used", (3,)), ("scan_used", ()), ("sensor_z", ()), ("floor_enc_z", ()), ("scan_stock_mean", ()), ("scan_stock_minmax", (2,)),
        ("q_hip", (6,)), ("q_knee", (6,)), ("tau_hip", (6,)), ("tau_knee", (6,)), ("foot_f", (6,)))}
    S["alive"] = np.zeros((T, N), dtype=bool)
    fell_t = torch.full((N,), -1, dtype=torch.long, device=dev)
    viol = {"vxy_Z": 0.0, "vxy_C": 0.0, "vxy_hist_C": 0.0}
    with torch.inference_mode():
        for t in range(T):
            state["speed"] = speed_at(t)
            if t == 0:
                hook_rows(state["speed"])
            obs = obs.clone()
            stock = obs[:, SCAN0:SCAN1]
            S["scan_stock_mean"][t] = stock.mean(1).cpu().numpy()
            S["scan_stock_minmax"][t] = torch.stack([stock.min(1).values, stock.max(1).values], 1).cpu().numpy()
            if not anchor:
                fs = flat_scan()
                obs[:, SCAN0:SCAN1] = fs[:, None]
                # the vxy slot of the observation just built (current row + the newest history frame = this row)
                cmd2 = 2.0 * u.command_manager.get_command("base_velocity")[:, :2]
                vz = obs[~arm_c, VXY[0]:VXY[1]].abs().max().item() if bool((~arm_c).any()) else 0.0
                vc = (obs[arm_c, VXY[0]:VXY[1]] - cmd2[arm_c]).abs().max().item() if bool(arm_c.any()) else 0.0
                viol["vxy_Z"] = max(viol["vxy_Z"], vz)
                viol["vxy_C"] = max(viol["vxy_C"], vc)
                # 2 x body velocity (env priv_explicit 197-199, inside TDR's scan slice): hidden the same way
                S["vel3_true"][t] = obs[:, VEL3[0]:VEL3[1]].cpu().numpy()
                v3 = torch.zeros_like(obs[:, VEL3[0]:VEL3[1]])
                v3[arm_c, :2] = cmd2[arm_c]
                obs[:, VEL3[0]:VEL3[1]] = v3
                viol["vel3"] = max(viol.get("vel3", 0.0), (obs[:, VEL3[0]:VEL3[1]] - v3).abs().max().item())
            S["vel3_used"][t] = obs[:, VEL3[0]:VEL3[1]].cpu().numpy()
            if t == 0:
                rec["tile_flags_t0"] = obs[:, 11:13].cpu().tolist()
            S["scan_used"][t] = obs[:, SCAN0].cpu().numpy()
            S["sensor_z"][t] = ray.data.pos_w[:, 2].cpu().numpy()
            S["floor_enc_z"][t] = floor_enc().cpu().numpy()
            if not anchor:
                flat_cols = (obs[:, SCAN0:SCAN1] - obs[:, SCAN0:SCAN0 + 1]).abs().max().item()
                viol["scan_cols"] = max(viol.get("scan_cols", 0.0), flat_cols)
            S["vxy_obs"][t] = obs[:, VXY[0]:VXY[1]].cpu().numpy()
            obs[:, P0:P1] = estimator.inference(obs[:, :num_prop])
            actions = policy(obs, hist_encoding=True)
            p = robot.data.root_pos_w
            S["root_pos"][t] = p.cpu().numpy()
            S["tilt_deg"][t] = tilt_deg().cpu().numpy()
            S["h_surf"][t] = (p[:, 2] - surf_root()).cpu().numpy()
            S["h_enc"][t] = (p[:, 2] - floor_enc()).cpu().numpy()
            S["cmd_b"][t] = cmd_term.vel_command_b.cpu().numpy()
            S["lin_vel_b"][t] = robot.data.root_lin_vel_b[:, :2].cpu().numpy()
            S["q_hip"][t] = robot.data.joint_pos[:, hip_ids].cpu().numpy()
            S["q_knee"][t] = robot.data.joint_pos[:, knee_ids].cpu().numpy()
            S["tau_hip"][t] = robot.data.applied_torque[:, hip_ids].cpu().numpy()
            S["tau_knee"][t] = robot.data.applied_torque[:, knee_ids].cpu().numpy()
            S["foot_f"][t] = csens.data.net_forces_w[:, foot_sids, :].norm(dim=-1).cpu().numpy()
            S["alive"][t] = alive.cpu().numpy()
            obs, _, dones, extras = env.step(actions)
            if not anchor and t >= 1:
                # the history is pushed AFTER the observation is concatenated, so the newest frame of the
                # observation env.step just returned is the row built for the previous one: same vxy rule, the
                # command of that row (cmd2, computed above before the step)
                hn = HIST0 + (N_HIST - 1) * FRAME
                if bool(arm_c.any()):
                    viol["vxy_hist_C"] = max(viol["vxy_hist_C"],
                                             (obs[arm_c, hn + VXY[0]:hn + VXY[1]] - cmd2[arm_c]).abs().max().item())
            d = dones.bool().reshape(-1)
            newly = alive & d
            fell_t = torch.where(newly, torch.full_like(fell_t, t), fell_t)
            alive &= ~d
            if t % 100 == 0:
                print(f"[WALK1] step {t}/{T} alive {int(alive.sum())}/{N} ({time.time() - t_start:.0f}s)", flush=True)
    if not anchor:
        # scan columns: one value per row (set above, so 0 by construction) and equal to the encoder formula, which
        # the recorded scan_used / h_enc series re-check offline (walk1_read.py)
        su = S["scan_used"]
        resid = np.abs(su - np.clip(S["sensor_z"] - S["floor_enc_z"] - 0.3, -1, 1))
        off = (S["sensor_z"] - S["root_pos"][..., 2])[S["alive"]]
        unclipped = float(((su > -1 + 1e-6) & (su < 1 - 1e-6))[S["alive"]].mean())
        check("scan_flat_follows_encoder", float(resid.max()) < 1e-5 and viol.get("scan_cols", 1.0) < 1e-6
              and unclipped > 0.99,
              f"108 columns one value (max col spread {viol.get('scan_cols', -1):.1e}); scan = clip(sensor_z - "
              f"floor_enc - 0.3), max residual {resid.max():.1e}; sensor_z - root_z p1/p50/p99 "
              f"{np.percentile(off, 1):.4f}/{np.percentile(off, 50):.4f}/{np.percentile(off, 99):.4f} m; "
              f"unclipped share {unclipped:.3f}; scan range {su.min():.3f}..{su.max():.3f}")
        check("vxy_slot", viol["vxy_Z"] < 1e-6 and viol["vxy_C"] < 1e-5 and viol["vxy_hist_C"] < 1e-5,
              f"max |Z slot| {viol['vxy_Z']:.2e}; max |C slot - 2 cmd| {viol['vxy_C']:.2e}; "
              f"history newest frame C {viol['vxy_hist_C']:.2e}")
        al_ = S["alive"]
        vt = S["vel3_true"][al_]
        check("vel3_hidden", viol.get("vel3", 1.0) < 1e-6 and float(np.abs(vt).max()) > 1e-3,
              f"cols 197-199 written as Z 0 / C 2 cmd (max write error {viol.get('vel3', -1):.1e}); the stock value "
              f"they replaced was live (max |2 v| {np.abs(vt).max():.3f}, p50 |2 v_x| {np.median(np.abs(vt[:, 0])):.3f})")
    # ------------------------------------------------------------------ outcomes
    al = S["alive"]
    end_alive = alive.cpu().numpy()
    pos = S["root_pos"]
    dx = pos[-1, :, 0] - pos[0, :, 0]
    last = np.where(end_alive, T - 1, np.maximum(fell_t.cpu().numpy() - 1, 0))
    dx_at = np.array([pos[last[i], i, 0] - pos[0, i, 0] for i in range(N)])
    rec["per_env"] = {
        "group": grp.cpu().tolist(), "fell_hold": fell_hold.cpu().tolist(), "fell_step": fell_t.cpu().tolist(),
        "end_alive": end_alive.tolist(), "dx_m": dx_at.tolist(), "dx_end_m": dx.tolist(),
        "tilt_end_deg": S["tilt_deg"][-1].tolist(), "h_surf_end_m": S["h_surf"][-1].tolist(), "tile_d": tile_d,
        "x0": x0.cpu().tolist()}
    rec["wall_s"] = time.time() - t_start
    rec["all_asserts_pass"] = all(v["pass"] for v in asserts.values())
    np.savez_compressed(out / f"{tag}.npz", **S, fell_step=fell_t.cpu().numpy(), group=grp.cpu().numpy())
    rec["complete"] = True
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(f"[WALK1] wrote {out / tag}.json/.npz; asserts pass {rec['all_asserts_pass']} ({rec['wall_s']:.0f}s)",
          flush=True)
    _OPEN_ENVS.remove(env)
    env.close()
    return 0 if rec["all_asserts_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
