#!/usr/bin/env python3
"""sn3 step 4: the simulated real robot's SCENE in Kit (SIM-MATCH L1 rows 1-2, 11, 14-18), shared by the replay, the
residual-0 stream and the fine-tune.

Before Kit: :func:`prepare_process_env` (the H19 eval env, plant A15+B_hw1124, this checkout's USD copy, plus the slop
knobs that ALLOCATE the slop state; every per-env value is then written by :meth:`Scene.override_slop`).
After Kit: :func:`import_roots` (the import-trap check), :func:`compose` (the env cfg), :class:`Scene` (the live env).

The scene:
* a kinematic TABLE 1.5 m (x) x 0.521 m (y) (row 17), top and tilt per env (pitch with the FL/FR end high, roll),
  the robot's belly resting on it (spawned 5 mm above along the table normal, row 18);
* six kinematic floor PADS, one under each toe (row 17's per-leg floors), parked until the caller places them;
* per-env MASS (row 2: the body link carries the 0..-31.3 kg battery difference; total 128-159.3 kg);
* the leg SLOP (rows 11, 14: series spring kv, pin play, home offsets, yaw backlash) written per env over the slop
  module's own draws, so the run's generator decides every value;
* the start pose: the ENCODER pose the caller gives (out counts) turned into the PHYSICAL joints through the drawn
  hidden offsets, so the action term's rod re-sync reads back exactly the given counts (slop DESIGN 3.7);
* cams pinned (row 15): corners at phi 0, middles at their square phase, + placement; Body_Hip from the crank map.

Nothing here observes for the network (sn3_obs builds the 1149 row) or decides goals (sn3_wrapper).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPS = EXP.parent
TASK = EXPS.parent
TASKS_PKG = TASK.parent
REPO = EXPS.parents[4]
PARKOUR = REPO / "parkour"
EVAL_ENV = EXPS / "2026-11-25_hw1124_full_retrain" / "results" / "H19" / "bake" / "student_play_hw1124.env"
USD_NAME = "crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
USD_HERE = REPO / "assets" / "variants" / USD_NAME
TASK_ID = "Isaac-Crab-Hex-Omni-Walk-Play-v0"

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
SIDE = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
IN = 0.0254
BELLY_HALF_Z = 0.15875
BODY_HALF = (0.3556, 0.6096, 0.15875)
SPAWN_CLEAR = 0.005
FOOT_HALF_Z = 0.02                       # USD footpad 0.06 x 0.06 x 0.04
TABLE_X, TABLE_Y, TABLE_H = 1.5, 0.521, 2.0
PAD_X, PAD_Y, PAD_H = 0.24, 0.40, 0.40
PARK_Z = -6.0
GROUND_MARGIN = 0.06                     # the ground reference sits this far above the highest terrain point
PLANT_MASS_KG = 159.3
BODY_MASS_KG = 87.99691772460938         # the hw1124 USD body link (run_meta body_masses_kg[0])
#: row 15: cams. YC square offsets in counts (ML -19.5 = -0.123 rad, MR -8); one cam count = 0.123 / 19.5 rad
CAM_RAD_PER_COUNT = 0.123 / 19.5
CAM_SQUARE_COUNTS = {"FL": 0.0, "FR": 0.0, "ML": -19.5, "MR": -8.0, "RL": 0.0, "RR": 0.0}

#: the slop knobs that allocate the slop state (values are overwritten per env; ranges only gate the allocation)
SLOP_ALLOC = {
    "KRABBY_DR_SLOP_KV": "4000:8000",
    "KRABBY_DR_SLOP_PLAY": "0:7",
    "KRABBY_DR_SLOP_YAW": "25:28",
    "KRABBY_DR_SLOP_HOME_HIP": "0:3",
    "KRABBY_DR_SLOP_HOME_KNEE": "0:20",
    "KRABBY_DR_SLOP_ROD_OBS": "1",
}

# module-level state the reset event reads (filled by the harness before a reset)
START: dict = {}
DONE: dict = {}


# ============================================================================================== before Kit
def read_env_file(p: Path) -> dict:
    out = {}
    for ln in Path(p).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k] = v
    return out


def prepare_process_env() -> dict:
    """Replace every KRABBY_* of this process by the H19 eval env (USD path -> this checkout's identical copy) plus
    :data:`SLOP_ALLOC`. Returns the env written. Called before Kit, in this process only (never exported)."""
    want = read_env_file(EVAL_ENV)
    src = Path(want["KRABBY_HEX_USD_PATH"])
    if not USD_HERE.is_file() or src.name != USD_NAME:
        raise SystemExit(f"USD {src} -> {USD_HERE}: missing or renamed")
    if src.exists() and src.read_bytes() != USD_HERE.read_bytes():
        raise SystemExit(f"{USD_HERE} differs from the eval env's {src}")
    want["KRABBY_HEX_USD_PATH"] = str(USD_HERE)
    want.update(SLOP_ALLOC)
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    os.environ.update(want)
    return want


# ============================================================================================== after Kit
def import_roots() -> dict:
    """Put this checkout first and prove the task code comes from it (host update 2: the venv's editable .pth points
    at the SHARED checkout). Returns the realised roots for the run record; raises if any is elsewhere."""
    shared = "/home/nickmagus/krabby/krabby-research/"
    dropped = [p for p in sys.path if p.startswith(shared) and not p.startswith(str(REPO))]
    for p in dropped:      # the editable .pth entries of the SHARED checkout (namespace packages would merge them)
        sys.path.remove(p)
    for p in (str(PARKOUR / "parkour_tasks"), str(PARKOUR), str(REPO)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if any(m == "parkour_isaaclab" or m.startswith(("parkour_isaaclab.", "parkour_tasks")) for m in sys.modules):
        raise SystemExit("import trap: parkour_isaaclab / parkour_tasks imported before import_roots()")
    import parkour_isaaclab  # noqa: PLC0415
    import parkour_tasks  # noqa: PLC0415
    from parkour_tasks.crab_hex_forward_task.mdp import parkour_actions as pa  # noqa: PLC0415
    from parkour_tasks.crab_hex_forward_task.mdp import slop_dr  # noqa: PLC0415

    out = {}
    for name, mod in (("parkour_isaaclab", parkour_isaaclab), ("parkour_tasks", parkour_tasks)):
        where = [str(Path(x).resolve()) for x in (getattr(mod, "__path__", None) or [mod.__file__])]
        out[name] = where
    out["parkour_actions"] = str(Path(pa.__file__).resolve())
    out["slop_dr"] = str(Path(slop_dr.__file__).resolve())
    bad = [f"{k}: {v}" for k, v in out.items()
           if not all(str(x).startswith(str(REPO)) for x in (v if isinstance(v, list) else [v]))]
    if bad:
        raise SystemExit("import trap: " + "; ".join(bad))
    out["sys_path_head"] = sys.path[:4]
    out["sys_path_dropped"] = dropped
    return out


def sn3_start_event(env, env_ids):
    """Reset event (LAST): the table, the robot on it, the start joints, pads parked, the body mass -- all from
    :data:`START` (per-env tensors the harness filled)."""
    import torch  # noqa: PLC0415
    from isaaclab.utils.math import quat_apply  # noqa: PLC0415

    if not START:
        return
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else torch.as_tensor(env_ids, device=dev).long()
    if ids.numel() == 0:
        return
    robot = env.scene["robot"]
    table = env.scene["sn3_table"]
    origin = env.scene.env_origins[ids].clone()
    zg = START["z_ground"][ids]
    q_t = START["q_table"][ids]
    top = zg + START["top_rel"][ids]
    n = int(ids.numel())
    up = quat_apply(q_t, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3))
    top_c = origin.clone()
    top_c[:, 2] = top
    tpos = top_c - 0.5 * TABLE_H * up
    table.write_root_pose_to_sim(torch.cat([tpos, q_t], dim=-1), env_ids=ids)
    rpos = top_c + (BELLY_HALF_Z + SPAWN_CLEAR) * up
    robot.write_root_pose_to_sim(torch.cat([rpos, q_t], dim=-1), env_ids=ids)
    robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=dev), env_ids=ids)
    jp = START["joint_pos"][ids]
    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=ids)
    robot.set_joint_position_target(jp, env_ids=ids)
    robot.set_joint_velocity_target(torch.zeros_like(jp), env_ids=ids)
    for leg in LEGS:
        pad = env.scene[f"sn3_pad_{leg}"]
        p = origin.clone()
        p[:, 2] = PARK_Z
        q = torch.zeros((n, 4), device=dev)
        q[:, 0] = 1.0
        pad.write_root_pose_to_sim(torch.cat([p, q], dim=-1), env_ids=ids)
    # mass: the body link (CPU views)
    view = robot.root_physx_view
    masses = view.get_masses()
    inert = view.get_inertias()
    cpu_ids = ids.cpu()
    m_new = START["body_mass"][ids].cpu().to(masses.dtype)
    ratio = (m_new / masses[cpu_ids, 0]).unsqueeze(-1)
    masses[cpu_ids, 0] = m_new
    inert[cpu_ids, 0] = inert[cpu_ids, 0] * ratio
    view.set_masses(masses, cpu_ids)
    view.set_inertias(inert, cpu_ids)


def sn3_done_term(env):
    import torch  # noqa: PLC0415

    d = DONE.get("flag")
    if d is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return d


def compose(env_cfg, *, episode_s: float, friction: float | None = None) -> list[str]:
    """The env cfg for sn3: terminations -> a long time-out + :func:`sn3_done_term`; events: randomisation / pushes /
    RSI / reset_robot_joints off, one friction, :func:`sn3_start_event` LAST; scene: the table and six pads."""
    import copy  # noqa: PLC0415

    import isaaclab.sim as sim_utils  # noqa: PLC0415
    from isaaclab.assets import RigidObjectCfg  # noqa: PLC0415
    from isaaclab.envs.mdp import time_out as il_time_out  # noqa: PLC0415
    from isaaclab.managers import EventTermCfg, TerminationTermCfg  # noqa: PLC0415

    notes = []
    env_cfg.episode_length_s = float(episode_s)
    term = env_cfg.terminations
    for name in list(vars(term)):
        if getattr(term, name) is not None:
            setattr(term, name, None)
            notes.append(f"termination {name} off")
    term.total_terminates = TerminationTermCfg(func=il_time_out, time_out=True)
    term.sn3_done = TerminationTermCfg(func=sn3_done_term, time_out=False)
    ev = env_cfg.events
    for name, t in list(vars(ev).items()):
        if t is None:
            continue
        mode = getattr(t, "mode", None)
        params = getattr(t, "params", None) or {}
        if name == "physics_material":
            fr = tuple(float(x) for x in params.get("friction_range", (1.0, 1.0)))
            f = float(friction) if friction is not None else 0.5 * (fr[0] + fr[1])
            params["friction_range"] = (f, f)
            notes.append(f"physics_material friction {fr} -> {f}")
        elif name == "reset_root_state":
            notes.append("reset_root_state kept (sn3_start overrides the pose)")
        elif (name in ("reset_robot_joints", "base_external_force_torque") or mode == "interval"
              or name.startswith(("randomize_", "random_", "push", "rsi"))):
            setattr(ev, name, None)
            notes.append(f"event {name} off")
        else:
            notes.append(f"event {name} ({mode}) kept")
    ev.sn3_start = EventTermCfg(func=sn3_start_event, mode="reset")
    tmat = copy.deepcopy(env_cfg.scene.terrain.physics_material)

    def cuboid(size, color):
        return sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=tmat,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))

    env_cfg.scene.sn3_table = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Sn3Table",
                                             spawn=cuboid((TABLE_X, TABLE_Y, TABLE_H), (0.55, 0.36, 0.20)),
                                             init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, PARK_Z)))
    for i, leg in enumerate(LEGS):
        setattr(env_cfg.scene, f"sn3_pad_{leg}",
                RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Sn3Pad" + leg,
                               spawn=cuboid((PAD_X, PAD_Y, PAD_H), (0.3, 0.3, 0.35)),
                               init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0 + i, 0.0, PARK_Z))))
    env_cfg.commands.base_velocity.debug_vis = False
    return notes


def quat_from_rp(roll, pitch):
    """(N,) roll, pitch (rad) -> (N, 4) wxyz, R = Ry(pitch) Rx(roll) ... yaw 0 (intrinsic x then y)."""
    import torch  # noqa: PLC0415

    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    # q = q_y(pitch) * q_x(roll)
    return torch.stack([cp * cr, cp * sr, sp * cr, -sp * sr], dim=-1)


class Scene:
    """The live env: ids, slop, mass, pads, start pose, measurements."""

    def __init__(self, env, maps):
        import torch  # noqa: PLC0415
        from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_cam_mapping as cam_map  # noqa: PLC0415
        from parkour_tasks.crab_hex_forward_task.mdp import slop_dr  # noqa: PLC0415

        self.torch = torch
        self.env = env
        self.dev = env.device
        self.n = env.num_envs
        self.maps = maps
        self.robot = env.scene["robot"]
        self.table = env.scene["sn3_table"]
        self.pads = [env.scene[f"sn3_pad_{l}"] for l in LEGS]
        self.term = env.action_manager.get_term("joint_pos")
        self.slop = getattr(self.term, "_slop", None)
        if self.slop is None:
            raise SystemExit("the action term has no slop object: the slop knobs did not arm")
        self.SD = slop_dr
        self.cam_map = cam_map
        self.lk = self.slop.lk
        self.mount = getattr(self.term, "knee_mount", self.lk.DEFAULT_KNEE_MOUNT)
        jn = list(self.robot.joint_names)
        self.joint_names = jn
        self.hip_ids = [jn.index(f"{l}_Hip_Femur_RevoluteJoint") for l in LEGS]
        self.knee_ids = [jn.index(f"{l}_Femur_Tibia_RevoluteJoint") for l in LEGS]
        self.yaw_ids = [jn.index(f"{l}_Body_Hip_RevoluteJoint") for l in LEGS]
        self.cam_ids = [jn.index(f"{l}_Body_CamShaft_RevoluteJoint") for l in LEGS]
        if list(self.slop.legs) != list(LEGS):
            raise SystemExit(f"slop legs {self.slop.legs} != {LEGS}")
        self.action_joint_names = list(self.term._joint_names) if hasattr(self.term, "_joint_names") else None
        bn = list(self.robot.body_names)
        self.foot_ids = [bn.index(f"{l}_Footpad") for l in LEGS]
        self.body_id = bn.index("body")
        cs = env.scene.sensors["contact_forces"]
        self.csens = cs
        self.foot_sids = [list(cs.body_names).index(f"{l}_Footpad") for l in LEGS]
        self.knee_sign = torch.tensor(SIDE, device=self.dev)
        self.origin = env.scene.env_origins.clone()
        self.z_ground = torch.zeros(self.n, device=self.dev)
        # which sim x end carries FL / FR (the robot's "front", firmware +X): from the default hip positions
        self.front_sign = 1.0
        self.left_sign = 1.0
        self.corner_labels = ["?"] * 4

    # ------------------------------------------------------------------ geometry facts
    def calibrate_front(self):
        """The sim body-frame x sign of the FL/FR end (the end the 12-07 table tilt raises)."""
        torch = self.torch
        from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415

        bn = list(self.robot.body_names)
        i_fl = bn.index("FL_Hip")
        i_rl = bn.index("RL_Hip")
        rel = self.robot.data.body_pos_w[:, [i_fl, i_rl], :] - self.robot.data.root_pos_w[:, None, :]
        q = self.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)
        b = quat_apply_inverse(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(-1, 2, 3)
        dx = float((b[:, 0, 0] - b[:, 1, 0]).mean())
        self.front_sign = 1.0 if dx > 0 else -1.0
        i_fr = bn.index("FR_Hip")
        rel2 = self.robot.data.body_pos_w[:, i_fr, :] - self.robot.data.root_pos_w
        b2 = quat_apply_inverse(self.robot.data.root_quat_w, rel2)
        dy = float((b[:, 0, 1] - b2[:, 1]).mean())
        self.left_sign = 1.0 if dy > 0 else -1.0
        # corner_gaps order (+x+y, +x-y, -x+y, -x-y) -> robot corner names
        lab = []
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            fb = "F" if sx == self.front_sign else "R"
            lr = "L" if sy == self.left_sign else "R"
            lab.append(fb + lr)
        self.corner_labels = lab
        return {"FL_minus_RL_x_body_m": dx, "front_sign": self.front_sign, "FL_minus_FR_y_body_m": dy,
                "left_sign": self.left_sign, "corner_labels": lab}

    def ground_reference(self, probe_fn=None):
        """z_ground per env: the highest terrain point under a 2.6 x 1.6 m grid around the origin + GROUND_MARGIN."""
        torch = self.torch
        if probe_fn is None:
            sys.path.insert(0, str(EXPS / "2026-10-13_stand_height" / "scripts"))
            import importlib.util  # noqa: PLC0415

            spec = importlib.util.spec_from_file_location("_sn3_shtc", str(EXPS / "2026-10-13_stand_height" / "scripts"
                                                                             / "sh_table_core.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            probe_fn = mod.terrain_probe_for(self.env)
        xs = torch.linspace(-0.9, 0.9, 13, device=self.dev)
        ys = torch.linspace(-1.3, 1.3, 19, device=self.dev)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)                  # (P, 2)
        xy = self.origin[:, None, :2] + pts[None]
        z = probe_fn(xy.reshape(-1, 2)).reshape(self.n, -1).to(self.z_ground.dtype)
        self.z_ground = z.max(dim=1).values + GROUND_MARGIN
        return {"terrain_max_minus_min_m": float((z.max(dim=1).values - z.min(dim=1).values).max())}

    # ------------------------------------------------------------------ slop
    def override_slop(self, ids, d: dict):
        """Write the run's own slop draws for envs ``ids`` (tensors (k, 6); missing keys keep defaults): kv, ratio,
        zeta_h, zeta_k, play_h, play_k (mm), home_h, home_k (counts, robot convention h = reported - true), yaw
        (counts, full width). Recomputes gains, rest angles, dead bands and hidden rod offsets exactly as
        ``SlopDR.reset`` does, then writes the gains to PhysX."""
        torch = self.torch
        SD, s = self.SD, self.slop
        ids = torch.as_tensor(ids, device=self.dev).long()
        k = int(ids.numel())
        f64 = dict(dtype=torch.float64)

        def g(key, default):
            v = d.get(key)
            return (torch.full((k, 6), float(default), **f64) if v is None
                    else torch.as_tensor(v, **f64).reshape(k, 6).cpu())

        kv, ratio = g("kv", 5000.0), g("ratio", 1.0)
        zh, zk = g("zeta_h", 0.5), g("zeta_k", 0.5)
        k_h, k_k, d_h, d_k = SD.joint_gains(kv, ratio, zh, zk, s._jz, s._arm)

        def put(dst, src):
            dst[ids] = src.to(device=self.dev, dtype=dst.dtype)

        for dst, src in ((s.kv, kv), (s.ratio, ratio), (s.zeta[0], zh), (s.zeta[1], zk), (s.k[0], k_h),
                         (s.k[1], k_k), (s.d[0], d_h), (s.d[1], d_k)):
            put(dst, src)
        put(s.off[0], SD.HANG_TAU_NM[0] / k_h)
        put(s.off[1], SD.HANG_TAU_NM[1] / k_k)
        hh, hk = g("home_h", 0.0), g("home_k", 0.0)
        # robot convention h = reported - true counts. hip out rises with the rod (true rod = enc rod - h / cpm);
        # knee out falls with the rod (true rod = enc rod + h / cpm). slop: physical rod = encoder rod + dL.
        put(s.home_counts[0], hh)
        put(s.home_counts[1], hk)
        put(s.dL[0], -hh / SD.HIP_COUNTS_PER_MM / 1000.0)
        put(s.dL[1], hk / SD.KNEE_COUNTS_PER_MM / 1000.0)
        ph, pk = g("play_h", 0.0), g("play_k", 0.0)
        put(s.play_mm[0], ph)
        put(s.play_mm[1], pk)
        put(s.band[0], SD.play_half_width(ph, s._arm[0]))
        put(s.band[1], SD.play_half_width(pk, s._arm[1]))
        yw = g("yaw", 27.0)
        put(s.yaw_counts, yw)
        put(s.band_yaw, SD.yaw_half_width(yw))
        s.write_gains(self.term, ids)
        return {"k_hip": k_h, "k_knee": k_k}

    # ------------------------------------------------------------------ start pose
    def physical_joints(self, out12, d: dict):
        """(k, 24) articulation joint positions for encoder counts ``out12`` (k, 12) and the hidden offsets the draws
        ``d`` imply (same arithmetic as :meth:`override_slop` + ``SlopDR.physical_targets``), cams per ``d['cam']``
        (k, 6) rad, Body_Hip from the crank map."""
        torch = self.torch
        SD, lk = self.SD, self.lk
        k = out12.shape[0]
        f64 = dict(dtype=torch.float64, device=self.dev)

        def g(key, default):
            v = d.get(key)
            return torch.full((k, 6), float(default), **f64) if v is None else torch.as_tensor(v, **f64).reshape(k, 6)

        kv, ratio = g("kv", 5000.0), g("ratio", 1.0)
        jz = (self.slop._jz[0].to(self.dev), self.slop._jz[1].to(self.dev))
        arm = (self.slop._arm[0].to(self.dev), self.slop._arm[1].to(self.dev))
        k_h, k_k, _, _ = SD.joint_gains(kv, ratio, g("zeta_h", 0.5), g("zeta_k", 0.5), jz, arm)
        off_h, off_k = SD.HANG_TAU_NM[0] / k_h, SD.HANG_TAU_NM[1] / k_k
        dL_h = -g("home_h", 0.0) / SD.HIP_COUNTS_PER_MM / 1000.0
        dL_k = g("home_k", 0.0) / SD.KNEE_COUNTS_PER_MM / 1000.0
        ang = self.maps.angles_left(out12.to(self.dev)).to(torch.float64)
        th_e, tk_e = ang[:, :6], ang[:, 6:]
        rod_h = lk.hip_actuator_length(th_e) + dL_h
        th = lk.hip_angle_from_length(rod_h.clamp(*SD.hip_geo_bounds(lk))) + off_h
        rod_k = lk.knee_actuator_length(th_e, tk_e, mount=self.mount) + dL_k
        lo, hi = SD.knee_geo_bounds(lk, th, self.mount)
        rod_k = torch.maximum(torch.minimum(rod_k, torch.as_tensor(hi, **f64)), torch.as_tensor(lo, **f64))
        tk = lk.knee_angle_from_length(rod_k, th, mount=self.mount) + off_k
        jp = self.robot.data.default_joint_pos[:k].clone().to(torch.float64)
        jp[:, self.hip_ids] = th
        jp[:, self.knee_ids] = tk * self.knee_sign.to(torch.float64)
        cam = g("cam", 0.0)
        jp[:, self.cam_ids] = cam
        hip_yaw, _ = self.cam_map.cam_shaft_to_hip(cam.float(), torch.zeros_like(cam).float())
        jp[:, self.yaw_ids] = hip_yaw.to(torch.float64)
        return jp.float()

    def cam_angles(self, placement_counts):
        """(k, 6) cam shaft angles: square phase + placement (counts)."""
        torch = self.torch
        sq = torch.tensor([CAM_SQUARE_COUNTS[l] for l in LEGS], device=self.dev)
        return (sq + torch.as_tensor(placement_counts, device=self.dev)) * CAM_RAD_PER_COUNT

    def table_quat(self, pitch_up_front_deg, roll_deg):
        """FL/FR end high by ``pitch_up_front_deg``; roll + = the left (FL, ML, RL) side up."""
        torch = self.torch
        p = torch.as_tensor(pitch_up_front_deg, device=self.dev, dtype=torch.float32) * math.pi / 180.0
        r = torch.as_tensor(roll_deg, device=self.dev, dtype=torch.float32) * math.pi / 180.0
        # +pitch about +y lowers +x: raise the front end (x sign front_sign) with pitch = -front_sign * angle.
        # +roll about +x raises +y: raise the left side (y sign left_sign) with roll = left_sign * angle.
        return quat_from_rp(self.left_sign * r, -self.front_sign * p)

    # ------------------------------------------------------------------ current sense input
    def out_dir_signs(self):
        """(12,) sign of d(angle, left convention) / d(out counts) per joint (wrapper order), from the count maps."""
        torch = self.torch
        o = torch.full((1, 12), 300.0, device=self.dev)
        a0 = self.maps.angles_left(o)
        a1 = self.maps.angles_left(o + 1.0)
        return torch.sign(a1 - a0)[0].float()

    def force_along_over_rated(self, dir_out):
        """(N, 12) F_m / F_rated (SIM-MATCH row 20): the rod force (last substep's PD torque / moment arm) signed along
        the commanded motion, ``dir_out`` (N, 12) = +1 when the wrapper drives the joint OUT (counts rising), -1 in.
        Positive = the actuator pushes along its motion (lifting); negative = the load drives it (lowering)."""
        torch = self.torch
        lk = self.lk
        if not hasattr(self, "_dsign"):
            self._dsign = self.out_dir_signs()
        tau = self.robot.data.applied_torque
        th = self.robot.data.joint_pos[:, self.hip_ids]
        tk = self.robot.data.joint_pos[:, self.knee_ids] * self.knee_sign
        ma_h = lk.hip_moment_arm(th).clamp_min(1e-4)
        ma_k = lk.knee_moment_arm(th, tk, mount=self.mount).clamp_min(1e-4)
        tau_h = tau[:, self.hip_ids]
        tau_k = tau[:, self.knee_ids] * self.knee_sign
        f_h = tau_h * self._dsign[:6] * dir_out[:, :6] / ma_h / float(lk.HIP_FORCE_N)
        f_k = tau_k * self._dsign[6:] * dir_out[:, 6:] / ma_k / float(lk.KNEE_FORCE_N)
        return torch.cat([f_h, f_k], dim=1)

    # ------------------------------------------------------------------ pads
    def place_pads(self, ids, floor_z):
        """Pads under each toe of envs ``ids`` with tops at world ``floor_z`` (k, 6), centred under the toe now."""
        torch = self.torch
        ids = torch.as_tensor(ids, device=self.dev).long()
        toe = self.robot.data.body_pos_w[ids][:, self.foot_ids, :]
        for i, pad in enumerate(self.pads):
            p = toe[:, i, :].clone()
            p[:, 2] = floor_z[:, i] - 0.5 * PAD_H
            q = torch.zeros((p.shape[0], 4), device=self.dev)
            q[:, 0] = 1.0
            pad.write_root_pose_to_sim(torch.cat([p, q], dim=-1), env_ids=ids)

    # ------------------------------------------------------------------ measurements
    def toe_bottom_z(self):
        return self.robot.data.body_pos_w[:, self.foot_ids, 2] - FOOT_HALF_Z

    def foot_force(self):
        f = self.csens.data.net_forces_w[:, self.foot_sids, :]
        return f.norm(dim=-1)

    def load_frac(self, mass_total):
        return (self.foot_force() / (mass_total[:, None] * 9.81 / 6.0)).clamp(0.0, 1.5)

    def roll_pitch(self):
        from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi  # noqa: PLC0415

        r, p, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        return wrap_to_pi(r), wrap_to_pi(p)

    def corner_gaps(self):
        """(N, 4) belly corners' heights above the table-top plane (m), corners (+x+y, +x-y, -x+y, -x-y) body frame."""
        torch = self.torch
        from isaaclab.utils.math import quat_apply  # noqa: PLC0415

        hx, hy, hz = BODY_HALF
        pts = torch.tensor([[hx, hy, -hz], [hx, -hy, -hz], [-hx, hy, -hz], [-hx, -hy, -hz]], device=self.dev)
        q = self.robot.data.root_quat_w[:, None, :].expand(-1, 4, -1).reshape(-1, 4)
        w = quat_apply(q, pts.repeat(self.n, 1)).reshape(self.n, 4, 3) + self.robot.data.root_pos_w[:, None, :]
        tq = self.table.data.root_quat_w
        n_t = quat_apply(tq, torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand(self.n, 3))
        p0 = self.table.data.root_pos_w + 0.5 * TABLE_H * n_t
        return ((w - p0[:, None, :]) * n_t[:, None, :]).sum(-1)

    def env_action(self, out12):
        """(N, 18) env action: cams 0 (row 15, IO-MAP E 65-70), hips / knees from the out counts."""
        torch = self.torch
        a = torch.zeros((self.n, 18), device=self.dev)
        a[:, 6:] = self.maps.out_to_action(out12).to(self.dev)
        return a
