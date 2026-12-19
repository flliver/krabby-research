#!/usr/bin/env python3
"""P6a2 PR D step 9's pilot: one table rise on the SLA08 plant with the privileged servo, a few envs per case.

The scene is sn3's (``2026-12-09_sn3_real_stand/scripts/sn3_kit.py``: ``compose``'s table, pads and terminations,
``sn3_start_event``), on plant ``A15+B_hw1124_sla08`` in duty mode (``KRABBY_ACTION_MODE=duty``) with the hip pin
draws armed (``KRABBY_DR_HIP_PINS=1``, the default widths, u +-1.25 in). No leg slop (it refuses the SLA08 geometry).
Each env: belly on a table tilted 2.6 deg front-up (sn3's nominal), legs at q(h_start - 2 in) above level pads at the
floor; settle 0.8 s at duty 0; then the privileged servo (``duty_servo.PrivilegedServo`` on sn3's teacher rule,
``TeacherRule``: floor offsets 0 here, the pads are level) drives h_lim from h_start up at 5 mm/s to h_cmd, holds 5 s
(sn3's T_end), then duty 0 for 3 s.

Cases (per env; every motor parameter at its prior centre, duty cap 1.0, delay 5 ms, unless the case says):
  a  centre: nominal pins;
  b  high creep: the hips' creep at the band's top, 5e-5 m/s/N (>= 2e-5, #45's high-creep draw);
  c  knee VREF 1000 mV (the sitting-1 strokes' VREF; there is no knee VREF of record yet): the knees' I_lim
     3.3 A (the YH8 is only the knee on this plant);
  d  the default pin widths (u 1.25 / d 1.5 / r 0.5 in, phase 5 deg), drawn per robot;
  e  the measured mount (``hip_pin_dr.MEASURED_MOUNT_2026_12_18``, all six legs);
  f  the SLA08's F_stall at the band's low end, 450 N (k_f at its centre);
  g  the SLA08's F_stall at the band's high end, 3000 N (k_f at its centre, so the current limit's 1000 N binds);
  g2 as g with k_f following, F_stall / (10 A - I_idle) = 326 N/A (the prior's own relation): 3000 N binds.
Each case runs sn3's four scenario corners, table 22.5 / 24 in x rise 2 / 4 in (case d twice).

Forces and saturation are reported per phase: the rise (h_lim ramping), the powered hold (T_end at h_cmd) and the
duty-0 hold. ``--force-ff`` picks the servo's force feed-forward (``duty_servo.PRIV_FORCE_FF``, default none).

Writes ``pilot.json`` (per-env results and per-case summaries) and ``trace.npz`` (per-tick series).

  run under the shared GPU lock: python pilot_rise.py --out DIR --headless
"""
import h5py  # noqa: F401
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPS = EXP.parent
REPO = EXPS.parents[4]
PARKOUR = REPO / "parkour"
SHARED = "/home/nickmagus/krabby/krabby-research/"
EVAL_ENV = EXPS / "2026-11-25_hw1124_full_retrain/results/H19/bake/student_play_hw1124.env"
SN3_KIT = EXPS / "2026-12-09_sn3_real_stand/scripts/sn3_kit.py"
Q_JSON = EXPS / "2026-12-18_p6a2_duty_plant/results/q_sla08_nominal.json"
TASK = "Isaac-Crab-Hex-Omni-Walk-Play-v0"
IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875
HOVER_M = 2.0 * IN
TILT = (2.6, 0.0)                       # sn3_res0.TILT_NOMINAL: pitch FL/FR end up, roll
RATE_M_S, T_END_S, SETTLE_S, PADS_S, DUTY0_S = 0.005, 5.0, 0.8, 0.2, 3.0
CORNERS = ((22.5, 2.0), (22.5, 4.0), (24.0, 2.0), (24.0, 4.0))
CASES = (("a", "centre", 1), ("b", "high creep (hip creep 5e-5 m/s/N)", 1), ("c", "YH8 VREF 1000 mV (knee I_lim 3.3 A)", 1),
         ("d", "default pin widths (drawn)", 2), ("e", "measured mount", 1),
         ("f", "SLA08 F_stall 450 N", 1), ("g", "SLA08 F_stall 3000 N (k_f centre)", 1),
         ("g2", "SLA08 F_stall 3000 N, k_f following", 1))
F_STALL_LO, F_STALL_HI = 450.0, 3000.0
HIGH_CREEP = 5e-5
YH8_VREF_SITTING1_MV = 1000.0
# sn3's gates as the yardstick (not fixed here)
G2_IN, G4_DEG, G4_GAP_IN, G3_S, TILT_DEG = 1.0, 15.0, -0.5, 0.5, 4.0
UNLOADED_FRAC = 0.05

# ---------------------------------------------------------------------------------------------- env, before Kit
for k in [k for k in os.environ if k.startswith(("KRABBY_", "SH_", "SN_", "P2_", "RT_", "RSD_", "TP_", "HWC_"))]:
    del os.environ[k]
want = {}
for ln in EVAL_ENV.read_text().splitlines():
    ln = ln.strip()
    if ln and not ln.startswith("#"):
        k, v = ln.split("=", 1)
        want[k] = v
want.pop("KRABBY_HIP_ACTUATOR", None)
want.update({"KRABBY_PLANT": "A15+B_hw1124_sla08", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24_sla08",
             "KRABBY_HEX_SPAWN_Z": "0.964",
             "KRABBY_HEX_USD_PATH": str(REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124sla08.usda"),
             "KRABBY_ACTION_MODE": "duty", "KRABBY_DR_HIP_PINS": "1"})
assert not [k for k in want if "SLOP" in k], "slop knobs in the env file"
os.environ.update(want)
dropped = [p for p in sys.path if p.startswith(SHARED)]
for p in dropped:
    sys.path.remove(p)
for p in (str(PARKOUR), str(PARKOUR / "parkour_tasks")):
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=4242)
ap.add_argument("--force-ff", default=None, help="the servo's force feed-forward (default: duty_servo.PRIV_FORCE_FF)")
ap.add_argument("--kp", type=float, default=None, help="the servo's kp, 1/s (default: duty_servo.PRIV_KP_PER_S)")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import parkour_tasks  # noqa: E402,F401
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import duty_actuator as da  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import duty_servo as ds  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import hip_pin_dr as hpd  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import parkour_actions  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KIT = _load(SN3_KIT, "_pilot_sn3_kit")
imported = {n: str(Path(m.__file__).resolve()) for n, m in (("parkour_actions", parkour_actions), ("duty_actuator", da),
                                                             ("duty_servo", ds), ("hip_pin_dr", hpd), ("sn3_kit", KIT))}
shared_loaded = sorted({str(getattr(m, "__file__", "") or "") for m in list(sys.modules.values())
                        if str(getattr(m, "__file__", "") or "").startswith(SHARED)})
print("IMPORTED", json.dumps(imported, indent=1), "SHARED", shared_loaded, flush=True)
assert all(v.startswith(str(REPO) + "/") for v in imported.values()), imported
assert not shared_loaded, shared_loaded

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------- the envs
rows = []
for code, label, reps in CASES:
    for _ in range(reps):
        for table_in, rise_in in CORNERS:
            rows.append({"case": code, "label": label, "table_in": table_in, "rise_in": rise_in})
N = len(rows)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
env_cfg = parse_env_cfg(TASK, device=args.device, num_envs=N, use_fabric=True)
env_cfg.seed = args.seed
notes = KIT.compose(env_cfg, episode_s=120.0)
env = gym.make(TASK, cfg=env_cfg)
uw = env.unwrapped
dev = uw.device
term = uw.action_manager.get_term("joint_pos")
duty, pin_dr = term._duty, term._hip_pin_dr
assert duty is not None and pin_dr is not None, "duty mode / pin draws not armed"
lk = duty.linkage
assert lk.LEG_GEOMETRY == "hw_2026_11_24_sla08", lk.LEG_GEOMETRY
mount = getattr(term, "knee_mount", lk.DEFAULT_KNEE_MOUNT)
robot = uw.scene["robot"]
dt = float(uw.step_dt)
pdt = float(uw.physics_dt)
A = uw.action_manager.total_action_dim
qmap = ds.QMap.from_json(Q_JSON, device=dev)

# a light sn3 Scene (no slop on this plant): the table, pads and measurements
sc = object.__new__(KIT.Scene)
sc.torch, sc.env, sc.dev, sc.n = torch, uw, dev, N
sc.robot, sc.table = robot, uw.scene["sn3_table"]
sc.pads = [uw.scene[f"sn3_pad_{leg}"] for leg in KIT.LEGS]
bn = list(robot.body_names)
jn = list(robot.joint_names)
sc.foot_ids = [bn.index(f"{leg}_Footpad") for leg in KIT.LEGS]
sc.body_id = bn.index("body")
cs = uw.scene.sensors["contact_forces"]
sc.csens = cs
sc.foot_sids = [list(cs.body_names).index(f"{leg}_Footpad") for leg in KIT.LEGS]
sc.origin = uw.scene.env_origins.clone()
sc.z_ground = torch.zeros(N, device=dev)
sc.front_sign, sc.left_sign, sc.corner_labels = 1.0, 1.0, ["?"] * 4
legs_term = [jn[j].split("_")[0] for j in term._pitch_joint_ids]
assert legs_term == list(KIT.LEGS), legs_term           # the term's leg order is sn3's (FL FR ML MR RL RR)
hip_ids = [jn.index(f"{leg}_Hip_Femur_RevoluteJoint") for leg in KIT.LEGS]
knee_ids = [jn.index(f"{leg}_Femur_Tibia_RevoluteJoint") for leg in KIT.LEGS]
assert hip_ids == list(term._pitch_joint_ids) and knee_ids == list(term._knee_joint_ids)
fem_ids = [bn.index(f"{leg}_Femur") if f"{leg}_Femur" in bn else bn.index(f"{leg}_Hip") for leg in KIT.LEGS]
knee_sign = term._knee_sign
front = sc.calibrate_front()


def terrain_probe(xy):
    """sh_table_core's terrain probe (``make_terrain_probe``; that module refuses this plant): a downward raycast of the
    height scanner's terrain mesh from z = 20 m."""
    from isaaclab.sensors.ray_caster import RayCaster  # noqa: PLC0415
    from isaaclab.utils.warp import raycast_mesh  # noqa: PLC0415

    scanner = uw.scene.sensors.get("height_scanner")
    mesh = RayCaster.meshes.get(scanner.cfg.mesh_prim_paths[0] if scanner is not None else "/World/ground")
    starts = torch.zeros((int(xy.shape[0]), 3), dtype=torch.float32, device=xy.device)
    starts[:, :2] = xy.to(torch.float32)
    starts[:, 2] = 20.0
    dirs = torch.zeros_like(starts)
    dirs[:, 2] = -1.0
    z = raycast_mesh(starts.contiguous(), dirs.contiguous(), mesh=mesh)[0][:, 2]
    if not bool(torch.isfinite(z).all()):
        raise RuntimeError("terrain probe: a ray missed the terrain mesh")
    return z


ground = sc.ground_reference(terrain_probe)
masses = robot.root_physx_view.get_masses()
mass_total = masses.sum(dim=1).to(dev)
body_mass = masses[:, 0].clone().to(dev)

table_in = torch.tensor([r["table_in"] for r in rows], device=dev)
rise_in = torch.tensor([r["rise_in"] for r in rows], device=dev)
h_start = table_in * IN + ROOT_ABOVE_BELLY_M
h_cmd = h_start + rise_in * IN
assert float(h_start.min() - HOVER_M) >= qmap.h_range[0] and float(h_cmd.max()) <= qmap.h_range[1]

# start pose: q(h_start - hover); cams and Body_Hip at the defaults
jp = robot.data.default_joint_pos.clone()
th0, tk0 = qmap((h_start - HOVER_M)[:, None].expand(N, 6))
jp[:, hip_ids] = th0.float()
jp[:, knee_ids] = (tk0 * knee_sign).float()
ids_all = torch.arange(N, device=dev)
KIT.START.update({"z_ground": sc.z_ground.clone(), "q_table": sc.table_quat(torch.full((N,), TILT[0]),
                                                                          torch.full((N,), TILT[1])),
                  "top_rel": table_in * IN, "joint_pos": jp, "body_mass": body_mass})
zero = torch.zeros((N, A), device=dev)
KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
uw.step(zero)                                            # the reset: sn3_start_event places table and robot
KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)


# ---------------------------------------------------------------------------------------------- the draws per case
def case_mask(code):
    return torch.tensor([r["case"] == code for r in rows], device=dev)


for typ in da.TYPES:                                     # every law parameter at its prior centre
    for name in da.LAW_PARAMS:
        duty.laws[typ].p[name][:] = float(duty.priors[typ][name][0])
duty.duty_cap[:] = float(da.ENV_PRIORS["duty_cap"][0])
duty.delay_s[:] = float(da.ENV_PRIORS["delay_s"][0])
mb, mc = case_mask("b"), case_mask("c")
duty.laws["hip"].p["creep"][mb] = HIGH_CREEP
duty.laws["knee"].p["i_lim"][mc] = da.VREF_MA_PER_MV * YH8_VREF_SITTING1_MV / 1000.0
hp_ = duty.laws["hip"].p
hp_["f_stall"][case_mask("f")] = F_STALL_LO
hp_["f_stall"][case_mask("g") | case_mask("g2")] = F_STALL_HI
mg2 = case_mask("g2")
hp_["k_f"][mg2] = F_STALL_HI / (hp_["i_lim"][mg2] - hp_["i_idle"][mg2])
nominal_ids = torch.nonzero(~case_mask("d") & ~case_mask("e")).flatten()
pin_dr.set_offsets(nominal_ids.cpu())                    # a, b, c: the nominal pins
m = hpd.MEASURED_MOUNT_2026_12_18
pin_dr.set_offsets(torch.nonzero(case_mask("e")).flatten().cpu(), m["du"], m["dd"], m["dr"], m["dphase"])
pins = pin_dr.pins
assert bool(term._rod_sync_needed.all()), "the rods synced before the pins were set"


def stall_force(p, cap):
    """The force a law stalls at with its duty at the cap: min(share(cap) F_stall, k_f (I_lim - I_idle))."""
    d0 = p["dead_band"]
    share = ((cap - d0) / (1.0 - d0)).clamp(0.0, 1.0)
    return torch.minimum(share * p["f_stall"], p["k_f"] * (p["i_lim"] - p["i_idle"]))


stall_h = stall_force(duty.laws["hip"].p, duty.duty_cap[:, 0:1])
stall_k = stall_force(duty.laws["knee"].p, duty.duty_cap[:, 1:2])


# ---------------------------------------------------------------------------------------------- measurements
def rod_loads():
    """The rods' loads as the law reads them (the applied torque less the implicit drive's k dt omega, through the
    true linkage), N, + = the rod pushes."""
    d = robot.data
    torque = d.applied_torque - d.joint_stiffness * pdt * d.joint_vel
    th = d.joint_pos[:, hip_ids]
    tk = d.joint_pos[:, knee_ids] * knee_sign
    f_h, f_k = da.rod_forces(lk, th, tk, torque[:, hip_ids], torque[:, knee_ids] * knee_sign, mount, hip_pins=pins)
    return torch.nan_to_num(f_h), torch.nan_to_num(f_k)


def pivot_dz():
    rq = robot.data.root_quat_w[:, None, :].expand(-1, 6, -1).reshape(-1, 4)
    rel = (robot.data.body_pos_w[:, fem_ids, :] - robot.data.root_pos_w[:, None, :]).reshape(-1, 3)
    pb = quat_apply_inverse(rq, rel)
    return (quat_apply(rq, pb)[:, 2] - pb[:, 2]).reshape(N, 6)


def action(duty_h, duty_k):
    a = torch.zeros((N, A), device=dev)
    a[:, term._pitch_action_cols] = duty_h.float()
    a[:, term._knee_action_cols] = duty_k.float()
    return a


t_wall = time.time()
for _ in range(int(round(SETTLE_S / dt))):
    uw.step(zero)
floors = sc.z_ground[:, None].expand(N, 6).clone()      # level pads at the floor q(h) assumes
toe0 = sc.toe_bottom_z()
clear0 = (toe0 - floors) / IN
sc.place_pads(ids_all, floors)
for _ in range(int(round(PADS_S / dt))):
    uw.step(zero)

servo = ds.PrivilegedServo(lk, qmap, tick_s=dt, kp_per_s=ds.PRIV_KP_PER_S if args.kp is None else args.kp,
                           force_ff=ds.PRIV_FORCE_FF if args.force_ff is None else args.force_ff)
teacher = ds.TeacherRule(N, dev)
teacher.reset(slice(None), floors.mean(dim=1, keepdim=True) - floors)
z0 = robot.data.root_pos_w[:, 2].clone()
r0, p0 = sc.roll_pitch()
t_ramp = (h_cmd - h_start) / RATE_M_S
t_end = t_ramp + T_END_S
n_N = int(math.ceil(float(t_end.max()) / dt)) + 1
n_0 = int(round(DUTY0_S / dt))
active = torch.ones(N, dtype=torch.bool, device=dev)
unl_run = torch.zeros((N, 6), device=dev)
unl_max = torch.zeros((N, 6), device=dev)
tilt_abs = torch.zeros(N, device=dev)
tilt_dev = torch.zeros(N, device=dev)
gap_min = torch.full((N,), float("inf"), device=dev)
sat_any = torch.zeros(N, device=dev)
sat_run = torch.zeros(N, device=dev)
sat_max = torch.zeros(N, device=dev)
clim_any = torch.zeros(N, device=dev)
ticks_N = torch.zeros(N, device=dev)
z_end_N = torch.full((N,), float("nan"), device=dev)
lift_t = torch.full((N,), float("nan"), device=dev)
fh_all, fk_all, ph_all, sat_all = [], [], [], []      # per tick: forces, phase (0 rise, 1 powered hold, 2 duty 0)
tr = {k: [] for k in ("t", "z", "roll", "pitch", "gap_min", "h_lim", "duty_h", "duty_k", "rod_h", "rod_k", "tgt_h",
                      "tgt_k", "f_h", "f_k", "load_frac", "i_cl")}
nan_seen = False
for kt in range(n_N + n_0):
    t = kt * dt
    in_N = kt < n_N
    lf = sc.load_frac(mass_total)
    gaps = sc.corner_gaps()
    lifted = (gaps > 0.1 * IN).all(dim=1)
    lift_t = torch.where(torch.isnan(lift_t) & lifted, torch.full_like(lift_t, t), lift_t)
    teacher.step(t, lf, lifted, pivot_dz())
    f_h, f_k = rod_loads()
    h_lim = torch.minimum(h_start + RATE_M_S * (t + dt), h_cmd)           # step-first, as sn3
    h_lim_next = torch.minimum(h_start + RATE_M_S * (t + 2 * dt), h_cmd)
    out = servo.duty(teacher.heights(h_lim, t), teacher.heights(h_lim_next, t + dt), term._hip_rod_len,
                     term._knee_rod_len, f_h, f_k, duty.laws["hip"].p, duty.laws["knee"].p, duty.duty_cap[:, 0:1],
                     duty.duty_cap[:, 1:2], hip_pins=pins, mount=mount)
    ending = active & (t >= t_end)
    if bool(ending.any()):
        z_end_N = torch.where(ending, robot.data.root_pos_w[:, 2], z_end_N)
        active = active & ~ending
    on = active[:, None]
    dh = torch.where(on, out["hip"]["duty"], torch.zeros_like(out["hip"]["duty"]))
    dk = torch.where(on, out["knee"]["duty"], torch.zeros_like(out["knee"]["duty"]))
    sat = active & (out["hip"]["saturated"].any(1) | out["knee"]["saturated"].any(1))
    clim = active & (out["hip"]["current_limited"].any(1) | out["knee"]["current_limited"].any(1))
    sat_any += sat.float()
    clim_any += clim.float()
    ticks_N += active.float()
    sat_run = torch.where(sat, sat_run + dt, torch.zeros_like(sat_run))
    sat_max = torch.maximum(sat_max, sat_run)
    if bool(active.any()):
        fh_all.append(torch.where(on, f_h, torch.full_like(f_h, float("nan"))).cpu())
        fk_all.append(torch.where(on, f_k, torch.full_like(f_k, float("nan"))).cpu())
    phase = torch.where(active, torch.where(t < t_ramp, 0, 1), 2)
    ph_all.append((phase, f_h.clone(), f_k.clone(), out["hip"]["saturated"] & on, out["knee"]["saturated"] & on))
    uw.step(action(dh, dk))
    # after the step: the measurements sn3's gates read
    lf = sc.load_frac(mass_total)
    touched = torch.isfinite(teacher.t_td)
    unl_run = torch.where(touched & (lf < UNLOADED_FRAC), unl_run + dt, torch.zeros_like(unl_run))
    unl_max = torch.maximum(unl_max, unl_run)
    rr, pp = sc.roll_pitch()
    tilt_abs = torch.maximum(tilt_abs, torch.maximum(rr.abs(), pp.abs()))
    tilt_dev = torch.where(active, torch.maximum(tilt_dev, torch.maximum((rr - r0).abs(), (pp - p0).abs())), tilt_dev)
    gmin = sc.corner_gaps().min(dim=1).values
    gap_min = torch.minimum(gap_min, gmin)
    nan_seen |= not bool(torch.isfinite(robot.data.joint_pos).all())
    if kt % 5 == 0:
        for key, val in (("t", torch.full((1,), t)), ("z", robot.data.root_pos_w[:, 2]), ("roll", rr), ("pitch", pp),
                         ("gap_min", gmin), ("h_lim", h_lim), ("duty_h", dh), ("duty_k", dk),
                         ("rod_h", term._hip_rod_len), ("rod_k", term._knee_rod_len), ("tgt_h", out["rod_h_tgt"]),
                         ("tgt_k", out["rod_k_tgt"]), ("f_h", f_h), ("f_k", f_k), ("load_frac", lf),
                         ("i_cl", teacher.i_cl)):
            tr[key].append(val.detach().float().cpu().numpy().copy())
z_final = robot.data.root_pos_w[:, 2].clone()
wall_s = time.time() - t_wall

# ---------------------------------------------------------------------------------------------- results
FH = torch.stack(fh_all)                                 # (T, N, 6), NaN outside step N
FK = torch.stack(fk_all)


def qs(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return [None, None, None]
    return [float(torch.quantile(x, 0.5)), float(torch.quantile(x, 0.95)), float(x.max())]


PH = torch.stack([x[0] for x in ph_all]).cpu()                # (T, N)
PFH, PFK = (torch.stack([x[j] for x in ph_all]).abs().cpu() for j in (1, 2))      # (T, N, 6)
PSH, PSK = (torch.stack([x[j] for x in ph_all]).cpu() for j in (3, 4))
PHASES = ("rise", "powered_hold", "duty0")


def by_phase(i):
    """Per phase: hip and knee rod forces p50/p95/max (N, magnitudes) and the share of ticks each joint type's duty
    saturated on any leg."""
    out = {}
    for k, name in enumerate(PHASES):
        m = PH[:, i] == k
        out[name] = {"ticks": int(m.sum()),
                     "hip_force_n": qs(PFH[m, i].flatten()), "knee_force_n": qs(PFK[m, i].flatten()),
                     "hip_sat_frac": float(PSH[m, i].any(-1).float().mean()) if bool(m.any()) else None,
                     "knee_sat_frac": float(PSK[m, i].any(-1).float().mean()) if bool(m.any()) else None}
    return out


res_env = []
for i, r in enumerate(rows):
    fh_i, fk_i = FH[:, i].abs(), FK[:, i].abs()
    rise_N = float(z_end_N[i] - z0[i]) / IN
    rise_end = float(z_final[i] - z0[i]) / IN
    e = {**r, "env": i,
         "pins_offsets_in_deg": {k: [round(float(v), 3) for v in pin_dr.offsets[i, a:b]]
                                 for k, (a, b) in hpd.DRAW_COLS.items()},
         "hip_window_mm": [1000 * float(pin_dr.window[0][i].min()), 1000 * float(pin_dr.window[1][i].max())],
         "rise_cmd_in": r["rise_in"], "rise_N_in": rise_N, "rise_after_duty0_in": rise_end,
         "sink_duty0_mm": 1000 * float(z_end_N[i] - z_final[i]),
         "lift_off_s": None if math.isnan(float(lift_t[i])) else float(lift_t[i]),
         "worst_abs_roll_pitch_deg": math.degrees(float(tilt_abs[i])),
         "tilt_change_deg": math.degrees(float(tilt_dev[i])),
         "corner_gap_min_in": float(gap_min[i]) / IN,
         "longest_unloaded_s": float(unl_max[i].max()),
         "unloaded_leg": bool((unl_max[i] >= G3_S).any()),
         "clearance_at_pads_in": [round(float(c), 2) for c in clear0[i]],
         "hip_force_n_p50_p95_max": qs(fh_i), "knee_force_n_p50_p95_max": qs(fk_i),
         "hip_force_over_stall_p50_p95_max": qs(fh_i / stall_h[i].cpu()),
         "knee_force_over_stall_p50_p95_max": qs(fk_i / stall_k[i].cpu()),
         "hip_stall_n": [round(float(v), 1) for v in stall_h[i]], "knee_stall_n": [round(float(v), 1) for v in stall_k[i]],
         "sat_tick_frac": float(sat_any[i] / ticks_N[i].clamp_min(1)), "sat_longest_s": float(sat_max[i]),
         "current_limited_tick_frac": float(clim_any[i] / ticks_N[i].clamp_min(1)),
         "phases": by_phase(i)}
    e["fell"] = e["worst_abs_roll_pitch_deg"] > G4_DEG or e["corner_gap_min_in"] < G4_GAP_IN
    e["G2_ok"] = abs(rise_N - r["rise_in"]) <= G2_IN
    e["tilt_ok"] = e["tilt_change_deg"] <= TILT_DEG
    res_env.append(e)

summary = {}
for code, label, _ in CASES:
    es = [e for e in res_env if e["case"] == code]
    summary[code] = {
        "label": label, "n": len(es),
        "rise_err_in": [round(e["rise_N_in"] - e["rise_cmd_in"], 2) for e in es],
        "G2_pass": sum(e["G2_ok"] for e in es), "fell": sum(e["fell"] for e in es),
        "unloaded": sum(e["unloaded_leg"] for e in es),
        "tilt_change_max_deg": max(e["tilt_change_deg"] for e in es),
        "worst_roll_pitch_deg": max(e["worst_abs_roll_pitch_deg"] for e in es),
        "corner_gap_min_in": min(e["corner_gap_min_in"] for e in es),
        "hip_force_max_over_stall": max(e["hip_force_over_stall_p50_p95_max"][2] or 0 for e in es),
        "knee_force_max_over_stall": max(e["knee_force_over_stall_p50_p95_max"][2] or 0 for e in es),
        "sat_tick_frac_max": max(e["sat_tick_frac"] for e in es), "sat_longest_s_max": max(e["sat_longest_s"] for e in es),
        "sink_duty0_mm_max": max(e["sink_duty0_mm"] for e in es)}
res = {"what": "P6a2 PR D pilot (plan step 9): table rise, privileged servo, SLA08 plant", "rows": res_env,
       "summary": summary, "imported": imported, "env_vars": want, "compose_notes": notes, "front": front,
       "ground": ground, "seed": args.seed, "num_envs": N, "step_dt": dt, "physics_dt": pdt, "wall_s": wall_s,
       "nan_seen": nan_seen, "mass_total_kg": float(mass_total[0]), "pin_spec": pin_dr.spec,
       "servo": {"kp_per_s": servo.kp, "force_ff": servo.force_ff, "teacher": teacher.cfg, "hover_in": HOVER_M / IN, "tilt_deg": TILT},
       "gates_yardstick": {"G2_in": G2_IN, "G4_deg": G4_DEG, "G4_gap_in": G4_GAP_IN, "G3_s": G3_S,
                           "tilt_change_deg": TILT_DEG, "unloaded_frac": UNLOADED_FRAC}}
(out_dir / "pilot.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(out_dir / "trace.npz", **{k: np.stack(v) for k, v in tr.items()})
print("SUMMARY", json.dumps(summary, indent=1), flush=True)
env.close()
app.close()
