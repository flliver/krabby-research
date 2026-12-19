#!/usr/bin/env python3
"""P6a2 PR D's check (plan section 4): sn3's table rise on the duty robot, with either servo, over the provisional bands.

The scenario is sn3's (``2026-12-09_sn3_real_stand``): ``sn3_kit.compose``'s table and pads, the robot on its belly on
the table at a hover, its floors placed below the hover toes at sn3's clearances (``sn3_res0.L1_CELL["clear"]`` plus
U(-25, 25) mm per leg, ``floor_clear_in`` at the env's table: world-fixed floors), table 22.5-24 in, rise 2-4 in at
5 mm/s, T_end 5 s at the top, then duty 0 for 3 s. Plant ``A15+B_hw1124_sla08`` in duty mode with the hip pin draws
and the observation contract armed (``KRABBY_DR_HIP_PINS=1``, ``KRABBY_OBS_CONTRACT=1`` and the body command frame it
needs); no leg slop (its constants are the hw1124 leg's; SLA08 slop is its own PR after PR D, Nick 12-18). The hover
is sn3's: the real robot's measured hover counts (``sn3_replay.HOVER``) plus sn3's U(-10, 10)-count draw per joint,
through sn3's count -> angle maps (``sn3_wrapper.CountMaps``) to joint angles, set on the SLA08 plant as they are (the
links are the same; without slop, so without sn3's hanging-sag offsets). The clearances were fitted from those hover
toes, so the floors come out near level; a uniform hover pose would instead put them up to 2.7 in apart (the first
run of this check did, and its legs over the lowest floors never touched down: the teacher ramps the floor offset in
only from a leg's touchdown).

Envs (``--set check``, the same rows and draws for either servo at one seed):
* ``random``: 256 draws from the provisional bands: the duty law, duty cap, delay and arc margin from
  ``DutyActuator``'s own draw, the pins from ``HipPinDR``'s, the sensors and bus from ``ContractSampler``'s, and sn3's
  scenario here (table, rise, table pitch and roll, floor clearances, mass);
* ``centre``: every band at its centre (sn3's nominal scenario: 23.0-in table, 3-in rise, 2.6 deg pitch, the fitted
  floors, 159.3 kg);
* ``corner``: the centre with one band at its low or high end, for every drawn band (``bands_draft.md``) whose ends
  differ: the law's parameters per joint type, the duty cap per type, the delay, the arc margin, the four pin offsets,
  every contract band (via ``contract_obs._band``'s uniform), and the six scenario bands;
* ``mount``: the centre on the measured mount (``hip_pin_dr.MEASURED_MOUNT_2026_12_18``, all six legs).

``--set sweep`` (the posture servo's gain and dead band): the centre at the four table / rise corners, per gain and
dead band in ``--sweep-gains`` x ``--sweep-bands``.

Servos (``--servo``): ``priv`` = ``duty_servo.PrivilegedServo`` (true rods, pins and law; sn3's teacher rule: floor
offsets ramped in from touchdown and the tilt integral); ``posture`` = ``duty_servo.PostureServo`` (q(h_lim) alone,
rods read from ``ContractSampler.evaluate()``: the contract's delayed 20 Hz board frames through the nominal
calibration).

Writes ``check.json`` (per-env rows, the verdict per pass number) and ``trace.npz`` (a per-tick subsample).

  run under the shared GPU lock: python check_rise.py --out DIR --servo priv --headless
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
SN3_DIR = EXPS / "2026-12-09_sn3_real_stand/scripts"
Q_JSON = EXPS / "2026-12-18_p6a2_duty_plant/results/q_sla08_nominal.json"
TASK = "Isaac-Crab-Hex-Omni-Walk-Play-v0"
IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875
RATE_M_S, T_END_S, SETTLE_S, PADS_S, DUTY0_S = 0.005, 5.0, 0.8, 0.2, 3.0
# sn3's scenario (sn3_res0.draw_plant / sn3_train): nominal and bands
L1_CLEAR_IN = (0.235, 1.562, 2.5, 2.125, 1.036, 0.0)    # sn3_res0.L1_CELL["clear"], legs FL FR ML MR RL RR
FIT_TABLE_IN = 23.5                                     # sn3_res0.FIT_TABLE_IN
SCENARIO = {  # name: (centre, lo, hi): uniform draws; the centre is sn3's nominal
    "table_in": (23.0, 22.5, 24.0), "rise_in": (3.0, 2.0, 4.0), "tilt_pitch_deg": (2.6, 1.5, 3.5),
    "tilt_roll_deg": (0.0, -1.0, 1.0), "clear_off_mm": (0.0, -25.0, 25.0), "mass_kg": (159.3, 128.0, 159.3),
    "hover_d_counts": (0.0, -10.0, 10.0)}
# sn3's pass numbers (Nick 12-18: kept)
G2_IN, G2_SHARE, G4_DEG, G4_GAP_IN, G3_S, G3_SHARE, TILT_DEG = 1.0, 0.9, 15.0, -0.5, 0.5, 0.02, 4.0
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
want.pop("KRABBY_OMNI_FACING_OBS_CLIP", None)
want.update({"KRABBY_PLANT": "A15+B_hw1124_sla08", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24_sla08",
             "KRABBY_HEX_SPAWN_Z": "0.964",
             "KRABBY_HEX_USD_PATH": str(REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124sla08.usda"),
             "KRABBY_ACTION_MODE": "duty", "KRABBY_DR_HIP_PINS": "1", "KRABBY_OBS_CONTRACT": "1",
             # the contract needs the body command frame (PR C's smoke_body.py knobs)
             "KRABBY_OMNI_COMMAND_FRAME": "body", "KRABBY_OMNI_BODY_ENVELOPE": "0.05:0.168:0.21",
             "KRABBY_OMNI_BODY_CAP": "0@0.21,0.22@0.105,0.3@0.065", "KRABBY_OMNI_FACING_OBS_ENCODING": "none"})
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
ap.add_argument("--servo", choices=("priv", "posture"), required=True)
ap.add_argument("--set", dest="rowset", choices=("check", "sweep"), default="check")
ap.add_argument("--n-random", type=int, default=256)
ap.add_argument("--kp", type=float, default=None, help="priv: kp (1/s); default duty_servo.PRIV_KP_PER_S")
ap.add_argument("--gain", type=float, default=None, help="posture: duty per m; default duty_servo.POSTURE_GAIN_PER_M")
ap.add_argument("--band-mm", type=float, default=None, help="posture: dead band; default POSTURE_DEAD_BAND_M")
ap.add_argument("--sweep-gains", default="50,100,200,400")
ap.add_argument("--sweep-bands", default="0.5,1,2")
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
from parkour_tasks.crab_hex_forward_task.mdp import contract_obs as co  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import duty_actuator as da  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import duty_servo as ds  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import hip_pin_dr as hpd  # noqa: E402
from parkour_tasks.crab_hex_forward_task.mdp import parkour_actions  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import pin_knobs as pk  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KIT = _load(SN3_DIR / "sn3_kit.py", "_check_sn3_kit")
SN3W = _load(SN3_DIR / "sn3_wrapper.py", "_check_sn3_wrapper")
SN3RP = _load(SN3_DIR / "sn3_replay.py", "_check_sn3_replay")
imported = {n: str(Path(m.__file__).resolve()) for n, m in (
    ("parkour_actions", parkour_actions), ("duty_actuator", da), ("duty_servo", ds), ("hip_pin_dr", hpd),
    ("contract_obs", co), ("pin_knobs", pk), ("sn3_kit", KIT), ("sn3_wrapper", SN3W), ("sn3_replay", SN3RP))}
shared_loaded = sorted({str(getattr(m, "__file__", "") or "") for m in list(sys.modules.values())
                        if str(getattr(m, "__file__", "") or "").startswith(SHARED)})
print("IMPORTED", json.dumps(imported, indent=1), "SHARED", shared_loaded, flush=True)
assert all(v.startswith(str(REPO) + "/") for v in imported.values()), imported
assert not shared_loaded, shared_loaded

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator(device="cpu")
gen.manual_seed(args.seed + 17)


def U(lo, hi, shape=()):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, dtype=torch.float64)


# ---------------------------------------------------------------------------------------------- the rows
def scen_centre():
    return {k: v[0] for k, v in SCENARIO.items()} | {"clear_off_mm": [0.0] * 6, "hover_d_counts": [0.0] * 12}


rows = []
if args.rowset == "check":
    for i in range(args.n_random):
        rows.append({"kind": "random", "band": None, "end": None,
                     "table_in": float(U(*SCENARIO["table_in"][1:])), "rise_in": float(U(*SCENARIO["rise_in"][1:])),
                     "tilt_pitch_deg": float(U(*SCENARIO["tilt_pitch_deg"][1:])),
                     "tilt_roll_deg": float(U(*SCENARIO["tilt_roll_deg"][1:])),
                     "clear_off_mm": [float(x) for x in U(-25.0, 25.0, (6,))],
                     "mass_kg": float(U(*SCENARIO["mass_kg"][1:])),
                     "hover_d_counts": [float(x) for x in U(-10.0, 10.0, (12,))]})
    rows.append({"kind": "centre", "band": None, "end": None, **scen_centre()})
    rows.append({"kind": "mount", "band": "pins.measured_mount", "end": None, **scen_centre()})
else:
    gains = [float(x) for x in args.sweep_gains.split(",")]
    bands = [float(x) for x in args.sweep_bands.split(",")]
    for g in gains:
        for b in bands:
            for t_in in (22.5, 24.0):
                for r_in in (2.0, 4.0):
                    rows.append({"kind": "sweep", "band": None, "end": None, **scen_centre(), "table_in": t_in,
                                 "rise_in": r_in, "gain": g, "band_mm": b})
N_PRE = len(rows)
print(f"[CHECK] servo={args.servo} set={args.rowset} rows before corners {N_PRE}", flush=True)

# ---------------------------------------------------------------------------------------------- the env
# corners need the env's priors; build with a placeholder count, then add the corner rows (the env is built once)
# -> the band list is known from the module priors before the env exists: law priors from the plant's dims
from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_dimensions as dims_mod  # noqa: E402

PRIORS = da.law_priors(dims_mod)
CONTRACT = co.load_contract()


def contract_bands(node, path=""):
    out = []
    if isinstance(node, dict):
        if "centre" in node and "lo" in node and "hi" in node:
            if float(node["hi"]) > float(node["lo"]):
                out.append((path, node))
            return out
        for k, v in node.items():
            out += contract_bands(v, f"{path}.{k}" if path else k)
    return out


CBANDS = [(p, b) for p, b in contract_bands(CONTRACT["sim"]) if p != "board.phase_s"]   # phase: uniform over a period
BANDS = []   # (name, kind, key, lo, hi)
for typ in da.TYPES:
    for name in da.LAW_PARAMS:
        c, lo, hi, _ = PRIORS[typ][name]
        if hi > lo:
            BANDS.append((f"law.{typ}.{name}", "law", (typ, name), lo, hi))
for t, typ in enumerate(da.TYPES):
    c, lo, hi, _ = da.ENV_PRIORS["duty_cap"]
    BANDS.append((f"env.duty_cap.{typ}", "cap", t, lo, hi))
for name in ("delay_s", "arc_margin_rad"):
    c, lo, hi, _ = da.ENV_PRIORS[name]
    BANDS.append((f"env.{name}", "env", name, lo, hi))
PIN_KEY = {"u_in": "du", "d_in": "dd", "r_in": "dr", "phase_deg": "dphase"}
for key in pk.SPEC_KEYS:
    h = float(pk.DEFAULT_HALF_WIDTHS[key])
    BANDS.append((f"pins.{key}", "pin", PIN_KEY[key], -h, h))
for path, b in CBANDS:
    BANDS.append((f"contract.{path}", "contract", path, float(b["lo"]), float(b["hi"])))
for name, (c, lo, hi) in SCENARIO.items():
    BANDS.append((f"scenario.{name}", "scenario", name, lo, hi))
if args.rowset == "check":
    for name, kind, key, lo, hi in BANDS:
        for end, val in (("lo", lo), ("hi", hi)):
            r = {"kind": "corner", "band": name, "end": end, "value": val, **scen_centre()}
            if kind == "scenario":
                r[key] = [val] * 6 if key == "clear_off_mm" else [val] * 12 if key == "hover_d_counts" else val
            rows.append(r)
N = len(rows)
print(f"[CHECK] {N} envs ({len(BANDS)} bands)", flush=True)

torch.manual_seed(args.seed)
np.random.seed(args.seed)
env_cfg = parse_env_cfg(TASK, device=args.device, num_envs=N, use_fabric=True)
env_cfg.seed = args.seed
notes = KIT.compose(env_cfg, episode_s=120.0)
env = gym.make(TASK, cfg=env_cfg)
uw = env.unwrapped
dev = uw.device
term = uw.action_manager.get_term("joint_pos")
duty, pin_dr, contract = term._duty, term._hip_pin_dr, term._contract
assert duty is not None and pin_dr is not None and contract is not None, "duty / pins / contract not armed"
lk = duty.linkage
assert lk.LEG_GEOMETRY == "hw_2026_11_24_sla08", lk.LEG_GEOMETRY
for typ in da.TYPES:
    for name in da.LAW_PARAMS:
        assert tuple(duty.priors[typ][name][:3]) == tuple(PRIORS[typ][name][:3]), (typ, name)
mount = getattr(term, "knee_mount", lk.DEFAULT_KNEE_MOUNT)
robot = uw.scene["robot"]
dt = float(uw.step_dt)
pdt = float(uw.physics_dt)
A = uw.action_manager.total_action_dim
qmap = ds.QMap.from_json(Q_JSON, device=dev)

# ---------------------------------------------------------------------------------------------- draw control
ctl = [i for i, r in enumerate(rows) if r["kind"] != "random"]          # every non-random env sits at the centre ...
corner_of = {i: (r["band"], r["end"]) for i, r in enumerate(rows) if r["kind"] == "corner"}   # ... but its band
band_by_name = {b[0]: b for b in BANDS}
ctl_t = torch.tensor(ctl, dtype=torch.long)
_orig_duty_redraw = duty.redraw


def duty_redraw(env_ids):
    u = _orig_duty_redraw(env_ids)
    ids = set(int(x) for x in torch.as_tensor(env_ids).reshape(-1).tolist())
    for i in ctl:
        if i not in ids:
            continue
        for typ in da.TYPES:
            for name in da.LAW_PARAMS:
                duty.laws[typ].p[name][i] = float(duty.priors[typ][name][0])
        duty.duty_cap[i] = float(da.ENV_PRIORS["duty_cap"][0])
        duty.delay_s[i] = float(da.ENV_PRIORS["delay_s"][0])
        duty.arc_margin[i] = float(da.ENV_PRIORS["arc_margin_rad"][0])
        if i in corner_of:
            name, end = corner_of[i]
            _, kind, key, lo, hi = band_by_name[name]
            v = lo if end == "lo" else hi
            if kind == "law":
                duty.laws[key[0]].p[key[1]][i] = float(v)
            elif kind == "cap":
                duty.duty_cap[i, key] = float(v)
            elif kind == "env" and key == "delay_s":
                duty.delay_s[i] = float(v)
            elif kind == "env":
                duty.arc_margin[i] = float(v)
    return u


duty.redraw = duty_redraw
_orig_pin_reset = pin_dr.reset
pin_refused = {}


def pin_reset(env_ids=None):
    _orig_pin_reset(env_ids)
    for i in ctl:
        r = rows[i]
        off = {"du": 0.0, "dd": 0.0, "dr": 0.0, "dphase": 0.0}
        if r["kind"] == "mount":
            off = dict(hpd.MEASURED_MOUNT_2026_12_18)
        elif i in corner_of and band_by_name[corner_of[i][0]][1] == "pin":
            name, end = corner_of[i]
            _, _, key, lo, hi = band_by_name[name]
            off[key] = lo if end == "lo" else hi
        try:
            pin_dr.set_offsets(torch.tensor([i]), off["du"], off["dd"], off["dr"], off["dphase"])
        except ValueError as exc:                        # a corner past the linkage's dead centre: report, keep nominal
            pin_refused[i] = str(exc)
            pin_dr.set_offsets(torch.tensor([i]))


pin_dr.reset = pin_reset
_orig_band = co._band
_orig_credraw = contract.redraw
CB_STATE = {"ids": None}
# the sampler's own contract dicts (``build_obs_contract`` loads its copy): match them by path
cband_of = {id(b): path for path, b in contract_bands(contract.sim) if path != "board.phase_s"}
assert sorted(cband_of.values()) == sorted(p for p, _ in CBANDS), "the sampler's contract bands differ from the file's"


def band_patch(u, b):
    ids = CB_STATE["ids"]
    if ids is None or id(b) not in cband_of:
        return _orig_band(u, b)
    lo, c, hi = float(b["lo"]), float(b["centre"]), float(b["hi"])
    uc = (c - lo) / (hi - lo) if hi > lo else 0.5
    u2 = u.clone()
    pos = {int(e): k for k, e in enumerate(ids.tolist())}
    name = "contract." + cband_of[id(b)]
    for i in ctl:
        if i not in pos:
            continue
        val = uc
        if i in corner_of and corner_of[i][0] == name:
            val = 0.0 if corner_of[i][1] == "lo" else 1.0
        u2[pos[i]] = val
    return _orig_band(u2, b)


def contract_redraw(ids, *a, **k):
    CB_STATE["ids"] = torch.as_tensor(ids).reshape(-1).cpu()
    try:
        return _orig_credraw(ids, *a, **k)
    finally:
        CB_STATE["ids"] = None


co._band = band_patch
contract.redraw = contract_redraw

# ---------------------------------------------------------------------------------------------- the light sn3 Scene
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
assert legs_term == list(KIT.LEGS), legs_term
hip_ids = [jn.index(f"{leg}_Hip_Femur_RevoluteJoint") for leg in KIT.LEGS]
knee_ids = [jn.index(f"{leg}_Femur_Tibia_RevoluteJoint") for leg in KIT.LEGS]
assert hip_ids == list(term._pitch_joint_ids) and knee_ids == list(term._knee_joint_ids)
fem_ids = [bn.index(f"{leg}_Femur") if f"{leg}_Femur" in bn else bn.index(f"{leg}_Hip") for leg in KIT.LEGS]
knee_sign = term._knee_sign
front = sc.calibrate_front()


def terrain_probe(xy):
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
plant_total = masses.sum(dim=1).to(dev)
body_mass0 = masses[:, 0].clone().to(dev)


def col(key):
    return torch.tensor([r[key] for r in rows], dtype=torch.float32, device=dev)


table_in, rise_in = col("table_in"), col("rise_in")
mass_kg = col("mass_kg")
clear_off_in = torch.tensor([r["clear_off_mm"] for r in rows], dtype=torch.float32, device=dev) / 25.4
h_start = table_in * IN + ROOT_ABOVE_BELLY_M
h_cmd = h_start + rise_in * IN
assert float(h_cmd.max()) <= qmap.h_range[1]
assert tuple(SN3W.LEGS) == tuple(KIT.LEGS), (SN3W.LEGS, KIT.LEGS)

# sn3's hover: the robot's measured counts + the draw, through sn3's maps (hips; knees left convention)
hover_counts = (torch.tensor([SN3RP.HOVER[j] for j in SN3W.JOINTS], dtype=torch.float64)[None, :]
                + torch.tensor([r["hover_d_counts"] for r in rows], dtype=torch.float64))
hover_ang = SN3W.CountMaps().angles_left(hover_counts).to(dev)
jp = robot.data.default_joint_pos.clone()
jp[:, hip_ids] = hover_ang[:, :6].float()
jp[:, knee_ids] = (hover_ang[:, 6:] * knee_sign).float()
ids_all = torch.arange(N, device=dev)
KIT.START.update({"z_ground": sc.z_ground.clone(),
                  "q_table": sc.table_quat(col("tilt_pitch_deg").cpu(), col("tilt_roll_deg").cpu()),
                  "top_rel": table_in * IN, "joint_pos": jp,
                  "body_mass": body_mass0 + (mass_kg - plant_total)})
zero = torch.zeros((N, A), device=dev)
KIT.DONE["flag"] = torch.ones(N, dtype=torch.bool, device=dev)
uw.step(zero)                                            # the reset: sn3_start_event places table and robot
KIT.DONE["flag"] = torch.zeros(N, dtype=torch.bool, device=dev)
mass_total = robot.root_physx_view.get_masses().sum(dim=1).to(dev)
assert bool(((mass_total - mass_kg).abs() < 0.05).all()), "the mass draw did not land"
assert bool(term._rod_sync_needed.all()), "the rods synced before the pins were set"
pins = pin_dr.pins

# the controlled envs landed where asked
for i in ctl[:3]:
    assert all(abs(float(duty.laws[t].p["v_max"][i, 0]) - float(duty.priors[t]["v_max"][0])) < 1e-5 or
               corner_of.get(i, ("",))[0] == f"law.{t}.v_max" for t in da.TYPES), i


def stall_force(p, cap):
    d0 = p["dead_band"]
    share = ((cap - d0) / (1.0 - d0)).clamp(0.0, 1.0)
    return torch.minimum(share * p["f_stall"], p["k_f"] * (p["i_lim"] - p["i_idle"]))


# ---------------------------------------------------------------------------------------------- measurements
def rod_loads():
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


def contract_rods():
    """The contract's rods (m) in the term's leg order, its stop bits (N,)."""
    raw, bits, _ = contract.evaluate()
    return (raw["hip_rod"][:, contract.inv_perm["hip"]], raw["knee_rod"][:, contract.inv_perm["knee"]], bits)


t_wall = time.time()
for _ in range(int(round(SETTLE_S / dt))):
    uw.step(zero)
toe0 = sc.toe_bottom_z()
clear_fit = torch.tensor(L1_CLEAR_IN, device=dev)[None, :] + clear_off_in
clear_eff = (clear_fit - (FIT_TABLE_IN - table_in[:, None])).clamp_min(0.0)     # sn3_res0.floor_clear_in
floors = toe0 - clear_eff * IN
f_leg = floors.mean(dim=1, keepdim=True) - floors
sc.place_pads(ids_all, floors)
floor_rel = floors - sc.z_ground.reshape(-1)[:, None].to(floors.dtype)       # vs the ground q(h)'s h is measured from
print(f"[CHECK] floors above the ground, centre env: {[round(float(x) / IN, 2) for x in floor_rel[N_PRE - 2]]} in "
      f"(mean {float(floor_rel.mean()) / IN:.2f} in over all envs)", flush=True)
for _ in range(int(round(PADS_S / dt))):
    uw.step(zero)

if args.servo == "priv":
    servo = ds.PrivilegedServo(lk, qmap, tick_s=dt, kp_per_s=ds.PRIV_KP_PER_S if args.kp is None else args.kp)
    servo_cfg = {"kp_per_s": servo.kp, "force_ff": servo.force_ff}
else:
    if args.rowset == "sweep":
        cfgs = sorted({(r["gain"], r["band_mm"]) for r in rows})
        servos = {c: ds.PostureServo(lk, qmap, gain_per_m=c[0], dead_band_m=c[1] / 1000.0) for c in cfgs}
        cfg_mask = {c: torch.tensor([(r["gain"], r["band_mm"]) == c for r in rows], device=dev)[:, None]
                    for c in cfgs}
        servo_cfg = {"sweep": [list(c) for c in cfgs]}
    else:
        servo = ds.PostureServo(lk, qmap, gain_per_m=ds.POSTURE_GAIN_PER_M if args.gain is None else args.gain,
                                dead_band_m=ds.POSTURE_DEAD_BAND_M if args.band_mm is None else args.band_mm / 1000.0)
        servo_cfg = {"gain_per_m": servo.gain, "dead_band_m": servo.band}
teacher = ds.TeacherRule(N, dev)
teacher.reset(slice(None), f_leg)
z0 = robot.data.root_pos_w[:, 2].clone()
gaps0 = sc.corner_gaps().mean(dim=1)
r0, p0 = sc.roll_pitch()
t_ramp = (h_cmd - h_start) / RATE_M_S
t_end = t_ramp + T_END_S
n_N = int(math.ceil(float(t_end.max()) / dt)) + 1
n_0 = int(round(DUTY0_S / dt))
active = torch.ones(N, dtype=torch.bool, device=dev)
unl_run = torch.zeros((N, 6), device=dev)
unl_max = torch.zeros((N, 6), device=dev)
unl_run_lo = torch.zeros((N, 6), device=dev)      # the same, counted only once the belly has left the table (not G3)
unl_max_lo = torch.zeros((N, 6), device=dev)
tilt_abs = torch.zeros(N, device=dev)
tilt_dev = torch.zeros(N, device=dev)
gap_min = torch.full((N,), float("inf"), device=dev)
gapN = torch.full((N,), float("nan"), device=dev)
z_end_N = torch.full((N,), float("nan"), device=dev)
lift_t = torch.full((N,), float("nan"), device=dev)
stop_ticks = torch.zeros(N, device=dev)
stop_bits_seen = torch.zeros(N, dtype=torch.long, device=dev)
ph_all = []
err_h_all, err_k_all = [], []
tr = {k: [] for k in ("t", "z", "roll", "pitch", "gap_mean", "h_lim", "duty_h", "duty_k", "rod_h", "rod_k", "tgt_h",
                      "tgt_k", "read_h", "read_k", "f_h", "f_k", "load_frac")}
nan_seen = False
for kt in range(n_N + n_0):
    t = kt * dt
    lf = sc.load_frac(mass_total)
    gaps = sc.corner_gaps()
    lifted = (gaps > 0.1 * IN).all(dim=1)
    lift_t = torch.where(torch.isnan(lift_t) & lifted, torch.full_like(lift_t, t), lift_t)
    teacher.step(t, lf, lifted, pivot_dz())
    f_h, f_k = rod_loads()
    read_h, read_k, bits = contract_rods()
    h_lim = torch.minimum(h_start + RATE_M_S * (t + dt), h_cmd)
    h_lim_next = torch.minimum(h_start + RATE_M_S * (t + 2 * dt), h_cmd)
    cap_h, cap_k = duty.duty_cap[:, 0:1], duty.duty_cap[:, 1:2]
    if args.servo == "priv":
        out = servo.duty(teacher.heights(h_lim, t), teacher.heights(h_lim_next, t + dt), term._hip_rod_len,
                         term._knee_rod_len, f_h, f_k, duty.laws["hip"].p, duty.laws["knee"].p, cap_h, cap_k,
                         hip_pins=pins, mount=mount)
        sat_h, sat_k = out["hip"]["saturated"], out["knee"]["saturated"]
        dh_raw, dk_raw = out["hip"]["duty"], out["knee"]["duty"]
    elif args.rowset == "sweep":
        dh_raw = torch.zeros((N, 6), device=dev, dtype=read_h.dtype)
        dk_raw = torch.zeros_like(dh_raw)
        sat_h = torch.zeros((N, 6), dtype=torch.bool, device=dev)
        sat_k = torch.zeros_like(sat_h)
        for c, sv in servos.items():
            o = sv.duty(h_lim, read_h, read_k, cap_h, cap_k, mount=mount)
            m = cfg_mask[c]
            dh_raw = torch.where(m, o["hip"]["duty"], dh_raw)
            dk_raw = torch.where(m, o["knee"]["duty"], dk_raw)
            sat_h = torch.where(m, o["hip"]["saturated"], sat_h)
            sat_k = torch.where(m, o["knee"]["saturated"], sat_k)
        out = {"rod_h_tgt": o["rod_h_tgt"], "rod_k_tgt": o["rod_k_tgt"]}
    else:
        out = servo.duty(h_lim, read_h, read_k, cap_h, cap_k, mount=mount)
        sat_h, sat_k = out["hip"]["saturated"], out["knee"]["saturated"]
        dh_raw, dk_raw = out["hip"]["duty"], out["knee"]["duty"]
    ending = active & (t >= t_end)
    if bool(ending.any()):
        z_end_N = torch.where(ending, robot.data.root_pos_w[:, 2], z_end_N)
        gapN = torch.where(ending, gaps.mean(dim=1), gapN)
        active = active & ~ending
    on = active[:, None]
    dh = torch.where(on, dh_raw, torch.zeros_like(dh_raw))
    dk = torch.where(on, dk_raw, torch.zeros_like(dk_raw))
    phase = torch.where(active, torch.where(t < t_ramp, 0, 1), 2)
    ph_all.append((phase.cpu(), f_h.abs().cpu(), f_k.abs().cpu(), (sat_h & on).cpu(), (sat_k & on).cpu()))
    err_h_all.append(torch.where(on, read_h - term._hip_rod_len, torch.full_like(read_h, float("nan"))).float().cpu())
    err_k_all.append(torch.where(on, read_k - term._knee_rod_len, torch.full_like(read_k, float("nan"))).float().cpu())
    stop_ticks += (active & (bits != 0)).float()
    stop_bits_seen |= torch.where(active, bits, torch.zeros_like(bits))
    uw.step(action(dh, dk))
    lf = sc.load_frac(mass_total)
    touched = torch.isfinite(teacher.t_td)
    unl_run = torch.where(active[:, None] & touched & (lf < UNLOADED_FRAC), unl_run + dt, torch.zeros_like(unl_run))
    unl_max = torch.maximum(unl_max, unl_run)
    after_lo = active[:, None] & touched & torch.isfinite(lift_t)[:, None] & (lf < UNLOADED_FRAC)
    unl_run_lo = torch.where(after_lo, unl_run_lo + dt, torch.zeros_like(unl_run_lo))
    unl_max_lo = torch.maximum(unl_max_lo, unl_run_lo)
    rr, pp = sc.roll_pitch()
    tilt_abs = torch.maximum(tilt_abs, torch.maximum(rr.abs(), pp.abs()))
    tilt_dev = torch.where(active, torch.maximum(tilt_dev, torch.maximum((rr - r0).abs(), (pp - p0).abs())), tilt_dev)
    gmin = sc.corner_gaps()
    gap_min = torch.minimum(gap_min, gmin.min(dim=1).values)
    nan_seen |= not bool(torch.isfinite(robot.data.joint_pos).all())
    if kt % 5 == 0:
        for key, val in (("t", torch.full((1,), t)), ("z", robot.data.root_pos_w[:, 2]), ("roll", rr), ("pitch", pp),
                         ("gap_mean", gmin.mean(dim=1)), ("h_lim", h_lim), ("duty_h", dh), ("duty_k", dk),
                         ("rod_h", term._hip_rod_len), ("rod_k", term._knee_rod_len), ("tgt_h", out["rod_h_tgt"]),
                         ("tgt_k", out["rod_k_tgt"]), ("read_h", read_h), ("read_k", read_k), ("f_h", f_h),
                         ("f_k", f_k), ("load_frac", lf)):
            tr[key].append(val.detach().float().cpu().numpy().copy())
z_final = robot.data.root_pos_w[:, 2].clone()
wall_s = time.time() - t_wall
stall_h = stall_force(duty.laws["hip"].p, duty.duty_cap[:, 0:1]).cpu()
stall_k = stall_force(duty.laws["knee"].p, duty.duty_cap[:, 1:2]).cpu()

# ---------------------------------------------------------------------------------------------- results
PH = torch.stack([x[0] for x in ph_all])
PFH, PFK = (torch.stack([x[j] for x in ph_all]) for j in (1, 2))
PSH, PSK = (torch.stack([x[j] for x in ph_all]) for j in (3, 4))
EH, EK = torch.stack(err_h_all), torch.stack(err_k_all)
PHASES = ("rise", "powered_hold", "duty0")


def qs(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return [None, None, None]
    return [float(torch.quantile(x, 0.5)), float(torch.quantile(x, 0.95)), float(x.max())]


def by_phase(i):
    out = {}
    for k, name in enumerate(PHASES):
        m = PH[:, i] == k
        out[name] = {"ticks": int(m.sum()), "hip_force_n": qs(PFH[m, i].flatten()), "knee_force_n": qs(PFK[m, i].flatten()),
                     "hip_force_over_stall": qs((PFH[m, i] / stall_h[i]).flatten()),
                     "knee_force_over_stall": qs((PFK[m, i] / stall_k[i]).flatten()),
                     "hip_sat_frac": float(PSH[m, i].any(-1).float().mean()) if bool(m.any()) else None,
                     "knee_sat_frac": float(PSK[m, i].any(-1).float().mean()) if bool(m.any()) else None}
    return out


STOP_NAMES = {v: k for k, v in co.STOP_BITS.items()}
res_env = []
for i, r in enumerate(rows):
    rise_gap = float(gapN[i] - gaps0[i]) / IN
    e = {**r, "env": i,
         "pins_offsets": {k: [round(float(v), 3) for v in pin_dr.offsets[i, a:b]] for k, (a, b) in hpd.DRAW_COLS.items()},
         "pin_refused": pin_refused.get(i),
         "rise_gap_in": rise_gap, "rise_root_in": float(z_end_N[i] - z0[i]) / IN,
         "rise_err_in": rise_gap - r["rise_in"],
         "sink_duty0_mm": 1000 * float(z_end_N[i] - z_final[i]),
         "lift_off_s": None if math.isnan(float(lift_t[i])) else float(lift_t[i]),
         "worst_abs_roll_pitch_deg": math.degrees(float(tilt_abs[i])),
         "tilt_change_deg": math.degrees(float(tilt_dev[i])),
         "corner_gap_min_in": float(gap_min[i]) / IN,
         "longest_unloaded_s": float(unl_max[i].max()),
         "longest_unloaded_leg": int(unl_max[i].argmax()),
         "longest_unloaded_after_liftoff_s": float(unl_max_lo[i].max()),
         "floors_f_leg_in": [round(float(x) / IN, 3) for x in f_leg[i]],
         "floors_above_ground_in": [round(float(x) / IN, 3) for x in floor_rel[i]],
         "hip_stall_n": round(float(stall_h[i].mean()), 1), "knee_stall_n": round(float(stall_k[i].mean()), 1),
         "phases": by_phase(i),
         "read_err_mm": {"hip": qs((EH[:, i].abs() * 1000).flatten()), "knee": qs((EK[:, i].abs() * 1000).flatten()),
                         "hip_signed_mean": float(torch.nanmean(EH[:, i]) * 1000)},
         "stop_tick_frac": float(stop_ticks[i]) / max(1.0, float((PH[:, i] < 2).sum())),
         "contract_truth": {k: [round(float(x), 3) for x in contract.truth[k][i]] for k in ("pot_lo", "pot_hi", "play",
                                                                                          "drift", "dz", "cpm")},
         "stop_bits": sorted(STOP_NAMES[b] for b in STOP_NAMES if int(stop_bits_seen[i]) & b)}
    e["G2_ok"] = abs(e["rise_err_in"]) <= G2_IN
    e["G3_unloaded"] = e["longest_unloaded_s"] >= G3_S
    e["G4_fell"] = e["worst_abs_roll_pitch_deg"] > G4_DEG or e["corner_gap_min_in"] < G4_GAP_IN
    e["tilt_ok"] = e["tilt_change_deg"] <= TILT_DEG
    res_env.append(e)


def verdict(es_rand, es_all, es_centre):
    n = len(es_rand)
    if n == 0:
        return None
    g2 = sum(e["G2_ok"] for e in es_rand) / n
    g3 = sum(e["G3_unloaded"] for e in es_rand) / n
    g3_lo = sum(e["longest_unloaded_after_liftoff_s"] >= G3_S for e in es_rand) / n
    falls = [e["env"] for e in es_all if e["G4_fell"]]
    tilt = [e["tilt_change_deg"] for e in es_centre]
    return {"G2": {"share_within_1in": g2, "pass": g2 >= G2_SHARE, "n": n},
            "G3": {"share_unloaded_ge_0p5s": g3, "pass": g3 <= G3_SHARE, "n": n,
                   "not_a_gate_share_after_liftoff": g3_lo},
            "G4": {"falls": len(falls), "fall_envs": falls, "pass": not falls, "n": len(es_all)},
            "tilt_centre": {"tilt_change_deg": tilt, "pass": all(x <= TILT_DEG for x in tilt)}}


rand = [e for e in res_env if e["kind"] == "random"]
cen = [e for e in res_env if e["kind"] == "centre"]
res = {"what": "P6a2 PR D check: sn3's table rise on the duty robot", "servo": args.servo, "servo_cfg": servo_cfg,
       "set": args.rowset, "verdict": verdict(rand, res_env, cen), "rows": res_env, "bands": [b[:2] + b[3:] for b in BANDS],
       "imported": imported, "env_vars": want, "compose_notes": notes, "front": front, "ground": ground,
       "seed": args.seed, "num_envs": N, "step_dt": dt, "physics_dt": pdt, "wall_s": wall_s, "nan_seen": nan_seen,
       "pin_spec": pin_dr.spec, "pin_refused": pin_refused,
       "teacher": teacher.cfg if args.servo == "priv" else None,
       "scenario": {"hover": "sn3_replay.HOVER + hover_d_counts through sn3_wrapper.CountMaps", "rate_m_s": RATE_M_S, "t_end_s": T_END_S, "duty0_s": DUTY0_S,
                    "bands": SCENARIO, "l1_clear_in": L1_CLEAR_IN, "fit_table_in": FIT_TABLE_IN},
       "pass_numbers": {"G2_in": G2_IN, "G2_share": G2_SHARE, "G4_deg": G4_DEG, "G4_gap_in": G4_GAP_IN, "G3_s": G3_S,
                        "G3_share": G3_SHARE, "tilt_change_deg": TILT_DEG, "unloaded_frac": UNLOADED_FRAC}}
(out_dir / "check.json").write_text(json.dumps(res, indent=1))
sel = sorted(set([i for i, r in enumerate(rows) if r["kind"] != "random"] + list(range(min(32, N)))))
np.savez_compressed(out_dir / "trace.npz", env_ids=np.array(sel),
                    **{k: (np.stack(v)[:, 0] if k == "t" else np.stack(v)[:, sel]) for k, v in tr.items()})
print("VERDICT", json.dumps(res["verdict"], indent=1), "wall", round(wall_s), flush=True)
env.close()
app.close()
