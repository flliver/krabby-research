"""PLAN step 5 (GPU, Kit): the SEN0581 rig's first Isaac run -- smoke and correctness checks. WRITTEN, NOT YET RUN.

Launch through ``s81_smoke.sh`` (memory-capped scope, knobs in the launch env before Kit starts). Each ``--check``
is independent; checks that share an env build run in one process (``a b c``), the others alone (``d``, ``e``):

(a) TRACKED LINK POSES: after a capture, every robot target's mesh pose inside the multi-mesh caster
    (``_mesh_positions_w`` / ``_mesh_orientations_w``) vs the articulation's own ``body_pos_w`` / ``body_quat_w`` of
    that link (two different PhysX views of the same rigid body). Pass: max position error <= 1 mm (the rotation
    error is reported). This is the "targets mis-track" quiet failure of PLAN step 2 (FACTS simsensor M1).
(b) FOOTPADS ARE HIT: footpads are ``purpose=guide`` Cubes; with ``update_mesh_ids`` on, count per probe camera the
    captured frames whose first-hit mesh is a footpad on >= 2 pixels. Pass: every side candidate S1-S4 (both sides)
    has at least one such frame, and the CPU cast of (c) agrees on which sampled frames show a footpad.
(c) ISAAC vs CPU, per candidate camera (S0-S4 / C0 sides, E1 / E2 / C0 ends): the Isaac frame (sensor OFF: the raw
    radial cast) against an INDEPENDENT CPU cast -- warp on the CPU, the ``crab.usda`` link meshes parsed as text and
    posed by forward kinematics from the SAME joint state (``probe_cpu/usd_model.py``, verified to 0.013 mm), the
    FULL mesh set plus the terrain trimesh around the robot, and the camera pose / pixel rays computed from
    ``cameras_s81.yaml`` by code in THIS file (not ``omni_camera_s81``). Compared at the capture instant: the probe
    cameras are lazy phased cameras (cast at the read), and the robot state is read at the same moment. Pass per
    camera: median ``|d_isaac - d_cpu|`` <= 5 mm and first-hit class agreement >= 99 %, both over OFF-EDGE pixels
    (3x3 CPU neighbourhood of one class with a depth range < 0.05 m). Classes are TIE-AWARE: each leg's Hip and Femur
    count as one class (crab.usda gives them coincident surfaces -- on CPU per-link casts 30-41 % of S0-S2 robot-hit
    rays tie MR/RR Hip vs Femur to < 0.1 mm, so either label is a tie-break in both casters; run1 failed on exactly
    that); the fine-class agreement is still reported. Also (c2): with the rig launched sensor-off and
    timing-off, the rig term's delivered frame equals ``normalise(geometry_only(raw))`` of the same capture.
(d) COST: ms per policy step at 192 envs, the rig's four poses cast at 100x100 vs 50x50 and with 26 (full) vs 14
    (culled) meshes -- 16 eager phased probe cameras, each ``_update_buffers_impl`` timed with CUDA syncs; plus the
    rig's four sensor-model terms (run twice by the launcher: BINN 1 and 2) and the plain ``env.step`` wall time.
    Recorded, not gated (PLAN step 5). Run with no other GPU job up (audit item 16).
(e) SENSOR-ON TIMING: the rig with the sensor model, timing and extrinsics on, ``episode_length_s`` forced short so
    ~300 steps span >= 2 resets per env. Logged per step and (env, camera): capture count / time / episode, drops,
    the drawn fps / phase / drop probability, the term's ``now`` / delivered capture time / latency / episode draws,
    the extrinsic jitter, the delivered validity. Pass when ALL hold:
    * rates: inter-capture intervals are whole multiples of the drawn period (+- one physics step), the estimated
      rate matches the drawn fps within 0.5 % + dt / span per (env, camera, episode), rates differ across (env, camera)
      (std > 1.5 Hz: not 16.7 Hz everywhere), and missing grid slots never exceed the logged drops;
    * phases: each episode's first capture sits on its drawn phase grid (+- one physics step) and the drawn
      phase / period fills every quartile (>= 10 % each);
    * delivery: the delivered capture time equals an exact reconstruction from the capture log (the newest capture
      of the CURRENT episode with ``t + L <= now``), ages lie in ``[L, L + 1/fps + step_dt]`` up to the logged
      drops / repeats (audit items 3, 14), and a step with nothing deliverable returns an all-invalid frame;
    * resets: >= 2 per env; the frame right after a reset is all-invalid (ring cleared); fps, phase, latency, near
      gate, sigma0 and the extrinsic jitter all re-drawn at every reset.

The v0 BITWISE replay (done criterion 1) is NOT here: the orchestrator replays one F19 student eval row on the v0 rig
through the existing eval path (``gate_row.sh``, saved row's manifest shape and seed) and compares the raw npz.

    <isaac python> s81_smoke.py --headless --check a b c|d|e --out JSON [--num-envs N] [--steps K] [--episode-s S]
Writes ``{..., "complete": true}`` (complete LAST); exit 0 when written. The verdict is per check (``pass``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SEN0581 campaign PLAN step 5: s81 rig smoke + correctness checks.")
parser.add_argument("--task", default="Isaac-Crab-Hex-Omni-Student-Play-v0")
parser.add_argument("--check", nargs="+", choices=("a", "b", "c", "d", "e"), required=True)
parser.add_argument("--num-envs", type=int, default=None, help="default: 8 (a/b/c), 192 (d), 32 (e)")
parser.add_argument("--steps", type=int, default=None, help="default: 150 (a/b/c), 120 (d), 300 (e)")
parser.add_argument("--warmup", type=int, default=20, help="(d) steps before timing")
parser.add_argument("--episode-s", type=float, default=2.0, help="(e) forced episode length (s)")
parser.add_argument("--action-amp", type=float, default=0.3, help="sinusoidal action amplitude (moves the legs)")
parser.add_argument("--cpu-frames", type=int, default=6, help="(c) CPU-cast frames per probe camera")
parser.add_argument("--probe-targets", choices=("full", "culled_side"), default="full",
                    help="(a/b/c) the Isaac probe cameras' target list; the CPU cast always uses the full mesh set "
                         "(PLAN audit item 4: run culled_side if the step-5 benchmark picks culling)")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
GROUPS = {"geom": {"a", "b", "c"}, "bench": {"d"}, "timing": {"e"}}
_mode = [k for k, v in GROUPS.items() if set(args.check) <= v]
if not _mode:
    raise SystemExit(f"--check {args.check}: combine only checks that share a build ({list(GROUPS.values())})")
MODE = _mode[0]
app = AppLauncher(args).app

R = Path(__file__).resolve().parents[7]
PT = R / "parkour" / "parkour_tasks"
for p in (PT, R / "parkour"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
CAMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMP / "probe_cpu"))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import warp as wp  # noqa: E402
import yaml  # noqa: E402

import parkour_tasks  # noqa: E402,F401  (registers the gym ids)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as s81  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex.omni_s81_rig import add_probe_cameras, probe_camera  # noqa: E402
from parkour_tasks.crab_hex_omni_task.mdp import omni_s81_math as s81m  # noqa: E402
from parkour_tasks.crab_hex_omni_task.mdp.omni_s81_depth import S81_EXTRINSICS_EVENT  # noqa: E402

SPEC_YAML = CAMP / "cameras_s81.yaml"
TOL_POS_M = 1e-3
TOL_DEPTH_MEDIAN_M = 5e-3
MIN_CLASS_AGREE = 0.99
EDGE_JUMP = 0.05
T_EPS = 1e-4


# ================================================================================ shared helpers
def out_write(out: dict) -> None:
    out.pop("complete", None)
    out["complete"] = True                      # LAST key
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=False, default=float))
    print(f"[s81 smoke] wrote {args.out}", flush=True)


def actions(u, k: int) -> torch.Tensor:
    """A smooth per-joint sinusoid (legs move, the robot mostly stays up): amp sin(2 pi f k dt + phi)."""
    n, a = u.num_envs, u.action_manager.total_action_dim
    g = torch.Generator(device="cpu").manual_seed(1234)
    phi = (torch.rand(n, a, generator=g) * 2 * math.pi).to(u.device)
    f = (0.5 + torch.rand(n, a, generator=g)).to(u.device)
    return args.action_amp * torch.sin(2 * math.pi * f * k * u.step_dt + phi)


def obs_group(obs, group: str) -> torch.Tensor:
    if isinstance(obs, dict) and group in obs:
        return obs[group]
    raise KeyError(f"observation group {group!r} missing (got {list(obs) if isinstance(obs, dict) else type(obs)})")


def term_of(u, group: str):
    """The (only) term instance of an observation group (private manager attrs: smoke-only)."""
    return u.observation_manager._group_obs_term_cfgs[group][0].func


def rig_knobs() -> dict:
    """The launch env's camera knobs (READ only -- the process env is never written after Kit starts)."""
    return s81.parse_camera_knobs(os.environ)


def build(num_envs: int, *, probes=None, probe_kw=None, episode_s=None):
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=num_envs)
    env_cfg.seed = args.seed
    if episode_s is not None:
        env_cfg.episode_length_s = float(episode_s)
    if probes:
        add_probe_cameras(env_cfg.scene, probes, **(probe_kw or {}))
    env = gym.make(args.task, cfg=env_cfg)
    return env, env_cfg


# ================================================================================ independent camera model (c)
def yaml_cameras() -> dict:
    """``name -> (lens (3,), yaw_deg, pitch_deg, hfov, vfov)`` straight from cameras_s81.yaml with this file's own
    rules (NOT omni_camera_s81): sides +y given, hwleft mirrored; ends per face; C0 per ``rigs.control``."""
    y = yaml.safe_load(SPEC_YAML.read_text())
    c, sen = y["candidates"], y["sensor"]
    hf, vf = float(sen["fov_deg"]["h"]), float(sen["fov_deg"]["v"])
    out = {}
    for k in ("S0", "S1", "S2", "S3", "S4"):
        L = np.array(c[k]["lens"], float)
        toe, pit = float(c[k]["toe_deg"]), float(c[k]["pitch_deg"])
        out[f"{k}_hwright"] = (L, 90.0 + toe, pit, hf, vf)
        out[f"{k}_hwleft"] = (L * np.array([1, -1, 1]), -(90.0 + toe), pit, hf, vf)
    for k in ("E1", "E2"):
        pit = float(c[k]["pitch_deg"])
        out[f"{k}_hwrear"] = (np.array(c[k]["lens_hwrear"], float), 0.0, pit, hf, vf)
        out[f"{k}_hwfront"] = (np.array(c[k]["lens_hwfront"], float), 180.0, pit, hf, vf)
    # rigs.control (text rule): sides (0.146, +-0.645, 0.10) yaw +-90 pitch 54; ends at the E2 lenses, pitch 55
    out["C0_hwright"] = (np.array([0.146, 0.645, 0.10]), 90.0, 54.0, hf, vf)
    out["C0_hwleft"] = (np.array([0.146, -0.645, 0.10]), -90.0, 54.0, hf, vf)
    out["C0e_hwrear"] = (np.array(c["E2"]["lens_hwrear"], float), 0.0, 55.0, hf, vf)
    out["C0e_hwfront"] = (np.array(c["E2"]["lens_hwfront"], float), 180.0, 55.0, hf, vf)
    return out


def pixel_dirs_body(yaw, pitch, hfov, vfov, rows, cols) -> np.ndarray:
    """``(rows*cols, 3)`` unit ray directions in the body frame, row-major (row = image down, col = image right),
    pixel centres; optical axis f = (cos p cos y, cos p sin y, -sin p), right r = (sin y, -cos y, 0), down = f x r."""
    yr, pr = math.radians(yaw), math.radians(pitch)
    f = np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), -math.sin(pr)])
    r = np.array([math.sin(yr), -math.cos(yr), 0.0])
    dn = np.cross(f, r)
    cu = ((np.arange(cols) + 0.5) / cols * 2 - 1) * math.tan(math.radians(hfov) / 2)
    cv = ((np.arange(rows) + 0.5) / rows * 2 - 1) * math.tan(math.radians(vfov) / 2)
    U, V = np.meshgrid(cu, cv, indexing="xy")
    d = f[None, None] + U[..., None] * r + V[..., None] * dn
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d.reshape(-1, 3)


@wp.kernel
def _cpu_cast(mesh: wp.uint64, origin: wp.vec3, dirs: wp.array(dtype=wp.vec3), tmax: float,
              out_t: wp.array(dtype=float), out_face: wp.array(dtype=wp.int32)):
    tid = wp.tid()
    q = wp.mesh_query_ray(mesh, origin, dirs[tid], tmax)
    if q.result:
        out_t[tid] = q.t
        out_face[tid] = q.face
    else:
        out_t[tid] = 1.0e30
        out_face[tid] = -1


class CpuScene:
    """crab.usda link meshes (text-parsed, FK-posed) + the terrain trimesh, cast with warp on the CPU."""

    def __init__(self, terrain_mesh, usd_path_used: str):
        import usd_model  # probe_cpu (numpy only)
        self.um = usd_model
        if Path(usd_path_used).resolve() != Path(usd_model.USD).resolve():
            raise RuntimeError(f"the env spawns {usd_path_used}, the CPU model parses {usd_model.USD}: not the same meshes")
        self.model = usd_model.CrabModel()
        self.tv = np.asarray(terrain_mesh.vertices, np.float64)
        self.tf = np.asarray(terrain_mesh.faces, np.int64)
        self.tc = self.tv[self.tf].mean(axis=1)
        self.labels = list(usd_model.LINKS) + ["ground"]

    def frame(self, q, joint_names, root_pos, root_quat, origin_w, dirs_w, tmax):
        """``(depth (R,), label (R,) str-coded int; -1 miss)`` for one env / camera."""
        P = self.model.fk_body(np.asarray(q, np.float64)[None], list(joint_names))
        Pw = self.model.to_world(P, np.asarray(root_pos, np.float64)[None], np.asarray(root_quat, np.float64)[None])
        V, T, C, off = [], [], [], 0
        for i, name in enumerate(self.um.LINKS):
            Vl, Tl = self.model.geom[name]
            Rw, pw = Pw[name]
            V.append(Vl @ Rw[0].T + pw[0])
            T.append(Tl + off)
            C.append(np.full(len(Tl), i))
            off += len(Vl)
        near = np.linalg.norm(self.tc[:, :2] - np.asarray(root_pos)[None, :2], axis=1) < 4.5
        tf = self.tf[near]
        used, inv = np.unique(tf.ravel(), return_inverse=True)
        V.append(self.tv[used])
        T.append(inv.reshape(-1, 3) + off)
        C.append(np.full(len(tf), len(self.um.LINKS)))
        V, T, C = np.concatenate(V), np.concatenate(T), np.concatenate(C)
        mesh = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3, device="cpu"),
                       indices=wp.array(T.ravel().astype(np.int32), dtype=wp.int32, device="cpu"))
        n = len(dirs_w)
        ot = wp.zeros(n, dtype=float, device="cpu")
        of = wp.zeros(n, dtype=wp.int32, device="cpu")
        wp.launch(_cpu_cast, dim=n, inputs=[mesh.id, wp.vec3(*origin_w.astype(np.float32)),
                                            wp.array(dirs_w.astype(np.float32), dtype=wp.vec3, device="cpu"),
                                            float(tmax), ot, of], device="cpu")
        t, face = ot.numpy().astype(np.float64), of.numpy()
        lab = np.where(face >= 0, C[np.clip(face, 0, None)], -1)
        d = np.where(face >= 0, t, np.inf)
        return d, lab


def qmat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_angle_deg(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
    dot = (qa * qb).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2 * torch.acos(dot))


# ================================================================================ (a) (b) (c)
def run_geom(out: dict) -> None:
    n = args.num_envs or 8
    steps = args.steps or 150
    knobs = rig_knobs()
    ycams = yaml_cameras()
    rows, names, tgts = [], {}, {}
    for key in ycams:
        cand, hw = key.split("_", 1)
        cand = "C0" if cand == "C0e" else cand
        nm = f"probe_{key}"
        rows.append(probe_camera(nm, cand, hw, targets=args.probe_targets, update_mesh_ids=True))
        names[nm] = key
        # the camera's OWN target list: its mesh ids index into it (the CPU cast always uses the full set)
        tgts[nm] = [s81.link_name(p) for p in s81.targets_for(hw, args.probe_targets)]
    env, env_cfg = build(n, probes=rows, probe_kw={"phased": True, "capture_on_physics_step": False})
    u = env.unwrapped
    robot = u.scene["robot"]
    usd_used = env_cfg.scene.robot.spawn.usd_path
    terrain = getattr(getattr(u.scene, "terrain", None), "terrain_generator_class", None)
    if terrain is None or getattr(terrain, "terrain_mesh", None) is None:
        raise RuntimeError("no terrain_generator_class.terrain_mesh on the scene terrain (check (c) needs the ground)")
    cpu = CpuScene(terrain.terrain_mesh, usd_used) if "c" in args.check else None
    body_names = list(robot.body_names)
    tgt_body = {nm: {i: body_names.index(t) for i, t in enumerate(tl) if t != "ground"} for nm, tl in tgts.items()}
    pad_ids = {nm: [i for i, t in enumerate(tl) if t.endswith("_Footpad")] for nm, tl in tgts.items()}
    tgt_to_cpu = ({nm: np.array([cpu.labels.index(t) for t in tl]) for nm, tl in tgts.items()}
                  if cpu is not None else None)
    cpu_pad = np.array([cpu.labels.index(t) for t in cpu.labels if t.endswith("_Footpad")]) if cpu is not None else None
    # tie-aware classes: <tag>_Femur -> <tag>_Hip (coincident surfaces); a miss (-1) indexes the last slot, which stays -1
    coarse = None
    if cpu is not None:
        coarse = np.arange(len(cpu.labels) + 1)
        coarse[-1] = -1
        for i, t in enumerate(cpu.labels):
            if t.endswith("_Femur"):
                coarse[i] = cpu.labels.index(t[: -len("_Femur")] + "_Hip")
    A = {"pos_err_max_m": 0.0, "rot_err_max_deg": 0.0, "n_compared": 0, "worst": None}
    B = {nm: {"frames": 0, "frames_pad2": 0} for nm in names}
    C = {nm: {"absdd": [], "agree": 0, "agree_fine": 0, "n_off_edge": 0, "frames": 0, "cpu_pad_frames": 0,
              "isaac_pad_frames": 0, "pad_disagree": 0} for nm in names}
    C2 = {"checked": False}
    rig_check = (knobs["rig"] != s81.V0_RIG) and (not knobs["sensor"]) and (not knobs["timing"])
    if rig_check:
        C2 = {"checked": True, "max_abs_diff": 0.0, "frames": 0}
    env.reset()
    for k in range(steps):
        obs, *_ = env.step(actions(u, k))
        alive = (u.episode_length_buf > 0)
        jp, jn = robot.data.joint_pos, robot.joint_names
        rp, rq = robot.data.root_pos_w, robot.data.root_quat_w
        bp, bq = robot.data.body_pos_w, robot.data.body_quat_w
        for nm, key in names.items():
            cam = u.scene[nm]
            c0 = cam.capture_count.clone()
            d = cam.data                                           # lazy: due envs cast NOW, at this state
            new = ((cam.capture_count - c0) > 0) & alive
            ids = new.nonzero().squeeze(-1)
            if ids.numel() == 0:
                continue
            # (a) tracked link poses (the caster refreshes every env's mesh poses on each cast call)
            mp, mq = cam._mesh_positions_w[ids], cam._mesh_orientations_w[ids]
            for i, b in tgt_body[nm].items():
                e = (mp[:, i] - bp[ids, b]).norm(dim=-1)
                a = quat_angle_deg(mq[:, i], bq[ids, b])
                if float(e.max()) > A["pos_err_max_m"]:
                    A["worst"] = {"camera": nm, "link": tgts[nm][i], "err_m": float(e.max())}
                A["pos_err_max_m"] = max(A["pos_err_max_m"], float(e.max()))
                A["rot_err_max_deg"] = max(A["rot_err_max_deg"], float(a.max()))
                A["n_compared"] += int(ids.numel())
            # (b) footpads
            mids = d.image_mesh_ids[ids, ..., 0].long()
            npad = torch.zeros(ids.numel(), dtype=torch.long, device=mids.device)
            for pid in pad_ids[nm]:
                npad += (mids == pid).flatten(1).sum(1)
            B[nm]["frames"] += int(ids.numel())
            B[nm]["frames_pad2"] += int((npad >= 2).sum())
            # (c) CPU cast
            if cpu is not None and C[nm]["frames"] < args.cpu_frames:
                lens, yaw, pit, hf, vf = ycams[key]
                hh, ww = cam.image_shape
                dirs_b = pixel_dirs_body(yaw, pit, hf, vf, hh, ww)
                for j in ids.tolist()[: max(0, args.cpu_frames - C[nm]["frames"])]:
                    Rw = qmat(rq[j].cpu().numpy())
                    org = rp[j].cpu().numpy() + Rw @ lens
                    dirs_w = dirs_b @ Rw.T
                    dc, lc = cpu.frame(jp[j].cpu().numpy(), jn, rp[j].cpu().numpy(), rq[j].cpu().numpy(), org, dirs_w,
                                       s81.CAST_MAX_DISTANCE_M)
                    di = d.output["distance_to_camera"][j, ..., 0].reshape(-1).double().cpu().numpy()
                    mi = d.image_mesh_ids[j, ..., 0].reshape(-1).long().cpu().numpy()
                    li = np.where(mi >= 0, tgt_to_cpu[nm][np.clip(mi, 0, None)], -1)
                    # off-edge mask on the CPU image: one class in the 3x3 window and a depth range < EDGE_JUMP
                    lt = torch.from_numpy(coarse[lc].reshape(hh, ww).astype(np.float64))[None, None]
                    dt_ = torch.from_numpy(np.where(np.isfinite(dc), dc, 10.0).reshape(hh, ww))[None, None]
                    same = (F.max_pool2d(lt, 3, 1, 1) == -F.max_pool2d(-lt, 3, 1, 1))[0, 0]
                    flat = ((F.max_pool2d(dt_, 3, 1, 1) + F.max_pool2d(-dt_, 3, 1, 1))[0, 0] < EDGE_JUMP)
                    off = (same & flat).reshape(-1).numpy()
                    both = off & np.isfinite(dc) & np.isfinite(di)
                    C[nm]["absdd"].extend(np.abs(di[both] - dc[both]).tolist())
                    C[nm]["agree"] += int((coarse[li[off]] == coarse[lc[off]]).sum())
                    C[nm]["agree_fine"] += int((li[off] == lc[off]).sum())
                    C[nm]["n_off_edge"] += int(off.sum())
                    C[nm]["frames"] += 1
                    n_cpu, n_isa = int(np.isin(lc, cpu_pad).sum()), int(np.isin(li, cpu_pad).sum())
                    C[nm]["cpu_pad_frames"] += int(n_cpu >= 2)
                    C[nm]["isaac_pad_frames"] += int(n_isa >= 2)
                    # a clear disagreement only (>= 3 px on one side, none on the other): a 1-2 px footpad on the
                    # image border may legitimately round either way
                    C[nm]["pad_disagree"] += int((n_cpu >= 3 and n_isa == 0) or (n_isa >= 3 and n_cpu == 0))
        # (c2) the rig term, sensor-off + timing-off: delivered == normalise(geometry_only(raw)) of this step's capture
        if rig_check and "c" in args.check:
            for role, attr, group in zip(s81.CAMERA_ROLES, s81.CAMERA_ATTRS, s81.DEPTH_GROUPS):
                term = term_of(u, group)
                ids = term.last_new_ids
                ids = ids[alive[ids]] if ids.numel() else ids
                if ids.numel() == 0:
                    continue
                raw = u.scene[attr].data.output["distance_to_camera"][ids][..., 0]
                if term.binn == 2:
                    raw, _ = s81m.bin2x2_masked(raw)
                dd, vv = s81m.geometry_only(raw, far_run=term.far_run)
                want = torch.stack([s81m.normalise(dd, vv, far_run=term.far_run, floor=s81.DEPTH_NORM_FLOOR_M),
                                    vv.float()], dim=1)
                got = obs_group(obs, group)[ids]
                C2["max_abs_diff"] = max(C2["max_abs_diff"], float((got - want).abs().max()))
                C2["frames"] += int(ids.numel())
    side = [nm for nm, key in names.items() if key.split("_")[0] in ("S1", "S2", "S3", "S4")]
    if "a" in args.check:
        A["pass"] = A["n_compared"] > 0 and A["pos_err_max_m"] <= TOL_POS_M
        out["a_tracked_link_poses"] = A
    if "b" in args.check:
        b_ok = all(B[nm]["frames_pad2"] > 0 for nm in side)
        if "c" in args.check:
            b_ok = b_ok and all(C[nm]["pad_disagree"] == 0 for nm in names)
        out["b_footpads_hit"] = {"per_camera": B, "side_cameras": side, "pass": bool(b_ok)}
    if "c" in args.check:
        per = {}
        for nm, v in C.items():
            med = float(np.median(v["absdd"])) if v["absdd"] else None
            agr = v["agree"] / v["n_off_edge"] if v["n_off_edge"] else None
            per[nm] = {"frames": v["frames"], "median_abs_dd_m": med, "p95_abs_dd_m":
                       float(np.percentile(v["absdd"], 95)) if v["absdd"] else None, "class_agree_off_edge": agr,
                       "fine_class_agree_off_edge": v["agree_fine"] / v["n_off_edge"] if v["n_off_edge"] else None,
                       "n_off_edge": v["n_off_edge"], "cpu_pad_frames": v["cpu_pad_frames"],
                       "isaac_pad_frames": v["isaac_pad_frames"],
                       "pass": bool(v["frames"] > 0 and med is not None and med <= TOL_DEPTH_MEDIAN_M
                                    and agr is not None and agr >= MIN_CLASS_AGREE)}
        if C2.get("checked"):
            C2["pass"] = C2["frames"] > 0 and C2["max_abs_diff"] <= 1e-6
        out["c_isaac_vs_cpu"] = {"per_camera": per, "rig_term_sensor_off": C2,
                                 "pass": all(p["pass"] for p in per.values()) and C2.get("pass", True)}
    out["rig_knobs"] = knobs
    env.close()


# ================================================================================ (d)
class _TimedTerm:
    """Wraps an observation-term instance with CUDA-synced wall timing (forwards ``reset`` and attributes)."""

    def __init__(self, inner, acc: dict, key: str):
        self.inner, self.acc, self.key = inner, acc, key

    def __call__(self, *a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = self.inner(*a, **kw)
        torch.cuda.synchronize()
        self.acc[self.key] = self.acc.get(self.key, 0.0) + time.perf_counter() - t0
        return r

    def reset(self, env_ids=None):
        return self.inner.reset(env_ids=env_ids)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _time_cast(cam, acc: dict, calls: dict, key: str) -> None:
    orig = cam._update_buffers_impl

    def timed(env_ids):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        orig(env_ids)
        torch.cuda.synchronize()
        acc[key] = acc.get(key, 0.0) + time.perf_counter() - t0
        calls[key] = calls.get(key, 0) + 1
    cam._update_buffers_impl = timed            # instance attribute: _update_outdated_buffers finds it first


def run_bench(out: dict) -> None:
    n = args.num_envs or 192
    steps = args.steps or 120
    knobs = rig_knobs()
    if knobs["rig"] == s81.V0_RIG:
        raise RuntimeError("(d) needs an s81 rig in the launch env (KRABBY_OMNI_CAMERA_RIG)")
    rig = s81.rig_cameras(knobs["rig"])
    rows, cfgs = [], {}
    for grid in (100, 50):
        for mode in ("full", "culled_side"):
            for role, spec in rig.items():
                nm = f"bench_{role}_{grid}_{mode}"
                rows.append({"name": nm, "lens": spec["pos"], "yaw_deg": spec["yaw_deg"],
                             "pitch_down_deg": spec["pitch_down_deg"], "grid": (grid, grid), "fov": "nominal",
                             "targets": mode, "hw": spec["hw"], "data_types": [s81.DEPTH_DATA_TYPE],
                             "update_mesh_ids": False})
                cfgs[nm] = (grid, mode)
    env, _ = build(n, probes=rows, probe_kw={"phased": True, "capture_on_physics_step": True})
    u = env.unwrapped
    env.reset()
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    for k in range(args.warmup):
        env.step(zero)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(steps):
        env.step(zero)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) / steps * 1e3
    cast, calls, terms = {}, {}, {}
    for nm in cfgs:
        _time_cast(u.scene[nm], cast, calls, nm)
    for role, attr, group in zip(s81.CAMERA_ROLES, s81.CAMERA_ATTRS, s81.DEPTH_GROUPS):
        _time_cast(u.scene[attr], cast, calls, attr)
        cfg = u.observation_manager._group_obs_term_cfgs[group][0]
        cfg.func = _TimedTerm(cfg.func, terms, group)
    for k in range(steps):
        env.step(zero)
    per_cfg = {}
    for (grid, mode) in {(g, m) for g, m in cfgs.values()}:
        keys = [nm for nm, gm in cfgs.items() if gm == (grid, mode)]
        per_cfg[f"{grid}x{grid}_{mode}"] = {
            "ms_per_policy_step_4cams": sum(cast.get(k, 0.0) for k in keys) / steps * 1e3,
            "cast_calls_per_step_4cams": sum(calls.get(k, 0) for k in keys) / steps,
            "meshes_per_camera": {r: len(s81.targets_for(rig[r]["hw"], mode)) for r in s81.CAMERA_ROLES}}
    out["d_cost"] = {
        "num_envs": int(u.num_envs), "steps": steps, "rig": knobs["rig"], "binn": knobs["binn"],
        "env_step_ms_untimed_all_cameras": step_ms, "per_config": per_cfg,
        "rig_cast_ms_per_step": {a: cast.get(a, 0.0) / steps * 1e3 for a in s81.CAMERA_ATTRS},
        "rig_term_ms_per_step": {g: terms.get(g, 0.0) / steps * 1e3 for g in s81.DEPTH_GROUPS},
        "gpu": torch.cuda.get_device_name(), "pass": True, "note": "recorded, not gated (PLAN step 5)"}
    out["rig_knobs"] = knobs
    env.close()


# ================================================================================ (e)
def run_timing(out: dict) -> None:
    n = args.num_envs or 32
    steps = args.steps or 300
    knobs = rig_knobs()
    if knobs["rig"] == s81.V0_RIG or not (knobs["sensor"] and knobs["timing"]):
        raise RuntimeError("(e) needs an s81 rig with KRABBY_OMNI_S81_SENSOR / _TIMING on (the defaults)")
    env, _ = build(n, episode_s=args.episode_s)
    u = env.unwrapped
    dt_phys, dt_pol = float(u.physics_dt), float(u.step_dt)
    ext = u.event_manager.get_term_cfg(S81_EXTRINSICS_EVENT).func if knobs["extrinsics"] else None
    roles = list(zip(s81.CAMERA_ROLES, s81.CAMERA_ATTRS, s81.DEPTH_GROUPS))
    keys = ("count", "ctime", "cep", "drops", "resets", "fps", "period", "phase", "pdrop", "now", "t_del", "lat",
            "near", "sigma0", "valid_sum", "jit_p0", "jit_r0")
    log = {r: {k: [] for k in keys} for r, _a, _g in roles}
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    obs, _ = env.reset()

    def snap(obs):
        for role, attr, group in roles:
            cam, term, L = u.scene[attr], term_of(u, group), log[role]
            L["count"].append(cam.capture_count.cpu().numpy().copy())
            L["ctime"].append(cam.capture_time.double().cpu().numpy().copy())
            L["cep"].append(cam.capture_episode.cpu().numpy().copy())
            L["drops"].append(cam.drop_count.cpu().numpy().copy())
            L["resets"].append(cam.reset_count.cpu().numpy().copy())
            L["fps"].append(cam.fps.double().cpu().numpy().copy())
            L["period"].append(cam.period.double().cpu().numpy().copy())
            L["phase"].append(cam.phase.double().cpu().numpy().copy())
            L["pdrop"].append(cam.frame_drop_prob.double().cpu().numpy().copy())
            L["now"].append(term.now.double().cpu().numpy().copy())
            L["t_del"].append(term.delivered_t_capture.double().cpu().numpy().copy())
            L["lat"].append(term.latency.double().cpu().numpy().copy())
            L["near"].append(term.episode_draws["near_m"].double().cpu().numpy().copy())
            L["sigma0"].append(term.episode_draws["sigma0_m"].double().cpu().numpy().copy())
            L["valid_sum"].append(obs_group(obs, group)[:, 1].flatten(1).sum(1).cpu().numpy().copy())
            if ext is not None:
                L["jit_p0"].append(ext.pos_jitter[attr][:, 0].double().cpu().numpy().copy())
                L["jit_r0"].append(ext.rot_jitter[attr][:, 0].double().cpu().numpy().copy())
            else:
                L["jit_p0"].append(np.zeros(u.num_envs))
                L["jit_r0"].append(np.zeros(u.num_envs))

    snap(obs)
    for k in range(steps):
        obs, *_ = env.step(zero)
        snap(obs)
    res = {"num_envs": int(u.num_envs), "steps": steps, "episode_s": args.episode_s, "dt_phys": dt_phys,
           "dt_policy": dt_pol, "per_role": {}}
    all_fps_est, all_phase_frac = [], []
    fails = {"rate": 0, "grid": 0, "missing_gt_drops": 0, "phase": 0, "deliver_mismatch": 0, "age_below_L": 0,
             "age_unexplained": 0, "not_cleared": 0, "invalid_frame": 0, "draw_not_refreshed": 0, "few_resets": 0,
             "multi_capture": 0}
    age_plain_out, age_n = 0, 0
    for role, _a, _g in roles:
        L = {k: np.stack(v) for k, v in log[role].items()}      # (S+1, N)
        for e in range(u.num_envs):
            res_ep = L["resets"][:, e]
            if len(np.unique(res_ep)) < 3:                       # the initial episode + >= 2 resets
                fails["few_resets"] += 1
            caps = {}                                            # episode -> [(step, t)]
            dc = np.diff(L["count"][:, e])
            fails["multi_capture"] += int((dc > 1).sum())
            for s in np.nonzero(dc > 0)[0] + 1:
                caps.setdefault(int(L["cep"][s, e]), []).append((int(s), float(L["ctime"][s, e])))
            episodes = sorted(set(res_ep.tolist()))
            prev_draw = None
            for ep in episodes:
                steps_ep = np.nonzero(res_ep == ep)[0]
                s0 = int(steps_ep[0])
                fps, per, ph, lat = (float(L[k][s0, e]) for k in ("fps", "period", "phase", "lat"))
                draw = (fps, ph, lat, float(L["near"][s0, e]), float(L["sigma0"][s0, e]), float(L["jit_p0"][s0, e]))
                if prev_draw is not None and any(a == b for a, b in list(zip(draw, prev_draw))[: (6 if ext else 5)]):
                    fails["draw_not_refreshed"] += 1
                prev_draw = draw
                T = [t for _s, t in caps.get(ep, [])]
                all_phase_frac.append(ph / per)
                if T:
                    m0 = round((T[0] - ph) / per)
                    if m0 < 0 or not (-T_EPS <= T[0] - ph - m0 * per <= dt_phys + T_EPS):
                        fails["phase"] += 1
                if len(T) >= 4:
                    gaps = np.diff(T)
                    m = np.maximum(np.round(gaps / per), 1)
                    if np.any(np.abs(gaps - m * per) > dt_phys + T_EPS):
                        fails["grid"] += 1
                    fps_est = float(m.sum() / (T[-1] - T[0]))
                    all_fps_est.append(fps_est)
                    # each capture lands within one physics step after its grid point, so the span is off by < dt
                    if abs(fps_est - fps) / fps > 0.005 + (dt_phys + T_EPS) / (T[-1] - T[0]):
                        fails["rate"] += 1
                    # drops of THIS episode: from its first snapshot (post-reset) to the next reset step's (whose
                    # pre-reset substeps still belong to this episode)
                    s_end = min(int(steps_ep[-1]) + 1, L["drops"].shape[0] - 1)
                    drops_ep = int(L["drops"][s_end, e] - L["drops"][s0, e])
                    if int((m - 1).sum()) > drops_ep:
                        fails["missing_gt_drops"] += 1
                # delivery: reconstruct, step by step
                if s0 > 0 and L["resets"][s0 - 1, e] != ep:          # the step right after a reset
                    if not math.isnan(L["t_del"][s0, e]) or L["valid_sum"][s0, e] != 0:
                        fails["not_cleared"] += 1
                capl = caps.get(ep, [])
                for s in steps_ep:
                    now = float(L["now"][s, e])
                    seen = [t for cs, t in capl if cs <= s]
                    ok = [t for t in seen if t + lat <= now + 1e-6]
                    want = max(ok) if ok else float("nan")
                    got = float(L["t_del"][s, e])
                    if (math.isnan(want) != math.isnan(got)) or (not math.isnan(want) and abs(want - got) > 1e-5):
                        fails["deliver_mismatch"] += 1
                    if math.isnan(got):
                        if L["valid_sum"][s, e] != 0:
                            fails["invalid_frame"] += 1
                        continue
                    age = now - got
                    age_n += 1
                    if age < lat - T_EPS:
                        fails["age_below_L"] += 1
                    if age > lat + per + dt_pol + T_EPS:
                        age_plain_out += 1
                        nxt = [t for t in seen if t > got]
                        g = (round((nxt[0] - got) / per) - 1) if nxt else int((now - lat - got) // per)
                        if age > lat + (1 + max(g, 0)) * per + dt_pol + T_EPS:
                            fails["age_unexplained"] += 1
    fps_std = float(np.std(all_fps_est)) if all_fps_est else 0.0
    q = np.histogram(np.asarray(all_phase_frac), bins=4, range=(0.0, 1.0))[0] / max(1, len(all_phase_frac))
    res.update({"fails": fails, "fps_est_std_hz": fps_std, "fps_est_mean_hz": float(np.mean(all_fps_est))
                if all_fps_est else None, "n_rate_samples": len(all_fps_est), "phase_quartile_share": q.tolist(),
                "ages_n": age_n, "ages_outside_plain_bound_share": age_plain_out / max(1, age_n)})
    res["pass"] = (all(v == 0 for v in fails.values()) and fps_std > 1.5 and bool((q >= 0.10).all())
                   and age_n > 0 and len(all_fps_est) > 0)
    out["e_sensor_on_timing"] = res
    out["rig_knobs"] = knobs
    env.close()


def main() -> int:
    t0 = time.time()
    out = {"tool": "s81_smoke.py", "task": args.task, "checks": list(args.check), "mode": MODE,
           "spec_version": s81.SPEC_VERSION, "seed": args.seed,
           "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}}
    {"geom": run_geom, "bench": run_bench, "timing": run_timing}[MODE](out)
    out["wall_s"] = time.time() - t0
    out["all_pass"] = all(v.get("pass", True) for k, v in out.items() if isinstance(v, dict) and "pass" in v)
    out_write(out)
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:  # noqa: BLE001 -- print before the Kit teardown can hang
        import traceback

        traceback.print_exc()
    finally:
        app.close()
    sys.exit(rc)
