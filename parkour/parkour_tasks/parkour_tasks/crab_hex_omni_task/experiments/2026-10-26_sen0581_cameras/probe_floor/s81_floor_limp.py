"""PLAN step 9 part (b): the LIMP DROP -- drives off, from a roll x pitch grid, ~3 s of free fall / collapse.

A standalone driver (no eval-harness wrapper: there is no policy and no command schedule to reproduce). One env per
grid cell, all cells in one process, on the omni walk-play env (``Isaac-Crab-Hex-Omni-Walk-Play-v0``) under the row
env of the launch (the F19 p3b base row env: ring geometry, plant A15+B, 0 kg):
  * the env is built and reset normally (its own spawn: tile, xy), then every env is written to ONE start state:
    joints = the plant's default (mid-stroke walking stance), zero velocity, root orientation = quat_from_euler_xyz(
    roll, pitch, 0) of its cell, root z = the floor + GAP - the lowest point of the posed robot (crab.usda link meshes
    by probe_cpu FK at the default joints, rotated): the robot starts at rest with its lowest point GAP (5 mm) above
    the highest terrain point under it (a ``raycast_mesh`` grid over +-1.8 m, as sh_table_core.sh_start does). At
    roll = pitch = 0 this is the walking stance with the feet just off the ground;
  * DRIVES OFF: every joint's PhysX drive stiffness and damping written to 0 (the implicit hip-pitch / knee drives),
    and the explicit cam-shaft and hip-yaw tracking actuators' stiffness / damping tensors zeroed (their torque is
    then 0); zero actions. ``applied_torque`` is logged to prove it (all-zero is the expected record);
  * TERMINATIONS: both terms are still computed every step and LOGGED (``crab_failure`` and
    ``terminate_episode_no_goals``, whose 1.5 rad roll / pitch cut has no knob), but return False (the latter keeps
    only its time-out, never reached): every cell runs the full ``--seconds``; the per-cell episode length the env
    WOULD have run under each term is recorded (so the grid can include 85-90 deg);
  * per step (the PRE-step state, plus the final state): root pose, joint pos, body_pos_w, the camera-envelope terrain
    clearance (floor_hook.FloorRecorder), the terms' raw values, max |applied torque|.

    <isaac python> -B s81_floor_limp.py --headless --out DIR [--tag limp] [--angles 0,15,30,45,60,75,85,90]
        [--seconds 3.0] [--gap 0.005] [--seed 1] [--task Isaac-Crab-Hex-Omni-Walk-Play-v0]
Writes DIR/<tag>_floor.npz + DIR/<tag>_floor.json ("complete": true) + DIR/<tag>_terrain_mesh.npz.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Isaac-Crab-Hex-Omni-Walk-Play-v0")
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="limp")
ap.add_argument("--angles", default="0,15,30,45,60,75,85,90", help="magnitudes (deg); both signs are run")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--gap", type=float, default=0.005)
ap.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
KRABBY_ENV = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAMP / "probe_cpu"))
import floor_hook  # noqa: E402
import parkour_tasks  # noqa: E402,F401
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz  # noqa: E402
from isaaclab.utils.warp import raycast_mesh  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from usd_model import LINKS, CrabModel  # noqa: E402


def main() -> int:
    t_start = time.time()
    mags = sorted({abs(float(a)) for a in args.angles.split(",") if a.strip()})
    vals = sorted({s * m + 0.0 for m in mags for s in (-1.0, 1.0)})          # + 0.0: no -0
    cells = [(r, p) for r in vals for p in vals]
    E = len(cells)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=E)
    env_cfg.seed = int(args.seed)
    env_cfg.episode_length_s = float(args.seconds) + 5.0
    changes = {"seed": args.seed, "episode_length_s": env_cfg.episode_length_s}
    try:
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.commands.base_velocity.debug_vis = False
    except AttributeError:
        pass
    env_cfg.curriculum = None
    if getattr(env_cfg, "parkours", None) is not None:
        env_cfg.parkours.base_parkour.freeze_terrain_levels = True
        env_cfg.parkours.base_parkour.debug_vis = False
    ev = getattr(env_cfg, "events", None)
    for name in ("push_by_setting_velocity",):
        if ev is not None and getattr(ev, name, None) is not None:
            setattr(ev, name, None)
            changes[f"events.{name}"] = None
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    u = env.unwrapped
    robot = u.scene["robot"]
    dev = u.device
    tm = u.termination_manager
    tnames = list(tm._term_names)
    logs = {"crab_failure": [], "total_terminates": []}
    now = {}
    for nm in tnames:
        cfg = tm._term_cfgs[tnames.index(nm)]
        orig = cfg.func

        def wrapped(env_, _orig=orig, _nm=nm, **kw):
            raw = _orig(env_, **kw).bool()
            now[_nm] = raw
            if _nm == "total_terminates":
                return env_.episode_length_buf >= env_.max_episode_length
            return torch.zeros_like(raw)

        cfg.func = wrapped
    env.reset()

    # ---- start state
    jn = list(robot.joint_names)
    q0 = robot.data.default_joint_pos.clone()
    m = CrabModel()
    P = m.fk_body(q0[:1].cpu().numpy().astype(np.float64), jn)
    V, _, vid, _ = m.tri_soup()
    Vb = np.zeros_like(V)
    for i, n in enumerate(LINKS):
        sel = vid == i
        R, p = P[n]
        Vb[sel] = V[sel] @ R[0].T + p[0]
    Vb_t = torch.as_tensor(Vb, dtype=torch.float32, device=dev)
    rp0 = robot.data.root_pos_w.clone()
    roll = torch.tensor([math.radians(c[0]) for c in cells], device=dev)
    pitch = torch.tensor([math.radians(c[1]) for c in cells], device=dev)
    quat = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
    nv = Vb_t.shape[0]
    zrot = quat_apply(quat.reshape(E, 1, 4).expand(E, nv, 4).reshape(-1, 4),
                      Vb_t.reshape(1, nv, 3).expand(E, nv, 3).reshape(-1, 3)).reshape(E, nv, 3)[..., 2]
    zmin = zrot.min(dim=1).values
    key, mesh = floor_hook.terrain_mesh(u)
    g = torch.arange(-1.8, 1.8001, 0.05, device=dev)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    starts = torch.zeros(E, grid.shape[0], 3, device=dev)
    starts[..., :2] = rp0[:, None, :2] + grid[None]
    starts[..., 2] = rp0[:, None, 2] + 10.0
    dirs = torch.zeros_like(starts)
    dirs[..., 2] = -1.0
    hz = raycast_mesh(starts.reshape(-1, 3).contiguous(), dirs.reshape(-1, 3).contiguous(), mesh=mesh)[0][:, 2]
    hz = hz.reshape(E, -1)
    hz_f = torch.where(torch.isfinite(hz), hz, torch.full_like(hz, float("nan")))
    floor = torch.nan_to_num(hz_f, nan=-1e9).max(dim=1).values
    floor_min = torch.nan_to_num(hz_f, nan=1e9).min(dim=1).values
    z0 = floor + float(args.gap) - zmin
    pose = torch.cat([torch.stack([rp0[:, 0], rp0[:, 1], z0], -1), quat], -1)
    ids = torch.arange(E, device=dev)
    robot.write_root_pose_to_sim(pose, ids)
    robot.write_root_velocity_to_sim(torch.zeros(E, 6, device=dev), ids)
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=ids)
    # ---- drives off
    nj = len(jn)
    robot.write_joint_stiffness_to_sim(torch.zeros(E, nj, device=dev))
    robot.write_joint_damping_to_sim(torch.zeros(E, nj, device=dev))
    acts = {}
    for an, act in robot.actuators.items():
        rec_a = {"class": type(act).__name__, "joints": list(getattr(act, "joint_names", []))}
        for attr in ("stiffness", "damping"):
            t = getattr(act, attr, None)
            if isinstance(t, torch.Tensor):
                rec_a[f"{attr}_before_max"] = float(t.abs().max())
                t.zero_()
        acts[an] = rec_a
    # refresh the link poses of the written state (PhysX kinematics + a 1e-6 s data timestamp bump) so the k = 0
    # record's body_pos_w is the written pose, not the reset spawn
    u.sim.forward()
    robot.update(1e-6)
    rec = floor_hook.FloorRecorder(u, out, args.tag, record_traj=True, body_stride=1)
    n_steps = int(round(args.seconds / float(u.step_dt)))
    adim = int(u.action_manager.total_action_dim)
    a0 = torch.zeros(E, adim, device=dev)
    tq = []
    t_loop = time.time()
    for k in range(n_steps):
        rec.on_step()
        env.step(a0)
        for nm in logs:
            logs[nm].append(now.get(nm, torch.zeros(E, dtype=torch.bool, device=dev)).cpu().numpy().copy())
        tq.append(robot.data.applied_torque.abs().max(dim=1).values.cpu().numpy())
    rec.on_step()                                   # the final state (n_steps + 1 states in all)
    wall_loop = time.time() - t_loop
    cf = np.stack(logs["crab_failure"])
    tt = np.stack(logs["total_terminates"])

    def first(a):
        return [int(np.flatnonzero(a[:, i])[0]) + 1 if a[:, i].any() else None for i in range(a.shape[1])]

    ep_cf, ep_tt = first(cf), first(tt)
    cell_rec = [dict(env=i, roll_deg=c[0], pitch_deg=c[1], z0=float(z0[i]), floor_z=float(floor[i]),
                     floor_range_m=float(floor[i] - floor_min[i]), zmin_body_rotated=float(zmin[i]),
                     episode_len_steps_crab_failure=ep_cf[i], episode_len_steps_no_goals=ep_tt[i],
                     episode_len_steps_run=n_steps) for i, c in enumerate(cells)]
    meta = dict(part="b", driver="s81_floor_limp.py", task=args.task, krabby_env=KRABBY_ENV, cells=cell_rec,
                angles_deg=vals, seconds=args.seconds, n_steps=n_steps, step_dt=float(u.step_dt), gap_m=args.gap,
                env_changes=changes, actuators_zeroed=acts, applied_torque_absmax=float(np.max(tq)),
                start_joint_pos=q0[0].cpu().numpy().tolist(), terrain_mesh_key=key, loop_wall_s=round(wall_loop, 2),
                total_wall_s=round(time.time() - t_start, 2),
                episode_len_rule="first step (1-based) at which the term's ORIGINAL value fired; None = never within "
                                 "the run; the run itself always lasts n_steps",
                euler="quat_from_euler_xyz(roll, pitch, 0) (isaaclab; R = Rz Ry Rx), the convention "
                      "terminate_episode_no_goals reads back with euler_xyz_from_quat")
    rec.finalize(meta, dict(crab_failure_raw=cf, total_terminates_raw=tt, applied_torque_absmax=np.stack(tq),
                            cell_roll_deg=np.array([c[0] for c in cells]), cell_pitch_deg=np.array([c[1] for c in cells])))
    print(f"[S81FLOOR] limp: {E} cells x {n_steps} steps in {wall_loop:.1f} s; max |applied torque| "
          f"{float(np.max(tq)):.3g}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        sys.stdout.flush()
        app.close()
    sys.exit(rc)
