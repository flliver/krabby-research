"""PLAN step 9 floor-strike probe -- the Isaac-side recorder (imported AFTER Kit by the s81_floor_*.py entry points).

Telemetry only: no collider, no sensor, no RNG draw, no environment write. Per recorded step (the PRE-step state, i.e.
exactly the state an eval harness records at index t before ``env.step``), for every env and every candidate camera
of ``results/envelopes.npz``:
  * the envelope corners in the world (root pose x body-frame corners: the cameras are rigid on the body);
  * the terrain height directly below each corner: a world-down cast against the run's terrain warp mesh (the height
    scanner's ``RayCaster.meshes`` entry -- the same lookup the eval harness uses for ``terrain_z``), started 5 m above
    the corner (a corner sunk into a block reads a NEGATIVE clearance), and, when a kinematic table is present (the
    stand-net table test), max(mesh, table top) inside the table's footprint;
  * ``c_min`` = min over the camera's corners of (corner z - terrain z below it)  [headline: includes the lowest point]
    ``c_low`` = (z - terrain z) at the envelope's LOWEST corner (the PLAN wording: "the lowest point ... to the
    terrain directly below it"); corners within LOW_TIE_M (1 mm) of the lowest z count as tied lowest points and the
    smallest clearance among them is taken. No terrain below (a cast miss) = +inf.
Optionally the trajectory itself (root pose, joint pos every step, body_pos_w every ``body_stride`` steps) for parts
whose driver does not save it. The terrain mesh (points + triangle indices) is dumped once, so read_floor.py can
recompute a sample of the casts independently on the CPU.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENVELOPES = HERE / "results" / "envelopes.npz"
LOW_TIE_M = 1.0e-3


def terrain_mesh(unwrapped):
    from isaaclab.sensors.ray_caster import RayCaster  # noqa: PLC0415

    scanner = unwrapped.scene.sensors.get("height_scanner")
    key = scanner.cfg.mesh_prim_paths[0] if scanner is not None else "/World/ground"
    return key, RayCaster.meshes[key]


class FloorRecorder:
    def __init__(self, unwrapped, out_dir: Path, tag: str, *, record_traj: bool, body_stride: int = 1,
                 table=None, envelopes: Path = ENVELOPES):
        self.u = unwrapped
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.record_traj = record_traj
        self.body_stride = max(1, int(body_stride))
        self.table = table                       # dict(asset=RigidObject, size=(x, y, z)) or None
        ev = np.load(envelopes)
        self.names = [str(s) for s in ev["names"]]
        dev = unwrapped.device
        self.corners = torch.as_tensor(ev["corners"], dtype=torch.float32, device=dev)      # (C, K, 3) body frame
        self.C, self.K = int(self.corners.shape[0]), int(self.corners.shape[1])
        self.robot = unwrapped.scene["robot"]
        self.E = int(unwrapped.num_envs)
        self.mesh_key, self.mesh = None, None
        self.k = 0
        self.c_min, self.c_low, self.low_z = [], [], []
        self.root_pos, self.root_quat, self.joint_pos, self.body_pos, self.body_k = [], [], [], [], []
        self.table_pose = None
        # the table pose of EVERY step: the K3 driver can re-pose a table after step 0 (the clearance above uses the
        # live pose; the reader's dense recheck must too -- a step-0-only pose broke dense <= corner on the full run)
        self.table_pos_t, self.table_quat_t = [], []
        self.t0 = time.time()
        self.wall_hook = 0.0
        self.finalized = False

    # ----------------------------------------------------------------- terrain
    def _ensure_mesh(self):
        if self.mesh is None:
            self.mesh_key, self.mesh = terrain_mesh(self.u)
            pts = self.mesh.points.numpy()
            idx = self.mesh.indices.numpy().reshape(-1, 3)
            np.savez_compressed(self.out / f"{self.tag}_terrain_mesh.npz", points=pts.astype(np.float32),
                                indices=idx.astype(np.int32), key=np.asarray(self.mesh_key))

    def _table_now(self):
        if self.table is None:
            return None
        a = self.table["asset"]
        return a.data.root_pos_w.clone(), a.data.root_quat_w.clone()

    @torch.no_grad()
    def clearance(self, root_pos, root_quat):
        """(E, C) c_min, c_low and the lowest corner's world z, for root pose tensors (E, 3), (E, 4) wxyz."""
        from isaaclab.utils.math import quat_apply  # noqa: PLC0415
        from isaaclab.utils.warp import raycast_mesh  # noqa: PLC0415

        self._ensure_mesh()
        E, C, K = root_pos.shape[0], self.C, self.K
        P_b = self.corners.reshape(1, C * K, 3).expand(E, C * K, 3)
        q = root_quat.reshape(E, 1, 4).expand(E, C * K, 4)
        P_w = root_pos.reshape(E, 1, 3) + quat_apply(q.reshape(-1, 4), P_b.reshape(-1, 3)).reshape(E, C * K, 3)
        starts = P_w.reshape(-1, 3).clone()
        starts[:, 2] += 5.0
        dirs = torch.zeros_like(starts)
        dirs[:, 2] = -1.0
        hits = raycast_mesh(starts.contiguous(), dirs.contiguous(), mesh=self.mesh)[0]
        h = hits[:, 2].reshape(E, C * K)
        h = torch.where(torch.isfinite(h), h, torch.full_like(h, float("nan")))
        tb = self._table_now()
        if tb is not None:
            tp, tq = tb
            from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415

            sx, sy, sz = self.table["size"]
            rel = P_w - tp.reshape(E, 1, 3)
            loc = quat_apply_inverse(tq.reshape(E, 1, 4).expand(E, C * K, 4).reshape(-1, 4),
                                     rel.reshape(-1, 3)).reshape(E, C * K, 3)
            inside = (loc[..., 0].abs() <= sx / 2) & (loc[..., 1].abs() <= sy / 2) & (loc[..., 2] >= -sz / 2)
            top = (tp[:, 2] + sz / 2).reshape(E, 1).expand(E, C * K)
            h = torch.where(inside, torch.fmax(h, top), h)
        z = P_w[..., 2]
        clr = (z - h).reshape(E, C, K)
        zc = z.reshape(E, C, K)
        clr_i = torch.nan_to_num(clr, nan=float("inf"))
        c_min = torch.amin(clr_i, dim=2)
        low_z = torch.amin(zc, dim=2)
        # the LOWEST point: corners within LOW_TIE_M of the envelope's lowest z (a level box has 4+ tied corners; the
        # terrain under the tied ones can differ) -> the smallest clearance among them
        tied = zc <= (low_z.unsqueeze(2) + LOW_TIE_M)
        c_low = torch.amin(torch.where(tied, clr_i, torch.full_like(clr_i, float("inf"))), dim=2)
        return c_min, c_low, low_z

    # ----------------------------------------------------------------- per step
    @torch.no_grad()
    def on_step(self):
        """Call at the START of env.step (the pre-step state = the harness's record index t)."""
        t = time.time()
        rp, rq = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        c_min, c_low, low_z = self.clearance(rp, rq)
        self.c_min.append(c_min.cpu().numpy().astype(np.float32))
        self.c_low.append(c_low.cpu().numpy().astype(np.float32))
        self.low_z.append(low_z.cpu().numpy().astype(np.float32))
        if self.table is not None:
            tp, tq = self._table_now()
            if self.table_pose is None:
                self.table_pose = dict(pos=tp.cpu().numpy(), quat=tq.cpu().numpy(), size=list(self.table["size"]))
            self.table_pos_t.append(tp.cpu().numpy().astype(np.float32))
            self.table_quat_t.append(tq.cpu().numpy().astype(np.float32))
        if self.record_traj:
            self.root_pos.append(rp.cpu().numpy().astype(np.float32))
            self.root_quat.append(rq.cpu().numpy().astype(np.float32))
            self.joint_pos.append(self.robot.data.joint_pos.cpu().numpy().astype(np.float32))
            if self.k % self.body_stride == 0:
                self.body_pos.append(self.robot.data.body_pos_w.cpu().numpy().astype(np.float32))
                self.body_k.append(self.k)
        self.k += 1
        self.wall_hook += time.time() - t

    # ----------------------------------------------------------------- write
    def finalize(self, meta: dict, extra_arrays: dict | None = None):
        if self.finalized:
            return
        self.finalized = True
        arrs = dict(c_min=np.stack(self.c_min) if self.c_min else np.zeros((0, self.E, self.C), np.float32),
                    c_low=np.stack(self.c_low) if self.c_low else np.zeros((0, self.E, self.C), np.float32),
                    low_z=np.stack(self.low_z) if self.low_z else np.zeros((0, self.E, self.C), np.float32),
                    camera_names=np.asarray(self.names))
        if self.record_traj and self.root_pos:
            arrs.update(root_pos_w=np.stack(self.root_pos), root_quat_w=np.stack(self.root_quat),
                        joint_pos=np.stack(self.joint_pos), body_pos_w=np.stack(self.body_pos),
                        body_k=np.asarray(self.body_k))
        if self.table_pose is not None:
            arrs.update(table_pos_w=self.table_pose["pos"], table_quat_w=self.table_pose["quat"],
                        table_size=np.asarray(self.table_pose["size"]))
            if self.table_pos_t:
                arrs.update(table_pos_w_t=np.stack(self.table_pos_t), table_quat_w_t=np.stack(self.table_quat_t))
        if extra_arrays:
            arrs.update(extra_arrays)
        np.savez_compressed(self.out / f"{self.tag}_floor.npz", **arrs)
        m = dict(meta)
        m.update(tag=self.tag, steps_recorded=self.k, num_envs=self.E, n_cameras=self.C, corners_per_camera=self.K,
                 terrain_mesh_key=self.mesh_key, envelopes=str(ENVELOPES), hook_wall_s=round(self.wall_hook, 2),
                 wall_s=round(time.time() - self.t0, 2), joint_names=list(self.robot.joint_names),
                 body_names=list(self.robot.body_names), table=self.table_pose is not None,
                 record_index="the PRE-step state of step k (= an eval harness's record index t)",
                 complete=True)
        (self.out / f"{self.tag}_floor.json").write_text(json.dumps(m, indent=1, default=str))
        print(f"[S81FLOOR] wrote {self.out / (self.tag + '_floor.npz')} ({self.k} steps, hook {self.wall_hook:.1f} s)",
              flush=True)


def install_step_hook(unwrapped, rec: FloorRecorder, before=None, after=None):
    """Instance-level wrapper on the unwrapped env's ``step`` (the class method stays untouched)."""
    orig = unwrapped.step

    def step(action):
        if before is not None:
            before()
        rec.on_step()
        out = orig(action)
        if after is not None:
            after()
        return out

    unwrapped.step = step
    return orig
