"""SEN0581 campaign PLAN step 8 -- the Isaac candidate-camera probe (Kit entry; launch via run_rows.sh / isaac_gate.sh).

A WRAPPER, not a driver: it runs the hash-pinned eval harness (``eval_crab_hex_gait.py``) -- or, for the stand-net
rows, the stand-height launcher (``sh_eval_crab_hex_gait.py``, which itself runs the harness) -- UNMODIFIED, so every
row runs exactly as its gate row ran and writes its normal stamp (raw npz). Two hooks only:

1. ``gymnasium.make`` is wrapped: before the env is built, the 40 step-8 cameras (probe_cpu/results/
   step8_camera_set.json minus S0) are added to the scene cfg with ``omni_s81_rig.add_probe_cameras`` -- the s81
   sensor as specified: 100 x 100, 70 x 60 deg, the full 26-mesh link-prim target list, 3.4 m radial cast
   (``distance_to_camera``), clipping none, ``normals`` (the grazing dropout) and first-hit mesh ids. They are plain
   (non-phased) ``MultiMeshRayCasterCamera``s: D3 timing is omitted for the visibility statistics (every sampled
   step's image is the state of that step); the D4 stack is applied per frame below.
2. instance-level hooks on the unwrapped env: ``step`` (the probe runs at the START of a sampled step, i.e. on exactly
   the state the harness recorded into its raw npz at that step index), ``reset`` (a new wave / pass: new per-episode
   sensor draws) and ``close`` (flush).

ROLLOUT NEUTRALITY. ``RayCaster.reset`` draws its zero-width drift from the GLOBAL torch RNG (two CUDA draws per
camera per reset). Every ``MultiMeshRayCasterCamera.reset`` is wrapped here to save and restore the CPU + CUDA RNG
states around itself (only the probe cameras are of that class in these scenes -- checked at attach), so the
cameras add no draw to the global stream. The probe's own randomness (sensor-model draws, per-frame noise) uses
private generators. The shakedown checks bitwise rollout equality against a camera-free run (``--cameras none``).

FIRST HIT. IsaacLab 0.54.4's ``raycast_dynamic_meshes_kernel`` runs one thread per (mesh, env, ray): the distance
is an ``atomic_min`` (exact) but the mesh id / normal are written after a non-atomic ``t == ray_distance`` check, so
a farther mesh can overwrite them (a race; see the kernel's own FIXME). The probe therefore casts every camera's
pixel rays itself with a deterministic kernel that loops the camera's 26 meshes in-thread (same warp meshes, same
mesh poses -- refreshed by the first camera's own update -- and the cameras' own world rays), and reports how often
IsaacLab's ids disagree with it (``--race-check-samples``).

    <isaac python> s81_probe8.py --probe-out DIR [--launcher harness|sh] [--cameras step8|none] [--cadence 5]
        [--skip-start 30] [--env-stride 1] [--env-chunk 50] [--timing-sweep] [--race-check-samples 3]
        -- <the harness / launcher arguments exactly as the gate row passes them, incl. --headless>

Writes into DIR: ``probe_w<wave>.npz`` (one per wave / pass), ``probe_meta.json`` ({..., "complete": true} LAST,
written when the env closes, before the harness writes its stamp).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import runpy
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
TASK = CAMP.parents[1]                       # .../crab_hex_omni_task
TASKS = TASK.parent                          # .../parkour_tasks (inner)
HARNESS = TASKS / "crab_hex_forward_task" / "scripts" / "eval_crab_hex_gait.py"
SH_LAUNCHER = TASK / "experiments" / "2026-10-13_stand_height" / "scripts" / "sh_eval_crab_hex_gait.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PL = _load("s81p8_probe_lib", HERE / "probe_lib.py")          # torch + numpy only
UM = _load("s81p8_usd_model", CAMP / "probe_cpu" / "usd_model.py")   # numpy only


def parse(argv):
    if "--" not in argv:
        raise SystemExit("s81_probe8: put the harness / launcher arguments after '--'")
    k = argv.index("--")
    own, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description="PLAN step 8 Isaac candidate-camera probe (wrapper).")
    ap.add_argument("--probe-out", required=True)
    ap.add_argument("--launcher", choices=("harness", "sh"), default="harness")
    ap.add_argument("--cameras", choices=("step8", "none"), default="step8")
    ap.add_argument("--cadence", type=int, default=5)
    ap.add_argument("--skip-start", type=int, default=30)
    ap.add_argument("--env-stride", type=int, default=1, help="sample envs with index %% stride == 0")
    ap.add_argument("--env-chunk", type=int, default=50, help="envs per GPU batch inside one sampled step")
    ap.add_argument("--timing-sweep", action="store_true",
                    help="cycle the sampled-env count n/4, n/2, n over sampled steps (cost model fit)")
    ap.add_argument("--race-check-samples", type=int, default=3)
    ap.add_argument("--rng-base", type=int, default=81)
    o = ap.parse_args(own)
    if not Path(o.probe_out).is_absolute():
        raise SystemExit(f"--probe-out must be absolute: {o.probe_out}")
    if o.cadence < 1 or o.env_stride < 1 or o.env_chunk < 1:
        raise SystemExit("cadence / env-stride / env-chunk must be >= 1")
    return o, rest


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ============================================================================================ the warp kernel
_KERNEL = {}


def _first_hit_kernel():
    if "k" in _KERNEL:
        return _KERNEL["k"]
    import warp as wp

    @wp.kernel(enable_backward=False)
    def s81p8_first_hit(mesh_ids: wp.array(dtype=wp.uint64), mesh_pos: wp.array2d(dtype=wp.vec3),
                        mesh_rot: wp.array2d(dtype=wp.quat), starts: wp.array2d(dtype=wp.vec3),
                        dirs: wp.array2d(dtype=wp.vec3), tmax: wp.array2d(dtype=wp.float32), n_meshes: int,
                        out_t: wp.array2d(dtype=wp.float32), out_id: wp.array2d(dtype=wp.int32),
                        out_n: wp.array2d(dtype=wp.vec3)):
        b, r = wp.tid()
        o = starts[b, r]
        d = dirs[b, r]
        best = tmax[b, r]
        bid = int(-1)
        bn = wp.vec3(0.0, 0.0, 0.0)
        for m in range(n_meshes):
            T = wp.transform(mesh_pos[b, m], mesh_rot[b, m])
            Ti = wp.transform_inverse(T)
            q = wp.mesh_query_ray(mesh_ids[m], wp.transform_point(Ti, o), wp.transform_vector(Ti, d), best)
            if q.result:
                if bid < 0 or q.t < best:
                    best = q.t
                    bid = m
                    bn = wp.transform_vector(T, q.normal)
        if bid >= 0:
            out_t[b, r] = best
            out_id[b, r] = bid
            out_n[b, r] = bn

    _KERNEL["k"] = s81p8_first_hit
    _KERNEL["wp"] = wp
    return s81p8_first_hit


# ============================================================================================ the probe
class Probe:
    def __init__(self, opts):
        self.o = opts
        self.out = Path(opts.probe_out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cams = PL.load_cameras()
        self.rigs = PL.build_rigs(self.cams)
        self.rig_names = list(self.rigs)
        self.layout = PL.PointLayout()
        self.cfg_done = False
        self.attached = False
        self.closed = False
        self.wave = -1
        self.t = 0
        self.k_sample = 0
        self.buf = None
        self.timing = []
        self.race = {}
        self.selfcheck = {}
        self.started = datetime.now(timezone.utc).isoformat()
        self.notes = []

    # ------------------------------------------------------------------ cfg (before gym.make builds the env)
    def add_cameras(self, cfg):
        import torch
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as s81
        from parkour_tasks.crab_hex_omni_task.config.crab_hex.omni_s81_rig import add_probe_cameras

        self.s81 = s81
        names = [s81.link_name(p) for p in s81.FULL_TARGETS]
        if names != PL.TARGETS:
            raise RuntimeError(f"s81 FULL_TARGETS order {names} != probe_lib.TARGETS {PL.TARGETS}")
        if tuple(s81.FOVS_DEG["nominal"]) != (70.0, 60.0) or s81.CAST_MAX_DISTANCE_M != 3.4 or s81.DEPTH_CLIPPING != "none":
            raise RuntimeError("s81 registry constants changed (FOV / cast / clipping): re-check the probe")
        dts = [s81.DEPTH_DATA_TYPE, s81.NORMALS_DATA_TYPE]
        rows = [{"name": c["attr"], "lens": tuple(c["lens"]), "yaw_deg": c["yaw_deg"], "pitch_down_deg": c["pitch_deg"],
                 "grid": (s81.GRID_ROWS, s81.GRID_COLS), "fov": "nominal", "targets": "full", "data_types": dts,
                 "update_mesh_ids": True} for c in self.cams]
        add_probe_cameras(cfg.scene, rows, phased=False)
        if not getattr(MultiMeshRayCasterCamera, "_s81p8_rng_neutral", False):
            orig = MultiMeshRayCasterCamera.reset

            def reset(cam_self, env_ids=None):
                cpu = torch.get_rng_state()
                cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                try:
                    return orig(cam_self, env_ids)
                finally:
                    torch.set_rng_state(cpu)
                    if cuda is not None:
                        torch.cuda.set_rng_state_all(cuda)

            MultiMeshRayCasterCamera.reset = reset
            MultiMeshRayCasterCamera._s81p8_rng_neutral = True
        self.cfg_done = True
        print(f"[S81P8] {len(rows)} probe cameras added (targets full, {dts}, mesh ids); RNG-neutral resets", flush=True)

    # ------------------------------------------------------------------ attach (after gym.make)
    def attach(self, u):
        import torch
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from parkour_tasks.crab_hex_omni_task.mdp import omni_s81_math as s81m

        self.torch = torch
        self.s81m = s81m
        self.u = u
        self.dev = u.device
        self.N = int(u.num_envs)
        sc = u.scene
        self.cam_objs = [sc[c["attr"]] for c in self.cams]
        n_mm = sum(isinstance(s, MultiMeshRayCasterCamera) for s in sc.sensors.values())
        if n_mm != len(self.cams):
            raise RuntimeError(f"{n_mm} MultiMeshRayCasterCamera sensors in the scene, {len(self.cams)} are the probe's "
                               "(the RNG-neutral reset wrapper must touch the probe cameras only)")
        for c, cam in zip(self.cams, self.cam_objs):
            if cam.image_shape != (PL.NPIX, PL.NPIX):
                raise RuntimeError(f"{c['attr']}: image {cam.image_shape}")
        self.robot = sc["robot"]
        bn = list(self.robot.body_names)
        self.pad_b = [bn.index(f"{t}_Footpad") for t in PL.CPU_TAGS]
        self.tib_b = [bn.index(f"{t}_Tibia") for t in PL.CPU_TAGS]
        model = UM.CrabModel()
        dt = torch.float32
        self.toe = torch.tensor(__import__("numpy").stack([model.tibia_axis[t][0] for t in PL.CPU_TAGS]), dtype=dt, device=self.dev)
        self.uax = torch.tensor(__import__("numpy").stack([model.tibia_axis[t][1] for t in PL.CPU_TAGS]), dtype=dt, device=self.dev)
        import numpy as np
        self.pad_half = torch.tensor(np.abs(model.geom["FL_Footpad"][0]).max(0), dtype=dt, device=self.dev)
        usd_spawned = str(getattr(self.robot.cfg.spawn, "usd_path", ""))
        self.usd = {"spawned": usd_spawned, "cpu_model": str(UM.USD)}
        try:
            self.usd["same_sha256"] = _sha(usd_spawned) == _sha(UM.USD)
        except OSError as e:
            self.usd["same_sha256"] = f"unreadable: {e}"
        if self.usd["same_sha256"] is not True:
            self.notes.append(f"spawned USD {usd_spawned} differs from the CPU model's {UM.USD}: tibia axes / pad box "
                              "come from the CPU model")
        # one mesh-id row for every env (all targets shared / global)
        cam0 = self.cam_objs[0]
        ids_np = cam0._mesh_ids_wp.numpy()
        if not (ids_np == ids_np[0:1]).all():
            raise RuntimeError("probe camera mesh ids differ across envs (non-shared targets?)")
        for cam in self.cam_objs[1:]:
            if not (cam._mesh_ids_wp.numpy()[0] == ids_np[0]).all():
                raise RuntimeError("probe cameras do not share one mesh list")
        _first_hit_kernel()
        wp = _KERNEL["wp"]
        self.wp = wp
        self.mesh_ids = wp.array(ids_np[0], dtype=wp.uint64, device=wp.device_from_torch(torch.device(self.dev)))
        self.M = int(ids_np.shape[1])
        if self.M != len(PL.TARGETS):
            raise RuntimeError(f"{self.M} meshes per env, expected {len(PL.TARGETS)}")
        hf, vf = self.s81.FOVS_DEG["nominal"]
        self.tanh = math.tan(math.radians(hf) / 2)
        self.tanv = math.tan(math.radians(vf) / 2)
        self.cos_grazing = math.cos(math.radians(self.s81.GRAZING_DEG))
        self.ranges = {k: tuple(float(v) for v in self.s81.EPISODE_RANGES[k]) for k in PL.SON_KEYS}
        seed0 = int(self.o.rng_base) * 1000003 + int(self.env_seed or 0)
        self.gen_ep = [s81m.make_generator(seed0, f"s81p8-ep:{c['attr']}", self.dev) for c in self.cams]
        self.gen_px = [s81m.make_generator(seed0, f"s81p8-px:{c['attr']}", self.dev) for c in self.cams]
        self.env_mask = (torch.arange(self.N, device=self.dev) % int(self.o.env_stride)) == 0
        self.alive = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.cmd_term = u.command_manager.get_term("base_velocity")
        self.rig_idx = torch.tensor([self.rigs[r] for r in self.rig_names], device=self.dev)
        self.C = len(self.cams)
        # hooks (instance attributes: the gym wrappers / the vec wrapper call self.env.step / reset / close)
        orig_step, orig_reset, orig_close = u.step, u.reset, u.close

        def step(action):
            if self.wave >= 0:
                self._maybe_sample()
            out = orig_step(action)
            dones = (out[2] | out[3]).bool().reshape(-1)
            self.alive &= ~dones
            self.t += 1
            return out

        def reset(*a, **kw):
            # every reset is treated as a new wave (all envs restart at t = 0): a partial reset would break that
            if kw.get("env_ids") is not None or (len(a) >= 2 and a[1] is not None):
                raise RuntimeError("[S81P8] partial env.reset(env_ids=...) is not supported by the wave bookkeeping")
            self._end_wave()
            out = orig_reset(*a, **kw)
            self._begin_wave()
            return out

        def close(*a, **kw):
            try:
                self.finish()
            finally:
                return orig_close(*a, **kw)

        u.step, u.reset, u.close = step, reset, close
        self.attached = True
        print(f"[S81P8] attached: {self.C} cameras, {len(self.rig_names)} rigs, {self.N} envs, cadence {self.o.cadence}, "
              f"env stride {self.o.env_stride}, points {self.layout.Q} (ground {self.layout.G})", flush=True)

    # ------------------------------------------------------------------ waves
    def _begin_wave(self):
        torch = self.torch
        self.wave += 1
        self.t = 0
        self.alive = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        self.ep = []
        for c in range(self.C):
            u = torch.rand((self.N, len(PL.SON_KEYS)), generator=self.gen_ep[c], device=self.dev)
            self.ep.append({k: self.ranges[k][0] + (self.ranges[k][1] - self.ranges[k][0]) * u[:, j]
                            for j, k in enumerate(PL.SON_KEYS)})
        self.buf = {}
        self.wave_t0 = time.time()

    def _end_wave(self):
        import numpy as np
        if self.buf is None or self.wave < 0:
            return
        out = {k: np.concatenate(v, 0) for k, v in self.buf.items() if v}
        out["ep_draws"] = np.stack([np.stack([self.ep[c][k].cpu().numpy() for k in PL.SON_KEYS], -1)
                                    for c in range(self.C)], 1).astype(np.float32)       # (N, C, 7)
        np.savez_compressed(self.out / f"probe_w{self.wave:02d}.npz", **out)
        n = len(out.get("idx", []))
        print(f"[S81P8] wave {self.wave}: {n} samples written ({time.time() - self.wave_t0:.0f} s)", flush=True)
        self.buf = None

    def _put(self, **kw):
        for k, v in kw.items():
            self.buf.setdefault(k, []).append(v)

    # ------------------------------------------------------------------ the first-hit cast
    def cast(self, starts, dirs, tmax, mpos, mrot_xyzw, n_meshes):
        torch, wp = self.torch, self.wp
        B, R = starts.shape[:2]
        out_t = torch.full((B, R), float("inf"), device=self.dev)
        out_id = torch.full((B, R), -1, dtype=torch.int32, device=self.dev)
        out_n = torch.zeros((B, R, 3), device=self.dev)
        if B == 0 or R == 0:
            return out_t, out_id, out_n
        wp.launch(_KERNEL["k"], dim=(B, R), inputs=[
            self.mesh_ids, wp.from_torch(mpos.contiguous(), dtype=wp.vec3),
            wp.from_torch(mrot_xyzw.contiguous(), dtype=wp.quat),
            wp.from_torch(starts.contiguous(), dtype=wp.vec3), wp.from_torch(dirs.contiguous(), dtype=wp.vec3),
            wp.from_torch(tmax.contiguous().float(), dtype=wp.float32), int(n_meshes),
            wp.from_torch(out_t, dtype=wp.float32), wp.from_torch(out_id, dtype=wp.int32),
            wp.from_torch(out_n, dtype=wp.vec3)], device=wp.device_from_torch(starts.device))
        return out_t, out_id, out_n

    # ------------------------------------------------------------------ one sampled step
    def _maybe_sample(self):
        o = self.o
        if self.t < o.skip_start or self.t % o.cadence != 0:
            return
        torch = self.torch
        sel = (self.alive & self.env_mask).nonzero().squeeze(-1)
        if o.timing_sweep and sel.numel() > 0:
            n = int(sel.numel())
            sel = sel[: [max(1, n // 4), max(1, n // 2), n][self.k_sample % 3]]
        if sel.numel() == 0:
            return
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tm = {"cast": 0.0, "points": 0.0, "pixels": 0.0}
        race = self.k_sample < int(o.race_check_samples)
        for k0 in range(0, int(sel.numel()), int(o.env_chunk)):
            self._sample_chunk(sel[k0:k0 + int(o.env_chunk)], tm)
        torch.cuda.synchronize()
        self.timing.append({"wave": self.wave, "t": self.t, "n": int(sel.numel()), "ms": (time.perf_counter() - t0) * 1e3,
                            "race_check": race, **{k: v * 1e3 for k, v in tm.items()}})
        self.k_sample += 1

    def _sample_chunk(self, sel, tm):
        torch, PLm, s81m = self.torch, PL, self.s81m
        B, C, P = int(sel.numel()), self.C, PL.NPIX * PL.NPIX
        sync = torch.cuda.synchronize
        sync()
        ta = time.perf_counter()
        # 1. mesh poses: the first camera's own update (also its IsaacLab image, for the race statistic)
        cam0 = self.cam_objs[0]
        race_all = self.k_sample < int(self.o.race_check_samples)
        rc_cams = range(C) if race_all else range(1)
        isl = {}
        for c in rc_cams:
            cam = self.cam_objs[c]
            cam._is_outdated[:] = False
            cam._is_outdated[sel] = True
            dd = cam.data
            isl[c] = (dd.output["distance_to_camera"][sel, ..., 0].reshape(B, P).clone(),
                      dd.image_mesh_ids[sel, ..., 0].reshape(B, P).long())
        mpos = cam0._mesh_positions_w[sel]
        mq = cam0._mesh_orientations_w[sel]
        mrot = mq[..., [1, 2, 3, 0]]
        # 2. every camera's world rays (the sensor's own pattern and pose)
        starts, dirs, lens, quats = [], [], [], []
        for cam in self.cam_objs:
            if not race_all:
                cam._update_ray_infos(sel)
            starts.append(cam._ray_starts_w[sel])
            dirs.append(cam._ray_directions_w[sel])
            lens.append(cam._data.pos_w[sel])
            quats.append(cam._data.quat_w_world[sel])
        S = torch.cat(starts, 1)
        Dd = torch.cat(dirs, 1)
        lens = torch.stack(lens, 1)                       # (B, C, 3)
        F, Rr, Dn = PLm.camera_axes_world(torch.stack(quats, 1))
        T, ID, NRM = self.cast(S, Dd, torch.full(S.shape[:2], self.s81.CAST_MAX_DISTANCE_M, device=self.dev),
                               mpos, mrot, self.M)
        ID = ID.long()
        # race statistic: IsaacLab's own image vs the deterministic first hit. A mismatch is a TIE when IsaacLab's
        # mesh is also hit at the minimum distance (coincident hinge surfaces: both answers are correct first hits)
        # and a RACE when IsaacLab's mesh lies farther along the ray (its id / normal came from a farther mesh).
        for c, (d_i, id_i) in isl.items():
            d_m = T[:, c * P:(c + 1) * P]
            id_m = ID[:, c * P:(c + 1) * P]
            both = (id_i >= 0) & (id_m >= 0)
            fin = torch.isfinite(d_i) & torch.isfinite(d_m)
            mis = both & (id_i != id_m)
            r = self.race.setdefault(self.cams[c]["attr"], {"px_hit": 0, "id_mismatch": 0, "tie": 0, "race": 0,
                                                            "pad_involved": 0, "hit_mismatch": 0, "max_abs_dd": 0.0,
                                                            "samples": 0})
            r["px_hit"] += int(both.sum())
            r["id_mismatch"] += int(mis.sum())
            r["hit_mismatch"] += int(((id_i >= 0) != (id_m >= 0)).sum())
            r["max_abs_dd"] = max(r["max_abs_dd"], float((d_i - d_m).abs()[fin].max()) if bool(fin.any()) else 0.0)
            r["samples"] += 1
            if bool(mis.any()):
                pads = torch.as_tensor(PL.PAD_IDS, device=self.dev)
                r["pad_involved"] += int((mis & (torch.isin(id_i, pads) | torch.isin(id_m, pads))).sum())
                sl = slice(c * P, (c + 1) * P)
                for b in range(B):
                    rr = mis[b].nonzero().squeeze(-1)
                    for m in torch.unique(id_i[b, rr]).tolist():
                        q = rr[id_i[b, rr] == m]
                        st_, di_ = S[b:b + 1, sl][:, q], Dd[b:b + 1, sl][:, q]
                        one = self.wp.array([int(self.mesh_ids.numpy()[m])], dtype=self.wp.uint64,
                                            device=self.wp.device_from_torch(st_.device))
                        keep_ids, self.mesh_ids = self.mesh_ids, one
                        try:
                            tm_, _, _ = self.cast(st_, di_, torch.full(st_.shape[:2], 50.0, device=self.dev),
                                                  mpos[b:b + 1, m:m + 1], mrot[b:b + 1, m:m + 1], 1)
                        finally:
                            self.mesh_ids = keep_ids
                        tie = tm_[0] <= d_m[b, q] + 1e-5
                        r["tie"] += int(tie.sum())
                        r["race"] += int((~tie).sum())
        sync()
        tm["cast"] += time.perf_counter() - ta
        tb = time.perf_counter()
        # 3. robot state
        rd = self.robot.data
        rp, rq = rd.root_pos_w[sel], rd.root_quat_w[sel]
        R0 = PLm.quat_to_mat(rq)
        yaw = PLm.yaw_of(R0)
        bp, bq = rd.body_pos_w[sel], rd.body_quat_w[sel]
        pad_c = bp[:, self.pad_b]
        pad_R = PLm.quat_to_mat(bq[:, self.pad_b])
        tib_p = bp[:, self.tib_b]
        tib_R = PLm.quat_to_mat(bq[:, self.tib_b])
        # 4. ground points on the real terrain (vertical casts against the ground mesh, index 0), tibia points
        L = self.layout
        gxy = L.ground_xy(rp, yaw, pad_c[..., :2])                                   # (B, G, 2)
        z0 = (rp[:, 2] + 5.0)[:, None].expand(-1, L.G + 6)
        st = torch.cat([torch.cat([gxy, pad_c[..., :2]], 1), z0[..., None]], -1)
        dn = torch.zeros_like(st)
        dn[..., 2] = -1.0
        tz, idz, _ = self.cast(st, dn, torch.full(st.shape[:2], 50.0, device=self.dev), mpos[:, :1], mrot[:, :1], 1)
        zz = torch.where(idz >= 0, z0 - tz, torch.full_like(tz, float("nan")))
        gz, tz_feet = zz[:, :L.G], zz[:, L.G:]
        nan_per_env = torch.isnan(gz).sum(1)
        n_nan = int(nan_per_env.sum())
        gpts = torch.cat([gxy, gz[..., None]], -1)
        tpts = L.tibia_points(tib_p, tib_R, self.toe, self.uax)
        pts = torch.cat([gpts, tpts], 1)                                              # (B, Q, 3)
        cand, rad, pix = PLm.project_points(pts, lens, F, Rr, Dn, self.tanh, self.tanv)
        cand &= torch.isfinite(pts[..., 2])[:, None, :]
        tleg = torch.as_tensor(L.tleg, device=self.dev)
        tmx = PLm.shadow_tmax(rad, tleg)
        # shadow rays, padded per env
        flat = cand.reshape(B, -1)
        cnt = flat.sum(1)
        Rmax = int(cnt.max()) if B else 0
        t_hit = torch.full(cand.shape, float("inf"), device=self.dev)
        id_hit = torch.full(cand.shape, -1, dtype=torch.long, device=self.dev)
        if Rmax > 0:
            slot = flat.cumsum(1) - 1
            bi, ji = flat.nonzero(as_tuple=True)
            si = slot[bi, ji]
            ci = ji // L.Q
            qi = ji % L.Q
            ss = torch.zeros((B, Rmax, 3), device=self.dev)
            ss[..., 2] = -1e4
            sd = torch.zeros((B, Rmax, 3), device=self.dev)
            sd[..., 2] = -1.0
            smax = torch.zeros((B, Rmax), device=self.dev)
            o_ = lens[bi, ci]
            v_ = pts[bi, qi] - o_
            ss[bi, si] = o_
            sd[bi, si] = v_ / v_.norm(dim=-1, keepdim=True)
            smax[bi, si] = tmx[bi, ci, qi]
            th, ih, _ = self.cast(ss, sd, smax, mpos, mrot, self.M)
            t_hit[bi, ci, qi] = th[bi, si]
            id_hit[bi, ci, qi] = ih[bi, si].long()
        ok = PLm.shadow_ok(t_hit, id_hit, rad, tleg) & cand
        sync()
        tm["points"] += time.perf_counter() - tb
        tc = time.perf_counter()
        # 5. per camera: pixel shares, foot classes, the sensor-on images (3 far limits)
        H = W = PL.NPIX
        cls = torch.zeros((B, C, 2, 6), dtype=torch.int8, device=self.dev)
        npx = torch.zeros((B, C, 2, 6), dtype=torch.int16, device=self.dev)
        px = torch.zeros((B, C, 2, len(PL.PX)), device=self.dev)
        son = torch.zeros((3, B, C, P), dtype=torch.bool, device=self.dev)
        for c in range(C):
            sl = slice(c * P, (c + 1) * P)
            d = T[:, sl]
            ids = ID[:, sl]
            dr = Dd[:, sl]
            hit = ids >= 0
            valid_g = hit & (d >= PL.NEAR_GEO) & (d <= PL.FAR_GEO)
            near_g = hit & (d < PL.NEAR_GEO)
            nr = NRM[:, sl]
            fin = hit & torch.isfinite(nr).all(-1)
            inc = torch.where(fin, (nr * dr).sum(-1).abs() / nr.norm(dim=-1).clamp_min(1e-12),
                              torch.full_like(d, float("nan")))
            ep = {k: self.ep[c][k][sel] for k in PL.SON_KEYS}
            gen = self.gen_px[c]
            gstate = gen.get_state()
            for j, far in enumerate(PL.FARS):
                gen.set_state(gstate)
                _, v = s81m.sensor_model(
                    d.reshape(B, H, W), inc.reshape(B, H, W), ep, far_run=far, generator=gen,
                    cast_max=self.s81.CAST_MAX_DISTANCE_M, edge_jump=self.s81.EDGE_JUMP_M,
                    mix_invalid_frac=self.s81.MIX_INVALID_FRAC, cos_grazing=self.cos_grazing,
                    unit0_gain=self.s81.UNIT0_GAIN, unit0_code_max=self.s81.UNIT0_CODE_MAX,
                    unit0_ceiling=self.s81.UNIT0_CEILING_M)
                son[j, :, c] = v.reshape(B, P)
            near_s = hit & (d < ep["near_m"][:, None])
            px[:, c, 0] = PLm.pixel_shares(ids, valid_g, near_g)
            px[:, c, 1] = PLm.pixel_shares(ids, son[0, :, c], near_s)
            slab, t0_ = PLm.pad_slab(lens[:, c], dr, pad_c, pad_R, self.pad_half)
            pdist = (pad_c - lens[:, c, None]).norm(dim=-1)
            cls[:, c, 0], npx[:, c, 0] = PLm.foot_classes(ids, d, valid_g, near_g, slab, t0_, pdist, PL.FAR_GEO)
            cls[:, c, 1], npx[:, c, 1] = PLm.foot_classes(ids, d, son[0, :, c], near_s, slab, t0_, pdist, PL.FAR_GEO)
        # 6. point variants -> bands / rings / tibia, per camera and per rig (union of the rig's points)
        nV = len(PL.VARIANTS)
        band = torch.zeros((B, C, nV, 4), device=self.dev)
        ring = torch.zeros((B, C, nV, 6), device=self.dev)
        tib = torch.zeros((B, C, 2, 6), dtype=torch.uint8, device=self.dev)
        R_ = len(self.rig_names)
        rband = torch.zeros((B, R_, nV, 4), device=self.dev)
        rring = torch.zeros((B, R_, nV, 6), device=self.dev)
        rtib = torch.zeros((B, R_, 2, 6), dtype=torch.uint8, device=self.dev)
        for vi, vn in enumerate(PL.VARIANTS):
            far = PL.VAR_FAR[vn]
            if vn.startswith("g"):
                vis = ok & (rad >= PL.NEAR_GEO) & (rad <= far)
            else:
                j = PL.FARS.index(far)
                vis = ok & torch.gather(son[j].to(torch.uint8), 2, pix).bool()
            b_, r_, t_ = PLm.point_reduce(vis, L)
            band[:, :, vi], ring[:, :, vi] = b_, r_
            rv = vis[:, self.rig_idx].any(2)                                          # (B, R, Q)
            rb, rr, rt = PLm.point_reduce(rv, L)
            rband[:, :, vi], rring[:, :, vi] = rb, rr
            if vn in PL.CLS_VARIANTS:
                k = PL.CLS_VARIANTS.index(vn)
                tib[:, :, k] = t_.to(torch.uint8)
                rtib[:, :, k] = rt.to(torch.uint8)
        rfoot = (npx[:, self.rig_idx] >= 2).any(2)                                    # (B, R, 2, 6)
        sync()
        tm["pixels"] += time.perf_counter() - tc
        # self-check (first sample only): each camera's own pixel rays project back onto their own pixel
        if not self.selfcheck:
            pp = lens[:, :, None, :] + Dd.reshape(B, C, P, 3)[:, :, ::7]
            okc, frac = [], []
            for c in range(C):
                _, _, pq = PLm.project_points(pp[:, c], lens[:, c:c + 1], F[:, c:c + 1], Rr[:, c:c + 1], Dn[:, c:c + 1],
                                              self.tanh, self.tanv)
                want = torch.arange(0, P, 7, device=self.dev)[None].expand(B, -1)
                frac.append(float((pq[:, 0] == want).float().mean()))
            cp = (lens - (rp[:, None] + torch.einsum("bij,cj->bci", R0, torch.tensor(
                [c_["lens"] for c_ in self.cams], device=self.dev, dtype=rp.dtype)))).norm(dim=-1)
            self.selfcheck = {"pixel_reprojection_frac_min": min(frac), "lens_vs_root_pose_max_m": float(cp.max()),
                              "ground_nan_points": n_nan}
            print(f"[S81P8] self-check {self.selfcheck}", flush=True)
        # 7. store (CPU)
        cmd = self.cmd_term.vel_command_b[sel]
        nump = lambda x: x.detach().cpu().numpy()  # noqa: E731
        import numpy as np
        idx = np.stack([np.full(B, self.wave), nump(sel), np.full(B, self.t)], 1).astype(np.int32)
        self._put(idx=idx, joint_pos=nump(rd.joint_pos[sel]), root_pos=nump(rp), root_quat=nump(rq), cmd=nump(cmd),
                  tz_feet=nump(tz_feet).astype(np.float32), ground_nan=nump(nan_per_env).astype(np.int32),
                  cls=nump(cls), npx=nump(npx), px=nump(px).astype(np.float16), tib=nump(tib),
                  band=nump(band).astype(np.float16), ring=nump(ring).astype(np.float16),
                  rfoot=nump(rfoot), rtib=nump(rtib), rband=nump(rband).astype(np.float16),
                  rring=nump(rring).astype(np.float16))

    # ------------------------------------------------------------------ close
    def finish(self):
        if self.closed or not self.attached:
            return
        self._end_wave()
        self.closed = True
        import numpy as np
        # timing statistics exclude the race-check samples (they also run every camera's IsaacLab cast) and the
        # first sample (warp kernel compile)
        tms = [x for i, x in enumerate(self.timing) if i > 0 and not x["race_check"]]
        summ = {"samples_total": len(self.timing), "race_check_samples": sum(x["race_check"] for x in self.timing)}
        if tms:
            arr = np.array([[x["n"], x["ms"], x["cast"], x["points"], x["pixels"]] for x in tms])
            summ.update({"samples": len(tms), "envs_mean": float(arr[:, 0].mean()), "ms_mean": float(arr[:, 1].mean()),
                         "ms_per_env_mean": float((arr[:, 1] / arr[:, 0]).mean()),
                         "cast_ms_mean": float(arr[:, 2].mean()), "points_ms_mean": float(arr[:, 3].mean()),
                         "pixels_ms_mean": float(arr[:, 4].mean())})
            if len(set(arr[:, 0])) > 1:
                A = np.stack([np.ones(len(arr)), arr[:, 0]], 1)
                coef, *_ = np.linalg.lstsq(A, arr[:, 1], rcond=None)
                summ["fit_ms"] = {"fixed": float(coef[0]), "per_env": float(coef[1])}
        tms = self.timing
        meta = {
            "tool": "s81_probe8.py", "started_utc": self.started, "ended_utc": datetime.now(timezone.utc).isoformat(),
            "argv": sys.argv, "opts": vars(self.o), "env_seed": self.env_seed, "num_envs": self.N,
            "waves": self.wave + 1, "cameras": self.cams, "rigs": {k: [self.cams[i]["name"] for i in v]
                                                                   for k, v in self.rigs.items()},
            "variants": list(PL.VARIANTS), "cls_variants": list(PL.CLS_VARIANTS), "classes": list(PL.CLS),
            "px": list(PL.PX), "faces": list(PL.FACES), "feet": list(PL.CPU_TAGS), "son_keys": list(PL.SON_KEYS),
            "son_ranges": self.ranges, "targets": PL.TARGETS,
            "layout": {"G": self.layout.G, "Q": self.layout.Q, "n_face": self.layout.n_face, "n_disk": self.layout.n_disk},
            "timing": summ, "timing_samples": tms, "race_isaaclab_vs_deterministic": self.race,
            "selfcheck": self.selfcheck, "usd": self.usd, "notes": self.notes,
            "probe_lib_sha256": _sha(HERE / "probe_lib.py"), "probe_sha256": _sha(Path(__file__)),
            "step8_set_sha256": _sha(PL.STEP8_SET), "spec_sha256": _sha(CAMP / "cameras_s81.yaml"),
            "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")},
            "d3_timing": "omitted (visibility statistics): every sampled step's image is cast at that step's state; "
                         "the D4 stack is applied per frame with per-episode draws",
        }
        try:
            meta["gpu_max_mem_allocated_gb"] = float(self.torch.cuda.max_memory_allocated()) / 2**30
        except Exception:  # noqa: BLE001
            pass
        meta["complete"] = True
        (self.out / "probe_meta.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"[S81P8] probe_meta.json written: {summ}", flush=True)


def _env_seed(rest):
    for i, a in enumerate(rest):
        if a == "--env-seed" and i + 1 < len(rest):
            return int(rest[i + 1])
        if a.startswith("--env-seed="):
            return int(a.split("=", 1)[1])
    return None


def main():
    opts, rest = parse(sys.argv[1:])
    target = HARNESS if opts.launcher == "harness" else SH_LAUNCHER
    probe = Probe(opts) if opts.cameras == "step8" else None
    if probe is not None:
        probe.env_seed = _env_seed(rest)
    import gymnasium
    orig_make = gymnasium.make
    state = {"makes": 0}

    def make(env_id, *a, **kw):
        state["makes"] += 1
        cfg = kw.get("cfg")
        if probe is not None and cfg is not None and not probe.cfg_done:
            probe.add_cameras(cfg)
        env = orig_make(env_id, *a, **kw)
        if probe is not None and probe.cfg_done and not probe.attached:
            probe.attach(env.unwrapped)
        return env

    gymnasium.make = make
    Path(opts.probe_out).mkdir(parents=True, exist_ok=True)
    (Path(opts.probe_out) / "probe_start.json").write_text(json.dumps(
        {"argv": sys.argv, "target": str(target), "target_sha256": _sha(target), "harness_sha256": _sha(HARNESS),
         "cameras": opts.cameras, "started_utc": datetime.now(timezone.utc).isoformat()}, indent=1))
    print(f"[S81P8] launcher={opts.launcher} target={target} cameras={opts.cameras} argv={rest}", flush=True)
    sys.argv = [str(target)] + rest
    if opts.launcher == "harness":
        g = runpy.run_path(str(target), run_name="s81p8_harness")
        hg = g["main"].__globals__
        app = hg.get("simulation_app")
        try:
            hg["main"]()
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            raise
        finally:
            if probe is not None:
                probe.finish()
            print(f"[S81P8] harness main returned (gym.make calls {state['makes']})", flush=True)
            if app is not None:
                app.close()
    else:
        g = runpy.run_path(str(target), run_name="s81p8_sh")
        try:
            g["main"]()          # the stand launcher's p2r.main closes the app in its own finally
        finally:
            if probe is not None:
                probe.finish()


if __name__ == "__main__":
    main()
