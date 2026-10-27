"""SEN0581 campaign PLAN step 11 -- the paired data collector of the reconstruction probe (Kit entry; launch ONLY via
``run_recon.sh`` -> ``scripts/isaac_gate.sh``).

A WRAPPER of the step-8 wrapper. ``probe_isaac/s81_probe8.py`` is imported (never edited) and reused for everything
it already does: its ``main`` runs the hash-pinned eval harness (or, ``--launcher sh``, the stand-height launcher)
UNMODIFIED via ``runpy``; its ``gymnasium.make`` hook adds the cameras with ``omni_s81_rig.add_probe_cameras`` (plain
``MultiMeshRayCasterCamera``s: 100 x 100, 70 x 60 deg, the full 26 link-prim targets, 3.4 m radial cast, clipping
none, normals); ``Probe.add_cameras`` installs the RNG-neutral camera reset (CPU + CUDA RNG saved / restored);
``Probe.attach`` hooks ``step`` / ``reset`` / ``close`` on the unwrapped env, sets up the private per-camera sensor
generators and the per-episode D4 draws (``_begin_wave``); ``Probe._maybe_sample`` keeps the cadence / skip / alive
/ env-stride / chunk logic and the timing log; ``Probe.cast`` is the deterministic in-thread first-hit warp kernel.
This module only swaps in (``s81_probe8.Probe`` / ``s81_probe8.parse`` are rebound before ``s81_probe8.main()``):

* the CAMERA LIST: a JSON file (``recon_lib.load_camera_spec``; the step-10 finalist rigs + C0), every listed camera
  attached at once (paired: one rollout, every rig sees the same states);
* per wave (= per episode of every env): the D4 per-episode draws (Probe's own) plus the D7 EXTRINSIC jitter
  (``--extrinsics on``): per env and camera, U(+-5 mm) per body axis and U(+-2 deg) about body x / y / z composed onto
  the NOMINAL offset exactly as ``omni_s81_depth.s81_extrinsic_jitter`` does (``q_jit (x) q_nominal_world``), drawn from
  a private generator and written into the probe cameras' ``_offset_pos`` / ``_offset_quat`` after the reset;
* the per-sample record (``_sample_chunk``): per camera the 100 x 100 delivered image (D4 stack of
  ``omni_s81_math.sensor_model`` on the raw cast, ``normalise``, packed to uint8 by ``recon_lib.pack_u8``: 0 =
  invalid) and the 50 x 50 image = ``omni_s81_math.bin2x2_masked`` of the RAW cast (mean over return pixels; the
  incidence cosine binned with it) THEN the same D4 stack on the 50 x 50 grid -- byte for byte the rig term's own
  BINN 2 path (``omni_s81_depth.s81_depth_image``, ``binn=2``): bin the clean geometry, corrupt after (checklist 11;
  binning a corrupted image would average invalid sentinels and noise that the real BINN 2 firmware never sees);
  the student proprio (``recon_lib.student_proprio``: 87 columns, privileged velocity 13-14 removed, tile flags at
  the field pair) and the teacher scan (108) from the policy observation the step returned for this state; the
  foot-ring ground truth (``recon_lib.RingLayout``: 12 rings x 113 points, world-down casts on the ground mesh,
  relative to the median terrain height under the six footpads); ids, command, root pose, joint_pos (for the
  join's bitwise alignment check against the raw npz), footpad terrain heights.

Timing (D3) is OMITTED: every sampled step's images are cast at that step's state (no capture clock, latency or frame
drops). The far gate is the sim default 1.5 m (checklist 5: Phase C at the sim default only).

    <isaac python> s81_recon_collect.py --probe-out DIR --cameras-json FILE [--launcher harness|sh] [--cadence 20]
        [--skip-start 30] [--env-stride 1] [--env-chunk 25] [--extrinsics on|off] [--flush-every 1500]
        [--no-cameras] -- <the harness / launcher arguments exactly as the gate row passes them, incl. --headless>

Writes into DIR: ``part_w<wave>_<k>.npz`` (uncompressed), ``draws_w<wave>.npz`` (per-episode D4 + D7 draws),
``recon_meta.json`` ({..., "complete": true}, written when the env closes).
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
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
P8_PATH = CAMP / "probe_isaac" / "s81_probe8.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P8 = _load("s81recon_probe8", P8_PATH)                       # the step-8 wrapper (imports probe_lib, usd_model)
RL = _load("s81recon_lib", HERE / "recon_lib.py")
PL = P8.PL


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(argv):
    if "--" not in argv:
        raise SystemExit("s81_recon_collect: put the harness / launcher arguments after '--'")
    k = argv.index("--")
    own, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description="PLAN step 11 reconstruction-probe collector (wrapper of s81_probe8).")
    ap.add_argument("--probe-out", required=True)
    ap.add_argument("--cameras-json", default=None)
    ap.add_argument("--no-cameras", action="store_true", help="camera-free run of the same row (neutrality check)")
    ap.add_argument("--launcher", choices=("harness", "sh"), default="harness")
    ap.add_argument("--cadence", type=int, default=20)
    ap.add_argument("--skip-start", type=int, default=30)
    ap.add_argument("--env-stride", type=int, default=1)
    ap.add_argument("--env-chunk", type=int, default=25)
    ap.add_argument("--extrinsics", choices=("on", "off"), default="on")
    ap.add_argument("--flush-every", type=int, default=1500, help="samples per part file")
    ap.add_argument("--rng-base", type=int, default=811)
    o = ap.parse_args(own)
    if not Path(o.probe_out).is_absolute():
        raise SystemExit(f"--probe-out must be absolute: {o.probe_out}")
    if o.no_cameras == (o.cameras_json is not None):
        raise SystemExit("give exactly one of --cameras-json FILE / --no-cameras")
    if o.cadence < 1 or o.env_stride < 1 or o.env_chunk < 1 or o.flush_every < 1:
        raise SystemExit("cadence / env-stride / env-chunk / flush-every must be >= 1")
    # the fields s81_probe8.main / Probe read
    o.cameras = "none" if o.no_cameras else "step8"
    o.timing_sweep = False
    o.race_check_samples = 0
    return o, rest


class ReconProbe(P8.Probe):
    """``s81_probe8.Probe`` with the recon camera list, D7 extrinsics and the recon per-sample record."""

    def __init__(self, opts):  # noqa: D401 -- does NOT call Probe.__init__ (that loads the 40-camera step-8 set)
        self.o = opts
        self.out = Path(opts.probe_out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.spec = RL.load_camera_spec(opts.cameras_json)
        self.cams = self.spec["cameras"]
        self.rigs = self.spec["rigs"]
        self.rig_names = list(self.rigs)
        self.layout = PL.PointLayout()                       # Probe.attach prints its size; unused otherwise
        self.rl = RL.RingLayout()
        self.cfg_done = self.attached = self.closed = False
        self.wave, self.t, self.k_sample = -1, 0, 0
        self.buf, self.nbuf, self.part = None, 0, 0
        self.timing, self.race, self.selfcheck, self.notes = [], {}, {}, []
        self.started = datetime.now(timezone.utc).isoformat()
        self.last_obs = None
        self.ext = None
        self.written = {"samples": 0, "bytes": 0, "parts": []}
        self.gt_check = {"samples": 0, "ring_nan": 0, "zref_nan": 0}

    # ------------------------------------------------------------------ attach
    def attach(self, u):
        super().attach(u)
        import torch

        from parkour_tasks.crab_hex_omni_task.mdp import omni_s81_math as s81m
        seed0 = int(self.o.rng_base) * 1000003 + int(self.env_seed or 0)
        self.gen_px50 = [s81m.make_generator(seed0, f"s81recon-px50:{c['attr']}", self.dev) for c in self.cams]
        self.gen_ext = s81m.make_generator(seed0, "s81recon-ext", self.dev)
        # nominal offsets (the cfg's; nothing has jittered them yet) -- every env row must be identical
        self.nom = []
        for c, cam in zip(self.cams, self.cam_objs):
            p, q = cam._offset_pos, cam._offset_quat
            if not (torch.equal(p, p[:1].expand_as(p)) and torch.equal(q, q[:1].expand_as(q))):
                raise RuntimeError(f"{c['attr']}: offset buffers differ across envs before the first jitter")
            want = torch.tensor(c["lens"], device=p.device, dtype=p.dtype)
            if float((p[0] - want).abs().max()) > 1e-6:
                raise RuntimeError(f"{c['attr']}: offset pos {p[0].tolist()} != lens {c['lens']}")
            self.nom.append((p[0].clone(), q[0].clone()))
        self.pos_j = float(self.s81.POS_JITTER_M)
        self.rot_j = math.radians(float(self.s81.ROT_JITTER_DEG))
        p_step, p_reset = u.step, u.reset

        def _policy(obs):
            return obs["policy"] if isinstance(obs, dict) else obs

        def step(action):
            out = p_step(action)            # Probe's hook: samples the state BEFORE this step, then steps
            self.last_obs = _policy(out[0])  # the observation of the NEXT state (= what the next sample sees)
            return out

        def reset(*a, **kw):
            out = p_reset(*a, **kw)
            self.last_obs = _policy(out[0] if isinstance(out, tuple) else out)
            return out

        u.step, u.reset = step, reset
        print(f"[S81RECON] attached: {self.C} cameras, rigs {self.rigs}, extrinsics {self.o.extrinsics}, "
              f"cadence {self.o.cadence}, stride {self.o.env_stride}", flush=True)

    # ------------------------------------------------------------------ waves
    def _begin_wave(self):
        super()._begin_wave()                                 # per-episode D4 draws (Probe's private generators)
        torch = self.torch
        N, C = self.N, self.C
        if self.o.extrinsics == "on":
            import isaaclab.utils.math as mu
            uu = torch.rand((N, C, 6), generator=self.gen_ext, device=self.dev) * 2.0 - 1.0
            dp = uu[..., :3] * self.pos_j
            ang = uu[..., 3:] * self.rot_j
            for c, cam in enumerate(self.cam_objs):
                p0, q0 = self.nom[c]
                qj = mu.quat_from_euler_xyz(ang[:, c, 0], ang[:, c, 1], ang[:, c, 2])
                cam._offset_pos[:] = (p0[None] + dp[:, c]).to(cam._offset_pos.dtype)
                cam._offset_quat[:] = mu.quat_mul(qj, q0[None].expand(N, 4)).to(cam._offset_quat.dtype)
            self.ext = torch.cat([dp, ang], -1)               # (N, C, 6): m, rad
        else:
            self.ext = torch.zeros((N, C, 6), device=self.dev)
        self.part = 0

    def _flush(self):
        import numpy as np
        if not self.buf or self.nbuf == 0:
            return
        out = {k: np.concatenate(v, 0) for k, v in self.buf.items() if v}
        f = self.out / f"part_w{self.wave:02d}_{self.part:03d}.npz"
        np.savez(f, **out)
        nb = f.stat().st_size
        self.written["samples"] += int(len(out["idx"]))
        self.written["bytes"] += int(nb)
        self.written["parts"].append({"file": f.name, "samples": int(len(out["idx"])), "bytes": int(nb)})
        self.part += 1
        self.buf, self.nbuf = {}, 0

    def _end_wave(self):
        import numpy as np
        if self.buf is None or self.wave < 0:
            return
        self._flush()
        ep = np.stack([np.stack([self.ep[c][k].cpu().numpy() for k in PL.SON_KEYS], -1)
                       for c in range(self.C)], 1).astype(np.float32)
        np.savez(self.out / f"draws_w{self.wave:02d}.npz", ep_draws=ep, ext=self.ext.cpu().numpy().astype(np.float32))
        print(f"[S81RECON] wave {self.wave} closed: {self.written['samples']} samples so far, "
              f"{self.written['bytes'] / 2**30:.2f} GiB ({time.time() - self.wave_t0:.0f} s)", flush=True)
        self.buf = None

    def _put(self, **kw):
        if self.buf is None:
            self.buf = {}
        n = 0
        for k, v in kw.items():
            self.buf.setdefault(k, []).append(v)
            n = len(v)
        self.nbuf += n
        if self.nbuf >= int(self.o.flush_every):
            self._flush()

    # ------------------------------------------------------------------ one chunk of one sampled step
    def _sample_chunk(self, sel, tm):
        import numpy as np
        torch, s81, s81m = self.torch, self.s81, self.s81m
        B, C, P, H = int(sel.numel()), self.C, PL.NPIX * PL.NPIX, PL.NPIX
        sync = torch.cuda.synchronize
        if self.last_obs is None:
            raise RuntimeError("[S81RECON] no policy observation cached before the first sample")
        sync()
        ta = time.perf_counter()
        # 1. mesh poses through the first camera's own update; every camera's world rays (jittered offsets)
        cam0 = self.cam_objs[0]
        cam0._is_outdated[:] = False
        cam0._is_outdated[sel] = True
        _ = cam0.data
        mpos = cam0._mesh_positions_w[sel]
        mrot = cam0._mesh_orientations_w[sel][..., [1, 2, 3, 0]]
        starts, dirs = [], []
        for cam in self.cam_objs:
            cam._update_ray_infos(sel)
            starts.append(cam._ray_starts_w[sel])
            dirs.append(cam._ray_directions_w[sel])
        S = torch.cat(starts, 1)
        Dd = torch.cat(dirs, 1)
        T, ID, NRM = self.cast(S, Dd, torch.full(S.shape[:2], s81.CAST_MAX_DISTANCE_M, device=self.dev),
                               mpos, mrot, self.M)
        sync()
        tm["cast"] += time.perf_counter() - ta
        tb = time.perf_counter()
        # 2. ground truth: foot rings + anchor rings, world-down casts on the ground mesh (target 0)
        rd = self.robot.data
        rp, rq = rd.root_pos_w[sel], rd.root_quat_w[sel]
        yaw = PL.yaw_of(PL.quat_to_mat(rq))
        pad = rd.body_pos_w[sel][:, self.pad_b]                                       # (B, 6, 3) CPU foot order
        cmd = self.cmd_term.vel_command_b[sel]
        cen = self.rl.centres(rp[:, :2], yaw, pad[..., :2], cmd[:, :2])
        xy = torch.cat([self.rl.points(cen, yaw), pad[..., :2]], 1)                   # (B, 12 K + 6, 2)
        z0 = (rp[:, 2] + 5.0)[:, None].expand(-1, xy.shape[1])
        st = torch.cat([xy, z0[..., None]], -1)
        dn = torch.zeros_like(st)
        dn[..., 2] = -1.0
        tz, idz, _ = self.cast(st, dn, torch.full(st.shape[:2], 50.0, device=self.dev), mpos[:, :1], mrot[:, :1], 1)
        zz = torch.where(idz >= 0, z0 - tz, torch.full_like(tz, float("nan")))
        tz_feet = zz[:, -6:]
        zref = RL.median6(tz_feet)
        ring = (zz[:, :-6] - zref[:, None]).reshape(B, RL.N_RINGS, self.rl.K)
        self.gt_check["samples"] += B
        self.gt_check["ring_nan"] += int(torch.isnan(ring).any(-1).any(-1).sum())
        self.gt_check["zref_nan"] += int(torch.isnan(zref).sum())
        obs = self.last_obs[sel]
        prop = RL.student_proprio(obs)
        scan = RL.teacher_scan(obs)
        sync()
        tm["points"] += time.perf_counter() - tb
        tc = time.perf_counter()
        # 3. per camera: the 100 x 100 and the bin-then-corrupt 50 x 50 delivered images (D4, per-episode draws)
        img100 = torch.zeros((B, C, H, H), dtype=torch.uint8, device=self.dev)
        img50 = torch.zeros((B, C, H // 2, H // 2), dtype=torch.uint8, device=self.dev)
        kw = dict(far_run=s81.FAR_RUN_DEFAULT_M, cast_max=s81.CAST_MAX_DISTANCE_M, edge_jump=s81.EDGE_JUMP_M,
                  mix_invalid_frac=s81.MIX_INVALID_FRAC, cos_grazing=self.cos_grazing, unit0_gain=s81.UNIT0_GAIN,
                  unit0_code_max=s81.UNIT0_CODE_MAX, unit0_ceiling=s81.UNIT0_CEILING_M)
        for c in range(C):
            sl = slice(c * P, (c + 1) * P)
            d = T[:, sl]
            hit = ID[:, sl] >= 0
            nr, dr = NRM[:, sl], Dd[:, sl]
            fin = hit & torch.isfinite(nr).all(-1)
            inc = torch.where(fin, (nr * dr).sum(-1).abs() / nr.norm(dim=-1).clamp_min(1e-12),
                              torch.full_like(d, float("nan")))
            d = torch.where(hit, d, torch.full_like(d, float("inf"))).reshape(B, H, H)
            inc = inc.reshape(B, H, H)
            ep = {k: self.ep[c][k][sel] for k in PL.SON_KEYS}
            dm, v = s81m.sensor_model(d, inc, ep, generator=self.gen_px[c], **kw)
            img100[:, c] = RL.pack_u8(s81m.normalise(dm, v, far_run=s81.FAR_RUN_DEFAULT_M,
                                                     floor=s81.DEPTH_NORM_FLOOR_M), v)
            d2, inc2 = s81m.bin2x2_masked(d, inc)
            dm2, v2 = s81m.sensor_model(d2, inc2, ep, generator=self.gen_px50[c], **kw)
            img50[:, c] = RL.pack_u8(s81m.normalise(dm2, v2, far_run=s81.FAR_RUN_DEFAULT_M,
                                                    floor=s81.DEPTH_NORM_FLOOR_M), v2)
        sync()
        tm["pixels"] += time.perf_counter() - tc
        if not self.selfcheck:
            self.selfcheck = {"obs_width": int(self.last_obs.shape[1]), "prop_width": int(prop.shape[1]),
                              "scan_width": int(scan.shape[1]), "ring_points": int(self.rl.K),
                              "valid_frac_100_first": float((img100 > 0).float().mean()),
                              "valid_frac_50_first": float((img50 > 0).float().mean())}
            print(f"[S81RECON] self-check {self.selfcheck}", flush=True)
        nump = lambda x: x.detach().cpu().numpy()  # noqa: E731
        idx = np.stack([np.full(B, self.wave), nump(sel), np.full(B, self.t)], 1).astype(np.int32)
        self._put(idx=idx, img100=nump(img100), img50=nump(img50), prop=nump(prop).astype(np.float32),
                  scan=nump(scan).astype(np.float16), ring=nump(ring).astype(np.float16),
                  cmd=nump(cmd).astype(np.float32), joint_pos=nump(rd.joint_pos[sel]),
                  root_pos=nump(rp).astype(np.float32), root_quat=nump(rq).astype(np.float32),
                  zref=nump(zref).astype(np.float32), tz_feet=nump(tz_feet).astype(np.float32),
                  ext=nump(self.ext[sel]).astype(np.float16))

    # ------------------------------------------------------------------ close
    def finish(self):
        if self.closed or not self.attached:
            return
        self._end_wave()
        self.closed = True
        import numpy as np
        tms = [x for i, x in enumerate(self.timing) if i > 0]
        summ = {"samples_total": len(self.timing)}
        if tms:
            arr = np.array([[x["n"], x["ms"], x["cast"], x["points"], x["pixels"]] for x in tms])
            summ.update({"sampled_steps": len(tms), "envs_mean": float(arr[:, 0].mean()),
                         "ms_mean": float(arr[:, 1].mean()), "ms_per_env_mean": float((arr[:, 1] / arr[:, 0]).mean()),
                         "cast_ms_mean": float(arr[:, 2].mean()), "gt_ms_mean": float(arr[:, 3].mean()),
                         "images_ms_mean": float(arr[:, 4].mean())})
            if len(set(arr[:, 0])) > 1:
                A = np.stack([np.ones(len(arr)), arr[:, 0]], 1)
                coef, *_ = np.linalg.lstsq(A, arr[:, 1], rcond=None)
                summ["fit_ms"] = {"fixed": float(coef[0]), "per_env": float(coef[1])}
        w = self.written
        meta = {
            "tool": "s81_recon_collect.py", "started_utc": self.started,
            "ended_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv, "opts": vars(self.o),
            "env_seed": self.env_seed, "num_envs": self.N, "waves": self.wave + 1,
            "cameras": self.cams, "rigs": self.rigs, "camera_spec": {k: v for k, v in self.spec.items()
                                                                     if k not in ("cameras", "rigs")},
            "ring": {"names": list(RL.RING_NAMES), "K": self.rl.K, "offsets_b": self.rl.offsets.tolist(),
                     "nominal_stance_b": RL.NOMINAL_STANCE_B.tolist(), "step_m": RL.STEP_M,
                     "reference": "median terrain z under the six footpads (world-down cast on the ground mesh)",
                     "frame": "body-yaw (gravity-aligned, rotated by root yaw)"},
            "son_keys": list(PL.SON_KEYS), "son_ranges": self.ranges,
            "extrinsics": {"on": self.o.extrinsics == "on", "pos_jitter_m": self.pos_j,
                           "rot_jitter_rad": self.rot_j, "order": "dx dy dz (m, body), roll pitch yaw (rad, body)"},
            "far_run_m": self.s81.FAR_RUN_DEFAULT_M,
            "image_contract": "uint8: 0 invalid, 1 + round(254 depth_norm) valid; depth_norm = clip((d - 0.15) / "
                              "(1.5 - 0.15), 0, 1)",
            "img50": "omni_s81_math.bin2x2_masked of the RAW cast (+ incidence), then the D4 stack at 50 x 50 "
                     "(the rig term's BINN 2 path)",
            "prop": "obs[:, :89], tile flags 11-12 := (1, 0), columns 13-14 (privileged velocity) removed -> 87",
            "scan": "obs[:, 89:197] (teacher height scan as the teacher sees it)",
            "d3_timing": "omitted: every sampled step's images are cast at that step's state (no capture clock, "
                         "latency or frame drop)",
            "timing": summ, "timing_samples": self.timing, "written": w,
            "bytes_per_sample": (w["bytes"] / w["samples"]) if w["samples"] else None,
            "gt_check": self.gt_check, "selfcheck": self.selfcheck, "notes": self.notes,
            "sha256": {"collector": _sha(Path(__file__)), "recon_lib": _sha(HERE / "recon_lib.py"),
                       "probe8": _sha(P8_PATH), "probe_lib": _sha(CAMP / "probe_isaac" / "probe_lib.py"),
                       "spec": _sha(CAMP / "cameras_s81.yaml")},
            "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")},
        }
        try:
            meta["gpu_max_mem_allocated_gb"] = float(self.torch.cuda.max_memory_allocated()) / 2**30
        except Exception:  # noqa: BLE001
            pass
        meta["complete"] = True
        (self.out / "recon_meta.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"[S81RECON] recon_meta.json written: {summ}; {w['samples']} samples, {w['bytes'] / 2**30:.2f} GiB",
              flush=True)


def main():
    P8.parse = parse
    P8.Probe = ReconProbe
    P8.main()


if __name__ == "__main__":
    main()
