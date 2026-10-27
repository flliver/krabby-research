# SPDX-License-Identifier: BSD-3-Clause
"""The SEN0581 sensor-model observation term and the extrinsic reset event (campaign 2026-10-26_sen0581_cameras,
PLAN step 3 / D3, D4, D7; DEFAULT OFF -- wired only by ``config/crab_hex/omni_s81_rig.py`` when
``KRABBY_OMNI_CAMERA_RIG`` selects an s81 rig).

:class:`s81_depth_image` -- one camera's delivered image, ``(N, 2, H, W)``: channel 0 ``depth_norm``, channel 1 the
validity mask (cameras_s81.yaml ``sensor.output``, the deploy contract). Read EVERY policy step:

1. it reads the phased camera (``omni_s81_camera.PhasedMultiMeshRayCasterCamera``) and finds the envs whose capture
   counter advanced since its last read (at most one capture per env per policy step: ``fps_max * step_dt < 1`` is
   checked at construction, so no capture is ever overwritten before the term sees it);
2. for those envs only, on the RAW cast: optional 2x2 masked binning (``binn=2``, BINN 2 -> 50 x 50), then the D4
   corruption stack (``omni_s81_math.sensor_model``; ``sensor_model=False`` -> geometry only), then the
   normalisation, and pushes ``(frame, t_capture)`` into the env's ring (:class:`omni_s81_math.FrameRing`);
3. it returns, per env, the newest ring frame with ``t_capture + latency <= now`` (``timing=False``: latency 0, the
   newest capture), else an all-invalid frame. The ring is cleared at reset, so an episode never sees the previous
   episode's frames, and until its first deliverable frame the policy sees "no data", exactly as the hardware does.

Per-episode draws (scale, bias, sigma0, k, p_mix, dropout, near gate, latency) are re-drawn at every reset, from a
private generator (``omni_s81_math.make_generator``: no global-stream draws). The far gate ``far_run`` is the run's
fixed knob (``KRABBY_OMNI_S81_FAR_RUN``), never per episode.

Logged state (per env, current episode; the step-5 smoke reads it): :attr:`now`, :attr:`delivered_t_capture`
(``nan`` when nothing is deliverable), :attr:`delivered_age`, :attr:`latency`, :attr:`episode_draws`,
:attr:`frames_pushed`, :attr:`last_new_ids`.

:class:`s81_extrinsic_jitter` -- the D7 reset event: per env, per camera, an independent body-frame jitter of the
mount (``+-pos_jitter_m`` per axis, ``+-rot_jitter_deg`` per roll / pitch / yaw axis), composed onto the NOMINAL
offset (never onto the previous episode's) and written into the camera's ``_offset_pos`` / ``_offset_quat``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as s81
from parkour_tasks.crab_hex_omni_task.mdp import omni_s81_math as s81m

if TYPE_CHECKING:
    from parkour_isaaclab.envs import ParkourManagerBasedRLEnv

#: The per-episode draws of the term, in draw order (one ``(n, len)`` uniform per reset).
EPISODE_KEYS = ("scale_err", "bias_m", "sigma0_m", "k_per_m", "p_mix", "dropout", "near_m", "latency_s")


def _resolve_ranges(ranges) -> dict:
    """The spec's :data:`omni_camera_s81.EPISODE_RANGES`, with an optional bench-narrowed override (subset of keys)."""
    out = {k: (float(v[0]), float(v[1])) for k, v in s81.EPISODE_RANGES.items()}
    for k, v in dict(ranges or {}).items():
        if k not in out:
            raise ValueError(f"s81_depth_image: unknown range key {k!r}; expected a subset of {tuple(out)}")
        lo, hi = float(v[0]), float(v[1])
        if hi < lo:
            raise ValueError(f"s81_depth_image: range {k} = {v!r} is empty")
        out[k] = (lo, hi)
    if out["near_m"][1] >= s81.FAR_RUN_PROBE_VALUES_M[0] or out["near_m"][0] < 0.0:
        raise ValueError(f"s81_depth_image: near gate range {out['near_m']} is not below the far gate")
    if out["latency_s"][0] < 0.0:
        raise ValueError(f"s81_depth_image: negative latency {out['latency_s']}")
    return out


class s81_depth_image(ManagerTermBase):
    """One SEN0581 camera's delivered ``(N, 2, H, W)`` image (see the module docstring). DEFAULT OFF.

    Params: ``sensor_cfg`` (the phased camera), ``far_run`` (m), ``binn`` (1 | 2), ``sensor_model`` (bool: the D4
    stack), ``timing`` (bool: the D3 latency), ``grazing`` (bool: the grazing dropout; needs ``normals`` on the
    camera), optional ``ranges`` (dict overriding a subset of ``omni_camera_s81.EPISODE_RANGES``).
    """

    def __init__(self, cfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.sensor_name = p["sensor_cfg"].name
        self.sensor = env.scene[self.sensor_name]
        for attr in ("capture_count", "capture_time", "sensor_time", "fps"):
            if not hasattr(self.sensor, attr):
                raise TypeError(f"s81_depth_image: scene[{self.sensor_name!r}] is a {type(self.sensor).__name__}, not "
                                "a PhasedMultiMeshRayCasterCamera")
        if s81.DEPTH_DATA_TYPE not in self.sensor.cfg.data_types:
            raise ValueError(f"s81_depth_image: {self.sensor_name} does not cast {s81.DEPTH_DATA_TYPE!r}")
        if self.sensor.cfg.depth_clipping_behavior != s81.DEPTH_CLIPPING:
            raise ValueError(f"s81_depth_image: {self.sensor_name} clips ({self.sensor.cfg.depth_clipping_behavior!r});"
                             f" the term needs {s81.DEPTH_CLIPPING!r} (misses as inf)")
        self.far_run = float(p["far_run"])
        s81.parse_far_run(self.far_run)  # the knob's own bounds
        self.binn = int(p["binn"])
        if self.binn not in (1, 2):
            raise ValueError(f"s81_depth_image: binn must be 1 or 2, got {p['binn']!r}")
        self.use_model = bool(p["sensor_model"])
        self.use_timing = bool(p["timing"])
        self.grazing = bool(p["grazing"]) and self.use_model
        if self.grazing and s81.NORMALS_DATA_TYPE not in self.sensor.cfg.data_types:
            raise ValueError(f"s81_depth_image: grazing is on but {self.sensor_name} does not cast 'normals'")
        self.ranges = _resolve_ranges(p.get("ranges"))
        h, w = (int(v) for v in self.sensor.image_shape)
        if h % self.binn or w % self.binn:
            raise ValueError(f"s81_depth_image: a {h} x {w} grid cannot be binned by {self.binn}")
        self.out_shape = (h // self.binn, w // self.binn)
        fps_max = float(self.sensor.cfg.fps_range[1])
        step_dt = float(env.step_dt)
        if not fps_max * step_dt < 1.0:
            raise ValueError(f"s81_depth_image: fps_max {fps_max} x policy step {step_dt} s >= 1 -- two captures could "
                             "land between two reads and the older one would be lost")
        lat_max = self.ranges["latency_s"][1] if self.use_timing else 0.0
        self.ring = s81m.FrameRing(self.num_envs, s81m.ring_slots(lat_max, fps_max, float(env.physics_dt)),
                                   self.out_shape, self.device)
        self.cos_grazing = math.cos(math.radians(s81.GRAZING_DEG)) if self.grazing else None
        self.generator = s81m.make_generator(torch.initial_seed(), f"s81-term:{self.sensor_name}", self.device)
        n = self.num_envs
        self.episode_draws = {k: torch.zeros(n, device=self.device) for k in EPISODE_KEYS}
        self._draw_episode(torch.arange(n, device=self.device))
        self.last_seen = self.sensor.capture_count.clone().to(self.device)
        self.now = torch.zeros(n, device=self.device)
        self.delivered_t_capture = torch.full((n,), float("nan"), device=self.device)
        self.delivered_age = torch.full((n,), float("nan"), device=self.device)
        self.frames_pushed = torch.zeros(n, dtype=torch.long, device=self.device)
        self.last_new_ids = torch.zeros(0, dtype=torch.long, device=self.device)

    @property
    def latency(self) -> torch.Tensor:
        """The latency the delivery rule applies (0 when ``timing`` is off)."""
        lat = self.episode_draws["latency_s"]
        return lat if self.use_timing else torch.zeros_like(lat)

    # ------------------------------------------------------------------ manager hooks
    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        self.ring.clear(ids)
        # captures taken before this reset (the old episode's, on this step's physics substeps) are never pushed
        self.last_seen[ids] = self.sensor.capture_count[ids].to(self.device)
        self.delivered_t_capture[ids] = float("nan")
        self.delivered_age[ids] = float("nan")
        self.frames_pushed[ids] = 0
        self._draw_episode(ids)

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        far_run: float,
        binn: int,
        sensor_model: bool,
        timing: bool,
        grazing: bool,
        ranges: dict | None = None,
    ) -> torch.Tensor:
        data = self.sensor.data  # a lazy (capture_on_physics_step=False) camera casts its due envs here
        count = self.sensor.capture_count.to(self.device)
        jump = count - self.last_seen
        if bool((jump > 1).any()):
            raise RuntimeError(f"s81_depth_image[{self.sensor_name}]: {int((jump > 1).sum())} env(s) captured more "
                               "than once since the last read -- a frame was lost (is the term read every step?)")
        new = (jump > 0).nonzero().squeeze(-1)
        self.last_new_ids = new
        if new.numel() > 0:
            if bool((self.sensor.capture_episode[new] != self.sensor.reset_count[new]).any()):
                raise RuntimeError(f"s81_depth_image[{self.sensor_name}]: a capture from a previous episode reached the "
                                   "ring (the term was not reset with the sensor)")
            raw = data.output[s81.DEPTH_DATA_TYPE][new][..., 0].to(self.device)
            inc = self.sensor.incidence_cos
            inc = inc[new].to(self.device) if (inc is not None and self.grazing) else None
            if self.binn == 2:
                raw, inc = s81m.bin2x2_masked(raw, inc)
            d, valid = self._measure(new, raw, inc)
            dn = s81m.normalise(d, valid, far_run=self.far_run, floor=s81.DEPTH_NORM_FLOOR_M)
            t_cap = self.sensor.capture_time[new].to(self.device)
            self.ring.push(new, dn, valid, t_cap)
            self.frames_pushed[new] += 1
            self.last_seen[new] = count[new]
        self.now = self.sensor.sensor_time.to(self.device).clone()
        depth, valid, t = self.ring.deliver(self.now, self.latency)
        self.delivered_t_capture = t
        self.delivered_age = self.now - t
        return torch.stack([depth, valid.to(depth.dtype)], dim=1)

    # ------------------------------------------------------------------ internals
    def _draw_episode(self, ids: torch.Tensor) -> None:
        u = torch.rand((int(ids.numel()), len(EPISODE_KEYS)), generator=self.generator, device=self.device)
        for j, key in enumerate(EPISODE_KEYS):
            lo, hi = self.ranges[key]
            self.episode_draws[key][ids] = lo + (hi - lo) * u[:, j]

    def _measure(self, ids: torch.Tensor, raw: torch.Tensor, inc: torch.Tensor | None):
        if not self.use_model:
            return s81m.geometry_only(raw, far_run=self.far_run)
        ep = {k: self.episode_draws[k][ids] for k in ("scale_err", "bias_m", "sigma0_m", "k_per_m", "p_mix",
                                                       "dropout", "near_m")}
        return s81m.sensor_model(
            raw, inc, ep, far_run=self.far_run, generator=self.generator, cast_max=s81.CAST_MAX_DISTANCE_M,
            edge_jump=s81.EDGE_JUMP_M, mix_invalid_frac=s81.MIX_INVALID_FRAC, cos_grazing=self.cos_grazing,
            unit0_gain=s81.UNIT0_GAIN, unit0_code_max=s81.UNIT0_CODE_MAX, unit0_ceiling=s81.UNIT0_CEILING_M)


# ---------------------------------------------------------------------------------------------- extrinsics (D7)
#: The ``cfg.events`` attribute (and event-manager term name) the s81 rig builder creates.
S81_EXTRINSICS_EVENT = "s81_extrinsics"


def nominal_offset_world(cam_cfg, device):
    """``(pos (3,), quat_world (4,))`` of a camera cfg's nominal offset -- the sensor's own init computation
    (``MultiMeshRayCasterCamera._initialize_rays_impl``): ``convert_camera_frame_orientation_convention(rot,
    origin=convention, target="world")``."""
    rot = torch.tensor([list(cam_cfg.offset.rot)], device=device, dtype=torch.float32)
    q_w = math_utils.convert_camera_frame_orientation_convention(rot, origin=cam_cfg.offset.convention, target="world")
    pos = torch.tensor(list(cam_cfg.offset.pos), device=device, dtype=torch.float32)
    return pos, q_w[0]


class s81_extrinsic_jitter(ManagerTermBase):
    """Reset-mode event: per env, per camera, body-frame mount jitter composed onto the NOMINAL offset (D7).

    Params: ``sensor_names`` (scene attrs), ``pos_jitter_m``, ``rot_jitter_deg``.

    CONVENTION PROOF (why ``q_jit (x) q_nominal_world`` is right although ``_offset_quat`` holds the WORLD-convention
    quaternion). The camera's world rotation is ``q_body (x) _offset_quat`` (``combine_frame_transforms``), and
    ``_offset_quat = convert_camera_frame_orientation_convention(q_ros, "ros", "world")``. That conversion only ever
    RIGHT-multiplies the rotation matrix by constants: ros -> opengl negates columns 1 and 2 (``R diag(1, -1, -1)``),
    opengl -> world multiplies by ``M^T`` (``R M^T``); so ``R_world = R_ros C`` with one fixed ``C``. A rotation of
    the mount about the BODY axes acts on the LEFT of the body-frame offset: ``R_jit R_ros``; converting it gives
    ``(R_jit R_ros) C = R_jit (R_ros C) = R_jit R_world``. Left-multiplying the stored world-convention quaternion by
    ``q_jit`` is therefore exactly "the ROS offset jittered about the body axes", and the convention constant is
    untouched. ``_offset_pos`` is a body-frame vector (``combine_frame_transforms`` rotates it by ``q_body``), so the
    position jitter adds directly.

    Roll / pitch / yaw are independent ``U(-r, r)`` about body x / y / z (``quat_from_euler_xyz``: ``qz qy qx``;
    the order is immaterial at 2 deg, and is fixed). Every reset draws afresh around the nominal pose, so jitter
    never accumulates over episodes. Draws come from a private generator (no global-stream draws).

    Logged (per camera, per env, current episode): :attr:`pos_jitter` ``(N, 3)`` m, :attr:`rot_jitter` ``(N, 3)`` rad.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.sensor_names = tuple(p["sensor_names"])
        if not self.sensor_names:
            raise ValueError("s81_extrinsic_jitter: sensor_names is empty")
        self.sensors = {n: env.scene[n] for n in self.sensor_names}
        self.pos_jitter_m = float(p["pos_jitter_m"])
        self.rot_jitter_rad = math.radians(float(p["rot_jitter_deg"]))
        if self.pos_jitter_m < 0.0 or self.rot_jitter_rad < 0.0:
            raise ValueError(f"s81_extrinsic_jitter: negative jitter ({p['pos_jitter_m']}, {p['rot_jitter_deg']})")
        self.generator = s81m.make_generator(torch.initial_seed(), "s81-extrinsics:" + ",".join(self.sensor_names),
                                             self.device)
        self._nominal: dict = {}
        n = self.num_envs
        self.pos_jitter = {name: torch.zeros(n, 3, device=self.device) for name in self.sensor_names}
        self.rot_jitter = {name: torch.zeros(n, 3, device=self.device) for name in self.sensor_names}

    def _nominal_of(self, name: str):
        """The nominal offset, computed from the cfg exactly as the sensor's init did -- and, on first use, checked
        against the sensor's live buffers (nothing else may have written them)."""
        if name not in self._nominal:
            sensor = self.sensors[name]
            pos, q_w = nominal_offset_world(sensor.cfg, sensor.device)
            live_p, live_q = sensor._offset_pos, sensor._offset_quat
            if not (torch.allclose(live_p, pos.expand_as(live_p), atol=1e-6)
                    and torch.allclose(live_q, q_w.expand_as(live_q), atol=1e-6)):
                raise RuntimeError(f"s81_extrinsic_jitter: {name}'s offset buffers differ from its cfg before the first "
                                   "jitter -- something else writes the camera pose")
            self._nominal[name] = (pos, q_w)
        return self._nominal[name]

    def __call__(self, env, env_ids, sensor_names, pos_jitter_m, rot_jitter_deg):
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        k = int(ids.numel())
        for name in self.sensor_names:
            sensor = self.sensors[name]
            pos, q_w = self._nominal_of(name)
            u = torch.rand((k, 6), generator=self.generator, device=self.device) * 2.0 - 1.0
            dp = u[:, :3] * self.pos_jitter_m
            ang = u[:, 3:] * self.rot_jitter_rad
            q_j = math_utils.quat_from_euler_xyz(ang[:, 0], ang[:, 1], ang[:, 2])
            sid = ids.to(sensor.device)
            sensor._offset_pos[sid] = (pos.unsqueeze(0) + dp).to(sensor.device)
            sensor._offset_quat[sid] = math_utils.quat_mul(q_j, q_w.unsqueeze(0).expand(k, 4)).to(sensor.device)
            self.pos_jitter[name][ids] = dp
            self.rot_jitter[name][ids] = ang
