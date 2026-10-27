# SPDX-License-Identifier: BSD-3-Clause
"""The phase-locked multi-mesh ray-caster camera of the SEN0581 rig (campaign 2026-10-26_sen0581_cameras, PLAN
step 2 / D2-D3; DEFAULT OFF -- built only by ``config/crab_hex/omni_s81_rig.py``).

WHY A SUBCLASS. IsaacLab's sensor base marks an env outdated when ``timestamp - last_update >= update_period`` and,
on a lazy read, stamps ``last_update`` with the READ time. With a 0.02 s policy step and ``update_period`` 0.05 a
per-step read therefore fires every 3rd step: 16.7 Hz for every env and every camera, in lockstep
(research/FACTS.md simsensor K3). A real SEN0581 runs a free clock at 10-19 fps with its own phase, so
:class:`PhasedMultiMeshRayCasterCamera` replaces the period rule with a per-env capture schedule:

* at every reset (and once at initialisation) each env draws ``fps ~ U(fps_range)``, ``phase ~ U(0, 1/fps)`` and a
  per-episode frame-drop probability ``~ U(frame_drop_range)`` (:func:`omni_s81_math.draw_schedule`); the first
  capture is due at ``t = phase`` on the sensor clock (seconds since the env's reset), then every ``1/fps``;
* an env is outdated ONLY when its clock reaches its next capture time (``update``); the capture is taken on that
  physics step (``capture_on_physics_step`` True, the default: the image is the state at the grid point, not at the
  next observation read) and ONLY the due envs are cast; the next capture moves one period on from the nominal
  grid point, so the realised schedule never drifts with the 0.005 s physics step;
* a due capture is LOST with the episode's drop probability (no cast; the term then repeats its last frame);
* per env it records the capture count (monotonic, never reset -- the term detects a new frame by it), the sensor
  time of the newest capture and the episode (reset count) it was taken in, a drop counter and a reset counter.

``capture_on_physics_step=False`` keeps the lazy behaviour (due envs are cast at the next ``data`` read, stamped with
the read time) -- for probe scripts that want the capture and the robot state from the same instant.

Every draw uses a PRIVATE generator seeded from ``torch.initial_seed()`` (the env's seed) and ``cfg.rng_salt``
(``omni_s81_math.make_generator``), so the rig adds no draw to the global stream and no two cameras share one.
(IsaacLab's own ``RayCaster.reset`` still draws its zero-width drift from the global stream -- one draw per camera
per reset, exactly as the four v0 ``RayCasterCamera``s do.)

The ray targets are the link prims of ``omni_camera_s81.targets_for`` (identity mesh offset; see that module).
With ``"normals"`` in ``data_types`` the class also stores ``|cos(incidence)|`` per pixel at each capture (the ray
direction is the capture's own; misses ``nan``), which the grazing dropout of the sensor-model term reads.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera, MultiMeshRayCasterCameraCfg
from isaaclab.utils import configclass

from parkour_tasks.crab_hex_omni_task.mdp import omni_s81_math as s81m


class PhasedMultiMeshRayCasterCamera(MultiMeshRayCasterCamera):
    """A :class:`MultiMeshRayCasterCamera` on a per-env free-running capture clock (see the module docstring)."""

    cfg: PhasedMultiMeshRayCasterCameraCfg

    def __init__(self, cfg: PhasedMultiMeshRayCasterCameraCfg):
        if not str(getattr(cfg, "rng_salt", "") or "").strip():
            raise ValueError(f"{type(self).__name__} @ {cfg.prim_path!r}: rng_salt is empty -- every camera needs its "
                             "own salt (else cameras sharing a seed draw identical clocks)")
        if float(cfg.update_period) != 0.0:
            raise ValueError(f"{type(self).__name__}: update_period must be 0.0 (the capture schedule replaces it), "
                             f"got {cfg.update_period}")
        if int(cfg.history_length) != 0:
            raise ValueError(f"{type(self).__name__}: history_length must be 0, got {cfg.history_length}")
        lo, hi = (float(v) for v in cfg.fps_range)
        if not (0.0 < lo <= hi):
            raise ValueError(f"{type(self).__name__}: fps_range must satisfy 0 < lo <= hi, got {cfg.fps_range!r}")
        super().__init__(cfg)

    # ------------------------------------------------------------------ properties (all per env, sensor device)
    @property
    def sensor_time(self) -> torch.Tensor:
        """Seconds since each env's last reset (the clock every capture / latency comparison uses)."""
        return self._timestamp

    @property
    def fps(self) -> torch.Tensor:
        return self._fps

    @property
    def period(self) -> torch.Tensor:
        return self._period

    @property
    def phase(self) -> torch.Tensor:
        return self._phase

    @property
    def next_capture(self) -> torch.Tensor:
        return self._next_capture

    @property
    def frame_drop_prob(self) -> torch.Tensor:
        return self._p_frame_drop

    @property
    def capture_count(self) -> torch.Tensor:
        """Captures taken (cast), monotonic over the whole run -- a change means a new frame."""
        return self._capture_count

    @property
    def capture_time(self) -> torch.Tensor:
        """Sensor time of the env's newest capture, on the clock of the episode it was taken in (``nan`` before the
        run's first); :attr:`capture_episode` names that episode."""
        return self._capture_time

    @property
    def capture_episode(self) -> torch.Tensor:
        """:attr:`reset_count` at the env's newest capture (equal to the current one -> taken this episode)."""
        return self._capture_episode

    @property
    def drop_count(self) -> torch.Tensor:
        """Captures lost to the frame-drop draw (monotonic)."""
        return self._drop_count

    @property
    def skipped_slots(self) -> torch.Tensor:
        """Grid points passed without a capture because more than a period elapsed between updates (should stay 0)."""
        return self._skipped_slots

    @property
    def reset_count(self) -> torch.Tensor:
        return self._reset_count

    @property
    def episode_capture_count(self) -> torch.Tensor:
        return self._episode_captures

    @property
    def incidence_cos(self) -> torch.Tensor | None:
        """``(N, H, W)`` ``|cos(incidence)|`` of the newest capture (``None`` without the normals annotator)."""
        return self._incidence_cos

    # ------------------------------------------------------------------ operations
    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = self._resolve_ids(env_ids)
        # The base marks every reset env outdated (a full-image read right after the reset): the schedule owns that
        # flag here, and the first capture of the episode is at ``phase``.
        self._is_outdated[ids] = False
        self._reset_count[ids] += 1
        self._episode_captures[ids] = 0
        # NOTE: ``_capture_time`` is NOT wiped: a capture taken on this step's physics substeps before the reset keeps
        # its (old-episode) time, and ``_capture_episode`` says which episode it belongs to.
        self._draw_schedule(ids)

    def update(self, dt: float, force_recompute: bool = False):
        self._timestamp += dt
        self._is_outdated |= self._timestamp + s81m.TIME_EPS >= self._next_capture
        if self.cfg.capture_on_physics_step or force_recompute or self._is_visualizing:
            self._update_outdated_buffers()

    # ------------------------------------------------------------------ implementation
    def _resolve_ids(self, env_ids) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return self._ALL_INDICES
        return torch.as_tensor(env_ids, device=self._device, dtype=torch.long).reshape(-1)

    def _initialize_impl(self):
        super()._initialize_impl()
        n, dev = self._num_envs, self._device
        self._generator = s81m.make_generator(torch.initial_seed(), f"s81-sensor:{self.cfg.rng_salt}", dev)
        self._fps = torch.zeros(n, device=dev)
        self._period = torch.ones(n, device=dev)
        self._phase = torch.zeros(n, device=dev)
        self._next_capture = torch.zeros(n, device=dev)
        self._p_frame_drop = torch.zeros(n, device=dev)
        self._capture_count = torch.zeros(n, dtype=torch.long, device=dev)
        self._capture_time = torch.full((n,), float("nan"), device=dev)
        self._capture_episode = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._drop_count = torch.zeros(n, dtype=torch.long, device=dev)
        self._skipped_slots = torch.zeros(n, dtype=torch.long, device=dev)
        self._reset_count = torch.zeros(n, dtype=torch.long, device=dev)
        self._episode_captures = torch.zeros(n, dtype=torch.long, device=dev)
        self._incidence_cos = None
        if "normals" in self.cfg.data_types:
            self._incidence_cos = torch.full((n, *self.image_shape), float("nan"), device=dev)
        self._draw_schedule(self._ALL_INDICES)
        # nothing is captured until the schedule says so (the base initialises every env outdated)
        self._is_outdated[:] = False

    def _draw_schedule(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        fps, period, phase, p_drop = s81m.draw_schedule(self._generator, int(ids.numel()), self.cfg.fps_range,
                                                        self.cfg.frame_drop_range)
        self._fps[ids] = fps
        self._period[ids] = period
        self._phase[ids] = phase
        self._next_capture[ids] = phase
        self._p_frame_drop[ids] = p_drop

    def _update_outdated_buffers(self):
        """Capture every due env: advance its schedule, apply the frame-drop draw, cast the survivors only."""
        ids = self._is_outdated.nonzero().squeeze(-1)
        if ids.numel() == 0:
            return
        self._is_outdated[ids] = False
        now = self._timestamp[ids]
        new_next, slots = s81m.advance_schedule(self._next_capture[ids], self._period[ids], now)
        self._next_capture[ids] = new_next
        self._skipped_slots[ids] += slots - 1
        drop = torch.rand(ids.shape, generator=self._generator, device=self._generator.device) < self._p_frame_drop[ids]
        if bool(drop.any()):
            self._drop_count[ids[drop]] += 1
        keep = ids[~drop]
        if keep.numel() == 0:
            return
        self._update_buffers_impl(keep)
        self._timestamp_last_update[keep] = self._timestamp[keep]
        self._capture_time[keep] = self._timestamp[keep]
        self._capture_episode[keep] = self._reset_count[keep]
        self._capture_count[keep] += 1
        self._episode_captures[keep] += 1

    def _update_buffers_impl(self, env_ids: Sequence[int] | torch.Tensor | None):
        super()._update_buffers_impl(env_ids)
        if self._incidence_cos is None:
            return
        ids = self._resolve_ids(env_ids)
        normals = self._data.output["normals"][ids].reshape(ids.numel(), -1, 3)
        dirs = self._ray_directions_w[ids]
        fin = torch.isfinite(normals).all(dim=-1)
        nn_ = torch.where(fin[..., None], normals, torch.zeros_like(normals))
        cos = (nn_ * dirs).sum(-1).abs() / nn_.norm(dim=-1).clamp_min(1e-12)
        cos = torch.where(fin, cos, torch.full_like(cos, float("nan")))
        self._incidence_cos[ids] = cos.view(-1, *self.image_shape)


@configclass
class PhasedMultiMeshRayCasterCameraCfg(MultiMeshRayCasterCameraCfg):
    """Cfg of :class:`PhasedMultiMeshRayCasterCamera`. ``update_period`` must stay 0 (the schedule replaces it)."""

    class_type: type = PhasedMultiMeshRayCasterCamera

    fps_range: tuple[float, float] = (10.0, 19.0)
    """Per (env, camera) capture rate, drawn U(lo, hi) at every reset (cameras_s81.yaml ``timing.fps``)."""

    frame_drop_range: tuple[float, float] = (0.0, 0.05)
    """Per-episode probability that a due capture is lost (cameras_s81.yaml ``timing.frame_drop``)."""

    capture_on_physics_step: bool = True
    """True: cast on the physics step a capture falls due. False: cast at the next ``data`` read (lazy)."""

    rng_salt: str = ""
    """REQUIRED, unique per camera: salts the private generator (the builders pass the camera's scene name)."""
