# SPDX-License-Identifier: BSD-3-Clause
"""The SEN0581 sensor model's pure-torch math (campaign 2026-10-26_sen0581_cameras, PLAN D3 / D4; DEFAULT OFF).

No Isaac import: the CPU unit tests path-load this module and exercise every piece the Isaac-side classes
(``omni_s81_camera.PhasedMultiMeshRayCasterCamera``, ``omni_s81_depth.s81_depth_image``) are thin wrappers around:

* :func:`draw_uniform` -- every random draw of the s81 rig goes through a PRIVATE ``torch.Generator`` seeded from the
  global seed and a per-object salt (:func:`private_seed`). The rig therefore adds ZERO draws to the global torch
  stream: the physics / DR / command draws of an s81 run are the v0 run's, so a teacher rolled on an s81 scene
  replays its v0 trajectory, and two cameras never share a stream.
* the capture schedule (:func:`draw_schedule`, :func:`advance_schedule`): per (env, camera) ``fps ~ U``, phase
  ``~ U(0, 1/fps)``, captures due at ``t_k = phase + k / fps`` on the sensor clock (seconds since the env's last
  reset), taken on the first physics step at or after ``t_k``.
* :func:`bin2x2_masked` -- the BINN 2 path: a 2x2 mean over VALID pixels of the raw cast (invalid excluded, a block
  with no valid pixel stays a miss), BEFORE the corruption stack (PLAN audit item 11: never resize an image that
  holds invalid sentinels).
* :func:`sensor_model` -- the D4 stack, in the PLAN's order: mixed pixels at depth edges, per-episode scale / bias,
  ``sigma0 + k d^2`` noise, grazing + random dropout, near / far gates and the UNIT=0 2.5 m ceiling, UNIT=0
  quantisation, ``inf`` / ``nan`` / miss -> invalid. :func:`geometry_only` is the sensor-off path.
* :func:`normalise` -- the deploy contract: ``depth_norm = clip((d - floor) / (far_run - floor), 0, 1)`` on valid
  pixels, 0 on invalid, plus the validity mask.
* :class:`FrameRing` -- the per-env ring of processed frames with their capture times; :meth:`FrameRing.deliver`
  returns the newest frame with ``t_capture + latency <= now`` (else an all-invalid frame).
"""

from __future__ import annotations

import math
import zlib

import torch
import torch.nn.functional as F

#: Tolerance of every "is it due / deliverable" comparison on the float32 sensor clock (the IsaacLab sensor base
#: uses the same 1e-6 in its own ``update``).
TIME_EPS = 1e-6
#: Private seeds are reduced modulo 2**63 (torch.Generator.manual_seed accepts that range).
_SEED_MOD = 1 << 63


def private_seed(base_seed: int, salt: str) -> int:
    """A private generator's seed: the global seed plus a stable per-object salt (crc32 of ``salt``)."""
    return (int(base_seed) + (zlib.crc32(salt.encode("utf-8")) << 20) + 0x5E0581) % _SEED_MOD


def make_generator(base_seed: int, salt: str, device) -> torch.Generator:
    """A ``torch.Generator`` on ``device`` seeded with :func:`private_seed`."""
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(private_seed(base_seed, salt))
    return g


def draw_uniform(generator: torch.Generator, shape, lo: float, hi: float) -> torch.Tensor:
    """``U(lo, hi)`` float32 of ``shape`` on the generator's device (``lo == hi`` still consumes the draw)."""
    if hi < lo:
        raise ValueError(f"empty range ({lo}, {hi})")
    u = torch.rand(shape, generator=generator, device=generator.device)
    return lo + (hi - lo) * u


# ---------------------------------------------------------------------------------------------- capture schedule
def draw_schedule(generator: torch.Generator, n: int, fps_range, frame_drop_range):
    """``(fps, period, phase, p_frame_drop)``, each ``(n,)``: one fresh capture clock per (env, camera).

    ``phase ~ U(0, 1/fps)`` is the first capture time after the reset; the three uniforms come from ONE draw of
    shape ``(n, 3)`` so the stream does not depend on how the caller splits it.
    """
    u = torch.rand((n, 3), generator=generator, device=generator.device)
    flo, fhi = float(fps_range[0]), float(fps_range[1])
    if not (0.0 < flo <= fhi):
        raise ValueError(f"fps_range must satisfy 0 < lo <= hi, got {fps_range!r}")
    dlo, dhi = float(frame_drop_range[0]), float(frame_drop_range[1])
    if not (0.0 <= dlo <= dhi < 1.0):
        raise ValueError(f"frame_drop_range must satisfy 0 <= lo <= hi < 1, got {frame_drop_range!r}")
    fps = flo + (fhi - flo) * u[:, 0]
    period = 1.0 / fps
    phase = period * u[:, 1]
    p_drop = dlo + (dhi - dlo) * u[:, 2]
    return fps, period, phase, p_drop


def advance_schedule(next_capture: torch.Tensor, period: torch.Tensor, now: torch.Tensor):
    """``(new_next, slots)`` for envs whose capture is due at ``now`` (``now + TIME_EPS >= next_capture``).

    The next capture is the first grid point ``next + k period`` strictly after ``now`` (``k >= 1``), so the
    schedule never drifts with the physics step it was taken on; ``slots = k`` is the number of grid points
    consumed (``> 1`` only if a whole period passed between two updates, which a 0.005 s physics step at
    <= 19 fps never does -- the caller counts them).
    """
    k = torch.floor((now + TIME_EPS - next_capture) / period) + 1.0
    k = torch.clamp(k, min=1.0)
    return next_capture + k * period, k.to(torch.long)


# ---------------------------------------------------------------------------------------------- binning
def valid_depth(d: torch.Tensor) -> torch.Tensor:
    """A cast pixel is a return when finite and positive (misses: ``inf`` radial / ``nan`` planar)."""
    return torch.isfinite(d) & (d > 0.0)


def bin2x2_masked(d: torch.Tensor, extra: torch.Tensor | None = None):
    """``(n, H, W)`` -> ``(n, H/2, W/2)``: the mean of each 2x2 block over its RETURN pixels (BINN 2).

    A block with no return is a miss (``inf``). ``extra`` (same shape, e.g. the incidence cosine) is averaged over
    the same pixels (``nan`` where the block has none). Returns ``(d_binned, extra_binned_or_None)``.
    """
    n, h, w = d.shape
    if h % 2 or w % 2:
        raise ValueError(f"2x2 binning needs an even grid, got {h} x {w}")
    ok = valid_depth(d)
    blocks = lambda t: t.reshape(n, h // 2, 2, w // 2, 2)  # noqa: E731
    cnt = blocks(ok.to(d.dtype)).sum(dim=(2, 4))
    s = blocks(torch.where(ok, d, torch.zeros_like(d))).sum(dim=(2, 4))
    out = torch.where(cnt > 0, s / cnt.clamp_min(1.0), torch.full_like(s, float("inf")))
    ex = None
    if extra is not None:
        ok_e = ok & torch.isfinite(extra)
        cnt_e = blocks(ok_e.to(d.dtype)).sum(dim=(2, 4))
        s_e = blocks(torch.where(ok_e, extra, torch.zeros_like(extra))).sum(dim=(2, 4))
        ex = torch.where(cnt_e > 0, s_e / cnt_e.clamp_min(1.0), torch.full_like(s_e, float("nan")))
    return out, ex


# ---------------------------------------------------------------------------------------------- the D4 stack
def edge_mask(d_fill: torch.Tensor, edge_jump: float):
    """``(edge, fg, bg)``: pixels whose 3x3 neighbourhood depth range exceeds ``edge_jump``, and that window's
    min (foreground) / max (background). Border windows use only in-image pixels (max-pool pads with -inf)."""
    x = d_fill[:, None]
    bg = F.max_pool2d(x, 3, stride=1, padding=1)[:, 0]
    fg = -F.max_pool2d(-x, 3, stride=1, padding=1)[:, 0]
    return (bg - fg) > edge_jump, fg, bg


def unit0_quantise(d: torch.Tensor, gain: float, code_max: int):
    """UNIT=0: ``p = round(gain sqrt(d_mm))`` clamped to ``0..code_max``; ``d = (p / gain)^2`` mm. Returns
    ``(d_quantised_m, code_is_max)`` (``p == code_max`` is the invalid code)."""
    d_mm = torch.clamp(torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0), min=0.0) * 1000.0
    p = torch.clamp(torch.round(gain * torch.sqrt(d_mm)), 0.0, float(code_max))
    return (p / gain) ** 2 / 1000.0, p >= float(code_max)


def geometry_only(d: torch.Tensor, *, far_run: float):
    """The sensor-OFF path: ``(d, valid)`` with valid = a return at most ``far_run`` away (no near gate, no
    corruption, no quantisation) -- what a perfect sensor with the run's far limit would report."""
    valid = valid_depth(d) & (d <= far_run)
    return d, valid


def sensor_model(d: torch.Tensor, inc: torch.Tensor | None, ep: dict, *, far_run: float, generator: torch.Generator,
                 cast_max: float, edge_jump: float, mix_invalid_frac: float, cos_grazing: float | None,
                 unit0_gain: float, unit0_code_max: int, unit0_ceiling: float):
    """The D4 corruption stack on ``n`` fresh frames. Returns ``(d_measured, valid)``, both ``(n, H, W)``.

    ``d``: radial depth (m), misses ``inf``. ``inc``: per-pixel ``|cos(incidence)|`` (``nan`` on misses), or None
    when the grazing dropout is off (``cos_grazing`` None). ``ep``: per-row (``(n,)``) per-episode draws
    ``scale_err``, ``bias_m``, ``sigma0_m``, ``k_per_m``, ``p_mix``, ``dropout``, ``near_m``.

    Order (PLAN D4; cameras_s81.yaml ``sensor``):

    1. mixed pixels: on the clean frame (misses filled with ``cast_max`` so a leg against open background is an
       edge), an edge pixel is corrupted with probability ``p_mix`` to ``a fg + (1 - a) bg``, ``a ~ U(0, 1)``;
       ``mix_invalid_frac`` of the corrupted pixels go invalid instead;
    2. ``d (1 + scale_err) + bias``;
    3. ``+ N(0, 1) (sigma0 + k d^2)`` (the std from the step-2 depth);
    4. grazing (incidence above the cut -> invalid) and random dropout (probability ``dropout``);
    5. near gate (``d < near``), far gate (``d > far_run``) and the UNIT=0 ceiling (``d > unit0_ceiling``) -> invalid;
    6. UNIT=0 quantisation (``p == code_max`` -> invalid);
    7. anything non-finite (a miss nobody mixed) -> invalid.

    Every random tensor is drawn (in this fixed order, full frame size) whether or not it is used, so the stream
    depends only on how many frames were processed.
    """
    n = d.shape[0]
    col = lambda v: v.reshape(n, 1, 1)  # noqa: E731
    gen, dev = generator, generator.device
    shape = tuple(d.shape)
    u_mix = torch.rand(shape, generator=gen, device=dev)
    u_a = torch.rand(shape, generator=gen, device=dev)
    u_inv = torch.rand(shape, generator=gen, device=dev)
    z = torch.randn(shape, generator=gen, device=dev)
    u_drop = torch.rand(shape, generator=gen, device=dev)
    ret = valid_depth(d)
    invalid = torch.zeros(shape, dtype=torch.bool, device=d.device)
    # 1. mixed pixels
    d_fill = torch.where(ret, d, torch.full_like(d, float(cast_max)))
    edge, fg, bg = edge_mask(d_fill, edge_jump)
    corrupt = edge & (u_mix < col(ep["p_mix"]))
    mixed = u_a * fg + (1.0 - u_a) * bg
    out = torch.where(corrupt, mixed, d)
    invalid |= corrupt & (u_inv < mix_invalid_frac)
    fin = torch.isfinite(out)
    # 2. per-episode scale / bias
    out = torch.where(fin, out * (1.0 + col(ep["scale_err"])) + col(ep["bias_m"]), out)
    # 3. depth-dependent noise
    sigma = col(ep["sigma0_m"]) + col(ep["k_per_m"]) * out * out
    out = torch.where(fin, out + z * sigma, out)
    # 4. grazing + random dropout
    if cos_grazing is not None:
        if inc is None:
            raise ValueError("sensor_model: the grazing dropout needs the incidence cosine (normals annotator)")
        invalid |= torch.isfinite(inc) & (inc < cos_grazing)
    invalid |= u_drop < col(ep["dropout"])
    # 5. gates and the UNIT=0 ceiling
    invalid |= out < col(ep["near_m"])
    invalid |= out > far_run
    invalid |= out > unit0_ceiling
    # 6. UNIT=0 quantisation
    q, at_max = unit0_quantise(out, unit0_gain, unit0_code_max)
    invalid |= at_max
    # 7. non-finite -> invalid
    invalid |= ~torch.isfinite(out)
    out = torch.where(invalid, torch.zeros_like(q), q)
    return out, ~invalid


def normalise(d: torch.Tensor, valid: torch.Tensor, *, far_run: float, floor: float) -> torch.Tensor:
    """The deploy contract's depth channel: ``clip((d - floor) / (far_run - floor), 0, 1)`` on valid, else 0."""
    if not far_run > floor:
        raise ValueError(f"far_run {far_run} must exceed the normalisation floor {floor}")
    dn = torch.clamp((torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0) - floor) / (far_run - floor), 0.0, 1.0)
    return torch.where(valid, dn, torch.zeros_like(dn))


def ring_slots(latency_max: float, fps_max: float, physics_dt: float = 0.0) -> int:
    """Ring depth that can never overwrite the newest DELIVERABLE frame.

    Captures land on the physics-step grid, so two consecutive captures are at least ``1/fps_max - physics_dt``
    apart (not ``1/fps_max``). At most ``ceil(L_max / that) + 1`` frames are younger than ``now - L`` at any time,
    plus the deliverable one. ``physics_dt = 0`` gives the ideal-clock bound ``ceil(L_max fps_max) + 2``.
    """
    gap = 1.0 / float(fps_max) - float(physics_dt)
    if not gap > 0.0:
        raise ValueError(f"fps_max {fps_max} with physics_dt {physics_dt}: captures could land on every physics step")
    return int(math.ceil(float(latency_max) / gap)) + 2


class FrameRing:
    """Per-env ring of processed frames ``(depth_norm, valid)`` with their capture times (sensor clock).

    Push overwrites the OLDEST slot (FIFO). ``t_capture`` is ``+inf`` on empty slots, so an empty slot is never
    deliverable. :meth:`clear` empties the rows of reset envs (a new episode never sees the old one's frames).
    """

    def __init__(self, num_envs: int, slots: int, shape, device):
        if slots < 2:
            raise ValueError(f"a frame ring needs >= 2 slots, got {slots}")
        h, w = int(shape[0]), int(shape[1])
        self.slots = int(slots)
        self.depth = torch.zeros(num_envs, self.slots, h, w, device=device)
        self.valid = torch.zeros(num_envs, self.slots, h, w, dtype=torch.bool, device=device)
        self.t_capture = torch.full((num_envs, self.slots), float("inf"), device=device)
        self.ptr = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._rows = torch.arange(num_envs, device=device)

    def clear(self, ids: torch.Tensor) -> None:
        self.depth[ids] = 0.0
        self.valid[ids] = False
        self.t_capture[ids] = float("inf")
        self.ptr[ids] = 0

    def push(self, ids: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor, t_capture: torch.Tensor) -> None:
        """Write one frame per row of ``ids`` (each env at most once per call)."""
        slot = self.ptr[ids] % self.slots
        self.depth[ids, slot] = depth
        self.valid[ids, slot] = valid
        self.t_capture[ids, slot] = t_capture
        self.ptr[ids] += 1

    def deliver(self, now: torch.Tensor, latency: torch.Tensor):
        """``(depth, valid, t_capture)`` per env: the newest frame with ``t_capture + latency <= now``.

        Rows with no such frame return an all-invalid frame (zeros) and ``t_capture = nan``.
        """
        ok = self.t_capture + latency[:, None] <= now[:, None] + TIME_EPS
        score = torch.where(ok, self.t_capture, torch.full_like(self.t_capture, -float("inf")))
        best = torch.argmax(score, dim=1)
        has = ok.any(dim=1)
        depth = self.depth[self._rows, best] * has[:, None, None]
        valid = self.valid[self._rows, best] & has[:, None, None]
        t = torch.where(has, self.t_capture[self._rows, best], torch.full_like(now, float("nan")))
        return depth, valid, t
