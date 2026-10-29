# SPDX-License-Identifier: BSD-3-Clause
"""Pure-torch math of the construction-site curriculum, rewards and terminations (site teacher,
``experiments/2026-10-28_site_teacher/DESIGN.md`` §7.2, §7.4, §7.5). DEFAULT OFF: nothing here runs
unless a ``KRABBY_SITE_*`` task knob arms the term that calls it.

Every function takes tensors and returns tensors -- no env, no Isaac, no file reads -- so the env
terms (``site_rewards``), the parkour term (``omni_parkour_event`` via ``omni_exposure``) and the
offline tools (W4's ``attribution.py`` / ``site_rec.py``, the replay script) run the SAME arithmetic.
This file path-loads standalone (module scope imports ``math`` and ``torch`` only); the kind ids are
literals here and ``tests/unit/test_site_task_math.py`` pins them to ``site_raster``.

Frames
------
World xy in metres; ``heading`` is the root yaw (``asset.data.heading_w``). Body-frame vectors are
rotated by ``heading`` only (the reward terms' convention), never by pitch / roll.

Promotion (DESIGN §7.2, :func:`promotion_site`)
-----------------------------------------------
``active = cmd >= min_cmd``, ``ratio = track / max(cmd, 1e-6)`` (``omni_exposure.promotion_mask``'s
arithmetic), and per column policy class:

==========  ===============================================  =================================
class       up                                               down
==========  ===============================================  =================================
LEGACY      active & ratio > up & ~failed                    failed | (active & ratio < down)
CROSS       active & ratio > up & ~failed & crossed          failed | (active & ratio < down)
VOID        as CROSS                                         failed & ~crossed (lenient)
BLOCKER     active & ~failed & ~crash                        failed | crash
==========  ===============================================  =================================

Blocked-path slack (DESIGN §7.4, :func:`blocked_probe_points`)
--------------------------------------------------------------
Probe points beyond the leg envelope along the commanded direction; an env is blocked when one lies
on a blocker cell and the planar command is at least ``min_speed``. The envelope semi-axes
:data:`ENVELOPE_AX_M` / :data:`ENVELOPE_AY_M` are ``site_reach.reach_limits()["toe_envelope"] + 0.25``
(swing margin), written as literals from ``CAMP/fk_reach.json``; the W5 test recomputes them.
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "KIND_GROUND", "VOID_KINDS", "BLOCKER_KINDS",
    "POLICY_LEGACY", "POLICY_CROSS", "POLICY_VOID", "POLICY_BLOCKER",
    "ENVELOPE_AX_M", "ENVELOPE_AY_M", "ENVELOPE_SWING_MARGIN_M",
    "PROBE_DEPTH_M", "PROBE_STEP_M", "PROBE_LATERAL_M", "BLOCKED_MIN_SPEED",
    "SOLE_RADIUS_M", "SOLE_RING_N", "EDGE_RADIUS_M", "EDGE_STEP_MIN_M", "EDGE_TOL_M",
    "CHASSIS_SIZE_M", "BLOCKER_DILATE_PX", "NON_FOOT_BODY_PATTERNS", "CHASSIS_BODY",
    "crossed", "promotion_site",
    "envelope_radius", "blocked_probe_points", "blocked_from_kinds",
    "sole_points", "void_fraction", "edge_points", "near_edge",
    "chassis_points", "blocker_mask_dilated", "blocker_contact", "impact",
]

# ------------------------------------------------------------------------------ kind ids (= site_raster)
#: ``site_raster.KIND_GROUND`` / ``VOID_KINDS`` / ``BLOCKER_KINDS`` (literals: this file loads standalone).
KIND_GROUND = 0
VOID_KINDS = (1, 2)            # KIND_PIT, KIND_TRENCH
BLOCKER_KINDS = (7, 8)         # KIND_BLOCKER_CHEST, KIND_BLOCKER_WALL
#: ``site_raster.POLICY_*`` (the column promotion classes, ``SITE_KIND_POLICY``).
POLICY_LEGACY, POLICY_CROSS, POLICY_VOID, POLICY_BLOCKER = 0, 1, 2, 3

# ------------------------------------------------------------------------------ blocked-path slack
#: Swing margin added to the FK toe envelope (DESIGN §1.1).
ENVELOPE_SWING_MARGIN_M = 0.25
#: Leg-envelope semi-axes, body x / body y, metres: ``CAMP/fk_reach.json`` ``toe_envelope`` (1.18149, 1.99325; max
#: |x|, |y| of the toe from the chassis centre over the yaw x rod grid at h0, all legs; inputs_sha256 ``d424d3bd``)
#: + ``ENVELOPE_SWING_MARGIN_M``, as literals (DESIGN §1.1; the 0.80 / 1.20 placeholders are retired).
#: ``tests/unit/test_site_task_math.py`` recomputes them from ``site_reach.reach_limits()``.
ENVELOPE_AX_M, ENVELOPE_AY_M = 1.4315, 2.2433
#: Probe ladder beyond the envelope: ``k * PROBE_STEP_M`` for ``k = 1 .. PROBE_DEPTH_M / PROBE_STEP_M``.
PROBE_DEPTH_M = 0.6
PROBE_STEP_M = 0.1
#: Lateral offsets of the three probe lines (along the command's left normal).
PROBE_LATERAL_M = (-0.4, 0.0, 0.4)
#: Below this planar command speed nothing is blocked (a standing command needs no slack).
BLOCKED_MIN_SPEED = 0.05

# ------------------------------------------------------------------------------ feet
#: The footpad's half-diagonal: 8 sole points on this circle around the foot centre.
SOLE_RADIUS_M = 0.04
SOLE_RING_N = 8
#: The 5 cm edge term: points at the foot and +-radius along world x and y; a step >= EDGE_STEP_MIN_M.
EDGE_RADIUS_M = 0.05
EDGE_STEP_MIN_M = 0.05
#: Float slack on the step comparison: ``surface0_m`` is int16 x vs (5 mm) in float32, so a 5 cm step can
#: read 0.0499999. Far below one vertical unit, so it never promotes a 4.5 cm step.
EDGE_TOL_M = 1e-4

# ------------------------------------------------------------------------------ blockers
#: Chassis footprint (x, y), metres: ``crab_hex_dimensions.BODY_SIZE_M[:2]`` (28 in x 48 in).
CHASSIS_SIZE_M = (0.7112, 1.2192)
#: Dilation of the blocker raster that defines "near a blocker" (2 px = 0.16 m at hs 0.08).
BLOCKER_DILATE_PX = 2
#: Non-foot bodies, resolved BY NAME in both the contact sensor and the articulation (preserve_order).
NON_FOOT_BODY_PATTERNS = ("body", ".*_Hip", ".*_Femur", ".*_Tibia")
#: The chassis link: near a blocker when any of its 9 :func:`chassis_points` is.
CHASSIS_BODY = "body"


# ============================================================================ promotion (§7.2)
def crossed(r_max: torch.Tensor, cross_r: torch.Tensor) -> torch.Tensor:
    """``r_max >= cross_r`` per episode, False where ``cross_r`` is NaN (no crossing defined: legacy,
    blocker and flat columns). Both ``(n,)``, metres from the tile centre."""
    cross_r = cross_r.to(r_max.device, dtype=r_max.dtype)
    return torch.isfinite(cross_r) & (r_max >= cross_r)


def promotion_site(
    track: torch.Tensor,
    cmd: torch.Tensor,
    failed: torch.Tensor,
    crossed: torch.Tensor,
    crash: torch.Tensor,
    policy_cls: torch.Tensor,
    up_frac: float,
    down_frac: float,
    min_cmd: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The DESIGN §7.2 table (module docstring): ``(up, down)`` bool, all ``(n,)`` and aligned.

    ``track`` / ``cmd``: the episode's ``ep_track_dist`` / ``ep_cmd_dist`` (metres); ``failed``: ended on
    ``crab_failure`` or ``site_impact``; ``crossed``: :func:`crossed`; ``crash``: any crash step this
    episode; ``policy_cls``: the column's ``SITE_KIND_POLICY`` class (int). The masks are disjoint
    (``down_frac <= up_frac`` is required and checked).
    """
    n = track.shape
    for name, t in (("cmd", cmd), ("failed", failed), ("crossed", crossed), ("crash", crash),
                    ("policy_cls", policy_cls)):
        if t.shape != n:
            raise ValueError(f"promotion_site: {name} shape {tuple(t.shape)} != track {tuple(n)}")
    up_f, down_f = float(up_frac), float(down_frac)
    if down_f > up_f:
        raise ValueError(f"promotion_site needs down_frac <= up_frac, got {down_f} > {up_f}")
    dev = track.device
    failed = failed.to(dev).bool()
    crossed = crossed.to(dev).bool()
    crash = crash.to(dev).bool()
    pc = policy_cls.to(dev).long()
    active = cmd >= float(min_cmd)
    ratio = track / torch.clamp(cmd, min=1e-6)
    track_up = active & (ratio > up_f) & ~failed
    track_down = failed | (active & (ratio < down_f))

    is_cross = pc == POLICY_CROSS
    is_void = pc == POLICY_VOID
    is_block = pc == POLICY_BLOCKER
    is_legacy = ~(is_cross | is_void | is_block)

    up = (is_legacy & track_up) | ((is_cross | is_void) & track_up & crossed) | (is_block & active & ~failed & ~crash)
    down = ((is_legacy | is_cross) & track_down) | (is_void & failed & ~crossed) | (is_block & (failed | crash))
    return up, down


# ============================================================================ blocked-path slack (§7.4)
def envelope_radius(phi: torch.Tensor, ax: float = ENVELOPE_AX_M, ay: float = ENVELOPE_AY_M) -> torch.Tensor:
    """Leg-envelope radius along body-frame direction ``phi`` (radians): the ellipse
    ``1 / sqrt(cos^2 phi / ax^2 + sin^2 phi / ay^2)``."""
    c, s = torch.cos(phi), torch.sin(phi)
    return torch.rsqrt(c * c / (float(ax) ** 2) + s * s / (float(ay) ** 2))


def _rotate(v_x: torch.Tensor, v_y: torch.Tensor, heading: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Body-frame (x, y) -> world, by yaw ``heading`` (broadcast over trailing dims of ``v``)."""
    c, s = torch.cos(heading), torch.sin(heading)
    while c.dim() < v_x.dim():
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    return c * v_x - s * v_y, s * v_x + c * v_y


def blocked_probe_points(
    root_xy: torch.Tensor,
    heading: torch.Tensor,
    cmd_xy_b: torch.Tensor,
    *,
    ax: float = ENVELOPE_AX_M,
    ay: float = ENVELOPE_AY_M,
    depth: float = PROBE_DEPTH_M,
    step: float = PROBE_STEP_M,
    lateral: tuple[float, ...] = PROBE_LATERAL_M,
    min_speed: float = BLOCKED_MIN_SPEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(points_w (N, P, 2), active (N,))``: world xy of the probes beyond the leg envelope along
    the commanded direction, and whether the command is fast enough to be blocked at all.

    Body frame: ``c_hat = cmd_xy_b / |cmd_xy_b|``, ``n_hat`` its left normal, ``phi = atan2(c_y, c_x)``;
    probe ``(r_env(phi) + step * k) * c_hat + o * n_hat`` for ``k = 1 .. round(depth / step)`` and ``o`` in
    ``lateral`` (``P = K * len(lateral)``, ordered lateral-major), rotated by ``heading`` and offset by
    ``root_xy``. Below ``min_speed`` the direction is +x (any finite value: ``active`` is False there).
    """
    k_n = int(round(float(depth) / float(step)))
    if k_n < 1:
        raise ValueError(f"blocked_probe_points: depth {depth} / step {step} gives no probe")
    speed = torch.linalg.norm(cmd_xy_b, dim=-1)
    active = speed >= float(min_speed)
    safe = speed.clamp_min(1e-9).unsqueeze(-1)
    c_hat = torch.where(active.unsqueeze(-1), cmd_xy_b / safe, torch.tensor([1.0, 0.0], dtype=cmd_xy_b.dtype,
                                                                             device=cmd_xy_b.device))
    n_hat = torch.stack((-c_hat[:, 1], c_hat[:, 0]), dim=-1)
    phi = torch.atan2(c_hat[:, 1], c_hat[:, 0])
    r_env = envelope_radius(phi, ax, ay)                                                  # (N,)
    dist = r_env.unsqueeze(-1) + float(step) * torch.arange(1, k_n + 1, dtype=cmd_xy_b.dtype,
                                                            device=cmd_xy_b.device)       # (N, K)
    lat = torch.as_tensor(lateral, dtype=cmd_xy_b.dtype, device=cmd_xy_b.device)          # (L,)
    # (N, L, K): lateral-major, then flattened to P.
    px = c_hat[:, 0, None, None] * dist[:, None, :] + n_hat[:, 0, None, None] * lat[None, :, None]
    py = c_hat[:, 1, None, None] * dist[:, None, :] + n_hat[:, 1, None, None] * lat[None, :, None]
    px, py = px.reshape(px.shape[0], -1), py.reshape(py.shape[0], -1)
    wx, wy = _rotate(px, py, heading)
    pts = torch.stack((wx + root_xy[:, 0:1], wy + root_xy[:, 1:2]), dim=-1)
    return pts, active


def blocked_from_kinds(kinds: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """``(N,)`` bool: some probe (``kinds`` ``(N, P)``, the pixel kind under each) is a blocker cell
    and the command is ``active``."""
    hit = _isin(kinds, BLOCKER_KINDS).any(dim=-1)
    return hit & active.bool()


# ============================================================================ feet (§7.4)
def _isin(kinds: torch.Tensor, ids: tuple[int, ...]) -> torch.Tensor:
    out = torch.zeros_like(kinds, dtype=torch.bool)
    for k in ids:
        out |= kinds == k
    return out


def sole_points(foot_xy: torch.Tensor, heading: torch.Tensor, radius: float = SOLE_RADIUS_M,
                n_ring: int = SOLE_RING_N) -> torch.Tensor:
    """``(N, F, 1 + n_ring, 2)``: each foot centre, then ``n_ring`` points on a ``radius`` circle at
    angles ``heading + 2 pi j / n_ring`` (the footpad's corners and edge mid-points at the defaults)."""
    ang = heading.unsqueeze(-1) + (2.0 * math.pi / int(n_ring)) * torch.arange(
        int(n_ring), dtype=foot_xy.dtype, device=foot_xy.device)                          # (N, R)
    off = float(radius) * torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)           # (N, R, 2)
    ring = foot_xy.unsqueeze(2) + off.unsqueeze(1)                                         # (N, F, R, 2)
    return torch.cat((foot_xy.unsqueeze(2), ring), dim=2)


def void_fraction(kinds: torch.Tensor) -> torch.Tensor:
    """``(N, F)`` float: the share of each foot's sole points (``kinds`` ``(N, F, S)``) on a void cell
    (``VOID_KINDS``). 1 inside a pit, the overhang share at a rim, 0 on ledges / terraces / rubble /
    field pits."""
    return _isin(kinds, VOID_KINDS).to(torch.float32).mean(dim=-1)


def edge_points(foot_xy: torch.Tensor, radius: float = EDGE_RADIUS_M) -> torch.Tensor:
    """``(N, F, 5, 2)``: the foot, then foot +x, -x, +y, -y by ``radius`` (WORLD axes)."""
    r = float(radius)
    off = torch.tensor([[0.0, 0.0], [r, 0.0], [-r, 0.0], [0.0, r], [0.0, -r]], dtype=foot_xy.dtype,
                       device=foot_xy.device)
    return foot_xy.unsqueeze(2) + off


def near_edge(surface0: torch.Tensor, step_min: float = EDGE_STEP_MIN_M) -> torch.Tensor:
    """``(N, F)`` bool: ``max - min`` of the pre-roughness surface at the 5 :func:`edge_points`
    (``surface0`` ``(N, F, 5)``, metres) is at least ``step_min`` (minus :data:`EDGE_TOL_M`)."""
    span = surface0.amax(dim=-1) - surface0.amin(dim=-1)
    return span >= float(step_min) - EDGE_TOL_M


# ============================================================================ blockers (§7.5)
def chassis_points(root_xy: torch.Tensor, heading: torch.Tensor,
                   size: tuple[float, float] = CHASSIS_SIZE_M) -> torch.Tensor:
    """``(N, 9, 2)`` world xy: the chassis centre, its 4 corners, then its 4 edge mid-points (body
    ``+-size_x / 2``, ``+-size_y / 2``, rotated by ``heading``)."""
    hx, hy = 0.5 * float(size[0]), 0.5 * float(size[1])
    local = torch.tensor(
        [[0.0, 0.0], [hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy], [hx, 0.0], [0.0, -hy], [-hx, 0.0], [0.0, hy]],
        dtype=root_xy.dtype, device=root_xy.device)                                        # (9, 2)
    lx = local[:, 0].expand(root_xy.shape[0], -1)
    ly = local[:, 1].expand(root_xy.shape[0], -1)
    wx, wy = _rotate(lx, ly, heading)
    return torch.stack((wx + root_xy[:, 0:1], wy + root_xy[:, 1:2]), dim=-1)


def blocker_mask_dilated(kind_global: torch.Tensor, px: int = BLOCKER_DILATE_PX) -> torch.Tensor:
    """Bool raster of the cells within ``px`` pixels (square, Chebyshev) of a blocker cell, same shape
    as ``kind_global`` (any 2-D kind raster: a site layer or a dump's global ``kind``)."""
    mask = _isin(kind_global, BLOCKER_KINDS)
    p = int(px)
    if p <= 0:
        return mask
    m = mask.to(torch.float32)[None, None]
    return torch.nn.functional.max_pool2d(m, kernel_size=2 * p + 1, stride=1, padding=p)[0, 0] > 0.5


def blocker_contact(f_xy_norm: torch.Tensor, near: torch.Tensor, threshold_n: float) -> torch.Tensor:
    """``(N, B)`` bool: a non-foot body pushes horizontally (``|F_xy| > threshold_n``) while near a
    blocker. Vertical ground force never counts (only the horizontal norm is passed)."""
    return near.bool() & (f_xy_norm > float(threshold_n))


def impact(ang_vel_b_xy: torch.Tensor, limit: float) -> torch.Tensor:
    """``(N,)`` bool: ``|omega_xy| > limit`` (rad/s; a hard pitch / roll impact)."""
    return torch.linalg.norm(ang_vel_b_xy, dim=-1) > float(limit)
