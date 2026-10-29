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

Promotion rule ``loc`` (PLAN_rev1 B2 + B3loc, :func:`promotion_site_loc`; ``KRABBY_SITE_PROMOTE_RULE=loc``)
-----------------------------------------------------------------------------------------------------------
LEGACY as above; CROSS and VOID: up as above, down ``failed & ~crossed & r_end >= r_haz - L_REACH`` (a fall votes only
where the root ENDED within :data:`L_REACH_M` of the hazard's inner radius, :func:`hazard_inner_radius`; a low ratio
alone no longer demotes; every other episode holds); BLOCKER: up ``active & ~failed``, down ``failed`` (a crash no
longer votes). One vote per episode, no window. ``results/replan/scripts/promo_replay.py`` (B3loc + B2) and
``fstar_rules.py`` restate it; this is the product function they replay through (C4).

Blocked-path slack (DESIGN §7.4, :func:`blocked_probe_points`)
--------------------------------------------------------------
Probe points beyond the leg envelope along the commanded direction; an env is blocked when one lies
on a blocker cell and the planar command is at least ``min_speed``. The envelope semi-axes
:data:`ENVELOPE_AX_M` / :data:`ENVELOPE_AY_M` are ``site_reach.reach_limits()["toe_envelope"] + 0.25``
(swing margin), written as literals from ``CAMP/fk_reach.json``; the W5 test recomputes them.

Corridor slack (PLAN_rev1 B1, geometry GB; ``KRABBY_SITE_SLACK_GEOM=corridor``)
------------------------------------------------------------------------------
The replacement of the probe ladder above, restated from ``results/replan/scripts/probe_slack.py`` (its
``corridor_local`` / ``disc_local`` / ``latch``) op for op, so the C3 replay of that script through these functions
reproduces probe S. Body-yaw frame, ``c_hat`` the unit planar command, ``n_hat`` its left normal:

* **raw** (:func:`corridor_points`): ``|c_xy| >= 0.05`` and a blocker cell (kinds 7 / 8 of the KIND raster, never
  heights) under some sample ``a * c_hat + b * n_hat``, ``a`` from the chassis edge ``h(c_hat) = 0.3556 |c_x| +
  0.6096 |c_y|`` to the knee ellipse ``r_K(phi)`` + 0.16 m dilation + 0.5 m lead, ``|b| <= halfw`` (1.4 m; GA 1.2);
  a fixed :data:`CORRIDOR_N_ALONG` x :data:`CORRIDOR_N_ACROSS` grid mapped per step (pitch <= 0.08 m);
* **latch** (:func:`latch_update`): set by a raw hit; held while the hold lasts, ``|c_xy| >= 0.05`` and a blocker
  cell lies within :data:`LATCH_RADIUS_M` (1.96 m) of the root (:func:`blocker_distance_field`, pixel-exact);
* **yaw** (:func:`yaw_from_kinds`): ``|c_wz| >= 0.05`` and a blocker cell under a :func:`disc_points` sample within
  :data:`YAW_RADIUS_M` (1.61 m) of the root;
* the effective command (:func:`effective_command_corridor`): cols 0-1 zeroed where latched, col 2 where yaw.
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
    "PROMOTE_RULE_LOC", "PROMOTE_RULES", "L_REACH_M", "CROSS_LEAD_M", "TRENCH_CENTRE_R_M", "STRADDLE_CENTRE_R_M",
    "HAZARD_INNER_R_M", "hazard_inner_radius", "hazard_inner_radius_table", "promotion_site_loc",
    "promotion_site_rule",
    "envelope_radius", "blocked_probe_points", "blocked_from_kinds",
    "KNEE_AX_M", "KNEE_AY_M", "KNEE_R_M", "CORRIDOR_DILATE_M", "CORRIDOR_LEAD_M", "CORRIDOR_HALFW_M",
    "CORRIDOR_HALFW_GA_M", "CORRIDOR_PITCH_M", "CORRIDOR_N_ALONG", "CORRIDOR_N_ACROSS", "LATCH_RADIUS_M",
    "YAW_MARGIN_M", "YAW_RADIUS_M", "YAW_MIN_RATE", "BLOCKER_DIST_CLIP_M", "BLOCKER_FIELD_MAX_PX",
    "knee_radius", "body_to_world", "corridor_points", "disc_points", "yaw_from_kinds", "corridor_flags",
    "latch_update", "hold_starts", "latch_sequence", "effective_command_corridor", "blocker_distance_field",
    "points_at_blocker", "cross_track_speed",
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

# ------------------------------------------------------------------------------ promotion rule loc (PLAN_rev1 B2, B3)
#: ``KRABBY_SITE_PROMOTE_RULE``'s armed value, and every rule :func:`promotion_site_rule` knows (None = DESIGN §7.2).
PROMOTE_RULE_LOC = "loc"
PROMOTE_RULES = (None, PROMOTE_RULE_LOC)
#: B3loc's reach (root to toe): a CROSS / VOID fall votes down only when the root ended at ``r >= r_haz - L_REACH_M``
#: (spawn feet sit at r 0.98-1.06 m, ``diag/curriculum_spawn_feet.json``; not tuned, probe C "Not checked").
L_REACH_M = 1.2
#: ``R_cross = centre + w / 2 + CROSS_LEAD_M`` for the two ring kinds whose width is drawn (``site_terrains`` trench /
#: straddle), so their inner radius ``centre - w / 2`` follows from the tile's ``cross_r``; the centres are
#: ``site_terrains.TRENCH_R_M`` / ``STRADDLE_R_M`` (literals: this file loads standalone; the tests pin them).
CROSS_LEAD_M = 0.5
TRENCH_CENTRE_R_M = 2.4
STRADDLE_CENTRE_R_M = 2.6
#: The fixed inner hazard radius (m, tile-centre frame) of every other CROSS / VOID kind (probe C §1b table): the
#: annulus band's inner edge 2.0 (pits, rubble, ramps; ``site_terrains.BAND_R_IN_M``), the pad edge / first riser
#: 1.7 (ledges, terraces; ``PAD_R_M``, ``TERRACE_RISER_R_M[0]``), the inner snag ring's inner edge 2.2 - 0.16 / 2.
#: Written as ``promo_replay.r_haz`` writes them, so the C4 replay through :func:`hazard_inner_radius` is exact.
HAZARD_INNER_R_M = {"pits": 2.0, "rubble": 2.0, "ramps": 2.0, "ledge_down": 1.7, "ledge_up": 1.7, "terraces": 1.7,
                    "snags": 2.2 - 0.08}
_HAZARD_CENTRE_R_M = {"trench": TRENCH_CENTRE_R_M, "straddle": STRADDLE_CENTRE_R_M}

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

# ------------------------------------------------------------------------------ corridor slack (PLAN_rev1 B1, GB)
#: Knee (tibia-origin) reach in the body frame, metres: the p99 of |x|, |y| and of the radius over 1.16 M samples of
#: the three blocker rows (``results/replan/probe_slack.json`` ``knee``; PLAN_rev1 rounds them to 0.70 x 1.23 and
#: 1.30). Written at full precision so the C3 replay reproduces probe S.
KNEE_AX_M, KNEE_AY_M, KNEE_R_M = 0.6991992220108582, 1.2278764677178204, 1.2990228371775552
#: The crash test's "near" band: the blocker raster's 2 px dilation at hs 0.08 (0.16 m).
CORRIDOR_DILATE_M = BLOCKER_DILATE_PX * 0.08
#: Perception lead past the dilated knee ellipse (T*'s stop from 0.21-0.24 m/s takes <= 0.074 m: PLAN_rev1 rec 10).
CORRIDOR_LEAD_M = 0.5
#: Corridor half-width across the command: GB 1.4 m (knee |y| p99 + the dilation); GA, the fallback, 1.2 m.
CORRIDOR_HALFW_M = 1.4
CORRIDOR_HALFW_GA_M = 1.2
#: Sample pitch, metres (= the raster's hs). The corridor grid is fixed at probe S's size, sized for its longest
#: lead (0.9 m, GD) and widest half-width (1.4 m), and mapped per step onto ``[h, a_max] x [-halfw, halfw]``, so the
#: realised pitch is <= 0.08 m along and across.
CORRIDOR_PITCH_M = 0.08
CORRIDOR_N_ALONG = int(math.ceil((KNEE_AY_M + CORRIDOR_DILATE_M + 0.9 - 0.5 * CHASSIS_SIZE_M[0]) / CORRIDOR_PITCH_M)) + 1
CORRIDOR_N_ACROSS = int(math.ceil(2 * max(1.4, KNEE_AY_M + CORRIDOR_DILATE_M) / CORRIDOR_PITCH_M)) + 1
#: The latch holds while a blocker cell lies within this distance of the root (knee radius + dilation + lead, 1.96 m).
LATCH_RADIUS_M = KNEE_R_M + CORRIDOR_DILATE_M + CORRIDOR_LEAD_M
#: The yaw twin: a turn command is blocked when a blocker cell lies within the knee radius + dilation + margin
#: (1.61 m) of the root, and the yaw-rate command is at least ``YAW_MIN_RATE`` rad/s.
YAW_MARGIN_M = 0.15
YAW_RADIUS_M = KNEE_R_M + CORRIDOR_DILATE_M + YAW_MARGIN_M
YAW_MIN_RATE = 0.05
#: The nearest-blocker distance the critic group reads is clipped here (PLAN_rev1 "critic group"); the distance
#: field is exact up to :data:`BLOCKER_FIELD_MAX_PX` pixels (2.56 m at hs 0.08) and +inf beyond.
BLOCKER_DIST_CLIP_M = 2.5
BLOCKER_FIELD_MAX_PX = 32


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


def hazard_inner_radius(kind: str, cross_r):
    """The inner radius (m, tile-centre frame) of a CROSS / VOID kind's hazard: trench / straddle ``c - ((cross_r -
    0.5) - c)`` (``c`` the ring centre; ``= c - w / 2``), every other kind its :data:`HAZARD_INNER_R_M` constant, NaN
    for a kind without one (flat, fields, blockers). ``cross_r`` is a float or a tensor; the result has its type
    (``promo_replay.r_haz``, op for op)."""
    centre = _HAZARD_CENTRE_R_M.get(kind)
    if centre is not None:
        return centre - ((cross_r - CROSS_LEAD_M) - centre)
    value = HAZARD_INNER_R_M.get(kind, math.nan)
    if isinstance(cross_r, torch.Tensor):
        return torch.full_like(cross_r, value)
    return float(value)


def hazard_inner_radius_table(tile_kind: torch.Tensor, tile_cross_r: torch.Tensor,
                              kinds: tuple[str, ...]) -> torch.Tensor:
    """``(R, C)`` float32 :func:`hazard_inner_radius` of every tile: ``tile_kind`` indexes ``kinds`` (-1 = not a site
    key -> NaN), ``tile_cross_r`` the tile's crossing radius (``site_raster.SiteLayers``)."""
    cross = tile_cross_r.to(torch.float64)
    tk = tile_kind.to(cross.device).long()
    out = torch.full(cross.shape, math.nan, dtype=torch.float64, device=cross.device)
    for i, name in enumerate(kinds):
        m = tk == i
        if bool(m.any()):
            out = torch.where(m, hazard_inner_radius(name, cross), out)
    return out.to(torch.float32)


def promotion_site_loc(
    track: torch.Tensor,
    cmd: torch.Tensor,
    failed: torch.Tensor,
    crossed: torch.Tensor,
    policy_cls: torch.Tensor,
    r_end: torch.Tensor,
    r_haz: torch.Tensor,
    up_frac: float,
    down_frac: float,
    min_cmd: float,
    l_reach: float = L_REACH_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rule ``loc`` (module docstring; PLAN_rev1 B2 + B3loc): ``(up, down)`` bool, all ``(n,)`` and aligned.

    ``track`` / ``cmd`` / ``failed`` / ``crossed`` / ``policy_cls`` as :func:`promotion_site`; ``r_end``: the root's
    distance from the tile centre when the episode ended (m; read only where ``failed``); ``r_haz``: the tile's
    :func:`hazard_inner_radius` (NaN never votes). LEGACY keeps :func:`promotion_site`'s row; CROSS / VOID: up
    ``active & ratio > up & ~failed & crossed``, down ``failed & ~crossed & r_end >= r_haz - l_reach``; BLOCKER: up
    ``active & ~failed``, down ``failed``. Every other episode holds. The masks are disjoint (``down_frac <=
    up_frac`` is required and checked).
    """
    n = track.shape
    for name, t in (("cmd", cmd), ("failed", failed), ("crossed", crossed), ("policy_cls", policy_cls),
                    ("r_end", r_end), ("r_haz", r_haz)):
        if t.shape != n:
            raise ValueError(f"promotion_site_loc: {name} shape {tuple(t.shape)} != track {tuple(n)}")
    up_f, down_f = float(up_frac), float(down_frac)
    if down_f > up_f:
        raise ValueError(f"promotion_site_loc needs down_frac <= up_frac, got {down_f} > {up_f}")
    dev = track.device
    failed = failed.to(dev).bool()
    crossed = crossed.to(dev).bool()
    pc = policy_cls.to(dev).long()
    active = cmd >= float(min_cmd)
    ratio = track / torch.clamp(cmd, min=1e-6)
    track_up = active & (ratio > up_f) & ~failed
    track_down = failed | (active & (ratio < down_f))
    near = r_end.to(dev) >= (r_haz.to(dev) - float(l_reach))

    is_cv = (pc == POLICY_CROSS) | (pc == POLICY_VOID)
    is_block = pc == POLICY_BLOCKER
    is_legacy = ~(is_cv | is_block)

    up = (is_legacy & track_up) | (is_cv & track_up & crossed) | (is_block & active & ~failed)
    down = (is_legacy & track_down) | (is_cv & failed & ~crossed & near) | (is_block & failed)
    return up, down


def promotion_site_rule(
    rule: str | None,
    track: torch.Tensor,
    cmd: torch.Tensor,
    failed: torch.Tensor,
    crossed: torch.Tensor,
    crash: torch.Tensor,
    policy_cls: torch.Tensor,
    r_end: torch.Tensor | None,
    r_haz: torch.Tensor | None,
    up_frac: float,
    down_frac: float,
    min_cmd: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(up, down)`` under ``rule`` (:data:`PROMOTE_RULES`): None -> :func:`promotion_site` (``r_end`` / ``r_haz``
    unread), ``"loc"`` -> :func:`promotion_site_loc` (``crash`` unread)."""
    if rule is None:
        return promotion_site(track, cmd, failed, crossed, crash, policy_cls, up_frac, down_frac, min_cmd)
    if rule == PROMOTE_RULE_LOC:
        if r_end is None or r_haz is None:
            raise ValueError("promotion_site_rule('loc') needs r_end and r_haz")
        return promotion_site_loc(track, cmd, failed, crossed, policy_cls, r_end, r_haz, up_frac, down_frac, min_cmd)
    raise ValueError(f"unknown site promotion rule {rule!r}; valid: {PROMOTE_RULES}")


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


# ============================================================================ corridor slack (PLAN_rev1 B1, GB)
def knee_radius(phi: torch.Tensor, kx: float = KNEE_AX_M, ky: float = KNEE_AY_M) -> torch.Tensor:
    """Knee-ellipse radius along body-frame direction ``phi``: ``1 / sqrt(cos^2 / kx^2 + sin^2 / ky^2)`` (the
    :func:`envelope_radius` ellipse, written as ``probe_slack.knee_r`` writes it)."""
    c, s = torch.cos(phi), torch.sin(phi)
    return 1.0 / torch.sqrt(c * c / float(kx) ** 2 + s * s / float(ky) ** 2)


def body_to_world(pts_b: torch.Tensor, root_xy: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """``(N, P, 2)`` body-yaw-frame points -> world xy (rotated by ``heading`` ``(N,)``, offset by ``root_xy``
    ``(N, 2)``). A ``(P, 2)`` point set is broadcast to every row."""
    if pts_b.dim() == 2:
        pts_b = pts_b.unsqueeze(0).expand(heading.shape[0], -1, -1)
    wx, wy = _rotate(pts_b[..., 0], pts_b[..., 1], heading)
    return torch.stack((wx + root_xy[:, 0:1], wy + root_xy[:, 1:2]), dim=-1)


def _linspace(start: float, stop: float, num: int, dtype, device) -> torch.Tensor:
    """``numpy.linspace`` bit for bit (``arange * step + start``, the endpoint written exactly); torch's own
    linspace differs from it in the last ulp."""
    y = torch.arange(num, dtype=torch.float64, device=device) * ((stop - start) / (num - 1)) + start
    y[-1] = stop
    return y.to(dtype)


def corridor_points(
    cmd_xy_b: torch.Tensor,
    *,
    halfw: float = CORRIDOR_HALFW_M,
    lead: float = CORRIDOR_LEAD_M,
    min_speed: float = BLOCKED_MIN_SPEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(pts_b (N, P, 2), active (N,))``: the corridor samples in the BODY-yaw frame, and ``|c_xy| >= min_speed``.

    ``c_hat = cmd_xy_b / |cmd_xy_b|`` (+x below 1e-9: ``active`` is False there), ``n_hat`` its left normal,
    ``phi = atan2(c_hat)``; ``a`` runs over ``[h, r_K(phi) + 0.16 + lead]`` (``h = 0.3556 |c_x| + 0.6096 |c_y|``,
    the chassis rectangle's support along ``c_hat``) in :data:`CORRIDOR_N_ALONG` steps, ``b`` over ``[-halfw,
    halfw]`` in :data:`CORRIDOR_N_ACROSS`; sample ``a * c_hat + b * n_hat``, ordered along-major (``P = N_ALONG *
    N_ACROSS``). ``probe_slack.corridor_local`` with a fixed half-width, op for op.
    """
    dt, dev = cmd_xy_b.dtype, cmd_xy_b.device
    speed = torch.linalg.norm(cmd_xy_b, dim=-1)
    active = speed >= float(min_speed)
    c_hat = torch.where((speed > 1e-9).unsqueeze(-1), cmd_xy_b / speed.clamp_min(1e-9).unsqueeze(-1),
                        torch.tensor([1.0, 0.0], dtype=dt, device=dev))
    n_hat = torch.stack((-c_hat[:, 1], c_hat[:, 0]), dim=-1)
    phi = torch.atan2(c_hat[:, 1], c_hat[:, 0])
    hx, hy = 0.5 * CHASSIS_SIZE_M[0], 0.5 * CHASSIS_SIZE_M[1]
    a0 = hx * torch.abs(c_hat[:, 0]) + hy * torch.abs(c_hat[:, 1])                       # (N,)
    a1 = knee_radius(phi) + CORRIDOR_DILATE_M + float(lead)                               # (N,)
    u = _linspace(0.0, 1.0, CORRIDOR_N_ALONG, dt, dev)
    v = _linspace(-1.0, 1.0, CORRIDOR_N_ACROSS, dt, dev)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    uu, vv = uu.reshape(-1), vv.reshape(-1)                                               # (P,)
    a = a0.unsqueeze(-1) + uu.unsqueeze(0) * (a1 - a0).unsqueeze(-1)                      # (N, P)
    b = vv.unsqueeze(0) * float(halfw)                                                    # (1, P)
    pts = a.unsqueeze(-1) * c_hat.unsqueeze(1) + b.unsqueeze(-1) * n_hat.unsqueeze(1)    # (N, P, 2)
    return pts, active


def disc_points(radius: float, pitch: float = CORRIDOR_PITCH_M, *, dtype=torch.float32, device=None) -> torch.Tensor:
    """``(K, 2)`` body-frame samples within ``radius`` of the root: the ``numpy.arange(-radius, radius + 1e-9,
    pitch)`` lattice on both axes (ij order) with ``hypot <= radius`` (``probe_slack.disc_local``, bit for bit:
    numpy's arange fills ``start + i * ((start + pitch) - start)``). Built in float64, returned in ``dtype``."""
    r, p = float(radius), float(pitch)
    n = int(math.ceil(((r + 1e-9) - (-r)) / p))
    step = (-r + p) - (-r)
    axis = torch.arange(n, dtype=torch.float64, device=device) * step + (-r)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    keep = torch.hypot(xx, yy) <= r
    return torch.stack((xx[keep], yy[keep]), dim=-1).to(dtype)


def yaw_from_kinds(kinds: torch.Tensor, wz: torch.Tensor, min_rate: float = YAW_MIN_RATE) -> torch.Tensor:
    """``(N,)`` bool: the yaw twin -- ``|wz| >= min_rate`` and some :func:`disc_points` sample (``kinds`` ``(N, K)``,
    the pixel kind under each) is a blocker cell."""
    return _isin(kinds, BLOCKER_KINDS).any(dim=-1) & (torch.abs(wz) >= float(min_rate))


def corridor_flags(
    kind_at,
    root_xy: torch.Tensor,
    heading: torch.Tensor,
    cmd: torch.Tensor,
    *,
    halfw: float = CORRIDOR_HALFW_M,
    lead: float = CORRIDOR_LEAD_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(raw, active, yaw)``, all ``(N,)`` bool: the unlatched planar corridor hit, ``|c_xy| >= 0.05``, and the yaw
    twin, for ``cmd`` ``(N, >= 3)`` (body frame: vx, vy, wz) at ``root_xy`` ``(N, 2)`` / ``heading`` ``(N,)``.

    ``kind_at(x_w, y_w)`` returns the pixel kind under world points of any shape (the env's own-tile lookup, or
    ``site_raster.world_pixel`` on a layers dump): the ONE predicate the env terms and the offline replays share.
    """
    pts_b, active = corridor_points(cmd[:, :2], halfw=halfw, lead=lead)
    pw = body_to_world(pts_b, root_xy, heading)
    raw = blocked_from_kinds(kind_at(pw[..., 0], pw[..., 1]), active)
    disc = disc_points(YAW_RADIUS_M, dtype=root_xy.dtype, device=root_xy.device)
    dw = body_to_world(disc, root_xy, heading)
    yaw = yaw_from_kinds(kind_at(dw[..., 0], dw[..., 1]), cmd[:, 2])
    return raw, active, yaw


def latch_update(prev: torch.Tensor, raw: torch.Tensor, active: torch.Tensor, in_reach: torch.Tensor,
                 new_hold: torch.Tensor) -> torch.Tensor:
    """One latch step, ``(N,)`` bool: ``raw | (prev & active & in_reach & ~new_hold)`` -- set by a raw hit, cleared
    by a new hold (a command resample or an episode start), ``|c_xy| < 0.05``, or no blocker cell within
    :data:`LATCH_RADIUS_M` of the root (``in_reach``)."""
    return raw.bool() | (prev.bool() & active.bool() & in_reach.bool() & ~new_hold.bool())


def hold_starts(segment_id: torch.Tensor) -> torch.Tensor:
    """``(T,)`` bool: the first step of each hold of a recorded episode (step 0, and wherever ``segment_id``
    changes) -- the replays' ``new_hold``."""
    out = torch.ones_like(segment_id, dtype=torch.bool)
    out[1:] = segment_id[1:] != segment_id[:-1]
    return out


def latch_sequence(raw: torch.Tensor, active: torch.Tensor, in_reach: torch.Tensor,
                   new_hold: torch.Tensor) -> torch.Tensor:
    """:func:`latch_update` scanned over a recorded episode (time is dim 0; any trailing dims), from a cleared
    latch. ``probe_slack.latch`` with ``new_hold = hold_starts(segment_id)``."""
    out = torch.zeros_like(raw, dtype=torch.bool)
    prev = torch.zeros_like(raw[0], dtype=torch.bool)
    for t in range(raw.shape[0]):
        prev = latch_update(prev, raw[t], active[t], in_reach[t], new_hold[t])
        out[t] = prev
    return out


def effective_command_corridor(cmd: torch.Tensor, planar_blocked: torch.Tensor,
                               yaw_blocked: torch.Tensor) -> torch.Tensor:
    """The ONE effective-command tensor (PLAN_rev1 B1, probe K): cols 0-1 zeroed where ``planar_blocked``, col 2
    where ``yaw_blocked``; every other value is ``cmd``'s own (``torch.where`` copies it exactly)."""
    planar = torch.where(planar_blocked.bool().unsqueeze(-1), torch.zeros_like(cmd[:, :2]), cmd[:, :2])
    yaw = torch.where(yaw_blocked.bool().unsqueeze(-1), torch.zeros_like(cmd[:, 2:3]), cmd[:, 2:3])
    return torch.cat((planar, yaw, cmd[:, 3:]), dim=1)


def _shift(t: torch.Tensor, d: int, dim: int, fill) -> torch.Tensor:
    """``out[i] = t[i + d]`` along ``dim`` (``fill`` past the edge)."""
    out = torch.full_like(t, fill)
    n = t.shape[dim]
    if abs(d) >= n:
        return out
    src = t.narrow(dim, max(d, 0), n - abs(d))
    out.narrow(dim, max(-d, 0), n - abs(d)).copy_(src)
    return out


def blocker_distance_field(kind_global: torch.Tensor, hs: float,
                           max_px: int = BLOCKER_FIELD_MAX_PX) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dist_m, off_x, off_y)`` over a 2-D kind raster: the Euclidean distance (metres, float32) from each pixel
    centre to the nearest blocker pixel centre, and that cell's pixel offset (int16, raster axis 0 = world x,
    axis 1 = world y; 0 where none). Exact up to ``max_px`` pixels, +inf beyond.

    Two separable passes of offsets ``0, -1, +1, ..., +-max_px`` (the first minimum wins a tie): along axis 0 the
    nearest blocker of each column, then ``min_dy (dy^2 + gx(i, j + dy)^2)`` -- exact for every distance <=
    ``max_px``, whose cell lies inside that square. Equal to ``scipy.ndimage.distance_transform_edt(~blocker) *
    hs`` (probe S's ``dist_blk``) wherever that is <= ``max_px * hs``.
    """
    blk = _isin(kind_global, BLOCKER_KINDS)
    m = int(max_px)
    big = (m + 1) * (m + 1) * 4
    order = [0] + [s * k for k in range(1, m + 1) for s in (-1, 1)]
    gx = torch.full(blk.shape, m + 1, dtype=torch.int32, device=blk.device)
    ox = torch.zeros(blk.shape, dtype=torch.int32, device=blk.device)
    for d in order:
        hit = _shift(blk, d, 0, False) & (abs(d) < gx)
        gx = torch.where(hit, torch.full_like(gx, abs(d)), gx)
        ox = torch.where(hit, torch.full_like(ox, d), ox)
    gx2 = torch.where(gx <= m, gx * gx, torch.full_like(gx, big))
    best = torch.full_like(gx, big)
    bx = torch.zeros_like(ox)
    by = torch.zeros_like(ox)
    for d in order:
        cand = _shift(gx2, d, 1, big) + d * d
        better = cand < best
        best = torch.where(better, cand, best)
        bx = torch.where(better, _shift(ox, d, 1, 0), bx)
        by = torch.where(better, torch.full_like(by, d), by)
    found = best <= m * m
    dist = torch.where(found, torch.sqrt(best.to(torch.float32)) * float(hs),
                       torch.full(best.shape, math.inf, dtype=torch.float32, device=best.device))
    zero = torch.zeros_like(bx)
    return dist, torch.where(found, bx, zero).to(torch.int16), torch.where(found, by, zero).to(torch.int16)


def points_at_blocker(cmd_xy_b: torch.Tensor, heading: torch.Tensor, to_blocker_w: torch.Tensor) -> torch.Tensor:
    """``(N,)`` bool: the planar command (body frame, rotated to world by ``heading``) has a positive component
    toward the nearest blocker cell (``to_blocker_w`` ``(N, 2)``, root -> cell; 0 where none): T4's
    ``c_hat . (cell - root) > 0``."""
    cx, cy = _rotate(cmd_xy_b[:, 0], cmd_xy_b[:, 1], heading)
    return cx * to_blocker_w[:, 0] + cy * to_blocker_w[:, 1] > 0.0


def cross_track_speed(v_xy_b: torch.Tensor, cmd_xy_b: torch.Tensor,
                      min_speed: float = BLOCKED_MIN_SPEED) -> torch.Tensor:
    """``(N,)`` m/s: the body velocity across the planar command (``v . n_hat``, ``n_hat`` the command's left
    normal), 0 where ``|c_xy| < min_speed``. Integrated over a window it is the cross-track deviation the latch
    exploit watch reads (PLAN_rev1 Telemetry)."""
    speed = torch.linalg.norm(cmd_xy_b, dim=-1)
    c_hat = cmd_xy_b / speed.clamp_min(1e-9).unsqueeze(-1)
    cross = v_xy_b[:, 0] * (-c_hat[:, 1]) + v_xy_b[:, 1] * c_hat[:, 0]
    return torch.where(speed >= float(min_speed), cross, torch.zeros_like(cross))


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
