# SPDX-License-Identifier: BSD-3-Clause
"""Site curriculum / reward / termination knobs (construction-site teacher, PLAN steps 3-4; DESIGN §7.1) -> the
env cfg.

ALL THE KNOBS ARE DEFAULT OFF AND SET BY NO PRESET. Unset, blank or at their off spelling they write NOTHING into
the cfg -- no term, no attribute, no param, no func swap -- so a knob-off config dump is byte-identical to one built
before this module existed. They are all eval-stripped (:data:`EVAL_STRIP_VARS`, ``site_keys.EVAL_STRIP_KEYS``).

==================================  ================================================================================
variable (off spelling)             writes
==================================  ================================================================================
``KRABBY_SITE_PROMOTE=1`` (``0``)   ``parkours.base_parkour.site_promote = True`` (instance attribute): the parkour
                                    term's fall-aware per-kind promotion (``omni_exposure.promotion_mask_site``);
                                    up / down fractions stay ``KRABBY_TERRAIN_PROMOTE``'s. REQUIRES ``GEOM=site``,
                                    and ``SITE_CRASH_N`` when the mix has chests + walls > 0
``KRABBY_SITE_CRASH_N=F`` (blank)   ``parkours.base_parkour.site_crash_n = F`` (N, > 0; frozen at STOP 0): the
                                    per-episode crash flag of the blocker columns, and the blocker term's
                                    ``crash_force_n``. REQUIRES ``GEOM=site``
``KRABBY_SITE_VOID_W=w`` (``0``)    adds ``rewards.penalty_site_void`` at weight w <= 0. REQUIRES ``GEOM=site``
``KRABBY_SITE_EDGE_W=w`` (``0``)    adds ``rewards.penalty_site_edge`` (the 5 cm term) at w <= 0. REQUIRES site
``KRABBY_SITE_BLOCKER_W=w`` (``0``) adds ``rewards.penalty_site_blocker_contact`` at w <= 0. REQUIRES site and
                                    ``SITE_CRASH_N``
``KRABBY_SITE_SLACK=1`` (``0``)     swaps the func of every nonzero-weight planar-command reader of
                                    :data:`SLACK_SWAP` for its ``site_rewards`` twin (names, params, weights
                                    kept); raises on a nonzero-weight term in neither :data:`SLACK_SWAP` nor
                                    :data:`SLACK_KEEP`. REQUIRES site; refused with
                                    ``KRABBY_OMNI_TRACK_FACING_SIGMA`` and the stroke knobs (same funcs)
``KRABBY_SITE_IMPACT=w`` (blank)    adds ``terminations.site_impact`` (``time_out=False``, ``ang_rate_limit`` w
                                    rad/s > 0). Any geometry
``KRABBY_SITE_SLACK_GEOM=corridor`` PLAN_rev1 B1: ``parkours.base_parkour.site_slack_geom = "corridor"`` and
(blank)                             ``site_slack_halfw`` (instance attributes ``site_rewards`` reads): the kind-raster
                                    corridor + latch + yaw twin predicate and the one effective-command tensor; the
                                    :data:`SLACK_YAW_SWAP` terms are swapped too. REQUIRES ``KRABBY_SITE_SLACK=1``
``KRABBY_SITE_SLACK_HALFW=w``       the corridor half-width w m > 0 (blank: :data:`SLACK_HALFW_DEFAULT_M` 1.4; 1.2 =
(blank)                             the GA fallback). REQUIRES ``KRABBY_SITE_SLACK_GEOM=corridor``
``KRABBY_SITE_PROMOTE_RULE=loc``    PLAN_rev1 B2 + B3loc: ``parkours.base_parkour.site_promote_rule = "loc"``
(blank)                             (instance attribute): the parkour term promotes by
                                    ``site_task_math.promotion_site_loc`` (blockers: a crash no longer votes; CROSS /
                                    VOID: only a fall near the hazard demotes) and logs the curriculum count / metres
                                    telemetry (``omni_exposure`` SITE CURRICULUM TELEMETRY). REQUIRES
                                    ``KRABBY_SITE_PROMOTE=1``
``KRABBY_MAX_INIT_TERRAIN_LEVEL=n`` PLAN_rev1 M1: ``scene.terrain.max_init_terrain_level = n`` (an integer >= 0; the
(blank)                             base cfg's 2 while blank): IsaacLab draws every env's first level from U{0..n}
                                    (capped at the last row). Any geometry
``KRABBY_SITE_CRITIC_OBS=1`` (``0``) PLAN_rev1 rec 7: ``observations.critic`` = a copy of the policy group + one
                                    :data:`CRITIC_TERM` (:data:`CRITIC_COLUMNS`, ``site_rewards.slack_critic_features``)
                                    -- the critic reads policy + 4 columns, the actor input is unchanged. NO PARENT
                                    (the columns are constant without the corridor). EVAL-CARRIED, never stripped
                                    (:data:`EVAL_CARRY_VARS`): the checkpoint load is strict, so an eval of a head
                                    trained with the group must build it. Applied by :func:`apply_site_critic_obs`
                                    from the omni env cfgs, after every other knob
==================================  ================================================================================

Each armed knob prints ``[KNOB] <NAME>=<value> consumed``. "Requires site" raises ``ValueError`` when
``read_omni_geom(environ) != "site"``. The critic knob is not in :data:`SITE_TASK_VARS` / :data:`EVAL_STRIP_VARS` /
:data:`SITE_TASK_KNOB_PARSERS` (its table is :data:`SITE_CRITIC_KNOB_PARSERS`).

The blocked-path slack lists (DESIGN §7.4, B1) are pinned by name against F19 p2a / p3a / p3b's ``params/env.yaml``
(``tests/unit/test_site_rewards.py``). A term is identified by its NAME; a swapped term's func must still be the
original it names (``module:name``), or something else already owns it and the applier refuses to clobber it.

Pure at module scope (no Isaac, no torch), path-loaded and re-exported by ``omni_knobs.py`` (module name
``crab_hex_omni_site_task_knobs``) the way ``payload_knobs.py`` is; ``mdp/omni_terrain_knobs.py`` is path-loaded
under ``omni_knobs``'s name for it, and the Isaac / ``site_rewards`` imports are lazy, inside :func:`_default_api`.
See ``tests/unit/test_site_rewards.py`` and ``tests/unit/test_site_curriculum.py``.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import sys
from pathlib import Path

# ------------------------------------------------------------------------------ variables
SITE_PROMOTE_VAR = "KRABBY_SITE_PROMOTE"
SITE_CRASH_N_VAR = "KRABBY_SITE_CRASH_N"
SITE_VOID_W_VAR = "KRABBY_SITE_VOID_W"
SITE_EDGE_W_VAR = "KRABBY_SITE_EDGE_W"
SITE_BLOCKER_W_VAR = "KRABBY_SITE_BLOCKER_W"
SITE_SLACK_VAR = "KRABBY_SITE_SLACK"
SITE_IMPACT_VAR = "KRABBY_SITE_IMPACT"
SITE_SLACK_GEOM_VAR = "KRABBY_SITE_SLACK_GEOM"      # PLAN_rev1 B1 (needs KRABBY_SITE_SLACK=1)
SITE_SLACK_HALFW_VAR = "KRABBY_SITE_SLACK_HALFW"    # PLAN_rev1 B1 (needs KRABBY_SITE_SLACK_GEOM=corridor)
SITE_PROMOTE_RULE_VAR = "KRABBY_SITE_PROMOTE_RULE"  # PLAN_rev1 B2 + B3loc (needs KRABBY_SITE_PROMOTE=1)
MAX_INIT_TERRAIN_LEVEL_VAR = "KRABBY_MAX_INIT_TERRAIN_LEVEL"   # PLAN_rev1 M1 (any geometry)
#: Every site-task knob, in the DESIGN §9 order, then PLAN_rev1's additions.
SITE_TASK_VARS = (SITE_PROMOTE_VAR, SITE_CRASH_N_VAR, SITE_VOID_W_VAR, SITE_EDGE_W_VAR, SITE_BLOCKER_W_VAR,
                  SITE_SLACK_VAR, SITE_IMPACT_VAR, SITE_SLACK_GEOM_VAR, SITE_SLACK_HALFW_VAR, SITE_PROMOTE_RULE_VAR,
                  MAX_INIT_TERRAIN_LEVEL_VAR)
#: The knobs a gate / level row must never carry (all of them; ``site_keys.EVAL_STRIP_KEYS`` pins the union).
EVAL_STRIP_VARS = SITE_TASK_VARS
#: PLAN_rev1 rec 7: the critic-only observation group. Not a site-task knob in the tables above: it needs no parent
#: and every eval of a head trained with it must carry it (``site_keys.EVAL_CARRY_KEYS``, ``run_phases.EVAL_CARRY``).
SITE_CRITIC_OBS_VAR = "KRABBY_SITE_CRITIC_OBS"
EVAL_CARRY_VARS = (SITE_CRITIC_OBS_VAR,)

#: ``parkours.base_parkour`` instance attributes the parkour term reads (``getattr(cfg, ..., default)``).
PARKOUR_TERM = "base_parkour"
SITE_PROMOTE_ATTR = "site_promote"
SITE_CRASH_N_ATTR = "site_crash_n"
#: ``KRABBY_SITE_PROMOTE_RULE``: its one armed value (``site_task_math.PROMOTE_RULE_LOC``; pinned by the tests) and the
#: ``parkours.base_parkour`` instance attribute it writes. ``KRABBY_MAX_INIT_TERRAIN_LEVEL``: the scene field.
PROMOTE_RULE_LOC = "loc"
SITE_PROMOTE_RULE_ATTR = "site_promote_rule"
MAX_INIT_TERRAIN_LEVEL_ATTR = "max_init_terrain_level"
#: The terms the knobs add (absent while off).
VOID_TERM = "penalty_site_void"
EDGE_TERM = "penalty_site_edge"
BLOCKER_TERM = "penalty_site_blocker_contact"
IMPACT_TERM = "site_impact"
#: Feet, in the per-foot order of every foot term (explicit names + ``preserve_order``, so the contact sensor and
#: the articulation index the same six bodies in the same order).
FOOT_BODY_NAMES = ("FL_Footpad", "FR_Footpad", "ML_Footpad", "MR_Footpad", "RL_Footpad", "RR_Footpad")
CONTACT_SENSOR = "contact_forces"
ROBOT = "robot"
#: Foot-term defaults (DESIGN §7.4), written into the params so the dump records the dose.
CONTACT_THRESHOLD_N = 2.0
SOLE_RADIUS_M = 0.04
EDGE_RADIUS_M = 0.05
EDGE_STEP_MIN_M = 0.05

#: The command the slack edits (the omni velocity command).
SLACK_COMMAND = "base_velocity"
#: ``KRABBY_SITE_SLACK`` swap set (DESIGN §7.4 B1): reward term NAME -> (the original func's ``module:name``, the
#: ``site_rewards`` twin). Every planar-command reader of F19 p2a / p3a / p3b except the epsilon clock pair; the
#: last two are 0-weight in F19 and swapped only when armed (as every term here: weight 0 is never swapped).
SLACK_SWAP = {
    "track_lin_vel_xy_exp": ("isaaclab.envs.mdp.rewards:track_lin_vel_xy_exp", "track_lin_vel_xy_exp_slack"),
    "penalty_tracking_error_l1": ("parkour_isaaclab.envs.mdp.rewards:penalty_tracking_error_l1",
                                  "penalty_tracking_error_l1_slack"),
    "penalty_lin_vel_y": ("parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:penalty_cross_command_vel_l2",
                          "penalty_cross_command_vel_l2_slack"),
    "reward_forward_progress_along_command": (
        "parkour_isaaclab.envs.mdp.rewards:reward_forward_progress_along_command",
        "reward_forward_progress_along_command_slack"),
    "reward_stride_length": ("parkour_isaaclab.envs.mdp.rewards:RewardStrideLength", "RewardStrideLengthSlack"),
    "reward_feet_air_time_positive": ("parkour_isaaclab.envs.mdp.rewards:reward_feet_air_time_positive",
                                      "reward_feet_air_time_positive_slack"),
    "penalty_excess_feet_contact_forward": ("parkour_isaaclab.envs.mdp.rewards:penalty_excess_feet_in_contact_forward",
                                            "penalty_excess_feet_in_contact_forward_slack"),
    "penalty_foot_idle_when_forward": ("parkour_isaaclab.envs.mdp.rewards:PenaltyFootIdleWhenForward",
                                       "PenaltyFootIdleWhenForwardSlack"),
    "reward_tracking_goal_vel": (
        "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_tracking_command_vel_on_obstacle",
        "reward_tracking_command_vel_on_obstacle_slack"),
    "reward_obstacle_clearance": (
        "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_obstacle_clearance_omni",
        "reward_obstacle_clearance_omni_slack"),
}
#: The nonzero-weight terms that KEEP the true command (yaw / facing readers, the clock pair that must price the
#: schedule the action term runs on the true command, and the command-free terms), plus the three site terms
#: this module adds. Any other nonzero-weight term makes the slack applier raise.
SLACK_KEEP = (
    "track_ang_vel_z_exp", "reward_yaw_progress", "reward_tracking_yaw",
    "reward_clock_schedule", "reward_clock_swing_apex",
    "reward_orientation", "reward_lin_vel_z", "penalty_tibia_deviation_in_stance", "reward_collision",
    "reward_feet_edge", "reward_feet_stumble", "reward_action_rate", "reward_delta_torques",
    VOID_TERM, EDGE_TERM, BLOCKER_TERM,
)
#: Knobs that swap a func the slack also swaps, or add a planar-command reader AFTER this applier runs (so the
#: KEEP / SWAP check cannot see it): refused together with ``KRABBY_SITE_SLACK``.
SLACK_REFUSED_WITH = ("KRABBY_OMNI_TRACK_FACING_SIGMA", "KRABBY_OMNI_STROKE_W", "KRABBY_OMNI_STROKE_CAT_W",
                      "KRABBY_OMNI_CENTRING_W")
#: ``KRABBY_SITE_SLACK_GEOM=corridor`` (PLAN_rev1 B1, geometry GB): the predicate becomes the kind-raster corridor +
#: latch + yaw twin of ``site_task_math`` (the ``parkours.base_parkour`` instance attributes below carry the
#: geometry and half-width to ``site_rewards``), and the three yaw / facing readers move from :data:`SLACK_KEEP` to
#: :data:`SLACK_YAW_SWAP`. Blank: today's lists, today's planar-only ``c_eff``, nothing written.
SLACK_GEOM_CORRIDOR = "corridor"
SITE_SLACK_GEOM_ATTR = "site_slack_geom"
SITE_SLACK_HALFW_ATTR = "site_slack_halfw"
#: The corridor half-width when ``KRABBY_SITE_SLACK_HALFW`` is blank (GB; 1.2 = the GA fallback). Equals
#: ``site_task_math.CORRIDOR_HALFW_M`` (pinned by the tests; this module imports no torch).
SLACK_HALFW_DEFAULT_M = 1.4
#: The yaw swap set (corridor only): reward term NAME -> (the original's ``module:name``, the ``site_rewards`` twin).
#: Each is in :data:`SLACK_KEEP` (which blank-geometry runs keep using unchanged).
SLACK_YAW_SWAP = {
    "track_ang_vel_z_exp": ("isaaclab.envs.mdp.rewards:track_ang_vel_z_exp", "track_ang_vel_z_exp_slack"),
    "reward_yaw_progress": ("parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_yaw_progress",
                            "reward_yaw_progress_slack"),
    "reward_tracking_yaw": ("parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_facing_exp",
                            "reward_facing_exp_slack"),
}
#: ``KRABBY_SITE_CRITIC_OBS=1`` (PLAN_rev1 rec 7, probe K §4): the observation group ``OnPolicyRunnerWithExtractor``
#: sizes the critic from (``privileged_obs_type = "critic"``), its one added term and the term's columns, in order
#: (``site_rewards.slack_critic_features``: mirror-invariant scalars, no bearing). The group is the policy group's
#: terms + this term, so the critic reads the policy observation + :data:`CRITIC_EXTRA_DIM` columns.
CRITIC_GROUP = "critic"
CRITIC_TERM = "site_critic_obs"
CRITIC_COLUMNS = ("corridor_raw", "corridor_latched", "yaw_blocked", "blocker_dist_m")
CRITIC_EXTRA_DIM = len(CRITIC_COLUMNS)

__all__ = [
    "SITE_PROMOTE_VAR", "SITE_CRASH_N_VAR", "SITE_VOID_W_VAR", "SITE_EDGE_W_VAR", "SITE_BLOCKER_W_VAR",
    "SITE_SLACK_VAR", "SITE_IMPACT_VAR", "SITE_TASK_VARS", "EVAL_STRIP_VARS",
    "PARKOUR_TERM", "SITE_PROMOTE_ATTR", "SITE_CRASH_N_ATTR", "VOID_TERM", "EDGE_TERM", "BLOCKER_TERM",
    "IMPACT_TERM", "FOOT_BODY_NAMES", "CONTACT_SENSOR", "ROBOT", "CONTACT_THRESHOLD_N", "SOLE_RADIUS_M",
    "EDGE_RADIUS_M", "EDGE_STEP_MIN_M", "SLACK_COMMAND", "SLACK_SWAP", "SLACK_KEEP", "SLACK_REFUSED_WITH",
    "parse_site_promote", "parse_site_crash_n", "parse_site_void_w", "parse_site_edge_w", "parse_site_blocker_w",
    "parse_site_slack", "parse_site_impact", "SITE_TASK_KNOB_PARSERS", "parse_site_task_knobs",
    "func_spec", "apply_site_task_knobs",
    "SITE_SLACK_GEOM_VAR", "SITE_SLACK_HALFW_VAR", "SLACK_GEOM_CORRIDOR", "SITE_SLACK_GEOM_ATTR",
    "SITE_SLACK_HALFW_ATTR", "SLACK_HALFW_DEFAULT_M", "SLACK_YAW_SWAP", "parse_site_slack_geom",
    "parse_site_slack_halfw",
    "SITE_PROMOTE_RULE_VAR", "MAX_INIT_TERRAIN_LEVEL_VAR", "PROMOTE_RULE_LOC", "SITE_PROMOTE_RULE_ATTR",
    "MAX_INIT_TERRAIN_LEVEL_ATTR", "parse_site_promote_rule", "parse_max_init_terrain_level",
    "SITE_CRITIC_OBS_VAR", "EVAL_CARRY_VARS", "CRITIC_GROUP", "CRITIC_TERM", "CRITIC_COLUMNS", "CRITIC_EXTRA_DIM",
    "SITE_CRITIC_KNOB_PARSERS", "parse_site_critic_obs", "critic_obs_record", "apply_site_critic_obs",
]

# ------------------------------------------------------------------------------ the terrain knob module
_TERRAIN_KNOBS_PY = Path(__file__).resolve().parents[2] / "mdp" / "omni_terrain_knobs.py"
_TERRAIN_KNOBS_NAME = "crab_hex_omni_terrain_knobs"   # omni_knobs' name for it: one object per process


def _terrain_knobs():
    """``mdp/omni_terrain_knobs.py`` (pure), by path, under ``omni_knobs``' module name."""
    mod = sys.modules.get(_TERRAIN_KNOBS_NAME)
    if mod is None:
        spec = importlib.util.spec_from_file_location(_TERRAIN_KNOBS_NAME, _TERRAIN_KNOBS_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_TERRAIN_KNOBS_NAME] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(_TERRAIN_KNOBS_NAME, None)
            raise
    return mod


# ------------------------------------------------------------------------------ parsers
def _blank(text) -> bool:
    return text is None or not str(text).strip()


def _number(text, var: str) -> float:
    try:
        value = float(str(text).strip())
    except ValueError as exc:
        raise ValueError(f"{var} must be a number, got {text!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{var} must be finite, got {text!r}")
    return value + 0.0     # -0.0 -> 0.0


def _flag(text, var: str) -> bool | None:
    """``1`` -> True; blank or ``0`` -> None (off); anything else raises."""
    if _blank(text):
        return None
    value = str(text).strip()
    if value == "0":
        return None
    if value != "1":
        raise ValueError(f"{var} must be '1' (on) or '0' / blank (off), got {text!r}")
    return True


def _penalty_w(text, var: str) -> float | None:
    """A penalty weight ``w <= 0``; blank or 0 -> None (off)."""
    if _blank(text):
        return None
    value = _number(text, var)
    if value > 0.0:
        raise ValueError(f"{var} is a penalty weight and must be <= 0 (0 = off), got {text!r}")
    return None if value == 0.0 else value


def _positive(text, var: str, unit: str) -> float | None:
    """A strictly positive number; blank -> None (off)."""
    if _blank(text):
        return None
    value = _number(text, var)
    if not value > 0.0:
        raise ValueError(f"{var} must be > 0 {unit} (unset = off), got {text!r}")
    return value


def parse_site_promote(text) -> bool | None:
    """``KRABBY_SITE_PROMOTE=1`` -> True; blank or ``0`` -> None (off)."""
    return _flag(text, SITE_PROMOTE_VAR)


def parse_site_crash_n(text) -> float | None:
    """``KRABBY_SITE_CRASH_N=F`` -> F newtons (> 0); blank -> None."""
    return _positive(text, SITE_CRASH_N_VAR, "N")


def parse_site_void_w(text) -> float | None:
    """``KRABBY_SITE_VOID_W=w`` -> w (< 0); blank or 0 -> None."""
    return _penalty_w(text, SITE_VOID_W_VAR)


def parse_site_edge_w(text) -> float | None:
    """``KRABBY_SITE_EDGE_W=w`` -> w (< 0); blank or 0 -> None."""
    return _penalty_w(text, SITE_EDGE_W_VAR)


def parse_site_blocker_w(text) -> float | None:
    """``KRABBY_SITE_BLOCKER_W=w`` -> w (< 0); blank or 0 -> None."""
    return _penalty_w(text, SITE_BLOCKER_W_VAR)


def parse_site_slack(text) -> bool | None:
    """``KRABBY_SITE_SLACK=1`` -> True; blank or ``0`` -> None (off)."""
    return _flag(text, SITE_SLACK_VAR)


def parse_site_impact(text) -> float | None:
    """``KRABBY_SITE_IMPACT=w`` -> the pitch / roll rate limit w rad/s (> 0); blank -> None."""
    return _positive(text, SITE_IMPACT_VAR, "rad/s")


def parse_site_slack_geom(text) -> str | None:
    """``KRABBY_SITE_SLACK_GEOM=corridor`` -> ``"corridor"``; blank -> None (today's probe ladder)."""
    if _blank(text):
        return None
    value = str(text).strip()
    if value != SLACK_GEOM_CORRIDOR:
        raise ValueError(f"{SITE_SLACK_GEOM_VAR} must be {SLACK_GEOM_CORRIDOR!r} or blank, got {text!r}")
    return value


def parse_site_slack_halfw(text) -> float | None:
    """``KRABBY_SITE_SLACK_HALFW=w`` -> the corridor half-width w metres (> 0); blank -> None (the default
    :data:`SLACK_HALFW_DEFAULT_M` when the corridor is armed)."""
    return _positive(text, SITE_SLACK_HALFW_VAR, "m")


def parse_site_promote_rule(text) -> str | None:
    """``KRABBY_SITE_PROMOTE_RULE=loc`` -> ``"loc"``; blank -> None (DESIGN §7.2's rule)."""
    if _blank(text):
        return None
    value = str(text).strip()
    if value != PROMOTE_RULE_LOC:
        raise ValueError(f"{SITE_PROMOTE_RULE_VAR} must be {PROMOTE_RULE_LOC!r} or blank, got {text!r}")
    return value


def parse_max_init_terrain_level(text) -> int | None:
    """``KRABBY_MAX_INIT_TERRAIN_LEVEL=n`` -> n (an integer >= 0); blank -> None (the cfg's own value)."""
    if _blank(text):
        return None
    value = str(text).strip()
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"{MAX_INIT_TERRAIN_LEVEL_VAR} must be an integer >= 0 (unset = the cfg's own), got {text!r}")
    return int(value)


#: ``{variable: parser}`` for every knob here (the driver's overlay round-trip table, ``run_candidates.knob_parsers``).
SITE_TASK_KNOB_PARSERS = {
    SITE_PROMOTE_VAR: parse_site_promote,
    SITE_CRASH_N_VAR: parse_site_crash_n,
    SITE_VOID_W_VAR: parse_site_void_w,
    SITE_EDGE_W_VAR: parse_site_edge_w,
    SITE_BLOCKER_W_VAR: parse_site_blocker_w,
    SITE_SLACK_VAR: parse_site_slack,
    SITE_IMPACT_VAR: parse_site_impact,
    SITE_SLACK_GEOM_VAR: parse_site_slack_geom,
    SITE_SLACK_HALFW_VAR: parse_site_slack_halfw,
    SITE_PROMOTE_RULE_VAR: parse_site_promote_rule,
    MAX_INIT_TERRAIN_LEVEL_VAR: parse_max_init_terrain_level,
}


def parse_site_critic_obs(text) -> bool | None:
    """``KRABBY_SITE_CRITIC_OBS=1`` -> True; blank or ``0`` -> None (off: no critic group)."""
    return _flag(text, SITE_CRITIC_OBS_VAR)


#: ``{variable: parser}`` of the critic knob (kept out of :data:`SITE_TASK_KNOB_PARSERS`, whose keys are all stripped).
SITE_CRITIC_KNOB_PARSERS = {SITE_CRITIC_OBS_VAR: parse_site_critic_obs}

#: The knobs that require ``KRABBY_FLAT_TERRAIN_GEOM=site`` (all but the impact termination).
_SITE_ONLY = (SITE_PROMOTE_VAR, SITE_CRASH_N_VAR, SITE_VOID_W_VAR, SITE_EDGE_W_VAR, SITE_BLOCKER_W_VAR,
              SITE_SLACK_VAR)


def _mix_has_blockers(env) -> bool:
    """Does the site column mix (``KRABBY_SITE_MIX``, or W1's default when unset) have chests + walls > 0?"""
    tk = _terrain_knobs()
    mix = tk.parse_site_mix(env.get(tk.SITE_MIX_VAR))
    if mix is None:
        mix = tk.parse_site_mix(tk.DEFAULT_SITE_MIX)
    return mix.get("chests", 0) + mix.get("walls", 0) > 0


def parse_site_task_knobs(environ=None) -> dict | None:
    """All the knobs -> ``{var: parsed value}`` (None entries = off), or None when every one is off.

    Raises ``ValueError`` for a malformed value and for the composition refusals that need only the environment:
    a site-only knob under another geometry; ``BLOCKER_W`` without ``CRASH_N``; ``PROMOTE`` without ``CRASH_N``
    when the mix has blocker columns; ``SLACK`` with any of :data:`SLACK_REFUSED_WITH`; ``SLACK_GEOM`` without
    ``SLACK=1``; ``SLACK_HALFW`` without ``SLACK_GEOM``; ``PROMOTE_RULE`` without ``PROMOTE=1``. (The cfg-dependent
    ones --
    a missing block, a nonzero-weight reader in neither slack list, a term owned by another func -- are
    :func:`apply_site_task_knobs`'s.)
    """
    env = os.environ if environ is None else environ
    spec = {var: parser(env.get(var)) for var, parser in SITE_TASK_KNOB_PARSERS.items()}
    if all(v is None for v in spec.values()):
        return None
    tk = _terrain_knobs()
    geom = tk.read_omni_geom(env)
    armed_site = [v for v in _SITE_ONLY if spec[v] is not None]
    if armed_site and geom != tk.SITE_GEOM:
        raise ValueError(f"{', '.join(armed_site)} require {tk.GEOM_VAR}={tk.SITE_GEOM} (got "
                         f"{'<unset>' if geom is None else repr(geom)}): they read the site kind raster, which only "
                         "the site generator emits, so they would silently do nothing here")
    if spec[SITE_BLOCKER_W_VAR] is not None and spec[SITE_CRASH_N_VAR] is None:
        raise ValueError(f"{SITE_BLOCKER_W_VAR} is set but {SITE_CRASH_N_VAR} is not: the blocker-contact penalty "
                         "counts contacts above the crash force threshold frozen at STOP 0")
    if spec[SITE_PROMOTE_VAR] is not None and spec[SITE_CRASH_N_VAR] is None and _mix_has_blockers(env):
        raise ValueError(f"{SITE_PROMOTE_VAR}=1 with blocker columns in the mix needs {SITE_CRASH_N_VAR}: the "
                         "chests / walls columns promote on 'not failed and no crash' (DESIGN §7.2)")
    if spec[SITE_SLACK_VAR] is not None:
        clash = [v for v in SLACK_REFUSED_WITH if not _blank(env.get(v))]
        if clash:
            raise ValueError(f"{SITE_SLACK_VAR}=1 is refused with {', '.join(clash)}: they swap a func the slack "
                             "swaps, or add a planar-command reader after the slack's KEEP / SWAP check")
    if spec[SITE_SLACK_GEOM_VAR] is not None and spec[SITE_SLACK_VAR] is None:
        raise ValueError(f"{SITE_SLACK_GEOM_VAR} is set but {SITE_SLACK_VAR}=1 is not: the geometry only changes the "
                         "blocked-path slack's predicate, so without the slack it would silently do nothing")
    if spec[SITE_SLACK_HALFW_VAR] is not None and spec[SITE_SLACK_GEOM_VAR] is None:
        raise ValueError(f"{SITE_SLACK_HALFW_VAR} is set but {SITE_SLACK_GEOM_VAR}={SLACK_GEOM_CORRIDOR} is not: the "
                         "half-width belongs to the corridor geometry")
    if spec[SITE_PROMOTE_RULE_VAR] is not None and spec[SITE_PROMOTE_VAR] is None:
        raise ValueError(f"{SITE_PROMOTE_RULE_VAR} is set but {SITE_PROMOTE_VAR}=1 is not: the rule replaces the site "
                         "promotion's table, so without the site promotion it would silently do nothing")
    return spec


# ------------------------------------------------------------------------------ application
def func_spec(func) -> str:
    """``module:name`` of a term func (the string ``params/env.yaml`` records)."""
    return f"{getattr(func, '__module__', '?')}:{getattr(func, '__name__', type(func).__name__)}"


def _default_api() -> dict:
    """The Isaac-side pieces the applier writes (lazy imports: this module stays pure)."""
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_omni_task.mdp import site_rewards  # noqa: PLC0415

    return {"RewTerm": RewardTermCfg, "DoneTerm": TerminationTermCfg, "SceneEntityCfg": SceneEntityCfg,
            "rewards": site_rewards}


def _consumed(var: str, raw) -> None:
    print(f"[KNOB] {var}={str(raw).strip()} consumed", flush=True)


def _block(cfg, name: str, var: str):
    block = getattr(cfg, name, None)
    if block is None:
        raise RuntimeError(f"{var} is set but the env cfg has no {name} block")
    return block


def _parkour_term(cfg, var: str):
    term = getattr(_block(cfg, "parkours", var), PARKOUR_TERM, None)
    if term is None:
        raise RuntimeError(f"{var} is set but the env cfg has no parkours.{PARKOUR_TERM} term")
    return term


def _feet(api, name: str):
    return api["SceneEntityCfg"](name, body_names=list(FOOT_BODY_NAMES), preserve_order=True)


def _add_reward(cfg, var: str, name: str, term) -> None:
    rewards = _block(cfg, "rewards", var)
    if getattr(rewards, name, None) is not None:
        raise RuntimeError(f"{var}: the rewards cfg already carries a {name!r} term")
    setattr(rewards, name, term)


def _reward_terms(rewards) -> dict:
    """``{name: term}`` of every reward term on the cfg (class fields and instance attributes)."""
    out = {}
    for name in dir(rewards):
        if name.startswith("_"):
            continue
        term = getattr(rewards, name, None)
        if hasattr(term, "func") and hasattr(term, "weight"):
            out[name] = term
    return out


def _apply_slack(cfg, api, yaw: bool = False) -> list[str]:
    """Swap every nonzero-weight :data:`SLACK_SWAP` term's func for its twin (and, with ``yaw`` -- the corridor
    geometry -- every :data:`SLACK_YAW_SWAP` term's, which then leave :data:`SLACK_KEEP`); refuse an unknown reader."""
    swap = {**SLACK_SWAP, **SLACK_YAW_SWAP} if yaw else SLACK_SWAP
    rewards = _block(cfg, "rewards", SITE_SLACK_VAR)
    terms = _reward_terms(rewards)
    live = {n: t for n, t in terms.items() if float(getattr(t, "weight", 0.0) or 0.0) != 0.0}
    unknown = sorted(n for n in live if n not in SLACK_SWAP and n not in SLACK_KEEP)
    if unknown:
        raise RuntimeError(
            f"{SITE_SLACK_VAR}=1: nonzero-weight reward terms in neither SLACK_SWAP nor SLACK_KEEP: {unknown}. A new "
            "planar-command reader would keep taxing a blocked robot for standing; add it to one list "
            "(site_task_knobs.py, DESIGN §7.4) before arming the slack")
    if "track_lin_vel_xy_exp" not in live:
        raise RuntimeError(f"{SITE_SLACK_VAR}=1 but rewards.track_lin_vel_xy_exp is absent or at weight 0: the "
                           "slack's tracking target would have nothing to edit")
    swapped = []
    for name, (orig, twin_name) in swap.items():
        term = live.get(name)
        if term is None:
            continue
        if func_spec(term.func) != orig:
            raise RuntimeError(f"{SITE_SLACK_VAR}=1 expects rewards.{name} to carry {orig!r}, but it carries "
                               f"{func_spec(term.func)!r}: something else already owns the term and the slack "
                               "refuses to clobber it")
        weight = term.weight
        term.func = getattr(api["rewards"], twin_name)
        if term.weight != weight:  # pragma: no cover -- a func write never moves the weight; pinned by the tests
            raise RuntimeError(f"{SITE_SLACK_VAR}: rewards.{name}.weight moved under the swap")
        swapped.append(name)
    return swapped


def apply_site_task_knobs(cfg, environ=None, *, api=None) -> None:
    """Arm the site curriculum / rewards / terminations from the seven knobs; writes nothing while every one is off.

    Called by ``omni_knobs.apply_omni_knobs`` (after the site-DR knobs, before the motion / stroke knobs and the
    command frame). Raises ``ValueError`` for a malformed or refused knob set (:func:`parse_site_task_knobs`) and
    ``RuntimeError`` for a cfg that lacks the block a knob writes, an existing term of an added name, or a slack
    reward set it cannot classify.

    Args:
        api: ``{"RewTerm", "DoneTerm", "SceneEntityCfg", "rewards"}`` -- injected by the CPU tests; None -> the
            real Isaac classes and ``site_rewards`` (lazy).
    """
    env = os.environ if environ is None else environ
    spec = parse_site_task_knobs(env)
    if spec is None:
        return
    a = _default_api() if api is None else api
    get = env.get
    rew = a["rewards"]
    crash_n = spec[SITE_CRASH_N_VAR]

    if spec[SITE_PROMOTE_VAR]:
        setattr(_parkour_term(cfg, SITE_PROMOTE_VAR), SITE_PROMOTE_ATTR, True)
        _consumed(SITE_PROMOTE_VAR, get(SITE_PROMOTE_VAR))
    if spec[SITE_PROMOTE_RULE_VAR] is not None:
        setattr(_parkour_term(cfg, SITE_PROMOTE_RULE_VAR), SITE_PROMOTE_RULE_ATTR, spec[SITE_PROMOTE_RULE_VAR])
        _consumed(SITE_PROMOTE_RULE_VAR, get(SITE_PROMOTE_RULE_VAR))
    level = spec[MAX_INIT_TERRAIN_LEVEL_VAR]
    if level is not None:
        terrain = getattr(getattr(cfg, "scene", None), "terrain", None)
        if terrain is None or not hasattr(terrain, MAX_INIT_TERRAIN_LEVEL_ATTR):
            raise RuntimeError(f"{MAX_INIT_TERRAIN_LEVEL_VAR} is set but the env cfg has no "
                               f"scene.terrain.{MAX_INIT_TERRAIN_LEVEL_ATTR}")
        setattr(terrain, MAX_INIT_TERRAIN_LEVEL_ATTR, int(level))
        _consumed(MAX_INIT_TERRAIN_LEVEL_VAR, get(MAX_INIT_TERRAIN_LEVEL_VAR))
    if crash_n is not None:
        setattr(_parkour_term(cfg, SITE_CRASH_N_VAR), SITE_CRASH_N_ATTR, float(crash_n))
        _consumed(SITE_CRASH_N_VAR, get(SITE_CRASH_N_VAR))

    w = spec[SITE_VOID_W_VAR]
    if w is not None:
        _add_reward(cfg, SITE_VOID_W_VAR, VOID_TERM, a["RewTerm"](
            func=rew.penalty_site_void, weight=float(w),
            params={"sensor_cfg": _feet(a, CONTACT_SENSOR), "asset_cfg": _feet(a, ROBOT),
                    "contact_threshold": CONTACT_THRESHOLD_N, "sole_radius_m": SOLE_RADIUS_M}))
        _consumed(SITE_VOID_W_VAR, get(SITE_VOID_W_VAR))
    w = spec[SITE_EDGE_W_VAR]
    if w is not None:
        _add_reward(cfg, SITE_EDGE_W_VAR, EDGE_TERM, a["RewTerm"](
            func=rew.penalty_site_edge, weight=float(w),
            params={"sensor_cfg": _feet(a, CONTACT_SENSOR), "asset_cfg": _feet(a, ROBOT),
                    "contact_threshold": CONTACT_THRESHOLD_N, "radius_m": EDGE_RADIUS_M,
                    "step_min_m": EDGE_STEP_MIN_M}))
        _consumed(SITE_EDGE_W_VAR, get(SITE_EDGE_W_VAR))
    w = spec[SITE_BLOCKER_W_VAR]
    if w is not None:
        _add_reward(cfg, SITE_BLOCKER_W_VAR, BLOCKER_TERM, a["RewTerm"](
            func=rew.penalty_site_blocker_contact, weight=float(w), params={"crash_force_n": float(crash_n)}))
        _consumed(SITE_BLOCKER_W_VAR, get(SITE_BLOCKER_W_VAR))

    if spec[SITE_SLACK_VAR]:
        corridor = spec[SITE_SLACK_GEOM_VAR] is not None
        if corridor:
            halfw = spec[SITE_SLACK_HALFW_VAR]
            term = _parkour_term(cfg, SITE_SLACK_GEOM_VAR)
            setattr(term, SITE_SLACK_GEOM_ATTR, spec[SITE_SLACK_GEOM_VAR])
            setattr(term, SITE_SLACK_HALFW_ATTR, float(SLACK_HALFW_DEFAULT_M if halfw is None else halfw))
        swapped = _apply_slack(cfg, a, yaw=corridor)
        print(f"[KNOB] {SITE_SLACK_VAR}={str(get(SITE_SLACK_VAR)).strip()} consumed (slack twins on: "
              f"{', '.join(swapped)})", flush=True)
        if corridor:
            _consumed(SITE_SLACK_GEOM_VAR, get(SITE_SLACK_GEOM_VAR))
            if spec[SITE_SLACK_HALFW_VAR] is not None:
                _consumed(SITE_SLACK_HALFW_VAR, get(SITE_SLACK_HALFW_VAR))

    lim = spec[SITE_IMPACT_VAR]
    if lim is not None:
        terms = _block(cfg, "terminations", SITE_IMPACT_VAR)
        if getattr(terms, IMPACT_TERM, None) is not None:
            raise RuntimeError(f"{SITE_IMPACT_VAR}: the terminations cfg already carries a {IMPACT_TERM!r} term")
        setattr(terms, IMPACT_TERM, a["DoneTerm"](
            func=rew.terminate_site_impact, time_out=False,
            params={"ang_rate_limit": float(lim), "asset_cfg": a["SceneEntityCfg"](ROBOT)}))
        _consumed(SITE_IMPACT_VAR, get(SITE_IMPACT_VAR))


# ------------------------------------------------------------------------------ the critic group (PLAN_rev1 rec 7)
def critic_obs_record() -> dict:
    """The critic group's record: the agent cfg's ``critic_obs`` (``params/agent.yaml``) and the checkpoint key the
    runner writes and checks (``OnPolicyRunnerWithExtractor``: critic width = policy width + ``extra_dim``)."""
    return {"group": CRITIC_GROUP, "term": CRITIC_TERM, "columns": list(CRITIC_COLUMNS),
            "extra_dim": CRITIC_EXTRA_DIM}


def _default_critic_api() -> dict:
    """The Isaac-side pieces the critic applier writes (lazy imports: this module stays pure)."""
    from isaaclab.managers import ObservationTermCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_omni_task.mdp import site_rewards  # noqa: PLC0415

    return {"ObsTerm": ObservationTermCfg, "features": site_rewards.slack_critic_features}


def apply_site_critic_obs(cfg, environ=None, *, api=None) -> None:
    """``KRABBY_SITE_CRITIC_OBS=1`` -> ``observations.critic``; writes nothing while the knob is off.

    The group is a deep copy of the FINAL policy group (so call this after every knob that edits the policy
    observation: the omni env cfgs call it right after ``apply_omni_knobs``) plus one :data:`CRITIC_TERM` reading
    ``site_rewards.slack_critic_features`` (no params, no clip). The policy group is not touched, so the actor input
    and the layout record stay as they are; the copied omni term is a second instance of the same class on the same
    params, so it returns the policy's columns (its prop-noise generator is seeded and drawn in step with the
    policy's). Raises ``RuntimeError`` for a cfg without a policy group, one that already carries a ``critic``
    group, and a policy term with a clock-hide RAMP (the copy would draw its own per-episode latch from the global
    RNG: other hidden rows than the policy's, and a moved RNG stream).

    Args:
        api: ``{"ObsTerm", "features"}`` -- injected by the CPU tests; None -> IsaacLab's ``ObservationTermCfg`` and
            ``site_rewards.slack_critic_features`` (lazy).
    """
    env = os.environ if environ is None else environ
    if not parse_site_critic_obs(env.get(SITE_CRITIC_OBS_VAR)):
        return
    groups = getattr(cfg, "observations", None)
    policy = getattr(groups, "policy", None)
    if policy is None:
        raise RuntimeError(f"{SITE_CRITIC_OBS_VAR}=1 but the env cfg has no observations.policy group to copy")
    if getattr(groups, CRITIC_GROUP, None) is not None:
        raise RuntimeError(f"{SITE_CRITIC_OBS_VAR}=1 but the env cfg already carries an observations.{CRITIC_GROUP} "
                           "group: something else owns the critic's input and the knob refuses to clobber it")
    ramped = [name for name, term in vars(policy).items()
              if isinstance(getattr(term, "params", None), dict) and term.params.get("clock_hide_ramp") is not None]
    if ramped:
        raise RuntimeError(f"{SITE_CRITIC_OBS_VAR}=1 is refused with a clock-hide ramp (observations.policy."
                           f"{', '.join(ramped)}): the critic's copy of the term would draw its own per-episode latch")
    a = _default_critic_api() if api is None else api
    critic = copy.deepcopy(policy)
    setattr(critic, CRITIC_TERM, a["ObsTerm"](func=a["features"]))
    setattr(groups, CRITIC_GROUP, critic)
    print(f"[KNOB] {SITE_CRITIC_OBS_VAR}={str(env.get(SITE_CRITIC_OBS_VAR)).strip()} consumed (observations."
          f"{CRITIC_GROUP} = policy + {CRITIC_EXTRA_DIM}: {', '.join(CRITIC_COLUMNS)})", flush=True)
