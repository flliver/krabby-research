# SPDX-License-Identifier: BSD-3-Clause
"""The construction-site knobs a gate / level row must never carry (DESIGN §8.6, §9) -- one literal tuple -- and the
one it must always carry (PLAN_rev1 rec 7).

``EVAL_STRIP_KEYS`` is the 15 "strip" knobs of the DESIGN §9 inventory in that table's order: the eight site
physics-DR knobs (``site_dr_knobs.EVAL_STRIP_VARS``) then the seven site curriculum / reward / termination knobs
(``site_task_knobs.EVAL_STRIP_VARS``), then PLAN_rev1's four training-only keys (2026-10-29: the B1 corridor
geometry and half-width, the B2 / B3 promotion rule, the M1 level carry-over), 19 in all. It is a LITERAL on purpose:
the pipeline (``TP/pipeline.py``: ``row_strip`` validation and ``gen``'s refusal of a composed row env that carries
one) reads it without loading any knob module, and ``tests/unit/test_site_dr.py`` pins it to the concatenation of the
knob modules' constants, so none can grow a knob the strip misses.

``EVAL_CARRY_KEYS`` is the site knob an eval row must CARRY from its training run (``run_phases.EVAL_CARRY``): the
critic-only observation group (``site_task_knobs.EVAL_CARRY_VARS``). It is never stripped: the checkpoint load is
strict on the critic, so an eval of a head trained with the group must build it.

Pure (no imports beyond the standard library); W4's tools path-load it.
"""

from __future__ import annotations

__all__ = ["EVAL_STRIP_KEYS", "eval_strip_keys", "EVAL_CARRY_KEYS", "eval_carry_keys"]

EVAL_STRIP_KEYS: tuple[str, ...] = (
    # site physics DR (site_dr_knobs, DESIGN §6.1)
    "KRABBY_SITE_GROUND_COMBINE",
    "KRABBY_SITE_FOOT_FRICTION",
    "KRABBY_SITE_FOOT_DYN_RATIO",
    "KRABBY_SITE_FOOT_RESTITUTION",
    "KRABBY_SITE_ACTION_DELAY",
    "KRABBY_SITE_PROP_NOISE",
    "KRABBY_SITE_ROD_SCALE",
    "KRABBY_SITE_CAM_SCALE",
    # site curriculum, rewards, terminations (site_task_knobs, DESIGN §7.1)
    "KRABBY_SITE_PROMOTE",
    "KRABBY_SITE_CRASH_N",
    "KRABBY_SITE_VOID_W",
    "KRABBY_SITE_EDGE_W",
    "KRABBY_SITE_BLOCKER_W",
    "KRABBY_SITE_SLACK",
    "KRABBY_SITE_IMPACT",
    # PLAN_rev1 training-only keys (B1 corridor geometry + half-width, B2 / B3 promotion rule, M1 level carry-over)
    "KRABBY_SITE_SLACK_GEOM",
    "KRABBY_SITE_SLACK_HALFW",
    "KRABBY_SITE_PROMOTE_RULE",
    "KRABBY_MAX_INIT_TERRAIN_LEVEL",
)

EVAL_CARRY_KEYS: tuple[str, ...] = (
    # the critic-only observation group (site_task_knobs.EVAL_CARRY_VARS, PLAN_rev1 rec 7)
    "KRABBY_SITE_CRITIC_OBS",
)


def eval_strip_keys() -> tuple[str, ...]:
    """The 19 eval-stripped site knobs (:data:`EVAL_STRIP_KEYS`)."""
    return EVAL_STRIP_KEYS


def eval_carry_keys() -> tuple[str, ...]:
    """The eval-carried site knob(s) (:data:`EVAL_CARRY_KEYS`)."""
    return EVAL_CARRY_KEYS
