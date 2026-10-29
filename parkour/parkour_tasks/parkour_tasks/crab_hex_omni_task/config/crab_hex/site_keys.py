# SPDX-License-Identifier: BSD-3-Clause
"""The construction-site knobs a gate / level row must never carry (DESIGN §8.6, §9) -- one literal tuple.

``EVAL_STRIP_KEYS`` is the 15 "strip" knobs of the DESIGN §9 inventory in that table's order: the eight site
physics-DR knobs (``site_dr_knobs.EVAL_STRIP_VARS``) then the seven site curriculum / reward / termination knobs
(``site_task_knobs.EVAL_STRIP_VARS``). It is a LITERAL on purpose: the pipeline (``TP/pipeline.py``: ``row_strip``
validation and ``gen``'s refusal of a composed row env that carries one) reads it without loading either knob module,
and ``tests/unit/test_site_dr.py`` pins it to the concatenation of the two modules' constants, so neither can grow a
knob the strip misses.

Pure (no imports beyond the standard library); W4's tools path-load it.
"""

from __future__ import annotations

__all__ = ["EVAL_STRIP_KEYS", "eval_strip_keys"]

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
)


def eval_strip_keys() -> tuple[str, ...]:
    """The 15 eval-stripped site knobs (:data:`EVAL_STRIP_KEYS`)."""
    return EVAL_STRIP_KEYS
