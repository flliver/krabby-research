# SPDX-License-Identifier: BSD-3-Clause
"""Site physics DR knobs (construction-site teacher, PLAN step 5; DESIGN §6.1) -> the env cfg.

ALL EIGHT KNOBS ARE DEFAULT OFF AND SET BY NO PRESET. Unset, blank or at their off spelling they write NOTHING into
the cfg -- no event term, no attribute, no param -- so a knob-off config dump is byte-identical to one built before
this module existed. The site stage arms them (site -> p3a -> p3b via ``overlay_from``); s1-c6x keep F19's DR. They
are all eval-stripped (:data:`EVAL_STRIP_VARS`, ``site_keys.EVAL_STRIP_KEYS``).

==================================  ================================================================================
variable (PLAN dose)                writes
==================================  ================================================================================
``KRABBY_SITE_GROUND_COMBINE``      ``multiply``: ``scene.terrain.physics_material.friction_combine_mode = "multiply"``
(``multiply``; off = ``average``)   and ``.restitution_combine_mode = "max"``, the same on ``sim.physics_material``
                                    (asserted equal afterwards). The ground then wins PhysX's priority against the
                                    robot's ``average`` material: effective mu = 1.0 x mu_foot, e = max(0, e_foot)
``KRABBY_SITE_FOOT_FRICTION=lo:hi`` arms ``events.site_foot_material`` (startup, appended after the shipped
(``0.25:1.25``)                     ``physics_material``): per env one draw mu_s ~ U(lo, hi) for the six footpads
                                    (``0.05 <= lo <= hi <= 2.0``). REQUIRES ``GROUND_COMBINE=multiply``,
                                    ``FOOT_DYN_RATIO`` and ``FOOT_RESTITUTION``
``KRABBY_SITE_FOOT_DYN_RATIO``      that event's ``dyn_ratio_range``: mu_d = mu_s x U(lo, hi), ``0 < lo <= hi <= 1``
(``0.7:1.0``)                       (refused without FOOT_FRICTION)
``KRABBY_SITE_FOOT_RESTITUTION``    that event's ``restitution_range``, ``0 <= lo <= hi <= 1`` (refused without
(``0:0.5``)                         FOOT_FRICTION)
``KRABBY_SITE_ACTION_DELAY=lo:hi``  ``actions.joint_pos.site_delay_range`` (instance attribute): per-env delay
(``0:2``)                           ``U{lo..hi}`` policy steps, re-drawn at every reset; integers,
                                    ``0 <= lo <= hi <= history_length - 1`` (7); refused unless
                                    ``actions.joint_pos.use_delay`` is True (every phase mode sets it)
``KRABBY_SITE_PROP_NOISE=x``        omni obs-term param ``"prop_noise"`` (float, ``0 <= x <= 2``; 0 = off): uniform
(``1.0``)                           noise on the 89-wide per-step vector, x times legged_gym's table
                                    (``site_dr.PROP_NOISE_SCALE``)
``KRABBY_SITE_ROD_SCALE=lo:hi``     ``actions.joint_pos.site_rod_scale``: per-env rod-speed scale U(lo, hi) on both
(``0.8:1.2``)                       linear actuators' slew limit, re-drawn at every reset (``0.5 <= lo <= hi <= 1.5``)
``KRABBY_SITE_CAM_SCALE=lo:hi``     ``actions.joint_pos.site_cam_scale``: per-env cam-motor effort scale U(lo, hi) on
(``0.8:1.2``)                       the cam actuator's ``effort_limit`` and saturation effort, re-drawn at every reset
==================================  ================================================================================

Each armed knob prints ``[KNOB] <NAME>=<value> consumed``. :func:`parse_friction_floor` is the W1 contract (the ramp
cap, DESIGN §3.3): the lower bound of ``KRABBY_SITE_FOOT_FRICTION``, or None when unset.

Pure at module scope (no Isaac, no torch), path-loaded and re-exported by ``omni_knobs.py`` (module name
``crab_hex_omni_site_dr_knobs``) the way ``payload_knobs.py`` is; the Isaac imports are lazy, inside
:func:`site_foot_event_cfg`. See ``tests/unit/test_site_dr.py``.
"""

from __future__ import annotations

import math
import os

# ------------------------------------------------------------------------------ variables
SITE_GROUND_COMBINE_VAR = "KRABBY_SITE_GROUND_COMBINE"
SITE_FOOT_FRICTION_VAR = "KRABBY_SITE_FOOT_FRICTION"
SITE_FOOT_DYN_RATIO_VAR = "KRABBY_SITE_FOOT_DYN_RATIO"
SITE_FOOT_RESTITUTION_VAR = "KRABBY_SITE_FOOT_RESTITUTION"
SITE_ACTION_DELAY_VAR = "KRABBY_SITE_ACTION_DELAY"
SITE_PROP_NOISE_VAR = "KRABBY_SITE_PROP_NOISE"
SITE_ROD_SCALE_VAR = "KRABBY_SITE_ROD_SCALE"
SITE_CAM_SCALE_VAR = "KRABBY_SITE_CAM_SCALE"
#: Every site-DR knob, in the DESIGN §9 order.
SITE_DR_VARS = (SITE_GROUND_COMBINE_VAR, SITE_FOOT_FRICTION_VAR, SITE_FOOT_DYN_RATIO_VAR, SITE_FOOT_RESTITUTION_VAR,
                SITE_ACTION_DELAY_VAR, SITE_PROP_NOISE_VAR, SITE_ROD_SCALE_VAR, SITE_CAM_SCALE_VAR)
#: The knobs a gate / level row must never carry (all eight; ``site_keys.EVAL_STRIP_KEYS`` pins the union with W5's).
EVAL_STRIP_VARS = SITE_DR_VARS

#: The ``cfg.events`` attribute the armed foot friction creates (absent while it is off).
SITE_FOOT_EVENT = "site_foot_material"
SITE_FOOT_ASSET = "robot"
#: Feet, in the per-foot channel order (``site_dr.FOOT_LEGS``; code constant, written into the event params).
SITE_FOOT_LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
#: The ``actions.joint_pos`` instance attributes the action term reads (``getattr(cfg, ..., None)``).
SITE_DELAY_ATTR = "site_delay_range"
SITE_ROD_ATTR = "site_rod_scale"
SITE_CAM_ATTR = "site_cam_scale"
#: The omni observation-term param the noise knob writes.
PROP_NOISE_PARAM = "prop_noise"

#: Ground combine: ``average`` is the shipped value (off); ``multiply`` is the armed spelling.
GROUND_COMBINE_OFF = "average"
GROUND_COMBINE_ON = "multiply"
#: What the armed ground combine writes (friction, restitution): the ground's restitution is 0, so ``multiply``
#: would zero every bounce; ``max`` passes the foot's draw through.
GROUND_FRICTION_COMBINE = "multiply"
GROUND_RESTITUTION_COMBINE = "max"

#: Bounds (DESIGN §6.1). Typo guards and physical limits; raise them here, with a reason, if a campaign needs more.
FOOT_FRICTION_MIN, FOOT_FRICTION_MAX = 0.05, 2.0
SCALE_MIN, SCALE_MAX = 0.5, 1.5
PROP_NOISE_MAX = 2.0
#: ``history_length - 1`` of every phase mode's action term (8 slots); the applier re-checks the live cfg's.
ACTION_DELAY_MAX = 7

__all__ = [
    "SITE_GROUND_COMBINE_VAR", "SITE_FOOT_FRICTION_VAR", "SITE_FOOT_DYN_RATIO_VAR", "SITE_FOOT_RESTITUTION_VAR",
    "SITE_ACTION_DELAY_VAR", "SITE_PROP_NOISE_VAR", "SITE_ROD_SCALE_VAR", "SITE_CAM_SCALE_VAR",
    "SITE_DR_VARS", "EVAL_STRIP_VARS", "SITE_FOOT_EVENT", "SITE_FOOT_ASSET", "SITE_FOOT_LEGS",
    "SITE_DELAY_ATTR", "SITE_ROD_ATTR", "SITE_CAM_ATTR", "PROP_NOISE_PARAM",
    "GROUND_COMBINE_OFF", "GROUND_COMBINE_ON", "GROUND_FRICTION_COMBINE", "GROUND_RESTITUTION_COMBINE",
    "FOOT_FRICTION_MIN", "FOOT_FRICTION_MAX", "SCALE_MIN", "SCALE_MAX", "PROP_NOISE_MAX", "ACTION_DELAY_MAX",
    "parse_site_ground_combine", "parse_site_foot_friction", "parse_site_foot_dyn_ratio",
    "parse_site_foot_restitution", "parse_site_action_delay", "parse_site_prop_noise", "parse_site_rod_scale",
    "parse_site_cam_scale", "SITE_DR_KNOB_PARSERS", "parse_site_dr_knobs", "parse_friction_floor",
    "site_foot_event_params", "site_foot_event_cfg", "apply_site_dr_knobs",
]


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
    return value


def _pair(text, var: str) -> tuple[str, str]:
    parts = str(text).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"{var} must be 'lo:hi' (a fixed value is 'v:v'), got {text!r}")
    return parts[0], parts[1]


def _float_range(text, var: str, lo_min: float, hi_max: float, *, lo_open: bool = False):
    """``lo:hi`` floats with ``lo_min <= lo <= hi <= hi_max`` (``lo_min < lo`` when ``lo_open``); blank -> None."""
    if _blank(text):
        return None
    lo, hi = (_number(p, var) for p in _pair(text, var))
    ok_lo = lo_min < lo if lo_open else lo_min <= lo
    if not (ok_lo and lo <= hi <= hi_max):
        rel = "<" if lo_open else "<="
        raise ValueError(f"{var} needs {lo_min:g} {rel} lo <= hi <= {hi_max:g}, got {text!r}")
    return (lo + 0.0, hi + 0.0)     # -0.0 -> 0.0


def parse_site_ground_combine(text) -> str | None:
    """``KRABBY_SITE_GROUND_COMBINE`` -> ``"multiply"``; blank or ``average`` (the shipped mode) -> None (off)."""
    if _blank(text):
        return None
    value = str(text).strip().lower()
    if value == GROUND_COMBINE_OFF:
        return None
    if value != GROUND_COMBINE_ON:
        raise ValueError(f"{SITE_GROUND_COMBINE_VAR} must be {GROUND_COMBINE_OFF!r} (off) or {GROUND_COMBINE_ON!r}, "
                         f"got {text!r}")
    return GROUND_COMBINE_ON


def parse_site_foot_friction(text) -> tuple[float, float] | None:
    """``KRABBY_SITE_FOOT_FRICTION=lo:hi`` -> ``(lo, hi)``, ``0.05 <= lo <= hi <= 2.0``; blank -> None."""
    return _float_range(text, SITE_FOOT_FRICTION_VAR, FOOT_FRICTION_MIN, FOOT_FRICTION_MAX)


def parse_site_foot_dyn_ratio(text) -> tuple[float, float] | None:
    """``KRABBY_SITE_FOOT_DYN_RATIO=lo:hi`` -> ``(lo, hi)``, ``0 < lo <= hi <= 1``; blank -> None."""
    return _float_range(text, SITE_FOOT_DYN_RATIO_VAR, 0.0, 1.0, lo_open=True)


def parse_site_foot_restitution(text) -> tuple[float, float] | None:
    """``KRABBY_SITE_FOOT_RESTITUTION=lo:hi`` -> ``(lo, hi)``, ``0 <= lo <= hi <= 1``; blank -> None."""
    return _float_range(text, SITE_FOOT_RESTITUTION_VAR, 0.0, 1.0)


def parse_site_action_delay(text) -> tuple[int, int] | None:
    """``KRABBY_SITE_ACTION_DELAY=lo:hi`` -> ``(lo, hi)`` integer policy steps, ``0 <= lo <= hi <= 7``; blank ->
    None. ``0:0`` is a valid armed value (every env undelayed), not off."""
    if _blank(text):
        return None
    out = []
    for p in _pair(text, SITE_ACTION_DELAY_VAR):
        try:
            out.append(int(p.strip()))
        except ValueError as exc:
            raise ValueError(f"{SITE_ACTION_DELAY_VAR} must be 'lo:hi' integers, got {text!r}") from exc
    lo, hi = out
    if not 0 <= lo <= hi <= ACTION_DELAY_MAX:
        raise ValueError(f"{SITE_ACTION_DELAY_VAR} needs 0 <= lo <= hi <= {ACTION_DELAY_MAX} (history_length - 1), "
                         f"got {text!r}")
    return (lo, hi)


def parse_site_prop_noise(text) -> float | None:
    """``KRABBY_SITE_PROP_NOISE=x`` -> x in ``(0, 2]``; blank or 0 -> None (off)."""
    if _blank(text):
        return None
    value = _number(text, SITE_PROP_NOISE_VAR)
    if not 0.0 <= value <= PROP_NOISE_MAX:
        raise ValueError(f"{SITE_PROP_NOISE_VAR} must be in [0, {PROP_NOISE_MAX:g}] (0 = off), got {text!r}")
    return None if value == 0.0 else value


def parse_site_rod_scale(text) -> tuple[float, float] | None:
    """``KRABBY_SITE_ROD_SCALE=lo:hi`` -> ``(lo, hi)``, ``0.5 <= lo <= hi <= 1.5``; blank -> None."""
    return _float_range(text, SITE_ROD_SCALE_VAR, SCALE_MIN, SCALE_MAX)


def parse_site_cam_scale(text) -> tuple[float, float] | None:
    """``KRABBY_SITE_CAM_SCALE=lo:hi`` -> ``(lo, hi)``, ``0.5 <= lo <= hi <= 1.5``; blank -> None."""
    return _float_range(text, SITE_CAM_SCALE_VAR, SCALE_MIN, SCALE_MAX)


#: ``{variable: parser}`` for the eight knobs (the driver's overlay round-trip table, ``run_candidates.knob_parsers``).
SITE_DR_KNOB_PARSERS = {
    SITE_GROUND_COMBINE_VAR: parse_site_ground_combine,
    SITE_FOOT_FRICTION_VAR: parse_site_foot_friction,
    SITE_FOOT_DYN_RATIO_VAR: parse_site_foot_dyn_ratio,
    SITE_FOOT_RESTITUTION_VAR: parse_site_foot_restitution,
    SITE_ACTION_DELAY_VAR: parse_site_action_delay,
    SITE_PROP_NOISE_VAR: parse_site_prop_noise,
    SITE_ROD_SCALE_VAR: parse_site_rod_scale,
    SITE_CAM_SCALE_VAR: parse_site_cam_scale,
}


def parse_site_dr_knobs(environ=None) -> dict | None:
    """All eight knobs -> ``{var: parsed value}`` (None entries = off), or None when every one is off.

    Raises ``ValueError`` for a malformed value and for the composition refusals that need only the environment:
    ``FOOT_FRICTION`` without ``GROUND_COMBINE=multiply``, ``FOOT_DYN_RATIO`` or ``FOOT_RESTITUTION``; either of the
    last two without ``FOOT_FRICTION``. (The cfg-dependent refusals -- ``use_delay``, ``history_length``, a missing
    block -- are :func:`apply_site_dr_knobs`'s.)
    """
    env = os.environ if environ is None else environ
    spec = {var: parser(env.get(var)) for var, parser in SITE_DR_KNOB_PARSERS.items()}
    friction = spec[SITE_FOOT_FRICTION_VAR]
    companions = (SITE_FOOT_DYN_RATIO_VAR, SITE_FOOT_RESTITUTION_VAR)
    if friction is None:
        stray = [v for v in companions if spec[v] is not None]
        if stray:
            raise ValueError(f"{', '.join(stray)} set but {SITE_FOOT_FRICTION_VAR} is not: the site foot material is "
                             f"armed by {SITE_FOOT_FRICTION_VAR}, so these would silently do nothing")
    else:
        missing = [v for v in companions if spec[v] is None]
        if spec[SITE_GROUND_COMBINE_VAR] != GROUND_COMBINE_ON:
            missing.insert(0, f"{SITE_GROUND_COMBINE_VAR}={GROUND_COMBINE_ON}")
        if missing:
            raise ValueError(f"{SITE_FOOT_FRICTION_VAR}={env.get(SITE_FOOT_FRICTION_VAR)!r} needs {', '.join(missing)} "
                             "too: under the shipped 'average' ground combine the foot draw is halved against the "
                             "ground's 1.0, and an armed foot material states its whole (mu_s, mu_d / mu_s, e) draw "
                             "(PLAN dose: multiply, 0.25:1.25, 0.7:1.0, 0:0.5)")
    if all(v is None for v in spec.values()):
        return None
    return spec


def parse_friction_floor(environ=None) -> float | None:
    """The lower bound of ``KRABBY_SITE_FOOT_FRICTION`` (the effective-mu floor under ``multiply``), or None when
    unset -- W1's ramp cap (``ramp_max_deg = min(20, atan(mu_floor) - 3 deg)``, DESIGN §3.3)."""
    env = os.environ if environ is None else environ
    rng = parse_site_foot_friction(env.get(SITE_FOOT_FRICTION_VAR))
    return None if rng is None else rng[0]


# ------------------------------------------------------------------------------ application
def site_foot_event_params(spec: dict, asset_cfg) -> dict:
    """The ``site_foot_material`` term params for a parsed ``spec`` (every keyword of the term's ``__call__``)."""
    return {
        "asset_cfg": asset_cfg,
        "friction_range": tuple(spec[SITE_FOOT_FRICTION_VAR]),
        "dyn_ratio_range": tuple(spec[SITE_FOOT_DYN_RATIO_VAR]),
        "restitution_range": tuple(spec[SITE_FOOT_RESTITUTION_VAR]),
        "foot_legs": tuple(SITE_FOOT_LEGS),
    }


def site_foot_event_cfg(spec: dict):
    """The ``EventTermCfg`` of the armed site foot material (Isaac imports are lazy: this module stays pure)."""
    from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_omni_task.mdp.site_dr import site_foot_material  # noqa: PLC0415

    return EventTermCfg(
        func=site_foot_material,
        mode="startup",
        params=site_foot_event_params(spec, SceneEntityCfg(SITE_FOOT_ASSET)),
    )


def _consumed(var: str, raw) -> None:
    print(f"[KNOB] {var}={str(raw).strip()} consumed", flush=True)


def _joint_pos(cfg, var: str):
    action = getattr(getattr(cfg, "actions", None), "joint_pos", None)
    if action is None:
        raise RuntimeError(f"{var} is set but the env cfg has no actions.joint_pos")
    return action


def _omni_obs_terms(cfg):
    """Every observation term whose func is the omni observation class (``motion_knobs._omni_obs_terms``)."""
    found = []
    groups = getattr(cfg, "observations", None)
    for gname in ("policy", "critic"):
        group = getattr(groups, gname, None)
        if group is None:
            continue
        for tname, term in vars(group).items():
            if hasattr(getattr(term, "func", None), "OBSERVED_COMMAND_SLOTS"):
                found.append((gname, tname, term))
    return found


def _apply_ground_combine(cfg) -> None:
    terrain_pm = getattr(getattr(getattr(cfg, "scene", None), "terrain", None), "physics_material", None)
    sim_pm = getattr(getattr(cfg, "sim", None), "physics_material", None)
    if terrain_pm is None or sim_pm is None:
        raise RuntimeError(f"{SITE_GROUND_COMBINE_VAR}={GROUND_COMBINE_ON} needs scene.terrain.physics_material and "
                           f"sim.physics_material (got {type(terrain_pm).__name__}, {type(sim_pm).__name__})")
    for pm in (terrain_pm, sim_pm):     # often the same object (the teacher post-init aliases them)
        pm.friction_combine_mode = GROUND_FRICTION_COMBINE
        pm.restitution_combine_mode = GROUND_RESTITUTION_COMBINE
    modes = [(pm.friction_combine_mode, pm.restitution_combine_mode) for pm in (terrain_pm, sim_pm)]
    if modes[0] != modes[1] or modes[0] != (GROUND_FRICTION_COMBINE, GROUND_RESTITUTION_COMBINE):
        raise RuntimeError(f"{SITE_GROUND_COMBINE_VAR}: terrain / sim combine modes disagree after the write: {modes}")


def apply_site_dr_knobs(cfg, environ=None) -> None:
    """Arm the site physics DR from the eight knobs; writes nothing while every one is off.

    Called by ``omni_knobs.apply_omni_knobs`` (after the obs-layout knobs, before the site-task knobs). Raises
    ``ValueError`` for a malformed or incomplete knob set (:func:`parse_site_dr_knobs`) and for an action delay the
    cfg cannot hold, ``RuntimeError`` for a cfg that lacks the block a knob writes.
    """
    env = os.environ if environ is None else environ
    spec = parse_site_dr_knobs(env)
    if spec is None:
        return
    get = env.get

    if spec[SITE_GROUND_COMBINE_VAR] is not None:
        _apply_ground_combine(cfg)
        _consumed(SITE_GROUND_COMBINE_VAR, get(SITE_GROUND_COMBINE_VAR))

    if spec[SITE_FOOT_FRICTION_VAR] is not None:
        events = getattr(cfg, "events", None)
        if events is None:
            raise RuntimeError(f"{SITE_FOOT_FRICTION_VAR} is set but the env cfg has no events block to arm")
        # setattr on the instance APPENDS the term: startup terms run in insertion order, so the shipped all-shape
        # physics_material draw runs first and this one then overwrites the footpad shapes.
        setattr(events, SITE_FOOT_EVENT, site_foot_event_cfg(spec))
        for var in (SITE_FOOT_FRICTION_VAR, SITE_FOOT_DYN_RATIO_VAR, SITE_FOOT_RESTITUTION_VAR):
            _consumed(var, get(var))

    delay = spec[SITE_ACTION_DELAY_VAR]
    if delay is not None:
        action = _joint_pos(cfg, SITE_ACTION_DELAY_VAR)
        if getattr(action, "use_delay", False) is not True:
            raise ValueError(f"{SITE_ACTION_DELAY_VAR}={get(SITE_ACTION_DELAY_VAR)} needs actions.joint_pos.use_delay "
                             "= True (every phase mode sets it); this cfg reads the undelayed action")
        hist = int(getattr(action, "history_length", 0))
        if delay[1] > hist - 1:
            raise ValueError(f"{SITE_ACTION_DELAY_VAR}={get(SITE_ACTION_DELAY_VAR)}: hi must be <= history_length - 1 "
                             f"= {hist - 1}")
        setattr(action, SITE_DELAY_ATTR, tuple(delay))
        _consumed(SITE_ACTION_DELAY_VAR, get(SITE_ACTION_DELAY_VAR))

    noise = spec[SITE_PROP_NOISE_VAR]
    if noise is not None:
        terms = _omni_obs_terms(cfg)
        if not terms:
            raise RuntimeError(f"{SITE_PROP_NOISE_VAR} is set but no omni observation term is installed")
        for _g, _t, term in terms:
            if term.params is None:
                term.params = {}
            term.params[PROP_NOISE_PARAM] = float(noise)
        _consumed(SITE_PROP_NOISE_VAR, get(SITE_PROP_NOISE_VAR))

    for var, attr in ((SITE_ROD_SCALE_VAR, SITE_ROD_ATTR), (SITE_CAM_SCALE_VAR, SITE_CAM_ATTR)):
        rng = spec[var]
        if rng is not None:
            setattr(_joint_pos(cfg, var), attr, tuple(rng))
            _consumed(var, get(var))
