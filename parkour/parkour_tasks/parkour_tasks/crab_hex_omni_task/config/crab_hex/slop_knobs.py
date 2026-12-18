# SPDX-License-Identifier: BSD-3-Clause
"""Leg-slop knobs (leg-slop campaign, PLAN step 2, 2026-11-30) -> the omni env cfg's action term.

EVERY KNOB IS DEFAULT OFF AND SET BY NO PRESET. Unset or blank, a knob writes NOTHING into the cfg and prints nothing, so
a knob-off config dump is byte-identical to one built before this module existed. Armed, the knobs write ONE plain dict,
``actions.joint_pos.slop_dr`` (:data:`SLOP_DR_ATTR`, keys :data:`SPEC_KEYS`), which the crab action term turns into a
``crab_hex_forward_task/mdp/slop_dr.SlopDR`` (draws per env at every reset from a private generator).

=================================  =======================================  =========================================
variable                           value (all ranges ``lo:hi``, lo <= hi)    spec key, per, draw
=================================  =======================================  =========================================
``KRABBY_DR_SLOP_KV``              N/m vertical-equivalent, > 0             ``kv``, leg, log-uniform
``KRABBY_DR_SLOP_RATIO``           knee/hip rod-axial stiffness, > 0        ``ratio``, leg, log-uniform; 1:1 with KV
``KRABBY_DR_SLOP_ZETA``            damping ratio in (0, 2]                  ``zeta``, joint, uniform; 0.5:0.5 with KV
``KRABBY_DR_SLOP_PLAY``            rod-pin lash, MM of rod, full width,     ``play_mm``, joint, uniform; half
                                   >= 0 (intended 0:7)                      width 0.5 lash / run-8 rod arm
``KRABBY_DR_SLOP_YAW``             counts, full width, >= 0                 ``yaw_counts``, leg, uniform
``KRABBY_DR_SLOP_HOME_HIP``        counts, |d| in [lo, hi], >= 0            ``home_hip_counts``, joint, random sign
``KRABBY_DR_SLOP_HOME_KNEE``       counts, |d| in [lo, hi], >= 0            ``home_knee_counts``, joint, random sign
``KRABBY_DR_SLOP_TOE``             inches the toe hangs LOWER, >= 0         ``toe_in``, leg, uniform
``KRABBY_DR_SLOP_DEADZONE``        counts, half width, >= 0                 ``deadzone_counts``, joint, uniform
``KRABBY_DR_SLOP_BREAKAWAY``       s delay, >= 0                            ``breakaway_s``, joint, uniform
``KRABBY_DR_SLOP_RAMP``            s to rated speed, > 0                    ``ramp_s``, joint; 0.5:0.5 with
                                                                            DEADZONE / BREAKAWAY
``KRABBY_DR_SLOP_ROD_OBS``         ``1``                                    ``rod_obs``: hip / knee obs = rod side
=================================  =======================================  =========================================

Unset range keys are ``None`` in the dict; ``rod_obs`` is a bool. RATIO / ZETA without KV, and RAMP without DEADZONE or
BREAKAWAY, are refused (they would be inert). Any OTHER ``KRABBY_DR_SLOP*`` name in the environment is refused (a typo
would otherwise run rigid). KV writes the hip / knee joint gains, so it is refused together with the variables the
caller passes in ``exclusive_with`` (the stress sweep's gain scale; config modules may not spell stress variables).
Mass (PLAN #7) is the forward task's existing ``KRABBY_DR_MASS`` and is not this module's.

Pure at module scope (no Isaac, no torch), path-loaded inside ``omni_knobs.apply_omni_knobs`` the way ``fault_knobs.py``
is (so ``dir(omni_knobs)`` -- the candidates driver's knob whitelist -- is unchanged).
"""

from __future__ import annotations

import math
import os

# ------------------------------------------------------------------------------ variables
KV_VAR = "KRABBY_DR_SLOP_KV"
RATIO_VAR = "KRABBY_DR_SLOP_RATIO"
ZETA_VAR = "KRABBY_DR_SLOP_ZETA"
PLAY_VAR = "KRABBY_DR_SLOP_PLAY"
YAW_VAR = "KRABBY_DR_SLOP_YAW"
HOME_HIP_VAR = "KRABBY_DR_SLOP_HOME_HIP"
HOME_KNEE_VAR = "KRABBY_DR_SLOP_HOME_KNEE"
TOE_VAR = "KRABBY_DR_SLOP_TOE"
DEADZONE_VAR = "KRABBY_DR_SLOP_DEADZONE"
BREAKAWAY_VAR = "KRABBY_DR_SLOP_BREAKAWAY"
RAMP_VAR = "KRABBY_DR_SLOP_RAMP"
ROD_OBS_VAR = "KRABBY_DR_SLOP_ROD_OBS"
#: Every slop knob, in DESIGN §1's order.
SLOP_VARS = (KV_VAR, RATIO_VAR, ZETA_VAR, PLAY_VAR, YAW_VAR, HOME_HIP_VAR, HOME_KNEE_VAR, TOE_VAR, DEADZONE_VAR,
             BREAKAWAY_VAR, RAMP_VAR, ROD_OBS_VAR)
#: The prefix whose look-alikes are refused.
_SLOP_PREFIX = "KRABBY_DR_SLOP"

#: The action-cfg attribute (``crab_hex_forward_task/mdp/slop_dr.SLOP_DR_ATTR``).
SLOP_DR_ATTR = "slop_dr"
#: variable -> spec key (``slop_dr.RANGE_KEYS`` + ``rod_obs``).
SPEC_KEY = {KV_VAR: "kv", RATIO_VAR: "ratio", ZETA_VAR: "zeta", PLAY_VAR: "play_mm", YAW_VAR: "yaw_counts",
            HOME_HIP_VAR: "home_hip_counts", HOME_KNEE_VAR: "home_knee_counts", TOE_VAR: "toe_in",
            DEADZONE_VAR: "deadzone_counts", BREAKAWAY_VAR: "breakaway_s", RAMP_VAR: "ramp_s", ROD_OBS_VAR: "rod_obs"}
SPEC_KEYS = tuple(SPEC_KEY[v] for v in SLOP_VARS)
#: Defaults filled in when the parent knob is armed and the dependant is not.
DEFAULT_RATIO = (1.0, 1.0)
DEFAULT_ZETA = (0.5, 0.5)
DEFAULT_RAMP_S = (0.5, 0.5)

#: ``(lo_min, lo_open, hi_max)``: lo >= lo_min (> when lo_open), hi <= hi_max (the typo-guard ceiling). Mirrors
#: ``slop_dr.DOMAINS`` (pinned equal by the unit test).
DOMAINS = {
    KV_VAR: (0.0, True, 1.0e6),
    RATIO_VAR: (0.0, True, 100.0),
    ZETA_VAR: (0.0, True, 2.0),
    PLAY_VAR: (0.0, False, 30.0),
    YAW_VAR: (0.0, False, 200.0),
    HOME_HIP_VAR: (0.0, False, 200.0),
    HOME_KNEE_VAR: (0.0, False, 200.0),
    TOE_VAR: (0.0, False, 12.0),
    DEADZONE_VAR: (0.0, False, 200.0),
    BREAKAWAY_VAR: (0.0, False, 5.0),
    RAMP_VAR: (0.0, True, 10.0),
}

__all__ = [
    "KV_VAR", "RATIO_VAR", "ZETA_VAR", "PLAY_VAR", "YAW_VAR", "HOME_HIP_VAR", "HOME_KNEE_VAR", "TOE_VAR",
    "DEADZONE_VAR", "BREAKAWAY_VAR", "RAMP_VAR", "ROD_OBS_VAR", "SLOP_VARS", "SLOP_DR_ATTR", "SPEC_KEY", "SPEC_KEYS",
    "parse_range", "parse_rod_obs", "SLOP_KNOB_PARSERS", "parse_slop_knobs", "slop_spec", "apply_slop_knobs",
]


# ------------------------------------------------------------------------------ parsers
def _blank(text) -> bool:
    return text is None or not str(text).strip()


def _number(text, var: str, what: str) -> float:
    try:
        value = float(str(text).strip())
    except ValueError as exc:
        raise ValueError(f"{var}: {what} must be a number, got {text!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{var}: {what} must be finite, got {text!r}")
    return value


def parse_range(var: str, text) -> tuple[float, float] | None:
    """``lo:hi`` -> ``(lo, hi)`` floats inside the variable's domain; blank = off (None)."""
    if _blank(text):
        return None
    parts = str(text).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"{var} must be lo:hi, got {text!r}")
    lo = _number(parts[0], var, "lo") + 0.0
    hi = _number(parts[1], var, "hi") + 0.0
    lo_min, lo_open, hi_max = DOMAINS[var]
    if lo > hi:
        raise ValueError(f"{var} needs lo <= hi, got {text!r}")
    if (lo <= lo_min if lo_open else lo < lo_min) or hi > hi_max:
        rel = ">" if lo_open else ">="
        raise ValueError(f"{var} needs lo {rel} {lo_min:g} and hi <= {hi_max:g}, got {text!r}")
    return lo, hi


def parse_rod_obs(text) -> bool | None:
    """``1`` -> True; blank = off (None); anything else is refused."""
    if _blank(text):
        return None
    if str(text).strip() != "1":
        raise ValueError(f"{ROD_OBS_VAR} must be 1 (or unset), got {text!r}")
    return True


def _range_parser(var):
    def parse(text):
        return parse_range(var, text)
    parse.__name__ = f"parse_{SPEC_KEY[var]}"
    return parse


#: ``{variable: parser}`` (the driver's overlay round-trip table shape, as ``dr_knobs.DR_KNOB_PARSERS``).
SLOP_KNOB_PARSERS = {var: (parse_rod_obs if var == ROD_OBS_VAR else _range_parser(var)) for var in SLOP_VARS}


def parse_slop_knobs(environ=None) -> dict:
    """``{variable: value}`` of the ARMED knobs only (empty while all are off). Raises ``ValueError`` for a malformed
    value, an unknown ``KRABBY_DR_SLOP*`` name and a dependent knob without its parent."""
    env = os.environ if environ is None else environ
    unknown = sorted(k for k in env if str(k).startswith(_SLOP_PREFIX) and k not in SLOP_KNOB_PARSERS)
    if unknown:
        raise ValueError(f"unknown slop knob(s) {unknown}: a misspelled knob would run rigid (known: {list(SLOP_VARS)})")
    armed = {}
    for var, parser in SLOP_KNOB_PARSERS.items():
        value = parser(env.get(var))
        if value is not None:
            armed[var] = value
    for dep in (RATIO_VAR, ZETA_VAR):
        if dep in armed and KV_VAR not in armed:
            raise ValueError(f"{dep} is set without {KV_VAR}: it would be inert")
    if RAMP_VAR in armed and DEADZONE_VAR not in armed and BREAKAWAY_VAR not in armed:
        raise ValueError(f"{RAMP_VAR} is set without {DEADZONE_VAR} or {BREAKAWAY_VAR}: it would be inert")
    return armed


def slop_spec(armed: dict) -> dict | None:
    """The action-cfg dict for the armed knobs (None while none is armed): every :data:`SPEC_KEYS` key, ranges as
    ``[lo, hi]`` lists (``None`` = off), ``rod_obs`` a bool, the defaults filled in (RATIO 1:1 and ZETA 0.5:0.5 with KV,
    RAMP 0.5:0.5 with DEADZONE or BREAKAWAY)."""
    if not armed:
        return None
    spec = {}
    for var in SLOP_VARS:
        key = SPEC_KEY[var]
        if var == ROD_OBS_VAR:
            spec[key] = bool(armed.get(var, False))
        else:
            v = armed.get(var)
            spec[key] = None if v is None else [float(v[0]), float(v[1])]
    if spec["kv"] is not None:
        if spec["ratio"] is None:
            spec["ratio"] = list(DEFAULT_RATIO)
        if spec["zeta"] is None:
            spec["zeta"] = list(DEFAULT_ZETA)
    if (spec["deadzone_counts"] is not None or spec["breakaway_s"] is not None) and spec["ramp_s"] is None:
        spec["ramp_s"] = list(DEFAULT_RAMP_S)
    return spec


# ------------------------------------------------------------------------------ application
def apply_slop_knobs(cfg, environ=None, *, exclusive_with=()) -> dict:
    """Apply the armed slop knobs to a built omni env cfg; writes nothing and prints nothing while all are off.

    Called by ``omni_knobs.apply_omni_knobs`` right after the DR knobs' neighbours (see there). ``exclusive_with`` names
    environment variables that may not be set together with :data:`KV_VAR` (the knob that writes joint gains). Returns
    the armed ``{variable: value}``.
    """
    env = os.environ if environ is None else environ
    armed = parse_slop_knobs(env)
    if not armed:
        return armed
    if KV_VAR in armed:
        clash = [v for v in exclusive_with if not _blank(env.get(v))]
        if clash:
            raise ValueError(f"{KV_VAR} and {clash} are exclusive: the slop spring writes the hip / knee gains, a "
                             "fixed gain scale on top is not one dose")
    action = getattr(getattr(cfg, "actions", None), "joint_pos", None)
    if action is None:
        raise RuntimeError(f"slop knobs {sorted(armed)} are set but the env cfg has no actions.joint_pos")
    spec = slop_spec(armed)                                 # idempotent: a second call writes the same dict
    setattr(action, SLOP_DR_ATTR, spec)
    shown = " ".join(f"{v}={str(env.get(v)).strip()}" for v in SLOP_VARS if v in armed)
    print(f"[KNOB] {shown} -> actions.joint_pos.{SLOP_DR_ATTR} = {spec} (per-env draws at each env reset)", flush=True)
    return armed
