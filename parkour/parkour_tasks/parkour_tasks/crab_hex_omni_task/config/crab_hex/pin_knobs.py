# SPDX-License-Identifier: BSD-3-Clause
"""The SLA08 hip pin-draw knob (P6a2 PR A, 2026-12-18) -> the omni env cfg's action term.

DEFAULT OFF AND SET BY NO PRESET. Unset or blank, the knob writes NOTHING into the cfg and prints nothing, so a knob-off
config dump is byte-identical to one built before this module existed.

=================================  ===============================================================================
variable                           effect
=================================  ===============================================================================
``KRABBY_DR_HIP_PINS=1``           ``actions.joint_pos.hip_pin_dr = DEFAULT_HALF_WIDTHS``: per env and leg, at every
(or ``default``)                   env reset, the hip rod's body pin moves by U(-u, u) outboard and U(-d, d) down
                                   (in), its femur pin's radius by U(-r, r) (in) and its phase by U(-p, p) (deg)
                                   (``crab_hex_forward_task/mdp/hip_pin_dr.py``)
``KRABBY_DR_HIP_PINS=U:D:R:P``     the same with these half-widths (in, in, in, deg; each >= 0, at most
                                   :data:`HALF_WIDTH_MAX`)
=================================  ===============================================================================

The default widths (PROVISIONAL: P6b sets the bands) are wide on purpose -- the pins come from the 2026-08-20 CAD
estimate, and the one mount measured on the robot (P6a2 step 5a, 12-18, front-right leg) sits off them:

* body pin u +-1.25 in (P6a2 PR D; PR A's 1.0 in): the plate hole is on the CAD mid-line; the measured body pin is
  1.06 in inboard of it (CAD hole 0.54 in), so the band covers it (Nick 12-18: "leave it and just make sure the
  randomization range covers it"; ``hip_pin_dr.MEASURED_MOUNT_2026_12_18``);
* body pin d +-1.5 in: the model's 21.0 in above the femur pivot is the CAD hole (20.25 in) plus the clevis, and the
  measured plate looks ~1.7 in shorter than the CAD's (``crab_hex_dimensions.HW_HIP_PLATE_BOTTOM_ABOVE_BELLY_IN``), so the
  hole may sit up to ~1.6 in lower; the measured body pin is 0.38 in lower (inside);
* femur pin radius +-0.5 in (~10 % of 4.74 in): the as-built knee lever came out 1.76 in off its CAD hole (3.0 vs
  4.76 in), so a CAD pin radius is not trusted to a few percent;
* femur pin phase +-5 deg: the measured leg's own fit put its hip pin 3.2 deg off the femur axis.

At the corners of these widths the hip map stays on its monotone branch at both USD stops (>= 3 deg from dead centre) and
the rod window stays >= 120 mm: ``hip_pin_dr`` checks that at build and refuses a width that breaks it.

What they cost (2026-12-18, 4096 draws at PR A's u +-1.0 in; u alone is the smallest part): the policy's nominal
command for a mid-stroke rod (550 mm) lands the drawn hip p50 9 deg, p95 20 deg, max 29 deg off (d alone: p95 18 deg;
u 3, r 1.5, phase 5), and a robot's six hips spread p50 29 deg. Most of d is a constant angle offset that a hip calibration at a known pose would remove; whether the draw models
the robot before or after that calibration is P6b's call.

Only plant ``A15+B_hw1124_sla08`` takes the draw (the action term refuses any other leg geometry). Any OTHER
``KRABBY_DR_HIP_PIN*`` name in the environment is refused (a typo would otherwise run the nominal pins).

Pure at module scope (no Isaac, no torch), path-loaded inside ``omni_knobs.apply_omni_knobs`` the way ``slop_knobs.py``
is (so ``dir(omni_knobs)`` -- the candidates driver's knob whitelist -- is unchanged).
"""

from __future__ import annotations

import math
import os

HIP_PINS_VAR = "KRABBY_DR_HIP_PINS"
#: the fault-sweep cell knob (``fault_knobs.FAULT_VAR``; its B4 runaway is refused with the pin draws)
FAULT_VAR = "KRABBY_FAULT"
PIN_VARS = (HIP_PINS_VAR,)
#: The prefix whose look-alikes are refused.
_PREFIX = "KRABBY_DR_HIP_PIN"
#: The action-cfg attribute (``crab_hex_forward_task/mdp/hip_pin_dr.HIP_PIN_DR_ATTR``).
HIP_PIN_DR_ATTR = "hip_pin_dr"
#: Spec keys, in the knob's ``U:D:R:P`` order (``hip_pin_dr.SPEC_KEYS``).
SPEC_KEYS = ("u_in", "d_in", "r_in", "phase_deg")
#: Provisional default half-widths (see the module docstring for why each is this wide).
DEFAULT_HALF_WIDTHS = {"u_in": 1.25, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}
#: Typo-guard ceilings per key (the geometry check in ``hip_pin_dr`` is the real limit).
HALF_WIDTH_MAX = {"u_in": 4.0, "d_in": 4.0, "r_in": 2.0, "phase_deg": 20.0}
DEFAULT_SPELLINGS = ("1", "default")

__all__ = ["HIP_PINS_VAR", "PIN_VARS", "HIP_PIN_DR_ATTR", "SPEC_KEYS", "DEFAULT_HALF_WIDTHS", "HALF_WIDTH_MAX",
           "parse_hip_pins", "PIN_KNOB_PARSERS", "parse_pin_knobs", "apply_pin_knobs"]


def _blank(text) -> bool:
    return text is None or not str(text).strip()


def parse_hip_pins(text) -> dict | None:
    """``1`` / ``default`` -> :data:`DEFAULT_HALF_WIDTHS`; ``U:D:R:P`` -> those half-widths; blank = off (None)."""
    var = HIP_PINS_VAR
    if _blank(text):
        return None
    raw = str(text).strip()
    if raw.lower() in DEFAULT_SPELLINGS:
        return dict(DEFAULT_HALF_WIDTHS)
    parts = raw.split(":")
    if len(parts) != len(SPEC_KEYS):
        raise ValueError(f"{var} must be 1, default or U:D:R:P (half-widths in, in, in, deg), got {text!r}")
    out = {}
    for key, part in zip(SPEC_KEYS, parts):
        try:
            v = float(part.strip())
        except ValueError as exc:
            raise ValueError(f"{var}: {key} must be a number, got {part!r}") from exc
        if not math.isfinite(v) or not 0.0 <= v <= HALF_WIDTH_MAX[key]:
            raise ValueError(f"{var}: {key} must be a half-width in [0, {HALF_WIDTH_MAX[key]:g}], got {part!r}")
        out[key] = v + 0.0
    if not any(out.values()):
        raise ValueError(f"{var}={text!r} draws nothing (all half-widths 0): unset it instead")
    return out


#: ``{variable: parser}`` (the driver's overlay round-trip table shape, as ``dr_knobs.DR_KNOB_PARSERS``).
PIN_KNOB_PARSERS = {HIP_PINS_VAR: parse_hip_pins}


def parse_pin_knobs(environ=None) -> dict:
    """``{variable: value}`` of the ARMED knob (empty while off). Raises ``ValueError`` for a malformed value and for an
    unknown ``KRABBY_DR_HIP_PIN*`` name."""
    env = os.environ if environ is None else environ
    unknown = sorted(k for k in env if str(k).startswith(_PREFIX) and k not in PIN_KNOB_PARSERS)
    if unknown:
        raise ValueError(f"unknown hip pin knob(s) {unknown}: a misspelled knob would run the nominal pins "
                         f"(known: {list(PIN_VARS)})")
    armed = {}
    for var, parser in PIN_KNOB_PARSERS.items():
        value = parser(env.get(var))
        if value is not None:
            armed[var] = value
    # the B4 runaway fault drives the rods to the NOMINAL 450 / 650 mm ends (fault_inject.rod_dlam), past a drawn
    # robot's own rod window and, on many draws, past its dead centre (lever clamped to 1e-4, a ~1000 rad/s velocity
    # target): refused together
    if armed and str(env.get(FAULT_VAR) or "").strip().upper().startswith("B4"):
        raise ValueError(f"{HIP_PINS_VAR} cannot run with {FAULT_VAR}={env.get(FAULT_VAR)!r}: the B4 runaway drives the "
                         "hip rods to the nominal 450 / 650 mm, past a drawn robot's rod window and dead centre")
    return armed


def apply_pin_knobs(cfg, environ=None) -> dict:
    """Apply the armed pin knob to a built omni env cfg; writes nothing and prints nothing while off. Returns the armed
    ``{variable: value}``."""
    env = os.environ if environ is None else environ
    armed = parse_pin_knobs(env)
    if not armed:
        return armed
    action = getattr(getattr(cfg, "actions", None), "joint_pos", None)
    if action is None:
        raise RuntimeError(f"{HIP_PINS_VAR} is set but the env cfg has no actions.joint_pos")
    spec = dict(armed[HIP_PINS_VAR])
    setattr(action, HIP_PIN_DR_ATTR, spec)
    print(f"[KNOB] {HIP_PINS_VAR}={str(env.get(HIP_PINS_VAR)).strip()} -> actions.joint_pos.{HIP_PIN_DR_ATTR} = {spec} "
          "(per-env, per-leg SLA08 hip pin offsets U(-w, w) redrawn at each env reset)", flush=True)
    return armed
