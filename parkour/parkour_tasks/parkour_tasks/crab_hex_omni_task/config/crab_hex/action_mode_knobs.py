# SPDX-License-Identifier: BSD-3-Clause
"""The action-mode knob (P6a2 PR B, 2026-12-18) -> the omni env cfg. DEFAULT OFF, SET BY NO PRESET.

=====================================  ===============================================================================
variable                               effect
=====================================  ===============================================================================
``KRABBY_ACTION_MODE=duty``            ``actions.joint_pos.duty_actuator = {"mode": "duty"}``: each of the 18 action
                                       channels is the motor's duty (-1..1, + extends the rod / turns the cam up), run
                                       through the motor law (``crab_hex_forward_task/mdp/duty_actuator.py``) in place
                                       of the rod slew and the cam's velocity slew; and
                                       ``terminations.cam_off_arc``: a cam leaving its long arc ends the episode
``KRABBY_ACTION_MODE=position``        today's path (the same as unset): writes nothing
=====================================  ===============================================================================

Unset or blank writes nothing and prints nothing, so a knob-off config dump is byte-identical to one built before this
module existed. Knobs the duty law makes meaningless (the rod-speed DR, the stress rod-speed and cam scales, the rod
low-pass, leg slop's slew gate, fault injection) are refused when the action term builds (``build_duty_actuator``),
whatever order the knobs were applied in. The hip pin draws (``KRABBY_DR_HIP_PINS``) ride along since P6a2 PR D: the
law reads the drawn robot's hip lever and rod window. Pure at module scope (no Isaac, no torch), path-loaded and re-exported by
``omni_knobs.py``; the termination's Isaac imports are lazy.
"""

from __future__ import annotations

import os

ACTION_MODE_VAR = "KRABBY_ACTION_MODE"
POSITION, DUTY = "position", "duty"
ACTION_MODES = (POSITION, DUTY)
#: The action-cfg attribute (``crab_hex_forward_task/mdp/duty_actuator.DUTY_ACTUATOR_ATTR``).
DUTY_ACTUATOR_ATTR = "duty_actuator"
#: The termination term the duty mode installs.
CAM_OFF_ARC_TERM = "cam_off_arc"

__all__ = ["ACTION_MODE_VAR", "ACTION_MODES", "DUTY_ACTUATOR_ATTR", "CAM_OFF_ARC_TERM", "parse_action_mode",
           "ACTION_MODE_KNOB_PARSERS", "apply_action_mode_knobs"]


def parse_action_mode(text) -> str | None:
    """``position`` / ``duty`` (any case, stripped); blank = None (off)."""
    if text is None or not str(text).strip():
        return None
    mode = str(text).strip().lower()
    if mode not in ACTION_MODES:
        raise ValueError(f"{ACTION_MODE_VAR} must be one of {list(ACTION_MODES)}, got {text!r}")
    return mode


#: ``{variable: parser}``.
ACTION_MODE_KNOB_PARSERS = {ACTION_MODE_VAR: parse_action_mode}


def cam_off_arc_term_cfg():
    """The ``TerminationTermCfg`` of the duty mode's long-arc stop (Isaac imports are lazy: this module stays pure)."""
    from isaaclab.managers import TerminationTermCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_forward_task.mdp.duty_actuator import cam_off_arc  # noqa: PLC0415

    return TerminationTermCfg(func=cam_off_arc, params={"action_name": "joint_pos"}, time_out=False)


def apply_action_mode_knobs(cfg, environ=None) -> str | None:
    """Arm the duty mode on a built omni env cfg; writes nothing and prints nothing unless ``KRABBY_ACTION_MODE=duty``.
    Returns the parsed mode (None when unset)."""
    env = os.environ if environ is None else environ
    mode = parse_action_mode(env.get(ACTION_MODE_VAR))
    if mode != DUTY:
        return mode
    action = getattr(getattr(cfg, "actions", None), "joint_pos", None)
    terms = getattr(cfg, "terminations", None)
    if action is None or terms is None:
        raise RuntimeError(f"{ACTION_MODE_VAR}=duty but the env cfg has no actions.joint_pos or terminations block")
    setattr(action, DUTY_ACTUATOR_ATTR, {"mode": DUTY})
    setattr(terms, CAM_OFF_ARC_TERM, cam_off_arc_term_cfg())
    print(f"[KNOB] {ACTION_MODE_VAR}=duty -> actions.joint_pos.{DUTY_ACTUATOR_ATTR} = {{'mode': 'duty'}} (18 duty "
          f"channels through the motor law) + terminations.{CAM_OFF_ARC_TERM} (a cam off its long arc ends the "
          "episode)", flush=True)
    return mode
