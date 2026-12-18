# SPDX-License-Identifier: BSD-3-Clause
"""The observation-contract knob (P6a2 PR C, 2026-12-18) -> the omni env cfg. DEFAULT OFF, SET BY NO PRESET.

=====================================  ===============================================================================
variable                               effect
=====================================  ===============================================================================
``KRABBY_OBS_CONTRACT=1``              needs ``KRABBY_ACTION_MODE=duty`` and ``KRABBY_OMNI_COMMAND_FRAME=body``
                                       (the contract carries no facing: a world-frame walker would be facing-
                                       blind, the refusal omni_knobs makes for ``FACING_OBS_ENCODING=none`` in
                                       world mode). ``actions.joint_pos.obs_contract =
                                       {"version": 1}`` (the board, IMU and bus sampling of
                                       ``crab_hex_forward_task/mdp/contract_obs.py``); ``observations.contract``: a
                                       group with one term, the contract's vector (``firmware/stm/obs_contract.json``,
                                       version 1; the walker's command); and ``terminations.contract_stop``: a stale,
                                       invalid or uncalibrated input ends the episode
=====================================  ===============================================================================

The value is the contract version to build; only the file's own version is accepted. Unset or blank writes nothing
and prints nothing, so a knob-off config dump is byte-identical to one built before this module existed. The policy
group is untouched: P6c points the actor at the ``contract`` group. Pure at module scope (no Isaac, no torch),
path-loaded and re-exported by ``omni_knobs.py``; the group's and the termination's Isaac imports are lazy.
"""

from __future__ import annotations

import os

OBS_CONTRACT_VAR = "KRABBY_OBS_CONTRACT"
#: The contract version this tree builds (``firmware/stm/obs_contract.json``'s ``version``; the test checks they agree).
CONTRACT_VERSION = 1
#: The action-cfg attribute (``crab_hex_forward_task/mdp/contract_obs.CONTRACT_ATTR``).
CONTRACT_ATTR = "obs_contract"
#: The observation group and the termination the knob installs.
CONTRACT_GROUP = "contract"
CONTRACT_STOP_TERM = "contract_stop"
#: The walker's command frame (``body_knobs.COMMAND_FRAME_VAR``; blank = world): the contract needs ``body``.
_COMMAND_FRAME_VAR = "KRABBY_OMNI_COMMAND_FRAME"

__all__ = ["OBS_CONTRACT_VAR", "CONTRACT_VERSION", "CONTRACT_ATTR", "CONTRACT_GROUP", "CONTRACT_STOP_TERM",
           "parse_obs_contract", "OBS_CONTRACT_KNOB_PARSERS", "apply_obs_contract_knobs"]


def parse_obs_contract(text) -> int | None:
    """The contract version (``"1"``); blank = None (off)."""
    if text is None or not str(text).strip():
        return None
    value = str(text).strip()
    if value != str(CONTRACT_VERSION):
        raise ValueError(f"{OBS_CONTRACT_VAR} must be {CONTRACT_VERSION} (the contract version this tree builds), "
                         f"got {text!r}")
    return CONTRACT_VERSION


#: ``{variable: parser}``.
OBS_CONTRACT_KNOB_PARSERS = {OBS_CONTRACT_VAR: parse_obs_contract}


def contract_group_cfg():
    """The ``contract`` observation group (Isaac imports are lazy: this module stays pure)."""
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_forward_task.mdp.contract_obs import contract_observation  # noqa: PLC0415

    group = ObservationGroupCfg()
    group.concatenate_terms = True
    group.enable_corruption = False
    group.frame = ObservationTermCfg(func=contract_observation,
                                     params={"action_name": "joint_pos", "command_name": "base_velocity"})
    return group


def contract_stop_term_cfg():
    from isaaclab.managers import TerminationTermCfg  # noqa: PLC0415

    from parkour_tasks.crab_hex_forward_task.mdp.contract_obs import contract_stop  # noqa: PLC0415

    return TerminationTermCfg(func=contract_stop, params={"action_name": "joint_pos"}, time_out=False)


def apply_obs_contract_knobs(cfg, environ=None) -> int | None:
    """Arm the contract on a built omni env cfg whose duty mode is armed; writes nothing and prints nothing unless
    ``KRABBY_OBS_CONTRACT`` is set. Returns the parsed version (None when unset)."""
    env = os.environ if environ is None else environ
    version = parse_obs_contract(env.get(OBS_CONTRACT_VAR))
    if version is None:
        return None
    action = getattr(getattr(cfg, "actions", None), "joint_pos", None)
    terms = getattr(cfg, "terminations", None)
    observations = getattr(cfg, "observations", None)
    if action is None or terms is None or observations is None:
        raise RuntimeError(f"{OBS_CONTRACT_VAR} set but the env cfg has no actions.joint_pos, observations or "
                           "terminations block")
    if not getattr(action, "duty_actuator", None):
        raise RuntimeError(f"{OBS_CONTRACT_VAR} needs KRABBY_ACTION_MODE=duty: the contract's duty, current and limit "
                           "flags are the motor law's")
    frame = str(env.get(_COMMAND_FRAME_VAR) or "").strip().lower()
    if frame != "body":
        raise RuntimeError(f"{OBS_CONTRACT_VAR} needs {_COMMAND_FRAME_VAR}=body, got {frame or 'world'!r}: the "
                           "contract carries the walker's command and no facing, so a world-frame command (wz a "
                           "facing relay) would leave the policy facing-blind")
    setattr(action, CONTRACT_ATTR, {"version": version})
    setattr(observations, CONTRACT_GROUP, contract_group_cfg())
    setattr(terms, CONTRACT_STOP_TERM, contract_stop_term_cfg())
    print(f"[KNOB] {OBS_CONTRACT_VAR}={version} -> actions.joint_pos.{CONTRACT_ATTR} = {{'version': {version}}} + "
          f"observations.{CONTRACT_GROUP} (the contract's vector) + terminations.{CONTRACT_STOP_TERM} (a stale, "
          "invalid or uncalibrated input ends the episode)", flush=True)
    return version
