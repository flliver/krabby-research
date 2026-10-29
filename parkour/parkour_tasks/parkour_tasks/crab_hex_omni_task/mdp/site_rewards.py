# SPDX-License-Identifier: BSD-3-Clause
"""Construction-site reward and termination terms and the blocked-path slack twins (site teacher,
``experiments/2026-10-28_site_teacher/DESIGN.md`` §7.4). DEFAULT OFF: nothing here is referenced by any cfg until a
``KRABBY_SITE_*`` task knob (``config/crab_hex/site_task_knobs.py``) adds the term or swaps the func.

Terms (all per env, ``(N,)``)
-----------------------------
:func:`penalty_site_void`
    ``sum_f c_f * v_f``: ``c_f`` = the ``reward_feet_edge`` contact filter (``|F| > threshold`` now or at the oldest
    sensor history slot); ``v_f`` = the share of the foot's 9 sole points (centre + 8 on the 0.04 m footpad circle)
    on a ``VOID_KINDS`` cell of the kind raster. 1 inside a pit, the overhang share at a rim (BeamDojo's sole test on
    the raster), 0 on ledges / terraces / rubble / legacy field pits -- legitimate descents pay nothing.
:func:`penalty_site_edge`
    ``sum_f c_f * 1[a >= 5 cm step of the pre-roughness surface within 5 cm of the foot]`` (5 points: the foot and
    +-0.05 m along world x and y). Ramps (<= 3 mm per 5 cm at 20 deg) never trigger. NOT the legacy
    ``reward_feet_edge`` (DESIGN §11.2: that one indexes with the drifting ``world_to_pixel``).
:func:`penalty_site_blocker_contact`
    the number of non-foot bodies (chassis, hips, femurs, tibias, by name) pushing a blocker this step: horizontal
    force ``|F_xy| > crash_force_n`` while near a blocker cell (the chassis by any of its 9 footprint points, a link
    by its origin; the blocker raster dilated by 2 px = 0.16 m). Vertical ground force never counts.
:func:`terminate_site_impact`
    ``|root_ang_vel_b[:, :2]| > ang_rate_limit`` (a hard pitch / roll impact).

Blocked-path slack (``KRABBY_SITE_SLACK``)
------------------------------------------
:func:`blocked_now`: the probes of ``site_task_math.blocked_probe_points`` beyond the leg envelope along the TRUE
commanded direction, looked up on the kind raster. On a blocked row every swapped reward term sees ``c_eff`` --
the command with cols 0-1 replaced by ``torch.where(blocked[:, None], 0, cmd[:, :2])`` (yaw rate and facing
untouched); on an unblocked row ``c_eff`` holds the command's values exactly, so each twin is bitwise its original.

No kernel is re-implemented. :class:`_SlackEnv` is an attribute-delegating view of the env whose
``command_manager.get_command("base_velocity")`` returns ``c_eff``; each twin calls its ORIGINAL with that view:

* function terms: module-level twins ``<orig>_slack(env, **params)`` with the original's parameter list WRITTEN OUT
  (IsaacLab's ``_resolve_common_term_cfg`` compares the func's parameters with the term's params, so a ``**params``
  twin would raise). Never ``functools.wraps``: it would copy ``__module__`` / ``__name__`` and the dumped
  ``params/env.yaml`` would show the ORIGINAL ``module:name``, hiding the swap from the dump audit. Defaults that
  are objects (``SceneEntityCfg("robot")``) are a sentinel here and are simply not passed, so the original applies
  its own;
* class terms: subclasses of the original (built on first access, module ``__getattr__``) whose ``__call__`` calls
  the original's with the view; ``__init__`` and ``reset`` are inherited (they get the real env); ``__call__``
  carries the original's signature (``__signature__``).

The originals are resolved lazily from their ``module:name`` (``site_task_knobs.SLACK_SWAP``), so this module
imports no isaaclab at module scope (``site_raster`` / ``site_task_math`` are pure); the CPU tests inject stand-ins
into :data:`_ORIGINALS`.

Per-step caches
---------------
The blocked mask, ``c_eff`` and the per-body blocker contacts are cached on the env keyed by the PHYSICS step
(``env._sim_step_counter``; ``common_step_counter`` on a stand-in without it): the parkour term computes the crash
flag before ``common_step_counter`` is incremented and the reward manager after, on the same physics state, so a
physics-step key lets both share one evaluation.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

import torch

from . import site_raster as _sr
from . import site_task_math as stm

__all__ = [
    "SLACK_COMMAND", "STEP_CACHE_ATTR", "NONFOOT_ATTR", "BLOCKER_NEAR_ATTR",
    "penalty_site_void", "penalty_site_edge", "penalty_site_blocker_contact", "terminate_site_impact",
    "blocker_contact_bodies", "crash_now", "blocked_now", "effective_command",
    "track_lin_vel_xy_exp_slack", "penalty_tracking_error_l1_slack", "penalty_cross_command_vel_l2_slack",
    "reward_forward_progress_along_command_slack", "reward_feet_air_time_positive_slack",
    "penalty_excess_feet_in_contact_forward_slack", "reward_tracking_command_vel_on_obstacle_slack",
    "reward_obstacle_clearance_omni_slack", "FUNC_TWINS", "CLASS_TWINS", "make_slack_class",
]   # the two CLASS_TWINS are module attributes too, built on first access (kept out of ``*``: their bases are Isaac)

# ------------------------------------------------------------------------------ the knob tables (pure, by path)
_KNOBS_PY = Path(__file__).resolve().parents[1] / "config" / "crab_hex" / "site_task_knobs.py"
_KNOBS_NAME = "crab_hex_omni_site_task_knobs"   # omni_knobs' name for it: one object per process


def _knobs():
    mod = sys.modules.get(_KNOBS_NAME)
    if mod is None:
        spec = importlib.util.spec_from_file_location(_KNOBS_NAME, _KNOBS_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_KNOBS_NAME] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(_KNOBS_NAME, None)
            raise
    return mod


SLACK_COMMAND = _knobs().SLACK_COMMAND
#: twin name -> the original's ``module:name`` (from ``site_task_knobs.SLACK_SWAP``).
_TWIN_ORIGINAL = {twin: orig for orig, twin in _knobs().SLACK_SWAP.values()}

#: env attributes this module caches on (absent until a site term runs).
STEP_CACHE_ATTR = "_krabby_site_step_cache"
NONFOOT_ATTR = "_krabby_site_nonfoot"
BLOCKER_NEAR_ATTR = "_krabby_site_blocker_near"


# ============================================================================ helpers
def _step_key(env) -> int:
    k = getattr(env, "_sim_step_counter", None)
    return int(k) if k is not None else int(getattr(env, "common_step_counter", 0))


def _cached(env, name, fn):
    """``fn()`` once per physics step per ``name`` (a hashable key), cached on the env."""
    key = _step_key(env)
    cache = getattr(env, STEP_CACHE_ATTR, None)
    if cache is None or cache.get("__step__") != key:
        cache = {"__step__": key}
        setattr(env, STEP_CACHE_ATTR, cache)
    if name not in cache:
        cache[name] = fn()
    return cache[name]


def _own_tile(env):
    """``(tile_centre_w (N, 2), row (N,), col (N,))`` of the omni ``base_parkour`` term."""
    term = env.parkour_manager.get_term(_sr.TERRAIN_TERM_NAME)
    return term.env_origins[:, :2], term.terrain.terrain_levels, term.terrain.terrain_types


def _under(env, layers, layer, x, y, off_value):
    centre, row, col = _own_tile(env)
    return _sr.layer_under(layer, x, y, centre, row, col, layers.frame, off_value)


def _foot_contact(env, sensor_cfg, threshold: float):
    """``(N, F)`` bool: the ``reward_feet_edge`` filter -- ``|F| > threshold`` at the newest or the oldest history
    slot; None when the env has no such sensor."""
    sensor = env.scene.sensors.get(sensor_cfg.name)
    if sensor is None:
        return None
    hist = sensor.data.net_forces_w_history
    now = torch.norm(hist[:, 0, sensor_cfg.body_ids], dim=-1) > float(threshold)
    last = torch.norm(hist[:, -1, sensor_cfg.body_ids], dim=-1) > float(threshold)
    return now | last


# ============================================================================ foot terms
def penalty_site_void(env, sensor_cfg, asset_cfg, contact_threshold: float = 2.0,
                      sole_radius_m: float = 0.04) -> torch.Tensor:
    """``sum_f c_f * v_f`` (module docstring); 0 without site layers or contact sensor."""
    layers = _sr.site_layers(env)
    contact = _foot_contact(env, sensor_cfg, contact_threshold)
    if layers is None or contact is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    pts = stm.sole_points(feet, asset.data.heading_w, sole_radius_m)                     # (N, F, 9, 2)
    kinds = _under(env, layers, layers.kind, pts[..., 0], pts[..., 1], _sr.KIND_GROUND)  # (N, F, 9)
    return torch.sum(contact.float() * stm.void_fraction(kinds), dim=1)


def penalty_site_edge(env, sensor_cfg, asset_cfg, contact_threshold: float = 2.0, radius_m: float = 0.05,
                      step_min_m: float = 0.05) -> torch.Tensor:
    """``sum_f c_f * near_edge_f`` (module docstring); 0 without site layers or contact sensor."""
    layers = _sr.site_layers(env)
    contact = _foot_contact(env, sensor_cfg, contact_threshold)
    if layers is None or contact is None:
        return torch.zeros(env.num_envs, device=env.device)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    pts = stm.edge_points(feet, radius_m)                                                 # (N, F, 5, 2)
    s0 = _under(env, layers, layers.surface0_m, pts[..., 0], pts[..., 1], 0.0)          # (N, F, 5)
    return torch.sum(contact.float() * stm.near_edge(s0, step_min_m).float(), dim=1)


# ============================================================================ blockers
def _nonfoot(env):
    """``(sensor_ids, body_ids, names, chassis_index | None)`` of the non-foot bodies (by name, sensor order),
    resolved once and cached on the env."""
    cached = getattr(env, NONFOOT_ATTR, None)
    if cached is not None:
        return cached
    k = _knobs()
    sensor = env.scene.sensors[k.CONTACT_SENSOR]
    robot = env.scene[k.ROBOT]
    sids, names = sensor.find_bodies(list(stm.NON_FOOT_BODY_PATTERNS), preserve_order=True)
    bids, rnames = robot.find_bodies(list(names), preserve_order=True)
    if list(rnames) != list(names):
        raise RuntimeError(f"site blocker contact: non-foot bodies differ between the contact sensor {list(names)} "
                           f"and the articulation {list(rnames)}")
    ci = list(names).index(stm.CHASSIS_BODY) if stm.CHASSIS_BODY in names else None
    out = (list(sids), list(bids), list(names), ci)
    setattr(env, NONFOOT_ATTR, out)
    return out


def _blocker_near_mask(env, layers):
    mask = getattr(env, BLOCKER_NEAR_ATTR, None)
    if mask is None:
        mask = stm.blocker_mask_dilated(layers.kind, stm.BLOCKER_DILATE_PX)
        setattr(env, BLOCKER_NEAR_ATTR, mask)
    return mask


def blocker_contact_bodies(env, crash_force_n: float) -> torch.Tensor:
    """``(N, B)`` bool, B = the non-foot bodies of :func:`_nonfoot` in sensor order: pushing a blocker this
    physics step (module docstring). All False without site layers. Cached per physics step and threshold."""
    def compute():
        layers = _sr.site_layers(env)
        sids, bids, _names, ci = _nonfoot(env)
        if layers is None:
            return torch.zeros(env.num_envs, len(sids), dtype=torch.bool, device=env.device)
        k = _knobs()
        sensor = env.scene.sensors[k.CONTACT_SENSOR]
        robot = env.scene[k.ROBOT]
        f_xy = torch.norm(sensor.data.net_forces_w_history[:, 0, sids, :2], dim=-1)          # (N, B)
        near_mask = _blocker_near_mask(env, layers)
        pos = robot.data.body_pos_w[:, bids, :2]
        near = _under(env, layers, near_mask, pos[..., 0], pos[..., 1], False)
        if ci is not None:
            pts = stm.chassis_points(pos[:, ci], robot.data.heading_w)                       # (N, 9, 2)
            near = near.clone()
            near[:, ci] = _under(env, layers, near_mask, pts[..., 0], pts[..., 1], False).any(dim=-1)
        return stm.blocker_contact(f_xy, near, crash_force_n)

    return _cached(env, ("blocker_contact", float(crash_force_n)), compute)


def crash_now(env, crash_force_n: float) -> torch.Tensor:
    """``(N,)`` bool: any non-foot body in blocker contact this physics step (the parkour term's crash flag)."""
    return blocker_contact_bodies(env, crash_force_n).any(dim=-1)


def penalty_site_blocker_contact(env, crash_force_n: float) -> torch.Tensor:
    """The number of non-foot bodies in blocker contact this step (``(N,)`` float)."""
    return blocker_contact_bodies(env, crash_force_n).sum(dim=-1).float()


# ============================================================================ termination
def terminate_site_impact(env, ang_rate_limit: float, asset_cfg=None) -> torch.Tensor:
    """``|root_ang_vel_b[:, :2]| > ang_rate_limit`` (rad/s): a hard pitch / roll impact."""
    asset = env.scene[_knobs().ROBOT if asset_cfg is None else asset_cfg.name]
    return stm.impact(asset.data.root_ang_vel_b[:, :2], ang_rate_limit)


# ============================================================================ blocked-path slack
def blocked_now(env) -> torch.Tensor:
    """``(N,)`` bool: a blocker cell among the probes beyond the leg envelope along the TRUE planar command
    (and ``|c_xy| >= 0.05``). All False without site layers. Cached per physics step."""
    def compute():
        layers = _sr.site_layers(env)
        if layers is None:
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        robot = env.scene[_knobs().ROBOT]
        cmd = env.command_manager.get_command(SLACK_COMMAND)
        pts, active = stm.blocked_probe_points(robot.data.root_pos_w[:, :2], robot.data.heading_w, cmd[:, :2])
        kinds = _under(env, layers, layers.kind, pts[..., 0], pts[..., 1], _sr.KIND_GROUND)
        return stm.blocked_from_kinds(kinds, active)

    return _cached(env, "blocked", compute)


def effective_command(env) -> torch.Tensor:
    """``c_eff``: the slack command's planar cols zeroed on blocked rows, every other value the command's own
    (``torch.where`` copies them exactly). Cached per physics step."""
    def compute():
        cmd = env.command_manager.get_command(SLACK_COMMAND)
        blocked = blocked_now(env)
        planar = torch.where(blocked[:, None], torch.zeros_like(cmd[:, :2]), cmd[:, :2])
        return torch.cat((planar, cmd[:, 2:]), dim=1)

    return _cached(env, "c_eff", compute)


class _SlackCommands:
    """``command_manager`` view: ``get_command(SLACK_COMMAND)`` -> :func:`effective_command`; all else delegated."""

    __slots__ = ("_env",)

    def __init__(self, env):
        object.__setattr__(self, "_env", env)

    def get_command(self, name: str):
        if name == SLACK_COMMAND:
            return effective_command(self._env)
        return self._env.command_manager.get_command(name)

    def __getattr__(self, name):
        return getattr(self._env.command_manager, name)


class _SlackEnv:
    """Attribute-delegating view of the env whose command manager is :class:`_SlackCommands` (reads and writes
    of any other attribute go to the real env)."""

    __slots__ = ("_env", "command_manager")

    def __init__(self, env):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "command_manager", _SlackCommands(env))

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)


#: Resolved originals by ``module:name`` (lazy; the CPU tests inject stand-ins here).
_ORIGINALS: dict = {}


def _original(spec: str):
    func = _ORIGINALS.get(spec)
    if func is None:
        mod, _, name = spec.partition(":")
        func = getattr(importlib.import_module(mod), name)
        _ORIGINALS[spec] = func
    return func


class _Unset:
    """Sentinel default: the twin does not pass the argument, so the original applies its own default."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<original default>"


_UNSET = _Unset()


def _call(twin: str, env, **kwargs):
    kw = {k: v for k, v in kwargs.items() if v is not _UNSET}
    return _original(_TWIN_ORIGINAL[twin])(_SlackEnv(env), **kw)


# -- function twins: each one's parameter list is its original's, written out (names, order, literal defaults).
def track_lin_vel_xy_exp_slack(env, std, command_name, asset_cfg=_UNSET):
    """Slack twin of IsaacLab ``track_lin_vel_xy_exp`` (target 0 on blocked rows: standing pays the full exp)."""
    return _call("track_lin_vel_xy_exp_slack", env, std=std, command_name=command_name, asset_cfg=asset_cfg)


def penalty_tracking_error_l1_slack(env, command_name="base_velocity", asset_cfg=_UNSET):
    """Slack twin of ``penalty_tracking_error_l1`` (``|0 - v_xy|`` on blocked rows)."""
    return _call("penalty_tracking_error_l1_slack", env, command_name=command_name, asset_cfg=asset_cfg)


def penalty_cross_command_vel_l2_slack(env, command_name, asset_cfg=_UNSET, min_cmd_norm=0.12):
    """Slack twin of ``penalty_cross_command_vel_l2`` (gated off on blocked rows)."""
    return _call("penalty_cross_command_vel_l2_slack", env, command_name=command_name, asset_cfg=asset_cfg,
                 min_cmd_norm=min_cmd_norm)


def reward_forward_progress_along_command_slack(env, command_name, asset_cfg, min_cmd_norm=0.12,
                                                max_speed_scale=2.0):
    """Slack twin of ``reward_forward_progress_along_command`` (no income for approaching a blocker)."""
    return _call("reward_forward_progress_along_command_slack", env, command_name=command_name,
                 asset_cfg=asset_cfg, min_cmd_norm=min_cmd_norm, max_speed_scale=max_speed_scale)


def reward_feet_air_time_positive_slack(env, command_name, sensor_cfg, threshold):
    """Slack twin of ``reward_feet_air_time_positive`` (no income for stepping in place at a blocker)."""
    return _call("reward_feet_air_time_positive_slack", env, command_name=command_name, sensor_cfg=sensor_cfg,
                 threshold=threshold)


def penalty_excess_feet_in_contact_forward_slack(env, command_name, sensor_cfg, max_feet_on_ground,
                                                 contact_force_threshold=0.1, min_forward_speed_cmd=0.12):
    """Slack twin of ``penalty_excess_feet_in_contact_forward`` (a six-foot stance at a blocker is free)."""
    return _call("penalty_excess_feet_in_contact_forward_slack", env, command_name=command_name,
                 sensor_cfg=sensor_cfg, max_feet_on_ground=max_feet_on_ground,
                 contact_force_threshold=contact_force_threshold, min_forward_speed_cmd=min_forward_speed_cmd)


def reward_tracking_command_vel_on_obstacle_slack(env, parkour_name, asset_cfg=_UNSET, command_name="base_velocity"):
    """Slack twin of the omni ``reward_tracking_command_vel_on_obstacle``."""
    return _call("reward_tracking_command_vel_on_obstacle_slack", env, parkour_name=parkour_name,
                 asset_cfg=asset_cfg, command_name=command_name)


def reward_obstacle_clearance_omni_slack(env, parkour_name, sensor_cfg, asset_cfg=_UNSET,
                                         command_name="base_velocity", min_goal_progress=0.15,
                                         min_forward_speed=0.25, min_forward_speed_cmd=0.12,
                                         max_tilt_gravity_xy_sq=0.02):
    """Slack twin of the omni ``reward_obstacle_clearance_omni``."""
    return _call("reward_obstacle_clearance_omni_slack", env, parkour_name=parkour_name, sensor_cfg=sensor_cfg,
                 asset_cfg=asset_cfg, command_name=command_name, min_goal_progress=min_goal_progress,
                 min_forward_speed=min_forward_speed, min_forward_speed_cmd=min_forward_speed_cmd,
                 max_tilt_gravity_xy_sq=max_tilt_gravity_xy_sq)


#: The function twins by name (``site_task_knobs.SLACK_SWAP``'s twin names, minus the two classes).
FUNC_TWINS = {
    f.__name__: f for f in (
        track_lin_vel_xy_exp_slack, penalty_tracking_error_l1_slack, penalty_cross_command_vel_l2_slack,
        reward_forward_progress_along_command_slack, reward_feet_air_time_positive_slack,
        penalty_excess_feet_in_contact_forward_slack, reward_tracking_command_vel_on_obstacle_slack,
        reward_obstacle_clearance_omni_slack,
    )
}
#: The class twins (built on first access from their originals).
CLASS_TWINS = ("RewardStrideLengthSlack", "PenaltyFootIdleWhenForwardSlack")


def make_slack_class(base: type, name: str) -> type:
    """A subclass of the class term ``base`` whose ``__call__`` runs ``base.__call__`` on the :class:`_SlackEnv`
    view (same signature, ``__signature__``); ``__init__`` / ``reset`` inherited (real env). Module and name are
    THIS module's and ``name``, so the cfg dump shows ``...site_rewards:<name>``."""
    base_call = base.__call__

    def __call__(self, env, *args, **kwargs):
        return base_call(self, _SlackEnv(env), *args, **kwargs)

    __call__.__signature__ = inspect.signature(base_call)
    __call__.__qualname__ = f"{name}.__call__"
    return type(name, (base,), {
        "__call__": __call__,
        "__module__": __name__,
        "__qualname__": name,
        "__doc__": f"Slack twin of ``{base.__module__}:{base.__name__}`` (DESIGN §7.4).",
    })


def __getattr__(name: str):
    """The class twins, built on first access (their bases import isaaclab) and cached as module attributes."""
    if name in CLASS_TWINS:
        cls = make_slack_class(_original(_TWIN_ORIGINAL[name]), name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
