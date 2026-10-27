# SPDX-License-Identifier: BSD-3-Clause
"""The SEN0581 rig builder (campaign 2026-10-26_sen0581_cameras, PLAN step 2; DEFAULT OFF) -- Isaac side.

Imported LAZILY, only when ``KRABBY_OMNI_CAMERA_RIG`` selects an s81 rig (``crab_hex_omni_env_cfg._apply_student_sensors``)
or by a probe script; the v0 path never imports this module, so nothing about a v0 process changes.

:func:`apply_s81_rig` swaps a built student env cfg from the v0 cameras to an s81 rig:

* scene: the four v0 ``depth_camera_<front|left|right|rear>`` entries are set to None (``InteractiveScene`` skips
  None entries) and the rig's four :class:`~...mdp.omni_s81_camera.PhasedMultiMeshRayCasterCameraCfg` are added as
  ``depth_camera_<role>`` (``omni_camera_s81.CAMERA_ATTRS``, K order side_hwleft, side_hwright, end_hwfront,
  end_hwrear): prim ``{ENV_REGEX_NS}/Robot/chassis/body``, the composed ROS pose, a 100 x 100 pinhole grid,
  ``distance_to_camera`` (+ ``normals`` with the grazing dropout), 3.4 m cast, clipping ``none``, one
  ``RaycastTargetCfg`` per link prim (``update_mesh_ids`` False);
* observations: the four v0 ``depth_<name>`` groups are set to None and four ``depth_<role>`` groups added, each one
  :class:`~...mdp.omni_s81_depth.s81_depth_image` term returning ``(N, 2, H, W)``. The names change on purpose:
  the v0 student step stacks ``depth_front..depth_rear`` as ``(N, 4, 58, 87)``, and an s81 rig must fail loudly
  there (KeyError) rather than feed a 2-channel 100 x 100 image into a 58 x 87 encoder;
* events: ``s81_extrinsics`` (:class:`~...mdp.omni_s81_depth.s81_extrinsic_jitter`, reset mode) unless
  ``KRABBY_OMNI_S81_EXTRINSICS=off``; the v0 rule stands that no OTHER event may name a camera;
* the tripwire ``omni_camera_s81.check_s81_scene_cameras`` replaces the v0 one.

A MIXED rig (``omni_camera_s81.MIXED_RIGS``, ``M_ZED_S2_E1``; experiments/2026-10-27_s81_student/DESIGN.md) differs:

* the v0 ``depth_camera_front`` / ``depth_front`` (the ZED 2i) are KEPT as built, the camera's ``update_period``
  set to the policy step exactly as the v0 path sets it (with the same 0.02 s check); only v0 left / right / rear
  and their groups are set to None;
* three phased s81 cameras + groups are added as ``depth_camera_s81_<left|right|rear>`` / ``depth_s81_<...>``
  (``omni_camera_s81.mixed_rig_cameras``: the S2 pair rotated 180 deg about z, E1 on the sim -x end), the same
  builder, term and knobs as the ``R_*`` rigs;
* the extrinsic event names the three s81 cameras only (never the ZED); no other event may name any camera;
* tripwires: the v0 one on the front camera alone (``check_scene_cameras(scene, names=("front",))``), then the
  s81 one on the three (and the v0 left / right / rear gone).

:func:`add_probe_cameras` adds many candidate cameras to any scene cfg instance (the step-5 smoke, the step-8 probe).
"""

from __future__ import annotations

import os
from dataclasses import MISSING

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCameraCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.utils import configclass

from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as s81
from parkour_tasks.crab_hex_omni_task.mdp.omni_s81_camera import PhasedMultiMeshRayCasterCameraCfg
from parkour_tasks.crab_hex_omni_task.mdp.omni_s81_depth import (
    S81_EXTRINSICS_EVENT,
    s81_depth_image,
    s81_extrinsic_jitter,
)

#: The parent of every camera's ray grid (``isaaclab`` resolves the regex per env).
_TargetCfg = MultiMeshRayCasterCfg.RaycastTargetCfg


@configclass
class S81DepthGroupCfg(ObsGroup):
    """One s81 camera's observation group: the single :class:`s81_depth_image` term (``concatenate_terms`` keeps
    the term's ``(N, 2, H, W)`` shape)."""

    depth_image: ObsTerm = MISSING


def ray_targets(prim_exprs) -> list:
    """``RaycastTargetCfg`` rows: ``/World/ground`` static (``track_mesh_transforms`` False); every robot link prim
    tracked (its own rigid body: identity mesh offset) and shared (one parsed mesh reused by every env)."""
    out = []
    for p in prim_exprs:
        if p == s81.GROUND_PRIM:
            out.append(_TargetCfg(prim_expr=p, track_mesh_transforms=False))
        else:
            if p == "{ENV_REGEX_NS}/Robot" or not (p == s81.BODY_PRIM or "/Robot/Leg_" in p):
                raise ValueError(f"ray target {p!r} is not a link prim (never {{ENV_REGEX_NS}}/Robot or a child mesh: "
                                 "research/FACTS.md simsensor M1)")
            out.append(_TargetCfg(prim_expr=p, track_mesh_transforms=True, is_shared=True))
    return out


def s81_camera_cfg(spec: dict, *, targets, data_types, update_mesh_ids: bool = False, rng_salt: str,
                   phased: bool = True, capture_on_physics_step: bool = True, fps_range=None, frame_drop_range=None):
    """One camera cfg from an ``omni_camera_s81.camera_spec`` dict.

    ``phased`` False builds a plain ``MultiMeshRayCasterCameraCfg`` (``update_period`` 0: refreshed at every read).
    """
    common = dict(
        prim_path=s81.CAMERA_PRIM_PATH,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(pos=tuple(spec["pos"]), rot=tuple(spec["rot"]), convention="ros"),
        data_types=list(data_types),
        depth_clipping_behavior=s81.DEPTH_CLIPPING,
        pattern_cfg=PinholeCameraPatternCfg(
            focal_length=s81.FOCAL_LENGTH,
            horizontal_aperture=spec["horizontal_aperture"],
            vertical_aperture=spec["vertical_aperture"],
            height=spec["height"],
            width=spec["width"],
        ),
        mesh_prim_paths=ray_targets(targets),
        max_distance=s81.CAST_MAX_DISTANCE_M,
        update_mesh_ids=bool(update_mesh_ids),
        update_period=0.0,
        debug_vis=False,
    )
    if not phased:
        return MultiMeshRayCasterCameraCfg(**common)
    return PhasedMultiMeshRayCasterCameraCfg(
        **common,
        fps_range=tuple(s81.FPS_RANGE if fps_range is None else fps_range),
        frame_drop_range=tuple(s81.FRAME_DROP_RANGE if frame_drop_range is None else frame_drop_range),
        capture_on_physics_step=bool(capture_on_physics_step),
        rng_salt=str(rng_salt),
    )


def s81_depth_term(attr: str, *, far_run: float, binn: int, sensor_model: bool, timing: bool, grazing: bool,
                   ranges: dict | None = None) -> ObsTerm:
    """The :class:`s81_depth_image` term on scene camera ``attr``."""
    return ObsTerm(func=s81_depth_image, params={
        "sensor_cfg": SceneEntityCfg(attr), "far_run": float(far_run), "binn": int(binn),
        "sensor_model": bool(sensor_model), "timing": bool(timing), "grazing": bool(grazing),
        "ranges": None if ranges is None else dict(ranges)})


def _check_no_camera_events(events, camera_names) -> None:
    """The v0 rule, extended to the s81 attrs: no event but the s81 extrinsic event may name a camera."""
    if getattr(events, "random_camera_position", None) is not None:
        raise ValueError("omni student (s81 rig): events.random_camera_position is armed (it has a frame bug and a "
                         "shared draw; the s81 rig uses its own extrinsic event, PLAN D7)")
    for name, term in vars(events).items():
        if term is None or name == S81_EXTRINSICS_EVENT:
            continue
        params = getattr(term, "params", None) or {}
        sensor = params.get("sensor_cfg")
        if getattr(sensor, "name", None) in camera_names:
            raise ValueError(f"omni student (s81 rig): event {name!r} targets camera {sensor.name!r}")


def _keep_v0_front(cfg) -> None:
    """A mixed rig's ZED: the v0 ``depth_camera_front`` / ``depth_front`` stay as built, and the camera refreshes
    every policy step exactly as the v0 path sets it (``crab_hex_omni_env_cfg._apply_student_sensors``, step 1)."""
    front = getattr(cfg.scene, s81.V0_FRONT_ATTR, None)
    if front is None or getattr(cfg.observations, s81.V0_FRONT_GROUP, None) is None:
        raise ValueError(f"omni student (mixed s81 rig): scene.{s81.V0_FRONT_ATTR} / observations."
                         f"{s81.V0_FRONT_GROUP} is missing (the mixed rig keeps the v0 ZED camera)")
    period = cfg.sim.dt * cfg.decimation
    if abs(period - s81.V0_UPDATE_PERIOD_S) > 1e-9:
        raise ValueError(f"omni student cameras: the policy step is {period} s, but cameras.yaml v0 specifies "
                         f"{s81.V0_UPDATE_PERIOD_S} s refreshes (re-approve the camera spec first)")
    front.update_period = period


def apply_s81_rig(cfg, environ=None) -> dict:
    """Swap the built student env cfg ``cfg`` to the s81 rig the knobs select (see the module docstring).

    Returns the parsed knob dict (also printed as ``[KNOB] ... consumed`` lines for the training-log grep).
    """
    env = os.environ if environ is None else environ
    knobs = s81.parse_camera_knobs(env)
    rig = knobs["rig"]
    if rig == s81.V0_RIG:
        raise ValueError("apply_s81_rig called for the v0 rig (the caller must leave the v0 path untouched)")
    mixed = rig in s81.MIXED_RIGS
    step = float(cfg.sim.dt) * float(cfg.decimation)
    if not s81.FPS_RANGE[1] * step < 1.0:
        raise ValueError(f"omni s81 rig: fps_max {s81.FPS_RANGE[1]} x policy step {step} s >= 1")
    if mixed:
        _keep_v0_front(cfg)
    camera_names = set(s81.V0_CAMERA_ATTRS) | set(s81.CAMERA_ATTRS) | set(s81.MIXED_CAMERA_ATTRS) | {"depth_camera"}
    _check_no_camera_events(cfg.events, camera_names)
    if mixed:
        cams = s81.mixed_rig_cameras(rig, fov=knobs["fov"], targets=knobs["targets"])
        removed_attrs, removed_groups = s81.V0_CAMERA_ATTRS[1:], s81.V0_DEPTH_GROUPS[1:]
    else:
        cams = s81.rig_cameras(rig, fov=knobs["fov"], targets=knobs["targets"])
        removed_attrs, removed_groups = s81.V0_CAMERA_ATTRS, s81.V0_DEPTH_GROUPS
    data_types = s81.data_types_for(knobs["grazing"])
    for attr in removed_attrs:
        setattr(cfg.scene, attr, None)
    for group in removed_groups:
        setattr(cfg.observations, group, None)
    for role, spec in cams.items():
        setattr(cfg.scene, spec["attr"], s81_camera_cfg(spec, targets=spec["targets"], data_types=data_types,
                                                        update_mesh_ids=False, rng_salt=spec["attr"]))
        setattr(cfg.observations, spec["group"], S81DepthGroupCfg(depth_image=s81_depth_term(
            spec["attr"], far_run=knobs["far_run"], binn=knobs["binn"], sensor_model=knobs["sensor"],
            timing=knobs["timing"], grazing=knobs["grazing"])))
    if knobs["extrinsics"]:
        setattr(cfg.events, S81_EXTRINSICS_EVENT, EventTerm(
            func=s81_extrinsic_jitter, mode="reset",
            params={"sensor_names": tuple(c["attr"] for c in cams.values()), "pos_jitter_m": s81.POS_JITTER_M,
                    "rot_jitter_deg": s81.ROT_JITTER_DEG}))
    if mixed:
        s81.check_v0_scene_cameras(cfg.scene, names=(s81.V0_FRONT_NAME,))
    s81.check_s81_scene_cameras(cfg.scene, rig, fov=knobs["fov"], targets=knobs["targets"],
                                grazing=knobs["grazing"], update_mesh_ids=False)
    for var in s81.CAMERA_VARS:
        raw = env.get(var)
        if raw is not None and str(raw).strip() != "":
            print(f"[KNOB] {var}={str(raw).strip()} consumed", flush=True)
    mounts = ", ".join(([f"{s81.V0_FRONT_NAME}=v0"] if mixed else [])
                       + [f"{r}={c['candidate']}" + (f"@{c['hw']}" if mixed else "") for r, c in cams.items()])
    print(f"[S81] rig {rig}: {mounts}; far_run={knobs['far_run']} binn={knobs['binn']} targets={knobs['targets']} "
          f"sensor={knobs['sensor']} timing={knobs['timing']} grazing={knobs['grazing']} fov={knobs['fov']} "
          f"extrinsics={knobs['extrinsics']}", flush=True)
    return knobs


# ---------------------------------------------------------------------------------------------- probe helper
def _probe_targets(targets, hw):
    if isinstance(targets, str):
        if targets in s81.TARGET_MODES:
            if targets != "full" and hw is None:
                raise ValueError(f"probe target mode {targets!r} needs the camera's hardware side / end")
            return s81.targets_for(hw, targets) if hw is not None else s81.FULL_TARGETS
        raise ValueError(f"unknown probe target mode {targets!r}")
    return tuple(targets)


def add_probe_cameras(scene_cfg, cameras, *, phased: bool = True, capture_on_physics_step: bool = True,
                      fps_range=None, frame_drop_range=None) -> dict:
    """Add many candidate cameras to an existing scene cfg INSTANCE (before ``gym.make``); returns ``name -> cfg``.

    ``cameras``: an iterable of ``(name, lens, yaw_deg, pitch_down_deg, grid, fov, targets, data_types,
    update_mesh_ids)`` (or dicts with those keys, plus an optional ``hw`` for the ``culled_side`` mode):

    * ``name`` -- the scene attribute (must not exist yet), also the camera's RNG salt;
    * ``lens`` -- body-frame lens point (m); ``yaw_deg`` / ``pitch_down_deg`` -- the spec's angles (composed by
      ``omni_student_spec.camera_quat``);
    * ``grid`` -- ``(rows, cols)`` or an int; ``fov`` -- ``"nominal"`` / ``"alt"`` or ``(h, v)`` deg;
    * ``targets`` -- ``"full"``, ``"culled_side"`` (needs ``hw``) or an explicit prim-expr sequence;
    * ``data_types`` -- e.g. ``["distance_to_camera"]`` / ``["distance_to_image_plane"]`` (+ ``"normals"``);
    * ``update_mesh_ids`` -- record the first-hit mesh index (an index into THIS camera's target list).

    ``phased`` False adds plain ``MultiMeshRayCasterCameraCfg`` (cast at every read). Use
    :func:`probe_camera` to build the tuples from the candidate registry.
    """
    out = {}
    for cam in cameras:
        c = dict(cam) if isinstance(cam, dict) else dict(zip(
            ("name", "lens", "yaw_deg", "pitch_down_deg", "grid", "fov", "targets", "data_types", "update_mesh_ids"),
            cam))
        name = str(c["name"])
        if getattr(scene_cfg, name, None) is not None:
            raise ValueError(f"add_probe_cameras: scene attribute {name!r} already exists")
        spec = s81.camera_spec(c["lens"], c["yaw_deg"], c["pitch_down_deg"], fov=c.get("fov", "nominal"),
                               grid=c.get("grid", (s81.GRID_ROWS, s81.GRID_COLS)))
        targets = _probe_targets(c.get("targets", "full"), c.get("hw"))
        cfg = s81_camera_cfg(spec, targets=targets, data_types=c.get("data_types") or [s81.DEPTH_DATA_TYPE],
                             update_mesh_ids=bool(c.get("update_mesh_ids", False)), rng_salt=name, phased=phased,
                             capture_on_physics_step=capture_on_physics_step, fps_range=fps_range,
                             frame_drop_range=frame_drop_range)
        s81.check_probe_camera(name, cfg, spec, targets)
        setattr(scene_cfg, name, cfg)
        out[name] = cfg
    return out


def probe_camera(name: str, candidate: str, hw: str, *, toe_deg=None, pitch_deg=None, grid=None, fov="nominal",
                 targets="full", data_types=None, update_mesh_ids: bool = False) -> dict:
    """A :func:`add_probe_cameras` row from the registry: ``candidate`` S0-S4 / E1 / E2 / C0 on ``hw``."""
    if hw in ("hwleft", "hwright"):
        p = s81.side_pose(candidate, hw, toe_deg=toe_deg, pitch_deg=pitch_deg)
    else:
        if toe_deg not in (None, 0, 0.0):
            raise ValueError("an end camera has no toe angle")
        p = s81.end_pose(candidate, hw, pitch_deg=pitch_deg)
    return {"name": name, "lens": p["lens"], "yaw_deg": p["yaw_deg"], "pitch_down_deg": p["pitch_down_deg"],
            "grid": grid or (s81.GRID_ROWS, s81.GRID_COLS), "fov": fov, "targets": targets, "hw": hw,
            "data_types": list(data_types or [s81.DEPTH_DATA_TYPE]), "update_mesh_ids": bool(update_mesh_ids)}
