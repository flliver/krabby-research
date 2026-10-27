# SPDX-License-Identifier: BSD-3-Clause
"""The SEN0581 x4 camera rig's pure-Python spec (campaign 2026-10-26_sen0581_cameras, PLAN steps 2-3; DEFAULT OFF).

Nothing here imports Isaac or torch, so the CPU unit tests path-load it (the way they load ``omni_student_spec``).
Every number mirrors ``experiments/2026-10-26_sen0581_cameras/cameras_s81.yaml`` (version :data:`SPEC_VERSION`); a
unit test pins the two equal, so an edit to one without the other fails loudly.

What lives here, each used by exactly one Isaac-side module:

1. **The sensor constants** (D3-D7): the 100 x 100 grid and the two FOVs (datasheet 70 x 60, measured 66.6 x 66.6)
   at :data:`FOCAL_LENGTH`, the 3.4 m radial cast with clipping ``none`` (misses come back ``inf``), the near / far
   gates, UNIT=0 quantisation, the per-episode noise / mixed-pixel / dropout ranges, the timing ranges (fps,
   phase, latency, frame drop) and the extrinsic jitter. ``mdp/omni_s81_camera.py`` (the phased sensor),
   ``mdp/omni_s81_depth.py`` (the sensor-model term and the extrinsic event) read them.
2. **The candidate registry and the rigs**: S0-S4 (side mounts, +y = hardware RIGHT given; hwleft = mirror
   ``y -> -y, yaw -> -yaw``), E1 / E2 (end mounts), the C0 control, and the 8 rigs ``R_<S>_<E>`` (S1-S4 x E1/E2).
   Poses are LENS points in the sim body frame (hardware labels are rotated 180 deg yaw in ``crab.usda``: hardware
   front = sim -x, hardware left = sim -y; the yaml ``frames`` block). The ROS-convention rotation is composed by
   ``omni_student_spec.camera_quat`` (``q_z(yaw) (x) q_fwd(pitch)``), never typed in, and
   :func:`check_s81_scene_cameras` re-derives the three body-frame camera axes from it (<= :data:`AXIS_TOL`).
   The MIXED student rig ``M_ZED_S2_E1`` (:data:`MIXED_RIGS`, yaml ``mixed_rigs``, spec ``s81-v2``) keeps the v0
   ZED front camera and adds three SEN0581: the S2 side pair rotated 180 deg about z (:func:`rotated_side_pose`)
   and E1 on the sim -x end (:func:`mixed_rig_cameras`).
3. **The ray targets**: ground + ``chassis/body`` + the 24 leg LINK prims (Hip / Femur / Tibia / Footpad per leg).
   One ``RaycastTargetCfg`` per link prim, because the link Mesh / Cube prims ARE the rigid bodies (identity
   mesh-to-body offset); never ``{ENV_REGEX_NS}/Robot`` (merged at the spawn pose and tracked through the
   articulation root: frozen legs) and never a child mesh (IsaacLab 0.54.4 composes a non-identity mesh offset in
   the wrong frame and order; research/FACTS.md simsensor K1 / M1). CamShaft cubes are excluded.
4. **The knobs** (:data:`CAMERA_RIG_VAR` and the ``KRABBY_OMNI_S81_*`` family), re-exported by ``omni_knobs`` so the
   campaign driver's knob whitelist names them. Read ONLY in the student env cfgs' ``__post_init__``
   (``crab_hex_omni_env_cfg._apply_student_sensors``), set in the LAUNCH env before Kit starts (memory:
   eval-process-state-sensitivity). Unset / ``v0`` -> the v0 path runs unchanged, and every ``KRABBY_OMNI_S81_*``
   knob is REFUSED (a recipe that says something it does not run).
5. **The tripwire** :func:`check_s81_scene_cameras` (pose, axes, grid, apertures, cast length, clipping, targets,
   prim, data types, timing ranges; the v0 camera attrs must be gone). It RAISES, from the student env cfg's
   ``__post_init__`` only -- the same rule as ``omni_student_spec.check_scene_cameras`` (an import-time raise in a
   scene class body would be an outage of every task).

Camera order (every K-indexed tensor, scene attr and observation group): :data:`CAMERA_ROLES` =
``side_hwleft, side_hwright, end_hwfront, end_hwrear`` (cameras_s81.yaml ``rigs``); a mixed rig: the v0
``depth_front`` then :data:`MIXED_ROLES` = ``s81_left, s81_right, s81_rear`` (cameras_s81.yaml ``mixed_rigs``).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

#: cameras_s81.yaml ``version``.
SPEC_VERSION = "s81-v2"

_STUDENT_SPEC_PY = Path(__file__).resolve().parent / "omni_student_spec.py"
_STUDENT_SPEC_NAME = "crab_hex_omni_student_spec_for_s81"


def _student_spec():
    """``omni_student_spec.py`` (pure), by path -- the same object for every loader of this module.

    Path-loaded (not package-imported) so this module stays loadable by the CPU tests without the
    ``parkour_tasks`` package chain (which reaches isaaclab).
    """
    mod = sys.modules.get(_STUDENT_SPEC_NAME)
    if mod is None:
        spec = importlib.util.spec_from_file_location(_STUDENT_SPEC_NAME, _STUDENT_SPEC_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_STUDENT_SPEC_NAME] = mod
        spec.loader.exec_module(mod)
    return mod


_ss = _student_spec()
#: The rotation recipe and the axis helpers are omni_student_spec's own (one recipe for both rigs).
camera_quat = _ss.camera_quat
expected_axes = _ss.expected_axes
body_axes = _ss.body_axes
quat_mul = _ss.quat_mul
quat_rotate = _ss.quat_rotate
aperture = _ss.aperture
#: Pinhole focal length; only aperture / focal matters (cameras_s81.yaml ``sensor.focal_length``).
FOCAL_LENGTH = _ss.FOCAL_LENGTH
#: Tripwire tolerance on each body-frame axis component.
AXIS_TOL = _ss.AXIS_TOL
#: The v0 rig's scene attrs and groups -- REMOVED (set to None) when an s81 rig is selected.
V0_CAMERA_ATTRS = _ss.CAMERA_ATTRS
V0_DEPTH_GROUPS = _ss.DEPTH_GROUPS
#: A mixed rig KEEPS the v0 front camera (the ZED 2i) exactly as the v0 path builds it: refreshed every policy step
#: (cameras.yaml v0 ``update.proposal_period_s``), checked by the v0 tripwire restricted to it.
V0_FRONT_NAME = _ss.CAMERA_NAMES[0]
V0_FRONT_ATTR = _ss.CAMERA_ATTRS[0]
V0_FRONT_GROUP = _ss.DEPTH_GROUPS[0]
V0_UPDATE_PERIOD_S = _ss.UPDATE_PERIOD_S
check_v0_scene_cameras = _ss.check_scene_cameras

# ---------------------------------------------------------------------------------------------- sensor
#: Native ray grid (cameras_s81.yaml ``sensor.grid``); BINN 2 -> 50 x 50 is a TERM-side 2x2 binning of the raw cast.
GRID_ROWS = 100
GRID_COLS = 100
#: (h, v) degrees. ``nominal`` = datasheet; ``alt`` = the one measured unit (fx = fy = 76.1 px).
FOVS_DEG = {"nominal": (70.0, 60.0), "alt": (66.6, 66.6)}
#: Radial ray length (m): 2.5 m planar at the 42.2 deg half-diagonal needs 3.38 m. The far GATE and the UNIT=0 2.5 m
#: ceiling are applied in the term (D5), so every far limit can be scored from one cast.
CAST_MAX_DISTANCE_M = 3.4
#: Misses come back ``inf`` (radial) / ``nan`` (planar); the term maps them to invalid.
DEPTH_CLIPPING = "none"
#: The depth annotator (radial). ``distance_to_image_plane`` (planar) is a probe flag only.
DEPTH_DATA_TYPE = "distance_to_camera"
#: Needed by the grazing-angle dropout (the incidence angle comes from the hit normal).
NORMALS_DATA_TYPE = "normals"
#: Per-episode U(lo, hi) near gate (m); below -> invalid.
NEAR_GATE_RANGE_M = (0.15, 0.20)
#: The run's fixed far gate (m), knob ``KRABBY_OMNI_S81_FAR_RUN``; never drawn per episode.
FAR_RUN_DEFAULT_M = 1.5
FAR_RUN_PROBE_VALUES_M = (1.5, 2.0, 2.5)
#: ``depth_norm = clip((d - DEPTH_NORM_FLOOR_M) / (FAR_RUN - DEPTH_NORM_FLOOR_M), 0, 1)`` on valid pixels, else 0.
DEPTH_NORM_FLOOR_M = 0.15
#: Depth-channel value of an invalid pixel (and the validity channel's value there).
INVALID_VALUE = 0.0
#: UNIT=0 quantisation: ``p = round(5.1 sqrt(d_mm))``, ``p in 0..255``, ``d_mm = (p / 5.1)^2``, ``p = 255`` invalid.
QUANT_UNIT = 0
UNIT0_GAIN = 5.1
UNIT0_CODE_MAX = 255
UNIT0_CEILING_M = (UNIT0_CODE_MAX / UNIT0_GAIN) ** 2 / 1000.0   # 2.5 m
#: Per-episode noise draws (GUESS ranges marked in the yaml): multiplicative scale error, additive bias,
#: per-pixel sigma = sigma0 + k d^2.
SCALE_ERR_RANGE = (-0.01, 0.01)
BIAS_RANGE_M = (-0.01, 0.01)
SIGMA0_RANGE_M = (0.003, 0.016)
K_RANGE_PER_M = (0.002, 0.010)
#: Mixed (flying) pixels: a 3x3 depth range above EDGE_JUMP_M marks an edge pixel; each is corrupted with the
#: per-episode probability P_MIX to ``a fg + (1 - a) bg`` (a ~ U(0, 1)), and MIX_INVALID_FRAC of those go invalid.
EDGE_JUMP_M = 0.05
P_MIX_RANGE = (0.3, 1.0)
MIX_INVALID_FRAC = 0.2
#: Per-episode random dropout probability (per pixel per frame), and the grazing-incidence cut (deg).
DROPOUT_RANGE = (0.0, 0.03)
GRAZING_DEG = 78.0
#: Timing (D3): fps per (env, camera) drawn at reset; phase U(0, 1/fps); latency per (env, camera) per episode;
#: frame drop = per-episode probability that a capture is lost (the previous delivered frame repeats).
FPS_RANGE = (10.0, 19.0)
LATENCY_RANGE_S = (0.05, 0.30)
FRAME_DROP_RANGE = (0.0, 0.05)
#: Extrinsic jitter (D7): per axis, independent, per episode, body frame.
POS_JITTER_M = 0.005
ROT_JITTER_DEG = 2.0
#: The per-episode draws of the sensor-model term, by name -> (lo, hi). The term takes an optional ``ranges``
#: override with a subset of these keys (bench results narrow them, PLAN step 6).
EPISODE_RANGES = {
    "scale_err": SCALE_ERR_RANGE,
    "bias_m": BIAS_RANGE_M,
    "sigma0_m": SIGMA0_RANGE_M,
    "k_per_m": K_RANGE_PER_M,
    "p_mix": P_MIX_RANGE,
    "dropout": DROPOUT_RANGE,
    "near_m": NEAR_GATE_RANGE_M,
    "latency_s": LATENCY_RANGE_S,
}

# ---------------------------------------------------------------------------------------------- frames / legs
#: Hardware leg tag (= USD prim name) -> yaw-axis position (sim body x, y) in m (cameras_s81.yaml ``frames.legs``).
LEG_AXES_XY = {
    "FL": (-0.2921, -0.6096), "ML": (0.0, -0.6096), "RL": (0.2921, -0.6096),
    "FR": (-0.2921, 0.6096), "MR": (0.0, 0.6096), "RR": (0.2921, 0.6096),
}
LEG_TAGS = ("FL", "ML", "RL", "FR", "MR", "RR")
LINK_KINDS = ("Hip", "Femur", "Tibia", "Footpad")
#: Which legs sit on which hardware side / end (sim: hwleft = -y, hwright = +y, hwfront = -x, hwrear = +x).
SIDE_LEGS = {"hwleft": ("FL", "ML", "RL"), "hwright": ("FR", "MR", "RR")}
#: NOTE(2026-10-27): the yaml defines ``culled_side`` for the SIDE cameras only (the 3 same-side legs). For an END
#: camera the culled list is the end ROW's two legs (no end camera can see a foot: the feet sit > 60 deg off its
#: axis; the middle legs are behind its lens plane). Used only if the step-5 benchmark asks for culling.
END_LEGS = {"hwfront": ("FL", "FR"), "hwrear": ("RL", "RR")}

# ---------------------------------------------------------------------------------------------- ray targets
GROUND_PRIM = "/World/ground"
CAMERA_PRIM_PATH = "{ENV_REGEX_NS}/Robot/chassis/body"
BODY_PRIM = "{ENV_REGEX_NS}/Robot/chassis/body"
TARGET_MODES = ("full", "culled_side")


def link_prim(tag: str, kind: str) -> str:
    """The link prim of one leg link (the rigid body itself): ``{ENV_REGEX_NS}/Robot/Leg_<tag>/<tag>_<kind>``."""
    if tag not in LEG_TAGS or kind not in LINK_KINDS:
        raise ValueError(f"unknown leg link {tag!r} / {kind!r}")
    return f"{{ENV_REGEX_NS}}/Robot/Leg_{tag}/{tag}_{kind}"


def link_name(prim_expr: str) -> str:
    """``"ground"``, ``"body"`` or ``"<tag>_<kind>"`` for a target prim expression (the first-hit class label)."""
    if prim_expr == GROUND_PRIM:
        return "ground"
    if prim_expr == BODY_PRIM:
        return "body"
    return prim_expr.rsplit("/", 1)[-1]


#: The full list (26): ground, body, then leg-major (``LEG_TAGS`` order) x (Hip, Femur, Tibia, Footpad). The mesh
#: id a ``MultiMeshRayCasterCamera`` reports (``update_mesh_ids``) is the index into THE CAMERA'S OWN list.
FULL_TARGETS = (GROUND_PRIM, BODY_PRIM) + tuple(link_prim(t, k) for t in LEG_TAGS for k in LINK_KINDS)


def role_hw(role: str) -> str:
    """``side_hwleft`` -> ``hwleft`` (the hardware side / end the camera is on)."""
    if role not in CAMERA_ROLES:
        raise ValueError(f"unknown camera role {role!r}; expected one of {CAMERA_ROLES}")
    return role.split("_", 1)[1]


def targets_for(hw: str, mode: str = "full") -> tuple[str, ...]:
    """Ray-target prim exprs for a camera on hardware side / end ``hw`` (``hwleft`` / ``hwright`` / ``hwfront`` /
    ``hwrear``) under ``mode`` (``full``: 26 meshes; ``culled_side``: ground + body + that side's 3 legs x 4 links =
    14 for a side camera, ground + body + that end row's 2 legs x 4 links = 10 for an end camera). Always a
    subsequence of :data:`FULL_TARGETS` (same relative order)."""
    if mode == "full":
        return FULL_TARGETS
    if mode != "culled_side":
        raise ValueError(f"unknown target mode {mode!r}; expected one of {TARGET_MODES}")
    legs = SIDE_LEGS.get(hw) or END_LEGS.get(hw)
    if legs is None:
        raise ValueError(f"unknown hardware side / end {hw!r}")
    return (GROUND_PRIM, BODY_PRIM) + tuple(link_prim(t, k) for t in LEG_TAGS if t in legs for k in LINK_KINDS)


# ---------------------------------------------------------------------------------------------- candidates
#: Side mounts, given on the +y (hardware RIGHT) side: LENS point (sim body x, y, z) at the CPU-optimum angles,
#: toe (deg; turns the axis toward -x), pitch-down (deg). The lens moves ~1 mm across the pitch sweep on the real
#: bracket; the registry keeps it fixed (cameras_s81.yaml ``candidates``).
SIDE_CANDIDATES = {
    "S0": {"lens": (0.146, 0.640, -0.005), "toe_deg": 20.0, "pitch_deg": 70.0},   # CPU reference only
    "S1": {"lens": (0.146, 0.640, -0.134), "toe_deg": 20.0, "pitch_deg": 70.0},
    "S2": {"lens": (0.146, 0.55, -0.184), "toe_deg": 20.0, "pitch_deg": 60.0},
    "S3": {"lens": (0.0, 0.50, -0.184), "toe_deg": 0.0, "pitch_deg": 60.0},
    "S4": {"lens": (0.0, 0.573, -0.264), "toe_deg": 0.0, "pitch_deg": 60.0},
}
#: End mounts: lens per end (hwrear = +x face, hwfront = -x face), pitch-down (deg).
END_CANDIDATES = {
    "E1": {"lens_hwrear": (0.381, 0.0, -0.133), "lens_hwfront": (-0.381, 0.0, -0.133), "pitch_deg": 60.0},
    "E2": {"lens_hwrear": (0.381, 0.0, 0.124), "lens_hwfront": (-0.381, 0.0, 0.124), "pitch_deg": 60.0},
}
#: The C0 control (cameras_s81.yaml ``rigs.control``): v0-like outward poses moved off the mid hip plate.
C0_SIDE = {"lens": (0.146, 0.645, 0.10), "toe_deg": 0.0, "pitch_deg": 54.0}
C0_END = {"lens_hwrear": END_CANDIDATES["E2"]["lens_hwrear"], "lens_hwfront": END_CANDIDATES["E2"]["lens_hwfront"],
          "pitch_deg": 55.0}
SWEEP_TOE_DEG = (0.0, 10.0, 20.0, 30.0)
SWEEP_PITCH_DEG = (40.0, 50.0, 60.0, 70.0, 80.0)

#: The K order of every rig (cameras_s81.yaml ``rigs``).
CAMERA_ROLES = ("side_hwleft", "side_hwright", "end_hwfront", "end_hwrear")
#: Scene attr / observation group per role (the v0 ones are removed when an s81 rig is selected).
CAMERA_ATTRS = tuple(f"depth_camera_{r}" for r in CAMERA_ROLES)
DEPTH_GROUPS = tuple(f"depth_{r}" for r in CAMERA_ROLES)
#: The default rig (the Task 4 v0 cameras, bitwise unchanged).
V0_RIG = "v0"
SIDE_RIG_MOUNTS = ("S1", "S2", "S3", "S4")
END_RIG_MOUNTS = ("E1", "E2")
RIGS = tuple(f"R_{s}_{e}" for s in SIDE_RIG_MOUNTS for e in END_RIG_MOUNTS) + ("C0",)
#: Student rigs that KEEP the v0 front camera (the ZED 2i) and replace v0 left / right / rear with SEN0581 cameras
#: (experiments/2026-10-27_s81_student/DESIGN.md). ``M_ZED_S2_E1``: the S2 side pair rotated 180 deg about z + E1 on
#: the sim -x end.
MIXED_RIGS = ("M_ZED_S2_E1",)
RIG_CHOICES = (V0_RIG,) + RIGS + MIXED_RIGS
#: A mixed rig's SEN0581 roles in K order (after the ZED). Named in the sim body frame with v0's convention
#: (``omni_student_spec._CAMERAS``: left = +y, right = -y, rear = -x), NOT the campaign's hardware labels.
MIXED_ROLES = ("s81_left", "s81_right", "s81_rear")
MIXED_CAMERA_ATTRS = tuple(f"depth_camera_{r}" for r in MIXED_ROLES)
MIXED_DEPTH_GROUPS = tuple(f"depth_{r}" for r in MIXED_ROLES)
#: Mixed role -> (mount kind, sim side / end, hardware label). The sim side is v0's word for it; the hardware label
#: (the campaign's, what :func:`targets_for` culls by) is the opposite word on the sides: s81_left sits on +y =
#: hwright, s81_rear on -x = hwfront.
MIXED_ROLE_MOUNTS = {
    "s81_left": ("side", "+y", "hwright"),
    "s81_right": ("side", "-y", "hwleft"),
    "s81_rear": ("end", "-x", "hwfront"),
}
#: Sim side -> the hardware side whose S pose lands there after the 180 deg turn about z.
_ROTATED_SOURCE_HW = {"+y": "hwleft", "-y": "hwright"}
#: Channels of every s81 image (``depth_norm``, ``valid``).
S81_CHANNELS = 2


def side_yaw(hw: str, toe_deg: float) -> float:
    """cameras_s81.yaml ``side_yaw_rule``: hwright (+y) ``90 + toe``; hwleft (-y) ``-(90 + toe)``."""
    if hw == "hwright":
        return 90.0 + float(toe_deg)
    if hw == "hwleft":
        return -(90.0 + float(toe_deg))
    raise ValueError(f"side yaw: {hw!r} is not a side (hwleft / hwright)")


def end_yaw(hw: str) -> float:
    """cameras_s81.yaml ``end_yaw_rule``: hwrear (+x face) 0; hwfront (-x face) 180."""
    if hw == "hwrear":
        return 0.0
    if hw == "hwfront":
        return 180.0
    raise ValueError(f"end yaw: {hw!r} is not an end (hwfront / hwrear)")


def side_pose(candidate: str, hw: str, *, toe_deg: float | None = None, pitch_deg: float | None = None) -> dict:
    """``{"lens", "yaw_deg", "pitch_down_deg", "toe_deg"}`` of a side candidate (``S0``-``S4`` or ``C0``) on ``hw``.

    ``toe_deg`` / ``pitch_deg`` override the nominal angles (the sweeps); the lens point stays put.
    """
    c = C0_SIDE if candidate == "C0" else SIDE_CANDIDATES.get(candidate)
    if c is None:
        raise ValueError(f"unknown side candidate {candidate!r}; expected one of {tuple(SIDE_CANDIDATES)} or 'C0'")
    toe = float(c["toe_deg"] if toe_deg is None else toe_deg)
    pitch = float(c["pitch_deg"] if pitch_deg is None else pitch_deg)
    x, y, z = c["lens"]
    lens = (float(x), float(y), float(z)) if hw == "hwright" else (float(x), -float(y), float(z))
    return {"lens": lens, "yaw_deg": side_yaw(hw, toe), "pitch_down_deg": pitch, "toe_deg": toe}


def end_pose(candidate: str, hw: str, *, pitch_deg: float | None = None) -> dict:
    """``{"lens", "yaw_deg", "pitch_down_deg", "toe_deg"}`` of an end candidate (``E1`` / ``E2`` or ``C0``) on ``hw``."""
    c = C0_END if candidate == "C0" else END_CANDIDATES.get(candidate)
    if c is None:
        raise ValueError(f"unknown end candidate {candidate!r}; expected one of {tuple(END_CANDIDATES)} or 'C0'")
    pitch = float(c["pitch_deg"] if pitch_deg is None else pitch_deg)
    lens = tuple(float(v) for v in c[f"lens_{hw}"]) if hw in ("hwrear", "hwfront") else None
    if lens is None:
        raise ValueError(f"end pose: {hw!r} is not an end (hwfront / hwrear)")
    return {"lens": lens, "yaw_deg": end_yaw(hw), "pitch_down_deg": pitch, "toe_deg": 0.0}


def wrap_yaw(yaw_deg: float) -> float:
    """``yaw_deg`` wrapped into (-180, 180] (``180`` stays, ``-180`` becomes ``180``)."""
    y = math.fmod(float(yaw_deg), 360.0)
    if y <= -180.0:
        y += 360.0
    elif y > 180.0:
        y -= 360.0
    return y + 0.0          # -0.0 -> 0.0


def rotated_side_pose(candidate: str, sim_side: str) -> dict:
    """A side candidate turned 180 deg about body z so that it lands on ``sim_side`` (``"+y"`` / ``"-y"``).

    The mixed rig's side mount: the candidate's pose on the OTHER side (``+y`` comes from hwleft = -y), rotated
    ``(x, y, z) -> (-x, -y, z)``, ``yaw -> wrap(yaw + 180)``: S2 moves to the gap away from the ZED end (x = +0.146
    -> -0.146) and its toe turns the axis toward +x. Same keys as :func:`side_pose` (``toe_deg`` the candidate's;
    the yaw is ``+-(90 - toe)``, not :func:`side_yaw`'s rule).
    """
    src_hw = _ROTATED_SOURCE_HW.get(sim_side)
    if src_hw is None:
        raise ValueError(f"rotated side pose: sim side {sim_side!r} is not '+y' / '-y'")
    p = side_pose(candidate, src_hw)
    x, y, z = p["lens"]
    return {"lens": (-x + 0.0, -y + 0.0, z), "yaw_deg": wrap_yaw(p["yaw_deg"] + 180.0),
            "pitch_down_deg": p["pitch_down_deg"], "toe_deg": p["toe_deg"]}


def camera_spec(lens, yaw_deg: float, pitch_down_deg: float, *, fov="nominal", grid=(GRID_ROWS, GRID_COLS)) -> dict:
    """Everything a camera cfg needs from a pose: ``pos`` (= lens), the composed ROS ``rot``, apertures, grid.

    ``fov`` is a :data:`FOVS_DEG` key or an explicit ``(h, v)`` in degrees; ``grid`` is ``(rows, cols)``.
    """
    hfov, vfov = FOVS_DEG[fov] if isinstance(fov, str) else (float(fov[0]), float(fov[1]))
    rows, cols = (int(grid), int(grid)) if isinstance(grid, (int, float)) else (int(grid[0]), int(grid[1]))
    return {
        "pos": tuple(float(v) for v in lens),
        "yaw_deg": float(yaw_deg),
        "pitch_down_deg": float(pitch_down_deg),
        "rot": camera_quat(float(yaw_deg), float(pitch_down_deg)),
        "hfov_deg": float(hfov),
        "vfov_deg": float(vfov),
        "horizontal_aperture": aperture(hfov),
        "vertical_aperture": aperture(vfov),
        "height": rows,
        "width": cols,
    }


def rig_mounts(rig: str) -> tuple[str, str]:
    """``(side candidate, end candidate)`` of a rig: ``R_S2_E1`` -> ``("S2", "E1")``; ``C0`` -> ``("C0", "C0")``."""
    if rig == "C0":
        return ("C0", "C0")
    if rig not in RIGS:
        raise ValueError(f"unknown s81 rig {rig!r}; expected one of {RIGS}")
    _r, s, e = rig.split("_")
    return (s, e)


def rig_cameras(rig: str, *, fov="nominal", targets: str = "full") -> dict:
    """``role -> spec`` for the four cameras of ``rig`` in :data:`CAMERA_ROLES` order.

    Each spec is :func:`camera_spec`'s dict plus ``role``, ``hw``, ``candidate``, ``attr``, ``group`` and
    ``targets`` (the prim exprs, :func:`targets_for`).
    """
    side, end = rig_mounts(rig)
    out = {}
    for role, attr, group in zip(CAMERA_ROLES, CAMERA_ATTRS, DEPTH_GROUPS):
        hw = role_hw(role)
        pose = side_pose(side, hw) if role.startswith("side_") else end_pose(end, hw)
        spec = camera_spec(pose["lens"], pose["yaw_deg"], pose["pitch_down_deg"], fov=fov)
        spec.update(role=role, hw=hw, candidate=side if role.startswith("side_") else end, attr=attr, group=group,
                    toe_deg=pose["toe_deg"], targets=targets_for(hw, targets))
        out[role] = spec
    return out


def mixed_rig_mounts(rig: str) -> tuple[str, str]:
    """``(side candidate, end candidate)`` of a mixed rig: ``M_ZED_S2_E1`` -> ``("S2", "E1")``."""
    if rig not in MIXED_RIGS:
        raise ValueError(f"unknown mixed rig {rig!r}; expected one of {MIXED_RIGS}")
    _m, _zed, s, e = rig.split("_")
    return (s, e)


def mixed_rig_cameras(rig: str, *, fov="nominal", targets: str = "full") -> dict:
    """``role -> spec`` for the three SEN0581 cameras of a mixed rig, in :data:`MIXED_ROLES` order (the ZED is v0's).

    Same keys as :func:`rig_cameras` entries; ``hw`` is the hardware label (:data:`MIXED_ROLE_MOUNTS`; what
    :func:`targets_for` culls by), ``candidate`` the registry candidate (the sides are :func:`rotated_side_pose`).
    """
    side, end = mixed_rig_mounts(rig)
    out = {}
    for role, attr, group in zip(MIXED_ROLES, MIXED_CAMERA_ATTRS, MIXED_DEPTH_GROUPS):
        kind, sim_side, hw = MIXED_ROLE_MOUNTS[role]
        pose = rotated_side_pose(side, sim_side) if kind == "side" else end_pose(end, hw)
        spec = camera_spec(pose["lens"], pose["yaw_deg"], pose["pitch_down_deg"], fov=fov)
        spec.update(role=role, hw=hw, candidate=side if kind == "side" else end, attr=attr, group=group,
                    toe_deg=pose["toe_deg"], targets=targets_for(hw, targets))
        out[role] = spec
    return out


def candidate_cameras(*, fov="nominal") -> dict:
    """``"<candidate>_<hw>" -> spec`` for every candidate at its nominal angles (S0-S4 x both sides, E1 / E2 x both
    ends, C0's four): the step-5 per-candidate check and the step-8 probe start from this."""
    out = {}
    for cand in tuple(SIDE_CANDIDATES) + ("C0",):
        for hw in ("hwleft", "hwright"):
            p = side_pose(cand, hw)
            out[f"{cand}_{hw}"] = dict(camera_spec(p["lens"], p["yaw_deg"], p["pitch_down_deg"], fov=fov),
                                       candidate=cand, hw=hw, toe_deg=p["toe_deg"])
    for cand in tuple(END_CANDIDATES) + ("C0",):
        for hw in ("hwfront", "hwrear"):
            p = end_pose(cand, hw)
            key = f"{cand}e_{hw}" if cand == "C0" else f"{cand}_{hw}"
            out[key] = dict(camera_spec(p["lens"], p["yaw_deg"], p["pitch_down_deg"], fov=fov),
                            candidate=cand, hw=hw, toe_deg=0.0)
    return out


# ---------------------------------------------------------------------------------------------- knobs
CAMERA_RIG_VAR = "KRABBY_OMNI_CAMERA_RIG"
#: The run's far gate (m), in (NEAR_GATE_RANGE_M[1], UNIT0_CEILING_M]. Default :data:`FAR_RUN_DEFAULT_M`.
S81_FAR_RUN_VAR = "KRABBY_OMNI_S81_FAR_RUN"
#: ``1`` (100 x 100, default) or ``2`` (term-side 2x2 binning of the raw cast -> 50 x 50).
S81_BINN_VAR = "KRABBY_OMNI_S81_BINN"
#: ``full`` (26 meshes, default) or ``culled_side`` (:func:`targets_for`).
S81_TARGETS_VAR = "KRABBY_OMNI_S81_TARGETS"
#: ``on`` (default) / ``off``: the D4 corruption stack (off = geometry only: misses and > FAR_RUN invalid).
S81_SENSOR_VAR = "KRABBY_OMNI_S81_SENSOR"
#: ``on`` (default) / ``off``: the D3 latency (off = the newest capture is delivered immediately).
S81_TIMING_VAR = "KRABBY_OMNI_S81_TIMING"
#: ``on`` (default) / ``off``: the grazing-angle dropout (on adds the ``normals`` annotator to every camera).
S81_GRAZING_VAR = "KRABBY_OMNI_S81_GRAZING"
#: ``nominal`` (70 x 60, default) / ``alt`` (66.6 x 66.6).
S81_FOV_VAR = "KRABBY_OMNI_S81_FOV"
#: ``on`` (default) / ``off``: the D7 per-episode extrinsic jitter event.
S81_EXTRINSICS_VAR = "KRABBY_OMNI_S81_EXTRINSICS"
#: Every knob that only means something on an s81 rig (refused under v0).
S81_ONLY_VARS = (S81_FAR_RUN_VAR, S81_BINN_VAR, S81_TARGETS_VAR, S81_SENSOR_VAR, S81_TIMING_VAR, S81_GRAZING_VAR,
                 S81_FOV_VAR, S81_EXTRINSICS_VAR)
CAMERA_VARS = (CAMERA_RIG_VAR,) + S81_ONLY_VARS
_ON_OFF = ("on", "off")


def _blank(raw) -> bool:
    return raw is None or str(raw).strip() == ""


def parse_camera_rig(raw) -> str:
    """``KRABBY_OMNI_CAMERA_RIG``: blank -> ``v0``; else exactly one of :data:`RIG_CHOICES` (case-sensitive)."""
    if _blank(raw):
        return V0_RIG
    val = str(raw).strip()
    if val not in RIG_CHOICES:
        raise ValueError(f"{CAMERA_RIG_VAR}={raw!r}: expected one of {RIG_CHOICES}")
    return val


def parse_far_run(raw) -> float:
    if _blank(raw):
        return FAR_RUN_DEFAULT_M
    val = float(str(raw).strip())
    if not (NEAR_GATE_RANGE_M[1] < val <= UNIT0_CEILING_M + 1e-12):
        raise ValueError(f"{S81_FAR_RUN_VAR}={raw!r}: must lie in ({NEAR_GATE_RANGE_M[1]}, {UNIT0_CEILING_M}] m "
                         "(above the near gate, at most the UNIT=0 ceiling)")
    return val


def parse_binn(raw) -> int:
    if _blank(raw):
        return 1
    val = str(raw).strip()
    if val not in ("1", "2"):
        raise ValueError(f"{S81_BINN_VAR}={raw!r}: expected 1 (100 x 100) or 2 (2x2 binning -> 50 x 50)")
    return int(val)


def parse_targets(raw) -> str:
    if _blank(raw):
        return "full"
    val = str(raw).strip()
    if val not in TARGET_MODES:
        raise ValueError(f"{S81_TARGETS_VAR}={raw!r}: expected one of {TARGET_MODES}")
    return val


def _parse_on_off(raw, var: str) -> bool:
    if _blank(raw):
        return True
    val = str(raw).strip()
    if val not in _ON_OFF:
        raise ValueError(f"{var}={raw!r}: expected 'on' or 'off'")
    return val == "on"


def parse_sensor(raw) -> bool:
    return _parse_on_off(raw, S81_SENSOR_VAR)


def parse_timing(raw) -> bool:
    return _parse_on_off(raw, S81_TIMING_VAR)


def parse_grazing(raw) -> bool:
    return _parse_on_off(raw, S81_GRAZING_VAR)


def parse_extrinsics(raw) -> bool:
    return _parse_on_off(raw, S81_EXTRINSICS_VAR)


def parse_fov(raw) -> str:
    if _blank(raw):
        return "nominal"
    val = str(raw).strip()
    if val not in FOVS_DEG:
        raise ValueError(f"{S81_FOV_VAR}={raw!r}: expected one of {tuple(FOVS_DEG)}")
    return val


#: ``{VAR: parser}`` for the campaign driver's round-trip table (re-exported by ``omni_knobs``).
CAMERA_KNOB_PARSERS = {
    CAMERA_RIG_VAR: parse_camera_rig,
    S81_FAR_RUN_VAR: parse_far_run,
    S81_BINN_VAR: parse_binn,
    S81_TARGETS_VAR: parse_targets,
    S81_SENSOR_VAR: parse_sensor,
    S81_TIMING_VAR: parse_timing,
    S81_GRAZING_VAR: parse_grazing,
    S81_FOV_VAR: parse_fov,
    S81_EXTRINSICS_VAR: parse_extrinsics,
}


def parse_camera_knobs(environ) -> dict:
    """Every camera knob of ``environ``, parsed. Under ``v0`` a set ``KRABBY_OMNI_S81_*`` knob RAISES.

    Returns ``{"rig", "far_run", "binn", "targets", "sensor", "timing", "grazing", "fov", "extrinsics"}`` (the s81
    fields at their defaults under v0, where nothing reads them).
    """
    rig = parse_camera_rig(environ.get(CAMERA_RIG_VAR))
    if rig == V0_RIG:
        stray = [f"{v}={environ[v]!r}" for v in S81_ONLY_VARS if not _blank(environ.get(v))]
        if stray:
            raise ValueError(f"{', '.join(stray)} set while {CAMERA_RIG_VAR} selects the v0 rig: these knobs only "
                             "configure an s81 rig (set the rig, or drop them)")
    return {
        "rig": rig,
        "far_run": parse_far_run(environ.get(S81_FAR_RUN_VAR)),
        "binn": parse_binn(environ.get(S81_BINN_VAR)),
        "targets": parse_targets(environ.get(S81_TARGETS_VAR)),
        "sensor": parse_sensor(environ.get(S81_SENSOR_VAR)),
        "timing": parse_timing(environ.get(S81_TIMING_VAR)),
        "grazing": parse_grazing(environ.get(S81_GRAZING_VAR)),
        "fov": parse_fov(environ.get(S81_FOV_VAR)),
        "extrinsics": parse_extrinsics(environ.get(S81_EXTRINSICS_VAR)),
    }


def student_layout(environ) -> dict:
    """The depth student's camera layout under ``environ``'s knobs -- the one source the student side reads.

    ``{"rig", "depth_groups", "s81_groups", "s81_shape", "camera_knobs"}``, plain types only (dumped into
    ``params/agent.yaml`` and the checkpoint). ``depth_groups`` = the 1-channel 58 x 87 images (v0: all four;
    mixed: the ZED ``depth_front``), ``s81_groups`` = the ``(2, H, W)`` SEN0581 images in K order, ``s81_shape`` =
    ``[2, H, W]`` (100 / BINN) or None, ``camera_knobs`` = :func:`parse_camera_knobs` (all nine values). The four-camera
    probe rigs (``R_*`` / ``C0``) have no student layout and raise.
    """
    knobs = parse_camera_knobs(environ)
    rig = knobs["rig"]
    if rig == V0_RIG:
        return {"rig": rig, "depth_groups": list(V0_DEPTH_GROUPS), "s81_groups": [], "s81_shape": None,
                "camera_knobs": knobs}
    if rig in MIXED_RIGS:
        front = V0_DEPTH_GROUPS[0]
        if front != "depth_front":
            raise ValueError(f"student_layout: the v0 group order changed ({V0_DEPTH_GROUPS}); the ZED is 'depth_front'")
        binn = int(knobs["binn"])
        return {"rig": rig, "depth_groups": [front], "s81_groups": list(MIXED_DEPTH_GROUPS),
                "s81_shape": [S81_CHANNELS, GRID_ROWS // binn, GRID_COLS // binn], "camera_knobs": knobs}
    raise ValueError(f"{CAMERA_RIG_VAR}={rig!r}: a four-SEN0581 probe rig has no depth-student layout (student rigs: "
                     f"{(V0_RIG,) + MIXED_RIGS})")


def refuse_rig_off_student(cfg, environ) -> None:
    """Raise when an s81 rig is selected on an env cfg that has no student cameras (teacher / walk tasks).

    Only the student cfgs' ``_apply_student_sensors`` reads the rig knob, so on any other task it would be silently
    ignored. Called first in ``apply_omni_knobs``, while a student scene still carries its v0 ``depth_camera_front``.
    """
    rig = parse_camera_rig(environ.get(CAMERA_RIG_VAR))
    if rig != V0_RIG and getattr(getattr(cfg, "scene", None), "depth_camera_front", None) is None:
        raise ValueError(f"{CAMERA_RIG_VAR}={rig!r} on {type(cfg).__name__}, which has no student cameras: the rig "
                         "applies to the omni Student / Student-Play tasks only")


def data_types_for(grazing: bool, depth_type: str = DEPTH_DATA_TYPE) -> list[str]:
    """The annotators an s81 camera casts: the depth type, plus ``normals`` when the grazing dropout is on."""
    return [depth_type, NORMALS_DATA_TYPE] if grazing else [depth_type]


# ---------------------------------------------------------------------------------------------- tripwire
def axis_errors(label: str, rot, yaw_deg: float, pitch_down_deg: float) -> list[str]:
    """Every body-frame camera-axis component of ``rot`` that misses ``(yaw, pitch)`` by more than :data:`AXIS_TOL`."""
    want = expected_axes(yaw_deg, pitch_down_deg)
    got = body_axes(tuple(float(v) for v in rot))
    errs = []
    for axis in ("forward", "right", "down"):
        dev = max(abs(a - b) for a, b in zip(got[axis], want[axis]))
        if dev > AXIS_TOL:
            errs.append(f"{label}.{axis}: body {tuple(round(v, 6) for v in got[axis])} != "
                        f"{tuple(round(v, 6) for v in want[axis])} (|d|={dev:.2e} > {AXIS_TOL})")
    return errs


def _target_rows(cam) -> list[tuple]:
    """``(prim_expr, track_mesh_transforms, is_shared)`` per target of a camera cfg (strings = untracked globals)."""
    rows = []
    for t in list(getattr(cam, "mesh_prim_paths", None) or []):
        if isinstance(t, str):
            rows.append((t, False, False))
        else:
            rows.append((getattr(t, "prim_expr", None), bool(getattr(t, "track_mesh_transforms", False)),
                         bool(getattr(t, "is_shared", False))))
    return rows


def expected_target_rows(targets) -> list[tuple]:
    """The ``(prim_expr, track, shared)`` rows the builder must produce: the ground static and unshared-irrelevant
    (``track_mesh_transforms`` False), every robot link tracked and shared."""
    return [(p, False, False) if p == GROUND_PRIM else (p, True, True) for p in targets]


def _camera_errors(label: str, cam, spec: dict, target_prims) -> list[str]:
    """Pose / axes / grid / apertures / cast / clipping / prim / target-row mismatches of one camera cfg."""
    errs = []
    if getattr(cam, "prim_path", None) != CAMERA_PRIM_PATH:
        errs.append(f"{label}: prim_path {getattr(cam, 'prim_path', None)!r} != {CAMERA_PRIM_PATH!r}")
    off = cam.offset
    if getattr(off, "convention", None) != "ros":
        errs.append(f"{label}: offset convention {getattr(off, 'convention', None)!r} != 'ros'")
    pos = tuple(off.pos)
    if len(pos) != 3 or any(abs(float(a) - b) > 1e-9 for a, b in zip(pos, spec["pos"])):
        errs.append(f"{label}: offset pos {pos} != lens {spec['pos']}")
    errs.extend(axis_errors(label, off.rot, spec["yaw_deg"], spec["pitch_down_deg"]))
    pat = cam.pattern_cfg
    if (int(pat.height), int(pat.width)) != (spec["height"], spec["width"]):
        errs.append(f"{label}: ray grid {pat.height}x{pat.width} != {spec['height']}x{spec['width']}")
    for key in ("horizontal_aperture", "vertical_aperture"):
        if abs(float(getattr(pat, key)) - spec[key]) > 1e-9:
            errs.append(f"{label}: {key} {getattr(pat, key)} != {spec[key]}")
    if abs(float(pat.focal_length) - FOCAL_LENGTH) > 1e-12:
        errs.append(f"{label}: focal_length {pat.focal_length} != {FOCAL_LENGTH}")
    if abs(float(cam.max_distance) - CAST_MAX_DISTANCE_M) > 1e-12:
        errs.append(f"{label}: max_distance {cam.max_distance} != {CAST_MAX_DISTANCE_M}")
    if getattr(cam, "depth_clipping_behavior", None) != DEPTH_CLIPPING:
        errs.append(f"{label}: depth_clipping_behavior {getattr(cam, 'depth_clipping_behavior', None)!r} != "
                    f"{DEPTH_CLIPPING!r}")
    got_rows, want_rows = _target_rows(cam), expected_target_rows(target_prims)
    if got_rows != want_rows:
        errs.append(f"{label}: ray targets {got_rows} != {want_rows}")
    return errs


def check_probe_camera(name: str, cam, spec: dict, target_prims) -> None:
    """The probe cameras' tripwire (``omni_s81_rig.add_probe_cameras``): pose, axes, grid, apertures, cast length,
    clipping, prim and target rows of one camera cfg against its :func:`camera_spec`. Raises ``ValueError``."""
    errs = _camera_errors(name, cam, spec, target_prims)
    if errs:
        raise ValueError(f"omni s81 probe camera {name!r} drifted from its spec:\n  " + "\n  ".join(errs))


def check_s81_scene_cameras(scene, rig: str, *, fov="nominal", targets: str = "full", grazing: bool = True,
                            update_mesh_ids: bool = False) -> None:
    """The tripwire: the built scene's four s81 cameras are exactly :func:`rig_cameras` (and the v0 ones are gone).

    Checks per camera: class (a phased multi-mesh camera cfg: ``fps_range`` / ``frame_drop_range`` equal the
    spec), prim path, offset pos (1e-9) and convention ``ros``, the three body-frame axes (<= :data:`AXIS_TOL`),
    the grid, apertures and focal length, the cast length, clipping ``none``, the data types, the target rows and
    ``update_mesh_ids``. Raises ``ValueError`` listing every mismatch.

    A mixed rig (:data:`MIXED_RIGS`): its three cameras (:func:`mixed_rig_cameras`), the same checks; the v0 left /
    right / rear and every four-camera rig attr must be gone. The kept v0 front camera is checked by the v0 tripwire
    (``check_v0_scene_cameras(scene, names=("front",))``, run next to this one by ``apply_s81_rig``), not here.
    """
    if rig in MIXED_RIGS:
        specs = mixed_rig_cameras(rig, fov=fov, targets=targets)
        gone = V0_CAMERA_ATTRS[1:] + CAMERA_ATTRS
    else:
        specs = rig_cameras(rig, fov=fov, targets=targets)
        gone = V0_CAMERA_ATTRS
    errs = []
    for attr in gone:
        if getattr(scene, attr, None) is not None:
            what = "the v0 camera" if attr in V0_CAMERA_ATTRS else "a four-camera rig's camera"
            errs.append(f"scene.{attr} ({what}) is still present under rig {rig!r}")
    want_types = data_types_for(grazing)
    for role, spec in specs.items():
        cam = getattr(scene, spec["attr"], None)
        if cam is None:
            errs.append(f"scene.{spec['attr']} is missing")
            continue
        label = f"{role}"
        if tuple(getattr(cam, "fps_range", ()) or ()) != FPS_RANGE:
            errs.append(f"{label}: fps_range {getattr(cam, 'fps_range', None)!r} != {FPS_RANGE} (not a phased s81 camera?)")
        if tuple(getattr(cam, "frame_drop_range", ()) or ()) != FRAME_DROP_RANGE:
            errs.append(f"{label}: frame_drop_range {getattr(cam, 'frame_drop_range', None)!r} != {FRAME_DROP_RANGE}")
        if not bool(getattr(cam, "capture_on_physics_step", False)):
            errs.append(f"{label}: capture_on_physics_step is off (the rig captures on the physics-step grid)")
        if getattr(cam, "rng_salt", None) != spec["attr"]:
            errs.append(f"{label}: rng_salt {getattr(cam, 'rng_salt', None)!r} != {spec['attr']!r}")
        errs.extend(_camera_errors(label, cam, spec, spec["targets"]))
        if list(cam.data_types) != want_types:
            errs.append(f"{label}: data_types {list(cam.data_types)} != {want_types}")
        if bool(getattr(cam, "update_mesh_ids", False)) != bool(update_mesh_ids):
            errs.append(f"{label}: update_mesh_ids {getattr(cam, 'update_mesh_ids', None)!r} != {update_mesh_ids}")
    if errs:
        raise ValueError(f"omni s81 cameras drifted from omni_camera_s81 (cameras_s81.yaml {SPEC_VERSION}, rig "
                         f"{rig!r}):\n  " + "\n  ".join(errs))
