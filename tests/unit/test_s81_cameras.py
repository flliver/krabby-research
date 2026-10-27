"""SEN0581 x4 camera rig (campaign 2026-10-26_sen0581_cameras, PLAN step 4): CPU tests, no Isaac, no Kit, no GPU.

What is pinned here, and why each failure would be silent otherwise:

* **spec parity** -- ``experiments/2026-10-26_sen0581_cameras/cameras_s81.yaml`` and ``config/crab_hex/omni_camera_s81.py``
  state the same numbers (an edit to one without the other fails);
* **poses** -- every candidate / rig camera points where the yaml says (the three body-frame axes of the composed
  quaternion against an INDEPENDENT closed form, <= 1e-6), hwleft is the hwright mirror, the toe turns the axis toward
  -x on both sides, the end yaws are 0 / 180, every lens sits > 5 mm outside the body Cube;
* **the plant frame** -- ``assets/crab.usda`` (parsed as text, no pxr): Leg_RR's yaw axis is at +x +y in the body frame, the
  six yaw axes equal the yaml's ``frames.legs``, every ray-target prim exists and is a rigid body, CamShaft is excluded;
* **knobs** -- unset / ``v0`` takes the v0 path, an unknown rig and a stray ``KRABBY_OMNI_S81_*`` under v0 are refused,
  the driver's knob whitelist names every camera knob;
* **the v0 path is untouched** -- AST pins on the env cfg hook, no isaac-side import on the v0 path, zero global-RNG draws;
* **the sensor model** (pure torch) -- near / far / UNIT=0 ceiling gates, the quantisation round trip, the fixed output
  normalisation, mixed pixels only at edges (and at the 3.4 m background fill), noise std, dropout rate, grazing,
  masked 2x2 binning, a stream that does not depend on the parameters, zero global-RNG draws;
* **timing** -- the capture schedule (rate, phase, drop, only due envs cast), the frame ring against a brute-force
  reference (and that an undersized ring would fail it), the term's delivery reconstructed EXACTLY from the capture log
  (age in [L, L + 1/fps + dt], repeats on drops, an all-invalid frame before the first delivery, ring cleared and draws
  refreshed at reset), sensor-off / timing-off modes, the loud failures;
* **the rig builder and the tripwire** -- ``apply_s81_rig`` / ``add_probe_cameras`` / ``check_s81_scene_cameras`` on
  stand-in cfg classes, with every drift edit caught;
* **the mixed student rig** ``M_ZED_S2_E1`` (experiments/2026-10-27_s81_student/DESIGN.md step 1) -- the rotated S2 / E1
  poses equal the probe's ``cams.json`` literals, ``student_layout`` for v0 / mixed / BINN 2 / refused rigs, the v0 ZED
  kept (same object, ``update_period`` 0.02, v0 tripwire on it alone), the three s81 cameras and their event, drifts caught.

The Isaac-side modules (``omni_s81_camera`` / ``omni_s81_depth`` / ``omni_s81_rig``) import ``isaaclab``; this file loads
them by path against minimal stand-ins of the IsaacLab classes they subclass (sensor base clock, ``reset``, ``update``,
lazy ``data``) installed in ``sys.modules`` ONLY while they load. ``isaaclab.utils.math`` is IsaacLab's real file (pure
torch) when the install is found, so the extrinsic-event convention proof is checked against the real conversion; those
tests skip without it. What this CANNOT cover (Isaac smoke, ``scripts/s81_smoke.py``): PhysX views, the warp caster, mesh
transforms.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib.util
import math
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[2]
PARKOUR = REPO / "parkour"
TASKS = PARKOUR / "parkour_tasks/parkour_tasks"
OMNI = TASKS / "crab_hex_omni_task"
CFG = OMNI / "config/crab_hex"
MDP = OMNI / "mdp"
CAMPAIGN = OMNI / "experiments/2026-10-26_sen0581_cameras"
YAML_PATH = CAMPAIGN / "cameras_s81.yaml"
CRAB_USDA = REPO / "assets/crab.usda"
S81_PY = CFG / "omni_camera_s81.py"
RIG_PY = CFG / "omni_s81_rig.py"
KNOBS_PY = CFG / "omni_knobs.py"
ENV_PY = CFG / "crab_hex_omni_env_cfg.py"
MATH_PY = MDP / "omni_s81_math.py"
CAMERA_PY = MDP / "omni_s81_camera.py"
DEPTH_PY = MDP / "omni_s81_depth.py"
TOOLS = OMNI / "experiments/tools"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s81 = _load(S81_PY, "omni_camera_s81__s81_test")
s81m = _load(MATH_PY, "omni_s81_math__s81_test")
SPEC = _load(CFG / "omni_student_spec.py", "omni_student_spec__s81_test")


# =========================================================================================== independent geometry
def _qrot(q, v):
    """Rotate ``v`` by the unit quaternion ``q = (w, x, y, z)``: ``v + 2w (u x v) + 2 u x (u x v)`` (not the module's)."""
    w = q[0]
    u = np.array(q[1:], dtype=float)
    v = np.array(v, dtype=float)
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def closed_form_axes(yaw_deg: float, pitch_deg: float) -> dict:
    """Body-frame ROS camera axes (forward = optical, right = image right, down = image down) for a camera that
    looks along azimuth ``yaw`` (0 = +x, 90 = +y), ``pitch`` below the horizon, roll 0 (landscape)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return {
        "forward": np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)]),
        "right": np.array([math.sin(y), -math.cos(y), 0.0]),
        "down": np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), -math.cos(p)]),
    }


def composed_axes(rot) -> dict:
    return {"forward": _qrot(rot, (0, 0, 1)), "right": _qrot(rot, (1, 0, 0)), "down": _qrot(rot, (0, 1, 0))}


# =========================================================================================== usda (text) parser
_DEF_RE = re.compile(r'^\s*def\s+(?:(\w+)\s+)?"([^"]+)"')
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_usda(path: Path) -> dict:
    """``{prim path: {"type", "header", "lines"}}`` of a flat-brace usda (no pxr in the CPU venv)."""
    prims: dict = {}
    stack: list = []
    pending = None
    started = False
    for line in path.read_text().splitlines():
        s = line.strip()
        m = _DEF_RE.match(line)
        if m:
            started = True
            pending = {"type": m.group(1), "name": m.group(2), "header": [s], "lines": [], "open": s.endswith("(")}
            continue
        if not started:
            continue
        if pending is not None and pending.get("open"):          # inside the ( ... ) metadata of the prim header
            pending["header"].append(s)
            if s.startswith(")"):
                pending["open"] = False
            continue
        if s == "{":
            if pending is None:
                stack.append(None)
            else:
                parent = next((p for p in reversed(stack) if p is not None), "")
                full = f"{parent}/{pending['name']}"
                prims[full] = pending
                stack.append(full)
            pending = None
            continue
        if s == "}":
            if not stack:        # the trailing OmniGraph scope has unbalanced attribute braces; nothing after it is used
                break
            stack.pop()
            continue
        if pending is not None:
            pending["header"].append(s)
        elif stack and stack[-1] is not None:
            prims[stack[-1]]["lines"].append(s)
    return prims


def _attr_floats(prim: dict, attr: str) -> list[float]:
    for ln in prim["lines"]:
        if f" {attr} = " in ln:
            return [float(x) for x in _NUM_RE.findall(ln.split("=", 1)[1])]
    raise KeyError(attr)


@pytest.fixture(scope="module")
def usda():
    return parse_usda(CRAB_USDA)


@pytest.fixture(scope="module")
def yml():
    return yaml.safe_load(YAML_PATH.read_text())


# =========================================================================================== 1. yaml <-> module parity
def test_yaml_parity_sensor_constants(yml):
    assert yml["version"] == s81.SPEC_VERSION
    sen = yml["sensor"]
    assert (sen["grid"]["rows"], sen["grid"]["cols"]) == (s81.GRID_ROWS, s81.GRID_COLS) == (100, 100)
    assert (sen["fov_deg"]["h"], sen["fov_deg"]["v"]) == s81.FOVS_DEG["nominal"]
    assert (sen["fov_alt_deg"]["h"], sen["fov_alt_deg"]["v"]) == s81.FOVS_DEG["alt"]
    assert sen["focal_length"] == s81.FOCAL_LENGTH == SPEC.FOCAL_LENGTH
    assert sen["cast_max_distance_m"] == s81.CAST_MAX_DISTANCE_M
    assert sen["depth_clipping_behavior"] == s81.DEPTH_CLIPPING == "none"
    assert sen["depth_type"] == "radial" and s81.DEPTH_DATA_TYPE == "distance_to_camera"
    assert tuple(sen["near_gate_m"]) == s81.NEAR_GATE_RANGE_M
    assert sen["far_gate_m"]["default"] == s81.FAR_RUN_DEFAULT_M
    assert tuple(sen["far_gate_m"]["probe_values"]) == s81.FAR_RUN_PROBE_VALUES_M
    assert sen["invalid_value"] == s81.INVALID_VALUE
    # quantisation: UNIT 0, p = round(5.1 sqrt(d_mm)), 0..255, 255 invalid
    q = sen["quantisation"]
    assert q["unit"] == s81.QUANT_UNIT == 0
    assert f"{s81.UNIT0_GAIN}" in q["rule"] and f"0..{s81.UNIT0_CODE_MAX}" in q["rule"] and f"p = {s81.UNIT0_CODE_MAX}" in q["rule"]
    assert s81.UNIT0_CEILING_M == pytest.approx(2.5, abs=1e-12)
    # noise / mixed pixels / dropout
    n = sen["noise"]
    assert tuple(n["scale_err"]) == s81.SCALE_ERR_RANGE and tuple(n["bias_m"]) == s81.BIAS_RANGE_M
    assert tuple(n["sigma0_m"]) == s81.SIGMA0_RANGE_M and tuple(n["k_per_m"]) == s81.K_RANGE_PER_M
    mp = sen["mixed_pixels"]
    assert mp["edge_jump_m"] == s81.EDGE_JUMP_M and tuple(mp["p_mix"]) == s81.P_MIX_RANGE
    assert f"{round(s81.MIX_INVALID_FRAC * 100)} %" in mp["rule"]
    dr = sen["dropout"]
    assert tuple(dr["random"]) == s81.DROPOUT_RANGE and dr["grazing_deg"] == s81.GRAZING_DEG
    # timing / extrinsics
    t = sen["timing"]
    assert tuple(t["fps"]) == s81.FPS_RANGE and tuple(t["latency_s"]) == s81.LATENCY_RANGE_S
    assert tuple(t["frame_drop"]) == s81.FRAME_DROP_RANGE
    assert sen["extrinsics"]["pos_jitter_m"] == s81.POS_JITTER_M and sen["extrinsics"]["rot_jitter_deg"] == s81.ROT_JITTER_DEG
    # the term's per-episode draw table is exactly the yaml's ranges
    assert s81.EPISODE_RANGES == {
        "scale_err": tuple(n["scale_err"]), "bias_m": tuple(n["bias_m"]), "sigma0_m": tuple(n["sigma0_m"]),
        "k_per_m": tuple(n["k_per_m"]), "p_mix": tuple(mp["p_mix"]), "dropout": tuple(dr["random"]),
        "near_m": tuple(sen["near_gate_m"]), "latency_s": tuple(t["latency_s"]),
    }


def test_yaml_parity_frames_candidates_rigs_knob(yml):
    assert {k: tuple(v) for k, v in yml["frames"]["legs"].items()} == s81.LEG_AXES_XY
    assert set(s81.LEG_TAGS) == set(s81.LEG_AXES_XY)
    cand = yml["candidates"]
    for name, c in s81.SIDE_CANDIDATES.items():
        y = cand[name]
        assert tuple(y["lens"]) == c["lens"] and float(y["toe_deg"]) == c["toe_deg"] and float(y["pitch_deg"]) == c["pitch_deg"]
    for name, c in s81.END_CANDIDATES.items():
        y = cand[name]
        assert tuple(y["lens_hwrear"]) == c["lens_hwrear"] and tuple(y["lens_hwfront"]) == c["lens_hwfront"]
        assert float(y["pitch_deg"]) == c["pitch_deg"]
    assert tuple(cand["sweeps"]["toe_deg"]) == s81.SWEEP_TOE_DEG and tuple(cand["sweeps"]["pitch_deg"]) == s81.SWEEP_PITCH_DEG
    # the yaw rules in words match the functions
    assert "90 + toe" in cand["side_yaw_rule"] and "-(90 + toe)" in cand["side_yaw_rule"]
    assert "hwrear (+x face): yaw 0" in cand["end_yaw_rule"] and "hwfront (-x face): yaw 180" in cand["end_yaw_rule"]
    # C0 control: "sides (0.146, +-0.645, 0.10) yaw +-90 pitch 54 (toe 0); ends at the E2 lenses, pitch 55"
    ctrl = yml["rigs"]["control"]
    assert "(0.146, +-0.645, 0.10)" in ctrl and "pitch 54" in ctrl and "toe 0" in ctrl and "E2 lenses, pitch 55" in ctrl
    assert s81.C0_SIDE == {"lens": (0.146, 0.645, 0.10), "toe_deg": 0.0, "pitch_deg": 54.0}
    assert s81.C0_END["pitch_deg"] == 55.0 and s81.C0_END["lens_hwrear"] == s81.END_CANDIDATES["E2"]["lens_hwrear"]
    # rigs: K order and the R_<S>_<E> rule
    assert s81.CAMERA_ROLES == ("side_hwleft", "side_hwright", "end_hwfront", "end_hwrear")
    assert "K order: side_hwleft, side_hwright, end_hwfront, end_hwrear" in YAML_PATH.read_text()
    assert s81.RIGS == tuple(f"R_S{s}_E{e}" for s in (1, 2, 3, 4) for e in (1, 2)) + ("C0",)
    # knob
    assert yml["knob"]["name"] == s81.CAMERA_RIG_VAR and yml["knob"]["default"] == s81.V0_RIG
    # ray targets
    full = yml["ray_targets"]["lists"]["full"]
    assert "26 meshes" in full and len(s81.FULL_TARGETS) == 26
    assert "14 meshes" in yml["ray_targets"]["lists"]["culled_side"]
    assert s81.GROUND_PRIM in yml["ray_targets"]["ground"]


def test_far_gate_and_floor_consistency():
    assert s81.NEAR_GATE_RANGE_M[1] < s81.FAR_RUN_DEFAULT_M <= s81.FAR_RUN_PROBE_VALUES_M[-1] <= s81.UNIT0_CEILING_M + 1e-12
    assert s81.DEPTH_NORM_FLOOR_M == s81.NEAR_GATE_RANGE_M[0] == 0.15
    # 2.5 m planar at the half diagonal of the 70 x 60 FOV needs <= the cast length
    h, v = (math.radians(a) / 2 for a in s81.FOVS_DEG["nominal"])
    diag = 2.5 * math.sqrt(1.0 + math.tan(h) ** 2 + math.tan(v) ** 2)
    assert diag <= s81.CAST_MAX_DISTANCE_M + 1e-9


# =========================================================================================== 2. poses
SIDE_CANDS = ("S0", "S1", "S2", "S3", "S4", "C0")
END_CANDS = ("E1", "E2", "C0")


@pytest.mark.parametrize("cand", SIDE_CANDS)
@pytest.mark.parametrize("hw", ("hwleft", "hwright"))
def test_side_pose_axes_mirror_and_toe(cand, hw):
    p = s81.side_pose(cand, hw)
    base = s81.side_pose(cand, "hwright")
    toe, pitch = p["toe_deg"], p["pitch_down_deg"]
    sgn = 1.0 if hw == "hwright" else -1.0
    # yaw rule and the +y / -y lens
    assert p["yaw_deg"] == pytest.approx(sgn * (90.0 + toe))
    assert p["lens"][1] * sgn > 0.0
    assert p["lens"] == (base["lens"][0], sgn * base["lens"][1], base["lens"][2])
    spec = s81.camera_spec(p["lens"], p["yaw_deg"], pitch)
    rot = spec["rot"]
    assert abs(sum(c * c for c in rot) - 1.0) < 1e-12
    got, want = composed_axes(rot), closed_form_axes(p["yaw_deg"], pitch)
    for axis in ("forward", "right", "down"):
        assert np.abs(got[axis] - want[axis]).max() <= 1e-6, (cand, hw, axis, got[axis], want[axis])
    f, r, d = got["forward"], got["right"], got["down"]
    # looks outward on its own side, down by `pitch`, roll 0 (image right axis horizontal, image down axis below)
    assert f[1] * sgn > 0.0
    assert f[2] == pytest.approx(-math.sin(math.radians(pitch)), abs=1e-6)
    assert abs(r[2]) < 1e-6 and d[2] < 0.0
    # toe turns the optical axis toward -x (the far legs) on BOTH sides; toe 0 is straight out
    if toe > 0:
        assert f[0] < -0.05, (cand, hw, f)
        assert f[0] == pytest.approx(math.cos(math.radians(pitch)) * math.cos(math.radians(90.0 + toe)), abs=1e-6)
    else:
        assert abs(f[0]) < 1e-6
    # hwleft is the y-mirror of hwright: forward / down mirror in y, the image right axis keeps its x sign flipped
    if hw == "hwleft":
        rf = composed_axes(s81.camera_spec(base["lens"], base["yaw_deg"], pitch)["rot"])
        assert np.allclose(f, rf["forward"] * np.array([1, -1, 1]), atol=1e-6)
        assert np.allclose(d, rf["down"] * np.array([1, -1, 1]), atol=1e-6)
        assert np.allclose(r, rf["right"] * np.array([-1, 1, 1]), atol=1e-6)


@pytest.mark.parametrize("cand", END_CANDS)
@pytest.mark.parametrize("hw", ("hwfront", "hwrear"))
def test_end_pose_axes_and_yaw(cand, hw):
    p = s81.end_pose(cand, hw)
    face = 1.0 if hw == "hwrear" else -1.0        # hardware rear = sim +x face, hardware front = sim -x face
    assert p["yaw_deg"] == (0.0 if hw == "hwrear" else 180.0)
    assert p["lens"][0] * face > 0.0 and p["lens"][1] == 0.0
    assert abs(p["lens"][0]) == pytest.approx(0.381)
    spec = s81.camera_spec(p["lens"], p["yaw_deg"], p["pitch_down_deg"])
    got, want = composed_axes(spec["rot"]), closed_form_axes(p["yaw_deg"], p["pitch_down_deg"])
    for axis in ("forward", "right", "down"):
        assert np.abs(got[axis] - want[axis]).max() <= 1e-6
    assert got["forward"][0] * face > 0.0 and abs(got["forward"][1]) < 1e-6
    assert got["forward"][2] == pytest.approx(-math.sin(math.radians(p["pitch_down_deg"])), abs=1e-6)
    assert abs(got["right"][2]) < 1e-6 and got["down"][2] < 0.0


def test_pose_helpers_refuse_wrong_arguments():
    with pytest.raises(ValueError):
        s81.side_pose("S9", "hwright")
    with pytest.raises(ValueError):
        s81.side_pose("S1", "hwfront")
    with pytest.raises(ValueError):
        s81.end_pose("E3", "hwrear")
    with pytest.raises(ValueError):
        s81.end_pose("E1", "hwleft")
    with pytest.raises(ValueError):
        s81.side_yaw("hwrear", 0.0)
    with pytest.raises(ValueError):
        s81.end_yaw("hwleft")
    with pytest.raises(ValueError):
        s81.role_hw("front")
    with pytest.raises(ValueError):
        s81.rig_mounts("R_S5_E1")
    assert s81.rig_mounts("R_S3_E2") == ("S3", "E2") and s81.rig_mounts("C0") == ("C0", "C0")


def test_sweep_overrides_move_the_angles_not_the_lens():
    base = s81.side_pose("S2", "hwright")
    for toe in s81.SWEEP_TOE_DEG:
        for pitch in s81.SWEEP_PITCH_DEG:
            p = s81.side_pose("S2", "hwright", toe_deg=toe, pitch_deg=pitch)
            assert p["lens"] == base["lens"] and p["yaw_deg"] == 90.0 + toe and p["pitch_down_deg"] == pitch
            spec = s81.camera_spec(p["lens"], p["yaw_deg"], pitch)
            assert s81.axis_errors("sweep", spec["rot"], p["yaw_deg"], pitch) == []
    assert s81.end_pose("E1", "hwrear", pitch_deg=45.0)["pitch_down_deg"] == 45.0


def test_apertures_recover_the_fovs_and_the_grid_orientation():
    for fov, (h, v) in s81.FOVS_DEG.items():
        spec = s81.camera_spec((0, 0, 0), 0.0, 60.0, fov=fov)
        f = s81.FOCAL_LENGTH
        assert math.degrees(2 * math.atan(spec["horizontal_aperture"] / (2 * f))) == pytest.approx(h, abs=1e-9)
        assert math.degrees(2 * math.atan(spec["vertical_aperture"] / (2 * f))) == pytest.approx(v, abs=1e-9)
        assert (spec["height"], spec["width"]) == (100, 100)
    spec = s81.camera_spec((0, 0, 0), 0.0, 60.0, fov=(50.0, 40.0), grid=(20, 30))
    assert (spec["height"], spec["width"]) == (20, 30) and spec["hfov_deg"] == 50.0


def _outside_margin(lens, half):
    return max(abs(c) - h for c, h in zip(lens, half))


def test_every_lens_is_outside_the_body_cube_by_more_than_5mm(usda):
    sc = _attr_floats(usda["/krabby/chassis/body"], "xformOp:scale")
    half = [s / 2 for s in sc]
    assert half == pytest.approx([0.3556, 0.6096, 0.15875], abs=1e-6)
    cams = s81.candidate_cameras()
    assert len(cams) == 2 * len(SIDE_CANDS) + 2 * len(END_CANDS)
    for name, c in cams.items():
        assert _outside_margin(c["pos"], half) > 0.005, (name, c["pos"], _outside_margin(c["pos"], half))
    # and through the rigs
    for rig in s81.RIGS:
        for role, c in s81.rig_cameras(rig).items():
            assert _outside_margin(c["pos"], half) > 0.005, (rig, role)


def test_rig_cameras_layout():
    assert len(s81.RIGS) == 9 and s81.RIG_CHOICES == ("v0",) + s81.RIGS + s81.MIXED_RIGS
    assert s81.MIXED_RIGS == ("M_ZED_S2_E1",) and not set(s81.MIXED_RIGS) & set(s81.RIGS)
    for rig in s81.RIGS:
        cams = s81.rig_cameras(rig)
        side, end = s81.rig_mounts(rig)
        assert tuple(cams) == s81.CAMERA_ROLES
        assert [c["attr"] for c in cams.values()] == list(s81.CAMERA_ATTRS)
        assert [c["group"] for c in cams.values()] == list(s81.DEPTH_GROUPS)
        assert [c["hw"] for c in cams.values()] == ["hwleft", "hwright", "hwfront", "hwrear"]
        assert [c["candidate"] for c in cams.values()] == [side, side, end, end]
        assert cams["side_hwleft"]["pos"][1] < 0 < cams["side_hwright"]["pos"][1]
        assert cams["end_hwfront"]["pos"][0] < 0 < cams["end_hwrear"]["pos"][0]
        assert cams["side_hwleft"]["pos"][0] == cams["side_hwright"]["pos"][0]
        for c in cams.values():
            assert (c["height"], c["width"]) == (100, 100) and c["targets"] == s81.FULL_TARGETS
    # the control keeps the v0-like outward pose: toe 0 (yaw +-90), pitch 54
    c0 = s81.rig_cameras("C0")
    assert c0["side_hwright"]["yaw_deg"] == 90.0 and c0["side_hwleft"]["yaw_deg"] == -90.0
    assert c0["side_hwright"]["pitch_down_deg"] == 54.0 and c0["end_hwrear"]["pitch_down_deg"] == 55.0
    assert s81.rig_cameras("R_S1_E1", fov="alt")["end_hwrear"]["hfov_deg"] == 66.6


# =========================================================================================== 3. ray targets / plant frame
def test_full_and_culled_target_lists():
    ft = s81.FULL_TARGETS
    assert len(ft) == 26 and ft[0] == "/World/ground" and ft[1] == "{ENV_REGEX_NS}/Robot/chassis/body"
    assert len(set(ft)) == 26 and not any("CamShaft" in t for t in ft)
    assert ft[2:6] == tuple(f"{{ENV_REGEX_NS}}/Robot/Leg_FL/FL_{k}" for k in ("Hip", "Femur", "Tibia", "Footpad"))
    assert s81.targets_for("hwleft", "full") == ft
    for hw, legs in (("hwleft", ("FL", "ML", "RL")), ("hwright", ("FR", "MR", "RR"))):
        t = s81.targets_for(hw, "culled_side")
        assert len(t) == 14 and t[:2] == ft[:2]
        assert {x.split("/")[-2] for x in t[2:]} == {f"Leg_{g}" for g in legs}
        assert [x for x in ft if x in t] == list(t)                      # a subsequence of the full list, same order
    for hw, legs in (("hwfront", ("FL", "FR")), ("hwrear", ("RL", "RR"))):
        t = s81.targets_for(hw, "culled_side")
        assert len(t) == 10 and {x.split("/")[-2] for x in t[2:]} == {f"Leg_{g}" for g in legs}
    with pytest.raises(ValueError):
        s81.targets_for("hwleft", "everything")
    with pytest.raises(ValueError):
        s81.targets_for("hwtop", "culled_side")
    with pytest.raises(ValueError):
        s81.link_prim("XX", "Hip")
    with pytest.raises(ValueError):
        s81.link_prim("FL", "CamShaft")
    assert s81.link_name("/World/ground") == "ground" and s81.link_name(s81.BODY_PRIM) == "body"
    assert s81.link_name(s81.link_prim("RR", "Footpad")) == "RR_Footpad"


def test_frame_tripwire_leg_rr_yaw_axis_is_plus_x_plus_y(usda):
    """crab.usda: the Leg_RR yaw joint sits at body (+x, +y); a regenerated or relabelled plant trips this."""
    sc = _attr_floats(usda["/krabby/chassis/body"], "xformOp:scale")
    joint = usda["/krabby/Joints/RR_Body_Hip_RevoluteJoint"]
    assert any("</krabby/chassis/body>" in ln and "body0" in ln for ln in joint["lines"])
    assert any("</krabby/Leg_RR/RR_Hip>" in ln and "body1" in ln for ln in joint["lines"])
    lp = _attr_floats(joint, "physics:localPos0")
    xy = (lp[0] * sc[0], lp[1] * sc[1])
    assert xy[0] > 0.0 and xy[1] > 0.0
    assert xy == pytest.approx(s81.LEG_AXES_XY["RR"], abs=1e-4)


def test_all_six_yaw_axes_match_the_spec_and_the_side_and_end_assignment(usda):
    sc = _attr_floats(usda["/krabby/chassis/body"], "xformOp:scale")
    for tag in s81.LEG_TAGS:
        joint = usda[f"/krabby/Joints/{tag}_Body_Hip_RevoluteJoint"]
        lp = _attr_floats(joint, "physics:localPos0")
        assert (lp[0] * sc[0], lp[1] * sc[1]) == pytest.approx(s81.LEG_AXES_XY[tag], abs=1e-4), tag
    # hwleft = sim -y legs, hwright = +y; hwfront row = sim -x, hwrear row = +x
    for hw, legs in s81.SIDE_LEGS.items():
        sign = -1.0 if hw == "hwleft" else 1.0
        assert all(s81.LEG_AXES_XY[t][1] * sign > 0 for t in legs)
    for hw, legs in s81.END_LEGS.items():
        sign = -1.0 if hw == "hwfront" else 1.0
        assert all(s81.LEG_AXES_XY[t][0] * sign > 0 for t in legs)
    # a side camera's hardware side matches the sign of its lens y (the mirror is on the right side)
    for rig in s81.RIGS:
        cams = s81.rig_cameras(rig)
        assert cams["side_hwleft"]["pos"][1] < 0 and cams["side_hwright"]["pos"][1] > 0


def test_ray_target_prims_exist_in_crab_usda_and_camshaft_is_excluded(usda):
    def usd_path(expr: str) -> str:
        assert expr.startswith("{ENV_REGEX_NS}/Robot/")
        return "/krabby/" + expr[len("{ENV_REGEX_NS}/Robot/"):]

    robot_targets = [t for t in s81.FULL_TARGETS if t != s81.GROUND_PRIM]
    assert len(robot_targets) == 25
    want_type = {"Hip": "Mesh", "Femur": "Mesh", "Tibia": "Mesh", "Footpad": "Cube"}
    for t in robot_targets:
        p = usda.get(usd_path(t))
        assert p is not None, f"{t} is not a prim of crab.usda"
        kind = t.rsplit("_", 1)[-1]
        assert p["type"] == (want_type[kind] if kind in want_type else "Cube"), (t, p["type"])
        # the link prim IS the rigid body (identity mesh-to-body offset): not a child mesh of one
        assert "PhysicsRigidBodyAPI" in " ".join(p["header"]), t
    # every rigid link under a leg is a target except the CamShaft cube (a kinematics helper without collision)
    for tag in s81.LEG_TAGS:
        children = {k.rsplit("/", 1)[-1] for k in usda if k.startswith(f"/krabby/Leg_{tag}/") and k.count("/") == 3}
        assert children == {f"{tag}_{k}" for k in ("Hip", "Femur", "Tibia", "Footpad", "CamShaft")}, children
        targeted = {s81.link_name(t) for t in robot_targets if f"/Leg_{tag}/" in t}
        assert targeted == children - {f"{tag}_CamShaft"}
        shaft = usda[f"/krabby/Leg_{tag}/{tag}_CamShaft"]
        assert any("physics:collisionEnabled = 0" in ln for ln in shaft["lines"])
    # never the whole robot prim and never a child mesh
    assert "{ENV_REGEX_NS}/Robot" not in s81.FULL_TARGETS
    assert all(re.fullmatch(r"\{ENV_REGEX_NS\}/Robot/(chassis/body|Leg_[A-Z]{2}/[A-Z]{2}_(Hip|Femur|Tibia|Footpad))", t)
               for t in robot_targets)
    footpad = usda["/krabby/Leg_RR/RR_Footpad"]
    assert any('purpose = "guide"' in ln for ln in footpad["lines"])   # the smoke check (b) targets this


# =========================================================================================== 4. knobs
def test_unset_and_v0_take_the_v0_path():
    for env in ({}, {s81.CAMERA_RIG_VAR: ""}, {s81.CAMERA_RIG_VAR: "  "}, {s81.CAMERA_RIG_VAR: "v0"}, {s81.CAMERA_RIG_VAR: " v0 "}):
        k = s81.parse_camera_knobs(env)
        assert k["rig"] == "v0"
        assert (k["far_run"], k["binn"], k["targets"], k["fov"]) == (1.5, 1, "full", "nominal")
        assert k["sensor"] and k["timing"] and k["grazing"] and k["extrinsics"]


def test_every_rig_is_accepted_and_unknown_ones_are_refused():
    for rig in s81.RIGS:
        assert s81.parse_camera_knobs({s81.CAMERA_RIG_VAR: rig})["rig"] == rig
    for bad in ("R_S5_E1", "R_S1_E3", "r_s1_e1", "R_S1", "C1", "c0", "V0", "R_S0_E1", "none", "s81", "R_S1_E1,R_S2_E1"):
        with pytest.raises(ValueError, match="KRABBY_OMNI_CAMERA_RIG"):
            s81.parse_camera_knobs({s81.CAMERA_RIG_VAR: bad})


@pytest.mark.parametrize("var,val", [(s81.S81_FAR_RUN_VAR, "2.0"), (s81.S81_BINN_VAR, "2"), (s81.S81_TARGETS_VAR, "culled_side"),
                                     (s81.S81_SENSOR_VAR, "off"), (s81.S81_TIMING_VAR, "off"), (s81.S81_GRAZING_VAR, "off"),
                                     (s81.S81_FOV_VAR, "alt"), (s81.S81_EXTRINSICS_VAR, "off")])
def test_s81_knob_under_v0_is_refused_and_accepted_with_a_rig(var, val):
    for env in ({var: val}, {var: val, s81.CAMERA_RIG_VAR: "v0"}):
        with pytest.raises(ValueError, match=var):
            s81.parse_camera_knobs(env)
    assert s81.parse_camera_knobs({var: "", s81.CAMERA_RIG_VAR: "v0"})["rig"] == "v0"      # blank = unset
    k = s81.parse_camera_knobs({var: val, s81.CAMERA_RIG_VAR: "R_S1_E1"})
    assert k["rig"] == "R_S1_E1"
    assert s81.parse_camera_knobs({var: val, s81.CAMERA_RIG_VAR: "M_ZED_S2_E1"})["rig"] == "M_ZED_S2_E1"


def test_knob_parsers_values_and_bounds():
    assert s81.parse_far_run(None) == 1.5 and s81.parse_far_run("2.5") == 2.5 and s81.parse_far_run(" 0.25 ") == 0.25
    for bad in ("0.2", "0.1", "2.51", "-1", "abc", "nan"):
        with pytest.raises(ValueError):
            s81.parse_far_run(bad)
    assert s81.parse_binn("1") == 1 and s81.parse_binn("2") == 2 and s81.parse_binn(None) == 1
    for bad in ("0", "3", "2.0", "on", "-2"):
        with pytest.raises(ValueError):
            s81.parse_binn(bad)
    assert s81.parse_targets(None) == "full" and s81.parse_targets("culled_side") == "culled_side"
    with pytest.raises(ValueError):
        s81.parse_targets("culled")
    assert s81.parse_fov("alt") == "alt" and s81.parse_fov("") == "nominal"
    with pytest.raises(ValueError):
        s81.parse_fov("wide")
    for fn in (s81.parse_sensor, s81.parse_timing, s81.parse_grazing, s81.parse_extrinsics):
        assert fn(None) is True and fn("on") is True and fn("off") is False and fn("") is True
        for bad in ("ON", "true", "1", "0", "no"):
            with pytest.raises(ValueError):
                fn(bad)


def test_rig_on_a_task_without_student_cameras_is_refused():
    teacher = SimpleNamespace(scene=SimpleNamespace())
    student = SimpleNamespace(scene=SimpleNamespace(depth_camera_front=object()))
    for env in ({}, {s81.CAMERA_RIG_VAR: "v0"}, {s81.CAMERA_RIG_VAR: ""}):
        s81.refuse_rig_off_student(teacher, env)                     # v0 / unset: no-op on any task
        s81.refuse_rig_off_student(student, env)
    s81.refuse_rig_off_student(student, {s81.CAMERA_RIG_VAR: "R_S2_E1"})
    for cfg in (teacher, SimpleNamespace(scene=SimpleNamespace(depth_camera_front=None))):
        with pytest.raises(ValueError, match="no student cameras"):
            s81.refuse_rig_off_student(cfg, {s81.CAMERA_RIG_VAR: "R_S2_E1"})


def test_knob_parser_table_and_names():
    assert tuple(s81.CAMERA_KNOB_PARSERS) == s81.CAMERA_VARS
    assert s81.CAMERA_VARS == (s81.CAMERA_RIG_VAR,) + s81.S81_ONLY_VARS and len(set(s81.CAMERA_VARS)) == 9
    assert all(v.startswith("KRABBY_OMNI_") for v in s81.CAMERA_VARS)
    assert s81.CAMERA_KNOB_PARSERS[s81.CAMERA_RIG_VAR]("R_S4_E2") == "R_S4_E2"
    assert s81.data_types_for(True) == ["distance_to_camera", "normals"] and s81.data_types_for(False) == ["distance_to_camera"]


@pytest.fixture(scope="module")
def omni_knobs():
    return _load(KNOBS_PY, "omni_knobs__s81_test")


def test_omni_knobs_reexports_the_camera_knobs(omni_knobs):
    for name in ("CAMERA_RIG_VAR", "S81_FAR_RUN_VAR", "S81_BINN_VAR", "S81_TARGETS_VAR", "S81_SENSOR_VAR", "S81_TIMING_VAR",
                 "S81_GRAZING_VAR", "S81_FOV_VAR", "S81_EXTRINSICS_VAR", "CAMERA_KNOB_PARSERS"):
        assert name in omni_knobs.__all__ and hasattr(omni_knobs, name), name
    assert (omni_knobs.CAMERA_RIG_VAR, omni_knobs.S81_FAR_RUN_VAR) == ("KRABBY_OMNI_CAMERA_RIG", "KRABBY_OMNI_S81_FAR_RUN")
    assert set(omni_knobs.CAMERA_KNOB_PARSERS) == set(s81.CAMERA_VARS)
    # no other knob module uses one of these names (a clash would make the whitelist ambiguous)
    others = {}
    for attr in dir(omni_knobs):
        v = getattr(omni_knobs, attr)
        if attr.endswith("_VAR") and isinstance(v, str):
            others.setdefault(v, []).append(attr)
    for v in s81.CAMERA_VARS:
        assert len(others[v]) == 1, (v, others[v])
    assert len(omni_knobs.__all__) == len(set(omni_knobs.__all__))


def test_the_drivers_knob_whitelist_names_every_camera_knob():
    rc = _load(TOOLS / "run_candidates.py", "run_candidates__s81_test")
    wl = rc.knob_whitelist()
    for v in s81.CAMERA_VARS:
        assert v in wl, v


def test_pure_modules_import_nothing_heavy():
    def imports(path):
        out = set()
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, ast.Import):
                out.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom) and n.module:
                out.add(n.module.split(".")[0])
        return out

    assert imports(S81_PY) <= {"__future__", "importlib", "math", "sys", "pathlib"}
    assert imports(MATH_PY) <= {"__future__", "math", "zlib", "torch"}


# =========================================================================================== 5. the v0 path is untouched
def _fn(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name][0]


def test_env_cfg_hook_is_one_early_branch_with_a_lazy_import():
    tree = ast.parse(ENV_PY.read_text())
    fn = _fn(tree, "_apply_student_sensors")
    body = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) else fn.body
    first = body[0]
    assert isinstance(first, ast.If) and not first.orelse
    assert ast.unparse(first.test) == "_camera_s81.parse_camera_knobs(os.environ)['rig'] != _camera_s81.V0_RIG"
    assert [type(s).__name__ for s in first.body] == ["ImportFrom", "Expr", "Return"]
    imp = first.body[0]
    assert imp.module.endswith("config.crab_hex.omni_s81_rig") and [a.name for a in imp.names] == ["apply_s81_rig"]
    assert ast.unparse(first.body[1].value) == "apply_s81_rig(cfg, os.environ)"
    # nothing else of the s81 stack is imported anywhere in the module: only the pure spec, at module level
    s81_imports = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and "s81" in " ".join([n.module or ""] + [a.name for a in n.names]):
            s81_imports.append((n.module, tuple(a.name for a in n.names), n in tree.body))
    assert sorted(s81_imports, key=str) == sorted([
        ("parkour_tasks.crab_hex_omni_task.config.crab_hex", ("omni_camera_s81",), True),
        ("parkour_tasks.crab_hex_omni_task.config.crab_hex.omni_s81_rig", ("apply_s81_rig",), False),
    ], key=str)


def test_only_the_rig_builder_and_the_hook_import_the_isaac_side_modules():
    """Nothing but the rig builder (and, lazily, the env cfg hook) imports the three isaac-side modules."""
    allowed = {RIG_PY.resolve(), ENV_PY.resolve(), CAMERA_PY.resolve(), DEPTH_PY.resolve()}
    pat = re.compile(r"omni_s81_(rig|camera|depth)\b")
    hits = []
    for p in PARKOUR.rglob("*.py"):
        if "experiments" in p.parts or "logs" in p.parts or p.resolve() in allowed:
            continue
        txt = p.read_text(errors="ignore")
        if not pat.search(txt):
            continue
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            hits.append(str(p.relative_to(REPO)))
            continue
        for n in ast.walk(tree):                      # docstring / comment mentions are fine; imports and string paths are not
            if isinstance(n, (ast.Import, ast.ImportFrom)) and pat.search(ast.unparse(n)):
                hits.append(str(p.relative_to(REPO)))
    assert hits == [], hits
    # the depth module is imported by the rig only; the camera module by the rig only
    for p in (CAMERA_PY, DEPTH_PY, MATH_PY):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                assert "omni_s81_rig" not in ast.unparse(n), (p, ast.unparse(n))
    assert not any("omni_s81_depth" in ast.unparse(n) for n in ast.walk(ast.parse(CAMERA_PY.read_text()))
                   if isinstance(n, (ast.Import, ast.ImportFrom)))


def test_package_wiring_keeps_the_s81_modules_unimported():
    init = (TASKS / "__init__.py").read_text()
    assert re.search(r'_BLACKLIST_PKGS\s*=\s*\[[^\]]*"\.mdp"', init)
    for p in (CFG / "__init__.py", MDP / "__init__.py", OMNI / "__init__.py"):
        txt = "\n".join(ln for ln in p.read_text().splitlines() if not ln.lstrip().startswith("#"))
        code = [n for n in ast.walk(ast.parse(txt)) if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert not any("s81" in ast.unparse(n) for n in code), p
    # the pure rig spec is a plain module (the package walker yields modules without importing them)
    assert not (CFG / "omni_camera_s81").is_dir() and not (CFG / "omni_s81_rig").is_dir()


def test_v0_parse_draws_nothing_from_the_global_rng():
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    np_state = np.random.get_state()[1].copy()
    for env in ({}, {s81.CAMERA_RIG_VAR: "v0"}):
        s81.parse_camera_knobs(env)
    assert torch.equal(before, torch.get_rng_state())
    assert (np_state == np.random.get_state()[1]).all()
    # and the pure spec builds every rig without touching it
    for rig in s81.RIGS:
        s81.rig_cameras(rig)
    s81.candidate_cameras()
    assert torch.equal(before, torch.get_rng_state())


# =========================================================================================== 6. the sensor model (pure torch)
def _ep(n, **kw):
    base = dict(scale_err=0.0, bias_m=0.0, sigma0_m=0.0, k_per_m=0.0, p_mix=0.0, dropout=0.0, near_m=0.15)
    base.update(kw)
    return {k: torch.as_tensor(v, dtype=torch.float32).expand(n).clone() if not torch.as_tensor(v).ndim else
            torch.as_tensor(v, dtype=torch.float32) for k, v in base.items()}


def _model(d, ep=None, *, far=1.5, inc=None, cos_graz=None, seed=0, mix_invalid=0.2, ceiling=None, salt="t"):
    n = d.shape[0]
    g = s81m.make_generator(seed, salt, "cpu")
    return s81m.sensor_model(
        d, inc, ep if ep is not None else _ep(n), far_run=far, generator=g, cast_max=s81.CAST_MAX_DISTANCE_M,
        edge_jump=s81.EDGE_JUMP_M, mix_invalid_frac=mix_invalid, cos_grazing=cos_graz, unit0_gain=s81.UNIT0_GAIN,
        unit0_code_max=s81.UNIT0_CODE_MAX, unit0_ceiling=s81.UNIT0_CEILING_M if ceiling is None else ceiling)


def _q(d_m):
    """The UNIT=0 round trip in numpy float64: p = round(5.1 sqrt(d_mm)); d = (p / 5.1)^2 mm."""
    p = np.clip(np.round(5.1 * np.sqrt(np.asarray(d_m, dtype=np.float64) * 1000.0)), 0, 255)
    return (p / 5.1) ** 2 / 1000.0, p


def test_near_gate():
    d = torch.tensor([0.05, 0.10, 0.149, 0.17, 0.21, 0.5]).reshape(1, 1, 6)
    out, valid = _model(d, _ep(1, near_m=0.15))
    assert valid.tolist() == [[[False, False, False, True, True, True]]]
    assert (out[~valid] == 0).all()
    # the per-episode gate moves with the draw (rows are envs)
    d2 = torch.full((2, 1, 1), 0.18)
    _, v2 = _model(d2, _ep(2, near_m=torch.tensor([0.15, 0.20])))
    assert v2.flatten().tolist() == [True, False]


def test_far_gate_and_the_unit0_ceiling():
    d = torch.tensor([1.4, 1.49, 1.6, 2.4, 2.6, 3.3]).reshape(1, 1, 6)
    assert _model(d, far=1.5)[1].flatten().tolist() == [True, True, False, False, False, False]
    assert _model(d, far=2.0)[1].flatten().tolist() == [True, True, True, False, False, False]
    assert _model(d, far=2.5)[1].flatten().tolist() == [True, True, True, True, False, False]
    # the ceiling holds even when a caller asks for a longer far gate; 2.5 m itself is the invalid code p = 255
    wide = _model(torch.tensor([2.45, 2.49, 2.5, 2.51, 2.9]).reshape(1, 1, 5), far=3.4)[1].flatten().tolist()
    assert wide == [True, True, False, False, False]
    assert _q(2.49)[1] == 254 and _q(2.5)[1] == 255


def test_misses_and_nonfinite_are_invalid():
    d = torch.tensor([float("inf"), float("nan"), 0.0, -1.0, 1.0]).reshape(1, 1, 5)
    out, valid = _model(d)
    assert valid.flatten().tolist() == [False, False, False, False, True]
    assert torch.isfinite(out).all() and (out[~valid] == 0).all()


def test_quantisation_round_trip():
    ds = np.linspace(0.16, 2.49, 2000)
    out, valid = _model(torch.tensor(ds, dtype=torch.float32).reshape(1, 1, -1), far=2.5)
    assert valid.all()
    q, p = _q(ds)
    # equal to the independent float64 round trip, up to float32 and a rounding tie
    assert np.abs(out.flatten().numpy() - q).max() < 1.5e-3
    # every output is exactly a decodable code: p = 5.1 sqrt(d_mm) is an integer in 1..254
    codes = 5.1 * np.sqrt(out.flatten().numpy().astype(np.float64) * 1000.0)
    assert np.abs(codes - np.round(codes)).max() < 2e-3 and np.round(codes).max() <= 254 and np.round(codes).min() >= 1
    # error is at most half a code step (d' = 2 sqrt(d_mm) / 5.1 mm per code)
    half_step_m = (np.sqrt(ds * 1000.0) / 5.1 + 0.5 / 5.1 ** 2) / 1000.0
    assert (np.abs(out.flatten().numpy() - ds) <= half_step_m + 1e-5).all()
    # the helper itself
    dq, at_max = s81m.unit0_quantise(torch.tensor([0.0, 1.0, 2.49, 2.5, 5.0, float("inf"), float("nan")]), 5.1, 255)
    assert at_max.tolist() == [False, False, False, True, True, False, False]
    assert dq[0] == 0.0 and abs(float(dq[1]) - 1.0) < 0.007
    mono = s81m.unit0_quantise(torch.linspace(0.0, 2.4, 500), 5.1, 255)[0]
    assert (mono[1:] >= mono[:-1]).all()


def test_normalisation_uses_the_fixed_constants():
    floor = s81.DEPTH_NORM_FLOOR_M
    d = torch.tensor([[0.15, 0.825, 1.5, 2.0, 0.10]])
    valid = torch.tensor([[True, True, True, True, True]])
    out = s81m.normalise(d, valid, far_run=1.5, floor=floor)
    assert out.flatten().tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0, 0.0], abs=1e-6)       # clipped both ways
    out2 = s81m.normalise(d, valid, far_run=2.0, floor=floor)
    assert out2.flatten().tolist() == pytest.approx([0.0, 0.675 / 1.85, 1.35 / 1.85, 1.0, 0.0], abs=1e-6)
    # invalid pixels are exactly 0 whatever the stored value (inf / nan / a real depth)
    bad = torch.tensor([[0.5, float("inf"), float("nan"), 1.0]])
    out3 = s81m.normalise(bad, torch.tensor([[False, False, False, False]]), far_run=1.5, floor=floor)
    assert (out3 == 0).all()
    with pytest.raises(ValueError):
        s81m.normalise(d, valid, far_run=0.15, floor=floor)
    # the drawn near gate never enters the normalisation: the same depth normalises identically for any near draw
    flat = torch.full((2, 1, 1), 0.9)
    o, v = _model(flat, _ep(2, near_m=torch.tensor([0.15, 0.20])), far=1.5)
    n = s81m.normalise(o, v, far_run=1.5, floor=floor)
    assert n[0] == n[1] and float(n[0]) == pytest.approx((float(o[0]) - 0.15) / 1.35, abs=1e-6)


def test_geometry_only_is_the_sensor_off_path():
    d = torch.tensor([0.05, 0.3, 1.49, 1.51, float("inf"), float("nan")]).reshape(1, 1, 6)
    out, valid = s81m.geometry_only(d, far_run=1.5)
    assert valid.flatten().tolist() == [True, True, True, False, False, False]    # no near gate, no quantisation
    assert out[0, 0, 1] == pytest.approx(0.3)


def _step_image(n, left, right, rows=10, cols=10):
    d = torch.empty(n, rows, cols)
    d[:, :, : cols // 2] = left
    d[:, :, cols // 2:] = right
    return d


def test_mixed_pixels_only_at_edges():
    n = 400
    d = _step_image(n, 0.5, 1.2)
    qa, qb = (float(_q(x)[0]) for x in (0.5, 1.2))
    out, valid = _model(d, _ep(n, p_mix=1.0), mix_invalid=0.0)
    # non-edge columns are untouched (quantised only); the two edge columns are all corrupted
    for cols, qv in ((slice(0, 4), qa), (slice(6, 10), qb)):
        assert valid[:, :, cols].all() and (out[:, :, cols] - qv).abs().max() < 1e-4
    edge = out[:, :, 4:6]
    assert valid[:, :, 4:6].all()
    assert edge.min() > 0.5 - 0.01 and edge.max() < 1.2 + 0.01
    assert ((edge - qa).abs() > 0.005).float().mean() > 0.97 and ((edge - qb).abs() > 0.005).float().mean() > 0.97
    assert float(edge.mean()) == pytest.approx(0.85, abs=0.02)             # a ~ U(0, 1) between fg and bg
    # p_mix = 0: nothing changes anywhere
    out0, valid0 = _model(d, _ep(n, p_mix=0.0))
    assert valid0.all() and (out0[:, :, :5] - qa).abs().max() < 1e-4 and (out0[:, :, 5:] - qb).abs().max() < 1e-4
    # a flat plane has no edge: p_mix = 1 changes nothing
    flat = torch.full((n, 10, 10), 0.9)
    outf, validf = _model(flat, _ep(n, p_mix=1.0))
    assert validf.all() and (outf - float(_q(0.9)[0])).abs().max() < 1e-4
    # a depth step below the edge-jump threshold is not an edge
    small = _step_image(n, 0.90, 0.93)
    outs, _ = _model(small, _ep(n, p_mix=1.0))
    assert outs.unique().numel() <= 2


def test_mixed_pixel_probability_and_invalid_fraction():
    n = 600
    d = _step_image(n, 0.5, 1.2)
    qa, qb = (float(_q(x)[0]) for x in (0.5, 1.2))
    out, valid = _model(d, _ep(n, p_mix=0.5), mix_invalid=0.0, seed=3)
    e = out[:, :, 4:6]
    corrupted = ((e - qa).abs() > 0.004) & ((e - qb).abs() > 0.004)
    assert float(corrupted.float().mean()) == pytest.approx(0.5, abs=0.03)
    out, valid = _model(d, _ep(n, p_mix=1.0), mix_invalid=0.2, seed=4)
    assert float((~valid[:, :, 4:6]).float().mean()) == pytest.approx(0.2, abs=0.025)
    assert valid[:, :, :4].all() and valid[:, :, 6:].all()


def test_mixed_pixels_against_a_miss_use_the_cast_max_background():
    n = 600
    d = _step_image(n, 0.6, float("inf"))
    # p_mix = 0: the leg edge pixel stays, the miss pixel stays invalid, the far side stays invalid
    out, valid = _model(d, _ep(n, p_mix=0.0))
    assert valid[:, :, :5].all() and not valid[:, :, 5:].any()
    # p_mix = 1: a = U(0,1) between the leg (0.6) and the 3.4 m fill -> returns <= 1.5 m only for a >= (3.4-1.5)/2.8
    out, valid = _model(d, _ep(n, p_mix=1.0), mix_invalid=0.0, seed=5)
    expect = (1.5 - 0.6) / (s81.CAST_MAX_DISTANCE_M - 0.6)                    # share of draws that land inside the far gate
    for col in (4, 5):
        assert float(valid[:, :, col].float().mean()) == pytest.approx(expect, abs=0.03)
    assert float(out[:, :, 4:6][valid[:, :, 4:6]].max()) <= 1.5 + 0.01
    assert not valid[:, :, 6:].any() and valid[:, :, :4].all()               # outside the 3x3 window nothing changes


def test_edge_mask_borders_and_windows():
    d = torch.full((1, 5, 5), 1.0)
    d[0, 2, 2] = 2.0
    edge, fg, bg = s81m.edge_mask(d, 0.05)
    assert edge[0].sum() == 9 and edge[0, 1:4, 1:4].all()               # the 3x3 window around the spike
    assert fg[0, 2, 2] == 1.0 and bg[0, 2, 2] == 2.0
    corner = torch.full((1, 4, 4), 1.0)
    corner[0, 0, 0] = 3.0
    e2, _, _ = s81m.edge_mask(corner, 0.05)
    assert e2[0].sum() == 4                                              # borders use in-image pixels only


def test_noise_follows_sigma0_plus_k_d_squared_and_scale_bias():
    n = 40
    s0, k = 0.03, 0.02
    for depth in (0.5, 1.0):
        d = torch.full((n, 100, 100), depth)
        ep = _ep(n, sigma0_m=s0, k_per_m=k)
        out, valid = _model(d, ep, far=2.5, seed=11)
        assert valid.all()
        sigma = s0 + k * depth ** 2
        step_m = 2.0 * math.sqrt(depth * 1000.0) / 5.1 / 1000.0
        want = math.sqrt(sigma ** 2 + step_m ** 2 / 12.0)
        assert float(out.std()) == pytest.approx(want, rel=0.03), (depth, float(out.std()), want)
        assert float(out.mean()) == pytest.approx(depth, abs=0.002)
    # per-row (per-episode) parameters: a noisy row next to a clean one
    d = torch.full((2, 100, 100), 1.0)
    out, _ = _model(d, _ep(2, sigma0_m=torch.tensor([0.0, 0.03])), far=2.5)
    assert float(out[0].std()) < 1e-6 and float(out[1].std()) > 0.02
    # scale / bias are per episode and multiplicative / additive on the true depth
    d = torch.full((3, 4, 4), 1.0)
    out, _ = _model(d, _ep(3, scale_err=torch.tensor([0.0, 0.01, -0.01]), bias_m=torch.tensor([0.0, 0.005, 0.0])), far=2.5)
    for i, want in enumerate((1.0, 1.015, 0.99)):
        assert float(out[i].mean()) == pytest.approx(float(_q(want)[0]), abs=1e-5) and float(out[i].std()) < 1e-6
        assert abs(float(out[i].mean()) - want) < 0.0065


def test_random_dropout_rate_is_the_drawn_probability():
    n = 40
    d = torch.full((n, 100, 100), 1.0)
    for p in (0.03, 0.01):
        _, valid = _model(d, _ep(n, dropout=p), seed=21)
        assert float((~valid).float().mean()) == pytest.approx(p, abs=0.0015)
    # per-row probability
    _, valid = _model(d[:2], _ep(2, dropout=torch.tensor([0.0, 0.03])), seed=22)
    assert valid[0].all() and float((~valid[1]).float().mean()) == pytest.approx(0.03, abs=0.004)


def test_grazing_dropout_threshold():
    ang = torch.tensor([10.0, 60.0, 77.0, 79.0, 85.0])
    inc = torch.cat([torch.cos(torch.deg2rad(ang)), torch.tensor([float("nan")])]).reshape(1, 1, 6)
    d = torch.full((1, 1, 6), 1.0)
    cg = math.cos(math.radians(s81.GRAZING_DEG))
    _, valid = _model(d, inc=inc, cos_graz=cg)
    assert valid.flatten().tolist() == [True, True, True, False, False, True]    # a nan cosine (no hit) never invalidates
    _, valid = _model(d, inc=inc, cos_graz=None)
    assert valid.all()
    with pytest.raises(ValueError, match="incidence"):
        _model(d, inc=None, cos_graz=cg)


def test_binning_excludes_invalid_pixels():
    inf, nan = float("inf"), float("nan")
    d = torch.tensor([[[1.0, inf, 1.0, 2.0],
                       [1.0, 1.0, inf, inf],
                       [inf, inf, 3.0, nan],
                       [inf, inf, 3.0, 5.0]]])
    out, _ = s81m.bin2x2_masked(d)
    assert out.shape == (1, 2, 2)
    assert out[0, 0, 0] == 1.0                                          # {1, inf, 1, 1}: the miss is not a zero in the mean
    assert out[0, 0, 1] == 1.5                                          # {1, 2, inf, inf}: mean of the two returns
    assert torch.isinf(out[0, 1, 0]) and out[0, 1, 1] == pytest.approx(11.0 / 3.0)


def test_binning_matches_a_numpy_reference_and_carries_the_incidence():
    g = np.random.default_rng(0)
    n, h, w = 5, 10, 8
    d = g.uniform(0.2, 2.0, (n, h, w)).astype(np.float32)
    miss = g.random((n, h, w)) < 0.3
    d[miss] = np.inf
    d[g.random((n, h, w)) < 0.05] = np.nan
    inc = g.uniform(0.0, 1.0, (n, h, w)).astype(np.float32)
    out, ex = s81m.bin2x2_masked(torch.tensor(d), torch.tensor(inc))
    assert out.shape == (n, h // 2, w // 2) and ex.shape == out.shape
    for i in range(n):
        for r in range(h // 2):
            for c in range(w // 2):
                blk = d[i, 2 * r:2 * r + 2, 2 * c:2 * c + 2].ravel()
                bi = inc[i, 2 * r:2 * r + 2, 2 * c:2 * c + 2].ravel()
                ok = np.isfinite(blk) & (blk > 0)
                if ok.any():
                    assert out[i, r, c] == pytest.approx(blk[ok].mean(), rel=1e-5)
                    assert ex[i, r, c] == pytest.approx(bi[ok].mean(), rel=1e-5)
                else:
                    assert torch.isinf(out[i, r, c]) and torch.isnan(ex[i, r, c])
    with pytest.raises(ValueError):
        s81m.bin2x2_masked(torch.zeros(1, 5, 4))
    o, e = s81m.bin2x2_masked(torch.ones(1, 4, 4))
    assert e is None and (o == 1).all()


def test_stream_does_not_depend_on_the_parameters_and_global_rng_is_untouched():
    n = 6
    d = _step_image(n, 0.5, 1.2, 20, 20)
    g1 = s81m.make_generator(7, "x", "cpu")
    g2 = s81m.make_generator(7, "x", "cpu")
    kw = dict(far_run=1.5, cast_max=3.4, edge_jump=0.05, mix_invalid_frac=0.2, cos_grazing=None, unit0_gain=5.1,
              unit0_code_max=255, unit0_ceiling=2.5)
    torch.manual_seed(5)
    state = torch.get_rng_state().clone()
    s81m.sensor_model(d, None, _ep(n, p_mix=0.0), generator=g1, **kw)
    s81m.sensor_model(d, None, _ep(n, p_mix=1.0, sigma0_m=0.01, dropout=0.03), generator=g2, **kw)
    assert torch.equal(state, torch.get_rng_state())                    # zero global draws
    a = s81m.sensor_model(d, None, _ep(n, p_mix=1.0, sigma0_m=0.01), generator=g1, **kw)
    b = s81m.sensor_model(d, None, _ep(n, p_mix=1.0, sigma0_m=0.01), generator=g2, **kw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])        # the next call sees the same stream either way


def test_private_seeds_are_stable_distinct_and_follow_the_global_seed():
    assert s81m.private_seed(5, "a") == s81m.private_seed(5, "a")
    assert s81m.private_seed(5, "a") != s81m.private_seed(5, "b")
    assert s81m.private_seed(5, "a") != s81m.private_seed(6, "a")
    assert 0 <= s81m.private_seed(2 ** 62, "z") < 2 ** 63
    names = [f"depth_camera_{r}" for r in s81.CAMERA_ROLES]
    assert len({s81m.private_seed(1, n) for n in names}) == 4
    u1 = s81m.draw_uniform(s81m.make_generator(1, "q", "cpu"), (4,), 2.0, 3.0)
    u2 = s81m.draw_uniform(s81m.make_generator(1, "q", "cpu"), (4,), 2.0, 3.0)
    assert torch.equal(u1, u2) and ((u1 >= 2.0) & (u1 <= 3.0)).all()
    torch.manual_seed(0)
    st = torch.get_rng_state().clone()
    s81m.draw_uniform(s81m.make_generator(1, "q", "cpu"), (100,), 0.0, 1.0)
    assert torch.equal(st, torch.get_rng_state())
    with pytest.raises(ValueError):
        s81m.draw_uniform(s81m.make_generator(1, "q", "cpu"), (1,), 1.0, 0.0)
    # lo == hi still consumes the draw (the stream position does not depend on the range)
    g1, g2 = s81m.make_generator(2, "w", "cpu"), s81m.make_generator(2, "w", "cpu")
    s81m.draw_uniform(g1, (3,), 5.0, 5.0)
    s81m.draw_uniform(g2, (3,), 0.0, 1.0)
    assert torch.equal(torch.rand(2, generator=g1), torch.rand(2, generator=g2))


# =========================================================================================== 7. schedule and ring (pure)
def test_draw_schedule_ranges_and_spread():
    g = s81m.make_generator(0, "sched", "cpu")
    fps, period, phase, p_drop = s81m.draw_schedule(g, 20000, s81.FPS_RANGE, s81.FRAME_DROP_RANGE)
    assert fps.min() >= 10.0 and fps.max() <= 19.0 and float(fps.mean()) == pytest.approx(14.5, abs=0.1)
    assert torch.allclose(period, 1.0 / fps)
    assert (phase >= 0).all() and (phase < period).all()
    frac = phase / period                                              # phases are uniform over the period
    assert float(frac.mean()) == pytest.approx(0.5, abs=0.01) and float(frac.std()) == pytest.approx(0.2887, abs=0.01)
    assert p_drop.min() >= 0.0 and p_drop.max() <= 0.05 and float(p_drop.mean()) == pytest.approx(0.025, abs=0.001)
    assert torch.unique(phase).numel() > 19000                          # per (env, camera), not shared
    corr = torch.corrcoef(torch.stack([fps, frac, p_drop]))               # the three draws are independent of each other
    assert (corr - torch.eye(3)).abs().max() < 0.04
    for bad in ((0.0, 5.0), (20.0, 10.0), (-1.0, 5.0)):
        with pytest.raises(ValueError):
            s81m.draw_schedule(g, 3, bad, (0.0, 0.05))
    for bad in ((0.0, 1.0), (0.1, 0.05), (-0.1, 0.0)):
        with pytest.raises(ValueError):
            s81m.draw_schedule(g, 3, (10.0, 19.0), bad)


def test_advance_schedule_never_drifts():
    period = torch.tensor([1.0 / 15.0])
    nxt = torch.tensor([0.013])
    now = torch.tensor([0.0])
    caps = []
    for _ in range(4000):                                              # 20 s at 0.005
        now = now + 0.005
        if now + s81m.TIME_EPS >= nxt:
            nxt, k = s81m.advance_schedule(nxt, period, now)
            assert int(k) == 1 and float(nxt) > float(now)
            caps.append(float(now))
    grid = 0.013 + np.arange(len(caps)) / 15.0
    assert len(caps) == int((20.0 - 0.013) * 15.0) + 1 or len(caps) == int((20.0 - 0.013) * 15.0)
    # every capture within one physics step after its grid point: no accumulated lag
    assert (np.array(caps) - grid).min() > -1e-4 and (np.array(caps) - grid).max() < 0.005 + 1e-4
    # a whole period skipped is counted
    _, k = s81m.advance_schedule(torch.tensor([0.0]), torch.tensor([0.1]), torch.tensor([0.25]))
    assert int(k) == 3


def test_ring_slots_formula():
    assert s81m.ring_slots(0.30, 19.0) == 8 and s81m.ring_slots(0.0, 19.0) == 2 and s81m.ring_slots(0.05, 10.0) == 3
    # physics-step jitter: captures can be 1/fps - dt apart (0.30 / (1/19 - 0.005) = 6.3 -> 7, + 2)
    assert s81m.ring_slots(0.30, 19.0, 0.005) == 9
    with pytest.raises(ValueError):
        s81m.ring_slots(0.30, 200.0, 0.005)
    with pytest.raises(ValueError):
        s81m.FrameRing(1, 1, (2, 2), "cpu")


def _ring_reference(frames, now, lat):
    ok = [(t, v) for (t, v) in frames if torch.tensor(t) + lat <= torch.tensor(now) + s81m.TIME_EPS]
    return max(ok, key=lambda x: x[0]) if ok else None


def _simulate_ring(slots, latencies, fps, steps=900, dt=0.005):
    n = len(latencies)
    ring = s81m.FrameRing(n, slots, (2, 2), "cpu")
    lat = torch.tensor(latencies, dtype=torch.float32)
    frames = [[] for _ in range(n)]
    nxt = [0.0021 * (i + 1) for i in range(n)]
    mism = 0
    now = 0.0
    for _ in range(steps):
        now = float(torch.tensor(now) + dt)
        due = [i for i in range(n) if now + s81m.TIME_EPS >= nxt[i]]
        if due:
            ids = torch.tensor(due)
            vals = torch.tensor([float(len(frames[i]) + 1) for i in due])
            tc = torch.full((len(due),), now)
            ring.push(ids, vals.reshape(-1, 1, 1).expand(-1, 2, 2).clone(), torch.ones(len(due), 2, 2, dtype=torch.bool), tc)
            for j, i in enumerate(due):
                frames[i].append((float(tc[j]), float(vals[j])))
                nxt[i] += 1.0 / fps
        depth, valid, t = ring.deliver(torch.full((n,), now), lat)
        for i in range(n):
            ref = _ring_reference(frames[i], now, lat[i])
            if ref is None:
                assert torch.isnan(t[i]) and (depth[i] == 0).all() and not valid[i].any()
            else:
                if not (abs(float(t[i]) - ref[0]) < 1e-6 and float(depth[i, 0, 0]) == ref[1] and valid[i].all()):
                    mism += 1
    return mism


def test_frame_ring_matches_a_brute_force_reference_at_the_documented_depth():
    lats = [0.05, 0.12, 0.30]
    slots = s81m.ring_slots(0.30, 19.0)
    assert _simulate_ring(slots, lats, 19.0) == 0
    assert _simulate_ring(s81m.ring_slots(0.05, 10.0), [0.05, 0.05], 10.0) == 0
    # not vacuous: a ring one slot short of the 0.3 s * 19 fps window loses the deliverable frame
    assert _simulate_ring(3, lats, 19.0) > 0


def test_frame_ring_clear_and_empty_rows():
    ring = s81m.FrameRing(3, 4, (2, 2), "cpu")
    ids = torch.tensor([0, 1])
    ring.push(ids, torch.ones(2, 2, 2), torch.ones(2, 2, 2, dtype=torch.bool), torch.tensor([0.1, 0.2]))
    d, v, t = ring.deliver(torch.tensor([1.0, 1.0, 1.0]), torch.zeros(3))
    assert t[0] == pytest.approx(0.1) and t[1] == pytest.approx(0.2) and torch.isnan(t[2])
    assert v[0].all() and v[1].all() and not v[2].any() and (d[2] == 0).all()
    ring.clear(torch.tensor([1]))
    d, v, t = ring.deliver(torch.tensor([1.0, 1.0, 1.0]), torch.zeros(3))
    assert t[0] == pytest.approx(0.1) and torch.isnan(t[1]) and not v[1].any() and (d[1] == 0).all()
    # latency not yet elapsed -> all-invalid
    d, v, t = ring.deliver(torch.tensor([0.2, 0.2, 0.2]), torch.full((3,), 0.15))
    assert torch.isnan(t).all() and not v.any()


# =========================================================================================== 8. isaac-side modules on stand-ins
def _build_stubs(real_math_path):
    """Minimal stand-ins of the IsaacLab classes the three isaac-side modules import / subclass."""

    @dataclasses.dataclass
    class OffsetCfg:
        pos: tuple = (0.0, 0.0, 0.0)
        rot: tuple = (1.0, 0.0, 0.0, 0.0)
        convention: str = "ros"

    @dataclasses.dataclass
    class RaycastTargetCfg:
        prim_expr: str = ""
        track_mesh_transforms: bool = True
        is_shared: bool = False

    @dataclasses.dataclass
    class PinholeCameraPatternCfg:
        focal_length: float = 24.0
        horizontal_aperture: float = 20.955
        vertical_aperture: float | None = None
        height: int = 480
        width: int = 640

    _target_cls = RaycastTargetCfg

    @dataclasses.dataclass
    class MultiMeshRayCasterCfg:
        RaycastTargetCfg = _target_cls
        prim_path: str = ""
        mesh_prim_paths: list = dataclasses.field(default_factory=list)
        max_distance: float = 1e6
        update_period: float = 0.0
        history_length: int = 0
        debug_vis: bool = False

    _offset_cls = OffsetCfg

    @dataclasses.dataclass
    class MultiMeshRayCasterCameraCfg:
        OffsetCfg = _offset_cls
        RaycastTargetCfg = _target_cls
        prim_path: str = ""
        offset: object = None
        data_types: list = dataclasses.field(default_factory=lambda: ["distance_to_image_plane"])
        depth_clipping_behavior: str = "none"
        pattern_cfg: object = None
        mesh_prim_paths: list = dataclasses.field(default_factory=list)
        max_distance: float = 1e6
        update_mesh_ids: bool = False
        update_period: float = 0.0
        history_length: int = 0
        debug_vis: bool = False
        class_type: type = None
        fake_num_envs: int = 1
        fake_device: str = "cpu"
        fake_shape: tuple = (100, 100)

    class MultiMeshRayCasterCamera:
        """SensorBase clock + RayCaster reset + lazy ``data`` (IsaacLab sensor_base.py), one fake cast hook."""

        def __init__(self, cfg):
            self.cfg = cfg
            self._device = cfg.fake_device
            self._num_envs = cfg.fake_num_envs
            self._is_visualizing = False
            self.fake_cast = None
            self._initialize_impl()

        @property
        def device(self):
            return self._device

        @property
        def num_envs(self):
            return self._num_envs

        def _initialize_impl(self):
            n, dev = self._num_envs, self._device
            self._ALL_INDICES = torch.arange(n, device=dev)
            self._is_outdated = torch.ones(n, dtype=torch.bool, device=dev)
            self._timestamp = torch.zeros(n, device=dev)
            self._timestamp_last_update = torch.zeros_like(self._timestamp)
            self.image_shape = tuple(self.cfg.fake_shape)
            h, w = self.image_shape
            g = torch.Generator().manual_seed(1234)
            v = torch.randn(n, h * w, 3, generator=g)
            self._ray_directions_w = (v / v.norm(dim=-1, keepdim=True)).to(dev)
            out = {t: torch.zeros(n, h, w, 1, device=dev) for t in self.cfg.data_types if t != "normals"}
            if "normals" in self.cfg.data_types:
                out["normals"] = torch.zeros(n, h, w, 3, device=dev)
            self._data = SimpleNamespace(output=out)

        @property
        def data(self):
            self._update_outdated_buffers()
            return self._data

        def reset(self, env_ids=None):
            if env_ids is None:
                env_ids = slice(None)
            self._timestamp[env_ids] = 0.0
            self._timestamp_last_update[env_ids] = 0.0
            self._is_outdated[env_ids] = True

        def update(self, dt, force_recompute=False):
            self._timestamp += dt
            self._is_outdated |= self._timestamp - self._timestamp_last_update + 1e-6 >= self.cfg.update_period
            if force_recompute or self._is_visualizing or (self.cfg.history_length > 0):
                self._update_outdated_buffers()

        def _update_outdated_buffers(self):
            ids = self._is_outdated.nonzero().squeeze(-1)
            if len(ids) > 0:
                self._update_buffers_impl(ids)
                self._timestamp_last_update[ids] = self._timestamp[ids]
                self._is_outdated[ids] = False

        def _update_buffers_impl(self, env_ids):
            ids = torch.as_tensor(env_ids, dtype=torch.long)
            res = self.fake_cast(self, ids)
            for name, val in res.items():
                self._data.output[name][ids] = val

    class ManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env

        @property
        def num_envs(self):
            return self._env.num_envs

        @property
        def device(self):
            return self._env.device

    class SceneEntityCfg:
        def __init__(self, name):
            self.name = name

    @dataclasses.dataclass
    class ObservationTermCfg:
        func: object = None
        params: dict = dataclasses.field(default_factory=dict)

    @dataclasses.dataclass
    class ObservationGroupCfg:
        pass

    @dataclasses.dataclass
    class EventTermCfg:
        func: object = None
        mode: str = "reset"
        params: dict = dataclasses.field(default_factory=dict)

    def pkg(name, **attrs):
        m = types.ModuleType(name)
        m.__path__ = []
        m.__dict__.update(attrs)
        return m

    stubs = {
        "isaaclab": pkg("isaaclab"),
        "isaaclab.utils": pkg("isaaclab.utils", configclass=dataclasses.dataclass),
        "isaaclab.managers": pkg("isaaclab.managers", ManagerTermBase=ManagerTermBase, SceneEntityCfg=SceneEntityCfg,
                                 EventTermCfg=EventTermCfg, ObservationGroupCfg=ObservationGroupCfg,
                                 ObservationTermCfg=ObservationTermCfg),
        "isaaclab.sensors": pkg("isaaclab.sensors"),
        "isaaclab.sensors.ray_caster": pkg("isaaclab.sensors.ray_caster", MultiMeshRayCasterCamera=MultiMeshRayCasterCamera,
                                           MultiMeshRayCasterCameraCfg=MultiMeshRayCasterCameraCfg,
                                           MultiMeshRayCasterCfg=MultiMeshRayCasterCfg),
        "isaaclab.sensors.ray_caster.patterns": pkg("isaaclab.sensors.ray_caster.patterns",
                                                    PinholeCameraPatternCfg=PinholeCameraPatternCfg),
    }
    if real_math_path is not None:       # IsaacLab's own pure-torch math (the real quaternion / convention conversion)
        spec = importlib.util.spec_from_file_location("isaaclab.utils.math", str(real_math_path))
        mm = importlib.util.module_from_spec(spec)
        sys.modules["isaaclab.utils.math"] = mm
        spec.loader.exec_module(mm)
        stubs["isaaclab.utils.math"] = mm
        stubs["isaaclab.utils"].math = mm
    return stubs


def _real_isaaclab_math():
    with contextlib.suppress(Exception):
        spec = importlib.util.find_spec("isaaclab")
        if spec and spec.submodule_search_locations:
            p = Path(list(spec.submodule_search_locations)[0]) / "utils" / "math.py"
            if p.is_file():
                return p
    return None


@pytest.fixture(scope="module")
def isl():
    """``SimpleNamespace(camera, depth, rig, math_utils)``: the three isaac-side modules loaded against the stand-ins."""
    math_path = _real_isaaclab_math()
    pkgs = {n: types.ModuleType(n) for n in ("parkour_tasks", "parkour_tasks.crab_hex_omni_task",
                                             "parkour_tasks.crab_hex_omni_task.config",
                                             "parkour_tasks.crab_hex_omni_task.config.crab_hex",
                                             "parkour_tasks.crab_hex_omni_task.mdp")}
    for m in pkgs.values():
        m.__path__ = []
    base = "parkour_tasks.crab_hex_omni_task"
    pkgs[f"{base}.config.crab_hex"].omni_camera_s81 = s81
    pkgs[f"{base}.mdp"].omni_s81_math = s81m
    stubs = _build_stubs(math_path)
    stubs.update(pkgs)
    with mock.patch.dict(sys.modules, stubs):
        stubs_math = stubs.get("isaaclab.utils.math")
        sys.modules[f"{base}.config.crab_hex.omni_camera_s81"] = s81
        sys.modules[f"{base}.mdp.omni_s81_math"] = s81m
        camera = _load(CAMERA_PY, "omni_s81_camera__s81_test")
        sys.modules[f"{base}.mdp.omni_s81_camera"] = camera
        if stubs_math is None:      # no IsaacLab install: a math stand-in so the module loads; extrinsic tests skip
            stub_math = types.ModuleType("isaaclab.utils.math")
            sys.modules["isaaclab.utils.math"] = stub_math
            stubs["isaaclab.utils"].math = stub_math
        depth = _load(DEPTH_PY, "omni_s81_depth__s81_test")
        sys.modules[f"{base}.mdp.omni_s81_depth"] = depth
        rig = _load(RIG_PY, "omni_s81_rig__s81_test")
    return SimpleNamespace(camera=camera, depth=depth, rig=rig, math_utils=stubs_math, stubs=stubs)


# ----------------------------------------------------------------------------------- harness
class CastLog:
    """The fake caster: depth ``0.2 + 0.01 t`` (t = the env's sensor time at the cast, so a delivered image says
    which capture it is), records ``(env, t, reset_count)`` per cast, optional normals."""

    def __init__(self, normals=False, extra=None):
        self.rows = []
        self.normals = normals
        self.extra = extra

    def __call__(self, cam, ids):
        t = cam._timestamp[ids]
        for i, ti, rc in zip(ids.tolist(), t.tolist(), cam._reset_count[ids].tolist()):
            self.rows.append((i, ti, rc))
        h, w = cam.image_shape
        depth = (0.2 + 0.01 * t).reshape(-1, 1, 1, 1).expand(-1, h, w, 1).clone()
        if self.extra is not None:
            depth = self.extra(ids, depth)
        out = {"distance_to_camera": depth}
        if self.normals:
            nrm = torch.zeros(len(ids), h, w, 3)
            nrm[..., 2] = 1.0
            out["normals"] = nrm
        return out


def make_cam(I, *, n=8, shape=(6, 6), salt="depth_camera_test", fps_range=(10.0, 19.0), drop=(0.0, 0.05), eager=True,
             normals=False, seed=0, cast=None):
    torch.manual_seed(seed)
    dt = ["distance_to_camera"] + (["normals"] if normals else [])
    cfg = I.camera.PhasedMultiMeshRayCasterCameraCfg(
        prim_path="x", data_types=dt, depth_clipping_behavior="none", fps_range=fps_range, frame_drop_range=drop,
        capture_on_physics_step=eager, rng_salt=salt, fake_num_envs=n, fake_shape=shape)
    cam = I.camera.PhasedMultiMeshRayCasterCamera(cfg)
    cam.fake_cast = cast if cast is not None else CastLog(normals=normals)
    return cam


class FakeEnv:
    def __init__(self, cams, num_envs, step_dt=0.02, physics_dt=0.005):
        self.scene = dict(cams)
        self.num_envs = num_envs
        self.device = "cpu"
        self.step_dt = step_dt
        self.physics_dt = physics_dt


def make_term(I, cam, *, far_run=1.5, binn=1, sensor_model=False, timing=True, grazing=False, ranges=None, name="cam",
              step_dt=0.02):
    env = FakeEnv({name: cam}, cam.num_envs, step_dt)
    params = dict(sensor_cfg=SimpleNamespace(name=name), far_run=far_run, binn=binn, sensor_model=sensor_model,
                  timing=timing, grazing=grazing, ranges=ranges)
    term = I.depth.s81_depth_image(SimpleNamespace(params=params), env)
    return env, term, params


def drive(env, cam, term, params, steps, *, reset_at=None, substeps=4, dt=0.005, record=None):
    """The env step: ``substeps`` sensor updates, resets (sensor then term), then the observation read."""
    outs = []
    for s in range(steps):
        for _ in range(substeps):
            cam.update(dt)
        ids = reset_at(s) if reset_at is not None else None
        if ids is not None and len(ids):
            cam.reset(ids)
            term.reset(ids)
        out = term(env, **params)
        outs.append(out)
        if record is not None:
            record(s, out)
    return outs


def decode_t(depth_norm, far_run=1.5):
    return (depth_norm * (far_run - 0.15) + 0.15 - 0.2) / 0.01


# ----------------------------------------------------------------------------------- the phased sensor
def test_phased_sensor_construction_refusals(isl):
    C = isl.camera
    ok = dict(prim_path="x", rng_salt="s", fake_num_envs=2, fake_shape=(4, 4))
    C.PhasedMultiMeshRayCasterCamera(C.PhasedMultiMeshRayCasterCameraCfg(**ok))
    with pytest.raises(ValueError, match="rng_salt"):
        C.PhasedMultiMeshRayCasterCamera(C.PhasedMultiMeshRayCasterCameraCfg(**{**ok, "rng_salt": " "}))
    with pytest.raises(ValueError, match="update_period"):
        C.PhasedMultiMeshRayCasterCamera(C.PhasedMultiMeshRayCasterCameraCfg(**ok, update_period=0.05))
    with pytest.raises(ValueError, match="history_length"):
        C.PhasedMultiMeshRayCasterCamera(C.PhasedMultiMeshRayCasterCameraCfg(**ok, history_length=1))
    for bad in ((0.0, 19.0), (19.0, 10.0)):
        with pytest.raises(ValueError, match="fps_range"):
            C.PhasedMultiMeshRayCasterCamera(C.PhasedMultiMeshRayCasterCameraCfg(**ok, fps_range=bad))


def test_nothing_is_captured_until_the_schedule_says_so_and_only_due_envs_are_cast(isl):
    log = CastLog()
    cam = make_cam(isl, n=32, drop=(0.0, 0.0), cast=log)
    assert not cam._is_outdated.any() and (cam.capture_count == 0).all() and torch.isnan(cam.capture_time).all()
    due_seen = 0
    for _ in range(400):
        before = cam.capture_count.clone()
        due = (cam.sensor_time + 0.005 + s81m.TIME_EPS >= cam.next_capture)
        cam.update(0.005)
        got = (cam.capture_count - before) > 0
        assert torch.equal(got, due)                                      # exactly the due envs were captured
        due_seen += int(due.sum())
    assert due_seen == len(log.rows) == int(cam.capture_count.sum()) and due_seen > 0
    assert (cam.drop_count == 0).all() and (cam.skipped_slots == 0).all()


def test_capture_rate_equals_the_drawn_fps_and_phases_spread(isl):
    log = CastLog()
    n = 64
    cam = make_cam(isl, n=n, drop=(0.0, 0.0), cast=log, seed=3)
    fps, phase = cam.fps.clone(), cam.phase.clone()
    T = 10.0
    for _ in range(int(T / 0.005)):
        cam.update(0.005)
    times = {i: [] for i in range(n)}
    for i, t, _rc in log.rows:
        times[i].append(t)
    dt = 0.005
    assert fps.min() >= 10 and fps.max() <= 19 and torch.unique(phase).numel() == n
    for i in range(n):
        ts = np.array(times[i])
        period = 1.0 / float(fps[i])
        # the first capture is within one physics step after the drawn phase
        assert float(phase[i]) - 1e-5 <= ts[0] <= float(phase[i]) + dt + 1e-4, (i, float(phase[i]), ts[0])
        # the realised rate is the drawn one, measured from the capture times alone
        assert (len(ts) - 1) / (ts[-1] - ts[0]) == pytest.approx(float(fps[i]), rel=0.005)
        assert abs(np.diff(ts).mean() - period) < 2e-4
        # and every capture sits on its grid point (no drift): within one step after phase + k / fps
        k = np.floor((ts - float(phase[i])) * float(fps[i]) + 5e-3)
        lag = ts - (float(phase[i]) + k / float(fps[i]))
        assert lag.min() > -3e-4 and lag.max() < dt + 1e-4
    # the draws are per (env, camera): different cameras (salts) and different envs differ
    other = make_cam(isl, n=n, salt="depth_camera_other", seed=3)
    assert not torch.equal(other.phase, phase)
    same = make_cam(isl, n=n, salt="depth_camera_test", seed=3)
    assert torch.equal(same.phase, phase) and torch.equal(same.fps, fps)       # reproducible for a fixed seed + salt


def test_frame_drop_skips_the_cast_at_the_drawn_probability(isl):
    log = CastLog()
    n = 64
    cam = make_cam(isl, n=n, drop=(0.05, 0.05), cast=log, seed=4)
    T = 10.0
    for _ in range(int(T / 0.005)):
        cam.update(0.005)
    slots = int(cam.capture_count.sum() + cam.drop_count.sum())
    assert float(cam.drop_count.sum()) / slots == pytest.approx(0.05, abs=0.012)
    assert len(log.rows) == int(cam.capture_count.sum())                      # a dropped capture is never cast
    # the number of grid points equals the drawn schedule's (captures + drops), independent of the drops
    expect = torch.floor((T - cam.phase) * cam.fps) + 1
    assert ((cam.capture_count + cam.drop_count).float() - expect).abs().max() <= 1.0
    zero = make_cam(isl, n=n, drop=(0.0, 0.0), seed=4)
    for _ in range(int(T / 0.005)):
        zero.update(0.005)
    assert (zero.drop_count == 0).all()


def test_reset_clears_the_clock_and_redraws_the_schedule(isl):
    log = CastLog()
    cam = make_cam(isl, n=6, drop=(0.0, 0.0), cast=log, seed=5)
    for _ in range(300):
        cam.update(0.005)
    count, ctime, cep = cam.capture_count.clone(), cam.capture_time.clone(), cam.capture_episode.clone()
    fps0, phase0 = cam.fps.clone(), cam.phase.clone()
    cam.reset([1, 3])
    assert (cam.reset_count == torch.tensor([0, 1, 0, 1, 0, 0])).all()
    assert cam.sensor_time[1] == 0 and cam.sensor_time[3] == 0 and cam.sensor_time[0] > 0
    assert not cam._is_outdated.any()                                     # no immediate full-image read after a reset
    assert (cam.episode_capture_count[[1, 3]] == 0).all() and cam.episode_capture_count[0] > 0
    assert torch.equal(cam.capture_count, count)                          # monotonic, never reset
    assert torch.equal(cam.capture_time, ctime) and torch.equal(cam.capture_episode, cep)   # old-episode stamp kept
    assert (cam.fps[[1, 3]] != fps0[[1, 3]]).all() and (cam.phase[[1, 3]] != phase0[[1, 3]]).all()
    assert torch.equal(cam.fps[[0, 2, 4, 5]], fps0[[0, 2, 4, 5]])
    assert torch.equal(cam.next_capture[[1, 3]], cam.phase[[1, 3]])
    # the new episode's first capture is at its phase, stamped with the NEW episode
    n0 = len(log.rows)
    for _ in range(60):
        cam.update(0.005)
    new = [(i, t, rc) for (i, t, rc) in log.rows[n0:] if i in (1, 3)]
    assert new and all(rc == 1 for (_i, _t, rc) in new)
    first = {i: min(t for (j, t, _r) in new if j == i) for i in (1, 3)}
    for i in (1, 3):
        assert float(cam.phase[i]) - 1e-5 <= first[i] <= float(cam.phase[i]) + 0.005 + 1e-4
    cam.reset()                                                           # None = all envs
    assert (cam.reset_count == torch.tensor([1, 2, 1, 2, 1, 1])).all() and (cam.sensor_time == 0).all()


def test_lazy_mode_casts_at_the_read_and_stamps_the_read_time(isl):
    log = CastLog()
    cam = make_cam(isl, n=4, drop=(0.0, 0.0), eager=False, cast=log, seed=6)
    for _ in range(40):
        cam.update(0.005)
    assert len(log.rows) == 0 and cam._is_outdated.any()                  # nothing cast during update
    due = cam._is_outdated.clone()
    now = cam.sensor_time.clone()
    _ = cam.data
    assert len(log.rows) == int(due.sum()) and sorted(i for i, _t, _r in log.rows) == due.nonzero().flatten().tolist()
    assert torch.equal(cam.capture_count > 0, due)
    assert torch.allclose(cam.capture_time[due], now[due])                # stamped at the read, not at the grid point
    assert not cam._is_outdated.any()
    _ = cam.data                                                          # nothing new is due: no second cast
    assert len(log.rows) == int(due.sum())


def test_the_sensor_adds_no_global_rng_draws(isl):
    torch.manual_seed(77)
    cam = make_cam(isl, n=16, seed=77)
    state = torch.get_rng_state().clone()
    for s in range(400):
        cam.update(0.005)
        if s == 200:
            cam.reset([2, 5])
    cam.reset()
    assert torch.equal(state, torch.get_rng_state())


def test_incidence_cosine_from_the_normals_and_the_captures_own_rays(isl):
    h = w = 4

    def cast(cam, ids):
        k = len(ids)
        nrm = torch.zeros(k, h, w, 3)
        nrm[..., 2] = 2.0                       # un-normalised on purpose
        nrm[:, 0, 0] = float("nan")             # a miss: no normal
        return {"distance_to_camera": torch.ones(k, h, w, 1), "normals": nrm}

    cam = make_cam(isl, n=3, shape=(h, w), normals=True, drop=(0.0, 0.0), cast=cast)
    assert cam.incidence_cos is not None and torch.isnan(cam.incidence_cos).all()
    for _ in range(40):
        cam.update(0.005)
    inc = cam.incidence_cos
    dirs = cam._ray_directions_w.reshape(3, h, w, 3)
    want = dirs[..., 2].abs()                  # |n . d| with n = +z
    captured = cam.capture_count > 0
    assert captured.any()
    assert torch.allclose(inc[captured][:, 1:], want[captured][:, 1:], atol=1e-6)
    assert torch.isnan(inc[captured][:, 0, 0]).all()
    assert make_cam(isl, n=2, normals=False).incidence_cos is None


# ----------------------------------------------------------------------------------- the term
def test_term_construction_refusals(isl):
    cam = make_cam(isl, n=4)
    env = FakeEnv({"cam": cam}, 4)

    def build(**over):
        p = dict(sensor_cfg=SimpleNamespace(name="cam"), far_run=1.5, binn=1, sensor_model=False, timing=True,
                 grazing=False, ranges=None)
        p.update(over)
        return isl.depth.s81_depth_image(SimpleNamespace(params=p), env)

    build()
    with pytest.raises(ValueError):
        build(far_run=0.2)
    with pytest.raises(ValueError, match="binn"):
        build(binn=3)
    with pytest.raises(ValueError, match="cannot be binned"):
        isl.depth.s81_depth_image(SimpleNamespace(params=dict(
            sensor_cfg=SimpleNamespace(name="c3"), far_run=1.5, binn=2, sensor_model=False, timing=True, grazing=False,
            ranges=None)), FakeEnv({"c3": make_cam(isl, n=2, shape=(5, 5))}, 2))
    with pytest.raises(ValueError, match="normals"):
        build(sensor_model=True, grazing=True)
    t = build(sensor_model=False, grazing=True)                          # grazing is moot without the model
    assert t.grazing is False
    with pytest.raises(ValueError, match="unknown range key"):
        build(ranges={"nope": (0.0, 1.0)})
    with pytest.raises(ValueError, match="empty"):
        build(ranges={"latency_s": (0.3, 0.1)})
    with pytest.raises(ValueError, match="near gate"):
        build(ranges={"near_m": (0.15, 1.6)})
    with pytest.raises(ValueError, match="negative latency"):
        build(ranges={"latency_s": (-0.1, 0.1)})
    fast = make_cam(isl, n=2, fps_range=(10.0, 60.0))
    with pytest.raises(ValueError, match="two captures could"):
        isl.depth.s81_depth_image(SimpleNamespace(params=dict(
            sensor_cfg=SimpleNamespace(name="f"), far_run=1.5, binn=1, sensor_model=False, timing=True, grazing=False,
            ranges=None)), FakeEnv({"f": fast}, 2))
    plain = SimpleNamespace(cfg=SimpleNamespace(data_types=["distance_to_camera"], depth_clipping_behavior="none"))
    with pytest.raises(TypeError, match="PhasedMultiMeshRayCasterCamera"):
        isl.depth.s81_depth_image(SimpleNamespace(params=dict(
            sensor_cfg=SimpleNamespace(name="p"), far_run=1.5, binn=1, sensor_model=False, timing=True, grazing=False,
            ranges=None)), FakeEnv({"p": plain}, 2))
    clipped = make_cam(isl, n=2)
    clipped.cfg.depth_clipping_behavior = "max"
    with pytest.raises(ValueError, match="needs 'none'"):
        isl.depth.s81_depth_image(SimpleNamespace(params=dict(
            sensor_cfg=SimpleNamespace(name="k"), far_run=1.5, binn=1, sensor_model=False, timing=True, grazing=False,
            ranges=None)), FakeEnv({"k": clipped}, 2))


def test_term_output_contract_all_invalid_before_the_first_delivery(isl):
    n = 16
    cam = make_cam(isl, n=n, drop=(0.0, 0.0), seed=8)
    env, term, params = make_term(isl, cam, sensor_model=False, timing=True)
    seen = torch.zeros(n, dtype=torch.bool)
    first_step = torch.full((n,), -1)
    shapes = []

    def rec(s, out):
        shapes.append((tuple(out.shape), out.dtype))
        has = ~torch.isnan(term.delivered_t_capture)
        assert (out[~has] == 0).all()                                    # no deliverable frame: both channels exactly 0
        assert (out[has][:, 1] == 1).all()                               # a delivered geometry frame is fully valid here
        first_step[has & ~seen] = s
        seen.logical_or_(has)

    drive(env, cam, term, params, 60, record=rec)
    assert set(shapes) == {((n, 2, 6, 6), torch.float32)}
    assert seen.all()                                                     # every env got a first frame within 1.2 s
    # latency >= 0.05 s > one 0.02 s policy step: the very first read of an episode can never deliver
    assert (first_step >= 2).all()
    # and the first delivery is not before capture + latency
    assert (first_step * 0.02 + 0.02 >= term.latency - 1e-5).all()


def test_term_delivery_is_reconstructed_exactly_from_the_capture_log(isl):
    """age in [L, L + 1/fps + dt] (no drops), content = that capture, for many resets and the stress ring (L = 0.3, 19 fps)."""
    n = 24
    log = CastLog()
    cam = make_cam(isl, n=n, drop=(0.0, 0.0), cast=log, seed=9, fps_range=(10.0, 19.0))
    ranges = {"latency_s": (0.05, 0.30)}
    env, term, params = make_term(isl, cam, sensor_model=False, timing=True, ranges=ranges)
    L = term.latency
    resets = {40: [0, 1, 2], 90: [5, 6], 150: [0, 7, 8, 9, 10]}
    rows_by_env = lambda i, ep: [t for (j, t, rc) in log.rows if j == i and rc == ep]    # noqa: E731
    checked = {"n": 0, "delivered": 0, "empty": 0}

    def rec(s, out):
        L_now = term.latency
        for i in range(n):
            ep = int(cam.reset_count[i])
            now = float(cam.sensor_time[i])
            cands = [t for t in rows_by_env(i, ep) if t + float(L_now[i]) <= now + 1e-6]
            t_got = float(term.delivered_t_capture[i])
            if not cands:
                assert math.isnan(t_got) and (out[i] == 0).all()
                checked["empty"] += 1
                continue
            t_exp = max(cands)
            assert t_got == pytest.approx(t_exp, abs=1e-6), (s, i)
            age = now - t_got
            period = 1.0 / float(cam.fps[i])
            assert float(L_now[i]) - 1e-5 <= age <= float(L_now[i]) + period + 0.005 + 1e-4, (s, i, age, float(L_now[i]), period)
            assert float(term.delivered_age[i]) == pytest.approx(age, abs=1e-6)
            # the image IS that capture (depth encodes the capture time)
            assert float(decode_t(out[i, 0]).mean()) == pytest.approx(t_exp, abs=2e-3) and out[i, 1].all()
            checked["delivered"] += 1

    drive(env, cam, term, params, 300, reset_at=lambda s: resets.get(s), record=rec)
    assert checked["delivered"] > 4000 and checked["empty"] > 100
    assert (cam.reset_count > 0).sum() == 9 and int(cam.reset_count[0]) == 2


def test_term_with_frame_drops_repeats_the_previous_frame(isl):
    n = 32
    log = CastLog()
    cam = make_cam(isl, n=n, drop=(0.05, 0.05), cast=log, seed=10)
    env, term, params = make_term(isl, cam, sensor_model=False, timing=True)
    in_bound = []
    stale = []

    def rec(s, out):
        now = cam.sensor_time
        for i in range(n):
            if math.isnan(float(term.delivered_t_capture[i])):
                continue
            age = float(now[i]) - float(term.delivered_t_capture[i])
            L = float(term.latency[i])
            period = 1.0 / float(cam.fps[i])
            assert age >= L - 1e-5                                    # never newer than the latency allows
            in_bound.append(age <= L + period + 0.005 + 1e-4)
            if age > L + period + 0.005 + 1e-4:
                stale.append((s, i))

    drive(env, cam, term, params, 400, record=rec)
    frac = float(np.mean(in_bound))
    assert 0.90 <= frac < 1.0, frac                                     # drops exist (some repeats), and are a minority
    assert int(cam.drop_count.sum()) > 0


def test_term_ring_is_cleared_and_draws_refreshed_at_reset(isl):
    n = 8
    log = CastLog()
    cam = make_cam(isl, n=n, drop=(0.0, 0.0), cast=log, seed=11)
    env, term, params = make_term(isl, cam, sensor_model=True, timing=True)
    drive(env, cam, term, params, 80)
    assert (term.frames_pushed > 0).all() and torch.isfinite(term.delivered_t_capture).any()
    before = {k: v.clone() for k, v in term.episode_draws.items()}
    pushed = term.frames_pushed.clone()
    cam.reset([2, 4])
    term.reset([2, 4])
    for k, v in term.episode_draws.items():
        assert not torch.equal(v[[2, 4]], before[k][[2, 4]]), k
        assert torch.equal(v[[0, 1, 3, 5, 6, 7]], before[k][[0, 1, 3, 5, 6, 7]]), k
        lo, hi = s81.EPISODE_RANGES[k]
        assert (v >= lo - 1e-7).all() and (v <= hi + 1e-7).all()
    assert (term.frames_pushed[[2, 4]] == 0).all() and torch.equal(term.frames_pushed[[0, 1]], pushed[[0, 1]])
    assert torch.isnan(term.delivered_t_capture[[2, 4]]).all()
    assert not term.ring.valid[[2, 4]].any() and torch.isinf(term.ring.t_capture[[2, 4]]).all()
    assert term.ring.valid[0].any()                                      # others keep their frames
    out = term(env, **params)
    assert (out[[2, 4]] == 0).all()                                       # a new episode sees "no data", not the old frames
    # resets with env_ids=None clear everything
    term.reset(None)
    assert not term.ring.valid.any()


def test_a_capture_on_the_reset_step_is_never_pushed_and_a_missed_term_reset_is_loud(isl):
    n = 4
    log = CastLog()
    cam = make_cam(isl, n=n, drop=(0.0, 0.0), cast=log, seed=12)
    env, term, params = make_term(isl, cam, sensor_model=False, timing=False)
    drive(env, cam, term, params, 30)
    # force env 1's next capture into this step's substeps, then reset env 1 before the read (done on this step)
    cam._next_capture[1] = cam.sensor_time[1] + 0.001
    c0 = int(cam.capture_count[1])
    pushed0 = int(term.frames_pushed[1])
    for _ in range(4):
        cam.update(0.005)
    assert int(cam.capture_count[1]) == c0 + 1                           # the old episode took a frame this step
    cam.reset([1])
    term.reset([1])
    term(env, **params)
    assert int(term.frames_pushed[1]) == 0 and pushed0 > 0               # ... and it was NOT pushed into the new ring
    # without the term reset the stale capture would reach the ring -> the term refuses
    cam._next_capture[2] = cam.sensor_time[2] + 0.001
    for _ in range(4):
        cam.update(0.005)
    cam.reset([2])
    with pytest.raises(RuntimeError, match="previous episode"):
        term(env, **params)


def test_a_lost_frame_is_loud(isl):
    cam = make_cam(isl, n=4, drop=(0.0, 0.0), seed=13)
    env, term, params = make_term(isl, cam, sensor_model=False)
    drive(env, cam, term, params, 5)
    for _ in range(80):                                                  # 0.4 s without a read: >= 4 captures
        cam.update(0.005)
    with pytest.raises(RuntimeError, match="more than once"):
        term(env, **params)


def test_sensor_off_equals_geometry_only_and_timing_off_delivers_at_once(isl):
    n = 6
    h = w = 6
    depth_map = torch.full((h, w), 0.6)
    depth_map[:, 3:] = float("inf")
    depth_map[0, 0] = 1.8                                               # beyond the far gate
    depth_map[3:, :3] = 0.05                                            # a nearer-than-any-near-gate block (not an edge inside)

    def extra(ids, depth):
        return depth_map.expand(len(ids), h, w).clone().unsqueeze(-1)

    cam = make_cam(isl, n=n, shape=(h, w), drop=(0.0, 0.0), cast=CastLog(extra=extra), seed=14)
    env, term, params = make_term(isl, cam, sensor_model=False, timing=False, far_run=1.5)
    assert (term.latency == 0).all()
    outs = drive(env, cam, term, params, 12)
    d, valid = s81m.geometry_only(depth_map.unsqueeze(0), far_run=1.5)
    want = torch.stack([s81m.normalise(d, valid, far_run=1.5, floor=0.15), valid.float()], dim=1)[0]
    # the first capture is delivered the step it lands (timing off): age in [0, one policy step]
    got_any = 0
    for i in range(n):
        assert (term.delivered_age[i] >= 0) and float(term.delivered_age[i]) < 0.02 + 1e-5 + float(1 / cam.fps[i])
        assert torch.equal(outs[-1][i], want)
        got_any += 1
    assert got_any == n and want[1].sum() == 8 + 9                        # 8 leg pixels (the 1.8 m one is gone) + 9 near ones
    assert want[1, 0, 0] == 0.0 and want[1, 5, 0] == 1.0 and want[1, 0, 5] == 0.0 and want[0, 0, 5] == 0.0
    # sensor ON on the same frames differs: the 0.05 m pixel is gated by the near gate
    cam2 = make_cam(isl, n=n, shape=(h, w), drop=(0.0, 0.0), cast=CastLog(extra=extra), seed=14)
    env2, term2, params2 = make_term(isl, cam2, sensor_model=True, timing=False, far_run=1.5, name="cam")
    outs2 = drive(env2, cam2, term2, params2, 12)
    assert (outs2[-1][:, 1, 5, 0] == 0).all() and (outs2[-1][:, 1, 5, 1] == 0).all()


def test_binn2_bins_the_raw_cast_before_the_model(isl):
    n = 3
    h = w = 6
    pat = torch.full((h, w), 0.8)
    pat[0, 0] = float("inf")
    pat[0, 1] = 1.2                                                     # block (0,0): {inf, 1.2, 0.8, 0.8} -> mean over returns

    def extra(ids, depth):
        return pat.expand(len(ids), h, w).clone().unsqueeze(-1)

    cam = make_cam(isl, n=n, shape=(h, w), drop=(0.0, 0.0), cast=CastLog(extra=extra), seed=15)
    env, term, params = make_term(isl, cam, binn=2, sensor_model=False, timing=False)
    assert term.out_shape == (3, 3)
    out = drive(env, cam, term, params, 12)[-1]
    assert out.shape == (n, 2, 3, 3)
    want = (1.2 + 0.8 + 0.8) / 3
    assert float(out[0, 0, 0, 0]) == pytest.approx((want - 0.15) / 1.35, abs=1e-6) and out[0, 1].all()


def test_term_draws_are_private_and_seeded(isl):
    torch.manual_seed(99)
    cam = make_cam(isl, n=10, seed=99)
    state = torch.get_rng_state().clone()
    env, term, params = make_term(isl, cam, sensor_model=True, timing=True)
    drive(env, cam, term, params, 120, reset_at=lambda s: [3] if s == 60 else None)
    assert torch.equal(state, torch.get_rng_state())                    # term + sensor add zero global draws
    cam_b = make_cam(isl, n=10, seed=99)
    _, term_b, _ = make_term(isl, cam_b, sensor_model=True, timing=True)
    cam_c = make_cam(isl, n=10, seed=100)
    _, term_c, _ = make_term(isl, cam_c, sensor_model=True, timing=True)
    base = make_cam(isl, n=10, seed=99)
    _, term_a, _ = make_term(isl, base, sensor_model=True, timing=True)
    assert all(torch.equal(term_a.episode_draws[k], term_b.episode_draws[k]) for k in term_a.episode_draws)
    assert not torch.equal(term_a.episode_draws["latency_s"], term_c.episode_draws["latency_s"])
    # different camera names draw different streams under one seed
    cam_d = make_cam(isl, n=10, seed=99, salt="depth_camera_other")
    _, term_d, _ = make_term(isl, cam_d, sensor_model=True, timing=True, name="cam2")
    assert not torch.equal(term_a.episode_draws["latency_s"], term_d.episode_draws["latency_s"])


def test_term_with_the_full_model_stays_in_range(isl):
    n = 8
    cam = make_cam(isl, n=n, shape=(10, 10), drop=(0.0, 0.0), seed=16, normals=True)
    env, term, params = make_term(isl, cam, sensor_model=True, timing=True, grazing=True, far_run=1.5)
    outs = drive(env, cam, term, params, 150)
    o = torch.stack(outs)
    assert o.shape == (150, n, 2, 10, 10) and torch.isfinite(o).all()
    assert (o[:, :, 0] >= 0).all() and (o[:, :, 0] <= 1).all()
    assert set(o[:, :, 1].unique().tolist()) <= {0.0, 1.0}
    assert (o[:, :, 0][o[:, :, 1] == 0] == 0).all()                     # invalid -> depth channel exactly 0
    assert o[:, :, 1].mean() > 0.5                                      # a flat 0.2-0.25 m plane is mostly valid


# ----------------------------------------------------------------------------------- extrinsics
@pytest.fixture(scope="module")
def mu(isl):
    if isl.math_utils is None:
        pytest.skip("needs the IsaacLab install (isaaclab/utils/math.py is pure torch): the convention proof is checked "
                    "against the real conversion")
    return isl.math_utils


def _jitter_setup(isl, n=64, names=("depth_camera_side_hwleft", "depth_camera_end_hwrear")):
    torch.manual_seed(7)               # the event's private generator is seeded from torch.initial_seed()
    rig = s81.rig_cameras("R_S1_E1")
    cams = {}
    for nm in names:
        role = nm[len("depth_camera_"):]
        spec = rig[role]
        cfg = SimpleNamespace(offset=SimpleNamespace(pos=spec["pos"], rot=spec["rot"], convention="ros"))
        pos, q_w = isl.depth.nominal_offset_world(cfg, "cpu")
        cams[nm] = SimpleNamespace(cfg=cfg, device="cpu", _offset_pos=pos.expand(n, 3).clone(),
                                   _offset_quat=q_w.expand(n, 4).clone(), spec=spec, pos=pos, q_w=q_w)
    env = FakeEnv(cams, n)
    cfg = SimpleNamespace(params=dict(sensor_names=names, pos_jitter_m=0.005, rot_jitter_deg=2.0))
    return env, isl.depth.s81_extrinsic_jitter(cfg, env), cams, names


def test_extrinsic_jitter_bounds_and_body_frame_composition(isl, mu):
    env, ev, cams, names = _jitter_setup(isl, n=400)
    torch.manual_seed(3)
    state = torch.get_rng_state().clone()
    ev(env, None, names, 0.005, 2.0)
    assert torch.equal(state, torch.get_rng_state())                    # private generator
    for nm in names:
        c = cams[nm]
        dp = c._offset_pos - c.pos
        assert dp.abs().max() <= 0.005 + 1e-7 and dp.abs().max() > 0.004 and torch.allclose(dp, ev.pos_jitter[nm], atol=1e-7)
        assert (dp.mean(0).abs() < 0.0007).all()
        ang = ev.rot_jitter[nm]
        assert ang.abs().max() <= math.radians(2.0) + 1e-7 and ang.abs().max() > math.radians(1.8)
        # the proof: converting the stored (world-convention) quaternion back to ROS gives q_jit (x) q_ros_nominal
        q_ros = mu.convert_camera_frame_orientation_convention(c._offset_quat, origin="world", target="ros")
        q_jit = mu.quat_from_euler_xyz(ang[:, 0], ang[:, 1], ang[:, 2])
        want = mu.quat_mul(q_jit, torch.tensor([c.spec["rot"]], dtype=torch.float32).expand(len(ang), 4))
        dot = (q_ros * want).sum(-1).abs()
        assert (dot > 1 - 1e-6).all()
        # the camera axes in the BODY frame move by the jitter rotation: optical axis within sqrt(3) * 2 deg
        fwd_nom = torch.tensor(composed_axes(c.spec["rot"])["forward"], dtype=torch.float32)
        fwd = mu.quat_apply(q_ros, torch.tensor([[0.0, 0.0, 1.0]]).expand(len(ang), 3))
        dev = torch.rad2deg(torch.acos((fwd * fwd_nom).sum(-1).clamp(-1, 1)))
        assert dev.max() <= math.sqrt(3) * 2.0 + 0.01 and dev.max() > 0.5
        # and a pure rotation about the BODY z axis (yaw) rotates the forward axis about z
        q_z = mu.quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([0.0349]))
        q_w2 = mu.quat_mul(q_z, c.q_w.unsqueeze(0))
        f2 = mu.quat_apply(mu.convert_camera_frame_orientation_convention(q_w2, origin="world", target="ros"),
                           torch.tensor([[0.0, 0.0, 1.0]]))[0]
        assert float(f2[2]) == pytest.approx(float(fwd_nom[2]), abs=1e-6)       # z unchanged: rotation about body z


def test_extrinsic_jitter_is_around_the_nominal_pose_every_reset_and_per_env(isl, mu):
    env, ev, cams, names = _jitter_setup(isl, n=50)
    for _ in range(30):                                                   # 30 resets of everyone: no random walk
        ev(env, torch.arange(50), names, 0.005, 2.0)
    c = cams[names[0]]
    assert (c._offset_pos - c.pos).abs().max() <= 0.005 + 1e-7
    # subset reset touches only those envs
    before = c._offset_pos.clone(), c._offset_quat.clone()
    ev(env, torch.tensor([3, 7]), names, 0.005, 2.0)
    same = [i for i in range(50) if i not in (3, 7)]
    assert torch.equal(c._offset_pos[same], before[0][same]) and torch.equal(c._offset_quat[same], before[1][same])
    assert not torch.equal(c._offset_pos[[3, 7]], before[0][[3, 7]])
    ev(env, torch.tensor([], dtype=torch.long), names, 0.005, 2.0)       # empty reset is a no-op
    assert torch.equal(c._offset_pos[same], before[0][same])
    # independent per camera and per axis
    a, b = ev.pos_jitter[names[0]], ev.pos_jitter[names[1]]
    assert not torch.equal(a, b)
    corr = torch.corrcoef(torch.cat([a, b], dim=1).T)                     # 6 columns: cam0 xyz, cam1 xyz
    assert (corr - torch.eye(6)).abs().max() < 0.5
    # something else writing the camera pose before the first jitter is detected
    env2, ev2, cams2, names2 = _jitter_setup(isl, n=4)
    cams2[names2[0]]._offset_pos[0, 0] += 0.01
    with pytest.raises(RuntimeError, match="differ from its cfg"):
        ev2(env2, None, names2, 0.005, 2.0)
    with pytest.raises(ValueError, match="empty"):
        isl.depth.s81_extrinsic_jitter(SimpleNamespace(params=dict(sensor_names=(), pos_jitter_m=0.005, rot_jitter_deg=2.0)),
                                       FakeEnv({}, 1))


def test_nominal_offset_world_matches_the_sensors_own_conversion(isl, mu):
    spec = s81.rig_cameras("R_S2_E2")["side_hwright"]
    cfg = SimpleNamespace(offset=SimpleNamespace(pos=spec["pos"], rot=spec["rot"], convention="ros"))
    pos, q_w = isl.depth.nominal_offset_world(cfg, "cpu")
    ref = mu.convert_camera_frame_orientation_convention(torch.tensor([spec["rot"]], dtype=torch.float32),
                                                         origin="ros", target="world")[0]
    assert torch.equal(q_w, ref) and pos.tolist() == pytest.approx(list(spec["pos"]), abs=1e-7)
    # ros -> world is a right-multiplication by a constant: R_world = R_ros C (the proof's premise), for any rotation
    q1 = torch.tensor([spec["rot"]], dtype=torch.float32)
    qa = mu.quat_from_euler_xyz(torch.tensor([0.3]), torch.tensor([-0.2]), torch.tensor([1.1]))
    c1 = mu.quat_mul(mu.quat_conjugate(q1), mu.convert_camera_frame_orientation_convention(q1, origin="ros", target="world"))
    q2 = mu.quat_mul(qa, q1)
    c2 = mu.quat_mul(mu.quat_conjugate(q2), mu.convert_camera_frame_orientation_convention(q2, origin="ros", target="world"))
    assert (c1 * c2).sum().abs() > 1 - 1e-6


# ----------------------------------------------------------------------------------- the rig builder and the tripwire
def _fake_env_cfg(dt=0.005, decimation=4, events=None):
    v0 = {a: object() for a in s81.V0_CAMERA_ATTRS}
    scene = SimpleNamespace(**v0)
    obs = SimpleNamespace(**{g: object() for g in s81.V0_DEPTH_GROUPS}, policy=object())
    return SimpleNamespace(sim=SimpleNamespace(dt=dt), decimation=decimation, scene=scene, observations=obs,
                           events=events if events is not None else SimpleNamespace(random_camera_position=None,
                                                                                    other=SimpleNamespace(params={})))


def _env(rig, **kw):
    e = {s81.CAMERA_RIG_VAR: rig}
    e.update({k: str(v) for k, v in kw.items()})
    return e


def test_apply_s81_rig_swaps_cameras_groups_and_events(isl, capsys):
    cfg = _fake_env_cfg()
    knobs = isl.rig.apply_s81_rig(cfg, _env("R_S2_E1"))
    assert knobs["rig"] == "R_S2_E1"
    for a in s81.V0_CAMERA_ATTRS:
        assert getattr(cfg.scene, a) is None
    for g in s81.V0_DEPTH_GROUPS:
        assert getattr(cfg.observations, g) is None
    rig = s81.rig_cameras("R_S2_E1")
    for role, spec in rig.items():
        cam = getattr(cfg.scene, spec["attr"])
        assert type(cam).__name__ == "PhasedMultiMeshRayCasterCameraCfg"
        assert cam.rng_salt == spec["attr"] and cam.update_period == 0.0 and cam.capture_on_physics_step is True
        assert cam.prim_path == "{ENV_REGEX_NS}/Robot/chassis/body" and cam.offset.convention == "ros"
        assert tuple(cam.offset.pos) == spec["pos"] and tuple(cam.offset.rot) == spec["rot"]
        assert cam.data_types == ["distance_to_camera", "normals"] and cam.max_distance == 3.4
        assert cam.depth_clipping_behavior == "none" and cam.update_mesh_ids is False
        assert (cam.pattern_cfg.height, cam.pattern_cfg.width) == (100, 100)
        assert [r.prim_expr for r in cam.mesh_prim_paths] == list(s81.FULL_TARGETS)
        assert [(r.track_mesh_transforms, r.is_shared) for r in cam.mesh_prim_paths] == [(False, False)] + [(True, True)] * 25
        group = getattr(cfg.observations, spec["group"])
        term = group.depth_image
        assert term.func is isl.depth.s81_depth_image
        assert term.params["sensor_cfg"].name == spec["attr"] and term.params["far_run"] == 1.5
        assert (term.params["binn"], term.params["sensor_model"], term.params["timing"], term.params["grazing"]) == (1, True, True, True)
    assert spec["group"] not in s81.V0_DEPTH_GROUPS and all(g.startswith("depth_") for g in s81.DEPTH_GROUPS)
    ev = cfg.events.s81_extrinsics
    assert ev.mode == "reset" and ev.func is isl.depth.s81_extrinsic_jitter
    assert ev.params == dict(sensor_names=tuple(s81.CAMERA_ATTRS), pos_jitter_m=0.005, rot_jitter_deg=2.0)
    out = capsys.readouterr().out
    assert "[KNOB] KRABBY_OMNI_CAMERA_RIG=R_S2_E1 consumed" in out and "[S81] rig R_S2_E1" in out
    s81.check_s81_scene_cameras(cfg.scene, "R_S2_E1")


def test_apply_s81_rig_knob_variants(isl):
    cfg = _fake_env_cfg()
    isl.rig.apply_s81_rig(cfg, _env("R_S4_E2", KRABBY_OMNI_S81_BINN=2, KRABBY_OMNI_S81_FAR_RUN=2.0,
                                    KRABBY_OMNI_S81_TARGETS="culled_side", KRABBY_OMNI_S81_SENSOR="off",
                                    KRABBY_OMNI_S81_TIMING="off", KRABBY_OMNI_S81_GRAZING="off",
                                    KRABBY_OMNI_S81_FOV="alt", KRABBY_OMNI_S81_EXTRINSICS="off"))
    assert not hasattr(cfg.events, "s81_extrinsics")
    cam = cfg.scene.depth_camera_side_hwleft
    assert cam.data_types == ["distance_to_camera"] and len(cam.mesh_prim_paths) == 14
    assert len(cfg.scene.depth_camera_end_hwrear.mesh_prim_paths) == 10
    assert cam.pattern_cfg.vertical_aperture == pytest.approx(s81.aperture(66.6))
    p = cfg.observations.depth_side_hwleft.depth_image.params
    assert (p["binn"], p["far_run"], p["sensor_model"], p["timing"], p["grazing"]) == (2, 2.0, False, False, False)
    s81.check_s81_scene_cameras(cfg.scene, "R_S4_E2", fov="alt", targets="culled_side", grazing=False)
    # every rig builds and passes the tripwire
    for rig in s81.RIGS:
        c = _fake_env_cfg()
        isl.rig.apply_s81_rig(c, _env(rig))


def test_apply_s81_rig_refusals(isl):
    with pytest.raises(ValueError, match="v0 rig"):
        isl.rig.apply_s81_rig(_fake_env_cfg(), {})
    with pytest.raises(ValueError, match="fps_max"):
        isl.rig.apply_s81_rig(_fake_env_cfg(dt=0.01, decimation=6), _env("R_S1_E1"))
    with pytest.raises(ValueError, match="random_camera_position"):
        isl.rig.apply_s81_rig(_fake_env_cfg(events=SimpleNamespace(random_camera_position=object())), _env("R_S1_E1"))
    evs = SimpleNamespace(random_camera_position=None,
                          nudge=SimpleNamespace(params={"sensor_cfg": SimpleNamespace(name="depth_camera_end_hwrear")}))
    with pytest.raises(ValueError, match="targets camera"):
        isl.rig.apply_s81_rig(_fake_env_cfg(events=evs), _env("R_S1_E1"))
    evs2 = SimpleNamespace(random_camera_position=None,
                           nudge=SimpleNamespace(params={"sensor_cfg": SimpleNamespace(name="depth_camera_left")}))
    with pytest.raises(ValueError, match="targets camera"):
        isl.rig.apply_s81_rig(_fake_env_cfg(events=evs2), _env("R_S1_E1"))
    with pytest.raises(ValueError):
        isl.rig.apply_s81_rig(_fake_env_cfg(), {s81.S81_BINN_VAR: "2"})           # a stray s81 knob with no rig
    with pytest.raises(ValueError, match="link prim"):
        isl.rig.ray_targets(["{ENV_REGEX_NS}/Robot"])
    with pytest.raises(ValueError, match="link prim"):
        isl.rig.ray_targets(["{ENV_REGEX_NS}/Robot/chassis/body/some_mesh"])
    assert len(isl.rig.ray_targets(s81.FULL_TARGETS)) == 26


def test_the_v0_student_groups_are_gone_so_a_student_run_fails_loudly(isl):
    cfg = _fake_env_cfg()
    isl.rig.apply_s81_rig(cfg, _env("R_S1_E1"))
    names = set(vars(cfg.observations))
    assert {g for g in names if getattr(cfg.observations, g) is not None and g.startswith("depth_")} == set(s81.DEPTH_GROUPS)
    assert all(getattr(cfg.observations, g) is None for g in s81.V0_DEPTH_GROUPS)


def _built(isl, rig="R_S1_E1", **env):
    cfg = _fake_env_cfg()
    isl.rig.apply_s81_rig(cfg, _env(rig, **env))
    return cfg.scene


@pytest.mark.parametrize("label", ["yaw", "swap", "pitch", "roll", "robot_target", "child_mesh", "ground_tracked", "v0_leftover",
                                   "max_distance", "clipping", "grid", "aperture", "focal", "pos", "convention", "fps", "drop",
                                   "salt", "lazy", "mesh_ids", "data_types", "prim", "target_dropped", "missing", "culled_wrong"])
def test_scene_tripwire_catches_every_drift(isl, label):
    scene = _built(isl)
    s81.check_s81_scene_cameras(scene, "R_S1_E1")           # the clean build passes
    L, R, F, B = (scene.depth_camera_side_hwleft, scene.depth_camera_side_hwright, scene.depth_camera_end_hwfront,
                  scene.depth_camera_end_hwrear)
    T = isl.rig._TargetCfg
    edits = {
        "yaw": lambda: setattr(L.offset, "rot", s81.camera_quat(-110.0 + 3.0, 70.0)),
        "swap": lambda: setattr(L.offset, "rot", tuple(R.offset.rot)),
        "pitch": lambda: setattr(F.offset, "rot", s81.camera_quat(180.0, 61.0)),
        "roll": lambda: setattr(B.offset, "rot", s81.quat_mul(B.offset.rot, (math.cos(0.05), 0.0, 0.0, math.sin(0.05)))),
        "robot_target": lambda: setattr(B, "mesh_prim_paths", [T(prim_expr="/World/ground", track_mesh_transforms=False),
                                                              T(prim_expr="{ENV_REGEX_NS}/Robot", track_mesh_transforms=True, is_shared=True)]),
        "child_mesh": lambda: B.mesh_prim_paths.__setitem__(
            3, T(prim_expr="{ENV_REGEX_NS}/Robot/Leg_FL/FL_Hip/mesh", track_mesh_transforms=True, is_shared=True)),
        "ground_tracked": lambda: setattr(B.mesh_prim_paths[0], "track_mesh_transforms", True),
        "v0_leftover": lambda: setattr(scene, "depth_camera_front", object()),
        "max_distance": lambda: setattr(L, "max_distance", 3.0),
        "clipping": lambda: setattr(L, "depth_clipping_behavior", "max"),
        "grid": lambda: setattr(L.pattern_cfg, "width", 50),
        "aperture": lambda: setattr(R.pattern_cfg, "horizontal_aperture", 20.0),
        "focal": lambda: setattr(R.pattern_cfg, "focal_length", 24.0),
        "pos": lambda: setattr(L.offset, "pos", (0.146, -0.641, -0.134)),
        "convention": lambda: setattr(L.offset, "convention", "world"),
        "fps": lambda: setattr(L, "fps_range", (7.0, 19.0)),
        "drop": lambda: setattr(L, "frame_drop_range", (0.0, 0.2)),
        "salt": lambda: setattr(L, "rng_salt", "depth_camera_side_hwright"),
        "lazy": lambda: setattr(L, "capture_on_physics_step", False),
        "mesh_ids": lambda: setattr(L, "update_mesh_ids", True),
        "data_types": lambda: setattr(L, "data_types", ["distance_to_camera"]),
        "prim": lambda: setattr(L, "prim_path", "{ENV_REGEX_NS}/Robot"),
        "target_dropped": lambda: L.mesh_prim_paths.pop(),
        "missing": lambda: delattr(scene, "depth_camera_end_hwrear"),
        "culled_wrong": lambda: setattr(L, "mesh_prim_paths", isl.rig.ray_targets(s81.targets_for("hwleft", "culled_side"))),
    }
    edits[label]()
    with pytest.raises(ValueError, match="drifted"):
        s81.check_s81_scene_cameras(scene, "R_S1_E1")


def test_tripwire_axis_tolerance_is_1e6():
    spec = s81.camera_spec((0, 0, 0), 110.0, 70.0)
    assert s81.axis_errors("c", spec["rot"], 110.0, 70.0) == []
    q = s81.quat_mul(spec["rot"], (math.cos(5e-6), 0.0, 0.0, math.sin(5e-6)))      # 1e-5 rad roll about the optical axis
    assert s81.axis_errors("c", q, 110.0, 70.0)
    tiny = s81.quat_mul(spec["rot"], (math.cos(1e-8), 0.0, 0.0, math.sin(1e-8)))
    assert s81.axis_errors("c", tiny, 110.0, 70.0) == []
    assert s81.AXIS_TOL == 1e-6


def test_add_probe_cameras_and_registry_rows(isl):
    scene = SimpleNamespace(existing=1)
    rows = [
        isl.rig.probe_camera("probe_S1_hwleft", "S1", "hwleft", update_mesh_ids=True),
        isl.rig.probe_camera("probe_S3_hwright", "S3", "hwright", toe_deg=10.0, pitch_deg=50.0, grid=50, fov="alt",
                             targets="culled_side", data_types=["distance_to_image_plane"]),
        isl.rig.probe_camera("probe_E2_hwrear", "E2", "hwrear", pitch_deg=45.0, targets="culled_side"),
        ("tuple_cam", (0.0, 0.5, -0.2), 90.0, 60.0, (20, 30), (70.0, 60.0), "full", ["distance_to_camera"], False),
    ]
    cfgs = isl.rig.add_probe_cameras(scene, rows)
    assert list(cfgs) == ["probe_S1_hwleft", "probe_S3_hwright", "probe_E2_hwrear", "tuple_cam"]
    assert all(getattr(scene, k) is v for k, v in cfgs.items())
    a, b, c, d = cfgs.values()
    assert a.update_mesh_ids is True and a.rng_salt == "probe_S1_hwleft" and len(a.mesh_prim_paths) == 26
    assert b.pattern_cfg.height == b.pattern_cfg.width == 50 and len(b.mesh_prim_paths) == 14
    assert b.data_types == ["distance_to_image_plane"] and tuple(b.offset.pos) == (0.0, 0.50, -0.184)
    assert len(c.mesh_prim_paths) == 10 and (d.pattern_cfg.height, d.pattern_cfg.width) == (20, 30)
    assert axes_ok(b, 90.0 + 10.0, 50.0)
    # eager / lazy and plain cameras
    p = isl.rig.add_probe_cameras(SimpleNamespace(), [isl.rig.probe_camera("n", "S1", "hwright")], phased=False)["n"]
    assert type(p).__name__ == "MultiMeshRayCasterCameraCfg" and not hasattr(p, "rng_salt")
    lz = isl.rig.add_probe_cameras(SimpleNamespace(), [isl.rig.probe_camera("n", "S1", "hwright")],
                                   capture_on_physics_step=False, fps_range=(15.0, 15.0), frame_drop_range=(0.0, 0.0))["n"]
    assert lz.capture_on_physics_step is False and lz.fps_range == (15.0, 15.0)
    with pytest.raises(ValueError, match="already exists"):
        isl.rig.add_probe_cameras(scene, [isl.rig.probe_camera("existing", "S1", "hwright")])
    with pytest.raises(ValueError, match="hardware side"):
        isl.rig.add_probe_cameras(SimpleNamespace(), [{"name": "x", "lens": (0, 0.6, 0), "yaw_deg": 90.0, "pitch_down_deg": 60.0,
                                                       "targets": "culled_side"}])
    with pytest.raises(ValueError, match="unknown probe target mode"):
        isl.rig.add_probe_cameras(SimpleNamespace(), [{"name": "x", "lens": (0, 0.6, 0), "yaw_deg": 90.0, "pitch_down_deg": 60.0,
                                                       "targets": "some"}])
    with pytest.raises(ValueError, match="no toe"):
        isl.rig.probe_camera("n", "E1", "hwrear", toe_deg=10.0)
    # a probe camera whose cfg drifts from its spec is caught by the probe tripwire
    spec = s81.camera_spec((0.0, 0.5, -0.2), 90.0, 60.0)
    bad = isl.rig.s81_camera_cfg(spec, targets=s81.FULL_TARGETS, data_types=["distance_to_camera"], rng_salt="z")
    bad.offset.pos = (0.0, 0.51, -0.2)
    with pytest.raises(ValueError, match="drifted from its spec"):
        s81.check_probe_camera("z", bad, spec, s81.FULL_TARGETS)


def axes_ok(cam, yaw, pitch):
    return s81.axis_errors("probe", cam.offset.rot, yaw, pitch) == []


# =========================================================================================== 9. the mixed student rig
MIXED = "M_ZED_S2_E1"
#: experiments/2026-10-27_s81_student/probes/cams.json (the CPU probe's own poses; lens error 0):
#: S2rot|hwright -> s81_left, S2rot|hwleft -> s81_right, E1|hwfront -> s81_rear. (lens, yaw, pitch)
PROBE_CAMS = {
    "s81_left": ((-0.146, 0.55, -0.184), 70.0, 60.0),
    "s81_right": ((-0.146, -0.55, -0.184), -70.0, 60.0),
    "s81_rear": ((-0.381, 0.0, -0.133), 180.0, 60.0),
}
PROBE_CAMS_JSON = OMNI / "experiments/2026-10-27_s81_student/probes/cams.json"
_RZ180 = np.diag([-1.0, -1.0, 1.0])


def test_yaml_parity_mixed_rig(yml):
    assert yml["version"] == s81.SPEC_VERSION == "s81-v2"
    m = yml["mixed_rigs"]
    assert tuple(k for k in m if k.startswith("M_")) == s81.MIXED_RIGS
    assert "(x, y, z) -> (-x, -y, z)" in m["side_rotation_rule"] and "(-180, 180]" in m["side_rotation_rule"]
    rig = m[MIXED]
    assert rig["k_order"] == ["front", *s81.MIXED_ROLES]
    assert "(0.37, 0, 0.10), yaw 0, pitch 55, 58 x 87, 2 m" in rig["front"]
    cams = s81.mixed_rig_cameras(MIXED)
    assert tuple(rig["cameras"]) == tuple(cams) == s81.MIXED_ROLES
    for role, c in cams.items():
        y = rig["cameras"][role]
        assert tuple(y["lens"]) == c["pos"] and float(y["yaw_deg"]) == c["yaw_deg"], role
        assert float(y["pitch_deg"]) == c["pitch_down_deg"] and float(y["toe_deg"]) == c["toe_deg"], role
        assert (y["sim_side"], y["hw"]) == s81.MIXED_ROLE_MOUNTS[role][1:] and y["hw"] == c["hw"], role
    assert MIXED in yml["knob"]["values"]


def test_wrap_yaw_lands_in_the_half_open_interval():
    for raw, want in ((0.0, 0.0), (70.0, 70.0), (180.0, 180.0), (-180.0, 180.0), (290.0, -70.0), (-290.0, 70.0),
                      (540.0, 180.0), (-540.0, 180.0), (360.0, 0.0), (-360.0, 0.0), (179.5, 179.5), (-179.5, -179.5)):
        got = s81.wrap_yaw(raw)
        assert got == want and -180.0 < got <= 180.0, (raw, got)
    assert math.copysign(1.0, s81.wrap_yaw(-360.0)) == 1.0                      # no signed zero


@pytest.mark.parametrize("cand", SIDE_CANDS)
@pytest.mark.parametrize("sim_side", ("+y", "-y"))
def test_rotated_side_pose_is_the_opposite_pose_turned_180_about_z(cand, sim_side):
    p = s81.rotated_side_pose(cand, sim_side)
    src = s81.side_pose(cand, "hwleft" if sim_side == "+y" else "hwright")
    sgn = 1.0 if sim_side == "+y" else -1.0
    toe, pitch = p["toe_deg"], p["pitch_down_deg"]
    assert (toe, pitch) == (src["toe_deg"], src["pitch_down_deg"])
    # the lens: (x, y, z) -> (-x, -y, z), on its own side
    assert np.array_equal(_RZ180 @ np.array(src["lens"]), np.array(p["lens"])) and p["lens"][1] * sgn > 0.0
    # the yaw: +-(90 - toe), in (-180, 180]
    assert p["yaw_deg"] == pytest.approx(sgn * (90.0 - toe), abs=1e-12) and -180.0 < p["yaw_deg"] <= 180.0
    # every body-frame camera axis is the source axis turned 180 deg about z (independent of the yaw arithmetic)
    got = composed_axes(s81.camera_spec(p["lens"], p["yaw_deg"], pitch)["rot"])
    ref = composed_axes(s81.camera_spec(src["lens"], src["yaw_deg"], pitch)["rot"])
    for axis in ("forward", "right", "down"):
        assert np.abs(got[axis] - _RZ180 @ ref[axis]).max() <= 1e-6, (cand, sim_side, axis)
        assert np.abs(got[axis] - closed_form_axes(p["yaw_deg"], pitch)[axis]).max() <= 1e-6
    # looks outward on its side; the toe now turns the axis toward +x (the ZED end); roll 0
    assert got["forward"][1] * sgn > 0.0 and abs(got["right"][2]) < 1e-6 and got["down"][2] < 0.0
    assert got["forward"][0] > 0.05 if toe > 0 else abs(got["forward"][0]) < 1e-6


def test_rotated_side_pose_refusals():
    for bad in ("left", "+x", "hwright", "y", ""):
        with pytest.raises(ValueError, match="sim side"):
            s81.rotated_side_pose("S2", bad)
    with pytest.raises(ValueError):
        s81.rotated_side_pose("S9", "+y")
    with pytest.raises(ValueError, match="mixed rig"):
        s81.mixed_rig_cameras("R_S2_E1")
    with pytest.raises(ValueError):
        s81.rig_cameras(MIXED)                                                 # a mixed rig is not a four-camera rig
    assert s81.mixed_rig_mounts(MIXED) == ("S2", "E1")
    for bad in ("m_zed_s2_e1", "M_ZED_S2_E2", "M_ZED_S2", "M_S2_E1", "ZED"):
        with pytest.raises(ValueError, match="KRABBY_OMNI_CAMERA_RIG"):
            s81.parse_camera_knobs({s81.CAMERA_RIG_VAR: bad})


def test_mixed_rig_cameras_match_the_probe_literals_and_layout():
    cams = s81.mixed_rig_cameras(MIXED)
    assert tuple(cams) == s81.MIXED_ROLES == ("s81_left", "s81_right", "s81_rear")
    assert set(cams["s81_left"]) == set(s81.rig_cameras("R_S2_E1")["side_hwleft"])    # the same spec keys
    for role, (lens, yaw, pitch) in PROBE_CAMS.items():
        c = cams[role]
        assert c["pos"] == lens and c["yaw_deg"] == yaw and c["pitch_down_deg"] == pitch, role    # exact (lens error 0)
        assert c["rot"] == s81.camera_quat(yaw, pitch)
        got, want = composed_axes(c["rot"]), closed_form_axes(yaw, pitch)
        for axis in ("forward", "right", "down"):
            assert np.abs(got[axis] - want[axis]).max() <= 1e-6, (role, axis)
        assert (c["hfov_deg"], c["vfov_deg"], c["height"], c["width"]) == (70.0, 60.0, 100, 100)
    assert [c["attr"] for c in cams.values()] == list(s81.MIXED_CAMERA_ATTRS) == [
        "depth_camera_s81_left", "depth_camera_s81_right", "depth_camera_s81_rear"]
    assert [c["group"] for c in cams.values()] == list(s81.MIXED_DEPTH_GROUPS) == [
        "depth_s81_left", "depth_s81_right", "depth_s81_rear"]
    assert [c["hw"] for c in cams.values()] == ["hwright", "hwleft", "hwfront"]
    assert [c["candidate"] for c in cams.values()] == ["S2", "S2", "E1"]
    assert [c["toe_deg"] for c in cams.values()] == [20.0, 20.0, 0.0]
    # v0's names: left = +y, right = -y, rear = -x (omni_student_spec); every optical axis leaves through that face
    v0 = SPEC.camera_specs()
    for role, name in (("s81_left", "left"), ("s81_right", "right"), ("s81_rear", "rear")):
        f = composed_axes(cams[role]["rot"])["forward"]
        v0_f = np.array(SPEC.YAML_OPTICAL_AXES[name])
        assert float(f[:2] @ v0_f[:2]) > 0.0 and float(np.sign(cams[role]["pos"][:2]) @ np.sign(v0[name]["pos"][:2])) > 0
    # the ray targets follow the hardware label: full = 26; culled = the camera's own side / end row
    for role, c in cams.items():
        assert c["targets"] == s81.FULL_TARGETS
    culled = s81.mixed_rig_cameras(MIXED, targets="culled_side")
    for role, axis, sgn, n in (("s81_left", 1, 1.0, 14), ("s81_right", 1, -1.0, 14), ("s81_rear", 0, -1.0, 10)):
        t = culled[role]["targets"]
        legs = {x.split("/")[-2][len("Leg_"):] for x in t[2:]}
        assert len(t) == n and all(s81.LEG_AXES_XY[g][axis] * sgn > 0 for g in legs), (role, legs)
        assert all(s81.LEG_AXES_XY[g][axis] * cams[role]["pos"][axis] > 0 for g in legs)
    assert s81.mixed_rig_cameras(MIXED, fov="alt")["s81_rear"]["hfov_deg"] == 66.6
    # the probe file itself, when present (it is a campaign artefact, the literals above are the pin)
    if PROBE_CAMS_JSON.is_file():
        import json
        rows = {r["name"].split("|t")[0]: r for r in json.loads(PROBE_CAMS_JSON.read_text())}
        for role, key in (("s81_left", "S2rot|hwright"), ("s81_right", "S2rot|hwleft"), ("s81_rear", "E1|hwfront")):
            r = rows[key]
            assert (tuple(r["lens"]), float(r["yaw"]), float(r["pitch"])) == PROBE_CAMS[role] and r["spec_err_mm"] == 0.0


def test_mixed_rig_lenses_are_outside_the_body_cube(usda):
    half = [s / 2 for s in _attr_floats(usda["/krabby/chassis/body"], "xformOp:scale")]
    for role, c in s81.mixed_rig_cameras(MIXED).items():
        assert _outside_margin(c["pos"], half) > 0.005, (role, c["pos"])


def test_the_v0_front_spec_is_untouched():
    front = SPEC.camera_specs()["front"]
    assert front["pos"] == (0.37, 0.0, 0.10) and (front["yaw_deg"], front["pitch_down_deg"]) == (0.0, 55.0)
    assert (front["hfov_deg"], front["vfov_deg"], front["height"], front["width"]) == (110.0, 70.0, 58, 87)
    assert front["sensor"] == "ZED 2i (2.1 mm)" and SPEC.MAX_DISTANCE_M == 2.0 and SPEC.MESH_PRIM_PATHS == ("/World/ground",)
    assert SPEC.UPDATE_PERIOD_S == 0.02 and SPEC.CAMERA_NAMES == ("front", "left", "right", "rear")
    assert (s81.V0_FRONT_NAME, s81.V0_FRONT_ATTR, s81.V0_FRONT_GROUP) == ("front", "depth_camera_front", "depth_front")
    assert s81.V0_UPDATE_PERIOD_S == 0.02
    import inspect
    assert inspect.signature(SPEC.check_scene_cameras).parameters["names"].default == SPEC.CAMERA_NAMES


def _v0_camera(name: str):
    """A stand-in of the v0 student scene's ``RayCasterCameraCfg`` for ``name`` (crab_hex_omni_scene_cfg._student_camera)."""
    c = SPEC.camera_specs()[name]
    return SimpleNamespace(
        prim_path=SPEC.CAMERA_PRIM_PATH, data_types=["distance_to_camera"], depth_clipping_behavior="max",
        offset=SimpleNamespace(pos=tuple(c["pos"]), rot=tuple(c["rot"]), convention="ros"),
        pattern_cfg=SimpleNamespace(height=58, width=87, focal_length=SPEC.FOCAL_LENGTH,
                                    horizontal_aperture=c["horizontal_aperture"], vertical_aperture=c["vertical_aperture"]),
        max_distance=2.0, mesh_prim_paths=["/World/ground"], update_period=0.0)


def _snap_v0_camera(cam) -> tuple:
    """Every field of a v0 camera stand-in but ``update_period``."""
    p = cam.pattern_cfg
    return (cam.prim_path, list(cam.data_types), cam.depth_clipping_behavior, tuple(cam.offset.pos), tuple(cam.offset.rot),
            cam.offset.convention, p.height, p.width, p.focal_length, p.horizontal_aperture, p.vertical_aperture,
            cam.max_distance, list(cam.mesh_prim_paths))


def test_check_scene_cameras_names_subset():
    full = SimpleNamespace(**{f"depth_camera_{n}": _v0_camera(n) for n in SPEC.CAMERA_NAMES})
    SPEC.check_scene_cameras(full)                                              # default: all four
    SPEC.check_scene_cameras(full, names=SPEC.CAMERA_NAMES)
    zed_only = SimpleNamespace(depth_camera_front=_v0_camera("front"), depth_camera_left=None)
    with pytest.raises(ValueError, match="depth_camera_left is missing"):
        SPEC.check_scene_cameras(zed_only)                                      # default unchanged: all four required
    SPEC.check_scene_cameras(zed_only, names=("front",))
    zed_only.depth_camera_front.offset.pos = (0.37, 0.0, 0.11)
    with pytest.raises(ValueError, match="drifted"):
        SPEC.check_scene_cameras(zed_only, names=("front",))
    with pytest.raises(ValueError, match="missing"):
        SPEC.check_scene_cameras(SimpleNamespace(), names=("front",))
    for bad in ((), ("zed",), ("front", "s81_left")):
        with pytest.raises(ValueError, match="subset"):
            SPEC.check_scene_cameras(full, names=bad)


def test_student_layout_v0_mixed_binn2_and_refused():
    for env in ({}, {s81.CAMERA_RIG_VAR: "v0"}, {s81.CAMERA_RIG_VAR: " "}):
        lay = s81.student_layout(env)
        assert lay == {"rig": "v0", "depth_groups": ["depth_front", "depth_left", "depth_right", "depth_rear"],
                       "s81_groups": [], "s81_shape": None, "camera_knobs": s81.parse_camera_knobs(env)}
        assert lay["depth_groups"] == list(SPEC.DEPTH_GROUPS)
    with pytest.raises(ValueError, match=s81.S81_BINN_VAR):
        s81.student_layout({s81.S81_BINN_VAR: "2"})                             # a stray s81 knob under v0
    lay = s81.student_layout({s81.CAMERA_RIG_VAR: MIXED})
    assert lay["rig"] == MIXED and lay["depth_groups"] == ["depth_front"]
    assert lay["s81_groups"] == ["depth_s81_left", "depth_s81_right", "depth_s81_rear"]
    assert lay["s81_groups"] == [c["group"] for c in s81.mixed_rig_cameras(MIXED).values()]   # the builder's groups
    assert lay["s81_shape"] == [s81.S81_CHANNELS, 100, 100] == [2, 100, 100]
    assert set(lay["camera_knobs"]) == {"rig", "far_run", "binn", "targets", "sensor", "timing", "grazing", "fov",
                                        "extrinsics"} and lay["camera_knobs"]["rig"] == MIXED
    env2 = {s81.CAMERA_RIG_VAR: MIXED, s81.S81_BINN_VAR: "2", s81.S81_FAR_RUN_VAR: "2.0", s81.S81_SENSOR_VAR: "off"}
    lay2 = s81.student_layout(env2)
    assert lay2["s81_shape"] == [2, 50, 50] and lay2["camera_knobs"] == s81.parse_camera_knobs(env2)
    assert (lay2["camera_knobs"]["far_run"], lay2["camera_knobs"]["sensor"]) == (2.0, False)
    # plain types only: it round-trips through yaml (params/agent.yaml) unchanged
    for one in (lay, lay2, s81.student_layout({})):
        assert yaml.safe_load(yaml.safe_dump(one)) == one
    for rig in s81.RIGS:                                                         # the four-camera probe rigs and C0
        with pytest.raises(ValueError, match="no depth-student layout"):
            s81.student_layout({s81.CAMERA_RIG_VAR: rig})
    torch.manual_seed(5)
    before = torch.get_rng_state().clone()
    s81.student_layout({s81.CAMERA_RIG_VAR: MIXED})
    s81.mixed_rig_cameras(MIXED)
    assert torch.equal(before, torch.get_rng_state())


# ----------------------------------------------------------------------------------- the mixed rig builder
def _fake_student_cfg(dt=0.005, decimation=4, events=None):
    """``_fake_env_cfg`` with a real-looking v0 front camera (it is kept, and its tripwire runs)."""
    cfg = _fake_env_cfg(dt=dt, decimation=decimation, events=events)
    cfg.scene.depth_camera_front = _v0_camera("front")
    return cfg


def _mixed_tripwires(scene, **kw):
    """The two tripwires ``apply_s81_rig`` runs for a mixed rig."""
    s81.check_v0_scene_cameras(scene, names=("front",))
    s81.check_s81_scene_cameras(scene, MIXED, **kw)


def test_apply_mixed_rig_keeps_the_zed_and_swaps_the_rest(isl, capsys):
    cfg = _fake_student_cfg()
    front, front_group, policy = cfg.scene.depth_camera_front, cfg.observations.depth_front, cfg.observations.policy
    snap = _snap_v0_camera(front)
    knobs = isl.rig.apply_s81_rig(cfg, _env(MIXED))
    assert knobs == s81.parse_camera_knobs(_env(MIXED))
    # the ZED: the same object, every field as built, refreshed every policy step exactly as the v0 path sets it
    assert cfg.scene.depth_camera_front is front and cfg.observations.depth_front is front_group
    assert cfg.observations.policy is policy
    assert _snap_v0_camera(front) == snap
    assert front.update_period == cfg.sim.dt * cfg.decimation == pytest.approx(0.02, abs=1e-12)
    # v0 left / right / rear and their groups are gone; no four-camera rig attr appears
    for a in s81.V0_CAMERA_ATTRS[1:]:
        assert getattr(cfg.scene, a) is None
    for g in s81.V0_DEPTH_GROUPS[1:]:
        assert getattr(cfg.observations, g) is None
    assert all(getattr(cfg.scene, a, None) is None for a in s81.CAMERA_ATTRS)
    assert all(getattr(cfg.observations, g, None) is None for g in s81.DEPTH_GROUPS)
    live = [g for g, v in vars(cfg.observations).items() if v is not None and g.startswith("depth_")]
    assert live == ["depth_front", *s81.MIXED_DEPTH_GROUPS]
    # the three phased s81 cameras + groups: the R_* builder, term and knobs
    for role, spec in s81.mixed_rig_cameras(MIXED).items():
        cam = getattr(cfg.scene, spec["attr"])
        assert type(cam).__name__ == "PhasedMultiMeshRayCasterCameraCfg"
        assert tuple(cam.offset.pos) == PROBE_CAMS[role][0] and tuple(cam.offset.rot) == spec["rot"]
        assert cam.rng_salt == spec["attr"] and cam.update_period == 0.0 and cam.capture_on_physics_step is True
        assert cam.data_types == ["distance_to_camera", "normals"] and cam.max_distance == 3.4
        assert cam.depth_clipping_behavior == "none" and cam.update_mesh_ids is False
        assert (cam.pattern_cfg.height, cam.pattern_cfg.width) == (100, 100)
        assert [r.prim_expr for r in cam.mesh_prim_paths] == list(s81.FULL_TARGETS)
        assert (tuple(cam.fps_range), tuple(cam.frame_drop_range)) == (s81.FPS_RANGE, s81.FRAME_DROP_RANGE)
        term = getattr(cfg.observations, spec["group"]).depth_image
        assert term.func is isl.depth.s81_depth_image and term.params["sensor_cfg"].name == spec["attr"]
        assert (term.params["far_run"], term.params["binn"], term.params["sensor_model"], term.params["timing"],
                term.params["grazing"], term.params["ranges"]) == (1.5, 1, True, True, True, None)
    # the extrinsic event names the three s81 cameras only; no other event names any camera (the ZED included)
    ev = cfg.events.s81_extrinsics
    assert ev.mode == "reset" and ev.func is isl.depth.s81_extrinsic_jitter
    assert ev.params == dict(sensor_names=s81.MIXED_CAMERA_ATTRS, pos_jitter_m=0.005, rot_jitter_deg=2.0)
    assert "depth_camera_front" not in ev.params["sensor_names"]
    cameras = set(s81.V0_CAMERA_ATTRS) | set(s81.CAMERA_ATTRS) | set(s81.MIXED_CAMERA_ATTRS)
    for name, term in vars(cfg.events).items():
        if term is not None and name != "s81_extrinsics":
            assert getattr((getattr(term, "params", None) or {}).get("sensor_cfg"), "name", None) not in cameras
    out = capsys.readouterr().out
    assert "[KNOB] KRABBY_OMNI_CAMERA_RIG=M_ZED_S2_E1 consumed" in out
    assert "[S81] rig M_ZED_S2_E1: front=v0, s81_left=S2@hwright, s81_right=S2@hwleft, s81_rear=E1@hwfront;" in out
    _mixed_tripwires(cfg.scene)


def test_apply_mixed_rig_knob_variants(isl, capsys):
    cfg = _fake_student_cfg()
    env = _env(MIXED, KRABBY_OMNI_S81_BINN=2, KRABBY_OMNI_S81_FAR_RUN=2.0, KRABBY_OMNI_S81_TARGETS="culled_side",
               KRABBY_OMNI_S81_SENSOR="off", KRABBY_OMNI_S81_TIMING="off", KRABBY_OMNI_S81_GRAZING="off",
               KRABBY_OMNI_S81_FOV="alt", KRABBY_OMNI_S81_EXTRINSICS="off")
    isl.rig.apply_s81_rig(cfg, env)
    assert not hasattr(cfg.events, "s81_extrinsics")
    assert [len(getattr(cfg.scene, a).mesh_prim_paths) for a in s81.MIXED_CAMERA_ATTRS] == [14, 14, 10]
    left = cfg.scene.depth_camera_s81_left
    assert {r.prim_expr.split("/")[-2] for r in left.mesh_prim_paths[2:]} == {"Leg_FR", "Leg_MR", "Leg_RR"}   # +y legs
    assert {r.prim_expr.split("/")[-2] for r in cfg.scene.depth_camera_s81_rear.mesh_prim_paths[2:]} == {"Leg_FL", "Leg_FR"}
    assert left.data_types == ["distance_to_camera"] and left.pattern_cfg.vertical_aperture == pytest.approx(s81.aperture(66.6))
    p = cfg.observations.depth_s81_rear.depth_image.params
    assert (p["binn"], p["far_run"], p["sensor_model"], p["timing"], p["grazing"]) == (2, 2.0, False, False, False)
    assert cfg.scene.depth_camera_front.update_period == pytest.approx(0.02, abs=1e-12)
    _mixed_tripwires(cfg.scene, fov="alt", targets="culled_side", grazing=False)
    out = capsys.readouterr().out
    assert all(f"[KNOB] {v}=" in out for v in s81.CAMERA_VARS)
    # the R_* rigs are unchanged by the mixed branch: their event still names the four rig cameras in K order
    c = _fake_env_cfg()
    isl.rig.apply_s81_rig(c, _env("R_S2_E1"))
    assert c.events.s81_extrinsics.params["sensor_names"] == s81.CAMERA_ATTRS and c.scene.depth_camera_front is None


def test_apply_mixed_rig_refusals(isl):
    with pytest.raises(ValueError, match="0.02 s refreshes"):
        isl.rig.apply_s81_rig(_fake_student_cfg(dt=0.005, decimation=2), _env(MIXED))       # 0.01 s policy step
    with pytest.raises(ValueError, match="fps_max"):
        isl.rig.apply_s81_rig(_fake_student_cfg(dt=0.01, decimation=6), _env(MIXED))
    with pytest.raises(ValueError, match="random_camera_position"):
        isl.rig.apply_s81_rig(_fake_student_cfg(events=SimpleNamespace(random_camera_position=object())), _env(MIXED))
    for cam in ("depth_camera_front", "depth_camera_s81_rear", "depth_camera_left", "depth_camera_side_hwleft"):
        evs = SimpleNamespace(random_camera_position=None, nudge=SimpleNamespace(params={"sensor_cfg": SimpleNamespace(name=cam)}))
        with pytest.raises(ValueError, match="targets camera"):
            isl.rig.apply_s81_rig(_fake_student_cfg(events=evs), _env(MIXED))
    no_front = _fake_student_cfg()
    no_front.scene.depth_camera_front = None
    with pytest.raises(ValueError, match="keeps the v0 ZED"):
        isl.rig.apply_s81_rig(no_front, _env(MIXED))
    no_group = _fake_student_cfg()
    no_group.observations.depth_front = None
    with pytest.raises(ValueError, match="keeps the v0 ZED"):
        isl.rig.apply_s81_rig(no_group, _env(MIXED))
    drifted = _fake_student_cfg()
    drifted.scene.depth_camera_front.offset.rot = SPEC.camera_quat(0.0, 50.0)
    with pytest.raises(ValueError, match="omni student cameras drifted"):
        isl.rig.apply_s81_rig(drifted, _env(MIXED))                           # the v0 tripwire on the ZED


@pytest.mark.parametrize("label", ["yaw_unrotated", "pos_unrotated", "swap", "rear_yaw", "rear_pos", "salt", "v0_leftover",
                                   "four_cam_leftover", "missing", "culled_wrong", "front_pitch", "front_grid", "front_missing"])
def test_mixed_tripwire_catches_every_drift(isl, label):
    cfg = _fake_student_cfg()
    isl.rig.apply_s81_rig(cfg, _env(MIXED))
    scene = cfg.scene
    _mixed_tripwires(scene)                                                     # the clean build passes
    L, R, B, F = scene.depth_camera_s81_left, scene.depth_camera_s81_right, scene.depth_camera_s81_rear, scene.depth_camera_front
    edits = {
        "yaw_unrotated": lambda: setattr(L.offset, "rot", s81.camera_quat(110.0, 60.0)),      # the campaign S2 hwright yaw
        "pos_unrotated": lambda: setattr(L.offset, "pos", (0.146, 0.55, -0.184)),
        "swap": lambda: setattr(L.offset, "rot", tuple(R.offset.rot)),
        "rear_yaw": lambda: setattr(B.offset, "rot", s81.camera_quat(0.0, 60.0)),
        "rear_pos": lambda: setattr(B.offset, "pos", (0.381, 0.0, -0.133)),
        "salt": lambda: setattr(L, "rng_salt", "depth_camera_s81_right"),
        "v0_leftover": lambda: setattr(scene, "depth_camera_left", object()),
        "four_cam_leftover": lambda: setattr(scene, "depth_camera_end_hwfront", object()),
        "missing": lambda: delattr(scene, "depth_camera_s81_rear"),
        "culled_wrong": lambda: setattr(L, "mesh_prim_paths", isl.rig.ray_targets(s81.targets_for("hwleft", "culled_side"))),
        "front_pitch": lambda: setattr(F.offset, "rot", SPEC.camera_quat(0.0, 57.0)),
        "front_grid": lambda: setattr(F.pattern_cfg, "width", 100),
        "front_missing": lambda: setattr(scene, "depth_camera_front", None),
    }
    edits[label]()
    with pytest.raises(ValueError, match="drifted"):
        _mixed_tripwires(scene)
