"""2026-11-16 hip-pitch actuator option (plant ``A15+B_yh8hip``): YH8-523D 500 N instead of SLA08 2000 N.

``KRABBY_HIP_ACTUATOR`` is read once at ``crab_hex_dimensions`` import, so every geometry check runs
in a fresh interpreter. The SLA08 default must leave every trained plant bit-exact.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MDP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp"
PHASES = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/config/crab_hex/crab_hex_phases.py"

pytest.importorskip("torch")

_PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1])
import torch
import crab_hex_linkage as L
d = L.dims
th = torch.linspace(math.radians(d.HIP_SIM_LIMITS_DEG[0]), math.radians(d.HIP_SIM_LIMITS_DEG[1]), 421,
                    dtype=torch.float64)
lam = L.hip_actuator_length(th)
arm = L.hip_moment_arm(th)
print(json.dumps({
    "name": d.HIP_ACTUATOR_NAME, "anchor": [L.HIP_ANCHOR_U_M, L.HIP_ANCHOR_D_M],
    "win": [L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M], "force": L.HIP_FORCE_N, "speed": L.HIP_SPEED_M_S,
    "len": lam.tolist(), "arm": arm.tolist(), "hip_default": L.hip_default_rad(),
    "masses": d.LEG_LINK_MASSES_KG,
}))
"""


def _probe(actuator: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "KRABBY_HIP_ACTUATOR"}
    if actuator is not None:
        env["KRABBY_HIP_ACTUATOR"] = actuator
    out = subprocess.run([sys.executable, "-B", "-c", _PROBE, str(MDP)], env=env, capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def sla08() -> dict:
    return _probe(None)


@pytest.fixture(scope="module")
def yh8() -> dict:
    return _probe("yh8_500")


def test_default_is_the_sla08_with_the_original_anchor(sla08):
    assert sla08["name"] == "sla08"
    assert sla08["anchor"] == [0.0, -21.0 * 0.0254]
    assert sla08["win"] == [0.45, 0.65] and sla08["force"] == 2000.0 and sla08["speed"] == 0.028


def test_yh8_rated_values(yh8):
    assert yh8["name"] == "yh8_500"
    assert yh8["win"] == pytest.approx([0.3332, 0.5364])
    assert yh8["force"] == 500.0 and yh8["speed"] == 0.033


def test_yh8_anchor_moves_117mm_along_the_mid_stroke_rod_line(sla08, yh8):
    du = yh8["anchor"][0] - sla08["anchor"][0]
    dd = yh8["anchor"][1] - sla08["anchor"][1]
    assert (du * du + dd * dd) ** 0.5 == pytest.approx(0.450 - 0.3332, abs=1e-9)
    # toward the femur pin: down (+d) and slightly outboard (+u), ~4.49 in / ~1.01 in
    assert dd / 0.0254 == pytest.approx(4.487, abs=0.01) and du / 0.0254 == pytest.approx(1.006, abs=0.01)


def test_yh8_preserves_the_joint_geometry_over_the_hip_rom(sla08, yh8):
    shift = 0.450 - 0.3332
    dev = max(abs(a - (b - shift)) for a, b in zip(yh8["len"], sla08["len"]))
    assert dev < 0.0015  # pin-to-pin length tracks the SLA08's minus the shift within 1.5 mm
    lo, hi = yh8["win"]
    assert lo <= min(yh8["len"]) and max(yh8["len"]) <= hi  # the whole ROM stays inside the stroke
    ratio = [a / b for a, b in zip(yh8["arm"], sla08["arm"])]
    assert 0.98 < min(ratio) and max(ratio) < 1.07
    assert abs(yh8["hip_default"] - sla08["hip_default"]) < 0.02  # mid-stroke pose moves < ~1.2 deg


def test_link_masses_do_not_follow_the_actuator_knob(sla08, yh8):
    assert yh8["masses"] == sla08["masses"]  # USD generation stays env-free


def test_unknown_actuator_fails_loudly():
    env = dict(os.environ, KRABBY_HIP_ACTUATOR="nope")
    r = subprocess.run([sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(MDP)!r}); import crab_hex_dimensions"],
                       env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "KRABBY_HIP_ACTUATOR" in r.stderr


def _phases():
    import importlib.util

    name = "_crab_hex_phases_hip_swap_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PHASES)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_plant_yh8hip_expands_to_the_no_battery_usd_plus_the_knob():
    ph = _phases()
    usd = ph.plant_usd_path("A15+B_yh8hip")
    assert usd == ph.plant_usd_path("A15+B_nobatt") and usd.endswith("crab_simple__splay15_axis2p5in_body150lb.usda")
    env: dict[str, str] = {"KRABBY_PLANT": "A15+B_yh8hip"}
    applied = ph.activate_phase(env)
    assert applied == {"KRABBY_HEX_USD_PATH": usd, "KRABBY_HIP_ACTUATOR": "yh8_500"}
    assert ph.phase_env("1a", "A15+B_yh8hip")["KRABBY_HIP_ACTUATOR"] == "yh8_500"
    # an explicit variable wins, as for every other knob
    env2 = {"KRABBY_PLANT": "A15+B_yh8hip", "KRABBY_HIP_ACTUATOR": "sla08"}
    ph.activate_phase(env2)
    assert env2["KRABBY_HIP_ACTUATOR"] == "sla08"


def test_other_plants_set_no_actuator_knob():
    ph = _phases()
    for plant in ph.PLANTS:
        if plant not in ("A15+B_yh8hip", "A15+B_hw1124"):  # hw1124: the measured leg carries the YH8 hip
            env = {"KRABBY_PLANT": plant}
            ph.activate_phase(env)
            assert "KRABBY_HIP_ACTUATOR" not in env, plant


SH_SCRIPTS = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts"
_SH_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import crab_hex_linkage as L
import sh_kin as K
print(json.dumps({"sh": [K.HIP_ANCHOR_U_M, K.HIP_ANCHOR_D_M], "link": [L.HIP_ANCHOR_U_M, L.HIP_ANCHOR_D_M],
                  "win": [K.HIP_LEN_MIN_M, K.HIP_LEN_MAX_M], "link_win": [L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M]}))
"""


@pytest.mark.parametrize("actuator", [None, "yh8_500"])
def test_stand_height_kinematics_copy_matches_the_linkage(actuator):
    """sh_kin duplicates the linkage geometry for the stand net's posture map; a mismatch (the SLA08 anchor with the
    YH8's rod window) collapsed every height row on A15+B_yh8hip (2026-11-16)."""
    env = {k: v for k, v in os.environ.items() if k != "KRABBY_HIP_ACTUATOR"}
    if actuator:
        env["KRABBY_HIP_ACTUATOR"] = actuator
    out = subprocess.run([sys.executable, "-B", "-c", _SH_PROBE, str(MDP), str(SH_SCRIPTS)], env=env, capture_output=True,
                         text=True, check=True)
    r = json.loads(out.stdout)
    assert r["sh"] == pytest.approx(r["link"], abs=1e-12) and r["win"] == pytest.approx(r["link_win"], abs=1e-12)
