"""2026-11-24 measured leg (plant ``A15+B_hw1124``, ``KRABBY_LEG_GEOMETRY=hw_2026_11_24``).

The sim linkage of the measured leg must reproduce the 2026-11-24 ruler fit
(refit v4 on the direct measurements: ``experiments/2026-11-24_stand_retrain/results/refit_leg_v4.json`` through
``scripts/refit_leg.py``, which reuses ``experiments/2026-11-24_leg_geometry_fit/fitted_leg.py``) at every hall count, the USD must carry the
matching joint ranges, and the legacy default must stay bit-exact. ``KRABBY_LEG_GEOMETRY`` is read once at
``crab_hex_dimensions`` import, so geometry probes run in fresh interpreters.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MDP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp"
FIT_DIR = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-24_leg_geometry_fit"
RETRAIN = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-24_stand_retrain"
REFIT_SCRIPTS = RETRAIN / "scripts"
REFIT_V1 = RETRAIN / "results/refit_leg_v4.json"  # the refit the plant carries (v4)
PHASES = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/config/crab_hex/crab_hex_phases.py"
GEN = REPO / "assets/scripts/generate_crab.py"
HW_USD = REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

HW_ENV = {"KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"}

_PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[3])
import torch
import crab_hex_linkage as L
import refit_leg as R
d = L.dims
P = R.params([json.load(open(sys.argv[4]))["params"][k] for k in R.NAMES])
t = lambda x: torch.tensor(x, dtype=torch.float64)
hip_counts = list(range(0, d.HW_HIP_FULL_COUNTS + 1, 3)) + [d.HW_HIP_FULL_COUNTS]
knee_counts = list(range(0, d.HW_KNEE_FULL_COUNTS + 1, 3)) + [d.HW_KNEE_FULL_COUNTS]
hip_rod = t([d.hw_hip_rod_in(c) * d.IN_TO_M for c in hip_counts])
knee_rod = t([d.hw_knee_rod_in(c) * d.IN_TO_M for c in knee_counts])
th = L.hip_angle_from_length(hip_rod)
tk = L.knee_angle_from_length(knee_rod, torch.full_like(knee_rod, 0.3))
tk_other_hip = L.knee_angle_from_length(knee_rod, torch.full_like(knee_rod, -0.9))
out = {
    "geometry": L.LEG_GEOMETRY, "mount": L.DEFAULT_KNEE_MOUNT,
    "hip_sim_deg": [math.degrees(v) for v in th.tolist()],
    "hip_fit_deg": [float(R.hip_deg(c, P)) for c in hip_counts],
    "knee_interior_sim_deg": [90.0 - math.degrees(v) for v in tk.tolist()],
    "knee_interior_fit_deg": [float(R.knee_deg(c, P)[0]) for c in knee_counts],
    "knee_hip_independent": float((tk - tk_other_hip).abs().max()),
    "hip_roundtrip": float((L.hip_actuator_length(th) - hip_rod).abs().max()),
    "knee_roundtrip": float((L.knee_actuator_length(torch.zeros_like(tk), tk) - knee_rod).abs().max()),
    "hip_arm_min": float(L.hip_moment_arm(th[1:-1]).min()),
    "knee_arm_min": float(L.knee_moment_arm(torch.zeros_like(tk[1:-1]), tk[1:-1]).min()),
    "hip_window": [L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M], "knee_window": [L.KNEE_LEN_MIN_M, L.KNEE_LEN_MAX_M],
    "hip_rod_ends": [hip_rod[0].item(), hip_rod[-1].item()], "knee_rod_ends": [knee_rod[-1].item(), knee_rod[0].item()],
    "limits": [list(d.HIP_SIM_LIMITS_DEG), list(d.KNEE_SIM_LIMITS_LEFT_DEG), list(d.KNEE_SIM_LIMITS_RIGHT_DEG)],
    "defaults": [L.hip_default_rad(), L.knee_default_left_rad()],
    "force": [L.HIP_FORCE_N, L.KNEE_FORCE_N], "speed": [L.HIP_SPEED_M_S, L.KNEE_SPEED_M_S],
    "masses": d.LEG_LINK_MASSES_KG, "hip_pin_phase": L.HIP_PIN_PHASE_RAD,
    "knee_lever_phase": L.KNEE_FEMUR_LEVER_PHASE_RAD,
}
try:
    L.check_knee_mount("hip_plate")
    out["hip_plate_refused"] = False
except ValueError:
    out["hip_plate_refused"] = True
print(json.dumps(out))
"""


def _run(env_extra: dict[str, str], code: str = _PROBE) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR")}
    env.update(env_extra)
    return subprocess.run([sys.executable, "-B", "-c", code, str(MDP), str(FIT_DIR), str(REFIT_SCRIPTS), str(REFIT_V1)],
                          env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def hw() -> dict:
    out = _run(HW_ENV)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


_LEGACY_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import crab_hex_linkage as L
d = L.dims
print(json.dumps({
    "geometry": L.LEG_GEOMETRY, "mount": L.DEFAULT_KNEE_MOUNT,
    "limits": [list(d.HIP_SIM_LIMITS_DEG), list(d.KNEE_SIM_LIMITS_LEFT_DEG)],
    "hip_pin_phase": L.HIP_PIN_PHASE_RAD, "knee_lever_phase": L.KNEE_FEMUR_LEVER_PHASE_RAD,
    "femur_attach": L.FEMUR_ATTACH_R_M, "lever": L.KNEE_LEVER_M, "anchor": [L.HIP_ANCHOR_U_M, L.HIP_ANCHOR_D_M],
    "win": [L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M, L.KNEE_LEN_MIN_M, L.KNEE_LEN_MAX_M],
    "defaults": [L.hip_default_rad(), L.knee_default_left_rad()], "masses": d.LEG_LINK_MASSES_KG,
}))
"""


@pytest.fixture(scope="module")
def legacy() -> dict:
    out = _run({}, _LEGACY_PROBE)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_plant_copy_matches_the_refit():
    refit = json.loads(REFIT_V1.read_text())["params"]
    fit = _load(FIT_DIR / "fitted_leg.py", "_hw_fitted_leg")
    dims = _load(MDP / "crab_hex_dimensions.py", "_hw_dims_copy")
    sys.path.insert(0, str(REFIT_SCRIPTS))
    try:
        R = _load(REFIT_SCRIPTS / "refit_leg.py", "_hw_refit_leg")
    finally:
        sys.path.remove(str(REFIT_SCRIPTS))
    hw = dims.HW_FIT_2026_11_24
    assert set(hw) == {"a_f", "dp", "uA", "zA", "Lh0", "hip_cpm", "r", "dk", "D", "b0", "pu", "ph"}
    for k, v in hw.items():
        assert v == pytest.approx(refit[k], rel=1e-5, abs=1e-6), k  # the copy is rounded to 6 significant digits
    assert dims.HALL_COUNTS_PER_MM == fit.COUNTS_PER_MM == 5.33  # the knee's direct measurement
    assert hw["hip_cpm"] == pytest.approx(5.27, abs=0.01)  # the hip: label 203.2 mm over 1069 counts
    assert dims.HW_HIP_FULL_COUNTS == fit.HIP_FULL_COUNTS and dims.HW_KNEE_FULL_COUNTS == fit.KNEE_FULL_COUNTS
    assert dims.femur_pivot_in("hw_2026_11_24") == (hw["pu"], -hw["ph"])
    assert dims.femur_pivot_in("legacy") == (2.5, 3.25)
    # the link lengths the fits held are the repo's; the CAD pivot is the legacy one
    assert fit.FEMUR_LEN == dims.FEMUR_HINGE_TO_HINGE_IN and fit.TIBIA_LEN == dims.TIBIA_KNEE_TO_TOE_IN
    assert fit.PIVOT_UH == (dims.LEGACY_FEMUR_PIVOT_OUTBOARD_IN, -dims.LEGACY_FEMUR_PIVOT_BELOW_BODY_IN)
    p = R.params([refit[k] for k in R.NAMES])
    for c in (0, 157, 475, 612, 700, 1000, 1069):
        assert dims.hw_hip_deg(c) == pytest.approx(float(R.hip_deg(c, p)), abs=2e-3)
    for c in (0, 24, 157, 400, 779):
        assert dims.hw_knee_interior_deg(c) == pytest.approx(float(R.knee_deg(c, p)[0]), abs=2e-3)


def test_measured_linkage_reproduces_the_fit_at_every_count(hw):
    assert hw["geometry"] == "hw_2026_11_24" and hw["mount"] == "femur"
    # the plant carries the refit to 6 significant digits
    assert np.max(np.abs(np.subtract(hw["hip_sim_deg"], hw["hip_fit_deg"]))) < 2e-3
    assert np.max(np.abs(np.subtract(hw["knee_interior_sim_deg"], hw["knee_interior_fit_deg"]))) < 2e-3
    assert hw["knee_hip_independent"] == 0.0  # femur-mounted: the hip does not move the knee
    assert hw["hip_roundtrip"] < 1e-12 and hw["knee_roundtrip"] < 1e-12
    assert hw["hip_arm_min"] > 0.01 and hw["knee_arm_min"] > 0.01  # no dead centre strictly inside the travel
    assert hw["hip_pin_phase"] == pytest.approx(0.0555275, abs=1e-6)  # equivalent linkage: 3.18 deg
    assert hw["knee_lever_phase"] == pytest.approx(0.2981668, abs=1e-6)  # 17.08 deg


def test_measured_rod_windows_are_the_hall_travel(hw):
    assert hw["hip_window"] == pytest.approx(hw["hip_rod_ends"], abs=1e-12)
    assert hw["knee_window"] == pytest.approx(hw["knee_rod_ends"], abs=1e-12)
    assert hw["hip_window"][1] - hw["hip_window"][0] == pytest.approx(0.2027, abs=2e-4)  # 1069 counts at ~5.27 = ~203 mm
    assert hw["knee_window"][1] - hw["knee_window"][0] == pytest.approx(779 / 5.33 / 1000.0)
    assert hw["force"] == [500.0, 500.0] and hw["speed"] == [0.0266, 0.0335]  # measured at PWM 200, leg hanging


def test_measured_joint_ranges_and_defaults(hw):
    hip, knee_l, knee_r = hw["limits"]
    assert hip == pytest.approx([hw["hip_sim_deg"][0], hw["hip_sim_deg"][-1]], abs=1e-9)  # -42.3 .. +67.9
    assert knee_l == pytest.approx([90.0 - hw["knee_interior_sim_deg"][-1], 90.0 - hw["knee_interior_sim_deg"][0]],
                                   abs=1e-9)
    assert knee_r == pytest.approx([-knee_l[1], -knee_l[0]])
    hip0, knee0 = hw["defaults"]
    assert hip[0] < np.degrees(hip0) < hip[1] and knee_l[0] < np.degrees(knee0) < knee_l[1]
    assert np.degrees(hip0) == pytest.approx(-1.66, abs=0.01)  # mid-stroke = hip count 534.5
    assert 90.0 - np.degrees(knee0) == pytest.approx(78.73, abs=0.01)  # mid-stroke = knee count 389.5


def test_measured_leg_refuses_the_hip_plate_mount_and_the_sla08(hw):
    assert hw["hip_plate_refused"] is True
    out = _run({"KRABBY_LEG_GEOMETRY": "hw_2026_11_24"})
    assert out.returncode != 0 and "KRABBY_HIP_ACTUATOR=yh8_500" in out.stderr
    out = _run({"KRABBY_LEG_GEOMETRY": "hw_2026_11_25"})
    assert out.returncode != 0 and "KRABBY_LEG_GEOMETRY" in out.stderr


def test_legacy_default_is_unchanged(legacy):
    assert legacy["geometry"] == "legacy" and legacy["mount"] == "hip_plate"
    assert legacy["limits"] == [[-45.0, 60.0], [-50.0, 85.0]]
    assert legacy["hip_pin_phase"] == 0.0 and legacy["knee_lever_phase"] == 0.0
    assert legacy["femur_attach"] == 4.74 * 0.0254 and legacy["lever"] == 3.0 * 0.0254
    assert legacy["anchor"] == [0.0, -21.0 * 0.0254]
    assert legacy["win"] == [0.45, 0.65, 0.45, 0.65]


def test_link_masses_do_not_follow_the_leg_geometry(hw, legacy):
    assert hw["masses"] == legacy["masses"]


def test_plant_table_and_generator_carry_the_measured_plant():
    phases = _load(PHASES, "_hw_phases")
    assert phases.PLANTS["A15+B_hw1124"] == "variants/" + HW_USD.name
    env = phases.PLANT_ENV["A15+B_hw1124"]
    assert env["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24" and env["KRABBY_HIP_ACTUATOR"] == "yh8_500"
    assert float(env["KRABBY_HEX_SPAWN_Z"]) == pytest.approx(0.940)
    assert phases.plant_name_for_path(str(HW_USD)) == "A15+B_hw1124"
    # every other plant keeps the legacy leg (but P6a2's SLA08-hip measured leg, test_p6a2_sla08_hip.py)
    for plant in phases.PLANTS:
        if plant not in ("A15+B_hw1124", "A15+B_hw1124_sla08"):
            assert phases.PLANT_ENV.get(plant, {}).get("KRABBY_LEG_GEOMETRY") is None, plant
    ev = phases.phase_env("2a", "A15+B_hw1124") if "2a" in phases.PHASES else None
    if ev is not None:
        assert ev["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24" and ev["KRABBY_HEX_USD_PATH"].endswith(HW_USD.name)


def test_measured_usd_is_generated_and_carries_the_measured_ranges():
    gen = _load(GEN, "_hw_gen")
    v = gen.VARIANTS["A15+B_hw1124"]
    assert v.leg_geometry == "hw_2026_11_24" and v.body_mass_lb == gen.dims.BODY_MASS_LB
    assert gen.variant_asset_path("A15+B_hw1124") == HW_USD
    text = HW_USD.read_text()
    assert text == gen.generate(v)
    hip, knee_l, knee_r = gen.dims.pitch_sim_limits_deg("hw_2026_11_24")
    lims = re.findall(r'PhysicsRevoluteJoint "(\w+)_(Hip_Femur|Femur_Tibia)_RevoluteJoint".*?lowerLimit = ([-\d.e]+)'
                      r'\s+float physics:upperLimit = ([-\d.e]+)', text, re.S)
    assert len(lims) == 12
    for leg, joint, lo, hi in lims:
        want = hip if joint == "Hip_Femur" else (knee_l if leg in ("FL", "ML", "RL") else knee_r)
        assert (float(lo), float(hi)) == pytest.approx(want, abs=1e-7), (leg, joint)
    # the measured plant differs from the main A15+B asset ONLY in the pitch limits (24 lines) and the raised femur pivot
    # with its hip plate: per leg the hip plate / camshaft / femur / tibia / footpad translates (30), and the yaw, camshaft
    # and Hip_Femur anchors (18); the plate's bottom end sits ~flush with the belly (DATA p2)
    main = (REPO / "assets/crab.usda").read_text().splitlines()
    diff = [(a, b) for a, b in zip(main, text.splitlines()) if a != b]
    assert len(main) == len(text.splitlines()) and len(diff) == 72
    kinds = [("Limit" if "Limit = " in a else "translate" if "xformOp:translate" in a else "localPos0" if "localPos0" in a
              else a.strip()) for a, _ in diff]
    assert kinds.count("Limit") == 24 and kinds.count("translate") == 30 and kinds.count("localPos0") == 18, kinds


_SH_KIN_PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np, torch
import crab_hex_linkage as L
import sh_kin as K
import sh_core as SH
t = lambda x: torch.tensor(x, dtype=torch.float64)
th = np.linspace(L.HIP_LEN_MIN_M * 0 + math.radians(L.dims.HIP_SIM_LIMITS_DEG[0]) + 0.01,
                 math.radians(L.dims.HIP_SIM_LIMITS_DEG[1]) - 0.01, 61)
tk = np.linspace(math.radians(L.dims.KNEE_SIM_LIMITS_LEFT_DEG[0]) + 0.01,
                 math.radians(L.dims.KNEE_SIM_LIMITS_LEFT_DEG[1]) - 0.01, 61)
print(json.dumps({
    "hw": bool(K.HW_LEG), "core_hw": bool(SH.HW_LEG), "facts": SH.FACTS_JSON.name, "h_settled": [K.H_SETTLED, SH.H_SETTLED],
    "hip_len": float(np.abs(K.hip_len(th) - L.hip_actuator_length(t(th)).numpy()).max()),
    "hip_inv": float(np.abs(K.hip_angle(K.hip_len(th)) - th).max()),
    "knee_len": float(np.abs(K.knee_len(th, tk) - L.knee_actuator_length(t(th), t(tk)).numpy()).max()),
    "knee_inv": float(np.abs(K.knee_angle(K.knee_len(th, tk), th) - tk).max()),
    "hip_arm": float(np.abs(np.abs(K.dLh_dth(th)) - L.hip_moment_arm(t(th)).numpy()).max()),
    "knee_arm": float(np.abs(np.abs(K.dLk_dtk(th, tk)) - L.knee_moment_arm(t(th), t(tk)).numpy()).max()),
    "coupling": float(np.abs(K.dLk_dth(th, tk)).max()),
    "defaults": [K.TH0 - L.hip_default_rad(), K.TK0 - L.knee_default_left_rad()],
    "q_anchor": [float(x) for x in K.q(K.H_SETTLED)], "h_range": [SH.H_MIN, SH.H_MAX],
}))
"""


def test_stand_kinematics_follow_the_measured_leg():
    """sh_kin / sh_core (the stand pipeline, 2026-10-13_stand_height) on A15+B_hw1124: the numpy linkage equals the plant's."""
    sh = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts"
    env = {k: v for k, v in os.environ.items() if k not in ("KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR", "KRABBY_PLANT")}
    env.update(HW_ENV, KRABBY_PLANT="A15+B_hw1124")
    out = subprocess.run([sys.executable, "-B", "-c", _SH_KIN_PROBE, str(MDP), str(sh)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["hw"] and r["core_hw"] and r["facts"] == "facts_hw1124.json" and r["h_settled"] == [0.9134, 0.9134]
    for k in ("hip_len", "hip_inv", "knee_len", "knee_inv", "hip_arm", "knee_arm", "coupling"):
        assert r[k] < 1e-12, (k, r[k])
    assert max(abs(x) for x in r["defaults"]) < 1e-12 and r["q_anchor"] == [0.0, 0.0]
    assert r["h_range"] == [0.602, 1.289]
    # the plant set without its expansion is refused, not silently legacy
    env2 = {k: v for k, v in env.items() if k != "KRABBY_LEG_GEOMETRY"}
    out2 = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import sh_kin", str(sh)],
                          env=env2, capture_output=True, text=True)
    assert out2.returncode != 0 and "not expanded" in out2.stderr
