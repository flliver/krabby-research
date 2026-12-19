"""P6a2 PR A: the SLA08 hip on the measured leg (plant ``A15+B_hw1124_sla08``, ``KRABBY_LEG_GEOMETRY=hw_2026_11_24_sla08``)
and its per-robot hip pin draws (``KRABBY_DR_HIP_PINS``, default off).

Pinned:

* the new geometry's hip is the labelled SLA08-24-100-200-450 (200 N, 100 mm/s) on the legacy pins and window (round
  trip, limits = the window's ends, the ~27 mm lever
  at 650 mm), its knee is the measured leg's bit for bit, and the guard refuses the contradictory hip actuator;
* ``sh_kin`` on the new plant equals the torch linkage (and ``sh_core`` refuses the plant: it has no stand facts);
* the plant table, the settled height, the generator's variant and the committed USD (only the 12 hip limit lines
  differ from A15+B_hw1124's), the realized-plant rating and stamp;
* the pin knob's parser (Isaac-free) and default-off behaviour, the draw module (private generator, widths, windows,
  refusals), the pinned linkage maps (nominal pins == the unpinned maps), and ``_apply_pitch_linkage`` lifted from
  ``parkour_actions.py`` with the draw armed: physical maps through the drawn pins, the command through the nominal map.

``KRABBY_LEG_GEOMETRY`` is read once at ``crab_hex_dimensions`` import, so geometry probes run in fresh interpreters.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
MDP = TASKS / "crab_hex_forward_task/mdp"
PHASES = TASKS / "crab_hex_forward_task/config/crab_hex/crab_hex_phases.py"
GEN = REPO / "assets/scripts/generate_crab.py"
SH = TASKS / "crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts"
RP = TASKS / "crab_hex_omni_task/experiments/tools/realized_plant.py"
PIN_KNOBS = TASKS / "crab_hex_omni_task/config/crab_hex/pin_knobs.py"
ACTIONS_PY = MDP / "parkour_actions.py"
Q_SCRIPT = TASKS / "crab_hex_omni_task/experiments/2026-12-18_p6a2_duty_plant/scripts/q_sla08.py"
Q_JSON = TASKS / "crab_hex_omni_task/experiments/2026-12-18_p6a2_duty_plant/results/q_sla08_nominal.json"
SLA_USD = REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124sla08.usda"
HW_USD = REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
PLANT = "A15+B_hw1124_sla08"
GEOM = "hw_2026_11_24_sla08"
CLEAR = ("KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR", "KRABBY_PLANT", "KRABBY_HEX_SPAWN_Z", "KRABBY_HEX_USD_PATH",
         "KRABBY_DR_HIP_PINS")
IN = 0.0254


def _env(extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in CLEAR}
    env.update(extra)
    return env


def _py(code: str, extra: dict, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", "-c", code, str(MDP), *map(str, args)], env=_env(extra),
                          capture_output=True, text=True)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------- the geometry
_PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1])
import torch
import crab_hex_linkage as L
d = L.dims
t = lambda x: torch.tensor(x, dtype=torch.float64)
win = torch.linspace(L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M, 201, dtype=torch.float64)
th = L.hip_angle_from_length(win)
tk = torch.linspace(math.radians(d.KNEE_SIM_LIMITS_LEFT_DEG[0]), math.radians(d.KNEE_SIM_LIMITS_LEFT_DEG[1]), 101,
                    dtype=torch.float64)
kwin = torch.linspace(L.KNEE_LEN_MIN_M, L.KNEE_LEN_MAX_M, 101, dtype=torch.float64)
out = {
    "geometry": L.LEG_GEOMETRY, "mount": L.DEFAULT_KNEE_MOUNT, "hip_name": d.HIP_ACTUATOR_NAME,
    "pins": list(L.nominal_hip_pins()), "hip_window": [L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M],
    "hip_force_speed": [L.HIP_FORCE_N, L.HIP_SPEED_M_S],
    "hip_roundtrip": float((L.hip_actuator_length(th) - win).abs().max()),
    "hip_ends_deg": [math.degrees(th[0]), math.degrees(th[-1])],
    "hip_arm_ends": [float(L.hip_moment_arm(th[0])), float(L.hip_moment_arm(th[-1]))],
    "hip_arm_min_inside": float(L.hip_moment_arm(th[1:-1]).min()),
    "limits": [list(d.HIP_SIM_LIMITS_DEG), list(d.KNEE_SIM_LIMITS_LEFT_DEG), list(d.KNEE_SIM_LIMITS_RIGHT_DEG)],
    "defaults": [L.hip_default_rad(), L.knee_default_left_rad()],
    "pivot": [d.FEMUR_PIVOT_OUTBOARD_M, d.FEMUR_PIVOT_Z_M],
    "knee": {
        "window": [L.KNEE_LEN_MIN_M, L.KNEE_LEN_MAX_M], "force_speed": [L.KNEE_FORCE_N, L.KNEE_SPEED_M_S],
        "lever": L.KNEE_LEVER_M, "phase": L.KNEE_FEMUR_LEVER_PHASE_RAD,
        "anchor": [L.KNEE_FEMUR_ANCHOR_S_M, L.KNEE_FEMUR_ANCHOR_N_M],
        "len": L.knee_actuator_length(torch.zeros_like(tk), tk).tolist(),
        "arm": L.knee_moment_arm(torch.zeros_like(tk), tk).tolist(),
        "angle": L.knee_angle_from_length(kwin, torch.full_like(kwin, 0.4)).tolist(),
    },
    "masses": d.LEG_LINK_MASSES_KG,
}
try:
    L.check_knee_mount("hip_plate"); out["hip_plate_refused"] = False
except ValueError:
    out["hip_plate_refused"] = True
print(json.dumps(out))
"""


def _probe(extra):
    out = _py(_PROBE, extra)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def sla():
    return _probe({"KRABBY_LEG_GEOMETRY": GEOM})


@pytest.fixture(scope="module")
def hw():
    return _probe({"KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"})


@pytest.fixture(scope="module")
def legacy():
    return _probe({})


def test_the_hip_is_the_labelled_sla08_on_its_legacy_pins(sla, legacy):
    assert sla["geometry"] == GEOM and sla["hip_name"] == "sla08"
    assert sla["pins"] == [0.0, -21.0 * IN, 4.74 * IN, 0.0] == legacy["pins"]
    # the robot's hip as labelled (SLA08-24-100-200-450, Nick 12-18): 200 N, 100 mm/s, the same 450-650 mm window
    assert sla["hip_window"] == [0.45, 0.65] and sla["hip_force_speed"] == [200.0, 0.1]
    # the legacy plant keeps the (nonexistent) 2000 N variant's figures every trained policy ran: left for a follow-up
    assert legacy["hip_window"] == [0.45, 0.65] and legacy["hip_force_speed"] == [2000.0, 0.028]
    assert sla["hip_roundtrip"] < 1e-12
    assert sla["hip_ends_deg"] == pytest.approx([-48.713, 74.043], abs=1e-3)
    assert sla["hip_arm_ends"] == pytest.approx([0.0942, 0.0272], abs=2e-4)     # ~27 mm at 650 mm: near dead centre
    assert sla["hip_arm_min_inside"] > 0.027
    assert math.degrees(sla["defaults"][0]) == pytest.approx(1.5567, abs=1e-3)   # mid-stroke 550 mm


def test_the_hip_limits_are_the_window_ends_and_the_knee_limits_the_measured_legs(sla, hw):
    hip, knee_l, knee_r = sla["limits"]
    assert hip == pytest.approx(sla["hip_ends_deg"], abs=1e-9)
    assert knee_l == hw["limits"][1] and knee_r == hw["limits"][2]


def test_the_knee_and_pivot_are_the_measured_legs_bit_for_bit(sla, hw):
    assert sla["mount"] == "femur" and sla["hip_plate_refused"] is True
    assert sla["knee"] == hw["knee"]
    assert sla["pivot"] == hw["pivot"]
    assert sla["defaults"][1] == hw["defaults"][1]                                # the knee default does not see the hip
    assert sla["masses"] == hw["masses"]


def test_the_guard_refuses_what_it_should():
    for extra, msg in (({"KRABBY_LEG_GEOMETRY": GEOM, "KRABBY_HIP_ACTUATOR": "yh8_500"}, "KRABBY_HIP_ACTUATOR=sla08"),
                       ({"KRABBY_LEG_GEOMETRY": "hw_2026_11_24"}, "KRABBY_HIP_ACTUATOR=yh8_500"),
                       ({"KRABBY_LEG_GEOMETRY": "hw_2026_11_24_sla09"}, "KRABBY_LEG_GEOMETRY")):
        out = _py("import sys; sys.path.insert(0, sys.argv[1]); import crab_hex_linkage", extra)
        assert out.returncode != 0 and msg in out.stderr, (extra, out.stderr[-400:])
    out = _py("import sys; sys.path.insert(0, sys.argv[1]); import crab_hex_linkage",
              {"KRABBY_LEG_GEOMETRY": GEOM, "KRABBY_HIP_ACTUATOR": "sla08"})
    assert out.returncode == 0, out.stderr


def test_the_dims_window_copy_and_rom_are_env_free():
    dims = _load(MDP / "crab_hex_dimensions.py", "_p6a2_dims")
    assert dims.SLA08_ROD_WINDOW_M == (0.45, 0.65)
    assert dims.HIP_ACTUATOR_SLA08_24_100_200 == {"force_n": 200.0, "stroke_m": 0.2, "speed_loaded_m_s": 0.1,
                                                  "retracted_len_m": 0.45, "mass_kg_est": 3.0}
    assert dims.HIP_ACTUATOR_SLA08 == {"force_n": 2000.0, "stroke_m": 0.2, "speed_loaded_m_s": 0.028,
                                       "retracted_len_m": 0.45, "mass_kg_est": 3.0}         # legacy, unchanged
    assert dims.pitch_rom_deg(GEOM)[1] == dims.HW_KNEE_INTERIOR_ROM_DEG
    assert dims.femur_pivot_in(GEOM) == dims.femur_pivot_in("hw_2026_11_24")
    assert dims.hip_plate_center_z_m(GEOM) == dims.hip_plate_center_z_m("hw_2026_11_24")
    assert dims.HW_LEG_GEOMETRIES == ("hw_2026_11_24", GEOM) and dims.HW_FIT_HIP_GEOMETRIES == ("hw_2026_11_24",)


# ---------------------------------------------------------------------------------------------------- sh_kin parity
_SH_KIN_PROBE = r"""
import json, math, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np, torch
import crab_hex_linkage as L
import sh_kin as K
t = lambda x: torch.tensor(x, dtype=torch.float64)
th = np.linspace(math.radians(L.dims.HIP_SIM_LIMITS_DEG[0]) + 0.01, math.radians(L.dims.HIP_SIM_LIMITS_DEG[1]) - 0.01, 61)
tk = np.linspace(math.radians(L.dims.KNEE_SIM_LIMITS_LEFT_DEG[0]) + 0.01,
                 math.radians(L.dims.KNEE_SIM_LIMITS_LEFT_DEG[1]) - 0.01, 61)
print(json.dumps({
    "hw": bool(K.HW_LEG), "hip_fit": bool(K.HW_HIP_FIT), "h_settled": K.H_SETTLED,
    "hip_len": float(np.abs(K.hip_len(th) - L.hip_actuator_length(t(th)).numpy()).max()),
    "hip_inv": float(np.abs(K.hip_angle(K.hip_len(th)) - th).max()),
    "knee_len": float(np.abs(K.knee_len(th, tk) - L.knee_actuator_length(t(th), t(tk)).numpy()).max()),
    "knee_inv": float(np.abs(K.knee_angle(K.knee_len(th, tk), th) - tk).max()),
    "hip_arm": float(np.abs(np.abs(K.dLh_dth(th)) - L.hip_moment_arm(t(th)).numpy()).max()),
    "knee_arm": float(np.abs(np.abs(K.dLk_dtk(th, tk)) - L.knee_moment_arm(t(th), t(tk)).numpy()).max()),
    "coupling": float(np.abs(K.dLk_dth(th, tk)).max()),
    "windows": [K.HIP_LEN_MIN_M - L.HIP_LEN_MIN_M, K.HIP_LEN_MAX_M - L.HIP_LEN_MAX_M,
                K.KNEE_LEN_MIN_M - L.KNEE_LEN_MIN_M, K.KNEE_LEN_MAX_M - L.KNEE_LEN_MAX_M],
    "force": [K.HIP_FORCE_N, K.KNEE_FORCE_N],
    "defaults": [K.TH0 - L.hip_default_rad(), K.TK0 - L.knee_default_left_rad()],
    "q_anchor": [float(x) for x in K.q(K.H_SETTLED)],
}))
"""


def test_sh_kin_equals_the_torch_linkage_on_the_new_plant():
    env = {"KRABBY_LEG_GEOMETRY": GEOM, "KRABBY_PLANT": PLANT}
    out = _py(_SH_KIN_PROBE, env, SH)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["hw"] and not r["hip_fit"] and r["h_settled"] == 0.9396
    for k in ("hip_len", "hip_inv", "knee_len", "knee_inv", "hip_arm", "knee_arm", "coupling"):
        assert r[k] < 1e-12, (k, r[k])
    assert r["windows"] == [0.0, 0.0, 0.0, 0.0] and r["force"] == [200.0, 500.0]
    assert max(abs(x) for x in r["defaults"]) < 1e-12 and r["q_anchor"] == [0.0, 0.0]
    # the plant set without its geometry is refused, and the stand stack (no facts for this plant) refuses it
    bad = _py("import sys; sys.path.insert(0, sys.argv[2]); import sh_kin", {"KRABBY_PLANT": PLANT}, SH)
    assert bad.returncode != 0 and "not expanded" in bad.stderr
    core = _py("import sys; sys.path.insert(0, sys.argv[2]); import sh_core", env, SH)
    assert core.returncode != 0 and "no stand facts" in core.stderr


# ---------------------------------------------------------------------------------------------------- plant + USD
def test_the_plant_table_settled_height_and_spawn():
    ph = _load(PHASES, "_p6a2_phases")
    assert ph.PLANTS[PLANT] == "variants/" + SLA_USD.name and ph.plant_name_for_path(str(SLA_USD)) == PLANT
    assert ph.PLANT_ENV[PLANT] == {"KRABBY_LEG_GEOMETRY": GEOM, "KRABBY_HEX_SPAWN_Z": "0.964"}
    assert ph.settled_root_z_m(GEOM) == 0.9396 and ph.ground_offset_from_root_m(GEOM) == -0.92
    env = {"KRABBY_PLANT": PLANT}
    ph.activate_phase(env)
    assert env["KRABBY_LEG_GEOMETRY"] == GEOM and env["KRABBY_HEX_USD_PATH"].endswith(SLA_USD.name)
    assert "KRABBY_HIP_ACTUATOR" not in env                                       # the default sla08
    # the plants of record are untouched
    assert ph.PLANT_ENV["A15+B_hw1124"] == {"KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500",
                                            "KRABBY_HEX_SPAWN_Z": "0.940"}
    assert ph.SETTLED_ROOT_Z_M["legacy"] == 1.064 and ph.SETTLED_ROOT_Z_M["hw_2026_11_24"] == 0.9134


def test_the_variant_is_generated_and_differs_from_hw1124_only_in_the_hip_limits():
    gen = _load(GEN, "_p6a2_gen")
    v = gen.VARIANTS[PLANT]
    assert v.leg_geometry == GEOM and gen.variant_asset_path(PLANT) == SLA_USD
    text = SLA_USD.read_text()
    assert text == gen.generate(v)
    hip, knee_l, knee_r = gen.dims.pitch_sim_limits_deg(GEOM)
    lims = re.findall(r'PhysicsRevoluteJoint "(\w+)_(Hip_Femur|Femur_Tibia)_RevoluteJoint".*?lowerLimit = ([-\d.e]+)'
                      r'\s+float physics:upperLimit = ([-\d.e]+)', text, re.S)
    assert len(lims) == 12
    for leg, joint, lo, hi in lims:
        want = hip if joint == "Hip_Femur" else (knee_l if leg in ("FL", "ML", "RL") else knee_r)
        assert (float(lo), float(hi)) == pytest.approx(want, abs=1e-7), (leg, joint)
    old = HW_USD.read_text().splitlines()
    new = text.splitlines()
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(diff) == 12 and all("Limit = " in a for a, _ in diff)


def test_realized_plant_rating_identity_and_stamp():
    rp = _load(RP, "_p6a2_realized_plant")
    r = rp.actuator_rating(PLANT)
    assert r["hip"] == {"force_n": 200.0, "speed_m_s": 0.1, "self_lock_n": None}          # label: no holding force
    assert rp.actuator_rating("A15+B")["hip"] == {"force_n": 2000.0, "speed_m_s": 0.028, "self_lock_n": 2800.0}
    assert r["knee"] == rp.actuator_rating("A15+B_hw1124")["knee"]
    assert rp.robot_kg(PLANT) == rp.robot_kg("A15+B_hw1124")
    want = rp.expected_identity(PLANT)
    assert want["leg_geometry"] == GEOM and want["hip_actuator"] is None and want["usd_name"] == SLA_USD.name
    env = {"KRABBY_PLANT": PLANT, "KRABBY_LEG_GEOMETRY": GEOM, "KRABBY_HEX_SPAWN_Z": "0.964",
           "KRABBY_HEX_USD_PATH": str(SLA_USD)}
    st = rp.build(env, roots={})
    assert "hip_pins" not in st and rp.plant_problems({"realized_plant": st}, PLANT) == []
    assert rp.plant_problems({"realized_plant": st}, "A15+B_hw1124")                # not the YH8-hip plant
    st2 = rp.build({**env, "KRABBY_DR_HIP_PINS": "1"}, roots={})
    assert st2["hip_pins"] == {"KRABBY_DR_HIP_PINS": "1", "KRABBY_DR_HIP_PINS:half_widths": {
        "u_in": 1.25, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}}                  # the widths used, not only "1"
    st3 = rp.build({**env, "KRABBY_DR_HIP_PINS": "0.5:1:0.25:3"}, roots={})
    assert st3["hip_pins"]["KRABBY_DR_HIP_PINS:half_widths"] == {"u_in": 0.5, "d_in": 1.0, "r_in": 0.25, "phase_deg": 3.0}


# ---------------------------------------------------------------------------------------------------- the pin knob
@pytest.fixture(scope="module")
def pk():
    return _load(PIN_KNOBS, "_p6a2_pin_knobs")


def test_pin_knob_parser(pk):
    for blank in (None, "", "  "):
        assert pk.parse_hip_pins(blank) is None
    assert pk.parse_hip_pins("1") == pk.parse_hip_pins("default") == {"u_in": 1.25, "d_in": 1.5, "r_in": 0.5,
                                                                      "phase_deg": 5.0}
    assert pk.parse_hip_pins(" 0.5:1:0.25:3 ") == {"u_in": 0.5, "d_in": 1.0, "r_in": 0.25, "phase_deg": 3.0}
    for bad in ("0.5:1:0.25", "a:1:1:1", "-1:1:1:1", "1:1:1:inf", "0:0:0:0", "5:1:1:1", "1:1:1:30", "yes"):
        with pytest.raises(ValueError):
            pk.parse_hip_pins(bad)


def test_pin_knob_is_default_off_and_refuses_typos(pk):
    cfg = SimpleNamespace(actions=SimpleNamespace(joint_pos=SimpleNamespace()))
    assert pk.apply_pin_knobs(cfg, {}) == {} and not hasattr(cfg.actions.joint_pos, "hip_pin_dr")
    assert pk.apply_pin_knobs(cfg, {"KRABBY_DR_HIP_PINS": ""}) == {} and not hasattr(cfg.actions.joint_pos, "hip_pin_dr")
    with pytest.raises(ValueError, match="unknown hip pin knob"):
        pk.parse_pin_knobs({"KRABBY_DR_HIP_PIN": "1"})
    pk.apply_pin_knobs(cfg, {"KRABBY_DR_HIP_PINS": "1"})
    assert cfg.actions.joint_pos.hip_pin_dr == pk.DEFAULT_HALF_WIDTHS
    assert tuple(pk.SPEC_KEYS) == tuple(_load(MDP / "hip_pin_dr.py", "_p6a2_hip_pin_dr_keys").SPEC_KEYS)


def test_pin_knob_refuses_the_b4_runaway_fault(pk):
    fk = _load(TASKS / "crab_hex_omni_task/config/crab_hex/fault_knobs.py", "_p6a2_fault_knobs")
    assert pk.FAULT_VAR == fk.FAULT_VAR and "B4" in fk.FAULTS
    for level in fk.FAULTS["B4"]["levels"]:
        with pytest.raises(ValueError, match="B4 runaway"):
            pk.parse_pin_knobs({"KRABBY_DR_HIP_PINS": "1", "KRABBY_FAULT": f"B4:{level}"})
    assert pk.parse_pin_knobs({"KRABBY_FAULT": "B4:0.5"}) == {}                   # the fault alone is not the knob's
    assert pk.parse_pin_knobs({"KRABBY_DR_HIP_PINS": "1", "KRABBY_FAULT": "B6:0.5"})   # another fault rides along


def test_b4_at_the_nominal_window_end_passes_a_drawn_robots_dead_centre():
    """Why B4 is refused: its runaway clamps to the NOMINAL 650 mm, beyond many drawn robots' reach."""
    code = ("import sys, json, torch; sys.path.insert(0, sys.argv[1]); import crab_hex_linkage as L, hip_pin_dr as H\n"
            "d = H.HipPinDR({'u_in': 1.0, 'd_in': 1.5, 'r_in': 0.5, 'phase_deg': 5.0}, 256, 'cpu', 4242, linkage=L)\n"
            "d.reset(); P = d.pins; reach = torch.hypot(P.anchor_u, P.anchor_d) + P.radius\n"
            "th = L.hip_angle_from_length(torch.full_like(reach, L.HIP_LEN_MAX_M), P)\n"
            "arm = L.hip_moment_arm(th, P).clamp_min(1e-4)\n"
            "print(json.dumps([int((reach < L.HIP_LEN_MAX_M).sum()), float(arm[reach < L.HIP_LEN_MAX_M].min())]))")
    out = _py(code, {"KRABBY_LEG_GEOMETRY": GEOM})
    assert out.returncode == 0, out.stderr
    n_past, arm_min = json.loads(out.stdout.strip().splitlines()[-1])
    assert n_past > 0 and arm_min <= 1e-4 + 1e-9


def test_omni_knobs_applies_the_pin_knob_without_changing_its_namespace():
    text = (TASKS / "crab_hex_omni_task/config/crab_hex/omni_knobs.py").read_text()
    assert "pin_knobs.apply_pin_knobs(cfg, env)" in text and "\nimport pin_knobs" not in text
    i_slop = text.index("slop_knobs.apply_slop_knobs(cfg, env")
    i_pin = text.index("pin_knobs.apply_pin_knobs(cfg, env)")
    i_stress = text.index("_srk.apply_stress_knobs(cfg, env)")
    assert i_slop < i_pin < i_stress


# ---------------------------------------------------------------------------------------------------- draws + maps
_DR_PROBE = r"""
import ast, json, math, sys, textwrap, types
sys.path.insert(0, sys.argv[1])
import torch
import crab_hex_linkage as L
import hip_pin_dr as H
from types import SimpleNamespace as NS
res = {}
nominal = L.nominal_hip_pins()
# pinned maps at the nominal pins == the unpinned maps
th = torch.linspace(-0.8, 1.25, 97, dtype=torch.float64)
P = L.HipPins(*(torch.full_like(th, x) for x in nominal))
lam = torch.linspace(L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M, 97, dtype=torch.float64)
res["nominal_len"] = float((L.hip_actuator_length(th, P) - L.hip_actuator_length(th)).abs().max())
res["nominal_arm"] = float((L.hip_moment_arm(th, P) - L.hip_moment_arm(th)).abs().max())
res["nominal_inv"] = float((L.hip_angle_from_length(lam, P) - L.hip_angle_from_length(lam)).abs().max())
# a drawn linkage: round trip and finite-difference lever
Q = L.HipPins(torch.tensor(0.02, dtype=torch.float64), torch.tensor(-0.52, dtype=torch.float64),
              torch.tensor(0.11, dtype=torch.float64), torch.tensor(0.05, dtype=torch.float64))
thq = torch.linspace(-0.7, 1.0, 51, dtype=torch.float64)
res["drawn_roundtrip"] = float((L.hip_angle_from_length(L.hip_actuator_length(thq, Q), Q) - thq).abs().max())
eps = 1e-6
fd = (L.hip_actuator_length(thq + eps, Q) - L.hip_actuator_length(thq - eps, Q)) / (2 * eps)
res["drawn_arm_fd"] = float((L.hip_moment_arm(thq, Q) - fd.abs()).abs().max())
# the draw module
spec = {"u_in": 1.0, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}
g0 = torch.random.get_rng_state().clone()
a = H.HipPinDR(spec, 16, "cpu", 4242, linkage=L)
b = H.HipPinDR(spec, 16, "cpu", 4242, linkage=L)
res["nominal_before_reset"] = bool(all(torch.all(t == float(x)) for t, x in zip(a.pins, nominal)))
a.reset(); b.reset()
res["global_rng_untouched"] = bool(torch.equal(g0, torch.random.get_rng_state()))
res["same_seed_same_draw"] = bool(all(torch.equal(x, y) for x, y in zip(a.pins, b.pins)))
off = a.offsets
res["offset_absmax"] = [float(off[:, i:i + 6].abs().max()) for i in (0, 6, 12, 18)]
res["offset_spread"] = [float(off[:, i:i + 6].std()) for i in (0, 6, 12, 18)]
res["pins_match_offsets"] = float(max((a.pins.anchor_u - (nominal[0] + off[:, 0:6] * 0.0254)).abs().max(),
                                      (a.pins.anchor_d - (nominal[1] + off[:, 6:12] * 0.0254)).abs().max(),
                                      (a.pins.radius - (nominal[2] + off[:, 12:18] * 0.0254)).abs().max(),
                                      (a.pins.phase - (nominal[3] + torch.deg2rad(off[:, 18:24]))).abs().max()))
lo, hi = a.window
res["window"] = [float(lo.min()), float(lo.max()), float(hi.min()), float(hi.max()), float((hi - lo).min())]
stops = [math.radians(x) for x in L.dims.HIP_SIM_LIMITS_DEG]
want_lo = L.hip_actuator_length(torch.full_like(lo, stops[0]), a.pins).clamp(min=L.HIP_LEN_MIN_M)
want_hi = L.hip_actuator_length(torch.full_like(hi, stops[1]), a.pins).clamp(max=L.HIP_LEN_MAX_M)
res["window_is_stops"] = float(max((lo - want_lo).abs().max(), (hi - want_hi).abs().max()))
before = [t.clone() for t in a.pins]
a.reset(torch.tensor([3, 7]))
changed = torch.stack([(t != t0).any(dim=1) for t, t0 in zip(a.pins, before)]).any(dim=0)
res["subset_rows"] = changed.nonzero().flatten().tolist()
# refusals
for name, kw in (("too_wide", {**spec, "d_in": 3.5}), ("bad_key", {**spec, "x": 1.0}), ("neg", {**spec, "u_in": -1.0})):
    try:
        H.HipPinDR(kw, 4, "cpu", 0, linkage=L); res[name] = "built"
    except ValueError as e:
        res[name] = str(e)[:400]
res["off_build"] = H.build_hip_pin_dr(NS(), 4, "cpu", 0, linkage=L) is None and \
    H.build_hip_pin_dr(NS(hip_pin_dr=None), 4, "cpu", 0, linkage=L) is None

# _apply_pitch_linkage lifted from parkour_actions.py, on a fake term
src = open(sys.argv[2]).read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "CrabHexDelayedJointPositionAction")
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_pitch_linkage")
ns = {"torch": torch, "math": math, "linkage": L}
exec(compile("from __future__ import annotations\n" + textwrap.dedent(ast.get_source_segment(src, fn)), "apl", "exec"), ns)

class Asset:
    def __init__(self, n, live_h):
        jp = torch.zeros(n, 12); jp[:, :6] = live_h
        dj = torch.zeros(n, 12); dj[:, :6] = L.hip_default_rad(); dj[:, 6:] = L.knee_default_left_rad()
        self.data = NS(joint_pos=jp, default_joint_pos=dj)
        self.pos = {}
    def set_joint_position_target(self, t, joint_ids):
        self.pos[tuple(joint_ids)] = t.clone()
    def set_joint_velocity_target(self, t, joint_ids):
        pass

def term(n, dr, live_h, cmd_h):
    t = NS(_env=NS(physics_dt=0.005), _asset=Asset(n, live_h), _rod_sync_needed=torch.ones(n, dtype=torch.bool),
           _pitch_joint_ids=list(range(6)), _knee_joint_ids=list(range(6, 12)), _pitch_action_cols=list(range(6)),
           _knee_action_cols=list(range(6, 12)), _knee_sign=torch.ones(1, 6), _lpf_alpha=None,
           _hip_rod_len=torch.full((n, 6), 0.55), _knee_rod_len=torch.full((n, 6), 0.43))
    pa = torch.zeros(n, 12); pa[:, :6] = cmd_h; pa[:, 6:] = L.knee_default_left_rad()
    t._processed_actions = pa
    if dr is not None:
        t._hip_pin_dr = dr
    t.apply = types.MethodType(ns["_apply_pitch_linkage"], t)
    return t

n = 16
live = 0.3
plain = term(n, None, live, live)
zero = H.HipPinDR({"u_in": 0.0, "d_in": 0.0, "r_in": 0.0, "phase_deg": 0.0}, n, "cpu", 1, linkage=L); zero.reset()
nul = term(n, zero, live, live)
armed = term(n, a, live, live)
for t in (plain, nul, armed):
    t.apply()
tp, tn, ta = (t._asset.pos[tuple(range(6))] for t in (plain, nul, armed))
res["zero_width_equals_plain"] = float((tp - tn).abs().max())
res["plain_holds"] = float((tp - live).abs().max())
# armed: the rod re-synced through the drawn pins (the live pose's physical rod), its target the drawn map of the rod
rod_sync = L.hip_actuator_length(torch.full((n, 6), live), a.pins)
cmd_rod = L.hip_actuator_length(torch.full((n, 6), live)).clamp(L.HIP_LEN_MIN_M, L.HIP_LEN_MAX_M).clamp(*a.window)
step = L.HIP_SPEED_M_S * 0.005
want_rod = rod_sync + (cmd_rod - rod_sync).clamp(-step, step)
res["armed_rod"] = float((armed._hip_rod_len - want_rod).abs().max())
res["armed_target"] = float((ta - L.hip_angle_from_length(armed._hip_rod_len, a.pins)).abs().max())
# held long enough, a drawn robot settles where the NOMINAL command rod puts its drawn linkage, not on the command
for _ in range(400):
    armed.apply()
ta = armed._asset.pos[tuple(range(6))]
res["armed_settles_on_cmd_rod"] = float((armed._hip_rod_len - cmd_rod).abs().max())
res["armed_angle_error_deg"] = [float(torch.rad2deg((ta - live).abs()).max()), float(torch.rad2deg((ta - live).abs()).mean())]
res["armed_rod_in_window"] = bool(((armed._hip_rod_len >= a.window[0] - 1e-7) & (armed._hip_rod_len <= a.window[1] + 1e-7)).all())
# a far command parks the rod at this robot's window end
far = term(n, a, live, 1.5)
for _ in range(2000):
    far.apply()
res["far_rod_at_window_hi"] = float((far._hip_rod_len - a.window[1]).abs().max())
print(json.dumps(res))
"""


@pytest.fixture(scope="module")
def dr():
    out = _py(_DR_PROBE, {"KRABBY_LEG_GEOMETRY": GEOM}, ACTIONS_PY)
    assert out.returncode == 0, out.stderr
    assert "[DR] hip_pins" in out.stdout                                         # the first reset logs its draw
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_pinned_maps_at_the_nominal_pins_are_the_unpinned_maps(dr):
    assert dr["nominal_len"] < 1e-15 and dr["nominal_arm"] < 1e-15 and dr["nominal_inv"] < 1e-15


def test_pinned_maps_round_trip_and_their_lever_is_the_derivative(dr):
    assert dr["drawn_roundtrip"] < 1e-12 and dr["drawn_arm_fd"] < 1e-7


def test_the_draws(dr):
    assert dr["nominal_before_reset"] and dr["global_rng_untouched"] and dr["same_seed_same_draw"]
    for got, half in zip(dr["offset_absmax"], (1.0, 1.5, 0.5, 5.0)):
        assert 0.8 * half < got <= half + 1e-6                                  # wide, and inside the half-width
    assert all(s > 0 for s in dr["offset_spread"]) and dr["pins_match_offsets"] < 1e-6
    lo_min, lo_max, hi_min, hi_max, span_min = dr["window"]
    assert 0.45 - 1e-7 <= lo_min <= lo_max < hi_min <= hi_max <= 0.65 + 1e-7 and span_min > 0.12
    assert dr["window_is_stops"] < 1e-6
    assert dr["subset_rows"] == [3, 7]


def test_the_draw_refusals_and_default_off(dr):
    assert "reach a corner robot" in dr["too_wide"]
    assert "unknown keys" in dr["bad_key"] and "half-width" in dr["neg"]
    assert dr["off_build"] is True


def test_the_draw_refuses_any_other_leg_geometry():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import crab_hex_linkage as L, hip_pin_dr as H\n"
            "H.HipPinDR({'u_in': 1.0, 'd_in': 1.0, 'r_in': 0.1, 'phase_deg': 1.0}, 2, 'cpu', 0, linkage=L)")
    for extra in ({}, {"KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"}):
        out = _py(code, extra)
        assert out.returncode != 0 and "SLA08 mount" in out.stderr, extra


def test_the_action_term_with_the_draw(dr):
    assert dr["zero_width_equals_plain"] < 1e-6 and dr["plain_holds"] < 1e-6
    assert dr["armed_rod"] < 1e-6 and dr["armed_target"] < 1e-6
    assert dr["armed_settles_on_cmd_rod"] < 1e-6 and dr["armed_rod_in_window"]
    assert dr["armed_angle_error_deg"][0] > 1.0                                  # the drawn robot misses the command
    assert dr["far_rod_at_window_hi"] < 1e-6


def test_the_action_term_hooks_are_guarded_blocks():
    import ast

    src = ACTIONS_PY.read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "CrabHexDelayedJointPositionAction")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_pitch_linkage")
    body = ast.unparse(fn)
    assert body.count("pin_dr is not None") == 3 and body.count("pins=") == 3
    assert "hip_actuator_length(theta_h_cmd).clamp(linkage.HIP_LEN_MIN_M, linkage.HIP_LEN_MAX_M)" in body
    assert "hip_actuator_length(theta_h_cmd, pins" not in body                    # the command keeps the nominal map


# ---------------------------------------------------------------------------------------------------- q(h) record
def _assert_close(a, b, path="q"):
    # last-digit float differences between CPUs (numpy with and without AVX-512) are not a change in the table
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), path
    else:
        assert a == b, path


def test_the_committed_q_table_is_the_scripts_output(tmp_path):
    out = tmp_path / "q.json"
    run = subprocess.run([sys.executable, "-B", str(Q_SCRIPT), "--out", str(out)], env=_env({}), capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    _assert_close(json.loads(out.read_text()), json.loads(Q_JSON.read_text()))
    q = json.loads(Q_JSON.read_text())
    assert q["plant"] == PLANT and q["h_settled_m"] == 0.9396
    assert q["hip_lever_at_window_ends_m"][1] == pytest.approx(0.0272, abs=2e-4)
    assert q["hip_actuator"]["force_n"] == 200.0 and q["hip_actuator"]["self_lock_n"] is None
    # toe shear: the zero-shear row is the table's; Isaac's settle torques imply ~0.5 x foot load outboard, and that
    # shear flips the knee torque's sign
    sh = q["shear_sensitivity"]
    assert sh["at_h"]["0.940"]["0.0"]["hip_n"] == pytest.approx(q["headline"]["settled"]["hip_rod_force_n"])
    legs = sh["isaac_settle"]["legs"]
    assert all(0.4 < l["shear_over_load"] < 0.6 and l["knee_torque_left_nm"] > 0 for l in legs)
    assert sh["isaac_settle"]["model_zero_shear_torques_nm"]["knee_left"] < 0
    assert sh["isaac_settle"]["sum_load_over_weight"] == pytest.approx(1.0, abs=0.03)
    for r in q["rows"]:
        assert r["hip_margin_n"] == pytest.approx(200.0 - abs(r["hip_rod_force_n"]))
        assert ("hip_over_rating" in r["flags"]) == (abs(r["hip_rod_force_n"]) > 200.0)
