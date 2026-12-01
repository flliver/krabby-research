"""Leg-slop knobs (leg-slop campaign, DESIGN §1 / §3.9 / §5, 2026-11-30), on CPU.

``crab_hex_omni_task/config/crab_hex/slop_knobs.py`` (``KRABBY_DR_SLOP_*``, default off, set by no preset) writes
``actions.joint_pos.slop_dr``; ``omni_knobs.apply_omni_knobs`` path-loads and applies it; ``tools/realized_plant.py``
records the armed knobs. Pinned:

* the module is pure and does not spell a stress variable; the variable names, spec keys and domains agree with
  ``mdp/slop_dr.py``;
* knobs unset (or blank) -> nothing parsed, nothing written, nothing printed (the cfg is the very same object graph);
* every form parses to the documented dict, defaults filled (RATIO 1:1 / ZETA 0.5:0.5 with KV, RAMP 0.5:0.5 with
  DEADZONE / BREAKAWAY), and that dict builds a ``SlopDR``;
* typos, malformed ranges, out-of-domain values and inert dependants are refused, naming the variable; the forward
  task's ``KRABBY_DR_MASS`` and the rod-speed DR are left alone; KV is exclusive with the stress gain scale;
* ``omni_knobs`` applies it before the stress knobs (the DR / motion / stroke / frame order after them unchanged),
  path-loads it inside the function (``dir(omni_knobs)`` unchanged), passes the stress gain variable in;
* no preset names a slop knob;
* the realized-plant stamp is unchanged without slop and carries ``slop`` (plus ``KRABBY_DR_MASS``) with it.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests" / "unit"
TASKS = REPO / "parkour" / "parkour_tasks" / "parkour_tasks"
OMNI = TASKS / "crab_hex_omni_task"
SLOP_KNOBS_PY = OMNI / "config" / "crab_hex" / "slop_knobs.py"
OMNI_KNOBS_PY = OMNI / "config" / "crab_hex" / "omni_knobs.py"
SLOP_PY = TASKS / "crab_hex_forward_task" / "mdp" / "slop_dr.py"
RP_PY = OMNI / "experiments" / "tools" / "realized_plant.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


sk = _load(SLOP_KNOBS_PY, "slop_knobs__slop_knobs_test")
dsk = _load(TESTS / "test_dr_stress_knobs.py", "test_dr_stress_knobs__slop_knobs")

VARS = ("KRABBY_DR_SLOP_KV", "KRABBY_DR_SLOP_RATIO", "KRABBY_DR_SLOP_ZETA", "KRABBY_DR_SLOP_PLAY",
        "KRABBY_DR_SLOP_YAW", "KRABBY_DR_SLOP_HOME_HIP", "KRABBY_DR_SLOP_HOME_KNEE", "KRABBY_DR_SLOP_TOE",
        "KRABBY_DR_SLOP_DEADZONE", "KRABBY_DR_SLOP_BREAKAWAY", "KRABBY_DR_SLOP_RAMP", "KRABBY_DR_SLOP_ROD_OBS")
FULL_ENV = {"KRABBY_DR_SLOP_KV": "2500:10000", "KRABBY_DR_SLOP_RATIO": "0.3333333333:3", "KRABBY_DR_SLOP_ZETA": "0.1:1",
            "KRABBY_DR_SLOP_PLAY": "0:7", "KRABBY_DR_SLOP_YAW": "15:40", "KRABBY_DR_SLOP_HOME_HIP": "0:15",
            "KRABBY_DR_SLOP_HOME_KNEE": "0:20", "KRABBY_DR_SLOP_TOE": "0:5.5", "KRABBY_DR_SLOP_DEADZONE": "5:20",
            "KRABBY_DR_SLOP_BREAKAWAY": "0:0.8", "KRABBY_DR_SLOP_RAMP": "0.2:1", "KRABBY_DR_SLOP_ROD_OBS": "1"}


def _cfg():
    return SimpleNamespace(actions=SimpleNamespace(joint_pos=SimpleNamespace(clip=None)))


def _apply(env, cfg=None, **kw):
    cfg = _cfg() if cfg is None else cfg
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        armed = sk.apply_slop_knobs(cfg, env, **kw)
    return cfg, armed, buf.getvalue()


# =============================================================================== the module
def test_the_module_is_pure_and_does_not_spell_a_stress_variable():
    assert dsk._top_level_imports(SLOP_KNOBS_PY) <= {"__future__", "math", "os"}
    assert "KRABBY_STRESS" not in SLOP_KNOBS_PY.read_text()


def test_names_and_keys_agree_with_slop_dr():
    sd = _load(SLOP_PY, "slop_dr__slop_knobs_test")
    assert sk.SLOP_VARS == VARS
    assert set(sk.SLOP_KNOB_PARSERS) == set(VARS)
    assert sk.SPEC_KEYS == sd.SPEC_KEYS and sk.SLOP_DR_ATTR == sd.SLOP_DR_ATTR == "slop_dr"
    for var, key in sk.SPEC_KEY.items():
        if key != "rod_obs":
            assert sk.DOMAINS[var] == sd.DOMAINS[key], var
    spec = sk.slop_spec(sk.parse_slop_knobs(FULL_ENV))
    sd.check_spec(spec)                                                             # what the knobs write, the term accepts
    s = sd.SlopDR(spec, 3, "cpu", 1, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=None)
    assert s.rod_obs and s.gate_on and s.kv is not None


# =============================================================================== default off
@pytest.mark.parametrize("env", [{}, {v: "" for v in VARS}, {v: "   " for v in VARS},
                                 {"KRABBY_DR_MASS": "-31.3:0", "KRABBY_DR_ROD_SPEED": "0.6:1.35"}])
def test_unset_or_blank_writes_nothing_and_prints_nothing(env):
    cfg = _cfg()
    before = copy.deepcopy(cfg)
    cfg2, armed, out = _apply(env, cfg)
    assert armed == {} and out == "" and cfg2 is cfg
    assert vars(cfg.actions.joint_pos) == vars(before.actions.joint_pos)
    assert not hasattr(cfg.actions.joint_pos, "slop_dr")
    assert sk.parse_slop_knobs(env) == {} and sk.slop_spec({}) is None
    # no action cfg at all is fine while off
    assert sk.apply_slop_knobs(SimpleNamespace(), env) == {}


# =============================================================================== forms
def test_the_full_cell_parses_to_the_documented_dict():
    cfg, armed, out = _apply(FULL_ENV)
    spec = cfg.actions.joint_pos.slop_dr
    assert spec == {"kv": [2500.0, 10000.0], "ratio": [0.3333333333, 3.0], "zeta": [0.1, 1.0], "play_mm": [0.0, 7.0],
                    "yaw_counts": [15.0, 40.0], "home_hip_counts": [0.0, 15.0], "home_knee_counts": [0.0, 20.0],
                    "toe_in": [0.0, 5.5], "deadzone_counts": [5.0, 20.0], "breakaway_s": [0.0, 0.8],
                    "ramp_s": [0.2, 1.0], "rod_obs": True}
    assert list(spec) == list(sk.SPEC_KEYS)
    assert all(type(v) is float for k, r in spec.items() if k != "rod_obs" for v in r)
    assert out.count("\n") == 1 and out.startswith("[KNOB] KRABBY_DR_SLOP_KV=2500:10000 ")
    assert set(armed) == set(VARS)


def test_defaults_are_filled():
    cfg, _, _ = _apply({"KRABBY_DR_SLOP_KV": "5000:5000"})
    spec = cfg.actions.joint_pos.slop_dr
    assert spec["kv"] == [5000.0, 5000.0] and spec["ratio"] == [1.0, 1.0] and spec["zeta"] == [0.5, 0.5]
    assert spec["ramp_s"] is None and spec["rod_obs"] is False
    cfg, _, _ = _apply({"KRABBY_DR_SLOP_BREAKAWAY": "0:0.8"})
    assert cfg.actions.joint_pos.slop_dr["ramp_s"] == [0.5, 0.5]
    assert cfg.actions.joint_pos.slop_dr["deadzone_counts"] is None
    cfg, _, _ = _apply({"KRABBY_DR_SLOP_DEADZONE": "5:20", "KRABBY_DR_SLOP_RAMP": "0.2:1"})
    assert cfg.actions.joint_pos.slop_dr["ramp_s"] == [0.2, 1.0]
    cfg, _, _ = _apply({"KRABBY_DR_SLOP_ROD_OBS": "1"})
    spec = cfg.actions.joint_pos.slop_dr
    assert spec["rod_obs"] is True and all(spec[k] is None for k in sk.SPEC_KEYS if k != "rod_obs")


def test_idempotent():
    cfg, _, _ = _apply(FULL_ENV)
    first = copy.deepcopy(cfg.actions.joint_pos.slop_dr)
    _apply(FULL_ENV, cfg)
    assert cfg.actions.joint_pos.slop_dr == first


# =============================================================================== refusals
@pytest.mark.parametrize("env, var", [
    ({"KRABBY_DR_SLOP_KVV": "1:2"}, "KRABBY_DR_SLOP_KVV"),                         # typo
    ({"KRABBY_DR_SLOPE": "1"}, "KRABBY_DR_SLOPE"),                                 # prefix look-alike
    ({"KRABBY_DR_SLOP_kv": "1:2"}, "KRABBY_DR_SLOP_kv"),
    ({"KRABBY_DR_SLOP_KV": "5000"}, "KRABBY_DR_SLOP_KV"),                          # arity
    ({"KRABBY_DR_SLOP_KV": "1:2:3"}, "KRABBY_DR_SLOP_KV"),
    ({"KRABBY_DR_SLOP_KV": "a:2"}, "KRABBY_DR_SLOP_KV"),
    ({"KRABBY_DR_SLOP_KV": "nan:2"}, "KRABBY_DR_SLOP_KV"),
    ({"KRABBY_DR_SLOP_KV": "0:5000"}, "KRABBY_DR_SLOP_KV"),                        # KV > 0
    ({"KRABBY_DR_SLOP_KV": "6000:5000"}, "KRABBY_DR_SLOP_KV"),                     # lo > hi
    ({"KRABBY_DR_SLOP_KV": "5000:2e6"}, "KRABBY_DR_SLOP_KV"),                      # typo ceiling
    ({"KRABBY_DR_SLOP_KV": "1:2", "KRABBY_DR_SLOP_RATIO": "0:3"}, "KRABBY_DR_SLOP_RATIO"),
    ({"KRABBY_DR_SLOP_KV": "1:2", "KRABBY_DR_SLOP_ZETA": "0:1"}, "KRABBY_DR_SLOP_ZETA"),     # ZETA in (0, 2]
    ({"KRABBY_DR_SLOP_KV": "1:2", "KRABBY_DR_SLOP_ZETA": "0.5:2.5"}, "KRABBY_DR_SLOP_ZETA"),
    ({"KRABBY_DR_SLOP_PLAY": "-0.5:1"}, "KRABBY_DR_SLOP_PLAY"),                    # PLAY >= 0
    ({"KRABBY_DR_SLOP_PLAY": "0:31"}, "KRABBY_DR_SLOP_PLAY"),                      # mm of rod: typo ceiling 30
    ({"KRABBY_DR_SLOP_TOE": "-5.5:0"}, "KRABBY_DR_SLOP_TOE"),                      # sign typo: LOWER is +
    ({"KRABBY_DR_SLOP_HOME_HIP": "-15:15"}, "KRABBY_DR_SLOP_HOME_HIP"),           # |d| range, sign is drawn
    ({"KRABBY_DR_SLOP_BREAKAWAY": "0:8"}, "KRABBY_DR_SLOP_BREAKAWAY"),
    ({"KRABBY_DR_SLOP_DEADZONE": "5:20", "KRABBY_DR_SLOP_RAMP": "0:1"}, "KRABBY_DR_SLOP_RAMP"),   # RAMP > 0
    ({"KRABBY_DR_SLOP_RATIO": "1:1"}, "KRABBY_DR_SLOP_RATIO"),                     # inert without KV
    ({"KRABBY_DR_SLOP_ZETA": "0.5:0.5"}, "KRABBY_DR_SLOP_ZETA"),
    ({"KRABBY_DR_SLOP_RAMP": "0.5:0.5"}, "KRABBY_DR_SLOP_RAMP"),                   # inert without DEADZONE / BREAKAWAY
    ({"KRABBY_DR_SLOP_ROD_OBS": "0"}, "KRABBY_DR_SLOP_ROD_OBS"),
    ({"KRABBY_DR_SLOP_ROD_OBS": "yes"}, "KRABBY_DR_SLOP_ROD_OBS"),
])
def test_refusals_name_the_variable(env, var):
    with pytest.raises(ValueError) as exc:
        _apply(env)
    assert var in str(exc.value)


def test_kv_is_exclusive_with_the_passed_gain_scale_variable():
    gain_var = "STRESS_GAIN_PLACEHOLDER"                                            # the caller passes the real name
    with pytest.raises(ValueError, match="exclusive"):
        _apply({"KRABBY_DR_SLOP_KV": "2500:10000", gain_var: "0.5"}, exclusive_with=(gain_var,))
    _apply({"KRABBY_DR_SLOP_KV": "2500:10000", gain_var: " "}, exclusive_with=(gain_var,))     # blank is unset
    _apply({"KRABBY_DR_SLOP_PLAY": "0:1", gain_var: "0.5"}, exclusive_with=(gain_var,))       # no KV: no clash


def test_an_armed_knob_needs_the_action_term():
    with pytest.raises(RuntimeError, match="actions.joint_pos"):
        sk.apply_slop_knobs(SimpleNamespace(actions=SimpleNamespace()), {"KRABBY_DR_SLOP_TOE": "0:1"})


# =============================================================================== omni_knobs wiring
def _apply_omni_knobs_fn():
    return next(n for n in ast.parse(OMNI_KNOBS_PY.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "apply_omni_knobs")


def test_omni_knobs_applies_the_slop_knobs_before_the_stress_knobs_and_path_loads_them_inside():
    fn = _apply_omni_knobs_fn()
    calls = [ast.unparse(s) for s in fn.body if isinstance(s, ast.Expr)]
    i_slop = calls.index("slop_knobs.apply_slop_knobs(cfg, env, exclusive_with=(_srk.KPKD_VAR,))")
    i_stress = calls.index("_srk.apply_stress_knobs(cfg, env)")
    assert calls.index("_tk.apply_rt_friction_knobs(cfg, env, exclusive_with=(_srk.MU_VAR,))") < i_slop < i_stress
    assert calls[i_stress + 1] == "_drk.apply_dr_knobs(cfg, env, exclusive_with=(_srk.ROD_SPEED_VAR,))"
    assert calls[-3:] == ["_mk.apply_motion_knobs(cfg, env)", "_sk.apply_stroke_knobs(cfg, env)",
                          "_apply_command_frame(cfg, env)"]
    assert "".join(calls).count("apply_slop_knobs") == 1
    src = OMNI_KNOBS_PY.read_text()
    assert '"crab_hex_omni_slop_knobs"' in src and '"slop_knobs.py"' in src
    tree = ast.parse(src)
    top = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert "slop_knobs" not in top and not any("SLOP" in name for name in top)       # dir(omni_knobs) unchanged


def test_omni_knobs_passes_the_real_stress_gain_variable():
    stress = _load(OMNI / "config" / "crab_hex" / "stress_knobs.py", "stress_knobs__slop_knobs_test")
    assert stress.KPKD_VAR == "KRABBY_STRESS_KPKD"
    with pytest.raises(ValueError, match="KRABBY_STRESS_KPKD"):
        _apply({"KRABBY_DR_SLOP_KV": "5000:5000", "KRABBY_STRESS_KPKD": "0.5"}, exclusive_with=(stress.KPKD_VAR,))


def test_no_preset_names_a_slop_knob():
    hits = []
    for root in (OMNI / "config", TASKS / "crab_hex_forward_task" / "config"):
        for path in root.rglob("*.py"):
            if path == SLOP_KNOBS_PY:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                        and node.value.split("=")[0].strip().startswith("KRABBY_DR_SLOP"):
                    hits.append(f"{path.relative_to(REPO)}: {node.value!r}")
    assert hits == []


def test_the_dr_knobs_typo_guard_does_not_catch_the_slop_prefix():
    drk = _load(OMNI / "config" / "crab_hex" / "dr_knobs.py", "dr_knobs__slop_knobs_test")
    assert drk.parse_dr_knobs(FULL_ENV) == {}                                       # KRABBY_DR_ROD* only


# =============================================================================== provenance
def test_the_realized_plant_stamp_records_the_armed_slop_only_when_armed():
    rp = _load(RP_PY, "realized_plant__slop_knobs_test")
    roots = {"parkour_tasks": "/a", "parkour_isaaclab": "/b", "scripts": "/c"}
    rigid = rp.build({"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_DR_MASS": "-31.3:0"}, roots)
    assert list(rigid) == ["plant", "usd_path", "leg_geometry", "hip_actuator", "spawn_z", "import_roots"]
    env = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_DR_MASS": "-31.3:0", "KRABBY_DR_SLOP_TOE": "0:5.5",
           "KRABBY_DR_SLOP_KV": " 2500:10000 ", "KRABBY_DR_SLOP_PLAY": ""}
    st = rp.build(env, roots)
    assert list(st)[:-1] == list(rigid) and st["slop"] == {
        "KRABBY_DR_SLOP_KV": "2500:10000", "KRABBY_DR_SLOP_TOE": "0:5.5", "KRABBY_DR_MASS": "-31.3:0"}
    assert rp.slop_record({"KRABBY_DR_SLOP_ROD_OBS": "1"}) == {"KRABBY_DR_SLOP_ROD_OBS": "1"}
    assert rp.slop_record({"KRABBY_DR_SLOP_PLAY": " "}) is None


def test_the_stand_specs_whitelist_exactly_these_knobs():
    """Builder B's stand specs (``sn_dagger_spec.SLOP_KNOBS``) and this module agree: a knob added here and not there
    (or the reverse) would be refused by one side or run rigid on the other."""
    spec = OMNI / "experiments" / "2026-10-11_stand_network" / "scripts" / "sn_dagger_spec.py"
    if not spec.is_file():
        pytest.skip("sn_dagger_spec.py not present")
    node = next((n for n in ast.parse(spec.read_text()).body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "SLOP_KNOBS" for t in n.targets)), None)
    if node is None:
        pytest.skip("sn_dagger_spec.py has no SLOP_KNOBS")
    assert tuple(ast.literal_eval(node.value)) == sk.SLOP_VARS
