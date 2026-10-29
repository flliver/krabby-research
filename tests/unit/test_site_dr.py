"""Site physics DR (construction-site teacher, DESIGN §6) on CPU: knobs, keys, combining, the foot material event,
the producers, the action-term draws and the proprioceptive noise.

Everything is path-loaded: ``site_dr_knobs.py`` and ``site_keys.py`` are pure; ``site_dr.py`` imports only torch at
module scope (``ManagerTermBase`` falls back to its stand-in without Isaac). The foot event runs against a stand-in
PhysX articulation view (per-link shape counts, a material buffer), the producers against stand-in envs. The action
term's side (``parkour_actions.py``) is ``test_site_actions.py``.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import math
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
SITE_DR_KNOBS_PY = OMNI / "config/crab_hex/site_dr_knobs.py"
SITE_KEYS_PY = OMNI / "config/crab_hex/site_keys.py"
SITE_TASK_KNOBS_PY = OMNI / "config/crab_hex/site_task_knobs.py"
SITE_DR_PY = OMNI / "mdp/site_dr.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


sk = _load(SITE_DR_KNOBS_PY, "site_dr_knobs__test")
keys = _load(SITE_KEYS_PY, "site_keys__test")
sd = _load(SITE_DR_PY, "site_dr__test")

DOSE = {  # the PLAN dose (DESIGN §6.1)
    "KRABBY_SITE_GROUND_COMBINE": "multiply",
    "KRABBY_SITE_FOOT_FRICTION": "0.25:1.25",
    "KRABBY_SITE_FOOT_DYN_RATIO": "0.7:1.0",
    "KRABBY_SITE_FOOT_RESTITUTION": "0:0.5",
    "KRABBY_SITE_ACTION_DELAY": "0:2",
    "KRABBY_SITE_PROP_NOISE": "1.0",
    "KRABBY_SITE_ROD_SCALE": "0.8:1.2",
    "KRABBY_SITE_CAM_SCALE": "0.8:1.2",
}


# ============================================================ names, salts, keys
def test_knob_names_parser_table_and_exports():
    assert (sk.SITE_GROUND_COMBINE_VAR, sk.SITE_FOOT_FRICTION_VAR, sk.SITE_FOOT_DYN_RATIO_VAR,
            sk.SITE_FOOT_RESTITUTION_VAR, sk.SITE_ACTION_DELAY_VAR, sk.SITE_PROP_NOISE_VAR, sk.SITE_ROD_SCALE_VAR,
            sk.SITE_CAM_SCALE_VAR) == tuple(DOSE)
    assert sk.EVAL_STRIP_VARS == sk.SITE_DR_VARS == tuple(DOSE)
    assert list(sk.SITE_DR_KNOB_PARSERS) == list(DOSE)
    # DESIGN §1.2: the parser names W4 spreads, one per var, in order
    names = ["parse_site_ground_combine", "parse_site_foot_friction", "parse_site_foot_dyn_ratio",
             "parse_site_foot_restitution", "parse_site_action_delay", "parse_site_prop_noise",
             "parse_site_rod_scale", "parse_site_cam_scale"]
    assert [f.__name__ for f in sk.SITE_DR_KNOB_PARSERS.values()] == names
    for name in names + ["SITE_DR_KNOB_PARSERS", "EVAL_STRIP_VARS", "parse_friction_floor", "apply_site_dr_knobs"]:
        assert name in sk.__all__, name
    assert all(getattr(sk, n) == v for n, v in zip(
        [a for a in sk.__all__ if a.endswith("_VAR") and a.startswith("SITE_")], DOSE))
    # pure: module-scope imports are the standard library only (the Isaac ones are lazy, inside a function)
    for path, allowed in ((SITE_DR_KNOBS_PY, {"__future__", "math", "os"}), (SITE_KEYS_PY, {"__future__"}),
                          (SITE_DR_PY, {"__future__", "math", "torch"})):
        tree = ast.parse(path.read_text())
        top = {n.module if isinstance(n, ast.ImportFrom) else n.names[0].name
               for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
        assert top <= allowed, (path.name, top)


def test_salts_are_the_ascii_names_and_seeds_are_private():
    assert sd.SITE_FOOT_SALT == int.from_bytes(b"sitefoot", "big")
    assert sd.SITE_ACT_SALT == int.from_bytes(b"siteact", "big")
    assert sd.PROP_NOISE_SALT == int.from_bytes(b"sitenoise", "big")
    for salt in (sd.SITE_FOOT_SALT, sd.SITE_ACT_SALT, sd.PROP_NOISE_SALT):
        assert sd.site_seed(7, salt) == (7 + salt) % (1 << 63)
        assert sd.site_seed(None, salt) == sd.site_seed(0, salt)
        assert 0 <= sd.site_seed(2**62, salt) < 2**63
    seeds = {sd.site_seed(1, s) for s in (sd.SITE_FOOT_SALT, sd.SITE_ACT_SALT, sd.PROP_NOISE_SALT)}
    assert len(seeds) == 3 and 1 not in seeds
    a, b = sd.make_generator(3, sd.SITE_ACT_SALT), sd.make_generator(3, sd.SITE_ACT_SALT)
    assert torch.equal(torch.rand(5, generator=a), torch.rand(5, generator=b))


def test_site_keys_literal_is_the_two_knob_modules_concatenated():
    assert keys.eval_strip_keys() is keys.EVAL_STRIP_KEYS
    assert len(keys.EVAL_STRIP_KEYS) == 19 == len(set(keys.EVAL_STRIP_KEYS))     # 15 + PLAN_rev1's four
    assert keys.EVAL_STRIP_KEYS[:8] == sk.EVAL_STRIP_VARS
    if not SITE_TASK_KNOBS_PY.exists():
        pytest.skip("site_task_knobs.py (W5) not present yet: the W5 half of the pin is unchecked")
    stk = _load(SITE_TASK_KNOBS_PY, "site_task_knobs__site_dr_test")
    assert keys.EVAL_STRIP_KEYS == tuple(sk.EVAL_STRIP_VARS) + tuple(stk.EVAL_STRIP_VARS)


# ============================================================ parsers
def test_range_parsers_accept_reject_and_round_trip():
    cases = [
        (sk.parse_site_foot_friction, ["0.25:1.25", "0.05:0.05", "2:2", " 0.3 : 0.9 "],
         ["0.04:1", "0.3:2.1", "1:0.5", "0.5", "a:b", "nan:1", "0.3:inf", "1:2:3"]),
        (sk.parse_site_foot_dyn_ratio, ["0.7:1.0", "1:1", "0.01:0.5"], ["0:1", "0.5:1.1", "0.9:0.8", "-0.1:0.5"]),
        (sk.parse_site_foot_restitution, ["0:0.5", "0:0", "1:1"], ["-0.1:0.5", "0:1.01", "0.6:0.5"]),
        (sk.parse_site_rod_scale, ["0.8:1.2", "0.5:1.5", "1:1"], ["0.4:1", "1:1.6", "1.2:0.8"]),
        (sk.parse_site_cam_scale, ["0.8:1.2", "0.5:0.5"], ["0.49:1", "0.9:1.51"]),
    ]
    for parse, good, bad in cases:
        assert parse(None) is None and parse("") is None and parse("  ") is None
        for text in good:
            lo, hi = parse(text)
            assert isinstance(lo, float) and isinstance(hi, float) and lo <= hi
            for fmt in (f"{lo}:{hi}", f"{lo!r}:{hi!r}", f"{lo:g}:{hi:g}"):
                assert parse(fmt) == (lo, hi), (parse.__name__, fmt)
        for text in bad:
            with pytest.raises(ValueError):
                parse(text)
    assert sk.parse_site_foot_restitution("-0:0.5") == (0.0, 0.5)
    assert math.copysign(1.0, sk.parse_site_foot_restitution("-0:0.5")[0]) == 1.0


def test_scalar_and_mode_parsers():
    p = sk.parse_site_ground_combine
    assert p(None) is None and p("") is None and p("average") is None and p(" Average ") is None
    assert p("multiply") == "multiply" == p(p("multiply"))
    for bad in ("max", "min", "mult", "1"):
        with pytest.raises(ValueError):
            p(bad)
    d = sk.parse_site_action_delay
    assert d(None) is None and d("") is None
    assert d("0:2") == (0, 2) and d("0:0") == (0, 0) and d("7:7") == (7, 7) and d(" 1 : 3 ") == (1, 3)
    assert d(f"{0}:{2}") == (0, 2)
    for bad in ("0:8", "-1:2", "2:1", "0.5:2", "2", "a:b"):
        with pytest.raises(ValueError):
            d(bad)
    n = sk.parse_site_prop_noise
    assert n(None) is None and n("") is None and n("0") is None and n("0.0") is None
    assert n("1.0") == 1.0 and n("2") == 2.0 and n(repr(0.37)) == 0.37
    for bad in ("-0.1", "2.01", "nan", "x"):
        with pytest.raises(ValueError):
            n(bad)


def test_composition_refusals_and_friction_floor():
    assert sk.parse_site_dr_knobs({}) is None
    assert sk.parse_site_dr_knobs({k: "" for k in DOSE}) is None
    assert sk.parse_site_dr_knobs({"KRABBY_SITE_GROUND_COMBINE": "average", "KRABBY_SITE_PROP_NOISE": "0"}) is None
    full = sk.parse_site_dr_knobs(DOSE)
    assert full["KRABBY_SITE_FOOT_FRICTION"] == (0.25, 1.25) and full["KRABBY_SITE_ACTION_DELAY"] == (0, 2)
    fr = {k: DOSE[k] for k in ("KRABBY_SITE_GROUND_COMBINE", "KRABBY_SITE_FOOT_FRICTION",
                               "KRABBY_SITE_FOOT_DYN_RATIO", "KRABBY_SITE_FOOT_RESTITUTION")}
    assert sk.parse_site_dr_knobs(fr) is not None
    for drop in fr:
        env = {k: v for k, v in fr.items() if k != drop}
        if drop == "KRABBY_SITE_FOOT_FRICTION":
            with pytest.raises(ValueError, match="set but KRABBY_SITE_FOOT_FRICTION is not"):
                sk.parse_site_dr_knobs(env)
        elif drop == "KRABBY_SITE_GROUND_COMBINE":
            with pytest.raises(ValueError, match="KRABBY_SITE_GROUND_COMBINE=multiply"):
                sk.parse_site_dr_knobs(env)
            with pytest.raises(ValueError, match="KRABBY_SITE_GROUND_COMBINE=multiply"):
                sk.parse_site_dr_knobs({**env, "KRABBY_SITE_GROUND_COMBINE": "average"})
        else:
            with pytest.raises(ValueError, match=drop):
                sk.parse_site_dr_knobs(env)
    for lone in ("KRABBY_SITE_FOOT_DYN_RATIO", "KRABBY_SITE_FOOT_RESTITUTION"):
        with pytest.raises(ValueError, match="silently do nothing"):
            sk.parse_site_dr_knobs({lone: DOSE[lone]})
    # combine alone, and each action / noise knob alone, are legal
    for k in ("KRABBY_SITE_GROUND_COMBINE", "KRABBY_SITE_ACTION_DELAY", "KRABBY_SITE_PROP_NOISE",
              "KRABBY_SITE_ROD_SCALE", "KRABBY_SITE_CAM_SCALE"):
        assert sk.parse_site_dr_knobs({k: DOSE[k]}) is not None
    # W1's ramp-cap contract
    assert sk.parse_friction_floor({}) is None
    assert sk.parse_friction_floor({"KRABBY_SITE_FOOT_FRICTION": ""}) is None
    assert sk.parse_friction_floor(DOSE) == 0.25
    with pytest.raises(ValueError):
        sk.parse_friction_floor({"KRABBY_SITE_FOOT_FRICTION": "0.01:1"})


# ============================================================ the applier
class _Mat:
    def __init__(self):
        self.friction_combine_mode = "average"
        self.restitution_combine_mode = "average"
        self.static_friction = 1.0
        self.dynamic_friction = 1.0
        self.restitution = 0.0


class _OmniObsFunc:
    OBSERVED_COMMAND_SLOTS = (0, 1)


def _cfg(*, use_delay=True, history_length=8, alias_material=True, obs=True):
    terrain_pm = _Mat()
    sim_pm = terrain_pm if alias_material else _Mat()
    term = types.SimpleNamespace(func=_OmniObsFunc, params={"history_length": 10})
    other = types.SimpleNamespace(func=object, params={})
    policy = types.SimpleNamespace(**({"policy_obs": term} if obs else {}), other=other)
    return types.SimpleNamespace(
        scene=types.SimpleNamespace(terrain=types.SimpleNamespace(physics_material=terrain_pm)),
        sim=types.SimpleNamespace(physics_material=sim_pm),
        events=types.SimpleNamespace(physics_material="shipped", reset_root_state="spawn"),
        actions=types.SimpleNamespace(joint_pos=types.SimpleNamespace(use_delay=use_delay,
                                                                      history_length=history_length,
                                                                      action_delay_steps=[1, 1])),
        observations=types.SimpleNamespace(policy=policy),
    )


class _TermCfg:
    def __init__(self, func, mode, params):
        self.func, self.mode, self.params = func, mode, params


class _Entity:
    def __init__(self, name, **kw):
        self.name, self.kw = name, kw

    def __eq__(self, other):
        return isinstance(other, _Entity) and (self.name, self.kw) == (other.name, other.kw)


def _stub_isaac(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab.managers",
                        types.SimpleNamespace(EventTermCfg=_TermCfg, SceneEntityCfg=_Entity))
    monkeypatch.setitem(sys.modules, "parkour_tasks.crab_hex_omni_task.mdp.site_dr", sd)


def _snapshot(cfg):
    return copy.deepcopy(cfg)


def _same(a, b) -> bool:
    if isinstance(a, types.SimpleNamespace) or hasattr(a, "__dict__") and not isinstance(a, type):
        if type(a) is not type(b) or set(vars(a)) != set(vars(b)):
            return False
        return all(_same(vars(a)[k], vars(b)[k]) for k in vars(a))
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    return a == b


def test_unset_or_off_writes_nothing_and_prints_nothing(capsys):
    offs = ({}, {k: "" for k in DOSE}, {"KRABBY_SITE_GROUND_COMBINE": "average", "KRABBY_SITE_PROP_NOISE": "0"},
            {"KRABBY_OMNI_CLOCK_HIDE": "1"})
    for environ in offs:
        cfg = _cfg()
        before = _snapshot(cfg)
        sk.apply_site_dr_knobs(cfg, environ)
        assert _same(cfg, before)
        assert not hasattr(cfg.events, sk.SITE_FOOT_EVENT)
        assert not any(hasattr(cfg.actions.joint_pos, a) for a in (sk.SITE_DELAY_ATTR, sk.SITE_ROD_ATTR,
                                                                     sk.SITE_CAM_ATTR))
        assert "prop_noise" not in cfg.observations.policy.policy_obs.params
    # off never needs any block (nothing is read)
    sk.apply_site_dr_knobs(types.SimpleNamespace(), {})
    assert capsys.readouterr().out == ""


def test_armed_writes_exactly_the_named_locations(monkeypatch, capsys):
    _stub_isaac(monkeypatch)
    for alias in (True, False):
        cfg = _cfg(alias_material=alias)
        before = _snapshot(cfg)
        sk.apply_site_dr_knobs(cfg, DOSE)
        for pm in (cfg.scene.terrain.physics_material, cfg.sim.physics_material):
            assert (pm.friction_combine_mode, pm.restitution_combine_mode) == ("multiply", "max")
            assert (pm.static_friction, pm.dynamic_friction, pm.restitution) == (1.0, 1.0, 0.0)
        term = getattr(cfg.events, sk.SITE_FOOT_EVENT)
        assert term.func is sd.site_foot_material and term.mode == "startup"
        assert term.params == {"asset_cfg": _Entity("robot"), "friction_range": (0.25, 1.25),
                               "dyn_ratio_range": (0.7, 1.0), "restitution_range": (0.0, 0.5),
                               "foot_legs": ("FL", "FR", "ML", "MR", "RL", "RR")}
        # appended AFTER the shipped material event (startup terms run in insertion order)
        assert list(vars(cfg.events)) == ["physics_material", "reset_root_state", sk.SITE_FOOT_EVENT]
        jp = cfg.actions.joint_pos
        assert (jp.site_delay_range, jp.site_rod_scale, jp.site_cam_scale) == ((0, 2), (0.8, 1.2), (0.8, 1.2))
        assert cfg.observations.policy.policy_obs.params == {"history_length": 10, "prop_noise": 1.0}
        assert cfg.observations.policy.other.params == {}
        # nothing else moved
        assert _same(cfg.observations.policy.other, before.observations.policy.other)
        assert cfg.events.reset_root_state == "spawn" and jp.action_delay_steps == [1, 1]
    out = capsys.readouterr().out
    for var, val in DOSE.items():
        assert f"[KNOB] {var}={val} consumed" in out


def test_event_params_match_the_class_call_signature():
    """IsaacLab's static check (``ManagerBase._resolve_common_term_cfg``): params == ``__call__``'s arguments after
    (self, env, env_ids), none of them defaulted."""
    spec = sk.parse_site_dr_knobs(DOSE)
    params = sk.site_foot_event_params(spec, _Entity("robot"))
    sig = inspect.signature(sd.site_foot_material.__call__).parameters
    assert list(sig)[:3] == ["self", "env", "env_ids"]
    assert set(list(sig)[3:]) == set(params)
    assert all(p.default is inspect.Parameter.empty for p in sig.values())
    assert params["foot_legs"] == sd.FOOT_LEGS == sk.SITE_FOOT_LEGS


def test_applier_refusals(monkeypatch):
    _stub_isaac(monkeypatch)
    delay = {"KRABBY_SITE_ACTION_DELAY": "0:2"}
    with pytest.raises(ValueError, match="use_delay"):
        sk.apply_site_dr_knobs(_cfg(use_delay=False), delay)
    sk.apply_site_dr_knobs(_cfg(history_length=3), delay)                          # hi 2 = H - 1: fine
    with pytest.raises(ValueError, match="history_length - 1 = 2"):
        sk.apply_site_dr_knobs(_cfg(history_length=3), {"KRABBY_SITE_ACTION_DELAY": "0:3"})
    with pytest.raises(RuntimeError, match="no omni observation term"):
        sk.apply_site_dr_knobs(_cfg(obs=False), {"KRABBY_SITE_PROP_NOISE": "1"})
    cfg = _cfg()
    cfg.events = None
    with pytest.raises(RuntimeError, match="no events block"):
        sk.apply_site_dr_knobs(cfg, DOSE)
    cfg = _cfg()
    cfg.sim.physics_material = None
    with pytest.raises(RuntimeError, match="sim.physics_material"):
        sk.apply_site_dr_knobs(cfg, {"KRABBY_SITE_GROUND_COMBINE": "multiply"})
    with pytest.raises(RuntimeError, match="actions.joint_pos"):
        sk.apply_site_dr_knobs(types.SimpleNamespace(actions=None), {"KRABBY_SITE_ROD_SCALE": "0.8:1.2"})


# ============================================================ combining
def test_combine_truth_table_and_priority():
    a, b = torch.tensor([0.4, 1.6]), torch.tensor([1.0, 1.0])
    assert torch.allclose(sd.combine(a, b, "average"), torch.tensor([0.7, 1.3]))
    assert torch.equal(sd.combine(a, b, "min"), torch.tensor([0.4, 1.0]))
    assert torch.allclose(sd.combine(a, b, "multiply"), a)
    assert torch.equal(sd.combine(a, b, "max"), torch.tensor([1.0, 1.6]))
    assert torch.equal(sd.combine(a, 1.0, "max"), torch.tensor([1.0, 1.6]))          # scalar broadcast
    assert sd.COMBINE_PRIORITY == {"average": 0, "min": 1, "multiply": 2, "max": 3}
    modes = list(sd.COMBINE_PRIORITY)
    for ma in modes:
        for mb in modes:
            want = max(ma, mb, key=sd.COMBINE_PRIORITY.__getitem__)
            assert torch.equal(sd.effective(a, ma, b, mb), sd.combine(a, b, want)), (ma, mb)
            assert torch.equal(sd.effective(a, ma, b, mb), sd.effective(a, mb, b, ma))   # symmetric in the modes
    with pytest.raises(ValueError, match="combine mode"):
        sd.combine(a, b, "mean")
    with pytest.raises(ValueError, match="combine mode"):
        sd.effective(a, "average", b, "Multiply")


def test_the_site_and_eval_effective_values():
    mu = torch.tensor([0.25, 0.8, 1.25])
    # site: robot average vs ground multiply -> the foot draw; restitution max against e_ground 0 -> the foot draw
    assert torch.equal(sd.effective(mu, sd.ROBOT_COMBINE_MODE, 1.0, "multiply"), mu)
    e = torch.tensor([0.0, 0.2, 0.5])
    assert torch.equal(sd.effective(e, sd.ROBOT_COMBINE_MODE, 0.0, "max"), e)
    # stripped eval env: both average, ground 1.0 -> (1 + bucket) / 2, in [0.8, 1.5] for the shipped (0.6, 2.0)
    bucket = torch.tensor([0.6, 2.0])
    assert torch.allclose(sd.effective(bucket, "average", 1.0, "average"), torch.tensor([0.8, 1.5]))


# ============================================================ the foot material event (stand-in PhysX)
LINKS = ["body", "FL_Hip", "FL_Footpad", "FR_Footpad", "ML_Footpad", "MR_Tibia", "MR_Footpad", "RL_Footpad",
         "RR_Footpad", "RR_Tibia"]
SHAPES = [3, 1, 2, 1, 1, 2, 1, 3, 1, 1]          # deliberately uneven: the map must use the per-link counts


class _View:
    def __init__(self, n, shapes):
        self.link_paths = [[f"/World/envs/env_0/Robot/{name}" for name in LINKS]]
        self.max_shapes = sum(shapes)
        g = torch.Generator().manual_seed(5)
        self.materials = torch.rand(n, self.max_shapes, 3, generator=g) + 0.6
        self.sets = []

    def get_material_properties(self):
        return self.materials.clone()

    def set_material_properties(self, mats, ids):
        self.materials[ids] = mats[ids]
        self.sets.append(ids.clone())


class _Asset:
    def __init__(self, n, shapes=SHAPES):
        self.root_physx_view = _View(n, shapes)
        counts = dict(zip(self.root_physx_view.link_paths[0], shapes))
        self._physics_sim_view = types.SimpleNamespace(
            create_rigid_body_view=lambda p: types.SimpleNamespace(max_shapes=counts[p]))

    def find_bodies(self, name):
        ids = [i for i, n in enumerate(LINKS) if n == name]
        return ids, [LINKS[i] for i in ids]


def _event_env(n=8, seed=11, shapes=SHAPES):
    asset = _Asset(n, shapes)
    return types.SimpleNamespace(num_envs=n, device="cpu", scene={"robot": asset}, cfg=types.SimpleNamespace(seed=seed))


def _foot_term(env):
    spec = sk.parse_site_dr_knobs(DOSE)
    cfg = types.SimpleNamespace(params=sk.site_foot_event_params(spec, _Entity("robot")))
    return sd.site_foot_material(cfg, env), cfg.params


def _foot_slices():
    starts = [sum(SHAPES[:i]) for i in range(len(SHAPES))]
    return {leg: slice(starts[LINKS.index(f"{leg}_Footpad")], starts[LINKS.index(f"{leg}_Footpad")]
                       + SHAPES[LINKS.index(f"{leg}_Footpad")]) for leg in sd.FOOT_LEGS}


def test_shape_map_is_per_link_and_checked():
    env = _event_env()
    ranges = sd.foot_shape_ranges(env.scene["robot"])
    want = _foot_slices()
    assert ranges == [(want[leg].start, want[leg].stop) for leg in sd.FOOT_LEGS]
    bad = _event_env()
    bad.scene["robot"].root_physx_view.max_shapes += 1
    with pytest.raises(ValueError, match="per-link shapes sum"):
        sd.foot_shape_ranges(bad.scene["robot"])


def test_foot_event_writes_feet_only_one_shared_draw_per_env():
    env = _event_env()
    term, params = _foot_term(env)
    before = env.scene["robot"].root_physx_view.materials.clone()
    rng = torch.get_rng_state()
    term(env, None, **params)
    assert torch.equal(torch.get_rng_state(), rng)                    # private generator: global stream untouched
    after = env.scene["robot"].root_physx_view.materials
    feet = _foot_slices()
    foot_cols = torch.zeros(after.shape[1], dtype=torch.bool)
    for s in feet.values():
        foot_cols[s] = True
    assert torch.equal(after[:, ~foot_cols], before[:, ~foot_cols])   # every non-foot shape untouched
    per_env = after[:, feet["FL"].start]                               # (N, 3)
    for s in feet.values():
        for k in range(s.start, s.stop):
            assert torch.equal(after[:, k], per_env)                   # all six feet, all their shapes: one draw
    mu_s, mu_d, e = per_env.unbind(-1)
    assert bool(((mu_s >= 0.25) & (mu_s <= 1.25)).all())
    ratio = mu_d / mu_s
    assert bool(((ratio >= 0.7 - 1e-6) & (ratio <= 1.0 + 1e-6)).all())
    assert bool(((e >= 0.0) & (e <= 0.5)).all())
    assert len(set(mu_s.tolist())) == env.num_envs                     # per env, not one global draw
    assert torch.equal(env._krabby_site_foot_material, per_env[:, None, :].expand(-1, 6, 3))
    assert env._krabby_site_foot_material.dtype == torch.float32
    # deterministic at a fixed env seed; a different seed differs
    env2 = _event_env()
    term2, _ = _foot_term(env2)
    term2(env2, None, **params)
    assert torch.equal(env2.scene["robot"].root_physx_view.materials, after)
    env3 = _event_env(seed=12)
    term3, _ = _foot_term(env3)
    term3(env3, None, **params)
    assert not torch.equal(env3.scene["robot"].root_physx_view.materials, after)


def test_foot_event_partial_ids_and_param_check():
    env = _event_env()
    term, params = _foot_term(env)
    before = env.scene["robot"].root_physx_view.materials.clone()
    term(env, torch.tensor([1, 5]), **params)
    after = env.scene["robot"].root_physx_view.materials
    others = [i for i in range(env.num_envs) if i not in (1, 5)]
    assert torch.equal(after[others], before[others])
    assert not torch.equal(after[[1, 5]], before[[1, 5]])
    assert torch.equal(env._krabby_site_foot_material[others], torch.zeros(len(others), 6, 3))
    for bad in ({"friction_range": (0.0, 1.0)}, {"dyn_ratio_range": (0.0, 1.0)}, {"restitution_range": (0.0, 1.1)},
                {"friction_range": (1.0, 0.5)}):
        cfg = types.SimpleNamespace(params={**params, **bad})
        with pytest.raises(ValueError):
            sd.site_foot_material(cfg, _event_env())


# ============================================================ the producers
def _producer_env(n=4, mode="average", static=1.0):
    env = _event_env(n)
    env.cfg.scene = types.SimpleNamespace(terrain=types.SimpleNamespace(
        physics_material=types.SimpleNamespace(static_friction=static, friction_combine_mode=mode)))
    return env


def test_foot_mu_eff_fallback_cache_and_refresh():
    env = _producer_env()
    view = env.scene["robot"].root_physx_view
    feet = _foot_slices()
    first = [feet[leg].start for leg in sd.FOOT_LEGS]
    mu = sd.foot_mu_eff(env)
    assert mu.shape == (4, 6) and mu.dtype == torch.float32
    assert torch.allclose(mu, (view.materials[:, first, 0] + 1.0) / 2)       # shipped DR: average vs ground 1.0
    view.materials[:, :, 0] += 0.5                                            # a material change after the cache
    assert sd.foot_mu_eff(env) is mu                                          # cached: the same object
    fresh = sd.foot_mu_eff(env, refresh=True)
    assert torch.allclose(fresh, (view.materials[:, first, 0] + 1.0) / 2)
    assert sd.foot_mu_eff(env) is fresh
    # through .unwrapped
    assert sd.foot_mu_eff(types.SimpleNamespace(unwrapped=env)) is fresh


def test_foot_mu_eff_prefers_the_site_event_record():
    env = _producer_env(mode="multiply")
    term, params = _foot_term(env)
    sd.foot_mu_eff(env)                                    # a pre-event cache ...
    term(env, None, **params)
    assert env._krabby_site_mu_eff is None                 # ... is dropped by the event
    mu = sd.foot_mu_eff(env)
    assert torch.equal(mu, env._krabby_site_foot_material[:, :, 0])          # multiply x 1.0 = the foot draw
    assert torch.equal(mu[:, :1].expand(-1, 6), mu)                           # shared by the six feet (P1)
    with pytest.raises(RuntimeError, match="physics_material"):
        sd.foot_mu_eff(types.SimpleNamespace(cfg=types.SimpleNamespace(scene=None), _krabby_site_foot_material=
                                             torch.ones(1, 6, 3), device="cpu"))


def test_action_delay_steps_reads_the_term():
    term = types.SimpleNamespace(realised_delay_steps=lambda: torch.tensor([0, 1, 2], dtype=torch.long))
    env = types.SimpleNamespace(device="cpu", action_manager=types.SimpleNamespace(get_term=lambda name: term))
    out = sd.action_delay_steps(types.SimpleNamespace(unwrapped=env))
    assert out.dtype == torch.float32 and out.tolist() == [0.0, 1.0, 2.0]
    env.action_manager = types.SimpleNamespace(get_term=lambda name: object())
    with pytest.raises(RuntimeError, match="realised_delay_steps"):
        sd.action_delay_steps(env)


# ============================================================ the action-term draws
def test_draw_site_actions_ranges_and_fixed_consumption():
    g = torch.Generator().manual_seed(1)
    delay, rod, cam = sd.draw_site_actions(4096, g, (0, 2), (0.8, 1.2), (0.8, 1.2))
    assert delay.dtype == torch.long and set(delay.tolist()) == {0, 1, 2}
    counts = torch.bincount(delay, minlength=3).double() / 4096
    assert bool(((counts - 1 / 3).abs() < 0.03).all())
    for s in (rod, cam):
        assert s.dtype == torch.float32 and bool(((s >= 0.8) & (s <= 1.2)).all())
    assert not torch.equal(rod, cam)
    assert sd.draw_site_actions(3, g, (1, 1), None, None)[0].tolist() == [1, 1, 1]
    # fixed consumption: whatever is armed, the stream advances by the same block
    states = []
    for ranges in (((0, 2), None, None), (None, (0.8, 1.2), None), ((0, 2), (0.8, 1.2), (0.8, 1.2))):
        g = torch.Generator().manual_seed(9)
        out = sd.draw_site_actions(5, g, *ranges)
        assert [x is None for x in out] == [r is None for r in ranges]
        states.append(g.get_state())
    assert all(torch.equal(states[0], s) for s in states)


# ============================================================ proprioceptive noise
def test_noise_table():
    s = sd.PROP_NOISE_SCALE
    assert len(s) == 89
    assert s[0:3] == (0.05,) * 3 and s[3:5] == (0.05,) * 2 and s[5:13] == (0.0,) * 8
    assert s[13:15] == (0.2,) * 2 and s[15:17] == (0.0,) * 2 and s[17:41] == (0.01,) * 24
    assert s[41:65] == (0.075,) * 24 and s[65:83] == (0.0,) * 18 and s[83:89] == (0.05,) * 6
    assert sd.PROP_NOISE_COLS == tuple(i for i in range(89) if s[i] > 0)


def test_noise_is_bounded_zero_on_unscaled_columns_and_drawless_at_zero():
    torch.manual_seed(0)
    base = torch.randn(64, 89)
    base[:, 5] = -0.0                                       # a signed zero on an unscaled column stays bitwise
    scale = torch.tensor(sd.PROP_NOISE_SCALE)
    for level in (1.0, 2.0, 0.3):
        buf = base.clone()
        g = sd.make_generator(4, sd.PROP_NOISE_SALT)
        rng = torch.get_rng_state()
        sd.apply_prop_noise_(buf, level, g)
        assert torch.equal(torch.get_rng_state(), rng)      # private stream only
        delta = buf - base
        zero = scale == 0
        assert torch.equal(buf[:, zero], base[:, zero])
        assert math.copysign(1.0, float(buf[0, 5])) == -1.0
        assert bool((delta.abs() <= level * scale + 1e-6).all())
        assert bool((delta[:, ~zero] != 0).float().mean() > 0.99)
        assert float(delta[:, 41:65].abs().max()) > 0.5 * level * 0.075     # it actually spans the band
    g = torch.Generator().manual_seed(3)
    state = g.get_state()
    buf = base.clone()
    sd.apply_prop_noise_(buf, 0.0, g)
    assert torch.equal(buf, base) and torch.equal(g.get_state(), state)       # no draw at level 0
    # deterministic at a fixed seed
    a, b = base.clone(), base.clone()
    sd.apply_prop_noise_(a, 1.0, sd.make_generator(4, sd.PROP_NOISE_SALT))
    sd.apply_prop_noise_(b, 1.0, sd.make_generator(4, sd.PROP_NOISE_SALT))
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="89"):
        sd.apply_prop_noise_(torch.zeros(4, 90), 1.0, g)
    for bad in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="level"):
            sd.apply_prop_noise_(torch.zeros(4, 89), bad, g)
