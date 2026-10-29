# SPDX-License-Identifier: BSD-3-Clause
"""The site task knobs (``config/crab_hex/site_task_knobs.py``) and the site reward / termination terms and slack
twins (``mdp/site_rewards.py``) -- site teacher DESIGN §7.1, §7.4. CPU only, no Isaac.

``site_task_knobs`` is path-loaded under ``omni_knobs``' module name; ``site_rewards`` (and its pure siblings
``site_raster`` / ``site_task_math``) under their real dotted names with stub parent packages. The slack twins'
ORIGINALS are lifted out of their shipped sources with ``ast`` (IsaacLab's ``rewards.py`` located through
``sys.meta_path``, never imported; the parkour and omni reward modules) and exec'd against stub base classes, then
injected into ``site_rewards._ORIGINALS``, so "bitwise" is against the code that ships. IsaacLab's own term
signature check (``ManagerBase._resolve_common_term_cfg``) and ``callable_to_string`` are lifted the same way.

Pinned here:

* parsers: blank / off spellings -> None, malformed raise, ``parse(format(v)) == v``; ``EVAL_STRIP_VARS`` order;
* the applier: unset / off writes nothing (deep-compared cfg, no print); armed adds exactly the named terms with
  their params; the requires-site / CRASH_N / facing-sigma refusals;
* the slack SWAP / KEEP lists against F19 p2a / p3a / p3b ``params/env.yaml`` (skipped if absent), an unknown
  nonzero-weight reader raises, a func owned by someone else raises, weights unchanged by the swap, the twin
  names = W4's dump-audit table;
* every twin passes the manager's signature check with the F19 params and dumps as ``...site_rewards:<twin>``;
* twins are bitwise their originals on unblocked rows; on blocked rows a standing robot pays 0 on every swapped
  penalty, the full exp, and no gated income;
* the void / edge / blocker-contact terms on a stand-in env, the impact termination, the per-step cache;
* the corridor geometry (PLAN_rev1 B1): ``KRABBY_SITE_SLACK_GEOM`` / ``_HALFW`` parsers and parent refusals; the
  applier writes the parkour-term attributes and swaps the yaw set only when armed (blank = today's cfg); the yaw set
  pinned against F19; the yaw twins' signatures / dump names; every planar and yaw twin bitwise its original on
  unblocked rows (also inside a blocked batch); blank geometry = HEAD's ladder expressions, no latch state; the
  latch set / hold / clear truth table (resample, episode reset, slow, out of reach; 1.96 m edge; per env, once per
  physics step, no RNG); the yaw-blocked turn hold (excess feet / foot idle 0 for a six-foot stand, facing at its
  maximum, yaw-rate target 0); the T4 / nearest-blocker / cross-track producers and the critic columns.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import io
import math
import re
import sys
import textwrap
import types
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
OMNI_MDP = OMNI / "mdp"
FWD_MDP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp"
LIB_MDP = REPO / "parkour/parkour_isaaclab/envs/mdp"
PARKOURS_DIR = LIB_MDP / "parkours"
KNOBS_PY = OMNI / "config/crab_hex/site_task_knobs.py"
RUN_CANDIDATES_PY = OMNI / "experiments/tools/run_candidates.py"
F19_ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher")
F19_STAGES = {"p2a": "2026-10-21_23-06-12_seed19_X06_p2a_A15pB", "p3a": "2026-10-22_03-27-53_seed19_X07_p3a_A15pB",
              "p3b": "2026-10-22_11-14-00_seed19_X08_p3b_A15pB"}


def _load_real_module(dotted: str, path: Path) -> types.ModuleType:
    """Get-or-create loader of ``test_omni_p2b_knobs.py`` (real source dirs as stub packages' ``__path__``)."""
    if dotted in sys.modules:
        return sys.modules[dotted]
    parts = dotted.split(".")
    directory = path.parent
    for i in range(len(parts) - 1, 0, -1):
        name = ".".join(parts[:i])
        pkg = sys.modules.get(name)
        if pkg is None:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(directory)]
            sys.modules[name] = pkg
        elif str(directory) not in getattr(pkg, "__path__", []):
            pkg.__path__ = list(getattr(pkg, "__path__", [])) + [str(directory)]
        directory = directory.parent
    spec = importlib.util.spec_from_file_location(dotted, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = mod
    spec.loader.exec_module(mod)
    setattr(sys.modules[".".join(parts[:-1])], parts[-1], mod)
    return mod


def _path_load(name: str, path: Path):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


_PKG = "parkour_tasks.crab_hex_omni_task.mdp"
_load_real_module("parkour_isaaclab.envs.mdp.parkours.exposure_stats", PARKOURS_DIR / "exposure_stats.py")
_load_real_module(f"{_PKG}.omni_exposure", OMNI_MDP / "omni_exposure.py")
sr = _load_real_module(f"{_PKG}.site_raster", OMNI_MDP / "site_raster.py")
stk = _path_load("crab_hex_omni_site_task_knobs", KNOBS_PY)
rew = _load_real_module(f"{_PKG}.site_rewards", OMNI_MDP / "site_rewards.py")
stm = sys.modules[f"{_PKG}.site_task_math"]


# ============================================================================ lifted shipped sources
def _isaaclab_root() -> Path | None:
    """IsaacLab's package dir, located through ``sys.meta_path`` (never imported; see test_crab_hex_omni_rewards)."""
    for finder in sys.meta_path:
        try:
            spec = finder.find_spec("isaaclab", None)
        except Exception:  # noqa: BLE001
            continue
        if spec is not None and spec.origin:
            return Path(spec.origin).parent
    fallback = Path("/home/nickmagus/krabby/IsaacLab/source/isaaclab/isaaclab")
    return fallback if fallback.is_dir() else None


ISAACLAB = _isaaclab_root()
needs_isaaclab_src = pytest.mark.skipif(ISAACLAB is None, reason="IsaacLab sources not on this machine")


def _lift(path: Path, names, ns: dict) -> dict:
    """Exec the named module-level defs / classes / assignments of ``path`` into ``ns``."""
    src = path.read_text()
    tree = ast.parse(src)
    chunks = []
    found = set()
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and name in names:
            chunks.append(textwrap.dedent(ast.get_source_segment(src, node)))
            found.add(name)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            chunks.append(ast.get_source_segment(src, node))
            found |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    missing = set(names) - found
    assert not missing, f"{path.name}: not found {sorted(missing)}"
    exec(compile("from __future__ import annotations\n" + "\n\n".join(chunks), str(path), "exec"), ns)  # noqa: S102
    return ns


@dataclass
class SceneEntityCfg:
    name: str
    body_names: object = None
    body_ids: object = None
    preserve_order: bool = False


class ManagerTermBase:
    """Stand-in for IsaacLab's: the attributes the lifted class terms read."""

    def __init__(self, cfg, env):
        self.cfg = cfg
        self._env = env
        self.num_envs = env.num_envs
        self.device = env.device


class ManagerTermBaseCfg:
    pass


@dataclass
class RewardTermCfg(ManagerTermBaseCfg):
    func: object = None
    weight: float = 0.0
    params: dict = field(default_factory=dict)


@dataclass
class DoneTerm(ManagerTermBaseCfg):
    func: object = None
    time_out: bool = False
    params: dict = field(default_factory=dict)


def _originals() -> dict:
    """``{"module:name": shipped original}`` for every SLACK_SWAP func, lifted from its source."""
    travel_frame = _path_load("_t_srew_travel_frame", LIB_MDP / "travel_frame.py")
    clock = _path_load("_t_srew_clock_reward", FWD_MDP / "crab_hex_clock_reward.py")
    stride = _path_load("_t_srew_stride_reward", FWD_MDP / "crab_hex_stride_reward.py")
    base = {"torch": torch, "SceneEntityCfg": SceneEntityCfg, "ManagerTermBase": ManagerTermBase,
            "_travel_frame": travel_frame, "clock_command_speed": clock.clock_command_speed,
            "stride_length_reward_step": stride.stride_length_reward_step}
    lib = _lift(LIB_MDP / "rewards.py", (
        "_travel_yaw", "_vel_travel_xy", "_cmd_gate", "_clock_cmd_speed", "_parkour_flat_mask",
        "reward_feet_stumble", "penalty_tracking_error_l1", "reward_forward_progress_along_command",
        "reward_feet_air_time_positive", "penalty_excess_feet_in_contact_forward", "PenaltyFootIdleWhenForward",
        "RewardStrideLength"), dict(base))
    omni = _lift(OMNI_MDP / "crab_hex_omni_rewards.py", (
        "_DIR_EPS", "_TRACK_V_MIN", "_command_dir_and_speed", "penalty_cross_command_vel_l2",
        "reward_tracking_command_vel", "reward_tracking_command_vel_on_obstacle", "reward_obstacle_clearance_omni"),
        dict(base, mdp_rewards=types.SimpleNamespace(**lib)))
    out = {}
    for name, (orig, _twin) in stk.SLACK_SWAP.items():
        mod, _, fn = orig.partition(":")
        if mod.startswith("isaaclab"):
            continue
        out[orig] = (lib if mod.startswith("parkour_isaaclab") else omni)[fn]
    if ISAACLAB is not None:
        il = _lift(ISAACLAB / "envs/mdp/rewards.py", ("track_lin_vel_xy_exp",), dict(base))
        out["isaaclab.envs.mdp.rewards:track_lin_vel_xy_exp"] = il["track_lin_vel_xy_exp"]
    return out


ORIGINALS = _originals()


@pytest.fixture
def originals():
    """Inject the lifted originals; drop the class twins built from them afterwards."""
    saved = dict(rew._ORIGINALS)
    rew._ORIGINALS.update(ORIGINALS)
    yield ORIGINALS
    rew._ORIGINALS.clear()
    rew._ORIGINALS.update(saved)
    for name in rew.CLASS_TWINS:
        rew.__dict__.pop(name, None)


# ============================================================================ the stand-in env
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
BODY_NAMES = ["body"] + [f"{leg}_{part}" for leg in LEGS for part in ("Hip", "Femur", "Tibia", "Footpad")]
FEET = [BODY_NAMES.index(f"{leg}_Footpad") for leg in LEGS]
SIZE, HS, VS = (10.0, 10.0), 0.08, 0.005
TILE_PX = (126, 126)
FRAME = sr.TileFrame(size_xy=SIZE, hs=HS, vs=VS, tile_px=TILE_PX, grid_rc=(1, 1))


def _px(x: float, y: float) -> tuple[int, int]:
    return int(round((x + SIZE[0] / 2) / HS)), int(round((y + SIZE[1] / 2) / HS))


class _Bodies:
    """``find_bodies`` by regex in pattern order (preserve_order)."""

    def __init__(self, names):
        self.body_names = list(names)

    def find_bodies(self, patterns, preserve_order=False):
        ids, names = [], []
        for pat in patterns:
            for i, n in enumerate(self.body_names):
                if re.fullmatch(pat, n) and i not in ids:
                    ids.append(i)
                    names.append(n)
        return ids, names


class _Sensor(_Bodies):
    def __init__(self, n, hist=3, seed=0):
        super().__init__(BODY_NAMES)
        g = torch.Generator().manual_seed(seed)
        b = len(BODY_NAMES)
        self.data = types.SimpleNamespace(
            net_forces_w_history=torch.zeros(n, hist, b, 3),
            last_air_time=torch.rand(n, b, generator=g),
            current_contact_time=torch.rand(n, b, generator=g) * (torch.rand(n, b, generator=g) > 0.5),
            last_contact_time=torch.rand(n, b, generator=g),
        )
        self._first_contact = torch.rand(n, b, generator=g) > 0.6
        self._first_air = torch.rand(n, b, generator=g) > 0.6

    def compute_first_contact(self, dt):
        return self._first_contact

    def compute_first_air(self, dt):
        return self._first_air


class _Robot(_Bodies):
    def __init__(self, n):
        super().__init__(BODY_NAMES)
        self.data = types.SimpleNamespace(
            root_pos_w=torch.zeros(n, 3), root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3),
            root_vel_w=torch.zeros(n, 6), heading_w=torch.zeros(n), projected_gravity_b=torch.tensor([[0, 0, -1.0]] * n),
            body_pos_w=torch.zeros(n, len(BODY_NAMES), 3),
        )


class _Scene:
    def __init__(self, robot, sensor):
        self.robot = robot
        self.sensors = {"contact_forces": sensor}

    def __getitem__(self, name):
        assert name == "robot", name
        return self.robot


class _Commands:
    def __init__(self, cmd):
        self.cmd = cmd

    def get_command(self, name):
        assert name == "base_velocity", name
        return self.cmd

    def get_term(self, name):
        return types.SimpleNamespace(name=name)


def _env(n=4, *, kind=None, surface0=None, seed=0):
    """A stand-in env on one 10 m tile centred at the world origin, with site layers installed."""
    robot = _Robot(n)
    sensor = _Sensor(n, seed=seed)
    k = np.zeros(TILE_PX, np.int8) if kind is None else kind
    s0 = np.zeros(TILE_PX, np.float32) if surface0 is None else surface0
    layers = sr.make_test_layers(k[None, None], np.zeros((1, 1, *TILE_PX), np.float32), s0[None, None], FRAME)
    term = types.SimpleNamespace(
        env_origins=torch.zeros(n, 3),
        terrain=types.SimpleNamespace(terrain_levels=torch.zeros(n, dtype=torch.long),
                                      terrain_types=torch.zeros(n, dtype=torch.long)),
        env_per_terrain_name=np.array([["site_walls"]] * n),
    )
    env = types.SimpleNamespace(
        num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0, _sim_step_counter=0,
        cfg=types.SimpleNamespace(omni_command=True, omni_clock_turn_radius=0.5),
        scene=_Scene(robot, sensor), command_manager=_Commands(torch.zeros(n, 4)),
        parkour_manager=types.SimpleNamespace(get_term=lambda name: term),
    )
    setattr(env, sr.SITE_LAYERS_ATTR, layers)
    return env


def _feet_cfg(name):
    return SceneEntityCfg(name, body_names=[f"{leg}_Footpad" for leg in LEGS], body_ids=list(FEET), preserve_order=True)


def _place_feet(env, xy):
    """Put all six feet of every env at ``xy`` (N, 6, 2) and load them (z force 100 N, current slot)."""
    env.scene.robot.data.body_pos_w[:, FEET, :2] = xy
    env.scene.sensors["contact_forces"].data.net_forces_w_history[:, 0, FEET, 2] = 100.0


# ============================================================================ parsers
def test_var_names_and_strip_order():
    assert stk.SITE_TASK_VARS == ("KRABBY_SITE_PROMOTE", "KRABBY_SITE_CRASH_N", "KRABBY_SITE_VOID_W",
                                  "KRABBY_SITE_EDGE_W", "KRABBY_SITE_BLOCKER_W", "KRABBY_SITE_SLACK",
                                  "KRABBY_SITE_IMPACT", "KRABBY_SITE_SLACK_GEOM", "KRABBY_SITE_SLACK_HALFW",
                                  "KRABBY_SITE_PROMOTE_RULE", "KRABBY_MAX_INIT_TERRAIN_LEVEL")
    assert stk.EVAL_STRIP_VARS == stk.SITE_TASK_VARS
    assert list(stk.SITE_TASK_KNOB_PARSERS) == list(stk.SITE_TASK_VARS)
    sk = _path_load("_t_srew_site_keys", OMNI / "config/crab_hex/site_keys.py")
    assert sk.EVAL_STRIP_KEYS[-len(stk.EVAL_STRIP_VARS):] == stk.EVAL_STRIP_VARS
    assert set(stk.__all__) <= set(dir(stk))


def test_knob_module_is_pure():
    src = KNOBS_PY.read_text()
    head = src.split("def _default_api")[0]
    for bad in ("import isaaclab", "from isaaclab", "import torch", "from parkour_tasks"):
        assert bad not in head, bad


@pytest.mark.parametrize("parser,off", [
    (stk.parse_site_promote, ("", "  ", None, "0")), (stk.parse_site_slack, ("", None, "0")),
    (stk.parse_site_void_w, ("", None, "0", "-0", "0.0")), (stk.parse_site_edge_w, ("", "0")),
    (stk.parse_site_blocker_w, ("", "0")), (stk.parse_site_crash_n, ("", None)), (stk.parse_site_impact, ("", None)),
])
def test_off_spellings_parse_to_none(parser, off):
    for text in off:
        assert parser(text) is None, text


@pytest.mark.parametrize("parser,bad", [
    (stk.parse_site_promote, ("2", "true", "yes", "1.0")), (stk.parse_site_slack, ("on", "-1")),
    (stk.parse_site_void_w, ("0.5", "abc", "nan", "inf")), (stk.parse_site_edge_w, ("1",)),
    (stk.parse_site_blocker_w, ("0.1",)), (stk.parse_site_crash_n, ("0", "-50", "x", "inf")),
    (stk.parse_site_impact, ("0", "-1.5", "nan")),
])
def test_malformed_values_raise(parser, bad):
    for text in bad:
        with pytest.raises(ValueError):
            parser(text)


@pytest.mark.parametrize("var,value", [
    ("KRABBY_SITE_PROMOTE", True), ("KRABBY_SITE_SLACK", True), ("KRABBY_SITE_VOID_W", -0.5),
    ("KRABBY_SITE_EDGE_W", -0.3), ("KRABBY_SITE_BLOCKER_W", -1.25), ("KRABBY_SITE_CRASH_N", 120.0),
    ("KRABBY_SITE_IMPACT", 2.5),
])
def test_round_trip(var, value):
    text = "1" if value is True else repr(value)
    assert stk.SITE_TASK_KNOB_PARSERS[var](text) == value
    assert stk.SITE_TASK_KNOB_PARSERS[var](f"  {text} ") == value


# ============================================================================ the applier
def _cfg(reward_terms=None):
    """A stand-in env cfg: parkours / rewards / terminations blocks (plain namespaces)."""
    rewards = types.SimpleNamespace(**(reward_terms or {}))
    return types.SimpleNamespace(
        parkours=types.SimpleNamespace(base_parkour=types.SimpleNamespace(move_up_frac=0.7, move_down_frac=0.4)),
        rewards=rewards, terminations=types.SimpleNamespace(crab_failure=DoneTerm(func=print)),
    )


def _api():
    return {"RewTerm": RewardTermCfg, "DoneTerm": DoneTerm, "SceneEntityCfg": SceneEntityCfg, "rewards": rew}


def _snapshot(obj):
    return repr(copy.deepcopy(obj))


SITE = {"KRABBY_FLAT_TERRAIN_GEOM": "site"}


@pytest.mark.parametrize("environ", [
    {}, SITE, dict(SITE, **{v: "" for v in stk.SITE_TASK_VARS}),
    dict(SITE, KRABBY_SITE_PROMOTE="0", KRABBY_SITE_SLACK="0", KRABBY_SITE_VOID_W="0", KRABBY_SITE_EDGE_W="0",
         KRABBY_SITE_BLOCKER_W="0"),
    {"KRABBY_FLAT_TERRAIN_GEOM": "field", "KRABBY_SITE_VOID_W": "0"},
])
def test_unset_or_off_writes_nothing(environ):
    cfg = _cfg({"track_lin_vel_xy_exp": RewardTermCfg(func=print, weight=1.25, params={"std": 0.2})})
    before = _snapshot(cfg)
    buf = io.StringIO()
    with redirect_stdout(buf):
        stk.apply_site_task_knobs(cfg, environ, api={"boom": None})   # the api is never touched when off
    assert _snapshot(cfg) == before
    assert buf.getvalue() == ""
    assert stk.parse_site_task_knobs(environ) is None


def test_armed_adds_exactly_the_named_terms():
    env = dict(SITE, KRABBY_SITE_MIX="pits=2,chests=1", KRABBY_SITE_PROMOTE="1", KRABBY_SITE_CRASH_N="80",
               KRABBY_SITE_VOID_W="-0.5", KRABBY_SITE_EDGE_W="-0.3", KRABBY_SITE_BLOCKER_W="-1",
               KRABBY_SITE_IMPACT="2.0")
    cfg = _cfg()
    buf = io.StringIO()
    with redirect_stdout(buf):
        stk.apply_site_task_knobs(cfg, env, api=_api())
    bp = cfg.parkours.base_parkour
    assert bp.site_promote is True and bp.site_crash_n == 80.0
    assert set(vars(cfg.rewards)) == {"penalty_site_void", "penalty_site_edge", "penalty_site_blocker_contact"}
    void = cfg.rewards.penalty_site_void
    assert void.func is rew.penalty_site_void and void.weight == -0.5
    assert set(void.params) == {"sensor_cfg", "asset_cfg", "contact_threshold", "sole_radius_m"}
    assert void.params["sensor_cfg"].body_names == list(stk.FOOT_BODY_NAMES)
    assert void.params["sensor_cfg"].preserve_order and void.params["asset_cfg"].preserve_order
    edge = cfg.rewards.penalty_site_edge
    assert edge.func is rew.penalty_site_edge and edge.params["radius_m"] == 0.05 and edge.params["step_min_m"] == 0.05
    blk = cfg.rewards.penalty_site_blocker_contact
    assert blk.func is rew.penalty_site_blocker_contact and blk.params == {"crash_force_n": 80.0}
    imp = cfg.terminations.site_impact
    assert imp.func is rew.terminate_site_impact and imp.time_out is False and imp.params["ang_rate_limit"] == 2.0
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[KNOB]")]
    assert len(lines) == 6 and all(ln.endswith("consumed") for ln in lines)
    # every added term passes the manager's signature check with the params written
    for term in (void, edge, blk):
        _signature_check(term.func, term.params)
    _signature_check(imp.func, imp.params)


def test_impact_alone_is_any_geometry():
    for geom in ("ring", "field", "site"):
        cfg = _cfg()
        stk.apply_site_task_knobs(cfg, {"KRABBY_FLAT_TERRAIN_GEOM": geom, "KRABBY_SITE_IMPACT": "1.8"}, api=_api())
        assert cfg.terminations.site_impact.params["ang_rate_limit"] == 1.8
        assert not vars(cfg.rewards)


@pytest.mark.parametrize("var,value", [
    ("KRABBY_SITE_PROMOTE", "1"), ("KRABBY_SITE_CRASH_N", "50"), ("KRABBY_SITE_VOID_W", "-1"),
    ("KRABBY_SITE_EDGE_W", "-1"), ("KRABBY_SITE_SLACK", "1"),
])
@pytest.mark.parametrize("geom", [None, "ring", "field"])
def test_site_only_knobs_refused_off_site(var, value, geom):
    env = {var: value} if geom is None else {"KRABBY_FLAT_TERRAIN_GEOM": geom, var: value}
    with pytest.raises(ValueError, match="KRABBY_FLAT_TERRAIN_GEOM=site"):
        stk.parse_site_task_knobs(env)


def test_blocker_w_needs_crash_n():
    with pytest.raises(ValueError, match="KRABBY_SITE_CRASH_N"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_BLOCKER_W="-1"))


def test_promote_needs_crash_n_only_with_blocker_columns():
    with pytest.raises(ValueError, match="KRABBY_SITE_CRASH_N"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_PROMOTE="1"))                 # default mix has both
    with pytest.raises(ValueError, match="KRABBY_SITE_CRASH_N"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_PROMOTE="1", KRABBY_SITE_MIX="walls=1,pits=2"))
    assert stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_PROMOTE="1", KRABBY_SITE_MIX="pits=2,trench=1"))


@pytest.mark.parametrize("other", stk.SLACK_REFUSED_WITH)
def test_slack_refused_with_the_same_func_knobs(other):
    with pytest.raises(ValueError, match=other):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_SLACK="1", **{other: "0.5"}))


def test_added_term_name_clash_raises():
    cfg = _cfg({"penalty_site_void": RewardTermCfg(func=print)})
    with pytest.raises(RuntimeError, match="already carries"):
        stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_VOID_W="-1"), api=_api())


# ============================================================================ the slack lists vs F19
class _YamlLoader:
    @staticmethod
    def load(path: Path) -> dict:
        import yaml

        class L(yaml.SafeLoader):
            pass

        def unk(loader, _suffix, node):
            if isinstance(node, yaml.MappingNode):
                return loader.construct_mapping(node, deep=True)
            if isinstance(node, yaml.SequenceNode):
                return loader.construct_sequence(node, deep=True)
            return loader.construct_scalar(node)

        L.add_multi_constructor("", unk)
        return yaml.load(path.read_text(), Loader=L)  # noqa: S506


def _f19_rewards(stage: str) -> dict:
    path = F19_ROOT / F19_STAGES[stage] / "params" / "env.yaml"
    if not path.is_file():
        pytest.skip(f"F19 {stage} params/env.yaml not on this machine ({path})")
    return {k: v for k, v in _YamlLoader.load(path)["rewards"].items() if isinstance(v, dict) and "func" in v}


SWAP_LIVE_F19 = {"track_lin_vel_xy_exp", "penalty_tracking_error_l1", "penalty_lin_vel_y",
                 "reward_forward_progress_along_command", "reward_stride_length", "reward_feet_air_time_positive",
                 "penalty_excess_feet_contact_forward", "penalty_foot_idle_when_forward"}


@pytest.mark.parametrize("stage", list(F19_STAGES))
def test_slack_lists_pinned_against_f19(stage):
    terms = _f19_rewards(stage)
    live = {n for n, t in terms.items() if float(t.get("weight") or 0.0) != 0.0}
    site_terms = {stk.VOID_TERM, stk.EDGE_TERM, stk.BLOCKER_TERM}
    assert live <= set(stk.SLACK_SWAP) | set(stk.SLACK_KEEP)
    assert live & set(stk.SLACK_SWAP) == SWAP_LIVE_F19
    assert live & set(stk.SLACK_KEEP) == set(stk.SLACK_KEEP) - site_terms
    for name, (orig, _twin) in stk.SLACK_SWAP.items():
        assert terms[name]["func"] == orig, name          # the dumped func of every listed term, live or not


@pytest.mark.parametrize("stage", list(F19_STAGES))
@needs_isaaclab_src
def test_twins_pass_the_manager_signature_check_with_f19_params(stage, originals):
    terms = _f19_rewards(stage)
    for name, (_orig, twin) in stk.SLACK_SWAP.items():
        func = getattr(rew, twin)
        _signature_check(func, terms[name]["params"])


def test_twin_names_match_w4_dump_audit():
    """W4's ``run_candidates.SITE_SLACK_TWINS`` (the dump audit) names the same twins for the same terms."""
    tree = ast.parse(RUN_CANDIDATES_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SITE_SLACK_TWINS" for t in node.targets):
            table = ast.literal_eval(node.value)
            break
    else:
        pytest.skip("run_candidates.SITE_SLACK_TWINS (W4) not present")
    assert table == {name: twin for name, (_o, twin) in stk.SLACK_SWAP.items()}


def _f19_like_cfg():
    """A stand-in rewards cfg whose funcs carry F19's dumped ``module:name`` (p2a's nonzero set + the 0-weight
    omni twins)."""
    def fn(spec):
        mod, _, name = spec.partition(":")
        f = types.FunctionType(compile("def f(env): pass", "<x>", "exec").co_consts[0], {})
        f.__module__, f.__name__ = mod, name
        return f

    terms = {name: RewardTermCfg(func=fn(orig), weight=(0.0 if name in ("reward_tracking_goal_vel",
                                                                          "reward_obstacle_clearance") else 0.5),
                                 params={"command_name": "base_velocity"})
             for name, (orig, _t) in stk.SLACK_SWAP.items()}
    terms["penalty_tracking_error_l1"].weight = -2.0
    for name in set(stk.SLACK_KEEP) - {stk.VOID_TERM, stk.EDGE_TERM, stk.BLOCKER_TERM}:
        terms[name] = RewardTermCfg(func=fn(f"x.y:{name}"), weight=-0.1, params={})
    terms["feet_slide"] = RewardTermCfg(func=fn("x.y:feet_slide"), weight=0.0, params={})   # 0 weight: ignored
    return _cfg(terms)


def test_slack_swaps_funcs_only_and_keeps_weights(originals):
    cfg = _f19_like_cfg()
    before = {n: (t.weight, dict(t.params), t.func) for n, t in vars(cfg.rewards).items()}
    buf = io.StringIO()
    with redirect_stdout(buf):
        stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_SLACK="1"), api=_api())
    for name, term in vars(cfg.rewards).items():
        w, params, func = before[name]
        assert term.weight == w and term.params == params, name
        if name in SWAP_LIVE_F19:
            twin = stk.SLACK_SWAP[name][1]
            assert term.func is getattr(rew, twin), name
            assert stk.func_spec(term.func).endswith(f"site_rewards:{twin}")
        else:
            assert term.func is func, name       # KEEP terms and 0-weight SWAP terms untouched
    assert "consumed" in buf.getvalue()


def test_slack_raises_on_an_unknown_nonzero_reader(originals):
    cfg = _f19_like_cfg()
    cfg.rewards.reward_new_command_reader = RewardTermCfg(func=print, weight=0.3)
    with pytest.raises(RuntimeError, match="reward_new_command_reader"):
        stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_SLACK="1"), api=_api())
    cfg.rewards.reward_new_command_reader.weight = 0.0
    stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_SLACK="1"), api=_api())   # weight 0: not a reader


def test_slack_refuses_to_clobber_a_foreign_func(originals):
    cfg = _f19_like_cfg()
    cfg.rewards.track_lin_vel_xy_exp.func.__name__ = "track_lin_vel_xy_exp_facing_coupled"
    with pytest.raises(RuntimeError, match="refuses to clobber"):
        stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_SLACK="1"), api=_api())


# ============================================================================ the manager check, the dump string
def _manager_check_fn():
    if ISAACLAB is None:
        pytest.skip("IsaacLab sources not on this machine")
    path = ISAACLAB / "managers/manager_base.py"
    src = path.read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ManagerBase")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_common_term_cfg")
    ns = {"inspect": inspect, "ManagerTermBaseCfg": ManagerTermBaseCfg, "ManagerTermBase": ManagerTermBase,
          "string_to_callable": lambda s: None}
    exec(compile("from __future__ import annotations\n" + textwrap.dedent(ast.get_source_segment(src, fn)),
                 str(path), "exec"), ns)  # noqa: S102
    return ns["_resolve_common_term_cfg"]


def _signature_check(func, params):
    """IsaacLab's ``_resolve_common_term_cfg`` (lifted) on a term of ``func`` with ``params``: raises ValueError on
    a parameter mismatch exactly as the reward / termination manager would at env construction."""
    check = _manager_check_fn()
    me = types.SimpleNamespace(_env=types.SimpleNamespace(sim=types.SimpleNamespace(is_playing=lambda: False)))
    check(me, "t", RewardTermCfg(func=func, weight=1.0, params=dict(params)))


@needs_isaaclab_src
def test_signature_check_catches_a_kwargs_twin():
    """The reason the twins write their parameters out: a ``**params`` twin fails the manager check."""
    def bad(env, **params):
        return None

    def ok(env, std, command_name, asset_cfg=None):
        return None

    with pytest.raises(ValueError):
        _signature_check(bad, {"std": 0.2, "command_name": "base_velocity"})
    _signature_check(ok, {"std": 0.2, "command_name": "base_velocity"})


def _param_spec(func):
    """``[(name, has_default)]`` after the env (and ``self`` for a class's ``__call__``)."""
    sig = inspect.signature(func)
    ps = [p for p in sig.parameters.values() if p.name not in ("self",)][1:]
    return [(p.name, p.default is not inspect.Parameter.empty) for p in ps]


@needs_isaaclab_src
def test_twin_signatures_are_the_originals(originals):
    for _name, (orig, twin) in stk.SLACK_SWAP.items():
        o = originals[orig]
        t = getattr(rew, twin)
        if inspect.isclass(o):
            assert issubclass(t, o) and t.__module__ == rew.__name__ and t.__name__ == twin
            assert _param_spec(t.__call__) == _param_spec(o.__call__), twin
        else:
            assert _param_spec(t) == _param_spec(o), twin
            # literal defaults equal; object defaults are the twin's sentinel (the original applies its own)
            for p_t, p_o in zip(list(inspect.signature(t).parameters.values())[1:],
                                list(inspect.signature(o).parameters.values())[1:]):
                if p_o.default is not inspect.Parameter.empty and isinstance(p_o.default, (int, float, str)):
                    assert p_t.default == p_o.default, (twin, p_t.name)


@needs_isaaclab_src
def test_twins_dump_as_site_rewards_module_name(originals):
    """IsaacLab's ``callable_to_string`` (lifted) -- what ``params/env.yaml`` records -- shows the twin."""
    ns = _lift(ISAACLAB / "utils/string.py", ("callable_to_string",), {"inspect": inspect, "re": re})
    import yaml

    dump = yaml.safe_dump({name: {"func": ns["callable_to_string"](getattr(rew, twin)), "weight": 1.0}
                           for name, (_o, twin) in stk.SLACK_SWAP.items()})
    for name, (orig, twin) in stk.SLACK_SWAP.items():
        assert f"func: {rew.__name__}:{twin}" in dump
        assert orig not in dump


def test_twins_never_use_functools_wraps():
    src = (OMNI_MDP / "site_rewards.py").read_text()
    assert "import functools" not in src and "from functools" not in src and "@wraps" not in src
    for twin in rew.FUNC_TWINS.values():
        assert twin.__module__ == rew.__name__ and not hasattr(twin, "__wrapped__")


# ============================================================================ twins: bitwise / blocked
TERM_PARAMS = {
    "track_lin_vel_xy_exp": {"std": 0.2, "command_name": "base_velocity"},
    "penalty_tracking_error_l1": {"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    "penalty_lin_vel_y": {"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    "reward_forward_progress_along_command": {"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot"),
                                              "min_cmd_norm": 0.12},
    "reward_feet_air_time_positive": {"command_name": "base_velocity", "sensor_cfg": _feet_cfg("contact_forces"),
                                      "threshold": 0.38},
    "penalty_excess_feet_contact_forward": {"command_name": "base_velocity", "sensor_cfg": _feet_cfg("contact_forces"),
                                            "max_feet_on_ground": 4},
    "reward_tracking_goal_vel": {"asset_cfg": SceneEntityCfg("robot"), "parkour_name": "base_parkour",
                                 "command_name": "base_velocity"},
    "reward_obstacle_clearance": {"asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": _feet_cfg("contact_forces"),
                                  "parkour_name": "base_parkour", "command_name": "base_velocity",
                                  "min_goal_progress": 0.05, "min_forward_speed": 0.10},
    "reward_stride_length": {"asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": _feet_cfg("contact_forces"),
                             "command_name": "base_velocity"},
    "penalty_foot_idle_when_forward": {"command_name": "base_velocity", "sensor_cfg": _feet_cfg("contact_forces"),
                                       "max_idle_steps": 3},
}


def _randomise(env, seed):
    g = torch.Generator().manual_seed(seed)
    n = env.num_envs
    d = env.scene.robot.data
    d.root_lin_vel_b[:] = torch.randn(n, 3, generator=g) * 0.5
    d.root_vel_w[:, :3] = torch.randn(n, 3, generator=g) * 0.5
    d.heading_w[:] = torch.rand(n, generator=g) * 6.28 - 3.14
    d.projected_gravity_b[:, :2] = torch.randn(n, 2, generator=g) * 0.05
    env.scene.sensors["contact_forces"].data.net_forces_w_history[:] = torch.randn(n, 3, len(BODY_NAMES), 3,
                                                                                   generator=g) * 30
    cmd = torch.randn(n, 4, generator=g) * 0.6
    cmd[0] = torch.tensor([0.0, 0.0, 0.3, 0.0])            # a turn-in-place row
    env.command_manager.cmd = cmd


def _call_term(env, name, func, inst_cache):
    params = TERM_PARAMS[name]
    if inspect.isclass(func):
        if func not in inst_cache:
            inst_cache[func] = func(types.SimpleNamespace(params=params), env)
        return inst_cache[func](env, **params)
    return func(env, **params)


@needs_isaaclab_src
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_twins_bitwise_their_originals_without_blockers(originals, seed):
    env = _env(n=16, seed=seed)       # no blocker anywhere -> blocked all False
    inst = {}
    for step in range(3):
        env._sim_step_counter = step
        _randomise(env, seed * 10 + step)
        assert not bool(rew.blocked_now(env).any())
        for name, (orig, twin) in stk.SLACK_SWAP.items():
            a = _call_term(env, name, originals[orig], inst)
            b = _call_term(env, name, getattr(rew, twin), inst)
            assert a.dtype == b.dtype and torch.equal(a, b), (name, step)
    assert torch.equal(rew.effective_command(env), env.command_manager.cmd)


def _wall_ahead_env(n=4):
    """A wall cell 0.3 m beyond the +x envelope of every env (robots at the origin, heading 0)."""
    kind = np.zeros(TILE_PX, np.int8)
    ix, iy = _px(stm.ENVELOPE_AX_M + 0.3, 0.0)
    kind[ix, iy - 2: iy + 3] = sr.KIND_BLOCKER_WALL
    return _env(n=n, kind=kind)


@needs_isaaclab_src
def test_blocked_standing_robot_pays_nothing_and_the_full_exp(originals):
    env = _wall_ahead_env(n=4)
    env.command_manager.cmd = torch.tensor([[0.6, 0.0, 0.0, 0.1], [-0.6, 0.0, 0.0, 0.1],
                                            [0.6, 0.0, 0.0, 0.0], [0.03, 0.0, 0.0, 0.0]])
    # all six feet loaded (a six-foot stance), robot standing still
    env.scene.sensors["contact_forces"].data.net_forces_w_history[:, :, FEET, 2] = 200.0
    assert rew.blocked_now(env).tolist() == [True, False, True, False]
    ceff = rew.effective_command(env)
    assert ceff[0].tolist() == [0.0, 0.0, 0.0, pytest.approx(0.1)] and torch.equal(ceff[1], env.command_manager.cmd[1])
    inst = {}
    out = {name: _call_term(env, name, getattr(rew, twin), inst) for name, (_o, twin) in stk.SLACK_SWAP.items()}
    blocked = torch.tensor([True, False, True, False])
    assert out["track_lin_vel_xy_exp"][blocked].tolist() == [1.0, 1.0]
    for name in ("penalty_tracking_error_l1", "penalty_lin_vel_y", "penalty_excess_feet_contact_forward",
                 "penalty_foot_idle_when_forward", "reward_forward_progress_along_command",
                 "reward_feet_air_time_positive", "reward_stride_length"):
        assert out[name][blocked].abs().sum() == 0.0, name
    # the unblocked backward row still pays its true-command penalties
    assert float(out["penalty_tracking_error_l1"][1]) == pytest.approx(0.6)
    assert float(out["penalty_excess_feet_contact_forward"][1]) == 2.0      # 6 feet - 4


def test_class_twin_is_a_subclass_with_the_base_signature():
    class Base(ManagerTermBase):
        def __call__(self, env, command_name, sensor_cfg, max_idle_steps, contact_force_threshold=0.1):
            return env.command_manager.get_command(command_name)

    twin = rew.make_slack_class(Base, "BaseSlack")
    assert issubclass(twin, Base) and twin.__module__ == rew.__name__ and twin.__name__ == "BaseSlack"
    assert inspect.signature(twin.__call__) == inspect.signature(Base.__call__)
    env = _wall_ahead_env(n=4)
    env.command_manager.cmd = torch.tensor([[0.6, 0.0, 0.0, 0.0]] * 4)
    got = twin(types.SimpleNamespace(params={}), env)(env, command_name="base_velocity", sensor_cfg=None,
                                                       max_idle_steps=1)
    assert torch.equal(got, torch.zeros(4, 4))


def test_slack_env_delegates_reads_and_writes():
    env = _env(n=2)
    view = rew._SlackEnv(env)
    assert view.num_envs == 2 and view.scene is env.scene
    view.some_cache = 7
    assert env.some_cache == 7
    assert view.command_manager.get_term("base_velocity").name == "base_velocity"


# ============================================================================ the site terms
def _pit_env(n=4):
    kind = np.zeros(TILE_PX, np.int8)
    ix, iy = _px(1.0, 0.0)
    kind[ix: ix + 6, iy - 3: iy + 4] = sr.KIND_PIT                    # x in [1.0, 1.4], |y| <= 0.24
    lx, ly = _px(-1.0, 0.0)
    kind[lx - 3: lx + 3, ly - 3: ly + 3] = sr.KIND_LEDGE
    fx, fy = _px(0.0, 1.0)
    kind[fx - 3: fx + 3, fy - 3: fy + 3] = sr.KIND_FIELD_PIT
    return _env(n=n, kind=kind)


def test_void_interior_rim_legit_and_unloaded():
    env = _pit_env(n=5)
    xy = torch.zeros(5, 6, 2)
    xy[:, :, 0] = 3.0                                                  # ground, far from everything
    xy[0, 0] = torch.tensor([1.2, 0.0])                                # interior
    xy[1, 0] = torch.tensor([1.0, 0.0])                                # rim
    xy[2, 0] = torch.tensor([-1.0, 0.0])                               # ledge cell (legit descent)
    xy[3, 0] = torch.tensor([0.0, 1.0])                                # legacy field pit
    xy[4, 0] = torch.tensor([1.2, 0.0])                                # interior but unloaded
    _place_feet(env, xy)
    env.scene.sensors["contact_forces"].data.net_forces_w_history[4, :, FEET[0], :] = 0.0
    out = rew.penalty_site_void(env, _feet_cfg("contact_forces"), _feet_cfg("robot"))
    assert float(out[0]) == 1.0
    assert 0.0 < float(out[1]) < 1.0
    assert out[2:].tolist() == [0.0, 0.0, 0.0]


def test_void_contact_filter_uses_the_oldest_slot_too():
    env = _pit_env(n=1)
    xy = torch.full((1, 6, 2), 3.0)
    xy[0, 0] = torch.tensor([1.2, 0.0])
    env.scene.robot.data.body_pos_w[:, FEET, :2] = xy
    env.scene.sensors["contact_forces"].data.net_forces_w_history[0, -1, FEET[0], 2] = 5.0   # only the oldest slot
    assert float(rew.penalty_site_void(env, _feet_cfg("contact_forces"), _feet_cfg("robot"))[0]) == 1.0


def test_site_terms_are_zero_without_site_layers():
    env = _pit_env(n=2)
    setattr(env, sr.SITE_LAYERS_ATTR, False)
    _place_feet(env, torch.full((2, 6, 2), 1.2))
    assert rew.penalty_site_void(env, _feet_cfg("contact_forces"), _feet_cfg("robot")).tolist() == [0.0, 0.0]
    assert rew.penalty_site_edge(env, _feet_cfg("contact_forces"), _feet_cfg("robot")).tolist() == [0.0, 0.0]
    assert not bool(rew.blocked_now(env).any())


def test_edge_fires_on_a_5cm_step_not_on_a_ramp():
    s0 = np.zeros(TILE_PX, np.float32)
    ix, _iy = _px(1.0, 0.0)
    s0[ix:, :] = np.float32(10) * VS                                   # a 5 cm step at x = 1.0
    rx, _ = _px(-3.0, 0.0)
    for k in range(rx, rx + 20):                                       # a 20 deg ramp towards -x
        s0[k, :] = np.float32(round((k - rx) * HS * math.tan(math.radians(20)) / VS)) * VS
    env = _env(n=3, surface0=s0)
    xy = torch.zeros(3, 6, 2)
    xy[:, :, 0] = 0.0
    xy[0, 0] = torch.tensor([0.97, 0.0])                               # 3 cm before the step
    xy[1, 0] = torch.tensor([-2.5, 0.0])                               # on the ramp
    xy[2, 0] = torch.tensor([0.5, 0.0])                                # flat, 50 cm from the step
    _place_feet(env, xy)
    out = rew.penalty_site_edge(env, _feet_cfg("contact_forces"), _feet_cfg("robot"))
    assert out.tolist() == [1.0, 0.0, 0.0]


def _blocker_env(n=4):
    kind = np.zeros(TILE_PX, np.int8)
    ix, iy = _px(2.0, 0.0)
    kind[ix: ix + 3, iy - 10: iy + 10] = sr.KIND_BLOCKER_CHEST         # a chest face at x = 2.0
    return _env(n=n, kind=kind)


def test_blocker_contact_counts_horizontal_pushes_near_a_blocker():
    env = _blocker_env(n=4)
    d = env.scene.robot.data
    hist = env.scene.sensors["contact_forces"].data.net_forces_w_history
    tib = BODY_NAMES.index("FL_Tibia")
    body = BODY_NAMES.index("body")
    d.body_pos_w[:, :, 0] = -3.0                                       # everything far from the chest
    d.body_pos_w[0, tib, 0] = 1.9                                      # env 0: tibia near, pushing in x
    hist[0, 0, tib, 0] = 120.0
    d.body_pos_w[1, tib, 0] = 1.9                                      # env 1: tibia near, vertical force only
    hist[1, 0, tib, 2] = 500.0
    hist[2, 0, tib, 0] = 120.0                                         # env 2: pushing, but far
    d.body_pos_w[3, body, 0] = 2.0 - 0.5 * stm.CHASSIS_SIZE_M[0] - 0.05   # env 3: chassis front corner near
    hist[3, 0, body, 1] = 90.0
    out = rew.penalty_site_blocker_contact(env, crash_force_n=50.0)
    assert out.tolist() == [1.0, 0.0, 0.0, 1.0]
    assert rew.crash_now(env, 50.0).tolist() == [True, False, False, True]
    names = rew._nonfoot(env)[2]
    assert names[0] == "body" and not any(n.endswith("_Footpad") for n in names) and len(names) == 19


def test_step_cache_shares_within_a_physics_step_and_refreshes_after():
    env = _blocker_env(n=1)
    hist = env.scene.sensors["contact_forces"].data.net_forces_w_history
    tib = BODY_NAMES.index("FL_Tibia")
    env.scene.robot.data.body_pos_w[0, tib, 0] = 1.9
    hist[0, 0, tib, 0] = 120.0
    assert rew.crash_now(env, 50.0).tolist() == [True]
    hist[0, 0, tib, 0] = 0.0
    assert rew.crash_now(env, 50.0).tolist() == [True]                 # same physics step: cached
    env.common_step_counter += 1                                        # the reward manager's later counter ...
    assert rew.crash_now(env, 50.0).tolist() == [True]                 # ... same physics state, still shared
    env._sim_step_counter += 4
    assert rew.crash_now(env, 50.0).tolist() == [False]


def test_impact_termination():
    env = _env(n=3)
    env.scene.robot.data.root_ang_vel_b[:] = torch.tensor([[0.0, 0.0, 9.0], [1.2, 1.2, 0.0], [0.5, 0.0, 0.0]])
    assert rew.terminate_site_impact(env, 1.5).tolist() == [False, True, False]
    assert rew.terminate_site_impact(env, 1.5, SceneEntityCfg("robot")).tolist() == [False, True, False]


# ============================================================================ corridor geometry (PLAN_rev1 B1)
GEOM = dict(SITE, KRABBY_SITE_SLACK="1", KRABBY_SITE_SLACK_GEOM="corridor")


def test_slack_geom_parsers():
    for off in ("", "  ", None):
        assert stk.parse_site_slack_geom(off) is None and stk.parse_site_slack_halfw(off) is None
    assert stk.parse_site_slack_geom(" corridor ") == "corridor"
    for bad in ("0", "1", "Corridor", "GB", "ladder"):
        with pytest.raises(ValueError):
            stk.parse_site_slack_geom(bad)
    assert stk.parse_site_slack_halfw("1.2") == 1.2 and stk.parse_site_slack_halfw(" 1.4 ") == 1.4
    for bad in ("0", "-1.4", "x", "inf"):
        with pytest.raises(ValueError):
            stk.parse_site_slack_halfw(bad)
    assert stk.SLACK_HALFW_DEFAULT_M == stm.CORRIDOR_HALFW_M
    assert stk.SITE_TASK_KNOB_PARSERS[stk.SITE_SLACK_GEOM_VAR] is stk.parse_site_slack_geom
    assert stk.SITE_TASK_KNOB_PARSERS[stk.SITE_SLACK_HALFW_VAR] is stk.parse_site_slack_halfw


def test_slack_geom_and_halfw_are_refused_without_their_parents():
    with pytest.raises(ValueError, match="KRABBY_SITE_SLACK=1"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_SLACK_GEOM="corridor"))
    with pytest.raises(ValueError, match="KRABBY_SITE_SLACK=1"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_SLACK="0", KRABBY_SITE_SLACK_GEOM="corridor"))
    with pytest.raises(ValueError, match="KRABBY_SITE_SLACK_GEOM"):
        stk.parse_site_task_knobs(dict(SITE, KRABBY_SITE_SLACK="1", KRABBY_SITE_SLACK_HALFW="1.2"))
    with pytest.raises(ValueError, match="KRABBY_FLAT_TERRAIN_GEOM=site"):        # the parent's own refusal
        stk.parse_site_task_knobs({"KRABBY_SITE_SLACK": "1", "KRABBY_SITE_SLACK_GEOM": "corridor"})
    spec = stk.parse_site_task_knobs(dict(GEOM, KRABBY_SITE_SLACK_HALFW="1.2"))
    assert spec[stk.SITE_SLACK_GEOM_VAR] == "corridor" and spec[stk.SITE_SLACK_HALFW_VAR] == 1.2


def _corridor_cfg():
    """``_f19_like_cfg`` with the three yaw / facing readers carrying their F19 funcs."""
    cfg = _f19_like_cfg()
    for name, (orig, _twin) in stk.SLACK_YAW_SWAP.items():
        mod, _, fname = orig.partition(":")
        getattr(cfg.rewards, name).func.__module__ = mod
        getattr(cfg.rewards, name).func.__name__ = fname
    return cfg


@pytest.mark.parametrize("halfw,want", [(None, 1.4), ("1.2", 1.2)])
def test_corridor_applier_writes_the_geometry_and_swaps_the_yaw_set(originals, halfw, want):
    cfg = _corridor_cfg()
    before = {n: (t.weight, dict(t.params), t.func) for n, t in vars(cfg.rewards).items()}
    env = dict(GEOM) if halfw is None else dict(GEOM, KRABBY_SITE_SLACK_HALFW=halfw)
    buf = io.StringIO()
    with redirect_stdout(buf):
        stk.apply_site_task_knobs(cfg, env, api=_api())
    bp = cfg.parkours.base_parkour
    assert bp.site_slack_geom == "corridor" and bp.site_slack_halfw == want
    for name, term in vars(cfg.rewards).items():
        w, params, func = before[name]
        assert term.weight == w and term.params == params, name
        if name in SWAP_LIVE_F19:
            assert term.func is getattr(rew, stk.SLACK_SWAP[name][1]), name
        elif name in stk.SLACK_YAW_SWAP:
            assert term.func is getattr(rew, stk.SLACK_YAW_SWAP[name][1]), name
        else:
            assert term.func is func, name                     # the clock pair and the command-free terms
    text = buf.getvalue()
    assert "KRABBY_SITE_SLACK_GEOM=corridor consumed" in text
    assert ("KRABBY_SITE_SLACK_HALFW=1.2 consumed" in text) is (halfw is not None)
    assert "track_ang_vel_z_exp" in text and "reward_tracking_yaw" in text


def test_blank_geometry_applier_is_today(originals):
    """GEOM blank: the yaw readers keep their funcs, the parkour term gains no attribute (same dump)."""
    cfg = _corridor_cfg()
    base_before = _snapshot(cfg.parkours)
    stk.apply_site_task_knobs(cfg, dict(SITE, KRABBY_SITE_SLACK="1", KRABBY_SITE_SLACK_GEOM="",
                                        KRABBY_SITE_SLACK_HALFW=""), api=_api())
    assert _snapshot(cfg.parkours) == base_before
    for name, (orig, _twin) in stk.SLACK_YAW_SWAP.items():
        assert stk.func_spec(getattr(cfg.rewards, name).func) == orig


@pytest.mark.parametrize("stage", list(F19_STAGES))
def test_yaw_swap_set_pinned_against_f19(stage):
    terms = _f19_rewards(stage)
    for name, (orig, _twin) in stk.SLACK_YAW_SWAP.items():
        assert name in stk.SLACK_KEEP and name not in stk.SLACK_SWAP
        assert terms[name]["func"] == orig and float(terms[name]["weight"]) != 0.0, name


def _wrap_to_pi():
    if ISAACLAB is not None:
        return _lift(ISAACLAB / "utils/math.py", ("wrap_to_pi",), {"torch": torch})["wrap_to_pi"]

    def wrap_to_pi(angles):                          # IsaacLab's arithmetic, restated
        wrapped = (angles + torch.pi) % (2 * torch.pi)
        return torch.where((wrapped == 0) & (angles > 0), torch.pi, wrapped - torch.pi)

    return wrap_to_pi


def _yaw_originals() -> dict:
    """``{"module:name": shipped original}`` for the SLACK_YAW_SWAP funcs, lifted from their sources."""
    base = {"torch": torch, "SceneEntityCfg": SceneEntityCfg, "wrap_to_pi": _wrap_to_pi()}
    omni = _lift(OMNI_MDP / "crab_hex_omni_rewards.py",
                 ("_facing_error", "reward_facing_exp", "_yaw_progress_clip", "reward_yaw_progress"), dict(base))
    out = {}
    for _name, (orig, _twin) in stk.SLACK_YAW_SWAP.items():
        mod, _, fn = orig.partition(":")
        if not mod.startswith("isaaclab"):
            out[orig] = omni[fn]
    if ISAACLAB is not None:
        il = _lift(ISAACLAB / "envs/mdp/rewards.py", ("track_ang_vel_z_exp",), dict(base))
        out["isaaclab.envs.mdp.rewards:track_ang_vel_z_exp"] = il["track_ang_vel_z_exp"]
    return out


YAW_ORIGINALS = _yaw_originals()


@pytest.fixture
def yaw_originals(originals):
    rew._ORIGINALS.update(YAW_ORIGINALS)
    yield {**originals, **YAW_ORIGINALS}


@needs_isaaclab_src
def test_yaw_twin_signatures_dump_names_and_f19_params(yaw_originals):
    ns = _lift(ISAACLAB / "utils/string.py", ("callable_to_string",), {"inspect": inspect, "re": re})
    for _name, (orig, twin) in stk.SLACK_YAW_SWAP.items():
        t, o = getattr(rew, twin), yaw_originals[orig]
        assert t is rew.YAW_TWINS[twin] and t.__module__ == rew.__name__ and not hasattr(t, "__wrapped__")
        assert _param_spec(t) == _param_spec(o), twin
        assert ns["callable_to_string"](t) == f"{rew.__name__}:{twin}"
    for stage in F19_STAGES:
        if not (F19_ROOT / F19_STAGES[stage] / "params" / "env.yaml").is_file():
            continue
        terms = _f19_rewards(stage)
        for name, (_orig, twin) in stk.SLACK_YAW_SWAP.items():
            _signature_check(getattr(rew, twin), terms[name]["params"])


YAW_PARAMS = {
    "track_ang_vel_z_exp": {"std": 0.5, "command_name": "base_velocity"},
    "reward_yaw_progress": {"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot"), "clip": None},
    "reward_tracking_yaw": {"asset_cfg": SceneEntityCfg("robot"), "parkour_name": "base_parkour",
                            "command_name": "base_velocity"},
}
TERM_PARAMS.update(YAW_PARAMS)


class _CmdTerm:
    """The omni command term's attributes the slack reads: ``heading_target``, ``command_counter``, ``cfg``."""

    def __init__(self, n):
        self.heading_target = torch.zeros(n)
        self.command_counter = torch.ones(n, dtype=torch.long)
        self.cfg = types.SimpleNamespace(ang_vel_max=0.3)


class _TermCommands(_Commands):
    def __init__(self, cmd, term):
        super().__init__(cmd)
        self.term = term

    def get_term(self, name):
        assert name == "base_velocity", name
        return self.term


def _corridor_env(n=4, *, kind=None, halfw=1.4, armed=True, seed=0):
    """A stand-in env with the omni command term's counters and, ``armed``, the corridor geometry on the cfg."""
    env = _env(n=n, kind=kind, seed=seed)
    env.command_manager = _TermCommands(torch.zeros(n, 4), _CmdTerm(n))
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    if armed:
        env.cfg.parkours = types.SimpleNamespace(base_parkour=types.SimpleNamespace(
            site_slack_geom="corridor", site_slack_halfw=halfw))
    return env


def _advance(env, steps=1):
    """One env step: the physics counter by the decimation, the common / episode counters by one."""
    env._sim_step_counter += 4 * steps
    env.common_step_counter += steps
    env.episode_length_buf += steps


def _kind_with(cells):
    kind = np.zeros(TILE_PX, np.int8)
    for (x, y), k in cells.items():
        ix, iy = _px(x, y)
        kind[ix, iy] = k
    return kind


def _all_twins():
    return {**{n: t for n, (_o, t) in stk.SLACK_SWAP.items()}, **{n: t for n, (_o, t) in stk.SLACK_YAW_SWAP.items()}}


def _all_origs():
    return {**{n: o for n, (o, _t) in stk.SLACK_SWAP.items()}, **{n: o for n, (o, _t) in stk.SLACK_YAW_SWAP.items()}}


@needs_isaaclab_src
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_corridor_twins_bitwise_their_originals_on_unblocked_rows(yaw_originals, seed):
    """Corridor armed, no blocker anywhere: every planar and yaw twin is bitwise its original."""
    env = _corridor_env(n=16, seed=seed)
    inst = {}
    for step in range(3):
        _advance(env)
        _randomise(env, seed * 10 + step)
        env.command_manager.term.heading_target = torch.rand(16) * 6.0 - 3.0
        assert rew.corridor_armed(env) and not bool(rew.blocked_now(env).any())
        assert not bool(rew.yaw_blocked_now(env).any())
        for name, twin in _all_twins().items():
            a = _call_term(env, name, yaw_originals[_all_origs()[name]], inst)
            b = _call_term(env, name, getattr(rew, twin), inst)
            assert a.dtype == b.dtype and torch.equal(a, b), (name, step)
        assert torch.equal(rew.effective_command(env), env.command_manager.cmd)
        assert torch.equal(rew.effective_heading_target(env), env.command_manager.term.heading_target)


@needs_isaaclab_src
def test_corridor_twins_bitwise_on_unblocked_rows_of_a_blocked_batch(yaw_originals):
    """Rows 1-3 stand far from the wall: bitwise their originals while row 0 is planar- and yaw-blocked."""
    env = _corridor_env(n=4, kind=_kind_with({(1.0, y): sr.KIND_BLOCKER_WALL for y in (-0.08, 0.0, 0.08)}))
    env.scene.robot.data.root_pos_w[1:, 0] = -2.5                       # > 1.96 m (latch) and 1.61 m (yaw) away
    _advance(env)
    _randomise(env, 5)
    env.command_manager.cmd[0] = torch.tensor([0.3, 0.0, 0.2, 0.0])
    env.scene.robot.data.heading_w[:] = 0.0
    assert rew.blocked_now(env).tolist() == [True, False, False, False]
    assert rew.yaw_blocked_now(env).tolist() == [True, False, False, False]
    inst = {}
    for name, twin in _all_twins().items():
        a = _call_term(env, name, yaw_originals[_all_origs()[name]], inst)
        b = _call_term(env, name, getattr(rew, twin), inst)
        assert torch.equal(a[1:], b[1:]), name


def test_blank_geometry_is_today_bitwise():
    """``site_slack_geom`` absent: blocked_now / c_eff are HEAD's probe-ladder expressions, get_term passes the
    command term through, no latch / field state is created and the producers are constants."""
    ax = stm.ENVELOPE_AX_M
    cells = {(ax + 0.3, y): sr.KIND_BLOCKER_WALL for y in (-0.08, 0.0, 0.08)}
    cells[(1.0, 0.0)] = sr.KIND_BLOCKER_CHEST
    env = _corridor_env(n=4, kind=_kind_with(cells), armed=False)
    _advance(env)
    env.command_manager.cmd = torch.tensor([[0.6, 0.0, 0.3, 0.1], [-0.6, 0.0, 0.3, 0.1], [0.0, 0.6, 0.0, 0.0],
                                            [0.03, 0.0, 0.3, 0.0]])
    robot = env.scene.robot
    pts, active = stm.blocked_probe_points(robot.data.root_pos_w[:, :2], robot.data.heading_w,
                                           env.command_manager.cmd[:, :2])
    centre, rc = torch.zeros(4, 2), torch.zeros(4, dtype=torch.long)
    kinds = sr.layer_under(sr.site_layers(env).kind, pts[..., 0], pts[..., 1], centre, rc, rc, FRAME, 0)
    head_blocked = stm.blocked_from_kinds(kinds, active)
    assert torch.equal(rew.blocked_now(env), head_blocked) and head_blocked.tolist() == [True, False, False, False]
    cmd = env.command_manager.cmd
    head_ceff = torch.cat((torch.where(head_blocked[:, None], torch.zeros_like(cmd[:, :2]), cmd[:, :2]), cmd[:, 2:]), 1)
    assert torch.equal(rew.effective_command(env), head_ceff)
    assert float(rew.effective_command(env)[0, 2]) == pytest.approx(0.3)           # the raw yaw kept (today)
    assert rew._SlackEnv(env).command_manager.get_term("base_velocity") is env.command_manager.term
    assert not hasattr(env, rew.SLACK_LATCH_ATTR) and not hasattr(env, rew.BLOCKER_FIELD_ATTR)
    s = rew.slack_state(env)
    assert not any(bool(t.any()) for t in (s.raw, s.latched, s.yaw, s.blocked, s.t4, s.near_any))
    assert s.dist_m.tolist() == [2.5] * 4
    assert rew.slack_critic_features(env).tolist() == [[0.0, 0.0, 0.0, 2.5]] * 4


def test_corridor_blocks_at_contact_range_where_the_ladder_does_not():
    """A wall 1.0 m ahead: inside the chassis-to-knee corridor, inside today's 1.43 m envelope (no probe there)."""
    kind = _kind_with({(1.0, y): sr.KIND_BLOCKER_WALL for y in (-0.08, 0.0, 0.08)})
    cmd = torch.tensor([[0.3, 0.0, 0.0, 0.1], [-0.3, 0.0, 0.0, 0.1], [0.03, 0.0, 0.0, 0.0], [0.0, 0.3, 0.0, 0.0]])
    today = _corridor_env(n=4, kind=kind, armed=False)
    today.command_manager.cmd = cmd.clone()
    corr = _corridor_env(n=4, kind=kind)
    corr.command_manager.cmd = cmd.clone()
    _advance(today)
    _advance(corr)
    assert rew.blocked_now(today).tolist() == [False, False, False, False]
    assert rew.blocked_now(corr).tolist() == [True, False, False, False]
    ceff = rew.effective_command(corr)
    assert ceff[0].tolist() == [0.0, 0.0, 0.0, pytest.approx(0.1)] and torch.equal(ceff[1:], cmd[1:])


WALL = {(1.2, y): sr.KIND_BLOCKER_WALL for y in (-0.08, 0.0, 0.08)}


def _latch_env(kind_cells):
    env = _corridor_env(n=1, kind=_kind_with(kind_cells))
    env.command_manager.cmd = torch.tensor([[0.3, 0.0, 0.0, 0.0]])
    return env


def _flags(env):
    _advance(env)
    s = rew.slack_state(env)
    return bool(s.raw[0]), bool(s.latched[0])


def test_latch_sets_holds_and_clears_on_each_condition():
    rng = torch.get_rng_state()
    for clear in ("resample", "reset", "slow", "far"):
        env = _latch_env(WALL)
        assert _flags(env) == (True, True)                              # set by a raw hit
        env.scene.robot.data.heading_w[:] = math.pi / 2                 # the corridor now points along world +y
        assert _flags(env) == (False, True)                             # held: same hold, moving, wall in reach
        assert _flags(env) == (False, True)
        if clear == "resample":
            env.command_manager.term.command_counter += 1
        elif clear == "reset":
            env.episode_length_buf[:] = -1                              # the reset row's counter restarts (0 next)
        elif clear == "slow":
            env.command_manager.cmd[0, :2] = torch.tensor([0.03, 0.0])
        else:
            env.scene.robot.data.root_pos_w[0, 0] = -1.0                # the wall 2.2 m away (> 1.96)
        assert _flags(env) == (False, False), clear
        if clear in ("resample", "reset"):
            assert _flags(env) == (False, False), clear                 # stays clear without a new raw hit
        env.scene.robot.data.heading_w[:] = 0.0
        env.scene.robot.data.root_pos_w[0, 0] = 0.0
        env.command_manager.cmd[0, :2] = torch.tensor([0.3, 0.0])
        assert _flags(env) == (True, True), clear                        # re-armed by the next raw hit
    assert torch.equal(torch.get_rng_state(), rng)                       # no RNG touched


def test_latch_in_reach_edge_is_1p96m():
    for x_wall, held in ((1.88, True), (2.04, False)):
        env = _latch_env({(x_wall, y): sr.KIND_BLOCKER_WALL for y in (-0.08, 0.0, 0.08)})
        env.scene.robot.data.root_pos_w[0, 0] = x_wall - 1.2           # raw: the wall inside the corridor
        assert _flags(env) == (True, True)
        env.scene.robot.data.root_pos_w[0, 0] = 0.0                     # back off, corridor turned away
        env.scene.robot.data.heading_w[:] = math.pi / 2
        assert _flags(env) == (False, held), x_wall


def test_latch_is_per_env_and_advances_once_per_physics_step():
    env = _corridor_env(n=2, kind=_kind_with(WALL))
    env.command_manager.cmd = torch.tensor([[0.3, 0.0, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0]])
    env.scene.robot.data.root_pos_w[1, 0] = -3.0
    _advance(env)
    assert rew.latched_now(env).tolist() == [True, False]
    env.scene.robot.data.heading_w[:] = math.pi / 2
    env.command_manager.term.command_counter[0] += 1                    # a resample, read at the NEXT step
    assert rew.latched_now(env).tolist() == [True, False]              # same physics step: cached
    env.common_step_counter += 1                                         # the reward manager's later counters ...
    env.episode_length_buf += 1
    assert rew.latched_now(env).tolist() == [True, False]              # ... same physics state, still shared
    env._sim_step_counter += 4
    assert rew.latched_now(env).tolist() == [False, False]


def _six_feet_stand(env):
    env.scene.sensors["contact_forces"].data.net_forces_w_history[:, :, FEET, 2] = 200.0


@needs_isaaclab_src
def test_yaw_blocked_turn_hold_one_effective_command(yaw_originals):
    """Probe K's C1 rows: on a yaw-blocked turn hold the excess-feet and foot-idle twins pay 0 for a six-foot stand,
    the facing twin pays its maximum (1, i.e. 0.2 at F19's weight) at any heading error, the yaw-rate target is 0
    and yaw progress pays nothing. Without the corridor (blank geometry) the stand is charged."""
    kind = _kind_with({(0.0, -1.4 + 0.08 * k): sr.KIND_BLOCKER_CHEST for k in range(-2, 3)})   # beside, 1.4 m
    for armed in (True, False):
        env = _corridor_env(n=3, kind=kind, armed=armed)
        env.command_manager.cmd = torch.tensor([[0.0, 0.0, 0.3, 0.0], [0.0, 0.0, -0.3, 0.0], [0.0, 0.0, 0.3, 0.0]])
        env.command_manager.term.heading_target = torch.tensor([1.0, -2.5, 0.4])
        env.scene.robot.data.root_pos_w[2, 1] = 2.0                     # row 2: 3.4 m from the chest
        _six_feet_stand(env)
        _advance(env)
        inst = {}
        out = {name: _call_term(env, name, getattr(rew, twin), inst) for name, twin in _all_twins().items()}
        if armed:
            assert rew.yaw_blocked_now(env).tolist() == [True, True, False]
            assert rew.effective_command(env)[:2].abs().sum() == 0.0
            assert out["penalty_excess_feet_contact_forward"][:2].tolist() == [0.0, 0.0]
            assert out["penalty_foot_idle_when_forward"][:2].tolist() == [0.0, 0.0]
            assert out["reward_tracking_yaw"][:2].tolist() == [1.0, 1.0]
            assert out["track_ang_vel_z_exp"][:2].tolist() == [1.0, 1.0]
            assert out["reward_yaw_progress"][:2].tolist() == [0.0, 0.0]
            assert 0.2 * float(out["reward_tracking_yaw"][0]) == pytest.approx(0.2)
            # the unblocked row keeps its true targets
            assert float(out["penalty_excess_feet_contact_forward"][2]) == 2.0
            assert float(out["reward_tracking_yaw"][2]) == pytest.approx(math.exp(-0.4))
        else:
            assert out["penalty_excess_feet_contact_forward"].tolist() == [2.0, 2.0, 2.0]   # probe K's defect
            assert float(out["reward_tracking_yaw"][0]) == pytest.approx(math.exp(-1.0))
    # a marching foot (airborne 8 steps) is charged under the raw turn, not under the yaw-blocked target
    for armed, want in ((True, 0.0), (False, 5.0)):
        env = _corridor_env(n=1, kind=kind, armed=armed)
        env.command_manager.cmd = torch.tensor([[0.0, 0.0, 0.3, 0.0]])
        _six_feet_stand(env)
        env.scene.sensors["contact_forces"].data.net_forces_w_history[:, 0, FEET[0], 2] = 0.0
        params = TERM_PARAMS["penalty_foot_idle_when_forward"]
        twin = rew.PenaltyFootIdleWhenForwardSlack(types.SimpleNamespace(params=params), env)
        for _ in range(8):
            _advance(env)
            got = twin(env, **params)
        assert float(got[0]) == want, armed


def test_slack_state_t4_nearest_and_critic_columns():
    """T4: moving, a non-foot link in the 2 px near mask, and the command pointing at the nearest blocker cell."""
    kind = _kind_with({(1.0, y): sr.KIND_BLOCKER_CHEST for y in (-0.08, 0.0, 0.08)})
    env = _corridor_env(n=4, kind=kind)
    env.command_manager.cmd = torch.tensor([[0.3, 0.0, 0.0, 0.0], [-0.3, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
                                            [0.3, 0.0, 0.0, 0.0]])
    d = env.scene.robot.data
    d.body_pos_w[:, :, 0] = -3.0
    tib = BODY_NAMES.index("FR_Tibia")
    d.body_pos_w[:3, tib, 0] = 0.9                                      # rows 0-2: a tibia 0.1 m from the chest
    d.root_lin_vel_b[0, :2] = torch.tensor([0.1, 0.05])
    _advance(env)
    s = rew.slack_state(env)
    assert s.moving.tolist() == [True, True, False, True]
    assert s.near_any.tolist() == [True, True, True, False]
    assert s.points_at.tolist() == [True, False, False, True]           # row 2: no planar command
    assert s.t4.tolist() == [True, False, False, False]
    assert s.dist_m.tolist() == pytest.approx([1.04] * 4, abs=1e-5)     # root pixel -> nearest cell (13 px)
    assert s.to_blocker_w[0].tolist() == pytest.approx([1.04, 0.0], abs=1e-5)
    assert s.raw.tolist() == [True, False, False, True] and torch.equal(s.blocked, s.latched | s.yaw)
    assert s.cross_track.tolist() == pytest.approx([0.05, 0.0, 0.0, 0.0])
    crit = rew.slack_critic_features(env)
    assert crit.shape == (4, 4) and crit.dtype == torch.float32
    assert crit[:, 0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert crit[:, 3].tolist() == pytest.approx([1.04] * 4, abs=1e-5)
    far = _corridor_env(n=1, kind=kind)
    far.scene.robot.data.root_pos_w[0, 0] = -3.0
    _advance(far)
    assert rew.slack_state(far).dist_m.tolist() == [2.5]
    assert rew.slack_state(far).to_blocker_w.tolist() == [[0.0, 0.0]]


def test_blocker_contact_unchanged_by_the_near_mask_split():
    """``blocker_contact_bodies`` = ``blocker_near_bodies`` & |F_xy| > threshold (the T4 split moves nothing)."""
    env = _blocker_env(n=4)
    d = env.scene.robot.data
    hist = env.scene.sensors["contact_forces"].data.net_forces_w_history
    tib = BODY_NAMES.index("FL_Tibia")
    d.body_pos_w[:, :, 0] = -3.0
    d.body_pos_w[:2, tib, 0] = 1.9
    hist[0, 0, tib, 0] = 120.0
    near = rew.blocker_near_bodies(env)
    assert near.any(dim=-1).tolist() == [True, True, False, False]
    f_xy = torch.norm(hist[:, 0, rew._nonfoot(env)[0], :2], dim=-1)
    assert torch.equal(rew.blocker_contact_bodies(env, 50.0), near & (f_xy > 50.0))


def test_slack_geometry_reads_and_validates_the_cfg():
    env = _corridor_env(n=1, halfw=1.2)
    assert rew.slack_geometry(env) == ("corridor", 1.2) and rew.corridor_armed(env)
    bad = _corridor_env(n=1)
    bad.cfg.parkours.base_parkour.site_slack_geom = "ladder"
    with pytest.raises(RuntimeError, match="site_slack_geom"):
        rew.slack_geometry(bad)
    assert rew.slack_geometry(_env(n=1)) == (None, None)
