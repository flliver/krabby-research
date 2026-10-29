# SPDX-License-Identifier: BSD-3-Clause
"""Site-mode curriculum and telemetry (site teacher DESIGN §7.2, §7.3) and the offline replay script (§7.6).
CPU only, no Isaac.

``omni_exposure`` / ``site_raster`` / ``site_rewards`` are path-loaded under their real dotted names with stub
parent packages; the ``OmniParkourEvent`` class statement is compiled out of ``omni_parkour_event.py`` with the
names it closes over injected (the ``test_crab_hex_omni_obst_telemetry.py`` technique) and driven on a bare
stand-in (``object.__new__``; the real ``__init__`` reaches the terrain importer). For the ring / field neutrality
pin, HEAD's class (``git show 2bcc01ae:...``, the code before this campaign's edits) is compiled the same way and
both are run on identical stand-ins.

Pinned here:

* :class:`omni_exposure.SiteKindLedger` (lazy per-kind windows, the p50 rule, crossed only for crossing kinds,
  crash only for blockers), :func:`site_level_extras`, :func:`site_count_extras`;
* the parkour term in site mode: ``site_level/<kind>`` read before tiles move, ``site_promote`` / ``site_demote``
  per kind of the tile the episode ENDED on, the lazy ledger keys reaching ``self.metrics``, ``site_impact`` as a
  failure, the fall-aware per-kind promotion (``site_promote``), freeze, loop-back, the site_promote-without-layers
  refusal;
* off site mode the class is HEAD's on the ring / field: same reset log, same levels, same metric keys;
* PLAN_rev1 (2026-10-29): rule ``loc`` in the term (B2 + B3loc against the root's end radius); the curriculum
  counts, T3's per-level blocker counts and the metres tag (on the column's own ladder, ``b4`` honoured); counts
  equal episode ends under a stale-dict runner replay (the zero fill), every other key logged as without it; the
  blocker step counts and the onset cross-track window; with the new attributes blank, site mode is the pre-revision
  class (``4ab498bc``) and logs no new key; the hazard radii = ``site_terrains``'; the ``KRABBY_SITE_PROMOTE_RULE``
  / ``KRABBY_MAX_INIT_TERRAIN_LEVEL`` knobs; M1 unset gives 2 and 9 draws U{0..9} (IsaacLab's own draw);
* ``replay_site_rewards.py`` on synthetic npz: layers-mode void (interior / rim / ledge), proxy mode, edge, the
  omega_lim rule and the acceptance verdicts.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
OMNI_MDP = OMNI / "mdp"
PARKOURS_DIR = REPO / "parkour/parkour_isaaclab/envs/mdp/parkours"
OMNI_EVENT_PY = OMNI_MDP / "omni_parkour_event.py"
REPLAY_PY = OMNI / "experiments/2026-10-28_site_teacher/scripts/replay_site_rewards.py"
HEAD = "2bcc01ae"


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


_PKG = "parkour_tasks.crab_hex_omni_task.mdp"
_load_real_module("parkour_isaaclab.envs.mdp.parkours.exposure_stats", PARKOURS_DIR / "exposure_stats.py")
ox = _load_real_module(f"{_PKG}.omni_exposure", OMNI_MDP / "omni_exposure.py")
sr = _load_real_module(f"{_PKG}.site_raster", OMNI_MDP / "site_raster.py")
omni_math = _load_real_module(f"{_PKG}.crab_hex_omni_command_math", OMNI_MDP / "crab_hex_omni_command_math.py")
tk = _load_real_module(f"{_PKG}.omni_terrain_knobs", OMNI_MDP / "omni_terrain_knobs.py")
N_SECT = 8
K = {name: i for i, name in enumerate(sr.SITE_KINDS)}


# ============================================================================ the pure helpers
def test_site_ledger_is_lazy_and_per_kind():
    led = ox.SiteKindLedger(sr.SITE_KINDS, sr.SITE_KIND_POLICY, capacity=4)
    assert led.means() == {}
    keys = set(led.keys())
    assert "site_crossed_frac/pits" in keys and "site_crossed_frac/ledge_down" in keys
    assert "site_crossed_frac/chests" not in keys and "site_crossed_frac/flat" not in keys
    assert "site_crash_frac/walls" in keys and "site_crash_frac/pits" not in keys
    assert {k.split("/")[0] for k in keys} == set(ox.SITE_LEDGER_STEMS)
    tkind = torch.tensor([K["pits"], K["pits"], K["walls"], -1])
    led.push(tkind, crossed=torch.tensor([True, False, False, True]), failed=torch.tensor([False, True, False, True]),
             ratio=torch.tensor([0.9, 0.2, 0.0, 0.5]), ratio_valid=torch.tensor([True, True, True, True]),
             crash=torch.tensor([False, False, True, False]))
    m = led.means()
    assert m["site_crossed_frac/pits"] == 0.5 and m["site_fail_frac/pits"] == 0.5
    assert m["site_track_p50/pits"] == pytest.approx(0.55)
    assert m["site_crash_frac/walls"] == 1.0 and m["site_fail_frac/walls"] == 0.0
    assert not any(k.endswith("/flat") for k in m)                    # no flat episode yet; -1 skipped
    # the p50 rule: invalid and non-finite ratios are left out; the window is per kind
    led.push(torch.tensor([K["pits"]] * 3), torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool),
             torch.tensor([float("nan"), 0.1, 0.3]), torch.tensor([True, False, True]), torch.zeros(3, dtype=torch.bool))
    m = led.means()
    assert m["site_track_p50/pits"] == pytest.approx(0.3)             # window {0.9, 0.2, 0.3} after the nan drop
    assert m["site_crossed_frac/pits"] == 0.0                         # window of 4 over T F | F F F: the T rolled out


def test_site_level_and_count_extras():
    levels = torch.tensor([0, 2, 4, 9])
    tile_kind = torch.tensor([K["pits"], K["pits"], K["walls"], -1])
    ex = ox.site_level_extras(levels, tile_kind, sr.SITE_KINDS)
    assert ex == {"site_level/pits": 1.0, "site_level/walls": 4.0}
    c = ox.site_count_extras({"pits": 2}, {"walls": 1}, ("pits", "walls"))
    assert c == {"site_promote/pits": 2.0, "site_demote/pits": 0.0, "site_promote/walls": 0.0,
                 "site_demote/walls": 1.0}


def test_exposure_all_is_complete():
    assert set(ox.__all__) <= set(dir(ox))


# ============================================================================ the parkour term
class _BaseParkourEvent:
    """``ParkourEvent`` / ``ParkourTerm`` stand-in: the hooks the overrides call up to, written as the real bases."""

    def _begin_episodes(self, env_ids) -> None:
        self.ep_steps[env_ids] = 0.0
        self.ep_field_steps[env_ids] = 0.0

    def _failure_flags(self, env_ids) -> torch.Tensor:   # ParkourEvent._failure_flags
        try:
            return self.env.termination_manager.get_term("crab_failure")[env_ids].float()
        except (AttributeError, KeyError, ValueError):
            return torch.zeros(len(env_ids), device=self.device)

    def _gather_cur_goals(self, future=0):
        return torch.zeros(self.num_envs, 3)

    def _obstacle_tile_mask(self) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.env_per_terrain_name).reshape(-1) != "parkour_flat")

    def _update_metrics(self):
        for key, val in self._exposure_means.items():
            self.metrics[key][:] = 0.0 if val != val else val

    def reset(self, env_ids=None):  # ParkourTerm.reset
        if env_ids is None:
            env_ids = slice(None)
        extras = {}
        for metric_name, metric_value in self.metrics.items():
            extras[metric_name] = torch.mean(metric_value).item()
            metric_value[env_ids] = 0.0
        if len(env_ids) != 0:
            self._resample_command(env_ids)
        return extras


class _Terms:
    """``termination_manager`` stand-in."""

    def __init__(self, terms: dict):
        self.terms = terms
        self.active_terms = list(terms)

    def get_term(self, name):
        return self.terms[name]


def _compile_class(src: str, label: str, extra_ns: dict):
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OmniParkourEvent")
    ns = {"torch": torch, "np": np, "ParkourEvent": _BaseParkourEvent, "Sequence": object,
          "SLOT_MOVE": omni_math.SLOT_MOVE, "wrap_to_pi": omni_math.wrap_to_pi,
          "is_field_generator": tk.is_field_generator}
    for name in (*ox.__all__, "tracking_ratio"):
        ns[name] = getattr(ox, name)
    ns.update(extra_ns)
    source = "from __future__ import annotations\n" + textwrap.dedent(
        " " * node.col_offset + ast.get_source_segment(src, node))
    exec(compile(source, label, "exec"), ns)  # noqa: S102
    return ns["OmniParkourEvent"]


def _site_terrains():
    """``site_terrains`` through the golden loader's inert package stubs (``test_site_terrain.py``'s loader)."""
    pytest.importorskip("trimesh", reason="the terrain mesh utilities (terrains/utils.py) import trimesh")
    fixtures = str(REPO / "tests/unit/fixtures")
    if fixtures not in sys.path:
        sys.path.insert(0, fixtures)
    import gen_omni_ring_golden as golden  # noqa: PLC0415

    golden.load_terrain_modules()
    return golden._load_real_module("parkour_isaaclab.terrains.omni.site_terrains",
                                    golden.LIB / "terrains" / "omni" / "site_terrains.py")


SITE_NS = {"_site_raster": sr, "_load_site_rewards": lambda: None, "SITE_IMPACT_TERM": "site_impact",
           "_load_site_terrains": _site_terrains}
OmniParkourEvent = _compile_class(OMNI_EVENT_PY.read_text(), str(OMNI_EVENT_PY), SITE_NS)

#: 10 levels x 4 columns: flat, pits, ledge_down, walls (the site generator's own sub-terrain names)
COLS = ("parkour_flat", "site_pits", "site_ledge_down", "site_walls")
N_LEVELS = 10
CROSS_R = {"site_pits": 4.1, "site_ledge_down": 3.2}


def _layers():
    frame = sr.TileFrame(size_xy=(10.0, 10.0), hs=0.08, vs=0.005, tile_px=(126, 126), grid_rc=(N_LEVELS, len(COLS)))
    shape = frame.global_shape
    tile_kind = np.array([[sr.SITE_SUBTERRAIN_KEYS.index(c) for c in COLS]] * N_LEVELS, np.int8)
    cross = np.array([[CROSS_R.get(c, math.nan) for c in COLS]] * N_LEVELS, np.float32)
    # d_site = level / 9 on the hazard columns (curriculum mode, full band); NaN on flat
    tile_d = np.array([[math.nan if c == "parkour_flat" else lv / 9 for c in COLS] for lv in range(N_LEVELS)],
                      np.float32)
    return sr.make_test_layers(np.zeros(shape, np.int8), np.zeros(shape, np.float32), np.zeros(shape, np.float32),
                               frame, tile_kind=tile_kind, tile_cross_r=cross, tile_d=tile_d)


def _subs(ladder=None):
    """The generator's ``sub_terrains`` as the metres telemetry reads them (``function`` per column key)."""
    st = _site_terrains()
    body = st.omni_site_terrain if ladder is None else st.SITE_LADDER_BODIES[ladder]
    return {c: types.SimpleNamespace(function=(print if c == "parkour_flat" else body)) for c in COLS}


def _term(levels, types_, *, track, cmd, r_max=None, cls=OmniParkourEvent, site=True, promote=False, crash_n=None,
          ep_crash=None, crab_failure=None, impact=None, freeze=False, max_level=N_LEVELS, up=0.7, down=0.4,
          rule=None, slack_geom=None, root_xy=None, subs=None, ep_steps=None):
    n = len(levels)
    ev = object.__new__(cls)
    ev.num_envs, ev.device, ev.simulation_time = n, "cpu", 0.1
    ev.clear_radius, ev.n_sectors, ev.min_cmd_dist = 1.7, N_SECT, 1.0
    ev.field_mode = True
    ev.cfg = types.SimpleNamespace(move_up_frac=up, move_down_frac=down, freeze_terrain_levels=freeze,
                                   num_future_goal_obs=2)
    ev.debug_vis = False
    names = np.array([[[c] for c in COLS]] * N_LEVELS)
    ev.terrain = types.SimpleNamespace(
        terrain_levels=torch.tensor(levels, dtype=torch.long), terrain_types=torch.tensor(types_, dtype=torch.long),
        max_terrain_level=max_level, terrain_origins=torch.zeros(N_LEVELS, len(COLS), 3),
        cfg=types.SimpleNamespace(terrain_generator=types.SimpleNamespace(sub_terrains=subs)),
    )
    ev.terrain_class = torch.zeros(N_LEVELS, len(COLS))
    ev.terrain_goals = torch.zeros(N_LEVELS, len(COLS), 3, 3)
    ev.total_terrain_names = names
    ev.env_per_terrain_name = names[np.asarray(levels), np.asarray(types_)]
    ev.is_obst_tile = ev._obstacle_tile_mask()
    ev.env_origins = torch.zeros(n, 3)
    ev.env_class = torch.zeros(n)
    ev.env_goals = torch.zeros(n, 5, 3)
    ev.spawn_xy_w = torch.zeros(n, 2)
    ev.dis_to_start_pos = torch.zeros(n)
    ev.reach_goal_timer = torch.zeros(n)
    ev.cur_goal_idx = torch.zeros(n, dtype=torch.long)
    root = torch.zeros(n, 3)
    if root_xy is not None:
        root[:, :2] = torch.tensor(root_xy, dtype=torch.float32)
    ev.robot = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=root))
    ev._cmd_term_cache = types.SimpleNamespace(travel_dir_w=torch.zeros(n), heading_target=torch.zeros(n))
    for name in ("ep_field_steps", "ep_block_steps", "ep_track_dist_move", "ep_cmd_dist_move",
                 "ep_head_err_sq", "ep_off_tile_steps", "ep_off_tile_block_steps"):
        setattr(ev, name, torch.zeros(n))
    ev.ep_r_max = torch.zeros(n) if r_max is None else torch.tensor(r_max, dtype=torch.float32)
    ev.ep_steps = torch.full((n,), 10.0) if ep_steps is None else torch.tensor(ep_steps, dtype=torch.float32)
    ev.ep_track_dist = torch.tensor(track, dtype=torch.float32)
    ev.ep_cmd_dist = torch.tensor(cmd, dtype=torch.float32)
    ev.ep_sector_seen = torch.zeros(n, N_SECT, dtype=torch.bool)
    ev.spawn_kind = torch.zeros(n, dtype=torch.long)
    ev._env_arange = torch.arange(n)
    ev.exposure = ox.OmniExposureLedger(N_SECT, capacity=64, field_mode=True)
    ev._exposure_means = {}
    ev.metrics = {k: torch.zeros(n) for k in ("terrain_levels",) + tuple(
        ox.OmniExposureLedger.emit_keys(N_SECT, field_mode=True))}
    terms = {"crab_failure": torch.tensor(crab_failure if crab_failure is not None else [False] * n)}
    if impact is not None:
        terms["site_impact"] = torch.tensor(impact)
    ev.env = types.SimpleNamespace(termination_manager=_Terms(terms), extras={})
    if site:
        setattr(ev.env, sr.SITE_LAYERS_ATTR, _layers())
        ev.site_mode = True
        ev._site_promote = promote
        ev._site_crash_n = crash_n
        if rule is not None:
            ev._site_promote_rule = rule
        if slack_geom is not None:
            ev._site_slack_geom = slack_geom
        ev._init_site_mode(capacity=64)
        if ep_crash is not None:
            ev.ep_crash = torch.tensor(ep_crash)
    return ev


F, P, L, W = 0, 1, 2, 3     # column index of flat, pits, ledge_down, walls


def test_init_site_mode_state():
    ev = _term([0, 0], [P, W], track=[0, 0], cmd=[1, 1])
    assert ev._site_present == ("flat", "pits", "ledge_down", "walls")
    assert ev._site_policy_lut[-1].item() == sr.POLICY_LEGACY and len(ev._site_policy_lut) == len(sr.SITE_KINDS) + 1
    assert ev.ep_crash.dtype == torch.bool and not bool(ev.ep_crash.any())


def test_reset_logs_site_keys_before_tiles_move():
    # env 0 pits L3 promotes (crossed, tracks), env 1 walls L5, env 2 flat L0 demotes, env 3 pits L1
    ev = _term([3, 5, 0, 1], [P, W, F, P], track=[0.9, 0.0, 0.1, 0.5], cmd=[1, 1, 1, 1], r_max=[5.0, 0, 0, 0],
               promote=True, crash_n=60.0)
    ex = ev.reset(torch.arange(4))
    assert ex["site_level/pits"] == 2.0 and ex["site_level/walls"] == 5.0 and ex["site_level/flat"] == 0.0
    assert "site_level/ledge_down" not in ex                           # no env on that kind
    assert ex["site_promote/pits"] == 1.0 and ex["site_promote/walls"] == 1.0   # walls: stopped, no crash
    assert ex["site_demote/flat"] == 1.0 and ex["site_promote/ledge_down"] == 0.0
    assert ev.terrain.terrain_levels.tolist() == [4, 6, 0, 1]
    # the window counts are per reset call
    ev.ep_steps[:] = 10.0
    ex2 = ev.reset(torch.arange(4))
    assert set(k for k in ex2 if k.startswith("site_promote/")) == {f"site_promote/{k}" for k in ev._site_present}


def test_ledger_keys_reach_the_metrics_lazily():
    ev = _term([3, 5], [P, W], track=[0.9, 0.0], cmd=[1, 1], r_max=[5.0, 0], promote=True, crash_n=60.0)
    assert not any(k.startswith("site_") for k in ev.metrics)
    ev.reset(torch.arange(2))
    assert "site_crossed_frac/pits" in ev.metrics and "site_crash_frac/walls" in ev.metrics
    assert "site_track_p50/pits" in ev.metrics and "site_fail_frac/walls" in ev.metrics
    assert float(ev.metrics["site_crossed_frac/pits"][0]) == 1.0
    ev._update_metrics()
    ev.ep_steps[:] = 0.0
    ex = ev.reset(torch.arange(2))
    assert ex["site_track_p50/pits"] == pytest.approx(0.9)


def test_site_impact_counts_as_a_failure_only_in_site_mode():
    ev = _term([0, 0, 0], [P, P, P], track=[0, 0, 0], cmd=[1, 1, 1], crab_failure=[True, False, False],
               impact=[False, True, False])
    assert ev._failure_flags(torch.arange(3)).tolist() == [1.0, 1.0, 0.0]
    ev2 = _term([0, 0, 0], [P, P, P], track=[0, 0, 0], cmd=[1, 1, 1], crab_failure=[True, False, False],
                impact=[False, True, False], site=False)
    assert ev2._failure_flags(torch.arange(3)).tolist() == [1.0, 0.0, 0.0]
    ev3 = _term([0, 0], [P, P], track=[0, 0], cmd=[1, 1], crab_failure=[False, True])   # no site_impact term
    assert ev3._failure_flags(torch.arange(2)).tolist() == [0.0, 1.0]


def test_site_promotion_rules_per_kind():
    # 0 pits fell before crossing -> down; 1 pits fell after crossing -> hold; 2 pits stopped at the rim -> hold;
    # 3 ledge not crossed but tracking -> hold; 4 ledge crossed + tracking -> up; 5 walls stopped -> up;
    # 6 walls crash -> down; 7 flat tracking, failed by site_impact -> down
    ev = _term([4] * 8, [P, P, P, L, L, W, W, F], track=[0.9, 0.9, 0.0, 0.9, 0.9, 0.0, 0.0, 0.9], cmd=[1] * 8,
               r_max=[3.0, 4.5, 2.0, 1.0, 3.5, 0, 0, 0], promote=True, crash_n=60.0,
               crab_failure=[True, True, False, False, False, False, False, False],
               impact=[False] * 7 + [True], ep_crash=[False] * 6 + [True, False])
    ev.reset(torch.arange(8))
    assert ev.terrain.terrain_levels.tolist() == [3, 4, 4, 4, 5, 5, 3, 3]


def test_without_site_promote_the_legacy_rule_runs_in_site_mode():
    ev = _term([4, 4], [P, W], track=[0.9, 0.0], cmd=[1, 1], r_max=[0.0, 0.0], promote=False)
    ev.reset(torch.arange(2))
    assert ev.terrain.terrain_levels.tolist() == [5, 3]     # promotion_mask: ratio only, no crossed / crash terms


def test_crash_counts_only_with_crash_n():
    ev = _term([4], [W], track=[0.0], cmd=[1.0], promote=True, crash_n=None, ep_crash=[True])
    ev.reset(torch.arange(1))
    assert ev.terrain.terrain_levels.tolist() == [5]


def test_freeze_and_loop_back():
    ev = _term([4, 4], [P, W], track=[0.9, 0.0], cmd=[1, 1], r_max=[5.0, 0], promote=True, crash_n=60.0, freeze=True)
    ex = ev.reset(torch.arange(2))
    assert ev.terrain.terrain_levels.tolist() == [4, 4]
    assert all(ex[f"site_promote/{k}"] == 0.0 for k in ev._site_present)
    torch.manual_seed(0)
    ev = _term([9] * 6, [W] * 6, track=[0.0] * 6, cmd=[1] * 6, promote=True, crash_n=60.0)
    ex = ev.reset(torch.arange(6))
    assert ex["site_promote/walls"] == 6.0
    assert all(0 <= lv < N_LEVELS for lv in ev.terrain.terrain_levels.tolist())


def test_begin_episodes_clears_the_crash_flag():
    ev = _term([0, 0], [W, W], track=[0, 0], cmd=[1, 1], crash_n=60.0, ep_crash=[True, True])
    ev._begin_episodes(torch.tensor([1]))
    assert ev.ep_crash.tolist() == [True, False]


def test_init_refuses_site_promote_without_site_layers():
    src = OMNI_EVENT_PY.read_text()
    assert "site_promote / site_crash_n" in src and "has no site layers" in src


# ============================================================================ rule loc + telemetry (PLAN_rev1)
PREFIX = f"Metrics/{sr.TERRAIN_TERM_NAME}/"


def test_init_refuses_a_rule_without_site_promote():
    src = OMNI_EVENT_PY.read_text()
    assert "without site_promote (KRABBY_SITE_PROMOTE=1)" in src


def test_loc_rule_in_the_term():
    """B2 + B3loc through the parkour term: the root's end radius (tile centre at the origin) against the tile's
    hazard inner radius (pits 2.0, ledge_down 1.7; reach 1.2)."""
    # 0 pits fell far from the hazard (r 0.5 < 0.8) -> hold; 1 pits fell at the hazard (r 2.2) -> down;
    # 2 ledge low ratio, no fall -> hold (CUR: down); 3 walls crash, stopped -> up (CUR: down);
    # 4 walls fell -> down; 5 flat low ratio -> down (LEGACY unchanged); 6 ledge fell at r 1.0 (>= 0.5) -> down;
    # 7 pits crossed + tracking -> up; 8 pits fell after crossing -> hold
    ev = _term([4] * 9, [P, P, L, W, W, F, L, P, P], track=[0.9, 0.9, 0.1, 0.0, 0.0, 0.1, 0.9, 0.9, 0.9],
               cmd=[1] * 9, r_max=[0.5, 2.2, 1.0, 0, 0, 0, 1.0, 4.5, 4.5], promote=True, crash_n=60.0, rule="loc",
               crab_failure=[True, True, False, False, True, False, True, False, True],
               ep_crash=[False, False, False, True, True, False, False, False, False],
               root_xy=[[0.5, 0], [0, 2.2], [1, 0], [3, 0], [3, 0], [0, 0], [0, 1.0], [4.5, 0], [4.6, 0]],
               subs=_subs())
    ev.reset(torch.arange(9))
    assert ev.terrain.terrain_levels.tolist() == [4, 3, 4, 5, 3, 3, 3, 5, 4]
    # the same episodes under the blank rule (DESIGN §7.2): every fall and the crash demote, the low ratio too
    ev0 = _term([4] * 9, [P, P, L, W, W, F, L, P, P], track=[0.9, 0.9, 0.1, 0.0, 0.0, 0.1, 0.9, 0.9, 0.9],
                cmd=[1] * 9, r_max=[0.5, 2.2, 1.0, 0, 0, 0, 1.0, 4.5, 4.5], promote=True, crash_n=60.0,
                crab_failure=[True, True, False, False, True, False, True, False, True],
                ep_crash=[False, False, False, True, True, False, False, False, False])
    ev0.reset(torch.arange(9))
    assert ev0.terrain.terrain_levels.tolist() == [3, 3, 3, 3, 3, 3, 3, 5, 4]


def test_loc_counts_metres_and_t3():
    st = _site_terrains()
    ev = _term([4, 4, 2, 2, 7, 4, 0], [P, P, L, W, W, F, W], track=[0.9, 0.9, 0.1, 0.0, 0.0, 0.1, 0.0],
               cmd=[1] * 7, r_max=[4.5, 2.2, 1.0, 0, 0, 0, 0], promote=True, crash_n=60.0, rule="loc",
               crab_failure=[False, True, False, False, True, False, False],
               ep_crash=[False, False, False, True, True, False, False],
               root_xy=[[4.5, 0], [0, 2.2], [1, 0], [3, 0], [3, 0], [0, 0], [3, 0]], subs=_subs("b4"))
    assert set(ev._site_metres_kinds) == {"pits", "ledge_down"}
    ex = ev.reset(torch.arange(7))
    # per kind, the reset call's counts (applied up / down, held = ends - up - down)
    assert [ex[f"{s}/pits"] for s in ox.SITE_COUNT_STEMS] == [2.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert [ex[f"{s}/ledge_down"] for s in ox.SITE_COUNT_STEMS] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert [ex[f"{s}/walls"] for s in ox.SITE_COUNT_STEMS] == [3.0, 0.0, 1.0, 2.0, 1.0, 0.0]
    assert [ex[f"{s}/flat"] for s in ox.SITE_COUNT_STEMS] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    # T3: blocker ends and crash episodes per level of the tile they ENDED on
    assert ex["site_cnt_end_l2/walls"] == 1.0 and ex["site_cnt_end_l7/walls"] == 1.0
    assert ex["site_cnt_end_l0/walls"] == 1.0 and ex["site_cnt_crash_l2/walls"] == 1.0
    assert ex["site_cnt_crash_l7/walls"] == 1.0 and ex["site_cnt_crash_l0/walls"] == 0.0
    assert not any(k.startswith("site_cnt_end_l") and not k.endswith("/walls") for k in ex)
    # metres: each env's own tile (read before tiles move), on the ladder its column stamps (b4 here)
    d4, d2 = float(np.float32(4 / 9)), float(np.float32(2 / 9))
    assert ex["site_metres/pits"] == pytest.approx(st.primary_metres("pits", d4, "b4"), rel=1e-6)
    assert ex["site_metres/ledge_down"] == pytest.approx(st.primary_metres("ledge_down", d2, "b4"), rel=1e-6)
    assert st.primary_metres("pits", d4, "b4") != st.primary_metres("pits", d4, None)
    assert "site_metres/walls" not in ex and "site_metres/flat" not in ex
    # the next reset call starts from 0 (counts, not running totals), with the full stable tag set
    ev.ep_steps[:] = 10.0
    ex2 = ev.reset(torch.tensor([5]))
    assert ex2["site_cnt_end/flat"] == 1.0 and ex2["site_cnt_end/pits"] == 0.0
    assert set(k for k in ex2 if k.startswith("site_cnt")) == set(k for k in ex if k.startswith("site_cnt"))


def test_loc_metres_on_todays_ladder():
    st = _site_terrains()
    ev = _term([3], [P], track=[0.0], cmd=[1.0], promote=True, rule="loc", subs=_subs())
    ex = ev.reset(torch.arange(1))
    assert ex["site_metres/pits"] == pytest.approx(st.primary_metres("pits", float(np.float32(3 / 9)), None),
                                                  rel=1e-6)


def test_loc_counts_frozen_and_unrun_episodes():
    ev = _term([4, 4, 4], [P, P, W], track=[0.9, 0.9, 0.0], cmd=[1] * 3, r_max=[4.5, 4.5, 0], promote=True,
               crash_n=60.0, rule="loc", freeze=True, ep_steps=[10, 0, 10], subs=_subs())
    ex = ev.reset(torch.arange(3))
    assert ev.terrain.terrain_levels.tolist() == [4, 4, 4]
    assert [ex[f"{s}/pits"] for s in ox.SITE_COUNT_STEMS] == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]   # the 0-step one: out
    assert [ex[f"{s}/walls"] for s in ox.SITE_COUNT_STEMS] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _runner_means(ep_infos: list) -> dict:
    """``OnPolicyRunnerWithExtractor.log``'s ep_infos reduction, statement for statement (keys of the first dict,
    in-place tensor conversion, ``nanmean`` over every append)."""
    out = {}
    for key in ep_infos[0]:
        infotensor = torch.tensor([])
        for ep_info in ep_infos:
            if key not in ep_info:
                continue
            if not isinstance(ep_info[key], torch.Tensor):
                ep_info[key] = torch.Tensor([ep_info[key]])
            if len(ep_info[key].shape) == 0:
                ep_info[key] = ep_info[key].unsqueeze(0)
            infotensor = torch.cat((infotensor, ep_info[key]))
        out[key] = torch.nanmean(infotensor) if infotensor.numel() > 0 else torch.tensor(float("nan"))
    return out


def test_counts_equal_episode_ends_under_a_stale_dict_replay():
    """The runner appends ``extras["log"]`` every step and the env replaces it only on a reset step. With the zero fill
    the iteration's logged count x ``num_steps_per_env`` is the exact number of ends (applied up / down too); every
    other key logs exactly what it logs without the fill; without it the stale repeats over-count."""
    steps_per_it, n_it = 24, 4
    kinds_of = [P, L, W, F] * 3
    n = len(kinds_of)
    ev = _term([1] * n, kinds_of, track=[0.5] * n, cmd=[1] * n, promote=True, crash_n=60.0, rule="loc",
               subs=_subs(), root_xy=[[2.0, 0.0]] * n)
    gen = torch.Generator().manual_seed(7)
    seq, truth = [], []          # per step: the reset dict (or None); per iteration: the true counts
    log = {f"{PREFIX}{k}": v for k, v in ev.reset(torch.arange(n)).items()}   # the env's construction reset
    for _ in range(n_it):
        tally = {}
        for step in range(steps_per_it):
            ids = torch.nonzero(torch.rand(n, generator=gen) < 0.15).reshape(-1)
            if step % 6 == 5 or ids.numel() == 0:
                seq.append(None)
                continue
            ev.ep_steps[ids] = 10.0
            ev.ep_track_dist[ids] = torch.rand(ids.numel(), generator=gen)
            ev.env.termination_manager.terms["crab_failure"][ids] = torch.rand(ids.numel(), generator=gen) < 0.4
            torch.manual_seed(step)
            ex = ev.reset(ids)
            for i in ids.tolist():
                name = sr.SITE_KINDS[sr.SITE_SUBTERRAIN_KEYS.index(COLS[kinds_of[i]])]
                tally[name] = tally.get(name, 0) + 1
            d = {f"{PREFIX}{k}": v for k, v in ex.items()}
            d["Episode_Reward/other_manager"] = float(step)
            seq.append(d)
        truth.append(tally)

    def replay(fill: bool) -> list[dict]:
        env = types.SimpleNamespace(extras={"log": copy.deepcopy(log)})
        filler = types.SimpleNamespace(env=env, _site_log_keys=ev._site_log_keys, _site_log_zeroed=None)
        means, k = [], 0
        for _ in range(n_it):
            ep_infos = []
            for _s in range(steps_per_it):
                if fill:
                    OmniParkourEvent._site_log_zero_fill(filler)        # _update_command's first statement
                if seq[k] is not None:
                    env.extras["log"] = copy.deepcopy(seq[k])          # _reset_idx: a fresh dict
                ep_infos.append(env.extras["log"])
                k += 1
            means.append(_runner_means(ep_infos))
        return means

    filled, stale = replay(True), replay(False)
    over = 0
    for it in range(n_it):
        for name in ("pits", "ledge_down", "walls", "flat"):
            key = f"{PREFIX}site_cnt_end/{name}"
            got = ox.site_counts_from_logged(float(filled[it][key]), steps_per_it)
            assert got == pytest.approx(truth[it].get(name, 0), abs=1e-4), (it, name)
            parts = sum(ox.site_counts_from_logged(float(filled[it][f"{PREFIX}{s}/{name}"]), steps_per_it)
                        for s in ("site_cnt_up", "site_cnt_down", "site_cnt_held"))
            assert parts == pytest.approx(got, abs=1e-4)
            over += abs(float(stale[it][key]) * steps_per_it - truth[it].get(name, 0)) > 0.5
        for key, val in filled[it].items():
            if key not in ev._site_log_keys:
                assert torch.equal(val, stale[it][key]) or (val.isnan() and stale[it][key].isnan()), key
    assert over > 0                                                    # the stale re-count the fill removes


def test_blank_rule_and_geom_add_no_key_and_no_fill():
    ev = _term([3, 5], [P, W], track=[0.9, 0.0], cmd=[1, 1], r_max=[5.0, 0], promote=True, crash_n=60.0)
    assert ev._site_tally is None and ev._site_blk_steps is None and ev._site_log_keys == frozenset()
    ex = ev.reset(torch.arange(2))
    assert not any(k.startswith(("site_cnt", "site_blk", "site_metres")) for k in ex)
    src = OMNI_EVENT_PY.read_text()
    assert "if self._site_log_keys:\n            self._site_log_zero_fill()" in src


PRE_REV1 = "4ab498bc"    # HEAD before PLAN_rev1's code move (the pilot-1 / T* site-mode code)


@pytest.mark.parametrize("freeze", [False, True])
def test_blank_rule_is_the_pre_rev1_site_mode(freeze):
    """Site mode with every PLAN_rev1 attribute absent = the pre-revision class: same reset logs, levels, metrics."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"{PRE_REV1}:{OMNI_EVENT_PY.relative_to(REPO)}"],
                             capture_output=True, text=True, timeout=30, check=True)
    except Exception:  # noqa: BLE001 -- no git / shallow clone
        pytest.skip(f"git show {PRE_REV1} unavailable")
    Old = _compile_class(out.stdout, f"{PRE_REV1}:omni_parkour_event.py", SITE_NS)
    kw = dict(track=[0.9, 0.1, 0.5, 0.95, 0.0, 0.0], cmd=[1, 1, 1, 1, 0.5, 1], r_max=[5, 0, 0, 3, 0, 0],
              freeze=freeze, crab_failure=[False, True, False, False, False, True], promote=True, crash_n=60.0,
              ep_crash=[False, False, False, False, True, False])
    levels, types_ = [0, 3, 9, 2, 1, 4], [P, W, F, L, W, P]
    old, new = _term(levels, types_, cls=Old, **kw), _term(levels, types_, **kw)
    for _ in range(3):
        torch.manual_seed(1)
        a = old.reset(torch.arange(6))
        torch.manual_seed(1)
        b = new.reset(torch.arange(6))
        assert a == b
        assert torch.equal(old.terrain.terrain_levels, new.terrain.terrain_levels)
        assert set(old.metrics) == set(new.metrics)
        for ev in (old, new):
            ev.ep_steps[:] = 10.0
            ev.ep_track_dist[:] = torch.tensor([0.9, 0.1, 0.5, 0.95, 0.0, 0.0])


# ---------------------------------------------------------------------------- blocker step counts (corridor)
def test_blocker_steps_counts_onsets_and_window():
    kinds, policy = tuple(sr.SITE_KINDS), tuple(sr.SITE_KIND_POLICY)
    ch, wa = kinds.index("chests"), kinds.index("walls")
    bs = ox.SiteBlockerSteps(kinds, policy, ("pits", "chests", "walls"), num_envs=3, window_steps=3, crash=True)
    assert bs.blockers == ("chests", "walls")
    assert bs.keys() == [f"{s}/{k}" for k in ("chests", "walls") for s in ox.SITE_BLOCKER_STEMS]
    f = torch.tensor
    tk = f([ch, wa, kinds.index("pits")])
    xt = f([0.5, -1.0, 0.0])                                 # cross-track speed, m/s
    off = f([False, False, False])
    # steps 1-4: env 0 drifts at 0.5 m/s, latches at step 5 (an onset: window = the 3 steps before, 0.15 m)
    for _ in range(4):
        bs.step(tk, off, off, off, off, off, xt, dt=0.1)
    raw5, lat5 = f([True, False, False]), f([True, True, False])        # env 1: latched with no raw hit
    bs.step(tk, raw5, lat5, f([False, True, False]), f([True, False, False]), f([True, False, False]), xt, dt=0.1)
    bs.step(tk, off, lat5, off, f([True, False, False]), off, xt, dt=0.1)   # held: no new onset
    ex = bs.extras()
    assert ex["site_blk_steps/chests"] == 6.0 and ex["site_blk_steps/walls"] == 6.0
    assert ex["site_blk_blocked/chests"] == 2.0 and ex["site_blk_latched_only/chests"] == 1.0
    assert ex["site_blk_blocked/walls"] == 2.0 and ex["site_blk_latched_only/walls"] == 2.0
    assert ex["site_blk_yaw/walls"] == 1.0 and ex["site_blk_yaw/chests"] == 0.0
    assert ex["site_blk_t4_steps/chests"] == 2.0 and ex["site_blk_t4_blocked/chests"] == 2.0
    assert ex["site_blk_blocked_crash/chests"] == 1.0
    assert ex["site_blk_onsets/chests"] == 1.0 and ex["site_blk_onsets/walls"] == 1.0
    assert ex["site_blk_onset_xtrack_m/chests"] == pytest.approx(0.15)
    assert ex["site_blk_onset_xtrack_m/walls"] == pytest.approx(0.30)
    bs.clear()
    assert set(bs.extras().values()) == {0.0}
    # a new episode: no carried onset state, an empty window
    bs.begin_episodes(torch.tensor([0]))
    bs.step(tk, raw5, lat5, off, off, off, xt, dt=0.1)
    ex = bs.extras()
    assert ex["site_blk_onsets/chests"] == 1.0 and ex["site_blk_onset_xtrack_m/chests"] == 0.0
    assert ex["site_blk_onsets/walls"] == 0.0                                    # env 1 still latched
    no_crash = ox.SiteBlockerSteps(kinds, policy, ("walls",), num_envs=1, window_steps=1, crash=False)
    assert "site_blk_blocked_crash/walls" not in no_crash.keys()


class _FakeSlack:
    """``site_rewards`` stand-in: ``slack_state`` / ``crash_now`` from fixed tensors."""

    def __init__(self, n):
        z = torch.zeros(n, dtype=torch.bool)
        self.state = types.SimpleNamespace(raw=z.clone(), latched=z.clone(), yaw=z.clone(), t4=z.clone(),
                                           cross_track=torch.zeros(n))
        self.crash = z.clone()

    def slack_state(self, env):
        return self.state

    def crash_now(self, env, force):
        return self.crash


def test_blocker_steps_through_the_term():
    ev = _term([1, 2], [W, P], track=[0.0, 0.0], cmd=[1, 1], promote=True, crash_n=60.0, slack_geom="corridor")
    assert ev._site_tally is None and ev._site_blk_steps is not None
    assert ev._site_log_keys == frozenset(PREFIX + k for k in ev._site_blk_steps.keys())
    ev._site_rew = _FakeSlack(2)
    ev._site_rew.state.latched = torch.tensor([True, True])
    ev._site_rew.crash = torch.tensor([True, False])
    for _ in range(3):
        ev._site_blocker_step()
    ex = ev.reset(torch.arange(2))
    assert ex["site_blk_steps/walls"] == 3.0 and ex["site_blk_blocked/walls"] == 3.0
    assert ex["site_blk_onsets/walls"] == 1.0 and ex["site_blk_blocked_crash/walls"] == 3.0
    assert "site_blk_steps/pits" not in ex and not any(k.startswith("site_cnt") for k in ex)
    ex2 = ev.reset(torch.arange(2))
    assert ex2["site_blk_steps/walls"] == 0.0


# ---------------------------------------------------------------------------- constants, knobs, M1
def test_hazard_radii_are_site_terrains():
    st = _site_terrains()
    stm = ox._site_task_math()
    assert stm._HAZARD_CENTRE_R_M == {"trench": st.TRENCH_R_M, "straddle": st.STRADDLE_R_M}
    assert stm.HAZARD_INNER_R_M["pits"] == stm.HAZARD_INNER_R_M["rubble"] == stm.HAZARD_INNER_R_M["ramps"] == (
        st.BAND_R_IN_M)
    assert stm.HAZARD_INNER_R_M["ledge_down"] == stm.HAZARD_INNER_R_M["ledge_up"] == st.PAD_R_M
    assert stm.HAZARD_INNER_R_M["terraces"] == st.TERRACE_RISER_R_M[0]
    assert stm.HAZARD_INNER_R_M["snags"] == pytest.approx(st.SNAG_R_M[0] - 0.5 * st.SNAG_WIDTH_M, abs=1e-12)
    # R_cross = centre + w / 2 + 0.5 (site_terrains' trench / straddle layouts) -> inner radius centre - w / 2
    for kind, centre in (("trench", st.TRENCH_R_M), ("straddle", st.STRADDLE_R_M)):
        for w in (0.05, 0.15, 0.33, 0.45):
            assert stm.hazard_inner_radius(kind, centre + 0.5 * w + 0.5) == pytest.approx(centre - 0.5 * w,
                                                                                         abs=1e-12)
    # every CROSS / VOID kind has one; no other kind does
    for kind, pc in zip(sr.SITE_KINDS, sr.SITE_KIND_POLICY):
        has = math.isfinite(stm.hazard_inner_radius(kind, 3.0))
        assert has == (pc in (sr.POLICY_CROSS, sr.POLICY_VOID)), kind
    assert set(st.PRIMARY_PARAM) <= set(stm.HAZARD_INNER_R_M) | set(stm._HAZARD_CENTRE_R_M)


KNOBS_PY = OMNI / "config/crab_hex/site_task_knobs.py"


def _stk():
    name = "crab_hex_omni_site_task_knobs"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, KNOBS_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _knob_cfg():
    return types.SimpleNamespace(
        parkours=types.SimpleNamespace(base_parkour=types.SimpleNamespace(move_up_frac=0.7, move_down_frac=0.4)),
        scene=types.SimpleNamespace(terrain=types.SimpleNamespace(max_init_terrain_level=2)),
    )


SITE_ENV = {"KRABBY_FLAT_TERRAIN_GEOM": "site", "KRABBY_SITE_MIX": "pits=1,flat=1"}


def test_promote_rule_knob():
    stk = _stk()
    assert stk.PROMOTE_RULE_LOC == ox._site_task_math().PROMOTE_RULE_LOC
    p = stk.SITE_TASK_KNOB_PARSERS["KRABBY_SITE_PROMOTE_RULE"]
    assert p("loc") == "loc" and p(" loc ") == "loc" and p("") is None and p(None) is None
    for bad in ("LOC", "1", "b3", "window"):
        with pytest.raises(ValueError, match="KRABBY_SITE_PROMOTE_RULE"):
            p(bad)
    with pytest.raises(ValueError, match="KRABBY_SITE_PROMOTE=1 is not"):
        stk.parse_site_task_knobs(dict(SITE_ENV, KRABBY_SITE_PROMOTE_RULE="loc"))
    with pytest.raises(ValueError, match="KRABBY_SITE_PROMOTE=1 is not"):
        stk.parse_site_task_knobs(dict(SITE_ENV, KRABBY_SITE_PROMOTE="0", KRABBY_SITE_PROMOTE_RULE="loc"))
    cfg = _knob_cfg()
    stk.apply_site_task_knobs(cfg, dict(SITE_ENV, KRABBY_SITE_PROMOTE="1", KRABBY_SITE_PROMOTE_RULE="loc"),
                              api={"rewards": None})
    assert cfg.parkours.base_parkour.site_promote is True
    assert cfg.parkours.base_parkour.site_promote_rule == "loc"
    cfg = _knob_cfg()
    stk.apply_site_task_knobs(cfg, dict(SITE_ENV, KRABBY_SITE_PROMOTE="1", KRABBY_SITE_PROMOTE_RULE=""),
                              api={"rewards": None})
    assert not hasattr(cfg.parkours.base_parkour, "site_promote_rule")


def test_max_init_terrain_level_knob():
    stk = _stk()
    p = stk.SITE_TASK_KNOB_PARSERS["KRABBY_MAX_INIT_TERRAIN_LEVEL"]
    assert p("9") == 9 and p(" 0 ") == 0 and p("") is None and p(None) is None
    for bad in ("-1", "1.5", "nine", "9e0", "²"):
        with pytest.raises(ValueError, match="KRABBY_MAX_INIT_TERRAIN_LEVEL"):
            p(bad)
    # unset / blank: nothing written (the cfg's own 2 stays); set: any geometry, no parent
    for env in ({}, {"KRABBY_MAX_INIT_TERRAIN_LEVEL": ""}):
        cfg = _knob_cfg()
        stk.apply_site_task_knobs(cfg, env, api={"boom": None})
        assert cfg.scene.terrain.max_init_terrain_level == 2
    for geom in ("site", "field", None):
        cfg = _knob_cfg()
        env = {"KRABBY_MAX_INIT_TERRAIN_LEVEL": "9"}
        if geom is not None:
            env["KRABBY_FLAT_TERRAIN_GEOM"] = geom
        stk.apply_site_task_knobs(cfg, env, api={"rewards": None})
        assert cfg.scene.terrain.max_init_terrain_level == 9
    with pytest.raises(RuntimeError, match="scene.terrain.max_init_terrain_level"):
        stk.apply_site_task_knobs(types.SimpleNamespace(), {"KRABBY_MAX_INIT_TERRAIN_LEVEL": "9"},
                                  api={"rewards": None})
    assert stk.SITE_TASK_VARS[-2:] == ("KRABBY_SITE_PROMOTE_RULE", "KRABBY_MAX_INIT_TERRAIN_LEVEL")


def _isaaclab_curriculum_draw():
    """IsaacLab's ``TerrainImporter._compute_env_origins_curriculum`` (compiled from its source)."""
    import ast

    try:
        spec = importlib.util.find_spec("isaaclab")      # located, not imported
    except ValueError:
        # an earlier test stubbed ``sys.modules["isaaclab"]`` (``__spec__`` None): ask the finders directly
        # (PathFinder alone misses the editable install, so walk every meta-path finder)
        spec = next((s for f in sys.meta_path if hasattr(f, "find_spec")
                     for s in [f.find_spec("isaaclab", None)] if s is not None), None)
    locs = list(getattr(spec, "submodule_search_locations", None) or []) if spec is not None else []
    path = next((Path(p) / "terrains" / "terrain_importer.py" for p in locs
                 if (Path(p) / "terrains" / "terrain_importer.py").exists()), None)
    if path is None:
        pytest.skip("IsaacLab's terrain_importer.py not found")
    src = path.read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TerrainImporter")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_env_origins_curriculum")
    ns = {"torch": torch}
    exec(compile("from __future__ import annotations\n" + textwrap.dedent(ast.get_source_segment(src, fn)),  # noqa: S102
                 str(path), "exec"), ns)
    return ns["_compute_env_origins_curriculum"]


def test_m1_unset_gives_2_and_9_draws_every_level():
    """M1: the base cfg's 2 while the knob is blank (U{0,1,2}); 9 draws U{0..9} on the 10-row grid; IsaacLab caps
    a larger value at the last row."""
    default_cfg = (REPO / "parkour/parkour_tasks/parkour_tasks/default_cfg.py").read_text()
    assert default_cfg.count("max_init_terrain_level=2,") == 1
    draw = _isaaclab_curriculum_draw()
    origins = torch.zeros(N_LEVELS, 20, 3)
    for cap, want in ((2, {0, 1, 2}), (9, set(range(10))), (14, set(range(10)))):
        me = types.SimpleNamespace(cfg=types.SimpleNamespace(max_init_terrain_level=cap), device="cpu")
        torch.manual_seed(0)
        draw(me, 4096, origins)
        assert set(me.terrain_levels.tolist()) == want and me.max_terrain_level == N_LEVELS
    cfg = _knob_cfg()
    _stk().apply_site_task_knobs(cfg, {"KRABBY_MAX_INIT_TERRAIN_LEVEL": "9"}, api={"rewards": None})
    me = types.SimpleNamespace(cfg=cfg.scene.terrain, device="cpu")
    draw(me, 4096, origins)
    assert set(me.terrain_levels.tolist()) == set(range(10))


# ============================================================================ ring / field = HEAD
def _head_source() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"{HEAD}:{OMNI_EVENT_PY.relative_to(REPO)}"],
                             capture_output=True, text=True, timeout=30, check=True)
    except Exception:  # noqa: BLE001 -- no git / shallow clone: skipped below
        return None
    return out.stdout


@pytest.mark.parametrize("freeze", [False, True])
def test_off_site_mode_is_heads_class(freeze):
    src = _head_source()
    if src is None:
        pytest.skip(f"git show {HEAD} unavailable")
    HeadEvent = _compile_class(src, f"{HEAD}:omni_parkour_event.py", {})
    kw = dict(track=[0.9, 0.1, 0.5, 0.95, 0.0], cmd=[1, 1, 1, 1, 0.5], r_max=[5, 0, 0, 3, 0], freeze=freeze,
              crab_failure=[False, True, False, False, False], site=False)
    levels, types_ = [0, 3, 9, 2, 1], [P, W, F, L, P]
    head = _term(levels, types_, cls=HeadEvent, **kw)
    new = _term(levels, types_, **kw)
    assert new.site_mode is False and not hasattr(new, "_site_ledger")
    for _ in range(3):
        torch.manual_seed(1)
        a = head.reset(torch.arange(5))
        torch.manual_seed(1)
        b = new.reset(torch.arange(5))
        assert a == b
        assert torch.equal(head.terrain.terrain_levels, new.terrain.terrain_levels)
        assert set(head.metrics) == set(new.metrics)
        assert torch.equal(head._failure_flags(torch.arange(5)), new._failure_flags(torch.arange(5)))
        for ev in (head, new):
            ev.ep_steps[:] = 10.0
            ev.ep_track_dist[:] = torch.tensor([0.9, 0.1, 0.5, 0.95, 0.0])


# ============================================================================ the replay script
def _load_replay():
    name = "_t_replay_site_rewards"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPLAY_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


TILE = (126, 126)


def _write_layers(path: Path):
    """A one-tile site dump: a pit at x in [1.0, 1.4] m, a 5 cm ledge step at x = -1 m."""
    kind = np.zeros(TILE, np.int8)
    s0 = np.zeros(TILE, np.int16)
    ix = int(round((1.0 + 5.0) / 0.08))
    kind[ix: ix + 6, 50:76] = sr.KIND_PIT
    s0[ix: ix + 6, 50:76] = -60
    lx = int(round((-1.0 + 5.0) / 0.08))
    kind[:lx, :] = sr.KIND_LEDGE
    s0[:lx, :] = 10
    np.savez(path, kind=kind, level=np.zeros(TILE, np.int16), surface0=s0, material=np.zeros(TILE, np.int8),
             height_field=s0, vs=np.float64(0.005), hs=np.float64(0.08), size_xy=np.array([10.0, 10.0]),
             tile_px=np.array(TILE), grid_rc=np.array([1, 1]), terrain_origins=np.zeros((1, 1, 3), np.float32),
             site=np.bool_(True), tile_kind=np.array([[3]], np.int8), tile_cross_r=np.array([[4.1]], np.float32),
             tile_d=np.array([[0.5]], np.float32), tile_centre_level_m=np.zeros((1, 1), np.float32),
             terrain_names=np.array([["site_pits"]]), mix=np.str_("pits=1"), site_d_range=np.array([0.0, 1.0]),
             gen_d_range=np.array([0.0, 1.0]))


def _write_row(root: Path, episodes):
    """``episodes``: list of (reason, foot_xy (T, 6, 2), terrain_z (T, 6), omega (T,), crab_failure (T,))."""
    (root / "raw").mkdir(parents=True)
    (root / "metrics").mkdir()
    for i, (reason, feet, tz, om, cf) in enumerate(episodes):
        t = feet.shape[0]
        fp = np.concatenate([feet, np.zeros((t, 6, 1))], axis=-1).astype(np.float32)
        np.savez(root / "raw" / f"episode_{i:02d}.npz", foot_force_norm=np.full((t, 6), 50.0, np.float32),
                 foot_pos_w=fp, terrain_z=tz.astype(np.float32), root_quat_w=np.tile([1.0, 0, 0, 0], (t, 1)),
                 root_ang_vel_b=np.stack([om, np.zeros(t), np.zeros(t)], 1).astype(np.float32),
                 root_lin_vel_b=np.zeros((t, 3), np.float32), cmd_applied=np.zeros((t, 3), np.float32),
                 crab_failure=cf, done=cf, dt=np.float64(0.02))
        (root / "metrics" / f"episode_{i:02d}.json").write_text(json.dumps({"env_index": i, "termination_reason": reason}))


def _feet_at(t, xy):
    return np.tile(np.asarray(xy, np.float64), (t, 6, 1))


def test_replay_layers_mode_void_edge_and_acceptance(tmp_path):
    rp = _load_replay()
    layers = tmp_path / "layers.npz"
    _write_layers(layers)
    t = 50
    calm, flat_tz, no_cf = np.full(t, 0.2), np.zeros((t, 6)), np.zeros(t, bool)
    fall_cf = np.zeros(t, bool)
    fall_cf[-1] = True
    spike = np.full(t, 0.2)
    spike[30:] = 3.0                                     # an impact 0.38 s before crab_failure
    healthy = [("schedule_complete", _feet_at(t, [3.0, 3.0]), flat_tz, calm, no_cf) for _ in range(4)]
    degenerate = [("fall", _feet_at(t, [1.2, 0.3]), np.full((t, 6), -0.3), spike, fall_cf) for _ in range(3)]
    ledge = [("schedule_complete", _feet_at(t, [-2.0, 0.0]), flat_tz, calm, no_cf)]   # on the ledge, off the step
    _write_row(tmp_path / "h", healthy)
    _write_row(tmp_path / "d", degenerate)
    _write_row(tmp_path / "l", ledge)
    out = tmp_path / "r.json"
    rp.main(["--row", f"h={tmp_path / 'h'}@{layers}", "--row", f"d={tmp_path / 'd'}@{layers}",
             "--row", f"l={tmp_path / 'l'}@{layers}", "--healthy", "h", "--degenerate", "d", "--ledge", "l",
             "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["pooled"]["degenerate"]["void"]["ep_mean"] == 6.0       # 6 loaded feet in the pit interior
    assert r["pooled"]["healthy"]["void"]["ep_mean"] == 0.0
    acc = r["acceptance"]
    assert acc["void_3x"]["verdict"] == "PASS" and acc["ledge_void_zero"]["verdict"] == "PASS"
    assert acc["edge_3x"]["verdict"] == "FAIL"                       # nobody near a 5 cm edge in either set
    assert r["omega_lim"] == 1.5                                     # max(1.5, 1.25 x p99.9 = 0.25)
    assert acc["impact_healthy"]["verdict"] == "PASS" and acc["impact_falls"]["verdict"] == "PASS"
    assert r["sets"]["d:fallen"]["impact_lead_s_median"] == pytest.approx(19 * 0.02)


def test_replay_proxy_mode_reads_terrain_z(tmp_path):
    rp = _load_replay()
    t = 20
    cf = np.zeros(t, bool)
    cf[-1] = True
    tz = np.zeros((t, 6))
    tz[:, :2] = -0.25                                    # two feet over a deep hole
    tz_field = np.full((t, 6), -0.08)                    # a legacy field pit: never void
    _write_row(tmp_path / "d", [("fall", _feet_at(t, [0, 0]), tz, np.zeros(t), cf)])
    _write_row(tmp_path / "h", [("schedule_complete", _feet_at(t, [0, 0]), tz_field, np.zeros(t), np.zeros(t, bool))])
    out = tmp_path / "r.json"
    rp.main(["--row", f"d={tmp_path / 'd'}", "--row", f"h={tmp_path / 'h'}", "--healthy", "h", "--degenerate", "d",
             "--omega-lim", "2.0", "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["pooled"]["degenerate"]["void"]["ep_mean"] == 2.0
    assert r["pooled"]["healthy"]["void"]["ep_mean"] == 0.0
    assert r["pooled"]["degenerate"]["edge"] is None and r["acceptance"]["edge_3x"]["verdict"] == "n/a"
    assert r["acceptance"]["ledge_void_zero"]["verdict"] == "n/a"
    assert r["omega_lim_source"] == {"rule": "--omega-lim"}
    assert rp.VOID_PROXY_Z == -0.10


def test_replay_yaw_from_quat():
    rp = _load_replay()
    for yaw in (0.0, 0.7, -2.5, math.pi - 1e-6):
        q = np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
        assert float(rp.yaw_from_quat(q)[0]) == pytest.approx(yaw, abs=1e-6)
