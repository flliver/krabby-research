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
* ``replay_site_rewards.py`` on synthetic npz: layers-mode void (interior / rim / ledge), proxy mode, edge, the
  omega_lim rule and the acceptance verdicts.
"""
from __future__ import annotations

import ast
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


SITE_NS = {"_site_raster": sr, "_load_site_rewards": lambda: None, "SITE_IMPACT_TERM": "site_impact"}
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
    return sr.make_test_layers(np.zeros(shape, np.int8), np.zeros(shape, np.float32), np.zeros(shape, np.float32),
                               frame, tile_kind=tile_kind, tile_cross_r=cross)


def _term(levels, types_, *, track, cmd, r_max=None, cls=OmniParkourEvent, site=True, promote=False, crash_n=None,
          ep_crash=None, crab_failure=None, impact=None, freeze=False, max_level=N_LEVELS, up=0.7, down=0.4):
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
    ev.robot = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.zeros(n, 3)))
    ev._cmd_term_cache = types.SimpleNamespace(travel_dir_w=torch.zeros(n), heading_target=torch.zeros(n))
    for name in ("ep_field_steps", "ep_block_steps", "ep_track_dist_move", "ep_cmd_dist_move",
                 "ep_head_err_sq", "ep_off_tile_steps", "ep_off_tile_block_steps"):
        setattr(ev, name, torch.zeros(n))
    ev.ep_r_max = torch.zeros(n) if r_max is None else torch.tensor(r_max, dtype=torch.float32)
    ev.ep_steps = torch.full((n,), 10.0)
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
    ev.env = types.SimpleNamespace(termination_manager=_Terms(terms))
    if site:
        setattr(ev.env, sr.SITE_LAYERS_ATTR, _layers())
        ev.site_mode = True
        ev._site_promote = promote
        ev._site_crash_n = crash_n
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
