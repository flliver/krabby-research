# SPDX-License-Identifier: BSD-3-Clause
"""``crab_hex_omni_task/mdp/site_task_math.py`` -- the pure math of the site curriculum, rewards and terminations
(site teacher DESIGN §7.2, §7.4, §7.5). CPU only: the module is path-loaded standalone (as W4's tools load it) and
``site_raster`` is loaded under its real dotted name with stub parent packages (``test_site_raster.py``'s loader).

Pinned here:

* the kind / policy literals equal ``site_raster``'s (this file loads standalone, so it restates them);
* :func:`crossed` (NaN = never crossed) and the §7.2 truth table over every class x failed x crossed x crash x
  active x ratio band, with disjoint masks, plus the ``down <= up`` refusal;
* rule ``loc`` (PLAN_rev1 B2 + B3loc): its truth table over every class x ratio band x failed x crossed x crash x
  reach (hold rows included), B2 and the hold rows one per line, the dispatcher, and the hazard inner radius = the
  replays' (``promo_replay.r_haz`` bit for bit, ``fstar_rules.KINDS`` at level 0);
* the slack probe geometry: the envelope ellipse, the probe ladder in the body frame, rotation by heading, hit /
  miss on a kind raster, below-min-speed inactivity;
* the sole test (interior 1, rim partial, ledge / terrace / rubble / field pit 0), the 5 cm edge test (a 5 cm step
  fires through the int16 x vs float32 quantisation, a 20 deg ramp and a 4.5 cm step never do);
* the corridor slack (PLAN_rev1 B1, GB): the constants = ``probe_slack.json``'s knee / R_rel / R_yaw; the corridor
  samples = ``probe_slack.corridor_local`` (restated in numpy here) for GB and GA; the yaw / latch discs = its
  ``np.arange`` lattice bit for bit; the corridor / yaw truth tables on a raster; the latch truth table and
  :func:`latch_sequence` = ``probe_slack.latch``; the one effective-command tensor; the bounded distance field =
  a brute-force EDT, its offsets on blocker cells; T4's pointing test and the cross-track speed;
* chassis points, the dilated blocker raster, the horizontal-force blocker contact, the impact threshold;
* ``ENVELOPE_AX_M`` / ``ENVELOPE_AY_M`` = ``site_reach.reach_limits()["toe_envelope"] + 0.25``.
"""
from __future__ import annotations

import importlib.util
import itertools
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
OMNI_MDP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/mdp"
PARKOURS_DIR = REPO / "parkour/parkour_isaaclab/envs/mdp/parkours"
CAMP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"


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


def _load_standalone(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PKG = "parkour_tasks.crab_hex_omni_task.mdp"
_load_real_module("parkour_isaaclab.envs.mdp.parkours.exposure_stats", PARKOURS_DIR / "exposure_stats.py")
ox = _load_real_module(f"{_PKG}.omni_exposure", OMNI_MDP / "omni_exposure.py")
sr = _load_real_module(f"{_PKG}.site_raster", OMNI_MDP / "site_raster.py")
stm = _load_standalone("_t_site_task_math_standalone", OMNI_MDP / "site_task_math.py")

SIZE, HS, TILE_PX, GRID, VS = (10.0, 10.0), 0.08, (126, 126), (1, 1), 0.005
FRAME = sr.TileFrame(size_xy=SIZE, hs=HS, vs=VS, tile_px=TILE_PX, grid_rc=GRID)


# ============================================================================ constants
def test_module_is_pure_and_standalone():
    src = (OMNI_MDP / "site_task_math.py").read_text()
    for bad in ("import isaaclab", "from isaaclab", "import omni", "from omni", "from .", "import numpy"):
        assert bad not in src, bad
    assert set(stm.__all__) <= set(dir(stm))


def test_kind_literals_match_site_raster():
    assert stm.KIND_GROUND == sr.KIND_GROUND
    assert stm.VOID_KINDS == sr.VOID_KINDS
    assert stm.BLOCKER_KINDS == sr.BLOCKER_KINDS
    assert (stm.POLICY_LEGACY, stm.POLICY_CROSS, stm.POLICY_VOID, stm.POLICY_BLOCKER) == (
        sr.POLICY_LEGACY, sr.POLICY_CROSS, sr.POLICY_VOID, sr.POLICY_BLOCKER)


def test_chassis_size_is_the_deck():
    """``CHASSIS_SIZE_M`` = ``payload_knobs.PAYLOAD_BOX_SIZE_M[:2]`` (the 28 x 48 in deck, pinned there to
    ``crab_hex_dimensions``)."""
    pk = _load_standalone("_t_stm_payload_knobs",
                          OMNI_MDP.parent / "config" / "crab_hex" / "payload_knobs.py")
    assert stm.CHASSIS_SIZE_M == tuple(pk.PAYLOAD_BOX_SIZE_M[:2])


# ============================================================================ crossed + promotion (§7.2)
def test_crossed_is_false_on_nan_and_inclusive():
    r = torch.tensor([1.0, 4.1, 5.0, 9.0, 3.0])
    c = torch.tensor([4.1, 4.1, 4.1, float("nan"), float("inf")])
    assert stm.crossed(r, c).tolist() == [False, True, True, False, False]


UP, DOWN, MIN_CMD = 0.7, 0.4, 1.0
#: (track, cmd) -> (active, ratio band)
RATIO_CASES = {
    "inactive_high": (0.95, 0.95),   # cmd < min_cmd: inactive, ratio 1.0
    "high": (0.9, 1.0),              # ratio 0.9 > up
    "mid": (0.5, 1.0),               # down <= 0.5 <= up
    "low": (0.1, 1.0),               # ratio 0.1 < down
}


def _expected(cls: int, active: bool, ratio: float, failed: bool, crossed: bool, crash: bool) -> tuple[bool, bool]:
    """The DESIGN §7.2 table, restated row by row."""
    hi, lo = ratio > UP, ratio < DOWN
    if cls == stm.POLICY_LEGACY:
        return active and hi and not failed, failed or (active and lo)
    if cls == stm.POLICY_CROSS:
        return active and hi and not failed and crossed, failed or (active and lo)
    if cls == stm.POLICY_VOID:
        return active and hi and not failed and crossed, failed and not crossed
    return active and not failed and not crash, failed or crash


def test_promotion_truth_table_every_combination():
    rows = list(itertools.product(range(4), RATIO_CASES, (False, True), (False, True), (False, True)))
    track = torch.tensor([RATIO_CASES[r][0] for _c, r, *_ in rows])
    cmd = torch.tensor([RATIO_CASES[r][1] for _c, r, *_ in rows])
    cls = torch.tensor([c for c, *_ in rows])
    failed = torch.tensor([f for *_x, f, _cr, _cs in rows])
    crossed = torch.tensor([cr for *_x, cr, _cs in rows])
    crash = torch.tensor([cs for *_x, cs in rows])
    up, down = stm.promotion_site(track, cmd, failed, crossed, crash, cls, UP, DOWN, MIN_CMD)
    for i, (c, r, f, cr, cs) in enumerate(rows):
        t, m = RATIO_CASES[r]
        want = _expected(c, m >= MIN_CMD, t / m, f, cr, cs)
        assert (bool(up[i]), bool(down[i])) == want, (c, r, f, cr, cs)
    assert not bool((up & down).any())
    # through the omni_exposure entry point: the same masks
    up2, down2 = ox.promotion_mask_site(track, cmd, failed, crossed, crash, cls, UP, DOWN, MIN_CMD)
    assert torch.equal(up, up2) and torch.equal(down, down2)


def test_promotion_highlights():
    """The PLAN's three behaviours in one line each."""
    one = torch.tensor([1.0])

    def run(cls, *, track=0.9, failed=False, crossed=False, crash=False):
        return stm.promotion_site(torch.tensor([track]), one, torch.tensor([failed]), torch.tensor([crossed]),
                                  torch.tensor([crash]), torch.tensor([cls]), UP, DOWN, MIN_CMD)

    # a crossing kind never promotes without a crossing, however well it tracks
    assert run(stm.POLICY_CROSS, crossed=False) == (torch.tensor([False]), torch.tensor([False]))
    # VOID: stopping at the rim (low ratio, no fall) holds; a fall after crossing holds; a fall before demotes
    assert [bool(x) for x in run(stm.POLICY_VOID, track=0.0)] == [False, False]
    assert [bool(x) for x in run(stm.POLICY_VOID, failed=True, crossed=True)] == [False, False]
    assert [bool(x) for x in run(stm.POLICY_VOID, failed=True, crossed=False)] == [False, True]
    # BLOCKER: correct stopping (ratio 0) promotes; a crash demotes
    assert [bool(x) for x in run(stm.POLICY_BLOCKER, track=0.0)] == [True, False]
    assert [bool(x) for x in run(stm.POLICY_BLOCKER, track=0.0, crash=True)] == [False, True]


def test_promotion_refuses_down_above_up_and_bad_shapes():
    z = torch.zeros(2, dtype=torch.bool)
    with pytest.raises(ValueError, match="down_frac <= up_frac"):
        stm.promotion_site(torch.ones(2), torch.ones(2), z, z, z, torch.zeros(2), 0.3, 0.5, 1.0)
    with pytest.raises(ValueError, match="shape"):
        stm.promotion_site(torch.ones(2), torch.ones(3), z, z, z, torch.zeros(2), 0.7, 0.4, 1.0)


def test_promotion_mask_is_unchanged_from_head():
    """``promotion_mask`` / ``tracking_ratio`` source = HEAD 2bcc01ae's (sha256 of the ``ast`` segment, taken from
    ``git show 2bcc01ae:.../omni_exposure.py`` before this campaign's edits)."""
    import ast
    import hashlib

    src = (OMNI_MDP / "omni_exposure.py").read_text()
    seg = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    assert hashlib.sha256(seg["promotion_mask"].encode()).hexdigest() == (
        "d5882f3ae38c9e392e7a4b20b1f67e8d65ba5f62dead8fc2ef0733460498d6e5")
    assert hashlib.sha256(seg["tracking_ratio"].encode()).hexdigest() == (
        "1afe5a3fbffc232a3e9b5787fb6bf276eec021f82a107673be3b4f870fe23a6a")


# ============================================================================ rule loc (PLAN_rev1 B2 + B3loc)
R_HAZ = 2.0
#: r_end -> is it within L_REACH of the hazard (r_end >= r_haz - 1.2)?
REACH_CASES = {"far": (0.5, False), "edge": (R_HAZ - 1.2, True), "near": (1.9, True), "beyond": (3.5, True)}


def _expected_loc(cls: int, active: bool, ratio: float, failed: bool, crossed: bool, near: bool) -> tuple[bool, bool]:
    """PLAN_rev1 B2 / B3, restated row by row (the crash input is ignored: a crash no longer votes)."""
    hi, lo = ratio > UP, ratio < DOWN
    if cls == stm.POLICY_LEGACY:
        return active and hi and not failed, failed or (active and lo)
    if cls in (stm.POLICY_CROSS, stm.POLICY_VOID):
        return active and hi and not failed and crossed, failed and not crossed and near
    return active and not failed, failed


def test_loc_truth_table_every_combination():
    rows = list(itertools.product(range(4), RATIO_CASES, (False, True), (False, True), (False, True), REACH_CASES))
    track = torch.tensor([RATIO_CASES[r][0] for _c, r, *_ in rows])
    cmd = torch.tensor([RATIO_CASES[r][1] for _c, r, *_ in rows])
    cls = torch.tensor([row[0] for row in rows])
    failed = torch.tensor([row[2] for row in rows])
    crossed = torch.tensor([row[3] for row in rows])
    crash = torch.tensor([row[4] for row in rows])
    r_end = torch.tensor([REACH_CASES[row[5]][0] for row in rows])
    r_haz = torch.full((len(rows),), R_HAZ)
    up, down = stm.promotion_site_loc(track, cmd, failed, crossed, cls, r_end, r_haz, UP, DOWN, MIN_CMD)
    held = 0
    for i, (c, r, f, cr, _cs, reach) in enumerate(rows):
        t, m = RATIO_CASES[r]
        want = _expected_loc(c, m >= MIN_CMD, t / m, f, cr, REACH_CASES[reach][1])
        assert (bool(up[i]), bool(down[i])) == want, (c, r, f, cr, reach)
        held += want == (False, False)
    assert not bool((up & down).any())
    assert held > 0
    # the dispatcher and the omni_exposure entry point give the same masks; rule None is the DESIGN table
    for fn in (stm.promotion_site_rule, ox.promotion_mask_site_rule):
        u2, d2 = fn("loc", track, cmd, failed, crossed, crash, cls, r_end, r_haz, UP, DOWN, MIN_CMD)
        assert torch.equal(up, u2) and torch.equal(down, d2)
        u3, d3 = fn(None, track, cmd, failed, crossed, crash, cls, None, None, UP, DOWN, MIN_CMD)
        u4, d4 = stm.promotion_site(track, cmd, failed, crossed, crash, cls, UP, DOWN, MIN_CMD)
        assert torch.equal(u3, u4) and torch.equal(d3, d4)


def test_loc_hold_rows_and_b2():
    """The PLAN_rev1 rows in one line each: B2 (a crash no longer votes) and B3loc's hold rows."""
    one = torch.tensor([1.0])

    def run(cls, *, track=0.9, failed=False, crossed=False, r_end=2.0, r_haz=2.33):
        u, d = stm.promotion_site_loc(torch.tensor([track]), one, torch.tensor([failed]), torch.tensor([crossed]),
                                      torch.tensor([cls]), torch.tensor([r_end]), torch.tensor([r_haz]),
                                      UP, DOWN, MIN_CMD)
        return [bool(u), bool(d)]

    B, C, V = stm.POLICY_BLOCKER, stm.POLICY_CROSS, stm.POLICY_VOID
    # B2: stopping promotes, a fall demotes; the crash flag is not even an input (it no longer votes)
    assert run(B, track=0.0) == [True, False] and run(B, track=0.0, failed=True) == [False, True]
    assert run(B, track=0.0, failed=True, crossed=True) == [False, True]
    for k in (C, V):
        assert run(k, crossed=True) == [True, False]                               # up unchanged
        assert run(k, crossed=False) == [False, False]                             # tracks, no crossing: hold
        assert run(k, track=0.1, crossed=False) == [False, False]                  # a low ratio alone: hold
        assert run(k, track=0.1, crossed=True) == [False, False]
        assert run(k, failed=True, r_end=0.9) == [False, False]                    # a fall away from it: hold
        assert run(k, failed=True, r_end=2.33 - 1.2) == [False, True]              # at the reach edge: votes
        assert run(k, failed=True, r_end=2.0) == [False, True]                     # a fall at the hazard: down
        assert run(k, failed=True, r_end=2.0, crossed=True) == [False, False]      # a fall after crossing: hold
        assert run(k, failed=True, r_haz=float("nan")) == [False, False]           # no hazard radius: never votes
    # LEGACY keeps the DESIGN row (any fall, or a low ratio, demotes)
    assert run(stm.POLICY_LEGACY, track=0.1) == [False, True]
    assert run(stm.POLICY_LEGACY, failed=True, r_end=0.0) == [False, True]


def test_loc_refusals():
    z = torch.zeros(2, dtype=torch.bool)
    r = torch.ones(2)
    with pytest.raises(ValueError, match="down_frac <= up_frac"):
        stm.promotion_site_loc(r, r, z, z, torch.zeros(2), r, r, 0.3, 0.5, 1.0)
    with pytest.raises(ValueError, match="r_haz shape"):
        stm.promotion_site_loc(r, r, z, z, torch.zeros(2), r, torch.ones(3), 0.7, 0.4, 1.0)
    with pytest.raises(ValueError, match="needs r_end and r_haz"):
        stm.promotion_site_rule("loc", r, r, z, z, z, torch.zeros(2), None, r, 0.7, 0.4, 1.0)
    with pytest.raises(ValueError, match="unknown site promotion rule"):
        stm.promotion_site_rule("window", r, r, z, z, z, torch.zeros(2), r, r, 0.7, 0.4, 1.0)
    assert stm.PROMOTE_RULES == (None, "loc") and stm.L_REACH_M == 1.2


def _replay_script_defs(name: str, defs: tuple[str, ...]) -> dict:
    """``defs`` (top-level functions / assignments) of a ``results/replan/scripts`` file, exec'd alone (the scripts
    import campaign modules and read eval rows at module scope)."""
    import ast

    src = (CAMP / "results/replan/scripts" / name).read_text()
    ns = {"math": math}
    for node in ast.parse(src).body:
        names = ([node.name] if isinstance(node, ast.FunctionDef) else
                 [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)])
        if set(names) & set(defs):
            exec(compile(ast.Module([node], []), name, "exec"), ns)  # noqa: S102
    return ns


def test_hazard_inner_radius_is_the_replays():
    """``hazard_inner_radius`` = ``promo_replay.r_haz`` bit for bit, and ``fstar_rules.KINDS``' level-0 ``r_haz``
    (probe C §1b: trench 2.33, ledges 1.7, straddle 2.43, snags 2.12, terraces 1.7, pits / rubble / ramps 2.0)."""
    pr = _replay_script_defs("promo_replay.py", ("r_haz",))
    fs = _replay_script_defs("fstar_rules.py", ("KINDS",))
    rng = np.random.default_rng(0)
    for kind in ("trench", "straddle", "pits", "rubble", "ramps", "ledge_down", "ledge_up", "terraces", "snags"):
        for R in (2.975, 3.275, 3.1 + 0.45 / 2, *rng.uniform(2.9, 3.8, 5)):
            assert stm.hazard_inner_radius(kind, float(R)) == pr["r_haz"](kind, 0.5, float(R)), (kind, R)
        R0, rh0 = fs["KINDS"][kind]
        assert stm.hazard_inner_radius(kind, R0) == pytest.approx(rh0, abs=1e-12), kind
    for kind in ("flat", "field_sparse", "chests", "walls"):
        assert math.isnan(stm.hazard_inner_radius(kind, 3.0))
    t = torch.tensor([2.975, float("nan")], dtype=torch.float64)
    assert torch.equal(stm.hazard_inner_radius("pits", t), torch.full_like(t, 2.0))
    assert stm.hazard_inner_radius("trench", t)[0].item() == stm.hazard_inner_radius("trench", 2.975)


def test_hazard_inner_radius_table():
    kinds = tuple(sr.SITE_KINDS)
    k = {name: i for i, name in enumerate(kinds)}
    tile_kind = torch.tensor([[k["trench"], k["pits"], k["walls"], -1]], dtype=torch.int8)
    cross = torch.tensor([[3.0, 4.1, float("nan"), float("nan")]])
    tab = stm.hazard_inner_radius_table(tile_kind, cross, kinds)
    assert tab.dtype == torch.float32 and tab.shape == (1, 4)
    assert tab[0, 0].item() == pytest.approx(2.3) and tab[0, 1].item() == 2.0
    assert math.isnan(tab[0, 2].item()) and math.isnan(tab[0, 3].item())
    assert torch.allclose(ox.site_hazard_inner_r_table(tile_kind, cross, kinds), tab, rtol=0, atol=0, equal_nan=True)


# ============================================================================ slack geometry (§7.4)
def test_envelope_radius_is_the_ellipse():
    phi = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4])
    r = stm.envelope_radius(phi, 0.8, 1.2)
    assert r[:4].tolist() == pytest.approx([0.8, 1.2, 0.8, 1.2])
    assert float(r[4]) == pytest.approx(1.0 / math.sqrt(0.5 / 0.64 + 0.5 / 1.44))


def test_probe_points_body_frame_ladder():
    pts, active = stm.blocked_probe_points(torch.zeros(1, 2), torch.zeros(1), torch.tensor([[0.5, 0.0]]))
    assert pts.shape == (1, 18, 2) and active.tolist() == [True]
    x = sorted({round(float(v), 6) for v in pts[0, :, 0]})
    assert x == pytest.approx([stm.ENVELOPE_AX_M + 0.1 * k for k in range(1, 7)])
    assert sorted({round(float(v), 6) for v in pts[0, :, 1]}) == pytest.approx([-0.4, 0.0, 0.4])
    # lateral command: along body +y, the y semi-axis
    pts, _ = stm.blocked_probe_points(torch.zeros(1, 2), torch.zeros(1), torch.tensor([[0.0, 0.3]]))
    assert float(pts[0, :, 1].min()) == pytest.approx(stm.ENVELOPE_AY_M + 0.1)
    assert float(pts[0, :, 1].max()) == pytest.approx(stm.ENVELOPE_AY_M + 0.6)


def test_probe_points_rotate_with_heading_and_translate():
    root = torch.tensor([[3.0, -2.0]])
    pts, _ = stm.blocked_probe_points(root, torch.tensor([math.pi / 2]), torch.tensor([[1.0, 0.0]]))
    # body +x = world +y at heading pi/2
    assert float(pts[0, :, 1].min() - root[0, 1]) == pytest.approx(stm.ENVELOPE_AX_M + 0.1, abs=1e-6)
    assert float((pts[0, :, 0] - root[0, 0]).abs().max()) == pytest.approx(0.4, abs=1e-6)


def test_probe_points_inactive_below_min_speed():
    _pts, active = stm.blocked_probe_points(torch.zeros(3, 2), torch.zeros(3),
                                            torch.tensor([[0.0, 0.0], [0.049, 0.0], [0.03, 0.04]]))
    assert active.tolist() == [False, False, True]          # |(0.03, 0.04)| = 0.05 is active (>=)
    assert torch.isfinite(_pts).all()


def _raster_with(kind_px: dict, level=None, surface0=None) -> sr.SiteLayers:
    kind = np.zeros(TILE_PX, np.int8)
    for (ix, iy), k in kind_px.items():
        kind[ix, iy] = k
    lv = np.zeros(TILE_PX, np.float32) if level is None else level
    s0 = np.zeros(TILE_PX, np.float32) if surface0 is None else surface0
    return sr.make_test_layers(kind[None, None], lv[None, None], s0[None, None], FRAME)


def _lookup(layers, layer, x, y, off):
    centre = torch.zeros(x.shape[0], 2)
    rc = torch.zeros(x.shape[0], dtype=torch.long)
    return sr.layer_under(layer, x, y, centre, rc, rc, layers.frame, off)


def _px(x: float, y: float) -> tuple[int, int]:
    """Tile-centre-relative metres -> pixel of the single tile centred at the origin."""
    return int(round((x + SIZE[0] / 2) / HS)), int(round((y + SIZE[1] / 2) / HS))


def test_blocked_hit_and_miss_on_a_raster():
    # a wall cell 0.35 m beyond the envelope (inside the 0.1..0.6 m ladder) and one 1 m beyond the lateral envelope
    ax, ay = stm.ENVELOPE_AX_M, stm.ENVELOPE_AY_M
    layers = _raster_with({_px(ax + 0.35, 0.0): sr.KIND_BLOCKER_WALL, _px(0.0, ay + 1.0): sr.KIND_BLOCKER_CHEST})
    root = torch.zeros(4, 2)
    head = torch.zeros(4)
    cmd = torch.tensor([[0.5, 0.0], [-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
    pts, active = stm.blocked_probe_points(root, head, cmd)
    kinds = _lookup(layers, layers.kind, pts[..., 0], pts[..., 1], sr.KIND_GROUND)
    blocked = stm.blocked_from_kinds(kinds, active)
    assert blocked.tolist() == [True, False, False, True]
    # beyond the ladder (envelope + 0.6 m + a pixel) it does not see the wall
    far = _raster_with({_px(ax + 0.6 + 0.16, 0.0): sr.KIND_BLOCKER_WALL})
    kinds = _lookup(far, far.kind, pts[..., 0], pts[..., 1], sr.KIND_GROUND)
    assert not bool(stm.blocked_from_kinds(kinds, active).any())


# ============================================================================ corridor slack (PLAN_rev1 B1, GB)
PROBE_SLACK_JSON = CAMP / "results/replan/probe_slack.json"


def test_corridor_constants_are_probe_s_gb():
    assert stm.CORRIDOR_DILATE_M == 0.16 and stm.CORRIDOR_LEAD_M == 0.5
    assert (stm.CORRIDOR_HALFW_M, stm.CORRIDOR_HALFW_GA_M, stm.CORRIDOR_PITCH_M) == (1.4, 1.2, 0.08)
    assert (stm.CORRIDOR_N_ALONG, stm.CORRIDOR_N_ACROSS) == (26, 36)
    assert stm.LATCH_RADIUS_M == pytest.approx(1.96, abs=0.005)
    assert stm.YAW_RADIUS_M == pytest.approx(1.61, abs=0.005)
    assert (stm.YAW_MIN_RATE, stm.BLOCKED_MIN_SPEED, stm.BLOCKER_DIST_CLIP_M) == (0.05, 0.05, 2.5)
    assert stm.BLOCKER_FIELD_MAX_PX * 0.08 >= stm.BLOCKER_DIST_CLIP_M
    if not PROBE_SLACK_JSON.is_file():
        pytest.skip("probe_slack.json not on this machine")
    import json

    d = json.loads(PROBE_SLACK_JSON.read_text())
    assert (stm.KNEE_AX_M, stm.KNEE_AY_M, stm.KNEE_R_M) == (d["knee"]["kx"], d["knee"]["ky"], d["knee"]["kr"])
    gb = d["variants"]["GB_w1.4_lead0.5"]
    assert (stm.LATCH_RADIUS_M, stm.YAW_RADIUS_M) == (gb["R_rel"], gb["R_yaw"])
    assert d["consts"]["DIL"] == stm.CORRIDOR_DILATE_M and d["consts"]["grid"] == stm.CORRIDOR_PITCH_M


def _probe_corridor_local(cmd_xy: np.ndarray, w: float, lead: float) -> np.ndarray:
    """``probe_slack.corridor_local`` (fixed half-width), restated in numpy as the reference."""
    kx, ky, dil = stm.KNEE_AX_M, stm.KNEE_AY_M, 0.16
    sp = np.linalg.norm(cmd_xy, axis=1)
    c = np.where(sp[:, None] > 1e-9, cmd_xy / np.maximum(sp, 1e-9)[:, None], np.array([1.0, 0.0]))
    nrm = np.stack([-c[:, 1], c[:, 0]], -1)
    phi = np.arctan2(c[:, 1], c[:, 0])
    a0 = 0.3556 * np.abs(c[:, 0]) + 0.6096 * np.abs(c[:, 1])
    a1 = 1.0 / np.sqrt(np.cos(phi) ** 2 / kx ** 2 + np.sin(phi) ** 2 / ky ** 2) + dil + lead
    na = int(math.ceil((ky + dil + 0.9 - 0.3556) / 0.08)) + 1
    nb = int(math.ceil(2 * max(1.4, ky + dil) / 0.08)) + 1
    u, vv = np.meshgrid(np.linspace(0.0, 1.0, na), np.linspace(-1.0, 1.0, nb), indexing="ij")
    u, vv = u.reshape(-1), vv.reshape(-1)
    a = a0[:, None] + u[None] * (a1 - a0)[:, None]
    b = vv[None] * np.full_like(phi, w)[:, None]
    return a[..., None] * c[:, None, :] + b[..., None] * nrm[:, None, :]


@pytest.mark.parametrize("halfw", [1.4, 1.2])
def test_corridor_points_reproduce_probe_s(halfw):
    g = np.random.default_rng(3)
    cmd = np.concatenate([g.normal(0.0, 0.3, (40, 2)), [[0.0, 0.0], [1e-10, 0.0], [0.3, 0.0], [0.0, -0.3]]])
    pts, active = stm.corridor_points(torch.as_tensor(cmd), halfw=halfw)
    ref = _probe_corridor_local(cmd, halfw, 0.5)
    assert pts.dtype == torch.float64 and pts.shape == ref.shape == (44, 26 * 36, 2)
    assert np.allclose(pts.numpy(), ref, rtol=0.0, atol=1e-12)
    assert active.tolist() == (np.linalg.norm(cmd, axis=1) >= 0.05).tolist()


def test_corridor_points_span_chassis_edge_to_knee_plus_lead():
    pts, active = stm.corridor_points(torch.tensor([[0.3, 0.0], [0.0, -0.2], [0.04, 0.0]]))
    assert active.tolist() == [True, True, False]
    fwd = pts[0]
    assert float(fwd[:, 0].min()) == pytest.approx(0.3556) and float(fwd[:, 0].max()) == pytest.approx(
        stm.KNEE_AX_M + 0.66, abs=1e-6)
    assert float(fwd[:, 1].abs().max()) == pytest.approx(1.4)
    lat = pts[1]                                    # body -y: along = -y, across = x
    assert float(-lat[:, 1].min()) == pytest.approx(stm.KNEE_AY_M + 0.66, abs=1e-6)
    assert float(-lat[:, 1].max()) == pytest.approx(0.6096, abs=1e-6)
    assert float(lat[:, 0].abs().max()) == pytest.approx(1.4, abs=1e-6)
    # pitch <= 0.08 m both ways
    assert (stm.KNEE_AY_M + 0.66 - 0.6096) / (stm.CORRIDOR_N_ALONG - 1) <= 0.08
    assert 2.8 / (stm.CORRIDOR_N_ACROSS - 1) <= 0.08


@pytest.mark.parametrize("radius", [stm.YAW_RADIUS_M, stm.LATCH_RADIUS_M, 2.45])
def test_disc_points_are_probe_s_lattice(radius):
    r = np.arange(-radius, radius + 1e-9, 0.08)
    xx, yy = np.meshgrid(r, r, indexing="ij")
    m = np.hypot(xx, yy) <= radius
    ref = np.stack([xx[m], yy[m]], -1)
    got = stm.disc_points(radius, dtype=torch.float64)
    assert np.array_equal(got.numpy(), ref)
    assert stm.disc_points(radius).dtype == torch.float32


def _site_kind(cells: dict) -> sr.SiteLayers:
    """A one-tile raster with blocker kinds at tile-centre-relative metres ``{(x, y): kind}``."""
    return _raster_with({_px(x, y): k for (x, y), k in cells.items()})


def _flags(layers, root, heading, cmd, **kw):
    def kind_at(x, y):
        return _lookup_nd(layers, x, y)
    return stm.corridor_flags(kind_at, torch.as_tensor(root, dtype=torch.float32),
                              torch.as_tensor(heading, dtype=torch.float32),
                              torch.as_tensor(cmd, dtype=torch.float32), **kw)


def _lookup_nd(layers, x, y):
    n = x.shape[0]
    centre = torch.zeros(n, 2)
    rc = torch.zeros(n, dtype=torch.long)
    return sr.layer_under(layers.kind, x, y, centre, rc, rc, layers.frame, sr.KIND_GROUND)


def test_corridor_truth_table():
    """Planar raw hit: ahead inside the reach, at |b| 1.3 (GB yes, GA no), beyond the reach, behind, slow, kind."""
    reach = stm.KNEE_AX_M + 0.66                                       # forward a_max, 1.36 m
    cases = [  # (cell xy, kind, cmd, halfw, expected raw)
        ((reach - 0.1, 0.0), sr.KIND_BLOCKER_WALL, (0.3, 0.0, 0.0), 1.4, True),
        ((0.5, 0.0), sr.KIND_BLOCKER_CHEST, (0.3, 0.0, 0.0), 1.4, True),            # at the chassis edge
        ((reach + 0.2, 0.0), sr.KIND_BLOCKER_WALL, (0.3, 0.0, 0.0), 1.4, False),    # beyond the lead
        ((1.0, 1.3), sr.KIND_BLOCKER_WALL, (0.3, 0.0, 0.0), 1.4, True),             # GB's half-width ...
        ((1.0, 1.3), sr.KIND_BLOCKER_WALL, (0.3, 0.0, 0.0), 1.2, False),            # ... not GA's
        ((-1.0, 0.0), sr.KIND_BLOCKER_WALL, (0.3, 0.0, 0.0), 1.4, False),           # behind
        ((1.0, 0.0), sr.KIND_BLOCKER_WALL, (0.04, 0.0, 0.0), 1.4, False),           # below 0.05 m/s
        ((1.0, 0.0), sr.KIND_STRADDLE, (0.3, 0.0, 0.0), 1.4, False),                # tall, not a blocker
        ((1.0, 0.0), sr.KIND_FIELD_BLOCK, (0.3, 0.0, 0.0), 1.4, False),
        ((0.0, -1.7), sr.KIND_BLOCKER_CHEST, (0.0, -0.2, 0.0), 1.4, True),          # lateral reach 1.89 m
        ((0.0, -2.0), sr.KIND_BLOCKER_CHEST, (0.0, -0.2, 0.0), 1.4, False),
    ]
    for cell, kind, cmd, halfw, want in cases:
        layers = _site_kind({cell: kind})
        raw, active, _yaw = _flags(layers, [[0.0, 0.0]], [0.0], [cmd], halfw=halfw)
        assert bool(raw[0]) is want, (cell, kind, cmd, halfw)
        assert bool(active[0]) is (math.hypot(*cmd[:2]) >= 0.05)
    # heading: body +x is world +y at pi/2
    layers = _site_kind({(0.0, 1.0): sr.KIND_BLOCKER_WALL})
    raw, _a, _y = _flags(layers, [[0.0, 0.0], [0.0, 0.0]], [math.pi / 2, 0.0], [[0.3, 0, 0], [0.3, 0, 0]])
    assert raw.tolist() == [True, False]


def test_yaw_truth_table():
    for dist, wz, want in [(1.5, 0.3, True), (1.5, -0.3, True), (1.5, 0.04, False), (1.75, 0.3, False),
                           (0.9, 0.05, True)]:
        layers = _site_kind({(0.0, -dist): sr.KIND_BLOCKER_CHEST})   # beside, any direction
        _raw, _a, yaw = _flags(layers, [[0.0, 0.0]], [0.3], [[0.0, 0.0, wz]])
        assert bool(yaw[0]) is want, (dist, wz)
    assert stm.yaw_from_kinds(torch.tensor([[0, 7], [8, 0], [0, 6]]), torch.tensor([0.1, -0.05, 0.3])).tolist() == [
        True, True, False]


def test_latch_update_truth_table():
    for prev, raw, active, reach, new in itertools.product((False, True), repeat=5):
        got = stm.latch_update(*(torch.tensor([v]) for v in (prev, raw, active, reach, new)))
        assert bool(got[0]) is (raw or (prev and active and reach and not new)), (prev, raw, active, reach, new)


def _probe_latch(raw, active, seg, inreach):
    """``probe_slack.latch``, verbatim."""
    out = np.zeros_like(raw)
    prev = False
    for t in range(len(raw)):
        cont = prev and active[t] and inreach[t] and t > 0 and seg[t] == seg[t - 1]
        prev = bool(raw[t] or cont)
        out[t] = prev
    return out


def test_latch_sequence_is_probe_s_latch():
    g = np.random.default_rng(7)
    for _ in range(20):
        n = 200
        raw = g.random(n) < 0.08
        active = g.random(n) < 0.9
        inreach = g.random(n) < 0.85
        seg = np.cumsum(g.random(n) < 0.03)
        got = stm.latch_sequence(torch.as_tensor(raw), torch.as_tensor(active), torch.as_tensor(inreach),
                                 stm.hold_starts(torch.as_tensor(seg)))
        assert got.numpy().tolist() == _probe_latch(raw, active, seg, inreach).tolist()
    assert stm.hold_starts(torch.tensor([3, 3, 4, 4, 4, 1])).tolist() == [True, False, True, False, False, True]


def test_effective_command_corridor_zeroes_only_the_blocked_columns():
    cmd = torch.tensor([[0.3, 0.1, 0.2, 7.0], [0.3, 0.1, 0.2, 7.0], [0.3, 0.1, 0.2, 7.0], [0.3, 0.1, 0.2, 7.0]])
    out = stm.effective_command_corridor(cmd, torch.tensor([True, False, True, False]),
                                         torch.tensor([False, True, True, False]))
    want = cmd.clone()
    want[0, :2] = 0.0
    want[1, 2] = 0.0
    want[2, :3] = 0.0
    assert torch.equal(out, want)


def _brute_distance(kind: np.ndarray, hs: float, max_px: int) -> np.ndarray:
    blk = np.argwhere(np.isin(kind, (7, 8)))
    out = np.full(kind.shape, np.inf)
    if blk.size == 0:
        return out
    ii, jj = np.indices(kind.shape)
    for bi, bj in blk:
        out = np.minimum(out, np.hypot(ii - bi, jj - bj))
    return np.where(out <= max_px, out * hs, np.inf)


def test_blocker_distance_field_is_exact_and_points_at_the_cell():
    g = np.random.default_rng(11)
    for trial in range(4):
        kind = np.zeros((60, 75), np.int8)
        for _ in range(4):
            i, j = g.integers(0, 60), g.integers(0, 75)
            kind[i:i + g.integers(1, 5), j:j + g.integers(1, 9)] = g.choice([7, 8, 6])
        dist, ox, oy = stm.blocker_distance_field(torch.as_tensor(kind), 0.08, max_px=12)
        ref = _brute_distance(kind, 0.08, 12)
        fin = np.isfinite(ref)
        assert np.array_equal(np.isfinite(dist.numpy()), fin)
        assert np.allclose(dist.numpy()[fin], ref[fin], rtol=0.0, atol=1e-6)
        ii, jj = np.nonzero(fin)
        ti, tj = ii + ox.numpy()[fin], jj + oy.numpy()[fin]
        assert np.isin(kind[ti, tj], (7, 8)).all()
        assert (ox.numpy()[~fin] == 0).all() and (oy.numpy()[~fin] == 0).all()
    empty = stm.blocker_distance_field(torch.zeros(5, 6, dtype=torch.int8), 0.08)[0]
    assert torch.isinf(empty).all()


def test_points_at_blocker_and_cross_track():
    to = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    cmd = torch.tensor([[0.3, 0.0], [-0.3, 0.0], [0.3, 0.0], [0.3, 0.0]])
    head = torch.tensor([0.0, 0.0, math.pi / 2, 0.0])
    assert stm.points_at_blocker(cmd, head, to).tolist() == [True, False, True, False]
    v = torch.tensor([[0.2, 0.1], [0.2, 0.1], [0.0, 0.0]])
    c = torch.tensor([[0.3, 0.0], [0.0, 0.3], [0.01, 0.0]])
    assert stm.cross_track_speed(v, c).tolist() == pytest.approx([0.1, -0.2, 0.0])


# ============================================================================ feet (§7.4)
def test_sole_points_layout():
    p = stm.sole_points(torch.tensor([[[1.0, 2.0]]]), torch.tensor([0.0]))
    assert p.shape == (1, 1, 9, 2)
    assert p[0, 0, 0].tolist() == [1.0, 2.0]
    d = torch.linalg.norm(p[0, 0, 1:] - p[0, 0, 0], dim=-1)
    assert d.tolist() == pytest.approx([0.04] * 8, abs=1e-6)
    assert p[0, 0, 1].tolist() == pytest.approx([1.04, 2.0])   # ring starts at the heading


def test_void_fraction_interior_rim_and_legit_kinds():
    pit = np.zeros(TILE_PX, np.int8)
    ix0, iy0 = _px(1.0, 0.0)
    pit[ix0:ix0 + 6, iy0 - 3:iy0 + 4] = sr.KIND_PIT                 # x in [1.0, 1.4] m
    lay = sr.make_test_layers(pit[None, None], np.zeros((1, 1, *TILE_PX), np.float32),
                              np.zeros((1, 1, *TILE_PX), np.float32), FRAME)
    feet = torch.tensor([[[1.2, 0.0], [1.0, 0.0], [0.0, 0.0]]])        # interior, rim, ground
    pts = stm.sole_points(feet, torch.zeros(1))
    kinds = _lookup(lay, lay.kind, pts[..., 0], pts[..., 1], sr.KIND_GROUND)
    v = stm.void_fraction(kinds)[0]
    assert float(v[0]) == 1.0
    assert 0.0 < float(v[1]) < 1.0                                  # the rim's overhang share
    assert float(v[2]) == 0.0
    for k in (sr.KIND_LEDGE, sr.KIND_TERRACE, sr.KIND_RUBBLE, sr.KIND_FIELD_PIT, sr.KIND_RAMP, sr.KIND_GROUND):
        assert float(stm.void_fraction(torch.full((1, 1, 9), k, dtype=torch.int8))) == 0.0
    assert float(stm.void_fraction(torch.full((1, 1, 9), sr.KIND_TRENCH, dtype=torch.int8))) == 1.0


def _quantised(units: np.ndarray) -> torch.Tensor:
    """``site_raster``'s float32 metres of int16 units (cast, times vs)."""
    return torch.from_numpy(units.astype(np.float32)) * VS


def test_near_edge_fires_on_a_5cm_step_not_on_ramps_or_4p5cm():
    step = _quantised(np.array([[[0, 0, 10, 0, 0]]], np.int16))        # 10 units = 5 cm
    assert stm.near_edge(step).tolist() == [[True]]
    sub = _quantised(np.array([[[0, 0, 9, 0, 0]]], np.int16))          # 4.5 cm
    assert stm.near_edge(sub).tolist() == [[False]]
    # a 20 deg ramp: 0.05 m * tan(20 deg) = 1.8 cm per 5 cm each way -> 3.6 cm span, quantised
    rise = round(0.05 * math.tan(math.radians(20.0)) / VS)
    ramp = _quantised(np.array([[[0, rise, -rise, 0, 0]]], np.int16))
    assert stm.near_edge(ramp).tolist() == [[False]]


def test_edge_points_world_axes():
    p = stm.edge_points(torch.tensor([[[0.0, 0.0]]]))
    assert p[0, 0].reshape(-1).tolist() == pytest.approx([0, 0, 0.05, 0, -0.05, 0, 0, 0.05, 0, -0.05])


# ============================================================================ blockers (§7.5)
def test_chassis_points_corners_and_rotation():
    p = stm.chassis_points(torch.tensor([[1.0, 1.0]]), torch.tensor([0.0]))
    assert p.shape == (1, 9, 2)
    assert p[0, 0].tolist() == [1.0, 1.0]
    hx, hy = 0.5 * stm.CHASSIS_SIZE_M[0], 0.5 * stm.CHASSIS_SIZE_M[1]
    assert p[0, 1].tolist() == pytest.approx([1 + hx, 1 + hy])
    q = stm.chassis_points(torch.tensor([[0.0, 0.0]]), torch.tensor([math.pi / 2]))
    assert q[0, 5].tolist() == pytest.approx([0.0, hx], abs=1e-6)   # body +x mid-edge -> world +y


def test_blocker_mask_dilated_square_2px():
    k = torch.zeros(9, 9, dtype=torch.int8)
    k[4, 4] = sr.KIND_BLOCKER_CHEST
    m = stm.blocker_mask_dilated(k, 2)
    assert int(m.sum()) == 25 and bool(m[2:7, 2:7].all())
    assert torch.equal(stm.blocker_mask_dilated(k, 0), k == sr.KIND_BLOCKER_CHEST)
    # a numpy int8 dump raster (W4's attribution call)
    m2 = stm.blocker_mask_dilated(torch.as_tensor(k.numpy()), px=stm.BLOCKER_DILATE_PX)
    assert torch.equal(m, m2)
    # non-blocker kinds never count
    assert not bool(stm.blocker_mask_dilated(torch.full((5, 5), sr.KIND_SNAG, dtype=torch.int8)).any())


def test_blocker_contact_horizontal_and_near_only():
    f = torch.tensor([[60.0, 60.0, 10.0]])
    near = torch.tensor([[True, False, True]])
    assert stm.blocker_contact(f, near, 50.0).tolist() == [[True, False, False]]


def test_impact_threshold_strict():
    w = torch.tensor([[1.0, 0.0], [0.0, 1.5], [1.2, 0.9]])
    assert stm.impact(w, 1.5).tolist() == [False, False, False]
    assert stm.impact(w, 1.49).tolist() == [False, True, True]


# ============================================================================ envelope vs site_reach (§1.1)
def test_envelope_literals_from_site_reach():
    """``ENVELOPE_*_M = toe_envelope + 0.25`` (literals from ``fk_reach.json``), recomputed from ``site_reach``."""
    reach = _load_standalone("_t_stm_site_reach", OMNI_MDP / "site_reach.py")
    try:
        limits = reach.reach_limits()
    except NotImplementedError:
        assert (stm.ENVELOPE_AX_M, stm.ENVELOPE_AY_M) == (0.80, 1.20)
        pytest.skip("site_reach.reach_limits (W1) not landed: the envelope keeps its 0.80 / 1.20 placeholders")
    ax, ay = limits["toe_envelope"]
    if not (CAMP / "fk_reach.json").is_file():
        pytest.skip("CAMP/fk_reach.json not written yet: the literals are rewritten from it")
    assert stm.ENVELOPE_AX_M == pytest.approx(ax + stm.ENVELOPE_SWING_MARGIN_M, abs=1e-3)
    assert stm.ENVELOPE_AY_M == pytest.approx(ay + stm.ENVELOPE_SWING_MARGIN_M, abs=1e-3)
