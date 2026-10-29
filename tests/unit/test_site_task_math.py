# SPDX-License-Identifier: BSD-3-Clause
"""``crab_hex_omni_task/mdp/site_task_math.py`` -- the pure math of the site curriculum, rewards and terminations
(site teacher DESIGN §7.2, §7.4, §7.5). CPU only: the module is path-loaded standalone (as W4's tools load it) and
``site_raster`` is loaded under its real dotted name with stub parent packages (``test_site_raster.py``'s loader).

Pinned here:

* the kind / policy literals equal ``site_raster``'s (this file loads standalone, so it restates them);
* :func:`crossed` (NaN = never crossed) and the §7.2 truth table over every class x failed x crossed x crash x
  active x ratio band, with disjoint masks, plus the ``down <= up`` refusal;
* the slack probe geometry: the envelope ellipse, the probe ladder in the body frame, rotation by heading, hit /
  miss on a kind raster, below-min-speed inactivity;
* the sole test (interior 1, rim partial, ledge / terrace / rubble / field pit 0), the 5 cm edge test (a 5 cm step
  fires through the int16 x vs float32 quantisation, a 20 deg ramp and a 4.5 cm step never do);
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
