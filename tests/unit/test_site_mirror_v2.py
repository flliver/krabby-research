"""The omni mirror over observation layout v2 (site teacher DESIGN §4.7, §10.2).

``build_mirrors`` dispatches on the obs term's ``params["obs_layout"]`` BEFORE ``_fwd._resolve_layout`` (which cannot
parse 1924 with a 713-ray scanner) and returns two ``OmniMirrorV2`` maps. Checked here: the dispatch never reaches
``_resolve_layout``; both maps are involutions (``perm[perm] = id``, ``sign * sign[perm] = 1``) and commute
(``M_x M_y = M_y M_x``); the scan permutation is the reflected grid positions; the foot-patch, reserved and history
maps are the DESIGN's; the per-step / priv maps are the shipped v1 mirror's own; the four-image entry point runs on
a 1924-wide batch. The v1 path is pinned by ``test_crab_hex_omni_mirror.py`` (unchanged).

Pure torch + numpy, modules by file path under private names.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
OMNI_MIRROR_PY = TASKS / "crab_hex_omni_task/mdp/crab_hex_omni_mirror.py"
OBS_LAYOUT_PY = TASKS / "crab_hex_omni_task/config/crab_hex/obs_layout.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


omni = _load(OMNI_MIRROR_PY, "crab_hex_omni_mirror__site_v2_test")
ol = omni._ol
assert Path(ol.__file__).resolve() == OBS_LAYOUT_PY.resolve()

LEGS = ["FL", "FR", "ML", "MR", "RL", "RR"]
JOINT_TYPES = ["_Body_CamShaft_RevoluteJoint", "_Body_Hip_RevoluteJoint", "_Hip_Femur_RevoluteJoint",
               "_Femur_Tibia_RevoluteJoint"]
JOINT_NAMES = [leg + jt for jt in JOINT_TYPES for leg in LEGS]
ACTION_NAMES = [leg + jt for jt in ("_Body_CamShaft_RevoluteJoint", "_Hip_Femur_RevoluteJoint",
                                    "_Femur_Tibia_RevoluteJoint") for leg in LEGS]
#: sensor body order deliberately NOT the FEET order: the contact proxy keeps its sensor order (DESIGN §4.2)
CONTACT_NAMES = [leg + "_Footpad" for leg in ("RR", "FL", "ML", "FR", "RL", "MR")]
W = 1924


class _Pattern:
    def __init__(self, layout):
        p = ol.SCAN[layout]
        self.size = list(p["size"])
        self.resolution = p["resolution"]
        self.ordering = "xy"


class _Scene:
    def __init__(self, layout):
        scanner = types.SimpleNamespace(cfg=types.SimpleNamespace(pattern_cfg=_Pattern(layout)))
        contacts = types.SimpleNamespace(body_names=CONTACT_NAMES + ["body"])   # filtered to *_Footpad
        self.sensors = {"contact_forces": contacts, "height_scanner": scanner}

    def __getitem__(self, key):
        assert key == "robot"
        return types.SimpleNamespace(joint_names=JOINT_NAMES)


class _Env:
    """The live env the mirror resolves names, the scanner grid and the obs params from."""

    device = "cpu"

    def __init__(self, layout="v2", *, params_layout=None, extra=None):
        params = {"history_length": 10, "facing_obs_clip": 0.6, "facing_obs_encoding": "raw"}
        if (params_layout or layout) == "v2":
            params["obs_layout"] = "v2"
        params.update(extra or {})
        term = types.SimpleNamespace(params=params)
        self.cfg = types.SimpleNamespace(observations=types.SimpleNamespace(
            policy=types.SimpleNamespace(extreme_parkour_observations=term)))
        self.scene = _Scene(layout)
        action = types.SimpleNamespace(_joint_names=ACTION_NAMES)
        self.action_manager = types.SimpleNamespace(get_term=lambda name: action)


@pytest.fixture()
def v2(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("_resolve_layout must not run under layout v2")

    monkeypatch.setattr(omni._fwd, "_resolve_layout", _boom)
    return omni.build_mirrors(_Env("v2"), W)


def _perm(m):
    return m.obs_perm.tolist()


# ------------------------------------------------------------------------------------------- dispatch
def test_v2_dispatches_before_resolve_layout_and_exposes_the_mirror_attributes(v2):
    lr, fa = v2
    for m in (lr, fa):
        assert isinstance(m, omni.OmniMirrorV2)
        assert m.obs_dim == W and m.n_prop == 89
        assert tuple(m.obs_perm.shape) == (W,) and tuple(m.obs_sign.shape) == (W,)
        assert m.obs_perm.dtype == torch.long and m.obs_sign.dtype == torch.float32
        assert tuple(m.act_perm.shape) == (18,) and tuple(m.act_sign.shape) == (18,)
        with pytest.raises(ValueError, match="obs dim"):
            m.mirror_obs(torch.zeros(2, 1149))


def test_v1_scanner_under_v2_param_is_refused():
    with pytest.raises(ValueError, match="v2 scan grid"):
        omni.build_mirrors(_Env("v1", params_layout="v2"), W)


def test_v2_refuses_head_extensions():
    with pytest.raises(ValueError, match="v2 refuses"):
        omni.build_mirrors(_Env("v2", extra={"stand_obs": True}), W)


def test_v1_param_absent_still_takes_resolve_layout(monkeypatch):
    called = []
    real = omni._fwd._resolve_layout
    monkeypatch.setattr(omni._fwd, "_resolve_layout", lambda *a, **k: called.append(1) or real(*a, **k))
    lr, fa = omni.build_mirrors(_Env("v1"), 1149)
    assert called == [1] and isinstance(lr, omni._fwd.CrabHexMirror) and lr.obs_dim == 1149


# ------------------------------------------------------------------------------------------- group laws
@pytest.mark.parametrize("plane", [0, 1])
def test_each_plane_is_an_involution(v2, plane):
    m = v2[plane]
    perm, sign = m.obs_perm, m.obs_sign
    assert sorted(perm.tolist()) == list(range(W))
    assert torch.equal(perm[perm], torch.arange(W))
    assert torch.equal(sign * sign[perm], torch.ones(W))
    x = torch.randn(4, W)
    assert torch.equal(m.mirror_obs(m.mirror_obs(x)), x)
    a = torch.randn(4, 18)
    assert torch.equal(m.mirror_actions(m.mirror_actions(a)), a)


def test_the_two_planes_commute(v2):
    lr, fa = v2
    x = torch.randn(8, W)
    assert torch.equal(fa.mirror_obs(lr.mirror_obs(x)), lr.mirror_obs(fa.mirror_obs(x)))
    a = torch.randn(8, 18)
    assert torch.equal(fa.mirror_actions(lr.mirror_actions(a)), lr.mirror_actions(fa.mirror_actions(a)))


# ------------------------------------------------------------------------------------------- the blocks
@pytest.mark.parametrize("plane,flip", [(0, np.array([1.0, -1.0])), (1, np.array([-1.0, 1.0]))])
def test_scan_perm_is_the_reflected_grid(v2, plane, flip):
    m = v2[plane]
    s = ol.block_slices("v2")["scan"]
    pts = ol.scan_grid_points("v2")
    local = [p - s.start for p in _perm(m)[s]]
    assert np.allclose(pts[local], pts * flip, atol=1e-9)
    assert torch.equal(m.obs_sign[s], torch.ones(713))


@pytest.mark.parametrize("plane", [0, 1])
def test_foot_patch_map(v2, plane):
    m = v2[plane]
    swap = omni.LEG_SWAP_LR if plane == 0 else omni.LEG_SWAP_FA
    p0 = 802
    perm = _perm(m)
    for f, leg in enumerate(ol.FEET):
        g = ol.FEET.index(swap[leg])
        for i in range(5):
            for j in range(5):
                si, sj = (i, 4 - j) if plane == 0 else (4 - i, j)
                assert perm[p0 + 25 * f + 5 * i + j] == p0 + 25 * g + 5 * si + sj
    assert torch.equal(m.obs_sign[802:952], torch.ones(150))
    # geometrically: the source offset is the reflected offset, of the partner foot
    off = ol.patch_offsets()
    flip = np.array([1.0, -1.0]) if plane == 0 else np.array([-1.0, 1.0])
    for k in range(25):
        src = perm[p0 + k] - p0
        assert np.allclose(off[src % 25], off[k] * flip)


@pytest.mark.parametrize("plane", [0, 1])
def test_reserved_map(v2, plane):
    m = v2[plane]
    swap = omni.LEG_SWAP_LR if plane == 0 else omni.LEG_SWAP_FA
    foot_perm = [ol.FEET.index(swap[leg]) for leg in ol.FEET]
    perm = _perm(m)
    r0 = 1014
    assert [perm[r0 + k] - r0 for k in range(6)] == foot_perm                      # mu_eff
    assert perm[r0 + 6] == r0 + 6 and perm[r0 + 7] == r0 + 7                       # payload, delay
    assert [perm[r0 + 8 + k] - (r0 + 8) for k in range(6)] == foot_perm            # soil sinkage
    assert [perm[r0 + 14 + k] - (r0 + 14) for k in range(6)] == foot_perm          # soil stiffness
    assert torch.equal(m.obs_sign[1014:1034], torch.ones(20))
    if plane == 0:
        assert foot_perm == [1, 0, 3, 2, 5, 4]
    else:
        assert foot_perm == [4, 5, 2, 3, 0, 1]


def test_step_priv_and_history_maps_are_the_shipped_v1_rules():
    v1 = omni.build_mirrors(_Env("v1"), 1149)
    v2 = omni.build_mirrors(_Env("v2"), W)
    for m1, m2 in zip(v1, v2):
        p1, p2 = _perm(m1), _perm(m2)
        assert p2[:89] == p1[:89] and torch.equal(m2.obs_sign[:89], m1.obs_sign[:89])
        # priv_explicit + priv_latent: v1 cols 197:259 -> v2 cols 952:1014
        assert [p - 952 for p in p2[952:1014]] == [p - 197 for p in p1[197:259]]
        assert torch.equal(m2.obs_sign[952:1014], m1.obs_sign[197:259])
        for t in range(10):
            h1, h2 = 259 + 89 * t, 1034 + 89 * t
            assert [p - h2 for p in p2[h2:h2 + 89]] == [p - h1 for p in p1[h1:h1 + 89]]
            assert torch.equal(m2.obs_sign[h2:h2 + 89], m1.obs_sign[h1:h1 + 89])
        assert torch.equal(m2.act_perm, m1.act_perm) and torch.equal(m2.act_sign, m1.act_sign)
    # the mass column (v2: normalised, a scalar) is invariant under both planes
    for m in v2:
        assert _perm(m)[961] == 961 and m.obs_sign[961] == 1.0


# ------------------------------------------------------------------------------------------- the entry point
def test_four_image_augmentation_on_a_v2_batch():
    env = _Env("v2")
    obs = torch.randn(5, W)
    act = torch.randn(5, 18)
    o, a = omni.crab_hex_omni_symmetry_augmentation(obs=obs, actions=act, env=env)
    assert o.shape == (20, W) and a.shape == (20, 18)
    lr, fa = omni._get_mirrors(env, W)
    assert torch.equal(o[5:10], lr.mirror_obs(obs)) and torch.equal(o[15:20], fa.mirror_obs(lr.mirror_obs(obs)))
    o2, a2 = omni.crab_hex_omni_symmetry_augmentation_fa(obs=obs, actions=act, env=env)
    assert o2.shape == (10, W) and torch.equal(o2[5:], fa.mirror_obs(obs))
    with pytest.raises(ValueError, match="obs dim"):
        omni.crab_hex_omni_symmetry_augmentation(obs=torch.randn(2, 1149), env=env)
