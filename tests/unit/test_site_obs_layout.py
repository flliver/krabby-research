"""``obs_layout.py`` -- the one column map of observation layout v2 (site teacher DESIGN §4.1-§4.4, §5, §1.2).

Pure: the module is path-loaded under ``omni_knobs``' own module name (one object per process). Covers the block
widths / slices, the ``network_sizes`` assert and the legacy v1 slicing, ``estimator_io`` (network offsets, B2), the
scan grid against IsaacLab's own ``grid_pattern`` formula, patch offsets, the reserved order, ``flat_reading`` /
``ablate_terrain``, the three parsers (blank / off spelling -> None, malformed -> ValueError, round trip), and the
env-side applier on cfg stand-ins (unset writes nothing; v2 writes the param and a COPY of the scanner pattern;
the ablation is refused on training cfgs; 3 frames are refused under v1). The ``omni_knobs`` integration hook
(re-exports and ``_refuse_v2_head_extensions``) is at the end.
"""

import copy
import importlib.util
import re
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
OBS_LAYOUT_PY = TASKS / "crab_hex_omni_task/config/crab_hex/obs_layout.py"
OMNI_KNOBS_PY = TASKS / "crab_hex_omni_task/config/crab_hex/omni_knobs.py"
PARKOUR_MDP_CFG_PY = TASKS / "crab_hex_forward_task/config/crab_hex/agents/parkour_mdp_cfg.py"
CRAB_RL_CFG_PY = TASKS / "crab_hex_forward_task/config/crab_hex/agents/crab_hex_rl_cfg.py"
STUDENT_STEP_PY = REPO / "parkour/scripts/rsl_rl/modules/omni_student_step.py"
#: IsaacLab's ``grid_pattern`` (pure torch), in the IsaacLab checkout beside this repo (or a worktree's repo).
_PATTERNS_REL = "IsaacLab/source/isaaclab/isaaclab/sensors/ray_caster/patterns/patterns.py"
ISAACLAB_PATTERNS_PY = next((d / _PATTERNS_REL for d in REPO.parents if (d / _PATTERNS_REL).exists()),
                            REPO.parent / _PATTERNS_REL)


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is not None and Path(getattr(mod, "__file__", "")) == path:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ol = _load(OBS_LAYOUT_PY, "crab_hex_omni_obs_layout")


# ------------------------------------------------------------------------------------------- the column map
def test_block_widths_and_totals():
    assert ol.blocks("v1") == (("prop", 89), ("scan", 108), ("priv_explicit", 9), ("priv_latent", 53),
                               ("history", 890))
    assert ol.blocks("v2") == (("prop", 89), ("scan", 713), ("foot_patches", 150), ("priv_explicit", 9),
                               ("priv_latent", 53), ("reserved", 20), ("history", 890))
    assert ol.total_width("v1") == 1149 and ol.total_width("v2") == 1924
    assert ol.blocks(None) == ol.blocks("v1")
    with pytest.raises(ValueError, match="layout"):
        ol.blocks("v3")


def test_block_slices_are_the_design_columns():
    s = ol.block_slices("v2")
    assert (s["prop"], s["scan"], s["foot_patches"]) == (slice(0, 89), slice(89, 802), slice(802, 952))
    assert (s["priv_explicit"], s["priv_latent"], s["reserved"]) == (slice(952, 961), slice(961, 1014),
                                                                     slice(1014, 1034))
    assert s["history"] == slice(1034, 1924)
    v1 = ol.block_slices("v1")
    assert v1["scan"] == slice(89, 197) and v1["history"] == slice(259, 1149)
    assert ol.terrain_slice("v1") == slice(89, 197) and ol.terrain_slice("v2") == slice(89, 952)
    assert ol.terrain_width("v1") == 108 and ol.terrain_width("v2") == 863


def test_network_sizes_v1_is_the_legacy_slicing_and_v2_tiles_the_layout():
    assert ol.network_sizes("v1") == {"num_prop": 75, "num_scan": 132, "num_priv_explicit": 9,
                                      "num_priv_latent": 41, "num_hist": 10}
    # ... which is the forward base cfg's (bug (a)): pinned against crab_hex_rl_cfg.py's literals
    src = CRAB_RL_CFG_PY.read_text()
    assert "num_prop: int = 75" in src and "num_priv_latent: int = 41" in src
    for h in (10, 3):
        s = ol.network_sizes("v2", h)
        assert s == {"num_prop": 89, "num_scan": 863, "num_priv_explicit": 9, "num_priv_latent": 73, "num_hist": h}
        assert s["num_prop"] + s["num_scan"] + s["num_priv_explicit"] + s["num_priv_latent"] + 10 * 89 == 1924
    with pytest.raises(ValueError, match="v1"):
        ol.network_sizes("v1", 3)
    with pytest.raises(ValueError, match="hist_frames"):
        ol.network_sizes("v2", 5)


def test_estimator_io_uses_the_network_offsets():
    assert ol.estimator_io("v1") == (slice(0, 75), slice(207, 216))      # bug (a): true priv_latent columns
    assert ol.estimator_io("v2") == (slice(0, 89), slice(952, 961))      # the true priv_explicit block
    assert ol.estimator_io("v2")[1] == ol.block_slices("v2")["priv_explicit"]


def test_layout_record():
    assert ol.layout_record("v1", 10) is None
    rec = ol.layout_record("v2", 3)
    assert rec == {"layout": "v2", "width": 1924, "hist_frames": 3,
                   "blocks": [[n, w] for n, w in ol.blocks("v2")]}
    assert all(isinstance(b, list) for b in rec["blocks"])       # yaml / torch.save round-trip equal
    with pytest.raises(ValueError):
        ol.layout_record("v1", 3)


def test_reserved_order_and_constants():
    assert ol.RESERVED_V2 == (("mu_eff", 6), ("payload", 1), ("delay", 1), ("soil_sinkage", 6),
                              ("soil_stiffness", 6))
    assert sum(w for _n, w in ol.RESERVED_V2) == 20
    assert ol.FEET == ("FL", "FR", "ML", "MR", "RL", "RR")
    assert (ol.MASS_REF_KG, ol.MASS_SCALE_KG) == (158.76, 100.0)
    assert ol.TILE_FLAG_PAIR == (1.0, 0.0) and ol.TILE_FLAG_COLS == (11, 12)
    src = STUDENT_STEP_PY.read_text()
    assert "FIELD_TILE_FLAGS = (1.0, 0.0)" in src and "TILE_FLAG_COLS = (11, 12)" in src


def test_v2_offset_is_the_ground_offset_literal():
    m = re.search(r"^GROUND_OFFSET_FROM_ROOT_M = (-?[0-9.]+)$", PARKOUR_MDP_CFG_PY.read_text(), re.M)
    assert m is not None
    assert ol.SCAN["v2"]["offset_m"] == -float(m.group(1)) == 1.05
    assert ol.SCAN["v1"]["offset_m"] == 0.3          # the base _get_heights literal


# ------------------------------------------------------------------------------------------- geometry
def _isaaclab_grid(resolution, size):
    if not ISAACLAB_PATTERNS_PY.exists():
        pytest.skip(f"IsaacLab patterns.py not at {ISAACLAB_PATTERNS_PY}")
    patterns = _load(ISAACLAB_PATTERNS_PY, "isaaclab_patterns__site_layout_test")
    cfg = types.SimpleNamespace(ordering="xy", resolution=resolution, size=size, direction=(0.0, 0.0, -1.0))
    starts, _dirs = patterns.grid_pattern(cfg, "cpu")
    return starts[:, :2].numpy()


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_scan_grid_points_are_isaaclabs(layout):
    p = ol.SCAN[layout]
    pts = ol.scan_grid_points(layout)
    assert pts.shape == (p["nx"] * p["ny"], 2)
    np.testing.assert_allclose(pts, _isaaclab_grid(p["resolution"], p["size"]), atol=1e-6)
    # k = iy * nx + ix
    ix, iy = 3, 5
    assert np.allclose(pts[iy * p["nx"] + ix], (-p["size"][0] / 2 + p["resolution"] * ix,
                                                 -p["size"][1] / 2 + p["resolution"] * iy))


def test_v2_grid_is_symmetric_about_both_planes_and_v1_is_not():
    pts = ol.scan_grid_points("v2")
    for axis in (0, 1):
        assert np.allclose(np.sort(pts[:, axis]), np.sort(-pts[:, axis]), atol=1e-6)
    assert pts[:, 0].min() == pytest.approx(-1.65) and pts[:, 1].max() == pytest.approx(2.25)
    v1 = ol.scan_grid_points("v1")
    assert v1[:, 1].min() == pytest.approx(-1.7) and v1[:, 1].max() == pytest.approx(1.6)    # T*'s 0.1 m skew


def test_patch_offsets():
    off = ol.patch_offsets()
    assert off.shape == (25, 2)
    assert np.allclose(off[0], (-0.16, -0.16)) and np.allclose(off[12], (0.0, 0.0))
    assert np.allclose(off[1], (-0.16, -0.08))                 # (i, j) order, i major: j runs fastest
    assert np.allclose(off[5], (-0.08, -0.16))
    assert np.allclose(off[5 * 4 + 4], (0.16, 0.16))


def test_flat_reading_and_ablate_terrain():
    z_s = torch.tensor([1.05, 2.5, 0.0, 1.35])
    level = torch.tensor([0.0, 0.0, 0.5, 0.0])
    assert torch.allclose(ol.flat_reading(z_s, level, "v2"), torch.tensor([0.0, 1.0, -1.0, 0.3]), atol=1e-6)
    assert torch.allclose(ol.flat_reading(z_s, level, "v1"), torch.tensor([0.75, 1.0, -0.8, 1.0]), atol=1e-6)
    block = torch.randn(4, 863)
    assert ol.ablate_terrain(block, "off") is block
    assert torch.equal(ol.ablate_terrain(block, "zero"), torch.zeros(4, 863))
    flat = ol.ablate_terrain(block, "flat", flat_value=torch.tensor([0.1, 0.2, 0.3, 0.4]))
    assert torch.equal(flat[:, 7], torch.tensor([0.1, 0.2, 0.3, 0.4])) and torch.equal(flat[:, 0], flat[:, 862])
    held = torch.randn(4, 863)
    out = ol.ablate_terrain(block, "freeze", frozen=held)
    assert torch.equal(out, held) and out is not held
    with pytest.raises(ValueError):
        ol.ablate_terrain(block, "flat")
    with pytest.raises(ValueError):
        ol.ablate_terrain(block, "freeze")
    with pytest.raises(ValueError):
        ol.ablate_terrain(block, "blur")


# ------------------------------------------------------------------------------------------- parsers
def test_parsers_off_spellings_and_round_trip():
    for text in (None, "", "  ", "v1", "V1"):
        assert ol.parse_layout(text) is None
    assert ol.parse_layout(" v2 ") == "v2"
    for text in (None, "", "10"):
        assert ol.parse_hist_frames(text) is None
    assert ol.parse_hist_frames("3") == 3 and ol.parse_hist_frames("3", layout="v2") == 3
    for text in (None, "", "off", "OFF"):
        assert ol.parse_scan_ablate(text) is None
    for mode in ("flat", "zero", "freeze"):
        assert ol.parse_scan_ablate(mode) == mode
    # parse(format(v)) == v over each table's armed values
    for var, values in ((ol.OBS_LAYOUT_VAR, ["v2"]), (ol.OBS_HIST_FRAMES_VAR, [3]),
                        (ol.SCAN_ABLATE_VAR, ["flat", "zero", "freeze"])):
        for v in values:
            assert ol.OBS_LAYOUT_KNOB_PARSERS[var](str(v)) == v


@pytest.mark.parametrize("var,text", [("KRABBY_OMNI_OBS_LAYOUT", "v3"), ("KRABBY_OMNI_OBS_LAYOUT", "2"),
                                      ("KRABBY_OMNI_HIST_FRAMES", "5"), ("KRABBY_OMNI_HIST_FRAMES", "3.0"),
                                      ("KRABBY_OMNI_HIST_FRAMES", "03"), ("KRABBY_OMNI_SCAN_ABLATE", "blur"),
                                      ("KRABBY_OMNI_SCAN_ABLATE", "1")])
def test_parsers_refuse_malformed(var, text):
    with pytest.raises(ValueError, match=var):
        ol.OBS_LAYOUT_KNOB_PARSERS[var](text)


def test_names_and_table():
    assert (ol.OBS_LAYOUT_VAR, ol.OBS_HIST_FRAMES_VAR, ol.SCAN_ABLATE_VAR) == (
        "KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES", "KRABBY_OMNI_SCAN_ABLATE")
    assert ol.OBS_LAYOUT_KNOB_PARSERS == {ol.OBS_LAYOUT_VAR: ol.parse_layout,
                                          ol.OBS_HIST_FRAMES_VAR: ol.parse_hist_frames,
                                          ol.SCAN_ABLATE_VAR: ol.parse_scan_ablate}
    assert ol.EVAL_CARRY_DEFAULTS == {"KRABBY_OMNI_OBS_LAYOUT": "v1", "KRABBY_OMNI_HIST_FRAMES": "10"}
    for var, default in ol.EVAL_CARRY_DEFAULTS.items():         # the carried defaults are the off spellings
        assert ol.OBS_LAYOUT_KNOB_PARSERS[var](default) is None


def test_hist_frames_3_under_v1_is_refused_with_a_layout():
    with pytest.raises(ValueError, match="v1"):
        ol.parse_hist_frames("3", layout="v1")


# ------------------------------------------------------------------------------------------- the applier
class _Pattern:
    def __init__(self):
        self.resolution = 0.3
        self.size = [2.4, 3.4]
        self.ordering = "xy"


class _Offset:
    def __init__(self, pos=(0.0, 0.0, 20.0)):
        self.pos = pos


def _omni_func():
    class _OmniObs:
        OBSERVED_COMMAND_SLOTS = {8: 0}
    return _OmniObs


def _cfg(name="CrabHexOmniTeacherEnvCfg", *, scanner_x=0.0):
    term = types.SimpleNamespace(func=_omni_func(), params={"history_length": 10, "facing_obs_encoding": "raw"})
    other = types.SimpleNamespace(func=object, params={})
    policy = types.SimpleNamespace(extreme_parkour_observations=term, other=other)
    scanner = types.SimpleNamespace(pattern_cfg=_Pattern(), offset=_Offset((scanner_x, 0.0, 20.0)))
    cls = type(name, (), {})
    cfg = cls()
    cfg.observations = types.SimpleNamespace(policy=policy)
    cfg.scene = types.SimpleNamespace(height_scanner=scanner)
    return cfg


def _snapshot(cfg):
    return (copy.deepcopy(vars(cfg.observations.policy.extreme_parkour_observations)),
            copy.deepcopy(vars(cfg.scene.height_scanner.pattern_cfg)), id(cfg.scene.height_scanner.pattern_cfg))


@pytest.mark.parametrize("environ", [{}, {"KRABBY_OMNI_OBS_LAYOUT": "v1", "KRABBY_OMNI_HIST_FRAMES": "10"},
                                     {"KRABBY_OMNI_OBS_LAYOUT": "", "KRABBY_OMNI_SCAN_ABLATE": "off"}])
def test_applier_unset_writes_nothing(environ, capsys):
    cfg = _cfg()
    before = _snapshot(cfg)
    ol.apply_obs_layout_knobs(cfg, environ)
    assert _snapshot(cfg) == before
    assert capsys.readouterr().out == ""


def test_applier_v2_writes_the_param_and_a_copied_scanner_pattern(capsys):
    cfg = _cfg()
    original = cfg.scene.height_scanner.pattern_cfg
    ol.apply_obs_layout_knobs(cfg, {"KRABBY_OMNI_OBS_LAYOUT": "v2", "KRABBY_OMNI_HIST_FRAMES": "3"})
    term = cfg.observations.policy.extreme_parkour_observations
    assert term.params["obs_layout"] == "v2" and "scan_ablate" not in term.params
    assert cfg.observations.policy.other.params == {}
    pat = cfg.scene.height_scanner.pattern_cfg
    assert pat is not original and (pat.resolution, list(pat.size)) == (0.15, [3.3, 4.5])
    assert (original.resolution, original.size) == (0.3, [2.4, 3.4])      # the old object is untouched
    assert "[KNOB] KRABBY_OMNI_OBS_LAYOUT=v2 consumed" in capsys.readouterr().out


def test_applier_refuses_an_off_plane_scanner_and_3_frames_under_v1():
    with pytest.raises(RuntimeError, match="centred"):
        ol.apply_obs_layout_knobs(_cfg(scanner_x=0.6), {"KRABBY_OMNI_OBS_LAYOUT": "v2"})
    with pytest.raises(ValueError, match="v1"):
        ol.apply_obs_layout_knobs(_cfg(), {"KRABBY_OMNI_HIST_FRAMES": "3"})
    with pytest.raises(ValueError, match="v1"):
        ol.apply_obs_layout_knobs(_cfg(), {"KRABBY_OMNI_OBS_LAYOUT": "v1", "KRABBY_OMNI_HIST_FRAMES": "3"})


def test_scan_ablate_is_play_only(capsys):
    with pytest.raises(ValueError, match="EVAL-only"):
        ol.apply_obs_layout_knobs(_cfg("CrabHexOmniTeacherEnvCfg"), {"KRABBY_OMNI_SCAN_ABLATE": "flat"})
    cfg = _cfg("CrabHexOmniFlatWalkEnvCfgPLAY")
    ol.apply_obs_layout_knobs(cfg, {"KRABBY_OMNI_SCAN_ABLATE": "flat"})
    term = cfg.observations.policy.extreme_parkour_observations
    assert term.params["scan_ablate"] == "flat" and "obs_layout" not in term.params
    assert cfg.scene.height_scanner.pattern_cfg.resolution == 0.3          # v1 scanner untouched
    assert "[KNOB] KRABBY_OMNI_SCAN_ABLATE=flat consumed" in capsys.readouterr().out


def test_applier_needs_an_omni_term():
    cfg = _cfg()
    del cfg.observations.policy.extreme_parkour_observations
    with pytest.raises(RuntimeError, match="no omni observation term"):
        ol.apply_obs_layout_knobs(cfg, {"KRABBY_OMNI_OBS_LAYOUT": "v2"})


# ------------------------------------------------------------------------------------------- omni_knobs hook
@pytest.fixture(scope="module")
def knobs():
    # omni_knobs path-loads all four knob modules strictly (DESIGN §1.1); the parallel build lands them per worker
    missing = [p.name for p in (OMNI_KNOBS_PY.parent / "site_dr_knobs.py", OMNI_KNOBS_PY.parent / "site_task_knobs.py")
               if not p.exists()]
    if missing:
        pytest.skip(f"omni_knobs needs {missing}, which its owner has not landed yet")
    return _load(OMNI_KNOBS_PY, "omni_knobs__site_layout_test")


def test_omni_knobs_reexports_the_four_tables(knobs):
    """DESIGN §1.2: the names the driver's whitelist (``dir``) and round-trip table read."""
    assert knobs._ol is ol
    for name in ("OBS_LAYOUT_VAR", "OBS_HIST_FRAMES_VAR", "SCAN_ABLATE_VAR", "OBS_LAYOUT_KNOB_PARSERS"):
        assert getattr(knobs, name) is getattr(ol, name)
    for mod, names in ((knobs._tk, ("SITE_MIX_VAR", "SITE_DIFF_VAR", "SITE_GEOM", "SITE_KNOB_PARSERS")),
                       (knobs._sdr, ("SITE_GROUND_COMBINE_VAR", "SITE_FOOT_FRICTION_VAR", "SITE_FOOT_DYN_RATIO_VAR",
                                     "SITE_FOOT_RESTITUTION_VAR", "SITE_ACTION_DELAY_VAR", "SITE_PROP_NOISE_VAR",
                                     "SITE_ROD_SCALE_VAR", "SITE_CAM_SCALE_VAR", "SITE_DR_KNOB_PARSERS")),
                       (knobs._stk, ("SITE_PROMOTE_VAR", "SITE_CRASH_N_VAR", "SITE_VOID_W_VAR", "SITE_EDGE_W_VAR",
                                     "SITE_BLOCKER_W_VAR", "SITE_SLACK_VAR", "SITE_IMPACT_VAR",
                                     "SITE_TASK_KNOB_PARSERS"))):
        for name in names:
            assert getattr(knobs, name) is getattr(mod, name), name
            assert name in knobs.__all__, name
    whitelist = {getattr(knobs, n) for n in dir(knobs) if n.endswith("_VAR")}
    assert {"KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES", "KRABBY_OMNI_SCAN_ABLATE", "KRABBY_SITE_MIX",
            "KRABBY_SITE_DIFF"} <= whitelist
    # the module names the contract fixes (DESIGN §1.1)
    assert sys.modules["crab_hex_omni_obs_layout"] is knobs._ol
    assert sys.modules["crab_hex_omni_site_dr_knobs"] is knobs._sdr
    assert sys.modules["crab_hex_omni_site_task_knobs"] is knobs._stk


def test_apply_omni_knobs_call_order(knobs):
    """The four new calls sit after the payload knobs and before the last three, exactly (DESIGN §1.1)."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    src = inspect.getsource(knobs.apply_omni_knobs)
    body = ast.parse(textwrap.dedent(src)).body[0].body               # the function's top-level statements, in order
    calls = [ast.unparse(n.value.func) for n in body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    tail = calls[calls.index("_pk.apply_payload_knobs"):]
    assert tail == ["_pk.apply_payload_knobs", "_refuse_v2_head_extensions", "_ol.apply_obs_layout_knobs",
                    "_sdr.apply_site_dr_knobs", "_stk.apply_site_task_knobs", "_mk.apply_motion_knobs",
                    "_sk.apply_stroke_knobs", "_apply_command_frame"]


@pytest.mark.parametrize("var,value", [("KRABBY_OMNI_STAND_OBS", "1"), ("KRABBY_OMNI_STAND_OBS", "clock"),
                                       ("KRABBY_ACTION_LPF_OBS", "1"), ("KRABBY_OMNI_STAND_PROXY", "hold"),
                                       ("KRABBY_OMNI_STAND_MASK", "1")])
def test_v2_refuses_each_head_extension_from_the_environment(knobs, var, value):
    with pytest.raises(ValueError, match=var):
        knobs._refuse_v2_head_extensions({"KRABBY_OMNI_OBS_LAYOUT": "v2", var: value})
    knobs._refuse_v2_head_extensions({"KRABBY_OMNI_OBS_LAYOUT": "v1", var: value})    # v1: not this check's
    knobs._refuse_v2_head_extensions({var: value})


def test_v2_accepts_the_eval_carry_zero_defaults(knobs):
    """Eval rows carry ``"0"`` for these (``motion_knobs.KNOB_OFF_VALUES``, what ``EVAL_CARRY_DEFAULTS``
    restates): off, not armed."""
    off = knobs._mk.KNOB_OFF_VALUES
    names = ("KRABBY_OMNI_STAND_OBS", "KRABBY_ACTION_LPF_OBS", "KRABBY_OMNI_STAND_PROXY", "KRABBY_OMNI_STAND_MASK")
    assert all(off[var] == "0" for var in names)
    knobs._refuse_v2_head_extensions(dict({"KRABBY_OMNI_OBS_LAYOUT": "v2"}, **{v: off[v] for v in names}))
