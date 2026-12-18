"""hw1124 full retrain, PLAN step 3 (2026-11-26): the plant-derived constants and the stand port, on CPU (no Isaac).

Pinned here, for BOTH plants (legacy ``A15+B`` bit-identical; the measured leg ``A15+B_hw1124``):

* the one settled-height source (``crab_hex_phases.SETTLED_ROOT_Z_M``) and the apex / clearance rewards' nominal ground
  ``GROUND_OFFSET_FROM_ROOT_M`` derived from it (legacy the literal -1.05; hw -0.90); its parameter path into
  ``RewardClockSwingApex`` (source-level: the mdp config imports Isaac); the eval harness's no-mesh fallback on the same
  source; a planted foot reading ~0 m under the offset with the leg FK at the default pose (and ~0.16 m under the legacy
  offset on the measured leg, the mis-aim the change removes);
* the stand table / random-fold port: the hip-plate hull moved with the raised plate (pinned against the hw USD), the
  knee_folded pose, the table spawn premise (only the belly over the table), the re-derived table / K3 margins, the
  restore-bounded training tops, the recipe's start shares on hw, the restore timeout, the plant-keyed eval heights;
* the plant in the stand trainers and readers: ``sn_dagger_spec.PLANT`` from the parent's KRABBY_PLANT, the realized-
  plant record, the readers' plant refusal and the dropped legacy-trained controls (D8) with their floor term.

Every plant switch is read at module import (like the plant's own modules), so each case loads fresh private module
instances under a monkeypatched environment (never exported globally).
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
FWD = TASKS / "crab_hex_forward_task"
OMNI = TASKS / "crab_hex_omni_task"
EXP = OMNI / "experiments"
SN_DIR = EXP / "2026-10-11_stand_network/scripts"
SH_DIR = EXP / "2026-10-13_stand_height/scripts"
SH_CAMP = EXP / "2026-10-13_stand_height"
PHASES = FWD / "config/crab_hex/crab_hex_phases.py"
DIMS = FWD / "mdp/crab_hex_dimensions.py"
FOOT_FK = FWD / "mdp/crab_hex_foot_fk.py"
MDP_CFG = FWD / "config/crab_hex/agents/parkour_mdp_cfg.py"
CRAB_HEX_INIT = FWD / "config/crab_hex/__init__.py"
HARNESS = FWD / "scripts/eval_crab_hex_gait.py"
LIB_REWARDS = REPO / "parkour/parkour_isaaclab/envs/mdp/rewards.py"
OMNI_REWARDS = OMNI / "mdp/crab_hex_omni_rewards.py"
LEGACY_USD = REPO / "assets/crab.usda"
HW_USD = REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
HW_ENV = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500",
          "KRABBY_HEX_SPAWN_Z": "0.940"}
CLEAR = ("KRABBY_PLANT", "KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR", "KRABBY_HEX_SPAWN_Z", "KRABBY_HEX_USD_PATH",
         "SN_PLANT", "SN_WALKER_SPEC", "SN_CONTROL_NAMES")
_N = itertools.count()


def _load(path: Path, *, register: bool = False):
    """A fresh private instance of ``path`` (no bytecode; ``register`` for a dataclass module)."""
    import importlib.util

    name = f"_t_hw1124_{path.stem}_{next(_N)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = mod
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture
def legacy(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    return "legacy"


@pytest.fixture
def hw(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    for k, v in HW_ENV.items():
        monkeypatch.setenv(k, v)
    return "hw"


@pytest.fixture(scope="module")
def PH():
    return _load(PHASES, register=True)


# ===================================================================================== the settled height + ground offset
def test_one_settled_height_source(PH):
    dims_txt = DIMS.read_text()
    names = re.search(r"LEG_GEOMETRIES = \((.*?)\)", dims_txt).group(1)
    assert set(PH.SETTLED_ROOT_Z_M) == {"legacy", "hw_2026_11_24", "hw_2026_11_24_sla08"} and "LEG_GEOMETRY_LEGACY" in names
    # crab_hex_phases' claim "a unit test pins the two name sets equal": the dimensions module's LEG_GEOMETRIES VALUES
    # (its LEG_GEOMETRY_* constants, parsed without importing it) == the settled-height table's keys
    consts = {t.targets[0].id: t.value.value for t in ast.parse(dims_txt).body
              if isinstance(t, ast.Assign) and len(t.targets) == 1 and isinstance(t.targets[0], ast.Name)
              and t.targets[0].id.startswith("LEG_GEOMETRY_") and isinstance(t.value, ast.Constant)}
    geoms = {consts[n.strip()] for n in names.split(",") if n.strip()}
    assert geoms == set(PH.SETTLED_ROOT_Z_M), (geoms, set(PH.SETTLED_ROOT_Z_M))
    # (+ P6a2's SLA08-hip measured leg, pinned in test_p6a2_sla08_hip.py)
    assert {k: v for k, v in PH.SETTLED_ROOT_Z_M.items() if k != "hw_2026_11_24_sla08"} == {"legacy": 1.064,
                                                                                            "hw_2026_11_24": 0.9134}
    assert PH.settled_root_z_m(None) == PH.settled_root_z_m("") == PH.settled_root_z_m("legacy") == 1.064
    # the frozen facts record agrees with the code source
    fr = json.loads((SH_CAMP / "facts_hw1124.json").read_text())["frozen"]
    assert fr["h_settled_m"] == PH.settled_root_z_m("hw_2026_11_24")
    with pytest.raises(ValueError):
        PH.settled_root_z_m("hw_2099")
    # no new literal of the hw settled height in code: sh_core / sh_kin read it from crab_hex_phases
    import io
    import tokenize

    for p in (SH_DIR / "sh_core.py", SH_DIR / "sh_kin.py", MDP_CFG, SN_DIR / "sn_table_core.py", SH_DIR / "sh_read.py",
              SH_DIR / "sh_eval_common.py", SH_DIR / "sh_dagger_spec.py", SH_DIR / "sh_table_core.py"):
        nums = [t.string for t in tokenize.generate_tokens(io.StringIO(p.read_text()).readline)
                if t.type == tokenize.NUMBER]
        assert "0.9134" not in nums, p


def test_ground_offset_is_plant_derived(PH):
    assert PH.ground_offset_from_root_m("legacy") == -1.05 and PH.ground_offset_from_root_m(None) == -1.05
    assert PH.ground_offset_from_root_m("legacy") is PH.LEGACY_GROUND_OFFSET_FROM_ROOT_M     # the literal itself
    assert PH.ground_offset_from_root_m("hw_2026_11_24") == -0.9
    # the same derivation reproduces the legacy literal, and the basis-free shift rounds to the same hw value
    s, srf = PH.SETTLED_ROOT_Z_M, PH.TERRAIN_SURFACE_Z_M
    assert -round(s["legacy"] - srf, 2) == -1.05
    assert -round(s["hw_2026_11_24"] - srf, 2) == -0.9
    assert round(-1.05 + (s["legacy"] - s["hw_2026_11_24"]), 2) == -0.9
    with pytest.raises(ValueError):
        PH.ground_offset_from_root_m("bogus")


def test_mdp_cfg_takes_the_offset_from_the_source_and_feeds_the_apex_term():
    tree = ast.parse(MDP_CFG.read_text())
    imports = {(n.module, a.name, a.asname) for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    assert ("parkour_tasks.crab_hex_forward_task.mdp", "crab_hex_dimensions", "_dims") in imports
    assert ("parkour_tasks.crab_hex_forward_task.config.crab_hex", "crab_hex_phases", "_phases") in imports
    assigns = [n for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "GROUND_OFFSET_FROM_ROOT_M" for t in n.targets)]
    assert len(assigns) == 1
    v = assigns[0].value
    assert isinstance(v, ast.Call) and ast.unparse(v) == "_phases.ground_offset_from_root_m(_dims.LEG_GEOMETRY_NAME)"
    # every ground_offset param in the file references the constant (no stray literal), the apex term among them
    uses = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, val in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "ground_offset_from_root_m":
                    uses.append(ast.unparse(val))
    assert uses and set(uses) == {"GROUND_OFFSET_FROM_ROOT_M"}, uses
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CrabHexFlatWalkRewardsCfg")
    apex = next(n for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == "reward_clock_swing_apex")
    src = ast.unparse(apex.value)
    assert "mdp_rewards.RewardClockSwingApex" in src and "'ground_offset_from_root_m': GROUND_OFFSET_FROM_ROOT_M" in src
    # the package activates the plant BEFORE the agents (this module) import
    init = CRAB_HEX_INIT.read_text()
    assert init.index("_activate_phase()") < init.index("from . import agents")


def test_apex_term_measures_foot_height_against_root_plus_offset():
    """The term's own arithmetic (source): height = foot_z - (root_z + ground_offset_from_root_m); the omni flat-walk
    rewards inherit the forward apex term unchanged (no re-declaration that could drop the param)."""
    tree = ast.parse(LIB_REWARDS.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardClockSwingApex")
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    body = ast.unparse(call)
    assert "ground_z = asset.data.root_pos_w[:, 2].unsqueeze(1) + ground_offset_from_root_m" in body
    assert "height = foot_z - ground_z" in body and "clock_swing_apex_income(phase, height" in body.replace("\n", " ")
    otree = ast.parse(OMNI_REWARDS.read_text())
    ocls = next(n for n in otree.body if isinstance(n, ast.ClassDef) and n.name == "CrabHexOmniFlatWalkRewardsCfg")
    assert [ast.unparse(b) for b in ocls.bases] == ["CrabHexFlatWalkRewardsCfg"]
    assert not any(isinstance(n, (ast.Assign, ast.AnnAssign)) and "reward_clock_swing_apex" in ast.unparse(n)
                   for n in ocls.body)


def test_eval_fallback_uses_the_same_source_and_is_bitwise_on_legacy():
    txt = HARNESS.read_text()
    assert "root_pos_w[:, 2] - 1.05" not in txt
    i = txt.index("_terrain_z_under_feet(fp, mesh, device)")
    region = txt[i:i + 1200]
    assert "parkour_mdp_cfg as _mdp_cfg" in region and "+ _mdp_cfg.GROUND_OFFSET_FROM_ROOT_M" in region
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4096, generator=g, dtype=torch.float32) * 2.0
    assert torch.equal(x - 1.05, x + (-1.05))                          # root_z + (-1.05) == root_z - 1.05 bitwise


@pytest.mark.parametrize("env_name", ["legacy", "hw"])
def test_planted_foot_reads_about_zero_under_the_offset(request, env_name, PH):
    """Leg FK at the default pose (sh_kin's TH0 / TK0, crab_hex_foot_fk, Body_Hip 0): the pad centre sits at toe_z below
    the root, so a planted foot reads foot_z - (root_z + offset) = toe_z - offset in the apex term."""
    request.getfixturevalue(env_name)
    K = _load(SH_DIR / "sh_kin.py")
    FK = _load(FOOT_FK)
    assert FK.dims.LEG_GEOMETRY_NAME == K.dims.LEG_GEOMETRY_NAME == ("legacy" if env_name == "legacy"
                                                                       else "hw_2026_11_24")
    off = PH.ground_offset_from_root_m(K.dims.LEG_GEOMETRY_NAME)
    toes = [float(FK.leg_points(leg, yaw=0.0, hip=float(K.TH0), knee=float(K.TK0))["toe"][2]) for leg in FK.LEG_NAMES]
    assert max(toes) - min(toes) < 1e-9
    h = toes[0] - off
    assert 0.0 <= h <= 0.03, (env_name, toes[0], off, h)               # ~ the pad's half thickness, far below 0.08
    if env_name == "legacy":
        assert toes[0] == pytest.approx(-1.0361, abs=2e-4) and h == pytest.approx(0.0139, abs=5e-4)
    else:
        assert toes[0] == pytest.approx(-0.8907, abs=2e-4) and h == pytest.approx(0.0093, abs=5e-4)
        assert toes[0] - (-1.05) > 0.15                                 # the legacy -1.05 here: ~0.16 m, the mis-aim


# ===================================================================================== stand: the hull on the measured leg
def _usd_block(text: str, header: str) -> str:
    i = text.index(header)
    j = text.index("xformOpOrder", i) if ("Mesh" in header or "Cube" in header) else text.index("}", i)
    return text[i:j]


def _usd_points(block: str):
    m = re.search(r"point3f\[\] points = \[(.*?)\]", block, re.S)
    return [tuple(float(v) for v in t.split(",")) for t in re.findall(r"\(([^()]*)\)", m.group(1))]


def _usd_field(block: str, key: str):
    m = re.search(rf"{re.escape(key)} = (\([^)]*\)|[-0-9.e]+)", block)
    v = m.group(1)
    return tuple(float(x) for x in v.strip("()").split(",")) if v.startswith("(") else float(v)


def test_hw_hull_constants_match_the_hw_usd(hw):
    C = _load(SN_DIR / "sn_table_core.py")
    usd = HW_USD.read_text()
    assert C.HW_LEG and C.USD_PATH == HW_USD
    assert C.PLATE_CORE_Z_M == pytest.approx(0.1703959, abs=1e-7)
    for leg in ("FL", "MR", "RR"):
        hb = _usd_block(usd, f'def Mesh "{leg}_Hip"')
        assert _usd_field(hb, "double3 xformOp:translate")[2] == pytest.approx(C.PLATE_CORE_Z_M, abs=1e-7)
        hip = _usd_points(hb)                                            # the same CAD plate, plate-local
        d = [math.hypot(y, max(0.0, abs(z) - C.PLATE_CORE_HALF_Z_M)) for _x, y, z in hip]
        assert max(d) <= C.PLATE_RADIUS_M and max(d) > C.PLATE_RADIUS_M - 5e-4
        fem = _usd_points(_usd_block(usd, f'def Mesh "{leg}_Femur"'))
        d = [math.hypot(max(0.0, abs(y) - 0.2921), z) for _x, y, z in fem]
        assert max(d) <= C.FEMUR_RADIUS_M
        jb = _usd_block(usd, f'def PhysicsRevoluteJoint "{leg}_Hip_Femur_RevoluteJoint"')
        p0 = _usd_field(jb, "point3f physics:localPos0")
        assert p0[2] + C.PLATE_CORE_Z_M == pytest.approx(C.dims().FEMUR_PIVOT_Z_M, abs=1e-6)
    lo, hi = C.plate_z_range()
    assert lo == pytest.approx(C.PLATE_CORE_Z_M - 0.306) and hi == pytest.approx(C.PLATE_CORE_Z_M + 0.306)
    assert lo > -C.BODY_HALF_M[2]                                        # the raised plate ends above the belly
    body = _usd_block(usd, 'def Cube "body"')
    assert _usd_field(body, "double3 xformOp:scale") == pytest.approx(tuple(2 * h for h in C.BODY_HALF_M))
    kb = _usd_block(usd, 'def PhysicsRevoluteJoint "FL_Femur_Tibia_RevoluteJoint"')
    assert _usd_field(kb, "point3f physics:localPos1") == pytest.approx((0.0, 0.0, C.TIBIA_KNEE_Z_M))


def test_legacy_hull_and_poses_are_bit_identical(legacy):
    """Legacy: the hull helpers return the old expressions bitwise and the poses reproduce the step-1 facts.json values
    (written by the unported code) to full precision."""
    C = _load(SN_DIR / "sn_table_core.py")
    assert not C.HW_LEG and C.PLATE_CORE_Z_M == 0.0 and C.USD_PATH == LEGACY_USD
    assert C.plate_bottom_z() == -(0.2413 + 0.0647) == -0.2413 - 0.0647
    assert C.plate_core_segment() == ((0.0635, -0.2413), (0.0635, 0.2413))
    assert C.standing_root_z() == 1.064
    f = json.loads((SH_CAMP / "facts.json").read_text())["c_table_ground"]["poses"]
    for name in ("knee_folded", "rod_min"):
        p = C.retracted_pose(name)
        assert p["hip_deg"] == f[name]["hip_deg"] and p["knee_left_deg"] == f[name]["knee_left_deg"], name
        assert p["link_clearances"] == f[name]["link_clearances"], name
        tl = C.table_leg_clearance(p, C.spawn_root_z(0.635))
        assert tl["lateral_clearance_m"] == f[name]["table_lateral_clearance_m"]
        assert tl["hip_plate_bottom_world_z_m"] == C.spawn_root_z(0.635) + (-0.2413 - 0.0647)
    facts = C.build_facts("knee_folded")
    assert facts["standing_root_z_m"] == 1.064 and "leg_geometry" not in facts
    assert facts["leg_mounts"]["hip_plate_z_body_m"] == [-(0.2413 + 0.0647), 0.2413 + 0.0647]


def test_hw_retracted_poses_and_the_table_spawn_premise(hw):
    """On the measured leg: knee_folded folds to the knee STOP (the raised plate no longer blocks the tibia), rod_min
    opens the knee; on a table only the belly is over the top (every leg part outboard of the side walls and >= 0.15 m
    clear of the worst jittered table corner), so the spawn root is still top + belly + 0.005."""
    C = _load(SN_DIR / "sn_table_core.py")
    lim = C.joint_limits_rad()
    for name in ("knee_folded", "rod_min"):
        p = C.retracted_pose(name)
        assert p["hip_rad"] == pytest.approx(lim["hip"][0] + math.radians(C.LIMIT_MARGIN_DEG))
        assert p["link_clearances"]["tibia_plate_m"] >= C.PLATE_CLEARANCE_M
        assert p["link_clearances"]["tibia_body_m"] >= C.PLATE_CLEARANCE_M
        # the femur hull's knee-independent gap to the body (pivot 3.04 in out) is below 2 cm on this leg, by design
        assert p["link_clearances"]["femur_body_m"] == pytest.approx(0.0126, abs=5e-4)
        tl = C.table_leg_clearance(p, C.spawn_root_z(0.635))
        assert tl["lateral_clearance_m"] > 0.15 and not tl["any_toe_inside_table_footprint"]
        assert not tl["toes_touch_floor_at_spawn"]
        assert all(t["lateral_clear_of_worst_table_m"] > 0.15 for t in tl["toes"].values())
    kf = C.retracted_pose("knee_folded")
    assert kf["knee_binding"] == "joint_stop"
    assert kf["knee_left_rad"] == pytest.approx(lim["knee_left"][1] - math.radians(C.LIMIT_MARGIN_DEG), abs=2e-3)
    pivot_u, pivot_z = C.dims().FEMUR_PIVOT_OUTBOARD_M, C.dims().FEMUR_PIVOT_Z_M
    # outboard of the wall: the femur hull, and the plate's (its stadium radius is 1.2 mm conservative past the wall)
    assert pivot_u - C.FEMUR_RADIUS_M > 0.0 and C.PLATE_CORE_U_M - C.PLATE_RADIUS_M > -1.5e-3
    assert pivot_z > -C.BODY_HALF_M[2]                                   # the pivot 2.56 in above the belly
    assert C.spawn_root_z(0.635) == 0.635 + 0.15875 + 0.005
    assert C.standing_root_z() == 0.9134 and C.build_facts("knee_folded")["leg_geometry"] == "hw_2026_11_24"


def test_hw_table_geometry_rules(hw):
    SH = _load(SH_DIR / "sh_core.py")
    SPEC = _load(SH_DIR / "sh_dagger_spec.py")
    TC = _load(SH_DIR / "sh_table_core.py")
    assert SH.HW_LEG and SH.H_SETTLED == 0.9134 and (SH.H_MIN, SH.H_MAX) == (0.602, 1.289)
    # margins: body box + latch terms only -> the legacy numbers, DERIVED on this plant
    assert SH.table_cmd_margin_m() == 0.264 and SPEC.TABLE_CMD_MARGIN_M == 0.264
    assert TC.k3_cmd_margin_m() == 0.31 and TC.CMD_MARGIN_EVAL_M == 0.31
    assert TC.GROUND_CMD_RISE_M == pytest.approx(0.14625)
    # training tops: the restore bound recomputed from the measured walking height binds
    assert SH.restore_top_max_m() == pytest.approx(0.9134 - 0.15875 - 0.10)
    assert SPEC.TOP_MIN_M == 0.635 and SPEC.TOP_MAX_M == pytest.approx(0.65465)
    assert TC.TOP_MAX_TRAIN_M == SPEC.TOP_MAX_M
    assert TC.K3_TOPS_ABOVE_TRAIN_MAX_M == (0.6985, 0.762)
    # CHARTER D17: K3 gates the trained top only -- 0.635 m x the gated poses = 2 cells; 0.6985 / 0.762 are reported
    assert TC.K3_TOPS_M == TC.K3_GATED_TOPS_M == (0.635,) and TC.K3_UNGATED_EVAL_TOPS_M == (0.6985, 0.762)
    assert TC.K3_GATED_CELLS == ("table_0p635__knee_folded", "table_0p635__random")
    assert TC.K3_REPORTED_TOPS_M == (0.4572, 0.6985, 0.762) and TC.K3_EVAL_TOPS_M == (0.635, 0.6985, 0.762)
    assert all(TC.TOP_MIN_M <= t <= TC.TOP_MAX_TRAIN_M for t in TC.K3_TOPS_M)   # every gated top is a trained top
    # the recipe's shares on this plant (the walk-only override removed)
    assert SPEC.START_SHARES == (0.50, 0.40, 0.0, 0.10) and SPEC.POSE_SHARES == (0.75, 0.0, 0.25)
    assert SPEC.DRAWN_START_KINDS == ("walk", "table", "random") and SPEC.DRAWN_POSES == ("knee_folded", "random_fold")
    # restore timeout: the longest ramp is from ABOVE on this plant
    assert SH.RESTORE_TIMEOUT_S == pytest.approx((1.289 - 0.9134) / 0.08 + 1.0)
    # every retracted pose may start on the lowest training top; the geometric top floor is far below the 0.635 rule
    for name in ("knee_folded", "rod_min"):
        fp = TC.fixed_pose(name)
        assert TC.fold_ok_on_table(fp["hip_rad"], fp["knee_left_rad"], SPEC.TOP_MIN_M)
        assert TC.table_top_min(fp["hip_rad"], fp["knee_left_rad"]) < 0.40
    hips = TC.random_hip_grid()
    lo = TC.STC.joint_limits_rad()["hip"][0] + math.radians(TC.STC.LIMIT_MARGIN_DEG)
    assert hips[0] == pytest.approx(lo) and hips[-1] <= math.radians(-30.0) + 1e-12 and len(hips) == 24
    plan = TC.plan_envs(list(TC.K3_GATED_CELLS), 3, 1, jitter=True)
    assert len(plan) == 6 and all(e["h_cmd"] >= e["top"] + 0.31 - 1e-9 for e in plan)


def test_legacy_table_geometry_is_unchanged(legacy):
    SH = _load(SH_DIR / "sh_core.py")
    SPEC = _load(SH_DIR / "sh_dagger_spec.py")
    TC = _load(SH_DIR / "sh_table_core.py")
    assert not SH.HW_LEG and SH.H_SETTLED == 1.064
    assert SH.RESTORE_TIMEOUT_S == (1.064 - 0.719) / 0.08 + 1.0          # bitwise the PLAN formula
    assert SPEC.TABLE_CMD_MARGIN_M == 0.264 and TC.CMD_MARGIN_EVAL_M == 0.31
    assert SH.table_cmd_margin_m() == 0.264 and TC.k3_cmd_margin_m() == 0.31   # the derivations reproduce them
    assert SPEC.TOP_MAX_M == 0.805 and TC.TOP_MAX_TRAIN_M == 0.805 and TC.K3_TOPS_ABOVE_TRAIN_MAX_M == ()
    assert SPEC.top_max_for(1.346, 0.805) == 0.805 and SPEC.top_max_for(1.02, 0.805) == pytest.approx(0.756)
    assert SH.restore_top_max_m() > 0.805                                # the restore term never binds on legacy
    assert SPEC.START_SHARES == (0.50, 0.40, 0.0, 0.10) and len(TC.random_hip_grid()) == 30
    assert "leg_geometry" not in TC.build_facts(list(TC.K3_GATED_CELLS[:1]))


def test_hw_pose_bank_builds(hw):
    ST = _load(SH_DIR / "sh_starts.py")
    rows = ST.pose_bank_rows()
    assert [r["name"] for r in rows[:2]] == ["knee_folded", "rod_min"] and len(rows) == 2 + 81
    assert all(r["table_top_min"] <= ST.SPEC.TOP_MIN_M for r in rows[2:])   # every random fold may start on a table
    # ... and its tibias clear the table's worst jittered corner on the whole training range (0.635 .. 0.65465): the
    # fresh-context review of 9f28ff41 found the worst hull point only +0.017 m inboard-clear (the 70.5 deg knee stop)
    TC = _load(SH_DIR / "sh_table_core.py")
    for top in (ST.SPEC.TOP_MIN_M, ST.SPEC.TOP_MAX_M, 0.635, 0.65465):
        bad = [(r["hip"], r["knee_left"]) for r in rows[2:] if not TC.table_tibia_clear(r["hip"], r["knee_left"], top)]
        assert not bad, (top, bad[:3])


# ===================================================================================== stand eval rows (plant-keyed)
def test_height_rows_are_plant_keyed(request):
    out = {}
    for name in ("legacy", "hw"):
        request.getfixturevalue(name)
        EC = _load(SH_DIR / "sh_eval_common.py")
        out[name] = {r: EC.height_row(EC.SCENARIOS_SH, r) for r in ("hwalkstop__omni", "hraise__omni")}
        out[name]["core"] = (EC.CORE.H_MIN, EC.CORE.H_MAX, EC.CORE.H_SETTLED)
        out[name]["zero"] = EC.zero_hold_heights(["fwd", "stand", "back"])
        for row in ("hwalkstop__omni", "hraise__omni"):
            hh = [h for h in out[name][row]["hold_heights"] if h is not None]
            lo, hi = EC.CORE.H_MIN, EC.CORE.H_MAX
            bins = {min(4, int((h - lo) / (hi - lo) * 5)) for h in hh}
            assert bins == {0, 1, 2, 3, 4}, (name, row)
            assert all(lo <= h <= hi for h in hh)
        if name == "hw":
            with pytest.raises(ValueError):                              # the legacy list on an hw core is refused
                EC.height_row(EC.SCENARIOS_SH, "hwalkstop__omni", plant=None)
    lw, hww = out["legacy"]["hwalkstop__omni"], out["hw"]["hwalkstop__omni"]
    assert lw["hold_heights"] == [None, 0.719, None, 1.346, None, 0.820, None, 1.250, None, 1.064, None, 0.920, None,
                                  1.150, None] and "plant" not in lw
    assert out["legacy"]["hraise__omni"]["hold_heights"] == [None, 1.064, 1.250, 0.850, 1.346, 0.719, None, 1.064,
                                                             0.950, 1.150, 1.300, 0.800, None]
    assert hww["plant"] == "A15+B_hw1124" and hww["labels"] == lw["labels"]
    assert hww["hold_heights"] == [None, 0.602, None, 1.270, None, 0.713, None, 1.184, None, 0.9134, None, 0.822, None,
                                   1.074, None]
    assert out["hw"]["hraise__omni"]["hold_heights"][1] == 0.9134 and 1.289 in out["hw"]["hraise__omni"]["hold_heights"]
    assert out["legacy"]["core"] == (0.719, 1.346, 1.064) and out["hw"]["core"] == (0.602, 1.289, 0.9134)
    assert out["legacy"]["zero"] == [None, 1.064, None] and out["hw"]["zero"] == [None, 0.9134, None]   # K5 rows
    assert 1.289 - 1.270 < 0.02                                          # sh_read's AT_HMAX_TOL_M still sees h_max


# ===================================================================================== the plant in trainers and readers
def _spec(monkeypatch, **env):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return _load(SN_DIR / "sn_dagger_spec.py")


def test_sn_plant_follows_the_parent(monkeypatch):
    s = _spec(monkeypatch)
    assert s.PLANT == "A15+B" and s.DRIVER_ENV["KRABBY_PLANT"] == "A15+B"
    s = _spec(monkeypatch, KRABBY_PLANT="A15+B_hw1124")
    assert s.PLANT == "A15+B_hw1124" and s.DRIVER_ENV["KRABBY_PLANT"] == "A15+B_hw1124"
    assert s.train_env({"KRABBY_PLANT": "A15+B_hw1124", "PATH": "/bin"})["KRABBY_PLANT"] == "A15+B_hw1124"
    s = _spec(monkeypatch, SN_PLANT="A15+B_hw1124")
    assert s.PLANT == "A15+B_hw1124"
    with pytest.raises(ValueError, match="name one stand plant"):
        _spec(monkeypatch, SN_PLANT="A15+B_hw1124", KRABBY_PLANT="A15+B")
    # a legacy-leg VARIANT plant in the parent (the record's 350 lb body) is the run plant, never refused (a reader
    # loading the spec under it compares stamps to it); a conflict, an SN_PLANT outside the ported plants, an unknown
    # name or an unported measured leg is refused
    s = _spec(monkeypatch, KRABBY_PLANT="A15+B_350lb")
    assert s.PLANT == "A15+B_350lb" and s.expand_plant_env({}) == {}
    with pytest.raises(ValueError, match="opts into"):
        _spec(monkeypatch, SN_PLANT="A15+B_350lb")
    with pytest.raises(ValueError, match="not a plant"):
        _spec(monkeypatch, KRABBY_PLANT="A15+B_bogus")
    with pytest.raises(ValueError, match="name one stand plant"):
        _spec(monkeypatch, SN_PLANT="A15+B", KRABBY_PLANT="A15+B_350lb")


def test_plant_env_expansion_for_the_table_tests(monkeypatch):
    s = _spec(monkeypatch)
    env = {}
    assert s.expand_plant_env(env) == {} and env == {}                   # legacy: nothing set
    s = _spec(monkeypatch, SN_PLANT="A15+B_hw1124")
    env = {"SN_PLANT": "A15+B_hw1124"}
    assert s.expand_plant_env(env) == HW_ENV and env == {"SN_PLANT": "A15+B_hw1124", **HW_ENV}
    env = {"KRABBY_HEX_SPAWN_Z": "0.95"}
    s.expand_plant_env(env)
    assert env["KRABBY_HEX_SPAWN_Z"] == "0.95" and env["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24"   # explicit wins


def test_table_tests_check_the_run_plant_not_a_literal():
    for p in (SN_DIR / "sn_table_test.py", SH_DIR / "sh_table_test.py"):
        txt = p.read_text()
        assert "!= \"A15+B\"" not in txt and "rm.get(\"plant\") != SPEC.PLANT" in txt, p
        assert txt.index("expand_plant_env()") < txt.index("CORE = _load("), p   # the plant env before the geometry
        assert '"plant": SPEC.PLANT' in txt, p


def test_table_test_geometry_refusal(hw, monkeypatch):
    monkeypatch.setenv("SN_PLANT", "A15+B_hw1124")
    T = _load(SN_DIR / "sn_table_test.py")
    assert T.SPEC.PLANT == "A15+B_hw1124" and T.CORE.LEG_GEOMETRY == "hw_2026_11_24"
    assert T.plant_geometry_reasons(dict(HW_ENV)) == []
    assert T.plant_geometry_reasons({"KRABBY_PLANT": "A15+B"}) and "legacy" in T.plant_geometry_reasons({})[0]


def test_unexpanded_plant_is_refused(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KRABBY_PLANT", "A15+B_hw1124")
    with pytest.raises(RuntimeError, match="not expanded"):
        _load(SN_DIR / "sn_table_core.py")


@pytest.mark.parametrize("which", ["sn", "sh"])
def test_trainers_record_the_realized_plant(hw, which):
    D = _load(SN_DIR / "sn_dagger.py") if which == "sn" else _load(SH_DIR / "sh_dagger.py")
    rp = D.realized_plant_record()
    assert set(rp) == {"plant", "usd_path", "leg_geometry", "hip_actuator", "spawn_z", "import_roots"}
    assert set(rp["import_roots"]) == {"parkour_tasks", "parkour_isaaclab", "scripts"}
    assert (rp["plant"], rp["leg_geometry"], rp["hip_actuator"], rp["spawn_z"]) == (
        "A15+B_hw1124", "hw_2026_11_24", "yh8_500", "0.940")
    if which == "sh":
        st = type("S", (), {"shares": D.SPEC.START_SHARES, "pose_shares": D.SPEC.POSE_SHARES, "bank_rows": [0] * 83})()
        r = D.realized_start_shares(st)
        assert r["equals_spec"] and r["start_shares"] == {"walk": 0.5, "table": 0.4, "ground": 0.0, "random": 0.1}
        assert r["pose_shares"] == {"knee_folded": 0.75, "rod_min": 0.0, "random_fold": 0.25}


def test_trainer_refuses_a_plant_that_did_not_activate(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SN_PLANT", "A15+B_hw1124")                     # the spec's plant, but nothing expanded it
    D = _load(SN_DIR / "sn_dagger.py")
    with pytest.raises(SystemExit, match="realized plant"):
        D.realized_plant_record()


def test_sh_read_on_the_measured_leg(hw, tmp_path):
    R = _load(SH_DIR / "sh_read.py")
    assert R.RUN_PLANT == "A15+B_hw1124" and (R.H_SETTLED, R.H_MIN, R.H_MAX) == (0.9134, 0.602, 1.289)
    c = R.constants()
    assert (c["h_settled"], c["h_min"], c["h_max"], c["run_plant"], c["facts_json"]) == (
        0.9134, 0.602, 1.289, "A15+B_hw1124", "facts_hw1124.json")
    assert R.BIN_EDGES[0] == 0.602 and R.BIN_EDGES[-1] == pytest.approx(1.289)
    assert not any(r in R.HW_DROPPED_ROLES for (_g, r) in R.EXPECT)
    assert all(r not in R.HW_DROPPED_ROLES for v in R.REPORTED_ROLES.values() for r in v)
    assert R.meta_plant_reasons({"env_vars": {}, "usd_path": str(LEGACY_USD)})              # a legacy stamp: refused
    assert R.meta_plant_reasons({"realized_plant": {"plant": "A15+B_hw1124", "usd_path": str(HW_USD),
                                                     "leg_geometry": "hw_2026_11_24", "hip_actuator": "yh8_500",
                                                     "spawn_z": "0.940"}}) == []
    assert R.cell_plant({}) == "A15+B" and R.cell_plant({"plant": "A15+B_hw1124"}) == "A15+B_hw1124"
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"roles": {"R_h": {}, "Amask": {"name": "SN_Amask_s17"}, "H": {"head": True}}}))
    spec = R.load_spec(sp)
    assert "Amask" not in spec["roles"] and spec["hw1124_dropped_roles"] == ["Amask"]
    d = R.hw1124_controls(spec["hw1124_dropped_roles"])
    assert set(d["dropped_roles"]) == {"Amask_old", "Amask_q", "Amask"} and d["dropped_from_spec"] == ["Amask"]


def test_sh_read_legacy_is_unchanged(legacy, tmp_path):
    R = _load(SH_DIR / "sh_read.py")
    assert R.RUN_PLANT == "A15+B" and not R.HW_DROPPED_ROLES and R.H_SETTLED == 1.064
    assert ("K5", "Amask") in R.EXPECT and ("K1", "Amask_old") in R.EXPECT
    assert R.REPORTED_ROLES["K1"] == ("posture", "Amask_q")
    assert R.meta_plant_reasons({"env_vars": {}, "usd_path": str(LEGACY_USD)}) == []
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"roles": {"Amask": {"name": "SN_Amask_s17"}}}))
    assert "Amask" in R.load_spec(sp)["roles"]


def test_sh_read_refuses_an_inconsistent_plant_env(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KRABBY_LEG_GEOMETRY", "hw_2026_11_24")       # core on the measured leg, plant left legacy
    monkeypatch.setenv("KRABBY_HIP_ACTUATOR", "yh8_500")
    with pytest.raises(SystemExit, match="run plant"):
        _load(SH_DIR / "sh_read.py")


def test_sn_calib_drops_legacy_trained_controls_on_the_measured_leg(hw):
    C = _load(SN_DIR / "sn_calib.py")
    assert C.RUN_PLANT == "A15+B_hw1124" and C.ROLES == ("REFS", "HOLD", "R")
    assert not any(r in C.LEGACY_TRAINED_ROLES for (_g, r) in C.EXPECT) and ("G1", "ST2M") not in C.NAMED_CLAUSE
    out = C.calibrate(C._syn_world())
    assert out["mismatches"] == [] and out["summary"]["expected_cells"] == 12
    g3 = out["rows"]["HOLD"]["gates"]["G3"]["clauses"]
    floor = [k for k in g3 if "Z1 floor term" in k]
    assert len(floor) == 2 and all(g3[k]["line"] == 1 for k in floor)
    assert set(out["hw1124_controls"]["dropped_roles"]) == {"Z1", "Z2d", "ST2M", "C0R"}


def test_sn_calib_refuses_a_legacy_stamp_on_the_measured_leg(hw, tmp_path):
    """A stamp that ran on the legacy plant is a validity reason (INVALID wherever it feeds) on an hw1124 read."""
    C = _load(SN_DIR / "sn_calib.py")
    leg = tmp_path / "legacy_stamp"
    leg.mkdir()
    (leg / "run_meta.json").write_text(json.dumps({"env_vars": {"KRABBY_PLANT": "A15+B"}, "usd_path": str(LEGACY_USD)}))
    assert C.plant_reasons(str(leg)) and all("run plant A15+B_hw1124" in r for r in C.plant_reasons(str(leg)))
    good = tmp_path / "hw_stamp"
    good.mkdir()
    (good / "run_meta.json").write_text(json.dumps({"realized_plant": {
        "plant": "A15+B_hw1124", "usd_path": str(HW_USD), "leg_geometry": "hw_2026_11_24", "hip_actuator": "yh8_500",
        "spawn_z": "0.940"}}))
    assert C.plant_reasons(str(good)) == []


def test_sn_calib_legacy_is_unchanged(legacy, monkeypatch):
    C = _load(SN_DIR / "sn_calib.py")
    assert C.RUN_PLANT == "A15+B" and C.ROLES == ("REFS", "HOLD", "R", "Z1", "Z2d", "ST2M", "C0R")
    out = C.calibrate(C._syn_world())
    assert "hw1124_controls" not in out
    g3 = out["rows"]["HOLD"]["gates"]["G3"]["clauses"]
    assert any(k.startswith("walkstop stand falls (count) es1 <= max(1, Z1's count)") for k in g3)
    assert C.NAMES["HOLD"] == "P2R_HOLD_s18"
    monkeypatch.setenv("SN_CONTROL_NAMES", json.dumps({"HOLD": "H19_HOLD", "R": "H19_RSTg"}))
    C2 = _load(SN_DIR / "sn_calib.py")
    assert C2.NAMES["HOLD"] == "H19_HOLD" and C2.NAMES["R"] == "H19_RSTg" and C2.NAMES["Z1"] == "P2__Z1_s18"
    monkeypatch.setenv("SN_CONTROL_NAMES", json.dumps({"Z1": "x"}))
    with pytest.raises(ValueError):
        _load(SN_DIR / "sn_calib.py")


def test_ground_and_rod_min_k3_cells_are_na_on_the_measured_leg(request, tmp_path):
    """CHARTER D12: no ground-start port -- on hw1124 every ground cell and every rod_min cell (all REPORTED) is n/a:
    not run, not read; legacy keeps all 15 cells."""
    request.getfixturevalue("legacy")
    TL = _load(SH_DIR / "sh_table_core.py")
    assert TL.K3_NA_CELLS == () and TL.K3_RUN_CELLS == TL.K3_CELLS and len(TL.parse_cells("all")) == 15
    assert TL.REPORTED_START_TYPES == ("ground",) and len(TL.K3_REPORTED_CELLS) == 9
    assert TL.parse_cells("ground") == ["ground__knee_folded", "ground__rod_min", "ground__random"]
    request.getfixturevalue("hw")
    T = _load(SH_DIR / "sh_table_core.py")
    assert set(T.K3_NA_CELLS) == {c for c in T.K3_CELLS if c.startswith("ground__") or c.endswith("__rod_min")}
    assert not set(T.K3_NA_CELLS) & set(T.K3_GATED_CELLS) and T.REPORTED_START_TYPES == ()
    assert T.parse_cells("all") == list(T.K3_RUN_CELLS) and len(T.K3_RUN_CELLS) == 8
    assert T.parse_cells("table_0p4572") == ["table_0p4572__knee_folded", "table_0p4572__random"]
    with pytest.raises(ValueError, match="n/a on A15"):
        T.parse_cells("ground__knee_folded")
    with pytest.raises(ValueError, match="n/a on A15"):
        T.parse_cells("table_0p635__rod_min")
    assert T.build_facts(["table_0p635__knee_folded"])["k3_na_cells"] == list(T.K3_NA_CELLS)
    # sh_read skips an n/a cell JSON with a note (never a gated reason) and refuses a legacy-plant gated cell
    R = _load(SH_DIR / "sh_read.py")
    na = tmp_path / "x__ground__rod_min.json"
    na.write_text(json.dumps({"kind": T.CELL_KIND, "meta": {"cell": "ground__rod_min", "seed": 1}}))
    r = R.read_table_cells([str(na)], 1)
    assert not r["reasons"] and any("n/a" in n for n in r["notes"]) and not r["cells"]
    old = tmp_path / "x__table_0p635__knee_folded.json"
    old.write_text(json.dumps({"kind": T.CELL_KIND, "meta": {"cell": "table_0p635__knee_folded", "seed": 1},
                               "aggregate": {"n_envs": 0, "n_stood": 0, "falls": 0}, "per_env": []}))
    r = R.read_table_cells([str(old)], 1)
    assert any("plant 'A15+B'" in x for x in r["reasons"])


def test_k3_launcher_drops_the_na_cells_on_the_measured_leg():
    txt = (SH_DIR / "sh_table_test.sh").read_text()
    assert 'SURFACES="table_0p4572 table_0p635 table_0p6985 table_0p762 ground"' in txt        # legacy unchanged
    assert '[ "$RUN_PLANT" = "A15+B_hw1124" ] && SURFACES="table_0p4572 table_0p635 table_0p6985 table_0p762"' in txt
    assert 'SC="table_0p635__knee_folded,ground__rod_min,table_0p6985__random"' in txt
    assert "export SN_PLANT=$KRABBY_PLANT" in txt
