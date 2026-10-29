# SPDX-License-Identifier: BSD-3-Clause
"""Plant caps for the site terrain (site teacher DESIGN §3.9): ``mdp/site_reach.py`` and its record
``experiments/2026-10-28_site_teacher/fk_reach.json``.

Pinned: the grid constants; ``reach_limits()`` is deterministic, symmetric (mirror legs equal) and finite; every
cap in ``terrains/omni/site_terrains.py`` is <= its recomputed FK limit (a ladder top the plant cannot do fails the
suite) and equals ``caps_from_limits``; the JSON's schema, numbers and input hashes match a fresh computation (a
changed plant model makes the record stale and fails here); the CLI writes the same record.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
OMNI_MDP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/mdp"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(path: Path, name: str) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


reach = _load(OMNI_MDP / "site_reach.py", "crab_hex_omni_site_reach__test")
LIMITS = reach.reach_limits()


def _site_terrains():
    pytest.importorskip("trimesh", reason="terrains/utils.py imports trimesh")
    if str(FIXTURES) not in sys.path:
        sys.path.insert(0, str(FIXTURES))
    import gen_omni_ring_golden as golden  # noqa: PLC0415

    golden.load_terrain_modules()
    return golden._load_real_module("parkour_isaaclab.terrains.omni.site_terrains",
                                    golden.LIB / "terrains" / "omni" / "site_terrains.py")


def test_constants():
    assert (reach.H0_M, reach.YAW_SAMPLES, reach.HIP_ROD_SAMPLES, reach.KNEE_ROD_SAMPLES) == (1.05, 11, 41, 41)
    assert reach.ROD_WINDOW_M == (0.45, 0.65)
    assert (reach.RHO_BAND_M, reach.Z_MARGIN_M, reach.FLAT_Z_TOL_M, reach.PAD_WIDTH_M) == (0.25, 0.05, 0.02, 0.06)
    assert reach.LIMIT_KEYS == ("rise_max", "drop_max", "step_over_max", "gap_lateral_max", "gap_fore_aft_max")
    assert reach.FK_REACH_JSON.name == "fk_reach.json" and reach.FK_REACH_JSON.parent.name == "2026-10-28_site_teacher"
    assert all((reach._FWD_MDP / f).is_file() for f in reach.INPUT_FILES)
    # the path-loads registered nothing under a real dotted name
    assert not [m for m in sys.modules if m.startswith(("parkour_tasks.crab_hex_forward_task", "isaaclab"))
                and "crab_hex_foot_fk" in m]


def test_limits_shape_determinism_and_mirror_symmetry():
    assert LIMITS["h0"] == 1.05
    assert set(LIMITS["per_leg"]) == {"FL", "FR", "ML", "MR", "RL", "RR"}
    again = reach.reach_limits()
    assert again == LIMITS
    for leg, vals in LIMITS["per_leg"].items():
        assert all(math.isfinite(vals[k]) for k in reach.LIMIT_KEYS), leg
        assert vals["rho0"] > 0.0
    for a, b in (("FL", "FR"), ("ML", "MR"), ("RL", "RR"), ("FL", "RR")):
        for k in reach.LIMIT_KEYS:
            assert LIMITS["per_leg"][a][k] == pytest.approx(LIMITS["per_leg"][b][k], abs=1e-9), (a, b, k)
    for k in reach.LIMIT_KEYS:
        assert LIMITS["min"][k] == min(v[k] for v in LIMITS["per_leg"].values())
    # sanity of the physics: a rise limit above a drop limit is fine, but none may be negative; the step-over
    # (any reachable toe height) bounds the in-band rise
    m = LIMITS["min"]
    assert all(m[k] > 0.0 for k in reach.LIMIT_KEYS)
    assert m["step_over_max"] >= m["rise_max"]
    ax, ay = LIMITS["toe_envelope"]
    assert 0.5 < ax < 2.5 and 0.5 < ay < 2.5


def test_site_terrain_caps_are_within_the_plant_limits():
    st = _site_terrains()
    caps = reach.caps_from_limits(LIMITS)
    for name, rule in caps.items():
        assert getattr(st, name) <= rule["limit"] + 1e-12, name           # a cap the plant cannot do fails here
        assert getattr(st, name) == pytest.approx(rule["cap"]), name       # the literal = the recorded cap
        assert rule["cap"] <= rule["ladder_top"]
    assert st.DROP_CAP_M <= LIMITS["min"]["drop_max"]
    assert st.RISE_CAP_M <= LIMITS["min"]["rise_max"]
    assert st.GAP_CAP_M <= min(LIMITS["min"]["gap_lateral_max"], LIMITS["min"]["gap_fore_aft_max"])
    assert st.STRADDLE_CAP_M <= LIMITS["min"]["step_over_max"] - 0.05
    # the ladder tops the caps clamp are the PLAN's endpoints
    tops = {"DROP_CAP_M": st.LADDERS["ledge_down"]["height_m"][1], "RISE_CAP_M": st.LADDERS["ledge_up"]["height_m"][1],
            "GAP_CAP_M": st.LADDERS["trench"]["width_m"][1], "STRADDLE_CAP_M": st.LADDERS["straddle"]["height_m"][1]}
    assert {k: caps[k]["ladder_top"] for k in tops} == tops


def test_fk_reach_json_is_current():
    """The committed record equals a fresh computation (schema, numbers, the caps block, the input hashes)."""
    assert reach.FK_REACH_JSON.is_file(), "run `python mdp/site_reach.py` (CPU) to write fk_reach.json"
    rec = json.loads(reach.FK_REACH_JSON.read_text())
    assert set(rec) == {"h0", "grid", "per_leg", "min", "toe_envelope", "caps", "inputs_sha256"}
    assert rec["h0"] == LIMITS["h0"]
    assert rec["grid"] == {"yaw": 11, "hip_rod": 41, "knee_rod": 41, "rod_window_m": [0.45, 0.65]}
    for leg, vals in LIMITS["per_leg"].items():
        for k, v in vals.items():
            assert rec["per_leg"][leg][k] == pytest.approx(v, abs=1e-12), (leg, k)
    assert rec["min"] == pytest.approx(LIMITS["min"], abs=1e-12)
    assert rec["toe_envelope"] == pytest.approx(list(LIMITS["toe_envelope"]), abs=1e-12)
    caps = reach.caps_from_limits(LIMITS)
    assert set(rec["caps"]) == set(caps)
    for name, c in caps.items():
        r = rec["caps"][name]
        assert r["cap"] == pytest.approx(c["cap"]) and r["ladder_top"] == c["ladder_top"]
        assert r["limit"] == pytest.approx(c["limit"]) and r["clamped"] == c["clamped"]
        assert r["limit_keys"] == c["limit_keys"]
    assert rec["inputs_sha256"] == reach.inputs_sha256()


def test_cli_writes_the_record(tmp_path, capsys):
    out = tmp_path / "fk.json"
    assert reach.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(reach.FK_REACH_JSON.read_text())
    printed = capsys.readouterr().out
    assert "toe_envelope" in printed and "DROP_CAP_M" in printed
