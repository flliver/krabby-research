"""The construction-site teacher's measurement and campaign tooling (site teacher DESIGN §8, §10.2 W4; CPU only).

* the read-out: ``readout.py --f19`` reproduces F19's recorded ``sel`` numbers from F19's saved rows (skipped when the
  rows are not on this machine); row resolution, pairing and CI on synthetic stamps;
* the knob tables: every §1.2 parser round-trips ``parse(format(v)) == v`` (blank / off = None, malformed raises);
  the driver's ``knob_parsers()`` spreads all four, the whitelist / forbidden split, one dump check per var, each
  audited both ways on a synthetic config dump;
* the CPU eval forward (``teacher_load``) equals the harness's estimator write at the NETWORK offsets (v1 ``0:75 ->
  207:216``, v2 ``0:89 -> 952:961``); scan saliency = finite differences; IG completeness; the flat counterfactual;
* attribution: the per-kind hazard rules, the base-rate fallback, the hazard-caused verdict, scan visibility, the
  crash rule through W5's ``site_task_math`` (skipped until it lands);
* the manifest generator is deterministic and writes the DESIGN §8.4 rows; ``EVAL_CARRY`` gains the two layout keys
  with write-nothing defaults; the pipeline's ``row_strip`` reaches ``TP_STRIP_KEYS`` (``TP_ROW_DRY``) and ``gen``
  refuses a composed row env carrying a site key; ``site_row.sh`` keeps ``gate_row.sh``'s contract.

Tests that import ``omni_knobs`` (the driver, the pipeline's ``gen``) need W5's ``site_task_knobs.py``: skipped with a
message until it exists.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
CAMP = OMNI / "experiments/2026-10-28_site_teacher"
SCRIPTS = CAMP / "scripts"
TOOLS = OMNI / "experiments/tools"
TP = TOOLS / "pipeline"
PL = OMNI / "experiments/2026-10-16_task4_pipeline"
F19_LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr")
SITE_TASK_KNOBS_PY = OMNI / "config/crab_hex/site_task_knobs.py"
SITE_TASK_MATH_PY = OMNI / "mdp/site_task_math.py"
PY = sys.executable

#: W5's modules: a test that imports omni_knobs (or W5's math) waits for them (a stub registered under the loader's
#: module name -- a local pre-landing check -- counts too).
HAVE_W5_KNOBS = SITE_TASK_KNOBS_PY.is_file() or "crab_hex_omni_site_task_knobs" in sys.modules
HAVE_W5_MATH = SITE_TASK_MATH_PY.is_file() or "site_teacher_site_task_math" in sys.modules
needs_w5_knobs = pytest.mark.skipif(not HAVE_W5_KNOBS, reason="site_task_knobs.py (W5) not landed: omni_knobs cannot "
                                    "import, so the driver / pipeline halves are unchecked")
needs_w5_math = pytest.mark.skipif(not HAVE_W5_MATH, reason="site_task_math.py (W5) not landed: the crash rule is "
                                   "unchecked")


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


# The script modules are loaded under the names the scripts give each other (one identity per module).
@pytest.fixture(scope="module")
def AT():
    return _load(SCRIPTS / "attribution.py", "site_teacher_attribution")


@pytest.fixture(scope="module")
def TL():
    return _load(SCRIPTS / "teacher_load.py", "site_teacher_teacher_load")


@pytest.fixture(scope="module")
def PB():
    return _load(SCRIPTS / "probes.py", "site_teacher_probes")


@pytest.fixture(scope="module")
def RO():
    return _load(SCRIPTS / "readout.py", "site_teacher_readout")


@pytest.fixture(scope="module")
def MM():
    return _load(SCRIPTS / "make_site_manifest.py", "site_teacher_make_site_manifest")


@pytest.fixture(scope="module")
def OL():
    return _load(OMNI / "config/crab_hex/obs_layout.py", "site_teacher_obs_layout")


# ============================================================================== read-out
@pytest.mark.skipif(not F19_LR.is_dir(), reason=f"F19's saved rows are not on this machine ({F19_LR})")
def test_readout_f19_reproduces_the_recorded_sel_numbers(tmp_path):
    out = tmp_path / "f19.json"
    r = subprocess.run([PY, str(SCRIPTS / "readout.py"), "--f19", "--out", str(out)], capture_output=True, text=True,
                       timeout=900, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert r.stdout.strip().splitlines()[-1].startswith("F19CHECK OK")
    res = json.loads(out.read_text())
    assert res["self_check_ok"] and len(res["self_check"]) >= 90
    names = [c["check"] for c in res["self_check"]]
    assert any(n.startswith("sel.json block c28000 recomputed == recorded") for n in names)
    assert any(n.startswith("ranking == pipeline_state") for n in names)
    assert sum(n.startswith("prescreen c") for n in names) == 5
    assert res["roots"]["f19_lr"] == str(F19_LR)


def test_deep_diff_compares_to_the_tolerance(RO):
    assert RO.deep_diff({"a": [1.0, {"b": True}]}, {"a": [1.0 + 5e-13, {"b": True}]}) == []
    assert RO.deep_diff({"a": 1.0}, {"a": 1.0 + 1e-9})
    assert RO.deep_diff({"a": 1}, {"a": 1, "c": 2}) == ["/c: recomputed only"]
    assert RO.deep_diff({"a": [1, 2]}, {"a": [1]})[0] == "/a: length 2 != 1"
    assert RO.deep_diff({"a": True}, {"a": 1})                       # a bool is never a number
    assert RO.deep_diff({"a": float("nan")}, {"a": float("nan")}) == []


CROSS_R = 3.0                     # the synthetic site tile's crossing radius (one tile, origin (0, 0))


def _stamp(root: Path, name: str, scenario: str, es: int, completed, *, t="2026-10-28_12-00-00", rc=0, dirty=False,
           role="teacher", task="Isaac-Crab-Hex-Omni-Student-Play-v0", env_vars=None, code_sha="c",
           eval_sha="e", crossed=None, n_steps=10, rec_args=(), tile_d=0.5, manifest=None) -> Path:
    """A synthetic eval stamp. SITE rows (``site_*``) also get ``site_rec/layers.npz`` (one tile at the origin,
    ``tile_cross_r`` = :data:`CROSS_R`) and ``raw/episode_XX.npz`` root paths: a crossed episode (default: the
    completed ones) walks out to r = CROSS_R + 0.5, the others stay within 1 m of the spawn."""
    st = root / name / scenario / f"seed{es:03d}" / t
    (st / "raw").mkdir(parents=True)
    ns = list(n_steps) if hasattr(n_steps, "__len__") else [n_steps] * len(completed)
    eps = [{"env_index": i, "termination_reason": "schedule_complete" if c else "fall", "n_steps": ns[i]}
           for i, c in enumerate(completed)]
    (st / "scenario_metrics.json").write_text(json.dumps({"episodes": eps, "aggregate": {}}))
    (st / "run_meta.json").write_text(json.dumps({"role": role, "scenario_id": scenario, "task": task,
                                                   "checkpoint": f"/ck/{name}/model_1.pt", "num_envs": len(completed),
                                                   "env_vars": {"KRABBY_PLANT": "A15+B", **(env_vars or {})}}))
    (st / "summary.md").write_text("x\n")
    (st / "tp_row.json").write_text(json.dumps({"rc": rc, "env_seed": es, "env_file": "/e/x.env",
                                                 "stripped_keys": [], "by": "site_row.sh",
                                                 "rec_args": list(rec_args),
                                                 **({"manifest": manifest} if manifest is not None else {})}))
    (st / "code_state.json").write_text(json.dumps({"code_sha": code_sha, "eval_sha": eval_sha, "dirty": str(dirty)}))
    if scenario.startswith("site_"):
        cro = list(completed) if crossed is None else list(crossed)
        for i, c in enumerate(cro):
            r = np.linspace(0.0, CROSS_R + 0.5 if c else 0.9, 12)
            np.savez_compressed(st / "raw" / f"episode_{i:02d}.npz",
                                root_pos_w=np.stack([r, np.zeros_like(r), np.full_like(r, 1.05)], 1).astype(np.float32))
        (st / "site_rec").mkdir()
        k = np.zeros((126, 126), np.int8)
        np.savez_compressed(st / "site_rec" / "layers.npz", kind=k, level=k.astype(np.int16),
                            tile_d=np.full((1, 1), tile_d, np.float32), terrain_origins=np.zeros((1, 1, 3), np.float32),
                            tile_cross_r=np.full((1, 1), CROSS_R, np.float32))
    return st


def test_row_resolution_and_paired_ci_on_synthetic_stamps(RO, tmp_path):
    rng = np.random.default_rng(0)
    a = rng.random(100) < 0.8
    b = rng.random(100) < 0.6
    _stamp(tmp_path, "NEW", "site_pits__omni", 1, a)
    _stamp(tmp_path, "TST", "site_pits__omni", 1, b)
    ra = RO.row(tmp_path, "NEW", "site_pits__omni", 1, ckpt="model_1.pt")
    rb = RO.row(tmp_path, "TST", "site_pits__omni", 1)
    assert ra["status"] == rb["status"] == "OK", (ra["problems"], rb["problems"])
    assert RO.row(tmp_path, "NEW", "site_pits__omni", 1, ckpt="model_2.pt")["status"] == "BAD"
    assert RO.row(tmp_path, "NEW", "site_pits__omni", 2)["status"] == "MISSING"
    p = RO.paired(RO.eps(ra), RO.eps(rb), "x")
    assert p["n"] == 100 and abs(p["diff"] - (a.mean() - b.mean())) < 1e-12
    se = RO.TH.paired_completion_se(RO.eps(ra), RO.eps(rb))
    assert p["se"] == se and p["ci95"] == [p["diff"] - 1.96 * se, p["diff"] + 1.96 * se]
    assert RO.paired({0: True, 1: True}, {0: False, 1: True}, "n")["le_noise"] is False
    assert RO.paired({i: True for i in range(100)}, {**{i: True for i in range(96)}, 96: 0, 97: 0, 98: 0, 99: 0},
                     "n")["le_noise"] is True                                   # 0.04 is never an effect
    with pytest.raises(RO.KeySetError):
        RO.paired({0: True}, {1: True}, "keys")
    # pooled keys carry the row and the env seed
    k = RO.keyed({("s", 1): ra, ("s", 2): ra})
    assert len(k) == 200 and ("s", 2, 99) in k
    # a second complete stamp makes the slot ambiguous; a dirty or failed row is BAD
    _stamp(tmp_path, "NEW", "site_pits__omni", 1, a, t="2026-10-28_13-00-00")
    assert RO.row(tmp_path, "NEW", "site_pits__omni", 1)["status"] == "BAD"
    _stamp(tmp_path, "D", "site_pits__omni", 1, a, dirty=True)
    assert "code_state dirty True" in RO.row(tmp_path, "D", "site_pits__omni", 1)["problems"]
    _stamp(tmp_path, "F", "site_pits__omni", 1, a, rc=8)
    assert RO.row(tmp_path, "F", "site_pits__omni", 1)["status"] == "BAD"


def test_gate_c_on_synthetic_rows_and_incomplete_elsewhere(RO, tmp_path):
    th = RO.thresholds_template()
    th["primary"] = ["site_pits__omni"]
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    rng = np.random.default_rng(4)
    for es in (1, 2):
        _stamp(tmp_path, "NEW", "site_pits__omni", es, rng.random(100) < 0.9, t=f"2026-10-28_1{es}-00-00")
        _stamp(tmp_path, "NEW", "site_pits__omni_flat", es, rng.random(100) < 0.3, t=f"2026-10-28_1{es}-00-00")
        _stamp(tmp_path, "TST", "site_pits__omni", es, rng.random(100) < 0.4, t=f"2026-10-28_1{es}-00-00")
        _stamp(tmp_path, "TST", "site_pits__omni_flat", es, rng.random(100) < 0.35, t=f"2026-10-28_1{es}-00-00")
    ctx = RO.Ctx(th, tmp_path)
    g = RO.ablation_gap(ctx, "new", ["site_pits__omni"], (1, 2))
    assert g["status"] == "OK" and g["pooled"]["n"] == 200 and set(g["per_es"]) == {"es1", "es2"}
    c = RO.gate_c(ctx)
    # every effect line holds; the suite validity row is missing -> gate c is INCOMPLETE (never a gap FAIL)
    assert c["conditions"]["pooled gap >= 0.2"] and c["conditions"]["gap >= T* gap + 0.2"]
    assert c["validity_suite"]["status"] == "INCOMPLETE" and c["status"] == "INCOMPLETE"
    res = RO.gates_mode(ctx, "es12")
    assert res["verdicts"]["c"] == "INCOMPLETE" and res["verdicts"]["d"] == "INCOMPLETE"
    assert res["verdicts"]["e"] == "INCOMPLETE" and res["verdicts"]["a"] == "INCOMPLETE"
    assert res["verdicts"]["secondary"] == "REPORT"
    assert RO.replication_mode(ctx)["verdicts"]["b"] == "INCOMPLETE"


def _suite_stamp(root: Path, name: str, scenario: str, es: int, surv, t="2026-10-28_12-00-00"):
    """The minimum gate c's suite validity read needs: a stamp the row() checks accept + a monkeypatched
    ``suite_surv`` (the suite episode parser is pipeline code, exercised elsewhere)."""
    st = _stamp(root, name, scenario, es, surv, t=t)
    return st


def test_gate_c_validity_is_its_own_verdict(RO, tmp_path, monkeypatch):
    th = RO.thresholds_template()
    th["primary"] = ["site_pits__omni"]
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    rng = np.random.default_rng(14)
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_pits__omni", es, rng.random(100) < 0.9, t=t)
        _stamp(tmp_path, "NEW", "site_pits__omni_flat", es, rng.random(100) < 0.3, t=t)
        _stamp(tmp_path, "TST", "site_pits__omni", es, rng.random(100) < 0.4, t=t)
        _stamp(tmp_path, "TST", "site_pits__omni_flat", es, rng.random(100) < 0.35, t=t)
        _suite_stamp(tmp_path, "NEW", "suite__omni", es, [True] * 20, t=t)
        _suite_stamp(tmp_path, "NEW", "suite__omni_flat", es, [True] * 20, t=t)
    ctx = RO.Ctx(th, tmp_path)
    # the suite flat twin survives 20 % less -> validity fails -> ABLATION_INVALID, whatever the gap conditions say
    monkeypatch.setattr(RO, "suite_surv", lambda r: {i: (i % 5 != 0 if r["scenario"].endswith("_flat") else True)
                                                     for i in range(20)})
    c = RO.gate_c(ctx)
    assert c["status"] == "ABLATION_INVALID" and c["validity_pass"] is False
    assert c["conditions"]["pooled gap >= 0.2"]
    monkeypatch.setattr(RO, "suite_surv", lambda r: {i: True for i in range(20)})
    RO._CACHE.clear()
    c = RO.gate_c(ctx)
    assert c["validity_pass"] is True and c["status"] in ("PASS", "FAIL")


def test_gate_b_counts_only_crossed_completions(RO, tmp_path, monkeypatch):
    """A completion that never crosses its tile's hazard is not a gain (CHARTER 2026-10-29 STOP 0)."""
    monkeypatch.setattr(RO, "track_ratio_median", lambda stamps, keep=None: None)    # no hold metrics here
    th = RO.thresholds_template()
    th["primary"] = ["site_pits__omni"]
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_b"]["track_line"] = {"site_pits__omni": 0.70}
    comp = [True] * 90 + [False] * 10
    cro = [True] * 50 + [False] * 50                 # 40 of the 90 completions stayed inside the ring (refusals)
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_pits__omni", es, comp, crossed=cro, t=t)
        _stamp(tmp_path, "TST", "site_pits__omni", es, [False] * 100, t=t)
    ctx = RO.Ctx(th, tmp_path)
    r = ctx.r("new", "site_pits__omni", 1)
    assert sum(RO.crossed_of(r).values()) == 50 and sum(RO.success_of(r).values()) == 50
    b = RO.gate_b(ctx)
    assert b["statistic"] == "completed_and_crossed"
    assert abs(b["pooled"]["diff"] - 0.50) < 1e-12                       # not the 0.90 plain-completion gain
    assert abs(b["completion_report"]["pooled"]["diff"] - 0.90) < 1e-12
    # the co-gate runs on the confirmation path too (no tracking metrics here -> its condition fails closed)
    bc = RO.gate_b(ctx, ess=(1, 2), confirm=True)
    assert "site_pits__omni track ratio >= line" in bc["conditions"]


def test_pairing_checks_terrain_spawns_and_recorders(RO, tmp_path):
    th = RO.thresholds_template()
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    comp = [True] * 10
    _stamp(tmp_path, "NEW", "site_pits__omni", 1, comp, rec_args=("--banks",))
    _stamp(tmp_path, "TST", "site_pits__omni", 1, comp, rec_args=("--banks",))
    _stamp(tmp_path, "NEW", "site_pits__omni", 2, comp, rec_args=())
    _stamp(tmp_path, "TST", "site_pits__omni", 2, comp, rec_args=("--banks",))       # recorder mismatch at es2
    _stamp(tmp_path, "NEW", "site_trench__omni", 1, comp)
    _stamp(tmp_path, "TST", "site_trench__omni", 1, comp, tile_d=0.9)               # a different terrain draw
    ctx = RO.Ctx(th, tmp_path)
    assert RO.compare(ctx, "new", "tstar", ["site_pits__omni"], (1,))["status"] == "OK"
    c = RO.compare(ctx, "new", "tstar", ["site_pits__omni"], (2,))
    assert c["status"] == "INVALID" and "launcher / recorder differ" in c["why"][0]
    c = RO.compare(ctx, "new", "tstar", ["site_trench__omni"], (1,))
    assert c["status"] == "INVALID" and "layers tile_d differ" in c["why"][0]


def test_gate_e_drops_step0_deaths_and_requires_equal_sets(RO, tmp_path, monkeypatch):
    th = RO.thresholds_template()
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_e"]["crash_n"] = 50.0
    ns = [1, 1] + [10] * 18                                                   # envs 0, 1 die at the reset frame
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_blockers__omni", es, [False, False] + [True] * 18, n_steps=ns, t=t)
        _stamp(tmp_path, "TST", "site_blockers__omni", es, [False, False] + [True] * 18, n_steps=ns, t=t)
    monkeypatch.setattr(RO, "attribution_of", lambda ctx, r, crash_n: {"crash": {"per_episode": {
        i: {"crash": (r["name"] == "TST" and i % 2 == 0)} for i in range(20)}}})
    ctx = RO.Ctx(th, tmp_path)
    e = RO.gate_e(ctx)
    assert e["step0_dead"] == {"es1": [0, 1], "es2": [0, 1]}
    assert e["crash"]["n"] == 36 and e["falls"]["n"] == 36 and e["falls"]["a"] == 0.0
    assert e["crash"]["a"] == 0.0 and abs(e["crash"]["b"] - 0.5) < 1e-12
    assert e["status"] == "PASS"
    # one extra step-0 death on the new arm: the UNION {0, 1, 2} is left out of both arms (asymmetry 1 <= 2)
    sm = tmp_path / "NEW" / "site_blockers__omni" / "seed001"
    for st in sorted(sm.glob("2026-10-28_1[0-8]*")):
        (st / "summary.md").unlink()                                          # only the newest stamp is complete
    _stamp(tmp_path, "NEW", "site_blockers__omni", 1, [False] * 3 + [True] * 17, n_steps=[1] * 3 + [10] * 17,
           t="2026-10-28_19-00-00")
    RO._CACHE.clear()
    e = RO.gate_e(RO.Ctx(th, tmp_path))
    assert e["step0_dead"]["es1"] == [0, 1, 2] and e["step0_asymmetric"]["es1"] == [2] and e["crash"]["n"] == 35
    # more than STEP0_ASYM_MAX asymmetric deaths: an invalid pairing
    (sm / "2026-10-28_19-00-00" / "summary.md").unlink()
    _stamp(tmp_path, "NEW", "site_blockers__omni", 1, [False] * 5 + [True] * 15, n_steps=[1] * 5 + [10] * 15,
           t="2026-10-28_20-00-00")
    RO._CACHE.clear()
    assert RO.gate_e(RO.Ctx(th, tmp_path))["status"] == "INVALID"


def test_gate_e_refuses_unlike_recorders(RO, tmp_path, monkeypatch):
    th = RO.thresholds_template()
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_e"]["crash_n"] = 50.0
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_blockers__omni", es, [True] * 10, t=t, rec_args=())
        _stamp(tmp_path, "TST", "site_blockers__omni", es, [True] * 10, t=t, rec_args=("--banks",) if es == 1 else ())
    monkeypatch.setattr(RO, "attribution_of", lambda ctx, r, crash_n: {"crash": {"per_episode": {
        i: {"crash": False, "fall": False} for i in range(10)}}})
    e = RO.gate_e(RO.Ctx(th, tmp_path))
    assert e["status"] == "INVALID" and "launcher / recorder differ" in e["why"][0]


# ---- thresholds v1.1 (CHARTER 2026-10-30 "STOP 1b decisions", decision 1: gate e reads its relative lines only)
V1_SHA256_FROZEN = "98f2ea0ac0cd42e53e3ead95becef71dc3715216ae0b29f4f3e1478a3007f612"


@pytest.fixture(scope="module")
def MK11():
    return _load(SCRIPTS / "make_thresholds_v1_1.py", "site_teacher_make_thresholds_v1_1")


def test_thresholds_v1_stays_byte_identical_and_v1_1_differs_only_in_gate_e_abs_line(RO, MK11):
    import hashlib
    v1p, v11p = CAMP / "thresholds_site_v1.json", CAMP / "thresholds_site_v1_1.json"
    assert hashlib.sha256(v1p.read_bytes()).hexdigest() == V1_SHA256_FROZEN == MK11.V1_SHA256
    assert RO.THRESHOLDS_V1 == v1p and RO.THRESHOLDS == v11p                  # the read-out defaults to v1.1
    proof = MK11.check()
    assert proof["ok"], proof["problems"]
    v1, v11 = json.loads(v1p.read_text()), json.loads(v11p.read_text())
    body = {k: v for k, v in v11.items() if k != "provenance"}
    assert MK11.leaf_diff(v1, body) == [{"path": ["gate_e", "abs_line"], "op": "changed", "v1": 0.1, "v1_1": None}]
    assert set(v11) - set(v1) == {"provenance"} and v11["provenance"]["derived_from"]["sha256"] == V1_SHA256_FROZEN
    assert {k: v for k, v in v11["gate_e"].items() if k != "abs_line"} == \
        {k: v for k, v in v1["gate_e"].items() if k != "abs_line"}                      # relative lines + crash_n kept
    # the diff is key-by-key: any other moved leaf would be listed
    other = copy.deepcopy(body)
    other["gate_e"]["falls_floor"] = 0.06
    assert len(MK11.leaf_diff(v1, other)) == 2


def _gate_e_rows(RO, tmp_path, monkeypatch, *, crash_new, crash_tst, fall_new=(), fall_tst=(), n=100):
    """Blocker rows es1-2, ``n`` envs; crash / fall = env indices in the given sets (both seeds alike)."""
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_blockers__omni", es, [i not in fall_new for i in range(n)], t=t)
        _stamp(tmp_path, "TST", "site_blockers__omni", es, [i not in fall_tst for i in range(n)], t=t)
    monkeypatch.setattr(RO, "attribution_of", lambda ctx, r, crash_n: {"crash": {"per_episode": {
        i: {"crash": i in (crash_new if r["name"] == "NEW" else crash_tst)} for i in range(n)}}})
    RO._CACHE.clear()


def _th_with_gate_e(RO, path: Path) -> dict:
    th = RO.thresholds_template()
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_e"] = json.loads(path.read_text())["gate_e"]
    return th


ABS_CRASH = "crash <= 0.1 (absolute)"
REL_CRASH = "crash <= T* + max(floor, se_mult SE)"
REL_FALLS = "falls <= T* + max(falls_floor, se_mult SE)"


def test_gate_e_v1_1_passes_a_case_v1_fails_only_on_the_absolute_line(RO, tmp_path, monkeypatch):
    half = set(range(0, 100, 2))                                               # both arms crash in 50 % (> 10 %)
    _gate_e_rows(RO, tmp_path, monkeypatch, crash_new=half, crash_tst=half)
    e1 = RO.gate_e(RO.Ctx(_th_with_gate_e(RO, RO.THRESHOLDS_V1), tmp_path))
    assert e1["conditions"] == {REL_CRASH: True, ABS_CRASH: False, REL_FALLS: True} and e1["status"] == "FAIL"
    assert "absolute_line" not in e1                                           # v1's output is unchanged
    e11 = RO.gate_e(RO.Ctx(_th_with_gate_e(RO, RO.THRESHOLDS), tmp_path))
    assert e11["conditions"] == {REL_CRASH: True, REL_FALLS: True} and e11["status"] == "PASS"
    assert "dropped" in e11["absolute_line"]
    assert e11["crash"] == e1["crash"] and e11["falls"] == e1["falls"]          # same numbers, one condition fewer


def test_gate_e_v1_1_still_fails_on_either_relative_line(RO, tmp_path, monkeypatch):
    v11 = _th_with_gate_e(RO, RO.THRESHOLDS)
    # crash: new 0.50 vs T* 0.20 (+0.30, far above max(0.04, 2 SE))
    _gate_e_rows(RO, tmp_path / "c", monkeypatch, crash_new=set(range(0, 100, 2)), crash_tst=set(range(0, 100, 5)))
    e = RO.gate_e(RO.Ctx(v11, tmp_path / "c"))
    assert e["conditions"] == {REL_CRASH: False, REL_FALLS: True} and e["status"] == "FAIL"
    # falls: crash equal (0.0) but new falls in 30 % vs T* 0 %
    _gate_e_rows(RO, tmp_path / "f", monkeypatch, crash_new=set(), crash_tst=set(), fall_new=set(range(30)))
    e = RO.gate_e(RO.Ctx(v11, tmp_path / "f"))
    assert e["conditions"] == {REL_CRASH: True, REL_FALLS: False} and e["status"] == "FAIL"
    assert abs(e["falls"]["diff"] - 0.30) < 1e-12


def test_gate_e_absent_abs_line_key_is_not_a_silent_drop(RO, tmp_path, monkeypatch):
    _gate_e_rows(RO, tmp_path, monkeypatch, crash_new=set(), crash_tst=set())
    th = _th_with_gate_e(RO, RO.THRESHOLDS)
    del th["gate_e"]["abs_line"]                                               # only an explicit null drops it
    e = RO.guarded("e", RO.gate_e, RO.Ctx(th, tmp_path))
    assert e["status"] == "INCOMPLETE" and "abs_line" in e["why"][0]


# ---- thresholds v1.2 (CHARTER 2026-10-30 "Trench-rung decision": gate the shallow rows at step 9, a gate-a line)
V1_1_SHA256_FROZEN = "dcb068d558f5f4f22fcd17841fa86b662e96b15a96cbb6f60b3edd228e2dd95b"
SHALLOW = ("site_trench_d00_03__omni", "site_ledge_down_d00_03__omni")
LOWBAND_MANIFEST = "/m/manifests/scenarios_site_lowband.yaml"


@pytest.fixture(scope="module")
def MK12():
    return _load(SCRIPTS / "make_thresholds_v1_2.py", "site_teacher_make_thresholds_v1_2")


@pytest.fixture(scope="module")
def R12(RO):
    """The step-9 shallow gate lives in ``readout_v1_2.py`` on top of readout.py (results/r7/CHECK.md B1: readout.py
    is pinned by the frozen step-8 early line, so it keeps its frozen bytes)."""
    return _load(SCRIPTS / "readout_v1_2.py", "site_teacher_readout_v1_2")


def test_thresholds_v1_2_is_v1_1_plus_the_shallow_line_and_v1_1_is_unchanged(RO, R12, MK11, MK12, tmp_path):
    import hashlib
    v1p, v11p, v12p = (CAMP / f"thresholds_site_{v}.json" for v in ("v1", "v1_1", "v1_2"))
    # v1 and v1.1 byte for byte as frozen / built; readout_v1_2 defaults to v1.2 and still names v1 / v1.1
    assert hashlib.sha256(v1p.read_bytes()).hexdigest() == V1_SHA256_FROZEN == MK12.V1_SHA256
    assert hashlib.sha256(v11p.read_bytes()).hexdigest() == V1_1_SHA256_FROZEN == MK12.V1_1_SHA256
    assert MK11.check()["ok"]
    assert R12.THRESHOLDS == v12p and R12.THRESHOLDS_V1_1 == v11p and R12.THRESHOLDS_V1 == v1p
    assert RO.THRESHOLDS == v11p                                   # readout.py itself stays at v1.1 (frozen)
    proof = MK12.check()
    assert proof["ok"], proof["problems"]
    v11, v12 = json.loads(v11p.read_text()), json.loads(v12p.read_text())
    b11 = {k: v for k, v in v11.items() if k != "provenance"}
    b12 = {k: v for k, v in v12.items() if k != "provenance"}
    d = MK12.leaf_diff(b11, b12)
    assert [(x["op"], x["path"]) for x in d] == [("added", ["gate_a", "shallow_rows"])]
    sh = d[0]["v1_1"]
    assert sh["rows"] == {SHALLOW[0]: [1, 2], SHALLOW[1]: [1, 2]} and sh["statistic"] == "completion"
    assert (sh["floor"], sh["se_mult"], sh["replication"]) == (0.05, 2.0, False)
    assert sh["manifest"] == "scenarios_site_lowband.yaml" and sh["teachers"] == ["new", "tstar"]
    assert sh["launcher"] == {"1": {"by": "site_row.sh", "rec_args": ["--banks"]},
                              "2": {"by": "site_row.sh", "rec_args": []}}
    # every v1.1 leaf is v1.2's (the gate a field / suite / payload lines, gate e's v1.1 null, version, frozen_at)
    del b12["gate_a"]["shallow_rows"]
    assert b12 == b11 and MK12.leaf_diff(b11, b12) == []
    assert v12["provenance"]["previous"] == v11["provenance"]
    assert v12["provenance"]["derived_from"]["sha256"] == V1_1_SHA256_FROZEN
    assert "Trench-rung decision" in v12["provenance"]["charter_entry"]
    # the diff is key-by-key: another moved leaf would be listed; the builder refuses to overwrite
    other = json.loads(v12p.read_text())                                       # fresh (b12 above was edited)
    other.pop("provenance")
    other["gate_a"]["floor"] = 0.06
    assert len(MK12.leaf_diff(b11, other)) == 2
    assert MK12.main(["--out", str(v12p)]) == 1
    out = tmp_path / "v12.json"
    assert MK12.main(["--out", str(out)]) == 0 and out.read_bytes() == v12p.read_bytes()      # deterministic


def _shallow_th(RO, R12, path: Path | None = None) -> dict:
    th = RO.thresholds_template()
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_a"]["shallow_rows"] = json.loads((path or R12.THRESHOLDS).read_text())["gate_a"]["shallow_rows"]
    return th


def _shallow_rows(tmp_path, comp_new, comp_tst, *, skip=(), banks=None, manifest=LOWBAND_MANIFEST, who="NEW",
                  with_tstar=True):
    """Both shallow rows, es1-2, for ``who`` and T* (unless ``with_tstar`` False): ``comp_*[scenario]`` = per-episode
    completion (both seeds alike); es1 ``--banks``, es2 none (``banks`` overrides per es); ``skip`` = (name, scenario,
    es) slots left out."""
    arms = ((who, comp_new), ("TST", comp_tst)) if with_tstar else ((who, comp_new),)
    for sc in SHALLOW:
        for es in (1, 2):
            ra = ("--banks",) if (banks or {}).get(es, es == 1) else ()
            for name, comp in arms:
                if (name, sc, es) not in skip:
                    _stamp(tmp_path, name, sc, es, comp[sc], t=f"2026-10-30_1{es}-00-00", rec_args=ra,
                           manifest=manifest)
    sys.modules["site_teacher_readout"]._CACHE.clear()                       # the RO fixture's module


def _line(a: dict, sc: str) -> dict:
    return next(x for x in a["lines"] if x["id"] == f"a.shallow.{sc}")


def test_shallow_line_passes_on_no_regression_and_fails_on_a_regression(RO, R12, tmp_path):
    n = 100
    tst = {SHALLOW[0]: [i < 80 for i in range(n)], SHALLOW[1]: [i < 97 for i in range(n)]}
    # trench: new completes 60 of T*'s 80 (-0.20, far below max(0.05, 2 SE)); ledge_down: identical to T*
    new = {SHALLOW[0]: [i < 60 for i in range(n)], SHALLOW[1]: list(tst[SHALLOW[1]])}
    _shallow_rows(tmp_path, new, tst)
    ctx = RO.Ctx(_shallow_th(RO, R12), tmp_path)
    a = R12.gate_a(ctx, only=("shallow",))
    tr, ld = _line(a, SHALLOW[0]), _line(a, SHALLOW[1])
    assert tr["status"] == "FAIL" and ld["status"] == "PASS" and a["status"] == "FAIL"
    assert a["fail_lines"] == [f"a.shallow.{SHALLOW[0]}"]
    assert tr["env_seeds"] == [1, 2] and tr["n"] == 2 * n and set(tr["per_es"]) == {"es1", "es2"}   # pooled es1-2
    assert abs(tr["diff"] + 0.20) < 1e-12 and abs(tr["new"] - 0.60) < 1e-12 and abs(tr["tstar"] - 0.80) < 1e-12
    # the line is readout.paired's: SE = thresholds.paired_completion_se on (scenario, es, env_index) keys
    k_new = {(SHALLOW[0], es, i): v for es in (1, 2) for i, v in enumerate(new[SHALLOW[0]])}
    k_tst = {(SHALLOW[0], es, i): v for es in (1, 2) for i, v in enumerate(tst[SHALLOW[0]])}
    assert tr["se"] == RO.TH.paired_completion_se(k_new, k_tst)
    assert tr["margin"] == max(0.05, 2.0 * tr["se"]) and abs(tr["line"] - (0.80 - tr["margin"])) < 1e-12
    assert len(tr["slots"]) == 4 and "new site_trench_d00_03__omni es1 (site_row.sh --banks)" in tr["slots"]
    di = R12.a_decision_inputs(ctx, a, "new")
    assert di["a_fails_includes_shallow"] is True and di["shallow_rows_not_ok"] == []
    assert len(di["shallow_rows_required"]) == 8                                 # 2 rows x es1-2 x {new, T*}


def test_shallow_line_floor_and_se_margins(RO, R12, tmp_path):
    n = 100
    every = [True] * n
    # floor binds (paired, low SE): -0.04 passes, -0.06 fails (2 SE < 0.05 in both)
    _shallow_rows(tmp_path / "f", {SHALLOW[0]: [i >= 4 for i in range(n)], SHALLOW[1]: [i >= 6 for i in range(n)]},
                  {SHALLOW[0]: every, SHALLOW[1]: every})
    a = R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "f"), only=("shallow",))
    l4, l6 = _line(a, SHALLOW[0]), _line(a, SHALLOW[1])
    assert l4["margin"] == l6["margin"] == 0.05 and 2 * l4["se"] < 0.05 and 2 * l6["se"] < 0.05
    assert (l4["status"], l6["status"]) == ("PASS", "FAIL")
    # SE binds: -0.08 on 96 discordant pairs (2 SE ~ 0.097 > 0.08) passes although the floor alone would fail it
    tst = [i < 60 for i in range(n)]
    new = [28 <= i < 80 for i in range(n)]                                    # 52 vs 60 per seed
    _shallow_rows(tmp_path / "s", {SHALLOW[0]: new, SHALLOW[1]: every}, {SHALLOW[0]: tst, SHALLOW[1]: every})
    ls = _line(R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "s"), only=("shallow",)), SHALLOW[0])
    assert abs(ls["diff"] + 0.08) < 1e-12 and ls["margin"] > 0.08 and ls["status"] == "PASS"


def test_shallow_line_incomplete_and_invalid(RO, R12, tmp_path):
    n = 50
    same = {sc: [i % 3 != 0 for i in range(n)] for sc in SHALLOW}
    # a missing T* row (ledge_down es2): that line INCOMPLETE, never a PASS; the other line still reads
    _shallow_rows(tmp_path / "m", same, same, skip={("TST", SHALLOW[1], 2)})
    ctx = RO.Ctx(_shallow_th(RO, R12), tmp_path / "m")
    a = R12.gate_a(ctx, only=("shallow",))
    assert _line(a, SHALLOW[1])["status"] == "INCOMPLETE" and _line(a, SHALLOW[0])["status"] == "PASS"
    assert a["status"] == "INCOMPLETE"
    assert R12.a_decision_inputs(ctx, a, "new")["shallow_rows_not_ok"] == [
        f"TST {SHALLOW[1]} es2: MISSING"]
    # like-for-like launcher rule: es2 with --banks on BOTH arms (alike, so pairing_problems passes) is INVALID
    _shallow_rows(tmp_path / "b", same, same, banks={1: True, 2: True})
    a = R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "b"), only=("shallow",))
    ln = _line(a, SHALLOW[0])
    assert ln["status"] == "INVALID" and any("!= declared site_row.sh []" in w for w in ln["why"])
    # ... es1 without banks on both arms: INVALID too
    _shallow_rows(tmp_path / "nb", same, same, banks={1: False, 2: False})
    assert _line(R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "nb"), only=("shallow",)), SHALLOW[1])["status"] == \
        "INVALID"
    # a row from another manifest: INVALID
    _shallow_rows(tmp_path / "x", same, same, manifest="/m/manifests/scenarios_site.yaml")
    ln = _line(R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "x"), only=("shallow",)), SHALLOW[0])
    assert ln["status"] == "INVALID" and any("is not scenarios_site_lowband.yaml" in w for w in ln["why"])
    # unlike arms at es1 (new without banks, T* with): the pairing check's INVALID
    _shallow_rows(tmp_path / "u", same, same, skip={("NEW", sc, 1) for sc in SHALLOW})
    for sc in SHALLOW:
        _stamp(tmp_path / "u", "NEW", sc, 1, same[sc], t="2026-10-30_11-00-00", manifest=LOWBAND_MANIFEST)
    RO._CACHE.clear()
    ln = _line(R12.gate_a(RO.Ctx(_shallow_th(RO, R12), tmp_path / "u"), only=("shallow",)), SHALLOW[0])
    assert ln["status"] == "INVALID" and "launcher / recorder differ" in ln["why"][0]


def test_shallow_line_is_gate_a_for_seed_a_and_not_replicated_by_seed_b(RO, R12, tmp_path, monkeypatch):
    n = 100
    tst = {sc: [i < 90 for i in range(n)] for sc in SHALLOW}
    bad = {sc: [i < 60 for i in range(n)] for sc in SHALLOW}
    _shallow_rows(tmp_path, bad, tst)
    _shallow_rows(tmp_path, bad, tst, who="NEWB", with_tstar=False)
    th = _shallow_th(RO, R12)
    th["gate_a"]["field_rows"] = {}
    # every other gate-a line passes: "a fails" is the shallow line alone (gates_mode, seed A)
    ok_line = lambda name: (lambda ctx, who: {"id": name, "status": "PASS"})  # noqa: E731
    monkeypatch.setattr(RO, "gate_a_suite", lambda ctx, who: [{"id": "a.suite.x", "status": "PASS"}])
    monkeypatch.setattr(RO, "gate_a_side22", ok_line("a.side22"))
    monkeypatch.setattr(RO, "gate_a_payload", lambda ctx: {"id": "a.payload", "status": "PASS"})
    ctx = RO.Ctx(th, tmp_path)
    res = R12.gates_mode(ctx, "es12")
    assert res["verdicts"]["a"] == "FAIL" and res["decision_inputs"]["a_status"] == "FAIL"
    assert res["decision_inputs"]["a_fail_lines"] == [f"a.shallow.{sc}" for sc in SHALLOW]
    assert res["decision_inputs"]["a_fails_includes_shallow"] is True
    # seed B: b, c, e and a's field_hard / suite lines only (PLAN Gates "replication"); v1.2 says replication false
    assert R12.replication_lines(th) == ("field_hard__omni", "suite")
    rep = R12.replication_mode(ctx)
    assert not any(x["id"].startswith("a.shallow.") for x in rep["a"]["lines"]) and rep["a"]["status"] == "PASS"
    # the flag is honoured if a future file sets it
    th2 = copy.deepcopy(th)
    th2["gate_a"]["shallow_rows"]["replication"] = True
    rep2 = R12.replication_mode(RO.Ctx(th2, tmp_path))
    assert rep2["a"]["status"] == "FAIL" and _line(rep2["a"], SHALLOW[0])["slots"][0].startswith("new_b ")


def test_readout_default_is_v1_2_and_v1_v1_1_have_no_shallow_line(RO, R12, tmp_path):
    """readout_v1_2's CLI defaults to v1.2 (gate a carries the shallow lines, INCOMPLETE without rows); v1 and v1.1
    still read gate a without them, but only with --allow-no-shallow. readout.py stays frozen (B1)."""
    assert R12.shallow_row_slots(json.loads(R12.THRESHOLDS.read_text())) and len(
        R12.shallow_row_slots(json.loads(R12.THRESHOLDS.read_text()))) == 8
    for path, want in ((None, True), (R12.THRESHOLDS_V1_1, False), (R12.THRESHOLDS_V1, False)):
        out = tmp_path / f"g{want}{path.name if path else ''}.json"
        argv = ["--gates", "es12", "--rows-root", str(tmp_path / "empty"), "--out", str(out)]
        if path is not None:
            with pytest.raises(SystemExit, match="no gate_a.shallow_rows"):
                R12.main(argv + ["--thresholds", str(path)])
            argv += ["--thresholds", str(path), "--allow-no-shallow"]
        assert R12.main(argv) == 0
        res = json.loads(out.read_text())
        assert res["roots"]["thresholds"] == str(path or R12.THRESHOLDS)
        ids = [x["id"] for x in res["a"]["lines"]]
        assert any(i.startswith("a.shallow.") for i in ids) is want, ids
        assert "a.field_hard__omni" in ids and res["verdicts"]["a"] == "INCOMPLETE"
        assert bool(res["decision_inputs"]["shallow_rows_required"]) is want


def test_shallow_gate_leaves_readout_frozen_and_only_adds_lines(RO, R12, tmp_path):
    """results/r7/CHECK.md B1: the shallow gate is NOT in readout.py (pinned by step8_early_lines.json); readout_v1_2's
    gate a = readout's gate a, line for line, with the shallow lines inserted after the suite lines."""
    import hashlib
    frozen = json.loads((CAMP / "step8_early_lines.json").read_text())["sha256"]["readout.py"]
    assert hashlib.sha256((SCRIPTS / "readout.py").read_bytes()).hexdigest() == frozen
    assert not any(hasattr(RO, f) for f in ("gate_a_shallow", "shallow_row_slots", "a_decision_inputs",
                                             "replication_lines", "THRESHOLDS_V1_1"))
    assert R12.RO is RO                                       # one shared readout instance (early_read's name)
    th = _shallow_th(RO, R12)
    ctx = RO.Ctx(th, tmp_path / "empty")
    base, ext = RO.gate_a(ctx), R12.gate_a(ctx)
    ids_b, ids_e = [x["id"] for x in base["lines"]], [x["id"] for x in ext["lines"]]
    sh = [f"a.shallow.{sc}" for sc in SHALLOW]
    assert ids_e == ids_b[:-2] + sh + ids_b[-2:] and ids_b[-2:] == ["a.side22", "a.payload"]
    assert [x for x in ext["lines"] if not x["id"].startswith("a.shallow.")] == base["lines"]
    # without the block (v1.1) the two are identical apart from fail_lines
    th11 = json.loads(R12.THRESHOLDS_V1_1.read_text())
    th11["names"] = th["names"]
    c11 = RO.Ctx(th11, tmp_path / "empty")
    e11 = R12.gate_a(c11)
    assert {k: v for k, v in e11.items() if k != "fail_lines"} == RO.gate_a(c11)


def test_gate_c_reads_the_gap_on_the_gain_statistic(RO, tmp_path, monkeypatch):
    """A rim refusal that needs the scan is not perception-dependent crossing: the teacher crosses blind in 40 %,
    stops at the rim with the scan in the other 60 % (completes) and falls there without it."""
    th = RO.thresholds_template()
    th["primary"] = ["site_pits__omni"]
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    cro = [True] * 40 + [False] * 60
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        _stamp(tmp_path, "NEW", "site_pits__omni", es, [True] * 100, crossed=cro, t=t)
        _stamp(tmp_path, "NEW", "site_pits__omni_flat", es, cro, crossed=cro, t=t)
        _stamp(tmp_path, "TST", "site_pits__omni", es, [False] * 100, t=t)
        _stamp(tmp_path, "TST", "site_pits__omni_flat", es, [False] * 100, t=t)
        _stamp(tmp_path, "NEW", "suite__omni", es, [True] * 20, t=t)
        _stamp(tmp_path, "NEW", "suite__omni_flat", es, [True] * 20, t=t)
    monkeypatch.setattr(RO, "suite_surv", lambda r: {i: True for i in range(20)})
    c = RO.gate_c(RO.Ctx(th, tmp_path))
    assert c["statistic"] == "completed_and_crossed" and abs(c["new_gap"]["diff"]) < 1e-12
    assert abs(c["completion_gap_report"]["pooled"]["diff"] - 0.60) < 1e-12        # what completion would have said
    assert c["status"] == "FAIL"


def test_stop1_and_secondary_report_run(RO, tmp_path, monkeypatch):
    """guarded() passes a statistic on as fn= (positional-only callable); STOP 1 and the secondary report run."""
    th = RO.thresholds_template()
    th["primary"] = ["site_pits__omni"]
    th["secondary"] = ["site_snags__omni"]
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    th["gate_e"]["crash_n"] = 50.0
    monkeypatch.setattr(RO, "track_ratio_median", lambda stamps, keep=None: 0.9)
    monkeypatch.setattr(RO, "attribution_of", lambda ctx, r, crash_n: {"crash": {"crash_rate": 0.5, "fall_rate": 0.0,
                        "per_episode": {i: {"crash": i % 2 == 0, "fall": False} for i in range(100)}}})
    rng = np.random.default_rng(21)
    for es in (1, 2):
        t = f"2026-10-28_1{es}-00-00"
        for who, p in (("PIL", 0.7), ("TST", 0.2), ("NEW", 0.6)):
            for sc in ("site_pits__omni", "site_pits__omni_flat", "site_snags__omni", "field_hard__omni",
                       "site_blockers__omni"):
                _stamp(tmp_path, who, sc, es, rng.random(100) < p, t=t)
    ctx = RO.Ctx(th, tmp_path)
    s1 = RO.stop1_mode(ctx, None)
    assert s1["gain"]["status"] == "OK" and s1["ablation_gap"]["status"] == "OK"
    assert s1["blocker_crash_es1"]["pilot"]["crash_rate"] == 0.5
    sec = RO.secondary_report(ctx)
    assert sec["rows"]["site_snags__omni"]["success"]["status"] == "OK"
    assert sec["rows"]["site_snags__omni"]["completion"]["status"] == "OK"


def test_episode_count_assertion_is_invalid_not_a_number(RO, tmp_path):
    st = _stamp(tmp_path, "N", "site_pits__omni", 1, [True] * 10)
    sm = json.loads((st / "scenario_metrics.json").read_text())
    sm["episodes"][1]["env_index"] = 0                                   # duplicate env_index
    (st / "scenario_metrics.json").write_text(json.dumps(sm))
    r = RO.row(tmp_path, "N", "site_pits__omni", 1)
    out = RO.guarded("x", RO.eps, r)
    assert out["status"] == "INVALID"


def _gate_th(RO, primary=("site_pits__omni",)):
    th = RO.thresholds_template()
    th["primary"] = list(primary)
    th["names"] = {"tstar": "TST", "pilot": "PIL", "new": "NEW", "new_b": "NEWB"}
    return th


def test_a_leaked_site_key_makes_the_row_bad_and_the_gate_incomplete(RO, tmp_path):
    rng = np.random.default_rng(7)
    leak = {"KRABBY_SITE_FOOT_FRICTION": "0.25:1.25"}
    for es in (1, 2):
        _stamp(tmp_path, "NEW", "site_pits__omni", es, rng.random(100) < 0.9, env_vars=leak if es == 1 else None)
        _stamp(tmp_path, "TST", "site_pits__omni", es, rng.random(100) < 0.4)
    r = RO.row(tmp_path, "NEW", "site_pits__omni", 1)
    assert r["status"] == "BAD"
    assert "training-only site keys in the eval env: ['KRABBY_SITE_FOOT_FRICTION']" in r["problems"]
    assert RO.row(tmp_path, "NEW", "site_pits__omni", 2)["status"] == "OK"     # KRABBY_PLANT is not a site key
    assert RO.SITE_STRIP_KEYS == frozenset(_load(OMNI / "config/crab_hex/site_keys.py",
                                                 "site_teacher_site_keys").eval_strip_keys())
    ctx = RO.Ctx(_gate_th(RO), tmp_path)
    assert RO.compare(ctx, "new", "tstar", ["site_pits__omni"], (1, 2))["status"] == "INCOMPLETE"
    b = RO.gate_b(ctx)
    assert b["status"] == "INCOMPLETE" and any("training-only site keys" in w for w in b["why"])
    # a report-only site-DR row is allowed its keys (recorded in its notes)
    _stamp(tmp_path, "NEW", "site_pits__omni_sitedr", 1, [True] * 10,
           env_vars={**leak, "KRABBY_SITE_GROUND_COMBINE": "multiply"})
    d = RO.row(tmp_path, "NEW", "site_pits__omni_sitedr", 1)
    assert d["status"] == "OK", d["problems"]
    assert any("report-only site-DR row" in n and "KRABBY_SITE_GROUND_COMBINE" in n for n in d["notes"])


def test_paired_rows_at_different_builds_are_invalid(RO, tmp_path):
    rng = np.random.default_rng(8)
    for es in (1, 2):
        _stamp(tmp_path, "NEW", "site_pits__omni", es, rng.random(100) < 0.9, code_sha="c_new")
        _stamp(tmp_path, "NEW", "site_pits__omni_flat", es, rng.random(100) < 0.3, code_sha="c_new")
        _stamp(tmp_path, "TST", "site_pits__omni", es, rng.random(100) < 0.4)
        _stamp(tmp_path, "TST", "site_pits__omni_flat", es, rng.random(100) < 0.35,
               eval_sha="e_other" if es == 2 else "e")
    ctx = RO.Ctx(_gate_th(RO), tmp_path)
    c = RO.compare(ctx, "new", "tstar", ["site_pits__omni"], (1, 2))
    assert c["status"] == "INVALID" and "pooled" not in c
    assert "2 builds" in c["why"][0] and "c_new" in c["why"][0]
    assert RO.gate_b(ctx)["status"] == "INVALID"
    for es in (1, 2):
        _stamp(tmp_path, "NEW", "field_hard__omni", es, rng.random(100) < 0.8, code_sha="c_new")
        _stamp(tmp_path, "TST", "field_hard__omni", es, rng.random(100) < 0.8)
    a = RO.gate_a(ctx, only=("field_hard__omni",), ess_override=(1, 2))
    assert a["status"] == "INVALID" and a["lines"][0]["status"] == "INVALID"
    # the same teacher at one build: its ablation gap pairs; T*'s twin at another eval_sha does not
    assert RO.ablation_gap(ctx, "new", ["site_pits__omni"], (1, 2))["status"] == "OK"
    g = RO.ablation_gap(ctx, "tstar", ["site_pits__omni"], (1, 2))
    assert g["status"] == "INVALID" and "e_other" in g["why"][0]
    assert RO.gate_c(ctx)["status"] == "INVALID"
    # one build everywhere -> the pairing is valid
    assert RO.compare(ctx, "new", "new", ["site_pits__omni"], (1, 2))["status"] == "OK"


def _attr_stamp(root: Path, name: str, scenario: str, es: int, spec) -> Path:
    """A stamp ``attribution.attribute_row`` can read: ``spec`` = [(reason, n_steps, event_steps)] per episode; a
    field-rule event = a foot with ``terrain_z < -0.05``; prologue 10 steps; no holds with speed (track ratio None)."""
    st = _stamp(root, name, scenario, es, [r == "schedule_complete" for r, _n, _e in spec])
    sm = json.loads((st / "scenario_metrics.json").read_text())
    (st / "metrics").mkdir()
    for i, (reason, n, evs) in enumerate(spec):
        sm["episodes"][i].update(termination_reason=reason, n_steps=n)
        tz = np.zeros((n, 6), np.float32)
        tz[list(evs), 0] = -0.10
        seg = np.ones(n, np.int16)
        seg[:10] = 0
        np.savez_compressed(st / "raw" / f"episode_{i:02d}.npz", terrain_z=tz, segment_id=seg, dt=np.float64(0.02),
                            foot_pos_w=np.zeros((n, 6, 3), np.float32), foot_force_norm=np.zeros((n, 6), np.float32),
                            root_pos_w=np.zeros((n, 3), np.float32),
                            root_quat_w=np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1)))
        (st / "metrics" / f"episode_{i:02d}.json").write_text(json.dumps({"holds": {}}))
    (st / "scenario_metrics.json").write_text(json.dumps(sm))
    rm = json.loads((st / "run_meta.json").read_text())
    rm.update(hold_labels=["walk"], hold_speeds=[0.0])
    (st / "run_meta.json").write_text(json.dumps(rm))
    return st


def test_stop0_row_takes_one_base_source_per_row(RO, tmp_path):
    # es1: 10 completed episodes (5 event-free windows each = 50) + 2 falls; es2: no completed episode, 8 falls
    # whose 5 fallback windows each hold 3 events (40 windows, 24 hits). Per seed the sources differ.
    es1 = [("schedule_complete", 300, [])] * 10 + [("fall", 200, range(180, 200))] * 2
    es2 = [("fall", 400, [30, 80, 130, *range(380, 400)])] * 8
    _attr_stamp(tmp_path, "TST", "field_hard__omni", 1, es1)
    _attr_stamp(tmp_path, "TST", "field_hard__omni", 2, es2)
    th = _gate_th(RO)
    ctx = RO.Ctx(th, tmp_path)
    res = RO.stop0_row(ctx, "field_hard__omni", (1, 2), th["stop0"], None)
    assert res["status"] == "OK" and res["base_sources_per_seed"] == ["completed", "fallback_falling_ge2s"]
    a2 = res["attribution"]["es2"]["base"]
    assert (a2["windows"], a2["hits"]) == (40, 24)               # the old cross-source sum: 24 / 90 = 0.27 > 0.10
    # pooled completed windows = 50 >= 20 -> the completed-episode base, for BOTH seeds (es2 contributes none)
    assert res["base_source"] == "completed" and res["base"]["windows"] == 50 and res["base_rate"] == 0.0
    assert res["base"]["counts"]["fallback"]["windows"] == 40 + 2 * 1
    assert res["fall_window_rate"] == 1.0 and res["conditions"]["falls hazard-caused"] is True
    # the source rule on pooled counts: pooled completed >= 20 even when neither seed alone reaches it; else both
    # seeds' fallback windows; else undefined
    cnt = lambda c, ch, f, fh: {"counts": {"completed": {"windows": c, "hits": ch},  # noqa: E731
                                           "fallback": {"windows": f, "hits": fh}}}
    p = RO.pooled_base_rate([cnt(12, 0, 30, 9), cnt(10, 1, 5, 5)])
    assert (p["source"], p["windows"], p["hits"]) == ("completed", 22, 1)
    p = RO.pooled_base_rate([cnt(10, 0, 15, 3), cnt(0, 0, 10, 1)])
    assert (p["source"], p["windows"], p["hits"], p["completed_windows"]) == ("fallback_falling_ge2s", 25, 4, 10)
    p = RO.pooled_base_rate([cnt(5, 0, 5, 0), cnt(5, 0, 5, 0)])
    assert p["source"] == "undefined" and p["rate"] is None


def test_thresholds_template_names_every_gate(RO):
    t = RO.thresholds_template()
    assert {"stop0", "stop1", "gate_a", "gate_b", "gate_c", "gate_d", "gate_e", "confirm"} <= set(t)
    assert t["effect"] == 0.04 and t["ablate_suffix"] == "_flat"


def test_stall_and_slope_rules(RO):
    pre = "Metrics/base_parkour/"
    st = np.arange(2000)
    sc = {pre + "site_level/pits": (st, np.full(2000, 1.0)), pre + "site_track_p50/pits": (st, np.full(2000, 0.2)),
          pre + "site_level/trench": (st, st / 200.0), pre + "site_level/chests": (st, np.full(2000, 9.0))}
    s1 = {"level_window": 100, "slope_window": 1000, "stall_level": 2.0, "stall_track": 0.4, "slope_threshold": 1e-4}
    out = RO.stall_and_slope(sc, s1)
    assert out["pits"]["stalled"] is True and out["trench"]["stalled"] is False
    assert abs(out["trench"]["slope_per_it"] - 1 / 200.0) < 1e-9 and out["trench"]["rising"] is True
    assert out["chests"]["stalled"] is None and "uninformative" in out["chests"]["tag"]


# ============================================================================== knob tables (§1.2)
def _fmt(v) -> str:
    """The inverse a recipe writer applies: None -> blank, ranges -> ``lo:hi``, a mix -> ``k=n,...``, a flag -> 1."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, dict):
        return ",".join(f"{k}={n}" for k, n in v.items() if n)
    if isinstance(v, (tuple, list)):
        return ":".join(_fmt(x) for x in v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


#: per var: sample spellings (the first ones armed); blank always parses to None.
SAMPLES = {
    "KRABBY_SITE_MIX": ["pits=20", "chests=10,walls=10", "flat=4,field_sparse=2,pits=2,ramps=1"],
    "KRABBY_SITE_DIFF": ["0:1", "0.2:0.6", "0.5:0.5"],
    "KRABBY_SITE_LADDER": ["b4"],
    "KRABBY_OMNI_OBS_LAYOUT": ["v2", "v1"],
    "KRABBY_OMNI_HIST_FRAMES": ["3", "10"],
    "KRABBY_OMNI_SCAN_ABLATE": ["flat", "zero", "freeze", "off"],
    "KRABBY_SITE_GROUND_COMBINE": ["multiply", "average"],
    "KRABBY_SITE_FOOT_FRICTION": ["0.25:1.25"],
    "KRABBY_SITE_FOOT_DYN_RATIO": ["0.7:1.0"],
    "KRABBY_SITE_FOOT_RESTITUTION": ["0:0.5"],
    "KRABBY_SITE_ACTION_DELAY": ["0:2", "1:1"],
    "KRABBY_SITE_PROP_NOISE": ["1.0", "0"],
    "KRABBY_SITE_ROD_SCALE": ["0.8:1.2"],
    "KRABBY_SITE_CAM_SCALE": ["0.8:1.2"],
    "KRABBY_SITE_PROMOTE": ["1", "0"],
    "KRABBY_SITE_CRASH_N": ["120"],
    "KRABBY_SITE_VOID_W": ["-1.0"],
    "KRABBY_SITE_EDGE_W": ["-0.3"],
    "KRABBY_SITE_BLOCKER_W": ["-0.5"],
    "KRABBY_SITE_SLACK": ["1"],
    "KRABBY_SITE_IMPACT": ["2.0"],
    "KRABBY_SITE_SLACK_GEOM": ["corridor"],
    "KRABBY_SITE_SLACK_HALFW": ["1.4", "1.2"],
    "KRABBY_SITE_PROMOTE_RULE": ["loc"],
    "KRABBY_MAX_INIT_TERRAIN_LEVEL": ["9", "0"],
}
#: §1.2: module (path, loader name) -> its parser table name and its *_VAR names
TABLES = {
    "terrain": ("mdp/omni_terrain_knobs.py", "site_teacher_omni_terrain_knobs", "SITE_KNOB_PARSERS",
                ("SITE_MIX_VAR", "SITE_DIFF_VAR", "SITE_LADDER_VAR")),
    "obs_layout": ("config/crab_hex/obs_layout.py", "site_teacher_obs_layout", "OBS_LAYOUT_KNOB_PARSERS",
                   ("OBS_LAYOUT_VAR", "OBS_HIST_FRAMES_VAR", "SCAN_ABLATE_VAR")),
    "site_dr": ("config/crab_hex/site_dr_knobs.py", "site_teacher_site_dr_knobs", "SITE_DR_KNOB_PARSERS",
                ("SITE_GROUND_COMBINE_VAR", "SITE_FOOT_FRICTION_VAR", "SITE_FOOT_DYN_RATIO_VAR",
                 "SITE_FOOT_RESTITUTION_VAR", "SITE_ACTION_DELAY_VAR", "SITE_PROP_NOISE_VAR", "SITE_ROD_SCALE_VAR",
                 "SITE_CAM_SCALE_VAR")),
    "site_task": ("config/crab_hex/site_task_knobs.py", "site_teacher_site_task_knobs", "SITE_TASK_KNOB_PARSERS",
                  ("SITE_PROMOTE_VAR", "SITE_CRASH_N_VAR", "SITE_VOID_W_VAR", "SITE_EDGE_W_VAR", "SITE_BLOCKER_W_VAR",
                   "SITE_SLACK_VAR", "SITE_IMPACT_VAR", "SITE_SLACK_GEOM_VAR", "SITE_SLACK_HALFW_VAR",
                   "SITE_PROMOTE_RULE_VAR", "MAX_INIT_TERRAIN_LEVEL_VAR")),
}


def _table(which: str):
    rel, name, table, var_names = TABLES[which]
    if which == "site_task" and not (OMNI / rel).is_file():
        if "crab_hex_omni_site_task_knobs" in sys.modules:
            return sys.modules["crab_hex_omni_site_task_knobs"], table, var_names
        pytest.skip("site_task_knobs.py (W5) not landed: its parser table is unchecked")
    return _load(OMNI / rel, name), table, var_names


@pytest.mark.parametrize("which", list(TABLES))
def test_every_site_parser_round_trips(which):
    mod, table, var_names = _table(which)
    parsers = getattr(mod, table)
    assert set(parsers) == {getattr(mod, n) for n in var_names}          # the §1.2 names, exactly
    for var, parse in parsers.items():
        assert parse("") is None, var
        with pytest.raises(ValueError):
            parse("not a value!")
        samples = SAMPLES[var]
        assert parse(samples[0]) is not None, var                        # the first sample is armed
        for text in samples:
            v = parse(text)
            assert parse(_fmt(v)) == v, (var, text, v)


@pytest.fixture(scope="module")
def RC():
    if not HAVE_W5_KNOBS:
        pytest.skip("site_task_knobs.py (W5) not landed: omni_knobs cannot import")
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    return _load(TOOLS / "run_candidates.py", "run_candidates__site_teacher")


SITE_VARS = [v for v in SAMPLES if v != "KRABBY_OMNI_SCAN_ABLATE"]


@needs_w5_knobs
def test_driver_tables_whitelist_and_dump_checks(RC):
    k = RC.knobs()
    kp = RC.knob_parsers()
    for table in ("SITE_KNOB_PARSERS", "OBS_LAYOUT_KNOB_PARSERS", "SITE_DR_KNOB_PARSERS", "SITE_TASK_KNOB_PARSERS"):
        assert getattr(k, table).items() <= kp.items(), table
    wl = RC.knob_whitelist()
    for var in SITE_VARS:
        assert var in wl and var in kp and var in RC.OVERLAY_DUMP_CHECKS, var
    # the ablation is eval-only: never in a recipe, and no dump check (a training cfg refuses it)
    assert "KRABBY_OMNI_SCAN_ABLATE" in RC.FORBIDDEN_OVERLAY_KEYS and "KRABBY_OMNI_SCAN_ABLATE" not in wl
    assert "KRABBY_OMNI_SCAN_ABLATE" not in RC.OVERLAY_DUMP_CHECKS
    with pytest.raises(ValueError, match="must not set"):
        RC.stage_env({"overlay_by_stage": {"s": {"KRABBY_OMNI_SCAN_ABLATE": "flat"}}}, "s")
    assert "KRABBY_OMNI_HIST_FRAMES" in RC.AGENT_DUMP_KEYS and "KRABBY_OMNI_OBS_LAYOUT" not in RC.AGENT_DUMP_KEYS
    if "site" in RC._terrain().OMNI_GEOMS:                          # W1's install adds the value
        assert RC.parse_terrain_geom(" Site ") == "site"
    else:
        with pytest.raises(ValueError):
            RC.parse_terrain_geom("site")


# ---- synthetic config dumps (the shape IsaacLab's dump_yaml writes; tuples as lists, which the loader yields)
SITE_KINDS = ("flat", "field_sparse", "field_dense", "pits", "trench", "ledge_down", "ledge_up", "terraces", "snags",
              "straddle", "chests", "walls", "rubble", "ramps")
SITE_KEYS = ("parkour_flat", "site_field_sparse", "site_field_dense", "site_pits", "site_trench", "site_ledge_down",
             "site_ledge_up", "site_terraces", "site_snags", "site_straddle", "site_chests", "site_walls",
             "site_rubble", "site_ramps")
SITE_FN = "parkour_isaaclab.terrains.omni.site_terrains:"


def _site_generator(mix: dict, band=(0.0, 1.0), gen=(0.2, 1.0)) -> dict:
    total = sum(mix.values())
    subs = {}
    for kind, key in zip(SITE_KINDS, SITE_KEYS):
        fn = ("parkour_isaaclab.terrains.omni.omni_terrains:omni_flat_terrain" if kind == "flat" else
              SITE_FN + ("omni_site_field_terrain" if kind.startswith("field") else "omni_site_terrain"))
        s = {"function": fn, "proportion": mix.get(kind, 0) / total, "clear_radius": 1.7}
        if not kind.startswith("field") and kind != "flat":
            s.update(kind=kind, site_d_range=list(band), gen_d_range=list(gen))
        subs[key] = s
    return {"num_cols": total, "difficulty_range": list(gen), "sub_terrains": subs}


def _env_dump(*, mix=None, band=(0.0, 1.0), obs_layout=None, combine="average", foot=None, joint=None,
              prop_noise=None, parkour=None, rewards=None, terminations=None, scanner=(0.3, (2.4, 3.4))) -> str:
    params = {"history_length": 10}
    if obs_layout is not None:
        params["obs_layout"] = obs_layout
    if prop_noise is not None:
        params["prop_noise"] = prop_noise
    pm = {"friction_combine_mode": combine, "restitution_combine_mode": "max" if combine == "multiply" else combine}
    d = {"sim": {"dt": 0.005, "physics_material": dict(pm)},
         "scene": {"terrain": {"physics_material": dict(pm),
                               "terrain_generator": _site_generator(mix or {"pits": 20}, band)},
                   "height_scanner": {"pattern_cfg": {"resolution": scanner[0], "size": list(scanner[1])}}},
         "observations": {"policy": {"obs": {"func": "x:ObsOmni", "params": params}}},
         "actions": {"joint_pos": {"use_delay": True, "history_length": 8, **(joint or {})}},
         "events": {"physics_material": {"func": "x:randomize", "mode": "startup"}},
         "rewards": rewards if rewards is not None else {"track_lin_vel_xy_exp": {"func": "isaaclab.envs.mdp:"
                                                                                  "track_lin_vel_xy_exp",
                                                                                  "weight": 1.25}},
         "terminations": terminations or {"time_out": {"func": "x:time_out", "time_out": True}},
         "parkours": {"base_parkour": {"clear_radius_m": 1.7, **(parkour or {})}}}
    if foot is not None:
        d["events"]["site_foot_material"] = {"func": "parkour_tasks.crab_hex_omni_task.mdp.site_dr:site_foot_material",
                                             "mode": "startup", "params": foot}
    return yaml.dump(d, sort_keys=False)


@needs_w5_knobs
def test_site_dump_checks_both_directions(RC):
    c = RC.OVERLAY_DUMP_CHECKS
    off = _env_dump()
    # terrain: the mix's columns and the d band
    assert c["KRABBY_SITE_MIX"](off, "pits=20") and not c["KRABBY_SITE_MIX"](off, "chests=10,walls=10")
    two = _env_dump(mix={"chests": 10, "walls": 10})
    assert c["KRABBY_SITE_MIX"](two, "chests=10,walls=10") and not c["KRABBY_SITE_MIX"](two, "")
    assert c["KRABBY_SITE_DIFF"](off, "") and c["KRABBY_SITE_DIFF"](off, "0:1")
    banded = _env_dump(band=(0.2, 0.6))
    assert c["KRABBY_SITE_DIFF"](banded, "0.2:0.6") and not c["KRABBY_SITE_DIFF"](banded, "")
    # the bottom rung (PLAN_rev1 B4): the hazard columns' dumped body; a b4 dump is still the site geometry
    b4 = off.replace(SITE_FN + "omni_site_terrain\n", SITE_FN + "omni_site_terrain_b4\n")
    assert b4 != off and RC.dump_terrain_geom(b4) == "site" and c["KRABBY_SITE_MIX"](b4, "pits=20")
    assert c["KRABBY_SITE_LADDER"](off, "") and not c["KRABBY_SITE_LADDER"](off, "b4")
    assert c["KRABBY_SITE_LADDER"](b4, "b4") and not c["KRABBY_SITE_LADDER"](b4, "")
    # observation layout (env) and history frames (agent)
    assert c["KRABBY_OMNI_OBS_LAYOUT"](off, "") and c["KRABBY_OMNI_OBS_LAYOUT"](off, "v1")
    v2 = _env_dump(obs_layout="v2", scanner=(0.15, (3.3, 4.5)))
    assert c["KRABBY_OMNI_OBS_LAYOUT"](v2, "v2") and not c["KRABBY_OMNI_OBS_LAYOUT"](v2, "")
    assert not c["KRABBY_OMNI_OBS_LAYOUT"](_env_dump(obs_layout="v2"), "v2")          # the v1 scanner grid
    agent = lambda h: yaml.dump({"policy": {"actor": {"num_hist": h, "state_history_encoder": {"num_hist": h}}}})  # noqa: E731
    assert c["KRABBY_OMNI_HIST_FRAMES"](agent(10), "") and c["KRABBY_OMNI_HIST_FRAMES"](agent(3), "3")
    assert not c["KRABBY_OMNI_HIST_FRAMES"](agent(10), "3") and not c["KRABBY_OMNI_HIST_FRAMES"](agent(3), "10")
    # site physics DR
    assert c["KRABBY_SITE_GROUND_COMBINE"](off, "") and not c["KRABBY_SITE_GROUND_COMBINE"](off, "multiply")
    mult = _env_dump(combine="multiply")
    assert c["KRABBY_SITE_GROUND_COMBINE"](mult, "multiply") and not c["KRABBY_SITE_GROUND_COMBINE"](mult, "")
    foot = _env_dump(foot={"friction_range": [0.25, 1.25], "dyn_ratio_range": [0.7, 1.0],
                           "restitution_range": [0.0, 0.5]})
    for var, val in (("KRABBY_SITE_FOOT_FRICTION", "0.25:1.25"), ("KRABBY_SITE_FOOT_DYN_RATIO", "0.7:1.0"),
                     ("KRABBY_SITE_FOOT_RESTITUTION", "0:0.5")):
        assert c[var](foot, val) and c[var](off, "") and not c[var](off, val) and not c[var](foot, ""), var
    assert not c["KRABBY_SITE_FOOT_FRICTION"](foot, "0.3:1.25")
    jp = _env_dump(joint={"site_delay_range": [0, 2], "site_rod_scale": [0.8, 1.2], "site_cam_scale": [0.8, 1.2]})
    for var, val in (("KRABBY_SITE_ACTION_DELAY", "0:2"), ("KRABBY_SITE_ROD_SCALE", "0.8:1.2"),
                     ("KRABBY_SITE_CAM_SCALE", "0.8:1.2")):
        assert c[var](jp, val) and c[var](off, "") and not c[var](off, val) and not c[var](jp, ""), var
    assert c["KRABBY_SITE_PROP_NOISE"](off, "") and c["KRABBY_SITE_PROP_NOISE"](off, "0")
    pn = _env_dump(prop_noise=1.0)
    assert c["KRABBY_SITE_PROP_NOISE"](pn, "1.0") and not c["KRABBY_SITE_PROP_NOISE"](pn, "0.5")
    assert not c["KRABBY_SITE_PROP_NOISE"](pn, "")
    # curriculum / rewards / terminations
    pk = _env_dump(parkour={"site_promote": True, "site_crash_n": 120.0})
    assert c["KRABBY_SITE_PROMOTE"](pk, "1") and c["KRABBY_SITE_PROMOTE"](off, "") and \
        not c["KRABBY_SITE_PROMOTE"](off, "1")
    assert c["KRABBY_SITE_CRASH_N"](pk, "120") and not c["KRABBY_SITE_CRASH_N"](pk, "150") and \
        c["KRABBY_SITE_CRASH_N"](off, "")
    rw = {"track_lin_vel_xy_exp": {"func": "isaaclab.envs.mdp:track_lin_vel_xy_exp", "weight": 1.25},
          "penalty_site_void": {"func": "x.site_rewards:penalty_site_void", "weight": -1.0},
          "penalty_site_edge": {"func": "x.site_rewards:penalty_site_edge", "weight": -0.3},
          "penalty_site_blocker_contact": {"func": "x.site_rewards:penalty_site_blocker_contact", "weight": -0.5}}
    terms = _env_dump(rewards=rw)
    for var, val in (("KRABBY_SITE_VOID_W", "-1.0"), ("KRABBY_SITE_EDGE_W", "-0.3"), ("KRABBY_SITE_BLOCKER_W", "-0.5")):
        assert c[var](terms, val) and c[var](off, "") and not c[var](off, val) and not c[var](terms, "-2.0"), var
    slack = copy.deepcopy(rw)
    slack["track_lin_vel_xy_exp"]["func"] = "parkour_tasks.crab_hex_omni_task.mdp.site_rewards:" \
                                            "track_lin_vel_xy_exp_slack"
    slack["reward_stride_length"] = {"func": "parkour_tasks.crab_hex_omni_task.mdp.site_rewards:"
                                             "RewardStrideLengthSlack", "weight": 0.5}
    slack["reward_obstacle_clearance"] = {"func": "x.omni_rewards:reward_obstacle_clearance_omni", "weight": 0.0}
    st = _env_dump(rewards=slack)
    assert c["KRABBY_SITE_SLACK"](st, "1") and not c["KRABBY_SITE_SLACK"](st, "") and c["KRABBY_SITE_SLACK"](off, "")
    assert not c["KRABBY_SITE_SLACK"](off, "1")
    assert c["KRABBY_SITE_SLACK"](terms, "")                  # the site penalties live in site_rewards too: not a swap
    half = copy.deepcopy(slack)
    half["reward_stride_length"]["func"] = "x.rewards:RewardStrideLength"                 # one reader left unswapped
    assert not c["KRABBY_SITE_SLACK"](_env_dump(rewards=half), "1")
    imp = _env_dump(terminations={"site_impact": {"func": "x.site_rewards:terminate_site_impact", "time_out": False,
                                                  "params": {"ang_rate_limit": 2.0}}})
    assert c["KRABBY_SITE_IMPACT"](imp, "2.0") and not c["KRABBY_SITE_IMPACT"](imp, "3.0")
    assert c["KRABBY_SITE_IMPACT"](off, "") and not c["KRABBY_SITE_IMPACT"](off, "2.0")


@needs_w5_knobs
def test_rule_and_max_init_dump_checks(RC):
    """PLAN_rev1 B2 + B3loc / M1: the rule on the parkour term (absent when blank), the scene's first-level cap (the
    base cfg's 2 when blank)."""
    c = RC.OVERLAY_DUMP_CHECKS
    off = _env_dump()
    loc = _env_dump(parkour={"site_promote": True, "site_promote_rule": "loc"})
    assert c["KRABBY_SITE_PROMOTE_RULE"](loc, "loc") and not c["KRABBY_SITE_PROMOTE_RULE"](loc, "")
    assert c["KRABBY_SITE_PROMOTE_RULE"](off, "") and not c["KRABBY_SITE_PROMOTE_RULE"](off, "loc")

    def with_cap(cap):
        d = yaml.safe_load(off)
        d["scene"]["terrain"]["max_init_terrain_level"] = cap
        return yaml.dump(d, sort_keys=False)

    assert c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](with_cap(9), "9") and not c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](with_cap(2), "9")
    assert c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](with_cap(2), "") and not c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](with_cap(9), "")
    assert not c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](off, "") and not c["KRABBY_MAX_INIT_TERRAIN_LEVEL"](with_cap(None), "")


@needs_w5_knobs
def test_corridor_and_critic_dump_checks(RC):
    """PLAN_rev1 B1 / rec 7: the corridor geometry + half-width on the parkour term with the three yaw twins (all absent
    when blank), and the critic-only group (policy terms + the one critic term; absent when blank / 0). The step-8
    overlay's keys pass the driver's knob check (whitelist, round trip, a dump check)."""
    c = RC.OVERLAY_DUMP_CHECKS
    stk = RC.knobs()._stk
    assert RC.SITE_SLACK_HALFW_DEFAULT_M == stk.SLACK_HALFW_DEFAULT_M
    assert RC.SITE_SLACK_YAW_TWINS == {k: twin for k, (_, twin) in stk.SLACK_YAW_SWAP.items()}
    assert (RC.SITE_CRITIC_GROUP, RC.SITE_CRITIC_TERM) == (stk.CRITIC_GROUP, stk.CRITIC_TERM)
    sr = "parkour_tasks.crab_hex_omni_task.mdp.site_rewards:"
    orig = {"track_ang_vel_z_exp": "isaaclab.envs.mdp.rewards:track_ang_vel_z_exp",
            "reward_yaw_progress": "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_yaw_progress",
            "reward_tracking_yaw": "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_rewards:reward_facing_exp"}
    rw = {"track_lin_vel_xy_exp": {"func": sr + "track_lin_vel_xy_exp_slack", "weight": 1.25},
          **{k: {"func": f, "weight": 0.5} for k, f in orig.items()}}
    yaw = copy.deepcopy(rw)
    for k, twin in RC.SITE_SLACK_YAW_TWINS.items():
        yaw[k]["func"] = sr + twin
    blank = _env_dump(rewards=rw)
    cor = _env_dump(rewards=yaw, parkour={"site_slack_geom": "corridor", "site_slack_halfw": 1.4})
    g, h = c["KRABBY_SITE_SLACK_GEOM"], c["KRABBY_SITE_SLACK_HALFW"]
    assert g(blank, "") and not g(blank, "corridor") and g(cor, "corridor") and not g(cor, "")
    assert not g(_env_dump(rewards=rw, parkour={"site_slack_geom": "corridor", "site_slack_halfw": 1.4}), "corridor")
    assert not g(_env_dump(rewards=yaw), "")                       # yaw twins without the corridor: not today's path
    half = copy.deepcopy(yaw)
    half["reward_yaw_progress"]["func"] = orig["reward_yaw_progress"]                  # one yaw reader left unswapped
    assert not g(_env_dump(rewards=half, parkour={"site_slack_geom": "corridor", "site_slack_halfw": 1.4}), "corridor")
    assert h(blank, "") and h(cor, "") and h(cor, "1.4") and not h(cor, "1.2") and not h(blank, "1.4")
    narrow = _env_dump(rewards=yaw, parkour={"site_slack_geom": "corridor", "site_slack_halfw": 1.2})
    assert h(narrow, "1.2") and not h(narrow, "")
    # the critic group: env side
    o = c["KRABBY_SITE_CRITIC_OBS"]
    off = _env_dump()
    d = yaml.safe_load(off)
    d["observations"]["critic"] = {**copy.deepcopy(d["observations"]["policy"]), "concatenate_terms": True,
                                   "site_critic_obs": {"func": sr + "slack_critic_features", "params": {}}}
    crit = yaml.dump(d, sort_keys=False)
    assert o(off, "") and o(off, "0") and not o(off, "1") and o(crit, "1") and not o(crit, "") and not o(crit, "0")
    d["observations"]["critic"].pop("obs")                                              # not the policy's terms
    assert not o(yaml.dump(d, sort_keys=False), "1")
    # the step-8 spec's new overlay keys pass the driver's own knob check
    wl, kp = RC.knob_whitelist(), RC.knob_parsers()
    for key, val in (("KRABBY_SITE_SLACK_GEOM", "corridor"), ("KRABBY_SITE_SLACK_HALFW", "1.2"),
                     ("KRABBY_SITE_PROMOTE_RULE", "loc"), ("KRABBY_MAX_INIT_TERRAIN_LEVEL", "9"),
                     ("KRABBY_SITE_CRITIC_OBS", "1")):
        reasons = []
        RC._check_knob(key, val, "t", wl, kp, reasons, set())
        assert reasons == [], (key, reasons)


@needs_w5_knobs
def test_site_dump_is_the_site_geometry(RC):
    assert RC.dump_terrain_geom(_env_dump()) == "site"
    assert RC.dump_terrain_geom(_env_dump(mix=SITE_KINDS_MIX)) == "site"
    assert len(RC._field_cfgs(_env_dump())) == 2                         # the legacy-field columns


SITE_KINDS_MIX = {"flat": 4, "field_sparse": 2, "field_dense": 2, "pits": 2, "trench": 1, "ledge_down": 1,
                  "ledge_up": 1, "terraces": 1, "snags": 1, "straddle": 1, "chests": 1, "walls": 1, "rubble": 1,
                  "ramps": 1}


# ============================================================================== run_phases EVAL_CARRY
def test_eval_carry_gains_the_layout_keys_with_write_nothing_defaults(OL):
    rp = _load(TOOLS / "run_phases.py", "run_phases__site_teacher")
    assert {"KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES"} <= set(rp.EVAL_CARRY)
    assert "KRABBY_OMNI_SCAN_ABLATE" not in rp.EVAL_CARRY                 # a twin row's manifest sets it
    assert rp.EVAL_CARRY_DEFAULTS["KRABBY_OMNI_OBS_LAYOUT"] == "v1"
    assert rp.EVAL_CARRY_DEFAULTS["KRABBY_OMNI_HIST_FRAMES"] == "10"
    assert {k: rp.EVAL_CARRY_DEFAULTS[k] for k in OL.EVAL_CARRY_VARS} == OL.EVAL_CARRY_DEFAULTS
    for var in OL.EVAL_CARRY_VARS:                                       # the defaults write nothing
        assert OL.OBS_LAYOUT_KNOB_PARSERS[var](rp.EVAL_CARRY_DEFAULTS[var]) is None
    res = _load(TOOLS / "resolution.py", "resolution__site_teacher")
    assert not {"KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES"} & set(res.required_carry_keys())
    keys = _load(OMNI / "config/crab_hex/site_keys.py", "site_teacher_site_keys").eval_strip_keys()
    assert not set(keys) & set(rp.EVAL_CARRY)                            # no site-DR / task key is carried


# ============================================================================== the CPU eval forward (§8.3)
@pytest.mark.parametrize("layout,hist", [("v1", 10), ("v2", 10), ("v2", 3)])
def test_eval_forward_equals_the_harness_write_at_network_offsets(TL, OL, layout, hist):
    torch.manual_seed(0)
    lay = TL.Layout(layout, hist, OL.layout_record(layout, hist))
    actor_critic, est = TL.build(lay)
    actor = actor_critic.actor
    x = torch.randn(7, lay.width)
    est_in, est_out = lay.estimator_io()
    want = {"v1": (slice(0, 75), slice(207, 216)), "v2": (slice(0, 89), slice(952, 961))}[layout]
    assert (est_in, est_out) == want
    a = TL.eval_forward(actor, est, lay, x)
    b = TL.harness_forward(actor, est, lay, x)
    assert torch.equal(a, b)
    # the harness reads the network slices, never the TRUE priv_explicit block (v1: 197:206)
    if layout == "v1":
        x2 = x.clone()
        x2[:, 197:206] += 1.0
        assert not torch.equal(TL.eval_forward(actor, est, lay, x2), a)       # the true columns are actor inputs
        x3 = x.clone()
        x3[:, 207:216] += 1.0                                                 # overwritten: no effect
        assert torch.equal(TL.eval_forward(actor, est, lay, x3), a)
    # gradient: the overwritten columns carry none; the estimator inputs do
    xg = x.clone().requires_grad_(True)
    TL.eval_forward(actor, est, lay, xg).sum().backward()
    assert float(xg.grad[:, est_out].abs().sum()) == 0.0 and float(xg.grad[:, est_in].abs().sum()) > 0.0


def test_checkpoint_round_trip_reads_the_layout_record(TL, OL, tmp_path):
    torch.manual_seed(1)
    for layout, hist in (("v1", 10), ("v2", 3)):
        rec = OL.layout_record(layout, hist)
        lay = TL.Layout(layout, hist, rec)
        ac, est = TL.build(lay)
        ck = {"model_state_dict": ac.state_dict(), "estimator_state_dict": est.state_dict()}
        if rec is not None:
            ck["omni_obs_layout"] = rec
        p = tmp_path / f"model_{layout}.pt"
        torch.save(ck, p)
        actor, e2, got = TL.load(p)
        assert (got.name, got.hist_frames) == (layout, hist) and (rec is None) == (got.record is None)
        x = torch.randn(3, lay.width)
        assert torch.equal(TL.eval_forward(actor, e2, got, x), TL.eval_forward(ac.actor, est, lay, x))


# ============================================================================== probes (§8.3)
@pytest.fixture(scope="module")
def tiny(TL):
    """A v1 teacher-shaped network in float64 (finite differences need the precision)."""
    torch.manual_seed(2)
    lay = TL.Layout("v1", 10, None)
    ac, est = TL.build(lay)
    return ac.actor.double(), est.double(), lay


def test_scan_saliency_equals_finite_differences(PB, OL, tiny):
    actor, est, lay = tiny
    x = torch.randn(3, lay.width, dtype=torch.float64)
    ts = OL.terrain_slice("v1")
    S = PB.saliency(actor, est, lay, x, ts)
    h = 1e-6
    fd = np.zeros(3)
    with torch.no_grad():
        for i in range(ts.start, ts.stop):
            xp, xm = x.clone(), x.clone()
            xp[:, i] += h
            xm[:, i] -= h
            g = (PB.TL.eval_forward(actor, est, lay, xp) - PB.TL.eval_forward(actor, est, lay, xm)) / (2 * h)
            fd += g.abs().sum(1).numpy()
    assert np.allclose(S, fd, rtol=1e-5, atol=1e-8), (S, fd)


def test_ig_completeness_and_group_shares(PB, OL, tiny):
    actor, est, lay = tiny
    torch.manual_seed(3)
    x = torch.randn(4, lay.width, dtype=torch.float64)
    base = torch.zeros_like(x)
    att, comp = PB.integrated_gradients(actor, est, lay, x, base, steps=64)
    assert att.shape == (4, lay.width) and comp <= PB.IG_COMPLETENESS_TOL
    sh = PB.ig_shares(att, "v1", np.array([0, 1, 2, 3]), np.array([1, 0, 1, -1]))
    assert set(sh["blocks"]) == {"prop", "scan", "priv_explicit", "priv_latent", "history"}
    assert abs(sum(sh["all"].values()) - 1.0) < 1e-9
    assert set(sh["by_class"]) == {"hazard", "no_hazard"}


def test_flat_counterfactual_is_zero_on_a_flat_block(PB, OL, tiny):
    actor, est, lay = tiny
    x = torch.randn(5, lay.width, dtype=torch.float64)
    ts = OL.terrain_slice("v1")
    fv = torch.linspace(-0.2, 0.2, 5, dtype=torch.float64)
    x[:, ts] = fv[:, None]
    assert np.allclose(PB.flat_counterfactual(actor, est, lay, x, fv), 0.0)
    x[0, ts.start] += 0.5
    cf = PB.flat_counterfactual(actor, est, lay, x, fv)
    assert cf[0] > 0 and np.allclose(cf[1:], 0.0)


def _layers_npz(path: Path, kind: np.ndarray, *, size=10.0, hs=0.08, origins=None):
    """A one-column ``dump_site_layers`` npz (rows of tiles along x) for the stand-in rasters below."""
    tile = int(round(size / hs)) + 1
    rows = kind.shape[0] // tile
    origins = (np.array([[[size * r, 0.0, 0.0]] for r in range(rows)], np.float32) if origins is None else origins)
    z = np.zeros(kind.shape, np.int16)
    np.savez_compressed(path, height_field=z, vs=np.float64(0.005), hs=np.float64(hs), size_xy=np.array([size, size]),
                        tile_px=np.array([tile, tile]), grid_rc=np.array([rows, 1]), terrain_origins=origins,
                        site=np.bool_(True), kind=kind.astype(np.int8), level=z, surface0=z,
                        material=np.zeros(kind.shape, np.int8), tile_kind=np.zeros((rows, 1), np.int8),
                        tile_cross_r=np.zeros((rows, 1), np.float32), tile_d=np.zeros((rows, 1), np.float32),
                        tile_centre_level_m=np.zeros((rows, 1), np.float32),
                        terrain_names=np.array([["site_pits"]] * rows), mix=np.str_("pits=1"),
                        site_d_range=np.array([0.0, 1.0]), gen_d_range=np.array([0.0, 1.0]))
    return origins


def _ref_bank(d: Path, lay, n: int, rng, n_stand: int = 5) -> None:
    """A suite-style (non-site) reference bank: ``n`` states, the last ``n_stand`` at a zero command."""
    d.mkdir()
    root = np.zeros((n, 3), np.float32)
    root[:, 0] = np.linspace(-20.0, 20.0, n)
    force = np.zeros((n, 6), np.float32)
    force[::2, [0, 3, 4]] = 50.0
    force[1::2] = 50.0
    cmd = np.zeros((n, 3), np.float32)
    cmd[: n - n_stand, 1] = 0.22
    np.savez_compressed(d / "bank_w00.npz", obs=rng.standard_normal((n, lay.width)).astype(np.float32),
                        root_pos_w=root, root_quat_w=np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1)),
                        foot_pos_w=np.repeat(root[:, None], 6, 1), foot_force=force,
                        scan_z=np.full(n, 0.55, np.float32), level_root=np.zeros(n, np.float32),
                        alive=np.ones(n, bool), vel_command_b=cmd)
    (d / "meta.json").write_text(json.dumps({"complete": True}))
    np.savez_compressed(d / "layers.npz", height_field=np.zeros((126, 126), np.int16),
                        vs=np.float64(0.005), hs=np.float64(0.08), size_xy=np.array([10.0, 10.0]),
                        tile_px=np.array([126, 126]), grid_rc=np.array([1, 1]),
                        terrain_origins=np.zeros((1, 1, 3), np.float32), site=np.bool_(False))


def test_probe_row_end_to_end_on_a_synthetic_bank(PB, TL, AT, tmp_path):
    torch.manual_seed(5)
    lay = TL.Layout("v1", 10, None)
    ac, est = TL.build(lay)
    ck = tmp_path / "model_1.pt"
    torch.save({"model_state_dict": ac.state_dict(), "estimator_state_dict": est.state_dict()}, ck)
    sr = AT.site_raster()
    kind = np.zeros((126, 126), np.int8)
    kind[90:110, 30:100] = sr.KIND_PIT                          # x 2.2 - 3.8 m, y -2.6 - 3.0 m (the tile is +-5 m)
    origins = _layers_npz(tmp_path / "layers.npz", kind)
    n = 40
    rng = np.random.default_rng(6)
    root = np.zeros((n, 3), np.float32)
    root[:20, 0] = -3.0                                         # the v1 rays (|x| <= 1.2 m) on ground only
    root[20:30, 0] = 0.0                                        # likewise
    root[30:, 0] = 1.9                                          # the front rays reach 3.1 m; the feet 0.3 m from the pit
    feet = np.repeat(root[:, None], 6, 1)
    force = np.zeros((n, 6), np.float32)
    force[::2, [0, 3, 4]] = 50.0
    force[1::2] = 50.0
    cmd = np.zeros((n, 3), np.float32)
    cmd[:, 0] = 0.25
    cmd[35:, 0] = 0.0                                           # 5 hazard states at a stand command: out of gate d
    bank = {"obs": rng.standard_normal((n, lay.width)).astype(np.float32), "root_pos_w": root,
            "root_quat_w": np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1)), "foot_pos_w": feet,
            "foot_force": force, "scan_z": np.full(n, 0.55, np.float32), "level_root": np.zeros(n, np.float32),
            "alive": np.ones(n, bool), "vel_command_b": cmd}
    np.savez_compressed(tmp_path / "bank_w00.npz", **bank)
    (tmp_path / "meta.json").write_text(json.dumps({"complete": True}))
    cls = PB.hazard_classes(bank, "v1", "pits", AT.Raster.from_dump(tmp_path / "layers.npz"))
    assert (cls[:30] == 0).all() and (cls[30:] == 1).all()
    ref = tmp_path / "ref"
    _ref_bank(ref, lay, 25, rng)
    with pytest.raises(ValueError, match="ref-bank-dir"):
        PB.probe_row(ck, tmp_path, "pits")
    out = PB.probe_row(ck, tmp_path, "pits", ref_bank_dir=ref, ig=True, ig_steps=16, ig_max_states=6)
    assert out["layout"] == "v1" and out["terrain_slice"] == [89, 197] and out["n_hazard"] == 5
    assert out["saliency"]["contrast"] is not None and out["saliency"]["contrast"] > 0
    assert out["saliency"]["n_ref"] == 20                       # the suite's 20 moving states only, never the row's own
    assert out["saliency_legacy_report"]["n_hazard"] == 10
    assert out["ig"]["report_only"] and set(out["ig"]["all"]) == {"prop", "scan", "priv_explicit", "priv_latent",
                                                                 "history"}
    assert out["flat_counterfactual"]["hazard_mean"] > 0
    assert origins.shape == (1, 1, 3)


def test_probe_row_pools_a_non_site_reference_bank(PB, TL, AT, tmp_path):
    """The suite-row pool (DESIGN 8.3) is a ring / field bank: its layers.npz has site False (site_rec.py always
    writes one), which Raster.from_dump refuses; every one of its states is a no-hazard reference state."""
    torch.manual_seed(9)
    lay = TL.Layout("v1", 10, None)
    ac, est = TL.build(lay)
    ck = tmp_path / "model_1.pt"
    torch.save({"model_state_dict": ac.state_dict(), "estimator_state_dict": est.state_dict()}, ck)
    rng = np.random.default_rng(10)

    def bank(d: Path, root_x) -> int:
        d.mkdir()
        n = len(root_x)
        root = np.zeros((n, 3), np.float32)
        root[:, 0] = root_x
        force = np.zeros((n, 6), np.float32)
        force[::2, [0, 3, 4]] = 50.0
        force[1::2] = 50.0
        cmd = np.zeros((n, 3), np.float32)
        cmd[:, 0] = 0.25
        np.savez_compressed(d / "bank_w00.npz", obs=rng.standard_normal((n, lay.width)).astype(np.float32),
                            root_pos_w=root, root_quat_w=np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1)),
                            foot_pos_w=np.repeat(root[:, None], 6, 1), foot_force=force,
                            scan_z=np.full(n, 0.55, np.float32), level_root=np.zeros(n, np.float32),
                            alive=np.ones(n, bool), vel_command_b=cmd)
        (d / "meta.json").write_text(json.dumps({"complete": True}))
        return n

    sr = AT.site_raster()
    kind = np.zeros((126, 126), np.int8)
    kind[90:110, 30:100] = sr.KIND_PIT
    bank(tmp_path / "row", [-3.0] * 6 + [1.9] * 4)              # 6 far + 4 near-hazard states
    _layers_npz(tmp_path / "row" / "layers.npz", kind)
    _ref_bank(tmp_path / "ref", lay, 25, rng, n_stand=5)
    with pytest.raises(ValueError, match="not a site generator"):
        AT.Raster.from_dump(tmp_path / "ref" / "layers.npz")
    out = PB.probe_row(ck, tmp_path / "row", "pits", ref_bank_dir=tmp_path / "ref")
    ref = out["reference_pool"]
    assert ref["used"] is True and ref["n"] == 20 and ref["site_raster"] is False
    # gate d's reference is ALWAYS the suite's moving states: the row's own 6 no-hazard states are not in it
    assert out["n_no_hazard"] == 6 and out["n_hazard"] == 4 and out["saliency"]["n_ref"] == 20
    # the pre-STOP-0 definition (own pool + suite top-up below 2000) is still reported
    assert out["saliency_legacy_report"]["n_ref"] == 6 + 25


def test_gate_d_drop_kind_hazard_is_the_drop_not_the_pad(PB, AT, tmp_path):
    """ledge_down: a state is a hazard state when a window point lies > LEDGE_DROP_M below the root's cell (the
    edge of the raised pad), not merely when the window sees pad pixels (the robot spawns ON the pad)."""
    sr = AT.site_raster()
    size, hs = 10.0, 0.08
    tile = int(round(size / hs)) + 1
    kind = np.zeros((tile, tile), np.int8)
    lv = np.zeros((tile, tile), np.int16)
    c = tile // 2
    yy, xx = np.mgrid[:tile, :tile]
    pad = np.hypot(yy - c, xx - c) * hs <= 1.7
    kind[pad] = sr.KIND_LEDGE
    lv[pad] = 60                                                # 0.30 m at vs 0.005
    np.savez_compressed(tmp_path / "layers.npz", height_field=lv, vs=np.float64(0.005), hs=np.float64(hs),
                        size_xy=np.array([size, size]), tile_px=np.array([tile, tile]), grid_rc=np.array([1, 1]),
                        terrain_origins=np.zeros((1, 1, 3), np.float32), site=np.bool_(True), kind=kind, level=lv,
                        surface0=lv, material=np.zeros_like(kind), tile_kind=np.zeros((1, 1), np.int8),
                        tile_cross_r=np.full((1, 1), 3.2, np.float32), tile_d=np.zeros((1, 1), np.float32),
                        tile_centre_level_m=np.zeros((1, 1), np.float32), terrain_names=np.array([["site_ledge_down"]]),
                        mix=np.str_("ledge_down=1"), site_d_range=np.array([0.0, 1.0]), gen_d_range=np.array([0.0, 1.0]))
    R = AT.Raster.from_dump(tmp_path / "layers.npz")
    root = np.array([[0.0, 0.0, 1.35], [1.2, 0.0, 1.35], [3.5, 0.0, 1.05]], np.float32)
    bank = {"root_pos_w": root, "root_quat_w": np.tile(np.array([[1, 0, 0, 0]], np.float32), (3, 1)),
            "foot_pos_w": np.repeat(root[:, None], 6, 1)}
    cls = PB.hazard_classes(bank, "v1", "ledge_down", R)
    # on the pad the v1 window's far points (corner radius 2.08 m > 1.7) lie below the pad: hazard, centre included;
    # off the pad (root level 0) the pad is a rise, not a drop: never a hazard state
    assert cls[0] == 1 and cls[1] == 1 and cls[2] != 1
    # gate d's own classes are foot-distance based: the drop within D_NEAR of a foot (the edge, not the pad centre)
    root = np.array([[0.0, 0.0, 1.35], [1.35, 0.0, 1.35], [0.9, 0.0, 1.35], [3.5, 0.0, 1.05], [1.35, 0.0, 1.35]],
                    np.float32)
    cmd = np.tile(np.array([[0.25, 0.0, 0.0]], np.float32), (5, 1))
    cmd[4] = 0.0                                                           # at the edge but commanded to stand
    bank = {"root_pos_w": root, "root_quat_w": np.tile(np.array([[1, 0, 0, 0]], np.float32), (5, 1)),
            "foot_pos_w": np.repeat(root[:, None], 6, 1), "vel_command_b": cmd}
    gcls, d = PB.gate_d_classes(bank, "ledge_down", R)
    assert gcls.tolist() == [0, 1, -1, 0, -1], (gcls, d)       # centre far; edge near; 0.8 m between; off-pad no drop
    assert d[1] <= PB.D_NEAR_M and not np.isfinite(d[0]) and not np.isfinite(d[3])


def test_phase_bins_and_contrast(PB):
    f = np.zeros((5, 6))
    f[0, [0, 3, 4]] = 10.0          # tripod A {FL, MR, RL}
    f[1, [1, 2, 5]] = 10.0          # tripod B
    f[2] = 10.0                     # all six
    f[3, [0, 1]] = 10.0             # other
    f[4, [0, 3, 4]] = 0.5           # below the 1 N stance line -> no foot loaded: other
    assert PB.phase_bins(f).tolist() == [0, 1, 2, 3, 3]
    S = np.array([4.0, 2.0, 1.0, 1.0, 2.0, 2.0])
    cls = np.array([1, 0, 1, 0, 1, 0])
    bins = np.array([0, 0, 1, 1, 2, 3])
    c = PB.contrast(S, cls, bins)
    # hazard bins tripod_a (S 4 vs ref 2), tripod_b (1 vs 1), all_six (no reference -> dropped), w = 1/3 each
    assert c["dropped_bins"] == ["all_six"] and c["n_hazard"] == 3 and c["n_ref"] == 3
    assert abs(c["contrast"] - (4.0 / 3 + 1.0 / 3) / (2.0 / 3 + 1.0 / 3)) < 1e-12
    # an extra reference pool fills the dropped bin
    c2 = PB.contrast(S, cls, bins, ref_S=np.array([1.0]), ref_bins=np.array([2]))
    assert c2["dropped_bins"] == [] and abs(c2["contrast"] - (7.0 / 3) / (4.0 / 3)) < 1e-12
    assert PB.contrast(S, np.zeros(6, int), bins)["contrast"] is None


def test_sample_points_rotate_the_scan_grid_and_add_v2_patches(PB, OL):
    root = np.array([[10.0, 20.0]])
    grid = OL.scan_grid_points("v1")
    p0 = PB.sample_points("v1", root, np.array([0.0]))
    assert np.allclose(p0[0], root + grid)
    p90 = PB.sample_points("v1", root, np.array([np.pi / 2]))
    assert np.allclose(p90[0], root + np.stack([-grid[:, 1], grid[:, 0]], 1))
    feet = np.zeros((1, 6, 2)) + root[:, None]
    p2 = PB.sample_points("v2", root, np.array([0.0]), feet)
    assert p2.shape == (1, len(OL.scan_grid_points("v2")) + 150, 2)
    with pytest.raises(ValueError):
        PB.sample_points("v2", root, np.array([0.0]))


# ============================================================================== attribution (§8.5)
HS = 0.08


def _raster(AT, kind, level=None, surface0=None):
    kind = np.asarray(kind, np.int8)
    level = np.zeros(kind.shape) if level is None else np.asarray(level, float)
    surface0 = level.copy() if surface0 is None else np.asarray(surface0, float)
    sr = AT.site_raster()
    consts = {n: int(getattr(sr, n)) for n in dir(sr) if n.startswith("KIND_") and isinstance(getattr(sr, n), int)}
    consts["VOID_KINDS"] = tuple(int(k) for k in sr.VOID_KINDS)
    consts["BLOCKER_KINDS"] = tuple(int(k) for k in sr.BLOCKER_KINDS)

    def to_pixel(x, y):
        gx = np.rint(np.asarray(x) / HS).astype(np.int64)
        gy = np.rint(np.asarray(y) / HS).astype(np.int64)
        on = (gx >= 0) & (gy >= 0) & (gx < kind.shape[0]) & (gy < kind.shape[1])
        return gx, gy, on
    return AT.Raster(kind, level, surface0, HS, to_pixel, consts)


def _ep(n, *, feet=None, root=None, reason="schedule_complete", ei=0, prologue=10, quat=None, force=None):
    root = np.tile([[1.0, 1.0, 0.5]], (n, 1)) if root is None else root
    feet = np.tile(np.array([[1.0, 1.0, 0.0]] * 6)[None], (n, 1, 1)) if feet is None else feet
    seg = np.ones(n, np.int16)
    seg[:prologue] = 0
    return {"env_index": ei, "n_steps": n, "reason": reason, "dt": 0.02, "foot_pos_w": feet,
            "foot_force_norm": np.full((n, 6), 100.0) if force is None else force, "root_pos_w": root,
            "root_quat_w": np.tile([[1.0, 0, 0, 0]], (n, 1)) if quat is None else quat, "segment_id": seg,
            "terrain_z": np.zeros((n, 6)), "leg_pos_w": None}


def test_void_rule_base_rate_and_hazard_verdict(AT):
    sr = AT.site_raster()
    k = np.zeros((60, 60), np.int8)
    k[40:50, 40:50] = sr.KIND_PIT
    R = _raster(AT, k)
    eps, ev = [], {}
    for i in range(10):                                       # completed, no event: 10 x (300 - 10) / 50 windows
        e = _ep(300, ei=i)
        eps.append(e)
    for i in range(10, 15):                                   # falls with a foot in the pit at the end
        e = _ep(200, ei=i, reason="fall")
        e["foot_pos_w"] = e["foot_pos_w"].copy()
        e["foot_pos_w"][-20:, 0, :2] = [3.6, 3.6]             # pixel (45, 45)
        eps.append(e)
    for e in eps:
        ev[e["env_index"]] = AT.events(e, "pits", R)
    assert ev[10][-20:].all() and not ev[10][:-20].any() and not ev[0].any()
    fa = AT.fall_attribution(eps, ev)
    assert fa["base"]["source"] == "completed" and fa["base"]["windows"] == 10 * 5 and fa["base"]["rate"] == 0.0
    assert fa["n_falls"] == 5 and fa["fall_window_rate"] == 1.0 and fa["hazard_caused"] is True
    # base rate above 0.10 -> not hazard-caused
    for e in eps[:10]:
        ev[e["env_index"]] = np.zeros(300, bool)
        ev[e["env_index"]][100] = True                        # one event in one window of each completed episode
    for e in eps[:3]:
        ev[e["env_index"]][[30, 200, 250]] = True
    fa = AT.fall_attribution(eps, ev)
    assert fa["base"]["rate"] > 0.10 and fa["hazard_caused"] is False


def test_base_rate_fallback_and_undefined(AT):
    eps = [_ep(400, ei=i, reason="fall") for i in range(4)]   # no completed episode
    ev = {e["env_index"]: np.zeros(400, bool) for e in eps}
    b = AT.base_rate(eps, ev)
    # windows after the prologue ending >= 2.0 s (100 steps) before the fall: [10, 300] -> 5 per episode = 20
    assert b["source"] == "fallback_falling_ge2s" and b["windows"] == 20 and b["rate"] == 0.0
    b = AT.base_rate(eps[:3], ev)
    assert b["source"] == "undefined" and b["rate"] is None
    fa = AT.fall_attribution(eps[:3], ev)
    assert fa["eligible"] is False and fa["hazard_caused"] is None


def test_ledge_rules(AT):
    lv = np.zeros((60, 60))
    lv[30:, :] = -0.20                                        # a 0.20 m drop at x = 2.4 m
    R = _raster(AT, np.zeros((60, 60), np.int8), level=lv)
    e = _ep(10)
    e["foot_pos_w"] = e["foot_pos_w"].copy()
    e["foot_pos_w"][5:, 2, 0] = 2.6                            # one foot over the lower level
    assert AT._ledge_down(e, R).tolist() == [False] * 5 + [True] * 5
    # ledge_up: riser contact (force > 50 N, within 0.15 m of the riser, z below the upper level + 0.10)
    up = np.zeros((60, 60))
    up[30:, :] = 0.20
    Ru = _raster(AT, np.zeros((60, 60), np.int8), level=up)
    e = _ep(6)
    feet = e["foot_pos_w"].copy()
    feet[0, 0] = [2.3, 1.0, 0.05]                              # at the riser, low, loaded -> event
    feet[1, 0] = [2.3, 1.0, 0.45]                              # above the upper level + 0.10 -> none
    feet[2, 0] = [1.0, 1.0, 0.05]                              # far from the riser
    e["foot_pos_w"] = feet
    force = np.full((6, 6), 100.0)
    force[3:] = 10.0
    feet[3, 0] = [2.3, 1.0, 0.05]                              # at the riser but unloaded
    e["foot_force_norm"] = force
    got = AT._ledge_up(e, Ru)
    assert got[:4].tolist() == [True, False, False, False]
    # pitch > 0.25 rad while the root is within 1.5 m of a riser
    e = _ep(3)
    th = 0.3
    e["root_quat_w"] = np.tile([[np.cos(th / 2), 0.0, np.sin(th / 2), 0.0]], (3, 1))
    e["foot_force_norm"] = np.zeros((3, 6))
    assert AT._ledge_up(e, Ru).all()                           # root (1, 1) is 1.4 m from the riser at 2.4
    assert abs(AT.quat_pitch(e["root_quat_w"][0]) - th) < 1e-12
    e["root_pos_w"] = np.tile([[0.2, 1.0, 0.5]], (3, 1))       # 2.2 m away
    assert not AT._ledge_up(e, Ru).any()


def test_rubble_and_body_rules(AT):
    sr = AT.site_raster()
    k = np.zeros((60, 60), np.int8)
    k[10:30, 10:30] = sr.KIND_RUBBLE
    s0 = np.zeros((60, 60))
    s0[20, 20] = 0.15                                          # a 0.15 m step at pixel (20, 20) and its neighbours
    R = _raster(AT, k, surface0=s0)
    e = _ep(2)
    feet = e["foot_pos_w"].copy()
    feet[0, 0, :2] = [20 * HS, 20 * HS]
    feet[1, 0, :2] = [15 * HS, 15 * HS]                        # rubble but flat
    e["foot_pos_w"] = feet
    assert AT.events(e, "rubble", R).tolist() == [True, False]
    ks = np.zeros((60, 60), np.int8)
    ks[40, 40] = sr.KIND_SNAG
    Rs = _raster(AT, ks)
    e = _ep(3)
    e["crash"] = {"f_xy": np.array([[60.0, 0.0], [60.0, 0.0], [40.0, 0.0]], np.float16),
                  "xy": np.array([[[40 * HS + 0.1, 40 * HS], [0, 0]], [[1.0, 1.0], [0, 0]],
                                  [[40 * HS, 40 * HS], [0, 0]]], np.float32),
                  "heading": np.zeros(3, np.float32), "body_names": ["body", "FL_Hip"]}
    assert AT.events(e, "snags", Rs).tolist() == [True, False, False]


def test_field_rows_use_terrain_z_and_rules_are_frozen(AT):
    e = _ep(4)
    e["terrain_z"] = np.zeros((4, 6))
    e["terrain_z"][2, 3] = -0.06
    assert AT.events(e, "field", None).tolist() == [False, False, True, False]
    assert AT.kind_of_scenario("site_ledge_up__omni_flat") == "ledge_up"
    assert AT.kind_of_scenario("field_hard__omni") == "field"
    with pytest.raises(ValueError):
        AT.kind_of_scenario("site_lava__omni")
    assert (AT.FALL_WINDOW_S, AT.HAZARD_RATE_MIN, AT.BASE_MAX, AT.MIN_WINDOWS) == (1.0, 0.70, 0.10, 20)
    assert len(AT.rules_sha256()) == 64


def test_scan_visibility_reads_the_v1_rays_before_the_first_event(AT):
    sr = AT.site_raster()
    k = np.zeros((200, 200), np.int8)
    k[100:110, 50:150] = sr.KIND_TRENCH                       # x 8.0 - 8.8 m
    R = _raster(AT, k)
    n = 200
    root = np.zeros((n, 3))
    root[:, 0] = np.linspace(4.0, 8.2, n)                     # walking +x into the trench
    root[:, 1] = 8.0
    e = _ep(n, root=root, reason="fall")
    feet = np.tile(root[:, None], (1, 6, 1))
    e["foot_pos_w"] = feet
    ev = {0: AT.events(e, "trench", R)}
    vis = AT.scan_visibility([e], ev, "trench", R)
    assert vis["n"] == 1 and vis["visible"] == 1
    far = _ep(n, root=root - [3.0, 0, 0], reason="fall")       # event never inside the fall window
    far["foot_pos_w"] = np.tile((root - [3.0, 0, 0])[:, None], (1, 6, 1))
    ev2 = {0: np.zeros(n, bool)}
    assert AT.scan_visibility([far], ev2, "trench", R)["falls_without_event"] == 1


def test_layers_dump_round_trip_through_world_pixel(AT, tmp_path):
    sr = AT.site_raster()
    tile_px = (126, 126)
    kind = np.zeros((2 * tile_px[0], 1 * tile_px[1]), np.int8)
    kind[tile_px[0] + 58:tile_px[0] + 68, 58:68] = sr.KIND_PIT  # a pit around the centre of tile (1, 0)
    origins = np.array([[[0.0, 0.0, 0.0]], [[10.0, 0.0, 0.0]]], np.float32)
    np.savez_compressed(tmp_path / "layers.npz", height_field=np.zeros(kind.shape, np.int16), vs=np.float64(0.005),
                        hs=np.float64(0.08), size_xy=np.array([10.0, 10.0]), tile_px=np.array(tile_px),
                        grid_rc=np.array([2, 1]), terrain_origins=origins, site=np.bool_(True), kind=kind,
                        level=np.zeros(kind.shape, np.int16), surface0=np.zeros(kind.shape, np.int16),
                        material=np.zeros(kind.shape, np.int8), tile_kind=np.zeros((2, 1), np.int8),
                        tile_cross_r=np.zeros((2, 1), np.float32), tile_d=np.zeros((2, 1), np.float32),
                        tile_centre_level_m=np.zeros((2, 1), np.float32), terrain_names=np.array([["a"], ["b"]]),
                        mix=np.str_("pits=1"), site_d_range=np.array([0.0, 1.0]), gen_d_range=np.array([0.0, 1.0]))
    R = AT.Raster.from_dump(tmp_path / "layers.npz")
    gx, gy, on = sr.world_pixel(np.array([10.0]), np.array([0.0]), sr.load_layers_dump(tmp_path / "layers.npz")
                                ["frame"], origins)
    assert R.kind_at(np.array([10.0]), np.array([0.0]))[0] == kind[gx[0], gy[0]] == sr.KIND_PIT and on[0]
    assert R.kind_at(np.array([0.0]), np.array([0.0]))[0] == sr.KIND_GROUND           # tile (0, 0)'s centre
    assert R.kind_at(np.array([500.0]), np.array([0.0]))[0] == sr.KIND_GROUND        # off-terrain


@needs_w5_math
def test_crash_rule_drops_the_fall_window_and_needs_horizontal_force(AT):
    sr = AT.site_raster()
    k = np.zeros((100, 100), np.int8)
    k[50:52, 0:100] = sr.KIND_BLOCKER_WALL                     # a wall at x 4.0 - 4.1 m
    R = _raster(AT, k)
    n = 200
    xy = np.zeros((n, 2, 2), np.float32)
    xy[:, 0] = [3.95, 2.0]                                     # the chassis right at the wall
    xy[:, 1] = [1.0, 2.0]                                      # a hip far from it
    f = np.zeros((n, 2), np.float16)
    f[20, 0] = 300.0                                           # one crash step, early
    f[190, 0] = 300.0                                          # and one in the last 1.0 s of a fall
    f[30, 1] = 300.0                                           # far from a blocker: never a crash
    crash = {"f_xy": f[:, None], "xy": xy[:, None], "heading": np.zeros((n, 1), np.float32),
             "body_names": np.array(["body", "FL_Hip"])}
    e = _ep(n, reason="schedule_complete")
    AT.attach_crash([e], crash)
    out = AT.crash_attribution([e], R, 120.0)
    assert out["per_episode"][0]["crash"] and out["per_episode"][0]["crash_steps"] == 2
    e2 = _ep(n, reason="fall")
    f2 = f.copy()
    f2[20, 0] = 0.0
    AT.attach_crash([e2], {**crash, "f_xy": f2[:, None]})
    out = AT.crash_attribution([e2], R, 120.0)
    assert not out["per_episode"][0]["crash"]                  # only a fall-window contact
    assert AT.crash_attribution([e], R, 400.0)["crash_rate"] == 0.0
    q = AT.crash_force_quantiles([e2])
    assert q["n"] == 2 * (n - 50)


# ============================================================================== manifests (§8.4)
def test_manifest_generator_is_deterministic_and_writes_the_rows(MM, tmp_path):
    a = MM.render(MM.DEFAULT_SPEC, "DEFAULT_SPEC")
    assert a == MM.render(copy.deepcopy(MM.DEFAULT_SPEC), "DEFAULT_SPEC")
    doc = yaml.safe_load(a)
    ids = [s["id"] for s in doc["scenarios"]]
    for kind in MM.HAZARD_KINDS:
        assert f"site_{kind}__omni" in ids and f"site_{kind}__omni_flat" in ids
    assert {"site_blockers__omni", "field_hard__omni_flat", "field_light__omni_flat", "suite__omni_flat"} <= set(ids)
    by = {s["id"]: s for s in doc["scenarios"]}
    p = by["site_pits__omni"]
    assert p["env"] == {"KRABBY_FLAT_TERRAIN_MODE": "light", "KRABBY_FLAT_TERRAIN_FLAT_FRAC": "0.0",
                        "KRABBY_FLAT_TERRAIN_GEOM": "site", "KRABBY_SITE_MIX": "pits=20", "KRABBY_SITE_DIFF": "0:1",
                        "KRABBY_FLAT_TERRAIN_DIFF": "0.20:1.0"}
    base = {s["id"]: s for s in yaml.safe_load((OMNI / MM.DEFAULT_SPEC["base_manifest"]).read_text())["scenarios"]}
    fh = base["field_hard__omni"]
    assert p["schedule"] == fh["schedule"] and p["episode_length_s"] == 80.0 and p["episodes"] == 100
    assert p["role"] == "teacher"
    assert by["site_blockers__omni"]["env"]["KRABBY_SITE_MIX"] == "chests=10,walls=10"
    t = by["field_hard__omni_flat"]
    assert t["env"] == {**fh["env"], "KRABBY_OMNI_SCAN_ABLATE": "flat"} and t["schedule"] == fh["schedule"]
    assert by["suite__omni_flat"]["env"] == {"KRABBY_OMNI_SCAN_ABLATE": "flat"}
    keys = set(_load(OMNI / "config/crab_hex/site_keys.py", "site_teacher_site_keys").eval_strip_keys())
    assert not any(keys & set(s.get("env") or {}) for s in doc["scenarios"])     # no site-DR key by default
    # report twins and the site-DR report rows
    spec = copy.deepcopy(MM.DEFAULT_SPEC)
    spec["report_twins"] = {"zero": ["site_pits__omni"], "freeze": ["field_hard__omni"]}
    spec["sitedr"]["kinds"] = ["pits"]
    spec["kinds"]["pits"] = "0.2:0.6"
    by = {s["id"]: s for s in yaml.safe_load(MM.render(spec, "s"))["scenarios"]}
    assert by["site_pits__omni_zero"]["env"]["KRABBY_OMNI_SCAN_ABLATE"] == "zero"
    assert by["field_hard__omni_freeze"]["env"]["KRABBY_OMNI_SCAN_ABLATE"] == "freeze"
    dr = by["site_pits__omni_sitedr"]["env"]
    assert set(MM.SITE_DR_KEYS) <= set(dr) and dr["KRABBY_SITE_DIFF"] == "0.2:0.6"
    assert set(MM.SITE_DR_KEYS) <= keys
    for bad in ({"kinds": {"lava": "0:1"}}, {"sitedr": {"kinds": [], "env": {"KRABBY_SITE_PROMOTE": "1"}}},
                {"kinds": {"pits": "0.6:0.2"}}):
        with pytest.raises(ValueError):
            MM.build({**copy.deepcopy(MM.DEFAULT_SPEC), **bad})
    out = tmp_path / "s.yaml"
    assert MM.main(["--out", str(out)]) == 0 and out.read_text() == a
    assert MM.main(["--out", str(out), "--check"]) == 0
    out.write_text(a + "# edited\n")
    assert MM.main(["--out", str(out), "--check"]) == 1


# ============================================================================== site_rec.py / site_row.sh (§8.2)
def test_site_rec_argument_split():
    sr = _load(SCRIPTS / "site_rec.py", "site_teacher_site_rec")
    o, rest = sr.parse(["--rec-out", "/tmp/x", "--banks", "--cadence", "5", "--", "--headless", "--scenario", "s"])
    assert o.banks and o.crash and o.cadence == 5 and rest == ["--headless", "--scenario", "s"]
    o, _ = sr.parse(["--rec-out", "/tmp/x", "--no-crash", "--"])
    assert not o.crash and not o.banks
    for bad in (["--rec-out", "/tmp/x"], ["--rec-out", "rel", "--"], ["--rec-out", "/x", "--cadence", "0", "--"]):
        with pytest.raises(SystemExit):
            sr.parse(bad)


def _row_files(tmp_path):
    ck = tmp_path / "model_1.pt"
    ck.write_bytes(b"x")
    envf = tmp_path / "row.env"
    envf.write_text("KRABBY_OMNI_PHASE=2a\nKRABBY_SITE_PROMOTE=1\nKRABBY_PLANT=A15+B\n")
    man = tmp_path / "m.yaml"
    man.write_text("scenarios: []\n")
    return ck, envf, man


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "TP_"))}


def test_site_row_dry_run_keeps_the_gate_row_contract(tmp_path):
    sh = str(SCRIPTS / "site_row.sh")
    ck, envf, man = _row_files(tmp_path)
    args = ["bash", sh, "N", str(ck), str(envf), str(man), "site_pits__omni", "1", "--policy-role", "teacher"]
    env = {**_clean_env(), "TP_OUT": str(tmp_path / "out"), "TP_ROW_DRY": "1", "TP_STRIP_KEYS": "KRABBY_SITE_PROMOTE",
           "TP_REC_ARGS": "--banks --cadence 10"}
    r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "# stripped: KRABBY_SITE_PROMOTE"
    assert "KRABBY_SITE_PROMOTE=1" not in lines and "KRABBY_OMNI_PHASE=2a" in lines
    cmd = next(ln for ln in lines if "site_rec.py" in ln)
    assert "--rec-out " + str(tmp_path / "out" / "site_rec_staging") in cmd and " --banks --cadence 10 -- --headless" \
        in cmd
    assert "--scenario site_pits__omni --env-seed 1 --checkpoint " + str(ck) in cmd and cmd.endswith("teacher")
    assert lines[-1].startswith("TPROW END name=N rc=0")
    r = subprocess.run(args, capture_output=True, text=True, env={**env, "TP_REC_ARGS": "--evil"}, timeout=60)
    assert r.returncode == 2 and "not a recorder option" in r.stdout
    r = subprocess.run(["bash", sh, "N", "rel/ck.pt", "/a", "/b", "s", "1"], capture_output=True, text=True,
                       env={**_clean_env(), "TP_OUT": str(tmp_path)}, timeout=60)
    assert r.returncode == 2 and "relative path refused" in r.stdout


def test_site_row_differs_from_gate_row_only_where_it_must():
    """The shared contract lines (validation, strip, level file, waits, cap, stamp checks) are gate_row.sh's."""
    gate = (TP / "gate_row.sh").read_text().splitlines()
    site = (SCRIPTS / "site_row.sh").read_text()
    for ln in gate:
        s = ln.strip()
        if s.startswith(("case ", "for k in", "envs=", "dropped=", "level_envs=", "unset_args=", "[ -f \"$d/$f\" ]",
                         "[ -d \"$d/raw\" ]", "CAP=", "NONKIT_PAT=", "PY=", "PYP=", "TOOLS=")):
            assert s in site, s


# ============================================================================== pipeline row strip / gen refusal (§8.6)
@pytest.fixture(scope="module")
def P():
    if not HAVE_W5_KNOBS:
        pytest.skip("site_task_knobs.py (W5) not landed: the pipeline's gen composes through omni_knobs")
    return _load(TP / "pipeline.py", "tp_pipeline")


def _tspec(P, tmp_path, mutate=None):
    d = tmp_path / "camp"
    d.mkdir(parents=True, exist_ok=True)
    for n in ("thresholds_v0.json", "thresholds_v1.json", "thresholds_v1_1.json", "thresholds_v1_2.json",
              "threshold_inputs.yaml", "threshold_inputs_v1.yaml", "threshold_inputs_v1_1.yaml",
              "threshold_inputs_v1_2.yaml"):
        if (PL / n).is_file():
            shutil.copy(PL / n, d / n)
    doc = yaml.safe_load((PL / "pipeline.yaml").read_text())
    doc["N_p"] = 2500
    doc["x_rule"] = "report_only"
    for st in doc["stages"]:
        if st["id"] == "sel":
            st["completion_margin"]["manifest_shape_split"] = 0.03
    if mutate:
        mutate(doc)
    (d / "pipeline.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return P.Spec(d / "pipeline.yaml")


def _stage(doc, sid):
    return next(s for s in doc["stages"] if s["id"] == sid)


@needs_w5_knobs
def test_row_strip_is_validated_and_reaches_tp_strip_keys(P, tmp_path):
    spec = _tspec(P, tmp_path, lambda d: _stage(d, "p2a").__setitem__("row_strip", ["KRABBY_SITE_PROMOTE"]))
    assert not [x for x in P.graph_problems(spec) if "row_strip" in x]
    assert P.stage_row_strip(spec, "p2a") == ("KRABBY_SITE_PROMOTE",) and P.stage_row_strip(spec, "s1") == ()
    P.gen(spec, "R18")
    ctx = P.Ctx(spec, "R18")
    job = P.row_job(ctx, "p2a", "suite@1", ckpt=str(tmp_path / "model_1.pt"), name="N", strip=("KRABBY_X",))
    assert job["strip"] == ["KRABBY_X", "KRABBY_SITE_PROMOTE"]
    plain = P.row_job(ctx, "s1", "suite@1", ckpt=str(tmp_path / "model_1.pt"), name="N")
    assert plain["strip"] == []                                  # a pre-site stage's job is unchanged
    env, cmd = P.row_launch(ctx, job)
    assert env["TP_STRIP_KEYS"] == "KRABBY_X KRABBY_SITE_PROMOTE" and cmd[0].endswith("gate_row.sh")
    assert "TP_STRIP_KEYS" not in P.row_launch(ctx, plain)[0]
    # the launcher's dry view: a leaked key is dropped and recorded
    ck, envf, man = _row_files(tmp_path)
    r = subprocess.run(["bash", cmd[0], "N", str(ck), str(envf), str(man), job["scenario"], "1"], capture_output=True,
                       text=True, env={**_clean_env(), **env, "TP_OUT": str(tmp_path / "o"), "TP_ROW_DRY": "1"},
                       timeout=60)
    assert r.returncode == 0 and r.stdout.splitlines()[0] == "# stripped: KRABBY_SITE_PROMOTE"
    assert "KRABBY_SITE_PROMOTE=1" not in r.stdout.splitlines()
    # a report-only site-DR family keeps its keys
    spec2 = _tspec(P, tmp_path / "b", lambda d: (_stage(d, "p2a").__setitem__("row_strip", ["KRABBY_SITE_PROMOTE"]),
                                                  d["rows"]["suite"].__setitem__("site_dr_report", True)))
    P.gen(spec2, "R18")
    assert P.row_job(P.Ctx(spec2, "R18"), "p2a", "suite@1", ckpt="/c.pt", name="N")["strip"] == []
    bad = _tspec(P, tmp_path / "c", lambda d: (_stage(d, "p2a").__setitem__("row_strip", ["KRABBY_OMNI_PHASE"]),
                                               d["rows"]["suite"].__setitem__("site_dr_report", "yes")))
    probs = P.graph_problems(bad)
    assert any("row_strip ['KRABBY_OMNI_PHASE'] not in site_keys" in x for x in probs)
    assert any("site_dr_report must be true / false" in x for x in probs)


@needs_w5_knobs
def test_gen_refuses_a_composed_row_env_with_a_site_key(P, tmp_path, monkeypatch):
    spec = _tspec(P, tmp_path)
    real = P.composed_envs

    def leaky(sp, run, sid):
        ce = real(sp, run, sid)
        if sid == "p2a":
            ce["rows"]["field_hard"] = {**ce["rows"].get("field_hard", ce["eval"]), "KRABBY_SITE_FOOT_FRICTION": "0.3:1"}
        return ce
    monkeypatch.setattr(P, "composed_envs", leaky)
    with pytest.raises(ValueError, match="gen refused .*p2a row family field_hard.*KRABBY_SITE_FOOT_FRICTION"):
        P.gen_files(spec, "R18")
    spec2 = _tspec(P, tmp_path / "b", lambda d: d["rows"]["field_hard"].__setitem__("site_dr_report", True))
    P.gen_files(spec2, "R18")                                    # a report-only site-DR family may carry it
    ce = {"eval": {"KRABBY_SITE_IMPACT": "2.0"}, "rows": {}}
    assert P.site_key_refusals(spec2, "p2a", ce) == ["stage p2a: the composed eval env carries ['KRABBY_SITE_IMPACT']"]
    monkeypatch.setattr(P, "composed_envs", real)
    assert P.gen_files(spec, "R18")                              # the shipped F19 spec composes no site key


# ============================================================================== STOP 1b (PLAN_rev1), monitors, queues
@pytest.fixture(scope="module")
def SMON():
    return _load(CAMP / "results/replan/scripts/stall_monitor.py", "site_teacher_stall_monitor")


@pytest.fixture(scope="module")
def S6():
    return _load(SCRIPTS / "step6_envs.py", "site_teacher_step6_envs_tests")


PRE = "Metrics/base_parkour/"
FIRST = 25992                       # pilot-2 resumes T* at model_25992: tfevents steps start there


def _lines(RO, **over):
    """A frozen, valid pilot2_lines.json built from the template (the null replay's p95 and T2's escape lines filled)."""
    ln = RO.stop1b_lines_template()
    ln["frozen_at"] = "2026-10-29T12:00:00"
    ln["t1"]["null_p95_m"] = {"trench": 0.10, "ledge_down": 0.10}
    ln["t2"]["escape_m"] = {k: 0.5 for k in ln["t2"]["kinds"]}
    for k, v in over.items():
        ln[k] = v
    return ln


def _decide_base(RO, **over):
    s = {"acceptance": "PASS", "neutrality": "PASS", "t4": "MET", "t4_replay": None, "r1": "MET",
         "r4": {"straddle": "MET", "ledge_up": "MET"}, "t1": {"trench": True, "ledge_down": True},
         "m": {"trench": True, "ledge_down": True}, "t2": "MET", "r2": "MET", "v": 0.9, "t3": "MET"}
    s.update(over)
    return RO.stop1b_decide(s)


def test_stop1b_decision_table_rows_and_precedence(RO):
    d = _decide_base(RO)
    assert d["verdict"] == "CONTINUE" and {r["row"] for r in d["rows"]} == {"r2_met", "every_line_met"}
    # the hard lines: HALT for a defect / a T4 replay mismatch; stop and ask otherwise
    assert _decide_base(RO, acceptance="FAIL")["verdict"] == "HALT"
    assert _decide_base(RO, neutrality="FAIL", r1="FAIL")["verdict"] == "HALT"            # HALT beats stop-and-ask
    assert _decide_base(RO, t4="FAIL", t4_replay="MISMATCH")["verdict"] == "HALT"
    for rep in ("MATCH", None):
        assert _decide_base(RO, t4="FAIL", t4_replay=rep)["verdict"] == "STOP_AND_ASK"
    assert _decide_base(RO, r1="FAIL")["verdict"] == "STOP_AND_ASK"
    assert _decide_base(RO, r4={"straddle": "MET", "ledge_up": "FAIL"})["verdict"] == "STOP_AND_ASK"
    # precedence: C1-C7 / neutrality, T4, R1, R4 and T1 override "R2 met"
    for over in ({"r1": "FAIL"}, {"t4": "FAIL", "t4_replay": "MATCH"}, {"t1": {"trench": False, "ledge_down": True}}):
        d = _decide_base(RO, r2="MET", **over)
        assert d["verdict"] == "STOP_AND_ASK" and any(r["row"] == "r2_met" for r in d["rows"])
        assert all(r["action"] == "STOP_AND_ASK" for r in d["acting"])
    # T1 read with M: both are stop and ask, with different readings
    d = _decide_base(RO, t1={"trench": False, "ledge_down": True}, m={"trench": True, "ledge_down": True})
    assert [r["row"] for r in d["acting"]] == ["t1_fail_m_met:trench"]
    d = _decide_base(RO, t1={"trench": True, "ledge_down": False}, m={"trench": True, "ledge_down": False})
    assert [r["row"] for r in d["acting"]] == ["t1_fail_m_missed:ledge_down"]
    # T1 met, T2 at 0 kinds: continue (recorded), never the catch-all
    d = _decide_base(RO, t2="BELOW_HALF")
    assert d["verdict"] == "CONTINUE" and "t1_met_t2_zero" in {r["row"] for r in d["rows"]}
    # R2 below half: V >= 0.80 (or not computable) is stop and ask; V < 0.80 excuses it and T3 decides
    assert [r["row"] for r in _decide_base(RO, r2="BELOW_HALF", v=0.85)["acting"]] == ["r2_below_v_ge"]
    assert [r["row"] for r in _decide_base(RO, r2="BELOW_HALF", v=None)["acting"]] == ["r2_below_v_ge"]
    for t3, want in (("RISING", "STOP_AND_ASK"), ("UNREADABLE", "STOP_AND_ASK"), ("BAND", "CONTINUE"),
                     ("MET", "CONTINUE")):
        assert _decide_base(RO, r2="BELOW_HALF", v=0.70, t3=t3)["verdict"] == want, t3
    # R2 in the band: T3 rising stops, UNREADABLE is the band default, not rising continues by default
    assert [r["row"] for r in _decide_base(RO, r2="BAND", t3="RISING")["acting"]] == ["r2_band_t3_rising"]
    d = _decide_base(RO, r2="BAND", t3="UNREADABLE")
    assert d["verdict"] == "CONTINUE" and "r2_band_t3_unreadable" in {r["row"] for r in d["rows"]}
    d = _decide_base(RO, r2="BAND", t3="BAND", t2="BAND")
    assert d["verdict"] == "CONTINUE" and [r["row"] for r in d["acting"]] == ["band_default"]
    # R2 met: T3 rising recorded, never a stop
    d = _decide_base(RO, t3="RISING")
    assert d["verdict"] == "CONTINUE" and "T3 rising recorded" in d["acting"][0]["why"]
    # a below-half line no row covers: T2 at 0 kinds while T1 is not computable -> the catch-all, never CONTINUE
    d = _decide_base(RO, t1={"trench": None, "ledge_down": True}, t2="BELOW_HALF")
    assert d["verdict"] == "STOP_AND_ASK" and d["acting"][0]["row"] == "below_half_unlisted"
    # not computable binding inputs: INCOMPLETE unless a HALT / stop row acts
    d = _decide_base(RO, acceptance="INCOMPLETE")
    assert d["verdict"] == "INCOMPLETE" and d["not_computable"] == ["acceptance"]
    assert _decide_base(RO, acceptance="INCOMPLETE", r1="FAIL")["verdict"] == "STOP_AND_ASK"
    assert _decide_base(RO, r2="INVALID")["verdict"] == "INCOMPLETE"
    assert "t3" in _decide_base(RO, r2="BAND", t3="INCOMPLETE")["not_computable"]


def test_t3_statistic_bins_se_and_rising_line(RO):
    assert RO.t3_stat([], -0.05, 0.05, 2.0)["status"] == "UNREADABLE"
    bins = [(40, 20, 50, 10), (20, 10, 40, 30)]                   # 0.5 -> 0.2 (w 40) and 0.5 -> 0.75 (w 20)
    r = RO.t3_stat(bins, -0.05, 0.05, 2.0)
    want = (40 * (0.2 - 0.5) + 20 * (0.75 - 0.5)) / 60
    var = [0.25 / 40 + 0.16 / 50, 0.25 / 20 + 0.1875 / 40]
    se = float(np.sqrt(40 ** 2 * var[0] + 20 ** 2 * var[1])) / 60
    assert abs(r["t3"] - want) < 1e-12 and abs(r["se_diff"] - se) < 1e-12 and r["status"] == "MET"
    # rising is > +max(0.05, 2 SE): a +0.06 change reads BAND when 2 SE > 0.06, RISING when the bins are large
    small = RO.t3_stat([(20, 10, 20, 11)], -0.05, 0.05, 2.0)       # +0.05, SE ~ 0.16
    assert small["status"] == "BAND" and small["rise_threshold"] > 0.05
    big = RO.t3_stat([(4000, 2000, 4000, 2400)], -0.05, 0.05, 2.0)  # +0.10, SE ~ 0.011
    assert big["status"] == "RISING" and abs(big["rise_threshold"] - 0.05) < 1e-12
    assert RO.t3_stat([(20, 10, 20, 10)], -0.05, 0.05, 2.0)["status"] == "BAND"   # no change: not rising


def _series(n=2000, first=FIRST):
    return np.arange(first, first + n)


def _count_tag(n, events, first=FIRST, num_steps=24):
    """A zero-filled count tag as the runner logs it: ``count / num_steps`` at the iteration of each event."""
    v = np.zeros(n)
    for it, c in events.items():
        v[it] += c / num_steps
    return (_series(n, first), v)


def test_telemetry_reads_windowed_counts_and_the_lines(RO):
    n = 2000
    ln = _lines(RO)
    sc = {PRE + "site_level/trench": (_series(n), np.full(n, 1.5)),
          PRE + "site_metres/trench": (_series(n), np.linspace(0.05, 0.25, n)),
          PRE + "site_level/ledge_down": (_series(n), np.full(n, 0.5)),
          PRE + "site_metres/ledge_down": (_series(n), np.full(n, 0.08))}
    # trench votes in the last 300 its: 6 up, 4 down (share 0.6); ledge_down: 9 up, 1 down (share 0.9)
    sc[PRE + "site_cnt_up/trench"] = _count_tag(n, {1700 + 10 * i: 1 for i in range(6)})
    sc[PRE + "site_cnt_down/trench"] = _count_tag(n, {1800 + 10 * i: 1 for i in range(4)})
    sc[PRE + "site_cnt_up/ledge_down"] = _count_tag(n, {1750 + 10 * i: 1 for i in range(9)})
    sc[PRE + "site_cnt_down/ledge_down"] = _count_tag(n, {1990: 1})
    for k, (x, f) in {"trench": (3, 5), "ledge_down": (2, 1), "pits": (0, 4)}.items():  # T2: crossed - failed
        sc[PRE + f"site_cnt_crossed/{k}"] = _count_tag(n, {1900: x})
        sc[PRE + f"site_cnt_failed/{k}"] = _count_tag(n, {1950: f})
    sc[PRE + "site_metres/pits"] = (_series(n), np.full(n, 0.6))                         # pits escapes in metres
    tel = RO.Telemetry(sc, 24)
    assert tel.first == FIRST and tel.n_its == n and tel.last(100) == (1900, 2000)
    assert abs(tel.count("site_cnt_up", "trench", 1700, 2000) - 6.0) < 1e-9
    t1 = RO.t1_read(tel, ln)
    assert t1["kinds"]["trench"]["met"] is True and t1["kinds"]["ledge_down"]["met"] is False
    assert t1["kinds"]["trench"]["line_m"] == 0.198 and t1["status"] == "FAIL"
    m = RO.m_read(tel, ln)
    assert m["kinds"]["trench"]["met"] is True and abs(m["kinds"]["trench"]["up_share"] - 0.6) < 1e-9
    assert m["kinds"]["ledge_down"]["met"] is False                                       # level 0.5 < 1, share 0.9
    t2 = RO.t2_read(tel, ln)
    assert t2["kinds"]["trench"]["counts"] is False and t2["kinds"]["ledge_down"]["counts"] is True
    assert t2["kinds"]["pits"]["escaped"] is True and t2["n_kinds"] == 2 and t2["status"] == "MET"
    # T3: level-banded ends / crash per window; band 0-2 qualifies, 3-5 has 10 ends only
    for k in ("chests", "walls"):
        for lv in range(10):
            early = {600: 30, 700: 10} if (lv == 1 and k == "chests") else ({800: 10} if lv == 4 else {})
            late = {1300: 40} if (lv == 1 and k == "chests") else ({1400: 30} if lv == 4 else {})
            sc[PRE + f"site_cnt_end_l{lv}/{k}"] = _count_tag(n, {**early, **late})
            crash_e = {600: 20} if (lv == 1 and k == "chests") else {}
            crash_l = {1300: 10} if (lv == 1 and k == "chests") else {}
            sc[PRE + f"site_cnt_crash_l{lv}/{k}"] = _count_tag(n, {**crash_e, **crash_l})
    t3 = RO.t3_read(RO.Telemetry(sc, 24), ln)
    assert t3["bins"]["chests 0-2"]["qualifies"] is True and t3["bins"]["chests 3-5"]["qualifies"] is False
    assert t3["n_bins"] == 1 and abs(t3["t3"] - (10 / 40 - 20 / 40)) < 1e-12 and t3["status"] == "MET"
    assert t3["unbinned"]["chests"]["early"] == 20 / 50                       # every band: 40 + 10 early ends
    # T4: pooled over the blocker kinds and the whole run; the C3 fallback lowers the line
    for k, (stp, blk) in {"chests": (100, 90), "walls": (100, 60)}.items():
        sc[PRE + f"site_blk_t4_steps/{k}"] = _count_tag(n, {10: stp})
        sc[PRE + f"site_blk_t4_blocked/{k}"] = _count_tag(n, {10: blk})
    tel = RO.Telemetry(sc, 24)
    t4 = RO.t4_read(tel, ln, None)
    assert abs(t4["value"] - 0.75) < 1e-12 and t4["line"] == 0.80 and t4["status"] == "FAIL"
    t4c = RO.t4_read(tel, ln, 0.84)                                  # C3 read 0.84 < 0.90 -> line 0.74
    assert abs(t4c["line"] - 0.74) < 1e-12 and t4c["status"] == "MET"
    assert RO.t4_read(tel, ln, 0.95)["line"] == 0.80


def test_vote_clause_truth_table(SMON):
    #      up down ends   -> clause, share, rate                    (up-share < 0.5 OR rate < 0.3)
    table = [((3, 1, 10), (False, 0.75, 0.4)),
             ((1, 3, 10), (True, 0.25, 0.4)),
             ((2, 2, 10), (False, 0.5, 0.4)),                    # share exactly 0.5 is not < 0.5
             ((2, 0, 10), (True, 1.0, 0.2)),                     # rate 0.2 < 0.3 (a rim that holds)
             ((3, 0, 10), (False, 1.0, 0.3)),                    # rate exactly 0.3 is not < 0.3
             ((0, 0, 10), (True, None, 0.0)),                    # no applied vote: the rate decides
             ((0, 0, 0), (None, None, None))]                    # no episode ended: no evidence
    for args, want in table:
        assert SMON.vote_clause(*args) == want, args
    # rule cond: False when the level or slope clause fails; None with no evidence; else the vote clause
    assert SMON.rule_cond(True, 1e-4, True) is True and SMON.rule_cond(True, 1e-4, False) is False
    assert SMON.rule_cond(False, 1e-4, True) is False and SMON.rule_cond(True, 6e-4, True) is False
    assert SMON.rule_cond(True, 1e-4, None) is None and SMON.rule_cond(True, float("nan"), True) is None
    assert SMON.first_fire([True, True, None, True, True, True], list(range(6))) == 5
    assert SMON.first_fire([True, True, False], [0, 1, 2]) is None


def _c6b_stream(n=2000, first=FIRST, ns=24):
    """C6b's synthetic windowed-count stream in A2's tag format (``Metrics/base_parkour/site_cnt_*/<kind>`` logged
    as count / num_steps_per_env; ``site_metres`` / ``site_level`` per iteration). One episode ends at every relative
    it = 5 mod 10. Kinds and their fixed outcome:
      trench    metres 0.05 (< 0.1778), level flat; its < 1000 every end votes up, from 1000 every end holds
                -> the vote clause turns on at the read 1100 -> fires at rel it 1300 (3 reads);
      ledge_down metres low, level flat, 6 up / 4 down per 100 its (share 0.6, rate 1.0) -> never;
      pits      metres 0.30 (above its 0.1667 line), votes stop from 1000 -> never (level clause);
      straddle  metres low, votes stop from 1000, level rising 1e-3 / it -> never (slope clause);
      walls     no metres tag: level 1.0 < 2.0, votes stop from 1500 -> fires at rel it 1800;
      snags     metres low, ends stop altogether from 1000 (no evidence: cond None) -> never."""
    s = np.arange(first, first + n)
    rel = s - first
    end = (rel % 10 == 5).astype(float)
    sc = {}

    def put(stem, k, v):
        sc[PRE + f"{stem}/{k}"] = (s, np.asarray(v, float))

    for k, metres in (("trench", 0.05), ("ledge_down", 0.05), ("pits", 0.30), ("straddle", 0.05), ("snags", 0.01)):
        put("site_metres", k, np.full(n, metres))
    for k in ("trench", "ledge_down", "pits", "snags", "walls"):
        put("site_level", k, np.full(n, 1.0))
    put("site_level", "straddle", 0.2 + 1e-3 * rel)
    for k, stop_at in (("trench", 1000), ("pits", 1000), ("straddle", 1000), ("walls", 1500)):
        up = end * (rel < stop_at)
        put("site_cnt_end", k, end / ns)
        put("site_cnt_up", k, up / ns)
        put("site_cnt_down", k, np.zeros(n))
        put("site_cnt_held", k, (end - up) / ns)
    j = (rel // 10) % 10                                              # ledge_down: 6 up then 4 down per 100 its
    put("site_cnt_end", "ledge_down", end / ns)
    put("site_cnt_up", "ledge_down", end * (j < 6) / ns)
    put("site_cnt_down", "ledge_down", end * (j >= 6) / ns)
    sn = end * (rel < 1000)                                           # snags: every end votes up, then no ends
    put("site_cnt_end", "snags", sn / ns)
    put("site_cnt_up", "snags", sn / ns)
    put("site_cnt_down", "snags", np.zeros(n))
    for k in ("trench", "ledge_down", "pits", "straddle", "walls", "snags"):
        put("site_cnt_crossed", k, np.zeros(n))
        put("site_cnt_failed", k, np.zeros(n))
    return sc


C6B_FIRES = {"trench": 1300, "ledge_down": None, "pits": None, "straddle": None, "walls": 1800, "snags": None}


def test_c6b_rule_on_a_synthetic_windowed_count_stream(SMON, RO):
    sc = _c6b_stream()
    level2 = {k: RO.ladder_m(k, 2.0 / 9) for k in ("trench", "ledge_down", "pits", "straddle", "snags")}
    reads = SMON.read_steps(FIRST, FIRST + 1999)
    got = {}
    for k in C6B_FIRES:
        rows = SMON.rule_reads(sc, k, reads, FIRST, level2_m=level2, num_steps=24)
        f = SMON.first_fire([r["cond"] for r in rows], reads)
        got[k] = None if f is None else f - FIRST
    assert got == C6B_FIRES
    rows = SMON.rule_reads(sc, "trench", reads, FIRST, level2_m=level2, num_steps=24)
    r = next(x for x in rows if x["rel_it"] == 1000)
    assert r["counts"]["end"] == pytest.approx(10.0) and r["up_share"] == 1.0 and r["vote"] is False
    assert r["level_clause"] == "metres"
    r = next(x for x in rows if x["rel_it"] == 1100)
    assert r["vote_rate"] == 0.0 and r["vote"] is True and r["cond"] is True
    w = SMON.rule_reads(sc, "walls", reads, FIRST, level2_m=level2, num_steps=24)
    assert w[0]["level_clause"] == "level"                           # no metres tag: L < 2.0
    sn = SMON.rule_reads(sc, "snags", reads, FIRST, level2_m=level2, num_steps=24)
    assert next(x for x in sn if x["rel_it"] == 1500)["cond"] is None
    # the same through readout's stall report (the lines' stall block, A2's tags)
    rep = RO.stall_report(sc, _lines(RO), 24)
    assert {k: rep["kinds"][k]["rule"]["fires_at_rel_it"] for k in C6B_FIRES} == C6B_FIRES


def test_old_ladder_conversion_and_template_lines(RO):
    # site_terrains' literals read by AST: the old ladder at level 2 (d = 2/9) and one B4 level
    assert abs(RO.ladder_m("trench", 2 / 9) - (0.10 + 0.35 * 2 / 9)) < 1e-12
    assert abs(RO.ladder_m("ledge_up", 2 / 9) - (0.05 + 0.25 * 2 / 9)) < 1e-12
    assert abs(RO.ladder_m("trench", 0.0, "b4") - 0.03) < 1e-12 and RO.ladder_m("trench", 0.7, "b4") == \
        RO.ladder_m("trench", 0.7)
    assert abs(RO.b4_level_step_m("trench") - 0.052) < 5e-4 and abs(RO.b4_level_step_m("ledge_down") - 0.039) < 5e-4
    f = RO.level_to_m("trench")
    assert f(1.17) < f(2.0) and abs(f(2.0) - RO.ladder_m("trench", 2 / 9)) < 1e-15
    t = RO.stop1b_lines_template()
    assert t["schema"] == RO.LINES_SCHEMA and t["names"] == {"tstar": "SITE9_tstar", "pilot2": "SITE7b_pilot2"}
    assert t["t1"]["line_m"] == {"trench": 0.198, "ledge_down": 0.148}
    assert t["t3"]["bands"] == [[0, 2], [3, 5], [6, 9]] and t["t3"]["windows"] == [[500, 1250], [1250, 2000]]
    assert t["r2"]["line"] == -0.10 and t["r2"]["half"] == -0.05 and t["r4"]["line"] == 0.10
    assert t["neutrality_record"]["digest"].startswith("367b1f4e")
    # the template is not frozen; filled, it validates
    pr = RO.validate_lines(t)
    assert "not frozen (frozen_at empty)" in pr and any("t1.null_p95_m.trench" in p for p in pr)
    assert RO.validate_lines(t, frozen=False) == []
    assert RO.validate_lines(_lines(RO)) == []
    bad = _lines(RO, r2={"line": -0.05, "half": -0.10, "crash_n": 50.0})
    assert any("r2.line must be <=" in p for p in RO.validate_lines(bad))
    bad = _lines(RO)
    del bad["t3"]["min_ends"]
    assert "missing t3.min_ends" in RO.validate_lines(bad)
    # V (CHARTER 2026-10-29 R2 entry, decision 1): line 0.80 on v1's rectangle, a 0.5-s lead, required once frozen
    assert {k: t["v"][k] for k in ("line", "rect", "lead_s")} == {"line": 0.80, "rect": "v1", "lead_s": 0.5}
    assert t["v"]["decision"] == "CHARTER 2026-10-29 R2 entry, decision 1" and "lead_s" in t["v"]["statistic"]
    bad = _lines(RO)
    del bad["v"]["lead_s"]
    assert "missing v.lead_s" in RO.validate_lines(bad)
    bad["v"]["lead_s"] = 0.0
    assert "bad v.lead_s: 0.0" in RO.validate_lines(bad)


def test_v_counts_a_trigger_in_rect_at_least_lead_s_before_the_crash(RO):
    # run [on, t] = [50, 150], dt 0.02 s, lead 0.5 s -> k = 25: s <= 125 counts
    def ve(steps):
        trig = np.zeros(200, bool)
        trig[list(steps)] = True
        return RO.v_crash_episode(trig, 50, 150, 0.02, 0.5)
    late = ve(range(136, 151))                                           # in rect only over the run's last 0.3 s
    assert not late["counted"] and late["any_step_in_rect"] and not late["onset_in_rect"]
    assert late["lead_s"] == pytest.approx(0.28)
    assert ve([126])["counted"] is False                                 # 0.48 s before the crash: too late
    edge = ve([125])                                                     # exactly 0.5 s before
    assert edge["counted"] and edge["lead_s"] == pytest.approx(0.5)
    early = ve(range(100, 111))                                          # >= 0.5 s before (0.8-1.0 s)
    assert early["counted"] and early["lead_s"] == pytest.approx(1.0)
    onset = ve([50])                                                     # the as-written case: in rect at the onset
    assert onset["counted"] and onset["onset_in_rect"] and onset["lead_s"] == pytest.approx(2.0)
    before = ve([40, 49])                                                # outside the run: never counted
    assert not before["counted"] and not before["any_step_in_rect"] and before["lead_s"] is None
    short = RO.v_crash_episode(np.ones(200, bool), 140, 150, 0.02, 0.5)  # run shorter than the lead
    assert not short["counted"] and short["onset_in_rect"]
    for lead in (None, 0.0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="lead_s"):
            RO.v_crash_episode(np.ones(200, bool), 50, 150, 0.02, lead)


def test_episode_probe_v_value_and_report_fields(RO, tmp_path, monkeypatch):
    from types import SimpleNamespace
    n, dt = 200, 0.02
    run = np.zeros(n, bool)
    run[50:151] = True                                                   # the GB TRUE run [50, 150]
    spec = {0: (run, range(136, 151), 150),                              # in rect only the last 0.3 s: not counted
            1: (run, range(120, 126), 150),                              # last in-rect step 0.5 s before: counted
            2: (run, [50], 150),                                         # in rect at the onset only: counted
            3: (run, [60], 30),                                          # first crash outside the run: not in n
            4: (run, [60], None)}                                        # no crash
    (tmp_path / "raw").mkdir()
    for i in spec:
        np.savez(tmp_path / "raw" / f"episode_{i:02d}.npz", foot_force_norm=np.ones((n, 6)))

    def predicate(R, A, variant):
        P, steps, _t = spec[A["i"]]
        trig = np.zeros(n, bool)
        trig[list(steps)] = True
        return {"P": P.copy(), "trig_v1": trig}

    def bodysteps(ep, R, crash, nn):
        t = spec[ep["env_index"]][2]
        hit = np.zeros((nn, 1), bool)
        if t is not None:
            hit[t:, 0] = True
        return hit

    rises = lambda x: [i for i in range(len(x)) if x[i] and (i == 0 or not x[i - 1])]
    AT = SimpleNamespace(load_episodes=lambda st: [{"env_index": i, "n_steps": n, "dt": dt} for i in spec],
                         load_crash=lambda p: None, is_fall=lambda ep: False, fall_window=lambda ep: (n, n))
    PS = SimpleNamespace(CRASH_N=50.0, MIN_SPEED=0.1, AT=AT, Ras=lambda p: None, predicate=predicate,
                         crash_bodysteps=bodysteps,
                         episode_arrays=lambda st, ep, crash: {"i": ep["env_index"], "seg": np.zeros(n, int),
                                                               "cmd": np.tile([0.5, 0.0, 0.0], (n, 1)),
                                                               "vb": np.zeros((n, 3)), "wb": np.zeros(n)})
    PG = SimpleNamespace(onsets=rises, crash_events=rises)
    monkeypatch.setattr(RO, "probes", lambda: (PS, PG))
    monkeypatch.setattr(RO.GR, "run_meta", lambda st: {"hold_labels": ["fwd"]})
    ln = _lines(RO)
    v = RO.episode_probe(tmp_path, ln)["v"]
    assert v["n_first_crash_gb_true"] == 3 and v["trigger_in_rect"] == 2 and v["lead_s"] == 0.5
    assert v["value"] == pytest.approx(2 / 3)
    assert v["report_onset_as_written"] == pytest.approx(1 / 3) and v["report_any_step_of_run_in_rect"] == 1.0
    assert v["report_n_with_lead"] == 3 and v["report_lead_s_quantiles"]["p50"] == pytest.approx(0.6)
    # a lines file without v.lead_s: refused, never a silent fallback
    del ln["v"]["lead_s"]
    with pytest.raises(ValueError, match="lead_s"):
        RO.episode_probe(tmp_path, ln)


def test_acceptance_and_neutrality_records(RO, tmp_path):
    p = tmp_path / "acc.json"
    assert RO.acceptance_read(p)["status"] == "INCOMPLETE"
    p.write_text(json.dumps({"checks": {c: "PASS" for c in RO.ACCEPTANCE_CHECKS}, "c3_t4_value": 0.9963}))
    a = RO.acceptance_read(p)
    assert a["status"] == "PASS" and a["c3_t4_value"] == 0.9963
    p.write_text(json.dumps({"checks": {**{c: "PASS" for c in RO.ACCEPTANCE_CHECKS}, "C4": "FAIL"}}))
    assert RO.acceptance_read(p)["status"] == "FAIL"
    p.write_text(json.dumps({"checks": {c: "PASS" for c in RO.ACCEPTANCE_CHECKS if c != "C6b"}}))
    assert RO.acceptance_read(p)["status"] == "INCOMPLETE"
    dg = "367b1f4ea5942ebb244b0bd63616ccd92b4fb4dac79f27209d4ac618c771914f"
    fh, tr = tmp_path / "fh.json", tmp_path / "tr.json"
    rec = {"field_hard_classes": str(fh), "trench_rec_pair": str(tr), "digest": dg}
    assert RO.neutrality_read(rec)["status"] == "INCOMPLETE"
    fh.write_text(json.dumps({"rows": {"saved": {"digest": dg}, "edit1": {"digest": dg}}, "pass": False}))
    tr.write_text(json.dumps({"pass": True}))
    assert RO.neutrality_read(rec)["status"] == "PASS"                 # v0_classes' own pass needs >= 2 bases
    fh.write_text(json.dumps({"rows": {"saved": {"digest": dg}, "edit1": {"digest": "ab" * 32}}}))
    assert RO.neutrality_read(rec)["status"] == "FAIL"
    fh.write_text(json.dumps({"rows": {"saved": {"digest": dg}, "edit1": {"digest": dg}}}))
    tr.write_text(json.dumps({"pass": False}))
    assert RO.neutrality_read(rec)["status"] == "FAIL"


def _holds_stamp(st: Path, ratios_per_ep):
    rm = json.loads((st / "run_meta.json").read_text())
    rm.update(hold_labels=["stand", "fwd", "lat_l", "move_turn"], hold_speeds=[0.0, 0.25, 0.25, 0.25])
    (st / "run_meta.json").write_text(json.dumps(rm))
    (st / "metrics").mkdir()
    for i, rs in enumerate(ratios_per_ep):
        holds = {lab: {"tracking": {"vx": {"ratio": r}}} for lab, r in zip(("fwd", "lat_l", "move_turn"), rs)}
        (st / "metrics" / f"episode_{i:02d}.json").write_text(json.dumps({"holds": holds}))


def test_r4_stop_share_counts_moving_holds_without_move_turn(RO, tmp_path):
    st = _stamp(tmp_path, "P2", "site_straddle__omni", 1, [True] * 4)
    _holds_stamp(st, [(0.05, 0.9, 0.0), (0.5, 0.08, 0.0), (0.2, None, 0.0), (0.09, 0.09, 0.0)])
    s = RO.stop_share(st, 0.10)
    assert s["n_holds"] == 7 and abs(s["share"] - 4 / 7) < 1e-12


def test_stop1b_mode_wires_the_lines_rows_and_verdict(RO, tmp_path, monkeypatch):
    ln = _lines(RO, ckpts={"tstar": "model_1.pt", "pilot2": "model_1.pt"})       # _stamp's checkpoint basename
    acc, fh, tr = tmp_path / "acc.json", tmp_path / "fh.json", tmp_path / "tr.json"
    acc.write_text(json.dumps({"checks": {c: "PASS" for c in RO.ACCEPTANCE_CHECKS}, "c3_t4_value": 0.99}))
    dg = ln["neutrality_record"]["digest"]
    fh.write_text(json.dumps({"rows": {"saved": {"digest": dg}, "edit1": {"digest": dg}}}))
    tr.write_text(json.dumps({"pass": True}))
    ln["acceptance_record"] = str(acc)
    ln["neutrality_record"] = {"field_hard_classes": str(fh), "trench_rec_pair": str(tr), "digest": dg}
    rng = np.random.default_rng(3)
    rows = [ln["rows"]["field_hard"], ln["rows"]["blockers"], *ln["rows"]["primary"], *ln["rows"]["r4"].values(),
            *ln["rows"]["lowband"]]
    same = rng.random(100) < 0.8                                    # field_hard: equal arms (R1 diff 0, MET)
    for who, p in (("SITE7b_pilot2", 0.8), ("SITE9_tstar", 0.75)):
        for sc in rows:
            _stamp(tmp_path, who, sc, 1, same if sc == ln["rows"]["field_hard"] else rng.random(100) < p)
    monkeypatch.setattr(RO, "attribution_of", lambda ctx, r, crash_n: {"crash": {"crash_rate": None, "per_episode": {
        i: {"crash": (i % 10 < (2 if r["name"] == "SITE7b_pilot2" else 9)), "fall": False} for i in range(100)}}})
    monkeypatch.setattr(RO, "stop_share", lambda st, ratio: {"n_holds": 300, "share": 0.25, "se": 0.025})
    monkeypatch.setattr(RO, "episode_probe", lambda st, LN: {"v": {"value": 0.9, "n_first_crash_gb_true": 10},
                                                             "rec4": {}, "crash_episode_rate_by_first_crash_hold": {}})
    n = 2000
    sc = {}
    for k in ("trench", "ledge_down"):
        sc[PRE + f"site_level/{k}"] = (_series(n), np.full(n, 3.0))
        sc[PRE + f"site_metres/{k}"] = (_series(n), np.full(n, 0.30))
        sc[PRE + f"site_cnt_up/{k}"] = _count_tag(n, {1800: 5})
        sc[PRE + f"site_cnt_down/{k}"] = _count_tag(n, {1850: 5})
        sc[PRE + f"site_cnt_crossed/{k}"] = _count_tag(n, {1900: 5})
        sc[PRE + f"site_cnt_failed/{k}"] = _count_tag(n, {1900: 1})
        sc[PRE + f"site_cnt_end/{k}"] = _count_tag(n, {1900: 6})
    for k in ("chests", "walls"):
        sc[PRE + f"site_blk_t4_steps/{k}"] = _count_tag(n, {5: 100})
        sc[PRE + f"site_blk_t4_blocked/{k}"] = _count_tag(n, {5: 95})
        for lv in range(10):
            sc[PRE + f"site_cnt_end_l{lv}/{k}"] = _count_tag(n, {600: 30, 1300: 30} if lv == 0 else {})
            sc[PRE + f"site_cnt_crash_l{lv}/{k}"] = _count_tag(n, {600: 15, 1300: 3} if lv == 0 else {})
    monkeypatch.setattr(RO, "tf_scalars", lambda run, prefix="": sc)
    monkeypatch.setattr(RO, "run_num_steps", lambda run: 24)
    ctx = RO.stop1b_ctx(ln, tmp_path)
    res = RO.stop1b_mode(ctx, ln, tmp_path / "run")
    st = res["statuses"]
    assert st["acceptance"] == st["neutrality"] == "PASS" and st["t4"] == "MET" and st["t1"] == {
        "trench": True, "ledge_down": True}
    assert st["r2"] == "MET" and abs(res["r2"]["diff"] - (0.2 - 0.9)) < 1e-12 and st["t3"] == "MET", res["r2"]
    assert st["r4"] == {"straddle": "MET", "ledge_up": "MET"} and st["t2"] == "MET"
    assert st["r1"] == "MET" and res["r1"]["diff"] == 0.0
    assert res["decision"]["verdict"] == "CONTINUE" and "every_line_met" in {r["row"] for r in res["decision"]["rows"]}
    assert res["report"]["lowband"]["status"] == "REPORT" and len(res["report"]["lowband"]["scenarios"]) == 4
    # a different num_steps_per_env in the run than in the lines: refused, never a silently rescaled count
    monkeypatch.setattr(RO, "run_num_steps", lambda run: 48)
    with pytest.raises(ValueError, match="num_steps_per_env"):
        RO.stop1b_mode(ctx, ln, tmp_path / "run")
    # CLI: one verdict line; INCOMPLETE (no run dir) exits 2
    lp = tmp_path / "lines.json"
    lp.write_text(json.dumps(ln))
    assert RO.main(["--stop1b", "--lines", str(lp), "--rows-root", str(tmp_path), "--thresholds",
                    str(tmp_path / "none.json")]) == 2


def test_pilot2_env_is_the_pilot_plus_exactly_three_keys(S6):
    built = S6.build_envs()
    p1, p2 = built["pilot.train.env"][0], built["pilot2.train.env"][0]
    assert {k: p2[k] for k in set(p2) - set(p1)} == {"KRABBY_SITE_SLACK_GEOM": "corridor",
                                                      "KRABBY_SITE_PROMOTE_RULE": "loc", "KRABBY_SITE_LADDER": "b4"}
    assert all(p1[k] == p2[k] for k in p1) and not set(S6.PILOT2_ABSENT) & set(p2)
    disk = S6.read_env(S6.ENVD / "pilot2.train.env")
    assert disk == p2 and (S6.ENVD / "pilot2.train.env").read_text() == built["pilot2.train.env"][1]


QUEUES = {"queue_r4.sh": ("R.check", "R.field_hard.es1", "R.neutral_fh", "R.site_trench.es1", "R.neutral_trench",
                          "R.site_blockers.es1", "R.site_ledge_down.es1", "R.site_trench_d00_03.es1",
                          "R.site_trench_d03_06.es1", "R.site_ledge_down_d00_03.es1", "R.site_ledge_down_d03_06.es1",
                          "R.site_straddle.es1", "R.site_ledge_up.es1"),
          "queue_step7b.sh": ("P2.check", "P2.train", "P2.field_hard.es1", "P2.site_trench.es1",
                              "P2.site_blockers.es1", "P2.site_ledge_down.es1", "P2.site_trench_d00_03.es1",
                              "P2.site_trench_d03_06.es1", "P2.site_ledge_down_d00_03.es1",
                              "P2.site_ledge_down_d03_06.es1", "P2.site_straddle.es1", "P2.site_ledge_up.es1",
                              "P2.read")}


@pytest.mark.parametrize("name", sorted(QUEUES))
def test_queue_scripts_parse_and_list_their_rows(name):
    q = SCRIPTS / name
    assert subprocess.run(["bash", "-n", str(q)], capture_output=True).returncode == 0
    r = subprocess.run(["bash", str(q), "--list"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert tuple(r.stdout.split()) == QUEUES[name]
    text = q.read_text()
    assert "PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour" in text and "isaac_gate.sh" in text
    assert "kill -9" not in text and "-KILL" not in text
    assert ("QUEUE_STEP7B_DONE" if name == "queue_step7b.sh" else "QUEUE_R4_DONE") in text


# ---- step 8's early read: the decision-4 no-skill-gain line (scripts/early_read.py; CHARTER 2026-10-30 decision 4)
@pytest.fixture(scope="module")
def ER():
    return _load(SCRIPTS / "early_read.py", "site_teacher_early_read")


@pytest.fixture(scope="module")
def er_small(ER):
    """The frozen rule with a smaller null (pool, replicas, grid) so a whole read runs in ~1.5 s on CPU."""
    r = copy.deepcopy(ER.DEFAULT_RULE)
    r["null"].update({"pool_n": 30000, "replicas": 600, "fit_envs": 2600, "grid_n": 12})
    return r


def test_early_line_kind_status_and_truth_table(ER):
    A, B, U = ER.AT_OR_BELOW, ER.ABOVE, ER.UNREADABLE
    assert ER.kind_status(0.10, 0.10, True) == A                    # "at or below": equality fires
    assert ER.kind_status(0.10 + 1e-9, 0.10, True) == B
    assert ER.kind_status(0.05, 0.10, False) == U                   # minimum-count rule failed
    assert ER.kind_status(None, 0.10, True) == U and ER.kind_status(0.1, float("nan"), True) == U
    want = {(A, A): ER.FIRE, (A, B): ER.NOT_FIRED, (B, A): ER.NOT_FIRED, (B, B): ER.NOT_FIRED,
            (A, U): U, (U, A): U, (B, U): ER.NOT_FIRED, (U, B): ER.NOT_FIRED, (U, U): U}
    for (t, l), v in want.items():
        assert ER.line_verdict({"trench": t, "ledge_down": l}) == v, (t, l)
    assert ER.line_verdict({}) == U
    assert {v: ER.line_action(v) for v in (ER.FIRE, ER.NOT_FIRED, U)} == {
        ER.FIRE: "STOP_AND_ASK", ER.NOT_FIRED: "CONTINUE_RECORDED", U: "REPORT"}


def test_early_line_overall_event_table(ER):
    ns = lambda v: {"verdict": v}  # noqa: E731
    oth = lambda b5, st, t4: {"b5": {"status": b5}, "stall_event": {"action": st, "fires_on_primaries": ["trench"]},  # noqa: E731
                              "t4_event": {"action": t4}}
    C, RN = "CONTINUE_RECORDED", "RECORD_NOTIFY"
    assert ER.overall(ns(ER.NOT_FIRED), oth("MET", C, C))["action"] == C
    assert ER.overall(ns(ER.FIRE), oth("MET", C, C))["action"] == "STOP_AND_ASK"
    assert ER.overall(ns(ER.NOT_FIRED), oth("FIRE", C, C))["action"] == "STOP_AND_ASK"      # B5
    assert ER.overall(ns(ER.NOT_FIRED), oth("MET", RN, C))["action"] == RN                    # stall on a primary
    assert ER.overall(ns(ER.NOT_FIRED), oth("MET", C, RN))["action"] == RN                    # T4 below its line
    assert ER.overall(ns(ER.UNREADABLE), oth("MET", RN, C))["action"] == "REPORT"             # never silent


def test_early_line_b5_and_holds(ER):
    pre = "Metrics/base_parkour/"
    st = np.arange(3000) + 14000
    base = {pre + "site_level/trench": (st, np.ones(3000))}
    for v, want in ((0.34, "FIRE"), (0.339, "MET")):
        sc = {**base, pre + "crab_failure_flat": (st, np.r_[np.zeros(2700), np.full(300, v)])}
        r = ER.b5_read(sc, 14000, 3000, {"tag": pre + "crab_failure_flat", "window": 300, "fall_line": 0.34})
        assert r["status"] == want and r["window"] == [2700, 3000]
    assert ER.b5_read(base, 14000, 3000, {"tag": pre + "crab_failure_flat", "window": 300,
                                          "fall_line": 0.34})["status"] == "INCOMPLETE"
    h = ER.hold_shares({"Metrics/base_velocity/stand_frac_actual": (st, np.full(3000, 0.15))}, 14000, 3000)
    assert h["shares"]["stand_frac_actual"]["last300"] == pytest.approx(0.15)
    assert h["shares"]["turn_frac_actual"]["last300"] is None


def test_early_line_envs_per_column_and_env_yaml(ER, tmp_path):
    assert ER.envs_per_column(256, "trench") == [12, 13] and ER.envs_per_column(256, "ledge_down") == [12, 13]
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text("seed: 19\nscene:\n  num_envs: 256\n  env_spacing: 2.5\n"
                                                  "terrain:\n  num_envs: 999\n")
    assert ER.run_num_envs(tmp_path) == 256


def test_early_line_null_matches_t1_null_replay(ER, er_small):
    """The NS null's episodes / chain are t1_null_replay's (same draws): with the pinned R2 model as a slope, the
    rim probabilities and the per-replica T1 statistic are equal."""
    TN, FR = ER.TN, ER.FR
    nm = json.loads((CAMP / "pilot2_lines.json").read_text())["t1"]["null_model"]
    STM, ST = ER.product()
    nl = er_small["null"]
    for kind in ("trench", "ledge_down"):
        col_tn = TN.Column(kind, nm, ER.pool(nl), ST, STM, float(nm["rim_offset_m"]))
        s = (nm["pilot1_pooled_fail"][kind] - nm["flat_share"]) / (nm["x_bar_m"][kind] - nm["x0_m"][kind])
        col = ER.NullColumn(kind, nm["flat_share"], nl)
        assert np.abs(col.pc_levels(s) - col_tn.p_c).max() < 1e-12
        r_tn = TN.chain(col_tn, nm, 13, 20, 77, [g["x_m"] for g in col_tn.geo])
        r = ER.run_chain(col, 13 * 20, 77, int(nm["its"]), [500, 1000], 100, ER.fixed_curve(col, s))
        assert np.abs(ER.group(r["T_env"], 13) - r_tn["t1_m"]).max() < 1e-12


def test_early_line_invert_and_interp(ER):
    g = {"s": [0.0, 0.5, 1.0, 2.0, 4.0], "EW_iso": [0.30, 0.20, 0.15, 0.10, 0.05]}
    assert ER.invert(g, 0.35) == (0.0, "high") and ER.invert(g, 0.30) == (0.0, None)
    assert ER.invert(g, 0.01) == (4.0, "low")
    assert ER.invert(g, 0.25)[0] == pytest.approx(0.25)              # first segment linear in s
    assert ER.invert(g, 0.125)[0] == pytest.approx(2 ** 0.5)         # log-linear between 1 and 2
    assert ER.interp_on_s(g, [1, 2, 3, 4, 5], 2 ** 0.5) == pytest.approx(3.5)
    assert ER.interp_on_s(g, [1, 2, 3, 4, 5], 0.0) == 1 and ER.interp_on_s(g, [1, 2, 3, 4, 5], 9.0) == 5


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_early_line_negative_control_fires(ER, er_small, seed):
    """A fixed fail-vs-depth curve (no skill gain) read end to end from synthetic telemetry: FIRE (stop and ask).
    Under the null the conjunction fires ~0.90 of runs (OC); these seeds are fixed, so the outcome is too."""
    r = ER.synthetic_case(er_small, "negative_fixed_curve", seed)
    assert r["verdict"] == ER.FIRE, r


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_early_line_positive_control_does_not_fire(ER, er_small, seed):
    """Fall rates that improve with the iterations (the curve moves 0.15 m right over its 0..3000): NOT_FIRED."""
    r = ER.synthetic_case(er_small, "positive_gain_0.15m_by_R", seed)
    assert r["verdict"] == ER.NOT_FIRED, r
    assert r["kinds"]["trench"]["status"] == ER.ABOVE


@pytest.mark.parametrize("case,want", [("unreadable_no_count_tags", "UNREADABLE"),
                                       ("positive_trench_ledge_unreadable", "NOT_FIRED"),
                                       ("few_ends_flat_column", "UNREADABLE")])
def test_early_line_minimum_count_rule(ER, er_small, case, want):
    r = ER.synthetic_case(er_small, case, 11)
    assert r["verdict"] == want
    if case == "positive_trench_ledge_unreadable":
        assert r["kinds"]["ledge_down"]["status"] == ER.UNREADABLE and r["kinds"]["trench"]["status"] == ER.ABOVE
        assert any("no site_cnt_" in w for w in r["kinds"]["ledge_down"]["why_unreadable"])
    if case == "few_ends_flat_column":
        assert all(any("flat:" in w for w in v["why_unreadable"]) for v in r["kinds"].values())


def test_early_line_frozen_file(ER):
    """step8_early_lines.json (frozen before step 8): schema, the rule == DEFAULT_RULE, every dependency's sha256
    (the tool's included) equal to today's file, decision 4 cited."""
    if not ER.FROZEN.is_file():
        pytest.skip("step8_early_lines.json not frozen yet")
    doc, problems = ER.load_frozen()
    assert problems == []
    assert doc["schema"] == ER.SCHEMA and doc["frozen_at"]
    assert doc["sha256"]["early_read.py"] == ER.sha256_file(SCRIPTS / "early_read.py")
    assert "decision 4" in doc["decision"] and doc["rule"]["read_it"] == 3000
    assert doc["rule"]["calib_window"] == [1000, 2000] and doc["rule"]["quantile"] == 0.95
    assert doc["b5"]["block"]["fall_line"] == 0.34
