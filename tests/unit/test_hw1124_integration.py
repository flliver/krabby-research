"""hw1124 full retrain, the integration step (2026-11-26): the seams between PLAN steps 2-4 and CHARTER D16 / D17, on
CPU only (no Isaac, no GPU, no training; subprocesses import the campaign libraries on CPU).

* (a) the readers take the chain's hw control rows: sn_calib's HOLD / R / R_SN from ``SN_CONTROL_NAMES``
  (HOLD_HW_<sha8> / RH0_HW_<sha8>), R read under the ``rh0`` kind on the measured leg; sh_read drops the controls the
  measured leg has no stamps for; K4's REFS onset source is plant-checked;
* (b) pipeline.sh_read_spec's ``rh``: the one hw R_h role on the chain's lazy R_h rows + its rh_table.json;
* (c) sh_eval_rows.sh / sn_eval_rows.sh honour a caller P2_GUARD_REF (default REFH_S1_s18 unchanged);
* D17: K3 gates the 0.635 m top only on hw1124 (2 cells); the 0.6985 / 0.762 cells and the R_h floor;
* D16: the short post-T* dry -- the config, one row per family in every launcher, injected-and-recorded verdicts in
  the queue and the reader wrappers, hw_dry_check's short-mode D / E;
* the facts update: facts_hw1124.json's derived blocks are current and its frozen block is byte-identical to HEAD's.

Every plant / chain switch is read at import, so modules load fresh under a monkeypatched environment (never exported).
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
EXP = OMNI / "experiments"
C = EXP / "2026-11-25_hw1124_full_retrain"
T4 = EXP / "2026-10-16_task4_pipeline"
SN_DIR = EXP / "2026-10-11_stand_network/scripts"
SH_DIR = EXP / "2026-10-13_stand_height/scripts"
SH_CAMP = EXP / "2026-10-13_stand_height"
RSD = EXP / "2026-11-07_rod_speed_dr"
LEGACY_USD = REPO / "assets/crab.usda"
HW_USD = REPO / "assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda"
HW_ENV = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500",
          "KRABBY_HEX_SPAWN_Z": "0.940"}
CLEAR = ("KRABBY_PLANT", "KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR", "KRABBY_HEX_SPAWN_Z", "KRABBY_HEX_USD_PATH",
         "SN_PLANT", "SN_WALKER_SPEC", "SN_CONTROL_NAMES", "HWC_CONFIG", "HWC_LINE", "RSD_TP_OUT", "RSD_RESULTS",
         "RT_TP_OUT", "P2_GUARD_REF")
HW_RP = {"plant": "A15+B_hw1124", "usd_path": str(HW_USD), "leg_geometry": "hw_2026_11_24", "hip_actuator": "yh8_500",
         "spawn_z": "0.940"}
_N = itertools.count()
sys.path.insert(0, str(C / "scripts"))
import hw_chain as H  # noqa: E402


def _load(path: Path):
    name = f"_t_hw1124_int_{path.stem}_{next(_N)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in CLEAR:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def hw(monkeypatch):
    for k, v in HW_ENV.items():
        monkeypatch.setenv(k, v)
    return "hw"


def _stamp(root: Path, name: str, meta: dict) -> str:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_meta.json").write_text(json.dumps(meta))
    return str(d)


# ============================================================================== (a) sn_calib on the chain's rows
def test_sn_calib_reads_the_chains_hw_control_rows(hw, monkeypatch):
    names = {"HOLD": "HOLD_HW_0123abcd", "R": "RH0_HW_0123abcd", "R_SN": "RH0_HW_0123abcd"}
    monkeypatch.setenv("SN_CONTROL_NAMES", json.dumps(names))
    Cc = _load(SN_DIR / "sn_calib.py")
    assert {k: Cc.NAMES[k] for k in names} == names and Cc.ROLES == ("REFS", "HOLD", "R")
    assert Cc.KIND["R"] == Cc.KIND["R_SN"] == Cc.RH0_KIND == "rh0" and Cc.KIND["HOLD"] == "tier1"
    d = Cc.hw1124_controls()
    assert d["control_names"]["R"] == "RH0_HW_0123abcd" and d["control_kinds"]["R"] == "rh0"
    assert set(d["dropped_roles"]) == {"Z1", "Z2d", "ST2M", "C0R"}
    ok = {"variant": "stand_height", "s1_checkpoint_sha256": "ab" * 32,
          "stand_height": {"control": "r_h", "command": "zero", "restore": "armed", "height_row": None}}
    assert Cc.rh0_reasons("RH0", "suite@1", ok, "ab" * 32) == []
    assert any("restance" in r or "variant" in r for r in Cc.rh0_reasons("R", "k", {"variant": "restance"}, None))
    bad = json.loads(json.dumps(ok))
    bad["stand_height"].update(command="manifest", control="stand_net", restore="off")
    got = " ".join(Cc.rh0_reasons("R", "k", bad, "cd" * 32))
    assert "command" in got and "control" in got and "not armed" in got and "s1_checkpoint_sha256" in got
    assert Cc.rh0_reasons("R", "k", None, None)                     # fail closed on a missing record


def test_sn_calib_legacy_kinds_and_names_unchanged():
    Cc = _load(SN_DIR / "sn_calib.py")
    assert Cc.KIND["R"] == Cc.KIND["R_SN"] == "rst" and Cc.NAMES["R"] == "P2R_RSTg_s18"
    assert Cc.NAMES["R_SN"] == "SN_RSTg_s18" and not Cc.HW_RUN


def test_hw_p2_stand_control_names_feed_sn_calib():
    import hw_p2_stand as S  # noqa: PLC0415

    n = S.control_names("0123abcd")
    assert n == {"HOLD": "HOLD_HW_0123abcd", "R": "RH0_HW_0123abcd", "R_SN": "RH0_HW_0123abcd"}
    assert set(n) <= set(_load(SN_DIR / "sn_calib.py").CONTROL_NAME_ROLES)


# ============================================================================== (a) sh_read on the measured leg
def test_sh_read_drops_the_unrun_legacy_stamp_controls_on_hw(hw, tmp_path):
    R = _load(SH_DIR / "sh_read.py")
    assert R.HW_NOT_RUN_ROLES == ("R_old", "posture", "S1", "no_restore")
    assert not any(r in R.HW_EXCLUDED_ROLES for (_g, r) in R.EXPECT)
    assert set(r for (_g, r) in R.EXPECT) == {"R_h"}                    # R_h is the one control left on this plant
    assert all(not v for v in R.REPORTED_ROLES.values())
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"roles": {"R_h": {"name": "SH_RH_HW_x"}, "posture": {"name": "SH_POST"},
                                        "S1": {}, "Amask": {"name": "SN_Amask_s17"}, "H": {"head": True}}}))
    spec = R.load_spec(sp)
    assert set(spec["roles"]) == {"R_h", "H"} and set(spec["hw1124_dropped_roles"]) == {"posture", "S1", "Amask"}
    d = R.hw1124_controls(spec["hw1124_dropped_roles"])
    assert set(d["not_run_roles"]) == {"R_old", "posture", "S1", "no_restore"}
    assert set(d["dropped_roles"]) == {"Amask_old", "Amask_q", "Amask"}


def test_sh_read_legacy_controls_unchanged(tmp_path):
    R = _load(SH_DIR / "sh_read.py")
    assert not R.HW_EXCLUDED_ROLES and ("K3", "S1") in R.EXPECT and ("K6", "posture") in R.EXPECT
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps({"roles": {"posture": {"name": "SH_POST"}, "S1": {}}}))
    assert set(R.load_spec(sp)["roles"]) == {"posture", "S1"}


@pytest.mark.parametrize("env", [{"KRABBY_PLANT": "A15+B_hw1124"}, {"SN_PLANT": "A15+B_hw1124"}])
def test_sh_read_expands_the_plant_env_before_the_core(monkeypatch, env):
    """Reviewer item 3: KRABBY_PLANT alone (or SN_PLANT alone) loads the measured leg's core; constants() and
    hw1124_controls() work (they raised 'leg geometry was not expanded' / the import exited before)."""
    for k in HW_ENV:                       # register an undo for every key expand_plant_env may set in os.environ
        monkeypatch.setenv(k, "unset")
        monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    R = _load(SH_DIR / "sh_read.py")
    assert R.HW_RUN and R.CORE.HW_LEG and R.H_SETTLED == 0.9134
    assert R.constants()["run_plant"] == "A15+B_hw1124" and R.hw1124_controls()["k3_gated_tops_m"] == [0.635]
    assert os.environ.get("KRABBY_LEG_GEOMETRY") == "hw_2026_11_24"         # monkeypatched env: undone after the test


def test_sh_read_k4_refs_onset_source_is_plant_checked(hw, tmp_path, monkeypatch):
    R = _load(SH_DIR / "sh_read.py")
    stamps = {"REFS_HW_x": _stamp(tmp_path, "hw", {"realized_plant": HW_RP}),
              "REFS_LEG": _stamp(tmp_path, "leg", {"env_vars": {"KRABBY_PLANT": "A15+B"}, "usd_path": str(LEGACY_USD)})}
    fake = types.SimpleNamespace(WS="walkstop__omni", LROUT=tmp_path,
                                 newest_stamp=lambda name, row, s, lr=None: stamps.get(name),
                                 walkstop_read=lambda st: {"onset_median_s": 1.25})
    monkeypatch.setattr(R, "_P", lambda: fake)
    on = R.refs_onsets({"refs": "REFS_HW_x"}, (1,))
    assert on[1]["status"] == "ok" and on[1]["onset_median_s"] == 1.25
    on = R.refs_onsets({"refs": "REFS_LEG"}, (1,))
    assert on[1]["status"] == "invalid" and on[1]["onset_median_s"] is None and on[1]["reasons"]
    on = R.refs_onsets({}, (1,))                                            # the legacy default name is refused on hw
    assert on[1]["status"] == "invalid" and "REFS_S1_s18" in on[1]["reasons"][0]
    k4 = R.gate_k4("H", {}, {1: on[1]}, (1,))
    assert k4["verdict"] == "INVALID" and any("source is INVALID" in x for x in k4.get("invalid") or [])


# ============================================================================== (b) the sh_read spec's R_h role
def _pipe():
    return _load(EXP / "tools/pipeline/pipeline.py")


def test_sh_read_spec_rh_role_takes_the_chains_rh_table(tmp_path):
    PP = _pipe()
    sp = PP.Spec(T4 / "pipeline.yaml")
    st = sp.stage("sh")
    legacy = PP.sh_read_spec(sp, st, "SH_X", tmp_path / "tab", "REFS_X")
    base = json.loads((OMNI / st["controls_spec"]).read_text())
    assert set(legacy["roles"]) == {k for k, v in base["roles"].items() if not v.get("head")} | {"SH_X"}
    assert legacy["roles"]["R_h"] == base["roles"]["R_h"]                    # legacy: the controls of record
    rh = {"name": "SH_RH_HW_0123abcd", "table_dir": str(tmp_path / "rht"), "plant": "A15+B_hw1124",
          "table_plant": "A15+B_hw1124"}
    got = PP.sh_read_spec(sp, st, "SH_X", tmp_path / "tab", "REFS_HW_0123abcd", rh=rh)
    assert set(got["roles"]) == {"R_h", "SH_X"} and got["refs"] == "REFS_HW_0123abcd"
    assert got["roles"]["R_h"] == {"name": "SH_RH_HW_0123abcd",
                                   "table": {"1": [str(tmp_path / "rht/stats_r_h_s1__*.json")],
                                             "2": [str(tmp_path / "rht/stats_r_h_s2__*.json")]}}
    assert got["roles"]["SH_X"]["head"] and got["roles"]["SH_X"]["k5_name"] == "SH_Xz"
    with pytest.raises(ValueError, match="ran on"):
        PP.sh_read_spec(sp, st, "SH_X", tmp_path / "tab", "R", rh=dict(rh, table_plant="A15+B"))
    with pytest.raises(ValueError, match="ran on"):
        PP.sh_read_spec(sp, st, "SH_X", tmp_path / "tab", "R", rh=dict(rh, table_plant=None))


STAND_TH_PROBE = r"""
import json, sys
sys.path.insert(0, %r)
import hw_p2_stand as S
cfg, line, walker, PS = S.setup()
tp = PS.R.spec().thresholds_path()
pre = {"ok": True, "version": PS.PREFLIGHT_VERSION, "pin": {k: (PS.p2_pin() or {}).get(k) for k in ("code_sha", "eval_sha")},
       "p2_stand_sha256": PS.sha256_file(__import__("pathlib").Path(PS.__file__))}
hw_sha = S.H.sha256_file(S.__file__)
print(json.dumps({"tp": str(tp), "TH": str(PS.L.TH_PATH), "version": PS.R.spec().d["thresholds"]["version"],
                  "lines": len(PS.R.thresholds().lines), "sn": PS.R.spec().stage("sn")["kind"], "run": PS.R.RUN,
                  "preflight_is_hw": PS.preflight.__code__.co_names.count("hw_preflight") == 1,
                  "step_calls_preflight": "preflight" in PS.step_preflight.__code__.co_names,
                  "fresh_without_hw_sha": PS.preflight_fresh(pre),
                  "fresh_with_hw_sha": PS.preflight_fresh(dict(pre, hw_p2_stand_sha256=hw_sha)),
                  "fresh_with_other_hw_sha": PS.preflight_fresh(dict(pre, hw_p2_stand_sha256="0" * 64))}, default=str))
"""


def test_hw_p2_stand_gates_on_the_chains_thresholds_file_and_runs_the_hw_preflight(tmp_path):
    """The stand recipe is Task 4's pipeline.yaml (the chain's spec ends at T*), but its gates read the chain's
    thresholds FILE: rsd_stand.thresholds() refuses any other (the H19_sd S3_stand_preflight stop, 2026-11-27). The
    queue's pre-flight step runs hw_preflight, and a recorded pre-flight is fresh only for these hw_p2_stand.py bytes."""
    heads = {"teacher": {"ckpt": str(tmp_path / "model_1.pt"), "sha256": "0" * 64, "iter": 1}}
    got = _py(STAND_TH_PROBE % str(C / "scripts"), HWC_CONFIG=_short_cfg(tmp_path, heads))
    cfg = H.load_config(tmp_path / "chain_config.json")
    assert Path(got["tp"]) == Path(cfg["thresholds"]).resolve() == Path(got["TH"]).resolve()
    assert Path(got["tp"]).name == "thresholds_v1_2_hw1124.json" and got["version"] == "v1.2"
    assert got["sn"] == "dagger_sn" and got["run"] == "F19" and got["lines"] > 0
    assert got["preflight_is_hw"] and got["step_calls_preflight"]
    assert got["fresh_with_hw_sha"] is True
    assert got["fresh_without_hw_sha"] is False and got["fresh_with_other_hw_sha"] is False


GATE_OK_PROBE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, %r)
import hw_p2_stand as S
cfg, line, walker, PS = S.setup()
R, H = PS.R, S.H
gp = R.STAND / "gates" / "sn.json"
dp = Path(cfg["results"]["root"]) / "decisions.json"

def ok():
    try:
        R.gate_ok("sn")
        return True
    except Exception as e:
        if type(e).__name__ != "Stop":
            raise
        return False

def dec(*ents):
    H.write_json_atomic(dp, {"run": cfg["run"], "decisions": [dict(n=i + 1, **e) for i, e in enumerate(ents)]})

H.write_json_atomic(gp, {"verdict": "HALT"})
sha = H.sha256_file(gp)
acc = {"stage": "stand_sn_read", "action": "accept_chance", "inputs": {"gate_sha256": sha}}
out = {"no_decision": ok()}
dec(acc)
out["accepted"] = ok()
dec(dict(acc, stage="fallback_stand_sn_read"))
out["other_line"] = ok()
dec(dict(acc, inputs={"gate_sha256": "0" * 64}))
out["other_bytes"] = ok()
dec(acc, dict(acc, action="stop"))
out["later_stop"] = ok()
H.write_json_atomic(gp, {"verdict": "FAIL"})
dec(dict(acc, inputs={"gate_sha256": H.sha256_file(gp)}))
out["fail_not_halt"] = ok()
H.write_json_atomic(gp, {"verdict": "PASS"})
dec()
out["pass"] = ok()
print(json.dumps(out))
"""


def test_hw_p2_stand_sh_train_passes_an_sn_halt_only_when_the_chain_accepted_it(tmp_path):
    """PLAN Rules: an SN HALT past the re-anchor rules is accept-chance and the run continues with that head, but
    rsd_stand.step_sh_train's gate_ok refuses any HALT (the H19_sd S4_stand_sh_train stop, 2026-11-28). The wrapper
    passes a HALT only on the chain's latest stand_sn_read decision being accept_chance on these gate bytes."""
    heads = {"teacher": {"ckpt": str(tmp_path / "model_1.pt"), "sha256": "0" * 64, "iter": 1}}
    got = _py(GATE_OK_PROBE % str(C / "scripts"), HWC_CONFIG=_short_cfg(tmp_path, heads))
    assert got == {"no_decision": False, "accepted": True, "other_line": False, "other_bytes": False,
                   "later_stop": False, "fail_not_halt": False, "pass": True}


TDR_SLOTS_PROBE = r"""
import json, sys
sys.path.insert(0, %r)
import hw_p2_stand as S
cfg, line, walker, PS = S.setup()
print(json.dumps({"line": line, "slots": {str(k): str(v) for k, v in PS.C1_SUITE_SLOTS.items()}}))
"""


def test_hw_p2_stand_tdr_line_walker_reads_tdrs_own_rt6_suite_slots(tmp_path):
    """H19_sd S6_fallback_stand_preflight (2026-11-28): the dry's TDR fallback line walks heads.tdr, whose record has no
    suite slots, so P4's walker 0-kg suite checks read nothing. The tdr line takes TDR's own RT6 R_suite rows, the
    slots hw_queue._teacher gives a TDR teacher; a head that carries slots keeps them."""
    tdr = {"ckpt": str(tmp_path / "tdr.pt"), "sha256": "ab" * 32, "iter": 1}
    teacher = {"ckpt": str(tmp_path / "t.pt"), "sha256": "0" * 64, "iter": 1}
    cfgp = _short_cfg(tmp_path, {"teacher": teacher, "tdr": tdr})
    got = _py(TDR_SLOTS_PROBE % str(C / "scripts"), HWC_CONFIG=cfgp, HWC_LINE="tdr")
    cfg = H.load_config(cfgp)
    want = H.suite_slots(cfg, tdr["sha256"], H.SUITE_PREFIX["tdr"])
    assert got["line"] == "tdr" and got["slots"] == want and "RT6_abababab_R_suite" in want["1"]
    got_main = _py(TDR_SLOTS_PROBE % str(C / "scripts"), HWC_CONFIG=cfgp, HWC_LINE="main")
    assert got_main["slots"] == {}                                  # main keeps its head record's own (none here)


def test_hw_p2_stand_short_dry_suite_checks_and_legacy_env():
    import hw_p2_stand as S  # noqa: PLC0415

    dev = {"KRABBY_A": "1"}
    envs = {"s1": dev, "s2": dev, "bad": {"KRABBY_A": "2"}}
    meta = {"s1": {"payload": None}, "s2": {"payload": None}, "bad": {"payload": None}, "kg": {"payload": 5.0}}
    chk = lambda st: S.short_dry_suite_checks(st, dev, envs.get, meta.get)  # noqa: E731
    ok1 = chk({1: "s1", 2: None})
    assert ok1["driver_env_eq_c1_0kg_suite"] and ok1["c1_suite_payload_none"]
    assert ok1["short_dry_absent_suite_slots"] == [2]
    assert chk({1: "s1", 2: "s2"})["short_dry_absent_suite_slots"] == []
    no1 = chk({1: None, 2: "s2"})                                          # es1 must exist
    assert not no1["driver_env_eq_c1_0kg_suite"] and not no1["c1_suite_payload_none"]
    assert not chk({1: "s1", 2: "bad"})["driver_env_eq_c1_0kg_suite"]
    envs["kg"] = dev
    assert not chk({1: "kg", 2: None})["c1_suite_payload_none"]
    assert not S.short_dry_suite_checks({1: "s1"}, {}, envs.get, meta.get)["driver_env_eq_c1_0kg_suite"]
    e = S.legacy_env({"PATH": "/bin", "HOME": "/h", "HWC_CONFIG": "x", "HWC_LINE": "main", "KRABBY_PLANT": "hw",
                      "SN_PLANT": "hw", "SN_CONTROL_NAMES": "{}", "P2_GUARD_REF": "R", "RSD_TP_OUT": "o",
                      "RT_TP_OUT": "o", "SH_TABLE_OUT": "t", "TP_X": "1", "RTQ_Y": "1", "P2R_Z": "1"})
    assert e == {"PATH": "/bin", "HOME": "/h"}
    # the legacy pre-flight is p2_stand's own, P4 stubbed only; configure() moves its records + logs into ``out``
    src = S.LEGACY_PREFLIGHT
    assert 'PS.configure(out / "stand", out / "logs")' in src and "PS.preflight(" in src
    assert src.count("PS.p4_static = ") == 1 and src.count("PS.") == src.count("PS.configure") + src.count(
        "PS.p4_static") + src.count("PS.preflight") + src.count("PS.L.Stop")


def test_hw_p2_stand_thresholds_match_refuses_a_stand_line_or_another_diff(tmp_path):
    import hw_p2_stand as S  # noqa: PLC0415

    v12, chain = T4 / "thresholds_v1_2.json", C / "thresholds_v1_2_hw1124.json"
    gates = RSD / "results/stand/gates"
    assert S.stand_thresholds_match(chain, v12, gates)["ok"] is True
    assert S.stand_thresholds_match(v12, v12, gates)["ok"] is False                 # no amendment: not the chain's file
    doc = json.loads(chain.read_text())
    for mut in ("stand", "other", "field"):
        d = json.loads(json.dumps(doc))
        ln = next(x for x in d["lines"] if x["stage"] == "D1 (SN)") if mut == "stand" else (
            next(x for x in d["lines"] if x["stage"] == "s1") if mut == "other" else
            next(x for x in d["lines"] if x["id"] == S.D9_AMENDED[0]))
        if mut == "field":
            ln["direction"] = "flipped"
        else:
            ln["line"] = 12345.0
        p = tmp_path / f"{mut}.json"
        p.write_text(json.dumps(d))
        r = S.stand_thresholds_match(p, v12, gates)
        assert r["ok"] is False, mut
    assert S.stand_thresholds_match(chain, v12, tmp_path)["ok"] is False              # RSD's gate shas missing


P2_STAND = EXP / "2026-11-10_rough_terrain/p2/p2_stand.py"


def _p4_pass() -> dict:
    return {"c1_problems": [], "tstar_ckpt_sha": True, "driver_is_tstar_walkplay_0kg": True,
            "driver_env_eq_c1_0kg_suite": True, "c1_suite_payload_none": True, "no_dr_stress_payload_keys": True,
            "driver_env_keys": 27, "names_absent": {"A": [], "B": []}, "candidates_identical_to_main": True,
            "thresholds_is_v1_2": True, "scripts_differ_from_main": {"d": []}, "build_problems": [],
            "code_state": {"dirty": []}, "disk": "ok", "stop_files": [], "launcher_stop_files": [],
            "f19_krabby_env": True, "rsi_bank_worktree_eq_f19": True, "rsd_records": {"x": True, "y": True}}


_P4_FAIL = {"c1_problems": ["x"], "tstar_ckpt_sha": False, "driver_is_tstar_walkplay_0kg": False,
            "driver_env_eq_c1_0kg_suite": False, "c1_suite_payload_none": False, "no_dr_stress_payload_keys": False,
            "driver_env_keys": 31, "names_absent": {"A": ["/p"], "B": []}, "candidates_identical_to_main": False,
            "thresholds_is_v1_2": False, "scripts_differ_from_main": {"d": ["f.py"]}, "build_problems": ["b"],
            "code_state": {"dirty": ["f"]}, "disk": "low", "stop_files": ["s"], "launcher_stop_files": ["s"],
            "f19_krabby_env": False, "rsi_bank_worktree_eq_f19": False, "rsd_records": {"x": True, "y": False}}


def test_hw_p2_stand_p4_terms_are_p2_stands_own_ok_rule():
    """p4_terms is p2_stand.p4_static's ok expression term by term: on the all-pass record and on every single-term
    failure, all(p4_terms) == p2_stand's own expression (evaluated from its source)."""
    import hw_p2_stand as S  # noqa: PLC0415

    src = P2_STAND.read_text()
    i = src.index('    p4["ok"] = (')
    expr = src[i + len('    p4["ok"] = '):src.index("\n    return p4", i)]

    def p2_ok(p4):
        return bool(eval(expr, {}, {"p4": p4, "names": p4["names_absent"], "sv": p4["scripts_differ_from_main"]}))

    base = _p4_pass()
    assert p2_ok(base) is True and all(S.p4_terms(base).values())
    assert set(_P4_FAIL) == set(S.p4_terms(base))
    for k, bad in _P4_FAIL.items():
        p4 = dict(base, **{k: bad})
        assert p2_ok(p4) is False and all(S.p4_terms(p4).values()) is False, k
        assert [t for t, v in S.p4_terms(p4).items() if not v] == [k], k


def test_hw_p2_stand_hw_p4_reads_two_terms_on_this_plant():
    import hw_p2_stand as S  # noqa: PLC0415

    f19 = {f"K{i}" for i in range(26)} | {"KRABBY_PLANT"}
    pe = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw", "KRABBY_HIP_ACTUATOR": "yh8",
          "KRABBY_HEX_SPAWN_Z": "0.940", "KRABBY_HEX_USD_PATH": "/u.usda"}
    dev = {**{k: "1" for k in f19}, **pe}

    def ps(env):
        R = types.SimpleNamespace(TSTAR_DRIVER=Path("/d"), env_vars=lambda _p: env)
        return types.SimpleNamespace(R=R)

    cfg = {"plant": "A15+B_hw1124", "plant_env": pe}
    p4 = dict(_p4_pass(), driver_env_keys=len(dev), scripts_differ_from_main={"d": ["sn_calib.py"]})
    r = S.hw_p4(ps(dev), cfg, p4, f19, {"d": []})
    assert r["ok"] and r["driver_env_keys_hw"]["keys"] == 31 and r["driver_env_keys_hw"]["extra"] == sorted(
        set(pe) - {"KRABBY_PLANT"})
    assert not S.hw_p4(ps(dev), cfg, p4, f19, {"d": [" M sn_calib.py"]})["ok"]          # uncommitted edit
    assert not S.hw_p4(ps(dict(dev, KRABBY_X="1")), cfg, p4, f19, {"d": []})["ok"]      # a key outside F19 + plant
    assert not S.hw_p4(ps({k: v for k, v in dev.items() if k != "K3"}), cfg, p4, f19, {"d": []})["ok"]  # F19 key gone
    assert not S.hw_p4(ps(dict(dev, KRABBY_PLANT="A15+B")), cfg, p4, f19, {"d": []})["ok"]  # the wrong plant
    assert not S.hw_p4(ps(dev), cfg, p4, set(), {"d": []})["ok"]                         # F19's driver unreadable
    assert not S.hw_p4(ps(dev), cfg, dict(p4, disk="low"), f19, {"d": []})["ok"]         # every other term still read


def test_hw_p2_stand_rh_role_reads_the_record(tmp_path):
    import hw_p2_stand as S  # noqa: PLC0415

    class Infra(Exception):
        pass
    tdir = tmp_path / "rht"
    tdir.mkdir()
    PS = types.SimpleNamespace(STAND=tmp_path, RH="SH_RH_HW_x", R=types.SimpleNamespace(Infra=Infra),
                               L=types.SimpleNamespace(read_json=H.read_json))
    with pytest.raises(Infra):
        S.rh_role({"plant": "A15+B_hw1124"}, PS)
    H.write_json_atomic(tmp_path / "rh_table.json", {"dir": str(tdir), "plant": "A15+B_hw1124"})
    assert S.rh_role({"plant": "A15+B_hw1124"}, PS) == {"name": "SH_RH_HW_x", "table_dir": str(tdir),
                                                         "plant": "A15+B_hw1124", "table_plant": "A15+B_hw1124"}


# ============================================================================== (c) the guard anchor
@pytest.mark.parametrize("script,args", [
    (SH_DIR / "sh_eval_rows.sh", ["SH_RH_HW_x", "r_h", "zero", "armed", "-", "-", "suite__omni@1"]),
    (SN_DIR / "sn_eval_rows.sh", None)])
def test_eval_rows_scripts_take_a_caller_guard_anchor(script, args, tmp_path):
    txt = script.read_text()
    assert 'GUARD_REF=${P2_GUARD_REF:-REFH_S1_s18}' in txt and 'P2_GUARD_REF="$GUARD_REF"' in txt
    assert "P2_GUARD_REF=REFH_S1_s18 " not in txt                           # the hard-coded anchor is gone
    if args is None:
        return
    ck, st = tmp_path / "walker.pt", tmp_path / "refs_stamp"            # the opt-in walker (SN_WALKER_CK / _ST)
    ck.write_bytes(b"walker")
    st.mkdir()
    (st / "run_meta.json").write_text("{}")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("P2R_", "P2_", "SH_", "SN_", "KRABBY_"))}
    base.update(SN_WALKER_CK=str(ck), SN_WALKER_ST=str(st))
    r = subprocess.run(["bash", str(script), "--dry-run", *args], capture_output=True, text=True, timeout=60, env=base)
    assert r.returncode == 0, r.stderr
    assert "P2_GUARD_REF=REFH_S1_s18" in r.stdout                           # unset: the legacy anchor, as before
    r = subprocess.run(["bash", str(script), "--dry-run", *args], capture_output=True, text=True, timeout=60,
                       env=dict(base, P2_GUARD_REF="REFS_HW_0123abcd"))
    assert r.returncode == 0 and "P2_GUARD_REF=REFS_HW_0123abcd" in r.stdout and "REFH_S1_s18" not in r.stdout
    r = subprocess.run(["bash", str(script), "--dry-run", *args], capture_output=True, text=True, timeout=60,
                       env=dict(base, P2_GUARD_REF="bad name"))
    assert r.returncode == 2 and "P2_GUARD_REF" in r.stderr


def test_hw_p2_stand_wires_names_guard_and_reanchor():
    txt = (C / "scripts/hw_p2_stand.py").read_text()
    assert '"SN_CONTROL_NAMES": json.dumps(PS.HW_CONTROL_NAMES, sort_keys=True)' in txt
    assert '"P2_GUARD_REF": PS.HW_GUARD_REF' in txt and 'PS.HW_GUARD_REF = PS.REFS' in txt
    assert txt.count('"P2_REANCHOR": "0"') == 2                             # HOLD and R (as R_h): the guard compares
    assert "pipe.sh_read_spec = sh_read_spec" in txt


# ============================================================================== D17
def test_d17_k3_gates_the_trained_top_only_on_hw(hw):
    T = _load(SH_DIR / "sh_table_core.py")
    assert T.K3_TOPS_M == (0.635,) and T.K3_GATED_SURFACES == ("table_0p635",)
    assert T.K3_GATED_CELLS == ("table_0p635__knee_folded", "table_0p635__random")
    assert {"table_0p6985__knee_folded", "table_0p6985__random", "table_0p762__knee_folded",
            "table_0p762__random"} <= set(T.K3_REPORTED_CELLS)
    assert T.SURFACES == ("table_0p4572", "table_0p635", "table_0p6985", "table_0p762", "ground")
    assert len(T.K3_RUN_CELLS) == 8 and T.gating_record()["gated_tops_m"] == [0.635]
    assert "D17" in T.gating_record()["rule"] and T.gating_record()["ungated_eval_tops_m"] == [0.6985, 0.762]
    agg = lambda st, n=100, f=0: {"n_envs": n, "n_stood": st, "falls": f}  # noqa: E731
    cells = {"table_0p635__knee_folded": agg(97), "table_0p635__random": agg(96),
             "table_0p762__knee_folded": agg(10, f=30), "table_0p6985__random": agg(50)}
    pv = T.pooled_views(cells)
    assert pv["tables"]["cell_ids"] == list(T.K3_GATED_CELLS) and pv["tables"]["n_envs"] == 200
    assert set(pv["per_top"]) == {"table_0p635"} and pv["missing_gated_cells"] == []
    fl = T.rh_floor(pv)
    assert fl["_all_gated_pass"] and fl["_complete"]                         # a terrible 0.762 cell is no miss
    assert not fl["cell table_0p762__knee_folded"]["gated"] and not fl["cell table_0p762__knee_folded"]["floor_pass"]
    f = T.build_facts(list(T.K3_GATED_CELLS))
    assert f["k3_gated_tops_m"] == [0.635] and f["k3_ungated_eval_tops_m"] == [0.6985, 0.762]


def test_d17_sh_read_k3_reads_the_two_gated_cells_on_hw(hw):
    R = _load(SH_DIR / "sh_read.py")
    agg = lambda st, f=0: {"n_envs": 100, "n_stood": st, "falls": f}  # noqa: E731

    def tab(cells):
        return {1: {"cells": cells, "reasons": [], "per_cell": {}, "notes": [], "stand_sha256": []}}
    good = {"table_0p635__knee_folded": agg(97), "table_0p635__random": agg(96)}
    tables = {"R_h": tab(dict(good, table_0p762__random=agg(5, 40))), "H": tab(dict(good))}
    k3 = R.gate_k3("H", tables, (1,))
    assert k3["gated_cells"] == ["table_0p635__knee_folded", "table_0p635__random"]
    assert k3["verdict"] == "PASS" and "D17" in k3["statistic"]
    pr = R.k3_premise(tables, (1,))
    assert pr["misses"] == [] and pr["gated_cells"] == k3["gated_cells"]


def test_d17_legacy_k3_unchanged():
    T = _load(SH_DIR / "sh_table_core.py")
    assert T.K3_TOPS_M == T.K3_EVAL_TOPS_M == (0.635, 0.6985, 0.762) and T.K3_REPORTED_TOPS_M == (0.4572,)
    assert len(T.K3_GATED_CELLS) == 6 and T.K3_UNGATED_EVAL_TOPS_M == ()
    g = T.gating_record()
    assert set(g) == {"gated_cells", "reported_cells", "gated_tops_m", "gated_poses", "reported_tops_m",
                      "gated_start_types", "reported_start_types", "rule"}
    assert g["gated_tops_m"] == [0.635, 0.6985, 0.762] and g["rule"].startswith("CHARTER section 3, USER DECISION")


# ============================================================================== D16: config + family filter
def _spec_hw(tmp: Path) -> Path:
    txt = (T4 / "pipeline.yaml").read_text()
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "pipeline.yaml"
    p.write_text(txt.replace("\nplant: A15+B\n", "\nplant: A15+B_hw1124\n"))
    return p


def _short_cfg(tmp: Path, heads: dict | None = None) -> Path:
    cfg = H.build_config(_spec_hw(tmp), "F19", pipeline_dir=T4 / "F19", facts={"counter": 1, "learning_rate": 1e-5},
                         rated=(0.0266, 0.0335), dry_mode="short")
    for grp in ("out", "results", "envs"):
        cfg[grp] = {k: str(tmp / grp / k) for k in cfg[grp]}
    cfg["heads"] = heads or {}
    p = tmp / "chain_config.json"
    H.write_json_atomic(p, cfg)
    return p


def test_d16_short_dry_config(tmp_path):
    cfg = H.load_config(_short_cfg(tmp_path))
    assert H.dry_mode(cfg) == "short" and H.short_dry(cfg) and cfg["dry"] is True
    assert cfg["run"] == "F19_sd" and cfg["source_run"] == "F19" and cfg["names"]["tdr"] == "F19_sd_TDR_s19"
    assert cfg["iters"] == H.DRY_ITERS and cfg["iters"]["distill"] == 50 and cfg["iters"]["tdr"] == 20
    assert H.namespace("F19_sd")["out"]["root"].endswith("hw1124_F19_sd")
    off = H.build_config(_spec_hw(tmp_path / "o"), "F19", pipeline_dir=T4 / "F19", facts={}, rated=(0.0266, 0.0335))
    assert H.dry_mode(off) is None and "dry_mode" not in off and off["run"] == "F19" and off["dry"] is False
    with pytest.raises(H.ChainError, match="spec's dry run"):
        H.build_config(_spec_hw(tmp_path / "f"), "F19", pipeline_dir=T4 / "F19", facts={}, rated=(1, 1),
                       dry_mode="full")
    assert H.dry_mode({"dry": True}) == "full" and H.dry_mode({"dry": False, "dry_mode": "short"}) is None


def test_d16_one_per_family_and_injection_records(tmp_path):
    items = [("a", 1), ("b", 1), ("a", 2), ("c", 3), ("b", 9)]
    assert H.one_per_family(items, key=lambda x: x[0]) == [("a", 1), ("b", 1), ("c", 3)]
    assert H.one_per_family(items, key=lambda x: x[0], prefer=lambda x: x[1] == 9) == [("a", 1), ("c", 3), ("b", 9)]
    cfg = H.load_config(_short_cfg(tmp_path))
    e = H.record_injected(cfg, "G1", real="INCOMPLETE", injected="PASS", why="test", file="/x/g1.json")
    assert e["n"] == 1 and H.injected_entries(cfg, "G1")[0]["injected_verdict"] == "PASS"
    assert "INJECTED G1" in (Path(cfg["results"]["root"]) / "notify.jsonl").read_text()
    with pytest.raises(H.ChainError, match="short"):
        H.record_injected(dict(cfg, dry_mode=None), "G1", real=None, injected="PASS", why="x")
    assert all(H.not_a_verdict(v) for v in ("INCOMPLETE", "INVALID", None, "missing", "PENDING-ES3"))
    assert not any(H.not_a_verdict(v) for v in ("PASS", "FAIL-STRESS", "HALT"))


RSD_SHORT_PROBE = r"""
import json, sys
from pathlib import Path
EXP = Path(%r)
sys.path.insert(0, str(EXP / "2026-11-07_rod_speed_dr/scripts"))
import rsd_gate as G, rsd_lib as L
R = G.Runner(True, "g1")
rows = G.g1_rows("TDR", True)
R.run_all(rows)
kept = [r for r in rows if L.row_id(r) not in set(R.short_skipped)]
print(json.dumps({"short": R.short, "n": R.n, "total": len(rows), "skipped": len(R.short_skipped),
                  "kept": [[r.get("kind"), r.get("cell"), r.get("family"), r.get("es")] for r in kept],
                  "L090": L.NOM["L090"]}))
"""


def _py(code: str, **env) -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "HWC_", "RSD_", "RT_TP_", "TP_"))}
    e.update({k: str(v) for k, v in env.items()}, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=e, capture_output=True, text=True, cwd=str(REPO),
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_d16_rsd_runner_one_row_per_family(tmp_path):
    got = _py(RSD_SHORT_PROBE % str(EXP), HWC_CONFIG=_short_cfg(tmp_path))
    assert got["short"] and got["n"] + got["skipped"] == got["total"] and got["skipped"] > 0
    kept = got["kept"]
    cells = [k for k in kept if k[0] == "cell"]
    assert sorted(k[2] for k in cells) == ["field_light", "suite"]           # one cell-seed: suite + field_light
    assert all(k[1] == got["L090"] and k[3] == 1 for k in cells)             # the nominal L090 es1 (check C's read)
    sel = [k[2] for k in kept if k[0] == "sel"]
    assert len(sel) == len(set(sel)) and set(sel) == {"side22", "field_hard", "ring_obst", "field_turn"}


def test_d16_rsd_runner_legacy_and_official_unchanged():
    txt = (RSD / "scripts/rsd_gate.py").read_text()
    assert 'return L.HWC is not None and L.HWC.get("dry") is True and L.HWC.get("dry_mode") == "short"' in txt
    assert "        if not self.short:\n            return [self.run(r) for r in rows]" in txt


def test_d16_hw_rt_short_rows():
    import hw_rt as RT  # noqa: PLC0415

    items = [("tdr", {"family": "kind"}, "k1"), ("tdr", {"family": "kind"}, "k2"), ("tdr", {"family": "suite"}, "s1"),
             ("c1", {"family": "kind"}, "c1k"), ("tdr", {"family": "suite"}, "s2")]
    assert RT.short_rows({"cfg": {"dry": True, "dry_mode": "short"}}, items) == ["k1", "s1", "c1k"]
    assert RT.short_rows({"cfg": {"dry": True}}, items) == ["k1", "k2", "s1", "c1k", "s2"]
    assert RT.short_rows({"cfg": {"dry": False}}, items) == ["k1", "k2", "s1", "c1k", "s2"]
    ns = {"M": types.SimpleNamespace(TDR_SHA="ab" * 32)}
    d = RT.short_freeze_doc(ns, {"rc": 1})
    rec = json.loads(RT.RECORD_THRESHOLDS.read_text())
    assert d["tdr_sha256"] == "ab" * 32 and d["kinds"] == rec["kinds"] and d["decision"] == "proceed"
    assert d["injected"]["source_sha256"] == H.sha256_file(RT.RECORD_THRESHOLDS) and d["schema"] == "rt_thresholds_v1"
    assert H.decide_rt_freeze(d)["action"] == "proceed"


# ============================================================================== D16: the queue's injections
def _ctx(p: Path, mp):
    mp.setenv(H.CONFIG_VAR, str(p))
    import hw_queue as Q  # noqa: PLC0415

    return Q, Q.Ctx(p)


def test_d16_queue_g1_injects_and_the_inject_paths_run(tmp_path, monkeypatch):
    Q, ctx = _ctx(_short_cfg(tmp_path), monkeypatch)
    H.write_json_atomic(ctx.res / "INJECT.json", Q.DEFAULT_INJECT)
    reads = []

    def fake_read(c, tctl):
        reads.append(tctl)
        return {"verdict": "INCOMPLETE", "N": {}, "missing": ["TDR x es1"]}
    monkeypatch.setattr(Q, "_read_g1", fake_read)
    monkeypatch.setattr(Q, "wait_idle", lambda c, s: None)
    monkeypatch.setattr(Q, "st_tctl", lambda c: None)
    Q.st_g1(ctx)
    dec = [d for d in json.loads((ctx.res / "decisions.json").read_text())["decisions"] if d["stage"] == "g1"]
    assert [d["action"] for d in dec] == ["tctl_due", "feed_rt"] and dec[-1]["disclose"] and reads == [False, True]
    ents = H.injected_entries(ctx.cfg, "G1")
    assert len(ents) == 2 and all(e["real_verdict"] == "INCOMPLETE" and e["injected_verdict"] == "PASS" for e in ents)
    assert ctx.state["g1"]["disclose"] and {"g1:TCTL_DUE", "g1:NOT_PASS"} <= set(ctx.state["injected"])


def test_d16_queue_confirm_student_and_stand_inject(tmp_path, monkeypatch):
    Q, ctx = _ctx(_short_cfg(tmp_path, heads={"tdr": {"sha256": "cd" * 32, "ckpt": "/x/t.pt"}}), monkeypatch)
    H.write_json_atomic(ctx.res / "INJECT.json", Q.DEFAULT_INJECT)
    rt, p2, sd = (Path(ctx.cfg["results"][k]) for k in ("rt", "p2", "stand"))
    H.write_json_atomic(rt / "gates_fresh.json", {"verdict": {"verdict": "INVALID", "action": "served checks"}})
    H.write_json_atomic(rt / "selection.json", {"pick": {"winner": {"id": "c1", "ckpt": "/x/c1.pt",
                                                                    "sha256": "ef" * 32}}})
    monkeypatch.setattr(Q, "_rt", lambda c, s, *a: "")
    monkeypatch.setattr(Q, "wait_idle", lambda c, s: None)
    monkeypatch.setattr(Q, "ckpt_head", lambda path, rd=None, **kw: {"ckpt": str(path), "sha256": "ef" * 32, **kw})
    Q.st_rt_confirm(ctx)
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert [d["action"] for d in dec if d["stage"] == "rt_confirm"] == ["pick"] and ctx.state["fallback_line"]
    assert H.injected_entries(ctx.cfg, "RT confirm")[0]["real_verdict"] == "INVALID"
    # the student N: INCOMPLETE -> injected PASS (no re-run); a real RELAUNCH-DUE is never injected over
    H.write_json_atomic(p2 / "main" / "student_n.json", {"verdict": "INCOMPLETE"})
    monkeypatch.setattr(ctx, "run", lambda stage, argv, **env: 0)
    Q.st_student_read(ctx)
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert dec[-1]["stage"] == "student_read" and dec[-1]["action"] == "continue" and dec[-1]["injected"]
    # a stand read: the forced HALT is recorded with the gate file's own (non-)verdict
    H.write_json_atomic(sd / "main" / "gates" / "sn.json", {"verdict": "INCOMPLETE"})

    def run_stand(stage, argv, **env):
        log = ctx.out / "stages" / f"{stage}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("P2ST sn_read END rc=4 SN gate HALT; not re-anchored: ['x']\n")
        return 4
    monkeypatch.setattr(ctx, "run", run_stand)
    Q.st_stand(ctx, "sn_read")
    e = H.injected_entries(ctx.cfg, "SN gate main")
    assert e and e[0]["real_verdict"] == "INCOMPLETE" and e[0]["injected_verdict"] == "HALT -> accept_chance"
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert dec[-1]["stage"] == "stand_sn_read" and dec[-1]["action"] == "accept_chance"
    gp = sd / "main" / "gates" / "sn.json"                   # the decision is bound to the gate bytes it read
    assert dec[-1]["inputs"]["gate"] == str(gp) and dec[-1]["inputs"]["gate_sha256"] == H.sha256_file(gp)


def test_d16_selection_injection(tmp_path, monkeypatch):
    import hw_p2 as P  # noqa: PLC0415

    cfg = H.load_config(_short_cfg(tmp_path))
    res = Path(cfg["results"]["p2"]) / "main"
    rd = tmp_path / "run"
    rd.mkdir()
    for it in (28990, 29039):
        (rd / f"model_{it}.pt").write_bytes(f"ck{it}".encode())
    calls = []
    monkeypatch.setattr(P, "gate_cli", lambda c, r, *a, line="main": calls.append(list(map(str, a))) or 0)
    H.write_json_atomic(res / "sel.json", {"verdict": "INCOMPLETE"})
    assert P.short_selection(cfg, res, rd, "main", 1) == 0
    sel = H.read_json(res / "sel.json")
    assert sel["verdict"] == "SELECTED" and sel["pick"]["iter"] == 29039 and sel["injected"]["real_verdict"] == "INCOMPLETE"
    assert sel["pick"]["sha256"] == H.sha256_file(rd / "model_29039.pt") and (res / "sel.real.json").is_file()
    assert calls[0][:3] == ["policy", "add", "PICK"] and calls[0][-1] == "student"
    assert H.injected_entries(cfg, "selection main")[0]["injected_verdict"] == "SELECTED"
    H.write_json_atomic(res / "sel.json", {"verdict": "HALT"})                 # a real verdict stands as read
    assert P.short_selection(cfg, res, rd, "main", 3) == 3 and H.read_json(res / "sel.json")["verdict"] == "HALT"


# ============================================================================== D16: hw_dry_check in short mode
def _dry(tmp_path):
    import hw_dry_check as D  # noqa: PLC0415

    D.CHECKS.clear()
    D._STAMPS.clear()
    return D


def _d_world(cfg, *, record: bool):
    rs, rt, p2, sd = (Path(cfg["results"][k]) for k in ("rsd", "rt", "p2", "stand"))
    H.write_json_atomic(rs / "g1.json", {"verdict": "INCOMPLETE"})
    H.write_json_atomic(rt / "freeze_decision.json", {"action": "proceed", "injected": {"by": "x"}})
    H.write_json_atomic(rt / "gates_fresh.json", {"verdict": {"verdict": "INVALID"}})
    H.write_json_atomic(rt / "selection.json", {"pick": {"winner": {"id": "c1"}}, "injected": {"by": "x"}})
    H.write_json_atomic(p2 / "main" / "sel.json", {"verdict": "SELECTED", "injected": {"by": "x"}})
    H.write_json_atomic(p2 / "main" / "student_n.json", {"verdict": "PASS"})
    H.write_json_atomic(sd / "main" / "gates" / "sn.json", {"verdict": "INCOMPLETE"})
    H.write_json_atomic(sd / "main" / "gates" / "sh.json", {"verdict": "HALT"})
    if record:
        for rd, real, inj in (("G1", "INCOMPLETE", "PASS"), ("RT freeze", "INCOMPLETE", "proceed"),
                              ("RT confirm", "INVALID", "ACCEPT"), ("RT pick", "INCOMPLETE", "first candidate"),
                              ("selection main", "missing", "SELECTED"), ("SN gate main", "INCOMPLETE", "HALT")):
            H.record_injected(cfg, rd, real=real, injected=inj, why="test")


def test_d16_dry_check_d_accepts_recorded_injections_only(tmp_path):
    cfg = H.load_config(_short_cfg(tmp_path))
    D = _dry(tmp_path)
    _d_world(cfg, record=False)
    D.check_d(cfg, {})
    d = {c["id"]: c for c in D.CHECKS}
    assert not d["D.verdicts"]["ok"] and "NOT injected" in d["D.verdicts"]["detail"]
    D = _dry(tmp_path)
    _d_world(cfg, record=True)
    D.check_d(cfg, {})
    d = {c["id"]: c for c in D.CHECKS}
    assert d["D.verdicts"]["ok"], d["D.verdicts"]["detail"]
    assert d["D.no_stop"]["ok"]
    # the full dry keeps the strict D: the same world fails it
    D = _dry(tmp_path)
    D.check_d(dict(cfg, dry_mode=None), {})
    assert not {c["id"]: c for c in D.CHECKS}["D.verdicts"]["ok"]


def test_dry_check_d_no_stop_holds_only_on_an_unresolved_stop(tmp_path):
    """H19_sd (2026-11-28): six infra stops, each fixed, acknowledged and re-run to done, failed the old D.no_stop. A stop
    is resolved by a later parent ack on its stage with the stage then done (each ack pairs with one stop)."""
    D = _dry(tmp_path)
    stop = lambda n, at, st: {"n": n, "at": at, "stage": st, "action": "stop"}          # noqa: E731
    ack = lambda at, sid, st: {"at": at, "ack": sid, "stop": {"id": sid, "stage": st}}  # noqa: E731
    stops = [stop(2, "2026-11-27T19:43", "train_tdr"), stop(5, "2026-11-27T20:33", "rt_prep")]
    ok_state = {"done": ["train_tdr", "rt_prep"],
                "events": [ack("2026-11-27T19:46", "S1_train_tdr", "train_tdr"),
                           ack("2026-11-27T20:36", "S2_rt_prep", "rt_prep")]}
    res, held = D.resolved_stops(stops, ok_state)
    assert held == [] and res == ["train_tdr <- S1_train_tdr", "rt_prep <- S2_rt_prep"]
    assert D.resolved_stops(stops, dict(ok_state, done=["train_tdr"]))[1] == [stops[1]]          # not done
    assert D.resolved_stops(stops, dict(ok_state, events=ok_state["events"][:1]))[1] == [stops[1]]   # never acked
    early = dict(ok_state, events=[ack("2026-11-27T19:00", "S0", "train_tdr"), ok_state["events"][1]])
    assert D.resolved_stops(stops, early)[1] == [stops[0]]                                   # an ack before the stop
    twice = [stop(2, "2026-11-27T19:43", "rt_prep"), stops[1]]                                # one ack, two stops
    assert len(D.resolved_stops(twice, dict(ok_state, events=ok_state["events"][1:]))[1]) == 1


def test_d16_dry_check_e_on_the_short_stamps(tmp_path):
    heads = {"tctl": {"sha256": "aa" * 32}, "tdr": {"sha256": "bb" * 32}}
    cfg = H.load_config(_short_cfg(tmp_path, heads=heads))
    out = Path(cfg["out"]["root"])
    for sha, name, es in (("aa" * 32, "T_x", 1), ("cc" * 32, "RTC_x", 5), ("bb" * 32, "RTF_x", 6)):
        d = out / "lr" / name / "suite__omni" / f"seed{es:03d}" / "2026-11-26_00-00-00"
        d.mkdir(parents=True)
        (d / "run_meta.json").write_text(json.dumps({"checkpoint_sha256": sha}))
    rt = Path(cfg["results"]["rt"])
    H.write_json_atomic(rt / "selection.json", {"pick": {"winner": {"id": "c1", "sha256": "cc" * 32}, "injected": True}})
    D = _dry(tmp_path)
    D.check_e(cfg, {"injected": ["g1:TCTL_DUE"]})
    d = {c["id"]: c for c in D.CHECKS}
    assert d["E.tctl"]["ok"] and d["E.rt_pick_confirm"]["ok"], (d["E.tctl"], d["E.rt_pick_confirm"])
    D = _dry(tmp_path)
    D.check_e(cfg, {"injected": []})
    assert not {c["id"]: c for c in D.CHECKS}["E.tctl"]["ok"]


# ============================================================================== the facts update
def test_facts_hw1124_derived_blocks_are_current_and_the_frozen_block_is_head_s():
    f = SH_CAMP / "facts_hw1124.json"
    head = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{f.relative_to(REPO).as_posix()}"],
                          capture_output=True, text=True)
    doc = json.loads(f.read_text())
    if head.returncode == 0:
        old = head.stdout
        i = old.index('\n "frozen": {')
        j = old.index("\n }", i) + 3
        assert f.read_text()[:j] == old[:j]                                  # _what + frozen byte-identical
    assert doc["frozen"]["top_max_train_m"] == 0.805                         # the frozen number stays frozen
    d = doc["derived_hw1124"]
    assert d["top_max_train_m"] == 0.65465 and d["k3_gated_cells"] == ["table_0p635__knee_folded",
                                                                         "table_0p635__random"]
    assert d["k3_tops_above_train_max_m"] == [0.6985, 0.762] and "D17" in d["k3_eval_rule"]
    assert set(doc["frozen_texts_superseded"]) == {"top_max_train_m", "top_rule", "k3_eval_rule",
                                                   "k3_tops_above_train_max_m"}
    assert doc["_provenance"]["file_sha256_before_first_update"].startswith("1115a94f")
    r = subprocess.run([sys.executable, "-I", "-B", str(C / "scripts/hw_facts_derived.py"), "--check"],
                       capture_output=True, text=True, timeout=300,
                       env={k: v for k, v in os.environ.items() if not k.startswith("KRABBY_")})
    assert r.returncode == 0, r.stdout + r.stderr


# ============================================================================== (d) the CPU self-checks
RT_CAMP = EXP / "2026-11-10_rough_terrain"
#: p2_stand's P4 = P2's own static pre-flight against ITS worktree / pin (the rough-terrain worktree: c1's run dir, its
#: build pin, its names not yet taken, its scripts == main): environment-bound, never green in another worktree
P4_ENV_CHECKS = {"P4 c1_problems empty", "P4 build_problems empty", "P4 names absent", "P4 scripts == main checkout",
                 "P4 ok"}


#: untracked main-checkout inputs the two record-replay tests below read (rsd_lib.MAIN / short_arm select.RUN19):
#: absent on CI and in a fresh clone, so those tests skip there
_MAIN = Path("/home/nickmagus/krabby/krabby-research")
_F19_CANDIDATES = _MAIN / T4.relative_to(REPO) / "F19/candidates.yaml"
_RUN19_C1 = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/rough-terrain/parkour/logs/rsl_rl/"
                 "crab_hex_omni_teacher/2026-11-10_23-43-01_RT_s19/model_29500.pt")


@pytest.mark.skipif(not (RSD / "results/stand/sn_calib.json").is_file() or not _F19_CANDIDATES.is_file(),
                    reason="RSD's stand records or the main checkout's F19 run are absent")
def test_p2_stand_selftest_logic_passes(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "HWC_", "RSD_", "RT_TP_", "TP_"))}
    r = subprocess.run([sys.executable, "-I", "-B", str(RT_CAMP / "p2/p2_stand.py"), "selftest", "--out",
                        str(tmp_path / "st")], capture_output=True, text=True, timeout=1500, env=env, cwd=str(REPO))
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("P2ST SELFTEST ")]
    fails = {ln[len("P2ST SELFTEST FAIL "):].split(":")[0].strip() for ln in lines
             if ln.startswith("P2ST SELFTEST FAIL ") and "/" not in ln.split(":")[0]}
    passed = [ln for ln in lines if ln.startswith("P2ST SELFTEST PASS ")]
    assert len(passed) >= 31 and fails <= P4_ENV_CHECKS, (fails - P4_ENV_CHECKS, r.stdout[-2000:])


SELECT_PROBE = r"""
import importlib.util, json, sys
sys.dont_write_bytecode = True
E = %r
sys.path.insert(0, E); sys.path.insert(0, E + "/../scripts")
spec = importlib.util.spec_from_file_location("rt_short_select", E + "/select.py")
SEL = importlib.util.module_from_spec(spec); sys.modules["rt_short_select"] = SEL; spec.loader.exec_module(SEL)
real = SEL.F.guard_r_inputs()
SEL.F.guard_r_inputs = lambda: {"ok": True, "problems": []}
rc = SEL.check(None)
print(json.dumps({"rc": rc, "guard_ok": real["ok"], "guard_problems": real["problems"]}))
"""


@pytest.mark.skipif(not (RT_CAMP / "results/step9/gates.json").is_file() or not _RUN19_C1.is_file(),
                    reason="the RT step-9 record or the RT_s19 run dir (c1 checkpoint) is absent")
def test_short_arm_select_check_reproduces_the_record_with_this_branchs_pipeline_tools():
    """select.py --check fails ONLY its by-design git guard ("tools/pipeline unchanged since c2054a8c": PLAN step 2
    changed it); with that guard alone bypassed, (i) the sweep's 29500 numbers and (ii) step 9's suite lines are
    recomputed EXACTLY by this branch's tools/pipeline -- the step-2 readers are legacy-neutral on the record."""
    got = _py(SELECT_PROBE % str(RT_CAMP / "short_arm"))
    assert got["rc"] == 0
    # the guard's only complaints: tools/pipeline moved since c2054a8c (committed: the diff; uncommitted: the status)
    assert not got["guard_ok"] and all("tools/pipeline" in p and ("c2054a8c" in p or "porcelain" in p)
                                       for p in got["guard_problems"]), got["guard_problems"]


# ============================================================================== launcher loose ends
def test_table_test_launchers_on_the_measured_leg():
    sh = (SH_DIR / "sh_table_test.sh").read_text()
    assert 'CTRLS="r_h stand_net posture_only s1 amask_old"; VIDS="r_h stand_net"' in sh            # legacy default
    assert '[ "$RUN_PLANT" = "A15+B_hw1124" ] && { CTRLS="r_h posture_only s1"; VIDS="r_h"; }' in sh
    assert sh.index('CTRLS="r_h posture_only s1"') < sh.index("while [ $# -gt 0 ]; do\n  case \"$1\" in\n    --dry-run")
    sn = (SN_DIR / "sn_table_test.sh").read_text()
    i = sn.index('if [ -n "${KRABBY_PLANT:-}" ] && [ -z "${SN_PLANT:-}" ]; then export SN_PLANT=$KRABBY_PLANT; fi')
    assert i < sn.index("do unset \"$v\"; done")
    py = (SH_DIR / "sh_table_test.py").read_text()
    assert "len(facts['k3_cells']) - len(facts.get('k3_na_cells') or [])" in py and '" + ground" if not' in py
