"""hw1124 full retrain, PLAN step 4 (the post-T* chain): CPU tests of the chain config, the env generator, the
decision rules, the queue's hold / resume, and the legacy-unchanged guarantee of every re-parameterized RSD / RT / P2
script (``$HWC_CONFIG`` unset = the recorded values). No Isaac, no GPU, no training: subprocesses import the
campaigns' libraries on CPU only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

W = Path(__file__).resolve().parents[2]
OMNI = W / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
EXP = OMNI / "experiments"
C = EXP / "2026-11-25_hw1124_full_retrain"
T4 = EXP / "2026-10-16_task4_pipeline"
RSD = EXP / "2026-11-07_rod_speed_dr"
RT = EXP / "2026-11-10_rough_terrain"
MAIN_F19 = Path("/home/nickmagus/krabby/krabby-research") / T4.relative_to(W) / "F19"
VENV_PY = "/home/nickmagus/krabby/isaac_venv/bin/python"
sys.path.insert(0, str(C / "scripts"))
import hw_chain as H  # noqa: E402
import hw_envs as E  # noqa: E402


@pytest.fixture(autouse=True)
def _no_chain_env(monkeypatch):
    """No test here leaves $HWC_CONFIG (or another campaign root) in the process env for the other test modules."""
    for k in ("HWC_CONFIG", "HWC_LINE", "RSD_TP_OUT", "RSD_RESULTS", "RT_TP_OUT"):
        monkeypatch.delenv(k, raising=False)


def _env(**kw) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "HWC_", "RSD_", "RT_TP_", "TP_"))}
    env.update({k: str(v) for k, v in kw.items()})
    return env


def _py(code: str, **env) -> dict:
    """Run ``code`` (prints one JSON line last) in a fresh CPU interpreter; return the JSON."""
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=_env(CUDA_VISIBLE_DEVICES="", **env),
                       capture_output=True, text=True, cwd=str(W), timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def _strip(text: str) -> list:
    return [ln for ln in text.split("\n") if not ln.startswith(("PYTHONPATH=", "KRABBY_PLANT="))]


# ============================================================================== the env generator (Build item 2)
def test_env_generator_reproduces_the_record_byte_for_byte_except_plant_and_pythonpath():
    """Applied to F19's recorded p3b stage env, every generated file equals the record's (PYTHONPATH / plant aside):
    TDR / TCTL train envs (rsd_train's composition), the TDR distill env (rsd_distill.sh), RT_train.env (RT PLAN step
    2, the record's header), the RT distill env (p2_distill.sh compose) and the G1 cell envs (the sweep's cells)."""
    f19 = T4 / "F19/envs"
    stage = (f19 / "p3b.distill.env").read_text()
    tdr = E.train_env_text(stage, dr=E.TDR_DR)
    tctl = E.train_env_text(stage, dr=None)
    tdd = E.tdr_distill_env_text(stage)
    rt = E.rt_train_env_text(tdr, header=E.RT_TRAIN_RECORD_HEADER)
    rtd = E.rt_distill_env_text(tdd, rt)
    rec = {"tdr": RSD / "envs/RSD_TDR_s19.train.env", "tctl": RSD / "envs/RSD_TCTL_s19.train.env",
           "tdd": RSD / "envs/p3b_dr.distill.env", "rt": RT / "envs/RT_train.env", "rtd": RT / "envs/P2_distill.env"}
    got = {"tdr": tdr, "tctl": tctl, "tdd": tdd, "rt": rt, "rtd": rtd}
    for k, p in rec.items():
        assert _strip(got[k]) == _strip(p.read_text()), k
    # the KRABBY-only files carry no PYTHONPATH and the same plant: exactly byte-identical
    assert tdd == rec["tdd"].read_text() and rtd == rec["rtd"].read_text()
    # the only differing line of the train envs is PYTHONPATH (this worktree vs the record's)
    for k in ("tdr", "tctl", "rt"):
        diff = [a for a, b in zip(got[k].split("\n"), rec[k].read_text().split("\n")) if a != b]
        assert len(diff) == 1 and diff[0] == f"PYTHONPATH={E.PYTHONPATH_W}", (k, diff)
    for cid, fam, src, knob in (("T00_nominal_L000_A", "suite", "p3b.env", None),
                                ("T00_nominal_L090_A", "field_light", "p3b.field_light.env", None),
                                ("T00_nominal_L135_A", "field_light", "p3b.field_light.env", None),
                                ("T01_rod_speed_0p7_L090", "suite", "p3b.env", ("KRABBY_STRESS_ROD_SPEED", "0.7")),
                                ("T01_rod_speed_0p8_L090", "field_light", "p3b.field_light.env",
                                 ("KRABBY_STRESS_ROD_SPEED", "0.8"))):
        assert E.cell_env_text((f19 / src).read_text(), knob) == (RSD / f"envs/{cid}__{fam}.env").read_text(), cid


def test_env_generator_carries_the_hw_stage_env_through():
    stage = (T4 / "F19/envs/p3b.distill.env").read_text().replace("KRABBY_PLANT=A15+B\n",
                                                                   "KRABBY_PLANT=A15+B_hw1124\n"
                                                                   "KRABBY_LEG_GEOMETRY=hw_2026_11_24\n")
    tdr = E.train_env_text(stage, dr=E.TDR_DR)
    assert "KRABBY_PLANT=A15+B_hw1124" in tdr.split("\n") and "KRABBY_LEG_GEOMETRY=hw_2026_11_24" in tdr.split("\n")
    assert f"PYTHONPATH={E.PYTHONPATH_W}" in tdr and "KRABBY_DR_ROD_SPEED=0.6:1.35:12000" in tdr
    assert "KRABBY_DR_ROD_SPEED" not in E.train_env_text(stage, dr=None)
    rt = E.rt_train_env_text(tdr)
    assert "KRABBY_DR_ROD_SPEED=0.6:1.35" in rt.split("\n") and "KRABBY_FLAT_TERRAIN_GEOM=site" in rt.split("\n")
    with pytest.raises(ValueError):
        E.train_env_text(stage + "KRABBY_DR_ROD_SPEED=0.6:1.35\n", dr=E.TDR_DR)


# ============================================================================== plant facts
@pytest.mark.skipif(not Path(VENV_PY).exists(), reason="the Isaac venv python is not on this machine")
def test_rod_rated_comes_from_the_plant():
    assert H.rod_rated(None, VENV_PY) == (0.028, 0.033)
    assert H.rod_rated("A15+B_hw1124", VENV_PY) == (0.0266, 0.0335)
    assert H.spawn_z("A15+B_hw1124") == pytest.approx(0.94)


# ============================================================================== decisions (Build item 3)
def test_decide_tstar_d13():
    assert H.decide_tstar({"tstar": {"stage": "p3b", "max_stable": 135}})["action"] == "proceed"
    assert H.decide_tstar({"tstar": {"stage": "p3b", "max_stable": 90}})["action"] == "proceed"
    assert H.decide_tstar({"tstar": {"stage": "p3a", "max_stable": 45}})["action"] == "stop"
    assert H.decide_tstar({"tstar": {"stage": "p3a", "max_stable": None}})["action"] == "stop"


def test_decide_g1_on_the_record_and_its_variants():
    g1 = json.loads((RSD / "results/g1.json").read_text())
    assert g1["verdict"] == "PASS"
    d = H.decide_g1(g1, tctl_ran=True)
    assert d["action"] == "feed_rt" and not d["disclose"]
    v = lambda **kw: dict(g1, **kw)  # noqa: E731
    assert H.decide_g1(v(verdict="TCTL-DUE"), tctl_ran=False)["action"] == "tctl_due"
    assert H.decide_g1(v(verdict="PENDING-ES3", es3_due=["T01_rod_speed_0p7_L090"]), tctl_ran=True)["cells"] == [
        "T01_rod_speed_0p7_L090"]
    assert H.decide_g1(v(verdict="INCOMPLETE"), tctl_ran=True)["action"] == "rows"
    assert H.decide_g1(v(verdict="EXTEND"), tctl_ran=True)["action"] == "stop"
    assert H.decide_g1(v(verdict="FAIL-REGRESSION"), tctl_ran=True)["action"] == "stop"
    fs = H.decide_g1(v(verdict="FAIL-STRESS"), tctl_ran=True)
    assert fs["action"] == "feed_rt" and fs["disclose"]
    assert H.decide_g1(v(verdict="UNATTRIBUTED"), tctl_ran=True)["action"] == "feed_rt"
    n_bad = v(verdict="FAIL-STRESS", N={**g1["N"], "T00_nominal_L090_A": {"status": "fail"}})
    assert H.decide_g1(n_bad, tctl_ran=True)["action"] == "stop"
    r_bad = v(verdict="FAIL-STRESS", R={"verdict": "FAIL"})
    assert H.decide_g1(r_bad, tctl_ran=True)["action"] == "stop"
    pool_bad = v(verdict="UNRESOLVED", N_pooled={**g1["N_pooled"], "T00_nominal_L000_A": {"pass": False}})
    assert H.decide_g1(pool_bad, tctl_ran=True)["action"] == "stop"


def test_decide_rt_freeze_stop0_and_d10():
    thr = json.loads((RT / "thresholds_rough_v1.json").read_text())
    d = H.decide_rt_freeze(thr)
    assert d["action"] == "proceed" and d["bands"] == {"slopes": "b2", "ledge_down": "b2"}
    moved = json.loads(json.dumps(thr))
    moved["kinds"]["ledge_down"]["gate_band"] = "b3"
    assert H.decide_rt_freeze(moved)["bands"] == {"slopes": "b2", "ledge_down": "b3"}      # D10: any band
    solved = json.loads(json.dumps(thr))
    solved["kinds"]["slopes"]["status"] = "solved"
    assert H.decide_rt_freeze(solved)["action"] == "stop"                                 # D10: not gated
    for dec in ("close", "stop_and_ask"):
        assert H.decide_rt_freeze(dict(thr, decision=dec))["action"] == "stop"            # STOP-0


def test_decide_pick_and_the_d14_fallback():
    sel = json.loads((RT / "results/short_arm/selection.json").read_text())
    rec = {"pick": {"winner": dict(sel["pick"], its_after_tdr=509), "tier": 3, "flag": "R tracking predicted marginal"}}
    d = H.decide_pick(rec)
    assert d["action"] == "confirm" and d["winner"]["id"] == "c1"
    empty = {"pick": {"tier": None, "Q": [], "refuse": "Q is empty"}}
    assert H.decide_pick(empty)["action"] == "fallback_tdr"


def test_decide_rt_confirm_on_the_record():
    g = json.loads((RT / "results/short_arm/gates_fresh.json").read_text())
    assert g["verdict"]["verdict"] == "HALT_R"
    d = H.decide_rt_confirm(g)                       # back track_err es1 / es2 + yaw es2: the record's overrule
    assert d["action"] == "pick" and d["disclose"]
    g2 = json.loads(json.dumps(g))
    g2["R"]["tracking"]["fails"].append("survival back suite es1")
    assert H.decide_rt_confirm(g2)["action"] == "stop"
    g3 = json.loads(json.dumps(g))
    g3["R"]["completion"]["R_field_hard"]["pass"] = False
    assert H.decide_rt_confirm(g3)["action"] == "stop"
    assert H.decide_rt_confirm(dict(g, verdict={"verdict": "NOT_ACCEPTED"}))["action"] == "fallback_tdr"
    assert H.decide_rt_confirm(dict(g, verdict={"verdict": "ACCEPT"}))["action"] == "pick"
    assert H.decide_rt_confirm(dict(g, verdict={"verdict": "INCOMPLETE"}))["action"] == "rows"


def test_decide_selection_student_n_stand_budget():
    sel = json.loads((RT / "results/p2/sel.json").read_text())
    assert H.decide_selection(sel)["action"] == "continue"
    assert H.decide_selection(dict(sel, verdict="HALT"))["action"] == "stop"
    assert H.decide_selection({"verdict": "NEXT", "next": {"cand": "x"}})["action"] == "next_block"
    assert H.decide_student_n({"verdict": "PASS"})["action"] == "continue"
    assert H.decide_student_n({"verdict": "FAIL", "fails": ["field_hard"]})["action"] == "accept_chance"
    assert H.decide_student_n({"verdict": "INCOMPLETE"})["action"] == "rows"
    assert H.decide_stand(0, "P2ST sn_read END rc=0 SN gate PASS")["action"] == "continue"
    assert H.decide_stand(4, "P2ST sn_read END rc=4 SN gate HALT; not re-anchored: [x]")["action"] == "accept_chance"
    assert H.decide_stand(4, "P2ST sn_train END rc=4 build / pin")["action"] == "stop"
    assert H.decide_stand(1, "crash")["action"] == "stop"
    order = list(H.STAGE_H)
    assert H.decide_budget(30.0, "refarm", order=order)["action"] == "proceed"
    assert H.decide_budget(60.0, "refarm", order=order)["action"] == "stop"
    assert H.decide_budget(85.0, "stand_sh_read", order=order)["action"] == "proceed"


def test_rt_candidates_follow_tdrs_save_offset():
    ids = lambda c: [(x["iter"], x["its_after_tdr"]) for x in c]  # noqa: E731
    assert ids(H.rt_candidates(28991, 1010)) == [(29500, 509), (30000, 1009)]       # the record's c1 / c2
    assert ids(H.rt_candidates(25992, 1010)) == [(26500, 508), (27000, 1008)]       # a p3b T* (25992 -> 25991+3000)
    assert ids(H.rt_candidates(31990, 1010)) == [(32500, 510), (32999, 1009)]       # capped at the final save
    assert ids(H.rt_candidates(28991, 20, saved=[28999, 29000, 29010])) == [(29010, 19)]  # the dry pass


def test_nominal_cells_d13():
    assert H.nominal_cells(None) == {"bases": ["L000", "L090", "L135"], "top_base": "L135", "top_kg": 135}
    assert H.nominal_cells({"top_kg": 90})["bases"] == ["L000", "L090"]
    assert H.nominal_cells({"top_kg": 180})["top_base"] == "L180"


# ============================================================================== legacy unchanged (Build item 1)
LEGACY_PROBE = r"""
import json, sys
from pathlib import Path
EXP = Path(sys.argv[1])
sys.path.insert(0, str(EXP / "2026-11-07_rod_speed_dr/scripts"))
import rsd_lib as L, rsd_launch as RL, rsd_train as TR
sys.path.insert(0, str(EXP / "2026-11-10_rough_terrain/scripts"))
import rt_machinery as M
out = {"HWC": [L.HWC, RL.HWC, M.HWC], "TH_PATH": str(L.TH_PATH), "ROD_RATED": list(L.ROD_RATED),
       "NOM": L.NOM, "N_CELLS": L.N_CELLS, "REF_CELLS": L.REF_CELLS, "TOP_CELL": L.TOP_CELL,
       "LEVEL_FILES": {k: str(v) for k, v in L.LEVEL_FILES.items()}, "BASE_KG": L.BASE_KG, "RUN_DIR": str(L.RUN_DIR),
       "TSTAR_STAGE": L.TSTAR_STAGE, "SEL_SPEC_PATH": str(L.SEL_SPEC_PATH), "SPEC_PATH": str(L.SPEC_PATH),
       "EVAL_SHA": L.EVAL_SHA, "TSTAR_CKPT": str(L.TSTAR_CKPT), "TSTAR_SHA_PREFIX": L.TSTAR_SHA_PREFIX,
       "TP_OUT": str(L.TP_OUT), "RESULTS": str(L.RESULTS), "SEL_LEVEL_KG": L.SEL_LEVEL_KG, "PLANT_USD": L.PLANT_USD,
       "sel_spec_id": L.sel_spec()["id"], "trained": L.trained(),
       "sel_row_env": L.sel_row({"role": "teacher", "sha8": "x", "name": "X", "checkpoint": "/c", "sha256": "s"},
                                "field_hard@1", 90)["env_file"],
       "P3B": [RL.P3B_TAG, str(RL.P3B_ORCH_LOG), RL.P3B_ORCH_LINE, str(RL.P3B_TRAIN_LOG), str(RL.P3B_PARAMS)],
       "RL_ROOTS": [str(RL.OUT_ROOT), str(RL.RESULTS), str(RL.ENVS), str(RL.LAUNCH_PIN)], "EVAL_PIN": RL.EVAL_SHA_PIN,
       "KNOWN": sorted(RL.KNOWN_CHECKPOINTS),
       "M": [str(M.TDR_CK), M.TDR_SHA, M.TDR_ITER, M.TDR_COUNTER, str(M.TDR_TRAIN_ENV), str(M.TDR_PARAMS),
             M.TRAIN_NAME, M.TRAIN_ITERS, M.TRAIN_SEED, M.SPAWN_Z_M, str(M.OUT), str(M.RESULTS), str(M.THRESHOLDS),
             str(M.RT_TRAIN_ENV), str(M.LOCK_PATH)]}
try:
    TR.parse_args(["--arm", "dr", "--name", "X1", "--checkpoint", str(L.TSTAR_CKPT), "--env-file",
                   str(EXP / "2026-10-16_task4_pipeline/F19/envs/p3b.distill.env"), "--hwc-dry"])
    out["hwc_dry"] = "accepted"
except TR.Usage as e:
    out["hwc_dry"] = "refused"
print(json.dumps(out))
"""


def test_legacy_values_unchanged_without_the_chain_config():
    main = "/home/nickmagus/krabby/krabby-research"
    got = _py(LEGACY_PROBE.replace("sys.argv[1]", repr(str(EXP))))
    assert got["HWC"] == [None, None, None]
    assert got["TH_PATH"] == str(T4 / "thresholds_v1_2.json")
    assert got["ROD_RATED"] == [0.028, 0.033]
    assert got["NOM"] == {b: f"T00_nominal_{b}_A" for b in ("L000", "L090", "L135")}
    assert got["N_CELLS"] == ["T00_nominal_L000_A", "T00_nominal_L090_A", "T00_nominal_L135_A"]
    assert got["REF_CELLS"] == got["N_CELLS"] + ["T01_rod_speed_0p7_L090", "T01_rod_speed_0p8_L090"]
    assert got["TOP_CELL"] == "T00_nominal_L135_A"
    assert got["LEVEL_FILES"] == {"L000": "None", "L090": str(T4 / "F19/envs/levels/L090.env"),
                                  "L135": str(T4 / "F19/envs/levels/L135.env")}
    assert got["BASE_KG"] == {"L000": None, "L090": 90, "L135": 135}
    assert got["RUN_DIR"] == str(T4 / "F19") and got["TSTAR_STAGE"] == "p3b"
    assert got["SEL_SPEC_PATH"] == got["SPEC_PATH"] == str(T4 / "pipeline.yaml")
    assert got["EVAL_SHA"] == got["EVAL_PIN"] == "9fe964d7f46d1116d1d2983b0ece43f2430695cc35c9f33fd4cdc28f169ed5b8"
    assert got["TSTAR_CKPT"] == str(OMNI / "policy/f19_8_p3b_payload180/model_25992.pt")
    assert got["TSTAR_SHA_PREFIX"] == "03b6009a"
    assert got["TP_OUT"] == f"{main}/parkour/outputs/omni_plan/rod_speed_dr" and got["RESULTS"] == str(RSD / "results")
    assert got["SEL_LEVEL_KG"] == 90 and got["PLANT_USD"] is None and got["sel_spec_id"] == "sel"
    assert got["sel_row_env"] == str(T4 / "F19/envs/p3b.field_hard.env")
    f19 = f"{main}/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-16_task4_pipeline/F19"
    assert got["P3B"] == ["seed19_X08_p3b_A15pB", f"{f19}/orchestrator.log", 30,
                          f"{f19}/logs/seed19_X08_p3b_A15pB_train.log",
                          f"{main}/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/params"]
    assert got["RL_ROOTS"] == [f"{main}/parkour/outputs/omni_plan/rod_speed_dr", str(RSD / "results"),
                               str(RSD / "envs"), str(RSD / "results/launch.json")]
    assert got["KNOWN"] == ["03b6009a6e952133f6c21c36c8d315b76f945d431615ef6d6798b7f4a5f59fc7"]
    assert got["M"] == [str(OMNI / "policy/rsd_9_p3b_rodspeed_dr/model_28991.pt"),
                        "03c3e4728ac2175b4fbff66bc3944134c28fcbec0f6d8cc4aee4e5f3640c8567", 28991, 30450,
                        str(RSD / "envs/RSD_TDR_s19.train.env"),
                        f"{main}/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-11-07_19-49-46_RSD_TDR_s19/params",
                        "RT_s19", 6000, 19, 1.085, f"{main}/parkour/outputs/omni_plan/rough_terrain",
                        str(RT / "results"), str(RT / "thresholds_rough_v1.json"), str(RT / "envs/RT_train.env"),
                        str(RT / ".isaac.lock")]
    assert got["hwc_dry"] == "refused"


def test_the_hash_frozen_rt_scripts_are_untouched():
    """readout.py / rt_spec.py / make_thresholds.py are recorded by sha256 in every RT thresholds file and readout.gates
    refuses a moved script: the chain re-points them by attribute (hw_rt.py), never edits them."""
    thr = json.loads((RT / "thresholds_rough_v1.json").read_text())
    for n, want in thr["sources"]["sha256"].items():
        assert hashlib.sha256((RT / "scripts" / n).read_bytes()).hexdigest() == want, n


def test_legacy_shell_launchers_keep_their_defaults():
    q = (RSD / "scripts/rsd_queue.sh").read_text()
    assert "CK_TSTAR=${RSD_Q_TSTAR:-$OMNI/policy/f19_8_p3b_payload180/model_25992.pt}" in q
    assert "EF=${RSD_Q_ENV_FILE:-$OMNI/experiments/2026-10-16_task4_pipeline/F19/envs/p3b.distill.env}" in q
    assert "FINAL=${RSD_Q_FINAL_ITER:-28991}" in q and "TDR_NAME=${RSD_Q_TDR_NAME:-RSD_TDR_s19}" in q
    for f in (RSD / "scripts/rsd_queue.sh", RT / "scripts/rt_launch.sh", RT / "short_arm/rt_short_launch.sh"):
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0, f
    sa = (RT / "short_arm/rt_short_train.py").read_text()
    assert 'NAME, ITERS, SEED = ("RT_s20s", 1010, 20) if not HWC else' in sa
    assert '"parkour_tasks/crab_hex_omni_task/experiments/2026-11-10_rough_terrain/scripts"))' in sa


# ============================================================================== chain mode
def _spec_hw(tmp: Path) -> Path:
    txt = (T4 / "pipeline.yaml").read_text()
    assert "\nplant: A15+B\n" in txt
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "pipeline.yaml"
    p.write_text(txt.replace("\nplant: A15+B\n", "\nplant: A15+B_hw1124\n"))
    return p


def _cfg(tmp: Path, top: int = 135, dry: bool = False, heads: dict | None = None, pdir: Path | None = None) -> Path:
    pdir = pdir or (MAIN_F19 if (MAIN_F19 / "orchestrator.log").is_file() else T4 / "F19")
    cfg = H.build_config(_spec_hw(tmp), "F19", pipeline_dir=pdir, facts={"counter": 27300, "learning_rate": 1.5e-5},
                         rated=(0.0266, 0.0335))
    cfg["top_kg"] = top
    cfg["tstar"]["max_stable"] = top
    cfg["dry"] = dry
    cfg["iters"] = dict(H.DRY_ITERS if dry else H.OFFICIAL_ITERS)
    for grp in ("out", "results", "envs"):
        cfg[grp] = {k: str(tmp / grp / k) for k in cfg[grp]}
    cfg["heads"] = heads or {}
    p = tmp / "chain_config.json"
    H.write_json_atomic(p, cfg)
    return p


def test_build_config_from_the_task4_record(tmp_path):
    cfg = H.load_config(_cfg(tmp_path))
    ts = cfg["tstar"]
    assert (ts["stage"], ts["iteration"], ts["sha256"][:8], ts["tag"]) == ("p3b", 25992, "03b6009a",
                                                                              "seed19_X08_p3b_A15pB")
    assert ts["distill_env"].endswith("F19/envs/p3b.distill.env") and ts["trained_csv"].startswith("stand,fwd")
    assert cfg["rod_rated"] == [0.0266, 0.0335] and cfg["spawn_z"] == pytest.approx(0.94)
    assert cfg["plant_env"]["KRABBY_LEG_GEOMETRY"] == "hw_2026_11_24"
    assert cfg["names"]["tdr"] == "F19_TDR_s19" and cfg["iters"]["tdr"] == 3000
    if (MAIN_F19 / "orchestrator.log").is_file():
        assert ts["orch_line"] == 30                      # the line rsd_launch recorded for F19 p3b
    with pytest.raises(H.ChainError):
        H.load_config(tmp_path / "missing.json")


CHAIN_PROBE = r"""
import json, sys
from pathlib import Path
EXP = Path(%r)
sys.path.insert(0, str(EXP / "2026-11-07_rod_speed_dr/scripts"))
import rsd_lib as L, rsd_launch as RL, rsd_train as TR
sw = L.sweep()
row = L.cell_rows(L.policy_for("TDR", "teacher", True), L.NOM["L090"], 1)[0]
out = {"TH": str(L.TH_PATH), "SR_TH": str(sw.SR.TH_PATH), "ROD": list(L.ROD_RATED), "N": L.N_CELLS, "TOP": L.TOP_CELL,
       "LEVELS": sorted(L.LEVEL_FILES), "RUN_DIR": str(L.RUN_DIR), "STAGE": L.TSTAR_STAGE, "SEL": L.sel_spec()["id"],
       "TP_OUT": str(L.TP_OUT), "RESULTS": str(L.RESULTS), "ENVS": str(L.ENVS), "ROWS_ENV": str(sw.C.ROWS["suite"]["env"]),
       "BASE_LEVEL": str(sw.C.BASE_LEVEL["L090"]), "notes": L.IMPLEMENTATION_NOTES[-3:], "TSTAR": str(L.TSTAR_CKPT),
       "expect_usd": L.expect_env(dict(row, env_file=str(EXP / "2026-10-16_task4_pipeline/F19/envs/p3b.env"),
                                       strip=[], level_file=None)).get("KRABBY_HEX_USD_PATH"),
       "P3B": [RL.P3B_TAG, RL.P3B_ORCH_LINE, str(RL.RESULTS)], "KNOWN": list(RL.KNOWN_CHECKPOINTS.values())}
try:
    TR.parse_args(["--arm", "dr", "--name", "X1", "--checkpoint", str(L.TSTAR_CKPT), "--env-file",
                   str(EXP / "2026-10-16_task4_pipeline/F19/envs/p3b.distill.env"), "--hwc-dry"])
    out["hwc_dry"] = "accepted"
except TR.Usage:
    out["hwc_dry"] = "refused"
print(json.dumps(out))
"""


@pytest.mark.parametrize("top", [135, 90, 180])
def test_rsd_chain_mode_repoints_and_follows_d13(tmp_path, top):
    p = _cfg(tmp_path, top=top)
    cfg = H.load_config(p)
    got = _py(CHAIN_PROBE % str(EXP), HWC_CONFIG=p)
    assert got["TH"] == got["SR_TH"] == str(H.THRESHOLDS)
    assert got["ROD"] == [0.0266, 0.0335] and got["STAGE"] == "p3b" and got["SEL"] == "sel"
    want_n = ["T00_nominal_L000_A", "T00_nominal_L090_A"] + ([] if top == 90 else [f"T00_nominal_L{top:03d}_A"])
    assert got["N"] == want_n and got["TOP"] == f"T00_nominal_L{top:03d}_A"
    assert got["LEVELS"] == sorted({"L000", "L090", f"L{top:03d}"})
    assert got["TP_OUT"] == cfg["out"]["rsd"] and got["RESULTS"] == cfg["results"]["rsd"]
    assert got["ENVS"] == cfg["envs"]["rsd"] and got["ROWS_ENV"] == cfg["tstar"]["env"]
    assert got["BASE_LEVEL"] == cfg["levels"]["90"]
    assert got["expect_usd"] is None                       # F19's env names plant A15+B: no hw USD added
    assert got["P3B"][0] == "seed19_X08_p3b_A15pB" and got["P3B"][2] == cfg["results"]["rsd"]
    assert got["KNOWN"][0]["counter"] == 27300 and got["KNOWN"][0]["tstar"] is True
    assert got["hwc_dry"] == "refused"                    # not a dry config


#: the F19 T* checkpoint rsd_train.py checks for (untracked, main checkout only; absent on CI)
_F19_TSTAR = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
                  "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt")


@pytest.mark.skipif(not _F19_TSTAR.is_file(), reason="the F19 T* checkpoint (main checkout) is absent")
def test_rsd_train_dry_flag_only_on_a_dry_config(tmp_path):
    got = _py(CHAIN_PROBE % str(EXP), HWC_CONFIG=_cfg(tmp_path, dry=True))
    assert got["hwc_dry"] == "accepted"


RT_PROBE = r"""
import json, sys
from pathlib import Path
EXP = Path(%r)
sys.path.insert(0, str(EXP / "2026-11-10_rough_terrain/scripts"))
import rt_machinery as M
out = {"M": [str(M.TDR_CK), M.TDR_SHA[:8], M.TDR_ITER, M.TDR_COUNTER, str(M.TDR_PARAMS), M.TRAIN_NAME, M.TRAIN_ITERS,
             M.TRAIN_SEED, M.SPAWN_Z_M, str(M.OUT), str(M.RESULTS), str(M.PIN_PATH), str(M.LOCK_PATH),
             str(M.RT_TRAIN_ENV), str(M.TDR_TRAIN_ENV)]}
sys.path.insert(0, str(EXP / "2026-11-10_rough_terrain/short_arm"))
import rt_short_train as RS
out["short"] = [str(RS.SCR), RS.NAME, RS.ITERS, RS.SEED]
out["refuse"] = RS.main(["--name", RS.NAME]) if M.TDR_SHA == "0" * 64 else None
print(json.dumps(out))
"""


def test_rt_machinery_chain_mode(tmp_path):
    p = _cfg(tmp_path)
    cfg = H.load_config(p)
    got = _py(RT_PROBE % str(EXP), HWC_CONFIG=p)
    assert got["M"][:3] == ["/UNBOUND/TDR/model_0.pt", "00000000", 0]
    assert got["M"][5:9] == ["F19_RT_s19", 1010, 19, pytest.approx(0.94)]
    assert got["M"][9:11] == [cfg["out"]["rt"], cfg["results"]["rt"]]
    assert got["M"][13] == str(Path(cfg["envs"]["rt"]) / "RT_train.env")
    assert got["short"] == [str(RT / "scripts"), "F19_RT_s19", 1010, 19]
    assert got["refuse"] == 2                              # no chain TDR recorded: refused before anything launches
    heads = {"tdr": {"ckpt": "/x/model_28991.pt", "sha256": "ab" * 32, "iter": 28991, "counter": 30450,
                     "run_dir": "/x"}}
    got = _py(RT_PROBE % str(EXP), HWC_CONFIG=_cfg(tmp_path / "h", heads=heads))
    assert got["M"][:5] == ["/x/model_28991.pt", "abababab", 28991, 30450, "/x/params"]


def test_rt_retention_rows_reproduce_the_record_on_the_record_files(tmp_path, monkeypatch):
    """hw_rt.retention_rows on F19's files + RSD's cell envs = rt_spec.RETENTION exactly (top 135); the top row follows
    T*'s ceiling (D13)."""
    import importlib.util  # noqa: PLC0415

    sys.path.insert(0, str(RT / "scripts"))
    spec = importlib.util.spec_from_file_location("rt_spec", str(RT / "scripts/rt_spec.py"))
    S = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("rt_spec", S)
    spec.loader.exec_module(S)
    import hw_rt  # noqa: PLC0415

    cfg = H.load_config(_cfg(tmp_path, pdir=T4 / "F19"))      # the worktree's F19 stage envs (the chain's live here)
    cfg["envs"]["rsd"] = str(RSD / "envs")
    assert hw_rt.retention_rows(cfg, S) == S.RETENTION
    cfg["top_kg"] = 90
    assert [r["id"] for r in hw_rt.retention_rows(cfg, S)] == [r["id"] for r in S.RETENTION
                                                                if r["id"] != "R_field_light_L135"]
    cfg["top_kg"] = 180
    r180 = next(r for r in hw_rt.retention_rows(cfg, S) if r["id"] == "R_field_light_L180")
    assert r180["level_file"].endswith("F19/envs/levels/L180.env")
    assert r180["env_file"].endswith("T00_nominal_L180_A__field_light.env")
    # a non-short config never composes cell envs (a full run's refarm wrote them; build_rows refuses a missing one)
    monkeypatch.setattr(S, "RETENTION", hw_rt.retention_rows(cfg, S))
    for c in (cfg, dict(cfg, dry=True, dry_mode=None)):
        assert hw_rt.short_dry_cell_envs({"cfg": c, "S": S}) == []


def test_select_screen_bands_default_is_the_arms():
    txt = (RT / "short_arm/select.py").read_text()
    assert 'SCREEN_BAND = "b2"\n' in txt and "SCREEN_BANDS = None\n" in txt
    assert "want = (SCREEN_BANDS or {}).get(k, SCREEN_BAND)" in txt


# ============================================================================== the queue (Build items 3 / 4)
def _ctx(p: Path, mp):
    mp.setenv(H.CONFIG_VAR, str(p))          # monkeypatched: never leaks into the other tests' imports
    import hw_queue as Q  # noqa: PLC0415

    return Q, Q.Ctx(p)


def test_queue_stage_order_and_the_dry_fallback_line(tmp_path, monkeypatch):
    Q, ctx = _ctx(_cfg(tmp_path), monkeypatch)
    names = [s for s, _f in Q.stage_list(ctx)]
    assert names[:7] == ["tstar_check", "envs", "rsd_pin", "refarm", "train_tdr", "g1_rows", "g1"]
    assert names.index("rt_freeze") < names.index("rt_train") < names.index("rt_screen") < names.index("rt_pick") \
        < names.index("rt_confirm") < names.index("distill") < names.index("selection") < names.index("student_rows")
    # SH warm-starts from the SN head and needs its gate: SN train / rows / read all come before SH train
    assert names.index("stand_refs") < names.index("stand_controls") < names.index("stand_rh_rows") \
        < names.index("stand_rh_table") < names.index("stand_sn_train") < names.index("stand_sn_rows") \
        < names.index("stand_sn_read") < names.index("stand_sh_train") < names.index("stand_sh_table") \
        < names.index("stand_sh_rows") < names.index("stand_sh_read")
    assert [n for n in names if n.startswith("stand_")] == [f"stand_{s}" for s in Q.STAND_STEPS]
    assert [s for s in H.STAGE_H if s.startswith("stand_")] == [f"stand_{s}" for s in Q.STAND_STEPS]
    assert not any(n.startswith("fallback_") for n in names) and names[-1] == "done"
    Q2, dctx = _ctx(_cfg(tmp_path / "d", dry=True), monkeypatch)
    H.write_json_atomic(dctx.res / "INJECT.json", Q2.DEFAULT_INJECT)
    dn = [s for s, _f in Q2.stage_list(dctx)]
    assert dn.index("fallback_distill") < dn.index("fallback_selection") < dn.index("fallback_stand_sn_train")
    assert dctx.injected("g1", "TCTL_DUE") and not dctx.injected("g1", "TCTL_DUE")     # once per (stage, kind)
    assert not ctx.injected("g1", "TCTL_DUE")                                         # never on an official config


def test_queue_stand_note_is_the_latest_invocations_whole_end_line(tmp_path, monkeypatch):
    """H19_sd S5_stand_sh_read (2026-11-28): the SH END note listed its HALT lines (4473 chars), the queue read a
    3000-char tail, missed the line's start and stopped on "rc=4" instead of the PLAN's accept-chance."""
    Q, ctx = _ctx(_cfg(tmp_path), monkeypatch)
    log = ctx.out / "stages" / "stand_sh_read.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    long = "P2ST sh_read END rc=4 SH gate HALT; not covered: " + repr([f"stand.D2.K1.line {i}" for i in range(300)])
    assert len(long) > 5000
    log.write_text(f"### t0 earlier\nP2ST sh_read END rc=0 SH gate PASS\n### t1 latest\nGATE sh HALT\n{long}\n")
    note = ctx.last_line("stand_sh_read", "P2ST sh_read END")
    assert note == long and H.decide_stand(4, note)["action"] == "accept_chance"
    with open(log, "a") as fh:                                # a later invocation with no END: never an earlier one's
        fh.write("### t2 crashed\nTraceback (most recent call last):\n")
    assert ctx.last_line("stand_sh_read", "P2ST sh_read END") is None
    assert ctx.last_line("stand_never_ran", "P2ST x END") is None


def test_queue_holds_on_a_stop_and_resumes_only_on_the_parents_ack(tmp_path, monkeypatch):
    p = _cfg(tmp_path, top=45)                               # T* stable below 90 kg: D13 stops before TDR
    Q, ctx = _ctx(p, monkeypatch)
    assert Q.cmd_run(ctx, None, [], None) == 4
    st = json.loads((ctx.res / "queue_state.json").read_text())
    assert st["stop"]["stage"] == "tstar_check" and "D13" in st["stop"]["why"]
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert [d["action"] for d in dec] == ["stop"] and dec[0]["stage"] == "tstar_check"
    assert "tstar_check: stop" in (ctx.res / "notify.jsonl").read_text()
    _, ctx2 = _ctx(p, monkeypatch)
    assert Q.cmd_run(ctx2, None, [], None) == 4                                # held: no ack
    assert Q.cmd_run(ctx2, "WRONG", [], None) == 4
    _, ctx3 = _ctx(p, monkeypatch)
    assert Q.cmd_run(ctx3, st["stop"]["id"], ["tstar_check=proceed"], "tstar_check") == 0
    st = json.loads((ctx.res / "queue_state.json").read_text())
    assert st["stop"] is None and "tstar_check" in st["done"]
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert dec[-1]["action"] == "proceed" and dec[-1]["by"] == "parent" and dec[-1]["overridden"]


def test_queue_control_tctl_runs_only_while_held_at_g1_and_records_no_decision(tmp_path, monkeypatch):
    """H19 S1_g1 (2026-11-28): G1 FAIL-REGRESSION with DR null never calls TCTL due. ``control tctl`` runs the arm
    (st_tctl) as evidence while the stop is held: no decision, the stop unchanged, refused anywhere but a g1 hold."""
    p = _cfg(tmp_path)
    Q, ctx = _ctx(p, monkeypatch)
    calls = []
    monkeypatch.setattr(Q, "wait_idle", lambda c, s: calls.append(("idle", s)))
    monkeypatch.setattr(Q, "st_tctl", lambda c: calls.append(("tctl",)))
    assert Q.cmd_control(ctx, "tctl") == 2 and calls == []                    # not held: refused
    stop = {"id": "S1_g1", "stage": "g1", "why": "G1 FAIL-REGRESSION", "at": "t"}
    ctx.state["stop"] = dict(stop, stage="rt_freeze", id="S1_rt_freeze")
    assert Q.cmd_control(ctx, "tctl") == 2 and calls == []                    # held elsewhere: refused
    ctx.state["stop"] = stop
    ctx.save()
    assert Q.cmd_control(ctx, "tctl") == 0 and calls == [("idle", "tctl"), ("tctl",)]
    st = json.loads((ctx.res / "queue_state.json").read_text())
    assert st["stop"] == stop and st["events"][-1]["control"] == "tctl" and st["events"][-1]["held"] == "S1_g1"
    assert not (ctx.res / "decisions.json").exists()
    log = (ctx.out / "queue.log").read_text()
    assert "HWQ CONTROL tctl while held at S1_g1" in log and "HWQ CONTROL_END tctl" in log
    assert "HWQ STOP" not in log and "HWQ END" not in log                    # the waiter's sentinels: untouched

    def boom(c):
        raise Q.Hold("tctl", "rsd_train H19_TCTL_s19 rc=1")
    monkeypatch.setattr(Q, "st_tctl", boom)
    assert Q.cmd_control(ctx, "tctl") == 4
    assert json.loads((ctx.res / "queue_state.json").read_text())["stop"] == stop
    assert "HWQ CONTROL_FAIL tctl tctl: rsd_train" in (ctx.out / "queue.log").read_text()
    txt = (C / "scripts/hw_queue_launch.sh").read_text()
    assert '[ "${1:-}" = "control" ] && { CMD=control; shift; }' in txt and '"$HERE/hw_queue.py" "$CMD" "$@"' in txt


def test_queue_g1_feed_rt_over_a_stop_stays_disclosed(tmp_path, monkeypatch):
    """The parent's ``--resolve g1=feed_rt`` over a G1 FAIL-REGRESSION stop: decide_g1's stop carries no disclose
    flag, the state's G1 record must still say disclosed."""
    p = _cfg(tmp_path)
    Q, ctx = _ctx(p, monkeypatch)
    monkeypatch.setattr(Q, "_read_g1", lambda c, t: {"verdict": "FAIL-REGRESSION", "R": {"verdict": "FAIL"},
                                                     "N_pooled": {}, "notes": ["R fails"]})
    monkeypatch.setattr(H, "decide_g1", lambda g1, tctl_ran: {"action": "stop", "why": "G1 FAIL-REGRESSION"})
    ctx.state["overrides"] = {"g1": "feed_rt"}
    Q.st_g1(ctx)
    assert ctx.state["g1"] == {"verdict": "FAIL-REGRESSION", "disclose": True}
    dec = json.loads((ctx.res / "decisions.json").read_text())["decisions"]
    assert dec[-1]["action"] == "feed_rt" and dec[-1]["by"] == "parent" and dec[-1]["overridden"]


_MAIN_RUNS = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher")


@pytest.mark.skipif(not (_MAIN_RUNS / "2026-11-10_23-43-01_RT_s19").is_dir(), reason="the record's run dirs are absent")
def test_dry_checker_knob_reads_on_the_recorded_runs():
    """hw_dry_check's realized-knob read (params/env.yaml vs the env file) on the record: TDR / TCTL / RT_s19 read
    clean against their own env files and a cross pairing is caught."""
    import hw_dry_check as D  # noqa: PLC0415

    tctl = sorted(_MAIN_RUNS.glob("*_RSD_TCTL_s19"))[-1]
    for rd, env in ((_MAIN_RUNS / "2026-11-07_19-49-46_RSD_TDR_s19", RSD / "envs/RSD_TDR_s19.train.env"),
                    (tctl, RSD / "envs/RSD_TCTL_s19.train.env"),
                    (_MAIN_RUNS / "2026-11-10_23-43-01_RT_s19", RT / "envs/RT_train.env")):
        assert D.knob_problems(D.flat_env(rd), D.env_kv(env)) == [], rd.name
    bad = D.knob_problems(D.flat_env(_MAIN_RUNS / "2026-11-10_23-43-01_RT_s19"),
                          D.env_kv(RSD / "envs/RSD_TDR_s19.train.env"))
    assert any("rod_speed_dr" in b for b in bad) and any("site terrain" in b for b in bad)


def test_rsd_train_pf4_accepts_only_the_plants_own_expansion():
    txt = (RSD / "scripts/rsd_train.py").read_text()
    assert "if k not in want and krabby.get(k) == v and k != \"KRABBY_HEX_USD_PATH\":" in txt
    assert "if RL.HWC is not None:" in txt


def test_student_n_class_handling():
    """P2.md Class handling: pooled = the per-key mean over launches (n unchanged); a relaunch-window miss relaunches."""
    import hw_p2 as P  # noqa: PLC0415

    a, b = P._pool([({(9, 0): 1.0, (9, 1): 0.0}, {(9, 0): 1.0, (9, 1): 1.0}),
                    ({(9, 0): 0.0, (9, 1): 0.0}, {(9, 0): 1.0, (9, 1): 0.0})])
    assert a == {(9, 0): 0.5, (9, 1): 0.0} and b == {(9, 0): 1.0, (9, 1): 0.5}
    assert P.DOUBLE_LAUNCH == ("field_light_x07_L090",) and P.RELAUNCH_WINDOW == {"field_hard": 0.04,
                                                                                 "field_light_L000": 0.04}
    assert H.decide_student_n({"verdict": "RELAUNCH-DUE", "relaunch_due": ["field_hard"]})["action"] == "relaunch"


def test_stand_gate_z1_floor_clause_resolves_only_the_disclosed_floor_term(tmp_path):
    """H19's SN / SH HALTs (2026-11-29): v1.2's G3 "max(1, Z1's count)" line had no clause in sn_calib's hw1124 output
    (written under its floor-term key) and failed as missing. The alias resolves that line only, per env seed, and only
    on a calib doc that discloses D8's floor term."""
    import hw_p2_stand as S  # noqa: PLC0415

    def clauses(es_vals):
        return {"G3": {"clauses": {
            **{f"walkstop stand falls (count) es{s} <= 1 (Z1 floor term, hw1124 D8)":
               {"value": v, "line": 1, "ok": v <= 1, "state": "eval"} for s, v in es_vals.items()},
            "walkstop exit-handover falls within 2 s es1 <= max(1, R's)": {"value": 0, "line": 1, "ok": True}}}}
    disc = {"floor_terms": {"G3 walkstop stand falls (count)": "<= 1 (was max(1, Z1's count))"}}
    sn = tmp_path / "sn_calib.json"
    sn.write_text(json.dumps({"hw1124_controls": disc, "rows": {"SN_X": {"gates": clauses({1: 0, 2: 2})}}}))
    k5 = tmp_path / "sh_k5_calib.json"
    k5.write_text(json.dumps({"hw1124_controls": disc, "rows": {"SH_Xz": {"gates": clauses({1: 0, 2: 0})}}}))
    leg = tmp_path / "legacy_calib.json"
    leg.write_text(json.dumps({"rows": {"SN_X": {"gates": clauses({1: 0, 2: 0})}}}))
    cl = lambda s: f"walkstop stand falls (count) es{s} <= max(1, Z1's count)"  # noqa: E731
    d1 = lambda s: {"id": f"stand.D1.G3.{cl(s)}", "gate": "G3", "clause": cl(s)}  # noqa: E731
    rec = {"calib": str(sn), "name": "SN_X"}
    c, alias = S.z1_floor_clause(d1(1), rec)
    assert alias == "walkstop stand falls (count) es1 <= 1 (Z1 floor term, hw1124 D8)" and c["value"] == 0 and c["ok"]
    c, alias = S.z1_floor_clause(d1(2), rec)
    assert alias.startswith("walkstop stand falls (count) es2 <= 1") and c["value"] == 2 and c["ok"] is False
    # the SH gate's K5 lines read the K5 calib's "<name>z" row (pipeline.stand_gate passes gate "G3" after the split)
    k5ln = {"id": f"stand.D2.K5.G3.{cl(1)}", "gate": "G3", "clause": cl(1)}
    c, alias = S.z1_floor_clause(k5ln, {"k5_calib": str(k5), "name": "SH_X", "calib": str(sn)})
    assert alias.endswith("(Z1 floor term, hw1124 D8)") and c["value"] == 0
    # never: a legacy doc (no D8 disclosure), another clause, another gate, a non-K5 D2 line, a missing doc
    assert S.z1_floor_clause(d1(1), {"calib": str(leg), "name": "SN_X"}) == (None, None)
    other = "walkstop exit-handover falls within 2 s es1 <= max(1, R's)"
    assert S.z1_floor_clause({"id": "stand.D1.G3.x", "gate": "G3", "clause": other}, rec) == (None, None)
    assert S.z1_floor_clause({**d1(1), "gate": "G2"}, rec) == (None, None)
    assert S.z1_floor_clause({**k5ln, "id": f"stand.D2.G3.{cl(1)}"}, {"calib": str(sn), "name": "SN_X"}) == (None, None)
    assert S.z1_floor_clause(d1(1), {"calib": str(tmp_path / "none.json"), "name": "SN_X"}) == (None, None)
    assert S.z1_floor_clause(d1(1), {"calib": str(sn), "name": "OTHER"}) == (None, None)
