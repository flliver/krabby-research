#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 4 / Shape row 5: ONE stand step of the chain -- P2's ``p2_stand.py`` (= RSD's
STAND_REPAIR recipe: SN 4000 its, SH 5000 its warm-started, deadband 0.25, trim branch, the re-anchor rules) with the
walker swapped to the chain's teacher, re-pointed by attribute after import (p2_stand's own ``configure`` pattern).

    HWC_CONFIG=... HWC_LINE=main|tdr  python -I -B hw_p2_stand.py STEP

STEP: preflight refs controls sn_train sn_rows sn_read sh_train sh_table sh_rows rh_rows rh_table sh_read.

RE-POINTED: p2_stand's walker (C1_CK / C1_SHA -> heads.teacher, or heads.tdr on the ``tdr`` line), its row names
(``REFS_HW_<sha8>``, ``SN_HW_<sha8>_sn_s19``, ``SH_HW_<sha8>_sh_s19`` (+ ``z``), ``SH_RH_HW_<sha8>``), its records
(results/<run>/stand/<line>), logs and every row / run / table root (outputs/omni_plan/hw1124_<run>/stand: no legacy
slot is read as a control: the readers find THIS run's control rows there), the build pin (the chain's RT pin), the
REFS env stamp (T*'s own driver suite@1 stamp of this run), the walker's 0-kg suite slots (its R_suite es1 / es2 rows
of the RT stage), the stand recipe (Task 4's pipeline.yaml sn / sh stages, DAgger seed 19) and, in a dry config only,
the 20-iteration stand-ins and the INJECT.json HALT.

``controls`` (new; PLAN Shape row 5): the stand controls beside the teacher on this plant -- HOLD (the zero-action
hold at the latched stand slot) and R run as R_h at the settled height (the r_h controller, zero command) on the nine
stand rows; ``rh_table`` the R_h table test beside the teacher (K3's R_h role).

THE READERS ON THIS PLANT (integration, 2026-11-26): every child launched with the walker env (rows, trainers, sn_calib
/ sh_read) gets ``SN_CONTROL_NAMES`` = {HOLD: HOLD_HW_<sha8>, R: RH0_HW_<sha8>, R_SN: RH0_HW_<sha8>} -- sn_calib's HOLD /
R roles (and sh_read's K5 R_h) read the chain's own control rows; on A15+B_hw1124 sn_calib reads R under its ``rh0``
validity kind and drops Z1 (floor term) / Z2d / ST2M / C0R, sh_read drops the A-mask and legacy-stamp controls (D8) --
and ``P2_GUARD_REF`` = REFS_HW_<sha8> (the code-state guard's anchor: this run's REFS(teacher) suite@1 stamp, not the
S1-era REFH_S1_s18; the HOLD / R control rows run with P2_REANCHOR=0, so the guard COMPARES against it). sh_read's spec
(pipeline.sh_read_spec, ``rh=``) has ONE control role on this plant: R_h = the lazy R_h rows beside the teacher
(SH_RH_HW_<sha8>, run up front by rh_rows) + this run's R_h table test (``rh_table.json``; its plant must be the run's).

SHORT DRY (CHARTER D16, ``dry_mode: short``): every stand row list (REFS, the controls, SN / SH / K5 / lazy R_h rows)
keeps the first row of each row family (rsd_stand.scen_rows re-pointed); the table tests run whole.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402

P2_DIR = H.RT_CAMP / "p2"
STEPS_EXTRA = ("controls", "rh_table")
CONTROL_NAMES = {"HOLD": "HOLD_HW_{sha8}", "R": "RH0_HW_{sha8}", "R_h_table": "RHT_HW_{sha8}"}


def setup():
    cfg = H.load_config(required=True)
    line = os.environ.get("HWC_LINE", "main")
    heads = cfg.get("heads") or {}
    walker = heads.get("teacher" if line == "main" else "tdr")
    if not walker:
        raise H.ChainError(f"no walker head for line {line}")
    for k in ("RT_TP_OUT", "RSD_TP_OUT", "RSD_RESULTS"):
        os.environ.pop(k, None)                  # p2_stand / p2_step3 refuse a caller value other than their own
    sys.path.insert(0, str(P2_DIR))
    import p2_stand as PS  # noqa: PLC0415

    R, L, M, S3 = PS.R, PS.L, PS.M, PS.S3
    sha = walker["sha256"]
    tag = f"HW_{sha[:8]}"
    stand_out = Path(cfg["out"]["stand"]) / line
    res = Path(cfg["results"]["stand"]) / line
    # ---- roots: rows, runs, tables, records, logs (no legacy slot)
    PS.P2_OUT, PS.RESULTS_P2 = stand_out, res
    R.P2_OUT, R.LROUT = stand_out / "phase2", stand_out / "phase2" / "lr"
    R.SN_OUT, R.SH_OUT = stand_out / "stand_network", stand_out / "stand_height"
    L.TP_OUT, L.RESULTS = stand_out, res
    PS.QUEUE_STOP = stand_out / "STOP_QUEUE"
    PS.STOP_FILES = (PS.QUEUE_STOP, res / "STOP_QUEUE", Path(cfg["results"]["root"]) / "STOP_QUEUE")
    PS.LAUNCHER_STOP_FILES = tuple(p / "STOP_QUEUE" for p in (R.P2_OUT, R.SN_OUT, R.SH_OUT))
    # ---- the build pin: the chain's RT pin (rt_pin_v1, the stage-1 build)
    S3.P2_PIN = M.PIN_PATH
    S3._CALLER_RT_TP_OUT = None
    # ---- the walker
    PS.C1_CK, PS.C1_SHA = Path(walker["ckpt"]), sha
    PS.C1_ITER = walker.get("iter")
    PS.C1_SUITE_SLOTS = {int(es): Path(p) for es, p in (walker.get("suite_slots") or {}).items()}
    PS.TAG = tag
    PS.REFS, PS.SN, PS.SH = f"REFS_{tag}", f"SN_{tag}_sn_s19", f"SH_{tag}_sh_s19"
    PS.SHZ, PS.RH = PS.SH + "z", f"SH_RH_{tag}"
    PS.NAMES = (PS.REFS, PS.SN, PS.SH, PS.SHZ, PS.RH)
    PS.GATE_RUN_LABEL = (f"hw1124 {cfg['run']} {line}: Task 4's sn / sh recipe beside {sha[:8]} "
                         f"({Path(walker['ckpt']).name}) on {cfg['plant']}")
    drv = sorted(p for p in Path(cfg["tstar"]["driver_suite_root"]).glob("*") if (p / "run_meta.json").is_file())
    R.TSTAR_DRIVER = drv[-1] if drv else Path(cfg["tstar"]["driver_suite_root"]) / "MISSING"
    R.TSTAR_CKPT, R.TSTAR_SHA = Path(cfg["tstar"]["ckpt"]), cfg["tstar"]["sha256"]
    # ---- the recipe: Task 4's sn / sh stages (the chain's spec ends at T*), DAgger seed 19
    R._SPEC = R.pp().Spec(H.T4 / "pipeline.yaml")
    # ... gated on this chain's thresholds FILE (the hw1124 amendment of v1.2, PLAN Fixed inputs; rsd_stand.thresholds()
    # refuses any file but rsd_lib.TH_PATH). Same v1.2 label as the chain's pipeline.yaml; pipeline.py re-read's pattern.
    R._SPEC.d["thresholds"] = dict(R._SPEC.d["thresholds"], file=str(Path(cfg["thresholds"]).resolve()))
    R.RUN = "F19"
    # ---- P1r's thresholds check on that file: RSD's gates were read on v1.2 itself, so "RSD's sha is this file's"
    # becomes "RSD's gates carry v1.2's sha AND this file is v1.2 but for the D9 amendment, on no stand line"
    _rsd_gate_replay = PS.rsd_gate_replay

    def rsd_gate_replay(rep: dict) -> None:
        _rsd_gate_replay(rep)
        rec = stand_thresholds_match(Path(cfg["thresholds"]), H.T4 / "thresholds_v1_2.json", PS.RSD_STAND / "gates")
        rep["P1r"]["thresholds_sha_eq_rsd"] = rec["ok"]
        rep["P1r"]["hw_thresholds"] = rec
    PS.rsd_gate_replay = rsd_gate_replay
    # ---- the readers' control names + the code-state guard anchor (this run's own hw stamps; module docstring)
    PS.HW_CONTROL_NAMES = control_names(sha[:8])
    PS.HW_GUARD_REF = PS.REFS
    _walker_env = R.walker_env

    def walker_env() -> dict:
        return {**_walker_env(), "SN_CONTROL_NAMES": json.dumps(PS.HW_CONTROL_NAMES, sort_keys=True),
                "P2_GUARD_REF": PS.HW_GUARD_REF}
    R.walker_env = walker_env
    pipe = R.pp()
    _sh_read_spec = pipe.sh_read_spec

    def sh_read_spec(spec_, st, name, table_dir, refs, **_kw):
        return _sh_read_spec(spec_, st, name, table_dir, refs, rh=rh_role(cfg, PS))
    pipe.sh_read_spec = sh_read_spec
    # ---- the short post-T* dry: one row per row family in every stand row list (D16)
    if H.short_dry(cfg):
        _scen_rows = R.scen_rows

        def scen_rows(keys):
            return H.one_per_family(_scen_rows(keys), key=lambda r: r[2])
        R.scen_rows = scen_rows
        PS.REFS_ROWS_N = len(scen_rows(R.spec().stage("sn")["refs_rows"]))
    if cfg.get("dry"):
        sp, orig = R._SPEC, R._SPEC.iters
        sp.iters = lambda run, sid: int(cfg["iters"][sid]) if sid in ("sn", "sh") else orig(run, sid)
        PS.SN_ITERS, PS.SH_ITERS = str(cfg["iters"]["sn"]), str(cfg["iters"]["sh"])
        inj = H.read_json(Path(cfg["results"]["root"]) / "INJECT.json") or {}
        PS.INJECT = {k: v for k, v in (inj.get("stand") or {}).items()}
    PS.configure(res, stand_out / "logs")
    return cfg, line, walker, PS


STAND_STAGES = ("D1 (SN)", "D2 (SH)")
D9_AMENDED = tuple(f"p3a.stable90.h_meas.{f}.es{e}" for f in ("suite", "field_light") for e in (1, 2))


def stand_thresholds_match(chain: Path, v12: Path, rsd_gates: Path) -> dict:
    """The chain's thresholds file against Task 4's v1.2: equal but for the ``amendment`` record and the four D9
    p3a.stable90.h_meas ``line`` values (+ their ``line_amended_from``), none a D1 / D2 line (pipeline.stand_gate reads
    only those, the watch ids and ``recommended``); and RSD's SN / SH gate records carry v1.2's sha (so P1r replays RSD
    on what it read). Lines compare by position: ids repeat across stages (505 lines, 308 ids in v1.2)."""
    a, b = json.loads(v12.read_text()), json.loads(chain.read_text())
    top = sorted(k for k in set(a) | set(b) if k != "lines" and a.get(k) != b.get(k))
    la, lb = a.get("lines") or [], b.get("lines") or []
    pos = [i for i in range(max(len(la), len(lb))) if i >= len(la) or i >= len(lb) or la[i] != lb[i]]
    lines = sorted((la[i] if i < len(la) else lb[i]).get("id") for i in pos)
    fields = sorted({f for i in pos if i < len(la) and i < len(lb) for f in set(la[i]) | set(lb[i])
                     if la[i].get(f) != lb[i].get(f)})
    stand_hit = sorted((la[i] if i < len(la) else lb[i]).get("id") for i in pos
                       if any(x[i].get("stage") in STAND_STAGES for x in (la, lb) if i < len(x)))
    sha = H.sha256_file(v12)
    rsd = {s: ((H.read_json(rsd_gates / f"{s}.json") or {}).get("thresholds") or {}).get("sha256") for s in ("sn", "sh")}
    ok = (top == ["amendment"] and len(la) == len(lb) and lines == sorted(D9_AMENDED)
          and fields == ["line", "line_amended_from"] and not stand_hit and rsd["sn"] == rsd["sh"] == sha)
    return {"ok": ok, "chain": chain.name, "v1_2_sha256": sha, "rsd_gate_sha256": rsd, "top_level_diff": top,
            "lines_diff": lines, "fields_diff": fields, "stand_lines_diff": stand_hit}


def control_names(sha8: str) -> dict:
    """sn_calib's SN_CONTROL_NAMES on this plant: HOLD and R (as R_h at the settled height) beside the walker; R_SN =
    the same R rows (they carry field_hard es1-4 themselves; merge_r takes them whole)."""
    r = CONTROL_NAMES["R"].format(sha8=sha8)
    return {"HOLD": CONTROL_NAMES["HOLD"].format(sha8=sha8), "R": r, "R_SN": r}


def rh_role(cfg, PS) -> dict:
    """pipeline.sh_read_spec's ``rh``: the lazy R_h rows beside the walker + this run's R_h table test record."""
    rec = PS.L.read_json(PS.STAND / "rh_table.json") or {}
    if not rec.get("dir") or not Path(rec["dir"]).is_dir():
        raise PS.R.Infra(f"no R_h table test recorded at {PS.STAND / 'rh_table.json'} (run step rh_table first)")
    return {"name": PS.RH, "table_dir": rec["dir"], "plant": cfg["plant"], "table_plant": rec.get("plant")}


def step_controls(cfg, walker, PS) -> str:
    """HOLD + R (as R_h at the settled height) on the nine stand rows beside the teacher (PLAN Shape row 5)."""
    R, L = PS.R, PS.L
    sha8 = walker["sha256"][:8]
    rows = R.scen_rows(R.spec().stage("sn")["stand_rows"])
    todo_r = [f"{sc}@{es}" for sc, es, _ in rows if not R.complete_stamp(CONTROL_NAMES["R"].format(sha8=sha8), sc, es)]
    if todo_r:
        PS.guard("R as R_h at the settled height")
        rc = R.run(["bash", R.SH_SCRIPTS / "sh_eval_rows.sh", CONTROL_NAMES["R"].format(sha8=sha8), "r_h", "zero",
                    "armed", "-", "-", *todo_r], R.child_env({**R.walker_env(), "P2_OUT": R.P2_OUT,
                                                              "P2_REANCHOR": "0"}),
                   PS.LOGS / "controls.R.log", f"R as R_h beside {sha8} {todo_r}")
        if rc != 0:
            raise R.Infra(f"R control rc={rc}")
    p2 = R.P2_SCRIPTS
    hold = CONTROL_NAMES["HOLD"].format(sha8=sha8)
    for sc, es, fam in rows:
        if R.complete_stamp(hold, sc, es):
            continue
        PS.guard(f"HOLD {sc}@{es}")
        env = R.child_env({"P2_REANCHOR": "0", "P2_GUARD_REF": PS.HW_GUARD_REF, "P2_OUT": R.P2_OUT,
                           "P2_EVAL": str(p2 / "p2r_mode_eval_crab_hex_gait.py"), "EVAL_EXTRA_ARGS": "--p2r-mode hold",
                           "P2_ENV_EXTRA": "KRABBY_OMNI_STAND_OBS=0"})
        rc = R.run(["bash", R.RUN_ARM, "--row-eval", hold, Path(walker["ckpt"]), R.TSTAR_DRIVER, R.spec().manifest(fam),
                    sc, es], env, PS.LOGS / "controls.HOLD.log", f"HOLD beside {sha8} {sc}@{es}")
        if rc != 0 or not R.complete_stamp(hold, sc, es):
            raise R.Infra(f"HOLD {sc}@{es} rc={rc}")
    L.write_json(PS.STAND / "controls.json", {"HOLD": hold, "R": CONTROL_NAMES["R"].format(sha8=sha8),
                                              "rows": [f"{sc}@{es}" for sc, es, _ in rows], "walker": walker,
                                              "sn_control_names": PS.HW_CONTROL_NAMES,
                                              "guard_ref": PS.HW_GUARD_REF, "plant": cfg["plant"],
                                              "written_at": L.now()})
    return f"controls HOLD / R beside {sha8}: {len(rows)} rows each"


def step_rh_table(cfg, walker, PS) -> str:
    """The R_h table test beside the teacher on this plant (K3's R_h role; AUDIT 'Left for implementation' 1)."""
    R, L = PS.R, PS.L
    rec = PS.STAND / "rh_table.json"
    r = L.read_json(rec)
    if r and Path(r["dir"]).is_dir():
        return f"R_h table recorded (skipped): {r['dir']}"
    out = PS.LOGS / "rh_table"
    PS.guard("R_h table test")
    import time  # noqa: PLC0415

    t0 = time.time()
    rc = R.run(["bash", R.SH_SCRIPTS / "sh_table_test.sh", "--wait-idle", "--foreground", "--controllers", "r_h",
                "--label", CONTROL_NAMES["R_h_table"].format(sha8=walker["sha256"][:8])],
               R.child_env({**R.walker_env(), "SH_TABLE_OUT": out}), PS.LOGS / "rh_table.log", "R_h table test")
    latest = out / "LATEST"
    tdir = (out / latest.read_text().strip()) if latest.is_file() else None
    if rc != 0 or tdir is None or not tdir.is_dir() or tdir.stat().st_mtime < t0 - 1:
        raise R.Infra(f"sh_table_test.sh (r_h) rc={rc}; LATEST -> {tdir}")
    L.write_json(rec, {"dir": str(tdir), "plant": cfg["plant"], "walker": walker, "recorded_at": L.now()})
    return f"R_h table {tdir.name}"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    step = argv[0] if argv else ""
    try:
        cfg, line, walker, PS = setup()
    except Exception as e:  # noqa: BLE001
        print(f"P2ST {step} END rc=1 setup failed: {type(e).__name__}: {e}", flush=True)
        return 1
    try:
        if step in STEPS_EXTRA:
            note = {"controls": step_controls, "rh_table": step_rh_table}[step](cfg, walker, PS)
        elif step in PS.STEPS:
            note = PS.STEPS[step]() or ""
        else:
            print(f"P2ST {step} END rc=2 unknown step", flush=True)
            return 2
    except PS.L.Stop as s:
        print(f"P2ST {step} END rc=4 {s.why}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        print(f"P2ST {step} END rc=1 {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"P2ST {step} END rc=0 {note}", flush=True)
    print(json.dumps({"step": step, "line": line, "walker": walker.get("sha256", "")[:12]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
