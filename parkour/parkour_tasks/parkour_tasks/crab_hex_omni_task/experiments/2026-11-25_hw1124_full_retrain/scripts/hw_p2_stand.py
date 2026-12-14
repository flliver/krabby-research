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
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402

P2_DIR = H.RT_CAMP / "p2"
STEPS_EXTRA = ("controls", "rh_table", "zs_rows", "zs_read")
CONTROL_NAMES = {"HOLD": "HOLD_HW_{sha8}", "R": "RH0_HW_{sha8}", "R_h_table": "RHT_HW_{sha8}"}


def setup():
    cfg = H.load_config(required=True)
    line = os.environ.get("HWC_LINE", "main")
    heads = cfg.get("heads") or {}
    walker = heads.get("teacher" if line == "main" else "tdr")
    if not walker:
        raise H.ChainError(f"no walker head for line {line}")
    if line == "tdr" and not walker.get("suite_slots"):
        # the dry's TDR fallback line walks heads.tdr, whose record has no slots: TDR's own 0-kg suite rows of the RT
        # stage, as hw_queue._teacher gives a TDR teacher (the real fallback sets heads.teacher = TDR on main)
        walker = dict(walker, suite_slots=H.suite_slots(cfg, walker["sha256"], H.SUITE_PREFIX["tdr"]))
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
    # ---- a gate HALT the chain accepted (PLAN Rules: SN / SH HALT after the re-anchor rules -> accept-chance, the run
    # continues with that head): rsd_stand.gate_ok (step_sh_train's SN check) passes it on the recorded gate bytes only
    _gate_ok = R.gate_ok

    def gate_ok(sid: str) -> dict:
        gp = R.STAND / "gates" / f"{sid}.json"
        g = R.need(gp, f"the {sid} gate")
        acc = chain_accepted(cfg, line, sid, gp)
        if g.get("verdict") == "HALT" and acc:
            print(f"P2ST the {sid} gate HALT: accepted by the chain (decision {acc.get('n')}, accept-chance)", flush=True)
            return g
        return _gate_ok(sid)
    R.gate_ok = gate_ok
    # ---- the pre-flight on this chain (hw_preflight): P4 + the thresholds-file check here, the F19 / RSD record
    # replays in p2_stand's own legacy context; a recorded pre-flight is fresh only for these hw_p2_stand.py bytes too
    PS.preflight = lambda jobs=None, readers=True: hw_preflight(cfg, PS, jobs, readers)
    _fresh = PS.preflight_fresh

    def preflight_fresh(pre: dict | None = None) -> bool:
        pre = pre if pre is not None else (PS.L.read_json(PS.STAND / "preflight.json") or {})
        return _fresh(pre) and pre.get("hw_p2_stand_sha256") == H.sha256_file(Path(__file__))
    PS.preflight_fresh = preflight_fresh
    # ---- the readers' control names + the code-state guard anchor (this run's own hw stamps; module docstring)
    PS.HW_CONTROL_NAMES = control_names(sha[:8])
    PS.HW_GUARD_REF = PS.REFS
    _walker_env = R.walker_env

    def walker_env() -> dict:
        return {**_walker_env(), "SN_CONTROL_NAMES": json.dumps(PS.HW_CONTROL_NAMES, sort_keys=True),
                "P2_GUARD_REF": PS.HW_GUARD_REF}
    R.walker_env = walker_env
    pipe = R.pp()
    # ---- D8's Z1 floor term at the gate (a reader-key fix, CHARTER 2026-11-29): on this plant sn_calib writes the G3
    # stand-falls clause under its floor-term key, while the thresholds lines keep v1.2's "max(1, Z1's count)" text, so
    # pipeline.stand_gate found no clause and failed the line as missing. A missing clause of that one shape resolves
    # to the floor-term clause of the same row and env seed, only where the calib doc discloses the floor term.
    _stand_clause = pipe.stand_clause

    def stand_clause(ln, c, rec, **kw):
        if c is None:
            fc, alias = z1_floor_clause(ln, rec)
            if fc is not None:
                return {**_stand_clause(ln, fc, rec, **kw), "clause_alias": alias,
                        "line_rule": "Z1 floor term (CHARTER D8: no Z1 on A15+B_hw1124)"}
        return _stand_clause(ln, c, rec, **kw)
    pipe.stand_clause = stand_clause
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
        # P4's walker 0-kg suite checks: RT's R_suite row ran es1 only (one per family), so es2's slot is absent
        _driver_checks = PS.driver_checks

        def driver_checks() -> dict:
            st = {s: PS.c1_suite_stamp(s) for s in (1, 2)}
            return {**_driver_checks(), **short_dry_suite_checks(st, R.env_vars(R.TSTAR_DRIVER), R.env_vars,
                                                                 lambda v: L.read_json(v / "run_meta.json"))}
        PS.driver_checks = driver_checks
    if cfg.get("dry"):
        sp, orig = R._SPEC, R._SPEC.iters
        sp.iters = lambda run, sid: int(cfg["iters"][sid]) if sid in ("sn", "sh") else orig(run, sid)
        PS.SN_ITERS, PS.SH_ITERS = str(cfg["iters"]["sn"]), str(cfg["iters"]["sh"])
        inj = H.read_json(Path(cfg["results"]["root"]) / "INJECT.json") or {}
        PS.INJECT = {k: v for k, v in (inj.get("stand") or {}).items()}
    PS.configure(res, stand_out / "logs")
    return cfg, line, walker, PS


Z1_LEGACY = re.compile(r"^walkstop stand falls \(count\) es(\d+) <= max\(1, Z1's count\)$")
Z1_FLOOR_KEY = "G3 walkstop stand falls (count)"


def z1_floor_clause(ln: dict, rec: dict) -> tuple[dict | None, str | None]:
    """The floor-term clause standing in for v1.2's ``walkstop stand falls (count) es<s> <= max(1, Z1's count)`` line:
    the SN gate's D1 lines read ``rec['calib']`` row ``rec['name']``, the SH gate's K5 lines ``rec['k5_calib']`` row
    ``<name>z`` (pipeline.stand_gate's own row choice); the doc must disclose D8's floor term. Else (None, None)."""
    m = Z1_LEGACY.match(str(ln.get("clause") or ""))
    lid = str(ln.get("id") or "")
    if not m or ln.get("gate") != "G3":
        return None, None
    if lid.startswith("stand.D2.K5."):
        path, row = rec.get("k5_calib"), f"{rec.get('name')}z"
    elif lid.startswith("stand.D1."):
        path, row = rec.get("calib"), rec.get("name")
    else:
        return None, None
    doc = H.read_json(Path(path)) if path else None
    if not doc or Z1_FLOOR_KEY not in ((doc.get("hw1124_controls") or {}).get("floor_terms") or {}):
        return None, None
    cl = ((((doc.get("rows") or {}).get(row) or {}).get("gates") or {}).get("G3") or {}).get("clauses") or {}
    hit = [k for k in cl if k.startswith(f"walkstop stand falls (count) es{m.group(1)} <= ") and "Z1 floor term" in k]
    return (cl[hit[0]], hit[0]) if len(hit) == 1 else (None, None)


def chain_accepted(cfg: dict, line: str, sid: str, gate: Path) -> dict | None:
    """The chain's latest decision on ``stand_<sid>_read`` (``fallback_stand_...`` on the tdr line) when it is an
    accept_chance recorded on these gate bytes (hw_queue.st_stand puts the gate's sha256 in its inputs); else None."""
    stage = f"stand_{sid}_read" if line == "main" else f"fallback_stand_{sid}_read"
    doc = H.read_json(Path(cfg["results"]["root"]) / "decisions.json") or {}
    last = next((d for d in reversed(doc.get("decisions") or []) if d.get("stage") == stage), None)
    if not last or last.get("action") != "accept_chance" or not gate.is_file():
        return None
    return last if (last.get("inputs") or {}).get("gate_sha256") == H.sha256_file(gate) else None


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


def short_dry_suite_checks(stamps: dict, dev: dict, env_vars, run_meta) -> dict:
    """SHORT DRY ONLY: p2_stand.driver_checks' two walker-suite checks over the slots that exist; es1 must."""
    got = {s: v for s, v in stamps.items() if v is not None}
    return {"driver_env_eq_c1_0kg_suite": bool(dev) and 1 in got and all(env_vars(v) == dev for v in got.values()),
            "c1_suite_payload_none": 1 in got and all((run_meta(v) or {}).get("payload") is None for v in got.values()),
            "short_dry_absent_suite_slots": sorted(set(stamps) - set(got))}


# ============================================================================================ the pre-flight (CPU)
LEGACY_STRIP = ("KRABBY_", "HWC_", "RSD_", "RT_TP_", "RTQ_", "TP_", "SN_", "P2_", "P2R_", "SH_")
LEGACY_PREFLIGHT = r"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import p2_stand as PS
out = Path(sys.argv[2])
PS.configure(out / "stand", out / "logs")
PS.p4_static = lambda: {"ok": True, "not_read": "P2's walker c1, its names and pin: not the hw1124 chain's (its own "
                                               "P4 runs in hw_p2_stand.hw_preflight)"}
try:
    print(PS.preflight(int(sys.argv[3]) if len(sys.argv) > 3 else None), flush=True)
except PS.L.Stop as e:
    print(f"P2ST legacy replays STOP {e.why}", flush=True)
    sys.exit(4)
"""


def legacy_env(environ: dict) -> dict:
    """No chain / plant / stand variable reaches p2_stand's legacy context (its rsd_lib reads HWC_CONFIG at import)."""
    return {k: v for k, v in environ.items() if not k.startswith(LEGACY_STRIP)}


def legacy_replays(out: Path, log: Path, jobs: int | None) -> dict:
    """p2_stand's own pre-flight in its LEGACY context (no HWC_CONFIG: Task 4's v1.2, F19's T* and driver, the legacy
    plant, the main checkout's rows; its records and logs in ``out``) with only its P4 stubbed: its P1 / P2 /
    P1-on-P2 / P3 / P1r / P3r / K4 / P5 replays of F19's and RSD's records, judged by its own ok rule."""
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    rec_p = out / "stand" / "preflight.json"
    t0 = time.time()
    cmd = [sys.executable, "-I", "-B", "-c", LEGACY_PREFLIGHT, str(P2_DIR), str(out)] + ([str(jobs)] if jobs else [])
    with open(log, "a") as fh:
        fh.write(f"### {H.now()} legacy p2_stand pre-flight -> {out}\n")
        fh.flush()
        rc = subprocess.run(cmd, env=legacy_env(os.environ), cwd=str(H.W), stdout=fh, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL).returncode
    rec = H.read_json(rec_p) or {}
    fresh = rec_p.is_file() and rec_p.stat().st_mtime >= t0
    p2 = rec.get("P2")
    return {"ok": rc == 0 and fresh and rec.get("ok") is True, "rc": rc, "fresh": fresh, "record": str(rec_p),
            "log": str(log), "P1": {k: (rec.get("P1") or {}).get(k) for k in ("sn", "sh", "sn_verdict", "sh_verdict")},
            "P2": {k: v.get("diff") if isinstance(v.get("diff"), str) else len(v["diff"]) for k, v in p2.items()}
            if isinstance(p2, dict) else p2, "P1_on_P2": rec.get("P1_on_P2"),
            "P3": (rec.get("P3") or {}).get("reanchored"),
            "P1r": {k: (rec.get("P1r") or {}).get(k) for k in ("sn", "sh", "thresholds_sha_eq_rsd")},
            "P3r": {k: (rec.get("P3r") or {}).get(k) for k in ("sn_reanchor", "sh_body_height", "sh_lazy_rh",
                                                               "k4_reproduces_record", "p2_rule_outcome")},
            "K4": (rec.get("K4_recorded") or {}).get("ok"), "P5": (rec.get("P5") or {}).get("estimator_ok")}


def p4_terms(p4: dict) -> dict:
    """p2_stand.p4_static's ok rule, term by term (a test evaluates p2_stand's own expression against it)."""
    return {"c1_problems": not p4["c1_problems"], "tstar_ckpt_sha": bool(p4["tstar_ckpt_sha"]),
            "driver_is_tstar_walkplay_0kg": bool(p4["driver_is_tstar_walkplay_0kg"]),
            "driver_env_eq_c1_0kg_suite": bool(p4["driver_env_eq_c1_0kg_suite"]),
            "c1_suite_payload_none": bool(p4["c1_suite_payload_none"]),
            "no_dr_stress_payload_keys": bool(p4["no_dr_stress_payload_keys"]),
            "driver_env_keys": p4["driver_env_keys"] == 27, "names_absent": not any(p4["names_absent"].values()),
            "candidates_identical_to_main": bool(p4["candidates_identical_to_main"]),
            "thresholds_is_v1_2": bool(p4["thresholds_is_v1_2"]),
            "scripts_differ_from_main": not any(p4["scripts_differ_from_main"].values()),
            "build_problems": not p4["build_problems"], "code_state": not p4["code_state"]["dirty"],
            "disk": p4["disk"] == "ok", "stop_files": not p4["stop_files"],
            "launcher_stop_files": not p4["launcher_stop_files"], "f19_krabby_env": bool(p4["f19_krabby_env"]),
            "rsi_bank_worktree_eq_f19": bool(p4["rsi_bank_worktree_eq_f19"]),
            "rsd_records": all(p4["rsd_records"].values())}


def hw_p4(PS, cfg: dict, p4: dict, f19_driver_keys: set, committed: dict) -> dict:
    """P4 on this chain: p2_stand's terms, two read on this plant / branch --
    * driver_env_keys (== 27, F19's driver): T*'s driver env is F19's key set plus this plant's env keys, and carries
      this plant's values;
    * scripts_differ_from_main (P2 ran main's stand scripts byte for byte): this branch's stand scripts carry the
      hw1124 integration edits on purpose (the legacy replays show their legacy behaviour unchanged), so the term is
      "committed at HEAD" (``committed``: git status of those dirs); the differences from main stay recorded."""
    dev = PS.R.env_vars(PS.R.TSTAR_DRIVER)
    pe = cfg.get("plant_env") or {"KRABBY_PLANT": cfg["plant"]}
    keys = {"f19_keys": len(f19_driver_keys), "keys": len(dev), "extra": sorted(set(dev) - f19_driver_keys),
            "missing": sorted(f19_driver_keys - set(dev)), "plant_keys": sorted(pe),
            "plant_values_eq": all(dev.get(k) == v for k, v in pe.items())}
    keys["ok"] = (bool(f19_driver_keys) and not keys["missing"] and set(keys["extra"]) <= set(pe)
                  and set(dev) == f19_driver_keys | set(pe) and keys["plant_values_eq"])
    terms = p4_terms(p4)
    terms["driver_env_keys"] = keys["ok"]
    terms["scripts_differ_from_main"] = not any(committed.values())
    return {"terms": terms, "driver_env_keys_hw": keys, "scripts_uncommitted_hw": committed,
            "ok": all(terms.values())}


def scripts_uncommitted(PS) -> dict:
    """git status --porcelain of p2_stand's scripts_vs_main dirs in this worktree (untracked included)."""
    import subprocess  # noqa: PLC0415

    out = {}
    for d in (PS.R.SN_SCRIPTS, PS.R.SH_SCRIPTS, PS.R.P2_SCRIPTS, PS.L.PIPE):
        r = subprocess.run(["git", "-C", str(H.W), "status", "--porcelain", "--untracked-files=all", "--", str(d)],
                           capture_output=True, text=True)
        out[str(Path(d).relative_to(H.W))] = ([ln for ln in r.stdout.splitlines() if "__pycache__" not in ln]
                                              if r.returncode == 0 else [f"git status rc={r.returncode}"])
    return out


def hw_preflight(cfg: dict, PS, jobs: int | None = None, readers: bool = True) -> str:
    """The stand pre-flight on this chain (replaces p2_stand.preflight; same record keys, so its preflight_fresh and
    sn_train's refusal hold). p2_stand's P1 / P2 / P1-on-P2 / P3 / P1r / P3r / K4 / P5 replay F19's and RSD's records
    (Task 4's v1.2 file, F19's T*, the legacy plant, the main checkout's rows): re-pointed to this chain they read
    under its T*, plant and roots and cannot reproduce those records, so they run in p2_stand's own legacy context
    (:func:`legacy_replays`). Here: P4 on this walker, its names, the chain's pin, disk, stop files and thresholds
    file, by p2_stand's terms with two read on this plant / branch (:func:`hw_p4`); the thresholds file against v1.2 (:func:`stand_thresholds_match`: what the legacy replays read, on every
    stand line); the body-height report line beside this walker (report only, as p2_stand's)."""
    L = PS.L
    if not readers:
        raise L.Stop("hw pre-flight: --no-readers is never a valid pre-flight", 4)
    PS.STAND.mkdir(parents=True, exist_ok=True)
    PS.LOGS.mkdir(parents=True, exist_ok=True)
    pin = PS.p2_pin() or {}
    rep = {"at": L.now(), "version": PS.PREFLIGHT_VERSION, "p2_stand_sha256": PS.sha256_file(Path(PS.__file__)),
           "hw_p2_stand_sha256": H.sha256_file(Path(__file__)),
           "pin": {k: pin.get(k) for k in ("code_sha", "eval_sha", "head")},
           "walker": {"ckpt": str(PS.C1_CK), "sha256": PS.C1_SHA, "iter": PS.C1_ITER}, "names": list(PS.NAMES),
           "short_dry": H.short_dry(cfg)}
    rep["P4"] = PS.p4_static()
    f19_drv = Path((H.read_json(H.T4 / "F19/pipeline_state.json") or {}).get("tstar", {}).get("driver_stamp") or "/-")
    rep["P4_hw"] = hw_p4(PS, cfg, rep["P4"], set(PS.R.env_vars(f19_drv)) if f19_drv.is_dir() else set(),
                         scripts_uncommitted(PS))
    rep["thresholds_hw"] = stand_thresholds_match(Path(cfg["thresholds"]), H.T4 / "thresholds_v1_2.json",
                                                  PS.RSD_STAND / "gates")
    rep["legacy"] = legacy_replays(PS.STAND / "preflight_legacy", PS.LOGS / "preflight_legacy.log", jobs)
    try:
        rep["body_height_report"] = PS.body_height_report(write=True)
    except Exception as e:  # noqa: BLE001 -- a report line; never a stop
        rep["body_height_report"] = {"error": f"{type(e).__name__}: {e}"}
    rep["ok"] = bool(rep["P4_hw"]["ok"] and rep["thresholds_hw"]["ok"] and rep["legacy"]["ok"])
    L.write_json(PS.STAND / "preflight.json", rep)
    summ = {"P4_hw": rep["P4_hw"]["ok"], "P4_hw_failed": [k for k, v in rep["P4_hw"]["terms"].items() if not v],
            "thresholds_hw": rep["thresholds_hw"]["ok"],
            **{f"legacy.{k}": v for k, v in rep["legacy"].items() if k not in ("record", "log")}}
    print(f"P2ST PREFLIGHT ok={rep['ok']} {json.dumps(summ, default=str)}", flush=True)
    if not rep["ok"]:
        bad4 = {k: v for k, v in rep["P4"].items() if v is False or k in ("c1_problems", "build_problems", "disk",
                                                                          "stop_files", "launcher_stop_files")}
        print(f"P2ST PREFLIGHT P4 {json.dumps(bad4, default=str)[:1500]}", flush=True)
        raise L.Stop(f"pre-flight failed ({PS.STAND / 'preflight.json'})", 4)
    return "pre-flight ok (P4 + thresholds file here; F19 / RSD replays in p2_stand's legacy context)"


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


ZS_SH = "SHZS_RT_{sha8}"          # the record's SH_RT beside the record's c1 (PLAN step 8; + "z": its K5 rows)
#: c1's training agent.yaml (the RT_s19 run dir, hardlinked into the main checkout's logs; same architecture as TDR's)
C1_AGENT_YAML = H.MAIN / "parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-11-10_23-43-01_RT_s19/params/agent.yaml"


def estimator_match(stand_ck, walker_ck) -> tuple[bool, str]:
    """CPU copy of sn_stand_net_eval's bind_s1 refusal (PLAN D1 / map risk L5: a stand net's estimator is its walker's,
    frozen): (equal, why) on the two checkpoints' estimator_state_dict, before any Isaac launch."""
    import torch  # noqa: PLC0415

    a = torch.load(str(stand_ck), map_location="cpu", weights_only=False).get("estimator_state_dict")
    b = torch.load(str(walker_ck), map_location="cpu", weights_only=False).get("estimator_state_dict")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False, "no estimator_state_dict"
    if set(a) != set(b):
        return False, f"keys differ ({sorted(set(a) ^ set(b))[:4]})"
    bad = [k for k in sorted(a) if not (a[k].shape == b[k].shape and torch.equal(a[k], b[k]))]
    return (not bad), (f"{bad[0]}: values differ" if bad else "equal")


def zs_walker_env(PS) -> tuple[dict, dict]:
    """The stand rows' walker env with the record's c1 in the chain teacher's place (CHARTER 2026-11-29: SH_RT carries
    c1's frozen estimator, so the eval refuses it beside TDR). SN_WALKER_ST stays this run's REFS suite@1 stamp: the
    row eval reads only its env_vars, which differ from the record's own c1 REFS stamp in the plant variables alone."""
    env = PS.R.walker_env()
    ck, sha = H.record_net("c1")
    if not C1_AGENT_YAML.is_file():
        raise PS.R.Infra(f"c1's agent.yaml missing: {C1_AGENT_YAML}")
    sp = json.loads(env["SN_WALKER_SPEC"])
    sp.update(S1_CKPT=str(ck), S1_SHA256=sha, S1_AGENT_YAML=str(C1_AGENT_YAML))
    env.update(SN_WALKER_SPEC=json.dumps(sp, sort_keys=True), SN_WALKER_CK=str(ck))
    return env, {"ckpt": str(ck), "sha256": sha, "env_stamp": env["SN_WALKER_ST"]}


def zs_table_env(PS, wenv: dict, namez: str) -> tuple[dict, str]:
    """The table test's walker env: sh_table_test refuses an eval stamp whose checkpoint is not the walker spec's
    ("eval stamp is not an S1 s18 stamp"), and reads only that stamp's env_vars. So its REFS_ENV_STAMP / SN_WALKER_ST
    is c1's own K5 suite@1 row (c1 + SH_RT, just run), whose env_vars must equal this run's REFS suite@1 stamp's."""
    R = PS.R
    stp = R.complete_stamp(namez, "suite__omni", 1)
    ref = Path(wenv["SN_WALKER_ST"])
    if stp is None:
        raise R.Infra(f"no complete {namez} suite__omni@1 stamp for the table test's env")
    m, r = (json.loads((p / "run_meta.json").read_text()) for p in (stp, ref))
    sp = json.loads(wenv["SN_WALKER_SPEC"])
    if m.get("checkpoint_sha256") != sp["S1_SHA256"] or m.get("env_vars") != r.get("env_vars") \
            or m.get("plant") != r.get("plant") or m.get("task") != r.get("task"):
        raise R.Infra(f"{stp}: not c1 with the REFS stamp's env_vars / plant / task")
    sp["REFS_ENV_STAMP"] = str(stp)
    return {**wenv, "SN_WALKER_SPEC": json.dumps(sp, sort_keys=True), "SN_WALKER_ST": str(stp)}, str(stp)


def step_zs_rows(cfg, walker, PS) -> str:
    """PLAN step 8 (report-only): the record's SH_RT on the SH head's height rows, K5 rows and table test, beside the
    record's c1 (its own walker: the stand net's estimator is c1's) -- rsd_stand.step_sh_rows with the walker and the
    stand net swapped (same rows, overlay, env vars, deadband, mask and stamp root as the H19 SH head's). The rows
    compare stack against stack: TDR + SH against c1 + SH_RT ("keep the old nets on the new leg")."""
    R, L = PS.R, PS.L
    ck, sha = H.record_net("SH_RT")
    wenv, zw = zs_walker_env(PS)
    ok, why = estimator_match(ck, zw["ckpt"])
    if not ok:
        raise L.Stop(f"zero-shot SH_RT: its estimator is not c1's ({why}); the eval would refuse it", 4)
    st = R.spec().stage("sh")
    db = str(st.get("deadband", "0.25"))
    name = ZS_SH.format(sha8=zw["sha256"][:8])
    sets = (("hrows", "height_rows", "manifest", name), ("k5rows", "k5_rows", "zero", name + "z"))
    done = []
    for which, key, kind, nm in sets:
        rows = R.scen_rows(st[key])
        todo = [f"{sc}@{es}" for sc, es, _ in rows if not R.complete_stamp(nm, sc, es)]
        if not todo:
            continue
        dry = ["--dry-run"] if os.environ.get("HWZ_DRY") == "1" else []
        if not dry:
            PS.guard(f"zero-shot SH_RT ({which})")
        rc = R.run(["bash", R.SH_SCRIPTS / "sh_eval_rows.sh", *dry, "--deadband", db, nm, "stand_net", kind, "armed", ck, "1",
                    *todo], R.child_env({**wenv, "P2_OUT": R.P2_OUT}), PS.LOGS / f"zs.{which}.log",
                   f"zero-shot SH_RT {which} {todo}")
        if dry:
            done.append(f"{which} DRY rc={rc} ({len(todo)} rows)")
            continue
        miss = [f"{sc}@{es}" for sc, es, _ in rows if not R.complete_stamp(nm, sc, es)]
        if rc != 0 or miss:
            raise R.Infra(f"zero-shot SH_RT sh_eval_rows.sh ({which}) rc={rc}; missing {miss}")
        done.append(which)
    if os.environ.get("HWZ_DRY") == "1":
        return f"zero-shot SH_RT DRY {done}"
    bad = [p for _w, key, _k, nm in sets for p in PS.rows_pin_problems(nm, R.scen_rows(st[key]))]
    if bad:
        raise L.Stop(f"zero-shot SH_RT rows not at the P2 pin: {bad[:4]}", 4)
    # the SH head's table test (rsd_stand.step_sh_table) with SH_RT beside c1, in its own table root; no videos (report-only)
    rec_p = PS.STAND / "zs_sh_rt_table.json"
    tab = L.read_json(rec_p)
    if not (tab and Path(tab["dir"]).is_dir()):
        out = PS.LOGS / "zs_table"
        PS.guard("zero-shot SH_RT table test")
        import time  # noqa: PLC0415

        tenv, tstamp = zs_table_env(PS, wenv, name + "z")
        t0 = time.time()
        rc = R.run(["bash", R.SH_SCRIPTS / "sh_table_test.sh", "--wait-idle", "--foreground", "--controllers",
                    "stand_net", "--videos", "", "--stand-ckpt", ck, "--label", name, "--deadband", db],
                   R.child_env({**tenv, "SH_TABLE_OUT": out}), PS.LOGS / "zs.table.log",
                   "zero-shot SH_RT table test")
        latest = out / "LATEST"
        tdir = (out / latest.read_text().strip()) if latest.is_file() else None
        if rc != 0 or tdir is None or not tdir.is_dir() or tdir.stat().st_mtime < t0 - 1:
            raise R.Infra(f"zero-shot sh_table_test.sh rc={rc}; LATEST -> {tdir}")
        for s in (1, 2):
            if not list(tdir.glob(f"stats_stand_net_s{s}__*.json")):
                raise R.Infra(f"zero-shot table dir {tdir}: no stats_stand_net_s{s}__*.json")
        tab = {"dir": str(tdir), "launched": t0, "env_stamp": tstamp, "recorded_at": L.now()}
        L.write_json(rec_p, tab)
        done.append("table")
    L.write_json(PS.STAND / "zs_sh_rt.json", {
        "name": name, "k5_name": name + "z", "ckpt": str(ck), "sha256": sha, "deadband": db, "walker": zw,
        "head_compared": PS.SH, "table": tab["dir"],
        "rows": {key: [f"{sc}@{es}" for sc, es, _ in R.scen_rows(st[key])] for _w, key, _k, _n in sets},
        "plant": cfg["plant"], "written_at": L.now()})
    return f"zero-shot SH_RT rows {done or 'complete (skipped)'} beside c1 {zw['sha256'][:8]}"


def step_zs_read(cfg, walker, PS) -> str:
    """PLAN steps 8-9 (report-only): the SH head's own gate read (sh_read + sn_calib K5 + pipeline.stand_gate D2: the
    same REFS, controls, thresholds and Z1 floor-term fix) on the zero-shot SH_RT rows -> gates/sh_zs.json, beside the
    H19 SH head's gates/sh.json. No decision is taken on it. Its REFS and controls are TDR's (this run's), so a line
    read against them mixes c1's walking with SH_RT's standing: descriptive only."""
    import time  # noqa: PLC0415

    R, L = PS.R, PS.L
    zs = PS.need(PS.STAND / "zs_sh_rt.json", "the zero-shot SH_RT rows record (step zs_rows)")
    wenv, zw = zs_walker_env(PS)
    if zs.get("walker", {}).get("sha256") != zw["sha256"]:
        raise R.Infra(f"zs_sh_rt.json was recorded beside {str(zs.get('walker', {}).get('sha256'))[:8]}, not c1")
    name, namez = zs["name"], zs["k5_name"]
    st = R.spec().stage("sh")
    miss = [f"{nm}:{sc}@{es}" for key, nm in (("height_rows", name), ("k5_rows", namez))
            for sc, es, _ in R.scen_rows(st[key]) if not R.complete_stamp(nm, sc, es)]
    if miss:
        raise R.Infra(f"zero-shot SH_RT rows missing {miss}")
    rspec = R.pp().sh_read_spec(R.spec(), st, name, Path(zs["table"]), PS.REFS)
    L.write_json(PS.STAND / "zs_sh_read_spec.json", rspec)
    env = R.child_env({**wenv, "P2_OUT": R.P2_OUT})
    t0 = time.time()
    rcr = R.run([L.PY, "-I", R.SH_SCRIPTS / "sh_read.py", "--spec", PS.STAND / "zs_sh_read_spec.json", "--json",
                 PS.STAND / "zs_sh_read.json", "--md", PS.STAND / "zs_sh_read.md"], env, PS.LOGS / "zs.read.log",
                "sh_read (zero-shot SH_RT)")
    rck = R.run([L.PY, "-I", R.SN_SCRIPTS / "sn_calib.py", "--head", namez, "--json", PS.STAND / "zs_sh_k5_calib.json",
                 "--md", PS.STAND / "zs_sh_k5_calib.md"], env, PS.LOGS / "zs.read.log", "sn_calib (K5, zero-shot)")
    for p in ("zs_sh_read.json", "zs_sh_k5_calib.json"):
        if R.fresh_json(PS.STAND / p, t0) is None:
            raise R.Infra(f"{p} not written (sh_read rc={rcr}, sn_calib rc={rck})")
    rec = {"stage": "sh", "name": name, "ckpt": zs["ckpt"], "sha256": zs["sha256"], "refs": PS.REFS,
           "read": str(PS.STAND / "zs_sh_read.json"), "k5_calib": str(PS.STAND / "zs_sh_k5_calib.json"),
           "table": zs["table"], "reader_rc": {"sh_read": rcr, "sn_calib_k5": rck},
           "walker": {"ckpt": zw["ckpt"], "sha256": zw["sha256"]}, "zero_shot": True}
    res = PS.gate("sh", "D2", rec, out_name="sh_zs")
    return (f"zero-shot SH_RT gate read {res['verdict']}: {len(res['decisive'])} decisive, halt "
            f"{len(res['halt_lines'])} {res['halt_lines'][:6]}")


STEPS_EXTRA_FN = {"controls": step_controls, "rh_table": step_rh_table, "zs_rows": step_zs_rows,
                  "zs_read": step_zs_read}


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
            note = STEPS_EXTRA_FN[step](cfg, walker, PS)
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
