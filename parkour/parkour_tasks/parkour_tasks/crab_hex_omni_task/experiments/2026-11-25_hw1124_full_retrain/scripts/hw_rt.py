#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 4: the rough-terrain stage of the chain (PLAN Shape row 3) on the RT campaign's OWN
machinery, re-pointed by attribute at this run (the rt_short.py / rt_sweep.py pattern: ``readout.py``, ``rt_spec.py``
and ``make_thresholds.py`` are hash-frozen by every RT thresholds file -- ``readout.gates`` refuses a moved script --
so they are NEVER edited; ``rt_machinery`` carries an ``$HWC_CONFIG`` hook, ``short_arm/select.py`` a per-kind band).

Needs ``$HWC_CONFIG`` (the chain config) with ``heads.tdr`` recorded. CPU except the ``run`` blocks, which run the RT
queue (``rt_queue.main``: the flock, the Isaac-busy wait before every row, DDC / disk guards, skip-on-complete at the
pinned build, ``RTQ`` sentinels) on plans built here.

    hw_rt.py rows-doc                 the chain's rows_rt.json + kind-row env (from T*'s field_hard row env; once)
    hw_rt.py pin                      results/<run>/rt/pin.json (rt_pin_v1) = the stage-1 build, clean tree
    hw_rt.py run --block baseline|train|screen|confirm [--list | --print-dry]
    hw_rt.py freeze                   make_thresholds.py on TDR's es3 kind rows -> thresholds_rough_hw1124_<run>.json
    hw_rt.py pool                     the candidates (+~500 / +~1000 its after TDR) from the RT run's record
    hw_rt.py pick                     short_arm/select.py's pick on es1-2 (D10 bands) -> results/<run>/rt/selection.json
    hw_rt.py confirm-read             readout.gates() on the fresh es5-8 rows (readout_fresh.FreshRows) -> gates_fresh.json
    hw_rt.py run --block szs          PICK and the record's C1S on the screen's slopes / ledge_down rows, es1-2, twice
    hw_rt.py szs-read                 PICK vs C1S on those rows, both launches pooled -> results/<run>/rt/szs_read.json

RE-POINTED (this process only): ``rt_spec`` ROWS_PATH / KIND_ENV_PATH (the chain's generated rows doc), RETENTION
(the record's retention rows composed on THIS run's files: T*'s row envs, the chain's G1 cell envs, its levels; the
135-kg row follows T*'s ceiling, D13), TRAINED_CSV / SUITE_ARGS (T*'s trained list), ``expected_env`` (the plant's
own USD path added back, as Task 4's ``expect_for`` does); ``readout`` TDR_SHA / TSTAR_SHA / THRESHOLDS / RT_LR /
RSD_LR / TH_V12 (the amended v1.2, D9); ``readout_fresh`` THRESHOLDS_SHA / RESULTS / TDR_FRESH_PREFIX; ``select``
SCREEN_BANDS (D10). The pick never refuses on an empty pool: it records it and the queue falls back to TDR (D14).

SHORT DRY (CHARTER D16, ``dry_mode: short``): every plan keeps ONE row per (policy, row family) (:func:`short_rows`;
the 21 kind rows are one family, ``kind``); the freeze, the pick and the confirm / WATCH reads then have no complete row
set, so ``freeze`` injects the RECORD's freeze (``thresholds_rough_v1.json``'s kinds / bands / rule, re-bound to this
TDR) when make_thresholds cannot freeze, ``pick`` injects the first candidate, ``confirm-read`` / ``watch-read`` write
the reader's own non-verdict -- each injection recorded (``hw_chain.record_injected``) and marked in the file it
writes (``injected``); the queue injects the confirm verdict.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402

RT_SCRIPTS = H.RT_CAMP / "scripts"
RT_SHORT = H.RT_CAMP / "short_arm"
PREFIX = {"baseline": "RT6", "screen_tdr": "RT9", "screen": "RTA", "confirm": "RTC", "confirm_tdr": "RTF", "zs": "RTZ",
          "szs": "RTS"}
#: the student terrain comparison (CHARTER 2026-11-29, Nick "1" = measure, then bake): two launches per row, the second
#: under the name + RL (its own slot); env seeds; the record's student-row timeout (p2_step3.STUDENT_ROW_TIMEOUT_S)
SZS_LAUNCHES = ("", "_RL")
SZS_ES = (1, 2)
STUDENT_ROW_TIMEOUT_S = 5400
WATCH_ES = (1, 2)
CONFIRM_SHIFT = 4                                         # logical es1-4 -> fresh es5-8 (readout_fresh EMAP_FRESH)
NS: dict = {}


# ============================================================================== boot + re-point
def boot() -> dict:
    """Import the RT modules under the names they import each other by, then re-point them at the chain."""
    if NS:
        return NS
    cfg = H.load_config(required=True)
    for p in (str(RT_SHORT), str(RT_SCRIPTS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import rt_machinery as M  # noqa: PLC0415  (its HWC hook: TDR, roots, RT run, RT_train.env, thresholds path)
    if M.HWC is None:
        raise H.ChainError("rt_machinery did not take the chain config")
    import rt_spec as S  # noqa: PLC0415
    import readout as RO  # noqa: PLC0415
    sys.modules["rt_readout"] = RO                          # make_thresholds / rt_machinery.readout() share it
    import rt_queue as Q  # noqa: PLC0415
    import readout_fresh as F  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("rt_short_select", str(RT_SHORT / "select.py"))
    SEL = importlib.util.module_from_spec(spec)
    sys.modules["rt_short_select"] = SEL
    spec.loader.exec_module(SEL)
    rt_dir = Path(cfg["results"]["rt"])
    ts = cfg["tstar"]
    # ---- rt_spec
    S.ROWS_PATH = rt_dir / "manifests" / "rows_rt.json"
    S.KIND_ENV_PATH = rt_dir / "manifests" / "envs" / "rt_kind_eval.env"
    S.TRAINED_CSV = ts["trained_csv"]
    S.SUITE_ARGS = ["--task", S.TEACHER_TASK, "--trained-categories", S.TRAINED_CSV, "--policy-role", "teacher"]
    S.RETENTION = retention_rows(cfg, S)
    S.COMPLETION_R = tuple(r["id"] for r in S.RETENTION if r["statistic"] == "completion")
    S.ZERO_KG_FIELD = {"field_hard": ("R_field_hard", (1, 2)), "field_light": ("R_field_light", (1, 2)),
                       "ring_obst": ("R_ring_obst", (1, 2)), "field_turn": ("R_field_turn", (1, 2))}
    _orig_expected = S.expected_env
    usd = (cfg.get("plant_env") or {}).get("KRABBY_HEX_USD_PATH")

    def expected_env(row: dict) -> dict:
        env = dict(_orig_expected(row))
        if usd and env.get("KRABBY_PLANT") == cfg["plant"]:
            env.setdefault("KRABBY_HEX_USD_PATH", usd)
        return dict(sorted(env.items()))
    S.expected_env = expected_env
    # ---- readout: a stamp is found by sha + scenario + seed + composed env (the env file names the plant); the chain
    # also requires the stamp's REALIZED plant (run_meta.realized_plant, read after activation) to be this plant
    _orig_find = RO.find

    def find(idx, row, es, sha, dup="earliest"):
        out = _orig_find(idx, row, es, sha, dup)
        if out.get("status") == "OK" and out.get("stamp"):
            meta = H.read_json(Path(out["stamp"]) / "run_meta.json") or {}
            rp = meta.get("realized_plant")
            bad = ("no run_meta.realized_plant" if not isinstance(rp, dict) else
                   None if (rp.get("plant"), rp.get("leg_geometry")) == (cfg["plant"], H.LEG_GEOMETRY) else
                   f"realized_plant {rp.get('plant')!r} / {rp.get('leg_geometry')!r}")
            if bad:
                out = dict(out, status="BAD", problems=list(out.get("problems") or []) + [f"{bad} (not {cfg['plant']})"])
        return out
    RO.find = find
    RO.TDR_SHA = M.TDR_SHA
    RO.TSTAR_SHA = ts["sha256"]
    RO.THRESHOLDS = M.THRESHOLDS
    RO.RT_LR = M.OUT / "lr"
    RO.RSD_LR = Path(cfg["out"]["rsd"]) / "lr"
    RO.TH_V12 = Path(cfg["thresholds"])
    # ---- readout_fresh / select
    F.RESULTS, F.OUT_DIR = rt_dir, rt_dir
    F.SELECTION, F.PIN = rt_dir / "selection.json", M.PIN_PATH
    F.TDR_FRESH_PREFIX = f"{PREFIX['confirm_tdr']}_{M.TDR_SHA[:8]}_"
    if M.THRESHOLDS.is_file():
        F.THRESHOLDS_SHA = RO.sha256_file(M.THRESHOLDS)
    SEL.TDR_ITER = M.TDR_ITER
    NS.update(cfg=cfg, M=M, S=S, RO=RO, Q=Q, F=F, SEL=SEL, rt_dir=rt_dir)
    return NS


def _rel(S, p) -> str:
    return Path(p).resolve().relative_to(S.OMNI.resolve()).as_posix()


def retention_rows(cfg: dict, S) -> list:
    """The record's retention rows (rt_spec.RETENTION) composed on THIS run's files; the record's 135-kg row is the
    T*-ceiling row (D13) and is dropped when the ceiling is 90 kg (the L090 row already reads it)."""
    ts, lv, top = cfg["tstar"], cfg["levels"], int(cfg["top_kg"])
    rsd_env = Path(cfg["envs"]["rsd"])
    p2 = "experiments/2026-10-07_omni_phase2/scenarios_p2.yaml"
    T = list(S.TEACHER_ARGS)

    def row(rid, fam, sc, env, level, ess, stat, g1, **kw):
        return {"id": rid, "family": fam, "manifest": kw.pop("manifest", p2), "scenario": sc, "env_file": _rel(S, env),
                "level_file": None if level is None else _rel(S, level), "args": kw.pop("args", T),
                "env_seeds": list(ess), "statistic": stat, "g1": g1, **kw}
    out = [
        row("R_field_hard", "field_hard", "field_hard__omni", ts["row_env"]["field_hard"], None, (1, 2, 3, 4),
            "completion", "sel"),
        row("R_field_light", "field_light", "field_light__omni", rsd_env / "T00_nominal_L000_A__field_light.env",
            None, (1, 2), "completion", "T00_nominal_L000_A"),
        row("R_ring_obst", "ring_obst", "ring_obst__omni", ts["row_env"]["ring_obst"], None, (1, 2), "completion",
            "sel"),
        row("R_field_turn", "field_turn", "field_turn__omni", ts["row_env"]["field_turn"], None, (1, 2), "completion",
            "sel"),
        row("R_field_light_L090", "field_light", "field_light__omni", rsd_env / "T00_nominal_L090_A__field_light.env",
            lv["90"], (1, 2), "completion", "T00_nominal_L090_A"),
    ]
    if top != 90:
        out.append(row(f"R_field_light_L{top:03d}", "field_light", "field_light__omni",
                       rsd_env / f"T00_nominal_L{top:03d}_A__field_light.env", lv[str(top)], (1, 2), "completion",
                       f"T00_nominal_L{top:03d}_A"))
    out += [
        row("R_x07_L090_field_light", "field_light", "field_light__omni",
            rsd_env / "T01_rod_speed_0p7_L090__field_light.env", lv["90"], (1, 2), "completion",
            "T01_rod_speed_0p7_L090", stressed_resolution=0.07),
        row("R_suite", "suite", "suite__omni", rsd_env / "T00_nominal_L000_A__suite.env", None, (1, 2),
            "zero_kg_suite", "T00_nominal_L000_A", manifest="experiments/eval/scenarios_omni.yaml",
            args=list(S.SUITE_ARGS)),
        row("R_side22", "side22", "side22_25lr__omni", ts["env"], None, (1,), "side22_class", "sel",
            manifest="experiments/2026-09-28_side_bisect/scenarios_side_lr.yaml"),
    ]
    return out


def rt_kind_spec(ns: dict) -> dict:
    spec = dict(ns["S"].load_spec())
    spec["kind_env_source"] = _rel(ns["S"], ns["cfg"]["tstar"]["row_env"]["field_hard"])
    return spec


def short_dry_cell_envs(ns: dict) -> list:
    """D16 SHORT dry only: refarm / G1 ran ONE row per family, so ``rsd_lib.prepare_cell`` composed the env files of
    the cells it ran only, while the retention rows name every nominal / x0.7 cell's env file (L000, the top cell,
    T01 x0.7). Compose the missing ones with the RSD library's own ``prepare_cell`` (the exact text G1 writes). A full
    run's refarm prepares every REF cell first, so nothing is composed there and ``build_rows`` keeps refusing a
    missing file."""
    cfg, S = ns["cfg"], ns["S"]
    if not H.short_dry(cfg):
        return []
    p = str(H.RSD_CAMP / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import rsd_lib as RL  # noqa: PLC0415  (takes the chain config from $HWC_CONFIG, as rsd_gate does)
    made = []
    for r in S.RETENTION:
        cid = r.get("g1")
        if not cid or cid == "sel" or (S.OMNI / r["env_file"]).is_file():
            continue
        RL.prepare_cell(cid)
        made.append(cid)
    return made


# ============================================================================== commands
def cmd_rows_doc() -> int:
    ns = boot()
    S = ns["S"]
    made = short_dry_cell_envs(ns)
    if made:
        print(f"HWRT rows-doc short dry: composed the cell envs G1's one-per-family rows left out: {made}")
    spec = rt_kind_spec(ns)
    files = {S.KIND_ENV_PATH: S.render_kind_env(spec)}
    files[S.ROWS_PATH] = S.render_rows(spec)              # build_rows checks every retention file exists
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_file() and p.read_text() != text:
            print(f"HWRT rows-doc refused: {p} exists and differs (generated once)")
            return 3
        if not p.is_file():
            p.write_text(text)
        print(f"HWRT rows-doc {p}")
    return 0


def cmd_pin() -> int:
    ns = boot()
    M, cfg = ns["M"], ns["cfg"]
    live = M.live_build()
    bad = []
    if live.get("dirty"):
        bad.append(f"dirty code/eval paths {live['dirty'][:6]}")
    for k in ("code_sha", "eval_sha"):
        if live.get(k) != cfg["pin"].get(k):
            bad.append(f"live {k} {str(live.get(k))[:12]} != the stage-1 pin {str(cfg['pin'].get(k))[:12]}")
    if bad:
        print(f"HWRT pin refused: {bad}")
        return 5
    doc = M.pin_doc(live)
    have = M.read_pin(M.PIN_PATH)
    if have is not None:
        same = (have.get("code_sha"), have.get("eval_sha")) == (doc["code_sha"], doc["eval_sha"])
        print(f"HWRT pin {'exists' if same else 'refused: another pin exists'} {M.PIN_PATH}")
        return 0 if same else 5
    M.write_json(M.PIN_PATH, doc)
    print(f"HWRT pin wrote {M.PIN_PATH} code {doc['code_sha'][:12]} eval {doc['eval_sha'][:12]}")
    return 0


def _rows(ns) -> dict:
    d = ns["S"].load_rows()
    return {r["id"]: r for r in d["kind_rows"] + d["retention_rows"]}


def _thr(ns) -> dict:
    return ns["RO"].load_thresholds(ns["M"].THRESHOLDS)


def short_rows(ns, items: list) -> list:
    """D16 short dry: ``items`` = [(policy key, row, payload)] -> the payloads of the first item per (policy, row
    family); a full / official config: every payload."""
    if not H.short_dry(ns["cfg"]):
        return [x[2] for x in items]
    return [x[2] for x in H.one_per_family(items, key=lambda x: (x[0], x[1].get("family")))]


def plan_baseline(ns) -> list:
    M = ns["M"]
    by = _rows(ns)
    items = []
    for label, rid, es in M.baseline_rows():
        items.append(("tdr", by[rid], M.gate_step(label, name=M.row_name(PREFIX["baseline"], M.TDR_SHA, rid),
                                                   ck=M.TDR_CK, row=by[rid], es=es, tp_out=M.OUT)))
    return short_rows(ns, items)


def plan_train(ns) -> list:
    M = ns["M"]
    return [M.Step("T.envcheck", "cpu", [H.PY, "-I", "-B", str(HERE / "hw_rt.py"), "train-env-check"],
                   stop_on_fail=True, dry_exec=True),
            M.Step("T.train", "train", [H.PY, "-I", "-B", str(RT_SHORT / "rt_short_train.py"), "--name",
                                        M.TRAIN_NAME, "--wait-idle"], stop_on_fail=True,
                   note=f"resume TDR {M.TDR_CK.name}, {M.TRAIN_ITERS} its, seed {M.TRAIN_SEED}, the chain RT_train.env")]


def screen_bands(ns) -> dict:
    thr = _thr(ns)
    dec = H.decide_rt_freeze(thr)
    if dec["action"] != "proceed":
        raise H.ChainError(dec["why"])
    return dec["bands"]


def plan_screen(ns) -> list:
    """Candidates and TDR on slopes / ledge_down at the re-frozen bands, es1-2, + the candidates' R_suite es1-2
    (TDR's R_suite es1-2 are its baseline rows)."""
    M = ns["M"]
    by = _rows(ns)
    bands = screen_bands(ns)
    pool = H.read_json(ns["rt_dir"] / "pool.json") or {}
    items = []
    kind_rids = [ns["S"].row_id(k, b) for k, b in bands.items()]
    for rid in kind_rids:
        for es in (1, 2):
            items.append(("tdr", by[rid], M.gate_step(f"W.tdr.{rid}.es{es}",
                                                       name=M.row_name(PREFIX["screen_tdr"], M.TDR_SHA, rid),
                                                       ck=M.TDR_CK, row=by[rid], es=es, tp_out=M.OUT)))
    for c in pool.get("candidates") or []:
        for rid in kind_rids + ["R_suite"]:
            for es in (1, 2):
                items.append((c["id"], by[rid], M.gate_step(f"W.{c['id']}.{rid}.es{es}",
                                                             name=M.row_name(PREFIX["screen"], c["sha256"], rid),
                                                             ck=Path(c["ckpt"]), row=by[rid], es=es, tp_out=M.OUT)))
    return short_rows(ns, items)


def plan_zs(ns) -> list:
    """PLAN step 8 (report-only): the record's c1 on the screen's rows -- slopes / ledge_down at the re-frozen bands
    and R_suite, es1-2 -- beside TDR's screen (RT9) and baseline (RT6) rows; the same row docs, env seeds and build."""
    M = ns["M"]
    by = _rows(ns)
    ck, sha = H.record_net("c1")
    items = []
    for rid in [ns["S"].row_id(k, b) for k, b in screen_bands(ns).items()] + ["R_suite"]:
        for es in (1, 2):
            items.append(("c1_record", by[rid], M.gate_step(f"W.zs_c1.{rid}.es{es}",
                                                            name=M.row_name(PREFIX["zs"], sha, rid),
                                                            ck=ck, row=by[rid], es=es, tp_out=M.OUT)))
    return short_rows(ns, items)


def plan_confirm(ns) -> list:
    """The pick AND TDR at fresh seeds (logical es + 4): every gated kind's gate band + every solved kind's R band at
    the frozen gate seeds, and every retention row at its env seeds (confirm-1 + confirm-2 of the arm)."""
    M = ns["M"]
    by = _rows(ns)
    thr = _thr(ns)
    sel = H.read_json(ns["rt_dir"] / "selection.json") or {}
    w = (sel.get("pick") or {}).get("winner")
    if not w:
        raise H.ChainError("no pick in selection.json (an empty pool is the TDR fallback: no confirm rows)")
    items = []
    for who, sha, ck, pre in (("pick", w["sha256"], Path(w["ckpt"]), PREFIX["confirm"]),
                              ("tdr", M.TDR_SHA, M.TDR_CK, PREFIX["confirm_tdr"])):
        for rid, ess in M.gate_rows(thr):
            for es in ess:
                items.append((who, by[rid], M.gate_step(f"C.{who}.{rid}.es{es + CONFIRM_SHIFT}",
                                                         name=M.row_name(pre, sha, rid), ck=ck, row=by[rid],
                                                         es=es + CONFIRM_SHIFT, tp_out=M.OUT)))
        for r in ns["S"].load_rows()["retention_rows"]:
            for es in r["env_seeds"]:
                items.append((who, r, M.gate_step(f"C.{who}.{r['id']}.es{es + CONFIRM_SHIFT}",
                                                   name=M.row_name(pre, sha, r["id"]), ck=ck, row=r,
                                                   es=int(es) + CONFIRM_SHIFT, tp_out=M.OUT)))
    return short_rows(ns, items)


def _student_args(args) -> list:
    """p2_step3.student_args: the row's --policy-role value swapped to student (nothing else differs)."""
    args = [str(a) for a in args]
    i = args.index("--policy-role")
    return [*args[:i + 1], "student", *args[i + 2:]]


def _student(ns) -> dict:
    """The selected student of the main line (results/<run>/p2/main/sel.json pick)."""
    sel = H.read_json(Path(ns["cfg"]["results"]["p2"]) / "main" / "sel.json") or {}
    pk = sel.get("pick") or {}
    if sel.get("verdict") != "SELECTED" or not pk.get("sha256"):
        raise H.ChainError("no SELECTED student on the main line")
    return pk


def plan_watch(ns) -> list:
    """The student's terrain WATCH rows (PLAN Shape row 4, report only): slopes / ledge_down at the D10 bands, es1-2,
    the kind rows with the role swapped to student (P2's dprime_row), paired later with the teacher's es1-2 rows."""
    M = ns["M"]
    by = _rows(ns)
    pk = _student(ns)
    items = []
    for k, b in screen_bands(ns).items():
        rid = ns["S"].row_id(k, b)
        row = dict(by[rid], args=_student_args(by[rid]["args"]))
        for es in WATCH_ES:
            items.append(("student", row, M.gate_step(f"V.student.{rid}.es{es}", name=M.row_name("P2W", pk["sha256"], rid),
                                                       ck=Path(pk["ckpt"]), row=row, es=es, tp_out=M.OUT)))
    return short_rows(ns, items)


def szs_students(ns) -> list:
    """[(key, sha256, ckpt)]: the main line's selected student (PICK) and the record's depth student C1S."""
    pk = _student(ns)
    ck, sha = H.record_net("C1S")
    return [("PICK", pk["sha256"], Path(pk["ckpt"])), ("C1S", sha, ck)]


def plan_szs(ns) -> list:
    """Report-only (before Nick's bake decision): PICK and C1S on the screen's slopes / ledge_down rows at the
    re-frozen bands, es1-2, role swapped to student (P2's student_args), each row launched twice (the depth-student
    eval class rule: launch 1, then the whole set again under name + _RL), the two students interleaved per row."""
    M = ns["M"]
    by = _rows(ns)
    studs = szs_students(ns)
    items = []
    for sfx in SZS_LAUNCHES:
        for k, b in screen_bands(ns).items():
            rid = ns["S"].row_id(k, b)
            row = dict(by[rid], args=_student_args(by[rid]["args"]))
            for es in SZS_ES:
                for who, sha, ck in studs:
                    st = M.gate_step(f"S.{who}.{rid}.es{es}{sfx}", name=M.row_name(PREFIX["szs"], sha, rid) + sfx,
                                     ck=ck, row=row, es=es, tp_out=M.OUT)
                    st.env["TP_ROW_TIMEOUT"] = str(STUDENT_ROW_TIMEOUT_S)
                    items.append((who, row, st))
    return short_rows(ns, items)


PLANS = {"hwrt_baseline": plan_baseline, "hwrt_train": plan_train, "hwrt_screen": plan_screen,
         "hwrt_confirm": plan_confirm, "hwrt_watch": plan_watch, "hwrt_zs": plan_zs, "hwrt_szs": plan_szs}


def cmd_run(block: str, extra: list) -> int:
    ns = boot()
    M, Q = ns["M"], ns["Q"]
    name = f"hwrt_{block}"
    steps = PLANS[name](ns)
    M.BLOCKS = tuple(M.BLOCKS) + tuple(PLANS)
    M.plan = lambda b, *_a, **_k: PLANS[b](ns)            # the rt_short.py pattern (no campaign file changes)
    labels = [s.label for s in steps]
    if len(labels) != len(set(labels)) or len({s.slot for s in steps if s.slot}) != len([s for s in steps if s.slot]):
        print(f"HWRT run refused: duplicate labels / slots in {name}")
        return 2
    return Q.main(["--block", name, *extra])


def cmd_train_env_check() -> int:
    ns = boot()
    M = ns["M"]
    probs = M.train_env_problems(M.RT_TRAIN_ENV)
    gen = Path(ns["cfg"]["envs"]["rt"]) / "RT_train.env"
    print(f"RT TRAINENV {'OK' if not probs else 'BAD'} {M.RT_TRAIN_ENV} vs {M.TDR_TRAIN_ENV} + the planned set "
          f"(generated {gen}): {probs[:4]}")
    return 0 if not probs else 1


#: the record's freeze (RT CHARTER STOP 0): the short dry's injected bands when one kind row cannot freeze (D16)
RECORD_THRESHOLDS = H.RT_CAMP / "thresholds_rough_v1.json"


def short_freeze_doc(ns, real: dict) -> dict:
    """D16: the record's thresholds document (kinds / gated / solved / rule / decision) re-bound to THIS chain's TDR,
    marked ``injected`` -- written only inside a short dry's own namespace."""
    rec = json.loads(RECORD_THRESHOLDS.read_text())
    return dict(rec, tdr_sha256=ns["M"].TDR_SHA, tdr_baseline_es3={}, tdr_retention_report={},
                injected={"by": "short post-T* dry (CHARTER D16)", "source": str(RECORD_THRESHOLDS),
                          "source_sha256": H.sha256_file(RECORD_THRESHOLDS), "real": real,
                          "why": "one kind row per family: make_thresholds needs TDR's es3 success on all 21 kind rows"})


def cmd_freeze() -> int:
    ns = boot()
    M = ns["M"]
    import make_thresholds as MT  # noqa: PLC0415  (loads rt_readout = the re-pointed readout)

    if MT.RO is not ns["RO"]:
        raise H.ChainError("make_thresholds bound another readout module")
    short = H.short_dry(ns["cfg"])
    try:
        rc = MT.main(["--root", str(M.OUT / "lr"), "--tdr", M.TDR_SHA, "--out", str(M.THRESHOLDS)])
        err = None
    except Exception as e:  # noqa: BLE001 -- a short dry records the reader's failure and injects; a real run raises
        if not short:
            raise
        rc, err = 1, f"{type(e).__name__}: {e}"
    have = H.read_json(M.THRESHOLDS) if M.THRESHOLDS.is_file() else None
    if short and (rc != 0 or (have or {}).get("decision") != "proceed") and not (have or {}).get("injected"):
        real = {"rc": rc, "error": err, "decision": (have or {}).get("decision")}
        if have is not None:
            M.THRESHOLDS.rename(M.THRESHOLDS.with_name(M.THRESHOLDS.stem + ".real.json"))
        H.write_json_atomic(M.THRESHOLDS, short_freeze_doc(ns, real))
        H.record_injected(ns["cfg"], "RT freeze", real=real.get("decision") or "INCOMPLETE",
                          injected=H.SHORT_INJECT["RT freeze"], file=M.THRESHOLDS,
                          why="one kind row per family: the record's bands injected (thresholds_rough_v1.json)",
                          extra={"real": real})
        rc = 0
    elif short and (have or {}).get("injected"):
        rc = 0                                              # injected earlier (recorded then): re-read, not re-injected
    if rc == 0:
        thr = _thr(ns)
        dec = H.decide_rt_freeze(thr)
        inj = (H.read_json(M.THRESHOLDS) or {}).get("injected")
        H.write_json_atomic(ns["rt_dir"] / "freeze_decision.json", {"thresholds": str(M.THRESHOLDS),
                                                                    "sha256": H.sha256_file(M.THRESHOLDS), **dec,
                                                                    **({"injected": inj} if inj else {})})
        print(f"HWRT FREEZE {dec['action']}: {dec['why']}")
    return rc


def cmd_pool() -> int:
    """The pool from the RT run's record (rt_train.py: results/<run>/rt/runs/<name>.json)."""
    ns = boot()
    M = ns["M"]
    rec = H.read_json(M.RUNS / f"{M.TRAIN_NAME}.json") or {}
    probs = []
    if rec.get("status") != "ok":
        probs.append(f"run record {M.RUNS / (M.TRAIN_NAME + '.json')} status {rec.get('status')!r}")
    cli = rec.get("cli") or {}
    if (cli.get("seed"), cli.get("iterations"), cli.get("checkpoint")) != (M.TRAIN_SEED, M.TRAIN_ITERS, str(M.TDR_CK)):
        probs.append(f"run record cli {cli.get('seed')}/{cli.get('iterations')}/{cli.get('checkpoint')} != "
                     f"{M.TRAIN_SEED}/{M.TRAIN_ITERS}/TDR")
    rd = Path(rec.get("run_dir") or "/nonexistent")
    saved = sorted(int(p.stem.split("_")[1]) for p in rd.glob("model_*.pt")) if rd.is_dir() else []
    cands = H.rt_candidates(M.TDR_ITER, M.TRAIN_ITERS, saved=saved if ns["cfg"].get("dry") else None)
    out = []
    for c in cands:
        ck = rd / f"model_{c['iter']}.pt"
        if not ck.is_file():
            probs.append(f"{c['id']}: no {ck}")
            continue
        it = ns["SEL"].ckpt_iter(ck)
        if it != c["iter"]:
            probs.append(f"{c['id']}: {ck.name} iter field {it!r}")
            continue
        out.append({**c, "run": M.TRAIN_NAME, "file_iter": c["iter"], "ckpt": str(ck), "sha256": H.sha256_file(ck),
                    "iter": it})
    shas = [c["sha256"] for c in out]
    if len(set(shas)) != len(shas) or M.TDR_SHA in shas:
        probs.append("candidate sha256s are not distinct from each other and from TDR")
    doc = {"run_dir": str(rd), "tdr_iter": M.TDR_ITER, "iters": M.TRAIN_ITERS, "saved": saved, "candidates": out,
           "problems": probs, "rule": "the first save at or after TDR + 500 / + 1000 its on the absolute 100-grid, "
                                      "capped at the final save (hw_chain.rt_candidates)"}
    H.write_json_atomic(ns["rt_dir"] / "pool.json", doc)
    print(f"HWRT POOL {[(c['id'], c['iter'], c['its_after_tdr']) for c in out]} problems {probs}")
    return 0 if not probs and out else 1


def cmd_zs_read() -> int:
    """PLAN steps 8-9 (report-only): the record's c1 read against this run's TDR by the RT pick's own reader
    (select.read_candidate: G on slopes / ledge_down at the re-frozen bands, the suite R tracking lines; es1-2) on its
    RTZ rows -> results/<run>/rt/zs_read.json. No pick, no decision."""
    ns = boot()
    M, SEL = ns["M"], ns["SEL"]
    thr = _thr(ns)
    SEL.SCREEN_BANDS = dict(screen_bands(ns))
    ck, sha = H.record_net("c1")
    c = {"id": "c1_record", "run": "RT_s19 (record)", "seed": 19, "file_iter": 29500, "its_after_tdr": None,
         "updates": None, "ckpt": str(ck), "sha256": sha, "iter": 29500}
    R = SEL.ScreenRows([M.OUT / "lr"], dup="earliest", shas={sha, M.TDR_SHA})
    row = SEL.read_candidate(R, c, thr)
    doc = {"schema": "hwc_rt_zs_read_v1", "created": H.now(), "bands": SEL.SCREEN_BANDS, "rule": SEL.RULE_TEXT,
           "zero_shot": row, "tdr": {"sha256": M.TDR_SHA, "ckpt": str(M.TDR_CK)},
           "thresholds": {"path": str(M.THRESHOLDS), "sha256": H.sha256_file(M.THRESHOLDS)},
           "note": "report-only: the record's c1 on A15+B_hw1124 (off its training plant; its height scan sees a "
                   "baseline shifted ~0.15 m) vs this run's TDR, the student's teacher (D14 fallback)"}
    H.write_json_atomic(ns["rt_dir"] / "zs_read.json", doc)
    g = row.get("G") or {}
    print("HWRT ZSREAD " + "; ".join(f"{k} {v.get('band')} c1 {v.get('new')} vs TDR {v.get('tdr')} diff "
                                     f"{v.get('diff')} gain {v.get('gain')} regress {v.get('regress')}"
                                     for k, v in g.items()) + f"; suite z {row.get('z')} Q {row.get('Q')}")
    return 0


def cmd_szs_read() -> int:
    """PICK vs C1S on the szs rows (report-only): per kind, each launch paired on (es, env_index) by readout.pair_tables
    (the pairing / spawn / build checks), both launches pooled per key (P2's pooled_values: the mean of the launches,
    n = the keys), then the PLAN step 9 line PICK >= C1S - max(0.05, 2 SE) (readout's completion_margin, its
    R_COMPLETION_CFG) on success and on completion -> results/<run>/rt/szs_read.json."""
    ns = boot()
    M, RO = ns["M"], ns["RO"]
    studs = szs_students(ns)
    shas = {sha for _w, sha, _c in studs}
    (pw, psha, _pc), (cw, csha, _cc) = studs

    def rows_for(dup):
        class StudentRows(RO.Rows):
            def found(self, rid, es, sha):
                row = self.all[rid]
                if sha in shas:
                    row = dict(row, args=_student_args(row["args"]))
                return RO.find(self.idx, row, es, sha, self.dup)
        return StudentRows([M.OUT / "lr"], dup=dup, shas=shas)

    launches = (("L1", "", rows_for("earliest")), ("L2", "_RL", rows_for("latest")))
    out = {"schema": "hwc_rt_szs_read_v1", "created": H.now(), "new": {"key": pw, "sha256": psha},
           "zero_shot": {"key": cw, "sha256": csha}, "bands": dict(screen_bands(ns)), "env_seeds": list(SZS_ES),
           "rule": "PICK >= C1S - max(0.05, 2 SE_diff) (readout.retention_line's margin), both launches pooled per "
                   "(es, env_index); report-only", "lines": {}, "problems": []}
    for k, b in screen_bands(ns).items():
        rid = ns["S"].row_id(k, b)
        per, ok = {}, True
        for lab, sfx, R in launches:
            pts = {key: RO.pair_tables(R, rid, SZS_ES, psha, csha, key) for key in ("success", "completion")}
            bad = [f"{lab} {key}: {pt['status']} {pt.get('why')}" for key, pt in pts.items() if pt["status"] != "OK"]
            st = pts["success"].get("stamps") or {}
            for side, sha in (("new", psha), ("ref", csha)):
                want = M.row_name(PREFIX["szs"], sha, rid) + sfx
                bad += [f"{lab} {side} es{f['es']}: stamp {f.get('stamp')} not under {want}"
                        for f in st.get(side, []) if f.get("stamp") and Path(f["stamp"]).parts[-4] != want]
            if bad:
                out["problems"] += [f"{k}: {x}" for x in bad]
                ok = False
                continue
            per[lab] = {key: (pt["a"], pt["b"]) for key, pt in pts.items()}
        if not ok:
            out["lines"][k] = {"row": rid, "status": "INCOMPLETE"}
            continue
        line = {"row": rid, "status": "OK", "launches": {}}
        for key in ("success", "completion"):
            a = {i: sum(float(bool(per[lab][key][0][i])) for lab in per) / len(per) for i in per["L1"][key][0]}
            bb = {i: sum(float(bool(per[lab][key][1][i])) for lab in per) / len(per) for i in per["L1"][key][1]}
            RO.assert_keys(f"szs {k} {key}", a, bb)
            pa, pb = sum(a.values()) / len(a), sum(bb.values()) / len(bb)
            se = RO.th().paired_completion_se(a, bb)
            m = RO.ss().completion_margin(se, RO.R_COMPLETION_CFG)
            line[key] = {"new": pa, "zero_shot": pb, "diff": pa - pb, "se_diff": se, **m, "line": pb - m["margin"],
                         "n": len(a), "noninferior": bool(pa >= pb - m["margin"] - 1e-12)}
            line["launches"][key] = {lab: {"new": sum(float(bool(v)) for v in per[lab][key][0].values())
                                           / len(per[lab][key][0]),
                                           "zero_shot": sum(float(bool(v)) for v in per[lab][key][1].values())
                                           / len(per[lab][key][1])} for lab in per}
        out["lines"][k] = line
    lines = out["lines"].values()
    out["verdict"] = ("INCOMPLETE" if out["problems"] else
                      "NON-INFERIOR" if all(ln[x]["noninferior"] for ln in lines for x in ("success", "completion"))
                      else "INFERIOR ON " + ", ".join(f"{k} {x}" for k, ln in out["lines"].items()
                                                      for x in ("success", "completion") if not ln[x]["noninferior"]))
    H.write_json_atomic(ns["rt_dir"] / "szs_read.json", out)
    for k, ln in out["lines"].items():
        if ln.get("status") != "OK":
            print(f"HWRT SZSREAD {k}: {ln.get('status')}")
            continue
        for x in ("success", "completion"):
            v = ln[x]
            print(f"HWRT SZSREAD {k} {ln['row']} {x}: PICK {v['new']:.4f} vs C1S {v['zero_shot']:.4f} (line "
                  f"{v['line']:.4f}, n {v['n']}) -> {'non-inferior' if v['noninferior'] else 'INFERIOR'}; launches "
                  f"{ln['launches'][x]}")
    print(f"HWRT SZSREAD {out['verdict']} problems {out['problems'][:3]}")
    return 0


def cmd_pick() -> int:
    ns = boot()
    M, SEL, F = ns["M"], ns["SEL"], ns["F"]
    thr = _thr(ns)
    bands = screen_bands(ns)
    SEL.SCREEN_BANDS = dict(bands)
    pool = (H.read_json(ns["rt_dir"] / "pool.json") or {}).get("candidates") or []
    pin = M.read_pin(M.PIN_PATH)
    R = SEL.ScreenRows([M.OUT / "lr"], dup="earliest", shas={c["sha256"] for c in pool} | {M.TDR_SHA})
    short = H.short_dry(ns["cfg"])
    err = None
    try:
        rows = [SEL.read_candidate(R, c, thr) for c in pool]
    except Exception as e:  # noqa: BLE001 -- a short dry records the reader's failure and injects; a real run raises
        if not short:
            raise
        rows, err = [{"id": c["id"], "read_ok": False, "error": f"{type(e).__name__}: {e}"} for c in pool], str(e)
    bad = [r["id"] for r in rows if not r["read_ok"]]
    pk = SEL.pick(rows) if not bad else {"tier": None, "refuse": f"screening rows unread for {bad}"}
    try:
        sc = F.served_checks(R, pin, tdr_from_rtf=False)
    except Exception as e:  # noqa: BLE001
        if not short:
            raise
        sc = {"ok": False, "problems": [f"{type(e).__name__}: {e}"]}
    inj = None
    if short and pool and (bad or not sc.get("ok") or not pk.get("winner")):
        c0 = pool[0]
        real = {"pick": pk, "unread": bad, "served_ok": sc.get("ok"), "error": err}
        pk = {"tier": "injected", "winner": dict(c0), "injected": True}
        inj = {"by": "short post-T* dry (CHARTER D16)", "what": "pick = the pool's first candidate", "real": real}
        H.record_injected(ns["cfg"], "RT pick", real="INCOMPLETE", injected=H.SHORT_INJECT["RT pick"],
                          file=ns["rt_dir"] / "selection.json", why=f"one row per family: the screen is unread "
                          f"({bad or sc.get('problems', [])[:2]}); the pool's first candidate {c0['id']} is the pick",
                          extra={"real": real})
    doc = {"schema": "hwc_rt_selection_v1", "created": H.now(), "bands": bands, "rule": SEL.RULE_TEXT,
           "candidates": rows, "pick": pk, "served_checks": sc, "tdr": {"sha256": M.TDR_SHA, "ckpt": str(M.TDR_CK)},
           "thresholds": {"path": str(M.THRESHOLDS), "sha256": H.sha256_file(M.THRESHOLDS)},
           **({"injected": inj} if inj else {})}
    if (bad or not sc["ok"]) and inj is None:
        print(f"HWRT PICK INCOMPLETE unread {bad} served problems {sc['problems'][:3]}")
        H.write_json_atomic(ns["rt_dir"] / "selection.incomplete.json", doc)
        return 12
    p = ns["rt_dir"] / "selection.json"
    if p.is_file():
        print(f"HWRT PICK refused: {p} exists (a pick is made once, before any es5+ row)")
        return 3
    H.write_json_atomic(p, doc)
    dec = H.decide_pick(doc)
    print(f"HWRT PICK {dec['action']}: {dec['why']} (selection sha {H.sha256_file(p)[:12]})")
    return 0


def cmd_confirm_read() -> int:
    ns = boot()
    M, RO, F = ns["M"], ns["RO"], ns["F"]
    thr = _thr(ns)
    sel = H.read_json(ns["rt_dir"] / "selection.json") or {}
    w = (sel.get("pick") or {}).get("winner")
    if not w:
        print("HWRT CONFIRM refused: no pick")
        return 3
    pin = M.read_pin(M.PIN_PATH)
    R = F.FreshRows([M.OUT / "lr"], dup="earliest", shas={w["sha256"], M.TDR_SHA})
    try:
        got = RO.gates(R, w["sha256"], M.TDR_SHA, thr)
        got["served_checks"] = F.served_checks(R, pin, tdr_from_rtf=True)
    except Exception as e:  # noqa: BLE001 -- a short dry writes the reader's non-verdict (the queue injects); real: raise
        if not H.short_dry(ns["cfg"]):
            raise
        got = {"mode": "gates", "verdict": {"verdict": "INCOMPLETE",
                                            "action": f"reader raised {type(e).__name__}: {e}"[:600]},
               "served_checks": {"ok": False, "problems": [str(e)[:300]]}}
    got["thresholds"] = {"path": str(M.THRESHOLDS), "sha256": H.sha256_file(M.THRESHOLDS)}
    got["pick"] = w
    got["seed_map"] = {str(k): v for k, v in F.EMAP_FRESH.items()}
    if not got["served_checks"]["ok"]:
        got["verdict"] = {"verdict": "INVALID", "action": f"served checks: {got['served_checks']['problems'][:3]}"}
    RO.write_json(ns["rt_dir"] / "gates_fresh.json", got)
    dec = H.decide_rt_confirm(got)
    print(f"HWRT CONFIRM {got['verdict']['verdict']} -> {dec['action']}: {dec['why']}")
    return 0


def cmd_watch_read() -> int:
    """The WATCH read (report only): student vs the teacher (heads.teacher) on slopes / ledge_down at the D10 bands,
    es1-2, success paired on (es, env_index) (readout.pair_tables), readout.retention_line (student >= teacher -
    max(0.05, 2 SE)); a flag, never a gate."""
    ns = boot()
    M, RO = ns["M"], ns["RO"]
    pk = _student(ns)
    t = (ns["cfg"].get("heads") or {}).get("teacher") or {}
    stu = pk["sha256"]

    class StudentRows(RO.Rows):
        def found(self, rid, es, sha):
            row = self.all[rid]
            if sha == stu:
                row = dict(row, args=_student_args(row["args"]))
            return RO.find(self.idx, row, es, sha, self.dup)

    R = StudentRows([M.OUT / "lr"], dup="earliest", shas={stu, t.get("sha256")})
    out = {"student": pk, "teacher": t, "lines": {}}
    for k, b in screen_bands(ns).items():
        rid = ns["S"].row_id(k, b)
        pt = RO.pair_tables(R, rid, WATCH_ES, stu, t.get("sha256"), "success")
        if pt["status"] != "OK":
            out["lines"][k] = {"row": rid, "status": pt["status"], "why": pt.get("why")}
            continue
        ln = RO.retention_line(pt["a"], pt["b"], row=rid, what=f"WATCH {k} student vs teacher")
        out["lines"][k] = {"row": rid, "status": "OK", **{x: ln.get(x) for x in ("head", "ref", "diff", "se_diff",
                                                                                 "margin", "line", "noninferior")},
                           "flag": not ln.get("noninferior")}
    if H.short_dry(ns["cfg"]):
        for k, v in out["lines"].items():
            if v.get("status") != "OK":
                H.record_injected(ns["cfg"], f"WATCH {k}", real=v.get("status"), injected="n/a (report only)",
                                  file=Path(ns["cfg"]["results"]["p2"]) / "main" / "student_watch.json",
                                  why="one row per family: the WATCH pair (es1-2 both sides) is incomplete; a report "
                                      "line, never a gate")
                v["injected"] = True
    H.write_json_atomic(Path(ns["cfg"]["results"]["p2"]) / "main" / "student_watch.json", out)
    print(f"HWRT WATCH {[(k, v.get('status'), v.get('flag')) for k, v in out['lines'].items()]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("rows-doc", "pin", "freeze", "pool", "pick", "confirm-read", "train-env-check", "watch-read", "zs-read",
              "szs-read"):
        sub.add_parser(c)
    r = sub.add_parser("run")
    r.add_argument("--block", required=True, choices=("baseline", "train", "screen", "confirm", "watch", "zs",
                                                          "szs"))
    r.add_argument("--list", action="store_true")
    r.add_argument("--print-dry", action="store_true", help="rt_queue's print-only dry pass (nothing launches)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a.block, (["--list"] if a.list else []) + (["--dry"] if a.print_dry else []))
    return {"rows-doc": cmd_rows_doc, "pin": cmd_pin, "freeze": cmd_freeze, "pool": cmd_pool, "pick": cmd_pick,
            "confirm-read": cmd_confirm_read, "train-env-check": cmd_train_env_check,
            "watch-read": cmd_watch_read, "zs-read": cmd_zs_read, "szs-read": cmd_szs_read}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
