#!/usr/bin/env python3
"""The site-teacher campaign's read-out (DESIGN §8.1; CPU; reads saved eval stamps, recorder output and tfevents).

    readout.py --f19 [--f19-lr DIR] [--out JSON]                 validation: recompute F19's recorded sel numbers
                                                                  from F19's saved rows; exit 1 unless all match
    readout.py --stop0  [--rows-root DIR] [--thresholds J] ...   PLAN step 6 STOP 0 (per candidate row)
    readout.py --stop1  [--rows-root DIR] [--pilot-run DIR] ...  PLAN step 7 STOP 1
    readout.py --gates es12|es34 [--rows-root DIR] ...           PLAN step 9 gates a-e (es12) / confirmation (es34)
    readout.py --replication [--rows-root DIR] ...               seed B: b, c, e and a's field_hard / suite lines

Modelled on ``2026-10-27_s81_student/scripts/readout.py``: the same row resolution (:func:`row`: the exact
``lr/NAME/SCENARIO/seed00k/<stamp>`` slot, more than one complete stamp = BAD, ``tp_row.json`` rc 0, a clean
``code_state.json``), the pipeline modules loaded under ``pipeline.py``'s own module names, and
``thresholds.field_episodes``, ``thresholds.paired_completion_se`` (seed ``DEFAULT_SEED``, ``n_boot`` 4000) and
``select_student.completion_pairs``.

ROOTS (never a relative ``parkour/outputs``: this worktree's own ``parkour/outputs`` does not hold F19's rows and
``tp_lib.REPO`` resolves to the worktree). F19's rows: ``--f19-lr``, default the main checkout's absolute
:data:`F19_LR`. This campaign's rows (T*'s step-6 / step-9 rows included): ``<TP_OUT>/lr`` of the queue that
produced them (``--rows-root``, default the thresholds file's ``rows_root``). Checkpoints: absolute paths recorded
in the rows' ``run_meta.json``. Every root is printed in the JSON.

--f19 (the validation, exit 1 on any mismatch). From the F19 rows ALONE, through F19's own code paths:
  1. every sel PRESCREEN record (``F19/pipeline_state.json`` stages.sel.prescreen: field_hard completion,
     mean_abs_dev, misses) and the ranking (``select_student.rank``);
  2. the c28000 FULL BLOCK of ``F19/gates/sel.json``: ``gate_read.walker_decisive`` (student floors es1 / es2,
     side22 FAST/FAST) + ``select_student.completion_pairs`` (field_hard / field_light / ring_obst / field_turn,
     pooled on (env-seed index, env_index)) + the WATCH block (``payload_read.level_reads`` at 90 kg,
     ``select_student.tracking_watch``) and the block verdict -- the WHOLE recomputed block deep-compared with the
     recorded one, every number to 1e-12;
  3. the s81 read-out's independent per-checkpoint field_hard es1 lines / windows / pooled numbers (5e-4 / 5e-5,
     as there), so this read-out's paired-line code is also checked.
  Every resolved row's stamp must be the one ``F19/stage_reads/sel.rows.json`` recorded.

THRESHOLDS FILE (``CAMP/thresholds_site_v1.json``; main fills it at STOP 0, before any new-teacher number;
``--template`` prints this skeleton)::

  {"schema": 1, "version": "site_v1", "frozen_at": "<iso>", "rows_root": "<TP_OUT>/lr",
   "names": {"tstar": NAME, "pilot": NAME, "new": NAME, "new_b": NAME},    # gate_row / site_row NAMEs
   "ckpts": {"tstar": basename|abs, ...},                                  # optional row() checkpoint checks
   "ablate_suffix": "_flat",                                               # twin scenario = <scenario><suffix>
   "primary": [<= 3 scenarios], "blocker_row": "site_blockers__omni",
   "candidates": [site scenarios read at STOP 0],
   "history_rule_rows": [primary rows the old scan resolves],             # settled 6
   "effect": 0.04,
   "stop0": {"completion_max": 0.60, "env_seeds": [1, 2], "validity_gap_max": 0.05,
             "validity_rows": ["suite__omni", "field_light__omni"], "crash_force_rows": ["field_light__omni"],
             "fk_reach": "CAMP/fk_reach.json", "ladders": {kind: {"stat": ..., "cap": ...}}},
   "stop1": {"gain": 0.10, "ablation_gap": 0.10, "saliency_mult": 2.0, "field_hard_drop": 0.10,
             "blocker_crash_drop": 0.10, "stall_level": 2.0, "stall_track": 0.4, "level_window": 100,
             "slope_window": 1000, "slope_threshold": <spec input>, "env_seeds": [1, 2]},
   "gate_a": {"field_rows": {"field_hard__omni": [1, 2, 3, 4], "field_light__omni": [1, 2], ...},
              "floor": 0.05, "se_mult": 2.0,
              "suite": {"scenario": "suite__omni", "env_seeds": [1], "trained_translate": [...], "R": {...},
                        "Rg": {...}, "se_mult": 3.0},
              "side22": {"scenario": "side22_25lr__omni", "env_seed": 1},
              "payload": {"line_kg": 135, "stage_read": "<pipeline run>/stage_reads/<stage>.json"}},
   "gate_b": {"pooled_min": 0.20, "se_mult": 3.0, "ci_lb": 0.10, "per_row_min": 0.10, "track_line": {row: x}},
   "gate_c": {"pooled_min": 0.20, "ci_lb": 0.10, "per_seed_min": 0.15, "over_tstar": 0.20, "suite_gap_max": 0.05,
              "suite_scenario": "suite__omni"},
   "gate_d": {"contrast_mult": 2.0, "probes_dir": "CAMP/results/probes"},       # <name>.<scenario>.es<k>.json
   "gate_e": {"crash_n": <N>, "crash_floor": 0.04, "se_mult": 2.0, "abs_line": 0.10, "falls_floor": 0.05},
   "confirm": {"min": 0.15, "ci_lb": 0.05}}

PAIRING is on (row, es, env_index); "pooled" concatenates keys. ``CI95 = diff +- 1.96 SE``. Differences <= 0.04 are
never flagged as effects (``le_noise``). Verdicts per gate: PASS / FAIL, INCOMPLETE when a needed row is missing or
not OK, INVALID when an asserted pairing fails (unequal key sets, wrong episode count, duplicate env_index, or the
paired rows not at one ``code_sha`` / ``eval_sha``). ONE EVAL ENVIRONMENT (PLAN Gates): a row whose
``run_meta.env_vars`` carries a ``site_keys.eval_strip_keys()`` key is BAD, except the report-only ``*_sitedr`` rows.
Gate a reuses ``thresholds.zero_kg_suite_rows`` (``track_err``, drift term 0), ``thresholds.side22_read`` and the
payload stage read; gate d reads ``probes.py`` output; gate e runs ``attribution.py`` (crash recorder + layers).
STOP 1's stall / slope rules read only ``site_*`` tfevents keys (``Metrics/base_parkour/site_level/<kind>``,
``.../site_track_p50/<kind>``); ``site_level/chests`` and ``site_level/walls`` are printed tagged
"uninformative about behaviour" (DESIGN §7.2): blocker behaviour is read only from the crash recorder.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                     # 2026-10-28_site_teacher/scripts
CAMP = HERE.parent                                         # 2026-10-28_site_teacher
EXPS = CAMP.parent                                         # crab_hex_omni_task/experiments
PIPE = EXPS / "tools" / "pipeline"
T4 = EXPS / "2026-10-16_task4_pipeline"
F19_DIR = T4 / "F19"
S81_READOUT = EXPS / "2026-10-27_s81_student" / "scripts" / "readout.py"
MAIN = Path("/home/nickmagus/krabby/krabby-research")      # the main checkout (F19's rows live there)
F19_LR = MAIN / "parkour/outputs/omni_plan/task4/F19/lr"
THRESHOLDS = CAMP / "thresholds_site_v1.json"
SPLAY = "Isaac-Crab-Hex-Omni-Student-Play-v0"
EXPECT_EPISODES = 100
NOISE_EFFECT = 0.04
Z95 = 1.96
EPS = 1e-12


# ------------------------------------------------------------------------------------------- reused pipeline code
def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GR = _load(PIPE / "gate_read.py", "tp_gate_read")      # the same module names pipeline.py uses
L = GR.L                                               # tp_lib
TH = L.thresholds_mod()                                # tp_thresholds
SS = L.load_by_path(PIPE / "select_student.py", "tp_select_student")
PR = L.load_by_path(PIPE / "payload_read.py", "tp_payload_read")
F19_SPEC = L.load_yaml(T4 / "pipeline.yaml")
L.configure(F19_SPEC)                                  # its paths block: side22_classify, sh_kin
SEL = next(s for s in F19_SPEC["stages"] if s["id"] == "sel")
SEL_MARGIN = SEL["completion_margin"]
AT = _load(HERE / "attribution.py", "site_teacher_attribution")
#: the 15 training-only site knobs a gate / level row must never carry (DESIGN §8.6; pure, path-loaded)
SITE_STRIP_KEYS = frozenset(_load(EXPS.parent / "config" / "crab_hex" / "site_keys.py",
                                  "site_teacher_site_keys").eval_strip_keys())
SITEDR_SUFFIX = "_sitedr"                              # the report-only site-DR rows (DESIGN §8.4): exempt


class KeySetError(Exception):
    """An asserted pairing (equal key sets, expected episode count) failed -> verdict INVALID."""


# ------------------------------------------------------------------------------------------- rows
def row(lr: Path, name: str, scenario: str, es: int, *, role: str = "teacher", ckpt: str | None = None,
        env_file: str | None = None, task: str | None = SPLAY) -> dict:
    """Resolve one gate_row.sh / site_row.sh slot ``lr/name/scenario/seed00N/<stamp>`` and check it is the expected
    row (the s81 read-out's rule). ``ckpt``: absolute (exact) or a basename. status OK / MISSING / BAD."""
    slot = Path(lr) / name / scenario / f"seed{es:03d}"
    r = {"label": f"{name} {scenario} es{es}", "slot": str(slot), "stamp": None, "status": "MISSING", "problems": [],
         "notes": [], "role": role, "name": name, "scenario": scenario, "es": es}
    stamps = sorted(p for p in slot.glob("*") if p.is_dir()) if slot.is_dir() else []
    if not stamps:
        r["problems"].append("no stamp in slot")
        return r
    done = [p for p in stamps if not GR.stamp_complete_problems(p)]
    if len(done) > 1:
        r["status"] = "BAD"
        r["problems"].append(f"ambiguous slot: {len(done)} stamps ({', '.join(p.name for p in done)})")
        return r
    st = done[0] if done else stamps[-1]
    r["stamp"] = str(st)
    if len(stamps) > 1:
        r["notes"].append(f"{len(stamps)} stamps in the slot, {len(done)} complete; read {st.name}")
    pr = list(GR.stamp_complete_problems(st))
    try:
        rm = GR.run_meta(st)
        if rm.get("role") != role:
            pr.append(f"role {rm.get('role')} != {role}")
        if rm.get("scenario_id") != scenario:
            pr.append(f"scenario {rm.get('scenario_id')} != {scenario}")
        if task is not None and rm.get("task") != task:
            pr.append(f"task {rm.get('task')} != {task}")
        ck = str(rm.get("checkpoint"))
        r["checkpoint"] = ck
        if ckpt is not None and (ck != ckpt if "/" in ckpt else Path(ck).name != ckpt):
            pr.append(f"checkpoint {ck} != {ckpt}")
        r["checkpoint_sha256"] = rm.get("checkpoint_sha256")
        # one eval environment (PLAN Gates): no site DR / curriculum / reward / termination knob in the row's env
        leak = sorted(SITE_STRIP_KEYS & {str(k) for k in (rm.get("env_vars") or {})})
        if leak and scenario.endswith(SITEDR_SUFFIX):
            r["notes"].append(f"report-only site-DR row carries {leak}")
        elif leak:
            pr.append(f"training-only site keys in the eval env: {leak}")
    except Exception as e:  # noqa: BLE001
        pr.append(f"run_meta unreadable: {e}")
    tp = st / "tp_row.json"
    if tp.is_file():
        t = json.loads(tp.read_text())
        r["stripped_keys"] = t.get("stripped_keys")
        if int(t.get("rc", -1)) != 0:
            pr.append(f"tp_row rc {t.get('rc')}")
        if int(t.get("env_seed", es)) != es:
            pr.append(f"tp_row env_seed {t.get('env_seed')} != {es}")
        if env_file is not None and Path(str(t.get("env_file"))).name != env_file:
            pr.append(f"env_file {t.get('env_file')} != {env_file}")
    else:
        pr.append("no tp_row.json")
    cs = st / "code_state.json"
    if cs.is_file():
        c = json.loads(cs.read_text())
        r["code_sha"], r["eval_sha"] = c.get("code_sha"), c.get("eval_sha")
        if str(c.get("dirty")) != "False":
            pr.append(f"code_state dirty {c.get('dirty')}")
    else:
        pr.append("no code_state.json")
    r["problems"] = pr
    r["status"] = "OK" if not pr else "BAD"
    return r


def ok(*rows) -> bool:
    return all(x is not None and x["status"] == "OK" for x in rows)


def not_ok(*rows) -> list:
    return [f"{x['label']}: {x['status']} ({'; '.join(x['problems'])})" for x in rows if x is not None and
            x["status"] != "OK"]


def build_problems(*rows) -> list:
    """PLAN Gates, "one eval environment for every paired row": the rows of one comparison carry ONE ``code_sha``
    and ONE ``eval_sha`` (``code_state.json``). Anything else is an invalid pairing (verdict INVALID)."""
    builds = {}
    for x in rows:
        builds.setdefault((x.get("code_sha"), x.get("eval_sha")), []).append(x["label"])
    if len(builds) <= 1:
        return []
    return [f"paired rows at {len(builds)} builds (code_sha / eval_sha): " + "; ".join(
        f"{str(c)[:12]} / {str(e)[:12]}: {', '.join(lab)}" for (c, e), lab in builds.items())]


def episode_list(st: Path) -> list:
    """scenario_metrics episodes, asserted: count == unique env_index == run_meta num_envs (else KeySetError)."""
    st = Path(st)
    try:
        rm = GR.run_meta(st)
    except Exception:  # noqa: BLE001
        rm = {}
    want = int(rm.get("num_envs") or EXPECT_EPISODES)
    if rm.get("suite"):
        want = len(rm.get("env_index_map") or []) or want
    episodes = json.loads((st / "scenario_metrics.json").read_text())["episodes"]
    ids = [int(e["env_index"]) for e in episodes]
    if not (len(ids) == len(set(ids)) == want):
        raise KeySetError(f"{st}: {len(ids)} episodes, {len(set(ids))} unique env_index (want {want})")
    return episodes


def eps(r: dict) -> dict:
    """{env_index: completed} of an OK row (``thresholds.field_episodes``) after the count assertion."""
    episode_list(Path(r["stamp"]))
    return TH.field_episodes(Path(r["stamp"]))


def falls_of(r: dict) -> dict:
    """{env_index: fell} (termination_reason == fall)."""
    return {int(e["env_index"]): e["termination_reason"] == "fall" for e in episode_list(Path(r["stamp"]))}


def suite_surv(r: dict) -> dict:
    """{env_index: own-hold survival} of a suite row (``thresholds.suite_episodes``, in env_index_map order)."""
    st = Path(r["stamp"])
    rm = GR.run_meta(st)
    rows = TH.suite_episodes(st)
    ids = [int(m["env_index"]) for m in rm["env_index_map"]]
    if len(ids) != len(set(ids)) or len(ids) != len(rows):
        raise KeySetError(f"{st}: suite env_index_map not one row per unique env_index")
    return {i: bool(x["surv"]) for i, x in zip(ids, rows)}


def rate(d: dict) -> float:
    return float(sum(d.values()) / len(d))


def assert_keys(name: str, *ds) -> None:
    ks = [set(d) for d in ds]
    if any(k != ks[0] for k in ks[1:]):
        raise KeySetError(f"{name}: key sets differ ({[len(k) for k in ks]} keys; symmetric difference "
                          f"{sorted(set.union(*ks) - set.intersection(*ks), key=str)[:10]})")


def guarded(section: str, fn, *args, **kw) -> dict:
    try:
        return fn(*args, **kw)
    except KeySetError as e:
        return {"status": "INVALID", "why": [f"{section}: {e}"], "guarded": True}
    except Exception as e:  # noqa: BLE001
        return {"status": "INCOMPLETE", "why": [f"{section}: {type(e).__name__}: {e}"], "guarded": True,
                "error": traceback.format_exc()}


def paired(a: dict, b: dict, what: str) -> dict:
    """``a - b`` on equal key sets: rates, diff, SE (``paired_completion_se``), CI95, the noise flag."""
    assert_keys(what, a, b)
    va, vb = rate(a), rate(b)
    se = TH.paired_completion_se(a, b)
    d = va - vb
    return {"a": va, "b": vb, "diff": d, "se": se, "ci95": [d - Z95 * se, d + Z95 * se], "n": len(a),
            "le_noise": abs(d) <= NOISE_EFFECT + EPS}


def keyed(per: dict, fn=eps) -> dict:
    """``{(k, env_index): v}`` from ``{k: row}`` (k = es, or (scenario, es)) -- the pooled key set."""
    out = {}
    for k, r in per.items():
        out.update({((k if isinstance(k, tuple) else (k,)) + (e,)): v for e, v in fn(r).items()})
    return out


def status_of(*sts) -> str:
    return "INVALID" if "INVALID" in sts else "INCOMPLETE" if "INCOMPLETE" in sts else \
        "FAIL" if "FAIL" in sts else "PASS"


# ------------------------------------------------------------------------------------------- deep compare
def _norm(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def deep_diff(rec, got, path="", tol=EPS) -> list:
    """Every difference between a recorded JSON value and a recomputed one (numbers to ``tol``)."""
    out = []
    if isinstance(rec, dict) and isinstance(got, dict):
        for k in sorted(set(rec) | set(got), key=str):
            if k not in got:
                out.append(f"{path}/{k}: recorded only")
            elif k not in rec:
                out.append(f"{path}/{k}: recomputed only")
            else:
                out += deep_diff(rec[k], got[k], f"{path}/{k}", tol)
    elif isinstance(rec, list) and isinstance(got, list):
        if len(rec) != len(got):
            out.append(f"{path}: length {len(rec)} != {len(got)}")
        for i, (a, b) in enumerate(zip(rec, got)):
            out += deep_diff(a, b, f"{path}[{i}]", tol)
    elif isinstance(rec, bool) or isinstance(got, bool) or not (isinstance(rec, (int, float))
                                                                 and isinstance(got, (int, float))):
        if rec != got or isinstance(rec, bool) != isinstance(got, bool):     # a bool is never a number
            out.append(f"{path}: {str(rec)[:80]} != {str(got)[:80]}")
    elif not (math.isclose(rec, got, rel_tol=0.0, abs_tol=tol) or (math.isnan(rec) and math.isnan(got))):
        out.append(f"{path}: {rec!r} != {got!r} (|d| {abs(rec - got):.3g})")
    return out


# ------------------------------------------------------------------------------------------- --f19
F19_CKPTS = (27000, 28000, 29000, 30000, 30991)
F19_WINDOWS = ((27000, 28000, 29000), (28000, 29000, 30000), (29000, 30000, 30991))
#: the s81 read-out's independently computed numbers (its F19_EXPECT, verbatim)
F19_EXPECT = {
    "es1": {27000: 0.840, 28000: 0.900, 29000: 0.900, 30000: 0.740, 30991: 0.860},
    "se": {27000: 0.0454, 28000: 0.0444, 29000: 0.0448, 30000: 0.0509, 30991: 0.0433},
    "line": {27000: 0.7892, 28000: 0.7913, 29000: 0.7904, 30000: 0.7781, 30991: 0.7933},
    "clears": {27000: True, 28000: True, 29000: True, 30000: False, 30991: True},
    "window": {(27000, 28000, 29000): (0.8800, 0.0384, 0.8033, 3),
               (28000, 29000, 30000): (0.8467, 0.0382, 0.8037, 2),
               (29000, 30000, 30991): (0.8333, 0.0373, 0.8055, 2)},
    "pooled27000": (0.855, 0.870, 0.8062),
}


def sel_line(stu: dict, tst: dict, what: str) -> dict:
    """F19 sel's own completion line (``select_student.completion_pairs`` on one field row; keys asserted)."""
    assert_keys(what, stu, tst)
    p = next(x for x in SS.completion_pairs({"field_hard": stu}, {"field_hard": tst}, SEL_MARGIN)
             if x["row"] == "field_hard")
    if p.get("missing"):
        raise KeySetError(f"{what}: {p.get('why')}")
    return p


def f19_mode(lr: Path) -> dict:
    lr = Path(lr)
    state = json.loads((F19_DIR / "pipeline_state.json").read_text())
    rec_rows = json.loads((F19_DIR / "stage_reads" / "sel.rows.json").read_text())
    sel_gate = json.loads((F19_DIR / "gates" / "sel.json").read_text())
    plan = json.loads((F19_DIR / "plan.json").read_text())
    ts = state["tstar"]
    trained = plan["stages"][ts["stage"]]["trained"]
    tt = [c for c in trained if c in GR.TRANSLATE]
    th_rec = sel_gate["thresholds"]
    th_path = T4 / th_rec["file"]
    th = GR.Thresholds.load(th_path)
    th_doc = json.loads(th_path.read_text())
    lvl = int(SEL["prescreen_level"]["kg"])
    rows_spec = F19_SPEC["rows"]
    chk, rows = [], []

    def add(name, good, got):
        chk.append({"check": name, "ok": bool(good), "got": got})

    def slot(name, key):
        """row() on the F19 slot of a sel row key ``family@es`` (the caller checks it against sel.rows.json)."""
        fam, es = key.split("@")[0], int(key.split("@")[1])
        r = row(lr, name, rows_spec[fam]["scenario"], es, role=("teacher" if name.endswith("tstar") else "student"))
        rows.append(r)
        return r

    def recorded(rkey):
        return (rec_rows.get(rkey) or {}).get("stamp")

    # 1. prescreen records + ranking
    pres_rec = state["stages"]["sel"]["prescreen"]
    pres_got = {}
    for c in F19_CKPTS:
        cid = f"c{c}"
        stamps, lst = {}, {}
        for key in SEL["prescreen_rows"]:
            r = slot(f"T4F19_sel_{cid}", key)
            add(f"{cid}:{key} stamp == sel.rows.json", ok(r) and r["stamp"] == recorded(f"{cid}:{key}"), r["stamp"])
            stamps[key] = Path(r["stamp"]) if r["stamp"] else None
        for key in SEL["prescreen_level"]["rows"]:
            r = slot(f"T4F19_sel_{cid}_L{lvl:03d}", key)
            add(f"{cid}:{key}@L{lvl:03d} stamp == sel.rows.json",
                ok(r) and r["stamp"] == recorded(f"{cid}:{key}@L{lvl:03d}"), r["stamp"])
            lst[key] = Path(r["stamp"]) if r["stamp"] else None
        if any(v is None for v in (*stamps.values(), *lst.values())):
            add(f"{cid} prescreen rows present", False, None)
            continue
        fl = GR.floor_reads("sel", "student", {1: stamps["suite@1"]}, trained, th, env_seeds=(1,))
        lv = PR.level_reads(lst, th_doc, trained_translate=tt)
        fh = GR.completion([stamps[k] for k in SEL["prescreen_rows"] if k.startswith("field_hard")])
        cs = GR.cat_summary(stamps["suite@1"])
        devs = [abs((cs.get(x) or {}).get("ratio") - 1.0) for x in tt if (cs.get(x) or {}).get("ratio") is not None]
        got = {"iter": c, "ckpt": pres_rec[cid]["ckpt"],
               "misses": sum(1 for d in fl if not d.get("pass")) + len([x for x in lv["lines"]
                                                                       if x["id"].endswith(".es1") and not x["pass"]]),
               "field_hard": fh["rate"], "mean_abs_dev": (sum(devs) / len(devs)) if devs else None}
        pres_got[cid] = got
        dd = deep_diff(_norm(pres_rec[cid]), _norm(got))
        add(f"prescreen {cid} == pipeline_state (field_hard {got['field_hard']}, mean_abs_dev "
            f"{got['mean_abs_dev']:.12f}, misses {got['misses']})", not dd, dd[:4] or "equal")
    ranked = [f"c{p['iter']}" for p in SS.rank(list(pres_got.values()))]
    add("ranking == pipeline_state", ranked == state["stages"]["sel"]["ranked"], ranked)

    # 2. the c28000 full block (sel.json)
    cid = "c28000"
    blk_rec = sel_gate["blocks"][cid]
    stamps, tst = {}, {}
    for key in SEL["full_block_rows"]:
        r = slot(f"T4F19_sel_{cid}", key)
        add(f"{cid}:{key} stamp == sel.rows.json", ok(r) and r["stamp"] == recorded(f"{cid}:{key}"), r["stamp"])
        stamps[key] = Path(r["stamp"]) if r["stamp"] else None
        t = slot("T4F19_sel_tstar", key)
        add(f"tstar:{key} stamp == sel.rows.json", ok(t) and t["stamp"] == recorded(f"tstar:{key}"), t["stamp"])
        tst[key] = Path(t["stamp"]) if t["stamp"] else None
    smax = min(90, int(ts.get("max_stable") or 0))
    lstamps = {}
    for key in SEL["full_block_level_rows"]:
        r = slot(f"T4F19_sel_{cid}_L{smax:03d}", key)
        add(f"{cid}:{key}@L{smax:03d} stamp == sel.rows.json",
            ok(r) and r["stamp"] == recorded(f"{cid}:{key}@L{smax:03d}"), r["stamp"])
        lstamps[key] = Path(r["stamp"]) if r["stamp"] else None
    if all(v is not None for v in (*stamps.values(), *tst.values(), *lstamps.values())):
        dec = GR.walker_decisive("sel", stamps, trained, th, th_stage="student")
        stu_e, t_e = {}, {}
        for frow in SS.FIELD_ROWS:
            a, b = {}, {}
            ks = sorted(k for k in stamps if k.startswith(frow + "@"))
            for i, k in enumerate(ks):
                a.update({(i, e): v for e, v in TH.field_episodes(stamps[k]).items()})
                b.update({(i, e): v for e, v in TH.field_episodes(tst[k]).items()})
            stu_e[frow], t_e[frow] = a, b
        pairs = SS.completion_pairs(stu_e, t_e, SEL_MARGIN)
        for p in pairs:
            dec.append({"id": f"student.capability.completion.{p['row']}", "statistic": f"{p['row']} completion "
                        "vs T* on Student-Play", "value": p.get("student"), "line": p.get("line"),
                        "direction": ">=", "pass": p["pass"], "rate": None, "unvalidated": True,
                        "rate_note": "paired; a lower bound (no distillation-seed variance)", **p})
        watch = {"stable_at": smax, "level": PR.level_reads(lstamps, th_doc, trained_translate=tt)}
        sa = {int(k.split("@")[1]): TH.suite_episodes(Path(v)) for k, v in stamps.items() if k.startswith("suite@")}
        sb = {int(k.split("@")[1]): TH.suite_episodes(Path(v)) for k, v in tst.items() if k.startswith("suite@")}
        watch["tracking"] = SS.tracking_watch(sa, sb, trained)
        flags = watch["tracking"]["flags"]
        blk = {"cand": cid, "pass": all(d.get("pass") for d in dec), "gate0": [], "decisive": dec, "watch": watch,
               "watch_flags": flags, "verdict": GR.verdict_of(dec, [], watch_flags=flags)}
        dd = deep_diff(_norm(blk_rec), _norm(blk))
        add(f"sel.json block {cid} recomputed == recorded (deep, 1e-12; {len(dec)} decisive lines)", not dd,
            dd[:6] or "equal")
        for d in dec:
            r_ = next((x for x in blk_rec["decisive"] if x["id"] == d["id"]), None)
            add(f"sel {d['id']} value / line / pass", r_ is not None and not deep_diff(
                _norm({k: r_.get(k) for k in ("value", "line", "se_diff", "pass")}),
                _norm({k: d.get(k) for k in ("value", "line", "se_diff", "pass")})),
                (d.get("value"), d.get("line"), d.get("se_diff"), d.get("pass")))
        add("sel.json verdict", sel_gate["verdict"] == (GR.WATCH if flags else GR.PASS) and blk["pass"],
            blk["verdict"])
    else:
        add(f"{cid} full-block rows present", False, None)
    add("thresholds file sha256 == sel.json's", L.sha256_file(th_path) == th_rec["sha256"], th_rec["file"])

    # 3. the s81 read-out's independent field_hard numbers (this read-out's paired-line code)
    first = {c: row(lr, f"T4F19_sel_c{c}", "field_hard__omni", 1, role="student") for c in F19_CKPTS}
    es2 = {c: row(lr, f"T4F19_sel_c{c}", "field_hard__omni", 2, role="student") for c in F19_CKPTS}
    t1 = row(lr, "T4F19_sel_tstar", "field_hard__omni", 1)
    t2 = row(lr, "T4F19_sel_tstar", "field_hard__omni", 2)
    near = lambda a, b, tol: a is not None and abs(a - b) <= tol  # noqa: E731
    if ok(*first.values(), *es2.values(), t1, t2):
        e1 = eps(t1)
        per = {c: eps(first[c]) for c in F19_CKPTS}
        for c in F19_CKPTS:
            p = sel_line(per[c], e1, f"c{c} es1")
            add(f"c{c} es1 / SE_diff / line / clears (s81 numbers)",
                near(p["student"], F19_EXPECT["es1"][c], 5e-4) and near(p["se_diff"], F19_EXPECT["se"][c], 5e-5)
                and near(p["line"], F19_EXPECT["line"][c], 5e-5) and bool(p["pass"]) == F19_EXPECT["clears"][c],
                (p["student"], p["se_diff"], p["line"], p["pass"]))
        for w, (v, se, line, ncl) in F19_EXPECT["window"].items():
            means = {e: float(np.mean([float(per[c][e]) for c in w])) for e in e1}
            p = sel_line(means, e1, f"window {w}")
            nclear = sum(bool(sel_line(per[c], e1, "c")["pass"]) for c in w)
            add(f"window {w} (s81 numbers)", near(p["student"], v, 5e-5) and near(p["se_diff"], se, 5e-5)
                and near(p["line"], line, 5e-5) and nclear == ncl and bool(p["pass"]),
                (p["student"], p["se_diff"], p["line"], nclear))
        a = keyed({1: first[27000], 2: es2[27000]})
        b = keyed({1: t1, 2: t2})
        p = sel_line(a, b, "pooled c27000")
        v, t, line = F19_EXPECT["pooled27000"]
        add("pooled c27000 (s81 numbers)", near(p["student"], v, 5e-4) and near(p["tstar"], t, 5e-4)
            and near(p["line"], line, 5e-5), (p["student"], p["tstar"], p["line"]))
        pr = paired(keyed({1: first[28000], 2: es2[28000]}), b, "pooled c28000")
        gf = next(x for x in blk_rec["decisive"] if x["id"] == "student.capability.completion.field_hard")
        add("paired() pooled c28000 == sel.json field_hard (value, T*, SE_diff to 1e-12)",
            near(pr["a"], gf["value"], EPS) and near(pr["b"], gf["tstar"], EPS) and near(pr["se"], gf["se_diff"], EPS),
            (pr["a"], pr["b"], pr["se"]))
    else:
        add("field_hard rows OK", False, not_ok(*first.values(), *es2.values(), t1, t2))
    res = {"mode": "f19", "roots": {"f19_lr": str(lr), "f19_dir": str(F19_DIR), "thresholds": str(th_path)},
           "self_check": chk, "self_check_ok": all(c["ok"] for c in chk) and bool(chk),
           "rows": [{k: r.get(k) for k in ("label", "status", "stamp", "problems")} for r in rows]}
    return res


# ------------------------------------------------------------------------------------------- the campaign
def thresholds_template() -> dict:
    return {"schema": 1, "version": "site_v1", "frozen_at": None, "rows_root": None,
            "names": {"tstar": "SITE_tstar", "pilot": "SITE_pilot", "new": "SITE_new", "new_b": "SITE_newB"},
            "ckpts": {}, "ablate_suffix": "_flat", "primary": [], "blocker_row": "site_blockers__omni",
            "candidates": [], "history_rule_rows": [], "effect": NOISE_EFFECT,
            "stop0": {"completion_max": 0.60, "env_seeds": [1, 2], "validity_gap_max": 0.05,
                      "validity_rows": ["suite__omni", "field_light__omni"], "crash_force_rows": ["field_light__omni"],
                      "fk_reach": str(CAMP / "fk_reach.json"), "ladders": {}},
            "stop1": {"gain": 0.10, "ablation_gap": 0.10, "saliency_mult": 2.0, "field_hard_drop": 0.10,
                      "blocker_crash_drop": 0.10, "stall_level": 2.0, "stall_track": 0.4, "level_window": 100,
                      "slope_window": 1000, "slope_threshold": None, "env_seeds": [1, 2]},
            "gate_a": {"field_rows": {"field_hard__omni": [1, 2, 3, 4], "field_light__omni": [1, 2],
                                      "ring_obst__omni": [1, 2], "field_turn__omni": [1, 2]},
                       "floor": 0.05, "se_mult": 2.0,
                       "suite": {"scenario": "suite__omni", "env_seeds": [1], "trained_translate": [], "R": {},
                                 "Rg": {}, "se_mult": 3.0},
                       "side22": {"scenario": "side22_25lr__omni", "env_seed": 1},
                       "payload": {"line_kg": 135, "stage_read": None}},
            "gate_b": {"pooled_min": 0.20, "se_mult": 3.0, "ci_lb": 0.10, "per_row_min": 0.10, "track_line": {}},
            "gate_c": {"pooled_min": 0.20, "ci_lb": 0.10, "per_seed_min": 0.15, "over_tstar": 0.20,
                       "suite_gap_max": 0.05, "suite_scenario": "suite__omni"},
            "gate_d": {"contrast_mult": 2.0, "probes_dir": str(CAMP / "results" / "probes")},
            "gate_e": {"crash_n": None, "crash_floor": 0.04, "se_mult": 2.0, "abs_line": 0.10, "falls_floor": 0.05},
            "confirm": {"min": 0.15, "ci_lb": 0.05}}


class Ctx:
    """One read-out's inputs: the thresholds, the rows root, the cached row resolutions."""

    def __init__(self, th: dict, lr: Path):
        self.th, self.lr = th, Path(lr)
        self.names = th["names"]
        self.suffix = th.get("ablate_suffix", "_flat")
        self._rows = {}

    def r(self, who: str, scenario: str, es: int, *, ablated: bool = False) -> dict:
        sc = scenario + (self.suffix if ablated else "")
        key = (who, sc, es)
        if key not in self._rows:
            self._rows[key] = row(self.lr, self.names[who], sc, es, ckpt=(self.th.get("ckpts") or {}).get(who))
        return self._rows[key]

    def rows(self) -> list:
        return [{k: v.get(k) for k in ("label", "status", "stamp", "problems", "notes", "checkpoint", "code_sha",
                                        "eval_sha", "stripped_keys")} for v in self._rows.values()]


def _per(ctx, who, scenarios, ess, ablated=False) -> dict:
    return {(sc, es): ctx.r(who, sc, es, ablated=ablated) for sc in scenarios for es in ess}


def compare(ctx: Ctx, who_a: str, who_b: str, scenarios, ess, *, abl_a=False, abl_b=False, fn=eps) -> dict:
    """Pooled paired ``who_a - who_b`` over scenarios x env seeds (keys (scenario, es, env_index)) + per scenario
    + per env seed; status INCOMPLETE when a row is not OK, INVALID when the rows are not at one build."""
    A, B = _per(ctx, who_a, scenarios, ess, abl_a), _per(ctx, who_b, scenarios, ess, abl_b)
    if not ok(*A.values(), *B.values()):
        return {"status": "INCOMPLETE", "why": not_ok(*A.values(), *B.values())}
    bp = build_problems(*A.values(), *B.values())
    if bp:
        return {"status": "INVALID", "why": bp}
    a, b = keyed(A, fn), keyed(B, fn)
    out = {"status": "OK", "pooled": paired(a, b, f"{who_a} vs {who_b} pooled"), "per_row": {}, "per_es": {}}
    for sc in scenarios:
        out["per_row"][sc] = paired({k: v for k, v in a.items() if k[0] == sc}, {k: v for k, v in b.items()
                                                                                  if k[0] == sc}, sc)
    for es in ess:
        out["per_es"][f"es{es}"] = paired({k: v for k, v in a.items() if k[1] == es},
                                          {k: v for k, v in b.items() if k[1] == es}, f"es{es}")
    return out


def track_ratio_median(stamps: list) -> float | None:
    """Median over COMPLETED episodes of each episode's median translate tracking ratio (``holds[label].tracking.vx
    .ratio`` over the holds with speed > 0, move_turn excluded) -- the gate-b co-gate statistic."""
    vals = []
    for st in stamps:
        st = Path(st)
        rm = GR.run_meta(st)
        labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
        for e in json.loads((st / "scenario_metrics.json").read_text())["episodes"]:
            if e["termination_reason"] != "schedule_complete":
                continue
            ep = json.loads((st / "metrics" / f"episode_{int(e['env_index']):02d}.json").read_text())
            rs = [((ep["holds"].get(lab) or {}).get("tracking") or {}).get("vx", {}).get("ratio") for lab in labels]
            rs = [r for r in rs if r is not None]
            if rs:
                vals.append(float(np.median(rs)))
    return float(np.median(vals)) if vals else None


# ---- gate a
def gate_a(ctx: Ctx, who: str = "new", *, only=None, ess_override=None) -> dict:
    """Gate a's lines; ``only`` restricts to some field rows (+ ``"suite"``), ``ess_override`` replaces every field
    row's env seeds (seed B's replication reads field_hard on es1-2, PLAN Gates)."""
    g = ctx.th["gate_a"]
    out = {"lines": [], "status": None}
    for sc, ess in g["field_rows"].items():
        if only is not None and sc not in only:
            continue
        ess = list(ess_override) if ess_override is not None else ess
        c = compare(ctx, who, "tstar", [sc], ess)
        ln = {"id": f"a.{sc}", "rows": sc, "env_seeds": ess}
        if c["status"] != "OK":
            ln.update(status=c["status"], why=c["why"])                 # INCOMPLETE or INVALID
        else:
            p = c["pooled"]
            margin = max(g["floor"], g["se_mult"] * p["se"])
            ln.update(new=p["a"], tstar=p["b"], diff=p["diff"], se=p["se"], margin=margin, line=p["b"] - margin,
                      status="PASS" if p["a"] >= p["b"] - margin - EPS else "FAIL")
        out["lines"].append(ln)
    if only is None or "suite" in only:
        out["lines"] += gate_a_suite(ctx, who)
    if only is None:
        out["lines"].append(gate_a_side22(ctx, who))
        out["lines"].append(gate_a_payload(ctx))
    out["status"] = status_of(*[x["status"] for x in out["lines"]])
    return out


def gate_a_suite(ctx: Ctx, who: str) -> list:
    s = ctx.th["gate_a"]["suite"]
    A = {es: ctx.r(who, s["scenario"], es) for es in s["env_seeds"]}
    B = {es: ctx.r("tstar", s["scenario"], es) for es in s["env_seeds"]}
    if not ok(*A.values(), *B.values()):
        return [{"id": "a.suite", "status": "INCOMPLETE", "why": not_ok(*A.values(), *B.values())}]
    bp = build_problems(*A.values(), *B.values())
    if bp:
        return [{"id": "a.suite", "status": "INVALID", "why": bp}]
    rows = TH.zero_kg_suite_rows({es: TH.suite_episodes(Path(r["stamp"])) for es, r in A.items()},
                                 {es: TH.suite_episodes(Path(r["stamp"])) for es, r in B.items()},
                                 s["trained_translate"], s["R"], s["Rg"], translate="track_err")
    out = []
    for r in rows:
        if r.get("watch") or r.get("key") != "track_err":
            continue
        ln = {"id": f"a.suite.{r['statistic']}.{r['row']}", "new": r.get("head"), "tstar": r.get("p2a"),
              "worse_by": r.get("worse_by"), "se": r.get("se_diff"), "R": r.get("R")}
        if r.get("missing") or r.get("R") is None:
            ln.update(status="FAIL", why=r.get("R_source") or "missing")
        else:
            ln["margin"] = max(r["R"], s["se_mult"] * (r.get("se_diff") or 0.0))
            ln["status"] = "PASS" if r["worse_by"] <= ln["margin"] + EPS else "FAIL"
        out.append(ln)
    return out or [{"id": "a.suite", "status": "INCOMPLETE", "why": ["no track_err rows (trained_translate empty?)"]}]


def gate_a_side22(ctx: Ctx, who: str) -> dict:
    s = ctx.th["gate_a"]["side22"]
    r = ctx.r(who, s["scenario"], int(s["env_seed"]))
    if not ok(r):
        return {"id": "a.side22", "status": "INCOMPLETE", "why": not_ok(r)}
    cls = list(TH.side22_read(L.side22_mod(), Path(r["stamp"]))["class"])
    return {"id": "a.side22", "value": cls, "status": "PASS" if cls == ["FAST", "FAST"] else "FAIL"}


def gate_a_payload(ctx: Ctx) -> dict:
    p = ctx.th["gate_a"]["payload"]
    src = p.get("stage_read")
    if not src or not Path(src).is_file():
        return {"id": "a.payload", "status": "INCOMPLETE", "why": [f"no payload stage read ({src})"]}
    ms = json.loads(Path(src).read_text()).get("max_stable")
    return {"id": "a.payload", "max_stable": ms, "line_kg": p["line_kg"],
            "status": "PASS" if ms is not None and float(ms) >= float(p["line_kg"]) else "FAIL",
            "note": "135 kg is T*'s budget-bound level; a T*-equivalent fails it about 20 % of the time (PLAN item 15)"}


# ---- gate b / confirmation
def gate_b(ctx: Ctx, who: str = "new", ess=(1, 2), *, confirm: bool = False) -> dict:
    g, cf = ctx.th["gate_b"], ctx.th.get("confirm") or {}
    prim = ctx.th["primary"]
    c = compare(ctx, who, "tstar", prim, ess)
    out = {"rows": prim, "env_seeds": list(ess)}
    if c["status"] != "OK":
        return {**out, "status": c["status"], "why": c["why"]}         # INCOMPLETE or INVALID
    p = c["pooled"]
    out.update(pooled=p, per_row=c["per_row"])
    conds = {}
    if confirm:
        conds["pooled >= confirm.min"] = p["diff"] >= cf["min"] - EPS
        conds["CI lower > confirm.ci_lb"] = p["ci95"][0] > cf["ci_lb"]
    else:
        conds[f"pooled >= max({g['pooled_min']}, {g['se_mult']} SE)"] = p["diff"] >= max(g["pooled_min"],
                                                                                        g["se_mult"] * p["se"]) - EPS
        conds[f"CI lower >= {g['ci_lb']}"] = p["ci95"][0] >= g["ci_lb"] - EPS
        for sc, pr in c["per_row"].items():
            conds[f"{sc} >= {g['per_row_min']}"] = pr["diff"] >= g["per_row_min"] - EPS
        # co-gate: the new teacher's completed-episode median translate tracking ratio >= the frozen line
        track = {}
        for sc in prim:
            st = [ctx.r(who, sc, es)["stamp"] for es in ess]
            v = track_ratio_median(st)
            line = (g.get("track_line") or {}).get(sc)
            track[sc] = {"value": v, "line": line}
            conds[f"{sc} track ratio >= line"] = v is not None and line is not None and v >= line - EPS
        out["track"] = track
    out["conditions"] = conds
    out["status"] = "PASS" if all(conds.values()) else "FAIL"
    return out


# ---- gate c
def ablation_gap(ctx: Ctx, who: str, scenarios, ess) -> dict:
    return compare(ctx, who, who, scenarios, ess, abl_b=True)


def gate_c(ctx: Ctx, who: str = "new", ess=(1, 2), *, confirm: bool = False) -> dict:
    g, cf = ctx.th["gate_c"], ctx.th.get("confirm") or {}
    prim = ctx.th["primary"]
    new, tst = ablation_gap(ctx, who, prim, ess), ablation_gap(ctx, "tstar", prim, ess)
    out = {"rows": prim, "env_seeds": list(ess)}
    if new["status"] != "OK" or tst["status"] != "OK":
        return {**out, "status": status_of(*(x["status"] for x in (new, tst) if x["status"] != "OK")),
                "why": (new.get("why") or []) + (tst.get("why") or [])}
    p, pt = new["pooled"], tst["pooled"]
    out.update(new_gap=p, tstar_gap=pt, per_es=new["per_es"], per_row=new["per_row"])
    conds = {}
    if confirm:
        conds["gap >= confirm.min"] = p["diff"] >= cf["min"] - EPS
        conds["CI lower > confirm.ci_lb"] = p["ci95"][0] > cf["ci_lb"]
    else:
        conds[f"pooled gap >= {g['pooled_min']}"] = p["diff"] >= g["pooled_min"] - EPS
        conds[f"CI lower >= {g['ci_lb']}"] = p["ci95"][0] >= g["ci_lb"] - EPS
        for k, pe in new["per_es"].items():
            conds[f"{k} gap >= {g['per_seed_min']}"] = pe["diff"] >= g["per_seed_min"] - EPS
        conds[f"gap >= T* gap + {g['over_tstar']}"] = p["diff"] >= pt["diff"] + g["over_tstar"] - EPS
        sv = suite_gap(ctx, who, g["suite_scenario"], ess)
        out["validity_suite"] = sv
        conds[f"validity: suite gap <= {g['suite_gap_max']}"] = sv.get("status") == "OK" and \
            sv["pooled"]["diff"] <= g["suite_gap_max"] + EPS
    out["conditions"] = conds
    out["status"] = "PASS" if all(conds.values()) else "FAIL"
    if (out.get("validity_suite") or {}).get("status") == "INVALID":     # an invalid pairing is never a FAIL
        out["status"] = "INVALID"
    return out


def suite_gap(ctx: Ctx, who: str, scenario: str, ess) -> dict:
    """The ablation gap on the suite (own-hold survival, paired on (es, env_index))."""
    return compare(ctx, who, who, [scenario], ess, abl_b=True, fn=suite_surv)


# ---- gate d
def probes_file(ctx: Ctx, who: str, scenario: str, es: int) -> Path:
    return Path((ctx.th.get("gate_d") or {}).get("probes_dir") or CAMP / "results" / "probes") / \
        f"{ctx.names[who]}.{scenario}.es{es}.json"


def gate_d(ctx: Ctx, who: str = "new", ess=(1, 2)) -> dict:
    g = ctx.th["gate_d"]
    out = {"rows": {}, "rule": "per primary row: contrast(new) >= contrast_mult x contrast(T*) (probes.py, eval forward)"}
    sts = []
    for sc in ctx.th["primary"]:
        for es in ess:
            fa, fb = probes_file(ctx, who, sc, es), probes_file(ctx, "tstar", sc, es)
            rec = {"new": str(fa), "tstar": str(fb)}
            if not (fa.is_file() and fb.is_file()):
                rec.update(status="INCOMPLETE", why=["probe output missing"])
            else:
                ca = json.loads(fa.read_text())["saliency"].get("contrast")
                cb = json.loads(fb.read_text())["saliency"].get("contrast")
                rec.update(contrast_new=ca, contrast_tstar=cb)
                rec["status"] = ("INCOMPLETE" if ca is None or cb is None else
                                 "PASS" if ca >= g["contrast_mult"] * cb - EPS else "FAIL")
            out["rows"][f"{sc} es{es}"] = rec
            sts.append(rec["status"])
    out["status"] = status_of(*sts) if sts else "INCOMPLETE"
    return out


# ---- gate e
def attribution_of(ctx: Ctx, r: dict, crash_n) -> dict:
    return AT.attribute_row(Path(r["stamp"]), AT.kind_of_scenario(r["scenario"]), crash_n=crash_n)


def gate_e(ctx: Ctx, who: str = "new", ess=(1, 2)) -> dict:
    g = ctx.th["gate_e"]
    sc = ctx.th["blocker_row"]
    A = {es: ctx.r(who, sc, es) for es in ess}
    B = {es: ctx.r("tstar", sc, es) for es in ess}
    if not ok(*A.values(), *B.values()):
        return {"status": "INCOMPLETE", "why": not_ok(*A.values(), *B.values())}
    bp = build_problems(*A.values(), *B.values())
    if bp:
        return {"status": "INVALID", "why": bp}
    if g.get("crash_n") is None:
        return {"status": "INCOMPLETE", "why": ["gate_e.crash_n not frozen"]}
    ca, cb, fa, fb = {}, {}, {}, {}
    for es in ess:
        xa, xb = attribution_of(ctx, A[es], g["crash_n"]), attribution_of(ctx, B[es], g["crash_n"])
        for d, x in ((ca, xa), (cb, xb)):
            d.update({(es, int(e)): v["crash"] for e, v in x["crash"]["per_episode"].items()})
        fa.update({(es, e): v for e, v in falls_of(A[es]).items()})
        fb.update({(es, e): v for e, v in falls_of(B[es]).items()})
    pc, pf = paired(ca, cb, "crash new vs T*"), paired(fa, fb, "falls new vs T*")
    conds = {"crash <= T* + max(floor, se_mult SE)": pc["a"] <= pc["b"] + max(g["crash_floor"],
                                                                              g["se_mult"] * pc["se"]) + EPS,
             f"crash <= {g['abs_line']} (absolute)": pc["a"] <= g["abs_line"] + EPS,
             "falls <= T* + max(falls_floor, se_mult SE)": pf["a"] <= pf["b"] + max(g["falls_floor"],
                                                                                    g["se_mult"] * pf["se"]) + EPS}
    return {"status": "PASS" if all(conds.values()) else "FAIL", "crash": pc, "falls": pf, "conditions": conds,
            "rules_sha256": AT.rules_sha256(), "note": "completion is not gated (stopping is acceptable)"}


def gates_mode(ctx: Ctx, which: str) -> dict:
    if which == "es12":
        res = {"mode": "gates es12", "a": guarded("a", gate_a, ctx), "b": guarded("b", gate_b, ctx),
               "c": guarded("c", gate_c, ctx), "d": guarded("d", gate_d, ctx), "e": guarded("e", gate_e, ctx)}
    else:
        res = {"mode": "gates es34 (confirmation)",
               "b": guarded("b", gate_b, ctx, ess=(3, 4), confirm=True),
               "c": guarded("c", gate_c, ctx, ess=(3, 4), confirm=True)}
    res["verdicts"] = {k: v.get("status") for k, v in res.items() if isinstance(v, dict) and "status" in v}
    return res


def replication_mode(ctx: Ctx) -> dict:
    res = {"mode": "replication (seed B)", "b": guarded("b", gate_b, ctx, "new_b"),
           "c": guarded("c", gate_c, ctx, "new_b"), "e": guarded("e", gate_e, ctx, "new_b"),
           "a": guarded("a", gate_a, ctx, "new_b", only=("field_hard__omni", "suite"), ess_override=(1, 2))}
    res["verdicts"] = {k: v.get("status") for k, v in res.items() if isinstance(v, dict) and "status" in v}
    return res


# ---- STOP 0
def stop0_mode(ctx: Ctx) -> dict:
    s0 = ctx.th["stop0"]
    ess = s0["env_seeds"]
    res = {"mode": "stop0", "candidates": {}, "rules_sha256": AT.rules_sha256()}
    fk = json.loads(Path(s0["fk_reach"]).read_text()) if s0.get("fk_reach") and Path(s0["fk_reach"]).is_file() else None
    for sc in ctx.th["candidates"]:
        res["candidates"][sc] = guarded(sc, stop0_row, ctx, sc, ess, s0, fk)
    val = {}
    for sc in s0["validity_rows"]:
        fn = suite_surv if sc.startswith("suite") else eps
        c = compare(ctx, "tstar", "tstar", [sc], ess, abl_b=True, fn=fn)
        val[sc] = c if c["status"] != "OK" else {"status": "OK", "gap": c["pooled"],
                                                 "pass": c["pooled"]["diff"] <= s0["validity_gap_max"] + EPS}
    res["validity_control"] = val
    q = {}
    for sc in s0["crash_force_rows"]:
        for es in ess:
            r = ctx.r("tstar", sc, es)
            if ok(r):
                q[f"{sc} es{es}"] = guarded("crash quantiles", lambda rr: AT.attribute_row(
                    Path(rr["stamp"]), "field").get("crash_force_quantiles"), r)
    res["crash_force_quantiles"] = {"rule": "F_thr = max(50 N, 3 x p99 of non-foot |F_xy| on field_light outside fall "
                                            "windows) (DESIGN 11.3 item 1; main decides)", "reads": q}
    res["qualifying"] = [sc for sc, v in res["candidates"].items() if v.get("qualifies")]
    return res


def pooled_base_rate(bases: list) -> dict:
    """ONE base source per row: ``attribution.base_rate_of`` on the window counts of both sources summed over the
    env seeds (completed episodes' windows when the POOLED count reaches ``MIN_WINDOWS``, else every seed's
    fallback windows), never a mix of per-seed sources."""
    counts = {src: {k: sum(b["counts"][src][k] for b in bases) for k in ("windows", "hits")}
              for src in ("completed", "fallback")}
    return AT.base_rate_of(counts)


def stop0_row(ctx: Ctx, sc: str, ess, s0: dict, fk) -> dict:
    kind = AT.kind_of_scenario(sc)
    per = {es: ctx.r("tstar", sc, es) for es in ess}
    if not ok(*per.values()):
        return {"status": "INCOMPLETE", "why": not_ok(*per.values())}
    comp = keyed(per)
    falls = keyed(per, falls_of)
    attr = {es: AT.attribute_row(Path(r["stamp"]), kind, crash_n=(ctx.th.get("gate_e") or {}).get("crash_n"))
            for es, r in per.items()}
    fw = [a["falls"] for a in attr.values()]
    nf = sum(x["n_falls"] for x in fw)
    nfe = sum(x["n_fall_window_events"] for x in fw)
    pooled_base = pooled_base_rate([x["base"] for x in fw])
    fall_rate = nfe / nf if nf else None
    base = pooled_base["rate"]
    hazard = (fall_rate is not None and base is not None and fall_rate - base >= AT.HAZARD_RATE_MIN - EPS
              and base <= AT.BASE_MAX + EPS)
    vis = [a.get("scan_visibility") or {} for a in attr.values()]
    vn, vv = sum(v.get("n", 0) for v in vis), sum(v.get("visible", 0) for v in vis)
    gap = compare(ctx, "tstar", "tstar", [sc], ess, abl_b=True)
    trav = traversable(kind, sc, fk, s0.get("ladders") or {})
    tr = track_ratio_median([r["stamp"] for r in per.values()])
    conds = {f"T* pooled completion <= {s0['completion_max']}": rate(comp) <= s0["completion_max"] + EPS,
             "falls hazard-caused": bool(hazard), "traversable": trav.get("traversable") is True,
             "scan-visible": vn > 0 and vv > 0, "flat gap measured": gap["status"] == "OK"}
    return {"status": "OK", "kind": kind, "completion": rate(comp), "n": len(comp), "falls": sum(falls.values()),
            "fall_window_rate": fall_rate, "base_rate": base, "base_source": pooled_base["source"],
            "base": pooled_base, "base_sources_per_seed": [x["base"]["source"] for x in fw],
            "attribution": {f"es{es}": a["falls"] for es, a in attr.items()},
            "scan_visibility": {"n": vn, "visible": vv, "share": vv / vn if vn else None},
            "traversability": trav, "tstar_flat_gap": gap.get("pooled", gap), "tstar_track_ratio_median": tr,
            "conditions": conds, "qualifies": all(conds.values())}


#: kind -> the fk_reach.json caps key its ladder top is held to (None = no kinematic cap / not a candidate kind)
KIND_CAP = {"trench": "GAP_CAP_M", "ledge_down": "DROP_CAP_M", "ledge_up": "RISE_CAP_M", "terraces": "RISE_CAP_M",
            "straddle": "STRADDLE_CAP_M", "snags": "STRADDLE_CAP_M", "pits": None, "rubble": "RISE_CAP_M"}


def traversable(kind: str, sc: str, fk, ladders: dict) -> dict:
    """PLAN STOP 0 "the kind is traversable": not a blocker, not ramps (blind-traversable), and the row's ladder
    top (``ladders[kind]`` = {"top_m": value at the row's d_hi}, filled by main from the row's SITE_DIFF band and
    W1's ladder) within its fk_reach.json cap."""
    if kind in ("chests", "walls", "blockers"):
        return {"traversable": False, "why": "blocker (own gate)"}
    if kind == "ramps":
        return {"traversable": False, "why": "blind-traversable (never primary)"}
    if kind == "field":
        return {"traversable": True, "why": "legacy field row"}
    lad = ladders.get(kind) or {}
    cap_key = KIND_CAP.get(kind)
    if cap_key is None:
        return {"traversable": True, "why": f"{kind}: no kinematic cap (scatter: crossable between features)",
                "ladder": lad}
    caps = (fk or {}).get("caps") or {}
    cap = caps.get(cap_key)
    if lad.get("top_m") is None or cap is None:
        return {"traversable": None, "why": f"ladder top or {cap_key} missing (fk_reach.json / thresholds ladders)"}
    return {"traversable": bool(lad["top_m"] <= float(cap) + 1e-9), "top_m": lad["top_m"], "cap_key": cap_key,
            "cap_m": cap}


# ---- STOP 1
def tf_scalars(run_dir: Path, prefix: str = "Metrics/base_parkour/site_") -> dict:
    """{tag: (steps, values)} of every tfevents scalar whose tag starts with ``prefix``."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: PLC0415

    out = {}
    for f in sorted(Path(run_dir).glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            if tag.startswith(prefix):
                ev = ea.Scalars(tag)
                s, v = out.setdefault(tag, ([], []))
                s += [e.step for e in ev]
                v += [e.value for e in ev]
    return {k: (np.asarray(s), np.asarray(v, float)) for k, (s, v) in out.items()}


def stall_and_slope(sc: dict, s1: dict) -> dict:
    """Per kind: the STOP-1 stall rule (level mean of the last ``level_window`` its < stall_level AND track p50 <
    stall_track; blockers exempt) and the OLS level slope over the last ``slope_window`` its (extension rule)."""
    out = {}
    pre = "Metrics/base_parkour/"
    kinds = sorted({t.split("/")[-1] for t in sc if t.startswith(pre + "site_level/")})
    for k in kinds:
        st, lv = sc[pre + f"site_level/{k}"]
        o = np.argsort(st)
        st, lv = st[o], lv[o]
        last = st >= st.max() - s1["level_window"] + 1
        rec = {"level_last_mean": float(lv[last].mean())}
        tk = sc.get(pre + f"site_track_p50/{k}")
        if tk is not None:
            ts_, tv = tk
            rec["track_p50_last_mean"] = float(tv[ts_ >= ts_.max() - s1["level_window"] + 1].mean())
        win = st >= st.max() - s1["slope_window"] + 1
        if win.sum() >= 2:
            rec["slope_per_it"] = float(np.polyfit(st[win].astype(float), lv[win], 1)[0])
            thr = s1.get("slope_threshold")
            rec["rising"] = None if thr is None else bool(rec["slope_per_it"] > thr)
        if k in ("chests", "walls"):
            rec.update(tag="uninformative about behaviour (DESIGN 7.2); blockers exempt from the stall / slope rules",
                       stalled=None)
        else:
            rec["stalled"] = bool(rec["level_last_mean"] < s1["stall_level"] and
                                  rec.get("track_p50_last_mean", 1.0) < s1["stall_track"])
        out[k] = rec
    return out


def stop1_mode(ctx: Ctx, pilot_run: Path | None) -> dict:
    s1 = ctx.th["stop1"]
    ess = s1["env_seeds"]
    prim = ctx.th["primary"]
    res = {"mode": "stop1"}
    res["gain"] = guarded("gain", compare, ctx, "pilot", "tstar", prim, ess)
    res["ablation_gap"] = guarded("ablation gap", ablation_gap, ctx, "pilot", prim, ess)
    res["saliency"] = guarded("saliency", gate_d, ctx, "pilot", ess)
    res["field_hard"] = guarded("field_hard", compare, ctx, "pilot", "tstar", ["field_hard__omni"], ess)
    blk = {}
    for who in ("pilot", "tstar"):
        r = ctx.r(who, ctx.th["blocker_row"], 1)
        crash_n = (ctx.th.get("gate_e") or {}).get("crash_n")
        blk[who] = guarded(f"blocker {who}", lambda rr: attribution_of(ctx, rr, crash_n)["crash"], r) \
            if ok(r) else {"status": "INCOMPLETE", "why": not_ok(r)}
    res["blocker_crash_es1"] = blk
    if pilot_run is not None:
        res["curriculum"] = guarded("tfevents", lambda: stall_and_slope(tf_scalars(pilot_run), s1))
    # decision inputs (PLAN step 7): continue if any of the three, re-plan if all < half or field_hard < T* - 0.10
    g = (res["gain"].get("pooled") or {}).get("diff")
    a = (res["ablation_gap"].get("pooled") or {}).get("diff")
    ratios = [v["contrast_new"] / v["contrast_tstar"] for v in (res["saliency"].get("rows") or {}).values()
              if v.get("contrast_new") is not None and v.get("contrast_tstar")]
    sr = float(np.mean(ratios)) if ratios else None
    fh = (res["field_hard"].get("pooled") or {}).get("diff")
    res["decision_inputs"] = {
        "gain": g, "ablation_gap": a, "saliency_ratio_mean": sr, "field_hard_diff": fh,
        "continue_any": [n for n, v, t in (("gain", g, s1["gain"]), ("ablation_gap", a, s1["ablation_gap"]),
                                           ("saliency", sr, s1["saliency_mult"])) if v is not None and v >= t - EPS],
        "all_below_half": all(v is not None and v < t / 2 for v, t in ((g, s1["gain"]), (a, s1["ablation_gap"]),
                                                                       (sr, s1["saliency_mult"]))),
        "field_hard_below": fh is not None and fh < -s1["field_hard_drop"] - EPS,
        "blocker_crash_lower_by": ((blk["tstar"].get("crash_rate") or 0) - (blk["pilot"].get("crash_rate") or 0))
        if "crash_rate" in blk["pilot"] and "crash_rate" in blk["tstar"] else None}
    hr = ctx.th.get("history_rule_rows") or []
    if hr:
        gh = guarded("history gain", compare, ctx, "pilot", "tstar", hr, ess)
        ah = guarded("history gap", ablation_gap, ctx, "pilot", hr, ess)
        short = (gh.get("status") == "OK" and ah.get("status") == "OK" and gh["pooled"]["diff"] >= 0.10 - EPS
                 and ah["pooled"]["ci95"][1] < 0.10)
        res["history_rule"] = {"rows": hr, "gain": gh.get("pooled"), "gap": ah.get("pooled"),
                               "short_history": bool(short)}
    else:
        res["history_rule"] = {"rows": [], "short_history": False, "why": "no row qualifies: keep 10 frames"}
    return res


# ------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--f19", action="store_true", help="validate on F19's saved sel rows (exit 1 on a mismatch)")
    m.add_argument("--stop0", action="store_true")
    m.add_argument("--stop1", action="store_true")
    m.add_argument("--gates", choices=("es12", "es34"))
    m.add_argument("--replication", action="store_true")
    m.add_argument("--template", action="store_true", help="print the thresholds-file skeleton")
    ap.add_argument("--f19-lr", type=Path, default=F19_LR)
    ap.add_argument("--rows-root", type=Path, default=None)
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    ap.add_argument("--pilot-run", type=Path, default=None, help="the pilot's training run dir (tfevents)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.template:
        print(json.dumps(thresholds_template(), indent=1))
        return 0
    try:
        if a.f19:
            res = f19_mode(a.f19_lr)
        else:
            th = json.loads(a.thresholds.read_text())
            lr = a.rows_root or (Path(th["rows_root"]) if th.get("rows_root") else None)
            if lr is None:
                raise SystemExit("--rows-root (or the thresholds file's rows_root) is required")
            ctx = Ctx(th, lr)
            res = (stop0_mode(ctx) if a.stop0 else stop1_mode(ctx, a.pilot_run) if a.stop1 else
                   gates_mode(ctx, a.gates) if a.gates else replication_mode(ctx))
            res["roots"] = {"rows_root": str(lr), "thresholds": str(a.thresholds),
                            "thresholds_sha256": L.sha256_file(a.thresholds)}
            res["rows"] = ctx.rows()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 -- never die silently: write what failed
        res = {"error": traceback.format_exc()}
        print(res["error"], file=sys.stderr)
        if a.out:
            a.out.write_text(json.dumps(res, indent=1, default=str))
        return 3
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, default=str))
    if a.f19:
        for c in res["self_check"]:
            print(f"F19CHECK {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {str(c['got'])[:160]}")
        print(f"F19CHECK {'OK' if res['self_check_ok'] else 'MISMATCH'} "
              f"({sum(c['ok'] for c in res['self_check'])} / {len(res['self_check'])})")
        return 0 if res["self_check_ok"] else 1
    print(json.dumps({k: v for k, v in res.items() if k in ("mode", "verdicts", "qualifying", "decision_inputs",
                                                             "history_rule", "roots")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
