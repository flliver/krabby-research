#!/usr/bin/env python3
"""PLAN step 6 read-out of the s81 student test training (CPU; reads saved eval stamps and distill logs only).

    readout.py [--out JSON] [--md MD]            the s81 rows (queue_train_eval.sh) -- missing rows read MISSING
    readout.py --f19 [--out JSON] [--md MD]      the same no-regression code on F19's saved sel rows (validation:
                                                 reproduces the independently computed numbers, exit 1 if not)

Sections (PLAN step 6 "Read-out"; every rule is stated once, here, and in the PLAN):

1. NO REGRESSION (the result). Per checkpoint (+808 / +908 / +1008 = c26800 / c26900 / c27000): es1 completion of the
   checkpoint's FIRST launch, paired on env_index with T* es1 (n = 100); line = T* - max(0.05, 2 SE_diff), SE_diff =
   thresholds.paired_completion_se (default seed). The line is computed by F19's own sel code path
   (select_student.completion_pairs with the sel stage's completion_margin from pipeline.yaml: floor 0.05, se_mult 2,
   manifest_shape_split 0.0). At +1008 the repeat launch (``_rep``) is held to the FIRST launch's line; if the two
   launches fall on opposite sides the checkpoint is a miss ('straddle'). Window = per env_index the mean completion
   over the three first launches, paired with T* es1, SE = paired_completion_se on the per-env_index means (equal key
   sets ASSERTED; never 300 independent episodes), line of the same form. The FIELD_HARD RULE PASSES when the window
   clears AND >= 2 of 3 checkpoints clear. Every field_hard row must hold exactly the expected episode count (100, or
   run_meta num_envs) as that many UNIQUE env_index values, else the pairing is INVALID. If the +1008 repeat row is
   missing and the rule can no longer pass whatever it reads (window misses, or at most 1 checkpoint can still clear)
   the rule is FAIL (with a note); otherwise INCOMPLETE.
   Suite floors at +1008 (es1, 0 kg; the new rig's row only) through F19's sel code path (gate_read.floor_reads on the
   'student' floor lines of thresholds_v1_2.json: survival >= 0.9, tracking ratio >= 0.7 per trained translate
   category) ENTER the verdict: no_regression PASS = the field_hard rule PASSES AND the suite floors PASS. FAIL in
   either part is FAIL (it dominates); otherwise INVALID / INCOMPLETE in either part gives INVALID / INCOMPLETE. The
   field_hard rule's own sub-verdict is kept and shown separately (``field_hard_verdict``). The zero-depth control has
   no suite row, so its verdict is the field_hard rule alone (stated in the output). Report-only: +1008 pooled es1 +
   es2 vs T* es1 + es2 (keys (es, env_index); the F19 sel line).
2. NOISE: are the +1008 first and repeat launches bitwise-equal rows (v0_classes.row_digest), their completions, and
   the episodes whose completion differs. A between-launch difference is flagged; no difference <= 0.04 is an effect.
   Different env_index key sets between the two launches = INVALID (flagged).
3. USES THE CAMERAS (report-only): new-rig vs zero-depth on the window statistic (es1, per env_index means, SE =
   paired_completion_se on the paired means) and per checkpoint; the PLAN's interpretation flags; depth_actor_loss
   mean over the last 100 iterations, rig vs zero (C4.7 statistic). ``readable_as_use`` is True only when ALL hold:
   window status OK, rig - zero window difference > 0.04, beyond 2 SE, two process-state classes observed at +1008
   (class robustness testable), and the effect (> 0.04, same sign) present in both +1008 launch pairs; the failed
   conditions are printed.
4. HOLES@1 (report-only): rig student vs T* on the Student-Play holes rows, paired on env_index: schedule fraction
   survived (n_steps / 3675) and distance before fall (xy path length of root_pos_w over the episode's recorded steps;
   net xy displacement reported beside it), mean difference (rig - T*) with SE = paired_completion_se (paired
   bootstrap, n_boot 4000, default seed); completion shown, no line.

Verdicts: PASS / FAIL; INCOMPLETE when a row the verdict needs is missing, incomplete, ambiguous (more than one
complete stamp in a slot) or not the expected row (wrong checkpoint / role / scenario / env seed / env file, tp_row rc
!= 0, no or dirty code_state.json); INVALID when an asserted pairing fails (unequal env_index key sets, wrong episode
count, duplicate env_index). Nothing is dropped silently: every row read or missing is listed with its notes and
problems. The report-only sections (noise, cameras, depth_actor_loss, holes, pooled, suite floors' own reading) are
each guarded: an unexpected error there makes that section INCOMPLETE with the error text and never stops the read-out
of the result; the field_hard rule still raises / marks INVALID on its own key-set problems.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                     # 2026-10-27_s81_student/scripts
EXP = HERE.parent                                          # 2026-10-27_s81_student
EXPS = EXP.parent                                          # crab_hex_omni_task/experiments
PIPE = EXPS / "tools" / "pipeline"
T4 = EXPS / "2026-10-16_task4_pipeline"
OUTS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs")
S81 = OUTS / "s81_student"
F19_LR = OUTS / "omni_plan/task4/F19/lr"
TSTAR_CKPT = "model_25992.pt"
SPLAY = "Isaac-Crab-Hex-Omni-Student-Play-v0"
CATS = ["stand", "fwd", "side", "back", "diag", "turn", "move_turn"]     # queue_train_eval.sh CATS = F19 p3b trained
CKPTS = (26800, 26900, 27000)                                          # +808 / +908 / +1008
LAST = 27000
HOLES_PLANNED = 3675
NOISE_EFFECT = 0.04                                                    # PLAN: no difference <= 0.04 is an effect
EXPECT_EPISODES = 100                                                  # episodes per field_hard / holes row (num_envs)
EPS = 1e-12

# ------------------------------------------------------------------------------------------- reused pipeline code
import importlib.util  # noqa: E402  (every pipeline module is loaded by path, under pipeline.py's own names)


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
TH = L.thresholds_mod()                                # tp_thresholds: field_episodes, paired_completion_se
SS = L.load_by_path(PIPE / "select_student.py", "tp_select_student")
V0 = L.load_by_path(HERE / "v0_classes.py", "s81_v0_classes")
SPEC = L.load_yaml(T4 / "pipeline.yaml")
SEL_MARGIN = next(s for s in SPEC["stages"] if s["id"] == "sel")["completion_margin"]   # pipeline.yaml:760-763
THRESHOLDS = GR.Thresholds.load(T4 / SPEC["thresholds"]["file"])                       # thresholds_v1_2.json


class KeySetError(Exception):
    """An asserted pairing (equal env_index key sets) failed -> verdict INVALID."""


# ------------------------------------------------------------------------------------------- rows
def row(lr: Path, name: str, scenario: str, es: int, *, role: str, ckpt: str | None = None,
        env_file: str | None = None) -> dict:
    """Resolve one gate_row.sh slot ``lr/name/scenario/seed00N/<stamp>`` and check it is the expected row.

    ``ckpt``: an absolute checkpoint path (exact match) or a basename (basename match). status OK / MISSING / BAD.
    More than one COMPLETE stamp in the slot (a re-run) is ambiguous: the row is BAD and nothing is read (the newest is
    never picked silently); a single complete stamp beside incomplete ones is read, the others noted."""
    slot = Path(lr) / name / scenario / f"seed{es:03d}"
    r = {"label": f"{name} {scenario} es{es}", "slot": str(slot), "stamp": None, "status": "MISSING", "problems": [],
         "notes": [], "role": role}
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
        r["notes"].append(f"{len(stamps)} stamps in the slot, {len(done)} complete; read {st.name} "
                          f"(slot: {[p.name for p in stamps]})")
    pr = list(GR.stamp_complete_problems(st))
    try:
        rm = GR.run_meta(st)
        if rm.get("role") != role:
            pr.append(f"role {rm.get('role')} != {role}")
        if rm.get("scenario_id") != scenario:
            pr.append(f"scenario {rm.get('scenario_id')} != {scenario}")
        if rm.get("task") != SPLAY:
            pr.append(f"task {rm.get('task')} != {SPLAY}")
        ck = str(rm.get("checkpoint"))
        r["checkpoint"] = ck
        if ckpt is not None and (ck != ckpt if "/" in ckpt else Path(ck).name != ckpt):
            pr.append(f"checkpoint {ck} != {ckpt}")
        r["checkpoint_sha256"] = rm.get("checkpoint_sha256")
    except Exception as e:  # noqa: BLE001
        pr.append(f"run_meta unreadable: {e}")
    tp = st / "tp_row.json"
    if tp.is_file():
        t = json.loads(tp.read_text())
        if int(t.get("rc", -1)) != 0:
            pr.append(f"tp_row rc {t.get('rc')}")
        if int(t.get("env_seed", es)) != es:
            pr.append(f"tp_row env_seed {t.get('env_seed')} != {es}")
        if env_file is not None and Path(str(t.get("env_file"))).name != env_file:
            pr.append(f"env_file {t.get('env_file')} != {env_file}")
    elif env_file is not None:
        pr.append("no tp_row.json (env file unverifiable)")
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


def episode_list(st: Path) -> list:
    """The stamp's scenario_metrics.json episodes, asserted: number of episodes == number of UNIQUE env_index == the
    expected count (run_meta num_envs when present, else EXPECT_EPISODES). Anything else raises KeySetError (-> INVALID)
    -- a duplicated env_index would otherwise collapse silently in the {env_index: completed} dict."""
    st = Path(st)
    try:
        rm = GR.run_meta(st)
    except Exception:  # noqa: BLE001 -- row() already reports an unreadable run_meta
        rm = {}
    want = int(rm.get("num_envs") or EXPECT_EPISODES)
    episodes = json.loads((st / "scenario_metrics.json").read_text())["episodes"]
    ids = [int(e["env_index"]) for e in episodes]
    if not (len(ids) == len(set(ids)) == want):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise KeySetError(f"{st.parent.parent.parent.name} {st.parent.parent.name} es{st.parent.name[-3:]} ({st.name}): "
                          f"{len(ids)} episodes, {len(set(ids))} unique env_index (want {want} episodes = {want} unique"
                          f" env_index){f'; duplicated env_index {dup[:10]}' if dup else ''}")
    return episodes


def eps(r: dict) -> dict:
    """{env_index: completed bool} (thresholds.field_episodes) of an OK row, after episode_list's count / uniqueness
    assertion (KeySetError otherwise)."""
    episode_list(Path(r["stamp"]))
    return TH.field_episodes(Path(r["stamp"]))


def guarded(section: str, fn, *args, **kw) -> dict:
    """Run one report-only section; an unexpected error makes THAT section INCOMPLETE (error text kept) and never stops
    the read-out of the result. KeySetError is a section result too (INVALID), exactly as inside the sections."""
    try:
        return fn(*args, **kw)
    except KeySetError as e:
        return {"status": "INVALID", "why": [f"{section}: {e}"], "guarded": True}
    except Exception as e:  # noqa: BLE001
        return {"status": "INCOMPLETE", "why": [f"{section}: {type(e).__name__}: {e}"], "guarded": True,
                "error": traceback.format_exc()}


def rate(d: dict) -> float:
    return float(sum(d.values()) / len(d))


def assert_keys(name: str, *ds) -> None:
    ks = [set(d) for d in ds]
    if any(k != ks[0] for k in ks[1:]):
        raise KeySetError(f"{name}: env_index key sets differ ({[len(k) for k in ks]} keys; symmetric difference "
                          f"{sorted(set.union(*ks) - set.intersection(*ks))[:10]})")


def paired_line(stu: dict, tst: dict, what: str) -> dict:
    """F19 sel's own completion line: select_student.completion_pairs on one field row (keys asserted equal first)."""
    assert_keys(what, stu, tst)
    p = next(x for x in SS.completion_pairs({"field_hard": stu}, {"field_hard": tst}, SEL_MARGIN)
             if x["row"] == "field_hard")
    if p.get("missing"):
        raise KeySetError(f"{what}: {p.get('why')}")
    return {"value": p["student"], "tstar": p["tstar"], "se_diff": p["se_diff"], "margin": p["margin"],
            "binds": p["binds"], "line": p["line"], "clears": bool(p["pass"]), "n": len(stu)}


# ------------------------------------------------------------------------------------------- 1. no regression
def no_regression(first: dict, tstar1: dict, window: tuple, *, rep: dict | None, pool: dict | None,
                  tstar2: dict | None, suite: dict | None, rep_required: bool) -> dict:
    """``first`` {ckpt: row} (es1 first launches), ``rep`` {LAST: row} (the repeat launch), ``pool`` {es: row} of the
    last checkpoint, ``tstar1`` / ``tstar2`` T* es1 / es2 rows, ``suite`` the last checkpoint's suite es1 row (None =
    the suite floors are not part of this verdict: the zero-depth control and the F19 validation).

    ``field_hard_verdict`` is the field_hard rule alone; ``verdict`` = that rule AND the suite floors (when ``suite`` is
    given): FAIL in either part is FAIL, else INVALID / INCOMPLETE in either part is INVALID / INCOMPLETE, else PASS."""
    out = {"rule": "checkpoint clears when es1 completion (first launch, paired on env_index with T* es1) >= "
                   "T* - max(0.05, 2 SE_diff); +1008 repeat held to the first launch's line, opposite sides = miss "
                   "(straddle); window = per-env_index mean over the three first launches vs T* es1, same line form; "
                   "field_hard rule PASS = window clears AND >= 2 of 3 checkpoints clear; verdict PASS = that rule "
                   "PASSES AND (when read) the +1008 suite floors PASS; FAIL in either part is FAIL",
           "margin_cfg": SEL_MARGIN, "window": list(window), "rows": {}, "checkpoints": {}, "problems": []}
    rows_all = {f"c{c}": first.get(c) for c in window}
    rows_all["tstar_es1"] = tstar1
    if rep_required:
        rows_all[f"c{window[-1]}_rep"] = (rep or {}).get(window[-1])
    out["rows"] = {k: (v["stamp"] if v else None) for k, v in rows_all.items()}
    t1, t1_err = None, None
    if ok(tstar1):
        try:
            t1 = eps(tstar1)
        except KeySetError as e:
            t1_err = str(e)
    out["tstar_es1"] = rate(t1) if t1 else None
    for c in window:
        r = first.get(c)
        rec = {"row": r["stamp"] if r else None}
        if t1_err is not None:
            rec.update(status="INVALID", why=[t1_err])
            out["checkpoints"][f"c{c}"] = rec
            continue
        if not ok(r) or t1 is None:
            rec.update(status="INCOMPLETE", why=not_ok(r, tstar1) or ["T* es1 missing"])
            out["checkpoints"][f"c{c}"] = rec
            continue
        try:
            a = eps(r)
            rec.update(paired_line(a, t1, f"c{c} es1 vs T* es1"))
            rec["status"] = "clear" if rec["clears"] else "miss"
            if rep_required and c == window[-1]:
                rr = (rep or {}).get(c)
                if not ok(rr):
                    rec.update(status="INCOMPLETE", why=not_ok(rr) or ["repeat launch missing"], repeat_missing=True,
                               first_status="clear" if rec["clears"] else "miss")
                else:
                    b = eps(rr)
                    assert_keys(f"c{c} repeat vs T* es1", b, t1)
                    rv = rate(b)
                    rc = rv >= rec["line"] - EPS
                    rec["repeat"] = {"row": rr["stamp"], "value": rv, "clears_first_line": bool(rc)}
                    rec["status"] = ("clear" if rec["clears"] and rc else "miss" if not rec["clears"] and not rc
                                     else "straddle")
        except KeySetError as e:
            rec.update(status="INVALID", why=[str(e)])
        out["checkpoints"][f"c{c}"] = rec
    st = [out["checkpoints"][f"c{c}"]["status"] for c in window]
    out["n_clear"] = sum(s == "clear" for s in st)
    out["n_miss"] = sum(s in ("miss", "straddle") for s in st)
    # window statistic
    win = {"status": None}
    if t1_err is not None:
        win.update(status="INVALID", why=[t1_err])
    elif all(ok(first.get(c)) for c in window) and t1 is not None:
        try:
            per = {c: eps(first[c]) for c in window}
            assert_keys("window: the three first launches and T* es1", *per.values(), t1)
            means = {e: float(np.mean([float(per[c][e]) for c in window])) for e in t1}
            win.update(paired_line(means, t1, "window vs T* es1"))
            win["per_checkpoint"] = {f"c{c}": rate(per[c]) for c in window}
            win["status"] = "clear" if win["clears"] else "miss"
        except KeySetError as e:
            win.update(status="INVALID", why=[str(e)])
    else:
        win.update(status="INCOMPLETE", why=not_ok(*[first.get(c) for c in window], tstar1) or ["row missing"])
    out["window_stat"] = win
    if "INVALID" in st or win["status"] == "INVALID":
        v = "INVALID"
    elif win["status"] == "INCOMPLETE" or "INCOMPLETE" in st:
        v = "INCOMPLETE"
    else:
        v = "PASS" if (win["clears"] and out["n_clear"] >= 2) else "FAIL"
    wtxt = {"clear": "window clears", "miss": "window misses"}.get(win["status"], f"window {win['status']}")
    reason = (f"{wtxt}; {out['n_clear']} / {len(window)} checkpoints "
              f"clear ({', '.join(f'c{c} {s}' for c, s in zip(window, st))})")
    # a missing +1008 repeat row: if the rule cannot pass whatever it reads (window misses, or at most 1 checkpoint can
    # still clear), it is already a FAIL; otherwise INCOMPLETE as before
    ck_last = out["checkpoints"].get(f"c{window[-1]}", {})
    if v == "INCOMPLETE" and rep_required and ck_last.get("repeat_missing"):
        can = sum(out["checkpoints"][f"c{c}"]["status"] == "clear" or (
            out["checkpoints"][f"c{c}"]["status"] == "INCOMPLETE"
            and out["checkpoints"][f"c{c}"].get("first_status") != "miss") for c in window)
        if win["status"] == "miss" or can < 2:
            v = "FAIL"
            why = "window misses" if win["status"] == "miss" else f"at most {can} of {len(window)} checkpoints can clear"
            out["repeat_missing_note"] = (f"c{window[-1]} repeat launch row missing / not OK; the rule cannot pass "
                                          f"whatever it reads ({why})")
            reason += f"; {out['repeat_missing_note']}"
    out["field_hard_verdict"] = v
    out["field_hard_reason"] = reason
    # report-only: pooled es1 + es2 at the last checkpoint (keys (es, env_index); the F19 sel line)
    pl = {"status": None, "report_only": True}
    if pool is not None:
        need = [pool.get(1), pool.get(2), tstar1, tstar2]
        if ok(*need):
            try:
                a = {(es, e): v for es in (1, 2) for e, v in eps(pool[es]).items()}
                b = {(es, e): v for es, tr in ((1, tstar1), (2, tstar2)) for e, v in eps(tr).items()}
                pl.update(paired_line(a, b, f"c{window[-1]} es1+es2 vs T* es1+es2"))
                pl["status"] = "clear" if pl["clears"] else "miss"
            except KeySetError as e:
                pl.update(status="INVALID", why=[str(e)])
            except Exception as e:  # noqa: BLE001 -- report-only: never stops the result
                pl.update(status="INCOMPLETE", why=[f"pooled: {type(e).__name__}: {e}"])
        else:
            pl.update(status="INCOMPLETE", why=not_ok(*need) or ["row missing"])
        pl["rows"] = {"es1": need[0] and need[0]["stamp"], "es2": need[1] and need[1]["stamp"],
                      "tstar_es1": need[2] and need[2]["stamp"], "tstar_es2": need[3] and need[3]["stamp"]}
    out["pooled_last"] = pl
    if suite is None:
        out["suite_floors"] = {"status": "not read"}
        out["verdict"] = v
        out["pass_reason"] = f"field_hard rule {v}: {reason}; suite floors not part of this verdict"
    else:
        out["suite_floors"] = sf = suite_floors(suite)
        sv = sf["verdict"]
        out["verdict"] = ("FAIL" if "FAIL" in (v, sv) else "INVALID" if "INVALID" in (v, sv) else
                          "INCOMPLETE" if "INCOMPLETE" in (v, sv) else "PASS")
        out["pass_reason"] = f"field_hard rule {v}: {reason}; suite floors {sv}"
    return out


def suite_floors(r: dict) -> dict:
    """F19 sel's prescreen floor read (pipeline.ex_select: GR.floor_reads(sid, 'student', {1: suite@1}, trained, th,
    env_seeds=(1,))) on the +1008 suite es1 row; trained = the p3b list (= the stamp's trained_categories, checked).
    An unexpected error in the read makes the floors INCOMPLETE (error text kept); the field_hard rule is unaffected."""
    out = {"row": r["stamp"] if r else None, "rule": "student floor lines of thresholds_v1_2.json: translate "
           "survival >= 0.9 and tracking ratio >= 0.7 per trained translate category, es1",
           "thresholds": str(THRESHOLDS.path)}
    if not ok(r):
        out.update(verdict="INCOMPLETE", why=not_ok(r) or ["row missing"])
        return out
    try:
        tc = (GR.aggregate(Path(r["stamp"])).get("suite") or {}).get("trained_categories")
        out["stamp_trained_categories"] = tc
        if tc is not None and list(tc) != CATS:
            out.update(verdict="INCOMPLETE", why=[f"stamp trained_categories {tc} != {CATS}"])
            return out
        lines = GR.floor_reads("s81", "student", {1: Path(r["stamp"])}, CATS, THRESHOLDS, env_seeds=(1,))
        out["lines"] = [{k: d.get(k) for k in ("id", "statistic", "value", "line", "pass", "missing")} for d in lines]
        want = [f"s81.floor.{k}.{c}.es1" for c in CATS if c in GR.TRANSLATE for k in ("survival", "ratio")]
        gone = sorted(set(want) - {d["id"] for d in lines}) + [d["id"] for d in lines if d.get("missing")]
        if gone or len(lines) != len(want):
            out["verdict"] = "INCOMPLETE"
            out["why"] = [f"{len(lines)} floor lines (want {len(want)}: survival + ratio x fwd/side/back/diag); "
                          f"missing floor lines: {gone or 'none named (line count differs)'}"]
        else:
            out["verdict"] = "PASS" if all(d["pass"] for d in lines) else "FAIL"
    except Exception as e:  # noqa: BLE001
        out.update(verdict="INCOMPLETE", why=[f"suite floors: {type(e).__name__}: {e}"], error=traceback.format_exc())
    return out


# ------------------------------------------------------------------------------------------- 2. noise
def noise(first: dict, rep: dict, who: str) -> dict:
    out = {"student": who, "first": first and first["stamp"], "repeat": rep and rep["stamp"]}
    if not ok(first, rep):
        out.update(status="INCOMPLETE", why=not_ok(first, rep) or ["row missing"])
        return out
    try:
        (da, na), (db, nb) = V0.row_digest(Path(first["stamp"])), V0.row_digest(Path(rep["stamp"]))
    except Exception as e:  # noqa: BLE001
        out.update(status="INCOMPLETE", why=[f"digest: {e}"])
        return out
    try:
        a, b = eps(first), eps(rep)
    except KeySetError as e:
        out.update(status="INVALID", why=[str(e)], key_sets_equal=False,
                   flag=f"INVALID: {e}")
        return out
    if set(a) != set(b):     # the two launches must cover the same env_index set to be compared at all
        only = sorted(set(a) ^ set(b))
        out.update(status="INVALID", key_sets_equal=False, n_keys=[len(a), len(b)], bitwise_equal=False,
                   why=[f"first / repeat env_index key sets differ ({len(a)} vs {len(b)} keys; symmetric difference "
                        f"{only[:10]})"],
                   flag=f"KEY SETS DIFFER between the two +1008 launches ({who}): INVALID, no comparison made")
        return out
    diff_eps = sorted(e for e in set(a) & set(b) if a[e] != b[e])
    out.update(status="OK", bitwise_equal=(da == db and na == nb), digest_first=da[:16], digest_repeat=db[:16],
               n_raw=[na, nb], completion_first=rate(a), completion_repeat=rate(b),
               delta=rate(b) - rate(a), episodes_completion_differs=diff_eps,
               key_sets_equal=set(a) == set(b))
    out["flag"] = (None if out["bitwise_equal"] else
                   f"BETWEEN-LAUNCH DIFFERENCE: two process-state classes at +1008 ({who}); completion "
                   f"{rate(a):.3f} vs {rate(b):.3f} (delta {rate(b) - rate(a):+.3f}, {len(diff_eps)} episodes flip); "
                   f"both classes reported, no difference <= {NOISE_EFFECT} is read as an effect")
    return out


# ------------------------------------------------------------------------------------------- 3. uses the cameras
LOSS_RE = re.compile(r"^\s*(Mean depth_actor_loss loss|depth_actor_loss):\s*(\S+)\s*$")
ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")


def depth_loss(name: str) -> dict:
    """depth_actor_loss per iteration from the distill log of the run actually used (logs/<name>.run -> try name ->
    distill/<try>.log); mean over the last 100 iterations. Without a .run file the plain log is read PROVISIONALLY."""
    runf = S81 / "logs" / f"{name}.run"
    out = {"run_file": str(runf)}
    if runf.is_file():
        run = runf.read_text().strip()
        m = re.match(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_(.+)$", Path(run).name)
        tryname = m.group(1) if m else name
        out.update(run=run, try_name=tryname, status="OK")
    else:
        tryname = name
        out.update(status="PROVISIONAL", why=[f"no {runf.name} (distill not finished / failed); plain log read"])
    log = S81 / "distill" / f"{tryname}.log"
    out["log"] = str(log)
    if not log.is_file():
        out.update(status="MISSING", why=[f"no {log}"])
        return out
    it, vals, forms, dup = None, {}, {"mean": 0, "plain": 0}, 0
    for ln in log.read_text(errors="replace").splitlines():
        mi = ITER_RE.search(ln)
        if mi:
            it, out["planned_last"] = int(mi.group(1)), int(mi.group(2)) - 1
            continue
        ml = LOSS_RE.match(ln)
        if ml and it is not None:
            dup += it in vals
            vals[it] = float(ml.group(2))
            forms["mean" if ml.group(1).startswith("Mean") else "plain"] += 1
    if not vals:
        out.update(status="MISSING", why=["no depth_actor_loss lines"])
        return out
    its = sorted(vals)
    last = its[-100:]
    out.update(n_iterations=len(its), first_it=its[0], last_it=its[-1], forms=forms, duplicate_iterations=dup,
               last100_from=last[0], last100_n=len(last), last100_mean=float(np.mean([vals[i] for i in last])),
               last100_contiguous=(last[-1] - last[0] + 1 == len(last)))
    if out["status"] == "OK" and (len(last) < 100 or its[-1] != out.get("planned_last")):
        out["status"] = "INCOMPLETE"
        out.setdefault("why", []).append(f"log ends at {its[-1]} (planned {out.get('planned_last')}) or < 100 its")
    if not out["last100_contiguous"]:
        out["status"] = "INCOMPLETE"
        out.setdefault("why", []).append(f"last 100 iterations not contiguous ({last[0]}..{last[-1]}, {len(last)} its)")
    rerun = re.search(r"_r\d+$", tryname) is not None     # queue_train_eval.sh: a rerun is NAME_r2 (own log, from T*)
    if dup and not rerun:
        out["status"] = "INCOMPLETE"
        out.setdefault("why", []).append(f"{dup} duplicate iteration lines in a log that is not a rerun (restart / "
                                         f"append / resume: last occurrence kept, not trusted)")
    elif dup:
        out.setdefault("notes", []).append(f"{dup} duplicate iteration lines in the rerun log {tryname}.log")
    return out


def cameras(rig: dict, zero: dict, rep_rig, rep_zero, noise_rig: dict, noise_zero: dict) -> dict:
    out = {"report_only": True,
           "rules": ["a difference <= 0.04 is not read as an effect",
                     "a difference seen in only one process-state class is not read as camera use",
                     "a null does NOT show the cameras are unused (T* is barely scan-responsive; no omni row was "
                     "perception-limited in the Task-4 diagnostic)",
                     "detectable difference ~0.07 (2 SE), ~0.10 at 80 % power; distillation run-to-run variance is "
                     "unmeasured, so every between-run contrast understates its uncertainty"],
           "per_checkpoint": {}, "flags": []}
    for c in CKPTS:
        r, z = rig.get(c), zero.get(c)
        rec = {"rig": r and r["stamp"], "zero": z and z["stamp"]}
        if ok(r, z):
            try:
                a, b = eps(r), eps(z)
                assert_keys(f"c{c} rig vs zero", a, b)
                d, se = rate(a) - rate(b), TH.paired_completion_se(a, b)
                rec.update(status="OK", rig_value=rate(a), zero_value=rate(b), diff=d, se=se,
                           le_noise=abs(d) <= NOISE_EFFECT + EPS)
            except KeySetError as e:
                rec.update(status="INVALID", why=[str(e)])
        else:
            rec.update(status="INCOMPLETE", why=not_ok(r, z) or ["row missing"])
        out["per_checkpoint"][f"c{c}"] = rec
    w = {}
    rows = [rig.get(c) for c in CKPTS] + [zero.get(c) for c in CKPTS]
    if ok(*rows):
        try:
            pr = {c: eps(rig[c]) for c in CKPTS}
            pz = {c: eps(zero[c]) for c in CKPTS}
            assert_keys("window rig vs zero", *pr.values(), *pz.values())
            ks = sorted(pr[CKPTS[0]])
            mr = {e: float(np.mean([float(pr[c][e]) for c in CKPTS])) for e in ks}
            mz = {e: float(np.mean([float(pz[c][e]) for c in CKPTS])) for e in ks}
            d, se = rate(mr) - rate(mz), TH.paired_completion_se(mr, mz)
            w = {"status": "OK", "rig": rate(mr), "zero": rate(mz), "diff": d, "se": se, "z": d / se if se else None,
                 "beyond_2se": abs(d) > 2 * se, "le_noise": abs(d) <= NOISE_EFFECT + EPS}
        except KeySetError as e:
            w = {"status": "INVALID", "why": [str(e)]}
    else:
        w = {"status": "INCOMPLETE", "why": not_ok(*rows) or ["row missing"]}
    out["window"] = w
    # process-state classes at +1008: the rig - zero difference in each launch class
    cls = {"status": "INCOMPLETE"}
    if "INVALID" in (noise_rig.get("status"), noise_zero.get("status")):
        cls = {"status": "INVALID", "why": [f"{n.get('student', '?')}: {'; '.join(n.get('why', []))}"
                                            for n in (noise_rig, noise_zero) if n.get("status") == "INVALID"]}
    elif ok(rig.get(LAST), zero.get(LAST), rep_rig, rep_zero) and noise_rig.get("status") == "OK" and \
            noise_zero.get("status") == "OK":
        d1 = noise_rig["completion_first"] - noise_zero["completion_first"]
        d2 = noise_rig["completion_repeat"] - noise_zero["completion_repeat"]
        two = not (noise_rig["bitwise_equal"] and noise_zero["bitwise_equal"])
        both = abs(d1) > NOISE_EFFECT and abs(d2) > NOISE_EFFECT and (d1 > 0) == (d2 > 0)
        cls = {"status": "OK", "diff_first_launches": d1, "diff_repeat_launches": d2, "two_classes_seen": two,
               "effect_in_both_launch_pairs": both}
    out["c27000_launch_classes"] = cls
    # flags (text)
    f = out["flags"]
    if w.get("status") == "OK":
        if w["le_noise"]:
            f.append(f"window rig - zero = {w['diff']:+.3f} (<= {NOISE_EFFECT}): NOT read as an effect")
        elif w["diff"] < 0:
            f.append(f"window rig - zero = {w['diff']:+.3f}: zero-depth BETTER than the rig (not camera use)")
        else:
            f.append(f"window rig - zero = {w['diff']:+.3f} (SE {w['se']:.4f}, {'beyond' if w['beyond_2se'] else 'within'}"
                     f" 2 SE)")
        if not w["le_noise"] and cls.get("status") == "OK":
            if cls["two_classes_seen"] and not cls["effect_in_both_launch_pairs"]:
                f.append("the +1008 difference is seen in only one process-state class: NOT read as camera use")
            elif not cls["two_classes_seen"]:
                f.append("only one process-state class observed at +1008 (both launch pairs bitwise equal): "
                         "class robustness not testable")
        if w["le_noise"] or not w["beyond_2se"]:
            f.append("a null does NOT show the cameras are unused")
    # readable as camera use: ALL of these hold (each is a printed condition; a failed one is named in the output)
    w_ok, c_ok = w.get("status") == "OK", cls.get("status") == "OK"
    conds = {
        "window status OK": w_ok,
        f"window rig - zero difference > {NOISE_EFFECT}": bool(w_ok and w["diff"] > NOISE_EFFECT + EPS),
        "window difference beyond 2 SE": bool(w_ok and w["beyond_2se"]),
        "two process-state classes observed at +1008 (class robustness testable)": bool(c_ok and cls["two_classes_seen"]),
        f"effect (> {NOISE_EFFECT}, same sign) in both +1008 launch pairs": bool(
            c_ok and cls["effect_in_both_launch_pairs"] and cls["diff_first_launches"] > 0),
    }
    out["readable_as_use_conditions"] = conds
    out["readable_as_use_failed"] = [k for k, v in conds.items() if not v]
    out["readable_as_use"] = not out["readable_as_use_failed"]
    lr_, lz = (guarded(f"depth_actor_loss {n}", depth_loss, f"S81ST_{n}") for n in ("rig", "zero"))
    out["depth_actor_loss_last100"] = {"rig": lr_, "zero": lz}
    if lr_.get("last100_mean") is not None and lz.get("last100_mean") is not None:
        out["depth_actor_loss_last100"]["diff_rig_minus_zero"] = lr_["last100_mean"] - lz["last100_mean"]
    st = [w.get("status"), cls.get("status"), lr_.get("status"), lz.get("status")]
    out["status"] = ("INVALID" if "INVALID" in st else "OK" if all(s == "OK" for s in st) else "INCOMPLETE")
    return out


# ------------------------------------------------------------------------------------------- 4. holes
def holes_eps(r: dict) -> tuple[dict, list]:
    """Per env_index: frac (n_steps / 3675), dist (xy path length of root_pos_w), net (xy displacement), completed.
    The episode count / unique env_index assertion (episode_list) raises KeySetError; a missing raw file raises."""
    st = Path(r["stamp"])
    episodes = episode_list(st)
    rm = GR.run_meta(st)
    pr = []
    if int(rm.get("n_steps_planned") or -1) != HOLES_PLANNED:
        pr.append(f"n_steps_planned {rm.get('n_steps_planned')} != {HOLES_PLANNED}")
    out = {}
    for e in episodes:
        ei, n = int(e["env_index"]), int(e["n_steps"])
        f = st / "raw" / f"episode_{ei:02d}.npz"
        with np.load(f) as z:
            p = z["root_pos_w"][:, :2].astype(np.float64)
        if len(p) != n:
            pr.append(f"episode {ei}: raw length {len(p)} != n_steps {n}")
        out[ei] = {"frac": n / HOLES_PLANNED, "dist": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
                   "net": float(np.linalg.norm(p[-1] - p[0])), "completed": e["termination_reason"] == "schedule_complete",
                   "reason": e["termination_reason"]}
    return out, pr


def holes(rig: dict, tst: dict) -> dict:
    out = {"report_only": True, "rig": rig and rig["stamp"], "tstar": tst and tst["stamp"],
           "rule": "paired on env_index: schedule fraction survived (n_steps / 3675) and distance before fall (xy path "
                   "length of root_pos_w over the recorded steps), mean diff rig - T*, SE = paired_completion_se "
                   "(n_boot 4000, default seed); completion shown, no line"}
    if not ok(rig, tst):
        out.update(status="INCOMPLETE", why=not_ok(rig, tst) or ["row missing"])
        return out
    try:
        a, pa = holes_eps(rig)
        b, pb = holes_eps(tst)
        if pa or pb:
            out.update(status="INCOMPLETE", why=pa + pb)
            return out
        assert_keys("holes rig vs T*", a, b)
    except KeySetError as e:
        out.update(status="INVALID", why=[str(e)])
        return out
    except Exception as e:  # noqa: BLE001 -- report-only: a bad row (missing / unreadable raw file ...) never stops the result
        out.update(status="INCOMPLETE", why=[f"holes row loading: {type(e).__name__}: {e}"], error=traceback.format_exc())
        return out
    for k in ("frac", "dist", "net"):
        x = {e: a[e][k] for e in a}
        y = {e: b[e][k] for e in b}
        mx, my = float(np.mean(list(x.values()))), float(np.mean(list(y.values())))
        out[k] = {"rig": mx, "tstar": my, "diff": mx - my, "se": TH.paired_completion_se(x, y),
                  "rig_median": float(np.median(list(x.values()))), "tstar_median": float(np.median(list(y.values())))}
    out["completion"] = {"rig": rate({e: a[e]["completed"] for e in a}), "tstar": rate({e: b[e]["completed"] for e in b})}
    out["falls"] = {"rig": sum(a[e]["reason"] == "fall" for e in a), "tstar": sum(b[e]["reason"] == "fall" for e in b)}
    out["n"] = len(a)
    out["status"] = "OK"
    return out


# ------------------------------------------------------------------------------------------- modes
def s81_mode() -> dict:
    ev = S81 / "eval" / "lr"
    s3 = S81 / "step3" / "lr"
    runs = {}
    for who in ("rig", "zero"):
        f = S81 / "logs" / f"S81ST_{who}.run"
        runs[who] = f.read_text().strip() if f.is_file() else None

    def ck(who, c):
        return f"{runs[who]}/model_{c}.pt" if runs[who] else f"model_{c}.pt"

    FH, FHE = "field_hard__omni", "s81.field_hard.env"
    first = {w: {c: row(ev, f"S81ST_{w}_c{c}", FH, 1, role="student", ckpt=ck(w, c), env_file=FHE) for c in CKPTS}
             for w in ("rig", "zero")}
    es2 = {w: row(ev, f"S81ST_{w}_c{LAST}", FH, 2, role="student", ckpt=ck(w, LAST), env_file=FHE)
           for w in ("rig", "zero")}
    rep = {w: row(ev, f"S81ST_{w}_c{LAST}_rep", FH, 1, role="student", ckpt=ck(w, LAST), env_file=FHE)
           for w in ("rig", "zero")}
    suite = row(ev, f"S81ST_rig_c{LAST}", "suite__omni", 1, role="student", ckpt=ck("rig", LAST),
                env_file="s81.suite.env")
    hrig = row(ev, f"S81ST_rig_c{LAST}", "holes__omni", 1, role="student", ckpt=ck("rig", LAST),
               env_file="s81.holes.env")
    htst = row(ev, "S81ST_tstar", "holes__omni", 1, role="teacher", ckpt=TSTAR_CKPT, env_file="s81.holes.env")
    t1 = row(s3, "S81ST_tstar_fh", FH, 1, role="teacher", ckpt=TSTAR_CKPT, env_file=FHE)
    t2 = row(ev, "S81ST_tstar_fh", FH, 2, role="teacher", ckpt=TSTAR_CKPT, env_file=FHE)
    res = {"mode": "s81", "runs": runs, "tstar_pairing": "new-env T* rows (the step-3b anchor was NOT bitwise equal "
           "to the saved F19 row: LOG 2026-10-27 step 3); es1 = the step-3b anchor, es2 = the queue's --tstar-es2 row"}
    res["no_regression"] = {w: no_regression(first[w], t1, CKPTS, rep={LAST: rep[w]}, pool={1: first[w][LAST],
                                             2: es2[w]}, tstar2=t2, suite=(suite if w == "rig" else None),
                                             rep_required=True) for w in ("rig", "zero")}
    res["no_regression"]["result"] = res["no_regression"]["rig"]["verdict"]
    # report-only sections: each guarded, so one bad row there never stops the read-out of the result above
    res["noise"] = {w: guarded(f"noise {w}", noise, first[w][LAST], rep[w], w) for w in ("rig", "zero")}
    res["cameras"] = guarded("cameras", cameras, first["rig"], first["zero"], rep["rig"], rep["zero"],
                             res["noise"]["rig"], res["noise"]["zero"])
    res["holes"] = guarded("holes", holes, hrig, htst)
    allrows = [*first["rig"].values(), *first["zero"].values(), *es2.values(), *rep.values(), suite, hrig, htst, t1, t2]
    res["rows"] = [{k: r.get(k) for k in ("label", "status", "stamp", "problems", "notes", "checkpoint", "role",
                                          "code_sha", "eval_sha")} for r in allrows]
    good = [r for r in allrows if r["status"] == "OK"]
    stu = [r for r in good if r["role"] != "teacher"]
    tst = [r for r in good if r["role"] == "teacher"]
    res["code_shas"] = sorted({r.get("code_sha") for r in good if r.get("code_sha")})                 # student + T* rows
    res["code_shas_student"] = sorted({r.get("code_sha") for r in stu if r.get("code_sha")})
    res["eval_shas"] = sorted({(r.get("eval_sha") or "")[:8] for r in good})
    res["tstar_code_sha_differs"] = [{"row": r["label"], "code_sha": r.get("code_sha")} for r in tst
                                     if res["code_shas_student"] and r.get("code_sha") not in res["code_shas_student"]]
    if len(res["code_shas"]) > 1:
        res.setdefault("flags", []).append(f"rows (student + T*) ran under {len(res['code_shas'])} code_sha values")
    if res["tstar_code_sha_differs"]:
        res.setdefault("flags", []).append("T* row(s) with a code_sha that differs from the student rows' "
                                           f"({[x['row'] + ' ' + str(x['code_sha'])[:8] for x in res['tstar_code_sha_differs']]}"
                                           f" vs {[s[:8] for s in res['code_shas_student']]})")
    if any(e != "9fe964d7" for e in res["eval_shas"]):
        res.setdefault("flags", []).append(f"eval_sha {res['eval_shas']} (expected 9fe964d7 only)")
    return res


F19_CKPTS = (27000, 28000, 29000, 30000, 30991)
F19_WINDOWS = ((27000, 28000, 29000), (28000, 29000, 30000), (29000, 30000, 30991))
F19_EXPECT = {  # computed independently earlier (task statement)
    "es1": {27000: 0.840, 28000: 0.900, 29000: 0.900, 30000: 0.740, 30991: 0.860},
    "se": {27000: 0.0454, 28000: 0.0444, 29000: 0.0448, 30000: 0.0509, 30991: 0.0433},
    "line": {27000: 0.7892, 28000: 0.7913, 29000: 0.7904, 30000: 0.7781, 30991: 0.7933},
    "clears": {27000: True, 28000: True, 29000: True, 30000: False, 30991: True},
    "window": {(27000, 28000, 29000): (0.8800, 0.0384, 0.8033, "PASS", 3),
               (28000, 29000, 30000): (0.8467, 0.0382, 0.8037, "PASS", 2),
               (29000, 30000, 30991): (0.8333, 0.0373, 0.8055, "PASS", 2)},
    "pooled27000": (0.855, 0.870, 0.8062),
}


def f19_mode() -> dict:
    lr = F19_LR
    FH = "field_hard__omni"
    first = {c: row(lr, f"T4F19_sel_c{c}", FH, 1, role="student", ckpt=f"model_{c}.pt") for c in F19_CKPTS}
    es2 = {c: row(lr, f"T4F19_sel_c{c}", FH, 2, role="student", ckpt=f"model_{c}.pt") for c in F19_CKPTS}
    t1 = row(lr, "T4F19_sel_tstar", FH, 1, role="teacher", ckpt=TSTAR_CKPT)
    t2 = row(lr, "T4F19_sel_tstar", FH, 2, role="teacher", ckpt=TSTAR_CKPT)
    suite = row(lr, "T4F19_sel_c28000", "suite__omni", 1, role="student", ckpt="model_28000.pt")
    res = {"mode": "f19", "windows": {}}
    for w in F19_WINDOWS:
        res["windows"]["/".join(f"c{c}" for c in w)] = no_regression(
            first, t1, w, rep=None, pool={1: first[w[-1]], 2: es2[w[-1]]}, tstar2=t2, suite=None, rep_required=False)
    res["pooled"] = {f"c{c}": no_regression(first, t1, (c,), rep=None, pool={1: first[c], 2: es2[c]}, tstar2=t2,
                                            suite=None, rep_required=False)["pooled_last"] for c in F19_CKPTS}
    res["suite_floors_c28000"] = suite_floors(suite)
    # self-check against the independent numbers and F19's own recorded gate (gates/sel.json, c28000 block)
    chk = []

    def near(a, b, tol):
        return a is not None and abs(a - b) <= tol

    cps = {}
    for w in res["windows"].values():
        cps.update(w["checkpoints"])
    for c in F19_CKPTS:
        p = cps[f"c{c}"]
        chk.append((f"c{c} es1", near(p.get("value"), F19_EXPECT["es1"][c], 5e-4), p.get("value")))
        chk.append((f"c{c} SE_diff", near(p.get("se_diff"), F19_EXPECT["se"][c], 5e-5), p.get("se_diff")))
        chk.append((f"c{c} line", near(p.get("line"), F19_EXPECT["line"][c], 5e-5), p.get("line")))
        chk.append((f"c{c} clears", p.get("clears") == F19_EXPECT["clears"][c], p.get("clears")))
    for w, (v, se, line, verdict, ncl) in F19_EXPECT["window"].items():
        r = res["windows"]["/".join(f"c{c}" for c in w)]
        ws = r["window_stat"]
        chk.append((f"window {w} value", near(ws.get("value"), v, 5e-5), ws.get("value")))
        chk.append((f"window {w} SE", near(ws.get("se_diff"), se, 5e-5), ws.get("se_diff")))
        chk.append((f"window {w} line", near(ws.get("line"), line, 5e-5), ws.get("line")))
        chk.append((f"window {w} verdict", r["verdict"] == verdict and r["n_clear"] == ncl,
                    f"{r['verdict']} {r['n_clear']}/3"))
    p = res["pooled"]["c27000"]
    v, t, line = F19_EXPECT["pooled27000"]
    chk.append(("pooled c27000", near(p.get("value"), v, 5e-4) and near(p.get("tstar"), t, 5e-4)
                and near(p.get("line"), line, 5e-5), (p.get("value"), p.get("tstar"), p.get("line"))))
    g = json.loads((T4 / "F19/gates/sel.json").read_text())["blocks"]["c28000"]
    gd = {d["id"]: d for d in g["decisive"]}
    gf = gd["student.capability.completion.field_hard"]
    p = res["pooled"]["c28000"]
    chk.append(("pooled c28000 == gates/sel.json", near(p.get("value"), gf["value"], 1e-12)
                and near(p.get("line"), gf["line"], 1e-12) and near(p.get("se_diff"), gf["se_diff"], 1e-12),
                (p.get("value"), p.get("line"), p.get("se_diff"))))
    for ln in res["suite_floors_c28000"].get("lines") or []:
        rid = ln["id"].replace("s81.", "sel.", 1)
        chk.append((f"suite {rid} == gates/sel.json", rid in gd and near(ln["value"], gd[rid]["value"], 1e-12)
                    and ln["pass"] == gd[rid]["pass"], ln["value"]))
    res["self_check"] = [{"check": n, "ok": bool(o), "got": gv} for n, o, gv in chk]
    res["self_check_ok"] = all(o for _, o, _ in chk) and res["suite_floors_c28000"].get("verdict") == "PASS"
    return res


# ------------------------------------------------------------------------------------------- markdown
def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{d}f}"
    return str(x)


def md_noreg(nr: dict, title: str) -> list:
    sf_ = nr.get("suite_floors") or {}
    if sf_.get("verdict"):
        head = (f"#### {title} — no regression: **{nr['verdict']}** = field_hard rule **{nr['field_hard_verdict']}** "
                f"({nr['field_hard_reason']}) AND suite floors **{sf_['verdict']}**")
    else:
        head = (f"#### {title} — no regression: **{nr['verdict']}** = field_hard rule alone "
                f"({nr['field_hard_reason']}); suite floors not part of this verdict")
    L_ = [head, "",
          "Verdict = the field_hard rule (window clears AND ≥ 2 of 3 checkpoints clear) AND the +1008 suite floors "
          "when read; FAIL in either part is FAIL, INVALID / INCOMPLETE in either part carries through.", "",
          f"T* es1 = {f(nr.get('tstar_es1'))}; line = T* − max(0.05, 2·SE_diff) (F19 sel `completion_pairs`).", "",
          "| read | es1 completion | T* | SE_diff | margin | line | status |", "|---|---|---|---|---|---|---|"]
    for c, p in nr["checkpoints"].items():
        st = p["status"]
        if p.get("repeat"):
            st += f" (first {'clears' if p['clears'] else 'misses'}; repeat {f(p['repeat']['value'])} " \
                  f"{'clears' if p['repeat']['clears_first_line'] else 'misses'})"
        if p.get("why"):
            st += " — " + "; ".join(p["why"])[:200]
        L_.append(f"| {c} first launch | {f(p.get('value'))} | {f(p.get('tstar'))} | {f(p.get('se_diff'), 4)} | "
                  f"{f(p.get('margin'), 4)} | {f(p.get('line'), 4)} | {st} |")
    w = nr["window_stat"]
    L_.append(f"| window ({'/'.join(f'c{c}' for c in nr['window'])}, per-env_index mean) | {f(w.get('value'), 4)} | "
              f"{f(w.get('tstar'))} | {f(w.get('se_diff'), 4)} | {f(w.get('margin'), 4)} | {f(w.get('line'), 4)} | "
              f"{w['status']}{(' — ' + '; '.join(w['why'])[:200]) if w.get('why') else ''} |")
    p = nr["pooled_last"]
    if p.get("status") is not None:
        L_.append(f"| report-only: c{nr['window'][-1]} pooled es1+es2 | {f(p.get('value'))} | {f(p.get('tstar'))} | "
                  f"{f(p.get('se_diff'), 4)} | {f(p.get('margin'), 4)} | {f(p.get('line'), 4)} | {p['status']}"
                  f"{(' — ' + '; '.join(p['why'])[:200]) if p.get('why') else ''} |")
    L_.append("")
    sf = nr.get("suite_floors") or {}
    if sf.get("verdict"):
        L_ += md_suite(sf)
    return L_


def md_suite(sf: dict, at: str = "+1008", in_verdict: bool = True) -> list:
    L_ = [f"Suite floors at {at} (es1, F19 sel `floor_reads`; "
          f"{'part of the no-regression verdict' if in_verdict else 'validation only'}): **{sf['verdict']}**"
          + (f" — {'; '.join(sf['why'])}" if sf.get("why") else ""), ""]
    if sf.get("lines"):
        L_ += ["| line | value | floor | pass |", "|---|---|---|---|"]
        L_ += [f"| {d['statistic']} | {f(d['value'], 4)} | {f(d['line'], 2)} | {f(d['pass'])} |" for d in sf["lines"]]
        L_.append("")
    return L_


def to_md(res: dict) -> str:
    L_ = []
    if res["mode"] == "f19":
        L_ += ["### F19 validation (saved sel rows)", ""]
        for k, nr in res["windows"].items():
            L_ += md_noreg(nr, f"F19 window {k}")
        L_ += ["| F19 pooled es1+es2 | student | T* | SE_diff | line | status |", "|---|---|---|---|---|---|"]
        L_ += [f"| {c} | {f(p.get('value'))} | {f(p.get('tstar'))} | {f(p.get('se_diff'), 4)} | {f(p.get('line'), 4)} | "
               f"{p.get('status')} |" for c, p in res["pooled"].items()]
        L_ += ["", *md_suite(res["suite_floors_c28000"], "F19 c28000", in_verdict=False),
               f"Self-check: **{'OK' if res['self_check_ok'] else 'MISMATCH'}** "
               f"({sum(c['ok'] for c in res['self_check'])} / {len(res['self_check'])})", ""]
        return "\n".join(L_)
    nr = res["no_regression"]
    L_ += ["### PLAN step 6 read-out", "", f"T* pairing: {res['tstar_pairing']}.", ""]
    L_ += md_noreg(nr["rig"], "New rig (M_ZED_S2_E1) — THE RESULT")
    L_ += md_noreg(nr["zero"], "Zero-depth control (same field_hard rule, for reference; no suite row for this arm)")
    return "\n".join(L_ + md_guard("Noise", md_noise, res) + md_guard("Uses the cameras", md_cameras, res["cameras"])
                     + md_guard("holes@1", md_holes, res["holes"]) + md_guard("Rows", md_rows, res)) + "\n"


def md_guard(name: str, fn, *args) -> list:
    """One section's markdown; a rendering error there is printed in its place and never loses the other sections."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        return [f"#### {name}: markdown rendering failed ({type(e).__name__}: {e})", ""]


def md_noise(res: dict) -> list:
    L_ = ["#### Noise: +1008 first vs repeat launch", "",
          "| student | bitwise equal | first | repeat | delta | episodes flipping | flag |", "|---|---|---|---|---|---|---|"]
    for w, n in res["noise"].items():
        if n["status"] != "OK":
            L_.append(f"| {w} | {n['status']} | — | — | — | — | {n.get('flag') or ''}"
                      f"{'; ' if n.get('flag') else ''}{'; '.join(n.get('why', []))[:300]} |")
        else:
            L_.append(f"| {w} | {f(n['bitwise_equal'])} | {f(n['completion_first'])} | {f(n['completion_repeat'])} | "
                      f"{n['delta']:+.3f} | {len(n['episodes_completion_differs'])} | {n['flag'] or '—'} |")
    return L_ + [""]


def md_cameras(c: dict) -> list:
    if "per_checkpoint" not in c:        # the section itself failed (guarded): status + error text only
        return [f"#### Uses the cameras (report-only): {c['status']}", "", "; ".join(c.get("why", []))[:400], ""]
    L_ = ["", f"#### Uses the cameras (report-only): {c['status']}", "",
          "| read | rig | zero | rig − zero | SE | ≤ 0.04 |", "|---|---|---|---|---|---|"]
    for k, p in c["per_checkpoint"].items():
        L_.append(f"| {k} es1 | {f(p.get('rig_value'))} | {f(p.get('zero_value'))} | "
                  f"{(format(p['diff'], '+.3f')) if p.get('diff') is not None else '—'} | {f(p.get('se'), 4)} | "
                  f"{f(p.get('le_noise')) if p.get('status') == 'OK' else p['status']} |")
    w = c["window"]
    L_.append(f"| window (per-env_index mean) | {f(w.get('rig'), 4)} | {f(w.get('zero'), 4)} | "
              f"{(format(w['diff'], '+.4f')) if w.get('diff') is not None else '—'} | {f(w.get('se'), 4)} | "
              f"{f(w.get('le_noise')) if w.get('status') == 'OK' else w['status']} |")
    cl = c["c27000_launch_classes"]
    if cl.get("status") == "OK":
        L_.append(f"| c27000 first / repeat launch pairs | | | {cl['diff_first_launches']:+.3f} / "
                  f"{cl['diff_repeat_launches']:+.3f} | | two classes seen: {f(cl['two_classes_seen'])} |")
    elif cl.get("why"):
        L_.append(f"| c27000 first / repeat launch pairs | | | | | {cl['status']}: {'; '.join(cl['why'])[:200]} |")
    dl = c["depth_actor_loss_last100"]
    L_.append(f"| depth_actor_loss, mean of last 100 its | {f(dl['rig'].get('last100_mean'), 4)} | "
              f"{f(dl['zero'].get('last100_mean'), 4)} | {f(dl.get('diff_rig_minus_zero'), 4)} | | "
              f"rig {dl['rig']['status']}, zero {dl['zero']['status']} |")
    for who in ("rig", "zero"):
        if dl[who].get("why") or dl[who].get("notes"):
            L_.append(f"| depth_actor_loss {who} | | | | | {'; '.join(dl[who].get('why', []) + dl[who].get('notes', []))[:250]} |")
    L_ += ["", f"**readable_as_use: {'yes' if c['readable_as_use'] else 'NO'}**"
           + ("" if c["readable_as_use"] else " — failed conditions: " + "; ".join(c["readable_as_use_failed"])),
           "Flags: " + ("; ".join(c["flags"]) if c["flags"] else "—"),
           "Rules: " + " / ".join(c["rules"]), ""]
    return L_


def md_holes(h: dict) -> list:
    L_ = [f"#### holes@1 (report-only, Student-Play, rig c27000 vs T*): {h['status']}", ""]
    if h["status"] == "OK":
        L_ += ["| statistic (paired, n = %d) | rig | T* | rig − T* | SE |" % h["n"], "|---|---|---|---|---|",
               f"| schedule fraction survived (n_steps / 3675) | {f(h['frac']['rig'])} | {f(h['frac']['tstar'])} | "
               f"{h['frac']['diff']:+.3f} | {f(h['frac']['se'], 4)} |",
               f"| distance before fall, xy path (m) | {f(h['dist']['rig'], 2)} | {f(h['dist']['tstar'], 2)} | "
               f"{h['dist']['diff']:+.2f} | {f(h['dist']['se'], 2)} |",
               f"| net xy displacement (m) | {f(h['net']['rig'], 2)} | {f(h['net']['tstar'], 2)} | "
               f"{h['net']['diff']:+.2f} | {f(h['net']['se'], 2)} |",
               f"| completion (shown, no line) | {f(h['completion']['rig'])} | {f(h['completion']['tstar'])} | | |",
               f"| falls | {h['falls']['rig']} | {h['falls']['tstar']} | | |", ""]
    else:
        L_ += ["; ".join(h.get("why", []))[:400], ""]
    return L_


def md_rows(res: dict) -> list:
    L_ = ["#### Rows", "", "| row | status | stamp | code_sha / eval_sha | problems; notes |", "|---|---|---|---|---|"]
    for r in res["rows"]:
        sha = f"{(r.get('code_sha') or '—')[:8]} / {(r.get('eval_sha') or '—')[:8]}" if r.get("code_sha") or r.get("eval_sha") \
            else "—"
        L_.append(f"| {r['label']} | {r['status']} | {Path(r['stamp']).name if r['stamp'] else '—'} | {sha} | "
                  f"{'; '.join(list(r['problems']) + [f'note: {n}' for n in r['notes']]) or '—'} |")
    if res.get("flags"):
        L_ += ["", "Flags: " + "; ".join(res["flags"])]
    return L_


def main(argv=None) -> int:
    global S81
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--f19", action="store_true", help="validate on F19's saved sel rows")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    ap.add_argument("--s81-root", type=Path, default=None, help=f"outputs root holding eval/lr, step3/lr, logs, distill "
                    f"(default {S81}; a scratch fixture tree for testing)")
    a = ap.parse_args(argv)
    if a.s81_root is not None:
        S81 = a.s81_root
    try:
        res = f19_mode() if a.f19 else s81_mode()
    except Exception:  # noqa: BLE001 -- never die silently: write what failed
        res = {"mode": "f19" if a.f19 else "s81", "error": traceback.format_exc()}
        print(res["error"], file=sys.stderr)
        if a.out:
            a.out.write_text(json.dumps(res, indent=1, default=str))
        return 3
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, default=str))
    md = to_md(res)
    if a.md:
        a.md.write_text(md)
    if a.f19:
        for c in res["self_check"]:
            print(f"F19CHECK {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['got']}")
        print(f"F19CHECK {'OK' if res['self_check_ok'] else 'MISMATCH'}")
        print(md)
        return 0 if res["self_check_ok"] else 1
    nr = res["no_regression"]
    print(md)
    rg = nr["rig"]
    print(f"S81READOUT no_regression={nr['result']} (= field_hard_rule={rg['field_hard_verdict']} AND "
          f"suite_floors={rg['suite_floors'].get('verdict')}; {rg['field_hard_reason']}) "
          f"cameras={res['cameras']['status']} readable_as_use={res['cameras'].get('readable_as_use')} "
          f"holes={res['holes']['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
