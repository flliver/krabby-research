#!/usr/bin/env python3
"""PLAN step 8 (CPU, offline): audit ``pipeline_site.yaml`` against F19's spec -- every difference must be a declared
PLAN / CHARTER change -- and audit the files ``TP/pipeline.py gen`` wrote from it. Exit 1 on any failing line.

    spec_audit.py                 the spec + generated-file audits (no Isaac, no GPU, no write)
    spec_audit.py --row-dry       + one site-stage gate row and one p3b payload-level row composed by pipeline.py's own
                                  row_job / row_launch and printed by ``gate_row.sh`` with TP_ROW_DRY=1 (nothing
                                  waits, nothing launches), checked for the row_strip and the v2 carry

pipeline.py's own VERBATIM lineage check cannot hold here (every overlay carries the PLAN's v2 key; the site stage its
terrain / task / DR keys), so this script carries that guarantee transitively:

1. F19's overlays are its shipped lineage overlays (``pipeline.lineage_problems`` on F19's spec: sha256 + verbatim).
2. Each stage here = F19's stage with EXACTLY the declared delta (:data:`DELTA`), field by field, key order included.
3. Every other top-level block is F19's, except the declared additions (carry_env, runs, thresholds path, lock). The
   spec, its threshold_inputs.yaml and its lock live under chain/, and the lock pins nothing under the campaign's
   scripts/ (review 2026-10-29 F4 / F5).
4. The generated env files differ from F19's generated files by exactly the declared keys, the site stage's training
   process env differs from the smoked chain path (``envs/smoke_chain.train.env``) only in the CHARTER 2026-10-29
   edge decision, and p3b's from the pilot's (``envs/pilot.train.env``) only in v2 + site DR.
5. The declared-but-not-executable blocks (``site_extension``, ``seed_b``, ``step9_handoff``, ``preflight``,
   ``pin_blockers``, ``budget``) carry the frozen numbers: the slope rule = thresholds_site_v1.json stop1 over exactly
   the hazard columns (site_raster.SITE_KIND_POLICY cross / void), the field_hard line = thresholds_v1_2.json's, the
   reader's sha256, the step-9 payload read = the file gate_payload writes.
6. The reduced preflight spec (``preflight/pipeline_preflight.yaml``, derived by make_preflight.py) trains exactly the
   chain's stages (base, overlay / overlay_from, payload, row_strip byte for byte, generated env files byte-equal) and
   differs only in the declared reductions.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                      # CAMP/chain
CAMP = HERE.parent                                          # 2026-10-28_site_teacher
EXPS = CAMP.parent                                          # crab_hex_omni_task/experiments
PIPE = EXPS / "tools" / "pipeline"
T4 = EXPS / "2026-10-16_task4_pipeline"
F19_SPEC = T4 / "pipeline.yaml"
F19_ENVS = T4 / "F19" / "envs"
SPEC = HERE / "pipeline_site.yaml"
PRE_SPEC = HERE / "preflight" / "pipeline_preflight.yaml"
SITE_TH = CAMP / "thresholds_site_v1.json"
READER = HERE / "site_ext_trigger.py"
SITE_RASTER = EXPS.parent / "mdp" / "site_raster.py"
STEP6 = CAMP / "scripts" / "step6_envs.py"
TSTAR_CKPT = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
                  "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt")

V2 = {"KRABBY_OMNI_OBS_LAYOUT": "v2"}
EVAL_ADD = {"KRABBY_OMNI_OBS_LAYOUT": "v2", "KRABBY_OMNI_HIST_FRAMES": "10"}   # run_phases.EVAL_CARRY under v2
GEOM = "KRABBY_FLAT_TERRAIN_GEOM"
PHASE1 = ("s1", "c4", "c5", "c6", "c6x")
SITE = "p2a"
PAYLOAD = ("p3a", "p3b")
ORDER = [*PHASE1, SITE, *PAYLOAD, "tstar"]
#: stage fields that may differ from F19's (beyond the overlay, checked separately)
FREE_FIELDS = {"lineage", "notes", "row_strip"}
FORBIDDEN_IN_SITE_OVERLAY = ("KRABBY_EDGE_W", "KRABBY_SITE_EDGE_W", "KRABBY_SITE_IMPACT", "KRABBY_SITE_MIX",
                             "KRABBY_SITE_DIFF", "KRABBY_OMNI_HIST_FRAMES", "KRABBY_OMNI_SCAN_ABLATE")
#: top-level blocks that must equal F19's verbatim
SAME_TOP = ("plant", "N_p", "chain_name", "row_timeout_s", "paths", "decision_rule_source", "payload", "row_lists",
            "rows", "bundled_s1", "x_rule", "live")


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load(PIPE / "pipeline.py", "tp_pipeline")              # loads tp_lib / tp_gate_read under pipeline.py's names
L, GR = P.L, P.GR
S6 = _load(STEP6, "site_teacher_step6_envs")
SR = _load(SITE_RASTER, "site_teacher_site_raster")
MP = _load(HERE / "make_preflight.py", "site_teacher_make_preflight")


def sha256(p: Path) -> str:
    import hashlib  # noqa: PLC0415
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.lines, self.fails = [], 0

    def rep(self, ok: bool, what: str, info="") -> bool:
        self.fails += 0 if ok else 1
        self.lines.append(f"  {'PASS' if ok else 'FAIL'} {what}{(': ' + str(info)) if info != '' else ''}")
        return ok


def env_diff(a: dict, b: dict) -> dict:
    """{key: (a value, b value)} over the keys whose values differ (None = absent)."""
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def site_overlay_want(f19_ov: dict) -> list:
    """The site stage's overlay as declared: F19 p2a's, GEOM field -> site in place, then v2, the STOP-0 task doses
    (step6_envs.PILOT_TASK: no 5 cm edge term) and site DR (step6_envs.SITE_DR), in that order."""
    items = [(k, ("site" if k == GEOM else v)) for k, v in f19_ov.items()]
    assert dict(f19_ov).get(GEOM) == "field"
    return items + list(V2.items()) + list(S6.PILOT_TASK.items()) + list(S6.SITE_DR.items())


def audit_spec(a: Audit, spec, f19) -> None:
    d, fd = spec.d, f19.d
    # 1. F19's overlays = the shipped lineage overlays (sha256 + verbatim): the base this spec is derived from
    lp = P.lineage_problems(f19)
    a.rep(not lp, "F19's spec overlays are its shipped lineage overlays (pipeline.lineage_problems on F19)", lp or "")
    a.rep("lineage" not in d, "no `lineage` block (the overlays are F19's + declared deltas; this audit replaces it)")
    a.rep((d.get("base_spec") or {}).get("file") == str(F19_SPEC.relative_to(EXPS)),
          "base_spec.file names F19's spec", (d.get("base_spec") or {}).get("file"))
    # 2. stages
    ids = [s["id"] for s in d["stages"]]
    a.rep(ids == ORDER, "stage order s1 c4 c5 c6 c6x p2a(site) p3a p3b tstar", ids)
    strip = list(P.eval_strip_keys())
    a.rep(len(strip) == 15, "site_keys.eval_strip_keys() has 15 keys", len(strip))
    for sid in ORDER:
        if sid not in spec._by_id:
            continue
        st, fs = copy.deepcopy(spec.stage(sid)), copy.deepcopy(f19.stage(sid))
        if sid in PHASE1:
            ov, fov = st.pop("overlay"), fs.pop("overlay")
            a.rep(list(ov.items()) == list(fov.items()) + list(V2.items()),
                  f"{sid}: overlay = F19's VERBATIM (order kept) + KRABBY_OMNI_OBS_LAYOUT=v2 appended",
                  env_diff(fov, ov) if list(ov.items()) != list(fov.items()) + list(V2.items()) else "")
            a.rep("row_strip" not in st, f"{sid}: no row_strip (F19's DR stage)")
        elif sid == SITE:
            ov, fov = st.pop("overlay"), fs.pop("overlay")
            want = site_overlay_want(fov)
            a.rep(list(ov.items()) == want, f"{sid}: overlay = F19 p2a's with GEOM field->site in place + v2 + "
                  f"STOP-0 task doses {sorted(S6.PILOT_TASK)} + site DR (8 keys), in that order",
                  env_diff(dict(want), ov) if list(ov.items()) != want else "")
            bad = sorted(k for k in FORBIDDEN_IN_SITE_OVERLAY if k in ov)
            a.rep(not bad, f"{sid}: no legacy EDGE_W override, no 5 cm edge term, no impact, no SITE_MIX / SITE_DIFF "
                  "(default mix), no history / ablation knob", bad or "")
            a.rep(st.pop("iters") == 8000 + 3000 and fs.pop("iters") == 5000,
                  f"{sid}: iters 11000 = PLAN 8000 + the one +3000 extension, applied unconditionally (F19 p2a: 5000)")
        else:
            a.rep("overlay" not in st and st.get("overlay_from") == SITE if sid in PAYLOAD else True,
                  f"{sid}: overlay_from the site stage" if sid in PAYLOAD else f"{sid}: no overlay")
        if sid == "tstar":
            c, fc = st.pop("candidates"), fs.pop("candidates")
            se, fse = st.pop("settled"), fs.pop("settled")
            a.rep(c == [x for x in fc if x != "p3c"] and se == [x for x in fse if x != "p3c"],
                  "tstar: F19's candidates / settled minus p3c", {"candidates": c, "settled": se})
        if sid in (SITE, *PAYLOAD):
            a.rep(st.get("row_strip") == strip, f"{sid}: row_strip = site_keys.eval_strip_keys() (15, in order)")
        rest = {k: v for k, v in st.items() if k not in FREE_FIELDS}
        frest = {k: v for k, v in fs.items() if k not in FREE_FIELDS}
        diff = sorted(k for k in set(rest) | set(frest) if rest.get(k) != frest.get(k))
        a.rep(not diff, f"{sid}: every other field (kind, base, iters, resume, eval, categories, floor, chain_keys, "
              "gate, needs, payload_kg, ...) = F19's", {k: (frest.get(k), rest.get(k)) for k in diff} or "")
    gone = [s["id"] for s in fd["stages"] if s["id"] not in ids]
    a.rep(gone == ["p3c", "st", "sel", "sn", "sh", "sn_ref", "sh_ref", "bundle"],
          "removed stages = p3c + the student / stand / bundle stages exactly", gone)
    # 3. top-level blocks
    for k in SAME_TOP:
        a.rep(d.get(k) == fd.get(k), f"top-level `{k}` = F19's")
    st_d = {k: v for k, v in (d.get("stand") or {}).items() if k != "notes"}
    a.rep(st_d == fd.get("stand"), "top-level `stand` = F19's (+ a notes line)")
    ce, fce = copy.deepcopy(d["carry_env"]), copy.deepcopy(fd["carry_env"])
    ce.pop("notes"), fce.pop("notes")
    fce["common"] = {**fce["common"], **V2}
    fce["forbidden_prefixes"] = fce["forbidden_prefixes"] + ["KRABBY_SITE_"]
    a.rep(ce == fce, "carry_env = F19's + common KRABBY_OMNI_OBS_LAYOUT=v2 + forbidden prefix KRABBY_SITE_")
    th = spec.thresholds_path().resolve()
    a.rep(th == (T4 / "thresholds_v1_2.json").resolve() and d["thresholds"] == {**fd["thresholds"], "file":
          d["thresholds"]["file"]}, "thresholds = F19's committed thresholds_v1_2.json (version v1.2), in place", th)
    a.rep(json.loads(th.read_text()).get("version") == "v1.2", "thresholds file version v1.2")
    ti = L.load_yaml(HERE / "threshold_inputs.yaml").get("resolution_files")
    fti = L.load_yaml(T4 / "threshold_inputs_v1_2.yaml").get("resolution_files")
    a.rep(ti == fti and all((L.REPO / p).is_file() for p in ti),
          "threshold_inputs.yaml resolution_files = F19 threshold_inputs_v1_2.yaml's (files present)", ti)
    a.rep(spec.lock_path().parent == HERE and spec.lock_path() != f19.lock_path(), "own lock under chain/",
          spec.lock_path().name)
    runs = d["runs"]
    a.rep(sorted(runs) == ["A"] and spec.official("A"),
          "runs: A only (official); no R18 replay, no full-graph dry run (the preflight spec replaces it); seed B is "
          "NOT a run", sorted(runs))
    a.rep(all(spec.run_dir(r).parent == HERE for r in runs), "run dirs under chain/")
    # review 2026-10-29 F4 / F5: the spec dir is chain/, so the lock pins nothing of the campaign's scripts/
    a.rep(SPEC.parent == HERE and not (CAMP / "pipeline_site.yaml").exists()
          and not (CAMP / "threshold_inputs.yaml").exists(),
          "the spec and threshold_inputs.yaml live under chain/ only (no stale copy at the campaign root)")
    a.rep(not (HERE / "scripts").exists() and not (HERE / "rows").exists(),
          "chain/ has no scripts/ or rows/ dir (pipeline.lock_files would rglob-pin them)")
    camp_pinned = sorted(str(p.relative_to(CAMP)) for p in P.lock_files(spec)
                         if CAMP in p.parents and HERE not in p.parents)
    a.rep(not camp_pinned, "lock_files(spec) pins no campaign file outside chain/ (scripts/ stays editable)",
          camp_pinned[:6] or "")
    if spec.lock_path().is_file():
        lk = json.loads(spec.lock_path().read_text())
        bad = sorted(k for k in lk.get("files") or {} if "2026-10-28_site_teacher/" in k
                     and "2026-10-28_site_teacher/chain/" not in k)
        a.rep(not bad, f"{spec.lock_path().name} (written): no campaign file outside chain/", bad[:6] or "")
    # 5. declared blocks
    s1th = json.loads(SITE_TH.read_text())["stop1"]
    ext = d.get("site_extension") or {}
    sl = ((ext.get("trigger_any") or {}).get("slope") or {})
    fh = ((ext.get("trigger_any") or {}).get("field_hard") or {})
    fh_line = (GR.Thresholds.load(th).by_id("p2a.capability.field_hard") or {}).get("line")
    a.rep(ext.get("stage") == SITE and ext.get("iters") == 3000 and ext.get("max_extensions") == 1,
          "site_extension: the site stage, +3000 iterations, once (settled 10)")
    a.rep((HERE / str(sl.get("thresholds_file"))).resolve() == SITE_TH.resolve()
          and sl.get("slope_threshold") == s1th["slope_threshold"] and sl.get("slope_window") == s1th["slope_window"],
          "site_extension slope rule = thresholds_site_v1.json stop1 (frozen file, resolved from chain/)",
          {"spec": [sl.get("slope_threshold"), sl.get("slope_window")],
           "frozen": [s1th["slope_threshold"], s1th["slope_window"]]})
    hazard = [k for k, p in zip(SR.SITE_KINDS, SR.SITE_KIND_POLICY) if p in (SR.POLICY_CROSS, SR.POLICY_VOID)]
    other = [k for k in SR.SITE_KINDS if k not in hazard]
    a.rep(sl.get("kinds") == hazard and len(hazard) == 9,
          "site_extension slope kinds = the 9 hazard columns (site_raster.SITE_KIND_POLICY cross / void), in "
          "SITE_KINDS order (review F3: flat / legacy field / blockers never trigger)", sl.get("kinds"))
    a.rep(sorted(sl.get("ignored_kinds") or {}) == sorted(other)
          and sorted(k for k, p in zip(SR.SITE_KINDS, SR.SITE_KIND_POLICY) if p == SR.POLICY_BLOCKER)
          == ["chests", "walls"],
          "site_extension ignored kinds = every other logged kind (chests / walls blockers; flat / field_sparse / "
          "field_dense legacy)", sorted(sl.get("ignored_kinds") or {}))
    a.rep(fh.get("line_id") == "p2a.capability.field_hard" and fh.get("line") == fh_line == 0.635,
          "site_extension field_hard rule = thresholds_v1_2.json p2a.capability.field_hard (0.635)", fh_line)
    a.rep(ext.get("reader") == READER.name and ext.get("reader_sha256") == sha256(READER),
          "site_extension reader = chain/site_ext_trigger.py at its recorded sha256 (the pre-registered read)",
          {"spec": str(ext.get("reader_sha256"))[:12], "file": sha256(READER)[:12]})
    site_iters = next(s for s in d["stages"] if s["id"] == SITE)["iters"]
    a.rep(ext.get("applied") == "unconditional" and ext.get("max_extensions_left") == 0
          and site_iters == 8000 + ext.get("iters", 0) and bool(ext.get("applied_reason"))
          and bool(ext.get("report_only")) and "read_points" not in ext,
          "site_extension applied unconditionally (CHARTER 2026-10-29): site iters = 8000 + 3000, none left, trigger "
          "rules report-only, no read points", {"site_iters": site_iters, "applied": ext.get("applied")})
    sb = d.get("seed_b") or {}
    a.rep(isinstance(sb.get("walker_seed"), int) and sb["walker_seed"] != runs["A"]["walker_seed"]
          and sb.get("stages") == [SITE, *PAYLOAD] and sb.get("rows") == "replication"
          and sb.get("executable_by_pipeline_py") is False and "B" not in runs,
          "seed_b: a second walker seed, site -> p3a -> p3b, replication rows only (PLAN budget line), declared "
          "outside `runs`", {"seed": sb.get("walker_seed"), "stages": sb.get("stages"), "rows": sb.get("rows")})
    h9 = d.get("step9_handoff") or {}
    want9 = str((spec.run_dir("A") / "gates" / "p3b.json").resolve())
    a.rep(h9.get("payload_stage_read") == want9 and "p3b" in str(h9.get("new_teacher"))
          and bool(h9.get("zero_kg_precondition")),
          "step9_handoff: gate_a.payload.stage_read fill = <run A>/gates/p3b.json (gate_payload's file, has "
          "max_stable); SITE9_new = the p3b head; p3b's 0-kg PASS is a precondition", h9.get("payload_stage_read"))
    pf = d.get("preflight") or {}
    a.rep((HERE / str(pf.get("spec"))).resolve() == PRE_SPEC.resolve() and pf.get("run") == "PF",
          "preflight block names chain/preflight/pipeline_preflight.yaml run PF")
    pb = d.get("pin_blockers") or {}
    a.rep(len(pb.get("items") or []) >= 5, "pin_blockers listed (the lock written now is provisional)",
          len(pb.get("items") or []))
    bg = d.get("budget") or {}
    a.rep(isinstance(bg.get("worst_case"), (int, float)) and bg["worst_case"] <= bg.get("cap", 0) == 60,
          "budget: the declared worst case is under the 60 GPU-h cap",
          {k: bg.get(k) for k in ("base_case", "worst_case")})


def audit_preflight(a: Audit, spec) -> None:
    """6. The reduced preflight spec trains EXACTLY the chain's stages; only the declared reductions differ."""
    a.rep(PRE_SPEC.is_file() and PRE_SPEC.read_text() == MP.derive(),
          "preflight spec = make_preflight.py's derivation of the current chain spec (byte-identical)")
    pre = P.Spec(PRE_SPEC)
    pd, d = pre.d, spec.d
    ids = [s["id"] for s in pd["stages"]]
    a.rep(ids == list(MP.STAGES), "preflight stages s1 c6x p2a(site) p3a", ids)
    a.rep(sorted(pd["runs"]) == ["PF"] and not pre.official("PF") and pd["runs"]["PF"].get("iters_override") == 50
          and pd["runs"]["PF"]["walker_seed"] == d["runs"]["A"]["walker_seed"],
          "preflight run PF: dry, 50 iterations per driver stage, seed A's walker seed")
    a.rep(pre.run_dir("PF").parent == PRE_SPEC.parent and pre.lock_path().parent == PRE_SPEC.parent
          and pre.lock_path() != spec.lock_path() and pd["row_out"] != d["row_out"],
          "preflight: own run dir, own lock, own row output root")
    a.rep(pre.thresholds_path().resolve() == spec.thresholds_path().resolve(), "preflight thresholds = the chain's")
    for k in (*MP.COPY, *MP.TAIL):
        a.rep(pd.get(k) == d.get(k), f"preflight top-level `{k}` = the chain's")
    trained = ("kind", "lineage", "base", "iters", "categories", "floor", "chain_keys", "overlay", "overlay_from",
               "payload_kg", "row_strip")
    prev = None
    for sid in MP.STAGES:
        st, cs = pre.stage(sid), spec.stage(sid)
        diff = [k for k in trained if st.get(k) != cs.get(k)]
        a.rep(not diff, f"preflight {sid}: every training field = the chain's ({', '.join(trained)})", diff or "")
        a.rep(pre.overlay(sid) == spec.overlay(sid), f"preflight {sid}: composed training overlay = the chain's")
        want_resume = "scratch" if prev is None else prev
        a.rep(st["resume"] == want_resume and st.get("needs") == [] and (st.get("after") or []) == ([prev] if prev
              else []), f"preflight {sid}: resume {want_resume}, ordered by after: only (a FAIL never blocks)")
        a.rep(st["gate"] == {"class": "walker", "rows": MP.REDUCED[sid][2]} and st["eval"] == MP.REDUCED[sid][1],
              f"preflight {sid}: reduced eval {st['eval']} / gate rows {st['gate']['rows']}")
        prev = sid
    # the generated files: every env file of a preflight stage is the chain's, byte for byte
    rd, rda = pre.run_dir("PF"), spec.run_dir("A")
    drift = P.gen(pre, "PF", check=True)
    a.rep(not drift, "PF: gen --check byte-identical", drift[:3] or "")
    plan = json.loads((rd / "plan.json").read_text())
    for sid in MP.STAGES:
        files = sorted(p.name for p in (rd / "envs").glob(f"{sid}.*env"))
        same = [n for n in files if (rd / "envs" / n).read_bytes() == (rda / "envs" / n).read_bytes()]
        a.rep(files and same == files, f"PF envs/{sid}.*.env ({len(files)} files) = chain A's, byte for byte",
              sorted(set(files) - set(same)) or "")
        a.rep(plan["stages"][sid]["iters"] == 50 and plan["stages"][sid]["chain"] == f"PF_{sid}",
              f"PF plan {sid}: 50 iterations, chain PF_{sid}")
    for n in sorted(p.name for p in (rda / "envs" / "levels").glob("*.env")):
        a.rep((rd / "envs" / "levels" / n).read_bytes() == (rda / "envs" / "levels" / n).read_bytes(),
              f"PF envs/levels/{n} = chain A's")
    its, last = [], None                      # pipeline.planned_last_iteration: previous head + iters - 1
    for sid in MP.STAGES:
        n = int(plan["stages"][sid]["iters"])
        last = n - 1 if last is None else last + n - 1
        its.append(last)
    a.rep(its == [49, 98, 147, 196], "PF heads the queue will require: model_49 / 98 / 147 / 196", its)


def audit_generated(a: Audit, spec, f19) -> None:
    for run in spec.d["runs"]:
        drift = P.gen(spec, run, check=True)
        a.rep(not drift, f"{run}: gen --check byte-identical (the generated files are the spec's)", drift[:3] or "")
    run = "A"
    rd = spec.run_dir(run)
    plan = json.loads((rd / "plan.json").read_text())
    fplan = json.loads((T4 / "F19" / "plan.json").read_text())
    strip = set(P.eval_strip_keys())
    for sid in (*PHASE1, SITE, *PAYLOAD):
        pe, fpe = plan["stages"][sid], fplan["stages"][sid]
        a.rep(pe["trained_csv"] == fpe["trained_csv"] and pe["gate_rows"] == fpe["gate_rows"]
              and sorted(pe["row_env"]) == sorted(fpe["row_env"]),
              f"{sid}: trained categories / gate rows / row families = F19's",
              {"trained": pe["trained_csv"], "rows": len(pe["gate_rows"])})
        # eval + row envs: F19's + exactly the v2 carry; no strip key, no KRABBY_SITE_ key; Gate-0 carry checks pass
        for rel, frel in [(pe["env"], fpe["env"])] + [(pe["row_env"][f], fpe["row_env"][f]) for f in sorted(pe["row_env"])]:
            e, fe = L.read_env_file(rd / rel), L.read_env_file(T4 / "F19" / frel)
            dif = env_diff(fe, e)
            a.rep(dif == {k: (None, v) for k, v in EVAL_ADD.items()}, f"{rel} = F19 {Path(frel).name} + {EVAL_ADD}",
                  dif if dif != {k: (None, v) for k, v in EVAL_ADD.items()} else "")
            bad = sorted(k for k in e if k in strip or k.startswith("KRABBY_SITE_"))
            cp = GR.carry_problems(e, sid, spec.d["carry_env"])
            a.rep(not bad and not cp, f"{rel}: no site key; Gate-0 carry checks pass", (bad + cp) or "")
        # training record + the driver's training-process env
        for kind in ("train", "distill"):
            e = L.read_env_file(rd / f"envs/{sid}.{kind}.env", resolve=False)
            fe = L.read_env_file(F19_ENVS / f"{sid}.{kind}.env", resolve=False)
            dif = env_diff(fe, e)
            want = {k: (None, v) for k, v in V2.items()}
            if sid in (SITE, *PAYLOAD):
                want.update({GEOM: ("field", "site")})
                want.update({k: (None, v) for k, v in {**S6.PILOT_TASK, **S6.SITE_DR}.items()})
            a.rep(dif == want, f"envs/{sid}.{kind}.env = F19's + exactly the declared delta ({len(want)} keys)",
                  {k: v for k, v in dif.items() if want.get(k) != v} or "")
    for kg in spec.d["payload"]["levels"]:
        rel = f"envs/levels/L{int(kg):03d}.env"
        a.rep((rd / rel).read_text() == (F19_ENVS / "levels" / Path(rel).name).read_text(), f"{rel} = F19's (bytes)")
    # 4. the smoked / piloted training envs
    site = L.read_env_file(rd / f"envs/{SITE}.distill.env", resolve=False)
    smoke = S6.read_env(CAMP / "envs" / "smoke_chain.train.env")
    dif = env_diff(smoke, site)
    a.rep(dif == {"KRABBY_EDGE_W": ("0", None), "KRABBY_SITE_EDGE_W": ("-0.3", None)},
          "site-stage training env = the smoked chain path (envs/smoke_chain.train.env) except the CHARTER edge "
          "decision: no 5 cm term, legacy KRABBY_EDGE_W left to the 2a preset (-0.3)", dif)
    p3b = L.read_env_file(rd / "envs/p3b.distill.env", resolve=False)
    pilot = S6.read_env(CAMP / "envs" / "pilot.train.env")
    dif = env_diff(pilot, p3b)
    want = {k: (None, v) for k, v in {**V2, **S6.SITE_DR}.items()}
    a.rep(dif == want, "p3b training env = the pilot's (envs/pilot.train.env: T*'s env + site + task doses) + v2 + "
          "site DR only", {k: v for k, v in dif.items() if want.get(k) != v} or "")
    # the preset-expanded site-stage env through the pure parsers (step6_envs' own path)
    ol, sdk, stk, otk, _ph = S6._knob_modules()
    full = S6.expand(site)
    mix = otk.parse_site_mix(full.get(otk.SITE_MIX_VAR)) or otk.parse_site_mix(otk.DEFAULT_SITE_MIX)
    tot = float(sum(mix.values()))
    share = {"flat": mix.get("flat", 0) / tot, "legacy_field": (mix.get("field_sparse", 0) + mix.get("field_dense", 0))
             / tot}
    share["hazards"] = 1.0 - share["flat"] - share["legacy_field"]
    a.rep(otk.require_omni_geom(full) == "site" and all(abs(share[k] - v) < 1e-9 for k, v in
                                                         (("flat", 0.2), ("legacy_field", 0.2), ("hazards", 0.6)))
          and (otk.parse_site_diff(full.get(otk.SITE_DIFF_VAR)) or otk.DEFAULT_SITE_DIFF) == (0.0, 1.0),
          "site stage: geometry site, default mix flat 0.2 / legacy field 0.2 / hazards 0.6, site d 0:1",
          {k: round(v, 3) for k, v in share.items()})
    task = {k: v for k, v in stk.parse_site_task_knobs(full).items() if v is not None}
    dr = {k: v for k, v in sdk.parse_site_dr_knobs(full).items() if v is not None}
    a.rep(set(task) == set(S6.PILOT_TASK) and "KRABBY_SITE_IMPACT" not in task and "KRABBY_SITE_EDGE_W" not in task,
          "site stage: task knobs armed = PROMOTE / CRASH_N / VOID_W / BLOCKER_W / SLACK; impact and 5 cm edge OFF",
          sorted(task))
    a.rep(set(dr) == set(S6.SITE_DR), "site stage: site DR armed (8 knobs, PLAN doses)", sorted(dr))
    a.rep(str(full.get("KRABBY_EDGE_W")) == "-0.3", "site stage: legacy KRABBY_EDGE_W = -0.3 (the 2a preset; CHARTER "
          "2026-10-29: no edge term would otherwise remain)", full.get("KRABBY_EDGE_W"))
    lay = ol.parse_layout(full.get(ol.OBS_LAYOUT_VAR))
    hist = ol.parse_hist_frames(full.get(ol.OBS_HIST_FRAMES_VAR), layout=lay)
    a.rep(lay == "v2" and hist is None, "site stage: layout v2, history default (10 frames, settled 6 / STOP 0)",
          {"layout": lay, "hist": hist})
    a.rep(not (set(stk.SLACK_REFUSED_WITH) & {k for k, v in full.items() if str(v).strip()}),
          "site stage: no knob the slack applier refuses is set")
    for sid in PHASE1:
        e = S6.expand(L.read_env_file(rd / f"envs/{sid}.distill.env", resolve=False))
        bad = sorted(k for k in e if k.startswith("KRABBY_SITE_"))
        a.rep(not bad and e.get(GEOM) == "ring" and ol.parse_layout(e.get(ol.OBS_LAYOUT_VAR)) == "v2",
              f"{sid}: ring geometry, layout v2, no site knob (F19's DR)", bad or "")


def row_dry(a: Audit, spec) -> None:
    """pipeline.py's own row composition (row_job / row_launch) for a site-stage gate row and a p3b level row, printed
    by gate_row.sh under TP_ROW_DRY=1 (it exits before any wait or launch)."""
    if not TSTAR_CKPT.is_file():
        a.rep(False, "row dry: a stand-in checkpoint file is needed (gate_row.sh tests -f)", TSTAR_CKPT)
        return
    ctxs = {"A": P.Ctx(spec, "A"), "PF": P.Ctx(P.Spec(PRE_SPEC), "PF")}    # read plan.json; write nothing
    strip = list(P.eval_strip_keys())
    for run, sid, key, level in (("A", SITE, "field_hard@1", None), ("A", "p3b", "suite@1", 135),
                                 ("A", "c6x", "field_hard@1", None), ("PF", "s1", "side22@1", None),
                                 ("PF", SITE, "field_hard@1", None)):
        ctx = ctxs[run]
        job = P.row_job(ctx, sid, key, ckpt=str(TSTAR_CKPT), name=f"T4{run}_{sid}_DRY", level=level)
        env, cmd = P.row_launch(ctx, job)
        want_strip = strip if sid in (SITE, *PAYLOAD) else []
        sid = f"{run}:{sid}"
        a.rep(job["strip"] == want_strip, f"row dry {sid} {key}{'@L%03d' % level if level else ''}: TP_STRIP_KEYS = "
              f"{'the 15 site keys' if want_strip else 'none (a pre-site stage)'}", len(job["strip"]))
        full = {**{k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "TP_"))}, **env,
                "TP_ROW_DRY": "1"}
        r = subprocess.run(cmd, env=full, capture_output=True, text=True, timeout=120)
        out = r.stdout.splitlines()
        kv = dict(ln.split("=", 1) for ln in out if ln.startswith("KRABBY_"))
        ok = (r.returncode == 0 and out and out[-1].startswith("TPROW END") and "rc=0" in out[-1]
              and out[0] == "# stripped: none" and kv.get("KRABBY_OMNI_OBS_LAYOUT") == "v2"
              and not any(k.startswith("KRABBY_SITE_") for k in kv)
              and (level is None or kv.get("KRABBY_PAYLOAD_KG") == f"{level}:{level}"))
        a.rep(ok, f"row dry {sid} {key}: gate_row.sh TP_ROW_DRY=1 rc 0, composed env v2, no site key "
              f"(nothing to strip: the composed file carries none){', payload level ' + str(level) if level else ''}",
              "" if ok else (r.returncode, out[:2], out[-1:] if out else r.stderr[-300:]))
        if sid.endswith(":" + SITE):
            harness = next((ln for ln in out if " --manifest " in ln), "")
            a.rep("--scenario field_hard__omni" in harness and "--env-seed 1" in harness,
                  f"row dry {sid}: harness command names field_hard__omni es1", harness[-160:])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--row-dry", action="store_true")
    args = ap.parse_args(argv)
    spec, f19 = P.Spec(SPEC), P.Spec(F19_SPEC)
    a = Audit()
    for fn in (audit_spec, audit_generated, lambda a_, s_, f_: audit_preflight(a_, s_)):
        try:
            fn(a, spec, f19)
        except Exception as exc:  # noqa: BLE001 -- a crash is a failing audit, reported with its reason
            a.rep(False, f"{getattr(fn, '__name__', 'audit')} raised", repr(exc)[:400])
    if args.row_dry:
        try:
            row_dry(a, spec)
        except Exception as exc:  # noqa: BLE001
            a.rep(False, "row_dry raised", repr(exc)[:400])
    print("\n".join(a.lines))
    print(f"SPEC_AUDIT {'PASS' if a.fails == 0 else 'FAIL'} ({len(a.lines)} lines, {a.fails} failing)")
    return 0 if a.fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
