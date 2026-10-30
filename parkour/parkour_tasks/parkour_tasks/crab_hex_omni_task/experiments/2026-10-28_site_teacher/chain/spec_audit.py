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
   edge decision plus the PLAN_rev1 keys, and p3b's from pilot-2's (``envs/pilot2.train.env``) only in v2 + site DR +
   the critic group + M1.
5. The declared-but-not-executable blocks (``seed_b``, ``step9_handoff``, ``preflight``, ``pin_blockers``, ``budget``)
   carry the declared numbers (the step-9 payload read = the file gate_payload writes); ``site_extension`` is ABSENT
   (PLAN_rev1 Q1 a: no extension; the site stage trains 8000).

PLAN_rev1 R3b (2026-10-29, "Step 8 changes"): the site stage adds KRABBY_SITE_SLACK_GEOM corridor /
KRABBY_SITE_PROMOTE_RULE loc / KRABBY_SITE_LADDER b4 (step6_envs.PILOT2_DELTA); payload.training adds
KRABBY_MAX_INIT_TERRAIN_LEVEL (p3a / p3b only; 9 at R3b, 3 since R7); every stage from s1 ends its overlay with
KRABBY_SITE_CRITIC_OBS 1, which every eval / row env carries (run_phases.EVAL_CARRY); row_strip = the 19 eval-strip keys; the carry prefix
KRABBY_SITE_ is narrowed to full keys (CHARTER 2026-10-29 decision 4). KRABBY_SITE_LADDER never reaches a row env (gen
filters the overlay to EVAL_CARRY), so it is NOT in row_strip (pipeline.py refuses a non-strip row_strip key).
6. The reduced preflight spec (``preflight/pipeline_preflight.yaml``, derived by make_preflight.py) trains exactly the
   chain's stages (base, overlay / overlay_from, payload, row_strip byte for byte, generated env files byte-equal) and
   differs only in the declared reductions.

PLAN_rev1 R7 (CHARTER 2026-10-30): the M1 re-sort rule fired on p3b at 9, so payload.training M1 is 3 (:data:`MAX_INIT`).
PF2 RAN with M1 = 9 and its generated files are the record, so make_preflight.PF2_RAN holds the preflight spec's M1 at 9
(:data:`PF2_MAX_INIT`): check 6 declares exactly that one preflight-vs-chain difference (payload.training M1; p3a's
composed overlay; the M1 line of PF2's envs/p3a.train.env / p3a.distill.env) and nothing else.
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
STEP6 = CAMP / "scripts" / "step6_envs.py"
TSTAR_CKPT = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
                  "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt")

V2 = {"KRABBY_OMNI_OBS_LAYOUT": "v2"}
CRITIC_VAR = "KRABBY_SITE_CRITIC_OBS"
CRITIC = {CRITIC_VAR: "1"}                                  # PLAN_rev1 Step 8 changes: every stage from s1
MAX_INIT_VAR = "KRABBY_MAX_INIT_TERRAIN_LEVEL"
MAX_INIT = {MAX_INIT_VAR: "3"}                              # PLAN_rev1 M1: payload.training -> p3a / p3b only
MAX_INIT_INT = 3                                            # R7 (CHARTER 2026-10-30, r7_m1.md): cap 9 -> 3
PF2_MAX_INIT = {MAX_INIT_VAR: "9"}                          # what PF2 RAN with (R3b); the preflight spec keeps it
LADDER_VAR = "KRABBY_SITE_LADDER"
# run_phases.EVAL_CARRY under v2 + the critic group (an EVAL_CARRY key: the eval runner refuses a critic-armed head
# unless the row builds the group)
EVAL_ADD = {"KRABBY_OMNI_OBS_LAYOUT": "v2", "KRABBY_OMNI_HIST_FRAMES": "10", **CRITIC}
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
SAME_TOP = ("plant", "N_p", "chain_name", "row_timeout_s", "paths", "decision_rule_source", "row_lists",
            "rows", "bundled_s1", "x_rule", "live")
#: CHARTER 2026-10-29 decision 4: the carry prefix KRABBY_SITE_ narrowed to these full keys (+ the 19 strip keys)
FORBIDDEN_EXTRA = ("KRABBY_SITE_MIX", "KRABBY_SITE_DIFF", LADDER_VAR)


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
    (step6_envs.PILOT_TASK: no 5 cm edge term), site DR (step6_envs.SITE_DR), the three PLAN_rev1 keys
    (step6_envs.PILOT2_DELTA) and the critic group, in that order."""
    items = [(k, ("site" if k == GEOM else v)) for k, v in f19_ov.items()]
    assert dict(f19_ov).get(GEOM) == "field"
    return (items + list(V2.items()) + list(S6.PILOT_TASK.items()) + list(S6.SITE_DR.items())
            + list(S6.PILOT2_DELTA.items()) + list(CRITIC.items()))


def is_site_key(k: str) -> bool:
    """A site TRAINING key a row env must not carry: KRABBY_SITE_* other than the carried critic flag, or M1."""
    return (k.startswith("KRABBY_SITE_") and k != CRITIC_VAR) or k == MAX_INIT_VAR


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
    a.rep(len(strip) == 19 and tuple(strip[-4:]) == tuple(S6.STRIP_REV1) and LADDER_VAR not in strip
          and CRITIC_VAR not in strip,
          "site_keys.eval_strip_keys() has 19 keys (15 + the PLAN_rev1 four, last); KRABBY_SITE_LADDER and "
          "KRABBY_SITE_CRITIC_OBS are not strip keys", len(strip))
    for sid in ORDER:
        if sid not in spec._by_id:
            continue
        st, fs = copy.deepcopy(spec.stage(sid)), copy.deepcopy(f19.stage(sid))
        if sid in PHASE1:
            ov, fov = st.pop("overlay"), fs.pop("overlay")
            want = list(fov.items()) + list(V2.items()) + list(CRITIC.items())
            a.rep(list(ov.items()) == want,
                  f"{sid}: overlay = F19's VERBATIM (order kept) + KRABBY_OMNI_OBS_LAYOUT=v2 + KRABBY_SITE_CRITIC_OBS=1 "
                  "appended", env_diff(dict(want), ov) if list(ov.items()) != want else "")
            a.rep("row_strip" not in st, f"{sid}: no row_strip (F19's DR stage)")
        elif sid == SITE:
            ov, fov = st.pop("overlay"), fs.pop("overlay")
            want = site_overlay_want(fov)
            a.rep(list(ov.items()) == want, f"{sid}: overlay = F19 p2a's with GEOM field->site in place + v2 + "
                  f"STOP-0 task doses {sorted(S6.PILOT_TASK)} + site DR (8 keys) + PLAN_rev1 {S6.PILOT2_DELTA} + "
                  "KRABBY_SITE_CRITIC_OBS=1, in that order",
                  env_diff(dict(want), ov) if list(ov.items()) != want else "")
            a.rep(all(ov.get(k) == v for k, v in S6.PILOT2_DELTA.items()) and "KRABBY_SITE_SLACK_HALFW" not in ov
                  and MAX_INIT_VAR not in ov,
                  f"{sid}: the three PLAN_rev1 keys present (SLACK_GEOM corridor, PROMOTE_RULE loc, LADDER b4); "
                  "SLACK_HALFW unset (1.4 m = pilot-2); no M1 key in the site overlay",
                  {k: ov.get(k) for k in (*S6.PILOT2_DELTA, "KRABBY_SITE_SLACK_HALFW", MAX_INIT_VAR)})
            bad = sorted(k for k in FORBIDDEN_IN_SITE_OVERLAY if k in ov)
            a.rep(not bad, f"{sid}: no legacy EDGE_W override, no 5 cm edge term, no impact, no SITE_MIX / SITE_DIFF "
                  "(default mix), no history / ablation knob", bad or "")
            a.rep(st.pop("iters") == 8000 and fs.pop("iters") == 5000,
                  f"{sid}: iters 8000 = PLAN 8000, no extension (PLAN_rev1 Q1 a; F19 p2a: 5000)")
        else:
            a.rep("overlay" not in st and st.get("overlay_from") == SITE if sid in PAYLOAD else True,
                  f"{sid}: overlay_from the site stage" if sid in PAYLOAD else f"{sid}: no overlay")
        if sid == "tstar":
            c, fc = st.pop("candidates"), fs.pop("candidates")
            se, fse = st.pop("settled"), fs.pop("settled")
            a.rep(c == [x for x in fc if x != "p3c"] and se == [x for x in fse if x != "p3c"],
                  "tstar: F19's candidates / settled minus p3c", {"candidates": c, "settled": se})
        if sid in (SITE, *PAYLOAD):
            a.rep(st.get("row_strip") == strip, f"{sid}: row_strip = site_keys.eval_strip_keys() (19, in order)")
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
    fpay = copy.deepcopy(fd["payload"])
    fpay["training"] = {**fpay["training"], **MAX_INIT}
    a.rep(d.get("payload") == fpay and list(d["payload"]["training"])[-1] == MAX_INIT_VAR,
          f"top-level `payload` = F19's + payload.training KRABBY_MAX_INIT_TERRAIN_LEVEL '{MAX_INIT[MAX_INIT_VAR]}' "
          "(appended; PLAN_rev1 M1, cap lowered 9 -> 3 at R7)",
          env_diff(fpay.get("training") or {}, (d.get("payload") or {}).get("training") or {}) or "")
    with_ov = [s["id"] for s in d["stages"] if "overlay" in s and MAX_INIT_VAR in s["overlay"]]
    a.rep(not with_ov, "no stage overlay sets KRABBY_MAX_INIT_TERRAIN_LEVEL (it reaches p3a / p3b via "
          "payload.training only)", with_ov or "")
    st_d = {k: v for k, v in (d.get("stand") or {}).items() if k != "notes"}
    a.rep(st_d == fd.get("stand"), "top-level `stand` = F19's (+ a notes line)")
    ce, fce = copy.deepcopy(d["carry_env"]), copy.deepcopy(fd["carry_env"])
    ce.pop("notes"), fce.pop("notes")
    fce["common"] = {**fce["common"], **V2}
    fce["forbidden_prefixes"] = fce["forbidden_prefixes"] + strip + list(FORBIDDEN_EXTRA)
    a.rep(ce == fce, "carry_env = F19's + common KRABBY_OMNI_OBS_LAYOUT=v2 + forbidden full keys = the 19 strip keys + "
          "KRABBY_SITE_MIX / KRABBY_SITE_DIFF / KRABBY_SITE_LADDER (CHARTER 2026-10-29 decision 4; was the prefix "
          "KRABBY_SITE_)", env_diff({"fp": fce.get("forbidden_prefixes")}, {"fp": ce.get("forbidden_prefixes")}) or "")
    # gate_read.carry_problems matches forbidden entries by str.startswith: the carried critic flag must pass, every
    # strip / mix / diff / ladder key must still be refused (a full key also refuses any longer key it prefixes)
    fb = [p for p in d["carry_env"]["forbidden_prefixes"] if CRITIC_VAR.startswith(p)]
    refused = [k for k in (*strip, *FORBIDDEN_EXTRA)
               if any("forbidden on walker rows" in m for m in GR.carry_problems({k: "x"}, "p2a", d["carry_env"]))]
    a.rep(not fb and not any("forbidden" in m for m in GR.carry_problems(CRITIC, "p2a", d["carry_env"]))
          and len(refused) == len(strip) + len(FORBIDDEN_EXTRA),
          "carry_problems (startswith) passes KRABBY_SITE_CRITIC_OBS and refuses all 22 forbidden keys",
          {"critic_prefixed_by": fb, "refused": len(refused)})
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
    site_iters = next(st_["iters"] for st_ in d["stages"] if st_["id"] == SITE)
    a.rep("site_extension" not in d and site_iters == 8000,
          "no site_extension block; the site stage trains 8000 (PLAN_rev1 Q1 a: a field_hard miss at the 8000 head is "
          "the gate's plain FAIL -> HALT)", {"site_extension": "site_extension" in d, "site_iters": site_iters})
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
    a.rep((HERE / str(pf.get("spec"))).resolve() == PRE_SPEC.resolve() and pf.get("run") == MP.RUN == "PF2",
          "preflight block names chain/preflight/pipeline_preflight.yaml run PF2 (PLAN_rev1 R3b)")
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
    R = MP.RUN
    a.rep(sorted(pd["runs"]) == [R] and not pre.official(R) and pd["runs"][R].get("iters_override") == 50
          and pd["runs"][R]["walker_seed"] == d["runs"]["A"]["walker_seed"],
          f"preflight run {R}: dry, 50 iterations per driver stage, seed A's walker seed")
    a.rep(pre.run_dir(R).name == "PF2" and pre.run_dir(R) != PRE_SPEC.parent / "PF",
          "preflight run dir chain/preflight/PF2 (try 2's chain/preflight/PF is a record, not a run of this spec)",
          pre.run_dir(R).name)
    a.rep(pre.run_dir(R).parent == PRE_SPEC.parent and pre.lock_path().parent == PRE_SPEC.parent
          and pre.lock_path() != spec.lock_path() and pd["row_out"] != d["row_out"],
          "preflight: own run dir, own lock, own row output root")
    a.rep(pre.thresholds_path().resolve() == spec.thresholds_path().resolve(), "preflight thresholds = the chain's")
    # R7: the one declared historical value (PF2 ran M1 = 9; the chain carries 3)
    a.rep(MP.PF2_RAN == PF2_MAX_INIT and MP.PF2_RAN != MAX_INIT and d["payload"]["training"].get(MAX_INIT_VAR)
          == MAX_INIT[MAX_INIT_VAR] and pd["payload"]["training"].get(MAX_INIT_VAR) == PF2_MAX_INIT[MAX_INIT_VAR],
          "R7: make_preflight.PF2_RAN = {KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'} (what PF2 ran); chain payload.training M1 "
          "'3', preflight's '9'", {"chain": d["payload"]["training"].get(MAX_INIT_VAR),
                                   "preflight": pd["payload"]["training"].get(MAX_INIT_VAR)})
    pay_hist = copy.deepcopy(d.get("payload"))
    pay_hist["training"].update(PF2_MAX_INIT)
    for k in (*MP.COPY, *MP.TAIL):
        if k == "payload":
            a.rep(pd.get(k) == pay_hist and list(pd[k]["training"]) == list(d[k]["training"]),
                  "preflight top-level `payload` = the chain's except payload.training M1 '9' (PF2_RAN, key order kept)")
            continue
        a.rep(pd.get(k) == d.get(k), f"preflight top-level `{k}` = the chain's")
    trained = ("kind", "lineage", "base", "iters", "categories", "floor", "chain_keys", "overlay", "overlay_from",
               "payload_kg", "row_strip")
    prev = None
    for sid in MP.STAGES:
        st, cs = pre.stage(sid), spec.stage(sid)
        diff = [k for k in trained if st.get(k) != cs.get(k)]
        a.rep(not diff, f"preflight {sid}: every training field = the chain's ({', '.join(trained)})", diff or "")
        if "overlay_from" in cs:              # payload.training reaches overlay_from stages only (Spec.overlay)
            a.rep(pre.overlay(sid) == {**spec.overlay(sid), **PF2_MAX_INIT},
                  f"preflight {sid}: composed training overlay = the chain's except M1 '9' (PF2_RAN; chain '3')",
                  env_diff({**spec.overlay(sid), **PF2_MAX_INIT}, pre.overlay(sid)) or "")
        else:
            a.rep(pre.overlay(sid) == spec.overlay(sid), f"preflight {sid}: composed training overlay = the chain's")
        want_resume = "scratch" if prev is None else prev
        a.rep(st["resume"] == want_resume and st.get("needs") == [] and (st.get("after") or []) == ([prev] if prev
              else []), f"preflight {sid}: resume {want_resume}, ordered by after: only (a FAIL never blocks)")
        a.rep(st["gate"] == {"class": "walker", "rows": MP.REDUCED[sid][2]} and st["eval"] == MP.REDUCED[sid][1],
              f"preflight {sid}: reduced eval {st['eval']} / gate rows {st['gate']['rows']}")
        prev = sid
    # the generated files: every env file of a preflight stage is the chain's, byte for byte
    rd, rda = pre.run_dir(R), spec.run_dir("A")
    drift = P.gen(pre, R, check=True)
    a.rep(not drift, f"{R}: gen --check byte-identical", drift[:3] or "")
    plan = json.loads((rd / "plan.json").read_text())
    chain_m1 = f"{MAX_INIT_VAR}={MAX_INIT[MAX_INIT_VAR]}\n"
    pf2_m1 = f"{MAX_INIT_VAR}={PF2_MAX_INIT[MAX_INIT_VAR]}\n"
    hist = []                                 # (stage, file) that differ from chain A's by the M1 line only
    for sid in MP.STAGES:
        files = sorted(p.name for p in (rd / "envs").glob(f"{sid}.*env"))
        same, m1_only = [], []
        for n in files:
            pb, cb = (rd / "envs" / n).read_text(), (rda / "envs" / n).read_text()
            if pb == cb:
                same.append(n)
            elif (cb.count(chain_m1) == 1 and pb.count(pf2_m1) == 1 and cb.replace(chain_m1, pf2_m1) == pb):
                m1_only.append(n)
        want_hist = ([f"{sid}.distill.env", f"{sid}.train.env"] if "overlay_from" in spec.stage(sid) else [])
        a.rep(files and sorted(same + m1_only) == files and m1_only == want_hist,
              f"{R} envs/{sid}.*.env ({len(files)} files) = chain A's, byte for byte"
              + (" except the M1 line of the train / distill env (PF2 ran 9, chain 3)" if want_hist else ""),
              {"neither": sorted(set(files) - set(same) - set(m1_only)), "m1_only": m1_only} if
              (sorted(same + m1_only) != files or m1_only != want_hist) else "")
        hist += [(sid, n) for n in m1_only]
        a.rep(plan["stages"][sid]["iters"] == 50 and plan["stages"][sid]["chain"] == f"{R}_{sid}",
              f"{R} plan {sid}: 50 iterations, chain {R}_{sid}")
    a.rep(hist == [("p3a", "p3a.distill.env"), ("p3a", "p3a.train.env")],
          f"{R}: the only env files that differ from chain A's are p3a's train / distill env, by the M1 line (R7)", hist)
    for n in sorted(p.name for p in (rda / "envs" / "levels").glob("*.env")):
        a.rep((rd / "envs" / "levels" / n).read_bytes() == (rda / "envs" / "levels" / n).read_bytes(),
              f"{R} envs/levels/{n} = chain A's")
    its, last = [], None                      # pipeline.planned_last_iteration: previous head + iters - 1
    for sid in MP.STAGES:
        n = int(plan["stages"][sid]["iters"])
        last = n - 1 if last is None else last + n - 1
        its.append(last)
    a.rep(its == [49, 98, 147, 196], f"{R} heads the queue will require: model_49 / 98 / 147 / 196", its)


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
            bad = sorted(k for k in e if k in strip or is_site_key(k))
            cp = GR.carry_problems(e, sid, spec.d["carry_env"])
            a.rep(not bad and not cp and e.get(CRITIC_VAR) == "1" and LADDER_VAR not in e and MAX_INIT_VAR not in e,
                  f"{rel}: no site key but KRABBY_SITE_CRITIC_OBS=1 (no LADDER, no M1); Gate-0 carry checks pass",
                  (bad + cp) or "")
        # training record + the driver's training-process env
        for kind in ("train", "distill"):
            e = L.read_env_file(rd / f"envs/{sid}.{kind}.env", resolve=False)
            fe = L.read_env_file(F19_ENVS / f"{sid}.{kind}.env", resolve=False)
            dif = env_diff(fe, e)
            want = {k: (None, v) for k, v in {**V2, **CRITIC}.items()}
            if sid in (SITE, *PAYLOAD):
                want.update({GEOM: ("field", "site")})
                want.update({k: (None, v) for k, v in {**S6.PILOT_TASK, **S6.SITE_DR, **S6.PILOT2_DELTA}.items()})
            if sid in PAYLOAD:
                want.update({k: (None, v) for k, v in MAX_INIT.items()})
            a.rep(dif == want, f"envs/{sid}.{kind}.env = F19's + exactly the declared delta ({len(want)} keys)",
                  {k: v for k, v in dif.items() if want.get(k) != v} or "")
    for kg in spec.d["payload"]["levels"]:
        rel = f"envs/levels/L{int(kg):03d}.env"
        a.rep((rd / rel).read_text() == (F19_ENVS / "levels" / Path(rel).name).read_text(), f"{rel} = F19's (bytes)")
    # 4. the smoked / piloted training envs
    site = L.read_env_file(rd / f"envs/{SITE}.distill.env", resolve=False)
    smoke = S6.read_env(CAMP / "envs" / "smoke_chain.train.env")
    dif = env_diff(smoke, site)
    want = {"KRABBY_EDGE_W": ("0", None), "KRABBY_SITE_EDGE_W": ("-0.3", None),
            **{k: (None, v) for k, v in {**S6.PILOT2_DELTA, **CRITIC}.items()}}
    a.rep(dif == want,
          "site-stage training env = the smoked chain path (envs/smoke_chain.train.env) except the CHARTER edge "
          "decision (no 5 cm term, legacy KRABBY_EDGE_W left to the 2a preset -0.3) + the three PLAN_rev1 keys + "
          "KRABBY_SITE_CRITIC_OBS=1", {k: v for k, v in dif.items() if want.get(k) != v} or "")
    p3b = L.read_env_file(rd / "envs/p3b.distill.env", resolve=False)
    pilot = S6.read_env(CAMP / "envs" / "pilot2.train.env")
    dif = env_diff(pilot, p3b)
    want = {k: (None, v) for k, v in {**V2, **S6.SITE_DR, **CRITIC, **MAX_INIT}.items()}
    a.rep(dif == want, "p3b training env = pilot-2's (envs/pilot2.train.env: T*'s env + site + task doses + the three "
          f"PLAN_rev1 keys) + v2 + site DR + KRABBY_SITE_CRITIC_OBS=1 + KRABBY_MAX_INIT_TERRAIN_LEVEL="
          f"{MAX_INIT[MAX_INIT_VAR]} only",
          {k: v for k, v in dif.items() if want.get(k) != v} or "")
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
    task_want = set(S6.PILOT_TASK) | {k for k in S6.PILOT2_DELTA if k in stk.SITE_TASK_VARS}
    a.rep(set(task) == task_want and "KRABBY_SITE_IMPACT" not in task and "KRABBY_SITE_EDGE_W" not in task
          and task.get("KRABBY_SITE_SLACK_GEOM") == "corridor" and task.get("KRABBY_SITE_PROMOTE_RULE") == "loc",
          "site stage: task knobs armed = PROMOTE / CRASH_N / VOID_W / BLOCKER_W / SLACK + SLACK_GEOM corridor / "
          "PROMOTE_RULE loc (SLACK_HALFW and M1 unset); impact and 5 cm edge OFF", sorted(task))
    a.rep(otk.parse_site_ladder(full.get(otk.SITE_LADDER_VAR)) == "b4"
          and stk.parse_site_critic_obs(full.get(CRITIC_VAR)) is True,
          "site stage: B4 ladder armed (KRABBY_SITE_LADDER b4) and the critic group armed",
          {"ladder": full.get(otk.SITE_LADDER_VAR), "critic": full.get(CRITIC_VAR)})
    for sid in PAYLOAD:
        pe_ = S6.expand(L.read_env_file(rd / f"envs/{sid}.distill.env", resolve=False))
        pt = {k: v for k, v in stk.parse_site_task_knobs(pe_).items() if v is not None}
        a.rep(pt.get(MAX_INIT_VAR) == MAX_INIT_INT and set(pt) == task_want | {MAX_INIT_VAR}
              and otk.parse_site_ladder(pe_.get(otk.SITE_LADDER_VAR)) == "b4"
              and stk.parse_site_critic_obs(pe_.get(CRITIC_VAR)) is True,
              f"{sid}: M1 KRABBY_MAX_INIT_TERRAIN_LEVEL parses to {MAX_INIT_INT} (R7); the site task knobs, B4 ladder "
              "and critic group "
              "carry from the site stage", {"max_init": pt.get(MAX_INIT_VAR), "task": sorted(pt)})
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
        bad = sorted(k for k in e if is_site_key(k))
        a.rep(not bad and e.get(GEOM) == "ring" and ol.parse_layout(e.get(ol.OBS_LAYOUT_VAR)) == "v2"
              and e.get(CRITIC_VAR) == "1" and stk.parse_site_critic_obs(e.get(CRITIC_VAR)) is True,
              f"{sid}: ring geometry, layout v2, no site knob but the critic group (KRABBY_SITE_CRITIC_OBS=1; F19's DR)",
              bad or "")


def row_dry(a: Audit, spec) -> None:
    """pipeline.py's own row composition (row_job / row_launch) for a site-stage gate row and a p3b level row, printed
    by gate_row.sh under TP_ROW_DRY=1 (it exits before any wait or launch)."""
    if not TSTAR_CKPT.is_file():
        a.rep(False, "row dry: a stand-in checkpoint file is needed (gate_row.sh tests -f)", TSTAR_CKPT)
        return
    R = MP.RUN
    ctxs = {"A": P.Ctx(spec, "A"), R: P.Ctx(P.Spec(PRE_SPEC), R)}      # read plan.json; write nothing
    strip = list(P.eval_strip_keys())
    for run, sid, key, level in (("A", SITE, "field_hard@1", None), ("A", "p3b", "suite@1", 135),
                                 ("A", "c6x", "field_hard@1", None), (R, "s1", "side22@1", None),
                                 (R, SITE, "field_hard@1", None)):
        ctx = ctxs[run]
        job = P.row_job(ctx, sid, key, ckpt=str(TSTAR_CKPT), name=f"T4{run}_{sid}_DRY", level=level)
        env, cmd = P.row_launch(ctx, job)
        want_strip = strip if sid in (SITE, *PAYLOAD) else []
        sid = f"{run}:{sid}"
        a.rep(job["strip"] == want_strip, f"row dry {sid} {key}{'@L%03d' % level if level else ''}: TP_STRIP_KEYS = "
              f"{'the 19 site keys' if want_strip else 'none (a pre-site stage)'}", len(job["strip"]))
        full = {**{k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "TP_"))}, **env,
                "TP_ROW_DRY": "1"}
        r = subprocess.run(cmd, env=full, capture_output=True, text=True, timeout=120)
        out = r.stdout.splitlines()
        kv = dict(ln.split("=", 1) for ln in out if ln.startswith("KRABBY_"))
        ok = (r.returncode == 0 and out and out[-1].startswith("TPROW END") and "rc=0" in out[-1]
              and out[0] == "# stripped: none" and kv.get("KRABBY_OMNI_OBS_LAYOUT") == "v2"
              and not any(is_site_key(k) for k in kv) and kv.get(CRITIC_VAR) == "1"
              and (level is None or kv.get("KRABBY_PAYLOAD_KG") == f"{level}:{level}"))
        a.rep(ok, f"row dry {sid} {key}: gate_row.sh TP_ROW_DRY=1 rc 0, composed env v2 + KRABBY_SITE_CRITIC_OBS=1, "
              "no other site key "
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
