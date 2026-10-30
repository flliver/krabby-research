#!/usr/bin/env python3
"""The site-teacher campaign's read-out (DESIGN §8.1; CPU; reads saved eval stamps, recorder output and tfevents).

    readout.py --f19 [--f19-lr DIR] [--out JSON]                 validation: recompute F19's recorded sel numbers
                                                                  from F19's saved rows; exit 1 unless all match
    readout.py --stop0  [--rows-root DIR] [--thresholds J] ...   PLAN step 6 STOP 0 (per candidate row)
    readout.py --stop1  [--rows-root DIR] [--pilot-run DIR] ...  PLAN step 7 STOP 1
    readout.py --gates es12|es34 [--rows-root DIR] ...           PLAN step 9 gates a-e (es12) / confirmation (es34)
    readout.py --replication [--rows-root DIR] ...               seed B: b, c, e and a's field_hard / suite lines
    readout.py --stop1b --pilot-run DIR [--lines J] [--out JSON]  PLAN_rev1 STOP 1b: every line, the report, the
                                                                  decision table, ONE verdict line
    readout.py --lowband [--who pilot2|new] [--ess 1 2] ...      PLAN_rev1 U2 rows (report only) vs T*
    readout.py --stall RUN [--lines J] [--c6a] [--out JSON]      the stall monitor on a run's tfevents (M-form in
                                                                  levels and metres; the specified rule where the
                                                                  windowed counts exist); --c6a: PLAN_rev1 C6a's check
    readout.py --lines-template [--pilot1-run DIR]               print the pilot2_lines.json skeleton (STOP 1B below)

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
``--template`` prints this skeleton). The default is ``thresholds_site_v1_1.json``: v1 with ``gate_e.abs_line`` null
(dropped by CHARTER 2026-10-30 "STOP 1b decisions" decision 1; ``make_thresholds_v1_1.py --check`` proves it is the
only difference); ``--thresholds thresholds_site_v1.json`` still reads v1 as frozen::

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
   "secondary": [non-primary candidates, REPORT ONLY],                       # secondary_report (CHARTER STOP 0)
   "gate_b": {"statistic": "completed_and_crossed",                          # per-episode success (success_of)
              "pooled_min": 0.20, "se_mult": 3.0, "ci_lb": 0.10, "per_row_min": 0.10, "track_line": {row: x}},
   "gate_c": {"statistic": "completed_and_crossed",                          # the primary-row gap (= b's gain)
              "pooled_min": 0.20, "ci_lb": 0.10, "per_seed_min": 0.15, "over_tstar": 0.20, "suite_gap_max": 0.05,
              "suite_scenario": "suite__omni"},
   "gate_d": {"contrast_mult": 2.0, "env_seeds": [1],                          # the seeds with banks (es1 only)
              "probes_dir": "CAMP/results/probes"},                            # <name>.<scenario>.es<k>.json
   "gate_e": {"crash_n": <N>, "crash_floor": 0.04, "se_mult": 2.0, "abs_line": 0.10, "falls_floor": 0.05},
                                                                           # abs_line null = dropped (v1.1)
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

STOP 1B (PLAN_rev1 "STOP 1b: pilot-2 lines"). Every line is read ONLY from ``pilot2_lines.json`` (schema
:data:`LINES_SCHEMA`; :func:`stop1b_lines_template` is the skeleton, :func:`validate_lines` refuses a file that does not
name every number the read needs, or is not frozen). Training telemetry is pilot-2's own tfevents at RELATIVE
iterations (step - the run's first step), windowed COUNTS from A2's zero-filled tags (logged value x
``num_steps_per_env``, checked against the run's ``params/agent.yaml``); rows are es1, pilot-2 vs T* at the new code
(``names.pilot2`` / ``names.tstar``, one build, the like-for-like pairing checks). The lines:

  T1   per kind (trench, ledge_down): last-100 mean ``site_metres/<kind>`` >= max(``t1.line_m``, ``t1.null_p95_m``)
  M    per kind: last-100 mean ``site_level`` >= 1.0 and up / (up + down) over the last 300 its in [0.3, 0.7]
  T2   kinds (hazard kinds but ramps) with crossed - failed > 0 over the last 300 its, or last-100 mean metres >=
       ``t2.escape_m[kind]`` (pilot-1's realised maximum + one B4 level): >= 2 MET, 1 BAND, 0 BELOW_HALF
  T3   chests + walls crash-episode fraction per (kind, level band) bin, late window minus early window, bins with >=
       20 ends in both windows, weighted by the early counts; SE_diff from the same bins; <= -0.05 MET, > +max(0.05,
       2 SE_diff) RISING, between BAND ("not rising"), no bin UNREADABLE
  T4   sum ``site_blk_t4_blocked`` / sum ``site_blk_t4_steps`` over the blocker kinds and the whole run >= 0.80 (or the
       acceptance record's C3 T4 - 0.10 when that reads < 0.90); a FAIL runs the CPU replay (:func:`t4_replay`)
  R1   field_hard completion pilot-2 - T* >= -0.10            R2  live blocker crash-episode rate, pilot-2 - T*
  V    pilot-2's es1 blocker row: of its crash episodes whose first crash step t lies in a GB TRUE run [on, t], the
       share in which v1's rectangle trigger was TRUE at some step s with on <= s <= t - round(``v.lead_s`` / dt)
       ("the blocker was visible in time", lead_s 0.5 s >= T*'s p90 stop time; GB through the PRODUCT predicate).
       CHARTER 2026-10-29 "R2 done; review; four decisions", decision 1 (the as-written onset share is a report
       field, ``report_onset_as_written``)
  R4   share of moving holds (move_turn excluded) with vx tracking ratio < 0.10, pilot-2 - T*, straddle and ledge_up
plus C1-C7 (the acceptance record) and R4's neutrality (the queue's records), and the report rows (rec 4: FS / FU,
refuse / fail / pass per onset, crash at 50 / 100 / 250 / 500 N; six-feet-down share and touchdowns per s on blocked
steps; R2 by hold; latched-only, yaw-blocked and blocked-crash shares; cross-track deviation; the stall monitor; the
primaries; the U2 rows). :func:`stop1b_decide` applies the decision table under its precedence sentence (HALT and
stop-and-ask rows act first; continue rows only when none matches) and returns ONE verdict: HALT, STOP_AND_ASK,
CONTINUE or INCOMPLETE (a binding input missing and no HALT / stop row matched).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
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
THRESHOLDS_V1 = CAMP / "thresholds_site_v1.json"           # frozen at STOP 0; still loadable with --thresholds
#: v1.1 = v1 with gate e's absolute crash line dropped (``gate_e.abs_line`` null; CHARTER 2026-10-30 "STOP 1b
#: decisions", decision 1: relative lines only). Built and proved by ``make_thresholds_v1_1.py`` (--check)
THRESHOLDS = CAMP / "thresholds_site_v1_1.json"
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
#: the training-only site knobs a gate / level row must never carry (DESIGN §8.6 + PLAN_rev1: 19; pure, path-loaded)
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


SPAWN_TOL_M = 0.5                                      # a spawn this far from its nearest tile origin is not a site spawn
STEP0_ASYM_MAX = 2                                     # gate e: step-0 death sets may differ by <= 2 envs per seed
STEP0_UNION_MAX = 0.15                                 # gate e: their union may be <= 15 % of a seed's episodes
_CACHE: dict = {}


def _layers(st: Path) -> dict:
    """A site row's ``site_rec/layers.npz`` arrays (cached per stamp)."""
    key = ("layers", str(st))
    if key not in _CACHE:
        with np.load(Path(st) / "site_rec" / "layers.npz", allow_pickle=True) as z:
            _CACHE[key] = {k: z[k] for k in z.files}
    return _CACHE[key]


def _root_xy(st: Path, env_index: int) -> np.ndarray:
    key = ("root", str(st), int(env_index))
    if key not in _CACHE:
        with np.load(Path(st) / "raw" / f"episode_{int(env_index):02d}.npz", allow_pickle=True) as z:
            _CACHE[key] = np.asarray(z["root_pos_w"], np.float64)[:, :2]
    return _CACHE[key]


def crossed_of(r: dict) -> dict:
    """{env_index: crossed} on a SITE row: the episode's largest root distance from its tile centre reaches the
    tile's ``tile_cross_r`` (``site_rec/layers.npz``) -- the training curriculum's own "crossed" rule
    (``ep_r_max >= tile_cross_r``, DESIGN 7.2). The tile is the origin nearest the spawn (spawns are at the tile
    centre; one farther than ``SPAWN_TOL_M`` raises). Read on the raw ``root_pos_w`` (every policy step)."""
    st = Path(r["stamp"])
    lay = _layers(st)
    org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
    cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
    out = {}
    for e in episode_list(st):
        i = int(e["env_index"])
        xy = _root_xy(st, i)
        k = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
        if np.linalg.norm(org[k] - xy[0]) > SPAWN_TOL_M:
            raise KeySetError(f"{st}: env {i} spawn {xy[0]} is {np.linalg.norm(org[k] - xy[0]):.2f} m from its tile")
        if not np.isfinite(cr[k]):
            raise KeySetError(f"{st}: env {i} tile {k} has no crossing radius (a blocker tile?)")
        out[i] = bool(np.linalg.norm(xy - org[k], axis=1).max() >= cr[k] - EPS)
    return out


def success_of(r: dict) -> dict:
    """{env_index: completed AND crossed} -- gate b's per-episode success on site rows (CHARTER 2026-10-29 STOP 0:
    "a gain cannot come from refusing to move"; a completion that never crossed its tile's hazard is not a gain)."""
    comp, cro = eps(r), crossed_of(r)
    assert_keys(f"{r['label']} completion vs crossed", comp, cro)
    return {i: bool(comp[i] and cro[i]) for i in comp}


def step0_dead(r: dict) -> set:
    """env_index of episodes that end at step 0 or 1 (a reset-frame transient, CHARTER 2026-10-29 STOP 0)."""
    return {int(e["env_index"]) for e in episode_list(Path(r["stamp"])) if int(e["n_steps"]) <= 1}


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


def guarded(section: str, func, /, *args, **kw) -> dict:
    """``func(*args, **kw)``, with KeySetError -> INVALID and any other error -> INCOMPLETE (``func`` positional-only,
    so a statistic passed on as ``fn=`` reaches ``func``)."""
    try:
        return func(*args, **kw)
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
            "secondary": [],
            "gate_b": {"statistic": "completed_and_crossed", "pooled_min": 0.20, "se_mult": 3.0, "ci_lb": 0.10,
                       "per_row_min": 0.10, "track_line": {}},
            "gate_c": {"statistic": "completed_and_crossed", "pooled_min": 0.20, "ci_lb": 0.10, "per_seed_min": 0.15,
                       "over_tstar": 0.20, "suite_gap_max": 0.05, "suite_scenario": "suite__omni"},
            "gate_d": {"contrast_mult": 2.0, "env_seeds": [1], "probes_dir": str(CAMP / "results" / "probes")},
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


def _tp(st: Path) -> dict:
    p = Path(st) / "tp_row.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def pairing_problems(A: dict, B: dict, cross_teacher: bool) -> list:
    """Per paired slot (scenario, es): on SITE rows the two arms saw the same terrain (layers kind / level /
    tile_d / terrain_origins identical) and the same spawns (raw ``root_pos_w[0]`` per env_index within 1e-4 m);
    between two DIFFERENT teachers also the same launcher and recorder arguments (``tp_row.json`` ``by`` /
    ``rec_args``: CHARTER 2026-10-29 like-for-like rule; a teacher vs its own ``_flat`` twin is exempt, its rollout
    is bitwise under the recorder). Any problem makes the comparison INVALID."""
    out = []
    for key in A:
        ra, rb = A[key], B[key]
        sa, sb = Path(ra["stamp"]), Path(rb["stamp"])
        if cross_teacher:
            ta, tb = _tp(sa), _tp(sb)
            if (ta.get("by"), ta.get("rec_args")) != (tb.get("by"), tb.get("rec_args")):
                out.append(f"{ra['label']} vs {rb['label']}: launcher / recorder differ "
                           f"({ta.get('by')} {ta.get('rec_args')} vs {tb.get('by')} {tb.get('rec_args')})")
        if not str(key[0]).startswith("site_"):
            continue
        miss = [str(s) for s in (sa, sb) if not (s / "site_rec" / "layers.npz").is_file()]
        if miss:                                   # a site row must run through site_row.sh (it writes the dump)
            out.append(f"{ra['label']} vs {rb['label']}: no site_rec/layers.npz in {miss}")
            continue
        la, lb = _layers(sa), _layers(sb)
        for k in ("kind", "level", "tile_d", "terrain_origins"):
            if np.asarray(la[k]).shape != np.asarray(lb[k]).shape or not np.array_equal(la[k], lb[k]):
                out.append(f"{ra['label']} vs {rb['label']}: layers {k} differ")
        ea = {int(e["env_index"]) for e in episode_list(sa)}
        for i in sorted(ea):
            if not np.allclose(_root_xy(sa, i)[0], _root_xy(sb, i)[0], atol=1e-4):
                out.append(f"{ra['label']} vs {rb['label']}: env {i} spawn differs")
                break
    return out


def compare(ctx: Ctx, who_a: str, who_b: str, scenarios, ess, *, abl_a=False, abl_b=False, fn=eps) -> dict:
    """Pooled paired ``who_a - who_b`` over scenarios x env seeds (keys (scenario, es, env_index)) + per scenario
    + per env seed; status INCOMPLETE when a row is not OK, INVALID when the rows are not at one build or the pairing
    checks fail (:func:`pairing_problems`)."""
    A, B = _per(ctx, who_a, scenarios, ess, abl_a), _per(ctx, who_b, scenarios, ess, abl_b)
    if not ok(*A.values(), *B.values()):
        return {"status": "INCOMPLETE", "why": not_ok(*A.values(), *B.values())}
    bp = build_problems(*A.values(), *B.values()) + pairing_problems(A, B, cross_teacher=who_a != who_b)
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


def track_ratio_median(stamps: list, keep: list | None = None) -> float | None:
    """Median over COMPLETED episodes of each episode's median translate tracking ratio (``holds[label].tracking.vx
    .ratio`` over the holds with speed > 0, move_turn excluded) -- the gate-b co-gate statistic. ``keep`` (one
    ``{env_index: bool}`` per stamp): only those episodes -- gate b passes its SUCCESS episodes (CHARTER 2026-10-29
    STOP 0: a refusal is not a gain, so it must not veto one either)."""
    vals = []
    for j, st in enumerate(stamps):
        st = Path(st)
        rm = GR.run_meta(st)
        labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
        for e in json.loads((st / "scenario_metrics.json").read_text())["episodes"]:
            if e["termination_reason"] != "schedule_complete":
                continue
            if keep is not None and not keep[j].get(int(e["env_index"])):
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
    bp = build_problems(*A.values(), *B.values()) + pairing_problems(
        {(s["scenario"], es): r for es, r in A.items()}, {(s["scenario"], es): r for es, r in B.items()}, True)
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
#: gate b's per-episode success statistic (thresholds ``gate_b.statistic``): "completed_and_crossed" (CHARTER
#: 2026-10-29 STOP 0) or "completed" (the pre-STOP-0 reading, kept for the report)
SUCCESS_FNS = {"completed_and_crossed": success_of, "completed": eps}


def gate_b_fn(ctx: Ctx):
    return SUCCESS_FNS[(ctx.th.get("gate_b") or {}).get("statistic", "completed_and_crossed")]


def gate_b(ctx: Ctx, who: str = "new", ess=(1, 2), *, confirm: bool = False) -> dict:
    """Gate b (and its es3-4 confirmation): the pooled paired gain on the primary rows in ``gate_b.statistic``
    (completed AND crossed), its lines, and the tracking co-gate -- on the confirmation path too. Plain completion
    is reported beside it (``completion_report``), never gated."""
    g, cf = ctx.th["gate_b"], ctx.th.get("confirm") or {}
    prim = ctx.th["primary"]
    c = compare(ctx, who, "tstar", prim, ess, fn=gate_b_fn(ctx))
    out = {"rows": prim, "env_seeds": list(ess), "statistic": g.get("statistic", "completed_and_crossed")}
    if c["status"] != "OK":
        return {**out, "status": c["status"], "why": c["why"]}         # INCOMPLETE or INVALID
    p = c["pooled"]
    out.update(pooled=p, per_row=c["per_row"])
    cc = compare(ctx, who, "tstar", prim, ess)
    out["completion_report"] = {"pooled": cc.get("pooled"), "per_row": cc.get("per_row"), "report_only": True}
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
    # co-gate (both paths): the median translate tracking ratio over the teacher's SUCCESS episodes >= the frozen line
    # (a refusal is not in the gain, so it is not in the co-gate either); the refusal share is reported beside it
    track, gain_ok = {}, all(conds.values())
    fn = gate_b_fn(ctx)
    for sc in prim:
        rows = [ctx.r(who, sc, es) for es in ess]
        keep = [fn(r) for r in rows]
        comp = [eps(r) for r in rows]
        v = track_ratio_median([r["stamp"] for r in rows], keep)
        line = (g.get("track_line") or {}).get(sc)
        n_comp = sum(sum(c.values()) for c in comp)
        n_succ = sum(sum(k.values()) for k in keep)
        n_all = sum(len(c) for c in comp)
        track[sc] = {"value": v, "line": line, "over": "success episodes", "n_success": n_succ,
                     "refusal_share": (n_comp - n_succ) / n_all if n_all else None,
                     "completed_not_succeeded": n_comp - n_succ}
        conds[f"{sc} track ratio >= line"] = v is not None and line is not None and v >= line - EPS
    out["track"] = track
    out["conditions"] = conds
    out["status"] = "PASS" if all(conds.values()) else "FAIL"
    if out["status"] == "FAIL":
        # CHARTER 2026-10-29 STOP 0: "gain lines pass, co-gate fails" reads "gain present but poorly tracked"
        # (HALT, the user decides) -- never "no gain over T*"
        out["fail_kind"] = "co-gate only (gain present, poorly tracked)" if gain_ok else "gain"
    return out


def secondary_report(ctx: Ctx, who: str = "new", ess=(1, 2)) -> dict:
    """REPORT ONLY (CHARTER 2026-10-29 STOP 0): the non-primary candidate rows (``secondary``), new vs T* on the
    gate-b statistic and on plain completion; a row is FLAGGED when new < T* - max(0.05, 2 SE) on either. The close
    names every flagged row; nothing here gates."""
    out = {"rows": {}, "report_only": True, "flagged": []}
    for sc in ctx.th.get("secondary") or []:
        rec = {}
        for name, fn in (("success", gate_b_fn(ctx)), ("completion", eps)):
            c = guarded(f"{sc} {name}", compare, ctx, who, "tstar", [sc], ess, fn=fn)
            if c.get("status") != "OK":
                rec[name] = {"status": c.get("status"), "why": c.get("why")}
                continue
            p = c["pooled"]
            flag = p["a"] < p["b"] - max(0.05, 2.0 * p["se"]) - EPS
            rec[name] = {"status": "OK", **p, "flag": bool(flag)}
            if flag:
                out["flagged"].append(f"{sc} {name}")
        out["rows"][sc] = rec
    out["status"] = "REPORT"
    return out


# ---- gate c
def gate_c_fn(ctx: Ctx):
    """Gate c's per-episode statistic on the primary rows (``gate_c.statistic``, default gate b's): the scan-ablation
    gap must be measured on the same quantity as b's gain (PLAN "a and b, but c fails -> the gain came from a blind
    strategy"; CHARTER 2026-10-29 STOP 0: a rim refusal that needs the scan is not perception-dependent crossing)."""
    g = ctx.th.get("gate_c") or {}
    return SUCCESS_FNS[g.get("statistic") or (ctx.th.get("gate_b") or {}).get("statistic", "completed_and_crossed")]


def ablation_gap(ctx: Ctx, who: str, scenarios, ess, fn=None) -> dict:
    """``who - who_flat`` on the primary-row statistic (:func:`gate_c_fn`) unless ``fn`` is given."""
    return compare(ctx, who, who, scenarios, ess, abl_b=True, fn=fn or gate_c_fn(ctx))


def gate_c(ctx: Ctx, who: str = "new", ess=(1, 2), *, confirm: bool = False) -> dict:
    g, cf = ctx.th["gate_c"], ctx.th.get("confirm") or {}
    prim = ctx.th["primary"]
    new, tst = ablation_gap(ctx, who, prim, ess), ablation_gap(ctx, "tstar", prim, ess)
    out = {"rows": prim, "env_seeds": list(ess),
           "statistic": (g.get("statistic") or (ctx.th.get("gate_b") or {}).get("statistic", "completed_and_crossed"))}
    nc = guarded("c completion gap (report)", ablation_gap, ctx, who, prim, ess, fn=eps)
    out["completion_gap_report"] = {"pooled": nc.get("pooled"), "per_es": nc.get("per_es"), "report_only": True}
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
        if sv.get("status") != "OK":                    # a missing / invalid validity row is never a gap FAIL
            return {**out, "conditions": conds, "status": sv.get("status"), "why": sv.get("why")}
        out["validity_pass"] = bool(sv["pooled"]["diff"] <= g["suite_gap_max"] + EPS)
        out["conditions"] = conds
        # PLAN decision rules keep "suite validity fails" (HALT, never re-specify) apart from "c fails" (blind
        # strategy): a failed validity line is its own verdict, read before the gap conditions
        out["status"] = "ABLATION_INVALID" if not out["validity_pass"] else \
            ("PASS" if all(conds.values()) else "FAIL")
        return out
    out["conditions"] = conds
    out["status"] = "PASS" if all(conds.values()) else "FAIL"
    return out


def suite_gap(ctx: Ctx, who: str, scenario: str, ess) -> dict:
    """The ablation gap on the suite (own-hold survival, paired on (es, env_index))."""
    return compare(ctx, who, who, [scenario], ess, abl_b=True, fn=suite_surv)


# ---- gate d
def probes_file(ctx: Ctx, who: str, scenario: str, es: int) -> Path:
    return Path((ctx.th.get("gate_d") or {}).get("probes_dir") or CAMP / "results" / "probes") / \
        f"{ctx.names[who]}.{scenario}.es{es}.json"


def gate_d(ctx: Ctx, who: str = "new", ess=None) -> dict:
    """``ess`` default: ``gate_d.env_seeds`` (the seeds with observation banks; CHARTER 2026-10-29 like-for-like
    recorder rule: banks at es1 only), else (1,)."""
    g = ctx.th["gate_d"]
    ess = tuple(ess if ess is not None else g.get("env_seeds") or (1,))
    out = {"rows": {}, "env_seeds": list(ess),
           "rule": "per primary row: contrast(new) >= contrast_mult x contrast(T*) (probes.py, eval forward)"}
    sts = []
    for sc in ctx.th["primary"]:
        for es in ess:
            fa, fb = probes_file(ctx, who, sc, es), probes_file(ctx, "tstar", sc, es)
            rec = {"new": str(fa), "tstar": str(fb)}
            if not (fa.is_file() and fb.is_file()):
                rec.update(status="INCOMPLETE", why=["probe output missing"])
            else:
                ja, jb = json.loads(fa.read_text()), json.loads(fb.read_text())
                ca, cb = ja["saliency"].get("contrast"), jb["saliency"].get("contrast")
                rec.update(contrast_new=ca, contrast_tstar=cb)
                # both files must carry the SAME frozen definition, and each its own teacher's bank / suite bank
                bad = []
                if ja["saliency"].get("definition") != jb["saliency"].get("definition") or \
                        ja["saliency"].get("definition") is None:
                    bad.append("probe files differ in (or lack) the gate-d definition")
                for w, j in ((who, ja), ("tstar", jb)):
                    own = f"/{ctx.names[w]}/"
                    if own not in str(j.get("bank")) or own not in str((j.get("reference_pool") or {}).get("dir")):
                        bad.append(f"{w}: bank / reference not under {own} ({j.get('bank')}, "
                                   f"{(j.get('reference_pool') or {}).get('dir')})")
                if bad:
                    rec.update(status="INVALID", why=bad)
                else:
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
    pp = pairing_problems({(sc, es): A[es] for es in ess}, {(sc, es): B[es] for es in ess}, cross_teacher=True)
    if pp:
        return {"status": "INVALID", "why": pp}
    # episodes that end at step 0 / 1 are a reset-frame transient (CHARTER 2026-10-29 STOP 0; the contact spike is in
    # the reset state, before any action): the UNION of both teachers' sets is left out of every gate-e rate at each
    # env seed; INVALID only when the sets differ by more than STEP0_ASYM_MAX envs or the union exceeds STEP0_UNION_MAX
    dead, asym = {}, {}
    for es in ess:
        da, db = step0_dead(A[es]), step0_dead(B[es])
        n = len(falls_of(A[es]))
        u, x = da | db, da ^ db
        if len(x) > STEP0_ASYM_MAX or len(u) > STEP0_UNION_MAX * n + EPS:
            return {"status": "INVALID", "why": [f"es{es}: step-0 death sets {sorted(da)} (new) vs {sorted(db)} (T*): "
                                                 f"union {len(u)} / {n}, asymmetric {len(x)}"]}
        dead[es], asym[es] = sorted(u), sorted(x)
    ca, cb, fa, fb = {}, {}, {}, {}
    for es in ess:
        xa, xb = attribution_of(ctx, A[es], g["crash_n"]), attribution_of(ctx, B[es], g["crash_n"])
        for d, x in ((ca, xa), (cb, xb)):
            d.update({(es, int(e)): v["crash"] for e, v in x["crash"]["per_episode"].items()
                      if int(e) not in dead[es]})
        fa.update({(es, e): v for e, v in falls_of(A[es]).items() if e not in dead[es]})
        fb.update({(es, e): v for e, v in falls_of(B[es]).items() if e not in dead[es]})
    pc, pf = paired(ca, cb, "crash new vs T*"), paired(fa, fb, "falls new vs T*")
    sens = {}
    for thr in (100.0, 250.0, 500.0):                    # REPORT ONLY: crash rate at other force thresholds
        sa = [v["crash"] for es in ess for e, v in attribution_of(ctx, A[es], thr)["crash"]["per_episode"].items()
              if int(e) not in dead[es]]
        sens[f"{thr:g} N"] = float(np.mean(sa)) if sa else None
    conds = {"crash <= T* + max(floor, se_mult SE)": pc["a"] <= pc["b"] + max(g["crash_floor"],
                                                                              g["se_mult"] * pc["se"]) + EPS}
    # the absolute line is read strictly (a missing key raises); null = dropped (thresholds v1.1, CHARTER 2026-10-30
    # "STOP 1b decisions" decision 1: gate e and the step-9 row "e fails" read the relative lines only)
    if g["abs_line"] is not None:
        conds[f"crash <= {g['abs_line']} (absolute)"] = pc["a"] <= g["abs_line"] + EPS
    conds["falls <= T* + max(falls_floor, se_mult SE)"] = pf["a"] <= pf["b"] + max(g["falls_floor"],
                                                                                   g["se_mult"] * pf["se"]) + EPS
    extra = {} if g["abs_line"] is not None else {
        "absolute_line": "dropped (thresholds v1.1; CHARTER 2026-10-30 STOP 1b decisions, decision 1)"}
    return {"status": "PASS" if all(conds.values()) else "FAIL", "crash": pc, "falls": pf, "conditions": conds, **extra,
            "step0_dead": {f"es{es}": v for es, v in dead.items()},
            "step0_asymmetric": {f"es{es}": v for es, v in asym.items()}, "crash_rate_at_report_only": sens,
            "rules_sha256": AT.rules_sha256(), "note": "completion is not gated (stopping is acceptable)"}


def gates_mode(ctx: Ctx, which: str) -> dict:
    if which == "es12":
        res = {"mode": "gates es12", "a": guarded("a", gate_a, ctx), "b": guarded("b", gate_b, ctx),
               "c": guarded("c", gate_c, ctx), "d": guarded("d", gate_d, ctx), "e": guarded("e", gate_e, ctx),
               "secondary": guarded("secondary", secondary_report, ctx)}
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
    succ = guarded("success", lambda: rate(keyed(per, success_of)))
    dead0 = {f"es{es}": sorted(step0_dead(r)) for es, r in per.items()}
    conds = {f"T* pooled completion <= {s0['completion_max']}": rate(comp) <= s0["completion_max"] + EPS,
             "falls hazard-caused": bool(hazard), "traversable": trav.get("traversable") is True,
             "scan-visible": vn > 0 and vv > 0, "flat gap measured": gap["status"] == "OK"}
    return {"status": "OK", "kind": kind, "completion": rate(comp), "n": len(comp), "falls": sum(falls.values()),
            "fall_window_rate": fall_rate, "base_rate": base, "base_source": pooled_base["source"],
            "base": pooled_base, "base_sources_per_seed": [x["base"]["source"] for x in fw],
            "attribution": {f"es{es}": a["falls"] for es, a in attr.items()},
            "scan_visibility": {"n": vn, "visible": vv, "share": vv / vn if vn else None},
            "traversability": trav, "tstar_flat_gap": gap.get("pooled", gap), "tstar_track_ratio_median": tr,
            "tstar_success_completed_and_crossed": succ, "step0_dead": dead0,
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
    cap, limit = caps.get(cap_key), None
    if isinstance(cap, dict):                    # fk_reach.json: {"cap", "ladder_top", "limit", "limit_keys", ...}
        cap, limit = cap.get("cap"), cap.get("limit")
    if lad.get("top_m") is None or cap is None:
        return {"traversable": None, "why": f"ladder top or {cap_key} missing (fk_reach.json / thresholds ladders)"}
    return {"traversable": bool(lad["top_m"] <= float(cap) + 1e-9), "top_m": lad["top_m"], "cap_key": cap_key,
            "cap_m": float(cap), "fk_limit_m": limit}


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


def blocker_crash_live(ctx: Ctx, r: dict, crash_n, dead=None) -> dict:
    """STOP 1's blocker read: the crash attribution with the crash and fall rates over the episodes outside ``dead``
    (default: the row's own step-0 deaths; STOP 1 passes the union of both arms', as gate e)."""
    x = attribution_of(ctx, r, crash_n)["crash"]
    dead = step0_dead(r) if dead is None else set(dead)
    live = {int(e): v for e, v in x["per_episode"].items() if int(e) not in dead}
    return {**{k: v for k, v in x.items() if k != "per_episode"}, "crash_rate_all": x.get("crash_rate"),
            "fall_rate_all": x.get("fall_rate"),
            "crash_rate": float(np.mean([v["crash"] for v in live.values()])) if live else None,
            "fall_rate": float(np.mean([v["fall"] for v in live.values()])) if live else None,
            "step0_dead": sorted(dead)}


def stop1_mode(ctx: Ctx, pilot_run: Path | None) -> dict:
    s1 = ctx.th["stop1"]
    ess = s1["env_seeds"]
    prim = ctx.th["primary"]
    res = {"mode": "stop1"}
    res["gain"] = guarded("gain", compare, ctx, "pilot", "tstar", prim, ess, fn=gate_b_fn(ctx))   # gate b's statistic
    res["gain_completion_report"] = guarded("gain (completion, report)", compare, ctx, "pilot", "tstar", prim, ess)
    res["ablation_gap"] = guarded("ablation gap", ablation_gap, ctx, "pilot", prim, ess)
    res["saliency"] = guarded("saliency", gate_d, ctx, "pilot")              # gate_d.env_seeds (bank seeds)
    res["field_hard"] = guarded("field_hard", compare, ctx, "pilot", "tstar", ["field_hard__omni"], ess)
    blk = {}
    br = {who: ctx.r(who, ctx.th["blocker_row"], 1) for who in ("pilot", "tstar")}
    crash_n = (ctx.th.get("gate_e") or {}).get("crash_n")
    pp = guarded("blocker pairing", lambda: pairing_problems({(ctx.th["blocker_row"], 1): br["pilot"]},
                                                              {(ctx.th["blocker_row"], 1): br["tstar"]}, True)) \
        if ok(*br.values()) else []
    if isinstance(pp, dict) or pp:
        blk = {who: {"status": "INVALID", "why": pp if isinstance(pp, list) else pp.get("why")} for who in br}
    else:
        dead = (step0_dead(br["pilot"]) | step0_dead(br["tstar"])) if ok(*br.values()) else None
        for who, r in br.items():
            blk[who] = guarded(f"blocker {who}", lambda rr: blocker_crash_live(ctx, rr, crash_n, dead), r) \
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
        gh = guarded("history gain", compare, ctx, "pilot", "tstar", hr, ess, fn=gate_b_fn(ctx))
        ah = guarded("history gap", ablation_gap, ctx, "pilot", hr, ess)
        short = (gh.get("status") == "OK" and ah.get("status") == "OK" and gh["pooled"]["diff"] >= 0.10 - EPS
                 and ah["pooled"]["ci95"][1] < 0.10)
        res["history_rule"] = {"rows": hr, "gain": gh.get("pooled"), "gap": ah.get("pooled"),
                               "short_history": bool(short)}
    else:
        res["history_rule"] = {"rows": [], "short_history": False, "why": "no row qualifies: keep 10 frames"}
    return res


# ------------------------------------------------------------------------------------------- STOP 1b (PLAN_rev1)
REPLAN_SCRIPTS = CAMP / "results" / "replan" / "scripts"
LINES = CAMP / "pilot2_lines.json"
LINES_SCHEMA = "site_stop1b_v1"
SITE_TERRAINS_PY = EXPS.parents[3] / "parkour_isaaclab" / "terrains" / "omni" / "site_terrains.py"
SM = _load(REPLAN_SCRIPTS / "stall_monitor.py", "site_teacher_stall_monitor")
PRE = "Metrics/base_parkour/"
N_LEVELS = 10                                          # training maps level L to d_site = L / 9 (stamp_levels.py)
HAZARD_KINDS = ("pits", "trench", "ledge_down", "ledge_up", "terraces", "snags", "straddle", "rubble", "ramps")
BLOCKER_KINDS = ("chests", "walls")
ACCEPTANCE_CHECKS = ("C1", "C2", "C3", "C4", "C5", "C6a", "C6b", "C7")
HALT, STOP, CONT, INCOMPLETE = "HALT", "STOP_AND_ASK", "CONTINUE", "INCOMPLETE"
#: PLAN_rev1 C6a: the M-form's first fire (relative it) per kind on pilot-1's tfevents; None = never fires
C6A_EXPECT = {**{k: 700 for k in ("pits", "trench", "straddle", "terraces", "ledge_down", "ledge_up", "chests",
                                  "walls")}, "rubble": 1000,
              **{k: None for k in ("flat", "field_sparse", "field_dense", "ramps")}}
#: GB, the B1 geometry pilot-2 trains with (probe S's variant; the product predicate takes it)
GB_VARIANT = {"w": ("fixed", 1.4), "lead": 0.5, "yaw_margin": 0.15}


def site_ladders() -> dict:
    """``site_terrains``' module-level literals the read-out needs (LADDERS, CAPS and their caps, PRIMARY_PARAM,
    SITE_LADDER_BOTTOMS, LADDER_KNEE_D), read by AST from THIS checkout's file: the module itself imports the terrain
    package, which a ``python -I`` CPU read cannot."""
    names = ("DROP_CAP_M", "RISE_CAP_M", "GAP_CAP_M", "STRADDLE_CAP_M", "LADDERS", "CAPS", "PRIMARY_PARAM",
             "SITE_LADDER_BOTTOMS", "LADDER_KNEE_D")
    ns = {}
    for node in ast.parse(SITE_TERRAINS_PY.read_text()).body:
        tgt = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else \
            node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(tgt, ast.Name) and tgt.id in names and node.value is not None:
            ns[tgt.id] = eval(compile(ast.Expression(node.value), str(SITE_TERRAINS_PY), "eval"), {}, dict(ns))  # noqa: S307
    missing = sorted(set(names) - set(ns))
    if missing:
        raise RuntimeError(f"{SITE_TERRAINS_PY}: no module-level {missing}")
    return ns


def ladder_m(kind: str, d: float, ladder: str | None = None) -> float:
    """The primary ladder parameter (m) of ``kind`` at ``d_site`` -- ``site_terrains.primary_metres`` restated on the
    AST-read literals (today's ladder: ``lo + (hi - lo) d`` capped; a named ladder below the knee: linear from its
    bottom to today's value at the knee)."""
    lad = site_ladders()
    param = lad["PRIMARY_PARAM"][kind]
    if ladder is not None:
        bottom = lad["SITE_LADDER_BOTTOMS"][ladder].get((kind, param))
        knee = float(lad["LADDER_KNEE_D"])
        if bottom is not None and d < knee:
            return bottom + (ladder_m(kind, knee) - bottom) * (d / knee)
    lo, hi = lad["LADDERS"][kind][param]
    v = lo + (hi - lo) * float(d)
    cap = lad["CAPS"].get((kind, param))
    return v if cap is None else min(v, cap)


def level_to_m(kind: str, ladder: str | None = None):
    """Level -> metres on a ladder (``d_site = L / 9``): the stall rule's metres clause on a run that logs levels only."""
    return lambda L: ladder_m(kind, float(L) / (N_LEVELS - 1), ladder)


def b4_level_step_m(kind: str) -> float:
    """One B4 level below the knee, in metres: (today's value at the knee - B4's bottom) / (knee x 9)."""
    knee = float(site_ladders()["LADDER_KNEE_D"])
    return (ladder_m(kind, knee) - ladder_m(kind, 0.0, "b4")) / (knee * (N_LEVELS - 1))


def metred_kinds() -> tuple:
    return tuple(k for k in HAZARD_KINDS if k in site_ladders()["PRIMARY_PARAM"])


# ---- the lines file
def stop1b_lines_template(pilot1_run: Path | None = None) -> dict:
    """The ``pilot2_lines.json`` skeleton (:data:`LINES_SCHEMA`): every line PLAN_rev1's STOP 1b table names, at its
    plan value. ``frozen_at`` and ``t1.null_p95_m`` stay null (the R2 null replay fills them before the freeze); with
    ``pilot1_run`` the per-kind "pilot-1 realised maximum" (the largest per-iteration ``site_level`` on the old
    ladder) and T2's escape lines are computed, else left null."""
    lad = site_ladders()
    level2 = {k: round(ladder_m(k, 2.0 / (N_LEVELS - 1)), 6) for k in metred_kinds()}
    realised = {k: None for k in metred_kinds()}
    if pilot1_run is not None:
        sc = tf_scalars(pilot1_run)
        for k in realised:
            tag = PRE + f"site_level/{k}"
            if tag in sc:
                realised[k] = round(ladder_m(k, float(np.max(sc[tag][1])) / (N_LEVELS - 1)), 6)
    step = {k: round(b4_level_step_m(k), 6) for k in metred_kinds()}
    escape = {k: (None if realised[k] is None else round(realised[k] + step[k], 6))
              for k in HAZARD_KINDS if k != "ramps"}
    return {
        "schema": LINES_SCHEMA, "frozen_at": None, "plan": "PLAN_rev1.md STOP 1b (approved 2026-10-29)",
        "names": {"tstar": "SITE9_tstar", "pilot2": "SITE7b_pilot2"},
        "ckpts": {"tstar": "model_25992.pt", "pilot2": "model_27991.pt"},
        "rows_root": "/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr",
        "env_seed": 1,
        "rows": {"field_hard": "field_hard__omni", "blockers": "site_blockers__omni",
                 "primary": ["site_trench__omni", "site_ledge_down__omni"],
                 "r4": {"straddle": "site_straddle__omni", "ledge_up": "site_ledge_up__omni"},
                 "lowband": ["site_trench_d00_03__omni", "site_trench_d03_06__omni", "site_ledge_down_d00_03__omni",
                             "site_ledge_down_d03_06__omni"]},
        "acceptance_record": str(CAMP / "results" / "stop1b" / "acceptance.json"),
        "neutrality_record": {
            "field_hard_classes": "/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/r4/"
                                  "neutrality_field_hard.json",
            "trench_rec_pair": "/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/r4/"
                               "rec_pair_trench.json",
            "digest": "367b1f4ea5942ebb244b0bd63616ccd92b4fb4dac79f27209d4ac618c771914f"},
        "telemetry": {"num_steps_per_env": 24, "its": 2000},
        "t1": {"kinds": ["trench", "ledge_down"], "window": 100, "line_m": {"trench": 0.198, "ledge_down": 0.148},
               "null_p95_m": {"trench": None, "ledge_down": None},
               "pilot1_realised_max_m": {"trench": 0.146, "ledge_down": 0.109},
               "b4_level_step_m": {"trench": step["trench"], "ledge_down": step["ledge_down"]},
               "null_model": {"flat_share": 0.227, "flat_fall_time": "uniform over the episode",
                              "rest": "a localised rim fall that always votes down",
                              "fail_vs_depth": "linear from the flat rate at B4 level 0 to pilot-1's pooled rate at "
                                               "its mean realised depth",
                              "pilot1_pooled_fail": {"trench": 0.555, "ledge_down": 0.444},
                              "envs_per_column": [12, 13], "its": 2000},
               "slope_record_pilot1": {"ledge_down": 0.26, "snags": 0.43, "ramps": 0.63, "window_its": 1000,
                                       "slope": 5e-4, "max_ledge_down": 7.6e-4}},
        "m": {"kinds": ["trench", "ledge_down"], "level_window": 100, "level_min": 1.0, "vote_window": 300,
              "up_share": [0.3, 0.7]},
        "t2": {"kinds": [k for k in HAZARD_KINDS if k != "ramps"], "window": 300, "metres_window": 100,
               "escape_m": escape, "line_kinds": 2, "half_kinds": 1},
        "t3": {"kinds": list(BLOCKER_KINDS), "bands": [[0, 2], [3, 5], [6, 9]], "windows": [[500, 1250], [1250, 2000]],
               "min_ends": 20, "line": -0.05, "rise_floor": 0.05, "rise_se_mult": 2.0},
        "t4": {"kinds": list(BLOCKER_KINDS), "line": 0.80, "c3_floor": 0.90, "c3_margin": 0.10, "window": None,
               "replay_tol": {"p_disagree_share": 0.005, "t4_abs": 0.01}},
        "r1": {"row": "field_hard", "line": -0.10},
        "r2": {"line": -0.10, "half": -0.05, "crash_n": 50.0},
        "v": {"line": 0.80, "rect": "v1", "lead_s": 0.5,
              "statistic": "share of the blocker row's crash episodes whose first crash step t lies in a GB TRUE run "
                           "[on, t] in which the rect trigger was TRUE at some step s with on <= s <= t - "
                           "round(lead_s / dt)",
              "decision": "CHARTER 2026-10-29 R2 entry, decision 1"},
        "r4": {"ratio_stop": 0.10, "line": 0.10},
        "stall": {"warmup": 500, "read_every": 100, "level_window": 100, "slope_window": 500, "persist": 3,
                  "level_max": 2.0, "slope_max": 5e-4, "up_share_max": 0.5, "vote_rate_max": 0.3, "vote_window": 100,
                  "level2_m": level2,
                  "level2_m_plan_rounded": {"pits": 0.165, "trench": 0.18, "straddle": 0.27, "terraces": 0.085,
                                            "ledge_down": 0.115, "ledge_up": 0.115, "snags": 0.07, "rubble": 0.095}},
        "report": {"crash_force_n": [50.0, 100.0, 250.0, 500.0], "fu_h": [1.0, 2.0, 4.0], "fs_win_s": 1.0,
                   "refuse_ratio": 0.10, "contact_n": 0.1},
    }


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_lines(doc: dict, *, frozen: bool = True) -> list:
    """Problems with a ``pilot2_lines.json`` (empty = usable): the schema, every key the read needs, every line a
    finite number, and (``frozen``) a ``frozen_at`` stamp and the T1 null replay's p95 per kind."""
    pr = []

    def need(path, ok=_num):
        cur = doc
        for p in path.split("."):
            if not isinstance(cur, dict) or p not in cur:
                pr.append(f"missing {path}")
                return None
            cur = cur[p]
        if ok is not None and not ok(cur):
            pr.append(f"bad {path}: {cur!r}")
        return cur

    if doc.get("schema") != LINES_SCHEMA:
        pr.append(f"schema {doc.get('schema')!r} != {LINES_SCHEMA!r}")
    if frozen and not doc.get("frozen_at"):
        pr.append("not frozen (frozen_at empty)")
    for w in ("tstar", "pilot2"):
        need(f"names.{w}", lambda v: isinstance(v, str) and bool(v))
    need("env_seed", lambda v: isinstance(v, int) and v >= 1)
    for k in ("field_hard", "blockers"):
        need(f"rows.{k}", lambda v: isinstance(v, str) and bool(v))
    need("rows.primary", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v))
    need("rows.r4", lambda v: isinstance(v, dict) and set(v) == {"straddle", "ledge_up"})
    need("rows.lowband", lambda v: isinstance(v, list) and len(v) == 4)
    need("acceptance_record", lambda v: isinstance(v, str) and bool(v))
    for k in ("field_hard_classes", "trench_rec_pair"):
        need(f"neutrality_record.{k}", lambda v: isinstance(v, str) and bool(v))
    need("neutrality_record.digest", lambda v: isinstance(v, str) and len(v) >= 8
         and all(c in "0123456789abcdef" for c in v))
    need("telemetry.num_steps_per_env", lambda v: isinstance(v, int) and v > 0)
    need("telemetry.its", lambda v: isinstance(v, int) and v > 0)
    kinds = need("t1.kinds", lambda v: isinstance(v, list) and bool(v)) or []
    need("t1.window", lambda v: isinstance(v, int) and v > 0)
    for k in kinds:
        need(f"t1.line_m.{k}")
        need(f"t1.null_p95_m.{k}", _num if frozen else (lambda v: v is None or _num(v)))
    for k in need("m.kinds", lambda v: isinstance(v, list) and bool(v)) or []:
        if k not in kinds:
            pr.append(f"m.kinds {k} not a T1 kind")
    for p in ("m.level_window", "m.vote_window"):
        need(p, lambda v: isinstance(v, int) and v > 0)
    need("m.level_min")
    need("m.up_share", lambda v: isinstance(v, list) and len(v) == 2 and all(_num(x) for x in v) and v[0] <= v[1])
    for k in need("t2.kinds", lambda v: isinstance(v, list) and bool(v)) or []:
        need(f"t2.escape_m.{k}", _num if frozen else (lambda v: v is None or _num(v)))
    for p in ("t2.window", "t2.metres_window", "t2.line_kinds", "t2.half_kinds"):
        need(p, lambda v: isinstance(v, int) and v > 0)
    need("t3.kinds", lambda v: isinstance(v, list) and bool(v))
    need("t3.bands", lambda v: isinstance(v, list) and bool(v) and all(
        isinstance(b, list) and len(b) == 2 and all(isinstance(x, int) for x in b) and b[0] <= b[1] for b in v))
    need("t3.windows", lambda v: isinstance(v, list) and len(v) == 2 and all(
        isinstance(w, list) and len(w) == 2 and w[0] < w[1] for w in v))
    need("t3.min_ends", lambda v: isinstance(v, int) and v > 0)
    for p in ("t3.line", "t3.rise_floor", "t3.rise_se_mult", "t4.line", "t4.c3_floor", "t4.c3_margin", "r1.line",
              "r2.line", "r2.half", "r2.crash_n", "v.line", "r4.ratio_stop", "r4.line", "stall.level_max",
              "stall.slope_max", "stall.up_share_max", "stall.vote_rate_max"):
        need(p)
    # V's lead (CHARTER 2026-10-29 R2 entry, decision 1): required > 0 once frozen
    need("v.lead_s", (lambda v: _num(v) and v > 0) if frozen else (lambda v: v is None or _num(v)))
    need("t4.kinds", lambda v: isinstance(v, list) and bool(v))
    need("t4.replay_tol.p_disagree_share")
    need("t4.replay_tol.t4_abs")
    for p in ("stall.warmup", "stall.read_every", "stall.level_window", "stall.slope_window", "stall.persist",
              "stall.vote_window"):
        need(p, lambda v: isinstance(v, int) and v > 0)
    need("stall.level2_m", lambda v: isinstance(v, dict) and all(_num(x) for x in v.values()))
    need("report.crash_force_n", lambda v: isinstance(v, list) and all(_num(x) for x in v))
    need("report.fu_h", lambda v: isinstance(v, list) and all(_num(x) for x in v))
    for p in ("report.fs_win_s", "report.refuse_ratio", "report.contact_n"):
        need(p)
    if _num(doc.get("r2", {}).get("line")) and _num(doc.get("r2", {}).get("half")) and \
            not doc["r2"]["line"] <= doc["r2"]["half"]:
        pr.append("r2.line must be <= r2.half (a crash-rate DROP)")
    return pr


# ---- telemetry
class Telemetry:
    """A training run's ``site_*`` tfevents series at RELATIVE iterations (step - the run's first step). Count tags
    (A2's zero-filled per-reset-call counts) are read as COUNTS: a window sum times ``num_steps_per_env``."""

    def __init__(self, sc: dict, num_steps: int):
        self.sc = {k: (np.asarray(s), np.asarray(v, float)) for k, (s, v) in sc.items()}
        lens = [s for s, _v in self.sc.values() if len(s)]
        if not lens:
            raise ValueError("no site_* tfevents series")
        self.first = int(min(int(s.min()) for s in lens))
        self.n_its = int(max(int(s.max()) for s in lens)) - self.first + 1
        self.num_steps = int(num_steps)

    def has(self, stem: str, kind: str) -> bool:
        return PRE + f"{stem}/{kind}" in self.sc

    def rel(self, stem: str, kind: str):
        s, v = self.sc[PRE + f"{stem}/{kind}"]
        o = np.argsort(s, kind="stable")
        return s[o] - self.first, v[o]

    def mean(self, stem: str, kind: str, lo: int, hi: int) -> float:
        """Mean over relative its in ``[lo, hi)`` (NaN when none)."""
        s, v = self.rel(stem, kind)
        m = (s >= lo) & (s < hi)
        return float(v[m].mean()) if m.any() else float("nan")

    def count(self, stem: str, kind: str, lo: int, hi: int) -> float:
        """The window's count of a zero-filled count tag over relative its in ``[lo, hi)``."""
        s, v = self.rel(stem, kind)
        m = (s >= lo) & (s < hi)
        return float(v[m].sum()) * self.num_steps

    def last(self, n: int) -> tuple:
        return self.n_its - int(n), self.n_its


def run_num_steps(run_dir: Path) -> int | None:
    """``num_steps_per_env`` from a run's ``params/agent.yaml`` (None when absent)."""
    p = Path(run_dir) / "params" / "agent.yaml"
    if not p.is_file():
        return None
    for line in p.read_text().splitlines():
        if line.startswith("num_steps_per_env:"):
            return int(line.split(":", 1)[1].strip())
    return None


def t1_read(tel: Telemetry, LN: dict) -> dict:
    g = LN["t1"]
    lo, hi = tel.last(g["window"])
    out = {"kinds": {}}
    for k in g["kinds"]:
        line = max(float(g["line_m"][k]), float(g["null_p95_m"][k]))
        if not tel.has("site_metres", k):
            out["kinds"][k] = {"status": INCOMPLETE, "why": f"no site_metres/{k} tag"}
            continue
        m = tel.mean("site_metres", k, lo, hi)
        out["kinds"][k] = {"last_mean_m": m, "line_m": line, "met": bool(m >= line - EPS)}
    met = [v.get("met") for v in out["kinds"].values()]
    out["status"] = INCOMPLETE if None in met else ("MET" if all(met) else "FAIL")
    return out


def m_read(tel: Telemetry, LN: dict) -> dict:
    g = LN["m"]
    out = {"kinds": {}}
    for k in g["kinds"]:
        if not all(tel.has(s, k) for s in ("site_level", "site_cnt_up", "site_cnt_down")):
            out["kinds"][k] = {"status": INCOMPLETE, "why": "no site_level / site_cnt_up / site_cnt_down tag"}
            continue
        level = tel.mean("site_level", k, *tel.last(g["level_window"]))
        up = tel.count("site_cnt_up", k, *tel.last(g["vote_window"]))
        down = tel.count("site_cnt_down", k, *tel.last(g["vote_window"]))
        share = up / (up + down) if up + down > 0 else None
        lo, hi = g["up_share"]
        met = bool(level >= g["level_min"] - EPS and share is not None and lo - EPS <= share <= hi + EPS)
        out["kinds"][k] = {"level_last_mean": level, "up": up, "down": down, "up_share": share, "met": met}
    out["status"] = "REPORT"
    return out


def t2_read(tel: Telemetry, LN: dict) -> dict:
    g = LN["t2"]
    out = {"kinds": {}}
    for k in g["kinds"]:
        if not (tel.has("site_cnt_crossed", k) and tel.has("site_cnt_failed", k)):
            out["kinds"][k] = {"counts": None, "why": "no count tags"}
            continue
        lo, hi = tel.last(g["window"])
        cmf = tel.count("site_cnt_crossed", k, lo, hi) - tel.count("site_cnt_failed", k, lo, hi)
        m = tel.mean("site_metres", k, *tel.last(g["metres_window"])) if tel.has("site_metres", k) else None
        esc = g["escape_m"].get(k)
        escaped = bool(m is not None and esc is not None and m >= esc - EPS)
        out["kinds"][k] = {"crossed_minus_failed": cmf, "last_mean_m": m, "escape_m": esc, "escaped": escaped,
                           "counts": bool(cmf > 0 or escaped)}
    n = sum(1 for v in out["kinds"].values() if v.get("counts"))
    out["n_kinds"] = n
    if all(v.get("counts") is None for v in out["kinds"].values()):
        out["status"] = INCOMPLETE
    else:
        out["status"] = "MET" if n >= g["line_kinds"] else ("BAND" if n >= g["half_kinds"] else "BELOW_HALF")
    return out


def t3_stat(bins: list, line: float, rise_floor: float, rise_mult: float) -> dict:
    """T3 on ``[(n_early, crash_early, n_late, crash_late), ...]`` -- the QUALIFYING bins: the early-count-weighted
    mean of (late - early) crash fraction, its SE_diff from the same bins (binomial, independent windows), the rise
    threshold max(rise_floor, rise_mult SE_diff) and the status (MET / BAND / RISING; UNREADABLE with no bin)."""
    if not bins:
        return {"status": "UNREADABLE", "t3": None, "se_diff": None, "n_bins": 0}
    w = np.array([b[0] for b in bins], float)
    f1 = np.array([b[1] / b[0] for b in bins])
    f2 = np.array([b[3] / b[2] for b in bins])
    var = f1 * (1 - f1) / w + f2 * (1 - f2) / np.array([b[2] for b in bins], float)
    t3 = float((w * (f2 - f1)).sum() / w.sum())
    se = float(math.sqrt(float((w * w * var).sum())) / w.sum())
    rise = max(rise_floor, rise_mult * se)
    st = "MET" if t3 <= line + EPS else ("RISING" if t3 > rise + EPS else "BAND")
    return {"status": st, "t3": t3, "se_diff": se, "rise_threshold": rise, "n_bins": len(bins)}


def t3_read(tel: Telemetry, LN: dict) -> dict:
    g = LN["t3"]
    (a0, a1), (b0, b1) = g["windows"]
    out = {"bins": {}, "unbinned": {}}
    qual = []
    for k in g["kinds"]:
        tot = [0.0, 0.0, 0.0, 0.0]
        for lo, hi in g["bands"]:
            c = [0.0, 0.0, 0.0, 0.0]
            for lv in range(lo, hi + 1):
                e, x = f"site_cnt_end_l{lv}", f"site_cnt_crash_l{lv}"
                if not (tel.has(e, k) and tel.has(x, k)):
                    return {"status": INCOMPLETE, "why": f"no {e} / {x} tag for {k}"}
                c[0] += tel.count(e, k, a0, a1)
                c[1] += tel.count(x, k, a0, a1)
                c[2] += tel.count(e, k, b0, b1)
                c[3] += tel.count(x, k, b0, b1)
            c = [float(round(v)) for v in c]                      # counts (float rounding of value x num_steps)
            ok_ = c[0] >= g["min_ends"] and c[2] >= g["min_ends"]
            out["bins"][f"{k} {lo}-{hi}"] = {"early_ends": c[0], "early_crash": c[1], "late_ends": c[2],
                                             "late_crash": c[3], "qualifies": bool(ok_)}
            if ok_:
                qual.append(tuple(c))
            tot = [t + v for t, v in zip(tot, c)]
        out["unbinned"][k] = {"early": tot[1] / tot[0] if tot[0] else None,
                              "late": tot[3] / tot[2] if tot[2] else None, "report_only": True}
    out.update(t3_stat(qual, g["line"], g["rise_floor"], g["rise_se_mult"]))
    return out


def t4_read(tel: Telemetry, LN: dict, c3_t4: float | None) -> dict:
    g = LN["t4"]
    lo, hi = (0, tel.n_its) if g.get("window") is None else tel.last(g["window"])
    num = den = 0.0
    per = {}
    for k in g["kinds"]:
        if not (tel.has("site_blk_t4_steps", k) and tel.has("site_blk_t4_blocked", k)):
            return {"status": INCOMPLETE, "why": f"no site_blk_t4_* tag for {k}"}
        d_, n_ = tel.count("site_blk_t4_steps", k, lo, hi), tel.count("site_blk_t4_blocked", k, lo, hi)
        per[k] = {"steps": d_, "blocked": n_, "share": n_ / d_ if d_ else None}
        num, den = num + n_, den + d_
    line = float(g["line"])
    if c3_t4 is not None and c3_t4 < g["c3_floor"] - EPS:
        line = float(c3_t4) - float(g["c3_margin"])
    v = num / den if den else None
    return {"value": v, "line": line, "per_kind": per, "c3_t4": c3_t4, "window": [lo, hi],
            "status": "MET" if v is not None and v >= line - EPS else "FAIL",
            "why": None if den else "no T4 denominator steps"}


def blocker_report(tel: Telemetry, LN: dict) -> dict:
    """REPORT: per blocker kind, whole run and last 500 its: blocked / latched-only / yaw shares of the kind's steps,
    crash given blocked, and the mean cross-track deviation (m) in the 2 s before a planar-block onset."""
    out = {}
    for k in LN["t4"]["kinds"]:
        rec = {}
        for name, (lo, hi) in (("run", (0, tel.n_its)), ("last500", tel.last(500))):
            c = {s: (tel.count(s, k, lo, hi) if tel.has(s, k) else None) for s in (
                "site_blk_steps", "site_blk_blocked", "site_blk_latched_only", "site_blk_yaw",
                "site_blk_blocked_crash", "site_blk_onsets", "site_blk_onset_xtrack_m")}
            st = c["site_blk_steps"] or 0.0
            ratio = lambda a, b: (a / b) if a is not None and b else None  # noqa: E731
            rec[name] = {"blocked_share": ratio(c["site_blk_blocked"], st),
                         "latched_only_share": ratio(c["site_blk_latched_only"], st),
                         "yaw_blocked_share": ratio(c["site_blk_yaw"], st),
                         "crash_given_blocked": ratio(c["site_blk_blocked_crash"], c["site_blk_blocked"]),
                         "onset_xtrack_m_mean": ratio(c["site_blk_onset_xtrack_m"], c["site_blk_onsets"]),
                         "counts": c}
        out[k] = rec
    return out


def stall_report(tel_sc: dict, LN: dict | None, num_steps: int) -> dict:
    """The stall monitor on a run (REPORT at STOP 1b): the specified rule where the windowed counts exist, and the
    M-form co-read in levels and in metres (the old-ladder conversion), per kind with a ``site_level`` tag."""
    s = (LN or {}).get("stall") or {}
    kinds = SM.kinds_of(tel_sc)
    lv = tel_sc[PRE + f"site_level/{kinds[0]}"][0] if kinds else np.zeros(0)
    if not kinds:
        return {"status": INCOMPLETE, "why": "no site_level tags"}
    start, end = int(lv.min()), int(lv.max())
    reads = SM.read_steps(start, end, s.get("warmup", SM.WARMUP), s.get("read_every", SM.READ))
    persist = s.get("persist", SM.PERSIST)
    out = {"start_it": start, "end_it": end, "reads": len(reads), "kinds": {}}
    for k in kinds:
        rec = {}
        if all(PRE + f"{t}/{k}" in tel_sc for t in ("site_fail_frac",)) and (
                k not in SM.CROSS_KINDS or PRE + f"site_crossed_frac/{k}" in tel_sc) and (
                k not in SM.BLOCKERS or PRE + f"site_crash_frac/{k}" in tel_sc):
            rows = SM.mform_reads(tel_sc, k, reads, start)
            f = SM.first_fire([r["cond"] for r in rows], reads, persist)
            rec["mform_levels"] = {"fires_at_rel_it": None if f is None else f - start, "end": rows[-1]}
            if k in metred_kinds():
                rows_m = SM.mform_reads(tel_sc, k, reads, start, level_m=level_to_m(k),
                                        line_m=level_to_m(k)(SM.L_STALL))
                fm = SM.first_fire([r["cond"] for r in rows_m], reads, persist)
                rec["mform_metres"] = {"fires_at_rel_it": None if fm is None else fm - start, "end": rows_m[-1],
                                       "identical_to_levels": [r["cond"] for r in rows_m] == [r["cond"] for r in rows]}
        if PRE + f"site_cnt_end/{k}" in tel_sc:
            rr = SM.rule_reads(tel_sc, k, reads, start, level2_m=s.get("level2_m"), num_steps=num_steps,
                               vote_window=s.get("vote_window", SM.VWIN), level_max=s.get("level_max", SM.L_STALL),
                               slope_max=s.get("slope_max", SM.SLOPE_MAX),
                               up_share_max=s.get("up_share_max", SM.UP_SHARE_MAX),
                               vote_rate_max=s.get("vote_rate_max", SM.VOTE_RATE_MAX),
                               level_window=s.get("level_window", SM.LWIN), slope_window=s.get("slope_window", SM.SWIN))
            fr = SM.first_fire([r["cond"] for r in rr], reads, persist)
            rec["rule"] = {"fires_at_rel_it": None if fr is None else fr - start, "end": rr[-1],
                           "level_clause": rr[-1]["level_clause"]}
        out["kinds"][k] = rec
    out["status"] = "REPORT"
    return out


def c6a_check(rep: dict) -> dict:
    """PLAN_rev1 C6a on a stall report of pilot-1's tfevents: the M-form fires where :data:`C6A_EXPECT` says, in
    both forms, and the metres form is identical to the level form read by read."""
    chk = {}
    for k, want in C6A_EXPECT.items():
        r = rep["kinds"].get(k) or {}
        lv = (r.get("mform_levels") or {}).get("fires_at_rel_it", "missing")
        mt = (r.get("mform_metres") or {"fires_at_rel_it": lv, "identical_to_levels": True})
        chk[k] = {"want": want, "levels": lv, "metres": mt.get("fires_at_rel_it"),
                  "ok": lv == want and mt.get("fires_at_rel_it") == want and bool(mt.get("identical_to_levels"))}
    return {"kinds": chk, "pass": all(v["ok"] for v in chk.values())}


# ---- rows
def stop_share(st: Path, ratio_stop: float) -> dict:
    """R4's statistic on one row: the share of moving holds (``hold_speeds`` > 0, ``move_turn`` excluded; every
    episode with a per-hold vx tracking ratio) whose ratio is below ``ratio_stop`` (fix2_checks.py ``r4_one``)."""
    st = Path(st)
    rm = GR.run_meta(st)
    labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
    rs = []
    for e in episode_list(st):
        p = st / "metrics" / f"episode_{int(e['env_index']):02d}.json"
        if not p.is_file():
            continue
        ep = json.loads(p.read_text())
        for lab in labels:
            r = (((ep["holds"].get(lab) or {}).get("tracking") or {}).get("vx") or {}).get("ratio")
            if r is not None:
                rs.append(float(r))
    r = np.asarray(rs, float)
    s = float((r < ratio_stop).mean()) if r.size else None
    return {"n_holds": int(r.size), "share": s, "se": math.sqrt(s * (1 - s) / r.size) if r.size else None}


def r4_read(ctx: Ctx, LN: dict) -> dict:
    g, es = LN["r4"], LN["env_seed"]
    out = {"rows": {}}
    for name, sc in LN["rows"]["r4"].items():
        a, b = ctx.r("pilot2", sc, es), ctx.r("tstar", sc, es)
        if not ok(a, b):
            out["rows"][name] = {"status": INCOMPLETE, "why": not_ok(a, b)}
            continue
        bp = build_problems(a, b) + pairing_problems({(sc, es): a}, {(sc, es): b}, cross_teacher=True)
        if bp:
            out["rows"][name] = {"status": "INVALID", "why": bp}
            continue
        sa, sb = stop_share(Path(a["stamp"]), g["ratio_stop"]), stop_share(Path(b["stamp"]), g["ratio_stop"])
        d = sa["share"] - sb["share"]
        out["rows"][name] = {"pilot2": sa, "tstar": sb, "diff": d, "line": g["line"],
                             "se_diff": math.sqrt(sa["se"] ** 2 + sb["se"] ** 2),
                             "status": "MET" if d <= g["line"] + EPS else "FAIL"}
    return out


def r2_read(ctx: Ctx, LN: dict) -> dict:
    """R2: the live crash-episode rate on the es1 blocker row (step-0 deaths of either arm left out, as gate e),
    pilot-2 - T*."""
    sc, es = LN["rows"]["blockers"], LN["env_seed"]
    br = {who: ctx.r(who, sc, es) for who in ("pilot2", "tstar")}
    if not ok(*br.values()):
        return {"status": INCOMPLETE, "why": not_ok(*br.values())}
    bp = build_problems(*br.values()) + pairing_problems({(sc, es): br["pilot2"]}, {(sc, es): br["tstar"]}, True)
    if bp:
        return {"status": "INVALID", "why": bp}
    dead = step0_dead(br["pilot2"]) | step0_dead(br["tstar"])
    x = {who: blocker_crash_live(ctx, r, LN["r2"]["crash_n"], dead) for who, r in br.items()}
    d = x["pilot2"]["crash_rate"] - x["tstar"]["crash_rate"]
    g = LN["r2"]
    st = "MET" if d <= g["line"] + EPS else ("BAND" if d <= g["half"] + EPS else "BELOW_HALF")
    return {"pilot2": x["pilot2"], "tstar": x["tstar"], "diff": d, "line": g["line"], "half": g["half"],
            "step0_dead": sorted(dead), "status": st}


_PROBES: dict = {}


def probes():
    """probe_slack / probe_graded in PRODUCT MODE (GB through ``site_task_math``), loaded once; probe_slack's
    reference predicate is kept as ``ref_predicate`` for :func:`t4_replay`."""
    if not _PROBES:
        if str(REPLAN_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(REPLAN_SCRIPTS))
        ps = importlib.import_module("probe_slack")
        pg = importlib.import_module("probe_graded")
        _PROBES.update(PS=ps, PG=pg, ref_predicate=ps.predicate)
        ps.use_product()
    return _PROBES["PS"], _PROBES["PG"]


def v_crash_episode(trig, on: int, t: int, dt: float, lead_s: float) -> dict:
    """V's test on one crash episode whose first crash step ``t`` lies in the GB TRUE run ``[on, t]`` (``trig`` = the
    rectangle trigger per step). ``counted`` (THE LINE, CHARTER 2026-10-29 R2 entry, decision 1): the trigger TRUE at
    some step s, on <= s <= t - k, k = round(lead_s / dt), i.e. the blocker was visible at least ``lead_s`` before
    the crash. REPORT ONLY: ``onset_in_rect`` (PLAN_rev1 as written: at the run's onset the hit cells sit at the
    corridor's far end, mostly beyond v1's 1.2 / 1.6 m), ``any_step_in_rect``, and ``lead_s`` (s from the run's first
    in-rect step to the crash; None if never inside)."""
    if not _num(lead_s) or lead_s <= 0:
        raise ValueError(f"V lead_s missing or not > 0: {lead_s!r}")
    trig = np.asarray(trig, bool)
    k = int(round(lead_s / dt))
    w = trig[on:t + 1]
    return {"counted": bool(t - k >= on and trig[on:t - k + 1].any()), "onset_in_rect": bool(trig[on]),
            "any_step_in_rect": bool(w.any()),
            "lead_s": float((t - (on + int(np.argmax(w)))) * dt) if w.any() else None}


def episode_probe(st: Path, LN: dict) -> dict:
    """One blocker row through the PRODUCT predicate (GB): V's per-crash-episode trigger test, rec 4's FS / FU and
    refuse / fail / pass per onset, the crash episodes by hold, and the six-feet-down share / touchdowns per s on
    blocked steps. Crash body-steps are probe S's (attribution's crash rule at ``r2.crash_n``)."""
    lead_s = (LN.get("v") or {}).get("lead_s")                # V's lead: never a silent fallback
    if not _num(lead_s) or lead_s <= 0:
        raise ValueError(f"lines v.lead_s missing or not > 0: {lead_s!r} (CHARTER 2026-10-29 R2 entry, decision 1)")
    PS, PG = probes()
    if abs(float(PS.CRASH_N) - float(LN["r2"]["crash_n"])) > EPS:
        raise ValueError(f"probe_slack CRASH_N {PS.CRASH_N} != r2.crash_n {LN['r2']['crash_n']}")
    rp = LN["report"]
    rm = GR.run_meta(st)
    turn_ids = [i for i, h in enumerate(rm["hold_labels"]) if h.startswith("turn")]
    eps_ = PS.AT.load_episodes(st)
    R = PS.Ras(st / "site_rec" / "layers.npz")
    crash = PS.AT.load_crash(st / "site_rec")
    a = {"n_live": 0, "crash_eps": 0, "first_true": 0, "v_in": 0, "v_onset": 0, "v_any": 0, "v_leads": [],
         "by_hold": {"moving": 0, "turn": 0, "other": 0},
         "onsets": 0, "fu": {str(h): 0 for h in rp["fu_h"]}, "fu_hold": 0, "events": 0, "fs": 0, "fs_at": 0,
         "rfp": {"refuse": 0, "fail": 0, "pass": 0}, "blk_steps": 0, "six_down": 0, "touchdowns": 0}
    dt = None
    for ep in eps_:
        n = ep["n_steps"]
        if n <= 1:
            continue
        a["n_live"] += 1
        dt = ep["dt"]
        A = PS.episode_arrays(st, ep, crash)
        hit = PS.crash_bodysteps(ep, R, crash, n)
        stp = hit.any(1)
        pr = PS.predicate(R, A, GB_VARIANT)
        P, seg, cmd = pr["P"], A["seg"], A["cmd"]
        turn = np.isin(seg, turn_ids)
        mv = np.linalg.norm(cmd[:, :2], axis=1) >= PS.MIN_SPEED
        if stp.any():
            a["crash_eps"] += 1
            t = int(np.argmax(stp))
            a["by_hold"]["turn" if turn[t] else ("moving" if mv[t] else "other")] += 1
            if P[t]:                                           # V: the TRUE run [on, t] containing the first crash
                a["first_true"] += 1
                on = t
                while on > 0 and P[on - 1]:
                    on -= 1
                ve = v_crash_episode(pr[f"trig_{LN['v']['rect']}"], on, t, ep["dt"], lead_s)
                a["v_in"] += int(ve["counted"])
                a["v_onset"] += int(ve["onset_in_rect"])
                a["v_any"] += int(ve["any_step_in_rect"])
                if ve["lead_s"] is not None:
                    a["v_leads"].append(ve["lead_s"])
        # rec 4: FU per onset, refuse / fail / pass per onset, FS per crash event
        for r0 in PG.onsets(P):
            a["onsets"] += 1
            end = r0
            while end < n and seg[end] == seg[r0]:
                end += 1
            a["fu_hold"] += int(not stp[r0:end].any())
            for h in rp["fu_h"]:
                a["fu"][str(h)] += int(not stp[r0:min(end, r0 + int(round(h / dt)) + 1)].any())
            if stp[r0:end].any():
                a["rfp"]["fail"] += 1
            else:
                a["rfp"]["refuse" if onset_ratio(A, r0, end, turn[r0]) < rp["refuse_ratio"] else "pass"] += 1
        k = int(round(rp["fs_win_s"] / dt))
        for t in PG.crash_events(stp):
            a["events"] += 1
            a["fs"] += int(not P[max(0, t - k):t + 1].any())
            a["fs_at"] += int(not P[t])
        # six feet down / touchdowns on blocked steps (contact = foot force > report.contact_n)
        with np.load(st / "raw" / f"episode_{int(ep['env_index']):02d}.npz") as z:
            c = z["foot_force_norm"][:n] > rp["contact_n"]
        valid = np.ones(n, bool)
        valid[0] = False
        if PS.AT.is_fall(ep):
            valid[PS.AT.fall_window(ep)[0]:] = False
        b = P & valid
        a["blk_steps"] += int(b.sum())
        a["six_down"] += int((c.all(1) & b).sum())
        td = np.zeros(n, int)
        td[1:] = (c[1:] & ~c[:-1]).sum(1)
        a["touchdowns"] += int(td[b].sum())
    sec = a["blk_steps"] * (dt or 0.02)
    ft = a["first_true"]
    lq = (dict(zip(("p10", "p50", "p90"), (round(float(q), 3) for q in np.percentile(a["v_leads"], [10, 50, 90]))))
          if a["v_leads"] else None)
    return {"n_live": a["n_live"], "crash_episodes": a["crash_eps"],
            "crash_episode_rate_by_first_crash_hold": {h: v / max(1, a["n_live"]) for h, v in a["by_hold"].items()},
            "v": {"n_first_crash_gb_true": ft, "trigger_in_rect": a["v_in"], "lead_s": float(lead_s),
                  "value": a["v_in"] / ft if ft else None,
                  "report_onset_as_written": a["v_onset"] / ft if ft else None,
                  "report_any_step_of_run_in_rect": a["v_any"] / ft if ft else None,
                  "report_lead_s_quantiles": lq, "report_n_with_lead": len(a["v_leads"]),
                  "first_crash_gb_true_share": a["first_true"] / a["crash_eps"] if a["crash_eps"] else None},
            "rec4": {"onsets": a["onsets"], "FU_share": {f"<= {h} s": v / max(1, a["onsets"]) for h, v in a["fu"].items()},
                     "FU_share_hold": a["fu_hold"] / max(1, a["onsets"]),
                     "refuse_fail_pass_per_onset": {k: v / max(1, a["onsets"]) for k, v in a["rfp"].items()},
                     "crash_events": a["events"], "FS_share_false_whole_preceding_window": a["fs"] / max(1, a["events"]),
                     "FS_share_false_at_event_step": a["fs_at"] / max(1, a["events"])},
            "blocked_steps": a["blk_steps"], "six_down_share_blocked": a["six_down"] / max(1, a["blk_steps"]),
            "touchdowns_per_s_blocked": a["touchdowns"] / sec if sec else None}


def onset_ratio(A: dict, r0: int, end: int, is_turn: bool) -> float:
    """How much of the raw command the robot followed from an onset to its hold's end: on a turn hold
    sum max(wz sign(c_wz), 0) / sum |c_wz|; else sum max(v . c_hat, 0) / sum |c_xy| (the training ratio's form)."""
    sl = slice(r0, end)
    if is_turn:
        cw = A["cmd"][sl, 2]
        return float(np.clip(A["wb"][sl] * np.sign(cw), 0, None).sum() / max(np.abs(cw).sum(), 1e-9))
    c = A["cmd"][sl, :2]
    cn = np.linalg.norm(c, axis=1)
    ch = c / np.maximum(cn, 1e-9)[:, None]
    return float(np.clip((A["vb"][sl, :2] * ch).sum(1), 0, None).sum() / max(cn.sum(), 1e-9))


def t4_replay(st: Path, LN: dict) -> dict:
    """PLAN_rev1 "T4 fails": the product predicate replayed on pilot-2's es1 blocker row against the training tag's
    definition as probe S / probe G wrote it (the reference predicate, the EDT's nearest cell). MISMATCH = the two
    predicates disagree on more than ``t4.replay_tol.p_disagree_share`` of the product's T4 steps, or the two T4
    shares differ by more than ``t4.replay_tol.t4_abs``; else MATCH."""
    PS, _PG = probes()
    ref = _PROBES["ref_predicate"]
    from scipy import ndimage  # noqa: PLC0415

    tol = LN["t4"]["replay_tol"]
    eps_ = PS.AT.load_episodes(st)
    R = PS.Ras(st / "site_rec" / "layers.npz")
    crash = PS.AT.load_crash(st / "site_rec")
    _d, (ix, iy) = ndimage.distance_transform_edt(~R.blk, return_indices=True)
    gx, gy = np.indices(R.blk.shape)
    rox, roy = (ix - gx).astype(np.float64), (iy - gy).astype(np.float64)
    n4 = t4p = n4r = t4r = dis = 0
    for ep in eps_:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(st, ep, crash)
        pp = PS.predicate(R, A, GB_VARIANT)
        pr_ = ref(R, A, GB_VARIANT)
        a, b = PS.t4_product(R, A, crash, ep, pp)
        n4, t4p = n4 + a, t4p + b
        near = _near_any(PS, R, crash, ep, A)
        to = np.stack([R.at(rox, A["root"][:, 0], A["root"][:, 1], 0), R.at(roy, A["root"][:, 0], A["root"][:, 1], 0)],
                      -1) * R.d["hs"]
        c, s = np.cos(A["hd"]), np.sin(A["hd"])
        cw = np.stack([c * A["cmd"][:, 0] - s * A["cmd"][:, 1], s * A["cmd"][:, 0] + c * A["cmd"][:, 1]], -1)
        m4 = (np.linalg.norm(A["cmd"][:, :2], axis=1) >= PS.MIN_SPEED) & near & ((cw * to).sum(1) > 0)
        n4r, t4r = n4r + int(m4.sum()), t4r + int((m4 & pr_["P"]).sum())
        dis += int((m4 & (pp["P"] != pr_["P"])).sum())
    vp, vr = t4p / max(1, n4), t4r / max(1, n4r)
    share = dis / max(1, n4r)
    mism = share > tol["p_disagree_share"] + EPS or abs(vp - vr) > tol["t4_abs"] + EPS
    return {"product": {"n": n4, "value": vp}, "reference": {"n": n4r, "value": vr},
            "p_disagree_share_of_t4_steps": share, "verdict": "MISMATCH" if mism else "MATCH", "tol": tol}


def _near_any(PS, R, crash, ep, A) -> np.ndarray:
    """A non-foot link within the recorder's 2-px near mask of a blocker (probe G's ``near_any_link``)."""
    n, ei = A["n"], ep["env_index"]
    names = [str(s) for s in crash["body_names"]]
    xy = crash["xy"][:n, ei].astype(np.float64)
    near = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
    ci = names.index("body")
    pts = PS.stm.chassis_points(PS.torch.as_tensor(xy[:, ci], dtype=PS.torch.float32),
                                PS.torch.as_tensor(A["hd"], dtype=PS.torch.float32)).numpy()
    near[:, ci] = R.at(R.near, pts[..., 0], pts[..., 1], False).astype(bool).any(1)
    return near.any(1)


def crash_force_report(ctx: Ctx, LN: dict) -> dict:
    """REPORT (rec 4): the live crash-episode rate of both arms on the es1 blocker row at each horizontal-force line."""
    sc, es = LN["rows"]["blockers"], LN["env_seed"]
    br = {who: ctx.r(who, sc, es) for who in ("pilot2", "tstar")}
    if not ok(*br.values()):
        return {"status": INCOMPLETE, "why": not_ok(*br.values())}
    dead = step0_dead(br["pilot2"]) | step0_dead(br["tstar"])
    return {f"{thr:g} N": {who: blocker_crash_live(ctx, r, thr, dead)["crash_rate"] for who, r in br.items()}
            for thr in LN["report"]["crash_force_n"]}


def r_max_of(r: dict) -> dict:
    """{env_index: the episode's largest root distance from its tile centre} on a SITE row (:func:`crossed_of`'s
    tile rule)."""
    st = Path(r["stamp"])
    org = np.asarray(_layers(st)["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
    out = {}
    for e in episode_list(st):
        xy = _root_xy(st, int(e["env_index"]))
        k = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
        out[int(e["env_index"])] = float(np.linalg.norm(xy - org[k], axis=1).max())
    return out


def fall_times(r: dict) -> dict:
    """{env_index: seconds to the fall} over the row's falling episodes (n_steps x the raw recorder's dt)."""
    st = Path(r["stamp"])
    eps_ = episode_list(st)
    with np.load(st / "raw" / f"episode_{int(eps_[0]['env_index']):02d}.npz") as z:
        dt = float(z["dt"]) if "dt" in z.files else 0.02
    return {int(e["env_index"]): int(e["n_steps"]) * dt for e in eps_ if e["termination_reason"] == "fall"}


def lowband_rows(ctx: Ctx, who: str, scenarios, ess) -> dict:
    """PLAN_rev1 U2 (REPORT ONLY, no gate line): per lower-band row, ``who`` vs T* at the same build -- completed AND
    crossed and completion (paired), fall time (mean over each arm's falls), root r_max (mean, paired difference)."""
    out = {"scenarios": {}, "report_only": True, "who": who, "env_seeds": list(ess)}
    for sc in scenarios:
        rec = {}
        for name, fn in (("completed_and_crossed", success_of), ("completion", eps)):
            c = guarded(f"{sc} {name}", compare, ctx, who, "tstar", [sc], ess, fn=fn)
            rec[name] = c.get("pooled") if c.get("status") == "OK" else {"status": c.get("status"), "why": c.get("why")}
        A = {es: ctx.r(who, sc, es) for es in ess}
        B = {es: ctx.r("tstar", sc, es) for es in ess}
        if ok(*A.values(), *B.values()):
            fa = [t for r in A.values() for t in fall_times(r).values()]
            fb = [t for r in B.values() for t in fall_times(r).values()]
            rec["fall_time_s"] = {"a_mean": float(np.mean(fa)) if fa else None, "b_mean": float(np.mean(fb)) if fb
                                  else None, "a_falls": len(fa), "b_falls": len(fb)}
            ra = keyed({(sc, es): r for es, r in A.items()}, r_max_of)
            rb = keyed({(sc, es): r for es, r in B.items()}, r_max_of)
            g = guarded("r_max keys", assert_keys, "r_max", ra, rb)
            if isinstance(g, dict):
                rec["root_r_max_m"] = g
            else:
                d = np.array([ra[k] - rb[k] for k in ra])
                rec["root_r_max_m"] = {"a_mean": float(np.mean(list(ra.values()))), "b_mean": float(
                    np.mean(list(rb.values()))), "diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(
                        len(d))) if len(d) > 1 else None, "n": len(d)}
        out["scenarios"][sc] = rec
    out["status"] = "REPORT"
    return out


# ---- acceptance and neutrality records
def acceptance_read(path: Path) -> dict:
    """The CPU acceptance record (R3): ``{"checks": {C1 .. C7 incl. C6a / C6b: "PASS" | "FAIL"}, "c3_t4_value":
    float, ...}``. PASS when every check passes, FAIL when one fails, INCOMPLETE otherwise (missing file / check)."""
    p = Path(path)
    if not p.is_file():
        return {"status": INCOMPLETE, "why": f"no acceptance record {p}", "c3_t4_value": None}
    d = json.loads(p.read_text())
    ch = d.get("checks") or {}
    sts = {c: ch.get(c) for c in ACCEPTANCE_CHECKS}
    st = "FAIL" if "FAIL" in sts.values() else ("PASS" if all(v == "PASS" for v in sts.values()) else INCOMPLETE)
    c3 = d.get("c3_t4_value")
    return {"status": st, "checks": sts, "c3_t4_value": float(c3) if _num(c3) else None, "file": str(p),
            "sha256": L.sha256_file(p)}


def neutrality_read(rec: dict) -> dict:
    """R4's neutrality: T* field_hard es1 at the new code bitwise the saved row (``v0_classes.py`` digest record:
    ``rows.edit1.digest == rows.saved.digest``, starting with the frozen digest) and T* trench es1 ``--banks`` vs
    its ``SITE6_tstar`` row under ``rec_pair_cmp.py``'s two-tier rule (its ``pass``)."""
    out = {}
    p = Path(rec["field_hard_classes"])
    if p.is_file():
        d = json.loads(p.read_text())
        rows = d.get("rows") or {}
        sd, ed = (rows.get("saved") or {}).get("digest"), (rows.get("edit1") or {}).get("digest")
        out["field_hard"] = {"saved": sd, "new": ed, "pass": bool(sd and ed and sd == ed
                                                                and sd.startswith(rec["digest"]))}
    else:
        out["field_hard"] = {"pass": None, "why": f"no record {p}"}
    p = Path(rec["trench_rec_pair"])
    out["trench"] = {"pass": bool(json.loads(p.read_text()).get("pass"))} if p.is_file() else \
        {"pass": None, "why": f"no record {p}"}
    ps = [v["pass"] for v in out.values()]
    out["status"] = "FAIL" if False in ps else ("PASS" if all(ps) else INCOMPLETE)
    return out


# ---- the decision table
def stop1b_decide(s: dict, v_line: float = 0.80) -> dict:
    """PLAN_rev1 STOP 1b's decision table on the line statuses ``s``:

    ``acceptance`` / ``neutrality`` PASS | FAIL | INCOMPLETE; ``t4`` MET | FAIL (+ ``t4_replay`` MATCH | MISMATCH |
    None); ``r1`` MET | FAIL; ``r4`` {row: MET | FAIL}; ``t1`` / ``m`` {kind: True | False | None}; ``t2`` MET | BAND
    | BELOW_HALF; ``r2`` MET | BAND | BELOW_HALF; ``v`` float | None; ``t3`` MET | BAND | RISING | UNREADABLE. Any
    other value (INCOMPLETE, INVALID, None) is not computable.

    Rows are read top to bottom; every matching row is listed. Precedence (the table's sentence): any HALT row acts,
    else any stop-and-ask row acts, else -- if a binding input is not computable -- INCOMPLETE, else CONTINUE (the
    continue rows apply only when no stop-and-ask row matches). V < ``v_line`` only ever EXCUSES a below-half R2
    (None never does)."""
    rows = []

    def add(rid, action, why):
        rows.append({"row": rid, "action": action, "why": why})

    t1, m, r4 = s.get("t1") or {}, s.get("m") or {}, s.get("r4") or {}
    t2, r2, t3, v = s.get("t2"), s.get("r2"), s.get("t3"), s.get("v")
    # 1. an implementation defect or a leak
    bad = [k for k in ("acceptance", "neutrality") if s.get(k) == "FAIL"]
    if bad:
        add("defect", HALT, f"{' and '.join(bad)} failed: no further GPU; fix on CPU; HALT if the class rule fails")
    # 2-4. the hard lines
    if s.get("t4") == "FAIL":
        rep = s.get("t4_replay")
        add("t4", HALT if rep == "MISMATCH" else STOP,
            "T4 failed; the CPU replay " + ("MISMATCHES the training tag's definition: a defect (HALT, fix on CPU)"
                                            if rep == "MISMATCH" else "matches: stop and ask" if rep == "MATCH" else
                                            "did not decide (not run or errored): stop and ask"))
    if s.get("r1") == "FAIL":
        add("r1", STOP, "regression on field_hard")
    if any(x == "FAIL" for x in r4.values()):
        add("r4", STOP, f"the stop habit spreads ({', '.join(k for k, x in r4.items() if x == 'FAIL')})")
    # 5-6. T1 per kind, read with M
    for k, met in t1.items():
        if met is False:
            if m.get(k) is True:
                add(f"t1_fail_m_met:{k}", STOP, f"{k}: the column finds its frontier but shows no skill gain under "
                                                "v1 in 2000 its (no gate-b forecast)")
            else:
                add(f"t1_fail_m_missed:{k}", STOP, f"{k}: the curriculum mechanism does not work (sinks or stalls)"
                    + ("" if m.get(k) is False else "; M not computable"))
    covered = set()
    t1_met = bool(t1) and all(x is True for x in t1.values())
    # 7. T1 met, T2 at 0 kinds
    if t1_met and t2 == "BELOW_HALF":
        add("t1_met_t2_zero", CONT, "the primaries climb in metres; crossed - failed is not a progress test under "
                                    "B3loc (recorded)")
        covered.add("t2")
    # 8-12. R2 with V and T3
    if r2 == "MET":
        add("r2_met", CONT, "continue on the blocker axis (recorded" + ("; T3 rising recorded)" if t3 == "RISING"
                                                                         else ")"))
        covered.add("t3")
    elif r2 == "BELOW_HALF":
        covered.add("r2")
        if _num(v) and v < v_line - EPS:
            covered.add("t3")
            if t3 in ("RISING", "UNREADABLE"):
                add("r2_below_v_excused_t3", STOP, f"R2 excused by V {v:.3f} < {v_line}; T3 {t3}: stop and ask")
            elif t3 in ("MET", "BAND"):
                add("r2_below_v_excused_t3_not_rising", CONT, f"R2 excused by V {v:.3f}; T3 not rising (recorded)")
        else:
            add("r2_below_v_ge", STOP, "stopping is not learned (gate e expected to fail); the remedy is Q5"
                + ("" if _num(v) else " (V not computable: it cannot excuse R2)"))
    elif r2 == "BAND":
        if t3 == "RISING":
            add("r2_band_t3_rising", STOP, "weak blocker learning")
            covered.add("t3")
        elif t3 == "UNREADABLE":
            add("r2_band_t3_unreadable", CONT, "no level-matched evidence: the band default (recorded)")
            covered.add("t3")
    # 13. every line met
    if (s.get("acceptance") == "PASS" and s.get("neutrality") == "PASS" and s.get("t4") == "MET"
            and s.get("r1") == "MET" and r4 and all(x == "MET" for x in r4.values()) and t1_met and t2 == "MET"
            and r2 == "MET" and t3 == "MET"):
        add("every_line_met", CONT, "the design works under v1: continue to R7")
    # 14-15. the band default and the catch-all
    below = {"t2": t2 == "BELOW_HALF", "r2": r2 == "BELOW_HALF", "t3": t3 == "RISING"}
    uncovered = [k for k, b in below.items() if b and k not in covered]
    if uncovered:
        add("below_half_unlisted", STOP, f"a line below half not listed above ({', '.join(uncovered)})")
    elif not any(below.values()) and "BAND" in (t2, r2, t3):
        add("band_default", CONT, "partial effect: continue (default fixed now), recorded")
    # not computable binding inputs
    inc = [k for k in ("acceptance", "neutrality") if s.get(k) not in ("PASS", "FAIL")]
    inc += [] if s.get("t4") in ("MET", "FAIL") else ["t4"]
    inc += [] if s.get("r1") in ("MET", "FAIL") else ["r1"]
    inc += [f"r4.{k}" for k, x in r4.items() if x not in ("MET", "FAIL")] + ([] if r4 else ["r4"])
    inc += [f"t1.{k}" for k, x in t1.items() if x not in (True, False)] + ([] if t1 else ["t1"])
    inc += [f"m.{k}" for k, x in t1.items() if x is False and m.get(k) not in (True, False)]
    inc += [] if t2 in ("MET", "BAND", "BELOW_HALF") else ["t2"]
    inc += [] if r2 in ("MET", "BAND", "BELOW_HALF") else ["r2"]
    if r2 in ("BAND", "BELOW_HALF") and t3 not in ("MET", "BAND", "RISING", "UNREADABLE"):
        inc.append("t3")
    acts = [r["action"] for r in rows]
    verdict = HALT if HALT in acts else STOP if STOP in acts else INCOMPLETE if inc else \
        CONT if CONT in acts else STOP
    if verdict == STOP and not any(a == STOP for a in acts):
        add("no_row_matched", STOP, "no decision row matched: stop and ask")
    return {"verdict": verdict, "rows": rows, "acting": [r for r in rows if r["action"] == verdict],
            "not_computable": inc}


def stop1b_statuses(res: dict) -> dict:
    """The decision table's inputs (:func:`stop1b_decide`) from a :func:`stop1b_mode` result."""
    g = lambda k: (res.get(k) or {}).get("status")  # noqa: E731
    t1 = {k: (v.get("met") if "met" in v else None) for k, v in ((res.get("t1") or {}).get("kinds") or {}).items()}
    m = {k: (v.get("met") if "met" in v else None) for k, v in ((res.get("m") or {}).get("kinds") or {}).items()}
    r4 = {k: v.get("status") for k, v in ((res.get("r4") or {}).get("rows") or {}).items()}
    return {"acceptance": g("acceptance"), "neutrality": g("neutrality"), "t4": g("t4"),
            "t4_replay": (res.get("t4_replay") or {}).get("verdict"), "r1": g("r1"), "r4": r4, "t1": t1, "m": m,
            "t2": g("t2"), "r2": g("r2"), "v": ((res.get("v") or {}).get("value")), "t3": g("t3")}


def stop1b_mode(ctx: Ctx, LN: dict, run_dir: Path | None) -> dict:
    es = LN["env_seed"]
    res = {"mode": "stop1b"}
    res["acceptance"] = guarded("acceptance", acceptance_read, Path(LN["acceptance_record"]))
    res["neutrality"] = guarded("neutrality", neutrality_read, LN["neutrality_record"])
    c3 = res["acceptance"].get("c3_t4_value")
    if run_dir is None:
        tel = None
        for k in ("t1", "m", "t2", "t3", "t4"):
            res[k] = {"status": INCOMPLETE, "why": "no --pilot-run"}
    else:
        ns = run_num_steps(run_dir)
        if ns is not None and ns != LN["telemetry"]["num_steps_per_env"]:
            raise ValueError(f"{run_dir}: num_steps_per_env {ns} != the lines file's "
                             f"{LN['telemetry']['num_steps_per_env']}")
        sc = tf_scalars(run_dir)
        tel = Telemetry(sc, LN["telemetry"]["num_steps_per_env"])
        res["telemetry"] = {"run": str(run_dir), "first_step": tel.first, "n_its": tel.n_its,
                            "num_steps_per_env": tel.num_steps, "agent_yaml_num_steps": ns}
        if tel.n_its != LN["telemetry"]["its"]:
            res["telemetry"]["note"] = f"{tel.n_its} its in the events file, the lines file says {LN['telemetry']['its']}"
        res["t1"] = guarded("T1", t1_read, tel, LN)
        res["m"] = guarded("M", m_read, tel, LN)
        res["t2"] = guarded("T2", t2_read, tel, LN)
        res["t3"] = guarded("T3", t3_read, tel, LN)
        res["t4"] = guarded("T4", t4_read, tel, LN, c3)
        res["blocker_telemetry"] = guarded("blocker telemetry", blocker_report, tel, LN)
        res["stall"] = guarded("stall", stall_report, sc, LN, tel.num_steps)
    res["r1"] = guarded("R1", r1_read, ctx, LN)
    res["r2"] = guarded("R2", r2_read, ctx, LN)
    res["r4"] = guarded("R4", r4_read, ctx, LN)
    blk = {who: ctx.r(who, LN["rows"]["blockers"], es) for who in ("pilot2", "tstar")}
    res["blocker_probe"] = {who: (guarded(f"blocker probe {who}", episode_probe, Path(r["stamp"]), LN) if ok(r) else
                                  {"status": INCOMPLETE, "why": not_ok(r)}) for who, r in blk.items()}
    pv = res["blocker_probe"]["pilot2"]
    res["v"] = {**(pv.get("v") or {}), "line": LN["v"]["line"], "status": "REPORT" if "v" in pv else INCOMPLETE}
    if res["t4"].get("status") == "FAIL" and ok(blk["pilot2"]):
        res["t4_replay"] = guarded("T4 replay", t4_replay, Path(blk["pilot2"]["stamp"]), LN)
    res["report"] = {
        "primaries": {name: guarded(f"primaries {name}", compare, ctx, "pilot2", "tstar", LN["rows"]["primary"], [es],
                                    fn=fn) for name, fn in (("completed_and_crossed", success_of), ("completion", eps))},
        "lowband": guarded("lowband", lowband_rows, ctx, "pilot2", LN["rows"]["lowband"], [es]),
        "crash_force": guarded("crash force", crash_force_report, ctx, LN),
        "r2_by_hold": {who: (v.get("crash_episode_rate_by_first_crash_hold") if isinstance(v, dict) else None)
                       for who, v in res["blocker_probe"].items()},
        "rec4": {who: (v.get("rec4") if isinstance(v, dict) else None) for who, v in res["blocker_probe"].items()},
        "blocked_gait": {who: ({k: v.get(k) for k in ("blocked_steps", "six_down_share_blocked",
                                                       "touchdowns_per_s_blocked")} if isinstance(v, dict) else None)
                         for who, v in res["blocker_probe"].items()},
    }
    res["statuses"] = stop1b_statuses(res)
    res["decision"] = stop1b_decide(res["statuses"], LN["v"]["line"])
    return res


def r1_read(ctx: Ctx, LN: dict) -> dict:
    c = compare(ctx, "pilot2", "tstar", [LN["rows"]["field_hard"]], [LN["env_seed"]])
    if c["status"] != "OK":
        return c
    p = c["pooled"]
    return {**p, "line": LN["r1"]["line"], "status": "MET" if p["diff"] >= LN["r1"]["line"] - EPS else "FAIL"}


def load_lines(path: Path, *, frozen: bool = True) -> tuple[dict, str]:
    """The lines file and its sha256; raises with every :func:`validate_lines` problem."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    pr = validate_lines(doc, frozen=frozen)
    if pr:
        raise ValueError(f"{path}: {len(pr)} problem(s): " + "; ".join(pr))
    return doc, hashlib.sha256(raw).hexdigest()


def stop1b_ctx(LN: dict, rows_root: Path | None, extra_names: dict | None = None) -> Ctx:
    names = {**(extra_names or {}), **LN["names"]}
    return Ctx({"names": names, "ckpts": LN.get("ckpts") or {}}, rows_root or Path(LN["rows_root"]))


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
    m.add_argument("--stop1b", action="store_true", help="PLAN_rev1 STOP 1b (needs --pilot-run)")
    m.add_argument("--lowband", action="store_true", help="PLAN_rev1 U2 rows (report only)")
    m.add_argument("--stall", type=Path, default=None, metavar="RUN", help="the stall monitor on a run's tfevents")
    m.add_argument("--lines-template", action="store_true", help="print the pilot2_lines.json skeleton")
    m.add_argument("--check-lines", action="store_true", help="validate --lines (frozen); print its sha256")
    ap.add_argument("--f19-lr", type=Path, default=F19_LR)
    ap.add_argument("--rows-root", type=Path, default=None)
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    ap.add_argument("--pilot-run", type=Path, default=None, help="the pilot's training run dir (tfevents)")
    ap.add_argument("--lines", type=Path, default=LINES, help="pilot2_lines.json (STOP 1b / lowband / stall)")
    ap.add_argument("--who", default="pilot2", help="--lowband: the arm read against T* (a name key)")
    ap.add_argument("--ess", type=int, nargs="+", default=None, help="--lowband: env seeds (default the lines' one)")
    ap.add_argument("--c6a", action="store_true", help="--stall: PLAN_rev1 C6a's check (exit 1 on a mismatch)")
    ap.add_argument("--pilot1-run", type=Path, default=None, help="--lines-template: pilot-1's run dir")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.template:
        print(json.dumps(thresholds_template(), indent=1))
        return 0
    if a.lines_template:
        print(json.dumps(stop1b_lines_template(a.pilot1_run), indent=1))
        return 0
    if a.check_lines:
        if not a.lines.is_file():
            print(f"LINES MISSING {a.lines}")
            return 1
        pr = validate_lines(json.loads(a.lines.read_text()))
        for p in pr:
            print(f"LINES problem: {p}")
        print(f"LINES {'OK' if not pr else 'BAD'} {a.lines} sha256 {L.sha256_file(a.lines)}")
        return 0 if not pr else 1
    try:
        if a.f19:
            res = f19_mode(a.f19_lr)
        elif a.stall is not None:
            ln = json.loads(a.lines.read_text()) if a.lines.is_file() else None
            sc = tf_scalars(a.stall)
            ns = run_num_steps(a.stall) or ((ln or {}).get("telemetry") or {}).get("num_steps_per_env") or 24
            res = {"mode": "stall", "run": str(a.stall), "num_steps_per_env": ns,
                   "lines": str(a.lines) if ln else None, **stall_report(sc, ln, ns)}
            if a.c6a:
                res["c6a"] = c6a_check(res)
        elif a.stop1b or a.lowband:
            ln, sha = load_lines(a.lines)
            th = json.loads(a.thresholds.read_text()) if a.thresholds.is_file() else {}
            ctx = stop1b_ctx(ln, a.rows_root, th.get("names"))
            if a.stop1b:
                res = stop1b_mode(ctx, ln, a.pilot_run)
            else:
                res = {"mode": "lowband", **lowband_rows(ctx, a.who, ln["rows"]["lowband"], a.ess or [ln["env_seed"]])}
            res["roots"] = {"rows_root": str(ctx.lr), "lines": str(a.lines), "lines_sha256": sha}
            res["rows"] = ctx.rows()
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
    if a.stall is not None:
        for k, v in res.get("kinds", {}).items():
            print(f"STALL {k:13s} " + " ".join(f"{f}={(v.get(f) or {}).get('fires_at_rel_it', '-')}"
                                                 for f in ("mform_levels", "mform_metres", "rule")))
        if a.c6a:
            for k, v in res["c6a"]["kinds"].items():
                print(f"C6A {'ok  ' if v['ok'] else 'FAIL'} {k}: want {v['want']} levels {v['levels']} "
                      f"metres {v['metres']}")
            print(f"C6A {'PASS' if res['c6a']['pass'] else 'FAIL'}")
            return 0 if res["c6a"]["pass"] else 1
        return 0
    if a.stop1b:
        print(json.dumps({"statuses": res["statuses"], "decision": res["decision"], "roots": res["roots"]}, indent=1,
                         default=str))
        d = res["decision"]
        print(f"STOP1B VERDICT {d['verdict']} -- " + "; ".join(f"{r['row']}: {r['why']}" for r in d["acting"])
              + (f" (not computable: {', '.join(d['not_computable'])})" if d["not_computable"] else ""))
        return 2 if d["verdict"] == INCOMPLETE else 0
    print(json.dumps({k: v for k, v in res.items() if k in ("mode", "verdicts", "qualifying", "decision_inputs",
                                                             "history_rule", "roots", "scenarios")}
                     if a.lowband else
                     {k: v for k, v in res.items() if k in ("mode", "verdicts", "qualifying", "decision_inputs",
                                                             "history_rule", "roots")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
