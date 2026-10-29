#!/usr/bin/env python3
"""PLAN_rev1 R2 "Before that freeze" (CPU): build, pin and freeze ``pilot2_lines.json`` (the STOP 1b lines).

    make_pilot2_lines.py pin [--pilot1-run DIR]   write the lines file UNFROZEN: ``readout.py``'s template (every STOP
                                                  1b / Monitors line at its plan value, T2's per-kind escape metres
                                                  from pilot-1's tfevents) + T1's NULL FALL MODEL (P3-2), pinned
                                                  before the null replay runs, + T3's expected band counts
                                                  (``fix2_checks.json``), pilot-1's slope figures
                                                  (``fix1_slope.py``), the early-read fall line and a provenance
                                                  entry per line. Refuses to overwrite a frozen file.
    make_pilot2_lines.py freeze [--replay J]      fill ``t1.null_p95_m`` from ``results/replan/t1_null_replay.json``
                                                  (refused unless the replay's null-model sha256 equals the file's),
                                                  stamp ``frozen_at``, validate (``readout.validate_lines``), print the
                                                  sha256 the CHARTER records.

No pilot-2 number is computed here (none exists): every line is a plan value, a pilot-1 / T* record, or the null
replay. ``t1.line_m`` stays PLAN_rev1's 0.198 / 0.148 m; the read takes max(line_m, null_p95_m) per kind.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                     # 2026-10-28_site_teacher/scripts
CAMP = HERE.parent
REPLAN = CAMP / "results" / "replan"
LINES = CAMP / "pilot2_lines.json"
REPLAY = REPLAN / "t1_null_replay.json"
PILOT1_RUN = Path((Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/pilot/run.txt"))
                  .read_text().strip())


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RO = _load(HERE / "readout.py", "site_teacher_readout")
NR = _load(REPLAN / "scripts" / "t1_null_replay.py", "site_teacher_t1_null_replay")

#: P3-2's null fall model, the numbers PLAN_rev1 R2 names (the rest is computed in :func:`null_model`)
FLAT_SHARE = 0.227                                         # PLAN_rev1.md:249, 366 (pilot-1 crab_failure_flat)
POOLED_FAIL = {"trench": 0.555, "ledge_down": 0.444}       # PLAN_rev1.md:368; diag/curriculum_verify.md:20, 25
#: rim-fall root offset inside the hazard's inner radius: eval falls sit at root r 1.99-2.02 m on trench (inner rim
#: 2.18-2.23 m) and 1.43-1.66 m on ledge_down (pad edge 1.7 m) (diag/curriculum_verify.md:26)
RIM_OFFSET_M = 0.2
REPLICAS = 4000


def pilot1_mean_realised_m(sc: dict, kind: str) -> dict:
    """Pilot-1's whole-run mean realised primary metres on the OLD ladder: the mean over its 2000 its of the logged
    ``site_level/<kind>`` converted per iteration (``readout.ladder_m``, d = L / 9)."""
    s, v = sc[RO.PRE + f"site_level/{kind}"]
    m = np.array([RO.ladder_m(kind, float(x) / (RO.N_LEVELS - 1)) for x in v])
    return {"x_bar_m": round(float(m.mean()), 6), "mean_level": round(float(np.mean(v)), 6), "its": int(len(v)),
            "first_step": int(np.min(s)), "last_step": int(np.max(s))}


def null_model(sc: dict) -> dict:
    ST = NR.product_ladder()
    real = {k: pilot1_mean_realised_m(sc, k) for k in ("trench", "ledge_down")}
    return {
        "flat_share": FLAT_SHARE,
        "flat_fall_time": "U(0, 40 s), hazard-independent; one uniform u per episode, u < flat_share",
        "rest": "a localised rim fall that always votes down: u >= flat_share episodes whose root first reaches "
                "r_haz - rim_offset_m within the horizon fall there (rounded up to the next policy step) with "
                "conditional probability p_c(L) = min(1, (F(x) - flat) / ((1 - flat) P_reach(L)))",
        "fail_vs_depth": "F(x) = flat + (F_pool - flat) (x - x0) / (x_bar - x0), clipped to [flat, 1]; x = B4 primary "
                         "metres at the env's level; x0 = B4 level 0; x_bar = pilot-1's whole-run mean realised "
                         "depth (old ladder)",
        "pilot1_pooled_fail": POOLED_FAIL,
        "x0_m": {k: round(float(ST["primary_metres"](k, 0.0, "b4")), 6) for k in ("trench", "ledge_down")},
        "x_bar_m": {k: r["x_bar_m"] for k, r in real.items()},
        "x_bar_source": {k: {kk: r[kk] for kk in ("mean_level", "its", "first_step", "last_step")}
                         for k, r in real.items()},
        "rim_offset_m": RIM_OFFSET_M,
        "rule": "site_task_math.promotion_site_rule('loc') (PRODUCT), up 0.7 / down 0.4, MIN_CMD 1.0",
        "ladder": "site_terrains.primary_metres(kind, L / 9, 'b4') (PRODUCT); trench R = TRENCH_R_M + w / 2 + 0.5 with "
                  "the B4 width; ledge_down R = PAD_R_M + 1.5; r_haz = site_task_math.hazard_inner_radius",
        "episodes": "fstar_rules.py ghost paths (facing yaw model, rho 0.8, 4 x 10-s segments, the command pool), "
                    "N 200000; cmd 2 m where active else 0.5; track 0.9 / 0.5 x cmd for q / not q",
        "yaw_model": "facing", "q": 0.85, "pool_seeds": [0, 1], "chain_seed": 20261029,
        "chain": "start U{0,1,2} (M1 unset); level += up - down; >= 10 -> U{0..9}; clip 0; first episode horizon "
                 "40 s - U{0..1999} steps (init_at_random_ep_len)",
        "policy_dt_s": 0.02, "num_steps_per_env": 24, "its": 2000,
        "envs_per_column": [12, 13], "replicas_per_column_size": REPLICAS,
        "statistic": "per replica: mean over its 1900-1999 of the per-iteration column mean of B4 primary metres "
                     "(each env's level at the end of the iteration)",
        "p95_rule": "null_p95_m[kind] = the larger of the p95 at 12 and at 13 envs per column",
        "sensitivity_report_only": "rim fall at the vote-zone edge (r_haz - L_REACH 1.2 m)",
    }


def fix1_slope_figures() -> dict:
    """``results/replan/scripts/fix1_slope.py`` output on pilot-1 (re-run here; read-only), per kind."""
    py = REPLAN / "scripts" / "fix1_slope.py"
    txt = subprocess.run([sys.executable, "-B", str(py)], check=True, capture_output=True, text=True).stdout
    out = {}
    for line in txt.splitlines():
        p = line.split()
        if len(p) < 6 or not line.split()[1] == "n_win":
            continue
        kv = dict(zip(p[1::2], p[2::2]))
        out[p[0]] = {"n_win": int(kv["n_win"]), "frac_slope_ge_5e-4": float(kv["frac>=5e-4"]),
                     "max_slope": float(kv["max"]), "frac_slope_ge_1.5e-3": float(kv["frac>=1.5e-3"]),
                     "last100_level": float(kv["last100"]), "first500_level": float(kv["first500"]),
                     "max_roll100_level": float(kv["max_roll100"])}
    return {"script": str(py.relative_to(CAMP)), "window_its": 1000, "slope_line": 5e-4, "kinds": out}


def t3_expected() -> dict:
    """T3's expected band ends per window under B2 (``fix2_checks.json`` t3_bands: the column model, 400 runs)."""
    p = REPLAN / "fix2_checks.json"
    d = json.loads(p.read_text())["t3_bands"]
    keep = ("band_mean_w1", "band_mean_w2", "band_p10_w1", "band_p10_w2", "p_any_band_ge20_both",
            "p_all_bands_ge20_both")
    rng = {"band_mean_range": [[min(min(v["band_mean_w1"][b], v["band_mean_w2"][b]) for k, v in d.items()
                                    if k.startswith("F")),
                                max(max(v["band_mean_w1"][b], v["band_mean_w2"][b]) for k, v in d.items()
                                    if k.startswith("F"))] for b in range(3)]}
    return {"source": f"{p.relative_to(CAMP)} (sha256 {RO.L.sha256_file(p)})",
            "model": "B2 column model: up = not failed, down = failed, loop-back, start U{0,1,2}, 12-13 envs, "
                     "~60 its per episode, falls half as long; 400 runs per case",
            "bands": [[0, 2], [3, 5], [6, 9]], "windows": [[500, 1250], [1250, 2000]],
            "cases": {k: {kk: v[kk] for kk in keep} for k, v in d.items()}, **rng,
            "plan_quote": "18-77 / 41-81 / 47-108; >= 1 band qualifies in 400 / 400 runs; a stuck column qualifies "
                          "in band 0-2 only"}


PROVENANCE = {
    "names / ckpts / rows / env_seed": "PLAN_rev1.md:383-390 (R4 rows), 392-398 (R5 SITE7b_pilot2, model_25992 + 2000 "
                                       "its -> model_27991), 433-434 (es1); readout.py stop1b_lines_template",
    "neutrality_record.digest": "PLAN_rev1.md:384-385; CHARTER.md:96-97 (T* field_hard es1 digest 367b1f4e...)",
    "telemetry": "PLAN_rev1.md:433 (pilot-2 tfevents, windowed counts, 2000 its); num_steps_per_env 24 is checked "
                 "against the run's params/agent.yaml at read time (readout.py --stop1b)",
    "t1.line_m": "PLAN_rev1.md:438 (0.198 / 0.148 m = pilot-1 realised max 0.146 / 0.109 + one B4 level 0.052 / "
                 "0.039)",
    "t1.null_p95_m": "results/replan/t1_null_replay.json (results/replan/scripts/t1_null_replay.py, the pinned "
                     "t1.null_model); PLAN_rev1.md:363-368 (R2, A2-4, P3-2)",
    "t1.null_model": "PLAN_rev1.md:61-64 (P3-2), 363-368; FLAT 0.227 PLAN_rev1.md:249; pooled fail "
                     "diag/curriculum_verify.md:20, 25; rim offset diag/curriculum_verify.md:26; x_bar pilot-1 "
                     "tfevents (run.txt) site_level/<kind> on the old ladder",
    "t1.pilot1_realised_max_m": "PLAN_rev1.md:438; diag/primary.md:68-69 (max of the mean level 1.17 / 1.77)",
    "t1.b4_level_step_m": "readout.py b4_level_step_m (site_terrains b4 bottoms + LADDER_KNEE_D)",
    "t1.slope_record_pilot1": "PLAN_rev1.md:438; results/replan/scripts/fix1_slope.py output (t1.fix1_slope)",
    "t1.fix1_slope": "results/replan/scripts/fix1_slope.py on results/stop1/diag/curriculum_tb.json (re-run at pin)",
    "m": "PLAN_rev1.md:439 (level >= 1.0 over the last 100 its; up / (up + down) over the last 300 its in 0.3-0.7)",
    "t2": "PLAN_rev1.md:440 (>= 2 kinds MET, 1 kind band, 0 below half; escape = pilot-1 realised max + one B4 "
          "level, per kind, readout.py stop1b_lines_template on pilot-1's tfevents)",
    "t3": "PLAN_rev1.md:441 (bands 0-2 / 3-5 / 6-9, its 500-1250 vs 1250-2000, >= 20 ends, <= -0.05, "
          "> +max(0.05, 2 SE_diff) rising)",
    "t3.expected_band_counts": "results/replan/fix2_checks.json t3_bands (results/replan/scripts/fix2_checks.py); "
                               "PLAN_rev1.md:441",
    "t4": "PLAN_rev1.md:442 (>= 0.80, or C3's value - 0.10 if C3 reads < 0.90); replay tolerances readout.py "
          "stop1b_lines_template",
    "r1": "PLAN_rev1.md:443 (field_hard completion pilot-2 - T* >= -0.10)",
    "r2": "PLAN_rev1.md:444 (live crash-episode rate pilot-2 - T* <= -0.10 line, <= -0.05 half), 449-450",
    "v": "PLAN_rev1.md:445 (< 0.80 excuses a below-half R2), 449-450; statistic redefined by CHARTER.md 2026-10-29 "
         "'R2 done; review; four decisions', decision 1 (trigger in v1's rectangle at some step of the crash's GB TRUE "
         "run >= lead_s 0.5 s before the crash; T* calibration results/replan/v_calibration.json)",
    "r4": "PLAN_rev1.md:446 (stop = vx ratio < 0.10; pilot-2 - T* <= +0.10 on straddle and ledge_up)",
    "stall": "PLAN_rev1.md:302-312 (warm-up 500, every 100, level window 100, slope 500, <= 5e-4, up-share < 0.5 or "
             "vote rate < 0.3, 3 reads); level2_m = the old ladder at level 2.0 (readout.ladder_m)",
    "stall.level2_m_plan_rounded": "PLAN_rev1.md:306-307 (as written: pits 0.165, trench 0.18, straddle 0.27, "
                                   "terraces 0.085, ledges 0.115, snags 0.07, rubble 0.095)",
    "early_read": "PLAN_rev1.md:486-491 (B5: crab_failure_flat over the last 300 its >= 0.34 at site its 3000 / "
                  "6000 = stop and ask)",
    "report": "PLAN_rev1.md:447; readout.py stop1b_lines_template",
    "decision_table": "PLAN_rev1.md:452-472 (readout.py stop1b_decide)",
}


def pin(pilot1_run: Path) -> dict:
    if LINES.is_file() and json.loads(LINES.read_text()).get("frozen_at"):
        raise SystemExit(f"{LINES} is frozen; refusing to re-pin")
    sc = RO.tf_scalars(pilot1_run)
    doc = RO.stop1b_lines_template(pilot1_run)
    doc["pilot1_run"] = str(pilot1_run)
    doc["t1"]["null_model"] = null_model(sc)
    doc["t1"]["null_model_sha256"] = NR.null_model_sha(doc["t1"]["null_model"])
    doc["t1"]["fix1_slope"] = fix1_slope_figures()
    doc["t1"]["read"] = "per kind: last-100 mean site_metres/<kind> >= max(line_m, null_p95_m)"
    doc["t3"]["expected_band_counts"] = t3_expected()
    doc["stall"]["level2_m_note"] = ("level2_m (read by the rule) is the old ladder at level 2.0 exactly, so the "
                                     "metres clause equals 'level < 2.0' on an old-ladder run (C6a); the plan's "
                                     "figures are those values rounded to 0.005 m, except 'ledges 0.115' for "
                                     "ledge_up, whose old-ladder level-2 value is 0.1056 m")
    doc["early_read"] = {"its": [3000, 6000], "tag": "Metrics/base_parkour/crab_failure_flat", "window": 300,
                         "fall_line": 0.34, "op": ">=", "action": "record, notify, stop and ask; the stage keeps "
                         "running", "lowest_b3loc_fstar": 0.337,
                         "note": "0.34 is PLAN_rev1's B5 line as written (probe C's lowest B3loc F* 0.337 rounded)"}
    doc["provenance"] = PROVENANCE
    LINES.write_text(json.dumps(doc, indent=1) + "\n")
    pr = RO.validate_lines(doc, frozen=False)
    print(f"PINNED {LINES} sha256 {RO.L.sha256_file(LINES)} null_model sha256 {doc['t1']['null_model_sha256']}")
    for p in pr:
        print(f"LINES problem: {p}")
    return doc


def freeze(replay: Path) -> dict:
    doc = json.loads(LINES.read_text())
    if doc.get("frozen_at"):
        raise SystemExit(f"{LINES} is already frozen")
    rp = json.loads(replay.read_text())
    sha = NR.null_model_sha(doc["t1"]["null_model"])
    if rp["null_model_sha256"] != sha or doc["t1"]["null_model_sha256"] != sha:
        raise SystemExit(f"null model changed since the replay: file {sha}, replay {rp['null_model_sha256']}")
    if not rp.get("rim_falls_all_vote_down"):
        raise SystemExit("the replay records a rim fall that did not vote down")
    doc["t1"]["null_p95_m"] = {k: rp["null_p95_m"][k] for k in doc["t1"]["kinds"]}
    doc["t1"]["effective_line_m"] = {k: max(doc["t1"]["line_m"][k], doc["t1"]["null_p95_m"][k])
                                     for k in doc["t1"]["kinds"]}
    doc["t1"]["null_replay"] = {
        "file": str(replay.relative_to(CAMP)), "sha256": RO.L.sha256_file(replay),
        "kinds": {k: {"null_p95_m": r["null_p95_m"],
                      "per_column_size": {n: {"p50": s["t1_last100_mean_m"]["p50"],
                                              "p95": s["t1_last100_mean_m"]["p95"],
                                              "mean_level": s["last100_mean_level"]["mean"],
                                              "share_meeting_plan_line": s["share_meeting_plan_line"],
                                              "share_meeting_M": s["share_meeting_M"]}
                                          for n, s in r["pinned"]["column_sizes"].items()},
                      "sensitivity_zone_edge_p95_m": r["sensitivity_zone_edge"]["p95_m"]}
                  for k, r in rp["kinds"].items()}}
    doc["frozen_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    pr = RO.validate_lines(doc, frozen=True)
    if pr:
        for p in pr:
            print(f"LINES problem: {p}")
        raise SystemExit("not frozen: the lines file does not validate")
    LINES.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"FROZEN {LINES} sha256 {RO.L.sha256_file(LINES)}")
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin")
    p.add_argument("--pilot1-run", type=Path, default=PILOT1_RUN)
    f = sub.add_parser("freeze")
    f.add_argument("--replay", type=Path, default=REPLAY)
    a = ap.parse_args()
    if a.cmd == "pin":
        pin(a.pilot1_run)
    else:
        freeze(a.replay)


if __name__ == "__main__":
    main()
