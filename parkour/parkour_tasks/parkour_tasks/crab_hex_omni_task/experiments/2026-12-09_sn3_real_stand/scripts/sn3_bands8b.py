#!/usr/bin/env python3
"""sn3 step 4: how PLAN 8b's reader uses the residual-0 bands (Nick 2026-12-10 rounds 3b and 3b-2).

Reads sn3_res0_read.py's bands JSON (``res0_bands_v4.json``) and writes the 8b band set:
- per headline quantity: the nominal range (16 envs = the fitted plant), the spread p5..p95 (112 box envs), the
  regime a fitted-like robot is expected in, the 8b band, its rule and status;
- the TRIGGER list (the only rows 8b scores; everything else is reference);
- the expected number of out-of-band triggers per run, nominal-like and spread-like (each env scored against the bands).
Band edges are rounded OUTWARD (0.01), except the gap's top edge, which is Nick's.

Rules (Nick rounds 3b / 3b-2, plus the host's reader rules):
* scope: the bands hold only at table 23.0 in and a +3.0-in command. Otherwise 8b is reported to Nick unscored, or
  re-banded at the run's table and command. [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]
* mean typed corner gap: the four corners are typed to 0.25 in, so their mean moves in 1/16-in steps. The band is
  inclusive: [nominal min - 0.25 in, 3.125 in].
  - The top edge is Nick's (3b-2: the q(h) target plus half a ruler step), so a typed mean >= 3.1875 trips.
  - The bottom edge, 2.31, means a typed mean <= 2.25 trips.
* root rise: sim only (the robot cannot measure it): reported, not gated.
* corner gaps: "do not compare" (Nick 12-10: the tape-mark lever is unknown; mean gap only).
* roll / pitch change over step N (sim: the state before step N's first tick -> the state at J0, single noise-free
  states, firmware frame; robot: END - PRE on 1-s medians, host reading, open with Nick (Q-TILT-SCORE); the 180-degree rule is for E 0-4 only): the union rule [min(spread p5,
  nominal min), max(spread p95, nominal max)]. Pitch beyond the 4-deg IMU stop tests nothing on the robot (the stop
  fires first), so the pitch band is cut at -4 / +4, and the cut is stated.
* pauses: no band. They are rare in L1 (no force stall; the shares are in the row). Every robot pause
  goes to Nick as a per-pause list (joint, step-N time, start out -> goal, breakaway or creep, window, re-drives, how and when it cleared) with the counts 'f far-hip of k hip pauses; m pauses in all' ('n/a' when k = 0). Far-hip = a hip breakaway trip whose move started at out > 558 (the 0.5-s window; whole counts, so 559 or more), either direction. A creep trip is never far-hip. A joint still paused at J0 goes to Nick the same way [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]. The sim's 3 far-hip pauses (res0_v4, host reading) are downward corrections at the top: start out 558.39-558.91, goal 550.16, at about 16 s; in whole counts at most 1 of them is far-hip; the hip delay law they trip on was fitted to upward L-150 breakaways only..
* clamps, lift c RRHL / RLHL, lift E RR / RL: the union rule. Selection: gate = 1 (E: either joint of the leg) and
  step-N time >= 3.0 s.
* first-jump E ML / MR: the union rule. Selection: either joint of the leg at gate > 0 (max of the hip and knee gates > 0) and t <= 1.0 s (Nick 3b-2: adopted as exported).
* first-jump c ML hip / knee: reference only (Nick 3b-2).
* every other first-jump row: no data. The laptop computes these rows on the robot run and reports them unscored.
* a step N that ends early (the IMU stop, the 10-s pause clear-timeout of PLAN-DRAFT:109, or ERR) goes to Nick with
  its cause (an IMU stop also as an out-of-band tilt). The gap, roll and lift rows of such a step N are reported, not
  scored: the bands were built from full-length runs. [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]
* any trigger out of band (clamps included) is not a stop: main reports it to Nick before step 9 and he decides
  (PLAN-DRAFT:77 lists rise, tilt change, pauses and E 83-88; clamps are the host's reading).
* the value of each c / E row is the per-run median over the selected frames.

    python -I sn3_bands8b.py BANDS_JSON [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

RULER_IN = 0.25
GAP_TOP_IN = 3.125          # Nick 2026-12-10 round 3b-2
IMU_STOP_DEG = 4.0
NICK = "Nick 2026-12-10 round 3b"
NICK2 = "Nick 2026-12-10 round 3b-2"
TRIGGERS = ("gap_mean_in", "d_roll_fw_deg", "d_pitch_fw_deg", "clamps_total", "c_lift_RRHL", "c_lift_RLHL",
            "E_lift_RR", "E_lift_RL", "E_jump_ML", "E_jump_MR")


def out_lo(x):
    return math.floor(round(x * 100.0, 6)) / 100.0


def out_hi(x):
    return math.ceil(round(x * 100.0, 6)) / 100.0


def union(b):
    lo = min(v for v in (b.get("spread_p5"), b.get("nominal_min")) if v is not None)
    hi = max(v for v in (b.get("spread_p95"), b.get("nominal_max")) if v is not None)
    return lo, hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bands_json")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    src = json.loads(Path(o.bands_json).read_text())
    B = src["bands"]
    run = Path(src["source"])
    res0 = json.loads((run / "res0.json").read_text())
    z = np.load(run / "res0_series.npz")
    nom = np.asarray(res0["draws"]["nominal"], dtype=bool)
    gN = np.asarray(res0["gaps_N_in"])
    per_env = {"gap_mean_in": gN.mean(1), "d_roll_fw_deg": np.asarray(res0["d_roll_fw_N_deg"]),
               "d_pitch_fw_deg": np.asarray(res0["d_pitch_fw_N_deg"]),
               "clamps_total": np.asarray(res0["stats_N"]["clamps"]).sum(1)}
    # pitch during step N (0.1-s samples, firmware frame = -sim, change from step N's first sample)
    inN = np.where(z["phase"] == 1)[0]
    dp_fw = -np.degrees(z["pitch"][inN] - z["pitch"][inN[0]])
    cross = (dp_fw < -IMU_STOP_DEG).any(axis=0)
    # the runner's statistic: 1-s trailing medians of max(|droll|, |dpitch|) vs the start, strictly > 4, through J0 + 1 s
    R_fw, P_fw = -np.degrees(z["roll"]), -np.degrees(z["pitch"])
    i_end = min(int(inN[-1]) + 10, R_fw.shape[0] - 1)
    rstop = np.zeros(R_fw.shape[1], dtype=bool)
    rdmax = np.zeros(R_fw.shape[1])
    for kk in range(int(inN[0]), i_end + 1):
        lo_ = max(int(inN[0]), kk - 9)
        dd = np.maximum(np.abs(np.median(R_fw[lo_:kk + 1], 0) - R_fw[inN[0]]), np.abs(np.median(P_fw[lo_:kk + 1], 0) - P_fw[inN[0]]))
        rdmax = np.maximum(rdmax, dd)
        rstop |= dd > IMU_STOP_DEG
    pauses = np.asarray(res0["stats_N"]["pauses"])
    starts = np.asarray(res0["stats_N"]["starts"])
    q = {}

    def row(key, regime, lo, hi, rule, status, **kw):
        b = B[key]
        q[key] = {"nominal_range": [b.get("nominal_min"), b.get("nominal_max")], "nominal_median": b.get("nominal_median"),
                  "spread_p5_p95": [b.get("spread_p5"), b.get("spread_p95")], "expected_regime": regime,
                  "band_8b": None if lo is None else [lo, hi], "rule": rule, "status": status,
                  "trigger": key in TRIGGERS, **kw}

    b = B["gap_mean_in"]
    gsp = per_env["gap_mean_in"][~nom]
    row("gap_mean_in", "nominal (fitted plant)", out_lo(b["nominal_min"] - RULER_IN), GAP_TOP_IN,
        "inclusive [nominal min - 0.25 in, 3.125 in]; the typed mean of four corners read to 0.25 in moves in 1/16-in "
        "steps: a typed mean <= 2.25 or >= 3.1875 trips", f"{NICK} (bottom), {NICK2} (top 3.125)",
        typed_grid_in=0.0625, trips_at_or_below=2.25, trips_at_or_above=3.1875,
        note="the sim's nominal %.2f-%.2f sits low: its plant carries the 12-07 stand-up sag (~0.16 in), FL / RR floors "
             "clamped at 23.0 (~0.12, sim only) and servo shortfall (~0.08); q(h) itself predicts ~2.92-2.96 (host "
             "estimates). Box plants read a MEAN GAP of p5 %.2f / p95 %.2f (min %.2f, max %.2f): all above the top edge" % (
                 b["nominal_min"], b["nominal_max"], float(np.percentile(gsp, 5)), float(np.percentile(gsp, 95)),
                 float(gsp.min()), float(gsp.max())))
    row("rise_root_in", "sim only", None, None, "not gated (the robot cannot measure the root rise)", "sim only")
    for c in ("FL", "FR", "RL", "RR"):
        row(f"gap_{c}_in", "-", None, None, "do not compare (Nick 12-10: mean gap only; tape-mark lever unknown)",
            "do not compare")
    lo, hi = union(B["d_roll_fw_deg"])
    row("d_roll_fw_deg", "both (floors spread)", out_lo(lo), out_hi(hi), "union rule", NICK)
    lo, hi = union(B["d_pitch_fw_deg"])
    sp_end = per_env["d_pitch_fw_deg"][~nom] < -IMU_STOP_DEG
    row("d_pitch_fw_deg", "both (floors spread)", out_lo(max(lo, -IMU_STOP_DEG)), out_hi(min(hi, IMU_STOP_DEG)),
        "union rule, cut at the 4-deg IMU stop", NICK, uncut=[out_lo(lo), out_hi(hi)],
        note=("the union reaches %.2f deg; below -4 deg the robot's IMU stop fires first. Spread envs past -4 deg at "
              "step N's end: %d of %d (%.0f %%); crossing -4 deg in any 0.1-s sample during step N: %d (%.0f %%); "
              "nominal: %d of %d at the end, %d during (raw 0.1-s samples). Runner statistic (1-s trailing medians of "
              "max(|droll|, |dpitch|) from the first step-N sample, strictly > 4, through J0 + 1 s): %d of %d spread envs "
              "stop (%.0f %%), %d of %d nominal (worst d %.2f deg); %d of the stopped would have ended inside the band" % (
                  lo, int(sp_end.sum()), int((~nom).sum()), 100 * sp_end.mean(), int(cross[~nom].sum()),
                  100 * cross[~nom].mean(), int((per_env["d_pitch_fw_deg"][nom] < -IMU_STOP_DEG).sum()), int(nom.sum()),
                  int(cross[nom].sum()), int(rstop[~nom].sum()), int((~nom).sum()), 100 * rstop[~nom].mean(),
                  int(rstop[nom].sum()), int(nom.sum()), float(rdmax[nom].max()),
                  int((rstop & ~nom & (per_env["d_pitch_fw_deg"] >= -IMU_STOP_DEG)).sum()))))
    pe = pauses.sum(1) > 0
    row("pauses_total", "-", None, None,
        "no band: rare in L1 (no force stall; %.2f %% of starts; envs with a pause: %d of %d nominal, %d of %d spread); "
        "every robot pause, including a joint still paused at J0 [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)], goes to Nick as a per-pause list (joint, step-N time, start out -> goal, breakaway or creep, window, re-drives, how and when it cleared) with the counts \'f far-hip of k hip pauses; m pauses in all\' (\'n/a\' when k = 0). Far-hip = a hip breakaway trip whose move started at out > 558 (the 0.5-s window; whole counts, so 559 or more), either direction. A creep trip is never far-hip. The sim's 3 far-hip pauses (res0_v4, host reading) are downward corrections at the top: start out 558.39-558.91, goal 550.16, at about 16 s; in whole counts at most 1 of them is far-hip; the hip delay law they trip on was fitted to upward L-150 breakaways only." % (
            100 * pauses.sum() / max(starts.sum(), 1), int(pe[nom].sum()), int(nom.sum()), int(pe[~nom].sum()),
            int((~nom).sum())), "report every pause")
    lo, hi = union(B["clamps_total"])
    row("clamps_total", "both", out_lo(lo), out_hi(hi), "union rule", NICK)
    for k in ("c_lift_RRHL", "c_lift_RLHL", "E_lift_RR", "E_lift_RL"):
        lo, hi = union(B[k])
        row(k, "both", out_lo(lo), out_hi(hi), "union rule; selection: gate = 1 (E: either joint of the leg) and "
            "step-N time >= 3.0 s", NICK, toe_load_check=B[k].get("toe_load_check"))
    for k in ("E_jump_ML", "E_jump_MR"):
        lo, hi = union(B[k])
        row(k, "-", out_lo(lo), out_hi(hi), "union rule; selection: either joint of the leg at gate > 0 (max of the hip and knee gates > 0) and step-N time <= 1.0 s",
            f"{NICK} (trigger), {NICK2} (edges and rule, adopted as exported)", toe_load_check=B[k].get("toe_load_check"))
    for k in ("c_jump_MLHL", "c_jump_MLKL"):
        row(k, "-", None, None, "reference only (Nick 3b-2); selection: gate = 1 and step-N time <= 1.0 s",
            "reference (" + NICK2 + ")", reference_band=B[k].get("band_reference"),
            toe_load_check=B[k].get("toe_load_check"))
    for k in ("c_jump_leftright_pooled", "c_jump_all_pooled", "E_jump_RL", "E_jump_RR", "E_jump_FL", "E_jump_FR"):
        row(k, "-", None, None, "not scored; the laptop computes it on the robot run and reports it (Nick 3b: 8b runs "
            "without per-leg first-jump air c)", B[k].get("status", "reference"), toe_load_check=B[k].get("toe_load_check"))
    # expected out-of-band count per run (per-env triggers)
    scored = [k for k in TRIGGERS if k in per_env]
    oob = np.zeros(len(nom), dtype=int)
    for k in scored:
        x = per_env[k]
        lo, hi = q[k]["band_8b"]
        if k == "d_pitch_fw_deg":
            x = np.clip(x, -IMU_STOP_DEG, IMU_STOP_DEG)     # beyond the stop the robot run ends; not a band miss
        oob += ((x < lo) | (x > hi)).astype(int)
    doc = {"schema": "sn3-bands8b-v1", "status": f"{NICK} (band set), {NICK2} (first-jump E edges, ML c reference, gap top)",
           "source": o.bands_json, "triggers": list(TRIGGERS),
           "trigger_rule": "8b scores only these rows; every other row is reference or no data, none is a trigger",
           "rules": __doc__.split("Rules (Nick rounds 3b / 3b-2, plus the host's reader rules):")[1].split("    python -I")[0].strip(),
           "quantities": q,
           "expected_out_of_band": {
               "scored_per_env": scored, "nominal_like": {"mean": float(oob[nom].mean()), "max": int(oob[nom].max())},
               "spread_like": {"mean": float(oob[~nom].mean()), "share_ge1": float((oob[~nom] >= 1).mean()),
                               "share_ge2": float((oob[~nom] >= 2).mean())},
               "note": "a spread-like run misses the gap band (box mean gap above 3.125 in); the robot is expected "
                       "nominal-like. The c / E triggers are not scored per env here: under the union rule each is "
                       "outside for ~10 % of spread envs and for no nominal env, by construction"}}
    if o.out:
        Path(o.out).write_text(json.dumps(doc, indent=1) + "\n")
    for k, v in q.items():
        print(f"{k:26s} {'T' if v['trigger'] else ' '} {str(v['band_8b']):22s} {v['status'][:70]}")
    print(json.dumps(doc["expected_out_of_band"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
