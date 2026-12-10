#!/usr/bin/env python3
"""sn3 step 4: score a replay.json (sn3_replay.py) against SIM-MATCH section 2, per plant cell.

Robot reference (computed here from the bundle, read-only):
* lift-off increment: the first up whose typed mean corner gap is > 0 (climb_increments.csv typed_gap_mean_after_in;
  RUN-SU: up 4, 0.1875 in). Sim: the first up whose mean corner gap after the hold is > 1/16 in (one typed step).
  Band: robot +-1.
* mean corner gap after up 6: robot 2.1875 in; band 1.7-2.7 in.
* per-joint drive time, ups 4-6: robot = the sum of the increment's records' drive_s (moves.csv), the three H-stopped
  records replaced by SIM-MATCH's motor-on times (FLHL up 5 3.73 s, RRHL up 5 2.25 s, RRHL up 6 2.83 s); sim = the
  joint's driven time (start delay + motion, re-drives included) in the increment. Band: sim / robot in 0.5..2 for every
  joint the robot drove.
* tilt change over the lift (start on the table -> after up 6), firmware frame (= -sim roll, -sim pitch): robot roll
  +1.32, pitch +0.28 deg (MEM-SU:100; recomputed from belly_gaps.csv's IMU columns as a check). Band: within +-1.5 deg.
* skipped joints per up: robot first attempts (moves.csv state 'skipped'): up 2 FLKL MLKL MRKL RRKL, up 3 FRKL.
  Band: per up, |sim count - robot count| <= 2.
A cell PASSES when, for every row, the row's quantity taken as the MEDIAN over the cell's reps is inside its band
(lift-off up, top gap, each joint-up's drive ratio, roll and pitch change, skips per up); the per-env pass share is
reported beside it.

    python sn3_replay_read.py <replay.json> [--out read.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

BUNDLE = Path("/home/nickmagus/krabby/sn3-data/bundle/derived")
RUN_SU = "standdrive-standup-20261207-164438"
LIFT_THRESH_IN = 1.0 / 16.0
DRIVE_OVERRIDE = {("FLHL", 5): 3.73, ("RRHL", 5): 2.25, ("RRHL", 6): 2.83}


def robot_reference() -> dict:
    inc = [r for r in csv.DictReader(open(BUNDLE / "climb_increments.csv")) if r["run_id"] == RUN_SU]
    gaps = {}
    for r in inc:
        if r["direction"] == "up":
            gaps[int(r["level"])] = float(r["typed_gap_mean_after_in"] or 0.0)
    lift = min(k for k, v in gaps.items() if v > 0)
    mv = [r for r in csv.DictReader(open(BUNDLE / "moves.csv")) if r["run_id"] == RUN_SU and r["step"] == "S"]
    drive, skips = {}, {}
    first_rec = {}
    for r in mv:
        lab = r["label"]
        if not lab.startswith("S climb up"):
            continue
        lvl = int(lab.split()[-1])
        first_rec.setdefault(lvl, r["rec_idx"])
        if r["drive_s"]:
            drive[(r["joint"], lvl)] = drive.get((r["joint"], lvl), 0.0) + float(r["drive_s"])
        if r["rec_idx"] == first_rec[lvl] and r["state"] == "skipped":
            skips.setdefault(lvl, []).append(r["joint"])
    drive.update(DRIVE_OVERRIDE)
    bg = [r for r in csv.DictReader(open(BUNDLE / "belly_gaps.csv")) if r["run_id"] == RUN_SU]
    imu = {r["level"]: (float(r["imu_roll_deg"]), float(r["imu_pitch_deg"])) for r in bg if r["imu_roll_deg"]}
    t0 = imu.get("T") or imu.get("S up 1")
    t6 = imu.get("S up 6")
    d_imu = None if (t0 is None or t6 is None) else (t6[0] - t0[0], t6[1] - t0[1])
    return {"gaps_after_up_in": gaps, "lift_off_up": lift, "top_gap_in": gaps[6],
            "drive_s": {f"{j}@{l}": v for (j, l), v in sorted(drive.items()) if l >= 4},
            "skips_first_attempt": {str(k): v for k, v in sorted(skips.items())},
            "tilt_change_memsu_deg": {"roll": 1.32, "pitch": 0.28},
            "tilt_change_belly_gaps_csv_deg": d_imu}


def score(rec: dict, ref: dict) -> dict:
    joints = rec["joints"]
    incs = {(i["direction"], i["level"]): i for i in rec["increments"]}
    N = rec["N"]
    per_env = []
    for e in range(N):
        gaps = {lvl: incs[("up", lvl)]["gap_mean_in"][e] for lvl in range(1, 7)}
        lift = next((lvl for lvl in range(1, 7) if gaps[lvl] > LIFT_THRESH_IN), 99)
        ratios = {}
        for key, rv in ref["drive_s"].items():
            j, lvl = key.split("@")
            sim = incs[("up", int(lvl))]["t_on_s"][e][joints.index(j)]
            ratios[key] = sim / rv if rv > 0 else None
        skips = {lvl: [joints[c] for c in range(12) if incs[("up", lvl)]["skips"][e][c] > 0] for lvl in range(1, 7)}
        d_roll_fw = -incs[("up", 6)]["d_roll_deg"][e]
        d_pitch_fw = -incs[("up", 6)]["d_pitch_deg"][e]
        pauses = sum(sum(incs[("up", lvl)]["pauses"][e]) for lvl in range(1, 7))
        rows = {
            "lift_off": abs(lift - ref["lift_off_up"]) <= 1,
            "top_gap": 1.7 <= gaps[6] <= 2.7,
            "drive_ratio": all(r is not None and 0.5 <= r <= 2.0 for r in ratios.values()),
            "tilt": (abs(d_roll_fw - ref["tilt_change_memsu_deg"]["roll"]) <= 1.5
                     and abs(d_pitch_fw - ref["tilt_change_memsu_deg"]["pitch"]) <= 1.5),
            "skips": all(abs(len(skips[lvl]) - len(ref["skips_first_attempt"].get(str(lvl), []))) <= 2
                         for lvl in range(1, 7)),
        }
        per_env.append({"cell": rec["env_cell"][e], "gaps_in": gaps, "lift_off_up": lift, "drive_ratio": ratios,
                        "drive_ratio_minmax": [min(v for v in ratios.values() if v is not None),
                                               max(v for v in ratios.values() if v is not None)],
                        "skips": skips, "d_roll_fw_deg": d_roll_fw, "d_pitch_fw_deg": d_pitch_fw,
                        "pauses": pauses, "rows": rows, "pass": all(rows.values())})
    cells = {}
    for pe in per_env:
        key = json.dumps(pe["cell"], sort_keys=True)
        cells.setdefault(key, []).append(pe)
    out_cells = []
    for key, lst in cells.items():
        med = st.median
        lift_m = med(p["lift_off_up"] for p in lst)
        top_m = med(p["gaps_in"][6] for p in lst)
        ratio_m = {k: med(p["drive_ratio"][k] for p in lst) for k in lst[0]["drive_ratio"]}
        droll_m = med(p["d_roll_fw_deg"] for p in lst)
        dpitch_m = med(p["d_pitch_fw_deg"] for p in lst)
        skips_m = {lvl: med(len(p["skips"][lvl]) for p in lst) for lvl in range(1, 7)}
        rows_med = {
            "lift_off": abs(lift_m - ref["lift_off_up"]) <= 1,
            "top_gap": 1.7 <= top_m <= 2.7,
            "drive_ratio": all(0.5 <= v <= 2.0 for v in ratio_m.values()),
            "tilt": (abs(droll_m - ref["tilt_change_memsu_deg"]["roll"]) <= 1.5
                     and abs(dpitch_m - ref["tilt_change_memsu_deg"]["pitch"]) <= 1.5),
            "skips": all(abs(skips_m[lvl] - len(ref["skips_first_attempt"].get(str(lvl), []))) <= 2
                         for lvl in range(1, 7)),
        }
        out_cells.append({
            "PASS_on_medians": all(rows_med.values()), "rows_on_medians": rows_med,
            "drive_ratio_median": ratio_m,
            "drive_ratio_median_out_of_band": {k: v for k, v in ratio_m.items() if not 0.5 <= v <= 2.0},
            "skips_median_per_up": skips_m, "lift_off_median": lift_m,
            "cell": json.loads(key), "n": len(lst),
            "top_gap_in_median": st.median(p["gaps_in"][6] for p in lst),
            "gap_up4_in_median": st.median(p["gaps_in"][4] for p in lst),
            "lift_off_up": [p["lift_off_up"] for p in lst],
            "drive_ratio_range": [min(p["drive_ratio_minmax"][0] for p in lst),
                                  max(p["drive_ratio_minmax"][1] for p in lst)],
            "d_roll_fw_median": st.median(p["d_roll_fw_deg"] for p in lst),
            "d_pitch_fw_median": st.median(p["d_pitch_fw_deg"] for p in lst),
            "rows_pass_share": {r: sum(p["rows"][r] for p in lst) / len(lst) for r in lst[0]["rows"]},
            "pass_share": sum(p["pass"] for p in lst) / len(lst),
        })
    out_cells.sort(key=lambda c: (-int(c["PASS_on_medians"]), -c["pass_share"],
                                  abs(c["top_gap_in_median"] - ref["top_gap_in"])))
    return {"reference": ref, "cells": out_cells, "per_env": per_env}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    rec = json.loads(Path(o.replay).read_text())
    res = score(rec, robot_reference())
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    ref = res["reference"]
    print(f"robot: lift-off up {ref['lift_off_up']}, top gap {ref['top_gap_in']} in, tilt fw "
          f"{ref['tilt_change_memsu_deg']} (csv {ref['tilt_change_belly_gaps_csv_deg']}), skips {ref['skips_first_attempt']}")
    for c in res["cells"]:
        print(f"{'PASS' if c['PASS_on_medians'] else 'fail'} {c['cell']} n{c['n']} env-pass {c['pass_share']:.2f} top {c['top_gap_in_median']:.2f} up4 "
              f"{c['gap_up4_in_median']:.2f} lift {c['lift_off_up']} drive {c['drive_ratio_range'][0]:.2f}.."
              f"{c['drive_ratio_range'][1]:.2f} droll {c['d_roll_fw_median']:+.2f} dpitch {c['d_pitch_fw_median']:+.2f} "
              f"rows(med) {c['rows_on_medians']} out-of-band {c['drive_ratio_median_out_of_band']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
