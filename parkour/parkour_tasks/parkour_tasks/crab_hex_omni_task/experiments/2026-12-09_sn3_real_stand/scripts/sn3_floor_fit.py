#!/usr/bin/env python3
"""sn3 step 4: fit SIM-MATCH row 17's six per-leg floors (toe clearance at the hover, in) to the 12-07 replay.

Input: a replay.json from ``sn3_replay.py --clear sens`` (per plant cell: the base design, each leg +1 in, all +1 in).
Observables y (14): the four typed belly corners (FL, FR, RL, RR) after ups 4, 5, 6 (belly_gaps.csv, in), and the
roll / pitch change over the lift in the firmware frame (deg; robot +1.33 / +0.25 from belly_gaps.csv's IMU columns,
MEM-SU +1.32 / +0.28). Per cell: J = (y(leg +1) - y(base)) / 1 in; bounded least squares
min || W (y_base + J d - y_robot) ||, W = 1 / 0.25 in on gaps (the typed resolution), 1 / 0.75 deg on tilt (half the
section-2 band); clearance base + d inside [CLEAR_LO, CLEAR_HI] ("toes ~1 in above their own floor", bounded so no toe
starts inside its floor). Linearity check: the all +1 design against base + sum(J). The fit is verified by a second
replay at the fitted clearances (sn3_replay.py --clear '[[...]]'), never trusted from the linear model alone.

    python sn3_floor_fit.py <replay.json> [--out fit.json]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

BUNDLE = Path("/home/nickmagus/krabby/sn3-data/bundle/derived")
RUN_SU = "standdrive-standup-20261207-164438"
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
CORNERS = ("FL", "FR", "RL", "RR")
UPS = (4, 5, 6)
CLEAR_LO, CLEAR_HI = 0.0, 2.5
W_GAP, W_TILT = 1 / 0.25, 1 / 0.75


def robot_y():
    rows = {r["level"]: r for r in csv.DictReader(open(BUNDLE / "belly_gaps.csv")) if r["run_id"] == RUN_SU}
    y = []
    for u in UPS:
        r = rows[f"S up {u}"]
        y += [float(r[f"gap_{c}"]) for c in CORNERS]
    t0, t6 = rows["T"], rows["S up 6"]
    y += [float(t6["imu_roll_deg"]) - float(t0["imu_roll_deg"]), float(t6["imu_pitch_deg"]) - float(t0["imu_pitch_deg"])]
    return np.array(y)


def sim_y(rec, e):
    lab = rec["corner_labels"]
    incs = {i["level"]: i for i in rec["increments"] if i["direction"] == "up"}
    y = []
    for u in UPS:
        g = incs[u]["gaps_in"][e]
        y += [g[lab.index(c)] for c in CORNERS]
    y += [-incs[6]["d_roll_deg"][e], -incs[6]["d_pitch_deg"][e]]
    return np.array(y)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    rec = json.loads(Path(o.replay).read_text())
    yr = robot_y()
    w = np.array([W_GAP] * 12 + [W_TILT] * 2)
    designs = rec["clear_designs_in"]
    base_c = np.array(designs[0])
    groups = {}
    for e, cell in enumerate(rec["env_cell"]):
        key = json.dumps({k: v for k, v in cell.items() if k != "clear"}, sort_keys=True)
        groups.setdefault(key, {})[json.dumps(cell["clear"])] = e
    out = []
    for key, dmap in groups.items():
        ys = {d: sim_y(rec, e) for d, e in dmap.items()}
        y0 = ys[json.dumps(designs[0])]
        J = np.stack([(ys[json.dumps(designs[1 + i])] - y0) / 1.0 for i in range(6)], axis=1)
        y_all = ys[json.dumps(designs[7])]
        lin_err = float(np.abs(y_all - (y0 + J.sum(axis=1))).max())
        res = lsq_linear(w[:, None] * J, w * (yr - y0), bounds=(CLEAR_LO - base_c, CLEAR_HI - base_c))
        d = res.x
        pred = y0 + J @ d
        r_base = w * (y0 - yr)
        r_fit = w * (pred - yr)
        out.append({"cell": json.loads(key), "clear_fit_in": (base_c + d).round(3).tolist(),
                    "cost_base": float((r_base ** 2).sum()), "cost_fit": float((r_fit ** 2).sum()),
                    "pred_gaps": pred[:12].round(2).tolist(), "pred_tilt_fw": pred[12:].round(2).tolist(),
                    "base_gaps": y0[:12].round(2).tolist(), "base_tilt_fw": y0[12:].round(2).tolist(),
                    "linearity_maxerr": lin_err, "active_bounds": res.active_mask.tolist(),
                    "J": J.round(3).tolist()})
    out.sort(key=lambda r: r["cost_fit"])
    res = {"robot_y": yr.round(3).tolist(), "y_names": [f"{c}@{u}" for u in UPS for c in CORNERS] + ["droll_fw", "dpitch_fw"],
           "bounds_in": [CLEAR_LO, CLEAR_HI], "weights": {"gap_in": 0.25, "tilt_deg": 0.75}, "cells": out}
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    print("robot", res["robot_y"])
    for r in out:
        print(f"{r['cell']} cost {r['cost_base']:.1f}->{r['cost_fit']:.1f} clear {r['clear_fit_in']} "
              f"gaps {r['pred_gaps']} tilt {r['pred_tilt_fw']} lin {r['linearity_maxerr']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
