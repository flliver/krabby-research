#!/usr/bin/env python3
"""sn3 fix list r1 item 5 (AUDIT-TRAIL 21): the robot's gate-1 mean |pwm_fw| per move, by L, on the fw3 runs.

A frame is gate-1 when it is driven (en 1 and |pwm_fw| >= 60) and the shared function's gate (sn3_cs.gate of the time
since the first driven frame of its stretch; a sign change or an undriven frame ends a stretch) has reached 1. Frames
are taken inside each moves.csv record's window [t0, t0 + seconds] (CSV clock; t_csv = t_log + csv_minus_log_s from
clock_align.csv), for the record's joint. Stdlib only; reads the bundle read-only.

    python -I sn3_pwm_robot.py [--out FILE]
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sn3_cs as CS  # noqa: E402

BUNDLE = Path.home() / "krabby" / "sn3-data" / "bundle" / "derived"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    align = {r["run_id"]: float(r["csv_minus_log_s"]) for r in csv.DictReader(open(BUNDLE / "clock_align.csv"))}
    moves = [r for r in csv.DictReader(open(BUNDLE / "moves.csv")) if "fw3" in r["firmware"] and r["L"]
             and r["joint"][2:] in ("HL", "KL") and r["run_id"] in align]
    runs = {r["run_id"] for r in moves}
    # frames per (run, joint): (t_csv, en, pwm_fw), in file order
    fr = defaultdict(list)
    with gzip.open(BUNDLE / "frames_joint.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["run_id"] not in runs or r["joint"][2:] not in ("HL", "KL"):
                continue
            fr[(r["run_id"], r["joint"])].append((float(r["t_log"]) + align[r["run_id"]], int(r["en"] or 0),
                                                   float(r["pwm_fw"] or 0.0)))
    # gate per frame along each joint's whole stream
    gated = {}
    for key, rows in fr.items():
        rows.sort(key=lambda x: x[0])
        t0, sgn, out = None, 0, []
        for t, en, p in rows:
            drv = en == 1 and abs(p) >= CS.DRIVEN_PWM
            s = (p > 0) - (p < 0)
            if not drv:
                t0, sgn = None, 0
            elif t0 is None or s != sgn:
                t0, sgn = t, s
            out.append((t, drv and CS.gate(t - t0) >= 1.0, abs(p)))
        gated[key] = out
    per_move = []
    for m in moves:
        rows = gated.get((m["run_id"], m["joint"]), [])
        ts = [x[0] for x in rows]
        a, b = float(m["t0"]), float(m["t0"]) + float(m["seconds"] or 0.0)
        i, j = bisect.bisect_left(ts, a), bisect.bisect_right(ts, b)
        g = [x[2] for x in rows[i:j] if x[1]]
        if g:
            per_move.append({"run": m["run_id"], "joint": m["joint"], "L": int(float(m["L"])), "label": m["label"],
                             "goal_minus_start": float(m["goal"]) - float(m["start"]) if m["goal"] and m["start"] else None,
                             "n_gate1": len(g), "mean_pwm": statistics.fmean(g)})
    summ = {}
    for L in sorted({p["L"] for p in per_move}):
        for sel, name in ((lambda p: True, "all"),
                          (lambda p: p["run"].startswith("standdrive-standup-20261207"), "RUN-SU")):
            v = [p["mean_pwm"] for p in per_move if p["L"] == L and sel(p)]
            fw = [p["mean_pwm"] * p["n_gate1"] for p in per_move if p["L"] == L and sel(p)]
            nf = sum(p["n_gate1"] for p in per_move if p["L"] == L and sel(p))
            if v:
                summ[f"L{L}_{name}"] = {"moves": len(v), "gate1_frames": nf, "per_move_median": statistics.median(v),
                                        "per_move_p10": sorted(v)[len(v) // 10], "frame_mean": sum(fw) / nf}
    res = {"schema": "sn3-pwm-robot-v0", "what": "robot gate-1 mean |pwm_fw| per move (fw3 runs, hips and knees), "
           "by L; the model (sn3_wrapper) holds |PWM| = L once driven", "rule": __doc__.split("\n\n")[1],
           "summary": summ, "n_moves": len(per_move)}
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
