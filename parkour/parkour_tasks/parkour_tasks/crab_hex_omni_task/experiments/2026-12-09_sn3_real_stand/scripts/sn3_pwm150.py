#!/usr/bin/env python3
"""sn3 step 4: SIM-MATCH section 2's PWM-150 point, robot side, through the shared function (sn3_cs at its defaults).

(a) the step-10 C SEEK strokes at PWM ~150 (in-direction, air; fw2 runs of 11-30, the source of the IN seeds): per
    joint, the median c over the stroke's gate-1 frames (require about 0.1: the level law at 150 vs the IN seed);
(b) the loaded L-150 moves on fw3 (moves.csv: L 150, loaded true; RUN-SU and the 12-07 morning run): per move, the
    joint's median c and u over its gate-1 frames inside the record window (RRHL's loaded c against the sim's band).
Also (c) the same for every loaded L-110 rise of RUN-SU ups 4-6 per joint, for comparison at the PWM ~105 point.

    python sn3_pwm150.py --out pwm150.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DER = Path("/home/nickmagus/krabby/sn3-data/bundle/derived")


def _cs():
    spec = importlib.util.spec_from_file_location("sn3_cs", str(HERE / "sn3_cs.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sn3_cs"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    cs = _cs()
    offs = {r["run_id"]: float(r["csv_minus_log_s"]) for r in csv.DictReader(open(DER / "clock_align.csv"))}
    moves = [r for r in csv.DictReader(open(DER / "moves.csv"))]
    targets = []
    for r in moves:
        if "fw3" not in r["firmware"] or r["loaded"] != "true" or r["state"] == "skipped":
            continue
        L = int(float(r["L"]))
        lab = r["label"]
        is_su_lift = (r["run_id"].startswith("standdrive-standup") and lab.startswith("S climb up")
                      and int(lab.split()[-1]) >= 4)
        if L == 150 or (L == 110 and is_su_lift):
            t0 = float(r["t0"]) - offs[r["run_id"]]
            targets.append({"run": r["run_id"], "joint": r["joint"], "L": L, "label": lab, "rec": r["rec_idx"],
                            "win": (t0, t0 + float(r["seconds"])), "c": [], "u": []})
    runs_needed = {t["run"] for t in targets}
    cseek = {}
    per_run = {}
    with gzip.open(DER / "frames_joint.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            j = r["joint"]
            if j[2:] not in ("HL", "KL"):
                continue
            run = r["run_id"]
            if run in runs_needed or (r["step"] == "10" and "20261130" in run):
                per_run.setdefault(run, []).append((float(r["t_log"]), int(r["line_no"]), j, float(r["is"] or 0),
                                                    float(r["pwm_fw"] or 0), int(r["en"] or 0), r["step"]))
    for run, rows in per_run.items():
        rows.sort(key=lambda x: (x[0], x[1]))
        f = cs.CurrentSense()
        tg = [t for t in targets if t["run"] == run]
        for t, _, j, is_, pwm, en, step in rows:
            f.update(j, t, is_, pwm, en)
            s = f.st[j]
            if s.g < 1.0:
                continue
            if step == "10" and "20261130" in run:
                cseek.setdefault(j, []).append(s.c)
            for x in tg:
                if x["joint"] == j and x["win"][0] <= t <= x["win"][1]:
                    x["c"].append(s.c)
                    x["u"].append(s.u)
    res = {"cseek_air_in_150": {j: {"median_c": st.median(v), "n": len(v)} for j, v in sorted(cseek.items())},
           "moves": []}
    for x in targets:
        res["moves"].append({k: x[k] for k in ("run", "joint", "L", "label", "rec")} |
                            {"median_c": st.median(x["c"]) if x["c"] else None,
                             "median_u": st.median(x["u"]) if x["u"] else None, "n_gate1": len(x["c"])})
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    print("C SEEK air in @150, median c per joint:",
          {j: round(v["median_c"], 2) for j, v in res["cseek_air_in_150"].items()})
    for m in res["moves"]:
        if m["L"] == 150:
            print("L150 loaded", m["run"][-15:], m["label"], m["joint"], "c", m["median_c"] and round(m["median_c"], 2),
                  "u", m["median_u"] and round(m["median_u"], 2), "n", m["n_gate1"])
    by = {}
    for m in res["moves"]:
        if m["L"] == 110 and m["median_c"] is not None:
            by.setdefault(m["joint"], []).append(m["median_c"])
    print("L110 loaded rises ups 4-6 (RUN-SU), median c per joint:", {j: round(st.median(v), 2) for j, v in sorted(by.items())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
