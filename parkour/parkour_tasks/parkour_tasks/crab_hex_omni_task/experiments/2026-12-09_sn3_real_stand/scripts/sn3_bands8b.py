#!/usr/bin/env python3
"""sn3 step 4 fix r1 item 8: how PLAN 8b's reader uses the residual-0 bands (PROPOSED until Nick's round 3b OK).

Reads sn3_res0_read.py's bands JSON (``res0_bands_v4.json``) and writes the 8b band set: per headline quantity the
nominal range (16 envs = the fitted plant), the spread p5..p95 (112 box envs), which regime a fitted-like robot is
expected in, the 8b band, its rule and status; plus the expected number of out-of-band headline quantities for a
nominal-like and a spread-like run (each env scored against the bands). Band edges are rounded OUTWARD (0.01).

Rules (PROPOSED):
* mean corner gap (the robot's typed corner gaps, averaged; the belly starts on the table): the fitted robot is
  expected in the NOMINAL regime (the box spread rises ~1 in more); band = nominal range +- 0.25 in (the ruler's step).
* root rise: sim only (the robot cannot measure it): reported, not compared.
* corner gaps: "do not compare" (Nick 12-10: the tape-mark lever is unknown; mean gap only).
* roll / pitch change over step N (firmware frame): the union rule [min(spread p5, nominal min), max(spread p95,
  nominal max)]; pitch beyond the 4-deg IMU stop tests nothing on the robot (the stop fires first): the band is cut at
  -4 / +4 and the cut stated.
* pauses: no band (the per-joint bands are [0, 0] by construction: the L1 plant has no force stall); every robot pause
  goes to Nick with its far-hip share.
* clamps, lift c RRHL / RLHL, lift E RR / RL: the union rule.
* first-jump c / E rows: their sn3_res0_read status ("no data" rows are listed, never dropped).

    python -I sn3_bands8b.py BANDS_JSON [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

RULER_IN = 0.25
IMU_STOP_DEG = 4.0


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
    res0 = json.loads((Path(src["source"]) / "res0.json").read_text())
    nom = np.asarray(res0["draws"]["nominal"], dtype=bool)
    gN = np.asarray(res0["gaps_N_in"])
    per_env = {"gap_mean_in": gN.mean(1), "d_roll_fw_deg": np.asarray(res0["d_roll_fw_N_deg"]),
               "d_pitch_fw_deg": np.asarray(res0["d_pitch_fw_N_deg"]),
               "clamps_total": np.asarray(res0["stats_N"]["clamps"]).sum(1)}
    q = {}

    def row(key, regime, lo, hi, rule, status="band", **kw):
        b = B[key]
        q[key] = {"nominal_range": [b.get("nominal_min"), b.get("nominal_max")], "nominal_median": b.get("nominal_median"),
                  "spread_p5_p95": [b.get("spread_p5"), b.get("spread_p95")], "expected_regime": regime,
                  "band_8b": None if lo is None else [out_lo(lo), out_hi(hi)], "rule": rule, "status": status, **kw}

    b = B["gap_mean_in"]
    row("gap_mean_in", "nominal (fitted plant)", b["nominal_min"] - RULER_IN, b["nominal_max"] + RULER_IN,
        "nominal range +- 0.25 in (ruler step); the box spread (p5..p95 shown) is not robot-like on height")
    b = B["rise_root_in"]
    row("rise_root_in", "sim only", None, None, "not compared (the robot cannot measure the root rise)", "sim only")
    for c in ("FL", "FR", "RL", "RR"):
        row(f"gap_{c}_in", "-", None, None, "do not compare (Nick 12-10: mean gap only; tape-mark lever unknown)",
            "do not compare")
    lo, hi = union(B["d_roll_fw_deg"])
    row("d_roll_fw_deg", "both (floors spread)", lo, hi, "union rule")
    lo, hi = union(B["d_pitch_fw_deg"])
    cut = lo < -IMU_STOP_DEG
    row("d_pitch_fw_deg", "both (floors spread)", max(lo, -IMU_STOP_DEG), min(hi, IMU_STOP_DEG),
        "union rule, cut at the 4-deg IMU stop", uncut=[out_lo(lo), out_hi(hi)],
        note=("the union reaches %.2f deg: below -4 deg the robot's IMU stop fires first, so that part tests nothing; "
              "share of spread envs beyond -4 deg: %.2f" % (lo, float((per_env["d_pitch_fw_deg"][~nom] < -4).mean())))
        if cut else None)
    row("pauses_total", "-", None, None, "no band: per-joint bands are [0, 0] by construction (L1 has no force stall); "
        "every robot pause goes to Nick with its far-hip share", "report every pause")
    lo, hi = union(B["clamps_total"])
    row("clamps_total", "both", lo, hi, "union rule")
    for k in ("c_lift_RRHL", "c_lift_RLHL", "E_lift_RR", "E_lift_RL"):
        lo, hi = union(B[k])
        row(k, "both", lo, hi, "union rule; selection: gate = 1 and step-N time >= 3.0 s (robot-observable)",
            B[k].get("status", "band"), toe_load_check=B[k].get("toe_load_check"))
    for k in ("c_jump_leftright_pooled", "c_jump_all_pooled", "E_jump_RL", "E_jump_RR", "E_jump_ML", "E_jump_MR"):
        st = B[k].get("status", "band")
        lo, hi = union(B[k])
        row(k, "-", None if st != "band" else lo, None if st != "band" else hi,
            "union rule; selection: gate = 1 (E: gate > 0) and step-N time <= 1.0 s", st,
            toe_load_check=B[k].get("toe_load_check"))
    # expected out-of-band count per run (headline quantities with a band, scored per env)
    scored = {k: v for k, v in q.items() if v["band_8b"] is not None and k in per_env}
    oob = np.zeros(len(nom), dtype=int)
    for k, v in scored.items():
        x = per_env[k]
        lo, hi = v["band_8b"]
        if k == "d_pitch_fw_deg":
            x = np.clip(x, -IMU_STOP_DEG, IMU_STOP_DEG)     # beyond the stop the robot run ends; not a band miss
        oob += ((x < lo) | (x > hi)).astype(int)
    doc = {"schema": "sn3-bands8b-v0", "status": "PROPOSED (Nick round 3b)", "source": o.bands_json,
           "rules": __doc__.split("Rules (PROPOSED):")[1].split("    python -I")[0].strip(), "quantities": q,
           "expected_out_of_band": {
               "scored": list(scored), "nominal_like": {"mean": float(oob[nom].mean()), "max": int(oob[nom].max())},
               "spread_like": {"mean": float(oob[~nom].mean()), "share_ge1": float((oob[~nom] >= 1).mean()),
                               "share_ge2": float((oob[~nom] >= 2).mean())},
               "note": "a spread-like run misses the nominal-anchored gap band by construction; the robot is expected "
                       "nominal-like. The lift c / E rows are not scored per env here: under the union rule each is "
                       "outside for ~10 % of spread envs and for no nominal env, by construction"}}
    if o.out:
        Path(o.out).write_text(json.dumps(doc, indent=1) + "\n")
    for k, v in q.items():
        print(f"{k:26s} {str(v['band_8b']):22s} {v['status'][:60]}")
    print(json.dumps(doc["expected_out_of_band"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
