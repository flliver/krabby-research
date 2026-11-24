#!/usr/bin/env python3
"""Stand outcomes from the DAgger trainer's own per-stand records (``stands.jsonl``), per run, executor and window.

The stand campaign's eval rows replay the legacy plant's env stamps, so on the measured leg (A15+B_hw1124) the
comparison uses what the trainer records on every stand (2026-10-13_stand_height sh_dagger_core): walk-handover stands
with DART noise 0, split by executor (``student`` = the network being trained, ``control`` = the scripted R_h on a fixed
10 % of episodes, ``beta_r`` = R_h executing during the beta ramp), in an iteration window:

* n, reached (the schedule's first command reached), homed (all feet homed), fell (a fall during the stand);
* the height error at the end of the first command, |h_meas - h_cmd| (``abs_dh0``): mean / p50 / p90 (m), also
  binned by the commanded height relative to the plant's neutral.

  python compare_stands.py --run NAME=PATH:IT0:IT1 [--run ...] --out results/compare_stands.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path: Path, it0: int, it1: int, h_settled: float) -> dict:
    by = {}
    for line in open(path):
        s = json.loads(line)
        if s.get("start_kind") != "walk" or float(s.get("sigma") or 0.0) != 0.0:
            continue
        it = int(s.get("it_end", -1))
        if not (it0 <= it <= it1):
            continue
        by.setdefault(s.get("kind"), []).append(s)
    out = {}
    for kind, rows in sorted(by.items()):
        dh = np.array([r["abs_dh0"] for r in rows if r.get("abs_dh0") is not None], dtype=float)
        rel = np.array([r["h_cmd0"] - h_settled for r in rows if r.get("abs_dh0") is not None], dtype=float)
        bins = {}
        for lo, hi, nm in ((-1.0, -0.15, "below -0.15"), (-0.15, -0.02, "-0.15..-0.02"), (-0.02, 0.02, "neutral +-0.02"),
                           (0.02, 0.15, "+0.02..+0.15"), (0.15, 1.0, "above +0.15")):
            m = (rel >= lo) & (rel < hi)
            if m.any():
                bins[nm] = {"n": int(m.sum()), "mean_m": float(dh[m].mean()), "p90_m": float(np.percentile(dh[m], 90))}
        out[kind] = {
            "n": len(rows),
            "reached": float(np.mean([r.get("end0") == "reached" for r in rows])),
            "homed": float(np.mean([bool(r.get("homed0")) for r in rows])),
            "fell": float(np.mean([bool(r.get("fall0")) or bool(r.get("exit_fall")) for r in rows])),
            "abs_dh_mean_m": float(dh.mean()) if len(dh) else None,
            "abs_dh_p50_m": float(np.percentile(dh, 50)) if len(dh) else None,
            "abs_dh_p90_m": float(np.percentile(dh, 90)) if len(dh) else None,
            "by_cmd_rel_neutral": bins,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=STANDS_JSONL:IT0:IT1:H_SETTLED")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        path, it0, it1, hs = rest.rsplit(":", 3)
        res[name] = {"path": path, "window": [int(it0), int(it1)], "h_settled": float(hs),
                     "by_executor": summarize(Path(path), int(it0), int(it1), float(hs))}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        print(f"== {name} its {r['window']}")
        for kind, s in r["by_executor"].items():
            print(f"  {kind:8s} n {s['n']:6d} reached {s['reached']:.3f} homed {s['homed']:.3f} fell {s['fell']:.4f} "
                  f"|dh| mean {s['abs_dh_mean_m'] * 1000 if s['abs_dh_mean_m'] is not None else float('nan'):.1f} mm "
                  f"p90 {s['abs_dh_p90_m'] * 1000 if s['abs_dh_p90_m'] is not None else float('nan'):.1f} mm")


if __name__ == "__main__":
    main()
