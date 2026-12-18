#!/usr/bin/env python3
"""sn3 step 5 (pre-GPU): compare executors of a paired sn3_res0.py run (--executors res0,...) on the level-gate
statistics, every draw run once per executor.

Per env: the TRUE body tilt (sim quaternion roll / pitch, degrees; no IMU bias) averaged over the last 1 s of the 60-s
hold; the mean belly-corner gap at the end of step N against the +3-in command; pauses, clamps; legs unloaded: after a
leg's first touchdown (toe load >= 0.15 of body weight / 6), the longest run of toe load < 0.05 in step N + the hold
(0.1-s samples; >= 0.5 s fails the sim's no-lift gate).

Per executor against res0 on the SAME draws: per axis, the share of draws where |tilt| <= |tilt_res0| - margin, for a
few margins; and the share where both axes are no worse than res0 + 0.1 deg. Also the medians.

    python -I sn3_teach_read.py RUN_DIR [--out teach_read.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MARGINS = (0.0, 0.25, 0.5, 1.0)


def longest_run(mask_t):
    """(T,) bool -> longest run of True."""
    best = cur = 0
    for m in mask_t:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    d = Path(o.run_dir)
    r = json.loads((d / "res0.json").read_text())
    z = np.load(d / "res0_series.npz")
    N, nd = r["N"], r["n_draw"]
    ex = r["env_executor"]
    db = r["env_deadband"]
    labels = [f"{e}@{b:g}" for e, b in zip(ex, db)]
    nom = np.asarray(r["draws"]["nominal"], dtype=bool)
    ph = z["phase"]
    hold = np.where(ph == 2)[0]
    last = hold[-10:]
    roll = np.degrees(z["roll"][last].mean(0))
    pitch = np.degrees(z["pitch"][last].mean(0))
    gapN = np.asarray(r["gaps_N_in"]).mean(1)
    pauses = np.asarray(r["stats_N"]["pauses"]).sum(1)
    clamps = np.asarray(r["stats_N"]["clamps"]).sum(1)
    lf = z["lf"]                                     # (T, N, 6)
    inNH = (ph >= 1)
    unl = np.zeros(N)
    for e in range(N):
        worst = 0
        for leg in range(6):
            x = lf[inNH, e, leg]
            td = np.argmax(x >= 0.15) if (x >= 0.15).any() else None
            if td is None:
                worst = max(worst, 999)
                continue
            worst = max(worst, longest_run(x[td:] < 0.05))
        unl[e] = worst * 0.1
    groups = {}
    for e, lab in enumerate(labels):
        groups.setdefault(lab, []).append(e)
    base = [e for e in range(N) if ex[e] == "res0"]
    if len(base) != nd:
        raise SystemExit("need exactly one res0 executor")
    rows = {}
    for lab, es in groups.items():
        es = np.array(es)
        draw = es % nd
        b = np.array(base)[draw]
        ar, ap_ = np.abs(roll[es]), np.abs(pitch[es])
        br, bp = np.abs(roll[b]), np.abs(pitch[b])
        sp = ~nom[es]
        row = {
            "n": int(len(es)),
            "abs_roll_median": float(np.median(ar)), "abs_pitch_median": float(np.median(ap_)),
            "abs_roll_p90": float(np.percentile(ar, 90)), "abs_pitch_p90": float(np.percentile(ap_, 90)),
            "nominal_roll_pitch": [[float(roll[e]), float(pitch[e])] for e in es[nom[es]]],
            "gap_N_median_in": float(np.median(gapN[es])),
            "gap_N_within_1in_of_3_share": float(np.mean(np.abs(gapN[es] - 3.0) <= 1.0)),
            "pauses_mean": float(pauses[es].mean()), "clamps_mean": float(clamps[es].mean()),
            "unloaded_ge_0p5s_share": float(np.mean(unl[es] >= 0.5)),
            "beats_res0": {f"m{m:g}": {"roll": float(np.mean(ar <= br - m)), "pitch": float(np.mean(ap_ <= bp - m)),
                                       "both": float(np.mean((ar <= br - m) & (ap_ <= bp - m)))} for m in MARGINS},
            "no_worse_both_0p1": float(np.mean((ar <= br + 0.1) & (ap_ <= bp + 0.1))),
            "beats_axis_where_res0_tilted_gt1": {          # spread (non-nominal) draws only, like G1
                "roll": (float(np.mean((ar <= br - 0.5)[sp & (br > 1.0)])) if (sp & (br > 1.0)).any() else None),
                "pitch": (float(np.mean((ap_ <= bp - 0.5)[sp & (bp > 1.0)])) if (sp & (bp > 1.0)).any() else None),
                "n_roll": int((sp & (br > 1.0)).sum()), "n_pitch": int((sp & (bp > 1.0)).sum()), "draws": "spread only"},
        }
        rows[lab] = row
    doc = {"schema": "sn3-teach-read-v0", "source": str(d), "n_draw": nd, "rows": rows}
    if o.out:
        Path(o.out).write_text(json.dumps(doc, indent=1) + "\n")
    for lab, row in rows.items():
        bt = row["beats_res0"]
        print(f"{lab:10s} |roll| med {row['abs_roll_median']:.2f} p90 {row['abs_roll_p90']:.2f}  |pitch| med "
              f"{row['abs_pitch_median']:.2f} p90 {row['abs_pitch_p90']:.2f}  gap {row['gap_N_median_in']:.2f} "
              f"(+-1in {row['gap_N_within_1in_of_3_share']:.2f})  pauses {row['pauses_mean']:.2f} clamps "
              f"{row['clamps_mean']:.0f} unl {row['unloaded_ge_0p5s_share']:.2f}  beats m0.5 r/p/both "
              f"{bt['m0.5']['roll']:.2f}/{bt['m0.5']['pitch']:.2f}/{bt['m0.5']['both']:.2f}  tilted>1 "
              f"{row['beats_axis_where_res0_tilted_gt1']}  nominal {np.round(row['nominal_roll_pitch'], 2).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
