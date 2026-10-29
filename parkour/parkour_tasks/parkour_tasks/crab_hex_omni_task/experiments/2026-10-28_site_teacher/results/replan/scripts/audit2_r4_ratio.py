"""Audit pass 2: what does PLAN_rev1's R4 over-refusal statistic read on T*'s straddle / ledge_up rows, and how much
of it comes from holds that end stuck at the hazard? CPU only, reads existing T* rows (json only).

R4 = "translate tracking ratio on straddle and on ledge_up, pilot-2 - T*" -- the only translate tracking-ratio
statistic readout.py computes is track_ratio_median (median over COMPLETED episodes of each episode's median
per-hold vx ratio, speed > 0, move_turn excluded; readout.py:705-727). We report that, the per-hold ratio
distribution, and the counterfactual where every hold whose ratio is below 0.5 (a hold that met the hazard)
reads 0 (a full refusal of those holds).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/SITE6_tstar")


def one(stamp: Path):
    rm = json.loads((stamp / "run_meta.json").read_text())
    labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
    eps = json.loads((stamp / "scenario_metrics.json").read_text())["episodes"]
    med, med_cf, allr, n_done = [], [], [], 0
    for e in eps:
        if e["termination_reason"] != "schedule_complete":
            continue
        n_done += 1
        ep = json.loads((stamp / "metrics" / f"episode_{int(e['env_index']):02d}.json").read_text())
        rs = [((ep["holds"].get(lab) or {}).get("tracking") or {}).get("vx", {}).get("ratio") for lab in labels]
        rs = [float(r) for r in rs if r is not None]
        if not rs:
            continue
        allr += rs
        med.append(float(np.median(rs)))
        med_cf.append(float(np.median([0.0 if r < 0.5 else r for r in rs])))
    return {"labels": labels, "n_completed": n_done, "n_eps": len(eps),
            "track_ratio_median": float(np.median(med)) if med else None,
            "cf_refuse_lowholds_median": float(np.median(med_cf)) if med_cf else None,
            "hold_ratio_quantiles_p10_p25_p50_p75_p90": [float(x) for x in np.quantile(allr, [.1, .25, .5, .75, .9])] if allr else None,
            "share_holds_below_0.5": float(np.mean(np.array(allr) < 0.5)) if allr else None}


def main():
    out = {}
    for row in ("site_straddle__omni", "site_ledge_up__omni"):
        for es in ("seed001", "seed002"):
            d = ROOT / row / es
            for stamp in sorted(p for p in d.iterdir() if p.is_dir()):
                out[f"{row}/{es}/{stamp.name}"] = one(stamp)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
