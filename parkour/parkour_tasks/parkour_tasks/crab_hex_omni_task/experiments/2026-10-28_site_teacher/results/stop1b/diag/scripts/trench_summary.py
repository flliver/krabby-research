#!/usr/bin/env python3
"""STOP-1b trench_regression: compose trench_regression.json from the part files in ../ and the tfevents dump
(trench_tb_dump.py's pickle).  Adds exact McNemar p-values on the paired fall tables and the 250-it bins of the
training telemetry (site_level / site_fail_frac / site_crossed_frac / site_metres per kind, pilot-1 and pilot-2).
Usage: trench_summary.py TB.pkl"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bins(s, v, w=250):
    o = np.argsort(s)
    v = np.asarray(v)[o]
    return [round(float(np.nanmean(v[i:i + w])), 4) for i in range(0, len(v), w)]


def main():
    tb = pickle.loads(Path(sys.argv[1]).read_bytes())
    an = json.loads((D / "trench_anatomy.json").read_text())
    cr = json.loads((D / "trench_crossing.json").read_text())
    ve = json.loads((D / "trench_void_events.json").read_text())
    vs = json.loads((D / "trench_void_strata.json").read_text())
    cf = json.loads((D / "trench_cf_actions.json").read_text())
    rq = json.loads((D / "trench_ring_quantization.json").read_text())
    out = {"sources": {k: str(D / f) for k, f in (("anatomy", "trench_anatomy.json"), ("crossing", "trench_crossing.json"),
                                                  ("void_events", "trench_void_events.json"),
                                                  ("void_strata", "trench_void_strata.json"),
                                                  ("cf_actions", "trench_cf_actions.json"),
                                                  ("ring_quantization", "trench_ring_quantization.json"))},
           "paired_falls": {}, "training_bins_250its": {}}
    for k, p in an["pairs"].items():
        out["paired_falls"][k] = {"A": p["A"], "B": p["B"], "same_tile_and_d": p["same_tile_and_d"],
                                  "A_only": p["fall_A_only"], "B_only": p["fall_B_only"], "both": p["fall_both"],
                                  "neither": p["fall_neither"], "completion_diff": p["completion_diff"],
                                  "mcnemar_exact_p": mcnemar_exact(p["fall_A_only"], p["fall_B_only"])}
    for who, sc in tb.items():
        rec = {}
        for k, (s, v) in sc.items():
            for stem in ("site_level/", "site_fail_frac/", "site_crossed_frac/", "site_metres/"):
                if k.startswith("Metrics/base_parkour/" + stem):
                    rec[k.split("base_parkour/")[1]] = bins(s, v)
        for k in ("Train/mean_episode_length", "Episode_Reward/penalty_site_void"):
            if k in sc:
                rec[k] = bins(*sc[k])
        out["training_bins_250its"][who] = rec
    keep = ("SITE7b_pilot2|site_trench_d00_03__omni|es1", "SITE9_tstar|site_trench_d00_03__omni|es1")
    out["row_summaries"] = {k: an["rows"][k] for k in an["rows"]}
    out["crossing_rows"] = cr["rows"]
    out["crossing_pairs"] = cr["pairs"]
    out["void_events"] = {k: {kk: v[kk] for kk in v if kk != "stamp"} for k, v in ve.items()}
    out["void_strata_d00_03"] = vs
    out["cf_actions_d00_03"] = cf
    out["ring_quantization"] = {"b4": rq["b4"], "today": rq["today"], "dump_check": rq["dump_check"]}
    out["keys_of_interest"] = list(keep)
    p = D / "trench_regression.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["paired_falls"].items():
        print(k, v["A_only"], v["B_only"], v["both"], v["neither"], round(v["mcnemar_exact_p"], 7))


if __name__ == "__main__":
    main()
