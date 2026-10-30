#!/usr/bin/env python3
"""STOP-1b trench_regression, part 4: per-drop fall hazard (fall within 1.5 s of a loaded-void onset) on the
trench d 0-0.3 row, pilot-2 vs T*, stratified by tile d, by the number of other loaded clean feet at onset, by
the body tilt at onset, and by foot.  Reuses trench_void_events.analyse.  Usage: trench_void_strata.py OUT.json"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tve", str(HERE / "trench_void_events.py"))
TVE = importlib.util.module_from_spec(spec)
sys.modules["tve"] = TVE
spec.loader.exec_module(TVE)


def tab(I, key, edges):
    out = {}
    for a, b in zip(edges[:-1], edges[1:]):
        J = [e for e in I if e[key] is not None and a <= e[key] < b]
        out[f"{a}-{b}"] = {"n": len(J), "falls": sum(e["fall_within_1p5s"] for e in J),
                           "hazard": round(sum(e["fall_within_1p5s"] for e in J) / len(J), 3) if J else None}
    return out


def first_per_episode(I):
    """The first drop of each episode on a d >= 0.2 tile: exposure-matched (one per episode)."""
    seen, out = set(), []
    for e in sorted(I, key=lambda e: (e["env"], e["t0_s"])):
        if e["env"] not in seen:
            seen.add(e["env"])
            out.append(e)
    return out


def main():
    res = {}
    for who in ("SITE7b_pilot2", "SITE9_tstar"):
        r = TVE.analyse(who, "site_trench_d00_03__omni", 1)
        I = r["intervals"]
        Id = [e for e in I if e["d"] >= 0.2]
        res[who] = {
            "by_d": tab(I, "d", [0.0, 0.1, 0.15, 0.2, 0.25, 0.31]),
            "d_ge_0p2_by_others": tab(Id, "others_loaded_clean", [0, 2, 3, 4, 7]),
            "d_ge_0p2_by_tilt0": tab(Id, "tilt0", [0.0, 0.08, 0.12, 0.2, 0.3, 3.2]),
            "d_ge_0p2_by_sink": tab(Id, "sink_m", [-1, 0.05, 0.1, 0.15, 1.0]),
            "d_ge_0p2_first_drop": {
                "n": len(first_per_episode(Id)),
                "tilt0_mean": float(np.mean([e["tilt0"] for e in first_per_episode(Id)])),
                "others_mean": float(np.mean([e["others_loaded_clean"] for e in first_per_episode(Id)])),
                "hold": {h: sum(e["hold"] == h for e in first_per_episode(Id))
                         for h in sorted({e["hold"] for e in first_per_episode(Id)})},
                "foot": {f: sum(e["foot"] == f for e in first_per_episode(Id)) for f in TVE.FEET}},
            "d_ge_0p2_drops_per_episode": len(Id) / max(1, len({e["env"] for e in Id})),
        }
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    for who, v in res.items():
        print("==", who)
        for k, x in v.items():
            print("  ", k, json.dumps(x))


if __name__ == "__main__":
    main()
