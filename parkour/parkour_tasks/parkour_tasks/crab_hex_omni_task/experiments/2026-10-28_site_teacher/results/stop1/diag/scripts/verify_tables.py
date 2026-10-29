#!/usr/bin/env python3
"""Condensed tables from ../verify_eps.json (verifier)."""
import json
from pathlib import Path

d = json.load(open(Path(__file__).resolve().parents[1] / "verify_eps.json"))


def f(x, k="p50"):
    return "NA" if x is None else (f"{x[k]:.3f}" if isinstance(x, dict) and k in x else str(x))


print("row | term | hold_end | past_rim | past_far | tilt>=.48 | anyvoid | loaded | loaded_last1s | t_end p50 | r_max p50 | "
      "lead p50 | t_loaded p50 | fall-loaded p50/mean | v_before p50 | v_inside p50 | vmin_after p10 | d p10-p90 | "
      "width/drop mean | depth mean | cross_r p50 | r0 max | rim_in p50")
for k, v in d["rows"].items():
    s = v["summary"]
    g = s.get("geom_width") or s.get("geom_drop")
    print(f"{k} | {s['term']} | {s['hold_end']} | {s['root_past_rim']} | {s['root_past_far']} | {s['tilt_end_ge_0.48']} | "
          f"{s['any_void']} | {s['any_loaded_void']} | {s['loaded_void_last1s']} | {f(s['t_end'])} | {f(s['r_max'])} | "
          f"{f(s['lead_r_max'])} | {f(s['t_loaded_void'])} | {f(s['fall_minus_loaded'])}/{f(s['fall_minus_loaded'], 'mean')} | "
          f"{f(s['v_before_rim'])} | {f(s['v_inside'])} | {f(s['v_min_after_rim_smoothed'], 'p10')} | "
          f"{f(s['tile_d'], 'p10')}-{f(s['tile_d'], 'p90')} | {f(g, 'mean')} | {f(s.get('geom_depth'), 'mean')} | "
          f"{f(s['cross_r'])} | {f(s['r0'], 'max')} | {f(s.get('geom_rim_in') or s.get('geom_pad_edge'))}")
print()
for k, v in d["twins"].items():
    print("twin", k, json.dumps(v))
print()
for k, v in d["pilot_minus_tstar"].items():
    print("P-T", k, json.dumps({kk: (round(vv["mean"], 4), round(vv["se"], 4), vv["n"], vv["pos"], vv["neg"]) if isinstance(vv, dict) else vv
                               for kk, vv in v.items()}))
print()
for k, v in d["normal_minus_flat"].items():
    print("N-F", k, json.dumps({kk: (round(vv["mean"], 4), round(vv["se"], 4), vv["n"]) if isinstance(vv, dict) else vv
                               for kk, vv in v.items()}))
