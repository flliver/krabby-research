#!/usr/bin/env python3
"""Compact markdown tables from ../primary_episodes.json (primary_episodes.py's output)."""
import json
from pathlib import Path

J = json.loads((Path(__file__).resolve().parents[1] / "primary_episodes.json").read_text())
rows = J["rows"]

COUNT = ["crossed", "root_beyond_far_rim", "any_void_event", "any_void_contact", "void_contact_in_last1s",
         "tilt_end_gt_0.5", "hip_end_gt_500"]
MED = ["tile_d", "t_end_s", "r_max", "lead_foot_r_max", "tilt_end_rad", "root_z_drop_m", "t_lead_rim_s", "t_void0_s",
       "t_void_contact0_s", "fall_after_void0_s", "fall_after_void_contact0_s", "speed_fwd_hold_mean",
       "speed_last1s_before_lead_rim", "speed_1s_after_lead_rim", "speed_min_after_lead_rim", "speed_last1s"]


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


for kind in ("trench", "ledge_down"):
    keys = [k for k in rows if f"site_{kind}__omni" in k]
    print(f"\n### {kind}: counts (of 100)\n")
    print("| row | term | hold_end | " + " | ".join(COUNT) + " |")
    print("|" + "---|" * (3 + len(COUNT)))
    for k in keys:
        s = rows[k]["summary"]
        print(f"| {k} | {s['term']} | {s['hold_end']} | " + " | ".join(str(s[c]) for c in COUNT) + " |")
    print(f"\n### {kind}: medians [p10, p90]\n")
    for m in MED:
        line = []
        for k in keys:
            s = rows[k]["summary"].get(m)
            line.append("-" if s is None else f"{s['p50']:.3f} [{s['p10']:.2f}, {s['p90']:.2f}]")
        print(f"| {m} | " + " | ".join(line) + " |")
    print("| (columns) | " + " | ".join(keys) + " |")
    print(f"\n### {kind}: speed (m/s, mean) vs root distance to rim r - r_rim, from 1 s into the fwd hold\n")
    allb = []
    for k in keys:
        for b in rows[k]["summary"]["speed_vs_root_minus_rim"]:
            if b not in allb:
                allb.append(b)
    print("| r - r_rim | " + " | ".join(keys) + " |")
    print("|" + "---|" * (1 + len(keys)))
    for b in allb:
        cells = []
        for k in keys:
            x = rows[k]["summary"]["speed_vs_root_minus_rim"].get(b)
            cells.append("-" if x is None else f"{x['mean']:.3f} ({x['n_steps']})")
        print(f"| {b} | " + " | ".join(cells) + " |")

print("\n### twins (normal vs _flat, same teacher and env seed)\n")
for k, v in J["twins"].items():
    print(k, json.dumps(v))
print("\n### pilot - T* (paired on env_index)\n")
for k, v in J["pilot_vs_tstar"].items():
    print(k, json.dumps(v))
