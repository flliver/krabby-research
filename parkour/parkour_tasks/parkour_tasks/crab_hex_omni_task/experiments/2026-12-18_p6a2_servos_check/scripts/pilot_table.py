#!/usr/bin/env python3
"""Markdown tables from a pilot_rise.py result: per case (sn3's yardstick), then per case and phase (rise, powered hold,
duty 0): rod forces p50 (median over envs) / p95 / max (max over envs) and the share of ticks each joint type's duty
saturated on any leg (max over envs).

  python3 pilot_table.py results/pilot_r2_default_none_kp35.json
"""
import json, sys
from collections import defaultdict
d = json.load(open(sys.argv[1]))
print("servo", d["servo"]["kp_per_s"], d["servo"].get("force_ff"), "wall", round(d["wall_s"]), "nan", d["nan_seen"])
g = defaultdict(list)
for e in d["rows"]:
    g[e["case"]].append(e)
print("| case | n | rise err at T_end (in) | worst roll/pitch (°) | min corner gap (in) | leg unloaded ≥ 0.5 s | tilt change (°) | stall hip/knee (N) | sink at duty 0 (mm) | fell |")
print("|---|---|---|---|---|---|---|---|---|---|")
for c, es in g.items():
    err = [e["rise_N_in"] - e["rise_cmd_in"] for e in es]
    print(f"| {c} {es[0]['label']} | {len(es)} | {min(err):+.2f} to {max(err):+.2f} | {max(e['worst_abs_roll_pitch_deg'] for e in es):.1f} | "
          f"{min(e['corner_gap_min_in'] for e in es):+.2f} | {sum(e['unloaded_leg'] for e in es)}/{len(es)} (longest {max(e['longest_unloaded_s'] for e in es):.2f} s) | "
          f"{max(e['tilt_change_deg'] for e in es):.1f} | {es[0]['hip_stall_n'][0]:.0f}/{es[0]['knee_stall_n'][0]:.0f} | "
          f"{min(e['sink_duty0_mm'] for e in es):.1f}-{max(e['sink_duty0_mm'] for e in es):.1f} | {sum(e['fell'] for e in es)} |")
print()
print("| case | phase | hip F p50/p95/max (N) | knee F p50/p95/max (N) | hip duty saturated | knee duty saturated |")
print("|---|---|---|---|---|---|")
for c, es in g.items():
    for ph in ("rise", "powered_hold", "duty0"):
        P = [e["phases"][ph] for e in es]
        def mx(k, i):
            v = [p[k][i] for p in P if p[k][i] is not None]
            return max(v) if v else float("nan")
        def md(k, i):
            v = sorted(p[k][i] for p in P if p[k][i] is not None)
            return v[len(v) // 2] if v else float("nan")
        hs = max((p["hip_sat_frac"] or 0) for p in P); ks = max((p["knee_sat_frac"] or 0) for p in P)
        sat = "-" if ph == "duty0" else None
        print(f"| {c} | {ph} | {md('hip_force_n',0):.0f}/{mx('hip_force_n',1):.0f}/{mx('hip_force_n',2):.0f} | "
              f"{md('knee_force_n',0):.0f}/{mx('knee_force_n',1):.0f}/{mx('knee_force_n',2):.0f} | "
              f"{sat or f'{hs:.0%}'} | {sat or f'{ks:.0%}'} |")
