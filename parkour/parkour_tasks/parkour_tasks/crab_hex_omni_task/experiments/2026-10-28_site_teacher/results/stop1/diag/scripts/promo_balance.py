#!/usr/bin/env python3
"""Pilot curriculum balance per kind from the tfevents (site_promote / site_demote = applied decisions of one reset
call, logged once per iteration; summed over iterations as an index, not an exact episode count), with the rolling
crossed / fail fractions (last value = the last <=1024 episodes of that kind), and the level-slope projection to the
step-8 site stage (11000 its): level needed for the primary rows' d_site 0.6-1.0 = 9 d (curriculum mode,
random_difficulty False: d_site = row / 9, params/env.yaml). Writes ../promo_balance.json."""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parents[1] / "promo_balance.json"
P = "Metrics/base_parkour/"
sc = {}
for f in sorted(RUN.glob("events.out.tfevents.*")):
    ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
    ea.Reload()
    for t in ea.Tags()["scalars"]:
        if t.startswith(P + "site_"):
            ev = ea.Scalars(t)
            sc[t] = (np.array([e.step for e in ev]), np.array([e.value for e in ev], float))
kinds = sorted({t.split("/")[-1] for t in sc if "/site_level/" in t})
res = {}
for k in kinds:
    s, lv = sc[P + f"site_level/{k}"]
    o = np.argsort(s)
    s, lv = s[o], lv[o]
    up = sc[P + f"site_promote/{k}"][1].sum()
    dn = sc[P + f"site_demote/{k}"][1].sum()
    win = s >= s.max() - 999
    slope_last1000 = float(np.polyfit(s[win].astype(float), lv[win], 1)[0])
    slope_all = float(np.polyfit(s.astype(float), lv, 1)[0])
    rec = {"level_first": float(lv[:10].mean()), "level_last100": float(lv[s >= s.max() - 99].mean()),
           "level_max_of_mean": float(lv.max()), "promote_sum": float(up), "demote_sum": float(dn),
           "slope_all": slope_all, "slope_last1000": slope_last1000}
    for stem in ("site_crossed_frac", "site_fail_frac"):
        t = P + f"{stem}/{k}"
        if t in sc:
            rec[stem + "_last"] = float(sc[t][1][np.argsort(sc[t][0])][-1])
    # projection: start at the pilot's first level (init levels 0-2), 11000 its at the best slope seen
    best = max(slope_all, slope_last1000)
    rec["projected_level_at_11000_best_slope"] = rec["level_first"] + best * 11000
    rec["slope_needed_to_reach_5.4_in_11000"] = (5.4 - rec["level_first"]) / 11000
    res[k] = rec
OUT.write_text(json.dumps(res, indent=1))
print("| kind | level first | level last100 | promote sum | demote sum | crossed (last) | fail (last) | slope all | "
      "slope last 1000 | proj. level @11000 (best slope) | slope needed for L 5.4 |")
print("|" + "---|" * 11)
for k, r in res.items():
    print(f"| {k} | {r['level_first']:.2f} | {r['level_last100']:.2f} | {r['promote_sum']:.0f} | {r['demote_sum']:.0f} | "
          f"{r.get('site_crossed_frac_last', float('nan')):.2f} | {r.get('site_fail_frac_last', float('nan')):.2f} | "
          f"{r['slope_all']:+.2e} | {r['slope_last1000']:+.2e} | {r['projected_level_at_11000_best_slope']:.1f} | "
          f"{r['slope_needed_to_reach_5.4_in_11000']:.1e} |")
