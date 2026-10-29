#!/usr/bin/env python3
"""Adversarial re-derivation of the pilot's per-kind curriculum numbers from the tfevents (independent of
promo_balance.py / tf_site.py).  CPU only.  Writes ../verify_tf.json and prints a table."""
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parents[1] / "verify_tf.json"
P = "Metrics/base_parkour/"


def main():
    f = sorted(RUN.glob("events.out.tfevents.*"))
    assert len(f) == 1, f
    ea = EventAccumulator(str(f[0]), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    sc = {}
    for t in tags:
        if t.startswith(P + "site_") or t in (P + "terrain_levels", P + "terrain_levels_obst"):
            ev = ea.Scalars(t)
            s = np.array([e.step for e in ev]); v = np.array([e.value for e in ev], float)
            o = np.argsort(s); sc[t] = (s[o], v[o])
    kinds = sorted({t.split("/")[-1] for t in sc if "/site_level/" in t})
    s0, _ = sc[P + "site_level/trench"]
    res = {"steps_first": int(s0.min()), "steps_last": int(s0.max()), "n_steps": int(len(s0)), "kinds": {}}
    for k in kinds:
        s, lv = sc[P + f"site_level/{k}"]
        x = s.astype(float)
        first10 = float(lv[:10].mean())
        last100 = float(lv[-100:].mean())
        sl_all = float(np.polyfit(x, lv, 1)[0])
        w = s >= s.max() - 999
        sl_last = float(np.polyfit(x[w], lv[w], 1)[0])
        # bins of 250 its
        nb = int(np.ceil(len(lv) / 250))
        bins = [float(lv[i * 250:(i + 1) * 250].mean()) for i in range(nb)]
        # level max of per-it mean, and the first/last iteration where the mean >= 2 / >= 3
        rec = {"first10": first10, "last100": last100, "max_mean": float(lv.max()), "min_mean": float(lv.min()),
               "argmax_step": int(s[int(np.argmax(lv))]),
               "slope_all": sl_all, "slope_last1000": sl_last, "bins250": bins,
               "its_mean_ge_2": int((lv >= 2).sum()), "its_mean_ge_3": int((lv >= 3).sum()),
               "its_mean_ge_5": int((lv >= 5).sum())}
        for stem in ("site_promote", "site_demote"):
            t = P + f"{stem}/{k}"
            if t in sc:
                rec[stem + "_sum"] = float(sc[t][1].sum())
                rec[stem + "_sum_last1000"] = float(sc[t][1][sc[t][0] >= s.max() - 999].sum())
        for stem in ("site_crossed_frac", "site_fail_frac", "site_track_p50", "site_crash_frac"):
            t = P + f"{stem}/{k}"
            if t in sc:
                rec[stem + "_last"] = float(sc[t][1][-1])
                rec[stem + "_first"] = float(sc[t][1][0])
                rec[stem + "_mean_last500"] = float(sc[t][1][-500:].mean())
        res["kinds"][k] = rec
    for t in (P + "terrain_levels", P + "terrain_levels_obst"):
        s, lv = sc[t]
        res[t.split("/")[-1]] = {"first10": float(lv[:10].mean()), "last100": float(lv[-100:].mean())}
    OUT.write_text(json.dumps(res, indent=1))
    print("steps", res["steps_first"], res["steps_last"], res["n_steps"])
    print("| kind | first10 | last100 | max | slope_all | slope_last1000 | up | down | crossed_last | fail_last | track_p50_last | its>=2 | its>=3 |")
    for k, r in res["kinds"].items():
        print(f"| {k} | {r['first10']:.2f} | {r['last100']:.2f} | {r['max_mean']:.2f} | {r['slope_all']:+.2e} | "
              f"{r['slope_last1000']:+.2e} | {r.get('site_promote_sum', float('nan')):.0f} | "
              f"{r.get('site_demote_sum', float('nan')):.0f} | {r.get('site_crossed_frac_last', float('nan')):.2f} | "
              f"{r.get('site_fail_frac_last', float('nan')):.2f} | {r.get('site_track_p50_last', float('nan')):.2f} | "
              f"{r['its_mean_ge_2']} | {r['its_mean_ge_3']} |")
        print("    bins250:", [round(b, 2) for b in r["bins250"]])
    print(res["terrain_levels"], res["terrain_levels_obst"])


if __name__ == "__main__":
    main()
