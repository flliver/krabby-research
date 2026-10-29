"""Probe C (4): a STOP-style stall monitor on crossed / failed fractions and the level, replayed on the step-7 pilot's
tfevents (CPU, read-only).

Source: the pilot run dir's events file, read directly with tensorboard's EventAccumulator (the same reader as
readout.py), cross-checked against diag/curriculum_tb.json (the diagnosis dump of the same file).

Proposed rule (per kind, evaluated at every READ = each 100 iterations after a WARMUP of 500 its from the stage start):
  L      = mean of site_level/<kind> over the last 100 its
  M      = mean over the last 100 its of site_crossed_frac/<kind> - site_fail_frac/<kind>        (crossing kinds)
         = 1 - 2 * site_fail_frac/<kind>  (legacy kinds: flat / fields: "survived - failed", no crossing defined)
         = 1 - 2 * max(site_crash_frac, site_fail_frac)                                          (blocker kinds)
  slope  = OLS slope of site_level/<kind> over the last 500 its
  cond   = L < 2.0  AND  M < 0  AND  slope <= 5e-4 / it (stop1.slope_threshold, "still gaining half a level / 1000 its")
  STALL  = cond holds at 3 consecutive reads (300 its)
Also flagged (not a stall): SATURATED = L >= 4.5 (the loop-back stationary mean of an always-promoting column is ~5.5,
diag/verify_chain.json): the legacy columns' 5.5-5.9 is saturation, not partial progress.
Writes ../stall_monitor.json.
"""
import glob
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
DIAG_TB = Path(__file__).resolve().parents[2] / "stop1" / "diag" / "curriculum_tb.json"
OUT = Path(__file__).resolve().parents[1] / "stall_monitor.json"
PRE = "Metrics/base_parkour/"
WARMUP, READ, LWIN, SWIN, PERSIST = 500, 100, 100, 500, 3
L_STALL, SLOPE_MAX, L_SAT = 2.0, 5e-4, 4.5
CROSS_KINDS = ("pits", "trench", "ledge_down", "ledge_up", "terraces", "snags", "straddle", "rubble", "ramps")
LEGACY = ("flat", "field_sparse", "field_dense")
BLOCKERS = ("chests", "walls")


def load():
    sc = {}
    for f in sorted(glob.glob(str(RUN / "events.out.tfevents.*"))):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            if tag.startswith(PRE + "site_"):
                ev = ea.Scalars(tag)
                s, v = sc.setdefault(tag, ([], []))
                s += [e.step for e in ev]
                v += [e.value for e in ev]
    return {k: (np.asarray(s), np.asarray(v, float)) for k, (s, v) in sc.items()}


def series(sc, tag):
    s, v = sc[PRE + tag]
    o = np.argsort(s)
    return s[o], v[o]


def window_mean(s, v, t, w):
    m = (s > t - w) & (s <= t)
    return float(v[m].mean()) if m.any() else float("nan")


def main():
    sc = load()
    # cross-check against the diagnosis dump (same file)
    chk = json.loads(DIAG_TB.read_text())
    s0, v0 = series(sc, "site_level/trench")
    d = np.asarray(chk[PRE + "site_level/trench"], float)
    xcheck = {"n_steps_events": int(s0.size), "n_steps_diag_dump": int(d.shape[0]),
              "max_abs_diff_trench_level": float(np.abs(np.interp(d[:, 0], s0, v0) - d[:, 1]).max())}
    start, end = int(s0.min()), int(s0.max())
    reads = list(range(start + WARMUP, end + 1, READ)) + ([end] if (end - start - WARMUP) % READ else [])
    out = {"run": str(RUN), "xcheck": xcheck, "start_it": start, "end_it": end, "rule": __doc__, "kinds": {}}
    for k in CROSS_KINDS + LEGACY + BLOCKERS:
        ls, lv = series(sc, f"site_level/{k}")
        fs, fv = series(sc, f"site_fail_frac/{k}")
        rows, streak, first = [], 0, None
        for t in reads:
            L = window_mean(ls, lv, t, LWIN)
            F = window_mean(fs, fv, t, LWIN)
            if k in CROSS_KINDS:
                cs, cv = series(sc, f"site_crossed_frac/{k}")
                X = window_mean(cs, cv, t, LWIN)
                M = X - F
            elif k in BLOCKERS:
                ks, kv = series(sc, f"site_crash_frac/{k}")
                X = window_mean(ks, kv, t, LWIN)
                M = 1 - 2 * max(X, F)
            else:
                X, M = None, 1 - 2 * F
            m = (ls > t - SWIN) & (ls <= t)
            slope = float(np.polyfit(ls[m].astype(float), lv[m], 1)[0]) if m.sum() >= 2 else float("nan")
            cond = (L < L_STALL) and (M < 0) and (slope <= SLOPE_MAX)
            streak = streak + 1 if cond else 0
            if streak >= PERSIST and first is None:
                first = t
            rows.append({"it": t, "rel_it": t - start, "L": round(L, 3), "X": None if X is None else round(X, 3),
                         "F": round(F, 3), "M": round(M, 3), "slope": round(slope, 6), "cond": bool(cond)})
        last = rows[-1]
        out["kinds"][k] = {"fires_at_rel_it": None if first is None else first - start,
                           "cond_share_of_reads": round(float(np.mean([r["cond"] for r in rows])), 3),
                           "saturated_at_end": bool(last["L"] >= L_SAT), "end": last, "reads": rows}
        print(f"{k:13s} fires_at={out['kinds'][k]['fires_at_rel_it']} cond_share="
              f"{out['kinds'][k]['cond_share_of_reads']} end={last}")
    print(xcheck)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
