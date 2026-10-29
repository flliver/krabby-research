"""Probe C (4) and PLAN_rev1 "Monitors": the stall monitor, in both forms, on a training run's tfevents (CPU, read-only).

Run as a script, it is probe C (4): the M-form replayed on the step-7 pilot (:data:`PROBE_C4_RULE`, unchanged; writes
../stall_monitor.json). Imported (``readout.py --stall`` / ``--stop1b``, path-loaded), it is the campaign's monitor:

* :func:`mform_reads` -- the M-form (probe C (4), ``cond = L < 2 and M < 0 and slope <= 5e-4``), the co-read. Its
  level clause is in levels, or (``level_m``) in metres through a level -> metres conversion: PLAN_rev1 P2-4's
  "metres clause through the old-ladder conversion", which on a run without ``site_metres`` tags (pilot-1) is the
  old ladder at ``d = L / 9`` -- strictly increasing in L, so identical to the level clause by construction (C6a).
* :func:`rule_reads` -- the rule PLAN_rev1 specifies (Monitors): per kind, at reads every 100 its after a 500-it
  warm-up,
      level   last-100 mean ``site_metres/<kind>`` < the kind's old-ladder metres at level 2.0 (the kinds with a
              metres tag and a frozen value; ``pilot2_lines.json`` ``stall.level2_m``), else last-100 mean
              ``site_level/<kind>`` < 2.0 (chests, walls, ramps, the legacy columns);
      slope   OLS slope of ``site_level/<kind>`` over the last 500 its <= 5e-4 per it;
      vote    applied up-share up / (up + down) < 0.5, OR vote rate (up + down) / ends < 0.3, on the windowed counts
              (``site_cnt_up`` / ``site_cnt_down`` / ``site_cnt_end``, A2's telemetry) over the last ``vote_window``
              its (100: the read window; PLAN_rev1 does not name one);
      cond    level AND slope AND vote; STALL = cond at 3 consecutive reads. crossed - failed (windowed counts) is a
              co-read, never a clause.
  An undefined share (no applied vote) leaves the up-share test False and the vote rate 0 decides; an undefined rate
  (no episode ended in the window) makes the vote clause None, and cond False at that read (no evidence is not a
  stall).

Series are ``{tag: (steps, values)}`` (``readout.tf_scalars``). The count tags are A2's zero-filled per-reset-call
counts, logged as ``count / num_steps_per_env`` (``omni_exposure.site_counts_from_logged``); a window SUM of them times
``num_steps_per_env`` is the window's count. Shares are scale-free. Reads are at absolute steps; ``rel_it`` = step -
the run's first step.
"""
import glob
import json
from pathlib import Path

import numpy as np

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
#: The rule's vote clause (PLAN_rev1 Monitors): applied up-share and vote rate lines, and its window (its)
UP_SHARE_MAX, VOTE_RATE_MAX, VWIN = 0.5, 0.3, 100
#: A2's count stems (``omni_exposure.SITE_COUNT_STEMS``) and the metres stem (``SITE_METRES_STEM``)
CNT = {"end": "site_cnt_end", "crossed": "site_cnt_crossed", "failed": "site_cnt_failed", "up": "site_cnt_up",
       "down": "site_cnt_down", "held": "site_cnt_held"}
METRES = "site_metres"

#: Probe C (4)'s rule text, verbatim: the ``rule`` field of ../stall_monitor.json.
PROBE_C4_RULE = """Probe C (4): a STOP-style stall monitor on crossed / failed fractions and the level, replayed on the step-7 pilot's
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


def load(run=RUN):
    sc = {}
    for f in sorted(glob.glob(str(Path(run) / "events.out.tfevents.*"))):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: PLC0415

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


def has(sc, tag) -> bool:
    return PRE + tag in sc


def window_mean(s, v, t, w):
    m = (s > t - w) & (s <= t)
    return float(v[m].mean()) if m.any() else float("nan")


def window_sum(s, v, t, w):
    """Sum of ``v`` over the steps in ``(t - w, t]`` (0.0 when none)."""
    m = (s > t - w) & (s <= t)
    return float(v[m].sum())


def window_slope(s, v, t, w):
    """OLS slope of ``v`` over the steps in ``(t - w, t]`` (NaN below two points)."""
    m = (s > t - w) & (s <= t)
    return float(np.polyfit(s[m].astype(float), v[m], 1)[0]) if m.sum() >= 2 else float("nan")


def read_steps(start, end, warmup=WARMUP, every=READ):
    """The read steps: every ``every`` its after ``warmup`` its from ``start``, plus ``end`` when it is off the grid."""
    return list(range(start + warmup, end + 1, every)) + ([end] if (end - start - warmup) % every else [])


def first_fire(conds, reads, persist=PERSIST):
    """The first read at which ``cond`` has held for ``persist`` consecutive reads (None: never). A None cond breaks a
    streak like False."""
    streak = 0
    for t, c in zip(reads, conds):
        streak = streak + 1 if c is True else 0
        if streak >= persist:
            return t
    return None


def margin(sc, k, t, w=LWIN):
    """Probe C (4)'s M at read ``t`` (ring fractions; see :data:`PROBE_C4_RULE`) and its parts ``(X, F, M)``."""
    fs, fv = series(sc, f"site_fail_frac/{k}")
    F = window_mean(fs, fv, t, w)
    if k in CROSS_KINDS:
        cs, cv = series(sc, f"site_crossed_frac/{k}")
        X = window_mean(cs, cv, t, w)
        return X, F, X - F
    if k in BLOCKERS:
        ks, kv = series(sc, f"site_crash_frac/{k}")
        X = window_mean(ks, kv, t, w)
        return X, F, 1 - 2 * max(X, F)
    return None, F, 1 - 2 * F


def mform_reads(sc, k, reads, start, *, level_m=None, line_m=None):
    """Probe C (4)'s M-form at every read: one row per read (the keys of ../stall_monitor.json). ``level_m`` (a level
    -> metres function) and ``line_m`` switch the level clause to metres: ``level_m(L) < line_m`` (rows gain ``Lm``)."""
    ls, lv = series(sc, f"site_level/{k}")
    rows = []
    for t in reads:
        L = window_mean(ls, lv, t, LWIN)
        X, F, M = margin(sc, k, t)
        slope = window_slope(ls, lv, t, SWIN)
        if level_m is None:
            low = L < L_STALL
        else:
            Lm = float(level_m(L))
            low = Lm < line_m
        cond = low and (M < 0) and (slope <= SLOPE_MAX)
        row = {"it": t, "rel_it": t - start, "L": round(L, 3), "X": None if X is None else round(X, 3),
               "F": round(F, 3), "M": round(M, 3), "slope": round(slope, 6), "cond": bool(cond)}
        if level_m is not None:
            row["Lm"] = round(Lm, 4)
        rows.append(row)
    return rows


def vote_clause(up, down, ends, up_share_max=UP_SHARE_MAX, vote_rate_max=VOTE_RATE_MAX):
    """``(clause, up_share, vote_rate)``: up-share < ``up_share_max`` OR vote rate < ``vote_rate_max``. up_share is
    None without an applied vote (its test is then False); vote_rate is None without an episode end, and so is the
    clause (no evidence)."""
    votes = up + down
    share = (up / votes) if votes > 0 else None
    rate = (votes / ends) if ends > 0 else None
    if rate is None:
        return None, share, rate
    return bool((share is not None and share < up_share_max) or rate < vote_rate_max), share, rate


def rule_cond(low, slope, vote, slope_max=SLOPE_MAX):
    """The rule's cond at one read: False when the level or the slope clause fails; None (no evidence, not a stall)
    when they hold but the vote clause or the slope is undefined; else the vote clause."""
    if not low or (np.isfinite(slope) and slope > slope_max):
        return False
    if vote is None or not np.isfinite(slope):
        return None
    return bool(vote)


def rule_reads(sc, k, reads, start, *, level2_m=None, num_steps=1, vote_window=VWIN, level_max=L_STALL,
               slope_max=SLOPE_MAX, up_share_max=UP_SHARE_MAX, vote_rate_max=VOTE_RATE_MAX, level_window=LWIN,
               slope_window=SWIN):
    """PLAN_rev1's rule (module docstring) at every read: one row per read. ``level2_m`` (``{kind: m}``) arms the
    metres clause for a kind that has it AND a ``site_metres`` tag; ``num_steps`` = ``num_steps_per_env`` turns
    logged count sums into counts (the clauses are scale-free; the counts are reported)."""
    ls, lv = series(sc, f"site_level/{k}")
    metres = (level2_m or {}).get(k) if has(sc, f"{METRES}/{k}") else None
    if metres is not None:
        ms, mv = series(sc, f"{METRES}/{k}")
    cnt = {n: series(sc, f"{stem}/{k}") for n, stem in CNT.items() if has(sc, f"{stem}/{k}")}
    rows = []
    for t in reads:
        L = window_mean(ls, lv, t, level_window)
        if metres is not None:
            Lm = window_mean(ms, mv, t, level_window)
            low = bool(Lm < metres)
        else:
            Lm = None
            low = bool(L < level_max)
        slope = window_slope(ls, lv, t, slope_window)
        c = {n: window_sum(s, v, t, vote_window) * num_steps for n, (s, v) in cnt.items()}
        if {"up", "down", "end"} <= set(c):
            vote, share, rate = vote_clause(c["up"], c["down"], c["end"], up_share_max, vote_rate_max)
        else:
            vote, share, rate = None, None, None
        cond = rule_cond(low, slope, vote, slope_max)
        rows.append({"it": t, "rel_it": t - start, "L": round(L, 3),
                     "Lm": None if Lm is None else round(Lm, 4), "level_clause": "metres" if metres is not None
                     else "level", "low": low, "slope": round(slope, 6), "up_share": share, "vote_rate": rate,
                     "vote": vote, "counts": {n: round(v, 3) for n, v in c.items()},
                     "crossed_minus_failed": (round(c["crossed"] - c["failed"], 3)
                                              if {"crossed", "failed"} <= set(c) else None),
                     "cond": cond})
    return rows


def kinds_of(sc, stem="site_level"):
    """The kinds with a ``<stem>/<kind>`` tag, sorted."""
    return sorted({t.split("/")[-1] for t in sc if t.startswith(PRE + stem + "/")})


def main():
    sc = load()
    # cross-check against the diagnosis dump (same file)
    chk = json.loads(DIAG_TB.read_text())
    s0, v0 = series(sc, "site_level/trench")
    d = np.asarray(chk[PRE + "site_level/trench"], float)
    xcheck = {"n_steps_events": int(s0.size), "n_steps_diag_dump": int(d.shape[0]),
              "max_abs_diff_trench_level": float(np.abs(np.interp(d[:, 0], s0, v0) - d[:, 1]).max())}
    start, end = int(s0.min()), int(s0.max())
    reads = read_steps(start, end)
    out = {"run": str(RUN), "xcheck": xcheck, "start_it": start, "end_it": end, "rule": PROBE_C4_RULE, "kinds": {}}
    for k in CROSS_KINDS + LEGACY + BLOCKERS:
        rows = mform_reads(sc, k, reads, start)
        first = first_fire([r["cond"] for r in rows], reads)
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
