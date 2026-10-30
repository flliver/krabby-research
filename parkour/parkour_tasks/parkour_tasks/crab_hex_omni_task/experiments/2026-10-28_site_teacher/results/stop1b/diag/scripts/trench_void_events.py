#!/usr/bin/env python3
"""STOP-1b diagnosis, angle trench_regression, part 3: what happens after a foot drops into the trench.

Void interval = a contiguous run of steps in which one foot is loaded (> 1 N) on a KIND_TRENCH cell (raw npz +
site_rec/layers.npz through scripts/attribution.Raster).  Per interval: foot, hold, duration, the foot's max force,
how far the pad went below its flat-stance height (sink), the number of OTHER loaded feet at onset, the body tilt
at onset and its max over the next 1.0 s, and whether the episode ended in a fall within 1.5 s of the onset.
Also the per-foot share of time loaded / swing on clean ground (duty by leg) and the time each foot spends on
trench cells unloaded (swinging over it).
Rows: pilot-2 (SITE7b_pilot2) vs T* (SITE9_tstar), trench d 0-0.3 and 0.3-0.6, es1; pilot-1 (SITE7_pilot) vs
T* (SITE6_tstar) full band es1.  Usage: trench_void_events.py OUT.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
DT = 0.02
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")

spec = importlib.util.spec_from_file_location("diag_attribution", str(CAMP / "scripts" / "attribution.py"))
AT = importlib.util.module_from_spec(spec)
sys.modules["diag_attribution"] = AT
spec.loader.exec_module(AT)

ROWS = [("SITE7b_pilot2", "site_trench_d00_03__omni", 1), ("SITE9_tstar", "site_trench_d00_03__omni", 1),
        ("SITE7b_pilot2", "site_trench_d03_06__omni", 1), ("SITE9_tstar", "site_trench_d03_06__omni", 1),
        ("SITE7b_pilot2", "site_trench__omni", 1), ("SITE9_tstar", "site_trench__omni", 1),
        ("SITE7_pilot", "site_trench__omni", 1), ("SITE6_tstar", "site_trench__omni", 1)]


def stamp_of(who, row, es):
    d = LR / who / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(st) == 1, d
    return st[0]


def tilt(q):
    x, y = q[..., 1], q[..., 2]
    return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))


def runs(m):
    """[(start, end_exclusive)] of True runs of a 1-D bool array."""
    if not m.any():
        return []
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def analyse(who, sc, es):
    st = stamp_of(who, sc, es)
    rm = json.loads((st / "run_meta.json").read_text())
    sm = json.loads((st / "scenario_metrics.json").read_text())
    term = {int(e["env_index"]): e["termination_reason"] for e in sm["episodes"]}
    labels = rm["hold_labels"]
    lay = st / "site_rec" / "layers.npz"
    R = AT.Raster.from_dump(lay)
    T_TR = R.K["KIND_TRENCH"]
    with np.load(lay, allow_pickle=True) as z:
        org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)
        td = np.asarray(z["tile_d"], np.float64).reshape(-1)
    iv = []
    swing_over = []
    duty_leg = np.zeros(6)
    duty_n = 0
    for i in range(int(rm["num_envs"])):
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            rp = np.asarray(z["root_pos_w"], np.float64)
            fp = np.asarray(z["foot_pos_w"], np.float64)
            ff = np.asarray(z["foot_force_norm"], np.float64)
            tz = np.asarray(z["terrain_z"], np.float64)
            q = np.asarray(z["root_quat_w"], np.float64)
            sid = np.asarray(z["segment_id"], np.int64)
        n = len(rp)
        k = int(np.argmin(np.linalg.norm(org[:, :2] - rp[0, :2], axis=1)))
        d = float(td[k])
        fall = term.get(i) == "fall"
        void = R.kind_at(fp[..., 0], fp[..., 1]) == T_TR
        loaded = ff > 1.0
        clean = ~void.any(axis=1)
        duty_leg += loaded[clean].sum(axis=0)
        duty_n += int(clean.sum())
        z0 = np.array([np.median(fp[loaded[:, f] & ~void[:, f], f, 2]) if (loaded[:, f] & ~void[:, f]).sum() > 20
                       else np.nan for f in range(6)])
        tl = tilt(q)
        swing_over.append(float((void & ~loaded).sum() * DT))
        for f in range(6):
            for a, b in runs(void[:, f] & loaded[:, f]):
                others = int((loaded[a] & ~void[a]).sum() - 0)
                rec = {"env": i, "d": d, "foot": FEET[f], "hold": "prologue" if sid[a] < 0 else labels[sid[a]],
                       "t0_s": a * DT, "dur_s": (b - a) * DT, "f_max_N": float(ff[a:b, f].max()),
                       "sink_m": float(z0[f] - fp[a:b, f, 2].min()) if np.isfinite(z0[f]) else None,
                       "others_loaded_clean": others, "tilt0": float(tl[a]),
                       "tilt_max_1s": float(tl[a:min(n, a + 50)].max()),
                       "fall_within_1p5s": bool(fall and (n - a) * DT <= 1.5), "censored": b >= n}
                iv.append(rec)
    return {"stamp": str(st), "intervals": iv, "swing_over_trench_s": swing_over,
            "duty_by_leg_clean": dict(zip(FEET, (duty_leg / max(duty_n, 1)).tolist()))}


def st_(x):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(np.median(x)), "p90": float(np.quantile(x, 0.9))}


def summ(r, dmin=None, hold=None):
    I = [e for e in r["intervals"] if (dmin is None or e["d"] >= dmin) and (hold is None or e["hold"] == hold)]
    out = {"n_intervals": len(I),
           "fall_within_1p5s": sum(e["fall_within_1p5s"] for e in I),
           "hazard": (sum(e["fall_within_1p5s"] for e in I) / len(I)) if I else None,
           "dur_s": st_([e["dur_s"] for e in I]),
           "f_max_N": st_([e["f_max_N"] for e in I]),
           "sink_m": st_([e["sink_m"] for e in I]),
           "others_loaded_clean": st_([e["others_loaded_clean"] for e in I]),
           "tilt0": st_([e["tilt0"] for e in I]), "tilt_max_1s": st_([e["tilt_max_1s"] for e in I]),
           "by_foot": {f: {"n": sum(e["foot"] == f for e in I),
                           "falls": sum(e["foot"] == f and e["fall_within_1p5s"] for e in I)} for f in FEET},
           "long_dur_ge_0p5s": sum(e["dur_s"] >= 0.5 for e in I)}
    # hazard by duration bin
    out["hazard_by_dur"] = {}
    for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 99)):
        J = [e for e in I if a <= e["dur_s"] < b]
        out["hazard_by_dur"][f"{a}-{b}"] = {"n": len(J), "falls": sum(e["fall_within_1p5s"] for e in J)}
    return out


def main():
    outp = Path(sys.argv[1])
    res = {}
    for who, sc, es in ROWS:
        r = analyse(who, sc, es)
        key = f"{who}|{sc}|es{es}"
        res[key] = {"stamp": r["stamp"], "duty_by_leg_clean": r["duty_by_leg_clean"],
                    "swing_over_trench_s": st_(r["swing_over_trench_s"]),
                    "all": summ(r), "lat_l": summ(r, hold="lat_l"), "fwd": summ(r, hold="fwd")}
        if "d00_03" in sc:
            res[key]["d_ge_0p2"] = summ(r, dmin=0.2)
            res[key]["d_ge_0p2_lat_l"] = summ(r, dmin=0.2, hold="lat_l")
        print("done", key, flush=True)
    outp.write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        print("\n==", k, "duty", json.dumps(v["duty_by_leg_clean"]), "swing_over", json.dumps(v["swing_over_trench_s"]))
        for kk in ("all", "lat_l", "fwd", "d_ge_0p2", "d_ge_0p2_lat_l"):
            if kk in v:
                print("  ", kk, json.dumps(v[kk], default=float)[:1200])


if __name__ == "__main__":
    main()
