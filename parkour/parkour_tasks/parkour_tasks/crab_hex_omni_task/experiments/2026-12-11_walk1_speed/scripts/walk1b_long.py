#!/usr/bin/env python3
"""walk1b long walks (laptop 2026-12-12): distance at time marks, stepping vs sliding per foot, knee time above
0.9 kN, knee goals beyond the TDR-phase window. CPU, from walk1b_run.py's saved series (every 2 ticks, 0.04 s).

    python -I walk1b_long.py <run dir with walk1b_S.json/.npz> [--marks 10,20,30,45,60]

* distance toward FL/FR = -(world x) of the root from its walk-start sample (heading 0, travel dir pi; yaw stays < 2 deg)
* toe height above the floor = toe_z - 0.02 (pad half height) - (root_z - h_plane); per foot its stance baseline is the
  median height while the foot carries > 50 N in the walk; a SWING is a rising edge of (height - baseline > LIFT_M)
* stance slip = horizontal toe travel between consecutive samples where the foot carries > 50 N in both; reported as
  path length and as signed travel toward FL/FR; swing travel toward FL/FR likewise for samples in swing
* knee > 0.9 kN share = walk samples with |knee rod force| > 900 N (sh_kin.rod_forces, as walk1b_read), all samples
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import walk1b_read as RD  # noqa: E402

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
PH_WALK = 3
LIFT_M = 0.005
FOOT_HALF_Z = 0.02
KN = 900.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--marks", default="10,20,30,45,60")
    ap.add_argument("--arm", default="S", help="the run's arm tag (walk1b_<arm>.json/.npz)")
    o = ap.parse_args()
    run = Path(o.run)
    js = json.loads((run / f"walk1b_{o.arm}.json").read_text())
    z = np.load(run / f"walk1b_{o.arm}.npz")
    marks = [float(v) for v in o.marks.split(",")]
    kin = RD.sh_kin()
    fh, fk, st = RD.rod_forces(z, kin)
    ph = z["phase"].astype(int)
    t_all = z["t"].astype(float)
    pos = z["root_pos"].astype(float)
    toe = z["toe_pos"].astype(float)                       # (T, N, 6, 3)
    floor = pos[..., 2] - z["h_plane"].astype(float)        # (T, N)
    th = toe[..., 2] - FOOT_HALF_Z - floor[..., None]
    ff = z["foot_f"].astype(float)
    gname = np.asarray(js["per_env"]["group"])
    khi = np.asarray(js["per_env"]["knee_goal_above_hi_tlines"])
    klo = np.asarray(js["per_env"]["knee_goal_below_lo_tlines"])
    print(f"run {run}  walk lengths {js.get('walk_s_cells')}  TDR knee window {js.get('tdr_knee_env')}")
    out = {}
    for g in js["groups"]:
        idx = np.nonzero(gname == g)[0]
        rows = {"dist": {m: [] for m in marks}, "swings": [], "slip_path": [], "slip_fwd": [], "swing_fwd": [],
                "body_fwd": [], "k_share": []}
        for i in idx:
            w = np.nonzero(ph[:, i] == PH_WALK)[0]
            if w.size < 3:
                continue
            t = t_all[:, i]
            t0 = t[w[0]]
            x0 = pos[w[0], i, 0]
            for m in marks:
                k = w[min(np.searchsorted(t[w] - t0, m - 1e-6), w.size - 1)] if (t[w[-1]] - t0) >= m - 0.1 else None
                rows["dist"][m].append(np.nan if k is None else -(pos[k, i, 0] - x0))
            rows["body_fwd"].append(-(pos[w[-1], i, 0] - x0))
            sw, sp, sf, wf = [], [], [], []
            for f in range(6):
                hh = th[w, i, f]
                load = ff[w, i, f] > RD.STANCE_N
                base = np.median(hh[load]) if load.any() else np.median(hh)
                up = (hh - base) > LIFT_M
                sw.append(int(np.sum(up[1:] & ~up[:-1])))
                dxy = np.diff(toe[w, i, f, :2], axis=0)
                both = load[1:] & load[:-1]
                sp.append(float(np.linalg.norm(dxy[both], axis=1).sum()))
                sf.append(float(-dxy[both, 0].sum()))
                swing = up[1:] | up[:-1]
                wf.append(float(-dxy[swing, 0].sum()))
            rows["swings"].append(sw)
            rows["slip_path"].append(sp)
            rows["slip_fwd"].append(sf)
            rows["swing_fwd"].append(wf)
            rows["k_share"].append((fk[w, i, :] > KN).mean(0))
        A = {k: np.asarray(v) for k, v in rows.items() if k != "dist"}
        d = {m: np.asarray(v) for m, v in rows["dist"].items()}
        r = {"n": int(idx.size)}
        print(f"\n== {g} (n={idx.size})")
        print("  distance toward FL/FR from walk start, m p50 (p10-p90): " + "; ".join(
            f"{m:g} s {np.nanmedian(v):.3f} ({np.nanpercentile(v, 10):.3f}-{np.nanpercentile(v, 90):.3f})"
            for m, v in d.items() if v.size and np.isfinite(v).any()))
        r["dist_m"] = {f"{m:g}": [float(np.nanpercentile(v, q)) for q in (10, 50, 90)] for m, v in d.items()
                       if v.size and np.isfinite(v).any()}
        for key, lab, unit in (("swings", "swing phases (lift > 5 mm) per foot", ""),
                               ("slip_path", "stance slip path per foot", " m"),
                               ("slip_fwd", "stance slip toward FL/FR per foot", " m"),
                               ("swing_fwd", "swing travel toward FL/FR per foot", " m")):
            v = A[key]
            p50, p90 = np.percentile(v, 50, axis=0), np.percentile(v, 90, axis=0)
            print(f"  {lab} p50/p90: " + "  ".join(f"{l} {a:.3g}/{b:.3g}{unit}" for l, a, b in zip(LEGS, p50, p90)))
            r[key] = {"p50": p50.tolist(), "p90": p90.tolist()}
        bf = A["body_fwd"]
        print(f"  body travel toward FL/FR over the walk p50 {np.median(bf):.3f} m; mean over feet p50: stance slip toward "
              f"FL/FR {np.median(A['slip_fwd'].mean(1)):.3f} m, swing travel {np.median(A['swing_fwd'].mean(1)):.3f} m")
        r["body_fwd_p50"] = float(np.median(bf))
        r["feet_mean_slip_fwd_p50"] = float(np.median(A["slip_fwd"].mean(1)))
        r["feet_mean_swing_fwd_p50"] = float(np.median(A["swing_fwd"].mean(1)))
        ks = A["k_share"]
        print("  share of walk time knee rod > 0.9 kN, p50/p90 over envs: " + "  ".join(
            f"{l} {a:.2f}/{b:.2f}" for l, a, b in zip(LEGS, np.percentile(ks, 50, 0), np.percentile(ks, 90, 0))))
        r["knee_gt_900_share"] = {"p50": np.percentile(ks, 50, 0).tolist(), "p90": np.percentile(ks, 90, 0).tolist()}
        hi, lo = khi[idx], klo[idx]
        print("  knee goals above the window top per env (T lines) p50/max: " + "  ".join(
            f"{l} {np.median(hi[:, j]):.0f}/{hi[:, j].max()}" for j, l in enumerate(LEGS)) + f"; total p50 {np.median(hi.sum(1)):.0f}")
        print("  knee goals below the window bottom per env p50/max: " + "  ".join(
            f"{l} {np.median(lo[:, j]):.0f}/{lo[:, j].max()}" for j, l in enumerate(LEGS)))
        r["knee_above_hi_tlines_p50"] = np.median(hi, 0).tolist()
        r["knee_below_lo_tlines_p50"] = np.median(lo, 0).tolist()
        out[g] = r
    (run / f"walk1b_long_{o.arm}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
