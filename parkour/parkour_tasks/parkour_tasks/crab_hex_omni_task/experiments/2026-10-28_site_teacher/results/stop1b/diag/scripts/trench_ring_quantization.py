#!/usr/bin/env python3
"""STOP-1b trench_regression, part 6: the realised trench gap on the 0.08 m height-field grid.

Restates site_terrains._Canvas's pixel-centre grid (126 px at hs 0.08 over a 10 m tile; dumps: tile_px 126, hs 0.08)
and _ring's mask |r - 2.4| <= w/2, and measures along 720 rays from the tile centre the contiguous run of trench
pixels a foot path crosses (nearest-pixel lookup at 5 mm steps): its length in metres, and the share of rays with
no trench at all.  Widths per ladder level (L = 0..9, d = L / 9): today's ladder 0.15 + 0.30 d (cap 0.45) and B4
(below d 0.6: 0.05 + (0.33 - 0.05) d / 0.6).  Depth per level is printed beside.  Also checks one eval dump
(layers.npz of SITE9_tstar site_trench_d00_03__omni es1): per tile, the dumped height_field minimum on trench cells
vs the B4 design depth.  Usage: trench_ring_quantization.py OUT.json"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HS, NPX, SIZE = 0.08, 126, 10.0
xs = (np.arange(NPX) + 0.5) * HS - 0.5 * SIZE


def w_today(d):
    return min(0.15 + 0.30 * d, 0.45)


def dep_today(d):
    return 0.10 + 0.35 * d


def w_b4(d):
    return 0.05 + (w_today(0.6) - 0.05) * d / 0.6 if d < 0.6 else w_today(d)


def dep_b4(d):
    return 0.03 + (dep_today(0.6) - 0.03) * d / 0.6 if d < 0.6 else dep_today(d)


def realised(w):
    dx, dy = np.meshgrid(xs, xs, indexing="ij")
    mask = np.abs(np.hypot(dx, dy) - 2.4) <= 0.5 * w
    runs = []
    s = np.arange(1.8, 3.0, 0.005)
    for a in np.linspace(0, 2 * math.pi, 720, endpoint=False):
        x, y = s * math.cos(a), s * math.sin(a)
        i = np.clip(np.floor((x + 0.5 * SIZE) / HS).astype(int), 0, NPX - 1)
        j = np.clip(np.floor((y + 0.5 * SIZE) / HS).astype(int), 0, NPX - 1)
        m = mask[i, j]
        runs.append(float(m.sum() * 0.005))
    runs = np.array(runs)
    return {"design_w_m": round(w, 4), "pixels_in_ring": int(mask.sum()),
            "ray_gap_m": {"mean": float(runs.mean()), "p10": float(np.quantile(runs, 0.1)),
                          "p50": float(np.median(runs)), "p90": float(np.quantile(runs, 0.9))},
            "rays_with_no_trench": float((runs == 0).mean())}


def main():
    out = {"today": {}, "b4": {}}
    for L in range(10):
        d = L / 9
        out["today"][L] = {"d": round(d, 3), "depth_m": round(dep_today(d), 4), **realised(w_today(d))}
        out["b4"][L] = {"d": round(d, 3), "depth_m": round(dep_b4(d), 4), **realised(w_b4(d))}
    # eval row d 0-0.3: continuous d
    out["b4_continuous"] = {f"{d:.2f}": {"depth_m": round(dep_b4(d), 4), **realised(w_b4(d))}
                            for d in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)}
    # dump check
    lay = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/SITE9_tstar/"
               "site_trench_d00_03__omni/seed001/2026-10-30_00-49-44/site_rec/layers.npz")
    with np.load(lay, allow_pickle=True) as z:
        hf = np.asarray(z["height_field"], np.float64) * float(z["vs"])
        kind = np.asarray(z["kind"])
        lvl = np.asarray(z["level"], np.float64) * float(z["vs"])
        td = np.asarray(z["tile_d"], np.float64)
        tp = int(np.asarray(z["tile_px"])[0])
        R, C = td.shape
    chk = []
    for r in range(R):
        for c in range(C):
            sl = (slice(r * tp, (r + 1) * tp), slice(c * tp, (c + 1) * tp))
            m = kind[sl] == 2
            if m.any():
                depth = float(np.median(lvl[sl][m] - hf[sl][m]))
                chk.append({"d": float(td[r, c]), "design_depth_m": dep_b4(float(td[r, c])),
                            "dump_depth_m": depth, "trench_px": int(m.sum()),
                            "design_px_est": realised(w_b4(float(td[r, c])))["pixels_in_ring"]})
    err = np.array([abs(e["dump_depth_m"] - e["design_depth_m"]) for e in chk])
    out["dump_check"] = {"tiles": len(chk), "depth_abs_err_max_m": float(err.max()),
                         "px_equal_design": int(sum(e["trench_px"] == e["design_px_est"] for e in chk)),
                         "examples": chk[:6]}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for k in ("today", "b4"):
        print("==", k)
        for L, v in out[k].items():
            print(f"  L{L} d={v['d']:.3f} w={v['design_w_m']:.3f} depth={v['depth_m']:.3f} px={v['pixels_in_ring']} "
                  f"gap mean={v['ray_gap_m']['mean']:.3f} p10/p50/p90={v['ray_gap_m']['p10']:.3f}/"
                  f"{v['ray_gap_m']['p50']:.3f}/{v['ray_gap_m']['p90']:.3f} none={v['rays_with_no_trench']:.2f}")
    print("== b4 continuous")
    for d, v in out["b4_continuous"].items():
        print(f"  d={d} w={v['design_w_m']:.3f} depth={v['depth_m']:.3f} gap mean={v['ray_gap_m']['mean']:.3f} "
              f"none={v['rays_with_no_trench']:.2f}")
    print("== dump", json.dumps(out["dump_check"])[:800])


if __name__ == "__main__":
    main()
