#!/usr/bin/env python3
"""STOP-1b diagnosis, angle trench_regression, part 2: WHERE in the schedule the trench is met and lost.

Per episode of the trench rows (raw npz + site_rec/layers.npz via scripts/attribution.Raster), paired on env_index:
  fwd_end     root xy / r (tile frame) at the last step of the fwd hold (segment 1); lead foot r there
  void_by_hold  loaded-void-foot touchdowns (contact onset on a KIND_TRENCH cell) per hold
  first_void_hold  the hold of the first loaded void contact
  fatal       for falls: the last loaded-void onset before the end; its foot; the root speed over the 1 s before it
              (finite difference) and the commanded speed; time from it to the end
  over_line_lat  share of lat_l steps with some foot over the trench band (|foot_r - 2.4| <= w_real / 2 + 0.04)
  t_end       episode length (s)
Then: fall rate by fwd_end r bin, pooled over both teachers (does the end-of-fwd position predict the fall?), and
the paired t_end difference on the full-band rows (pilot-2 vs T*, pilot-1 vs T*).
Usage: trench_crossing.py OUT.json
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
RING_C = 2.4
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")

spec = importlib.util.spec_from_file_location("diag_attribution", str(CAMP / "scripts" / "attribution.py"))
AT = importlib.util.module_from_spec(spec)
sys.modules["diag_attribution"] = AT
spec.loader.exec_module(AT)

PAIRS = [
    ("p2_vs_t9|trench_d00_03", "SITE7b_pilot2", "SITE9_tstar", "site_trench_d00_03__omni", 1),
    ("p2_vs_t9|trench_d03_06", "SITE7b_pilot2", "SITE9_tstar", "site_trench_d03_06__omni", 1),
    ("p2_vs_t9|trench_full", "SITE7b_pilot2", "SITE9_tstar", "site_trench__omni", 1),
    ("p1_vs_t6|trench_full_es1", "SITE7_pilot", "SITE6_tstar", "site_trench__omni", 1),
    ("p1_vs_t6|trench_full_es2", "SITE7_pilot", "SITE6_tstar", "site_trench__omni", 2),
]


def stamp_of(who, row, es):
    d = LR / who / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(st) == 1, d
    return st[0]


def onsets(c):
    o = np.zeros_like(c)
    o[1:] = c[1:] & ~c[:-1]
    return o


def row(who, sc, es, cache):
    key = (who, sc, es)
    if key in cache:
        return cache[key]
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
    E = []
    for i in range(int(rm["num_envs"])):
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            rp = np.asarray(z["root_pos_w"], np.float64)
            fp = np.asarray(z["foot_pos_w"], np.float64)
            ff = np.asarray(z["foot_force_norm"], np.float64)
            cmd = np.asarray(z["cmd_applied"], np.float64)
            sid = np.asarray(z["segment_id"], np.int64)
        n = len(rp)
        k = int(np.argmin(np.linalg.norm(org[:, :2] - rp[0, :2], axis=1)))
        o = org[k, :2]
        rr = np.arange(1.5, 3.3, 0.01)
        w_real = float(np.mean([(R.kind_at(o[0] + rr * math.cos(a), o[1] + rr * math.sin(a)) == T_TR).sum() * 0.01
                                for a in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)]))
        xy = rp[:, :2] - o
        r = np.linalg.norm(xy, axis=1)
        foot_r = np.linalg.norm(fp[..., :2] - o[None, None, :], axis=2)
        void = R.kind_at(fp[..., 0], fp[..., 1]) == T_TR
        loaded = ff > 1.0
        von = onsets(loaded) & void
        hold = np.array(["prologue" if s < 0 else labels[s] for s in sid])
        fall = term.get(i) == "fall"
        rec = {"env": i, "tile_d": float(td[k]), "w_real_m": w_real, "fall": fall, "t_end_s": n * DT,
               "hold_end": str(hold[-1])}
        fwd_idx = np.nonzero(sid == 1)[0]
        if len(fwd_idx) and fwd_idx[-1] < n - 1:
            j = fwd_idx[-1]
            rec["fwd_end_x"] = float(xy[j, 0])
            rec["fwd_end_y"] = float(xy[j, 1])
            rec["fwd_end_r"] = float(r[j])
            rec["fwd_end_lead_foot_r"] = float(foot_r[j].max())
            rec["fwd_end_feet_over_trench"] = int(void[j].sum())
        else:
            rec["fwd_end_r"] = None
        rec["void_td_by_hold"] = {h: int(von[hold == h].sum()) for h in labels if (hold == h).any()}
        vl_any = (void & loaded).any(axis=1)
        rec["first_void_hold"] = str(hold[np.argmax(vl_any)]) if vl_any.any() else None
        band = np.abs(foot_r - RING_C) <= 0.5 * w_real + 0.04
        lat = hold == "lat_l"
        rec["over_line_lat_share"] = float(band[lat].any(axis=1).mean()) if lat.any() else None
        rec["void_loaded_lat_share"] = float(vl_any[lat].mean()) if lat.any() else None
        v = np.zeros(n)
        if n > 2:
            v[1:-1] = np.linalg.norm(rp[2:, :2] - rp[:-2, :2], axis=1) / (2 * DT)
            v[0], v[-1] = v[1], v[-2]
        cs = np.linalg.norm(cmd[:, :2], axis=1)
        if fall:
            ev = np.nonzero(von.any(axis=1))[0]
            if len(ev):
                j = int(ev[-1])
                rec["fatal_t_s"] = j * DT
                rec["fatal_to_end_s"] = (n - j) * DT
                rec["fatal_feet"] = [FEET[f] for f in np.nonzero(von[j])[0]]
                rec["fatal_hold"] = str(hold[j])
                a = max(0, j - 50)
                rec["fatal_speed_1s"] = float(v[a:j].mean()) if j > a else None
                rec["fatal_cmd_1s"] = float(cs[a:j].mean()) if j > a else None
                rec["fatal_feet_void_loaded_at_end"] = [FEET[f] for f in np.nonzero((void & loaded)[-1])[0]]
        E.append(rec)
    cache[key] = E
    return E


def st(x):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": float(x.mean()),
            "se": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None, "p50": float(np.median(x))}


def summ(E):
    F = [e for e in E if e["fall"]]
    holds = sorted({h for e in E for h in e["void_td_by_hold"]})
    out = {"n": len(E), "falls": len(F),
           "fwd_end_r": st([e["fwd_end_r"] for e in E]),
           "fwd_end_lead_foot_r": st([e.get("fwd_end_lead_foot_r") for e in E]),
           "fwd_end_feet_over_trench_eps": sum((e.get("fwd_end_feet_over_trench") or 0) > 0 for e in E),
           "void_td_by_hold_mean": {h: float(np.mean([e["void_td_by_hold"].get(h, 0) for e in E])) for h in holds},
           "first_void_hold": {h: sum(e["first_void_hold"] == h for e in E)
                               for h in sorted({str(e["first_void_hold"]) for e in E})},
           "over_line_lat_share": st([e["over_line_lat_share"] for e in E]),
           "void_loaded_lat_share": st([e["void_loaded_lat_share"] for e in E]),
           "fall_hold": {h: sum(e["hold_end"] == h for e in F) for h in sorted({e["hold_end"] for e in F})},
           "fatal_hold": {h: sum(e.get("fatal_hold") == h for e in F) for h in sorted({str(e.get("fatal_hold")) for e in F})},
           "fatal_feet": {f: sum(f in (e.get("fatal_feet") or []) for e in F) for f in FEET},
           "fatal_speed_1s": st([e.get("fatal_speed_1s") for e in F]),
           "fatal_cmd_1s": st([e.get("fatal_cmd_1s") for e in F]),
           "fatal_to_end_s": st([e.get("fatal_to_end_s") for e in F])}
    return out


def by_bin(rows, key, edges):
    out = {}
    for a, b in zip(edges[:-1], edges[1:]):
        sel = [e for e in rows if e.get(key) is not None and a <= e[key] < b]
        out[f"{a:.2f}-{b:.2f}"] = {"n": len(sel), "falls": sum(e["fall"] for e in sel),
                                   "fall_rate": (sum(e["fall"] for e in sel) / len(sel)) if sel else None}
    return out


def main():
    outp = Path(sys.argv[1])
    cache = {}
    res = {"rows": {}, "pairs": {}, "pooled_by_fwd_end_r": {}, "by_d_and_who": {}}
    for lab, wa, wb, sc, es in PAIRS:
        A, B = row(wa, sc, es, cache), row(wb, sc, es, cache)
        for who, E in ((wa, A), (wb, B)):
            res["rows"][f"{who}|{sc}|es{es}"] = summ(E)
        dt = np.array([a["t_end_s"] - b["t_end_s"] for a, b in zip(A, B)])
        dr = np.array([a["fwd_end_r"] - b["fwd_end_r"] for a, b in zip(A, B)
                       if a["fwd_end_r"] is not None and b["fwd_end_r"] is not None])
        res["pairs"][lab] = {"t_end_diff_s": {"mean": float(dt.mean()), "se": float(dt.std(ddof=1) / math.sqrt(len(dt)))},
                             "fwd_end_r_diff_m": {"n": int(len(dr)), "mean": float(dr.mean()) if len(dr) else None,
                                                  "se": float(dr.std(ddof=1) / math.sqrt(len(dr))) if len(dr) > 1 else None}}
        if "d00_03" in sc:
            edges = [1.6, 1.85, 1.95, 2.0, 2.05, 2.1, 2.2, 2.6]
            res["pooled_by_fwd_end_r"][lab] = {"A": by_bin(A, "fwd_end_r", edges), "B": by_bin(B, "fwd_end_r", edges),
                                               "pooled": by_bin(A + B, "fwd_end_r", edges)}
            # within the d 0.2-0.3 third only (where the falls are)
            A3 = [e for e in A if e["tile_d"] >= 0.2]
            B3 = [e for e in B if e["tile_d"] >= 0.2]
            res["pooled_by_fwd_end_r"][lab + "|d0.2-0.3"] = {"A": by_bin(A3, "fwd_end_r", edges),
                                                             "B": by_bin(B3, "fwd_end_r", edges)}
            res["by_d_and_who"][lab] = {
                who: {f"{a:.1f}-{b:.1f}": {"n": sum(a <= e["tile_d"] < b for e in E),
                                           "falls": sum(e["fall"] and a <= e["tile_d"] < b for e in E),
                                           "w_real_m": sorted({round(e["w_real_m"], 2) for e in E if a <= e["tile_d"] < b})}
                      for a, b in ((0.0, 0.1), (0.1, 0.2), (0.2, 0.31))}
                for who, E in (("A", A), ("B", B))}
            # paired at same env: fwd_end_r of A-only falls vs both-survive
            ao = [(a["fwd_end_r"], b["fwd_end_r"]) for a, b in zip(A, B) if a["fall"] and not b["fall"]]
            res["pairs"][lab]["A_only_falls_fwd_end_r"] = {"A": st([p for p, _ in ao]), "B": st([q for _, q in ao])}
            res["pairs"][lab]["A_only_falls_hold"] = {h: sum(a["hold_end"] == h for a, b in zip(A, B)
                                                             if a["fall"] and not b["fall"])
                                                      for h in sorted({a["hold_end"] for a in A})}
            res["pairs"][lab]["A_only_falls_d"] = st([a["tile_d"] for a, b in zip(A, B) if a["fall"] and not b["fall"]])
        res["episodes_" + lab] = {"A": A, "B": B}
    outp.write_text(json.dumps(res, indent=1, default=float))
    for k, v in res["rows"].items():
        print("\n==", k)
        for kk, vv in v.items():
            print("  ", kk, json.dumps(vv, default=float)[:300])
    for k in ("pairs", "pooled_by_fwd_end_r", "by_d_and_who"):
        print("\n==", k)
        for kk, vv in res[k].items():
            print(kk, json.dumps(vv, default=float)[:1500])


if __name__ == "__main__":
    main()
