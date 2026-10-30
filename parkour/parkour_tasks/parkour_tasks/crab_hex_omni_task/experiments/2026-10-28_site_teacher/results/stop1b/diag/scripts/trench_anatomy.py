#!/usr/bin/env python3
"""STOP-1b diagnosis, angle trench_regression: per-episode anatomy of the trench / ledge_down eval rows, pilot-2
(SITE7b_pilot2) vs T* (SITE9_tstar) at code_sha 525161a7, plus pilot-1 (SITE7_pilot) vs T* (SITE6_tstar) on the
full-band trench row, plus field_hard for the gait comparison.  CPU only, read-only on the rows.

Writes <out>.json (per-row summaries, paired comparisons, per-episode records without the arrays).

Per episode (raw/episode_XX.npz + site_rec/layers.npz through scripts/attribution.Raster):
  tile        nearest terrain origin to the spawn; tile_d; realised trench width = trench pixels on the tile's +x and
              +y radial lines x hs (the raster is the mesh's 0.08 m grid)
  fall        scenario_metrics termination_reason == 'fall'; t_fall = n_steps * dt; hold at fall from segment_id
  ring        trench rows: signed root distance to the ring centre line r - 2.4 at the fall; ledge: r - 1.7
  void        trench: foot xy on a KIND_TRENCH cell; ledge: foot level < root level - 0.05 (attribution's rules);
              'loaded' = foot_force_norm > 1 N
  trench_fall a fall with a loaded void foot in the last 1.0 s
  void_td     touchdowns (contact onset, force > 1 N after <= 1 N) on void cells, per episode
  sink        trench rows: max over loaded void-foot steps of (z_pad0 - foot_z), z_pad0 = the foot's median z over
              loaded flat-ground steps (how far the pad went below the rim level)
  gait        walking holds (fwd, lat_l, diag, back, move_turn), steady_mask, every foot farther than
              GAIT_EXCL_M from the hazard line: touchdowns / foot / s, stride (same-foot touchdown-to-touchdown
              horizontal distance, both touchdowns in the same hold and outside the exclusion), swing apex (max
              foot_z - terrain_z between lift-off and the next touchdown, minus the foot's stance median),
              duty (loaded share), root speed / commanded speed, root height above the mean foot terrain_z
  speed       root planar speed (finite difference) mean over the 1 s before the fall, and its commanded speed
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
PAD_R = 1.7
GAIT_EXCL_M = 0.45
WALK = ("fwd", "lat_l", "diag", "back", "move_turn")

spec = importlib.util.spec_from_file_location("diag_attribution", str(CAMP / "scripts" / "attribution.py"))
AT = importlib.util.module_from_spec(spec)
sys.modules["diag_attribution"] = AT
spec.loader.exec_module(AT)

PAIRS = [
    # (pair label, A who, B who, scenario, es)
    ("p2_vs_t9|trench_d00_03", "SITE7b_pilot2", "SITE9_tstar", "site_trench_d00_03__omni", 1),
    ("p2_vs_t9|trench_d03_06", "SITE7b_pilot2", "SITE9_tstar", "site_trench_d03_06__omni", 1),
    ("p2_vs_t9|ledge_down_d00_03", "SITE7b_pilot2", "SITE9_tstar", "site_ledge_down_d00_03__omni", 1),
    ("p2_vs_t9|ledge_down_d03_06", "SITE7b_pilot2", "SITE9_tstar", "site_ledge_down_d03_06__omni", 1),
    ("p2_vs_t9|trench_full", "SITE7b_pilot2", "SITE9_tstar", "site_trench__omni", 1),
    ("p2_vs_t9|ledge_down_full", "SITE7b_pilot2", "SITE9_tstar", "site_ledge_down__omni", 1),
    ("p1_vs_t6|trench_full_es1", "SITE7_pilot", "SITE6_tstar", "site_trench__omni", 1),
    ("p1_vs_t6|trench_full_es2", "SITE7_pilot", "SITE6_tstar", "site_trench__omni", 2),
    ("p2_vs_t9|field_hard", "SITE7b_pilot2", "SITE9_tstar", "field_hard__omni", 1),
    ("p1_vs_t6|field_hard_es1", "SITE7_pilot", "SITE6_tstar", "field_hard__omni", 1),
    ("t9_vs_t6|trench_full_es1", "SITE9_tstar", "SITE6_tstar", "site_trench__omni", 1),
]


def stamp_of(who, row, es):
    d = LR / who / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    if len(st) != 1:
        raise RuntimeError(f"{d}: {len(st)} stamps")
    return st[0]


def tilt(q):
    x, y = q[..., 1], q[..., 2]
    return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))


def onsets(c):
    o = np.zeros_like(c)
    o[1:] = c[1:] & ~c[:-1]
    return o


def kind_of(scenario):
    if "trench" in scenario:
        return "trench"
    if "ledge_down" in scenario:
        return "ledge_down"
    return "field"


def analyse_row(who, scenario, es, cache):
    key = (who, scenario, es)
    if key in cache:
        return cache[key]
    st = stamp_of(who, scenario, es)
    kind = kind_of(scenario)
    rm = json.loads((st / "run_meta.json").read_text())
    sm = json.loads((st / "scenario_metrics.json").read_text())
    term = {int(e["env_index"]): e["termination_reason"] for e in sm["episodes"]}
    labels = rm["hold_labels"]
    lay = st / "site_rec" / "layers.npz"
    R = AT.Raster.from_dump(lay) if kind != "field" else None
    if kind != "field":
        with np.load(lay, allow_pickle=True) as z:
            org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)
            td = np.asarray(z["tile_d"], np.float64).reshape(-1)
            sdr = [float(v) for v in z["site_d_range"]]
        meta = json.loads((st / "site_rec" / "meta.json").read_text())
        ladder = meta.get("krabby_env", {}).get("KRABBY_SITE_LADDER")
    else:
        org = np.zeros((1, 3))
        td = np.array([float("nan")])
        sdr = None
        ladder = None
    T_TR = R.K["KIND_TRENCH"] if R is not None else None
    leg_names = rm["leg_link_names"]
    if isinstance(leg_names, str):
        leg_names = json.loads(leg_names.replace("'", '"'))
    hip_cols = [i for i, n in enumerate(leg_names) if n.endswith("_Hip")]
    eps = []
    for i in range(int(rm["num_envs"])):
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            rp = np.asarray(z["root_pos_w"], np.float64)
            fp = np.asarray(z["foot_pos_w"], np.float64)
            ff = np.asarray(z["foot_force_norm"], np.float64)
            tz = np.asarray(z["terrain_z"], np.float64)
            q = np.asarray(z["root_quat_w"], np.float64)
            cmd = np.asarray(z["cmd_applied"], np.float64)
            sid = np.asarray(z["segment_id"], np.int64)
            steady = np.asarray(z["steady_mask"], bool)
            lc = np.asarray(z["leg_contact_force"], np.float64)
        n = len(rp)
        k = int(np.argmin(np.linalg.norm(org[:, :2] - rp[0, :2], axis=1)))
        o = org[k, :2]
        d = float(td[k])
        xy = rp[:, :2] - o
        r = np.linalg.norm(xy, axis=1)
        foot_r = np.linalg.norm(fp[..., :2] - o[None, None, :], axis=2)
        loaded = ff > 1.0
        hold = np.array(["prologue" if s < 0 else labels[s] for s in sid])
        fall = term.get(i) == "fall"
        rec = {"env": i, "tile": k, "tile_d": d, "n_steps": n, "t_end_s": n * DT, "term": term.get(i), "fall": fall,
               "hold_end": str(hold[-1]), "tilt_end": float(tilt(q[-1])), "hip_end_N": float(lc[-3:, hip_cols].max())}
        # void cells under the feet
        if kind == "trench":
            void = R.kind_at(fp[..., 0], fp[..., 1]) == T_TR
            line = RING_C
            # realised width: trench pixels on 4 radial lines from the tile centre, x hs
            rr = np.arange(1.5, 3.3, 0.01)
            wpx = []
            for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                kk = R.kind_at(o[0] + rr * math.cos(ang), o[1] + rr * math.sin(ang)) == T_TR
                wpx.append(kk.sum() * 0.01)
            rec["trench_width_line_m"] = float(np.mean(wpx))
        elif kind == "ledge_down":
            lv_root = R.level_at(rp[:, 0], rp[:, 1])
            void = R.level_at(fp[..., 0], fp[..., 1]) < (lv_root[:, None] - AT.LEDGE_DROP_M)
            line = PAD_R
        else:
            void = np.zeros(fp.shape[:2], bool)
            line = None
        vl = void & loaded
        last1 = slice(max(0, n - 50), n)
        rec["void_loaded_last1s"] = bool(vl[last1].any())
        rec["void_any_last1s"] = bool(void[last1].any())
        rec["hazard_fall"] = bool(fall and vl[last1].any())
        td_on = onsets(loaded)
        rec["void_td"] = int((td_on & void).sum())
        rec["td_total"] = int(td_on.sum())
        rec["void_loaded_steps"] = int(vl.any(axis=1).sum())
        if line is not None:
            rec["r_end_minus_line"] = float(r[-1] - line)
            rec["r_max"] = float(r.max())
            s = np.sign(r - line)
            rec["root_line_crossings"] = int((np.diff(s) != 0).sum())
            lead = foot_r.max(axis=1)
            rec["lead_foot_passes_line"] = bool((lead > line).any())
            rec["t_first_void_loaded_s"] = float(np.argmax(vl.any(axis=1)) * DT) if vl.any() else None
        # pad baseline z per foot from loaded, non-void, flat-ish steps
        z0 = []
        for f in range(6):
            m = loaded[:, f] & ~void[:, f]
            z0.append(float(np.median(fp[m, f, 2] - tz[m, f])) if m.sum() > 20 else float("nan"))
        z0 = np.array(z0)
        if kind == "trench" and vl.any():
            sink = (fp[..., 2]) - np.nanmedian(z0)  # foot z relative to its flat-stance pad height above world 0
            rec["sink_max_m"] = float(-(np.where(vl, sink, np.inf).min()))
        else:
            rec["sink_max_m"] = None
        # speed
        v = np.zeros(n)
        if n > 2:
            v[1:-1] = np.linalg.norm(rp[2:, :2] - rp[:-2, :2], axis=1) / (2 * DT)
            v[0], v[-1] = v[1], v[-2]
        cs = np.linalg.norm(cmd[:, :2], axis=1)
        a = max(0, n - 75)
        b = max(0, n - 25)   # the 1 s ending 0.5 s before the end (the last 0.5 s is the fall itself)
        rec["speed_pre_fall"] = float(v[a:b].mean()) if fall and b > a else None
        rec["cmd_pre_fall"] = float(cs[a:b].mean()) if fall and b > a else None
        # gait on clean ground in walking holds
        walk = np.isin(hold, WALK) & steady
        if line is not None:
            far = (np.abs(foot_r - line) > GAIT_EXCL_M).all(axis=1) & (np.abs(r - line) > GAIT_EXCL_M)
        else:
            far = np.ones(n, bool)
        g = walk & far
        rec["gait_steps"] = int(g.sum())
        if g.sum() > 50:
            rec["td_per_foot_s"] = float((td_on[g].sum()) / (g.sum() * DT * 6))
            rec["duty"] = float(loaded[g].mean())
            rec["speed_ratio"] = float(v[g].mean() / max(cs[g].mean(), 1e-6))
            rec["speed_mean"] = float(v[g].mean())
            rec["root_h"] = float((rp[g, 2] - tz[g].mean(axis=1)).mean())
            rec["tilt_mean"] = float(tilt(q[g]).mean())
            strides, apex = [], []
            for f in range(6):
                idx = np.nonzero(td_on[:, f] & g)[0]
                for j0, j1 in zip(idx[:-1], idx[1:]):
                    if sid[j0] != sid[j1] or not g[j0:j1 + 1].all():
                        continue
                    strides.append(float(np.linalg.norm(fp[j1, f, :2] - fp[j0, f, :2])))
                    sw = ~loaded[j0:j1, f]
                    if sw.any() and np.isfinite(z0[f]):
                        h = (fp[j0:j1, f, 2] - tz[j0:j1, f])[sw]
                        apex.append(float(h.max() - z0[f]))
            rec["stride_m"] = float(np.mean(strides)) if strides else None
            rec["stride_n"] = len(strides)
            rec["apex_m"] = float(np.mean(apex)) if apex else None
        eps.append(rec)
    out = {"stamp": str(st), "kind": kind, "ladder": ladder, "site_d_range": sdr, "episodes": eps}
    cache[key] = out
    return out


def mstat(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": float(x.mean()),
            "se": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None,
            "p10": float(np.quantile(x, 0.1)), "p50": float(np.median(x)), "p90": float(np.quantile(x, 0.9))}


def summarise(res):
    E = res["episodes"]
    F = [e for e in E if e["fall"]]
    out = {"stamp": res["stamp"], "ladder": res["ladder"], "site_d_range": res["site_d_range"], "n": len(E),
           "falls": len(F), "completion": 1 - len(F) / len(E),
           "fall_hold": {h: sum(e["hold_end"] == h for e in F) for h in sorted({e["hold_end"] for e in F})},
           "hazard_falls": sum(e["hazard_fall"] for e in F),
           "falls_void_any_last1s": sum(e["void_any_last1s"] for e in F),
           "fall_time_s": mstat([e["t_end_s"] for e in F]),
           "tilt_end_gt_0p5_falls": sum(e["tilt_end"] > 0.49 for e in F),
           "hip_end_gt_500_falls": sum(e["hip_end_N"] > 500 for e in F),
           "tile_d": mstat([e["tile_d"] for e in E]),
           "void_td_per_ep": mstat([e["void_td"] for e in E]),
           "eps_with_void_td": sum(e["void_td"] > 0 for e in E),
           "speed_pre_fall": mstat([e["speed_pre_fall"] for e in F]),
           "cmd_pre_fall": mstat([e["cmd_pre_fall"] for e in F])}
    if "r_end_minus_line" in E[0]:
        out["fall_r_end_minus_line"] = mstat([e["r_end_minus_line"] for e in F])
        out["fall_abs_r_end_minus_line_lt_0p6"] = sum(abs(e["r_end_minus_line"]) < 0.6 for e in F)
        out["root_line_crossings"] = mstat([e["root_line_crossings"] for e in E])
        out["sink_max_m"] = mstat([e["sink_max_m"] for e in E])
    if "trench_width_line_m" in E[0]:
        out["trench_width_line_m"] = mstat([e["trench_width_line_m"] for e in E])
    for k in ("td_per_foot_s", "duty", "speed_ratio", "speed_mean", "root_h", "tilt_mean", "stride_m", "apex_m"):
        out["gait_" + k] = mstat([e.get(k) for e in E])
    # completion by tile_d tercile of the row's own range
    if res["site_d_range"] is None:
        return out
    lo, hi = res["site_d_range"]
    edges = np.linspace(lo, hi, 4)
    byd = {}
    for a, b in zip(edges[:-1], edges[1:]):
        sel = [e for e in E if a <= e["tile_d"] < b + (1e-9 if b == hi else 0)]
        byd[f"{a:.2f}-{b:.2f}"] = {"n": len(sel), "falls": sum(e["fall"] for e in sel),
                                   "hazard_falls": sum(e["hazard_fall"] for e in sel)}
    out["by_d"] = byd
    return out


def paired(A, B):
    EA, EB = A["episodes"], B["episodes"]
    same = sum(a["tile"] == b["tile"] and abs(a["tile_d"] - b["tile_d"]) < 1e-9 for a, b in zip(EA, EB))
    fa = np.array([a["fall"] for a in EA])
    fb = np.array([b["fall"] for b in EB])
    out = {"same_tile_and_d": int(same), "n": len(EA),
           "fall_A_only": int((fa & ~fb).sum()), "fall_B_only": int((~fa & fb).sum()),
           "fall_both": int((fa & fb).sum()), "fall_neither": int((~fa & ~fb).sum())}
    d = fb.astype(float) - fa.astype(float)        # completion A - B per env
    out["completion_diff"] = {"mean": float(-(fa.mean() - fb.mean())),
                              "se_paired": float(d.std(ddof=1) / math.sqrt(len(d)))}
    ha = np.array([a["hazard_fall"] for a in EA])
    hb = np.array([b["hazard_fall"] for b in EB])
    out["hazard_fall_A_only"] = int((ha & ~hb).sum())
    out["hazard_fall_B_only"] = int((~ha & hb).sum())
    out["hazard_fall_both"] = int((ha & hb).sum())
    for k in ("void_td", "td_per_foot_s", "stride_m", "apex_m", "speed_ratio", "speed_mean", "root_h", "duty"):
        x = [(a.get(k), b.get(k)) for a, b in zip(EA, EB)]
        dd = np.array([p - q for p, q in x if p is not None and q is not None], float)
        if len(dd) > 1:
            out["diff_" + k] = {"n": int(len(dd)), "mean": float(dd.mean()),
                                "se": float(dd.std(ddof=1) / math.sqrt(len(dd)))}
    return out


def main():
    outp = Path(sys.argv[1])
    cache = {}
    res = {"pairs": {}, "rows": {}, "episodes": {}}
    for lab, wa, wb, sc, es in PAIRS:
        A = analyse_row(wa, sc, es, cache)
        B = analyse_row(wb, sc, es, cache)
        for who, R_ in ((wa, A), (wb, B)):
            rk = f"{who}|{sc}|es{es}"
            if rk not in res["rows"]:
                res["rows"][rk] = summarise(R_)
                res["episodes"][rk] = R_["episodes"]
        res["pairs"][lab] = {"A": f"{wa}|{sc}|es{es}", "B": f"{wb}|{sc}|es{es}", **paired(A, B)}
        print("done", lab, flush=True)
    outp.write_text(json.dumps(res, indent=1, default=float))
    for rk, s in res["rows"].items():
        print("\n==", rk)
        for k, v in s.items():
            if k != "stamp":
                print("  ", k, json.dumps(v, default=float)[:260])
    print("\n== pairs")
    for k, v in res["pairs"].items():
        print(k, json.dumps(v, default=float)[:900])


if __name__ == "__main__":
    main()
