#!/usr/bin/env python3
"""Adversarial re-derivation of the primary-row episode anatomy (independent of primary_episodes.py and of
scripts/attribution.py: own raster lookup, own geometry measurement from the kind / level rasters).  CPU only.

Per row (pilot / T*, trench / ledge_down, normal / _flat, es1 / es2):
  termination (scenario_metrics), n_steps, hold at end, tilt at end (body z vs world z), r0 (spawn radius),
  r_max vs cross_r, crossed, measured trench width / depth or ledge drop FROM THE RASTER (not the ladder formula),
  tile_d, first step a foot (any, and loaded > 1 N) is on a trench cell / a lower-level cell, lead foot r_max,
  speed in the 1 s before the lead foot passes the rim, mean speed while root is 0.8-1.6 m inside the rim.
Twins: root-identical pairs, first divergence, end-step match.  Paired pilot - T* per env_index.
Writes ../verify_eps.json.
"""
import json
import math
from pathlib import Path

import numpy as np

LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = Path(__file__).resolve().parents[1] / "verify_eps.json"
WHO = {"pilot": "SITE7_pilot", "tstar": "SITE6_tstar"}
ROWS = ["site_trench__omni", "site_trench__omni_flat", "site_ledge_down__omni", "site_ledge_down__omni_flat"]
DT = 0.02
HOLDS = [("prologue", 1.5), ("stand", 8.0), ("fwd", 8.0), ("lat_l", 8.0), ("diag", 8.0), ("back", 8.0),
         ("turn_l90", 12.0), ("turn_r90", 12.0), ("move_turn", 8.0)]
KIND_TRENCH = 2   # site_task_math.VOID_KINDS = (1, 2): KIND_PIT, KIND_TRENCH


def stamp_of(who, row, es):
    d = LR / WHO[who] / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(st) == 1, d
    return st[0]


def hold_at(t):
    acc = 0.0
    for lab, hs in HOLDS:
        acc += hs
        if t < acc:
            return lab
    return "end"


class Ras:
    """Own world -> global pixel map: tile (r, c) is centred at terrain_origins[r, c, :2], spans size_xy, hs per px."""

    def __init__(self, z):
        self.kind = np.asarray(z["kind"]); self.level = np.asarray(z["level"]).astype(np.float64) * float(z["vs"])
        self.surface0 = np.asarray(z["surface0"]).astype(np.float64) * float(z["vs"])
        self.hs = float(z["hs"]); self.size = np.asarray(z["size_xy"], float); self.tpx = np.asarray(z["tile_px"], int)
        self.org = np.asarray(z["terrain_origins"], np.float64)   # (R, C, 3)
        self.R, self.C = self.org.shape[:2]

    def px(self, x, y, rc):
        r, c = rc
        ox, oy = self.org[r, c, :2]
        gx = r * self.tpx[0] + np.floor((x - ox + 0.5 * self.size[0]) / self.hs).astype(int)
        gy = c * self.tpx[1] + np.floor((y - oy + 0.5 * self.size[1]) / self.hs).astype(int)
        gx = np.clip(gx, 0, self.kind.shape[0] - 1); gy = np.clip(gy, 0, self.kind.shape[1] - 1)
        return gx, gy

    def kind_at(self, x, y, rc):
        gx, gy = self.px(x, y, rc); return self.kind[gx, gy]

    def level_at(self, x, y, rc):
        gx, gy = self.px(x, y, rc); return self.level[gx, gy]

    def surf_at(self, x, y, rc):
        gx, gy = self.px(x, y, rc); return self.surface0[gx, gy]


def measure_tile(R, rc, kind):
    """Trench: ring inner / outer radius and depth along 36 radial lines; ledge: level inside vs outside the pad."""
    ox, oy = R.org[rc][:2]
    rs = np.arange(0.0, 4.4, 0.02)
    if kind == "trench":
        inner, outer, depth = [], [], []
        for th in np.linspace(0, 2 * np.pi, 36, endpoint=False):
            x = ox + rs * np.cos(th); y = oy + rs * np.sin(th)
            k = R.kind_at(x, y, rc)
            idx = np.nonzero(k == KIND_TRENCH)[0]
            if len(idx):
                inner.append(rs[idx[0]]); outer.append(rs[idx[-1]] + 0.02)
                depth.append(float(-R.surf_at(x[idx], y[idx], rc).min()))
        return {"rim_in": float(np.median(inner)), "rim_out": float(np.median(outer)),
                "width": float(np.median(np.array(outer) - np.array(inner))), "depth": float(np.median(depth))}
    else:
        x = ox + np.array([0.5, -0.5, 0.0, 0.0]); y = oy + np.array([0.0, 0.0, 0.5, -0.5])
        lin = float(np.median(R.level_at(x, y, rc)))
        x = ox + np.array([2.2, -2.2, 0.0, 0.0]); y = oy + np.array([0.0, 0.0, 2.2, -2.2])
        lout = float(np.median(R.level_at(x, y, rc)))
        # pad edge: first radius where level drops, along +x
        xr = ox + rs; yr = oy + 0 * rs
        lv = R.level_at(xr, yr, rc)
        idx = np.nonzero(lv < lin - 1e-6)[0]
        return {"drop": lin - lout, "pad_edge": float(rs[idx[0]]) if len(idx) else None}


def tilt(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))


def analyse(who, row, es):
    st = stamp_of(who, row, es)
    kind = "trench" if "trench" in row else "ledge_down"
    with np.load(st / "site_rec" / "layers.npz", allow_pickle=True) as z:
        R = Ras(z)
        cr = np.asarray(z["tile_cross_r"], np.float64); td = np.asarray(z["tile_d"], np.float64)
        tk = np.asarray(z["tile_kind"]); sdr = [float(v) for v in z["site_d_range"]]
    sm = json.loads((st / "scenario_metrics.json").read_text())
    term = {int(e["env_index"]): (e["termination_reason"], int(e["n_steps"])) for e in sm["episodes"]}
    rm = json.loads((st / "run_meta.json").read_text())
    assert rm["hold_labels"] == [h[0] for h in HOLDS[1:]], rm["hold_labels"]
    org2 = R.org[:, :, :2].reshape(-1, 2)
    eps = []
    geom_cache = {}
    for i in range(100):
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            rp = np.asarray(z["root_pos_w"], np.float64); fp = np.asarray(z["foot_pos_w"], np.float64)
            ff = np.asarray(z["foot_force_norm"], np.float64); q = np.asarray(z["root_quat_w"], np.float64)
            done = np.asarray(z["done"], bool); cf = np.asarray(z["crab_failure"], bool)
            cmd = np.asarray(z["cmd_applied"], np.float64)
        n = len(rp)
        k = int(np.argmin(np.linalg.norm(org2 - rp[0, :2], axis=1)))
        rc = (k // R.C, k % R.C)
        assert tk[rc] >= 0
        if rc not in geom_cache:
            geom_cache[rc] = measure_tile(R, rc, kind)
        g = geom_cache[rc]
        o = R.org[rc][:2]
        r = np.linalg.norm(rp[:, :2] - o, axis=1)
        rim = g["rim_in"] if kind == "trench" else 1.7
        fr = np.linalg.norm(fp[..., :2] - o, axis=2)
        lead = fr.max(axis=1)
        if kind == "trench":
            void = R.kind_at(fp[..., 0], fp[..., 1], rc) == KIND_TRENCH
        else:
            lv_root = R.level_at(rp[:, 0], rp[:, 1], rc)
            void = R.level_at(fp[..., 0], fp[..., 1], rc) < lv_root[:, None] - 0.05
        loaded = void & (ff > 1.0)
        av, al = void.any(axis=1), loaded.any(axis=1)
        t_v = float(np.argmax(av) * DT) if av.any() else None
        t_l = float(np.argmax(al) * DT) if al.any() else None
        t_rim = float(np.argmax(lead > rim) * DT) if (lead > rim).any() else None
        v = np.zeros(n)
        if n > 2:
            v[1:-1] = np.linalg.norm(rp[2:, :2] - rp[:-2, :2], axis=1) / (2 * DT); v[0], v[-1] = v[1], v[-2]
        t = np.arange(n) * DT
        inside = (t >= 10.5) & (r < rim - 0.8) & (r > rim - 1.6)
        tl = tilt(q)
        t_end = n * DT
        eps.append({
            "env": i, "tile": k, "tile_d": float(td[rc]), "cross_r": float(cr[rc]), **{f"geom_{a}": b for a, b in g.items()},
            "n_steps": n, "t_end": t_end, "term": term[i][0], "n_steps_sm": term[i][1], "done_last": bool(done[-1]),
            "cf_last": bool(cf[-1]), "cf_any_before_last": bool(cf[:-1].any()),
            "hold_end": hold_at((n - 1) * DT), "r0": float(r[0]), "r_max": float(r.max()), "crossed": bool(r.max() >= cr[rc] - 1e-9),
            "root_past_rim": bool(r.max() > rim), "root_past_far": bool(r.max() > g.get("rim_out", 1.7)),
            "lead_r_max": float(lead.max()), "tilt_end": float(tl[-1]), "tilt_max": float(tl.max()),
            "z_drop": float(rp[0, 2] - rp[-1, 2]),
            "t_void": t_v, "t_loaded_void": t_l, "t_lead_rim": t_rim,
            "fall_minus_loaded": (t_end - t_l) if t_l is not None else None,
            "loaded_void_last1s": bool(al[-50:].any()),
            "v_before_rim": float(v[max(0, int(t_rim / DT) - 50):int(t_rim / DT)].mean()) if t_rim and t_rim > 1 else None,
            "v_inside": float(v[inside].mean()) if inside.sum() > 10 else None,
            "v_min_after_rim_smoothed": float(np.convolve(v, np.ones(10) / 10, "same")[int(t_rim / DT):].min()) if t_rim else None,
            "cmd_last": float(np.linalg.norm(cmd[-1, :2])),
            "_rp": rp.astype(np.float32),
        })
    return {"stamp": str(st), "site_d_range": sdr, "eps": eps}


def q(vals):
    a = np.array([x for x in vals if x is not None], float)
    if not len(a):
        return None
    return {"n": int(len(a)), "mean": float(a.mean()), "p10": float(np.quantile(a, .1)), "p50": float(np.median(a)),
            "p90": float(np.quantile(a, .9)), "min": float(a.min()), "max": float(a.max())}


def summarise(res):
    E = res["eps"]
    out = {"n": len(E), "term": {}, "hold_end": {}, "crossed": sum(e["crossed"] for e in E),
           "root_past_rim": sum(e["root_past_rim"] for e in E), "root_past_far": sum(e["root_past_far"] for e in E),
           "tilt_end_ge_0.48": sum(e["tilt_end"] >= 0.48 for e in E), "tilt_end_gt_0.5": sum(e["tilt_end"] > 0.5 for e in E),
           "cf_last": sum(e["cf_last"] for e in E), "n_steps_eq_sm": sum(e["n_steps"] == e["n_steps_sm"] for e in E),
           "any_void": sum(e["t_void"] is not None for e in E), "any_loaded_void": sum(e["t_loaded_void"] is not None for e in E),
           "loaded_void_last1s": sum(e["loaded_void_last1s"] for e in E)}
    for e in E:
        out["term"][e["term"]] = out["term"].get(e["term"], 0) + 1
        out["hold_end"][e["hold_end"]] = out["hold_end"].get(e["hold_end"], 0) + 1
    for k in ("tile_d", "cross_r", "geom_width", "geom_depth", "geom_rim_in", "geom_rim_out", "geom_drop", "geom_pad_edge",
              "t_end", "r0", "r_max", "lead_r_max", "tilt_end", "z_drop", "t_void", "t_loaded_void", "t_lead_rim",
              "fall_minus_loaded", "v_before_rim", "v_inside", "v_min_after_rim_smoothed", "cmd_last"):
        if k in E[0]:
            out[k] = q([e[k] for e in E])
    return out


def paired(a, b, keys=("t_end", "r_max", "lead_r_max", "t_loaded_void", "fall_minus_loaded", "v_before_rim", "root_past_rim")):
    out = {"same_tile_d": sum(ea["tile"] == eb["tile"] and ea["tile_d"] == eb["tile_d"] for ea, eb in zip(a, b))}
    for k in keys:
        d = np.array([(float(ea[k]) - float(eb[k])) if ea[k] is not None and eb[k] is not None else np.nan
                      for ea, eb in zip(a, b)])
        d = d[np.isfinite(d)]
        out[k] = {"n": int(len(d)), "mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))),
                  "pos": int((d > 0).sum()), "neg": int((d < 0).sum())} if len(d) > 1 else None
    return out


def twins(a, b):
    ident, fdiv, maxd, same_n = 0, [], [], 0
    for ea, eb in zip(a, b):
        m = min(ea["n_steps"], eb["n_steps"])
        d = np.linalg.norm(ea["_rp"][:m].astype(float) - eb["_rp"][:m].astype(float), axis=1)
        maxd.append(float(d.max())); ident += int(d.max() == 0 and ea["n_steps"] == eb["n_steps"])
        same_n += int(ea["n_steps"] == eb["n_steps"])
        idx = np.nonzero(d > 1e-3)[0]
        fdiv.append(float(idx[0] * DT) if len(idx) else None)
    return {"identical": ident, "same_n_steps": same_n, "first_div_s": q(fdiv), "max_sep_m": q(maxd)}


def main():
    raw, full = {}, {}
    for who in WHO:
        for row in ROWS:
            for es in (1, 2):
                key = f"{who}|{row}|es{es}"
                raw[key] = analyse(who, row, es)
                full[key] = {"stamp": raw[key]["stamp"], "site_d_range": raw[key]["site_d_range"], "summary": summarise(raw[key])}
                print("done", key, flush=True)
    tw, pr, nf = {}, {}, {}
    for who in WHO:
        for base in ("site_trench__omni", "site_ledge_down__omni"):
            for es in (1, 2):
                tw[f"{who}|{base}|es{es}"] = twins(raw[f"{who}|{base}|es{es}"]["eps"], raw[f"{who}|{base}_flat|es{es}"]["eps"])
            nf[f"{who}|{base}|pooled"] = paired(raw[f"{who}|{base}|es1"]["eps"] + raw[f"{who}|{base}|es2"]["eps"],
                                                raw[f"{who}|{base}_flat|es1"]["eps"] + raw[f"{who}|{base}_flat|es2"]["eps"])
    for row in ROWS:
        pr[f"{row}|pooled"] = paired(raw[f"pilot|{row}|es1"]["eps"] + raw[f"pilot|{row}|es2"]["eps"],
                                     raw[f"tstar|{row}|es1"]["eps"] + raw[f"tstar|{row}|es2"]["eps"])
        for es in (1, 2):
            pr[f"{row}|es{es}"] = paired(raw[f"pilot|{row}|es{es}"]["eps"], raw[f"tstar|{row}|es{es}"]["eps"])
    OUT.write_text(json.dumps({"rows": full, "twins": tw, "pilot_minus_tstar": pr, "normal_minus_flat": nf}, indent=1))
    for k, v in full.items():
        print("\n==", k)
        for kk, vv in v["summary"].items():
            print("  ", kk, json.dumps(vv)[:260])
    print("\n== twins"); [print(k, json.dumps(v)) for k, v in tw.items()]
    print("\n== pilot - tstar"); [print(k, json.dumps(v)) for k, v in pr.items()]
    print("\n== normal - flat"); [print(k, json.dumps(v)) for k, v in nf.items()]


if __name__ == "__main__":
    main()
