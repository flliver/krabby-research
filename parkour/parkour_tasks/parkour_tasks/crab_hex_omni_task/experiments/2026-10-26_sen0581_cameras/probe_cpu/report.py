"""Step-7 read-out: per-camera and per-rig tables, angle ranking per mount, envelope sensitivity, step-8 camera set.

  ~/krabby/isaac_venv/bin/python -B report.py rank  --raw RAW1            -> results/ranking.json, results/pass2_rigs.json
  ~/krabby/isaac_venv/bin/python -B report.py final --raw RAW1 --raw2 RAW2 -> CSV / JSON tables + summary.md

Scores (documented in summary.md):
  side mount  : S = mean same-side foot visible fraction + 0.5 x mean same-side lower-tibia visible fraction
                (walk envelope = tstar + c28000, all command categories pooled frame-weighted); tie -> worst foot.
  end mount   : own-face travel-direction ground band (face zone 0.14-0.84 m ahead, |lat| <= 0.6), mean over the
                D5 far limits 1.5 / 2.0 / 2.5 m (near 0.20, radial, 70x60); also reported per far limit.
Nominal sensor variant: near 0.20 m, far 1.5 m, radial, 70x60 FOV, 100 x 100.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import aggregate as ag
from data import CATS, STANCE_BINS

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")
FACES = ("+x", "-x", "+y", "-y")
OWN_FACE = {"hwright": "+y", "hwleft": "-y", "hwrear": "+x", "hwfront": "-x"}
GSETS = {"walk": ("tstar", "c28000"), "stand": ("s19", "s19z"), "tstar": ("tstar",), "c28000": ("c28000",),
         "s19": ("s19",), "s19z": ("s19z",)}
CLS = ("visible", "near_invalid", "beyond_far", "leg_occluded", "body_occluded", "not_in_view")


def ss_tags(side):
    if side == "hwright":
        return ("FR", "MR", "RR")
    if side == "hwleft":
        return ("FL", "ML", "RL")
    return ()


class Ctx:
    def __init__(self, agg):
        self.agg = agg
        self.meta = agg["meta"]
        self.cams = agg["cams"]
        self.cidx = {c["name"]: i for i, c in enumerate(self.cams)}
        self.mi = {n: i for i, n in enumerate(self.meta["M_NAMES"])}
        self.ri = {n: i for i, n in enumerate(self.meta["RIG_NAMES"])}
        self.var = [tuple(v) for v in self.meta["variants"]]
        self.NOMV = self.var.index((0.2, 1.5, "radial"))
        self.rig_names = list(self.meta["rigs"].keys())
        self._cache = {}

    def red(self, gset, cat=None, sbin=None, row=None):
        key = (gset, cat, sbin, row)
        if key not in self._cache:
            sel = ag.select(self.agg, group=GSETS[gset], cat=cat, sbin=sbin, row=row)
            self._cache[key] = ag.reduce(self.agg, sel)
        return self._cache[key]

    def cam_metrics(self, r, ci, v):
        c = self.cams[ci]
        M = r["M"][ci, v]
        mi = self.mi
        out = dict(n=r["n"])
        for k in ("ground_valid", "leg_valid", "leg_near", "leg_beyond_far", "body", "none", "leg_clean", "leg_mixed",
                  "leg_any50", "leg_clean50", "leg_mixed50", "ground_clean50"):
            out[k] = float(M[mi[k]])
        out["band_own"] = float(M[mi[f"band_{OWN_FACE[c['side']]}"]])
        for f in FACES:
            out[f"band_{f}"] = float(M[mi[f"band_{f}"]])
        out["band_lead"] = float(r["lead"][ci, v])
        tags = ss_tags(c["side"])
        for t in TAGS:
            ti = TAGS.index(t)
            for k, nm in enumerate(CLS):
                out[f"{t}_{nm}"] = float(r["cls"][ci, v, ti, k])
            out[f"{t}_vis50"] = float(M[mi[f"footvis50_{t}"]])
            out[f"{t}_tibpt"] = float(M[mi[f"tibpt_{t}"]])
            out[f"{t}_tibpx"] = float(M[mi[f"tibpx_{t}"]])
            out[f"{t}_padpx"] = float(M[mi[f"padpx_{t}"]])
            out[f"{t}_ring"] = float(M[mi[f"ring_{t}"]])
        if tags:
            for nm in CLS:
                out[f"ss_{nm}"] = float(np.mean([out[f"{t}_{nm}"] for t in tags]))
            out["ss_vis_min"] = float(min(out[f"{t}_visible"] for t in tags))
            out["ss_vis50"] = float(np.mean([out[f"{t}_vis50"] for t in tags]))
            out["ss_tibpt"] = float(np.mean([out[f"{t}_tibpt"] for t in tags]))
            out["ss_tibpx"] = float(np.mean([out[f"{t}_tibpx"] for t in tags]))
            out["ss_ring"] = float(np.mean([out[f"{t}_ring"] for t in tags]))
            out["score"] = out["ss_visible"] + 0.5 * out["ss_tibpt"]
            out["score50"] = out["ss_vis50"] + 0.5 * out["ss_tibpt"]
        cl = r["clr_min"][ci]
        out["clr_frames_mm"] = float(cl[4] * 1000)
        out["clr_post_frames_mm"] = float(cl[5] * 1000) if np.isfinite(cl[5]) else None
        return out

    def rig_metrics(self, r, ri_, v):
        R = r["RIG"][ri_, v]
        ri = self.ri
        out = dict(n=r["n"])
        fv = [float(R[ri[f"footvis_{t}"]]) for t in TAGS]
        fv50 = [float(R[ri[f"footvis50_{t}"]]) for t in TAGS]
        tb = [float(R[ri[f"tibpt_{t}"]]) for t in TAGS]
        rg = [float(R[ri[f"ring_{t}"]]) for t in TAGS]
        out.update(feet_vis_mean=float(np.mean(fv)), feet_vis_min=float(min(fv)), feet_vis50_mean=float(np.mean(fv50)),
                   tib_mean=float(np.mean(tb)), ring_mean=float(np.mean(rg)), band_lead=float(r["rlead"][ri_, v]))
        for t, a, b, c_, d in zip(TAGS, fv, fv50, tb, rg):
            out[f"{t}_vis"], out[f"{t}_vis50"], out[f"{t}_tib"], out[f"{t}_ring"] = a, b, c_, d
        for f in FACES:
            out[f"band_{f}"] = float(R[ri[f"band_{f}"]])
        out["band_surround"] = float(np.mean([out[f"band_{f}"] for f in FACES]))
        return out


def cam_key(c):
    return (c["mount"], c["toe"], c["pitch"])


def pair_metrics(cx, r, mount, toe, pitch, fov, v):
    """mean of the two sides of a mirror pair."""
    sides = ("hwright", "hwleft") if mount.startswith("S") or mount == "C0s" else ("hwrear", "hwfront")
    ms = []
    for s in sides:
        nm = f"{mount}|{s}|t{toe:g}|p{pitch:g}|{fov}"
        if nm not in cx.cidx:
            return None
        ms.append(cx.cam_metrics(r, cx.cidx[nm], v))
    out = {}
    for k in ms[0]:
        vals = [m[k] for m in ms]
        if all(isinstance(x, (int, float)) and x is not None for x in vals):
            out[k] = float(np.mean(vals)) if k not in ("clr_frames_mm", "clr_post_frames_mm", "ss_vis_min") else float(min(vals))
        else:
            out[k] = vals[0]
    out["by_side"] = {s: m for s, m in zip(sides, ms)}
    return out


def angle_variants(cx):
    av = {}
    for c in cx.cams:
        if c["fov"] != "70x60":
            continue
        av.setdefault(c["mount"], set()).add((c["toe"], c["pitch"]))
    return {k: sorted(v) for k, v in av.items()}


def _dense():
    p = RES / "clearance_dense.json"
    return json.loads(p.read_text()) if p.exists() else None


def rank(cx):
    """per mount: angle variants ranked under the nominal variant and under every envelope variant."""
    r = cx.red("walk")
    out = {}
    env_variants = [(fv, v) for fv in ("70x60", "66.6sq") for v in range(len(cx.var))]
    for mount, angs in angle_variants(cx).items():
        if mount in ("C0s", "C0e"):
            continue
        side = mount.startswith("S")
        rows = []
        for toe, pit in angs:
            m = pair_metrics(cx, r, mount, toe, pit, "70x60", cx.NOMV)
            if side:
                env_scores = {f"{fv}|{cx.var[v]}": pair_metrics(cx, r, mount, toe, pit, fv, v)["score"] for fv, v in env_variants}
                env_scores50 = {f"{fv}|{cx.var[v]}|50px": pair_metrics(cx, r, mount, toe, pit, fv, v)["score50"] for fv, v in env_variants}
                key = (m["score"], m["ss_vis_min"])
                rows.append(dict(toe=toe, pitch=pit, score=m["score"], ss_visible=m["ss_visible"], ss_vis_min=m["ss_vis_min"],
                                 ss_tibpt=m["ss_tibpt"], ss_near_invalid=m["ss_near_invalid"], ss_leg_occluded=m["ss_leg_occluded"],
                                 leg_near_px=m["leg_near"], leg_px=m["leg_valid"], ground_valid=m["ground_valid"],
                                 band_own=m["band_own"], ss_ring=m["ss_ring"], clr_frames_mm=m["clr_frames_mm"],
                                 score_worst_env=min(env_scores.values()), score_worst_env_50px=min(env_scores50.values()),
                                 _env={**env_scores, **env_scores50}, _key=key))
            else:
                fars = {}
                for far in (1.5, 2.0, 2.5):
                    v = cx.var.index((0.2, far, "radial"))
                    fars[far] = pair_metrics(cx, r, mount, toe, pit, "70x60", v)["band_own"]
                env_scores = {f"{fv}|{cx.var[v]}": pair_metrics(cx, r, mount, toe, pit, fv, v)["band_own"] for fv, v in env_variants}
                d5 = float(np.mean(list(fars.values())))
                rows.append(dict(toe=toe, pitch=pit, score=d5, band_far1p5=fars[1.5], band_far2p0=fars[2.0], band_far2p5=fars[2.5],
                                 band_min_far=min(fars.values()), ground_valid=m["ground_valid"], clr_frames_mm=m["clr_frames_mm"],
                                 score_worst_env=min(env_scores.values()), _env=env_scores, _key=(d5, min(fars.values()))))
        rows.sort(key=lambda d: d["_key"], reverse=True)
        # robustness: top-1 on each independent group alone and on the stand net
        by_group = {}
        for gname in ("tstar", "c28000", "stand"):
            rg = cx.red(gname)
            best_ = None
            for toe, pit in angs:
                m_ = pair_metrics(cx, rg, mount, toe, pit, "70x60", cx.NOMV)
                sc_ = m_["score"] if side else m_["band_own"]
                if best_ is None or sc_ > best_[0]:
                    best_ = (sc_, (toe, pit))
            by_group[gname] = list(best_[1])
        dense = _dense()
        for d in rows:
            d["clr_dense_walk_mm"] = d["clr_dense_stand_mm"] = None
            if dense:
                sides_ = ("hwright", "hwleft") if side else ("hwrear", "hwfront")
                for gs in ("walk", "stand"):
                    vals = [dense["summary"].get(f"{mount}|{s_}|t{d['toe']:g}|p{d['pitch']:g}", {}).get(f"{gs}|env", {}).get("min_mm")
                            for s_ in sides_]
                    vals = [v for v in vals if v is not None]
                    d[f"clr_dense_{gs}_mm"] = min(vals) if vals else None
        # envelope flips: top-1 angle under each envelope variant
        tops = {}
        for ek in rows[0]["_env"]:
            best = max(rows, key=lambda d: d["_env"][ek])
            tops[ek] = (best["toe"], best["pitch"])
        nom = [(d["toe"], d["pitch"]) for d in rows]
        out[mount] = dict(ranked=[{k: v for k, v in d.items() if not k.startswith("_")} for d in rows],
                          top1_by_env={k: list(v) for k, v in tops.items()},
                          top1_nominal=list(nom[0]), top1_by_group=by_group,
                          n_env_variants_where_top1_differs=int(sum(v != nom[0] for v in tops.values())),
                          top1_set_over_env=sorted({tuple(v) for v in tops.values()}))
    return out


def nominal_angle(cams, mount):
    for c in cams:
        if c["mount"] == mount and c["nominal"]:
            return (c["toe"], c["pitch"])
    return None


def step8_set(cx, ranking, k_side=3, k_end=2):
    """nominal + top-k distinct angle variants per mount, explicit (lens, yaw, pitch) per side."""
    sel = {}
    for mount, rk in ranking.items():
        nom = nominal_angle(cx.cams, mount)
        k = k_side if mount.startswith("S") else k_end
        picks = []
        for d in rk["ranked"]:
            a = (d["toe"], d["pitch"])
            if a not in picks:
                picks.append(a)
            if len(picks) >= k:
                break
        allp = [nom] + [a for a in picks if a != nom]
        sel[mount] = allp
    out = []
    for mount, angs in sel.items():
        for a in angs:
            for c in cx.cams:
                if c["mount"] == mount and (c["toe"], c["pitch"]) == a and c["fov"] == "70x60":
                    out.append(dict(name=c["name"].rsplit("|", 1)[0], mount=mount, side=c["side"],
                                    role="nominal" if a == nominal_angle(cx.cams, mount) else "top-angle",
                                    lens=c["lens"], yaw_deg=c["yaw"], pitch_deg=c["pitch"], toe_deg=c["toe"]))
    for c in cx.cams:
        if c["mount"] in ("C0s", "C0e") and c["fov"] == "70x60":
            out.append(dict(name=c["name"].rsplit("|", 1)[0], mount="C0", side=c["side"], role="control",
                            lens=c["lens"], yaw_deg=c["yaw"], pitch_deg=c["pitch"], toe_deg=c["toe"]))
    return sel, out


def pass2_rigs(cx, ranking):
    """best-angle rigs R*_<S>_<E> (top-1 angle per mount under the nominal variant), both FOVs."""
    best = {m: tuple(rk["top1_nominal"]) for m, rk in ranking.items()}
    rigs, names = {}, set()
    for fv in ("70x60", "66.6sq"):
        suf = "" if fv == "70x60" else "@66.6sq"
        for s in ("S0", "S1", "S2", "S3", "S4"):
            for e in ("E1", "E2"):
                ts, ps = best[s]
                _, pe = best[e]
                lst = [f"{s}|hwleft|t{ts:g}|p{ps:g}|{fv}", f"{s}|hwright|t{ts:g}|p{ps:g}|{fv}",
                       f"{e}|hwfront|t0|p{pe:g}|{fv}", f"{e}|hwrear|t0|p{pe:g}|{fv}"]
                rigs[f"R*_{s}_{e}{suf}"] = lst
                names.update(lst)
    return rigs, sorted(names)


# ---------------------------------------------------------------------------------------------- final tables
def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return "inf"
    return f"{x:.{nd}f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}"


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not isinstance(r[k], dict):
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rank", "final"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--raw2", default=None)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    agg = ag.bucketize(a.raw)
    cx = Ctx(agg)
    ranking = rank(cx)
    (RES / "ranking.json").write_text(json.dumps(ranking, indent=1))
    sel, s8 = step8_set(cx, ranking)
    (RES / "step8_camera_set.json").write_text(json.dumps(dict(selection={k: [list(x) for x in v] for k, v in sel.items()},
                                                               cameras=s8), indent=1))
    rigs2, names2 = pass2_rigs(cx, ranking)
    (RES / "pass2_rigs.json").write_text(json.dumps(rigs2, indent=1))
    (RES / "pass2_cams.json").write_text(json.dumps(names2, indent=1))
    if a.mode == "rank":
        for m, rk in ranking.items():
            print(m, "top", [(d["toe"], d["pitch"], round(d["score"], 3)) for d in rk["ranked"][:4]],
                  "flips", rk["n_env_variants_where_top1_differs"], rk["top1_set_over_env"])
        return
    import tables
    agg2 = ag.bucketize(a.raw2) if a.raw2 else None
    tables.write_all(cx, ranking, sel, s8, Ctx(agg2) if agg2 else None)


if __name__ == "__main__":
    main()
