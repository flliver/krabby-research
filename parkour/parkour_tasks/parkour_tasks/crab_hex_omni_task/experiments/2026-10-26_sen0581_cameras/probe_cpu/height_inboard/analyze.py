"""Read-out of the height-vs-inboard sweep: anchor check, per-position tables, decomposition, occluders, trade-off.

All visibility metrics come from probe_cpu/report.py `Ctx.cam_metrics` / `pair_metrics` on aggregate.bucketize of
run_cast.py's raw arrays (step-7 definitions, nominal variant: near 0.20, far 1.5, radial, 70x60, 100 px).
Clearance from clearance.py (results/clearance.json), floor margin from floor.py (results/floor_margin.json).
Writes results/{anchor_check.json, positions.csv, positions_by_category.csv, positions_by_stance.csv,
decomposition.json, occluders.json, summary.md}.
  CUDA_VISIBLE_DEVICES= python -B analyze.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0, str(PROBE))
sys.path.insert(0, str(HERE))
import aggregate as ag  # noqa: E402
import positions as pos  # noqa: E402
import report as rp  # noqa: E402
from data import CATS, STANCE_BINS  # noqa: E402
from usd_model import LINKS  # noqa: E402

SCR = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad")
RAW = SCR / "height_inboard" / "raw"
RAW7 = SCR / "probe_cpu" / "raw"
RES = HERE / "results"
FAMS = [f[0] for f in pos.FAMILIES]
FACINGS = [(t, p) for t in pos.TOES for p in pos.PITCHES]
COMMON = (10, 60)
ROWS = ("F", "M", "R")
SIDE_TAG = {"hwright": "R", "hwleft": "L"}
LINKNAME = {i: n for i, n in enumerate(LINKS)} | {25: "ground", -1: "none"}
DESC = {"S1": "side face y 0.640, z -0.134 (= S1)", "H159": "side face y 0.640, z -0.159", "H184": "side face y 0.640, z -0.184 (corner, drop plate)",
        "H209": "side face y 0.640, z -0.209 (extension)", "H234": "side face y 0.640, z -0.234 (extension)",
        "S2": "belly y 0.550, z -0.184 (= S2)", "B580": "belly y 0.580, z -0.184", "B610": "belly y 0.610, z -0.184",
        "B640": "belly y 0.640, z -0.184 (corner, outrigger)"}


def pct(x, nd=0):
    return "-" if x is None else f"{100 * x:.{nd}f}"


def tag(row, side):
    return row + SIDE_TAG[side]


# ------------------------------------------------------------------------------------------------ metrics
def pair_side(cx, r, mount, toe, pitch, fov, v):
    """report.pair_metrics with the side pair forced (report.pair_metrics picks hwrear / hwfront for mount ids that do
    not start with 'S', e.g. H159 / B580); otherwise the same reduction: mean of the two sides, min for worst foot and
    clearance."""
    ms = []
    for s in ("hwright", "hwleft"):
        ms.append(cx.cam_metrics(r, cx.cidx[f"{mount}|{s}|t{toe:g}|p{pitch:g}|{fov}"], v))
    out = {}
    for k in ms[0]:
        vals = [m[k] for m in ms]
        if all(isinstance(x, (int, float)) and x is not None for x in vals):
            out[k] = float(np.mean(vals)) if k not in ("clr_frames_mm", "clr_post_frames_mm", "ss_vis_min") else float(min(vals))
        else:
            out[k] = vals[0]
    out["by_side"] = {s: m for s, m in zip(("hwright", "hwleft"), ms)}
    return out


def pmetrics(cx, r, fid, toe, pit):
    """step-7 pair metrics (mean of both sides; worst foot / clearance = min) + per-row (F/M/R) means."""
    m = pair_side(cx, r, fid, toe, pit, "70x60", cx.NOMV)
    bs = m["by_side"]
    out = {k: v for k, v in m.items() if k != "by_side"}
    for row in ROWS:
        for k in ("visible", "near_invalid", "leg_occluded", "body_occluded", "not_in_view", "beyond_far", "tibpt", "tibpx", "ring", "vis50"):
            out[f"{row}_{k}"] = float(np.mean([bs[s][f"{tag(row, s)}_{k}"] for s in bs]))
        out[f"{row}_visible_min_side"] = float(min(bs[s][f"{tag(row, s)}_visible"] for s in bs))
    out["sides"] = {s: dict(ss_visible=bs[s]["ss_visible"], ss_vis_min=bs[s]["ss_vis_min"], ss_tibpt=bs[s]["ss_tibpt"],
                            F_visible=bs[s][f"{tag('F', s)}_visible"]) for s in bs}
    return out


def best_facing(cx, r, fid):
    rows = []
    for t, p in FACINGS:
        m = pair_side(cx, r, fid, t, p, "70x60", cx.NOMV)
        rows.append(((m["score"], m["ss_vis_min"]), (t, p)))
    rows.sort(reverse=True)
    return rows[0][1], [(f, k[0]) for k, f in rows]


# ------------------------------------------------------------------------------------------------ anchor
def anchor(cx):
    out = {}
    # (a) per frame, raw arrays, every variant, against the step-7 raw arrays of the same camera names
    meta7 = json.loads((RAW7 / "meta.json").read_text())
    cams7 = json.loads((RAW7 / "cams.json").read_text())
    i7 = {c["name"]: i for i, c in enumerate(cams7)}
    sh7 = meta7["shapes"]
    M7 = np.memmap(RAW7 / "M.f16", dtype=np.float16, mode="r", shape=(sh7["N"],) + tuple(sh7["M"]))
    C7 = np.memmap(RAW7 / "CLR.f32", dtype=np.float32, mode="r", shape=(sh7["N"],) + tuple(sh7["CLR"]))
    meta, man, cams, M, RIG, CLR = ag.load_raw(RAW)
    assert meta["M_NAMES"] == meta7["M_NAMES"] and meta["variants"] == meta7["variants"]
    assert json.loads((RAW7 / "manifest.json").read_text()) == man
    mine = [i for i, c in enumerate(cams) if c["mount"] in ("S1", "S2")]
    theirs = [i7[cams[i]["name"]] for i in mine]
    dmax = dclr = 0.0
    nneq = ntot = 0
    for k0 in range(0, len(man), 256):
        a = np.asarray(M[k0:k0 + 256][:, mine], np.float32)
        b = np.asarray(M7[k0:k0 + 256][:, theirs], np.float32)
        dmax = max(dmax, float(np.abs(a - b).max()))
        nneq += int((a != b).sum())
        ntot += a.size
        ca = np.nan_to_num(np.asarray(CLR[k0:k0 + 256][:, mine]), nan=-1)
        cb = np.nan_to_num(np.asarray(C7[k0:k0 + 256][:, theirs]), nan=-1)
        dclr = max(dclr, float(np.abs(ca - cb).max()))
    out["per_frame"] = dict(cameras=len(mine), frames=len(man), variants=len(meta["variants"]), metrics=len(meta["M_NAMES"]),
                            max_abs_diff_M=dmax, n_entries_differing=nneq, n_entries=ntot, max_abs_diff_CLR_m=dclr)
    # (b) aggregated, against singles_nominal_variant.csv (every gset / category / stance-bin row of S1 / S2 cameras)
    worst, nrow, ncell, wkey = 0.0, 0, 0, None
    with open(PROBE / "results" / "singles_nominal_variant.csv") as f:
        for row in csv.DictReader(f):
            if row["camera"] not in cx.cidx:
                continue
            cat = None if row["category"] == "all" else CATS.index(row["category"])
            sb = None if row["stance_bin"] == "all" else STANCE_BINS.index(float(row["stance_bin"]))
            r = cx.red(row["gset"], cat=cat, sbin=sb)
            m = cx.cam_metrics(r, cx.cidx[row["camera"]], cx.NOMV)
            nrow += 1
            for k, v in row.items():
                if k in m and v not in ("", None) and isinstance(m[k], (int, float)) and m[k] is not None:
                    d = abs(float(v) - float(m[k]))
                    tol = 0.006 if k.endswith("_mm") else 6e-5   # csv is rounded to 5 decimals
                    ncell += 1
                    if d / tol > worst:
                        worst, wkey = d / tol, (row["camera"], row["gset"], row["category"], row["stance_bin"], k, v, m[k])
    out["csv"] = dict(rows_compared=nrow, cells_compared=ncell, worst_diff_over_rounding_tol=worst, worst_cell=wkey,
                      pass_=bool(worst <= 1.0))
    # (c) the numbers quoted in the brief (walk, toe 10 / pitch 60)
    r = cx.red("walk")
    q = {}
    for fid in ("S1", "S2"):
        m = pmetrics(cx, r, fid, *COMMON)
        q[fid] = dict(F_visible=m["F_visible"], F_leg_occluded=m["F_leg_occluded"],
                      tib_F=m["F_tibpt"], tib_M=m["M_tibpt"], tib_R=m["R_tibpt"])
    out["brief_quote_t10p60"] = q
    out["pass"] = bool(out["csv"]["pass_"] and dmax == 0.0)
    return out


# ------------------------------------------------------------------------------------------------ occluders
def occluders(cx):
    meta, man, cams, M, RIG, CLR = ag.load_raw(RAW)
    sh = meta["shapes"]
    N = sh["N"]
    OF = np.memmap(RAW / "OCCF.i8", dtype=np.int8, mode="r", shape=(N,) + tuple(sh["OCCF"]))
    OT = np.memmap(RAW / "OCCT.i8", dtype=np.int8, mode="r", shape=(N,) + tuple(sh["OCCT"]))
    assert int(np.asarray(OF).min()) >= -1 and int(np.asarray(OT).min()) >= -3, "unwritten frames in OCCF / OCCT"
    walk = np.array([r["group"] in ("tstar", "c28000") for r in man])
    mi = {n: i for i, n in enumerate(meta["M_NAMES"])}
    v = cx.NOMV
    tags6 = ("FL", "FR", "ML", "MR", "RL", "RR")
    out = {}
    for fid in FAMS:
        for t, p in sorted({COMMON, tuple(pos.FAM[fid][4])}):
            rec = {}
            for side in ("hwright", "hwleft"):
                ci = cx.cidx[f"{fid}|{side}|t{t}|p{p}|70x60"]
                for row in ROWS:
                    tg = tag(row, side)
                    l = tags6.index(tg)
                    cls = np.asarray(M[:, ci, v, mi[f"footcls_{tg}"]], np.float32)[walk].astype(int)
                    occ = cls == 3
                    d = {}
                    if occ.any():
                        for col, nm in ((l, "any"), (6 + l, "excl_own_tibia")):
                            ids = np.asarray(OF[:, ci, col])[walk][occ]
                            u, c = np.unique(ids, return_counts=True)
                            d[nm] = {LINKNAME[int(a)]: round(float(b) / occ.sum(), 4) for a, b in sorted(zip(u, c), key=lambda z: -z[1])}
                    # lower tibia sample points: why they fail
                    codes = np.asarray(OT[:, ci, l * 7:(l + 1) * 7])[walk].ravel()
                    u, c = np.unique(codes, return_counts=True)
                    tot = codes.size
                    tib = {}
                    for a, b in sorted(zip(u, c), key=lambda z: -z[1]):
                        a = int(a)
                        nm = {-2: "unoccluded", -3: "outside FOV / range pre-gate", -1: "no hit"}.get(a, None)
                        if nm is None:
                            nm = ("own " if LINKNAME[a].startswith(tg) else "") + LINKNAME[a]
                        tib[nm] = round(float(b) / tot, 4)
                    rec[f"{side}|{tg}"] = dict(leg_occluded_share=round(float(occ.mean()), 4), foot_occluder_share_of_occluded_frames=d,
                                               tibia_point_outcome=tib,
                                               tibpt_valid=round(float(np.asarray(M[:, ci, v, mi[f"tibpt_{tg}"]], np.float32)[walk].mean()), 4))
            out[f"{fid}|t{t}|p{p}"] = rec
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    RES.mkdir(exist_ok=True)
    agg = ag.bucketize(RAW)
    cx = rp.Ctx(agg)
    an = anchor(cx)
    (RES / "anchor_check.json").write_text(json.dumps(an, indent=1, default=str))
    print("anchor", json.dumps(an, default=str)[:1500], flush=True)
    clr = json.loads((RES / "clearance.json").read_text())
    flo = json.loads((RES / "floor_margin.json").read_text())

    def clr_of(fid, t, p):
        ks = [f"{fid}|{s}|t{t}|p{p}" for s in ("hwright", "hwleft")]
        ss = [clr["summary"][k] for k in ks]
        j = int(np.argmin([s["walk_min_mm"] for s in ss]))
        s = ss[j]
        part = "env" if s["walk|env"]["min_mm"] <= s.get("walk|post", {"min_mm": 1e9})["min_mm"] else "post"
        return dict(walk_min_mm=s["walk_min_mm"], at=("box " if part == "env" else "plate ") + s[f"walk|{part}"]["at"],
                    box_min_mm=min(x["walk|env"]["min_mm"] for x in ss),
                    plate_min_mm=min((x["walk|post"]["min_mm"] for x in ss if "walk|post" in x), default=None),
                    rest_min_mm=min(x["static|rest_q0_min_mm"] for x in ss), rest_at=ss[0]["static|rest_q0_argmin"],
                    medwalk_min_mm=min(x["static|median_walk_min_mm"] for x in ss),
                    mount=ss[0]["mount"], pen_mm=max(max(x["chassis_penetration_mm"].values()) for x in ss), lens=ss[0]["lens"])

    def floor_of(fid, t, p):
        ss = [flo["summary"][f"{fid}|{s}|t{t}|p{p}"] for s in ("hwright", "hwleft")]
        o = dict(walk_min_mm=min(s["walk"]["min_mm"] for s in ss), walk_p0p1_mm=min(s["walk"]["p0p1_mm"] for s in ss),
                 probed_min_mm=min(s["walk_probed"]["min_mm"] for s in ss), stand_min_mm=min(s["stand"]["min_mm"] for s in ss),
                 body_zmin_mm=ss[0]["body_zmin_mm"])
        o["stand072_min_mm"] = min(s["stand@0.72"]["min_mm"] for s in ss) if "stand@0.72" in ss[0] else None
        return o

    rW = cx.red("walk")
    table, best = {}, {}
    rows_csv, rows_cat, rows_sb = [], [], []
    for fid in FAMS:
        bf, ranked = best_facing(cx, rW, fid)
        best[fid] = dict(best=list(bf), ranked=[[list(f), round(s, 4)] for f, s in ranked])
        for t, p in FACINGS:
            m = pmetrics(cx, rW, fid, t, p)
            m.update(clr=clr_of(fid, t, p), floor=floor_of(fid, t, p))
            table[(fid, t, p)] = m
            rows_csv.append(dict(family=fid, desc=DESC[fid], toe=t, pitch=p, lens=m["clr"]["lens"], **{k: v for k, v in m.items() if not isinstance(v, dict)},
                                 clr_walk_min_mm=m["clr"]["walk_min_mm"], clr_at=m["clr"]["at"], clr_rest_min_mm=m["clr"]["rest_min_mm"],
                                 floor_walk_min_mm=m["floor"]["walk_min_mm"], floor_walk_p0p1_mm=m["floor"]["walk_p0p1_mm"],
                                 floor_stand_min_mm=m["floor"]["stand_min_mm"], mount=m["clr"]["mount"]["kind"],
                                 plate_len_mm=m["clr"]["mount"]["plate_len_mm"], best_facing=(t, p) == bf))
            if (t, p) in (COMMON, bf):
                for k, cat in enumerate(CATS):
                    rc = cx.red("walk", cat=k)
                    mc = pmetrics(cx, rc, fid, t, p)
                    rows_cat.append(dict(family=fid, toe=t, pitch=p, gset="walk", category=cat, n=mc["n"], ss_visible=mc["ss_visible"],
                                         ss_vis_min=mc["ss_vis_min"], F_visible=mc["F_visible"], F_leg_occluded=mc["F_leg_occluded"],
                                         F_tibpt=mc["F_tibpt"], M_tibpt=mc["M_tibpt"], R_tibpt=mc["R_tibpt"], ss_tibpt=mc["ss_tibpt"],
                                         leg_near=mc["leg_near"], band_own=mc["band_own"]))
                for gs in ("walk", "stand"):
                    for b, hb in enumerate(STANCE_BINS):
                        rs = cx.red(gs, sbin=b)
                        if rs is None:
                            continue
                        ms = pmetrics(cx, rs, fid, t, p)
                        rows_sb.append(dict(family=fid, toe=t, pitch=p, gset=gs, stance_bin=hb, n=ms["n"], ss_visible=ms["ss_visible"],
                                            ss_vis_min=ms["ss_vis_min"], F_visible=ms["F_visible"], F_leg_occluded=ms["F_leg_occluded"],
                                            F_near_invalid=ms["F_near_invalid"], F_tibpt=ms["F_tibpt"], M_tibpt=ms["M_tibpt"],
                                            R_tibpt=ms["R_tibpt"], ss_tibpt=ms["ss_tibpt"], ss_ring=ms["ss_ring"], leg_near=ms["leg_near"],
                                            band_own=ms["band_own"]))
    rp.write_csv(RES / "positions.csv", rows_csv)
    rp.write_csv(RES / "positions_by_category.csv", rows_cat)
    rp.write_csv(RES / "positions_by_stance.csv", rows_sb)

    # decomposition: S1 -> H184 (lower at the side-face y) ; H184 -> B640 (same nominal lens, other bracket) ; B640 -> S2 (inboard)
    keys = ("F_visible", "ss_vis_min", "ss_visible", "ss_tibpt", "F_tibpt", "M_tibpt", "R_tibpt", "F_leg_occluded", "leg_near", "ss_ring", "band_own")
    dec = {}
    for t, p in FACINGS:
        a, c1, c2, b = (table[(f, t, p)] for f in ("S1", "H184", "B640", "S2"))
        d = {}
        for k in keys:
            tot = b[k] - a[k]
            low, res, inb = c1[k] - a[k], c2[k] - c1[k], b[k] - c2[k]
            d[k] = dict(S1=a[k], H184=c1[k], B640=c2[k], S2=b[k], total=tot, lowering=low, corner_residual=res, inboard=inb,
                        lowering_share=(low / tot) if abs(tot) > 0.01 else None)
        dec[f"t{t}p{p}"] = d
    # same at each end's own best facing (S1 best -> H184 best -> S2 best), as a robustness view
    d = {}
    for k in keys:
        a = table[("S1",) + tuple(best["S1"]["best"])][k]
        c1 = table[("H184",) + tuple(best["H184"]["best"])][k]
        c2 = table[("B640",) + tuple(best["B640"]["best"])][k]
        b = table[("S2",) + tuple(best["S2"]["best"])][k]
        tot = b - a
        d[k] = dict(S1=a, H184=c1, B640=c2, S2=b, total=tot, lowering=c1 - a, corner_residual=c2 - c1, inboard=b - c2,
                    lowering_share=((c1 - a) / tot) if abs(tot) > 0.01 else None)
    dec["each_at_best_facing"] = d
    (RES / "decomposition.json").write_text(json.dumps(dict(best_facings=best, decomposition=dec), indent=1))
    occ = occluders(cx)
    (RES / "occluders.json").write_text(json.dumps(occ, indent=1))
    write_summary(cx, an, table, best, dec, occ, clr, flo, rows_cat, rows_sb)
    print("done")


# ------------------------------------------------------------------------------------------------ summary
def write_summary(cx, an, table, best, dec, occ, clr, flo, rows_cat, rows_sb):
    L = []
    P = L.append
    P("# Height vs inboard offset: S1 (side face) -> S2 (belly edge), CPU sweep")
    P("")
    P("Generated by `height_inboard/analyze.py` (cast: `run_cast.py`, clearance: `clearance.py`, floor: `floor.py`). CPU only. "
      "The metric code is step 7's, unchanged (`probe_cpu/caster.py`, `report.py`, `aggregate.py`, `clearance_dense.py`), "
      "and so are the frames: step 7's saved manifest, 8928 frames, of which walk = 5399 (tstar + c28000) and stand net = 3529 (s19 + s19z). "
      "Nominal sensor variant everywhere: near 0.20 m, far 1.5 m, radial, 70 x 60 deg, 100 x 100 px. Every number is the mean "
      "of the hwright / hwleft mirror pair; *worst foot* and clearances are the minimum over both sides.")
    P("")
    P("## Positions (x = 0.146, the rear-leg / hardware M-R gap; +y given, hwleft mirrored)")
    P("")
    P("| id | lens (y, z) at its reference facing | mount, bracket | chassis penetration | rest-pose (q = 0) nearest link | walking clearance, toe 10 / pitch 60 |")
    P("|---|---|---|---|---|---|")
    for fid in FAMS:
        c = table[(fid,) + COMMON]["clr"]
        L0 = pos.FAM[fid][2]
        P(f"| {fid} | ({L0[1]:.3f}, {L0[2]:.3f}) | {c['mount']['kind']} | {c['pen_mm']:.1f} mm | {c['rest_min_mm']:.0f} mm ({c['rest_at']}) | "
          f"{c['walk_min_mm']:.1f} mm ({c['at']}) |")
    ic = clr["infeasible_corner"]
    P(f"| X | (0.550, -0.134) | {ic['verdict']} | - | - | - |")
    P("")
    P("Reference facings: the side-face family (S1, H*) pivots on the side-face surface point recovered at S1's (toe 20, pitch 70); "
      "the belly family (S2, B*) on the belly point recovered at S2's (toe 20, pitch 60), exactly as the step-7 registry "
      "(`cameras.surface_from_lens` + `make_cam`). So the lens moves by up to ~3 mm across facings. H184 and B640 are the same "
      "nominal lens (0.640, -0.184) on two brackets (side-face drop plate vs belly outrigger). H209 / H234 extend the brief's height path "
      "below -0.184, to answer *at what height* if -0.184 is not enough. The bracket plates (drop plate / outrigger, 15 mm screw overlap "
      "on the chassis, a GUESS) are included in the clearance and floor envelopes.")
    P("")
    # anchor
    a = an
    pf, cv = a["per_frame"], a["csv"]
    P("## Anchor check (step 7 reproduced?)")
    P("")
    P(f"- **{'PASS' if a['pass'] else 'FAIL'}.** S1 and S2 here are the step-7 camera objects (lens, mount point, envelope identical: max |diff| 0).")
    P(f"- Per frame: {pf['cameras']} S1 / S2 cameras x {pf['frames']} frames x {pf['variants']} variants x {pf['metrics']} metrics against step 7's raw arrays: "
      f"max |diff| = {pf['max_abs_diff_M']:g}, {pf['n_entries_differing']} of {pf['n_entries']} entries differ; probed-frame clearance max |diff| "
      f"{pf['max_abs_diff_CLR_m'] * 1000:.3g} mm.")
    P(f"- Aggregated: {cv['rows_compared']} rows of `singles_nominal_variant.csv` (every gset / category / stance bin of the 36 S1 / S2 "
      f"cameras), {cv['cells_compared']} cells: worst difference = {cv['worst_diff_over_rounding_tol']:.2f} x the csv rounding tolerance.")
    q = a["brief_quote_t10p60"]
    P(f"- The brief's quoted numbers (walk, toe 10 / pitch 60): front foot visible S1 {pct(q['S1']['F_visible'], 1)} % vs S2 "
      f"{pct(q['S2']['F_visible'], 1)} %; S1 front foot leg-occluded {pct(q['S1']['F_leg_occluded'], 1)} %; lower tibia F/M/R "
      f"S1 {pct(q['S1']['tib_F'])}/{pct(q['S1']['tib_M'])}/{pct(q['S1']['tib_R'])} % vs S2 {pct(q['S2']['tib_F'])}/{pct(q['S2']['tib_M'])}/{pct(q['S2']['tib_R'])} %.")
    P("")
    # main tables
    for title, sel in (("common facing toe 10 / pitch 60", lambda f: COMMON), ("each position's best facing", lambda f: tuple(best[f]["best"]))):
        P(f"## Walk envelope, {title}")
        P("")
        P("Foot columns: F = front foot (hardware F row, sim -x: the far foot, 0.44 m from the camera), M = middle, R = rear (nearest). "
          "vis = visible, occ = leg-occluded, near = near-invalid, niv = not in view (%). Score = mean same-side visible + 0.5 x mean lower tibia (step 7).")
        P("")
        P("| id | facing | score | same-side vis | worst foot | F vis / occ / near / niv | M vis / occ / near / niv | R vis / occ / near / niv | "
          "lower tibia F / M / R / mean | foot ring | leg near-inv px | band own | walk clearance mm | floor min / p0.1 mm |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for fid in FAMS:
            t, p = sel(fid)
            m = table[(fid, t, p)]
            fc = "/".join(pct(m[f"{r_}_{k}"], 1 if (r_ == "F" and k == "visible") else 0) for r_ in ("F",) for k in ("visible", "leg_occluded", "near_invalid", "not_in_view"))
            mc = "/".join(pct(m[f"M_{k}"]) for k in ("visible", "leg_occluded", "near_invalid", "not_in_view"))
            rc = "/".join(pct(m[f"R_{k}"]) for k in ("visible", "leg_occluded", "near_invalid", "not_in_view"))
            P(f"| {fid} | {t} / {p} | {m['score']:.3f} | {pct(m['ss_visible'], 1)} | {pct(m['ss_vis_min'], 1)} | {fc} | {mc} | {rc} | "
              f"{pct(m['F_tibpt'])} / {pct(m['M_tibpt'])} / {pct(m['R_tibpt'])} / {pct(m['ss_tibpt'], 1)} | {pct(m['ss_ring'])} | {pct(m['leg_near'], 1)} | "
              f"{pct(m['band_own'])} | {m['clr']['walk_min_mm']:.1f} ({m['clr']['at']}) | {m['floor']['walk_min_mm']:.0f} / {m['floor']['walk_p0p1_mm']:.0f} |")
        P("")
    P("Best facing per position (walk score, step-7 rule; top 3): " + "; ".join(
        f"{fid} " + ", ".join(f"{f[0]}/{f[1]} {s:.3f}" for f, s in best[fid]["ranked"][:3]) for fid in FAMS) + ".")
    P("")
    # decomposition
    P("## Decomposition of S1 -> S2")
    P("")
    P("Path: S1 -> H184 (lower 50 mm at the side-face y 0.640) -> B640 (same nominal lens, belly-outrigger bracket: the corner residual) "
      "-> S2 (move 90 mm inboard at belly height). Points (percentage points) at toe 10 / pitch 60:")
    P("")
    P("| metric | S1 | H184 | B640 | S2 | total S1->S2 | lowering | corner residual | inboard | lowering share |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    names = dict(F_visible="front foot visible", ss_vis_min="worst foot", ss_visible="same-side feet visible", ss_tibpt="lower tibia mean",
                 F_tibpt="lower tibia F", M_tibpt="lower tibia M", R_tibpt="lower tibia R", F_leg_occluded="front foot leg-occluded",
                 leg_near="leg near-invalid px", ss_ring="foot ring", band_own="band own")
    d0 = dec[f"t{COMMON[0]}p{COMMON[1]}"]
    for k, nm in names.items():
        d = d0[k]
        sh = "-" if d["lowering_share"] is None else f"{100 * d['lowering_share']:.0f} %"
        P(f"| {nm} | {pct(d['S1'], 1)} | {pct(d['H184'], 1)} | {pct(d['B640'], 1)} | {pct(d['S2'], 1)} | {100 * d['total']:+.1f} | "
          f"{100 * d['lowering']:+.1f} | {100 * d['corner_residual']:+.1f} | {100 * d['inboard']:+.1f} | {sh} |")
    P("")
    P("Lowering share of the S1 -> S2 change at every common facing (front foot visible / worst foot / lower tibia mean); '-' = total under 1 point:")
    P("")
    P("| facing | total F vis | lowering share | total worst | lowering share | total tibia | lowering share |")
    P("|---|---|---|---|---|---|---|")
    for t, p in FACINGS:
        d = dec[f"t{t}p{p}"]
        cells = []
        for k in ("F_visible", "ss_vis_min", "ss_tibpt"):
            sh = d[k]["lowering_share"]
            cells += [f"{100 * d[k]['total']:+.1f}", "-" if sh is None else f"{100 * sh:.0f} %"]
        P(f"| {t} / {p} | " + " | ".join(cells) + " |")
    db = dec["each_at_best_facing"]
    P("")
    P("Each at its own best facing (S1 " + "/".join(map(str, best["S1"]["best"])) + ", H184 " + "/".join(map(str, best["H184"]["best"]))
      + ", B640 " + "/".join(map(str, best["B640"]["best"])) + ", S2 " + "/".join(map(str, best["S2"]["best"])) + "): " + "; ".join(
        f"{names[k]} {pct(db[k]['S1'], 1)} -> {pct(db[k]['H184'], 1)} -> {pct(db[k]['B640'], 1)} -> {pct(db[k]['S2'], 1)}"
        for k in ("F_visible", "ss_vis_min", "ss_tibpt")) + ".")
    P("")
    # paths
    P("## Along both paths (toe 10 / pitch 60, walk)")
    P("")
    P("| id | front foot vis | worst foot | F leg-occl | lower tibia F / M / R / mean | leg near-inv px | walk clearance mm | box / plate mm | floor min / p0.1 mm | bracket |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for fid in ("S1", "H159", "H184", "H209", "H234", "B640", "B610", "B580", "S2"):
        m = table[(fid,) + COMMON]
        c = m["clr"]
        plate = "-" if c["plate_min_mm"] is None else "%.1f" % c["plate_min_mm"]
        P(f"| {fid} | {pct(m['F_visible'], 1)} | {pct(m['ss_vis_min'], 1)} | {pct(m['F_leg_occluded'], 1)} | {pct(m['F_tibpt'])} / {pct(m['M_tibpt'])} / "
          f"{pct(m['R_tibpt'])} / {pct(m['ss_tibpt'], 1)} | {pct(m['leg_near'], 1)} | {c['walk_min_mm']:.1f} ({c['at']}) | {c['box_min_mm']:.1f} / "
          f"{plate} | {m['floor']['walk_min_mm']:.0f} / {m['floor']['walk_p0p1_mm']:.0f} | "
          f"{c['mount']['plate_len_mm']:.0f} mm plate |")
    P("")
    # occluders
    P("## Who hides S1's front foot and the near tibias (walk frames, toe 10 / pitch 60)")
    P("")
    P("Front foot: share of walk frames classed leg-occluded, and among those the link that hides most of the footpad's potential "
      "pixels (excluding the foot's own tibia, which always shadows part of the pad from above). Lower tibia: outcome of the 7 sample "
      "points per leg (first hit of the shadow ray when a point fails; 'outside FOV / range' = not a candidate).")
    P("")
    for fid in ("S1", "H159", "H184", "H209", "H234", "B640", "S2"):
        o = occ[f"{fid}|t{COMMON[0]}|p{COMMON[1]}"]
        parts = []
        for side in ("hwright", "hwleft"):
            tg = tag("F", side)
            rr = o[f"{side}|{tg}"]
            top = rr["foot_occluder_share_of_occluded_frames"].get("excl_own_tibia", {})
            tops = ", ".join(f"{k} {100 * v:.0f} %" for k, v in list(top.items())[:3])
            parts.append(f"{tg} occluded {100 * rr['leg_occluded_share']:.1f} %" + (f" (by {tops})" if tops else ""))
        P(f"- **{fid}** front foot: " + "; ".join(parts) + ".")
        tparts = []
        for row in ROWS:
            tg = tag(row, "hwright")
            rr = o[f"hwright|{tg}"]
            items = [(k, v) for k, v in rr["tibia_point_outcome"].items() if k != "unoccluded"]
            tparts.append(f"{tg} valid {100 * rr['tibpt_valid']:.0f} %, unoccluded {100 * rr['tibia_point_outcome'].get('unoccluded', 0):.0f} %, "
                          + ", ".join(f"{k} {100 * v:.0f} %" for k, v in items[:3]))
        P(f"  - tibia points (hwright): " + "; ".join(tparts) + ".")
    P("")
    # categories / stance
    P("## Per command category (walk, toe 10 / pitch 60): front foot visible / worst foot / lower tibia mean (%)")
    P("")
    P("| id | " + " | ".join(CATS) + " |")
    P("|---|" + "---|" * len(CATS))
    for fid in FAMS:
        cells = []
        for cat in CATS:
            r_ = next(x for x in rows_cat if x["family"] == fid and (x["toe"], x["pitch"]) == COMMON and x["category"] == cat)
            cells.append(f"{pct(r_['F_visible'])} / {pct(r_['ss_vis_min'])} / {pct(r_['ss_tibpt'])}")
        P(f"| {fid} | " + " | ".join(cells) + " |")
    P("")
    P("## Per stance bin (toe 10 / pitch 60): front foot visible / worst foot / lower tibia mean / leg near-inv px (%)")
    P("")
    P("Walk frames are all in the 1.09 m bin; the stand net (s19 + s19z) covers 0.72 / 1.09 / 1.35 m.")
    P("")
    P("| id | walk 1.09 | stand 0.72 | stand 1.09 | stand 1.35 |")
    P("|---|---|---|---|---|")
    for fid in FAMS:
        cells = []
        for gs, hb in (("walk", 1.09), ("stand", 0.72), ("stand", 1.09), ("stand", 1.35)):
            r_ = [x for x in rows_sb if x["family"] == fid and (x["toe"], x["pitch"]) == COMMON and x["gset"] == gs and x["stance_bin"] == hb]
            cells.append("-" if not r_ else f"{pct(r_[0]['F_visible'])} / {pct(r_[0]['ss_vis_min'])} / {pct(r_[0]['ss_tibpt'])} / {pct(r_[0]['leg_near'], 1)}")
        P(f"| {fid} | " + " | ".join(cells) + " |")
    P("")
    P("## Files")
    P("")
    P("- `results/positions.csv`: every position x facing (walk, all categories), all step-7 pair metrics + clearance + floor;")
    P("- `results/positions_by_category.csv`, `results/positions_by_stance.csv`: common and best facing;")
    P("- `results/decomposition.json`, `results/occluders.json`, `results/anchor_check.json`, `results/clearance.json`, `results/floor_margin.json`.")
    P("- Raw per-frame arrays: `" + str(RAW) + "` (not in the repo).")
    (RES / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
