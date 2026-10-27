"""Markdown tables (results/tables.md) from analyze.py's CSVs; summary.md quotes them.

  python -B make_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CLS = ("visible", "not_in_view", "near_invalid", "beyond_far", "occl_other_leg", "occl_own_upper", "occl_body", "no_hit")
ORDER = ["S0", "S1", "S2", "S3", "S4", "C0s", "E1", "E2", "C0e"]


def rd(name):
    return list(csv.DictReader(open(RES / name)))


def p(x):
    return f"{100 * float(x):.1f}"


def fmr(r):
    return f"{p(r['F'])} / {p(r['M'])} / {p(r['R'])}"


def main():
    pairs = rd("pairs.csv")
    rigs = rd("rigs.csv")
    fails = rd("failures_own_rule.csv")
    an = json.loads((RES / "anchor_check.json").read_text())
    L = []
    P = L.append

    def pidx(gs, cat, sb):
        d = {}
        for r in pairs:
            if (r["gset"], r["category"], r["stance_bin"]) == (gs, cat, sb):
                d.setdefault((r["mount"], r["toe"], r["pitch"], r["nominal"]), {})[r["rule"]] = r
        return dict(sorted(d.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][3] != "True", float(kv[0][1]), float(kv[0][2]))))

    def ridx(gs, cat, sb):
        d = {}
        for r in rigs:
            if (r["gset"], r["category"], r["stance_bin"]) == (gs, cat, sb):
                d.setdefault(r["rig"], {})[r["rule"]] = r
        return d

    P("## Anchor check")
    P("")
    pf, pr, sc, rc = an["per_frame_cameras"], an["per_frame_rigs"], an["singles_csv"], an["rigs_csv"]
    P(f"- Per frame, per camera: {pf['entries']:,} strict tibia values ({pf['cameras']} cameras x {pf['frames']} frames x 6 legs) "
      f"vs step 7's saved `M.f16` (nominal variant): **{pf['differ']} differ**.")
    P(f"- Per frame, per rig: {pr['rigs']} rigs x {pr['entries_per_rig']:,} values vs step 7's `RIG.f16` (pass-1 `raw/`, pass-2 `raw2/`): "
      f"**{sum(pr['differ'].values())} differ**.")
    P(f"- `results/singles_nominal_variant.csv` (per-leg `*_tibpt`, `ss_tibpt`, `n`) for the 48 cameras, step-7 aggregation arithmetic: "
      f"{sc['values_compared']:,} values, **{sc['mismatches']} mismatches** (max |diff| {sc['max_abs_diff']}).")
    P(f"- `results/rigs.csv` (`*_tib`, `tib_mean`, nominal variant, R_ / C0 / R* rigs): {rc['values_compared']:,} values, "
      f"**{rc['mismatches']} mismatches** (max |diff| {rc['max_abs_diff']}).")
    P(f"- **PASS = {an['PASS']}** (exact).")
    P("")
    for title, sel in (("walk envelope (tstar + c28000), all commands", ("walk", "all", "all")),
                       ("stand net (s19 + s19z), all", ("stand", "all", "all"))):
        P(f"## Per mount, {title}: lower tibia % F / M / R and mean")
        P("")
        P("Pair mean over each camera's 3 same-side legs (ends: both legs of the row, both cameras). NOM = nominal angle, top = "
          "step-7 top angles in the step-8 set.")
        P("")
        P("| mount | toe / pitch | | strict F / M / R | strict mean | own-tibia F / M / R | own-tibia mean | change |")
        P("|---|---|---|---|---|---|---|---|")
        n = None
        for k, d in pidx(*sel).items():
            s, o = d["strict"], d["own"]
            n = s["n"]
            P(f"| {k[0]} | {float(k[1]):g} / {float(k[2]):g} | {'NOM' if k[3] == 'True' else 'top'} | {fmr(s)} | {p(s['mean'])} | "
              f"{fmr(o)} | **{p(o['mean'])}** | {100 * (float(o['mean']) - float(s['mean'])):+.1f} |")
        P("")
        P(f"n = {n} frames.")
        P("")
    P("## Per stance bin (stand-net frames; 0.72 m and 1.35 m come from s19 only): lower tibia mean %, strict -> own-tibia")
    P("")
    bins = ("0.72", "1.09", "1.35")
    ns = [next(r["n"] for r in pairs if (r["gset"], r["category"], r["stance_bin"]) == ("stand", "all", b)) for b in bins]
    P("| mount | toe / pitch | | " + " | ".join(f"{b} m (n {n_}) strict" for b, n_ in zip(bins, ns)) + " | "
      + " | ".join(f"{b} m own-tibia (F / M / R)" for b in bins) + " |")
    P("|---|---|---|" + "---|" * 6)
    tabs = {b: pidx("stand", "all", b) for b in bins}
    for k in tabs["1.09"]:
        if k[0] in ("E1", "E2", "C0e"):
            continue
        cells_s = [p(tabs[b][k]["strict"]["mean"]) for b in bins]
        cells_o = [f"**{p(tabs[b][k]['own']['mean'])}** ({fmr(tabs[b][k]['own'])})" for b in bins]
        P(f"| {k[0]} | {float(k[1]):g} / {float(k[2]):g} | {'NOM' if k[3] == 'True' else 'top'} | " + " | ".join(cells_s) + " | "
          + " | ".join(cells_o) + " |")
    P("")
    P("E1 / E2 / C0e: 0 % in every bin on both rules (the lower tibias are never in an end camera's field of view).")
    P("")
    P("## Rigs: lower tibia mean %, strict -> own-tibia (union over the rig's 4 cameras)")
    P("")
    cats = ("stand", "fwd", "back", "side", "diag", "turn", "move_turn")
    hdr = ["walk all"] + [f"walk {c}" for c in cats] + [f"stand {b} m" for b in bins]
    sels = [("walk", "all", "all")] + [("walk", c, "all") for c in cats] + [("stand", "all", b) for b in bins]
    ns = [next(r["n"] for r in rigs if (r["gset"], r["category"], r["stance_bin"]) == s) for s in sels]
    P("| rig | " + " | ".join(f"{h} (n {n_})" for h, n_ in zip(hdr, ns)) + " |")
    P("|---|" + "---|" * len(hdr))
    R = [ridx(*s) for s in sels]
    for rn in R[0]:
        P(f"| {rn} | " + " | ".join(f"{p(r[rn]['strict']['mean'])} -> **{p(r[rn]['own']['mean'])}**" for r in R) + " |")
    P("")
    P("Per row (walk all), own-tibia F / M / R: " + "; ".join(f"{rn} {fmr(R[0][rn]['own'])}" for rn in R[0]) + ".")
    P("")
    P("## Own-tibia failures: what is left (share of all point samples, %)")
    P("")
    P("Per point, in priority order: not in view; near-invalid (< 0.20 m); beyond far (> 1.5 m); first hit another leg's "
      "link / the own leg's hip or femur / the body; no hit. Pairs = the same-side legs of the mirror pair.")
    P("")
    units = ["S0 t20 p70", "S1 t20 p70", "S1 t10 p60", "S2 t20 p60", "S2 t10 p50", "S2 t10 p60", "S3 t0 p60", "S3 t0 p50",
             "S4 t0 p60", "S4 t0 p50", "C0s t0 p54", "E1 t0 p60", "E2 t0 p60", "C0e t0 p55"]
    for title, sel in (("walk envelope", ("walk", "all", "all")), ("stand net 0.72 m", ("stand", "all", "0.72")),
                       ("stand net 1.35 m", ("stand", "all", "1.35"))):
        P(f"### {title}")
        P("")
        P("| unit | row | visible | not in view | near-inv | beyond far | other leg | own hip/femur | body | no hit | top occluding links |")
        P("|---|---|" + "---|" * 9)
        for u in units:
            for r in fails:
                if r["unit"] == u and (r["gset"], r["category"], r["stance_bin"]) == sel:
                    P(f"| {u} | {r['row']} | " + " | ".join(p(r[c]) for c in CLS) + f" | {r['top_occluders'] or '-'} |")
        P("")
    dep = json.loads((RES / "own_hit_depth.json").read_text())
    a = dep["_all"]
    P("## How far before the point the accepted own-tibia hits are")
    P("")
    P(f"Points the own-tibia rule accepts and the strict rule rejects (walk + stand, all 48 cameras, n = {a['n']:,}): the first hit "
      f"on the own tibia / footpad lies {100 * a['p50_m']:.1f} cm (median), {100 * a['p90_m']:.1f} cm (p90), {100 * a['p99_m']:.1f} cm (p99), "
      f"{100 * a['max_m']:.1f} cm (max) before the axis point; {100 * a['share_le_8cm']:.3f} % within 8 cm. Per pair (walk): "
      + "; ".join(f"{k} median {100 * v['p50_m']:.1f} / max {100 * v['max_m']:.1f} cm" for k, v in dep.items() if k != "_all") + ".")
    P("")
    (RES / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
