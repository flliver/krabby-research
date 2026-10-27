"""SEN0581 campaign PLAN step 12 -- the STOP-C read-out of the reconstruction probe (CPU only).

Reads every finished net of a training dir (``nets/<arm>__<res>__s<seed>/test.npz``), turns the held-out samples into
per-EPISODE foot-ring MAE (the mean over the episode's test samples of each sample's mean |error| over its valid ring
points; m), per row and pooled, and applies the STOP-C rule of ``recon_lib.compare`` (PLAN step 12 made concrete per
checklist 13):

* seeds pool per episode: ``m_X(e)`` = mean over X's seeds; paired difference ``d(e) = m_Y(e) - m_X(e)``;
* pooled = ROW-BALANCED (each row weighs equally; flat rows do not dilute), CI = 95 % bootstrap resampling episodes
  within each row; per-row results reported as well;
* X beats Y iff the CI's lower bound is > 0 AND > both nets' seed-to-seed spread (|A_s1 - A_s2| of the same
  statistic) -- the conservative CI bound, not the point estimate;
* a rig is USEFUL iff it beats the zero-depth net (``ZERO``) by that rule on the pooled statistic; if no rig is
  useful the probe is UNINFORMATIVE and the recommendation rests on Phase B.

Also: pairwise rig comparisons (all at 100 x 100), the resolution arm (``<rig>@100`` vs ``<rig>@50``), the secondary
targets (foot rings only / anchor rings only / HAZARD cells only = ring cells more than 5 cm off the reference, on
the samples that have any -- the hole field's pits are ~2 % of all ring cells, so the all-cell MAE is mostly flat
ground), and the "flat prior" reference (predict 0 everywhere).

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B s81_recon_read.py --train train/<name> [--out results]
        [--boot 10000]
Writes ``<out>/recon_read.json`` and ``<out>/summary.md``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recon_lib as RL  # noqa: E402

METRICS = ("ring_mae", "feet_mae", "anchor_mae", "hazard_mae")


def load_nets(train: Path):
    nets = {}
    for d in sorted((train / "nets").iterdir()):
        f = d / "test.npz"
        if not f.exists():
            continue
        arm, res, s = d.name.rsplit("__", 2)
        z = dict(np.load(f, allow_pickle=False))
        nets.setdefault(f"{arm}@{res}", {})[int(s[1:])] = {"z": z, "log": json.loads((d / "log.json").read_text())}
    return nets


def ep_table(z: dict, metric: str) -> dict:
    return RL.per_episode(z[metric], z["row"].astype(str), z["episode"])


def fmt(x, nd=2, scale=100.0):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * scale:.{nd}f}"


def cmp_entry(X, Y, rows, boot):
    pooled = RL.compare(X, Y, n_boot=boot)
    per = {r: RL.compare(X, Y, rows=[r], n_boot=boot) for r in rows}
    return {"pooled": pooled, "per_row": per}


def main():
    ap = argparse.ArgumentParser(description="PLAN step 12 STOP-C read-out of the reconstruction probe.")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    train, out = Path(a.train), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nets = load_nets(train)
    if not nets:
        raise SystemExit(f"no finished nets under {train}/nets")
    tmeta = json.loads((train / "train_meta.json").read_text()) if (train / "train_meta.json").exists() else {}
    rows = sorted({str(r) for arm in nets.values() for n in arm.values() for r in np.unique(n["z"]["row"])})
    tables = {m: {arm: {s: ep_table(n["z"], m) for s, n in seeds.items()} for arm, seeds in nets.items()}
              for m in METRICS}
    zero = "ZERO@100" if "ZERO@100" in nets else None
    shuf = "SHUF@100" if "SHUF@100" in nets else None
    rigs100 = [a_ for a_ in nets if a_.endswith("@100") and a_ not in (zero, shuf)]
    res_pairs = [(a_.replace("@50", "@100"), a_) for a_ in nets if a_.endswith("@50") and a_.replace("@50", "@100") in nets]
    # ---- per (arm, seed): row means and the row-balanced pooled mean; flat prior
    summ = {}
    for arm, seeds in nets.items():
        summ[arm] = {}
        for s, n in seeds.items():
            t = tables["ring_mae"][arm][s]
            keys = sorted(t)
            summ[arm][s] = {"pooled": RL.balanced_mean(t, keys) if keys else None,
                            "per_row": {r: float(np.mean([t[k] for k in keys if k[0] == r])) for r in rows
                                        if any(k[0] == r for k in keys)},
                            "episodes": len(keys), "samples": int(len(n["z"]["row"])),
                            "best_epoch": n["log"].get("best_epoch"), "epochs_run": n["log"].get("epochs_run"),
                            "wall_s": n["log"].get("wall_s"), "n_params": n["log"].get("n_params")}
    any_net = next(iter(next(iter(nets.values())).values()))["z"]
    flat_t = RL.per_episode(any_net["flat_ring_mae"], any_net["row"].astype(str), any_net["episode"])
    fk = sorted(flat_t)
    flat = {"pooled": RL.balanced_mean(flat_t, fk) if fk else None,
            "per_row": {r: float(np.mean([flat_t[k] for k in fk if k[0] == r])) for r in rows if any(k[0] == r for k in fk)}}
    # ---- the rule
    res = {"vs_zero": {}, "vs_shuffled": {}, "pairwise": {}, "resolution": {}, "secondary": {}}
    if shuf:
        for r_ in rigs100:
            res["vs_shuffled"][r_] = cmp_entry(tables["ring_mae"][r_], tables["ring_mae"][shuf], rows, a.boot)
        if zero:
            res["vs_shuffled"]["(control) SHUF vs ZERO"] = cmp_entry(tables["ring_mae"][shuf], tables["ring_mae"][zero],
                                                                     rows, a.boot)
    if zero:
        for r_ in rigs100:
            res["vs_zero"][r_] = cmp_entry(tables["ring_mae"][r_], tables["ring_mae"][zero], rows, a.boot)
            res["secondary"][r_] = {m: RL.compare(tables[m][r_], tables[m][zero], n_boot=a.boot)
                                    for m in ("feet_mae", "anchor_mae", "hazard_mae")}
    for x, y in itertools.combinations(rigs100, 2):
        res["pairwise"][f"{x} vs {y}"] = cmp_entry(tables["ring_mae"][x], tables["ring_mae"][y], rows, a.boot)
    for x, y in res_pairs:
        res["resolution"][f"{x} vs {y}"] = cmp_entry(tables["ring_mae"][x], tables["ring_mae"][y], rows, a.boot)
    useful = [r_ for r_ in rigs100 if zero and res["vs_zero"][r_]["pooled"]["verdict"] == "X"]
    useful_vs_shuffled = [r_ for r_ in rigs100 if shuf and res["vs_shuffled"][r_]["pooled"]["verdict"] == "X"]
    useful_rows = {r_: [r for r in rows if res["vs_zero"][r_]["per_row"][r]["verdict"] == "X"] for r_ in rigs100} if zero else {}
    beaten = {r_: [] for r_ in rigs100}
    for k, v in res["pairwise"].items():
        x, y = k.split(" vs ")
        if v["pooled"]["verdict"] == "X":
            beaten[y].append(x)
        elif v["pooled"]["verdict"] == "Y":
            beaten[x].append(y)
    top = [r_ for r_ in useful if not any(b in useful for b in beaten[r_])]
    winner = [r_ for r_ in useful if all(r_ in beaten[o] for o in rigs100 if o != r_)]
    nseeds = {arm: len(s) for arm, s in nets.items()}
    if not zero:
        verdict = "NO ZERO-DEPTH NET: usefulness cannot be judged"
    elif not useful:
        verdict = "UNINFORMATIVE: no rig beats the zero-depth net by the STOP-C rule; the recommendation rests on Phase B"
    elif len(winner) == 1:
        verdict = f"{winner[0]} is useful and beats every other rig by the STOP-C rule"
    else:
        verdict = (f"useful rigs: {', '.join(useful)}; not separated from each other by the rule: "
                   f"{', '.join(top)}")
    report = {"tool": "s81_recon_read.py", "written_utc": datetime.now(timezone.utc).isoformat(), "train": str(train),
              "rows": rows, "boot": a.boot, "n_seeds": nseeds, "summary": summ, "flat_prior": flat, "rule": res,
              "useful": useful, "useful_vs_shuffled": useful_vs_shuffled if shuf else None,
              "useful_rows": useful_rows, "beaten_by": beaten, "top": top, "winner": winner,
              "verdict": verdict, "train_meta": {k: tmeta.get(k) for k in ("rows", "n_samples", "split_counts",
                                                                           "split_episodes", "rig_cameras", "args")},
              "rule_text": RL.compare.__doc__}
    (out / "recon_read.json").write_text(json.dumps(report, indent=1, default=str))
    # ---- markdown
    L = [f"# SEN0581 reconstruction probe (PLAN steps 11-12): STOP-C read-out", "",
         f"Training dir `{train}`; written {report['written_utc']}. Rows: {', '.join(rows)}. "
         f"Held-out episodes per row: "
         + ", ".join(f"{r} {len({k for k in fk if k[0] == r})}" for r in rows) + ".", "",
         f"**Verdict: {verdict}.**", "",
         "Foot-ring MAE = mean |height error| over the 12 rings x 113 points (6 foot rings + 6 fixed-anchor rings, "
         "0.05 m grid within 0.30 m, heights relative to the median footpad terrain), per held-out episode, in cm. "
         "Pooled = row-balanced (each row weighs equally).", "",
         "## Per net (cm)", "",
         "| arm | seed | pooled | " + " | ".join(rows) + " | episodes | best epoch | wall s |",
         "|---|---|---|" + "---|" * len(rows) + "---|---|---|"]
    for arm in sorted(summ):
        for s in sorted(summ[arm]):
            e = summ[arm][s]
            L.append(f"| {arm} | {s} | {fmt(e['pooled'])} | " + " | ".join(fmt(e["per_row"].get(r)) for r in rows)
                     + f" | {e['episodes']} | {e['best_epoch']} | {fmt(e['wall_s'], 0, 1)} |")
    L.append(f"| flat prior (predict 0) | - | {fmt(flat['pooled'])} | "
             + " | ".join(fmt(flat["per_row"].get(r)) for r in rows) + " | | | |")
    L += ["", "## The rule", "",
          "Per episode, each net's MAE is averaged over its seeds; d = MAE(Y) - MAE(X) (> 0: X better). D = row-balanced "
          "mean of d; CI = 95 % bootstrap (episodes resampled within rows). X beats Y iff CI low > 0 AND CI low > "
          "max(seed spread X, seed spread Y), spread = |pooled MAE seed 1 - seed 2| (conservative: the CI bound, not "
          "the point estimate). Useful = beats ZERO pooled. Values in cm.", ""]

    def table(title, entries):
        L.extend([f"### {title}", "", "| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |",
                  "|---|---|---|---|---|---|---|"])
        for k, v in entries.items():
            for scope, c in [("pooled", v["pooled"])] + [(r, c_) for r, c_ in v["per_row"].items()]:
                if c.get("n_episodes", 0) == 0:
                    continue
                vv = {"X": "**X**", "Y": "**Y**", "none": "none"}.get(c["verdict"], c["verdict"])
                L.append(f"| {k} | {scope} ({c['n_episodes']} ep) | {fmt(c['D'], 3)} | [{fmt(c['ci95'][0], 3)}, "
                         f"{fmt(c['ci95'][1], 3)}] | {fmt(c['spread_X'], 3)} | {fmt(c['spread_Y'], 3)} | {vv} |")
        L.append("")

    if zero:
        table("Rig vs zero-depth (usefulness)", {f"{r_} vs {zero}": v for r_, v in res["vs_zero"].items()})
    if res["vs_shuffled"]:
        table("Rig vs shuffled-image control (optional SHUF arm; not part of the planned rule)",
              {(k if k.startswith("(control)") else f"{k} vs {shuf}"): v for k, v in res["vs_shuffled"].items()})
        L.extend([f"Rigs that also beat SHUF (pooled): {', '.join(useful_vs_shuffled) or 'none'}.", ""])
    if res["pairwise"]:
        table("Rig vs rig (100 x 100)", res["pairwise"])
    if res["resolution"]:
        table("Resolution arm (100 x 100 vs 50 x 50, same net)", res["resolution"])
    if res["secondary"]:
        L += ["### Secondary targets vs zero-depth (pooled)", "", "| rig | target | D | CI95 | verdict |", "|---|---|---|---|---|"]
        for r_, d in res["secondary"].items():
            for m, c in d.items():
                if c.get("n_episodes", 0):
                    L.append(f"| {r_} | {m} | {fmt(c['D'], 3)} | [{fmt(c['ci95'][0], 3)}, {fmt(c['ci95'][1], 3)}] | "
                             f"{c['verdict']} |")
        L.append("")
    few = [arm for arm, n in nseeds.items() if n < 2]
    if few:
        L += [f"**Caveat:** {', '.join(few)} ha{'s' if len(few) == 1 else 've'} fewer than 2 seeds: the seed spread is 0 "
              "there and the rule is not the planned one.", ""]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
