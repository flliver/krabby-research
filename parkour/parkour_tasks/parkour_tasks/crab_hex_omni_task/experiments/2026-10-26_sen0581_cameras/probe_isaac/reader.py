"""PLAN step 8 reader (CPU): aggregate every finished probe row into results/<row>.json and results/summary.md.

Per row x camera (and rig) x command category (all, the seven CPU categories, "translating" = fwd / back / side /
diag / move_turn; stand-net rows also x stance bin): frame-weighted means over the kept samples with EPISODE-
bootstrap 95 % CIs (1000 multinomial resamples of the row's episodes; a per-foot minimum is taken inside each
resample). Every metric is reported GEOMETRIC (g15 / g20 / g25: near 0.20, far 1.5 / 2.0 / 2.5, radial, no noise --
the CPU nominal setting) and SENSOR ON (s15 / s20 / s25: the D4 stack with per-episode draws; D3 timing omitted).

Definitions are probe_cpu's (probe_lib.py; tests/test_probe_lib.py proves the per-frame identity):
* side cameras: same-side feet (hwright FR / MR / RR, hwleft FL / ML / RL): visible (>= 2 px whose first hit is that
  footpad at valid depth), occluded (leg + body), near-invalid, terrain-occluded (Isaac only), lower tibia (7 points
  over the distal 0.30 m), foot ring (ground within 0.30 m of each foot);
* every camera: travel-direction band of its own face and of the leading face (``aggregate.lead_weights``; frames
  without translation take the 4-face surround mean), pixel shares (near-invalid = any first hit closer than the
  near gate; leg near-invalid as the CPU's ``leg_near``);
* rigs: a foot / tibia point / ground point counts when ANY of the rig's 4 cameras has it; layout of the CPU rig
  table: all-6-feet visible % (worst foot) / lower tibia % / leading-face band % / foot ring %.

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B reader.py [--runs runs] [--rows suite field_hard ...]
        [--xcheck] [--reps 1000]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p8_data as D  # noqa: E402
import probe_lib as PL  # noqa: E402

CATS = ("stand", "fwd", "back", "side", "diag", "turn", "move_turn")
TRANS = ("fwd", "back", "side", "diag", "move_turn")
STAND_ROWS = ("hwalkstop", "hraise")
FLAT_ROWS = ("suite", "shake")
HOLE_ROWS = ("holes",)
HOLE_RULE = "median episode length >= 0.5 of the planned schedule (else the row is reported but not counted)"
KV = ("g15", "s15")


# ============================================================================================ per-sample columns
def columns(meta, arr, lab, rows):
    cams, rig_names = meta["cameras"], list(meta["rigs"])
    w, has = PL.lead_weights(lab["ux"][rows], lab["uy"][rows])
    cols = {}
    cls_all = arr["cls"][rows].astype(np.int16)
    tib_all = arr["tib"][rows].astype(np.float32) / PL.N_TIB
    ring_all = arr["ring"][rows].astype(np.float32)
    band_all = arr["band"][rows].astype(np.float32)
    px_all = arr["px"][rows].astype(np.float32)
    for ci, c in enumerate(cams):
        n = c["name"]
        for k, kn in enumerate(KV):
            vi = PL.VARIANTS.index(kn)
            for p in ("near_any", "leg_near", "valid", "leg_valid", "ground_valid"):
                cols[f"{n}|px_{p}|{kn}"] = px_all[:, ci, k, PL.PX.index(p)]
            if c["kind"] != "side":
                continue
            cls = cls_all[:, ci, k]
            ss = [PL.CPU_TAGS.index(t) for t in PL.SS_TAGS[c["side"]]]
            for t, l in zip(PL.SS_TAGS[c["side"]], ss):
                cols[f"{n}|vis_{t}|{kn}"] = (cls[:, l] == 0).astype(np.float32)
            cs = cls[:, ss]
            cols[f"{n}|ss_vis|{kn}"] = (cs == 0).mean(1)
            cols[f"{n}|ss_occ|{kn}"] = np.isin(cs, (3, 4)).mean(1)
            cols[f"{n}|ss_near|{kn}"] = (cs == 1).mean(1)
            cols[f"{n}|ss_tocc|{kn}"] = (cs == 6).mean(1)
            cols[f"{n}|ss_beyond|{kn}"] = (cs == 2).mean(1)
            cols[f"{n}|ss_tib|{kn}"] = tib_all[:, ci, k][:, ss].mean(1)
            cols[f"{n}|ss_ring|{kn}"] = ring_all[:, ci, vi][:, ss].mean(1)
        fo = PL.FACES.index(PL.OWN_FACE[c["side"]])
        for vi, vn in enumerate(PL.VARIANTS):
            b = band_all[:, ci, vi]
            cols[f"{n}|band_own|{vn}"] = b[:, fo]
            cols[f"{n}|band_lead|{vn}"] = (b * w).sum(1)
    rfoot = arr["rfoot"][rows]
    rtib = arr["rtib"][rows].astype(np.float32) / PL.N_TIB
    rband = arr["rband"][rows].astype(np.float32)
    rring = arr["rring"][rows].astype(np.float32)
    for ri, rn in enumerate(rig_names):
        for k, kn in enumerate(KV):
            fv = rfoot[:, ri, k].astype(np.float32)
            for l, t in enumerate(PL.CPU_TAGS):
                cols[f"{rn}|vis_{t}|{kn}"] = fv[:, l]
            cols[f"{rn}|feet_vis|{kn}"] = fv.mean(1)
            cols[f"{rn}|feet_all6|{kn}"] = fv.min(1)
            cols[f"{rn}|tib|{kn}"] = rtib[:, ri, k].mean(1)
        for vi, vn in enumerate(PL.VARIANTS):
            b = rband[:, ri, vi]
            cols[f"{rn}|band_lead|{vn}"] = (b * w).sum(1)
            cols[f"{rn}|band_surround|{vn}"] = b.mean(1)
            cols[f"{rn}|ring|{vn}"] = rring[:, ri, vi].mean(1)
    return cols


def derived_mins(names):
    """(target name, [source columns]) for the per-foot minima: a side camera's worst same-side foot and a rig's
    worst foot, per variant."""
    out = []
    pre = {}
    for n in names:
        a, m, kn = n.rsplit("|", 2)
        if m.startswith("vis_"):
            pre.setdefault((a, kn), []).append(n)
    for (a, kn), src in pre.items():
        out.append((f"{a}|min_foot|{kn}", src))
    return out


def bootstrap(cols, episode, mask, reps, rng):
    names = list(cols)
    ep = episode[mask]
    ue, inv = np.unique(ep, return_inverse=True)
    E = len(ue)
    X = np.stack([np.asarray(cols[n], np.float64)[mask] for n in names], 1)
    S = np.zeros((E, len(names)))
    np.add.at(S, inv, X)
    N = np.bincount(inv, minlength=E).astype(np.float64)
    point = S.sum(0) / N.sum()
    Wm = rng.multinomial(E, np.full(E, 1.0 / E), size=reps).astype(np.float64)
    R = (Wm @ S) / np.maximum(Wm @ N, 1e-12)[:, None]
    res = {}
    for j, n in enumerate(names):
        lo, hi = np.percentile(R[:, j], [2.5, 97.5])
        res[n] = [float(point[j]), float(lo), float(hi)]
    ix = {n: j for j, n in enumerate(names)}
    for tgt, src in derived_mins(names):
        jj = [ix[s] for s in src]
        pm = float(point[jj].min())
        rm = R[:, jj].min(1)
        lo, hi = np.percentile(rm, [2.5, 97.5])
        res[tgt] = [pm, float(lo), float(hi)]
    return {"n": int(mask.sum()), "episodes": int(E), "metrics": res}


# ============================================================================================ one row
def read_row(run_dir: Path, reps: int, seed: int = 81):
    meta, arr, draws = D.load_probe(run_dir / "probe")
    stamp = D.find_stamp(run_dir)
    if stamp is None:
        raise RuntimeError(f"{run_dir}: no stamp")
    lab, keep, rep, frames, rm = D.join(arr, stamp)
    rows = np.flatnonzero(keep)
    cols = columns(meta, arr, lab, rows)
    cat, sbin, ep = lab["cat"][rows], lab["sbin"][rows], lab["episode"][rows]
    rng = np.random.default_rng(seed)
    buckets = {"all": np.ones(len(rows), bool)}
    for i, cn in enumerate(CATS):
        buckets[cn] = cat == i
    buckets["translating"] = np.isin(cat, [CATS.index(c) for c in TRANS])
    name = run_dir.name
    if name in STAND_ROWS or name.startswith("shake_stand"):
        for b in range(3):
            buckets[f"sbin{b}"] = sbin == b
    out_b = {}
    for bn, m in buckets.items():
        if m.sum() == 0:
            continue
        out_b[bn] = bootstrap(cols, ep, m, reps, rng)
    el = D.episode_lengths(rm)
    res = {"row": name, "run_dir": str(run_dir), "stamp": str(stamp), "scenario": rm.get("scenario_id"),
           "task": rm.get("task"), "num_envs": rm.get("num_envs"), "join": rep, "episode_lengths": el,
           "probe": {k: meta.get(k) for k in ("opts", "timing", "race_isaaclab_vs_deterministic", "selfcheck", "usd",
                                              "notes", "d3_timing", "num_envs", "waves", "env_seed")},
           "cameras": meta["cameras"], "rigs": meta["rigs"], "stance_bins": list(D.cpu_data.STANCE_BINS),
           "buckets": out_b}
    if name in HOLE_ROWS:
        res["hole_row_counts"] = bool(el["median_frac"] >= 0.5)
        res["hole_rule"] = HOLE_RULE
    return res


# ============================================================================================ summary.md
def pct(x):
    return "-" if x is None else f"{100 * x:.0f}"


def ci(m):
    return "-" if m is None else f"{100 * m[0]:.0f} [{100 * m[1]:.0f}, {100 * m[2]:.0f}]"


def g(b, key):
    return b["metrics"].get(key)


def row_md(r, xc):
    L = []
    rn = r["row"]
    L.append(f"## Row `{rn}` ({r['scenario']}, {r['task']})")
    L.append("")
    j, el, pr = r["join"], r["episode_lengths"], r["probe"]
    L.append(f"- Stamp `{r['stamp']}`; probe opts cadence {pr['opts']['cadence']}, env stride "
             f"{pr['opts']['env_stride']}, skip {pr['opts']['skip_start']}; samples {j['samples']}, kept {j['kept']} "
             f"(invalid step {j['invalid_step']}, cat < 0 {j['cat_neg']}), episodes {j['episodes']}; alignment "
             f"mismatches (probe joint_pos vs raw npz) {j['align_mismatch']}.")
    L.append(f"- Episode lengths: median {el['median_frac']:.2f} / p10 {el['p10_frac']:.2f} of the planned "
             f"{el['planned']:.0f} steps; reasons {el['reasons']}.")
    if "hole_row_counts" in r:
        L.append(f"- Checklist 12 (hole row): {'COUNTS as a data row' if r['hole_row_counts'] else 'does NOT count'} "
                 f"({r['hole_rule']}).")
    tm = pr.get("timing") or {}
    if tm:
        L.append(f"- Probe GPU cost: {tm.get('ms_mean', 0):.0f} ms per sampled step at {tm.get('envs_mean', 0):.0f} "
                 f"envs (cast {tm.get('cast_ms_mean', 0):.0f} / points {tm.get('points_ms_mean', 0):.0f} / "
                 f"pixels {tm.get('pixels_ms_mean', 0):.0f} ms){'; fit ' + str(tm['fit_ms']) if 'fit_ms' in tm else ''}.")
    race = pr.get("race_isaaclab_vs_deterministic") or {}
    if race:
        mm = sum(v["id_mismatch"] for v in race.values())
        hh = sum(v["px_hit"] for v in race.values())
        tie = sum(v.get("tie", 0) for v in race.values())
        rc_ = sum(v.get("race", 0) for v in race.values())
        pad = sum(v.get("pad_involved", 0) for v in race.values())
        worst = max(race.items(), key=lambda kv: kv[1]["id_mismatch"] / max(1, kv[1]["px_hit"]))
        L.append(f"- IsaacLab first-hit mesh ids vs the deterministic cast ({len(race)} cameras): {mm} / {hh} hit "
                 f"pixels differ ({100 * mm / max(1, hh):.2f} %; worst {worst[0]} "
                 f"{100 * worst[1]['id_mismatch'] / max(1, worst[1]['px_hit']):.2f} %): {tie} ties (IsaacLab's mesh is "
                 f"also hit at the minimum distance: coincident hinge surfaces) and {rc_} RACES (IsaacLab's mesh lies "
                 f"farther along the ray); {pad} involve a footpad; max |depth diff| "
                 f"{max(v['max_abs_dd'] for v in race.values()):.2e} m.")
    if pr.get("selfcheck"):
        L.append(f"- Self-check: {pr['selfcheck']}.")
    L.append("")
    b = r["buckets"].get("all")
    if b is None:
        return "\n".join(L)
    cams = r["cameras"]
    L.append("### Side cameras (all categories): same-side feet")
    L.append("")
    L.append("Each cell: visible % [95 % CI] (worst foot %) / occluded % / near-invalid % / lower tibia % / foot ring % "
             "/ near-invalid px % (leg).")
    L.append("")
    L.append("| camera | role | GEOMETRIC (g15) | SENSOR ON (s15) |")
    L.append("|---|---|---|---|")
    for c in cams:
        if c["kind"] != "side":
            continue
        n = c["name"]
        cells = []
        for kn in KV:
            cells.append(f"{ci(g(b, f'{n}|ss_vis|{kn}'))} ({pct((g(b, f'{n}|min_foot|{kn}') or [None])[0])}) / "
                         f"{pct(g(b, f'{n}|ss_occ|{kn}')[0])} / {pct(g(b, f'{n}|ss_near|{kn}')[0])} / "
                         f"{pct(g(b, f'{n}|ss_tib|{kn}')[0])} / {pct(g(b, f'{n}|ss_ring|{kn}')[0])} / "
                         f"{100 * g(b, f'{n}|px_near_any|{kn}')[0]:.1f} ({100 * g(b, f'{n}|px_leg_near|{kn}')[0]:.1f})")
        L.append(f"| {n} | {c['role']} | {cells[0]} | {cells[1]} |")
    L.append("")
    bt = r["buckets"].get("translating")
    L.append("### End cameras: travel-direction band (translating frames; own face over all frames)")
    L.append("")
    L.append("| camera | role | lead g15 / g20 / g25 | lead s15 / s20 / s25 | own face g15 / s15 (all frames) |")
    L.append("|---|---|---|---|---|")
    for c in cams:
        if c["kind"] != "end":
            continue
        n = c["name"]
        lead_g = " / ".join(ci(g(bt, f"{n}|band_lead|{v}")) if bt else "-" for v in ("g15", "g20", "g25"))
        lead_s = " / ".join(ci(g(bt, f"{n}|band_lead|{v}")) if bt else "-" for v in ("s15", "s20", "s25"))
        L.append(f"| {n} | {c['role']} | {lead_g} | {lead_s} | {pct(g(b, f'{n}|band_own|g15')[0])} / "
                 f"{pct(g(b, f'{n}|band_own|s15')[0])} |")
    L.append("")
    for kn, title in (("g15", "GEOMETRIC (g15)"), ("s15", "SENSOR ON (s15)")):
        L.append(f"### Rigs, {title}: all-6-feet visible % (worst foot) / lower tibia % / leading-face band % / foot ring %")
        L.append("")
        cats = ["all"] + [c for c in CATS if c in r["buckets"]]
        L.append("| rig | " + " | ".join(cats) + " |")
        L.append("|---|" + "---|" * len(cats))
        for rg in r["rigs"]:
            cells = []
            for cn in cats:
                bb = r["buckets"][cn]
                band = g(bb, f"{rg}|band_surround|{kn}") if cn in ("stand", "turn") else g(bb, f"{rg}|band_lead|{kn}")
                cells.append(f"{pct(g(bb, f'{rg}|feet_vis|{kn}')[0])} ({pct(g(bb, f'{rg}|min_foot|{kn}')[0])}) / "
                             f"{pct(g(bb, f'{rg}|tib|{kn}')[0])} / {pct(band[0])} / {pct(g(bb, f'{rg}|ring|{kn}')[0])}")
            L.append(f"| {rg} | " + " | ".join(cells) + " |")
        L.append("")
    if bt:
        L.append("### Rig travel-direction band by far limit (translating frames), mean [95 % CI]")
        L.append("")
        L.append("| rig | g15 | g20 | g25 | s15 | s20 | s25 |")
        L.append("|---|---|---|---|---|---|---|")
        for rg in r["rigs"]:
            L.append(f"| {rg} | " + " | ".join(ci(g(bt, f"{rg}|band_lead|{v}")) for v in PL.VARIANTS) + " |")
        L.append("")
    sb = [k for k in r["buckets"] if k.startswith("sbin")]
    if sb:
        L.append("### Rigs by stance-height bin (stand-net row), SENSOR ON / GEOMETRIC: feet % (worst) / tibia % / "
                 "surround band % / ring %")
        L.append("")
        L.append("| rig | " + " | ".join(f"H {r['stance_bins'][int(k[-1])]} (n {r['buckets'][k]['n']})" for k in sb) + " |")
        L.append("|---|" + "---|" * len(sb))
        for rg in r["rigs"]:
            cells = []
            for k in sb:
                bb = r["buckets"][k]
                cells.append(" ; ".join(
                    f"{pct(g(bb, f'{rg}|feet_vis|{kn}')[0])} ({pct(g(bb, f'{rg}|min_foot|{kn}')[0])}) / "
                    f"{pct(g(bb, f'{rg}|tib|{kn}')[0])} / {pct(g(bb, f'{rg}|band_surround|{kn}')[0])} / "
                    f"{pct(g(bb, f'{rg}|ring|{kn}')[0])}" for kn in ("s15", "g15")))
            L.append(f"| {rg} | " + " | ".join(cells) + " |")
        L.append("")
    if xc is not None:
        import xcheck as X
        L.append("### " + X.table(xc).replace("\n", "\n", 1))
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--rows", nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--xcheck", action="store_true", help="run xcheck.py on each row first (CPU)")
    ap.add_argument("--xcheck-frames", type=int, default=1200)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.rows or sorted(p.name for p in runs.iterdir() if (p / "probe" / "probe_meta.json").exists())
    parts = ["# Step 8: Isaac candidate-camera probe (SEN0581 campaign)", "",
             "Generated by `probe_isaac/reader.py` from `s81_probe8.py` runs. Definitions are the step-7 CPU probe's "
             "(`probe_lib.py`, proven per frame by `tests/test_probe_lib.py`). GEOMETRIC = near 0.20 m, far 1.5 / 2.0 / "
             "2.5 m, radial, no noise (the CPU nominal setting); SENSOR ON = the cameras_s81.yaml D4 stack "
             "(`omni_s81_math.sensor_model`, per-episode draws, grazing from the hit normals); D3 timing (capture "
             "clock, latency, drops) is omitted for these visibility statistics. CIs: episode bootstrap, 1000 resamples.",
             ""]
    summary = {}
    for nm in names:
        rd = runs / nm
        try:
            xc = None
            if a.xcheck:
                subprocess.run([sys.executable, "-B", str(HERE / "xcheck.py"), "--run", str(rd), "--max-frames",
                                str(a.xcheck_frames), "--out", str(out / f"xcheck_{nm}.json")], check=True)
            xp = out / f"xcheck_{nm}.json"
            if xp.exists():
                xc = json.loads(xp.read_text())
            r = read_row(rd, a.reps)
            (out / f"{nm}.json").write_text(json.dumps(r, indent=0))
            parts.append(row_md(r, xc))
            summary[nm] = {"scenario": r["scenario"], "kept": r["join"]["kept"], "episodes": r["join"]["episodes"],
                           "align_mismatch": r["join"]["align_mismatch"],
                           "xcheck_pass": None if xc is None else xc["pass_all"],
                           "xcheck_gate": None if xc is None else xc["gate_applies"],
                           "hole_row_counts": r.get("hole_row_counts")}
            print(f"[reader] {nm}: {summary[nm]}", flush=True)
        except Exception as e:  # noqa: BLE001  (one bad row never hides the others)
            parts.append(f"## Row `{nm}`: NOT READ ({type(e).__name__}: {e})\n")
            summary[nm] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[reader] {nm}: ERROR {e}", flush=True)
    (out / "summary.md").write_text("\n".join(parts) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[reader] wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
