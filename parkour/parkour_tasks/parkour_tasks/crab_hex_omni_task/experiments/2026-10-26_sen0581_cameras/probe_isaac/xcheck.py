"""PLAN step 8 / checklist item 9: the matched cross-check -- the step-7 CPU probe run on the Isaac row's OWN frames.

For a probe run, take its kept samples (p8_data.join), read the joint states / root poses / terrain_z of those exact
(episode, step) frames from the row's raw npz, and cast every step-8 camera with the CPU probe (probe_cpu/caster.py,
crab.usda FK, a flat ground plane at the median foot terrain_z, no actuator capsules) at the CPU nominal setting
(near 0.20, far 1.5, radial, 70 x 60, 100 px). Compare with the Isaac GEOMETRIC variant (g15) of the same samples:

* side cameras (S1-S4, C0s): per same-side foot, visible fraction |Isaac - CPU| <= 0.05 for each of the 3 feet;
* end cameras (E1, E2, C0e): travel-direction ground band (own face, and the leading face of each frame) |diff| <= 0.05.

The GATE applies on flat rows (the suite row; the shakedown row); field / hole / stand rows are reported as
information (their terrain is not the CPU's plane).

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B xcheck.py --run runs/<row> [--max-frames 1200]
        [--procs 30] [--gate|--no-gate] [--out results/xcheck_<row>.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAMP / "probe_cpu"))

import numpy as np  # noqa: E402

import p8_data as D  # noqa: E402
import probe_lib as PL  # noqa: E402

TOL = 0.05
_W = {}


def _init(names):
    import caster as cs
    import cameras as cpu_cams
    allc, _, _ = cpu_cams.build()
    by = {c.name: c for c in allc}
    _W["c"] = cs.Caster([by[n] for n in names], {})
    _W["cs"] = cs


def _work(args):
    k0, fr, jn = args
    c, cs = _W["c"], _W["cs"]
    mi = {n: i for i, n in enumerate(cs.M_NAMES)}
    v = cs.VARIANTS.index((0.20, 1.5, "radial"))
    P = c.model.fk_body(fr["joint_pos"], jn)
    out = []
    for i in range(len(fr["joint_pos"])):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        M, _, _ = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], float(np.median(fr["terrain_z"][i])),
                          clearance=False)
        Mv = M[:, v]
        out.append(dict(cls=np.stack([Mv[:, mi[f"footcls_{t}"]] for t in PL.CPU_TAGS], 1).astype(np.int8),
                        band=np.stack([Mv[:, mi[f"band_{f}"]] for f in PL.FACES], 1).astype(np.float32),
                        tib=np.stack([Mv[:, mi[f"tibpt_{t}"]] for t in PL.CPU_TAGS], 1).astype(np.float32),
                        ring=np.stack([Mv[:, mi[f"ring_{t}"]] for t in PL.CPU_TAGS], 1).astype(np.float32),
                        leg_near=Mv[:, mi["leg_near"]].astype(np.float32)))
    return k0, out


def run(run_dir: Path, max_frames: int, procs: int, gate: bool, seed: int = 8):
    meta, arr, _ = D.load_probe(run_dir / "probe")
    stamp = D.find_stamp(run_dir)
    lab, keep, rep, frames, rm = D.join(arr, stamp)
    cams = meta["cameras"]
    names = [c["cpu_name"] for c in cams]
    jn = rm["joint_names"]
    if isinstance(jn, str):
        import ast
        jn = ast.literal_eval(jn)
    sel = np.flatnonzero(keep)
    rng = np.random.default_rng(seed)
    if len(sel) > max_frames:
        sel = np.sort(rng.choice(sel, size=max_frames, replace=False))
    N = len(sel)
    fr = {k: frames[k][sel] for k in ("joint_pos", "root_pos", "root_quat", "terrain_z")}
    chunk = max(1, min(8, N // max(1, procs)))
    jobs = [(k0, {k: v[k0:k0 + chunk] for k, v in fr.items()}, jn) for k0 in range(0, N, chunk)]
    res = [None] * N
    t0 = time.time()
    with get_context("fork").Pool(min(procs, len(jobs)), initializer=_init, initargs=(names,)) as pool:
        for k0, out in pool.imap_unordered(_work, jobs):
            for j, o in enumerate(out):
                res[k0 + j] = o
    cpu_s = time.time() - t0
    cpu = {k: np.stack([r[k] for r in res]) for k in res[0]}               # (N, C, ...)
    gi = PL.VARIANTS.index("g15")
    isa_cls = arr["cls"][sel][:, :, 0].astype(int)                        # (N, C, 6) g15
    isa_band = arr["band"][sel][:, :, gi].astype(np.float64)              # (N, C, 4)
    isa_tib = arr["tib"][sel][:, :, 0].astype(np.float64) / PL.N_TIB
    isa_ring = arr["ring"][sel][:, :, gi].astype(np.float64)
    isa_legnear = arr["px"][sel][:, :, 0, PL.PX.index("leg_near")].astype(np.float64)
    w, has = PL.lead_weights(lab["ux"][sel], lab["uy"][sel])
    per = {}
    for ci, c in enumerate(cams):
        r = {"kind": c["kind"], "mount": c["mount"], "side": c["side"], "role": c["role"], "frames": N}
        cc, ic = cpu["cls"][:, ci].astype(int), isa_cls[:, ci]
        if c["kind"] == "side":
            feet = []
            for t in PL.SS_TAGS[c["side"]]:
                l = PL.CPU_TAGS.index(t)
                vc, vi = float((cc[:, l] == 0).mean()), float((ic[:, l] == 0).mean())
                feet.append({"foot": t, "cpu": vc, "isaac": vi, "diff": vi - vc,
                             "occl_cpu": float(np.isin(cc[:, l], (3, 4)).mean()),
                             "occl_isaac": float(np.isin(ic[:, l], (3, 4)).mean()),
                             "frame_agree": float((cc[:, l] == np.where(ic[:, l] == 6, 5, ic[:, l])).mean())})
            r["feet"] = feet
            r["pass"] = bool(all(abs(f["diff"]) <= TOL for f in feet))
            ls = [PL.CPU_TAGS.index(t) for t in PL.SS_TAGS[c["side"]]]
            r["tib_cpu"], r["tib_isaac"] = float(cpu["tib"][:, ci][:, ls].mean()), float(isa_tib[:, ci][:, ls].mean())
            r["ring_cpu"], r["ring_isaac"] = float(cpu["ring"][:, ci][:, ls].mean()), float(isa_ring[:, ci][:, ls].mean())
        else:
            fo = PL.FACES.index(PL.OWN_FACE[c["side"]])
            own_c, own_i = float(cpu["band"][:, ci, fo].mean()), float(isa_band[:, ci, fo].mean())
            lead_c = float((cpu["band"][:, ci] * w).sum(1).mean())
            lead_i = float((isa_band[:, ci] * w).sum(1).mean())
            r.update(band_own_cpu=own_c, band_own_isaac=own_i, band_own_diff=own_i - own_c, band_lead_cpu=lead_c,
                     band_lead_isaac=lead_i, band_lead_diff=lead_i - lead_c)
            r["pass"] = bool(abs(own_i - own_c) <= TOL and abs(lead_i - lead_c) <= TOL)
        r["leg_near_px_cpu"] = float(cpu["leg_near"][:, ci].mean())
        r["leg_near_px_isaac"] = float(isa_legnear[:, ci].mean())
        per[c["name"]] = r
    out = {"run": str(run_dir), "stamp": str(stamp), "scenario": rm.get("scenario_id"), "frames": N,
           "join": rep, "gate_applies": gate, "tol": TOL, "cpu_seconds": cpu_s,
           "cpu_setting": "near 0.20 m, far 1.5 m, radial, 70x60, 100 px; flat plane at the median foot terrain_z; "
                          "no actuator capsules",
           "isaac_setting": "g15: the same geometric setting on the Isaac terrain and the 26 link meshes",
           "per_camera": per,
           "pass_all": bool(all(r["pass"] for r in per.values())),
           "n_fail": int(sum(not r["pass"] for r in per.values()))}
    return out


def table(x: dict) -> str:
    L = [f"Cross-check `{x['scenario']}` ({x['frames']} frames; gate {'APPLIES' if x['gate_applies'] else 'information only'}; "
         f"tol {x['tol']}): {'PASS' if x['pass_all'] else 'FAIL'} ({x['n_fail']} camera(s) outside)", "",
         "| camera | kind | CPU | Isaac (g15) | diff | pass |", "|---|---|---|---|---|---|"]
    for n, r in x["per_camera"].items():
        if r["kind"] == "side":
            cpu = " / ".join(f"{f['foot']} {100 * f['cpu']:.0f}" for f in r["feet"])
            isa = " / ".join(f"{f['foot']} {100 * f['isaac']:.0f}" for f in r["feet"])
            dif = " / ".join(f"{100 * f['diff']:+.1f}" for f in r["feet"])
            L.append(f"| {n} | side: foot visible % | {cpu} | {isa} | {dif} | {'yes' if r['pass'] else 'NO'} |")
        else:
            L.append(f"| {n} | end: band own / lead % | {100 * r['band_own_cpu']:.0f} / {100 * r['band_lead_cpu']:.0f} | "
                     f"{100 * r['band_own_isaac']:.0f} / {100 * r['band_lead_isaac']:.0f} | "
                     f"{100 * r['band_own_diff']:+.1f} / {100 * r['band_lead_diff']:+.1f} | {'yes' if r['pass'] else 'NO'} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-frames", type=int, default=1200)
    ap.add_argument("--procs", type=int, default=30)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gate", dest="gate", action="store_true", default=None)
    g.add_argument("--no-gate", dest="gate", action="store_false")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_dir = Path(a.run).resolve()
    gate = a.gate
    if gate is None:
        st = D.find_stamp(run_dir)
        sc = json.loads((st / "run_meta.json").read_text()).get("scenario_id", "")
        gate = sc in ("suite__omni", "s81shake__omni")
    x = run(run_dir, a.max_frames, a.procs, gate)
    out = Path(a.out) if a.out else HERE / "results" / f"xcheck_{run_dir.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(x, indent=1))
    print(table(x))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
