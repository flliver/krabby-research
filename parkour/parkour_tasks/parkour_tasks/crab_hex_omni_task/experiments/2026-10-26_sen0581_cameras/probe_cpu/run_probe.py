"""Step-7 CPU gait-replay probe driver: sample frames, FK, cast every camera, write per-frame metric arrays.

Usage:
  ~/krabby/isaac_venv/bin/python -B run_probe.py bench            # time one frame (all cameras)
  ~/krabby/isaac_venv/bin/python -B run_probe.py run [--cap N] [--procs P] [--out DIR] [--rigs FILE]
Outputs (DIR, default results/raw): manifest.json, cams.json, M.f16 (N, C, V, |M|), RIG.f16 (N, R, V, |RIG|),
CLR.f32 (N, C, |CLR|), meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caster as cs  # noqa: E402
import cameras  # noqa: E402
import data  # noqa: E402
from usd_model import CrabModel  # noqa: E402

SCRATCH = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/probe_cpu")

_W = {}


def _init(cam_sel, rigs):
    cams, _, _ = cameras.build()
    cams = [cams[i] for i in cam_sel]
    _W["caster"] = cs.Caster(cams, rigs)
    _W["model"] = _W["caster"].model


def _work(args):
    k0, fr, jn, outdir, shapes = args
    c = _W["caster"]
    N = shapes["N"]
    Mm = np.memmap(outdir / "M.f16", dtype=np.float16, mode="r+", shape=(N,) + shapes["M"])
    Rm = np.memmap(outdir / "RIG.f16", dtype=np.float16, mode="r+", shape=(N,) + shapes["RIG"])
    Cm = np.memmap(outdir / "CLR.f32", dtype=np.float32, mode="r+", shape=(N,) + shapes["CLR"])
    P = c.model.fk_body(fr["joint_pos"], jn)
    for i in range(len(fr["joint_pos"])):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        zg = float(np.median(fr["terrain_z"][i]))
        M, RIG, CLR = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg)
        Mm[k0 + i] = M.astype(np.float16)
        Rm[k0 + i] = RIG.astype(np.float16)
        Cm[k0 + i] = CLR
    Mm.flush(); Rm.flush(); Cm.flush()
    return k0, len(fr["joint_pos"])


def build_manifest(cap, seed=7):
    man = []
    for g in data.GROUPS:
        man += data.sample(g, eps_per_label=4, eps_per_run=10, stride=10, cap=cap, seed=seed)
    return man


def cam_json(cams):
    return [dict(name=c.name, mount=c.mount, side=c.side, toe=c.toe, pitch=c.pitch, yaw=c.yaw, fov=c.fov,
                 lens=np.round(c.lens, 5).tolist(), S=np.round(c.S, 5).tolist(), n=c.n.tolist(), nominal=c.nominal,
                 env_zmin=round(float(c.env[:, 2].min()), 5), lens_spec_err_mm=round(c.lens_spec_err_mm, 3),
                 post_len=round(float(-cameras.BZ - c.S[2]), 4) if len(c.post) else 0.0) for c in cams]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "run"])
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--out", default=str(SCRATCH / "raw"))
    ap.add_argument("--rigs", default=None, help="json {name: [cam names]} (pass 2); default nominal rigs")
    ap.add_argument("--cams", default=None, help="json [cam names] subset; default all")
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()
    cams, mounts, fovs = cameras.build()
    sel = list(range(len(cams)))
    if a.cams:
        names = json.load(open(a.cams))
        idx = {c.name: i for i, c in enumerate(cams)}
        sel = [idx[n] for n in names]
    cams_sel = [cams[i] for i in sel]
    if a.rigs:
        rn = json.load(open(a.rigs))
        idx = {c.name: i for i, c in enumerate(cams_sel)}
        rigs = {k: [idx[n] for n in v] for k, v in rn.items()}
    else:
        rigs = cameras.rigs_nominal(cams_sel, fov="70x60")
        rigs.update({k + "@66.6sq": v for k, v in cameras.rigs_nominal(cams_sel, fov="66.6sq").items()})
    if a.mode == "bench":
        man = build_manifest(cap=2)[:6]
        fr, jn, bn = data.load_frames(man)
        _init(sel, rigs)
        c = _W["caster"]
        P = c.model.fk_body(fr["joint_pos"], jn)
        for i in range(3):
            Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
            t0 = time.time()
            M, RIG, CLR = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], float(np.median(fr["terrain_z"][i])))
            print("frame", i, "%.2f s" % (time.time() - t0), c.timing, flush=True)
        mi = {n: j for j, n in enumerate(cs.M_NAMES)}
        for j, cc in enumerate(c.cams):
            if cc.nominal and cc.fov == "70x60":
                v = 1  # near .15 far 1.5 planar? (index into VARIANTS)
                v = cs.VARIANTS.index((0.20, 1.5, "radial"))
                print(cc.name, {n: round(float(M[j, v, mi[n]]), 3) for n in ("ground_valid", "leg_valid", "leg_near", "body", "leg_clean", "leg_mixed", "band_+x", "band_-x", "band_+y", "band_-y")},
                      "cls", M[j, v, mi["footcls_FL"]:mi["footcls_FL"] + 6].astype(int).tolist(), "pad", M[j, v, mi["padpx_FL"]:mi["padpx_FL"] + 6].astype(int).tolist(),
                      "tib", np.round(M[j, v, mi["tibpt_FL"]:mi["tibpt_FL"] + 6], 2).tolist(), "ring", np.round(M[j, v, mi["ring_FL"]:mi["ring_FL"] + 6], 2).tolist(),
                      "clr", np.round(CLR[j] * 1000, 1).tolist())
        for r, nm in enumerate(rigs):
            print(nm, np.round(RIG[r, cs.VARIANTS.index((0.20, 1.5, "radial"))], 2).tolist())
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = build_manifest(cap=a.cap)
    N = len(man)
    print("frames", N, "cameras", len(cams_sel), "rigs", len(rigs), flush=True)
    shapes = dict(N=N, M=(len(cams_sel), len(cs.VARIANTS), len(cs.M_NAMES)),
                  RIG=(len(rigs), len(cs.VARIANTS), len(cs.RIG_NAMES)), CLR=(len(cams_sel), len(cs.CLR_NAMES)))
    for fn, dt, shp in (("M.f16", np.float16, shapes["M"]), ("RIG.f16", np.float16, shapes["RIG"]), ("CLR.f32", np.float32, shapes["CLR"])):
        np.memmap(out / fn, dtype=dt, mode="w+", shape=(N,) + shp).flush()
    (out / "manifest.json").write_text(json.dumps(man))
    (out / "cams.json").write_text(json.dumps(cam_json(cams_sel)))
    (out / "meta.json").write_text(json.dumps(dict(shapes=shapes, variants=cs.VARIANTS, M_NAMES=cs.M_NAMES,
                                                   RIG_NAMES=cs.RIG_NAMES, CLR_NAMES=cs.CLR_NAMES,
                                                   FOOT_CLASSES=cs.FOOT_CLASSES, rigs={k: [cams_sel[i].name for i in v] for k, v in rigs.items()},
                                                   mounts=mounts, fovs=fovs,
                                                   spec_sha256=__import__("hashlib").sha256(cameras.SPEC.read_bytes()).hexdigest())))
    fr, jn, bn = data.load_frames(man)
    jobs = []
    for k0 in range(0, N, a.chunk):
        sl = slice(k0, min(N, k0 + a.chunk))
        jobs.append((k0, {k: v[sl] for k, v in fr.items() if k in ("joint_pos", "root_pos", "root_quat", "terrain_z")}, jn, out, shapes))
    t0 = time.time()
    done = 0
    ctx = get_context("fork")
    with ctx.Pool(a.procs, initializer=_init, initargs=(sel, rigs)) as pool:
        for k0, n in pool.imap_unordered(_work, jobs):
            done += n
            if done % (a.chunk * 20) < a.chunk or done == N:
                el = time.time() - t0
                print(f"{done}/{N} frames  {el:.0f}s  eta {el / done * (N - done):.0f}s", flush=True)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
