"""Cast the height-vs-inboard cameras on the EXACT step-7 frames (its saved manifest), with the step-7 caster.

Metric definitions are the step-7 code (probe_cpu/caster.py `Caster.frame` / `_metrics`, unchanged). The subclass only
RECORDS two extra per-frame diagnostics (no metric changes):
  OCCF.i8 (N, C, 12) : per foot, the link id that hides most of that footpad's potential pixels (rays that pass
                       through the footpad box but first hit something else; >= 2 px), -1 if none; columns 0-5 any
                       link, 6-11 the same excluding the foot's OWN tibia (which always shadows part of the pad);
  OCCT.i8 (N, C, 42) : per lower-tibia sample point (6 legs x 7), the first-hit link id of its shadow ray when the
                       point fails the own-tibia test; -2 = passes, -3 = not a candidate (outside FOV / range pre-gate),
                       -1 = no hit.
Link ids = usd_model.LINKS (0 body, 1.. leg-major FL, FR, ML, MR, RL, RR x Hip, Femur, Tibia, Footpad; 25 ground).

  CUDA_VISIBLE_DEVICES= python -B run_cast.py bench
  CUDA_VISIBLE_DEVICES= python -B run_cast.py run --procs 24
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0, str(PROBE))
sys.path.insert(0, str(HERE))
import caster as cs  # noqa: E402
import cameras  # noqa: E402
import data  # noqa: E402
import positions  # noqa: E402
import run_probe  # noqa: E402  (cam_json)

SCR = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad")
STEP7_RAW = SCR / "probe_cpu" / "raw"
OUT = SCR / "height_inboard" / "raw"
NT = 42


class XCaster(cs.Caster):
    def _point_visibility(self, Pb, own_leg=None):
        # verbatim copy of cs.Caster._point_visibility + a stash of the tibia shadow results (checked in bench)
        rel = Pb[None] - self.lens_np[:, None]
        fc = np.einsum("cgk,ck->cg", rel, self.F)
        rc = np.einsum("cgk,ck->cg", rel, self.Rr)
        dc = np.einsum("cgk,ck->cg", rel, self.Dn)
        rad = np.linalg.norm(rel, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            infov = (fc > 1e-6) & (np.abs(rc / fc) <= self.tanh[:, None]) & (np.abs(dc / fc) <= self.tanv[:, None])
        cand = infov & (fc <= max(cs.FARS)) & (rad >= min(cs.NEARS))
        ci, gi = np.nonzero(cand)
        O = self.lens_np[ci]
        Tg = Pb[gi]
        if own_leg is None:
            ht, hidd = self._shadow(O, Tg, np.full(len(ci), -2e-3))
            ok = hidd < 0
        else:
            ht, hidd = self._shadow(O, Tg, np.full(len(ci), 0.02))
            L = rad[ci, gi]
            lg = own_leg[gi]
            ok = ((hidd == cs.TIB_IDS[lg]) | (hidd == cs.PAD_IDS[lg])) & (ht >= L - 0.04)
            code = np.full(cand.shape, -3, np.int8)
            code[ci, gi] = np.where(ok, -2, np.where(hidd < 0, -1, hidd)).astype(np.int8)
            self._tib_code = code
        vis = np.zeros(cand.shape, bool)
        vis[ci, gi] = ok
        return dict(vis=vis, rad=rad, pla=fc)

    def frame(self, P, root_pos, root_quat, zg, clearance=True):
        out = super().frame(P, root_pos, root_quat, zg, clearance)
        C = self.C
        hid = self.out_id.numpy().reshape(C, -1)
        pad = self.out_pad.numpy().reshape(C, -1)
        occ = np.full((C, 12), -1, np.int8)
        nl = cs.GROUND + 1
        for l in range(6):
            m = (((pad >> l) & 1) == 1) & (hid != cs.PAD_IDS[l]) & (hid >= 0) & (hid != cs.GROUND)
            for slot, mm_ in ((l, m), (6 + l, m & (hid != cs.TIB_IDS[l]))):
                ci, pi = np.nonzero(mm_)
                if len(ci) == 0:
                    continue
                cnt = np.bincount(ci * nl + hid[ci, pi], minlength=C * nl).reshape(C, nl)
                best = cnt.argmax(1)
                ok = cnt.max(1) >= 2
                occ[ok, slot] = best[ok]
        self.extra = (occ, self._tib_code)
        return out


_W = {}


def _cams_rigs():
    cams, info = positions.build()
    idx = {c.name: i for i, c in enumerate(cams)}
    rigs = {}
    for fid in positions.FAM:
        rigs[f"pair_{fid}_t10p60"] = [idx[f"{fid}|hwleft|t10|p60|70x60"], idx[f"{fid}|hwright|t10|p60|70x60"]]
    return cams, info, rigs


def _init():
    cams, _, rigs = _cams_rigs()
    _W["caster"] = XCaster(cams, rigs)


def _work(args):
    k0, fr, jn, outdir, shapes = args
    c = _W["caster"]
    N = shapes["N"]
    mm = {}
    for fn, dt, key in (("M.f16", np.float16, "M"), ("RIG.f16", np.float16, "RIG"), ("CLR.f32", np.float32, "CLR"),
                        ("OCCF.i8", np.int8, "OCCF"), ("OCCT.i8", np.int8, "OCCT")):
        mm[key] = np.memmap(outdir / fn, dtype=dt, mode="r+", shape=(N,) + tuple(shapes[key]))
    P = c.model.fk_body(fr["joint_pos"], jn)
    for i in range(len(fr["joint_pos"])):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        zg = float(np.median(fr["terrain_z"][i]))
        M, RIG, CLR = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg)
        mm["M"][k0 + i] = M.astype(np.float16)
        mm["RIG"][k0 + i] = RIG.astype(np.float16)
        mm["CLR"][k0 + i] = CLR
        mm["OCCF"][k0 + i] = c.extra[0]
        mm["OCCT"][k0 + i] = c.extra[1]
    for v in mm.values():
        v.flush()
    return k0, len(fr["joint_pos"])


def check_registry(cams):
    """S1 / S2 families must be the step-7 cameras (lens, S, n, env) at every shared facing."""
    s7, _, _ = cameras.build()
    s7 = {c.name: c for c in s7}
    worst = 0.0
    n = 0
    for c in cams:
        if c.mount in ("S1", "S2"):
            o = s7[c.name]
            worst = max(worst, np.abs(c.lens - o.lens).max(), np.abs(c.S - o.S).max(), np.abs(c.n - o.n).max(),
                        np.abs(c.env - o.env).max(), abs(c.yaw - o.yaw), abs(c.hfov - o.hfov), abs(c.vfov - o.vfov))
            n += 1
    return n, float(worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "run"])
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()
    cams, info, rigs = _cams_rigs()
    n, worst = check_registry(cams)
    print(f"registry check: {n} S1/S2 cameras vs step-7 cameras.build(): max |diff| = {worst:.3e}", flush=True)
    assert worst < 1e-12
    man = json.loads((STEP7_RAW / "manifest.json").read_text())
    if a.mode == "bench":
        fr, jn, bn = data.load_frames(man[:4])
        _init()
        c = _W["caster"]
        P = c.model.fk_body(fr["joint_pos"], jn)
        ref = cs.Caster(c.cams, c.rigs)
        for i in range(3):
            Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
            zg = float(np.median(fr["terrain_z"][i]))
            t0 = time.time()
            M, RIG, CLR = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg)
            dt = time.time() - t0
            M0, RIG0, CLR0 = ref.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg)
            print("frame", i, "%.2f s" % dt, c.timing, "subclass == base:",
                  bool(np.array_equal(M, M0) and np.array_equal(RIG, RIG0) and np.allclose(CLR, CLR0, equal_nan=True)),
                  "occf", np.unique(c.extra[0]).tolist(), "occt", np.unique(c.extra[1]).tolist(), flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    N = len(man)
    shapes = dict(N=N, M=(len(cams), len(cs.VARIANTS), len(cs.M_NAMES)), RIG=(len(rigs), len(cs.VARIANTS), len(cs.RIG_NAMES)),
                  CLR=(len(cams), len(cs.CLR_NAMES)), OCCF=(len(cams), 12), OCCT=(len(cams), NT))
    for fn, dt, key, fill in (("M.f16", np.float16, "M", 0), ("RIG.f16", np.float16, "RIG", 0), ("CLR.f32", np.float32, "CLR", 0),
                              ("OCCF.i8", np.int8, "OCCF", -9), ("OCCT.i8", np.int8, "OCCT", -9)):
        m = np.memmap(OUT / fn, dtype=dt, mode="w+", shape=(N,) + shapes[key])
        m[:] = fill
        m.flush()
    (OUT / "manifest.json").write_text(json.dumps(man))
    (OUT / "cams.json").write_text(json.dumps(run_probe.cam_json(cams)))
    (OUT / "meta.json").write_text(json.dumps(dict(
        shapes=shapes, variants=cs.VARIANTS, M_NAMES=cs.M_NAMES, RIG_NAMES=cs.RIG_NAMES, CLR_NAMES=cs.CLR_NAMES,
        FOOT_CLASSES=cs.FOOT_CLASSES, rigs={k: [cams[i].name for i in v] for k, v in rigs.items()}, families=info,
        manifest_source=str(STEP7_RAW / "manifest.json"),
        manifest_sha256=hashlib.sha256((STEP7_RAW / "manifest.json").read_bytes()).hexdigest(),
        spec_sha256=hashlib.sha256(cameras.SPEC.read_bytes()).hexdigest())))
    fr, jn, bn = data.load_frames(man)
    jobs = []
    for k0 in range(0, N, a.chunk):
        sl = slice(k0, min(N, k0 + a.chunk))
        jobs.append((k0, {k: v[sl] for k, v in fr.items() if k in ("joint_pos", "root_pos", "root_quat", "terrain_z")}, jn, OUT, shapes))
    t0 = time.time()
    done = 0
    with get_context("fork").Pool(a.procs, initializer=_init) as pool:
        for k0, n in pool.imap_unordered(_work, jobs):
            done += n
            if done % (a.chunk * 40) < a.chunk or done == N:
                el = time.time() - t0
                print(f"{done}/{N} frames  {el:.0f}s  eta {el / done * (N - done):.0f}s", flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
