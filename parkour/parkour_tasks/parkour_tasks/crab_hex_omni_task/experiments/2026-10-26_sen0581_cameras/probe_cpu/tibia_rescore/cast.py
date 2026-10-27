"""Lower-tibia re-score: cast the tibia sample points of the step-8 camera set on the EXACT step-7 frames.

Cameras: the step-8 camera set (probe_cpu/results/step8_camera_set.json, 48 cameras: S0-S4 nominal + top angles,
E1 / E2 nominal + top, C0 sides + ends), each built by the step-7 builder (probe_cpu/cameras.py `build()`, the camera
named `<step-8 name>|70x60`). Frames: step 7's saved manifest (8928 frames: walk tstar + c28000, stand net s19 + s19z),
posed by the step-7 FK. Caster: height_inboard/run_cast.py `XCaster` (= step-7 probe_cpu/caster.py `Caster`, whose
`_point_visibility` is the step-7 tibia rule verbatim). Only the tibia part of `Caster.frame` is run: the per-frame
BVH rebuild (same body-frame vertices) + `_tibia_points` + `_point_visibility(own_leg=...)`. The pixel cast, ground
points and clearance are skipped (they do not feed the tibia points).

Per frame, camera and tibia sample point (6 legs x 7 points, leg-major FL, FR, ML, MR, RL, RR) it records:
  FLAGS.u8 (N, C, 42): bit0 in FOV, bit1 STRICT geometric pass (step-7 rule, before the range gate),
                       bit2 OWN geometric pass (first hit = own tibia / own footpad, any depth),
                       bit3 radial range >= 0.20 m, bit4 radial range <= 1.5 m;
  CODE.i8  (N, C, 42): first-hit link id of the shadow ray (cast for every in-FOV point, max length L + 0.02 m like
                       step 7), -1 = no hit, -3 = not in FOV;
  DT.f16   (N, C, 42): first-hit distance minus point distance (m), NaN when no hit / not in FOV;
  RAD.f32  (N, C, 42): radial lens-to-point distance (m).
The STRICT bit is step 7's own `_point_visibility` output, so the strict score is step 7's by construction; analyze.py
checks it per frame against step 7's saved M.f16 / RIG.f16 (the anchor).

  CUDA_VISIBLE_DEVICES= python -B cast.py bench
  CUDA_VISIBLE_DEVICES= python -B cast.py run --procs 24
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
sys.path.insert(0, str(PROBE / "height_inboard"))
import caster as cs  # noqa: E402
import cameras  # noqa: E402
import data  # noqa: E402
import run_cast  # noqa: E402  (XCaster)
import run_probe  # noqa: E402  (cam_json)
from usd_model import LINKS  # noqa: E402

SCR = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad")
STEP7_RAW = SCR / "probe_cpu" / "raw"
OUT = SCR / "tibia_rescore" / "raw"
SET8 = PROBE / "results" / "step8_camera_set.json"
NT = 42
NEAR, FAR = 0.20, 1.5


class TCaster(run_cast.XCaster):
    def tibia_frame(self, P):
        """tibia sample points only; vertices / BVH exactly as cs.Caster.frame."""
        wp = self.wp
        Vb = np.empty_like(self.V_local)
        poses = {}
        for i, n in enumerate(LINKS):
            R, p = P[n][0][0], P[n][1][0]
            poses[n] = (R, p)
            sel = self.vid == i
            Vb[sel] = self.V_local[sel] @ R.T + p
        self.points = wp.array(Vb.astype(np.float32), dtype=wp.vec3, device="cpu")
        self.mesh = wp.Mesh(points=self.points, indices=self.tri_idx)
        tpts, tleg = self._tibia_points(poses)
        tv = self._point_visibility(tpts, own_leg=tleg)          # step-7 rule, verbatim (XCaster == Caster here)
        strict = tv["vis"]
        rad = tv["rad"]
        rel = tpts[None] - self.lens_np[:, None]
        fc = np.einsum("cgk,ck->cg", rel, self.F)
        rc = np.einsum("cgk,ck->cg", rel, self.Rr)
        dc = np.einsum("cgk,ck->cg", rel, self.Dn)
        with np.errstate(divide="ignore", invalid="ignore"):
            infov = (fc > 1e-6) & (np.abs(rc / fc) <= self.tanh[:, None]) & (np.abs(dc / fc) <= self.tanv[:, None])
        ci, gi = np.nonzero(infov)
        ht, hidd = self._shadow(self.lens_np[ci], tpts[gi], np.full(len(ci), 0.02))
        L = rad[ci, gi]
        lg = tleg[gi]
        own = (hidd == cs.TIB_IDS[lg]) | (hidd == cs.PAD_IDS[lg])
        C = self.C
        code = np.full((C, NT), -3, np.int8)
        code[ci, gi] = hidd.astype(np.int8)
        dt = np.full((C, NT), np.nan, np.float32)
        dt[ci, gi] = np.where(hidd >= 0, ht - L, np.nan)
        ownm = np.zeros((C, NT), bool)
        ownm[ci, gi] = own
        flags = (infov.astype(np.uint8) | (strict.astype(np.uint8) << 1) | (ownm.astype(np.uint8) << 2)
                 | ((rad >= NEAR).astype(np.uint8) << 3) | ((rad <= FAR).astype(np.uint8) << 4))
        return flags, code, dt.astype(np.float16), rad.astype(np.float32), strict, tleg


def build_cams():
    js = json.loads(SET8.read_text())
    allc, _, _ = cameras.build()
    by = {c.name: c for c in allc}
    cams, worst = [], 0.0
    for c in js["cameras"]:
        cc = by[c["name"] + "|70x60"]
        worst = max(worst, float(np.abs(np.round(cc.lens, 5) - np.array(c["lens"])).max()),
                    abs(cc.yaw - c["yaw_deg"]), abs(cc.pitch - c["pitch_deg"]), abs(cc.toe - c["toe_deg"]))
        cams.append(cc)
    return cams, js, worst


_W = {}


def _init():
    cams, _, _ = build_cams()
    _W["caster"] = TCaster(cams, {})


def _work(args):
    k0, fr, jn, outdir, shapes = args
    c = _W["caster"]
    N = shapes["N"]
    mm = {}
    for fn, dt, key in (("FLAGS.u8", np.uint8, "FLAGS"), ("CODE.i8", np.int8, "CODE"), ("DT.f16", np.float16, "DT"),
                        ("RAD.f32", np.float32, "RAD")):
        mm[key] = np.memmap(outdir / fn, dtype=dt, mode="r+", shape=(N,) + tuple(shapes[key]))
    P = c.model.fk_body(fr["joint_pos"], jn)
    for i in range(len(fr["joint_pos"])):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        fl, code, dt, rad, _, _ = c.tibia_frame(Pi)
        mm["FLAGS"][k0 + i] = fl
        mm["CODE"][k0 + i] = code
        mm["DT"][k0 + i] = dt
        mm["RAD"][k0 + i] = rad
    for v in mm.values():
        v.flush()
    return k0, len(fr["joint_pos"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "run"])
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    cams, js, worst = build_cams()
    print(f"{len(cams)} cameras; step-8 set vs step-7 builder max |diff| (lens 5 dp, yaw/pitch/toe) = {worst:.2e}", flush=True)
    assert worst < 1e-9
    man = json.loads((STEP7_RAW / "manifest.json").read_text())
    if a.mode == "bench":
        fr, jn, _ = data.load_frames(man[:6])
        c = TCaster(cams, {})
        P = c.model.fk_body(fr["joint_pos"], jn)
        full = cs.Caster(cams, {})
        v = cs.VARIANTS.index((0.20, 1.5, "radial"))
        mi = {n: i for i, n in enumerate(cs.M_NAMES)}
        for i in range(4):
            Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
            t0 = time.time()
            fl, code, dt, rad, strict, tleg = c.tibia_frame(Pi)
            dtt = time.time() - t0
            M, _, _ = full.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], float(np.median(fr["terrain_z"][i])), clearance=False)
            sv = strict & (rad >= 0.20) & (rad <= 1.5)
            mine = np.stack([sv[:, tleg == l].mean(1) for l in range(6)], 1).astype(np.float32)   # M is float32
            ref = M[:, v, [mi[f"tibpt_{t}"] for t in cs.LEG_TAGS]]
            if not np.array_equal(mine, ref):
                print("  max |diff|", float(np.abs(mine - ref).max()), "cells differing", int((mine != ref).sum()))
            ownv = ((fl >> 2) & 1).astype(bool)
            print(f"frame {i}: {dtt * 1000:.0f} ms; strict tibia == full Caster.frame: {np.array_equal(mine, ref)}; "
                  f"strict implies own: {bool(np.all(ownv[strict]))}; strict / own / in-FOV points "
                  f"{int(strict.sum())} / {int(ownv.sum())} / {int((fl & 1).sum())}", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    N = len(man)
    shapes = dict(N=N, FLAGS=(len(cams), NT), CODE=(len(cams), NT), DT=(len(cams), NT), RAD=(len(cams), NT))
    for fn, dt, key, fill in (("FLAGS.u8", np.uint8, "FLAGS", 255), ("CODE.i8", np.int8, "CODE", -9),
                              ("DT.f16", np.float16, "DT", np.nan), ("RAD.f32", np.float32, "RAD", np.nan)):
        m = np.memmap(OUT / fn, dtype=dt, mode="w+", shape=(N,) + shapes[key])
        m[:] = fill
        m.flush()
    (OUT / "manifest.json").write_text(json.dumps(man))
    (OUT / "cams.json").write_text(json.dumps(run_probe.cam_json(cams)))
    (OUT / "meta.json").write_text(json.dumps(dict(
        shapes=shapes, step8_names=[c["name"] for c in js["cameras"]], roles=[c["role"] for c in js["cameras"]],
        links=LINKS, near=NEAR, far=FAR, manifest_source=str(STEP7_RAW / "manifest.json"),
        manifest_sha256=hashlib.sha256((STEP7_RAW / "manifest.json").read_bytes()).hexdigest(),
        spec_sha256=hashlib.sha256(cameras.SPEC.read_bytes()).hexdigest())))
    fr, jn, _ = data.load_frames(man)
    jobs = []
    for k0 in range(0, N, a.chunk):
        sl = slice(k0, min(N, k0 + a.chunk))
        jobs.append((k0, {k: v[sl] for k, v in fr.items() if k == "joint_pos"}, jn, OUT, shapes))
    t0 = time.time()
    done = 0
    with get_context("fork").Pool(a.procs, initializer=_init) as pool:
        for k0, n in pool.imap_unordered(_work, jobs):
            done += n
            if done % (a.chunk * 50) < a.chunk or done == N:
                el = time.time() - t0
                print(f"{done}/{N} frames  {el:.0f}s  eta {el / done * (N - done):.0f}s", flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
