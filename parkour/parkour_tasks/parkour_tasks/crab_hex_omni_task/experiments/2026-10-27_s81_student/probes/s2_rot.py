"""P5: S2 campaign pose vs S2 rotated 180 deg (x-mirrored lens, yaw +-70), and E1 at both ends, on the step-7 walk frames.
Per frame and camera: foot class per leg (step-7 Caster.frame, nominal variant near .20 far 1.5 radial), the 42 tibia
point flags (tibia_rescore TCaster: own-tibia rule), ground_valid / band_* (E1). CPU only; writes per_frame.npz here."""
import json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from multiprocessing import get_context
from pathlib import Path
import numpy as np
CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_cpu")
sys.path.insert(0, str(CAMP / "tibia_rescore"))
import cast as TC  # noqa: E402  (puts probe_cpu + height_inboard on sys.path)
import caster as cs, cameras, data  # noqa: E402
OUT = Path(__file__).resolve().parent
MAN = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/probe_cpu/raw/manifest.json")
NOM = ["S2|hwright|t20|p60|70x60", "S2|hwleft|t20|p60|70x60", "E1|hwrear|t0|p60|70x60", "E1|hwfront|t0|p60|70x60"]


def build():
    allc, _, fovs = cameras.build()
    by = {c.name: c for c in allc}
    cams = [by[n] for n in NOM]
    for c in cams[:2]:
        sg = 1.0 if c.side == "hwright" else -1.0
        rc = cameras.make_cam("S2rot", c.side, 20, 60, sg * 70.0, "70x60", fovs, c.S * np.array([-1, 1, 1]), c.n.copy(),
                              True, np.array([-0.146, sg * 0.55, -0.184]))
        cams.append(rc)
    return cams


_W = {}


def _init():
    _W["c"] = TC.TCaster(build(), {})


def _work(args):
    k0, fr, jn = args
    c = _W["c"]
    v = cs.VARIANTS.index((0.20, 1.5, "radial"))
    mi = {n: i for i, n in enumerate(cs.M_NAMES)}
    cols = [mi[f"footcls_{t}"] for t in cs.LEG_TAGS]
    ex = [mi[n] for n in ("ground_valid", "band_+x", "band_-x", "band_+y", "band_-y", "leg_valid", "leg_near")]
    P = c.model.fk_body(fr["joint_pos"], jn)
    n = len(fr["joint_pos"])
    C = len(c.cams)
    FC = np.zeros((n, C, 6), np.int8)
    EX = np.zeros((n, C, len(ex)), np.float32)
    FL = np.zeros((n, C, 42), np.uint8)
    for i in range(n):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        M, _, _ = c.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], float(np.median(fr["terrain_z"][i])), clearance=False)
        FC[i] = M[:, v, cols].astype(np.int8)
        EX[i] = M[:, v, ex]
        fl, *_ = c.tibia_frame(Pi)
        FL[i] = fl
    return k0, FC, EX, FL


def main():
    cams = build()
    for c in cams:
        print(c.name, "lens", np.round(c.lens, 4), "spec err mm %.3f" % c.lens_spec_err_mm, "yaw", c.yaw, "f", np.round(c.f, 3))
    man = [r for r in json.loads(MAN.read_text()) if r["group"] in data.WALK_GROUPS]
    N = len(man)
    print("walk frames", N, flush=True)
    fr, jn, _ = data.load_frames(man)
    ch = 16
    jobs = [(k0, {k: v[k0:k0 + ch] for k, v in fr.items() if k in ("joint_pos", "root_pos", "root_quat", "terrain_z")}, jn)
            for k0 in range(0, N, ch)]
    C = len(cams)
    FC = np.zeros((N, C, 6), np.int8)
    EX = np.zeros((N, C, 7), np.float32)
    FL = np.zeros((N, C, 42), np.uint8)
    t0 = time.time()
    done = 0
    with get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24, initializer=_init) as pool:
        for k0, a, b, d in pool.imap_unordered(_work, jobs):
            FC[k0:k0 + len(a)] = a
            EX[k0:k0 + len(a)] = b
            FL[k0:k0 + len(a)] = d
            done += len(a)
            if done % 800 < ch:
                print(done, N, "%.0fs" % (time.time() - t0), flush=True)
    np.savez_compressed(OUT / "per_frame.npz", FC=FC, EX=EX, FL=FL, names=np.array([c.name for c in cams]),
                        group=np.array([r["group"] for r in man]), cat=np.array([r["cat"] for r in man]),
                        ux=np.array([r["ux"] for r in man]), uy=np.array([r["uy"] for r in man]))
    (OUT / "cams.json").write_text(json.dumps([dict(name=c.name, lens=np.round(c.lens, 5).tolist(), yaw=c.yaw,
                                                     pitch=c.pitch, spec_err_mm=c.lens_spec_err_mm) for c in cams]))
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
