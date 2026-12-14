#!/usr/bin/env python3
"""Gap 2, part A: rerun the cam_geometry orientation sweep over a sensor-envelope grid.

Grid: FOV {70x60, 66.6x66.6} x near {0.15, 0.20} x far {1.5, 2.0, 2.5} x depth model {radial, planar(z)}.
For every candidate in cam_geometry.CANDS and every (yaw, pitch, portrait) x H in {0.72, 1.09, 1.35}:
target feet in range, lower-tibia fraction, ground-zone coverage, FOV-ground beyond far.  Same scoring as the
original (score_side / score_end); best orientation per candidate per config and rank of side candidates.
Pixel grid does not change these (only px counts), see compose_grid.py for pixels.
Run: ~/krabby/isaac_venv/bin/python sweep_analytic.py
"""
from __future__ import annotations
import itertools, json, math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "geometry"))
import cam_geometry as g  # noqa: E402

OUT = Path(__file__).resolve().parent
FOVS = {"70x60": (70.0, 60.0), "66.6sq": (66.6, 66.6)}
NEARS = (0.15, 0.20)
FARS = (1.5, 2.0, 2.5)
MODELS = ("radial", "planar")
HEIGHTS = (0.72, 1.09, 1.35)

RES = 0.025
gx = np.arange(-3.4, 3.4 + 1e-9, RES)
GX, GY = np.meshgrid(gx, gx, indexing="ij")
GXY = np.stack([GX.ravel(), GY.ravel()], -1)


def zmask(z):
    return ((GXY[:, 0] >= z["x"][0]) & (GXY[:, 0] <= z["x"][1]) & (GXY[:, 1] >= z["y"][0]) & (GXY[:, 1] <= z["y"][1]))


ZM = {"feet": zmask(g.SIDE_FEET_ZONE), "near": zmask(g.NEAR_STRIP), "front": zmask(g.FRONT_ZONE),
      "rear": zmask(g.REAR_ZONE)}


def view(P, lens, f, r, dn, hf, vf):
    rel = P - lens
    fc, rc, dc = rel @ f, rel @ r, rel @ dn
    rng = np.linalg.norm(rel, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fov = (fc > 1e-6) & (np.abs(rc / fc) <= math.tan(math.radians(hf / 2))) & (
            np.abs(dc / fc) <= math.tan(math.radians(vf / 2)))
    return fov, rng, fc


def cfg_keys():
    return [(fv, nr, fr, md) for fv in FOVS for nr in NEARS for fr in FARS for md in MODELS]


def run_candidate(cname):
    c = g.CANDS[cname]
    S, n = np.array(c["S"], float), np.array(c["n"], float)
    tl = g.target_legs(c["fam"])
    out = {}  # cfgkey -> {orient: [per-H dict]}
    for fvname, (H_F, V_F) in FOVS.items():
        for yaw, pitch, por in itertools.product(g.YAWS, g.PITCHES, g.ROLLS):
            f, r, dn = g.cam_frame(c["base"], yaw, pitch, por)
            C, lens, env, ext = g.place_camera(S, n, f, r, dn, por)
            hf, vf = (V_F, H_F) if por else (H_F, V_F)
            per_h = []
            for H in HEIGHTS:
                poses, _ = g.stance_poses(H)
                toes, tibs = {}, {}
                for lg in tl:
                    yw, h, k = poses[lg]
                    toes[lg] = g.leg_points(lg, yw, h, k)["toe"]
                    tibs[lg] = g.tibia_line(lg, yw, h, k, np.linspace(0.0, 0.30, 7))
                G = np.concatenate([GXY, np.full((len(GXY), 1), -H)], -1)
                gfov, grng, gfc = view(G, lens, f, r, dn, hf, vf)
                tv = {lg: view(toes[lg][None], lens, f, r, dn, hf, vf) for lg in tl}
                bv = {lg: view(tibs[lg], lens, f, r, dn, hf, vf) for lg in tl}
                per_h.append((gfov, grng, gfc, tv, bv, lens[2] + H))
            for nr, fr, md in itertools.product(NEARS, FARS, MODELS):
                rows = []
                for H, (gfov, grng, gfc, tv, bv, lh) in zip(HEIGHTS, per_h):
                    def ok(fov, rng, fc):
                        d = rng if md == "radial" else fc
                        return fov & (d >= nr) & (d <= fr)
                    gok = ok(gfov, grng, gfc)
                    d = grng if md == "radial" else gfc
                    res = {"n_target_feet": int(sum(bool(ok(*tv[lg])[0]) for lg in tl)),
                           "lower_tibia_mean": float(np.mean([ok(*bv[lg]).mean() for lg in tl])),
                           "toe_depth": {lg: round(float((tv[lg][1] if md == "radial" else tv[lg][2])[0]), 3) for lg in tl},
                           "ground_area_m2": round(float(gok.sum() * RES ** 2), 3),
                           "fov_ground_beyond_far_frac": round(float(((d > fr) & gfov).sum() / max(gfov.sum(), 1)), 3),
                           "lens_h": round(float(lh), 3)}
                    for zn, zm in ZM.items():
                        res[f"cov_{zn}"] = round(float((gok & zm).sum() / zm.sum()), 3)
                    rows.append(res)
                out.setdefault((fvname, nr, fr, md), {})[(yaw, pitch, por)] = rows
    # rank per cfg
    summary = {}
    for key, by in out.items():
        if c["fam"] == "side":
            sc = {o: g.score_side(v) for o, v in by.items()}
        else:
            sc = {o: g.score_end(v, c["fam"]) for o, v in by.items()}
        best = max(sc, key=lambda o: sc[o])
        summary["|".join(map(str, key))] = dict(best=list(best), score=list(sc[best]), rows=by[best],
                                               baseline_orient_rows=by.get(BASE_ORIENT.get(cname, best)))
    return cname, summary


BASE_ORIENT = {"F1_top": (-20, 70, True), "F1_mid": (-20, 70, True), "F1_bot": (-20, 70, True),
               "F2_y550": (0, 60, False), "F2_y500": (0, 60, False), "F2_y450": (0, 50, False),
               "F2_y590": (0, 60, False), "F3_y550": (-20, 60, False), "F3_y590": (-20, 60, False),
               "F4b_drop_inboard": (0, 60, False)}

if __name__ == "__main__":
    with Pool(16) as p:
        res = dict(p.map(run_candidate, list(g.CANDS)))
    (OUT / "sweep_analytic.json").write_text(json.dumps(res, indent=1, default=str))
    print("done")
