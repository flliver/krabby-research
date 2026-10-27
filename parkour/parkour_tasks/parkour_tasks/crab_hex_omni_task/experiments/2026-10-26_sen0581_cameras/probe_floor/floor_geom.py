"""PLAN step 9 floor-strike probe -- the candidate cameras' ENVELOPES in the body frame (CPU, numpy + scipy only).

Every envelope is probe_cpu's, built by ``probe_cpu/cameras.build()`` from ``cameras_s81.yaml`` (no geometry here):
  * ``env``  = the SEN0581 box (23.25 x 40.70 x 10.50 mm, landscape) + the 10 mm bracket, sampled on a 4 mm surface grid
               (research/geometry/cam_geometry.place_camera; the camera pivots on its mount surface point S);
  * ``post`` = S4's 80 mm drop post from the belly plane to S, a 20 x 20 mm column (probe_cpu POST_HALF; GUESS: the
               post is not specified), empty for every other mount.
Candidate set = probe_cpu/results/step8_camera_set.json (S0-S4 nominal + the step-8 top angles, E1 / E2 nominal + top,
C0 sides + ends; both sides / ends) = 48 cameras, FOV-independent (the envelope does not depend on the FOV).

For the Isaac-side terrain clearance only the CORNERS are cast: the convex-hull vertices of ``env`` and of ``post``
separately (both pieces are convex boxes, so the lowest point of the envelope under ANY body orientation is one of
these corners -- checked below on random rotations). The leg distance (read_floor.py) uses the dense ``env`` + ``post``
points, exactly as probe_cpu/clearance_dense.py.

    CUDA_VISIBLE_DEVICES= <isaac python> -B floor_geom.py [--out results/envelopes.npz]
Writes the npz (corners padded per camera to K by repeating the first corner) + a json listing; exits 1 on a failed
self-check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP / "probe_cpu"))
import cameras  # noqa: E402  (probe_cpu: the registry built ONLY from cameras_s81.yaml)

STEP8 = CAMP / "probe_cpu" / "results" / "step8_camera_set.json"
FOV = "70x60"


def hull_vertices(P: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    if len(P) == 0:
        return np.zeros((0, 3))
    return P[np.unique(ConvexHull(P).vertices)]


def build(step8=STEP8):
    sel = json.loads(Path(step8).read_text())["cameras"]
    cams, _, _ = cameras.build()
    by = {c.name: c for c in cams}
    out = []
    for s in sel:
        mount = s["mount"]
        mid = {"C0": "C0s" if s["side"] in ("hwright", "hwleft") else "C0e"}.get(mount, mount)
        key = f"{mid}|{s['side']}|t{s['toe_deg']:g}|p{s['pitch_deg']:g}|{FOV}"
        c = by[key]
        lens_err = float(np.abs(np.asarray(s["lens"]) - c.lens).max())
        if lens_err > 1e-4:
            raise SystemExit(f"{key}: probe_cpu lens {c.lens} vs step8 {s['lens']}")
        out.append(dict(name=s["name"], mount=mount, side=s["side"], role=s["role"], toe=float(s["toe_deg"]),
                        pitch=float(s["pitch_deg"]), yaw=float(s["yaw_deg"]), lens=c.lens.astype(float),
                        S=np.asarray(c.S, float), n=np.asarray(c.n, float), env=np.asarray(c.env, float),
                        post=np.asarray(c.post, float), probe_cpu_name=c.name))
    return out


def rot(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(n, 3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "envelopes.npz"))
    a = ap.parse_args()
    cams = build()
    corners, dense = [], []
    for c in cams:
        cv = np.concatenate([hull_vertices(c["env"]), hull_vertices(c["post"])])
        corners.append(cv)
        dense.append(np.concatenate([c["env"], c["post"]]))
    K = max(len(cv) for cv in corners)
    cpad = np.stack([np.concatenate([cv, np.repeat(cv[:1], K - len(cv), 0)]) for cv in corners])
    # self-check: the lowest point of the dense envelope under random orientations is a corner (exactly)
    rng = np.random.default_rng(0)
    R = rot(rng, 4000)
    worst = 0.0
    for i, c in enumerate(cams):
        zd = np.einsum("nj,mj->nm", R[:, 2, :], dense[i]).min(1)
        zc = np.einsum("nj,mj->nm", R[:, 2, :], cpad[i]).min(1)
        worst = max(worst, float(np.abs(zd - zc).max()))
    ok = worst < 1e-9
    offs = np.cumsum([0] + [len(d) for d in dense])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, names=np.array([c["name"] for c in cams]), mount=np.array([c["mount"] for c in cams]),
             side=np.array([c["side"] for c in cams]), role=np.array([c["role"] for c in cams]),
             toe=np.array([c["toe"] for c in cams]), pitch=np.array([c["pitch"] for c in cams]),
             yaw=np.array([c["yaw"] for c in cams]), lens=np.stack([c["lens"] for c in cams]),
             corners=cpad, n_corners=np.array([len(cv) for cv in corners]),
             dense=np.concatenate(dense), dense_off=offs, n_env=np.array([len(c["env"]) for c in cams]),
             n_post=np.array([len(c["post"]) for c in cams]))
    listing = dict(source="probe_cpu/cameras.build() (cameras_s81.yaml) x probe_cpu/results/step8_camera_set.json",
                   n_cameras=len(cams), K=int(K), corner_self_check_max_abs_m=worst, corner_self_check_pass=ok,
                   cameras=[dict(name=c["name"], probe_cpu_name=c["probe_cpu_name"], role=c["role"],
                                 lens=np.round(c["lens"], 5).tolist(), S=np.round(c["S"], 5).tolist(),
                                 n=c["n"].tolist(), n_corners=len(corners[i]), n_dense=len(dense[i]),
                                 env_zmin_body=round(float(c["env"][:, 2].min()), 5),
                                 post_zmin_body=(round(float(c["post"][:, 2].min()), 5) if len(c["post"]) else None))
                            for i, c in enumerate(cams)])
    Path(a.out).with_suffix(".json").write_text(json.dumps(listing, indent=1))
    print(f"[floor_geom] {len(cams)} cameras, K={K} corners, corner self-check max |dz| {worst:.3e} m "
          f"({'PASS' if ok else 'FAIL'}) -> {a.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
