"""Camera registry for the CPU probe, built ONLY from cameras_s81.yaml (re-run after any spec change).

Conventions (spec frames.rotation_rule, omni_student_spec.expected_axes):
  optical axis f = (cos p cos y, cos p sin y, -sin p), image right r = (sin y, -cos y, 0), image down = f x r;
  y = azimuth in the body frame (0 = +x, 90 = +y), p = pitch down; roll 0 = landscape (70 deg axis horizontal).
Side mounts: hwright (+y) yaw = 90 + toe, hwleft (-y) mirror y -> -y, yaw -> -(90 + toe).
End mounts: hwrear (+x face) yaw 0, hwfront (-x face) yaw 180 (lens_hwrear / lens_hwfront).
Mount surface: the spec gives the NOMINAL lens point. The mounting surface point S and outward normal n are
recovered by inverting research/geometry/cam_geometry.place_camera at the nominal orientation
(lens = S + n (bracket + box extent along n) + f * box_depth / 2), n chosen from the body face the lens
sits beyond (|x| > BX -> +-x end face; |y| > BY -> +-y side face; z < -BZ -> belly / drop post).
Swept orientations keep S fixed (the camera pivots on its bracket), so the lens moves by a few mm.
If S lies more than 5 mm below the belly plane it is the foot of a drop post from the belly (S4).
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
SPEC = CAMP / "cameras_s81.yaml"
sys.path.insert(0, str(CAMP / "research" / "geometry"))
import cam_geometry as cg  # noqa: E402  (verified body-frame model; place_camera, SDF links)

BX, BY, BZ = cg.BX, cg.BY, cg.BZ
POST_HALF = 0.010   # drop post modelled as a 20 x 20 mm square column (GUESS; the post is not specified)


def load_spec(path=SPEC):
    return yaml.safe_load(open(path))


def axes(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    r = np.array([math.sin(y), -math.cos(y), 0.0])
    dn = np.cross(f, r)
    return f, r, dn


def _check_axes():
    """cross-check against the repo's own spec helper (pure python)."""
    p = CAMP.parents[1] / "config" / "crab_hex" / "omni_student_spec.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("omni_student_spec_probe", p)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # pragma: no cover
        return f"skipped ({e!r})"
    worst = 0.0
    for yw, pt in itertools.product((-110, -90, 0, 30, 90, 110, 180), (40, 55, 60, 80)):
        ex = mod.expected_axes(yw, pt)
        f, r, dn = axes(yw, pt)
        worst = max(worst, np.abs(f - ex["forward"]).max(), np.abs(r - ex["right"]).max(), np.abs(dn - ex["down"]).max())
        q = mod.camera_quat(yw, pt)
        ba = mod.body_axes(q)
        worst = max(worst, np.abs(f - ba["forward"]).max(), np.abs(r - ba["right"]).max(), np.abs(dn - ba["down"]).max())
    return worst


def face_normal(lens):
    x, y, z = lens
    if abs(x) > BX + 1e-6:
        return np.array([math.copysign(1.0, x), 0.0, 0.0])
    if abs(y) > BY + 1e-6:
        return np.array([0.0, math.copysign(1.0, y), 0.0])
    if z < -BZ - 1e-6:
        return np.array([0.0, 0.0, -1.0])
    if z > BZ + 1e-6:
        return np.array([0.0, 0.0, 1.0])
    raise ValueError(f"lens {lens} inside the body box")


def ext_along(n, f, r, dn):
    return sum(0.5 * s * abs(float(np.dot(a, n))) for s, a in zip((cg.BOX[0], cg.BOX[1], cg.BOX[2]), (r, dn, f)))


def surface_from_lens(lens, n, f, r, dn):
    return np.asarray(lens, float) - f * 0.5 * cg.BOX[2] - n * (cg.BRACKET + ext_along(n, f, r, dn))


@dataclass
class Cam:
    name: str            # unique: <mount>|<side>|t<toe>|p<pitch>|<fov>
    mount: str           # S0..S4, E1, E2, C0s, C0e
    side: str            # hwright / hwleft / hwrear / hwfront
    toe: float
    pitch: float
    yaw: float           # azimuth
    fov: str             # '70x60' or '66.6sq'
    hfov: float
    vfov: float
    S: np.ndarray
    n: np.ndarray
    lens: np.ndarray
    f: np.ndarray
    r: np.ndarray
    dn: np.ndarray
    env: np.ndarray = field(repr=False)      # box + bracket envelope points (body frame)
    post: np.ndarray = field(repr=False)     # drop-post sample points (may be empty)
    nominal: bool = False
    lens_spec_err_mm: float = 0.0


def post_points(S, n):
    """square column from the belly plane down to S (only for belly mounts with S below the belly)."""
    if n[2] > -0.5 or S[2] > -BZ - 0.005:
        return np.zeros((0, 3))
    zs = np.arange(-BZ, S[2] - 1e-9, -0.004)
    g = np.linspace(-POST_HALF, POST_HALF, 6)
    pts = [(S[0] + a, S[1] + b, z) for z in zs for a in g for b in g
           if abs(abs(a) - POST_HALF) < 1e-9 or abs(abs(b) - POST_HALF) < 1e-9]
    return np.array(pts)


def make_cam(mount, side, toe, pitch, yaw, fovname, fovs, S, n, nominal, spec_lens=None):
    f, r, dn = axes(yaw, pitch)
    C, lens, env, ext = cg.place_camera(S, n, f, r, dn, False)
    hf, vf = fovs[fovname]
    err = 0.0 if spec_lens is None else float(np.linalg.norm(lens - spec_lens) * 1000)
    nm = f"{mount}|{side}|t{toe:g}|p{pitch:g}|{fovname}"
    return Cam(nm, mount, side, toe, pitch, yaw, fovname, hf, vf, S, n, lens, f, r, dn, env, post_points(S, n),
               nominal, err)


def build(spec=None, sweep=True, fov_names=("70x60", "66.6sq")):
    """all cameras: sides S* x toe x pitch x {hwright, hwleft}; ends E* x pitch x {hwrear, hwfront}; C0 (4)."""
    spec = spec or load_spec()
    sen = spec["sensor"]
    fovs = {"70x60": (sen["fov_deg"]["h"], sen["fov_deg"]["v"]),
            "66.6sq": (sen["fov_alt_deg"]["h"], sen["fov_alt_deg"]["v"])}
    cands = spec["candidates"]
    sw = cands["sweeps"]
    toes = sw["toe_deg"] if sweep else []
    pitches = sw["pitch_deg"] if sweep else []
    cams, mounts = [], {}
    for mid, c in cands.items():
        if not isinstance(c, dict) or "spot" not in c:
            continue
        if "lens" in c:   # side mount, +y given
            L = np.array(c["lens"], float)
            f, r, dn = axes(90 + c["toe_deg"], c["pitch_deg"])
            n = face_normal(L)
            S = surface_from_lens(L, n, f, r, dn)
            mounts[mid] = dict(kind="side", lens_spec=L.tolist(), S=S.tolist(), n=n.tolist(),
                               toe=c["toe_deg"], pitch=c["pitch_deg"], spot=c["spot"])
            combos = {(c["toe_deg"], c["pitch_deg"])} | set(itertools.product(toes, pitches))
            for (toe, pit), fv in itertools.product(sorted(combos), fov_names):
                nom = (toe, pit) == (c["toe_deg"], c["pitch_deg"])
                for side, sg in (("hwright", 1.0), ("hwleft", -1.0)):
                    Sm = S * np.array([1, sg, 1])
                    nm_ = n * np.array([1, sg, 1])
                    yaw = sg * (90 + toe)
                    Ls = L * np.array([1, sg, 1]) if nom else None
                    cams.append(make_cam(mid, side, toe, pit, yaw, fv, fovs, Sm, nm_, nom, Ls))
        else:             # end mount
            Lr = np.array(c["lens_hwrear"], float)
            Lf = np.array(c["lens_hwfront"], float)
            mounts[mid] = dict(kind="end", lens_spec_hwrear=Lr.tolist(), lens_spec_hwfront=Lf.tolist(),
                               pitch=c["pitch_deg"], spot=c["spot"])
            pits = sorted({c["pitch_deg"]} | set(pitches))
            for pit, fv in itertools.product(pits, fov_names):
                nom = pit == c["pitch_deg"]
                for side, L, yaw in (("hwrear", Lr, 0.0), ("hwfront", Lf, 180.0)):
                    f, r, dn = axes(yaw, c["pitch_deg"])
                    n = face_normal(L)
                    S = surface_from_lens(L, n, f, r, dn)
                    mounts[mid][f"S_{side}"] = S.tolist()
                    cams.append(make_cam(mid, side, 0, pit, yaw, fv, fovs, S, n, nom, L if nom else None))
    # C0 control (spec rigs.control): sides (0.146, +-0.645, 0.10) yaw +-90 pitch 54; ends at the E2 lenses, pitch 55
    e2 = cands["E2"]
    c0 = [("C0s", "hwright", np.array([0.146, 0.645, 0.10]), 90.0, 54.0),
          ("C0s", "hwleft", np.array([0.146, -0.645, 0.10]), -90.0, 54.0),
          ("C0e", "hwrear", np.array(e2["lens_hwrear"], float), 0.0, 55.0),
          ("C0e", "hwfront", np.array(e2["lens_hwfront"], float), 180.0, 55.0)]
    for fv in fov_names:
        for mid, side, L, yaw, pit in c0:
            f, r, dn = axes(yaw, pit)
            n = face_normal(L)
            S = surface_from_lens(L, n, f, r, dn)
            cams.append(make_cam(mid, side, 0, pit, yaw, fv, fovs, S, n, True, L))
    mounts["C0"] = dict(kind="control", rule=spec["rigs"]["control"])
    return cams, mounts, fovs


def rigs_nominal(cams, spec=None, fov="70x60"):
    """R_<S>_<E> (S in S1..S4, E in E1, E2) at nominal angles + C0; K order side_hwleft, side_hwright,
    end_hwfront, end_hwrear (spec rigs)."""
    idx = {c.name: i for i, c in enumerate(cams)}
    nom = {(c.mount, c.side, c.fov): c.name for c in cams if c.nominal}
    out = {}
    for s in ("S1", "S2", "S3", "S4"):
        for e in ("E1", "E2"):
            out[f"R_{s}_{e}"] = [idx[nom[(s, "hwleft", fov)]], idx[nom[(s, "hwright", fov)]],
                                 idx[nom[(e, "hwfront", fov)]], idx[nom[(e, "hwrear", fov)]]]
    out["C0"] = [idx[nom[("C0s", "hwleft", fov)]], idx[nom[("C0s", "hwright", fov)]],
                 idx[nom[("C0e", "hwfront", fov)]], idx[nom[("C0e", "hwrear", fov)]]]
    return out


if __name__ == "__main__":
    print("axes vs omni_student_spec max |diff|:", _check_axes())
    cams, mounts, fovs = build()
    print(len(cams), "cameras")
    for mid, m in mounts.items():
        print(mid, {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in m.items() if k != "spot"})
    for c in cams:
        if c.nominal and c.fov == "70x60":
            print(f"{c.name:32s} lens {np.round(c.lens, 4)} (spec err {c.lens_spec_err_mm:.2f} mm) S {np.round(c.S, 4)} "
                  f"n {c.n} env_zmin {c.env[:, 2].min():.4f} post {len(c.post)} inside_body "
                  f"{bool(np.all(np.abs(c.lens) < [BX, BY, BZ]))}")
