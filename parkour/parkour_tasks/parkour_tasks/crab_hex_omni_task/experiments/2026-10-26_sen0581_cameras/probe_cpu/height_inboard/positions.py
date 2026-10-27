"""Height-vs-inboard sweep: camera positions, facings and physical feasibility (CPU, numpy + warp).

Separates the two things S1 -> S2 changes at once (S2 is 5 cm lower AND 9 cm further inboard), all at x = 0.146
(the rear-leg / hardware M-R gap), +y = hardware right given, hwleft mirrored (y -> -y, yaw -> -yaw).

Families (lens point at the family's reference facing; swept facings pivot on the recovered mount-surface point S,
exactly as the step-7 registry does -- cameras.surface_from_lens + cameras.make_cam):
  height path, side face (n = +y), reference facing = S1's (toe 20, pitch 70), y = 0.640:
    S1   z -0.134  (step-7 S1, identical camera objects)
    H159 z -0.159
    H184 z -0.184  (path corner, built as a side-face drop bracket)
    H209 z -0.209  EXTENSION beyond the brief (reason: answers "at what height" if -0.184 does not reach S2)
    H234 z -0.234  EXTENSION (same reason; femur-pivot height -0.241)
  inboard path, belly (n = -z), reference facing = S2's (toe 20, pitch 60), z = -0.184:
    S2   y 0.550  (step-7 S2, identical camera objects)
    B580 y 0.580
    B610 y 0.610
    B640 y 0.640  (path corner, built as a belly outrigger)
  infeasible 4th corner of the 2 x 2: X (0.146, 0.55, -0.134) -- inside the chassis box; reported, never cast.
H184 and B640 are the same nominal lens point (0.146, 0.640, -0.184) on two different brackets; their lens points
differ by a few mm at non-reference facings (pivot convention), which is reported as the corner residual.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0, str(PROBE))
import cameras  # noqa: E402

cg = cameras.cg
BX, BY, BZ = cameras.BX, cameras.BY, cameras.BZ
TOES = (0, 10, 20)
PITCHES = (50, 60, 70)
FOV = "70x60"
SIDE_N = np.array([0.0, 1.0, 0.0])
BELLY_N = np.array([0.0, 0.0, -1.0])
X0 = 0.146
SCREW_OVERLAP = 0.015   # GUESS: a drop plate / outrigger must overlap the chassis surface by 15 mm to be screwed on
PLATE_T = cg.BRACKET / 2  # plate thickness modelled like the registry's bracket slab (two layers 0 / 5 mm)

FAMILIES = [
    # id,   path,      lens (+y side),               normal,   reference facing (toe, pitch)
    ("S1", "height", (X0, 0.640, -0.134), SIDE_N, (20, 70)),
    ("H159", "height", (X0, 0.640, -0.159), SIDE_N, (20, 70)),
    ("H184", "height", (X0, 0.640, -0.184), SIDE_N, (20, 70)),
    ("H209", "height+", (X0, 0.640, -0.209), SIDE_N, (20, 70)),
    ("H234", "height+", (X0, 0.640, -0.234), SIDE_N, (20, 70)),
    ("S2", "inboard", (X0, 0.550, -0.184), BELLY_N, (20, 60)),
    ("B580", "inboard", (X0, 0.580, -0.184), BELLY_N, (20, 60)),
    ("B610", "inboard", (X0, 0.610, -0.184), BELLY_N, (20, 60)),
    ("B640", "inboard", (X0, 0.640, -0.184), BELLY_N, (20, 60)),
]
FAM = {f[0]: f for f in FAMILIES}
INFEASIBLE = ("X", (X0, 0.550, -0.134))


def build():
    """all cameras: family x facing (toe x pitch) x side, 70x60. Returns list of cameras.Cam and per-family info."""
    spec = cameras.load_spec()
    sen = spec["sensor"]
    fovs = {FOV: (sen["fov_deg"]["h"], sen["fov_deg"]["v"])}
    cams, fam_info = [], {}
    for fid, path, L, n, (rt, rp) in FAMILIES:
        L = np.array(L, float)
        f, r, dn = cameras.axes(90 + rt, rp)
        S = cameras.surface_from_lens(L, n, f, r, dn)
        fam_info[fid] = dict(path=path, lens_ref=L.tolist(), normal=n.tolist(), ref_facing=[rt, rp], S=S.tolist())
        for toe, pit in itertools.product(TOES, PITCHES):
            nom = (toe, pit) == (rt, rp)
            for side, sg in (("hwright", 1.0), ("hwleft", -1.0)):
                m = np.array([1, sg, 1])
                cams.append(cameras.make_cam(fid, side, toe, pit, sg * (90 + toe), FOV, fovs, S * m, n * m, nom,
                                             L * m if nom else None))
    return cams, fam_info


def box_corners(c):
    """8 corners of the camera box (landscape: r x dn x f = 40.70 x 23.25 x 10.50 mm) in the body frame."""
    C = c.lens - c.f * 0.5 * cg.BOX[2]
    out = []
    for i, j, k in itertools.product((-0.5, 0.5), repeat=3):
        out.append(C + i * cg.BOX[0] * c.r + j * cg.BOX[1] * c.dn + k * cg.BOX[2] * c.f)
    return np.array(out)


def footprint(c):
    """box corners projected on the mount plane through S (normal n): in-plane coordinate ranges."""
    P = box_corners(c)
    n = c.n
    if abs(n[1]) > 0.5:      # side face: (x, z)
        return dict(x=(P[:, 0].min(), P[:, 0].max()), z=(P[:, 2].min(), P[:, 2].max()))
    return dict(x=(P[:, 0].min(), P[:, 0].max()), y=(P[:, 1].min(), P[:, 1].max()))


def extra_plate(c, step=0.004):
    """points of the bracket plate that must connect the registry's 10 mm bracket slab to the chassis when the box
    footprint is not on the chassis surface (side face: a drop plate below the wall's bottom edge; belly: an
    outrigger beyond the side edge). Empty when the footprint already overlaps the surface by SCREW_OVERLAP."""
    fp = footprint(c)
    sg = np.sign(c.S[1]) if abs(c.S[1]) > 1e-9 else 1.0
    xs = np.arange(fp["x"][0], fp["x"][1] + 1e-9, step)
    if abs(c.n[1]) > 0.5:
        top = -BZ + SCREW_OVERLAP
        if fp["z"][1] >= top:
            return np.zeros((0, 3))
        zs = np.arange(fp["z"][1], top + 1e-9, step)
        ys = [c.S[1], c.S[1] + sg * PLATE_T]
        return np.array([(x, y, z) for x in xs for y in ys for z in zs])
    inner = BY - SCREW_OVERLAP           # |y| the outrigger must reach back to
    ylo = min(abs(fp["y"][0]), abs(fp["y"][1]))
    if ylo <= inner:
        return np.zeros((0, 3))
    ys = np.arange(inner, ylo + 1e-9, step) * sg
    zs = [c.S[2], c.S[2] - PLATE_T]
    return np.array([(x, y, z) for x in xs for y in ys for z in zs])


def chassis_penetration(pts, tol=0.001):
    """max depth (m) of points inside the chassis box (0 if none deeper than tol)."""
    if len(pts) == 0:
        return 0.0
    d = np.minimum.reduce([BX - np.abs(pts[:, 0]), BY - np.abs(pts[:, 1]), BZ - np.abs(pts[:, 2])])
    d = d[d > tol]
    return float(d.max()) if len(d) else 0.0


def mount_description(c):
    """surface, bracket kind and lengths for one camera pose (body frame, mm)."""
    fp = footprint(c)
    if abs(c.n[1]) > 0.5:
        below = (-BZ - fp["z"][0]) * 1000           # how far the box footprint reaches below the wall bottom edge
        gap = (-BZ - fp["z"][1]) * 1000             # > 0: the whole box hangs below the wall
        if below <= 0:
            kind = "side face, flush 10 mm bracket"
            plate = 0.0
        elif gap < -SCREW_OVERLAP * 1000:
            kind = f"side face, box overhangs the belly line by {below:.0f} mm (10 mm bracket)"
            plate = 0.0
        else:
            plate = (-BZ + SCREW_OVERLAP - fp["z"][0]) * 1000
            kind = f"side-face drop plate, {plate:.0f} mm long (box top {gap:.0f} mm below the wall's bottom edge)"
        return dict(surface="side face (y = +-0.6096)", kind=kind, footprint_mm={k: [round(v * 1000, 1) for v in vv] for k, vv in fp.items()},
                    below_wall_edge_mm=round(below, 1), box_top_below_edge_mm=round(gap, 1), plate_len_mm=round(plate, 1),
                    standoff_mm=round(float(np.dot(c.lens - c.S, c.n)) * 1000, 1))
    ylo, yhi = sorted(abs(v) for v in fp["y"])
    over = (yhi - BY) * 1000
    beyond = (ylo - BY) * 1000
    if over <= 0:
        kind = "belly, flush 10 mm bracket"
        plate = 0.0
    elif ylo <= BY - SCREW_OVERLAP:
        kind = f"belly edge, box overhangs the side edge by {over:.0f} mm (10 mm bracket)"
        plate = 0.0
    else:
        plate = (yhi - (BY - SCREW_OVERLAP)) * 1000
        kind = f"belly outrigger, {plate:.0f} mm long (box inner edge {beyond:.0f} mm outboard of the belly edge)"
    return dict(surface="belly (z = -0.1588)", kind=kind, footprint_mm={k: [round(v * 1000, 1) for v in vv] for k, vv in fp.items()},
                overhang_mm=round(over, 1), box_inner_beyond_edge_mm=round(beyond, 1), plate_len_mm=round(plate, 1),
                standoff_mm=round(float(np.dot(c.lens - c.S, c.n)) * 1000, 1))


def infeasible_corner():
    """the 4th 2x2 corner (0.55, -0.134): lens + camera box at S1's / S2's facings vs the chassis box and hip plates."""
    _, L = INFEASIBLE
    L = np.array(L)
    out = dict(lens=L.tolist(), lens_inside_chassis=bool(np.all(np.abs(L) < [BX, BY, BZ])),
               lens_depth_inside_side_wall_mm=round((BY - abs(L[1])) * 1000, 1),
               lens_height_above_belly_mm=round((L[2] + BZ) * 1000, 1))
    boxes = {}
    for (t, p) in ((20, 70), (20, 60), (10, 60)):
        f, r, dn = cameras.axes(90 + t, p)
        C = L - f * 0.5 * cg.BOX[2]
        P = np.array([C + i * cg.BOX[0] * r + j * cg.BOX[1] * dn + k * cg.BOX[2] * f
                      for i, j, k in itertools.product((-0.5, 0.5), repeat=3)])
        inside = np.all(np.abs(P) < [BX, BY, BZ], axis=1)
        boxes[f"t{t}p{p}"] = dict(corners_inside_chassis=int(inside.sum()), of=8,
                                  min_corner_depth_inside_mm=round(float(np.min(np.minimum.reduce(
                                      [BX - np.abs(P[:, 0]), BY - np.abs(P[:, 1]), BZ - np.abs(P[:, 2])]))) * 1000, 1))
    out["camera_box"] = boxes
    out["verdict"] = ("INFEASIBLE: the lens is %.0f mm inside the side wall and %.0f mm above the belly, i.e. inside the "
                      "chassis box; the whole camera box is inside it too. Not cast (warp does not cull back faces, so a "
                      "cast from inside the body would be meaningless)." % (out["lens_depth_inside_side_wall_mm"],
                                                                             out["lens_height_above_belly_mm"]))
    return out


if __name__ == "__main__":
    cams, info = build()
    print(len(cams), "cameras")
    print(json.dumps(info, indent=1))
    for c in cams:
        if c.side == "hwright" and (c.toe, c.pitch) in ((10, 60), (20, 70), (20, 60)):
            md = mount_description(c)
            print(f"{c.name:28s} lens {np.round(c.lens, 4)} S {np.round(c.S, 4)} pen {chassis_penetration(c.env) * 1000:.1f} mm "
                  f"plate pts {len(extra_plate(c))} | {md['kind']}")
    print(json.dumps(infeasible_corner(), indent=1))
