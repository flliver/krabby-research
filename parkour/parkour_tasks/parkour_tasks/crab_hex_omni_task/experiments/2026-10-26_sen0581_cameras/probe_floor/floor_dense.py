"""PLAN step 9 floor-strike probe -- the DENSE terrain recheck (CPU; numpy + scipy + warp on the CPU; no Kit).

Why: the Isaac recorder (floor_hook.py) casts only the envelope's convex-hull CORNERS. That is exact for the envelope's
lowest point, but a terrain edge (block, wall, table edge) lying under the envelope between corners is missed: a point
of the bottom face over the raised side can be closer to the surface than every corner (error ~ footprint extent x
sin(tilt) for a wide block, up to the full block height for a feature narrower than the footprint).

What: for a selected set of (state, camera) pairs, every DENSE envelope point (results/envelopes.npz ``dense``: box +
10 mm bracket on a <= 4 mm surface grid, + S4's post) is posed from the recorded root pose and cast straight down
(world -z, from 5 m above the point, as floor_hook) on the run's dumped terrain mesh; inside a kinematic table's
footprint (part c) the terrain z is max(mesh, table top), as floor_hook. Per pair: the dense clearance = min over points
of (point z - terrain z below it) [NEGATIVE = protrusion depth: the camera has no collider], the point that attains
it, and the RELIEF = max - min of the terrain z under the points (the local terrain range inside the envelope footprint).

Selection (``select_pairs``) is RIGOROUS, not a heuristic on the corner value: a pair is re-cast when its LOWER BOUND
  lb = (lowest envelope z = min corner z) - (an upper bound of the terrain z anywhere under the footprint)
is below ``screen`` (default 60 mm), so every pair NOT re-cast has a dense clearance >= screen (its corner value is kept
and is an upper bound on the dense one). The terrain upper bound is a max-filtered raster of the mesh VERTEX heights:
a planar triangle's surface never exceeds its highest vertex, and every triangle with an XY span <= L_TRI (measured;
the few larger ones are flat skirt / ground plates, folded in as a global ``big_z``) that lies under a footprint disk
of radius rho has all its vertices within rho + L_TRI of the disk centre. Pairs with corner c_min < screen are
therefore always re-cast (lb <= c_min), and so are table-row pairs whose footprint disk crosses the table's edge
(``table_edge``; whatever their clearance) and, for part b, every pair (``all_pairs``) so the relief is known everywhere.

Validated by ``selftest()`` (python -B floor_dense.py --selftest): a synthetic block edge under a tilted envelope gives
a corner clearance > 0 (and one case > 60 mm) with a dense clearance < 0; the selection picks it; the corner points'
own casts reproduce the corner value.
"""
from __future__ import annotations

import math
import time
from multiprocessing import get_context

import numpy as np

L_TRI = 0.25          # m: triangles with an XY span above this are "big" (their max vertex z is a global bound)
G_RASTER = 0.05       # m: raster cell of the vertex-height bound
CHUNK_PAIRS = 20000   # pairs per worker job (split also at segment boundaries -> a compact crop)
SUB_POINTS = 1_500_000


# ===================================================================================== geometry
def qmat(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(q.shape[:-1] + (3, 3))


def envelope_disks(corners, ncorn):
    """per camera: body-frame footprint centre (corner mean) and 3-D radius about it (bounds the horizontal radius)."""
    C = corners.shape[0]
    ctr = np.zeros((C, 3))
    rho = np.zeros(C)
    for c in range(C):
        p = corners[c, :int(ncorn[c])]
        ctr[c] = p.mean(0)
        rho[c] = float(np.linalg.norm(p - ctr[c], axis=1).max())
    return ctr, rho


class TerrainBound:
    """upper bound of the terrain z under any XY disk (centre, radius <= rho_max)."""

    def __init__(self, P, T, rho_max, g=G_RASTER, L=L_TRI):
        P = np.asarray(P, np.float32)
        T = np.asarray(T, np.int64).reshape(-1, 3)
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        del a, b, c
        span = (hi[:, :2] - lo[:, :2]).max(1)
        big = span > L
        self.n_big = int(big.sum())
        self.big_z = float(hi[big, 2].max()) if big.any() else -math.inf
        self.small_span_max = float(span[~big].max()) if (~big).any() else 0.0
        self.tri_lo, self.tri_hi = lo[:, :2].copy(), hi[:, :2].copy()      # for the worker crops
        self.g, self.L, self.rho_max = float(g), float(L), float(rho_max)
        self.x0, self.y0 = float(P[:, 0].min()) - g, float(P[:, 1].min()) - g
        nx = int(math.ceil((float(P[:, 0].max()) + g - self.x0) / g)) + 1
        ny = int(math.ceil((float(P[:, 1].max()) + g - self.y0) / g)) + 1
        ix = np.clip(((P[:, 0] - self.x0) / g).astype(np.int64), 0, nx - 1)
        iy = np.clip(((P[:, 1] - self.y0) / g).astype(np.int64), 0, ny - 1)
        R0 = np.full(nx * ny, -np.inf, np.float32)
        np.maximum.at(R0, ix * ny + iy, P[:, 2])
        R0 = R0.reshape(nx, ny)
        r = int(math.ceil((L + rho_max) / g)) + 1
        from scipy.ndimage import maximum_filter  # noqa: PLC0415
        Rw = maximum_filter(R0, size=2 * r + 1, mode="constant", cval=-np.inf)
        self.R = np.maximum(Rw, np.float32(self.big_z))
        self.nx, self.ny, self.r = nx, ny, r

    def hub(self, xy):
        """(..., 2) disk centres -> (...) upper bound of the terrain z under the disk; +inf off the raster."""
        ix = np.floor((xy[..., 0] - self.x0) / self.g).astype(np.int64)
        iy = np.floor((xy[..., 1] - self.y0) / self.g).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.full(ix.shape, np.inf, np.float64)
        out[ok] = self.R[ix[ok], iy[ok]]
        return out

    def info(self):
        return dict(raster_cell_m=self.g, small_tri_span_bound_m=self.L, small_tri_span_max_m=round(self.small_span_max, 4),
                    n_big_tris=self.n_big, big_tri_max_z_m=self.big_z, filter_radius_cells=self.r,
                    rho_max_m=round(self.rho_max, 4), raster=[self.nx, self.ny])


# ===================================================================================== table
def table_frames(table, env_of_state, k_of_state=None):
    """per state: table centre, rotation (body->world), size, top z; None without a table.

    With a per-step pose (``pos_t`` / ``quat_t``, (K, E, .), the hook's ``table_pos_w_t``) and ``k_of_state`` given,
    each state uses the table pose of its own step; otherwise the step-0 pose of its env.
    """
    if table is None:
        return None
    e = np.asarray(env_of_state)
    if k_of_state is not None and "pos_t" in table:
        k = np.asarray(k_of_state)
        pos = table["pos_t"][k, e]
        Rt = qmat(table["quat_t"][k, e])
    else:
        pos = table["pos"][e]
        Rt = qmat(table["quat"][e])
    sz = np.asarray(table["size"], np.float64)
    top = pos[:, 2] + sz[2] / 2
    return dict(pos=pos, R=Rt, size=sz, top=top)


# ===================================================================================== selection
def select_pairs(rp, R, cmin_m, corners, ncorn, bound: TerrainBound, screen_m, tframes=None, all_pairs=False,
                 table_row_min_top=-1.0, chunk=20000):
    """-> dict(mask (N,C) bool, lb (N,C) float32 m, why counts). rp (N,3), R (N,3,3), cmin_m (N,C) the corner c_min."""
    N, C = cmin_m.shape
    ctr, rho = envelope_disks(corners, ncorn)
    mask = np.zeros((N, C), bool)
    lb_all = np.full((N, C), np.inf, np.float32)
    edge_all = np.zeros((N, C), bool)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Rz = R[s0:s1, 2, :]                                                  # (n,3)
        zlow = rp[s0:s1, 2:3] + np.einsum("nj,ckj->nck", Rz, corners).min(2)  # (n,C) lowest envelope z (a corner)
        cw = rp[s0:s1, None, :] + np.einsum("nij,cj->nci", R[s0:s1], ctr)   # (n,C,3) footprint centres
        H = bound.hub(cw[..., :2])
        edge = np.zeros_like(H, bool)
        if tframes is not None:
            sx, sy, _ = tframes["size"]
            loc = np.einsum("nji,ncj->nci", tframes["R"][s0:s1], cw - tframes["pos"][s0:s1, None, :])
            ax, ay = np.abs(loc[..., 0]), np.abs(loc[..., 1])
            touch = (ax <= sx / 2 + rho[None]) & (ay <= sy / 2 + rho[None])          # disk overlaps the table
            inside = (ax <= sx / 2 - rho[None]) & (ay <= sy / 2 - rho[None])          # disk fully over the table
            top = tframes["top"][s0:s1, None]
            H = np.where(touch, np.maximum(H, top), H)
            edge = touch & ~inside & (top > table_row_min_top)
        lb = zlow - H
        lb_all[s0:s1] = lb
        edge_all[s0:s1] = edge
        m = (lb < screen_m) | edge
        if all_pairs:
            m[:] = True
        mask[s0:s1] = m
    cm = np.where(np.isfinite(cmin_m), cmin_m, np.inf)
    why = dict(n_pairs=int(N * C), n_selected=int(mask.sum()), all_pairs=bool(all_pairs), screen_mm=screen_m * 1000,
               n_cmin_below_screen=int((cm < screen_m).sum()),
               n_lb_below_screen=int((lb_all < screen_m).sum()),
               n_lb_only=int(((lb_all < screen_m) & ~(cm < screen_m)).sum()),
               n_table_edge=int(edge_all.sum()), n_table_edge_only=int((edge_all & ~(lb_all < screen_m)).sum()),
               lb_le_cmin_violations=int((lb_all > cm + 1e-4).sum()))
    return dict(mask=mask, lb=lb_all, why=why)


# ===================================================================================== the casts
_D: dict = {}


def _dinit():
    import warp as wp  # noqa: PLC0415

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")

    @wp.kernel
    def down(mid: wp.uint64, s: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_ray(mid, s[i], wp.vec3(0.0, 0.0, -1.0), 1.0e6)
        if q.result:
            out[i] = s[i][2] - q.t
        else:
            out[i] = wp.nan

    _D.update(wp=wp, down=down)


def _cast(mesh, starts):
    wp = _D["wp"]
    out = wp.zeros(len(starts), dtype=float, device="cpu")
    wp.launch(_D["down"], dim=len(starts), inputs=[mesh.id, wp.array(starts.astype(np.float32), dtype=wp.vec3,
                                                                       device="cpu"), out], device="cpu")
    return out.numpy().astype(np.float64)


def _dense_job(job):
    j0, j1 = job
    wp = _D["wp"]
    pn, pc = _D["pn"][j0:j1], _D["pc"][j0:j1]
    rp, R, dense, rho, ctr = _D["rp"], _D["R"], _D["dense"], _D["rho"], _D["ctr"]
    cw = rp[pn] + np.einsum("nij,nj->ni", R[pn], ctr[pc])
    rr = rho[pc] + 0.02
    bx0, bx1 = float((cw[:, 0] - rr).min()), float((cw[:, 0] + rr).max())
    by0, by1 = float((cw[:, 1] - rr).min()), float((cw[:, 1] + rr).max())
    lo, hi = _D["tri_lo"], _D["tri_hi"]
    sel = (hi[:, 0] >= bx0) & (lo[:, 0] <= bx1) & (hi[:, 1] >= by0) & (lo[:, 1] <= by1)
    T = _D["T"][sel]
    n = j1 - j0
    dmin = np.full(n, np.inf, np.float32)
    darg = np.full(n, -1, np.int32)
    relief = np.full(n, np.nan, np.float32)
    nmiss = np.zeros(n, np.int32)
    mesh = None
    if len(T):
        u, inv = np.unique(T.ravel(), return_inverse=True)
        mesh = wp.Mesh(points=wp.array(_D["P"][u].astype(np.float32), dtype=wp.vec3, device="cpu"),
                       indices=wp.array(inv.astype(np.int32), dtype=wp.int32, device="cpu"))
    tf = _D["tframes"]
    for c in np.unique(pc):
        rows = np.flatnonzero(pc == c)
        pts_b = dense[c]
        step = max(1, SUB_POINTS // len(pts_b))
        for r0 in range(0, len(rows), step):
            rw = rows[r0:r0 + step]
            ns = pn[rw]
            W = rp[ns][:, None, :] + np.einsum("nij,mj->nmi", R[ns], pts_b)          # (m, P, 3)
            if mesh is not None:
                st = W.reshape(-1, 3).copy()
                st[:, 2] += 5.0
                h = _cast(mesh, st).reshape(W.shape[:2])
            else:
                h = np.full(W.shape[:2], np.nan)
            if tf is not None:
                sx, sy, sz = tf["size"]
                loc = np.einsum("nji,nmj->nmi", tf["R"][ns], W - tf["pos"][ns][:, None, :])
                inside = (np.abs(loc[..., 0]) <= sx / 2) & (np.abs(loc[..., 1]) <= sy / 2) & (loc[..., 2] >= -sz / 2)
                h = np.where(inside, np.fmax(h, tf["top"][ns][:, None]), h)
            clr = W[..., 2] - h
            clr = np.where(np.isfinite(clr), clr, np.inf)
            dmin[rw] = clr.min(1)
            darg[rw] = clr.argmin(1)
            fin = np.isfinite(h)
            nmiss[rw] = (~fin).sum(1)
            hmax = np.where(fin, h, -np.inf).max(1)
            hmin = np.where(fin, h, np.inf).min(1)
            relief[rw] = np.where(fin.any(1), hmax - hmin, np.nan)
    return j0, j1, dmin, darg, relief, nmiss, int(sel.sum())


def dense_recheck(rp, R, seg_of_state, mask, dense, corners, ncorn, mesh_P, mesh_T, bound: TerrainBound,
                  tframes=None, nproc=16, label=""):
    """casts every selected pair; returns dict(pn, pc, dmin (m), darg, relief (m), nmiss, info)."""
    t0 = time.time()
    pn, pc = np.nonzero(mask)
    order = np.lexsort((pc, pn))
    pn, pc = pn[order], pc[order]
    jobs = []
    if len(pn):
        seg = np.asarray(seg_of_state)[pn]
        cut = np.flatnonzero(np.diff(seg) != 0) + 1
        bounds = np.concatenate([[0], cut, [len(pn)]])
        for a, b in zip(bounds[:-1], bounds[1:]):
            for s in range(int(a), int(b), CHUNK_PAIRS):
                jobs.append((s, min(int(b), s + CHUNK_PAIRS)))
    ctr, rho = envelope_disks(corners, ncorn)
    _D.update(pn=pn, pc=pc, rp=rp, R=R, dense=dense, rho=rho, ctr=ctr, P=np.asarray(mesh_P, np.float32),
              T=np.asarray(mesh_T, np.int64).reshape(-1, 3), tri_lo=bound.tri_lo, tri_hi=bound.tri_hi, tframes=tframes)
    n = len(pn)
    dmin = np.full(n, np.inf, np.float32)
    darg = np.full(n, -1, np.int32)
    relief = np.full(n, np.nan, np.float32)
    nmiss = np.zeros(n, np.int32)
    npts = int(sum(len(dense[c]) for c in pc)) if n else 0
    tris = []
    if jobs:
        ctx = get_context("fork")
        with ctx.Pool(min(nproc, len(jobs)), initializer=_dinit) as pool:
            for j0, j1, dm, da, rl, nm, nt in pool.imap_unordered(_dense_job, jobs):
                dmin[j0:j1], darg[j0:j1], relief[j0:j1], nmiss[j0:j1] = dm, da, rl, nm
                tris.append(nt)
    for k in ("pn", "pc", "rp", "R", "dense", "P", "T", "tri_lo", "tri_hi", "tframes"):
        _D.pop(k, None)
    info = dict(n_pairs_cast=int(n), n_rays=npts, n_jobs=len(jobs), crop_tris_max=int(max(tris)) if tris else 0,
                wall_s=round(time.time() - t0, 1))
    print(f"[read_floor] {label}: dense terrain recheck {n} pairs, {npts:.3g} rays, {len(jobs)} jobs in "
          f"{info['wall_s']} s", flush=True)
    return dict(pn=pn, pc=pc, dmin=dmin, darg=darg, relief=relief, nmiss=nmiss, info=info)


# ===================================================================================== self-test (synthetic edge)
def _box_mesh(H, e, ground=5.0):
    """flat ground z=0 over |x|,|y| <= ground plus a block x in [e, e+1], |y| <= 1, top z = H (top + 4 walls)."""
    V = [(-ground, -ground, 0), (ground, -ground, 0), (ground, ground, 0), (-ground, ground, 0)]
    F = [(0, 1, 2), (0, 2, 3)]
    x0, x1, y0, y1 = e, e + 1.0, -1.0, 1.0
    b = len(V)
    V += [(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H), (x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
    F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    for i in range(4):
        j = (i + 1) % 4
        F += [(b + 4 + i, b + 4 + j, b + j), (b + 4 + i, b + j, b + i)]
    return np.asarray(V, np.float32), np.asarray(F, np.int32)


def selftest(env_npz, nproc=2):
    """a synthetic block edge under a tilted envelope: corners say clear, the dense recheck says strike."""
    ev = np.load(env_npz)
    names = [str(s) for s in ev["names"]]
    off = ev["dense_off"]
    dense = [ev["dense"][off[i]:off[i + 1]].astype(np.float64) for i in range(len(names))]
    corners, ncorn = ev["corners"].astype(np.float64), ev["n_corners"]
    rng = np.random.default_rng(3)
    found = {}
    # search: random tilts; for each camera, put a block edge (x = e, block on +x) under the envelope and choose the
    # block height so the dense min is -5 mm; keep the FIRST case where every corner clears, and the case with the
    # LARGEST corner clearance (how far a corners-only reading can be off; >= 60 mm would escape a c_min < 60 mm screen)
    n_valid = 0
    for trial in range(100000):
        roll, pitch, yaw = rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(-math.pi, math.pi)
        cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
        Rm = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                       [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                       [-sp, cp * sr, cp * cr]])
        c = int(rng.integers(len(names)))
        Wd = dense[c] @ Rm.T
        Wc = corners[c, :int(ncorn[c])] @ Rm.T
        xs = np.sort(Wd[:, 0])
        e = float(rng.uniform(xs[len(xs) // 10], xs[-len(xs) // 10]))
        # root z so the lowest point sits z0 above the ground
        z0 = float(rng.uniform(0.005, 0.15))
        dz = z0 - Wd[:, 2].min()
        over = Wd[:, 0] >= e
        if not over.any() or over.all():
            continue
        H = float((Wd[over, 2] + dz).min()) + 0.005                         # dense min over the block = -5 mm
        if H <= 0.0 or H > 0.3:
            continue
        hc = np.where(Wc[:, 0] >= e, H, 0.0)
        cmin = float((Wc[:, 2] + dz - hc).min())
        if cmin <= 0.0:
            continue
        n_valid += 1
        rec = dict(cam=c, name=names[c], R=Rm, root=np.array([0.0, 0.0, dz]), e=e, H=H, cmin_expected=cmin)
        found.setdefault("first", rec)
        if cmin > found.get("largest_corner_clearance", {}).get("cmin_expected", -1.0):
            found["largest_corner_clearance"] = rec
    if not found:
        raise SystemExit("selftest: no synthetic case found")
    out = {}
    for key, f in found.items():
        P, T = _box_mesh(f["H"], f["e"])
        c = f["cam"]
        rp = f["root"][None]
        R = f["R"][None]
        # the corner value as floor_hook computes it (corners only), by the same CPU cast
        _dinit()
        wp = _D["wp"]
        mesh = wp.Mesh(points=wp.array(P, dtype=wp.vec3, device="cpu"),
                       indices=wp.array(T.ravel(), dtype=wp.int32, device="cpu"))
        Wc = rp[0] + corners[c, :int(ncorn[c])] @ R[0].T
        st = Wc.copy()
        st[:, 2] += 5.0
        hcorn = _cast(mesh, st)
        cmin_corner = float((Wc[:, 2] - hcorn).min())
        cmin_all = np.full((1, len(names)), np.inf)
        cmin_all[0, c] = cmin_corner
        bound = TerrainBound(P, T, envelope_disks(corners, ncorn)[1].max())
        sel = select_pairs(rp, R, cmin_all, corners, ncorn, bound, 0.060)
        only = np.zeros_like(sel["mask"])
        only[0, c] = sel["mask"][0, c]
        res = dense_recheck(rp, R, np.zeros(1, int), only, dense, corners, ncorn, P, T, bound, nproc=nproc,
                            label=f"selftest {key}")
        dm = float(res["dmin"][0]) if len(res["dmin"]) else math.inf
        ok = (cmin_corner > 0) and bool(sel["mask"][0, c]) and dm < 0 and abs(dm + 0.005) < 1e-4
        out[key] = dict(camera=f["name"], block_edge_x_m=round(f["e"], 5), block_h_m=round(f["H"], 5),
                        corner_clearance_mm=round(cmin_corner * 1000, 3),
                        corner_expected_mm=round(f["cmin_expected"] * 1000, 3),
                        lower_bound_mm=round(float(sel["lb"][0, c]) * 1000, 3), selected=bool(sel["mask"][0, c]),
                        dense_clearance_mm=round(dm * 1000, 3), dense_expected_mm=-5.0,
                        relief_mm=round(float(res["relief"][0]) * 1000, 3) if len(res["relief"]) else None,
                        would_corner_screen_60mm_select=bool(cmin_corner < 0.060), pass_=bool(ok))
    # the same edge as a stand-net TABLE (part c's rule): flat ground mesh only, a kinematic table box whose top is H
    # and whose -x edge is at x = e; the corners' table rule (floor_hook) vs the dense one, and the table-edge selection
    f = found["first"]
    c = f["cam"]
    rp, R = f["root"][None], f["R"][None]
    P, T = _box_mesh(-1.0, 50.0)                                    # the block is far away and below the ground
    sx, sy, sz = 1.0, 2.0, f["H"] + 0.5
    tq = np.array([[1.0, 0.0, 0.0, 0.0]])
    table = dict(pos=np.array([[f["e"] + sx / 2, 0.0, f["H"] - sz / 2]]), quat=tq, size=np.array([sx, sy, sz]))
    tf = table_frames(table, np.zeros(1, int))
    Wc = rp[0] + corners[c, :int(ncorn[c])] @ R[0].T
    loc = Wc - table["pos"][0]
    inside = (np.abs(loc[:, 0]) <= sx / 2) & (np.abs(loc[:, 1]) <= sy / 2) & (loc[:, 2] >= -sz / 2)
    hc = np.where(inside, np.fmax(0.0, f["H"]), 0.0)
    cmin_corner = float((Wc[:, 2] - hc).min())
    cmin_all = np.full((1, len(names)), np.inf)
    cmin_all[0, c] = cmin_corner
    bound = TerrainBound(P, T, envelope_disks(corners, ncorn)[1].max())
    sel = select_pairs(rp, R, cmin_all, corners, ncorn, bound, 0.060, tframes=tf)
    only = np.zeros_like(sel["mask"])
    only[0, c] = sel["mask"][0, c]
    res = dense_recheck(rp, R, np.zeros(1, int), only, dense, corners, ncorn, P, T, bound, tframes=tf, nproc=nproc,
                        label="selftest table_edge")
    dm = float(res["dmin"][0]) if len(res["dmin"]) else math.inf
    edge = bool(sel["why"]["n_table_edge"] > 0)
    ok = cmin_corner > 0 and bool(sel["mask"][0, c]) and edge and abs(dm + 0.005) < 1e-4
    out["table_edge"] = dict(camera=f["name"], table_edge_x_m=round(f["e"], 5), table_top_m=round(f["H"], 5),
                             corner_clearance_mm=round(cmin_corner * 1000, 3),
                             lower_bound_mm=round(float(sel["lb"][0, c]) * 1000, 3), selected=bool(sel["mask"][0, c]),
                             table_edge_selected=edge, dense_clearance_mm=round(dm * 1000, 3), dense_expected_mm=-5.0,
                             pass_=bool(ok))
    out["search"] = dict(trials=100000, valid_cases=n_valid, pass_=True)
    return out


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    if "--selftest" in sys.argv:
        r = selftest(here / "results" / "envelopes.npz")
        r["pass"] = all(v["pass_"] for v in r.values())
        r["complete"] = True
        (here / "results" / "floor_dense_selftest.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["pass"] else 1)
