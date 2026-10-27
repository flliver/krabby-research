"""Warp (CPU) ray casting against the FK-posed crab.usda link meshes + the local ground plane, and the per-frame
metrics of the step-7 probe. Everything is in the BODY frame (cameras are body-fixed; meshes and the ground plane
move). One `Frame` evaluation scores every camera and every rig for all 12 sensor-envelope variants.
"""
from __future__ import annotations

import math
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only: warp must never touch the GPU in this probe

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from usd_model import LEG_TAGS, LINKS, CrabModel

GROUND = len(LINKS)          # 25
NONE = -1
NPIX = 100
TMAX = 3.6                   # >= 2.5 m planar at the image corner
NEARS = (0.15, 0.20)
FARS = (1.5, 2.0, 2.5)
MODELS = ("radial", "planar")
VARIANTS = [(n, f, m) for n in NEARS for f in FARS for m in MODELS]   # 12
EDGE_JUMP = 0.05             # spec mixed_pixels.edge_jump_m
TIB_DISTAL = 0.30
GRID = 0.03                  # ground-point spacing for bands / rings
RING_R = 0.30
BAND = (0.14, 0.84, 0.6)     # spec travel_direction_ground_band: 0.14-0.84 m ahead of the leading face, |lat| <= 0.6
BAND_Y_LAT = 0.36            # ... and |x| <= 0.36 for the y faces (spec revision 2026-10-27 01:26)
CLR_SKIP = 0.12              # envelope-to-link distances above this are recorded as a lower bound

FOOT_CLASSES = ("visible", "near_invalid", "beyond_far", "leg_occluded", "body_occluded", "not_in_view")
PX100 = ("ground_valid", "ground_beyond_far", "ground_near", "leg_valid", "leg_near", "leg_beyond_far", "body",
         "none", "leg_clean", "leg_mixed")
PX50 = ("leg_any50", "leg_clean50", "leg_mixed50", "ground_clean50")
FACES = ("+x", "-x", "+y", "-y")
M_NAMES = (list(PX100) + list(PX50) + [f"footcls_{t}" for t in LEG_TAGS] + [f"footvis50_{t}" for t in LEG_TAGS]
           + [f"padpx_{t}" for t in LEG_TAGS] + [f"tibpt_{t}" for t in LEG_TAGS] + [f"tibpx_{t}" for t in LEG_TAGS]
           + [f"band_{f}" for f in FACES] + [f"ring_{t}" for t in LEG_TAGS])
RIG_NAMES = ([f"footvis_{t}" for t in LEG_TAGS] + [f"footvis50_{t}" for t in LEG_TAGS] + [f"tibpt_{t}" for t in LEG_TAGS]
             + [f"band_{f}" for f in FACES] + [f"ring_{t}" for t in LEG_TAGS])
CLR_NAMES = ("Hip", "Femur", "Tibia", "Footpad", "any_leg", "post_any_leg")


def link_id(tag, kind):
    return LINKS.index(f"{tag}_{kind}")


PAD_IDS = np.array([link_id(t, "Footpad") for t in LEG_TAGS])
TIB_IDS = np.array([link_id(t, "Tibia") for t in LEG_TAGS])


def pixel_dirs(c):
    cc = (np.arange(NPIX) + 0.5) / NPIX * 2 - 1
    th = math.tan(math.radians(c.hfov / 2)) * cc
    tv = math.tan(math.radians(c.vfov / 2)) * cc
    TH, TV = np.meshgrid(th, tv, indexing="xy")          # rows = image down, cols = image right
    d = c.f[None, None] + TH[..., None] * c.r + TV[..., None] * c.dn
    n = np.linalg.norm(d, axis=-1)
    return (d / n[..., None]).reshape(-1, 3), (1.0 / n).ravel()


def zone_offsets():
    """spec metrics.travel_direction_ground_band: 0.14-0.84 m outward from the face, lateral extent = the face's own
    half-width (|y| <= 0.6 for the x faces, |x| <= 0.36 for the y faces)."""
    a = np.arange(BAND[0], BAND[1] + 1e-9, GRID)
    out = {}
    from cameras import BX, BY
    for f, lat in (("+x", BAND[2]), ("-x", BAND[2]), ("+y", BAND_Y_LAT), ("-y", BAND_Y_LAT)):
        b = np.arange(-lat, lat + 1e-9, GRID)
        A, B = np.meshgrid(a, b, indexing="ij")
        A, B = A.ravel(), B.ravel()
        out[f] = {"+x": np.stack([BX + A, B], 1), "-x": np.stack([-BX - A, B], 1),
                  "+y": np.stack([B, BY + A], 1), "-y": np.stack([B, -BY - A], 1)}[f]
    zones = out
    g = np.arange(-RING_R, RING_R + 1e-9, GRID)
    X, Y = np.meshgrid(g, g, indexing="ij")
    disk = np.stack([X.ravel(), Y.ravel()], 1)
    disk = disk[np.hypot(disk[:, 0], disk[:, 1]) <= RING_R + 1e-9]
    return zones, disk


class Caster:
    """Built once per worker process."""

    def __init__(self, cams, rigs):
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING
        wp.init()
        wp.set_device("cpu")
        self.wp = wp
        self.cams = cams
        self.rigs = rigs
        self.C = len(cams)
        self.model = CrabModel()
        V, T, vid, tid = self.model.tri_soup()
        self.V_local, self.vid = V, vid
        self.tri_link = wp.array(tid.astype(np.int32), dtype=wp.int32, device="cpu")
        self.points = wp.array(V.astype(np.float32), dtype=wp.vec3, device="cpu")
        self.tri_idx = wp.array(T.ravel().astype(np.int32), dtype=wp.int32, device="cpu")
        self.mesh = wp.Mesh(points=self.points, indices=self.tri_idx)
        # static per-link meshes (link frame) for clearance queries
        self.link_meshes = []
        for n in LINKS:
            Vl, Tl = self.model.geom[n]
            m = wp.Mesh(points=wp.array(Vl.astype(np.float32), dtype=wp.vec3, device="cpu"),
                        indices=wp.array(Tl.ravel().astype(np.int32), dtype=wp.int32, device="cpu"))
            self.link_meshes.append(m)
        self.link_mesh_ids = wp.array(np.array([m.id for m in self.link_meshes], dtype=np.uint64), dtype=wp.uint64, device="cpu")
        # rays
        D, COS = [], []
        for c in cams:
            d, cs = pixel_dirs(c)
            D.append(d)
            COS.append(cs)
        self.dirs_np = np.concatenate(D).astype(np.float32)
        self.cos = np.stack(COS).astype(np.float32)                  # (C, P)
        self.dirs = wp.array(self.dirs_np, dtype=wp.vec3, device="cpu")
        self.ray_cam = wp.array(np.repeat(np.arange(self.C), NPIX * NPIX).astype(np.int32), dtype=wp.int32, device="cpu")
        self.lens_np = np.stack([c.lens for c in cams]).astype(np.float64)
        self.lens = wp.array(self.lens_np.astype(np.float32), dtype=wp.vec3, device="cpu")
        self.F = np.stack([c.f for c in cams])
        self.Rr = np.stack([c.r for c in cams])
        self.Dn = np.stack([c.dn for c in cams])
        self.tanh = np.array([math.tan(math.radians(c.hfov / 2)) for c in cams])
        self.tanv = np.array([math.tan(math.radians(c.vfov / 2)) for c in cams])
        n = len(self.dirs_np)
        self.out_t = wp.zeros(n, dtype=wp.float32, device="cpu")
        self.out_id = wp.zeros(n, dtype=wp.int32, device="cpu")
        self.out_pad = wp.zeros(n, dtype=wp.int32, device="cpu")
        self.pad_half = np.abs(self.model.geom[LINKS[PAD_IDS[0]]][0]).max(0)
        self.zones, self.disk = zone_offsets()
        # clearance: one pose per (mount, side, toe, pitch) -> use the first FOV camera of each pose
        key = {}
        for i, c in enumerate(cams):
            key.setdefault((c.mount, c.side, c.toe, c.pitch), i)
        self.clr_cams = sorted(key.values())
        self.clr_of = np.array([key[(c.mount, c.side, c.toe, c.pitch)] for c in cams])
        self._kernels()

    # ------------------------------------------------------------------ kernels
    def _kernels(self):
        wp = self.wp

        @wp.kernel
        def cast(mesh: wp.uint64, tri_link: wp.array(dtype=wp.int32), ray_cam: wp.array(dtype=wp.int32),
                 origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), gn: wp.vec3, gc: float,
                 pad_c: wp.array(dtype=wp.vec3), pad_rt: wp.array(dtype=wp.mat33), pad_h: wp.vec3, tmax: float,
                 out_t: wp.array(dtype=float), out_id: wp.array(dtype=wp.int32), out_pad: wp.array(dtype=wp.int32)):
            i = wp.tid()
            o = origins[ray_cam[i]]
            d = dirs[i]
            tg = tmax
            den = wp.dot(gn, d)
            if den < -1.0e-9:
                tt = (gc - wp.dot(gn, o)) / den
                if tt > 0.0 and tt < tg:
                    tg = tt
            best = tg
            bid = int(-1)
            if tg < tmax:
                bid = int(25)
            q = wp.mesh_query_ray(mesh, o, d, best)
            if q.result:
                best = q.t
                bid = tri_link[q.face]
            out_t[i] = best
            out_id[i] = bid
            m = int(0)
            for k in range(6):
                rt = pad_rt[k]
                lo = rt * (o - pad_c[k])
                ld = rt * d
                t0 = float(-1.0e9)
                t1 = float(1.0e9)
                ok = int(1)
                for a in range(3):
                    if wp.abs(ld[a]) < 1.0e-12:
                        if wp.abs(lo[a]) > pad_h[a]:
                            ok = 0
                    else:
                        ta = (-pad_h[a] - lo[a]) / ld[a]
                        tb = (pad_h[a] - lo[a]) / ld[a]
                        t0 = wp.max(t0, wp.min(ta, tb))
                        t1 = wp.min(t1, wp.max(ta, tb))
                if ok == 1 and t1 >= t0 and t1 > 0.0 and t0 < tg:
                    m = m | (1 << k)
            out_pad[i] = m

        @wp.kernel
        def shadow(mesh: wp.uint64, tri_link: wp.array(dtype=wp.int32), origins: wp.array(dtype=wp.vec3),
                   targets: wp.array(dtype=wp.vec3), slack: wp.array(dtype=float),
                   out_t: wp.array(dtype=float), out_id: wp.array(dtype=wp.int32)):
            i = wp.tid()
            o = origins[i]
            v = targets[i] - o
            L = wp.length(v)
            d = v / L
            q = wp.mesh_query_ray(mesh, o, d, L + slack[i])
            if q.result:
                out_t[i] = q.t
                out_id[i] = tri_link[q.face]
            else:
                out_t[i] = 1.0e9
                out_id[i] = -1

        @wp.kernel
        def pdist(ids: wp.array(dtype=wp.uint64), which: wp.array(dtype=wp.int32), pts: wp.array(dtype=wp.vec3),
                  maxd: float, out: wp.array(dtype=float)):
            i = wp.tid()
            mid = ids[which[i]]
            p = pts[i]
            q = wp.mesh_query_point(mid, p, maxd)
            if q.result:
                cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
                out[i] = q.sign * wp.length(p - cp)
            else:
                out[i] = maxd

        self.k_cast, self.k_shadow, self.k_pdist = cast, shadow, pdist

    def _shadow(self, O, Tg, slack):
        wp = self.wp
        n = len(O)
        if n == 0:
            return np.zeros(0), np.zeros(0, int)
        ot = wp.zeros(n, dtype=wp.float32, device="cpu")
        oi = wp.zeros(n, dtype=wp.int32, device="cpu")
        wp.launch(self.k_shadow, dim=n, inputs=[self.mesh.id, self.tri_link, wp.array(O.astype(np.float32), dtype=wp.vec3, device="cpu"),
                                                wp.array(Tg.astype(np.float32), dtype=wp.vec3, device="cpu"),
                                                wp.array(slack.astype(np.float32), dtype=wp.float32, device="cpu"), ot, oi], device="cpu")
        return ot.numpy(), oi.numpy()

    def _pdist(self, which, pts, maxd):
        wp = self.wp
        n = len(pts)
        out = wp.zeros(n, dtype=wp.float32, device="cpu")
        wp.launch(self.k_pdist, dim=n, inputs=[self.link_mesh_ids, wp.array(which.astype(np.int32), dtype=wp.int32, device="cpu"),
                                               wp.array(pts.astype(np.float32), dtype=wp.vec3, device="cpu"), float(maxd), out], device="cpu")
        return out.numpy()

    # ------------------------------------------------------------------ one frame
    def frame(self, P, root_pos, root_quat, zg, clearance=True):
        """P = CrabModel.fk_body output for ONE frame (R (1,3,3), p (1,3)); root pose in world; zg = ground z (world).
        returns M (C, V, len(M_NAMES)) float32, RIG (R, V, len(RIG_NAMES)), CLR (C, len(CLR_NAMES))."""
        wp = self.wp
        from usd_model import qmat
        R0 = qmat(root_quat)
        # mesh vertices in the body frame
        Vb = np.empty_like(self.V_local)
        poses = {}
        for i, n in enumerate(LINKS):
            R, p = P[n][0][0], P[n][1][0]
            poses[n] = (R, p)
            sel = self.vid == i
            Vb[sel] = self.V_local[sel] @ R.T + p
        _t0 = time.perf_counter()
        # rebuild (not refit) the BVH every frame: a refit of the rest-pose tree is ~25x slower to query on CPU
        self.points = wp.array(Vb.astype(np.float32), dtype=wp.vec3, device="cpu")
        self.mesh = wp.Mesh(points=self.points, indices=self.tri_idx)
        _t1 = time.perf_counter()
        gn = R0.T @ np.array([0.0, 0.0, 1.0])
        gc = float(zg - root_pos[2])         # gn . p_b = zg - p0z
        pad_c = np.stack([poses[LINKS[k]][1] for k in PAD_IDS])
        pad_rt = np.stack([poses[LINKS[k]][0].T for k in PAD_IDS])
        wp.launch(self.k_cast, dim=len(self.dirs_np),
                  inputs=[self.mesh.id, self.tri_link, self.ray_cam, self.lens, self.dirs,
                          wp.vec3(*gn.astype(np.float32)), gc,
                          wp.array(pad_c.astype(np.float32), dtype=wp.vec3, device="cpu"),
                          wp.array(pad_rt.astype(np.float32), dtype=wp.mat33, device="cpu"),
                          wp.vec3(*self.pad_half.astype(np.float32)), TMAX,
                          self.out_t, self.out_id, self.out_pad], device="cpu")
        C = self.C
        _t2 = time.perf_counter()
        t = self.out_t.numpy().reshape(C, NPIX * NPIX)
        hid = self.out_id.numpy().reshape(C, NPIX * NPIX)
        pad = self.out_pad.numpy().reshape(C, NPIX * NPIX)
        out = self._metrics(t, hid, pad, poses, R0, root_pos, zg, gn, gc, clearance)
        self.timing = dict(bvh=_t1 - _t0, cast=_t2 - _t1, metrics=time.perf_counter() - _t2)
        return out

    def _metrics(self, t, hid, pad, poses, R0, root_pos, zg, gn, gc, clearance):
        C = self.C
        V = len(VARIANTS)
        M = np.zeros((C, V, len(M_NAMES)), np.float32)
        mi = {n: i for i, n in enumerate(M_NAMES)}
        isleg = (hid >= 1) & (hid <= 24)
        isground = hid == GROUND
        isbody = hid == 0
        isnone = hid == NONE
        tt = np.where(isnone, TMAX, t)
        img = tt.reshape(C, NPIX, NPIX)
        edge = (maximum_filter(img, size=(1, 3, 3), mode="nearest") - minimum_filter(img, size=(1, 3, 3), mode="nearest")
                > EDGE_JUMP).reshape(C, -1)
        # 50 px blocks
        def blk(a):
            return a.reshape(C, 50, 2, 50, 2).transpose(0, 1, 3, 2, 4).reshape(C, 2500, 4)
        tb = blk(img.reshape(C, -1))
        bspread = tb.max(-1) - tb.min(-1)
        bmean = tb.mean(-1).reshape(C, 50, 50)
        edge50 = (maximum_filter(bmean, size=(1, 3, 3), mode="nearest") - minimum_filter(bmean, size=(1, 3, 3), mode="nearest")
                  > EDGE_JUMP).reshape(C, -1)
        isleg_b = blk(isleg)
        isground_b = blk(isground)
        # tibia distal pixels: hit point in the tibia frame
        tib_dist = np.zeros(hid.shape, bool)
        for l, tg in enumerate(LEG_TAGS):
            sel = hid == TIB_IDS[l]
            if not sel.any():
                continue
            ci, pi = np.nonzero(sel)
            pts = self.lens_np[ci] + t[ci, pi][:, None] * self.dirs_np.reshape(C, -1, 3)[ci, pi]
            R, p = poses[f"{tg}_Tibia"]
            q = (pts - p) @ R
            toe, u, _ = self.model.tibia_axis[tg]
            s = (q - toe) @ u
            tib_dist[ci[s <= TIB_DISTAL], pi[s <= TIB_DISTAL]] = True
        # pad centres
        pad_c = np.stack([poses[f"{tg}_Footpad"][1] for tg in LEG_TAGS])
        relp = pad_c[None] - self.lens_np[:, None]                                # (C, 6, 3)
        pad_rad = np.linalg.norm(relp, axis=-1)
        pad_pla = np.einsum("cfk,ck->cf", relp, self.F)
        # sparse pad pixels
        padfirst = np.isin(hid, PAD_IDS)
        sp_c, sp_p = np.nonzero(padfirst | (pad > 0))
        sp_id = hid[sp_c, sp_p]
        sp_pad = pad[sp_c, sp_p]
        sp_t = t[sp_c, sp_p]
        sp_cos = self.cos[sp_c, sp_p]
        sp_blk = (sp_p // NPIX // 2) * 50 + (sp_p % NPIX) // 2
        # ground points (bands + rings) and tibia sample points, with shadow rays
        gpts, gzone = self._ground_points(R0, root_pos, zg, poses)
        gvis = self._point_visibility(gpts)                  # dict with infov, occ, rad, pla  (C, G)
        tpts, tleg = self._tibia_points(poses)
        tvis = self._point_visibility(tpts, own_leg=tleg)
        nz = len(FACES) + len(LEG_TAGS)
        zone_masks = [gzone == z for z in range(nz)]
        rig_out = np.zeros((len(self.rigs), V, len(RIG_NAMES)), np.float32)
        ri = {n: i for i, n in enumerate(RIG_NAMES)}
        for v, (near, far, model) in enumerate(VARIANTS):
            d = t if model == "radial" else t * self.cos
            valid = (~isnone) & (d >= near) & (d <= far)
            near_m = (~isnone) & (d < near)
            far_m = (~isnone) & (d > far)
            lv = isleg & valid
            P_ = float(NPIX * NPIX)
            M[:, v, mi["ground_valid"]] = (isground & valid).sum(1) / P_
            M[:, v, mi["ground_beyond_far"]] = (isground & far_m).sum(1) / P_
            M[:, v, mi["ground_near"]] = (isground & near_m).sum(1) / P_
            M[:, v, mi["leg_valid"]] = lv.sum(1) / P_
            M[:, v, mi["leg_near"]] = (isleg & near_m).sum(1) / P_
            M[:, v, mi["leg_beyond_far"]] = (isleg & far_m).sum(1) / P_
            M[:, v, mi["body"]] = isbody.sum(1) / P_
            M[:, v, mi["none"]] = isnone.sum(1) / P_
            M[:, v, mi["leg_clean"]] = (lv & ~edge).sum(1) / P_
            M[:, v, mi["leg_mixed"]] = (lv & edge).sum(1) / P_
            vb = blk(valid)
            lvb = isleg_b & vb
            any50 = lvb.any(-1)
            clean50 = lvb.all(-1) & (bspread <= EDGE_JUMP) & ~edge50
            M[:, v, mi["leg_any50"]] = any50.sum(1) / 2500.0
            M[:, v, mi["leg_clean50"]] = clean50.sum(1) / 2500.0
            M[:, v, mi["leg_mixed50"]] = (any50 & ~clean50).sum(1) / 2500.0
            M[:, v, mi["ground_clean50"]] = (isground_b & vb).all(-1).sum(1) / 2500.0
            # tibia distal px
            for l in range(6):
                M[:, v, mi[f"tibpx_{LEG_TAGS[l]}"]] = (tib_dist & (hid == TIB_IDS[l]) & valid).sum(1)
            # feet
            sd = sp_t if model == "radial" else sp_t * sp_cos
            s_valid = (sp_id != NONE) & (sd >= near) & (sd <= far)
            s_near = (sp_id != NONE) & (sd < near)
            pdist_ = pad_rad if model == "radial" else pad_pla
            vis_any = np.zeros((C, 6), bool)
            vis50_any = np.zeros((C, 6), bool)
            for l in range(6):
                first = sp_id == PAD_IDS[l]
                pot = (sp_pad >> l) & 1 == 1
                n_vis = np.bincount(sp_c[first & s_valid], minlength=C)
                n_first = np.bincount(sp_c[first], minlength=C)
                n_near = np.bincount(sp_c[first & s_near], minlength=C)
                n_pot = np.bincount(sp_c[pot], minlength=C)
                occ = pot & ~first
                n_oleg = np.bincount(sp_c[occ & (sp_id >= 1) & (sp_id <= 24)], minlength=C)
                n_obody = np.bincount(sp_c[occ & (sp_id == 0)], minlength=C)
                cls = np.full(C, 5)
                o_ = (n_pot >= 2)
                cls[o_ & (n_obody > n_oleg)] = 4
                cls[o_ & (n_oleg >= n_obody) & (n_oleg > 0)] = 3
                cls[o_ & (pdist_[:, l] > far)] = 2
                cls[(n_first >= 2) & (n_near * 2 >= n_first)] = 1
                cls[(n_first >= 2) & (n_near * 2 < n_first)] = 2
                cls[n_vis >= 2] = 0
                M[:, v, mi[f"footcls_{LEG_TAGS[l]}"]] = cls
                M[:, v, mi[f"padpx_{LEG_TAGS[l]}"]] = n_vis
                # 50 px: a binned pixel is the foot when >= 2 of its 4 sub-pixels are valid footpad hits
                fv = first & s_valid
                key = sp_c[fv] * 2500 + sp_blk[fv]
                cnt = np.bincount(key, minlength=C * 2500).reshape(C, 2500)
                v50 = (cnt >= 2).sum(1) >= 2
                M[:, v, mi[f"footvis50_{LEG_TAGS[l]}"]] = v50
                vis_any[:, l] = n_vis >= 2
                vis50_any[:, l] = v50
            # point sets
            gv = self._valid_points(gvis, near, far, model)          # (C, G)
            for z in range(nz):
                zm = zone_masks[z]
                cov = gv[:, zm].mean(1)
                nm = f"band_{FACES[z]}" if z < 4 else f"ring_{LEG_TAGS[z - 4]}"
                M[:, v, mi[nm]] = cov
            tv = self._valid_points(tvis, near, far, model)          # (C, 42)
            for l in range(6):
                M[:, v, mi[f"tibpt_{LEG_TAGS[l]}"]] = tv[:, tleg == l].mean(1)
            # rigs
            for r, (rname, idx) in enumerate(self.rigs.items()):
                idx = np.asarray(idx)
                for l in range(6):
                    rig_out[r, v, ri[f"footvis_{LEG_TAGS[l]}"]] = vis_any[idx, l].any()
                    rig_out[r, v, ri[f"footvis50_{LEG_TAGS[l]}"]] = vis50_any[idx, l].any()
                    rig_out[r, v, ri[f"tibpt_{LEG_TAGS[l]}"]] = tv[idx][:, tleg == l].any(0).mean()
                gu = gv[idx].any(0)
                for z in range(nz):
                    nm = f"band_{FACES[z]}" if z < 4 else f"ring_{LEG_TAGS[z - 4]}"
                    rig_out[r, v, ri[nm]] = gu[zone_masks[z]].mean()
        CLR = self._clearance(poses) if clearance else np.full((C, len(CLR_NAMES)), np.nan, np.float32)
        return M, rig_out, CLR

    # ------------------------------------------------------------------ helpers
    def _ground_points(self, R0, root_pos, zg, poses):
        psi = math.atan2(R0[1, 0], R0[0, 0])
        c, s = math.cos(psi), math.sin(psi)
        pts, zone = [], []
        for z, f in enumerate(FACES):
            ab = self.zones[f]
            pts.append(np.stack([root_pos[0] + ab[:, 0] * c - ab[:, 1] * s, root_pos[1] + ab[:, 0] * s + ab[:, 1] * c,
                                 np.full(len(ab), zg)], 1))
            zone.append(np.full(len(ab), z))
        for l, tg in enumerate(LEG_TAGS):
            pw = R0 @ poses[f"{tg}_Footpad"][1] + root_pos
            pts.append(np.stack([pw[0] + self.disk[:, 0], pw[1] + self.disk[:, 1], np.full(len(self.disk), zg)], 1))
            zone.append(np.full(len(self.disk), 4 + l))
        W = np.concatenate(pts)
        B = (W - root_pos) @ R0          # world -> body: R0^T (W - p0)
        return B, np.concatenate(zone)

    def _tibia_points(self, poses):
        pts, leg = [], []
        for l, tg in enumerate(LEG_TAGS):
            R, p = poses[f"{tg}_Tibia"]
            toe, u, _ = self.model.tibia_axis[tg]
            for s in np.linspace(0.0, TIB_DISTAL, 7):
                pts.append(R @ (toe + s * u) + p)
                leg.append(l)
        return np.array(pts), np.array(leg)

    def _point_visibility(self, Pb, own_leg=None):
        """per camera: in-FOV, unoccluded, radial / planar distance of body-frame points Pb (G, 3)."""
        rel = Pb[None] - self.lens_np[:, None]                    # (C, G, 3)
        fc = np.einsum("cgk,ck->cg", rel, self.F)
        rc = np.einsum("cgk,ck->cg", rel, self.Rr)
        dc = np.einsum("cgk,ck->cg", rel, self.Dn)
        rad = np.linalg.norm(rel, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            infov = (fc > 1e-6) & (np.abs(rc / fc) <= self.tanh[:, None]) & (np.abs(dc / fc) <= self.tanv[:, None])
        cand = infov & (fc <= max(FARS)) & (rad >= min(NEARS))
        ci, gi = np.nonzero(cand)
        O = self.lens_np[ci]
        Tg = Pb[gi]
        if own_leg is None:   # ground points: any mesh hit before the point = occluded
            ht, hidd = self._shadow(O, Tg, np.full(len(ci), -2e-3))
            ok = hidd < 0
        else:                 # tibia centreline points: first hit must be the own tibia / footpad near the point
            ht, hidd = self._shadow(O, Tg, np.full(len(ci), 0.02))
            L = rad[ci, gi]
            lg = own_leg[gi]
            ok = ((hidd == TIB_IDS[lg]) | (hidd == PAD_IDS[lg])) & (ht >= L - 0.04)
        vis = np.zeros(cand.shape, bool)
        vis[ci, gi] = ok
        return dict(vis=vis, rad=rad, pla=fc)

    @staticmethod
    def _valid_points(pv, near, far, model):
        d = pv["rad"] if model == "radial" else pv["pla"]
        return pv["vis"] & (d >= near) & (d <= far)

    def _clearance(self, poses):
        """min signed distance (m) of each camera's box+bracket envelope (and drop post) to the leg links
        (USD meshes posed by FK); values above CLR_SKIP are a lower bound."""
        C = self.C
        out = np.full((C, len(CLR_NAMES)), np.nan, np.float32)
        kinds = ("Hip", "Femur", "Tibia", "Footpad")
        leg_links = [LINKS.index(f"{t}_{k}") for t in LEG_TAGS for k in kinds]
        rows = []
        for ci in self.clr_cams:
            c = self.cams[ci]
            for part, pts in (("env", c.env), ("post", c.post)):
                if len(pts) == 0:
                    continue
                ctr = pts.mean(0)
                rho = np.linalg.norm(pts - ctr, axis=1).max()
                rows.append((ci, part, pts, ctr, rho))
        # coarse: centre distance per (row, link)
        which, P = [], []
        for _, _, _, ctr, _ in rows:
            for li in leg_links:
                R, p = poses[LINKS[li]]
                which.append(li)
                P.append((ctr - p) @ R)
        dc = self._pdist(np.array(which), np.array(P), 2.0).reshape(len(rows), len(leg_links))
        res = np.full((len(rows), len(leg_links)), np.nan)
        which, P, owner = [], [], []
        for k, (ci, part, pts, ctr, rho) in enumerate(rows):
            for j, li in enumerate(leg_links):
                lb = dc[k, j] - rho
                if lb > CLR_SKIP:
                    res[k, j] = lb
                    continue
                R, p = poses[LINKS[li]]
                which.append(np.full(len(pts), li))
                P.append((pts - p) @ R)
                owner.append(np.full(len(pts), k * len(leg_links) + j))
        if which:
            d = self._pdist(np.concatenate(which), np.concatenate(P), 1.0)
            own = np.concatenate(owner)
            mn = np.full(len(rows) * len(leg_links), np.inf)
            np.minimum.at(mn, own, d)
            m2 = mn.reshape(len(rows), len(leg_links))
            res = np.where(np.isfinite(m2), m2, res)
        kind_of = np.array([k for t in LEG_TAGS for k in range(4)])
        for k, (ci, part, *_rest) in enumerate(rows):
            if part == "env":
                for kk in range(4):
                    out[ci, kk] = res[k, kind_of == kk].min()
                out[ci, 4] = res[k].min()
            else:
                out[ci, 5] = res[k].min()
        return out[self.clr_of]
