"""Dense camera-envelope clearance over EVERY recorded joint state (not the subsampled frames).

For each camera pose (mount x side x toe x pitch, FOV-independent) and each leg link (crab.usda Hip / Femur / Tibia /
Footpad meshes, posed by FK), the minimum distance from the camera box + 10 mm bracket envelope (and the S4 drop post)
over all joint states seen in a group set:
  walk  = tstar + c28000 (F19 walking envelope),   stand = s19 + s19z (stand net, reported separately).
States are de-duplicated per leg at 0.5 deg (yaw; yaw x hip) and 1 deg (yaw x hip x knee); the link that a joint does
not move is evaluated on the reduced set (Hip <- yaw, Femur <- yaw, hip, Tibia / Footpad <- all three). Exact
point-to-mesh distances (warp mesh_query_point_no_sign, CPU) with branch-and-bound on bounding spheres, so the
minimum is exact for the quantised state set (quantisation error <= ~3 mm on the femur tip, ~11 mm on the toe).
Also: research/geometry/cam_geometry.py actuator capsules (hip / knee linear actuators, radius GUESS) over the same
states for the nominal poses, and cam_geometry.clearance() full-ROM (box and linkage-reachable) for the nominal poses.
Writes results/clearance_dense.json.
Run: CUDA_VISIBLE_DEVICES= ~/krabby/isaac_venv/bin/python -B clearance_dense.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cameras  # noqa: E402
import data  # noqa: E402
from usd_model import LEG_TAGS, LINKS, CrabModel  # noqa: E402

cg = cameras.cg
SCR = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/probe_cpu")
KINDS = ("Hip", "Femur", "Tibia", "Footpad")


def load_states(group, stride=2):
    cache = SCR / f"jp_{group}_s{stride}.npy"
    if cache.exists():
        return np.load(cache)
    arrs = []
    jn = None
    for run in data.runs(group):
        m = data.meta(run)
        if jn is None:
            jn = m["joint_names"]
        assert m["joint_names"] == jn
        for _, f in data.episodes(run):
            arrs.append(np.load(f)["joint_pos"][::stride].astype(np.float32))
    a = np.concatenate(arrs)
    SCR.mkdir(parents=True, exist_ok=True)
    np.save(cache, a)
    return a


def leg_states(q, jn, tag):
    iy, ih, ik = (jn.index(f"{tag}_{j}_RevoluteJoint") for j in ("Body_Hip", "Hip_Femur", "Femur_Tibia"))
    d = np.degrees(q[:, [iy, ih, ik]].astype(np.float64))
    out = {}
    for kind, cols, res in (("Hip", [0], 0.5), ("Femur", [0, 1], 0.5), ("Tibia", [0, 1, 2], 1.0)):
        qi = np.round(d[:, cols] / res).astype(np.int64) + 2048          # |angle| < 1000 deg
        key = np.zeros(len(qi), np.int64)
        for j in range(len(cols)):
            key = key * 4096 + qi[:, j]
        uk = np.unique(key)
        u = np.zeros((len(uk), len(cols)), np.int64)
        for j in reversed(range(len(cols))):
            u[:, j] = uk % 4096 - 2048
            uk = uk // 4096
        u = u * res
        full = np.zeros((len(u), 3))
        full[:, cols] = u
        out[kind] = full
    out["Footpad"] = out["Tibia"]
    out["raw_range_deg"] = [d.min(0).round(2).tolist(), d.max(0).round(2).tolist()]
    return out, (iy, ih, ik)


_G = {}


def _init(jn, legsets=None):
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    m = CrabModel()

    @wp.kernel
    def pdist(mid: wp.uint64, pts: wp.array(dtype=wp.vec3), maxd: float, out: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_point_no_sign(mid, pts[i], maxd)
        if q.result:
            cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
            out[i] = wp.length(pts[i] - cp)
        else:
            out[i] = maxd

    meshes = {}
    sph = {}
    for n in LINKS[1:]:
        V, T = m.geom[n]
        meshes[n] = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3), indices=wp.array(T.ravel().astype(np.int32), dtype=wp.int32))
        # bounding capsule along the link's longest bbox axis (tight for the long plywood plates)
        lo, hi = V.min(0), V.max(0)
        c = 0.5 * (lo + hi)
        ax = int(np.argmax(hi - lo))
        a = c.copy(); a[ax] = lo[ax]
        b = c.copy(); b[ax] = hi[ax]
        t = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        r = float(np.linalg.norm(V - (a + t[:, None] * (b - a)), axis=1).max())
        sph[n] = (a, b, r)
    _G.update(wp=wp, m=m, pdist=pdist, meshes=meshes, sph=sph, jn=jn, legsets=legsets, pose_cache={})


def _dist(link, pts_local):
    wp = _G["wp"]
    out = wp.zeros(len(pts_local), dtype=float)
    wp.launch(_G["pdist"], dim=len(pts_local), inputs=[_G["meshes"][link].id, wp.array(pts_local.astype(np.float32), dtype=wp.vec3), 2.0, out])
    return out.numpy()


def _poses(tag, states_deg, kind):
    """body-frame pose of link `tag_kind` for each state (yaw, hip, knee) in degrees (USD joint values)."""
    jn = _G["jn"]
    q = np.zeros((len(states_deg), len(jn)))
    for col, j in enumerate(("Body_Hip", "Hip_Femur", "Femur_Tibia")):
        q[:, jn.index(f"{tag}_{j}_RevoluteJoint")] = np.radians(states_deg[:, col])
    P = _G["m"].fk_body(q, jn)
    return P[f"{tag}_{kind}"]


def _bnb(pts, tag, kind, states, batch=48, ckey=None):
    """exact min distance of `pts` (body frame) to link tag_kind over `states` (branch and bound)."""
    link = f"{tag}_{kind}"
    pc_ = _G["pose_cache"]
    if ckey is None or ckey not in pc_:
        val = _poses(tag, states, kind)
        if ckey is not None:
            pc_[ckey] = val
    R, p = pc_[ckey] if ckey is not None else val
    a_loc, b_loc, r = _G["sph"][link]
    A = p + np.einsum("nij,j->ni", R, a_loc)
    Bv = p + np.einsum("nij,j->ni", R, b_loc) - A
    pc = pts.mean(0)
    rho = float(np.linalg.norm(pts - pc, axis=1).max())
    t = np.clip(np.einsum("ni,ni->n", pc - A, Bv) / np.einsum("ni,ni->n", Bv, Bv), 0, 1)
    lb = np.linalg.norm(pc - (A + t[:, None] * Bv), axis=1) - r - rho
    order = np.argsort(lb)
    best, arg = np.inf, None
    for k0 in range(0, len(order), batch):
        idx = order[k0:k0 + batch]
        if lb[idx[0]] >= best:
            break
        # loc[n, m] = R_n^T (pts_m - p_n)
        loc = np.einsum("nji,nmj->nmi", R[idx], pts[None] - p[idx][:, None, :])
        d = _dist(link, loc.reshape(-1, 3)).reshape(len(idx), len(pts))
        dm = d.min(1)
        j = int(np.argmin(dm))
        if dm[j] < best:
            best, arg = float(dm[j]), states[idx[j]].tolist()
    return best, arg


def _job(args):
    key, env, post = args
    legsets = _G["legsets"]
    out = {}
    for gset, legst in legsets.items():
        rec = {}
        for part, pts in (("env", env), ("post", post)):
            if len(pts) == 0:
                continue
            for tag in LEG_TAGS:
                for kind in KINDS:
                    d, arg = _bnb(pts, tag, kind, legst[tag][kind], ckey=(gset, tag, kind))
                    rec[f"{part}|{tag}|{kind}"] = (round(d, 5), arg)
        out[gset] = rec
    return key, out


def actuator_clearance(env, side_legs, states_by_leg):
    """cam_geometry actuator capsules (hip, knee) over the recorded (yaw, hip, knee) states (left-convention knee)."""
    res = {}
    for tag in side_legs:
        st = states_by_leg[tag]["Tibia"]          # unique (yaw, hip, knee) at 1 deg, USD values in degrees
        best = {"hip_act": (np.inf, None), "knee_act": (np.inf, None)}
        for yw in np.unique(st[:, 0]):
            sel = st[st[:, 0] == yw]
            t, u, z = cg.to_leg_plane(env, tag, math.radians(yw))
            for yv, hv, kv in sel:
                h = math.radians(hv)
                k = math.radians(kv) * (1.0 if tag[1] == "L" else -1.0)   # knee_left = -q on USD-R legs
                (hA, hB, hr), (kA, kB, kr) = cg.actuator_segments(h, k)
                dh = np.sqrt(np.maximum(cg.pt_seg2(u, z, hA, hB) - hr, 0) ** 2 + np.maximum(np.abs(t) - hr, 0) ** 2).min()
                dk = np.sqrt(np.maximum(cg.pt_seg2(u, z, kA, kB) - kr, 0) ** 2 + np.maximum(np.abs(t) - kr, 0) ** 2).min()
                if dh < best["hip_act"][0]:
                    best["hip_act"] = (float(dh), [yv, hv, kv])
                if dk < best["knee_act"][0]:
                    best["knee_act"] = (float(dk), [yv, hv, kv])
        res[tag] = {k: (round(v[0], 5), v[1]) for k, v in best.items()}
    return res


def _extra(args):
    """actuator capsules + full ROM (cam_geometry model) for one nominal camera."""
    c, legsets, gsets = args
    key = f"{c.mount}|{c.side}|t{c.toe:g}|p{c.pitch:g}"
    if c.mount.startswith("S") or c.mount == "C0s":
        legs = [t for t in LEG_TAGS if (t[1] == "R") == (c.side == "hwright")]
    else:
        legs = [t for t in LEG_TAGS if t[0] == ("R" if c.side == "hwrear" else "F")]
    e = {"legs": legs, "actuators": {gs: actuator_clearance(c.env, legs, legsets[gs]) for gs in gsets}}
    e["rom_cam_geometry"] = cg.clearance(c.env, legs)
    if len(c.post):
        e["post_rom_cam_geometry"] = cg.clearance(c.post, legs)
    return key, e


def main():
    t0 = time.time()
    cams, mounts, _ = cameras.build()
    jn = data.meta(data.runs("tstar")[0])["joint_names"]
    gsets = {"walk": ("tstar", "c28000"), "stand": ("s19", "s19z")}
    legsets, ranges, nstates = {}, {}, {}
    for gs, groups in gsets.items():
        q = np.concatenate([load_states(g) for g in groups])
        nstates[gs] = int(len(q))
        legsets[gs] = {}
        for tag in LEG_TAGS:
            st, _ = leg_states(q, jn, tag)
            ranges.setdefault(gs, {})[tag] = st.pop("raw_range_deg")
            legsets[gs][tag] = st
        print(gs, "states", len(q), {t: {k: len(v) for k, v in legsets[gs][t].items()} for t in LEG_TAGS}, flush=True)
    poses = {}
    for c in cams:
        key = f"{c.mount}|{c.side}|t{c.toe:g}|p{c.pitch:g}"
        if key not in poses:
            poses[key] = c
    only = os.environ.get("ONLY")       # debugging: comma-separated pose keys
    if only:
        poses = {k: v for k, v in poses.items() if k in only.split(",")}
    jobs = [(k, c.env, c.post) for k, c in poses.items()]
    ctx = get_context("fork")
    res = {}
    with ctx.Pool(int(os.environ.get("NPROC", "28")), initializer=_init, initargs=(jn, legsets)) as pool:
        ex_jobs = [(c, legsets, gsets) for c in cams if c.nominal and c.fov == "70x60"]
        ex_async = pool.map_async(_extra, ex_jobs)
        for k, out in pool.imap_unordered(_job, jobs):
            res[k] = out
            print("pose", len(res), "/", len(jobs), k, "%.0f s" % (time.time() - t0), flush=True)
        extra = dict(ex_async.get())
    print("mesh clearance done %.0f s" % (time.time() - t0), flush=True)
    # summarise
    summ = {}
    for k, out in res.items():
        c = poses[k]
        s = {"lens": np.round(c.lens, 4).tolist(), "env_zmin": round(float(c.env[:, 2].min()), 4)}
        for gs, rec in out.items():
            for part in ("env", "post"):
                items = {kk: v for kk, v in rec.items() if kk.startswith(part + "|")}
                if not items:
                    continue
                kk, (d, arg) = min(items.items(), key=lambda kv: kv[1][0])
                per_kind = {kind: min(v[0] for q_, v in items.items() if q_.endswith("|" + kind)) for kind in KINDS}
                s[f"{gs}|{part}"] = dict(min_mm=round(d * 1000, 1), at=kk.split("|", 1)[1], state_deg=arg,
                                         per_kind_mm={kk_: round(v * 1000, 1) for kk_, v in per_kind.items()})
        summ[k] = s
    out = dict(method=__doc__, n_states=nstates, joint_range_deg=ranges,
               n_unique={gs: {t: {k: len(v) for k, v in legsets[gs][t].items()} for t in LEG_TAGS} for gs in gsets},
               summary=summ, nominal_extra=extra, raw=res)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "clearance_dense.json").write_text(json.dumps(out, default=float))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
