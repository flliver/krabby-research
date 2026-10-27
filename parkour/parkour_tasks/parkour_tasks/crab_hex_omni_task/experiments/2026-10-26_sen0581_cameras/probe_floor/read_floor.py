"""PLAN step 9 floor-strike probe -- the CPU READER (no Kit; warp on the CPU).

    CUDA_VISIBLE_DEVICES= <isaac python> -B read_floor.py --run RUN_DIR [--results SHARED_DIR] [--cut-mm 150]
        [--nproc 28] [--dense-screen-mm 60] [--dense-nproc 16]
    CUDA_VISIBLE_DEVICES= <isaac python> -B read_floor.py --merge-only --results SHARED_DIR [--a-runs RUN1 RUN2 ...]

RUN_DIR is a run_floor.sh output (a/, b/, c_s<seed>/ as present). Per part x candidate camera (results/envelopes.npz:
the 48 cameras of probe_cpu/results/step8_camera_set.json, both sides / ends) it reports
  (i)  TERRAIN: the VERTICAL clearance of the camera envelope to the terrain directly below it. Two values:
       * corner (Isaac, floor_hook ``c_min``): min over the envelope's convex-hull corners of (corner z - terrain z
         below it); exact for the lowest point, but blind to a terrain edge under the envelope BETWEEN corners;
       * DENSE (this reader, floor_dense.py): min over every dense envelope point (box + 10 mm bracket on a <= 4 mm
         grid, + S4's post) of (point z - terrain z below it), by a world-down cast on the run's dumped terrain mesh
         (+ the table box, part c), for every (state, camera) pair whose rigorous lower bound is below
         --dense-screen-mm (so every pair not re-cast is guaranteed >= the screen), every table-row pair whose
         footprint crosses the table edge, and EVERY pair of part b. The dense value is used for all strike / near
         counts; the corner value is reported beside it. Also the RELIEF (range of terrain z under the dense points).
       A sample of the Isaac corner casts is re-cast independently on the CPU (``terrain_recheck``).
  (ii) LEGS: the minimum distance from the dense envelope points to the crab.usda leg-link meshes (Hip / Femur / Tibia /
       Footpad of all 6 legs) posed by probe_cpu FK from the recorded joint_pos -- exact point-to-mesh distances (warp
       mesh_query_point_no_sign), as probe_cpu/clearance_dense.py. Joint states are de-duplicated per link (Hip <- yaw
       at 0.05 deg, Femur <- yaw x hip at 0.1 deg, Tibia / Footpad <- yaw x hip x knee at 0.2 deg) and the quantisation
       error is MEASURED on a random sample (unquantised FK) and reported. A capsule-vs-sphere lower bound skips exact
       queries whose bound is >= --cut-mm: values below the cut are exact, values at or above it are ">= cut".
FK is checked against the run's own body_pos_w (all 24 leg links + body; pass <= 5 mm).
Stats per part x camera: min, p0.1, p1 (mm); step counts at or below 0 mm (terrain strike) / 3 mm (leg contact) and
below 10 mm (INFORMATION: a body resting on a strike counts every step) and the EPISODES / CELLS with at least one,
with each one's first-strike time and max protrusion (``strikes``). Part a splits the walking steps from the
post-trigger window; part b is per drop CELL (first strike, max protrusion, the relief under the envelope and a flag
when the relief exceeds the margin being judged); part c gives per K3 cell minima.
Outputs (each JSON "complete": true LAST):
  RUN/results/  floor_<part>.json, floor_checks.json, summary.md, floor_a_values.npz (part a: the per-state values
                the pooled merge needs) -- ALWAYS (per-run provenance);
  SHARED_DIR/   (when --results is not RUN/results) floor_<key>.json with key a_s<seed> / b / c_s<seed>,
                floor_checks__<run>.json, summary__<run>.md, provenance.json (which run wrote which file), and the
                MERGE: floor_a_pooled.json (part a pooled over every seed in provenance.json, or --a-runs) + summary.md
                (definitions, provenance, pooled part a, then the b / c sections of the runs that wrote them).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
sys.path.insert(0, str(CAMP / "probe_cpu"))
from usd_model import LEG_TAGS, LINKS, CrabModel  # noqa: E402

sys.path.insert(0, str(HERE))
from floor_dense import TerrainBound, dense_recheck, envelope_disks, select_pairs, table_frames  # noqa: E402

KINDS = ("Hip", "Femur", "Tibia", "Footpad")
QRES = {"Hip": (0.05, [0]), "Femur": (0.1, [0, 1]), "Tibia": (0.2, [0, 1, 2]), "Footpad": (0.2, [0, 1, 2])}
STRIKE_MM, NEAR_MM = 0.0, 10.0
#: legs: the distance is UNSIGNED (envelope surface samples on a 4 mm grid -> mesh), so an intersecting leg reads
#: ~0-2.8 mm, never < 0: "contact" for the legs = <= LEG_CONTACT_MM (the grid's half-diagonal, rounded up)
LEG_CONTACT_MM = 3.0


# ===================================================================================== geometry helpers
def qmat_batch(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(q.shape[:-1] + (3, 3))


def euler_xyz(q):
    """roll, pitch (rad) as isaaclab euler_xyz_from_quat (wxyz)."""
    w, x, y, z = (np.asarray(q, np.float64)[..., i] for i in range(4))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def leg_fk(m: CrabModel, tag: str, st_rad: np.ndarray):
    """body-frame (R, p) of tag's Hip / Femur / Tibia / Footpad for joint states (U, 3) = (yaw, hip, knee) (USD values,
    radians) -- probe_cpu CrabModel.fk_body restricted to one leg (same chain, same R-leg Hip_Femur sign)."""
    U = len(st_rad)
    col = {f"{tag}_Body_Hip_RevoluteJoint": 0, f"{tag}_Hip_Femur_RevoluteJoint": 1, f"{tag}_Femur_Tibia_RevoluteJoint": 2}
    P = {"body": (np.broadcast_to(np.eye(3), (U, 3, 3)), np.zeros((U, 3)))}
    for par, child, jname, Rrel, trel, piv, ax, sgn in m.chain:
        if not child.startswith(tag + "_"):
            continue
        Rp, pp = P[par]
        if jname is None:
            Rc = Rp @ Rrel
            pc = pp + np.einsum("nij,j->ni", Rp, trel)
        else:
            a = st_rad[:, col[jname]] * sgn
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
            Rr = np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]
            Rc = Rp @ (Rr @ Rrel)
            pc = pp + np.einsum("nij,nj->ni", Rp, piv + np.einsum("nij,j->ni", Rr, trel - piv))
        P[child] = (Rc, pc)
    return {k: P[f"{tag}_{k}"] for k in KINDS}


def quantise(st_deg: np.ndarray, kind: str):
    res, cols = QRES[kind]
    qi = np.round(st_deg[:, cols] / res).astype(np.int64)
    u, inv = np.unique(qi, axis=0, return_inverse=True)
    full = np.zeros((len(u), 3))
    full[:, cols] = u * res
    return full, inv.reshape(-1)


# ===================================================================================== warp workers
_G: dict = {}


def _winit():
    import warp as wp  # noqa: PLC0415

    wp.config.log_level = wp.LOG_WARNING
    wp.config.quiet = True
    wp.init()
    wp.set_device("cpu")

    @wp.kernel
    def pdist(mid: wp.uint64, pts: wp.array(dtype=wp.vec3), maxd: float, out: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_point_no_sign(mid, pts[i], maxd)
        if q.result:
            cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
            out[i] = wp.length(pts[i] - cp)
        else:
            out[i] = maxd

    m = _G["model"]
    meshes = {}
    for n in LINKS[1:]:
        V, T = m.geom[n]
        meshes[n] = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3),
                            indices=wp.array(T.ravel().astype(np.int32), dtype=wp.int32))
    _G.update(wp=wp, pdist=pdist, meshes=meshes)


def _pdist(link, pts):
    wp = _G["wp"]
    out = wp.zeros(len(pts), dtype=float)
    wp.launch(_G["pdist"], dim=len(pts), inputs=[_G["meshes"][link].id, wp.array(pts.astype(np.float32), dtype=wp.vec3),
                                               2.0, out])
    return out.numpy()


def link_capsules(m: CrabModel):
    caps = {}
    for n in LINKS[1:]:
        V, _ = m.geom[n]
        lo, hi = V.min(0), V.max(0)
        c = 0.5 * (lo + hi)
        ax = int(np.argmax(hi - lo))
        a = c.copy()
        a[ax] = lo[ax]
        b = c.copy()
        b[ax] = hi[ax]
        t = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        r = float(np.linalg.norm(V - (a + t[:, None] * (b - a)), axis=1).max())
        caps[n] = (a, b, r)
    return caps


def _cam_job(ci):
    """min distance (m) from camera ci's dense envelope to each leg link, per UNIQUE link state of the current part:
    returns {link: (values (U,), exact (U,) bool)} -- exact where the capsule bound was < cut, else the bound."""
    pts = _G["dense"][ci]
    pc = pts.mean(0)
    rho = float(np.linalg.norm(pts - pc, axis=1).max())
    cut = _G["cut"]
    out = {}
    nq = 0
    for tag in LEG_TAGS:
        for kind in KINDS:
            link = f"{tag}_{kind}"
            R, p = _G["poses"][(tag, kind)]
            a_loc, b_loc, r = _G["caps"][link]
            A = p + np.einsum("nij,j->ni", R, a_loc)
            Bv = p + np.einsum("nij,j->ni", R, b_loc) - A
            t = np.clip(np.einsum("ni,ni->n", pc - A, Bv) / np.maximum(np.einsum("ni,ni->n", Bv, Bv), 1e-12), 0, 1)
            lb = np.linalg.norm(pc - (A + t[:, None] * Bv), axis=1) - r - rho
            val = np.maximum(lb, 0.0).astype(np.float64)
            exact = np.zeros(len(lb), bool)
            sel = np.flatnonzero(lb < cut)
            for k0 in range(0, len(sel), 2000):
                idx = sel[k0:k0 + 2000]
                loc = np.einsum("nji,nmj->nmi", R[idx], pts[None] - p[idx][:, None, :])
                d = _pdist(link, loc.reshape(-1, 3)).reshape(len(idx), len(pts)).min(1)
                val[idx] = d
                exact[idx] = True
                nq += loc.shape[0] * loc.shape[1]
            out[link] = (val.astype(np.float32), exact)
    return ci, out, nq


def _exact_states(ci, st_by_leg):
    """unquantised check: camera ci vs every leg link at the given raw states {tag: (n, 3) rad} -> (n,) min over links."""
    pts = _G["dense"][ci]
    m = _G["model"]
    best = None
    for tag, st in st_by_leg.items():
        P = leg_fk(m, tag, st)
        for kind in KINDS:
            R, p = P[kind]
            loc = np.einsum("nji,nmj->nmi", R, pts[None] - p[:, None, :])
            d = _pdist(f"{tag}_{kind}", loc.reshape(-1, 3)).reshape(len(st), len(pts)).min(1)
            best = d if best is None else np.minimum(best, d)
    return best


def _check_job(args):
    ci, st_by_leg = args
    return ci, _exact_states(ci, st_by_leg)


# ===================================================================================== stats
def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def stats_block(v_mm, ep_ids, cens_mm=None, worst_rows=None, nworst=5, strike_mm=STRIKE_MM):
    """v_mm: (n,) values (mm; +inf allowed = no terrain), ep_ids: (n,) episode ids; cens_mm: values >= it are censored."""
    fin = np.isfinite(v_mm)
    v = v_mm[fin]
    out = dict(n=int(len(v_mm)), n_no_terrain=int((~fin).sum()))
    if len(v) == 0:
        return out
    for k, q in (("min_mm", None), ("p0.1_mm", 0.1), ("p1_mm", 1.0)):
        x = float(v.min()) if q is None else pct(v, q)
        out[k] = (f">={cens_mm:g}" if (cens_mm is not None and x >= cens_mm) else round(x, 2))
    s0, s10 = v_mm <= strike_mm, v_mm < NEAR_MM
    out.update(strike_rule_mm=f"<={strike_mm:g}", n_le0=int(s0.sum()), n_lt10=int(s10.sum()),
               episodes=int(len(np.unique(ep_ids))),
               episodes_le0=int(len(np.unique(ep_ids[s0]))), episodes_lt10=int(len(np.unique(ep_ids[s10]))))
    if worst_rows is not None:
        o = np.argsort(np.where(fin, v_mm, np.inf))[:nworst]
        out["worst"] = [dict(value_mm=round(float(v_mm[i]), 2), **worst_rows(i)) for i in o]
    return out


# ===================================================================================== part loaders
def load_part_a(d: Path):
    fj = json.loads((d / "fall_floor.json").read_text())
    fz = np.load(d / "fall_floor.npz")
    cmin_all, clow_all = fz["c_min"], fz["c_low"]          # decompress ONCE (an npz member access re-reads it)
    stamps = sorted(glob.glob(str(d / "stamps/lr/*/*/seed*/*/")))
    if not stamps:
        raise SystemExit(f"part a: no stamp under {d}/stamps")
    st = Path(stamps[-1])
    rm = json.loads((st / "run_meta.json").read_text())
    nsteps = rm["n_steps_per_env"]
    E = len(nsteps)
    hold = int(fj["hold_steps"])
    # the harness records ONE episode per env (it freezes an env at its first done); a later event of the same env
    # belongs to the auto-reset episode nobody records -> keep, per env, the first trigger inside the recorded steps
    trig = {}
    for e in sorted(fj["trigger_events"] + fj.get("open_triggers_at_close", []), key=lambda e: e["trigger_k"]):
        if e["trigger_k"] < int(nsteps[e["env"]]):
            trig.setdefault(e["env"], e["trigger_k"])
    segs = []
    for i in range(E):
        f = st / "raw" / f"episode_{i:02d}.npz"
        if not f.exists():
            f = st / "raw" / f"episode_{i:03d}.npz"
        r = np.load(f)
        T = int(nsteps[i])
        k = np.arange(T)
        tk = trig.get(i, None)
        phase = np.zeros(T, np.int8)                 # 0 walk (pre-trigger), 1 post-trigger window, 2 after a FORCED
        if tk is not None:                           #   (shakedown --test-trigger-step) trigger: not a real fall
            forced = fj.get("test_trigger_step") is not None and i == fj.get("test_trigger_env", 0) \
                and tk == fj["test_trigger_step"]
            phase[k > tk] = 2 if forced else 1
        segs.append(dict(env=i, k=k, root_pos=r["root_pos_w"][:T].astype(np.float64),
                         root_quat=r["root_quat_w"][:T].astype(np.float64), joint_pos=r["joint_pos"][:T],
                         body_pos=r["body_pos_w"][:T], body_k=k, c_min=cmin_all[:T, i], c_low=clow_all[:T, i],
                         phase=phase, trigger_k=tk, label=f"env{i}", reason=rm["termination_reason"][i]))
    meta = dict(stamp=str(st), run_meta_task=rm["task"], scenario=rm["scenario_id"], num_envs=E, hold_steps=hold,
                step_dt=float(rm["dt"]), joint_names=rm["joint_names"], body_names=rm["body_names"],
                trigger_events=fj["trigger_events"], open_triggers=fj.get("open_triggers_at_close", []),
                test_trigger_step=fj.get("test_trigger_step"), termination_reason=rm["termination_reason"],
                n_steps_per_env=nsteps, hook_wall_s=fj.get("hook_wall_s"), floor_json=fj)
    return segs, meta, d / "fall_terrain_mesh.npz", None


def load_traj_part(d: Path, tag: str, cell_of_env):
    fj = json.loads((d / f"{tag}_floor.json").read_text())
    z = np.load(d / f"{tag}_floor.npz")
    fz = {k: z[k] for k in z.files}                        # decompress ONCE (an npz member access re-reads it)
    K, E = fz["c_min"].shape[:2]
    bk = fz["body_k"]
    rp, rq = fz["root_pos_w"].astype(np.float64), fz["root_quat_w"].astype(np.float64)
    segs = []
    for i in range(E):
        segs.append(dict(env=i, k=np.arange(K), root_pos=rp[:, i], root_quat=rq[:, i], joint_pos=fz["joint_pos"][:, i],
                         body_pos=fz["body_pos_w"][:, i], body_k=bk, c_min=fz["c_min"][:, i], c_low=fz["c_low"][:, i],
                         phase=np.zeros(K, np.int8), trigger_k=None, label=cell_of_env(i, fj)))
    table = None
    if "table_pos_w" in fz:
        table = dict(pos=fz["table_pos_w"].astype(np.float64), quat=fz["table_quat_w"].astype(np.float64),
                     size=fz["table_size"].astype(np.float64))
        if "table_pos_w_t" in fz:                                    # per-step pose (K, E, .): the live table
            table.update(pos_t=fz["table_pos_w_t"].astype(np.float64), quat_t=fz["table_quat_w_t"].astype(np.float64))
        else:
            print(f"[read_floor] WARNING {d}: no per-step table pose (table_pos_w_t); the dense recheck uses the step-0 "
                  "pose, which is wrong wherever the driver re-poses a table", flush=True)
    meta = dict(num_envs=E, steps=K, step_dt=float(fj.get("step_dt") or 0.02), joint_names=fj["joint_names"],
                body_names=fj["body_names"], hook_wall_s=fj.get("hook_wall_s"), floor_json=fj)
    extra = {k: fz[k] for k in fz if k in ("crab_failure_raw", "total_terminates_raw", "applied_torque_absmax",
                                                  "cell_roll_deg", "cell_pitch_deg")}
    meta["extra"] = extra
    return segs, meta, d / f"{tag}_terrain_mesh.npz", table


# ===================================================================================== checks
def fk_check(m, segs, jn, bn, nmax=20000, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(si, j) for si, s in enumerate(segs) for j in range(len(s["body_k"])) if s["body_k"][j] < len(s["k"])]
    if len(rows) > nmax:
        rows = [rows[i] for i in rng.choice(len(rows), nmax, replace=False)]
    q = np.stack([segs[si]["joint_pos"][segs[si]["body_k"][j]] for si, j in rows]).astype(np.float64)
    rp = np.stack([segs[si]["root_pos"][segs[si]["body_k"][j]] for si, j in rows])
    rq = np.stack([segs[si]["root_quat"][segs[si]["body_k"][j]] for si, j in rows])
    bp = np.stack([segs[si]["body_pos"][j] for si, j in rows]).astype(np.float64)
    W = m.to_world(m.fk_body(q, jn), rp, rq)
    errs = {n: np.linalg.norm(W[n][1] - bp[:, bn.index(n)], axis=1) * 1000 for n in LINKS}
    e = np.concatenate(list(errs.values()))
    worst = max(errs, key=lambda n: errs[n].max())
    return dict(n_states=len(rows), max_mm=round(float(e.max()), 4), p99_mm=round(float(np.percentile(e, 99)), 4),
                worst_link=worst, pass_le_5mm=bool(e.max() <= 5.0))


def terrain_recheck(segs, corners, ncorn, pts, idx, table, nsample=3000, seed=1):
    import warp as wp  # noqa: PLC0415

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    pts, idx = np.asarray(pts, np.float32), np.asarray(idx, np.int32)
    mesh = wp.Mesh(points=wp.array(pts, dtype=wp.vec3, device="cpu"), indices=wp.array(idx.ravel(), dtype=wp.int32,
                                                                                         device="cpu"))

    @wp.kernel
    def down(mid: wp.uint64, s: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
        i = wp.tid()
        q = wp.mesh_query_ray(mid, s[i], wp.vec3(0.0, 0.0, -1.0), 1.0e6)
        if q.result:
            out[i] = s[i][2] - q.t
        else:
            out[i] = wp.nan

    rng = np.random.default_rng(seed)
    C = corners.shape[0]
    rows = []
    for _ in range(nsample):
        si = int(rng.integers(len(segs)))
        k = int(rng.integers(len(segs[si]["k"])))
        rows.append((si, k, int(rng.integers(C))))
    P = []
    for si, k, ci in rows:
        s = segs[si]
        R = qmat_batch(s["root_quat"][k])
        P.append(s["root_pos"][k] + corners[ci] @ R.T)
    P = np.stack(P)                                                  # (n, K, 3) float64
    starts = P.reshape(-1, 3).copy()
    starts[:, 2] += 5.0
    out = wp.zeros(len(starts), dtype=float, device="cpu")
    wp.launch(down, dim=len(starts), inputs=[mesh.id, wp.array(starts.astype(np.float32), dtype=wp.vec3, device="cpu"),
                                             out], device="cpu")
    h = out.numpy().astype(np.float64).reshape(P.shape[:2])
    if table is not None:
        for n, (si, k, ci) in enumerate(rows):
            e = segs[si]["env"]
            kk = int(segs[si]["k"][k])
            tpos, tquat = ((table["pos_t"][kk, e], table["quat_t"][kk, e]) if "pos_t" in table
                           else (table["pos"][e], table["quat"][e]))
            Rt = qmat_batch(tquat)
            loc = (P[n] - tpos) @ Rt
            sx, sy, sz = table["size"]
            inside = (np.abs(loc[:, 0]) <= sx / 2) & (np.abs(loc[:, 1]) <= sy / 2) & (loc[:, 2] >= -sz / 2)
            top = tpos[2] + sz / 2
            h[n] = np.where(inside, np.fmax(h[n], top), h[n])
    clr = P[..., 2] - h
    d_min, d_low = [], []
    for n, (si, k, ci) in enumerate(rows):
        kc = ncorn[ci]
        ci_ = np.where(np.isfinite(clr[n]), clr[n], np.inf)
        cm = ci_[:kc].min()
        tied = P[n, :, 2] <= P[n, :, 2].min() + 1.0e-3            # floor_hook.LOW_TIE_M
        cl = ci_[tied].min()
        isaac_min, isaac_low = float(segs[si]["c_min"][k][ci]), float(segs[si]["c_low"][k][ci])
        if np.isfinite(cm) and np.isfinite(isaac_min):
            d_min.append(abs(cm - isaac_min))
        if np.isfinite(cl) and np.isfinite(isaac_low):
            d_low.append(abs(cl - isaac_low))
    d_min, d_low = np.asarray(d_min) * 1000, np.asarray(d_low) * 1000
    return dict(n_sample=nsample, n_compared_min=int(len(d_min)), max_abs_diff_c_min_mm=round(float(d_min.max()), 4)
                if len(d_min) else None, max_abs_diff_c_low_mm=round(float(d_low.max()), 4) if len(d_low) else None,
                pass_le_1mm=bool(len(d_min) and d_min.max() <= 1.0 and (not len(d_low) or d_low.max() <= 1.0)),
                mesh_points=int(len(pts)), mesh_tris=int(len(idx)))


# ===================================================================================== leg distances
def leg_distances(m, segs, jn, dense, caps, cut, nproc, label):
    """per part: (N_states, C) min leg distance (m), exact flag; plus the measured quantisation error."""
    t0 = time.time()
    q = np.concatenate([s["joint_pos"] for s in segs]).astype(np.float64)
    N, C = len(q), len(dense)
    poses, inv = {}, {}
    nuniq = {}
    for tag in LEG_TAGS:
        cols = [jn.index(f"{tag}_{j}_RevoluteJoint") for j in ("Body_Hip", "Hip_Femur", "Femur_Tibia")]
        st_deg = np.degrees(q[:, cols])
        for kind in KINDS:
            u, iv = quantise(st_deg, kind)
            P = leg_fk(m, tag, np.radians(u))
            poses[(tag, kind)] = P[kind]
            inv[(tag, kind)] = iv
            nuniq[f"{tag}_{kind}"] = int(len(u))
    _G.update(poses=poses, dense=dense, caps=caps, cut=cut, model=m)
    ctx = get_context("fork")
    best = np.full((N, C), np.inf, np.float32)
    arg = np.full((N, C), -1, np.int16)
    nq = 0
    with ctx.Pool(nproc, initializer=_winit) as pool:
        for ci, res, n_ in pool.imap_unordered(_cam_job, range(C)):
            nq += n_
            for li, link in enumerate(LINKS[1:]):
                tag, kind = link.split("_")
                v, ex = res[link]
                vv = v[inv[(tag, kind)]]
                better = vv < best[:, ci]
                best[better, ci] = vv[better]
                arg[better, ci] = li
        # quantisation check: a random sample of states, unquantised FK, every leg
        rng = np.random.default_rng(7)
        ns = min(600, N)
        pick = rng.choice(N, ns, replace=False)
        st_by_leg = {}
        for tag in LEG_TAGS:
            cols = [jn.index(f"{tag}_{j}_RevoluteJoint") for j in ("Body_Hip", "Hip_Femur", "Femur_Tibia")]
            st_by_leg[tag] = q[pick][:, cols]
        qerr = []
        for ci, d in pool.imap_unordered(_check_job, [(ci, st_by_leg) for ci in range(C)]):
            b = best[pick, ci].astype(np.float64)
            msk = b < cut
            if msk.any():
                qerr.append(np.abs(d[msk] - b[msk]))
    qerr = np.concatenate(qerr) * 1000 if qerr else np.zeros(0)
    info = dict(n_states=int(N), unique_states=nuniq, point_queries=int(nq), wall_s=round(time.time() - t0, 1),
                quantisation_check=dict(n_states=int(ns), n_values_below_cut=int(len(qerr)),
                                        max_abs_err_mm=round(float(qerr.max()), 3) if len(qerr) else None,
                                        p99_abs_err_mm=round(float(np.percentile(qerr, 99)), 3) if len(qerr) else None),
                cut_mm=cut * 1000)
    print(f"[read_floor] {label}: legs {N} states x {C} cams in {info['wall_s']} s ({nq:.3g} point queries); "
          f"quantisation max err {info['quantisation_check']['max_abs_err_mm']} mm", flush=True)
    return best, arg, info

# ===================================================================================== terrain: dense recheck
def terrain_dense(part, segs, P, T, table, corners, ncorn, dense, screen_m, nproc):
    """-> tcorner_mm, tdense_mm, relief_mm (N, C) float32 and an info dict (selection, casts, checks)."""
    rp = np.concatenate([s["root_pos"] for s in segs]).astype(np.float64)
    R = qmat_batch(np.concatenate([s["root_quat"] for s in segs]))
    cmin = np.concatenate([s["c_min"] for s in segs]).astype(np.float32)
    seg_of = np.concatenate([np.full(len(s["k"]), si) for si, s in enumerate(segs)])
    env_of = np.concatenate([np.full(len(s["k"]), s["env"]) for s in segs])
    _, rho = envelope_disks(corners, ncorn)
    t0 = time.time()
    bound = TerrainBound(P, T, float(rho.max()))
    tf = table_frames(table, env_of, np.concatenate([s["k"] for s in segs]))
    sel = select_pairs(rp, R, cmin.astype(np.float64), corners, ncorn, bound, screen_m, tf, all_pairs=(part == "b"))
    t_sel = time.time() - t0
    dres = dense_recheck(rp, R, seg_of, sel["mask"], dense, corners, ncorn, P, T, bound, tf, nproc=nproc, label=part)
    tcorner = np.where(np.isfinite(cmin), cmin * 1000, np.inf).astype(np.float32)
    tdense = tcorner.copy()
    relief = np.full(tcorner.shape, np.nan, np.float32)
    pn, pc = dres["pn"], dres["pc"]
    dm = np.where(np.isfinite(dres["dmin"]), dres["dmin"] * 1000, np.inf).astype(np.float32)
    tdense[pn, pc] = dm
    relief[pn, pc] = dres["relief"] * 1000
    ca = tcorner[pn, pc]
    fin = np.isfinite(ca) & np.isfinite(dm)
    excess = (dm - ca)[fin]
    corr = (ca - dm)[fin]
    # dense <= corner holds by construction (the corners are dense points), up to the table-edge rule's float32 (hook,
    # GPU) vs float64 (here) tie: a corner within float noise of the table footprint edge can be "inside" for one and
    # "outside" for the other (full run 2026-10-27: 5 of 11.5 M part-c pairs, every one with a corner <= 0.0015 mm from
    # the edge). Such pairs keep the corner value (the conservative min over the same point set); any other excess fails.
    ex_i = np.flatnonzero(fin)[excess > 0.05]
    edge_tie, edge_dist_mm = [], []
    for g in ex_i:
        ns_, c_ = int(pn[g]), int(pc[g])
        ok = False
        if tf is not None:
            Cw = rp[ns_] + corners[c_][: ncorn[c_]] @ R[ns_].T
            loc = (Cw - tf["pos"][ns_]) @ tf["R"][ns_]
            sx, sy = tf["size"][0], tf["size"][1]
            dist = float(np.minimum(np.abs(np.abs(loc[:, 0]) - sx / 2), np.abs(np.abs(loc[:, 1]) - sy / 2)).min())
            edge_dist_mm.append(round(dist * 1000, 4))
            ok = dist <= 1.0e-5
        edge_tie.append(ok)
    edge_tie = np.asarray(edge_tie, bool)
    if len(ex_i):
        tdense[pn[ex_i], pc[ex_i]] = np.minimum(tdense[pn[ex_i], pc[ex_i]], ca[ex_i])
    lb_unsel = np.where(sel["mask"], np.inf, sel["lb"])
    i_worst = int(np.argmax(corr)) if len(corr) else None
    worst = None
    if i_worst is not None:
        g = np.flatnonzero(fin)[i_worst]
        s = segs[int(seg_of[pn[g]])]
        k = int(pn[g] - np.searchsorted(seg_of, seg_of[pn[g]]))
        worst = dict(camera_index=int(pc[g]), env=int(s["env"]), k=k, cell=s["label"], corner_mm=round(float(ca[g]), 2),
                     dense_mm=round(float(dm[g]), 2), relief_mm=round(float(relief[pn[g], pc[g]]), 2))
    info = dict(screen_mm=screen_m * 1000, bound=bound.info(), selection=sel["why"], select_wall_s=round(t_sel, 1),
                cast=dres["info"],
                dense_le_corner_max_excess_mm=round(float(excess.max()), 4) if len(excess) else None,
                n_excess_pairs=int(len(ex_i)), n_excess_table_edge_ties=int(edge_tie.sum()),
                excess_corner_to_table_edge_mm=edge_dist_mm[:20],
                pass_dense_le_corner=bool(edge_tie.all()),
                n_cast_with_miss=int((dres["nmiss"] > 0).sum()),
                max_correction_mm=round(float(corr.max()), 2) if len(corr) else None,
                n_corrected_gt_1mm=int((corr > 1.0).sum()), n_corrected_gt_10mm=int((corr > 10.0).sum()),
                worst_correction=worst,
                guaranteed_min_dense_mm_of_unselected=(round(float(lb_unsel.min()) * 1000, 2)
                                                       if np.isfinite(lb_unsel.min()) else None),
                n_le0_corner=int((tcorner <= STRIKE_MM).sum()), n_le0_dense=int((tdense <= STRIKE_MM).sum()),
                n_lt10_corner=int((tcorner < NEAR_MM).sum()), n_lt10_dense=int((tdense < NEAR_MM).sum()))
    print(f"[read_floor] {part} dense terrain: {json.dumps({k: info[k] for k in ('selection', 'max_correction_mm', 'n_le0_corner', 'n_le0_dense', 'pass_dense_le_corner')})}",
          flush=True)
    return tcorner, tdense, relief, info


# ===================================================================================== per part summary
def seg_starts(lens):
    return np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)


def strikes(v_mm, starts, labels, envs, dt, thr, mask=None, top=30, extra=None):
    """per camera: the episodes (cells) with at least one value <= thr: first-strike step / time, the number of
    steps at or below thr (information: a resting body counts every step), the max protrusion (-min, mm)."""
    V = np.asarray(v_mm, np.float32)
    if mask is not None:
        V = np.where(mask[:, None], V, np.inf)
    N, C = V.shape
    st = starts[:-1]
    s = V <= thr
    any_e = np.logical_or.reduceat(s, st, axis=0)
    nst = np.add.reduceat(s.astype(np.int32), st, axis=0)
    minv = np.minimum.reduceat(V, st, axis=0)
    first = np.minimum.reduceat(np.where(s, np.arange(N, dtype=np.int32)[:, None], np.int32(N)), st, axis=0)
    out = []
    for ci in range(C):
        es = np.flatnonzero(any_e[:, ci])
        rows = []
        for e in es:
            k1 = int(first[e, ci] - starts[e])
            r = dict(cell=labels[e], env=int(envs[e]), first_strike_k=k1, first_strike_t_s=round(k1 * dt, 3),
                     n_steps_le=int(nst[e, ci]), min_mm=round(float(minv[e, ci]), 2),
                     max_protrusion_mm=round(max(0.0, -float(minv[e, ci])), 2))
            if extra is not None:
                r.update(extra(e))
            rows.append(r)
        rows.sort(key=lambda r: r["min_mm"])
        out.append(dict(rule_mm=f"<={thr:g}", n_episodes=int(len(st)), n_episodes_strike=int(len(es)),
                        n_steps_le=int(nst[:, ci].sum()), episodes=rows[:top], listed=min(top, len(rows))))
    return out


def cams_stats(names, tdense, tcorner, relief, legs, leg_arg, ep, splits, row_info, cut):
    legmm = legs.astype(np.float64) * 1000
    cams = {}
    for ci, nm in enumerate(names):
        rec = {}
        for sp, msk in splits.items():
            if not msk.any():
                continue
            gi = np.flatnonzero(msk)

            def wr_t(i, _gi=gi, _ci=ci):
                g = int(_gi[i])
                d = row_info(g)
                d["corner_mm"] = round(float(tcorner[g, _ci]), 2) if np.isfinite(tcorner[g, _ci]) else None
                d["relief_mm"] = round(float(relief[g, _ci]), 2) if np.isfinite(relief[g, _ci]) else None
                return d

            def wr_l(i, _gi=gi, _ci=ci):
                d = row_info(int(_gi[i]))
                d["leg_link"] = LINKS[1 + int(leg_arg[_gi[i], _ci])] if leg_arg[_gi[i], _ci] >= 0 else None
                return d

            rec[sp] = dict(terrain=stats_block(tdense[gi, ci].astype(np.float64), ep[gi], worst_rows=wr_t),
                           terrain_corner=stats_block(tcorner[gi, ci].astype(np.float64), ep[gi]),
                           legs=stats_block(legmm[gi, ci], ep[gi], cens_mm=cut * 1000, worst_rows=wr_l,
                                            strike_mm=LEG_CONTACT_MM))
        cams[nm] = rec
    return cams


def pair_rollup(cams, names):
    """per candidate angle: the two sides / ends pooled -> the worse side's numbers."""
    out = {}
    for nm in names:
        mount, side, toe, pit = nm.split("|")
        key = f"{mount}|{toe}|{pit}"
        out.setdefault(key, []).append(nm)
    roll = {}

    def num(x):
        return float(str(x).lstrip(">=")) if x is not None else math.inf

    for key, nms in out.items():
        r = {}
        for sp in cams[nms[0]]:
            r[sp] = {}
            for what in ("terrain", "terrain_corner", "legs"):
                blocks = [cams[n][sp][what] for n in nms if sp in cams[n]]
                r[sp][what] = dict(min_mm=min((b.get("min_mm") for b in blocks), key=num, default=None),
                                   n_le0=sum(b.get("n_le0", 0) for b in blocks),
                                   n_lt10=sum(b.get("n_lt10", 0) for b in blocks),
                                   worst_side=min(nms, key=lambda n: num(cams[n][sp][what].get("min_mm"))))
        roll[key] = dict(cameras=nms, splits=r)
    return roll


def cells_b(segs, names, tdense, tcorner, relief, legs, cut, dt):
    """part b: per drop cell x camera -- min dense clearance (time), corner min, strike (first time, max protrusion,
    steps), the relief under the envelope at the min state and its max over the cell, the flag."""
    starts = seg_starts([len(s["k"]) for s in segs])
    out = {}
    for ci, nm in enumerate(names):
        rows = []
        for si, s in enumerate(segs):
            a, b = int(starts[si]), int(starts[si + 1])
            x = tdense[a:b, ci].astype(np.float64)
            km = int(np.argmin(x))
            mn = float(x[km])
            st = np.flatnonzero(x <= STRIKE_MM)
            rl = relief[a:b, ci].astype(np.float64)
            r_at = float(rl[km]) if np.isfinite(rl[km]) else None
            r_max = float(np.nanmax(rl)) if np.isfinite(rl).any() else None
            margin = abs(mn)                     # distance of the cell's verdict from the 0-mm strike line
            lg = legs[a:b, ci].astype(np.float64) * 1000
            rows.append(dict(cell=s["label"], env=int(s["env"]), min_mm=round(mn, 2), min_t_s=round(km * dt, 3),
                             corner_min_mm=round(float(tcorner[a:b, ci].min()), 2),
                             strike=bool(len(st)), first_strike_t_s=(round(int(st[0]) * dt, 3) if len(st) else None),
                             n_steps_le0=int(len(st)), max_protrusion_mm=round(max(0.0, -mn), 2),
                             relief_at_min_mm=(round(r_at, 2) if r_at is not None else None),
                             relief_max_mm=(round(r_max, 2) if r_max is not None else None),
                             margin_judged_mm=round(margin, 2),
                             relief_flag=bool(r_at is not None and math.isfinite(margin) and r_at >= margin),
                             legs_min_mm=(round(float(lg.min()), 1) if lg.min() < cut * 1000 else f">={cut * 1000:g}"),
                             legs_contact=bool((lg <= LEG_CONTACT_MM).any())))
        sk = [r for r in rows if r["strike"]]
        out[nm] = dict(n_cells=len(rows), n_cells_strike=len(sk), n_cells_flagged=sum(r["relief_flag"] for r in rows),
                       n_cells_strike_flagged=sum(r["relief_flag"] for r in sk),
                       first_strike_t_s_min=min((r["first_strike_t_s"] for r in sk), default=None),
                       max_protrusion_mm=max((r["max_protrusion_mm"] for r in sk), default=0.0),
                       n_steps_le0_info=int(sum(r["n_steps_le0"] for r in rows)),
                       n_cells_legs_contact=sum(r["legs_contact"] for r in rows),
                       cells=sorted(rows, key=lambda r: r["min_mm"]))
    return out


def per_cell(segs, names, tdense, tcorner, legs, cut):
    starts = seg_starts([len(s["k"]) for s in segs])
    cells = sorted({s["label"] for s in segs})
    out = {}
    for c in cells:
        idx = [si for si, s in enumerate(segs) if s["label"] == c]
        rows = np.concatenate([np.arange(starts[si], starts[si + 1]) for si in idx])
        epi = np.concatenate([np.full(starts[si + 1] - starts[si], si) for si in idx])
        rec = {}
        for ci, nm in enumerate(names):
            cm = tdense[rows, ci].astype(np.float64)
            cc = tcorner[rows, ci].astype(np.float64)
            lg = legs[rows, ci].astype(np.float64) * 1000
            rec[nm] = dict(terrain_min_mm=round(float(np.min(cm)), 1), terrain_corner_min_mm=round(float(np.min(cc)), 1),
                           terrain_n_le0=int((cm <= 0).sum()), terrain_eps_le0=int(len(np.unique(epi[cm <= 0]))),
                           terrain_n_lt10=int((cm < 10).sum()),
                           legs_min_mm=(round(float(lg.min()), 1) if lg.min() < cut * 1000 else f">={cut * 1000:g}"),
                           legs_n_le3=int((lg <= LEG_CONTACT_MM).sum()), legs_n_lt10=int((lg < 10).sum()))
        out[c] = dict(n_envs=len(idx), cameras=rec)
    return out


def fmt(x):
    return "-" if x is None else (str(x) if isinstance(x, str) else f"{x:.1f}")


# ===================================================================================== part a values (for the merge)
def a_values_from_segs(segs, meta, tdense, tcorner, relief, legs, leg_arg, seed):
    k = np.concatenate([s["k"] for s in segs]).astype(np.int32)
    env = np.concatenate([np.full(len(s["k"]), s["env"]) for s in segs]).astype(np.int32)
    phase = np.concatenate([s["phase"] for s in segs]).astype(np.int8)
    trig = np.concatenate([np.full(len(s["k"]), -1 if s["trigger_k"] is None else s["trigger_k"]) for s in segs])
    rq = np.concatenate([s["root_quat"] for s in segs])
    roll, pitch = euler_xyz(rq)
    rz = np.concatenate([s["root_pos"][:, 2] for s in segs])
    cast = np.flatnonzero(np.isfinite(relief.ravel()) | (tdense.ravel() != tcorner.ravel()))
    return dict(seed=np.int32(seed), dt=np.float64(meta["step_dt"]), k=k, env=env, phase=phase,
                trigger_k=trig.astype(np.int32), roll_deg=np.degrees(roll).astype(np.float32),
                pitch_deg=np.degrees(pitch).astype(np.float32), root_z=rz.astype(np.float32),
                tdense_mm=tdense.astype(np.float32), legs_m=legs.astype(np.float32), leg_arg=leg_arg.astype(np.int16),
                cast_flat=cast.astype(np.int64), tcorner_at_cast=tcorner.ravel()[cast].astype(np.float32),
                relief_at_cast=relief.ravel()[cast].astype(np.float32))


def a_unpack(v):
    td = v["tdense_mm"]
    tc = td.copy()
    tc.ravel()[v["cast_flat"]] = v["tcorner_at_cast"]
    rl = np.full(td.shape, np.nan, np.float32)
    rl.ravel()[v["cast_flat"]] = v["relief_at_cast"]
    return td, tc, rl


def a_report(names, V, cut, label):
    """part a stats from (possibly pooled) values V (dict of arrays; 'seed' per state)."""
    td, tc, rl, legs, la = V["tdense_mm"], V["tcorner_mm"], V["relief_mm"], V["legs_m"], V["leg_arg"]
    seed, env, k, phase, trig, dt = V["seed"], V["env"], V["k"], V["phase"], V["trigger_k"], float(V["dt"])
    ep = seed.astype(np.int64) * 100000 + env

    def row_info(g):
        d = dict(seed=int(seed[g]), env=int(env[g]), k=int(k[g]), t_s=round(int(k[g]) * dt, 3), cell=f"s{int(seed[g])}_env{int(env[g])}",
                 roll_deg=round(float(V["roll_deg"][g]), 1), pitch_deg=round(float(V["pitch_deg"][g]), 1),
                 root_z=round(float(V["root_z"][g]), 4))
        if trig[g] >= 0:
            d["trigger_k"] = int(trig[g])
            d["t_after_trigger_s"] = round((int(k[g]) - int(trig[g])) * dt, 3)
        return d

    splits = {"all_real": phase != 2, "walk": phase == 0, "post_trigger": phase == 1, "post_forced_trigger": phase == 2}
    cams = cams_stats(names, td, tc, rl, legs, la, ep, splits, row_info, cut)
    chg = np.flatnonzero(np.diff(ep) != 0) + 1
    starts = np.concatenate([[0], chg, [len(ep)]]).astype(np.int64)
    labels = [f"s{int(seed[a])}_env{int(env[a])}" for a in starts[:-1]]
    envs = [int(env[a]) for a in starts[:-1]]
    trig_e = [int(trig[a]) for a in starts[:-1]]

    def extra(e):
        return dict(trigger_k=(trig_e[e] if trig_e[e] >= 0 else None))

    real = phase != 2
    st_t = strikes(td, starts, labels, envs, dt, STRIKE_MM, mask=real, extra=extra)
    st_l = strikes(legs.astype(np.float64) * 1000, starts, labels, envs, dt, LEG_CONTACT_MM, mask=real, extra=extra)
    for ci, nm in enumerate(names):
        cams[nm]["strikes_all_real"] = dict(terrain=st_t[ci], legs=st_l[ci])
    return dict(label=label, n_episodes=int(len(starts) - 1), n_states=int(len(ep)), step_dt=dt, cameras=cams,
                by_candidate=pair_rollup({n: {s: v for s, v in c.items() if s in splits} for n, c in cams.items()},
                                         names))


# ===================================================================================== provenance / shared dir
def reader_sha():
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256()
    for f in (HERE / "read_floor.py", HERE / "floor_dense.py"):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def load_selftest():
    try:
        return json.loads((HERE / "results" / "floor_dense_selftest.json").read_text())
    except Exception:  # noqa: BLE001
        return None


def update_provenance(shared: Path, entries: dict):
    pf = shared / "provenance.json"
    try:
        prov = json.loads(pf.read_text())
    except Exception:  # noqa: BLE001
        prov = {"files": {}}
    prov.setdefault("files", {}).update(entries)
    prov["complete"] = True
    tmp = pf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prov, indent=1, sort_keys=True))
    os.replace(tmp, pf)
    return prov


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


# ===================================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--results", default=None, help="shared results dir (default RUN/results only)")
    ap.add_argument("--cut-mm", type=float, default=150.0)
    ap.add_argument("--nproc", type=int, default=28)
    ap.add_argument("--dense-screen-mm", type=float, default=60.0)
    ap.add_argument("--dense-nproc", type=int, default=16)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--a-runs", nargs="*", default=None, help="merge: the runs whose part a to pool (default: every "
                    "part-a run in SHARED/provenance.json)")
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args()
    if a.merge_only:
        if not a.results:
            raise SystemExit("--merge-only needs --results SHARED_DIR")
        merge(Path(a.results).resolve(), [Path(r).resolve() for r in a.a_runs] if a.a_runs else None, a.cut_mm / 1000)
        return
    if not a.run:
        raise SystemExit("--run RUN_DIR is required (or --merge-only)")
    run = Path(a.run).resolve()
    own = run / "results"
    own.mkdir(parents=True, exist_ok=True)
    shared = Path(a.results).resolve() if a.results else None
    if shared is not None and shared == own:
        shared = None
    if shared is not None and run.name.startswith("shakedown") and shared == (HERE / "results").resolve():
        raise SystemExit(f"refusing to write the shakedown run {run} into the shared {shared} (it would replace the "
                         "full run's floor_a_s<seed> / b / c files); omit --results")
    if shared is not None:
        shared.mkdir(parents=True, exist_ok=True)
    env_npz = run / "envelopes.npz" if (run / "envelopes.npz").exists() else HERE / "results" / "envelopes.npz"
    ev = np.load(env_npz)
    names = [str(s) for s in ev["names"]]
    off = ev["dense_off"]
    dense = [ev["dense"][off[i]:off[i + 1]].astype(np.float64) for i in range(len(names))]
    corners, ncorn = ev["corners"].astype(np.float64), ev["n_corners"]
    m = CrabModel()
    caps = link_capsules(m)
    cut = a.cut_mm / 1000.0
    screen = a.dense_screen_mm / 1000.0
    checks, parts_out = {}, {}
    t0 = time.time()
    sha = reader_sha()

    parts = []
    if (run / "a" / "fall_floor.json").exists():
        parts.append(("a", run / "a"))
    if (run / "b" / "limp_floor.json").exists():
        parts.append(("b", run / "b"))
    for d in sorted(run.glob("c_s*")):
        if (d / "table_floor.json").exists():
            parts.append((d.name, d))
    if not parts:
        raise SystemExit(f"no part outputs under {run}")

    prov_entries = {}
    for part, d in parts:
        seed_a = None
        if part == "a":
            segs, meta, mesh_npz, table = load_part_a(d)
            sm = re.search(r"seed0*(\d+)", meta["stamp"])
            seed_a = int(sm.group(1)) if sm else 0
        elif part == "b":
            def cell_b(i, fj):
                c = fj["cells"][i]
                return f"roll{c['roll_deg']:+.0f}_pitch{c['pitch_deg']:+.0f}"
            segs, meta, mesh_npz, table = load_traj_part(d, "limp", cell_b)
        else:
            summ = json.loads(next((d / "sht").glob("*_summary.json")).read_text())
            cells_c, epc = summ["meta"]["cells"], int(summ["meta"]["envs_per_cell"])

            def cell_c(i, fj, _c=cells_c, _e=epc):
                return _c[i // _e]
            segs, meta, mesh_npz, table = load_traj_part(d, "table", cell_c)
            meta["sht_summary_cells"] = summ.get("cells")
        jn, bn = meta["joint_names"], meta["body_names"]
        dt = meta["step_dt"]
        print(f"[read_floor] part {part}: {len(segs)} episodes, {sum(len(s['k']) for s in segs)} states", flush=True)
        zm = np.load(mesh_npz)
        P, T = zm["points"].astype(np.float32), zm["indices"].astype(np.int32).reshape(-1, 3)
        ck = dict(fk=fk_check(m, segs, jn, bn), terrain_recheck=terrain_recheck(segs, corners, ncorn, P, T, table))
        print(f"[read_floor] part {part} checks: {json.dumps(ck)}", flush=True)
        tcorner, tdense, relief, dinfo = terrain_dense(part, segs, P, T, table, corners, ncorn, dense, screen,
                                                        a.dense_nproc)
        del P, T, zm
        ck["terrain_dense"] = dinfo
        legs, leg_arg, linfo = leg_distances(m, segs, jn, dense, caps, cut, a.nproc, part)
        ck["legs"] = linfo
        checks[part] = ck
        seg_of = np.concatenate([np.full(len(s["k"]), si) for si, s in enumerate(segs)])
        k_of = np.concatenate([s["k"] for s in segs])
        ep = np.concatenate([np.full(len(s["k"]), s["env"]) for s in segs])
        starts = seg_starts([len(s["k"]) for s in segs])

        def row_info(gi, _segs=segs):
            s = _segs[int(seg_of[gi])]
            k = int(k_of[gi])
            r, p = euler_xyz(s["root_quat"][k])
            d_ = dict(env=int(s["env"]), k=k, t_s=round(k * dt, 3), cell=s["label"],
                      roll_deg=round(math.degrees(float(r)), 1), pitch_deg=round(math.degrees(float(p)), 1),
                      root_z=round(float(s["root_pos"][k][2]), 4))
            if s["trigger_k"] is not None:
                d_["trigger_k"] = int(s["trigger_k"])
                d_["t_after_trigger_s"] = round((k - int(s["trigger_k"])) * dt, 3)
            return d_

        if part == "a":
            vals = a_values_from_segs(segs, meta, tdense, tcorner, relief, legs, leg_arg, seed_a)
            np.savez_compressed(own / "floor_a_values.npz", **vals, names=np.asarray(names), run=np.asarray(str(run)))
            V = dict(vals)
            V["seed"] = np.full(len(vals["k"]), seed_a, np.int32)
            V["tdense_mm"], V["tcorner_mm"], V["relief_mm"] = tdense, tcorner, relief
            po = a_report(names, V, cut, f"part a seed {seed_a}")
            po.update(part=part, seed=seed_a, dir=str(d), run=str(run), checks=ck)
            po["triggers"] = dict(events=meta["trigger_events"], open=meta["open_triggers"],
                                  test_trigger_step=meta["test_trigger_step"],
                                  termination_reason=meta["termination_reason"], hold_steps=meta["hold_steps"],
                                  stamp=meta["stamp"])
            po["replay_vs_recorded"] = replay_check(meta, segs)
        else:
            splits = {"all": np.ones(len(ep), bool)}
            cams = cams_stats(names, tdense, tcorner, relief, legs, leg_arg, ep, splits, row_info, cut)
            labels = [s["label"] for s in segs]
            envs = [int(s["env"]) for s in segs]
            st_t = strikes(tdense, starts, labels, envs, dt, STRIKE_MM)
            st_l = strikes(legs.astype(np.float64) * 1000, starts, labels, envs, dt, LEG_CONTACT_MM)
            for ci, nm in enumerate(names):
                cams[nm]["strikes_all"] = dict(terrain=st_t[ci], legs=st_l[ci])
            po = dict(part=part, dir=str(d), run=str(run), n_episodes=len(segs), n_states=int(len(ep)), step_dt=dt,
                      checks=ck, cameras=cams,
                      by_candidate=pair_rollup({n: {"all": c["all"]} for n, c in cams.items()}, names))
        if part == "b":
            fj = meta["floor_json"]
            po["cells"] = fj["cells"]
            po["applied_torque_absmax"] = fj.get("applied_torque_absmax")
            po["cells_b"] = cells_b(segs, names, tdense, tcorner, relief, legs, cut, dt)
            po["cell_minima"] = {c: v["cameras"] for c, v in per_cell(segs, names, tdense, tcorner, legs, cut).items()}
        if part.startswith("c_s"):
            po["per_cell"] = per_cell(segs, names, tdense, tcorner, legs, cut)
        po.update(reader_sha=sha, written_at=time.strftime("%Y-%m-%dT%H:%M:%S"), complete=True)
        write_json(own / f"floor_{part}.json", po)
        if shared is not None:
            key = f"a_s{seed_a}" if part == "a" else part
            write_json(shared / f"floor_{key}.json", po)
            prov_entries[f"floor_{key}.json"] = dict(run=str(run), part=part, seed=seed_a, reader_sha=sha,
                                                     written_at=po["written_at"],
                                                     values=(str(own / "floor_a_values.npz") if part == "a" else None))
        parts_out[part] = po
        del legs, leg_arg, tdense, tcorner, relief
        print(f"[read_floor] part {part} written ({time.time() - t0:.0f} s)", flush=True)

    checks_all = dict(parts=checks, fk_pass=all(c["fk"]["pass_le_5mm"] for c in checks.values()),
                      terrain_recheck_pass=all(c["terrain_recheck"]["pass_le_1mm"] for c in checks.values()),
                      terrain_dense_pass=all(c["terrain_dense"]["pass_dense_le_corner"] for c in checks.values()),
                      reader_sha=sha, run=str(run), dense_selftest=load_selftest(), complete=True)
    write_json(own / "floor_checks.json", checks_all)
    md = summary_md(f"read of `{run}`", parts_out, {run.name: checks_all}, names, cut, screen)
    (own / "summary.md").write_text(md)
    if shared is not None:
        write_json(shared / f"floor_checks__{run.name}.json", checks_all)
        (shared / f"summary__{run.name}.md").write_text(md)
        prov_entries[f"floor_checks__{run.name}.json"] = dict(run=str(run), part="checks", reader_sha=sha)
        prov_entries[f"summary__{run.name}.md"] = dict(run=str(run), part="summary", reader_sha=sha)
        update_provenance(shared, prov_entries)
        if not a.no_merge:
            merge(shared, None, cut)
    print(f"[read_floor] done in {time.time() - t0:.0f} s -> {own}" + (f" + {shared}" if shared else ""), flush=True)


def replay_check(meta, segs):
    """pre-trigger root / joint trajectories vs the recorded T* field_hard stamp of the same seed (when shapes match)."""
    rec = sorted(glob.glob("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/"
                           "T4F19_sel_tstar/field_hard__omni/seed*/*/run_meta.json"))
    seed = re.search(r"seed(\d+)", meta["stamp"])
    for f in rec:
        if seed and f"seed{seed.group(1)}" in f:
            rm = json.loads(Path(f).read_text())
            if len(rm["n_steps_per_env"]) != meta["num_envs"]:
                return dict(skipped=f"recorded stamp has {len(rm['n_steps_per_env'])} envs, this run "
                                    f"{meta['num_envs']} (a shakedown): not comparable")
            dmax_p, dmax_q, n, first_div = 0.0, 0.0, 0, []
            for s in segs:
                r = np.load(Path(f).parent / "raw" / f"episode_{s['env']:02d}.npz")
                T = min(len(r["root_pos_w"]), len(s["k"]))
                if s["trigger_k"] is not None:
                    T = min(T, int(s["trigger_k"]) + 1)
                dp = np.abs(r["root_pos_w"][:T] - s["root_pos"][:T]).max(axis=1)
                dq = np.abs(r["joint_pos"][:T] - s["joint_pos"][:T]).max(axis=1)
                dmax_p, dmax_q = max(dmax_p, float(dp.max())), max(dmax_q, float(dq.max()))
                n += T
                nz = np.flatnonzero(dp > 0)
                if len(nz):
                    first_div.append(int(nz[0]))
            return dict(recorded=str(Path(f).parent), steps_compared=n, max_abs_root_pos_m=dmax_p,
                        max_abs_joint_pos_rad=dmax_q, bitwise=bool(dmax_p == 0 and dmax_q == 0),
                        envs_diverging=len(first_div), earliest_divergence_k=min(first_div) if first_div else None)
    return dict(skipped="no recorded stamp of this seed")


# ===================================================================================== merge (pooled part a)
def merge(shared: Path, a_runs, cut):
    """pool part a over seeds -> SHARED/floor_a_pooled.json; rebuild SHARED/summary.md from the shared JSONs."""
    t0 = time.time()
    try:
        prov = json.loads((shared / "provenance.json").read_text())
    except Exception:  # noqa: BLE001
        prov = {"files": {}}
    files = prov.get("files", {})
    if a_runs is None:
        a_runs = sorted({Path(v["run"]) for v in files.values() if v.get("part") == "a"})
    Vs, names, seeds, per_seed = [], None, [], {}
    for r in a_runs:
        f = r / "results" / "floor_a_values.npz"
        if not f.exists():
            print(f"[read_floor] merge: {f} missing (run the reader on {r} first) -- skipped", flush=True)
            continue
        z = np.load(f)
        v = {k: z[k] for k in z.files}
        nm = [str(s) for s in v["names"]]
        if names is None:
            names = nm
        elif nm != names:
            raise SystemExit(f"merge: camera list of {r} differs")
        td, tc, rl = a_unpack(v)
        sd = int(v["seed"])
        if sd in seeds:
            raise SystemExit(f"merge: seed {sd} appears twice ({r})")
        seeds.append(sd)
        Vs.append(dict(seed=np.full(len(v["k"]), sd, np.int32), env=v["env"], k=v["k"], phase=v["phase"],
                       trigger_k=v["trigger_k"], roll_deg=v["roll_deg"], pitch_deg=v["pitch_deg"], root_z=v["root_z"],
                       tdense_mm=td, tcorner_mm=tc, relief_mm=rl, legs_m=v["legs_m"], leg_arg=v["leg_arg"],
                       dt=float(v["dt"])))
        fa = shared / f"floor_a_s{sd}.json"
        if fa.exists():
            j = json.loads(fa.read_text())
            per_seed[sd] = dict(run=str(r), triggers=j.get("triggers"), replay_vs_recorded=j.get("replay_vs_recorded"),
                                n_episodes=j.get("n_episodes"), n_states=j.get("n_states"))
    pooled = None
    if Vs:
        dts = {V["dt"] for V in Vs}
        if len(dts) != 1:
            raise SystemExit(f"merge: step_dt differs across seeds {dts}")
        P_ = {k: np.concatenate([V[k] for V in Vs]) for k in Vs[0] if k != "dt"}
        P_["dt"] = Vs[0]["dt"]
        pooled = a_report(names, P_, cut, f"part a pooled seeds {sorted(seeds)}")
        pooled.update(part="a_pooled", seeds=sorted(seeds), runs=[str(r) for r in a_runs], per_seed=per_seed,
                      reader_sha=reader_sha(), written_at=time.strftime("%Y-%m-%dT%H:%M:%S"), complete=True)
        write_json(shared / "floor_a_pooled.json", pooled)
        update_provenance(shared, {"floor_a_pooled.json": dict(run=";".join(str(r) for r in a_runs), part="a_pooled",
                                                               seeds=sorted(seeds), reader_sha=reader_sha())})
    # rebuild the shared summary from the shared JSONs
    try:
        prov = json.loads((shared / "provenance.json").read_text())
    except Exception:  # noqa: BLE001
        prov = {"files": {}}
    files = prov.get("files", {})
    parts_out, checks = {}, {}
    if pooled is not None:
        parts_out["a (pooled)"] = pooled
    for fn in sorted(files):
        v = files[fn]
        if v.get("part") in ("b",) or str(v.get("part", "")).startswith("c_s"):
            j = json.loads((shared / fn).read_text())
            parts_out[v["part"]] = j
            if names is None:
                names = list(j["cameras"].keys())
        if v.get("part") == "a" and pooled is None:
            j = json.loads((shared / fn).read_text())
            parts_out[f"a seed {v.get('seed')}"] = j
            if names is None:
                names = list(j["cameras"].keys())
        if v.get("part") == "checks":
            checks[Path(v["run"]).name] = json.loads((shared / fn).read_text())
    if names is None:
        print("[read_floor] merge: nothing to summarise", flush=True)
        return
    screen = None
    for c in checks.values():
        for p in c["parts"].values():
            screen = p.get("terrain_dense", {}).get("screen_mm", screen)
    md = summary_md(f"shared results `{shared}`", parts_out, checks, names, cut,
                    (screen or 60.0) / 1000, provenance=files)
    (shared / "summary.md").write_text(md)
    print(f"[read_floor] merge -> {shared} (part a seeds {sorted(seeds)}; {time.time() - t0:.0f} s)", flush=True)


# ===================================================================================== summary
NOMINAL = {"S0": ("t20", "p70"), "S1": ("t20", "p70"), "S2": ("t20", "p60"), "S3": ("t0", "p60"), "S4": ("t0", "p60"),
           "E1": ("t0", "p60"), "E2": ("t0", "p60"), "C0s": ("t0", "p54"), "C0e": ("t0", "p55")}


def is_nominal(name):
    mount, side, toe, pit = name.split("|")
    return NOMINAL.get(mount) == (toe, pit)


def cand_keys(noms):
    out = []
    for n in noms:
        mount, side, toe, pit = n.split("|")
        k = f"{mount}|{toe}|{pit}"
        if k not in out:
            out.append(k)
    return out


def pair_min(rec, noms, key, field):
    mount, toe, pit = key.split("|")
    vals = [rec[n][field] for n in noms if n.split("|")[0] == mount and n.split("|")[2] == toe and n.split("|")[3] == pit]
    return min(vals, key=lambda x: float(str(x).lstrip(">=")))


def definitions_md(cut, screen):
    return [
        "## Definitions (read these first)", "",
        "- **TERRAIN clearance is VERTICAL only** ('directly below'): for a point of the camera envelope, its z minus the "
        "z of the terrain surface straight below it (a world-down cast on the run's terrain mesh; inside the stand-net "
        "table's footprint, the higher of that and the table top). A surface that is not under a point does not count: "
        "a camera moving sideways into a wall, a block face or the table side (a horizontal approach) is NOT measured.",
        "- **corner** = the Isaac recorder's value: the min over the envelope's convex-hull corners. Exact for the "
        "lowest point, but blind to a terrain edge under the envelope between corners. **dense** = the min over every "
        f"sampled envelope point (floor_dense.py), cast for every pair whose rigorous lower bound is below {screen * 1000:g} "
        "mm, every table-row pair whose footprint crosses the table edge, and every part-b pair; pairs not cast are "
        f"guaranteed >= {screen * 1000:g} mm (their corner value is shown, an upper bound). **All strike / near counts use "
        "the dense value.**",
        "- **Negative terrain values are protrusion depth**: the camera has no collider, so the envelope passes into the "
        "surface instead of being stopped. A strike is a value <= 0 mm. A body resting on a strike counts every step, "
        "so step counts are information only; the verdict is per EPISODE / CELL (first-strike time, max protrusion).",
        "- **relief** = max - min of the terrain z under the dense points (the terrain range inside the envelope "
        "footprint). Part b flags a cell (`*`) when the relief at its min-clearance state is >= the margin being "
        "judged = |min dense clearance| (the cell's distance from the 0-mm strike line: the protrusion depth of a "
        "strike, the clearance of a pass). A flagged verdict could flip on flat ground (a strike may be a bump's, a pass "
        "may owe its margin to a dip): it is the terrain's as much as the pose's. The drop tiles are not flat "
        "(`floor_range_m` per cell in floor_b.json = the terrain range under the whole robot at the start).",
        f"- **Leg contact = <= {LEG_CONTACT_MM:g} mm UNSIGNED** distance from the sampled envelope points to the leg-link "
        "meshes (an intersecting leg reads ~0-2.8 mm, never < 0). Leg values >= the cut "
        f"({cut * 1000:g} mm) are censored (`>=`).",
        "- **Sampling caveat (as probe_cpu clearance_dense)**: the envelope is SAMPLED, not solid -- the box surface on a "
        "<= 4 mm grid; the 10 mm bracket modelled as the box's surface samples projected onto the mount plane at 0 and "
        "5 mm (two layers; the bracket's real shape is not specified); S4's 80 mm post as a 20 x 20 mm column (a GUESS). "
        "A feature between samples can be missed by up to about the grid spacing x the local slope (<= ~4 mm); leg "
        "distances carry the 2.8 mm half-diagonal. The corners are exact hull vertices (the lowest point is exact).",
        "- n<10 = below 10 mm. (eps) = episodes / cells with at least one such step.", ""]


def dense_line(p, ck):
    d = ck.get("terrain_dense")
    if not d:
        return None
    s = d["selection"]
    return (f"- part {p} dense terrain: {s['n_selected']} / {s['n_pairs']} pairs cast ({d['cast']['n_rays']:.3g} rays, "
            f"{d['cast']['wall_s']} s; c_min<screen {s['n_cmin_below_screen']}, bound-only {s['n_lb_only']}, "
            f"table-edge-only {s['n_table_edge_only']}{', all pairs' if s['all_pairs'] else ''}); dense <= corner "
            f"{'PASS' if d['pass_dense_le_corner'] else 'FAIL'} (max excess {d['dense_le_corner_max_excess_mm']} mm; "
            f"{d.get('n_excess_pairs', '?')} excess pairs, {d.get('n_excess_table_edge_ties', '?')} of them float ties "
            "on the table edge, kept at the corner value); "
            f"corner -> dense max correction {d['max_correction_mm']} mm, {d['n_corrected_gt_1mm']} pairs > 1 mm, "
            f"{d['n_corrected_gt_10mm']} > 10 mm; steps <= 0 corner {d['n_le0_corner']} -> dense {d['n_le0_dense']}, "
            f"< 10 mm {d['n_lt10_corner']} -> {d['n_lt10_dense']}; "
            + (f"every pair not cast >= {d['guaranteed_min_dense_mm_of_unselected']} mm (bound)"
               if d['guaranteed_min_dense_mm_of_unselected'] is not None else "every pair cast"))


def summary_md(title, parts_out, checks_by_run, names, cut, screen, provenance=None):
    L = [f"# Floor-strike probe (PLAN step 9) -- {title}", ""] + definitions_md(cut, screen)
    if provenance:
        L += ["## Provenance", "", "| file | part | run | reader |", "|---|---|---|---|"]
        for fn in sorted(provenance):
            v = provenance[fn]
            L.append(f"| {fn} | {v.get('part')} | `{v.get('run')}` | {v.get('reader_sha', '-')} |")
        L.append("")
    L += ["## Checks", ""]
    st = load_selftest()
    if st:
        cases = {k: v for k, v in st.items() if isinstance(v, dict) and "corner_clearance_mm" in v}
        L.append(f"- dense-recheck self-test (floor_dense.py --selftest; synthetic block edge under a tilted envelope, "
                 f"{st.get('search', {}).get('valid_cases')} corner-clear cases found): "
                 + "; ".join(f"{k}: {v['camera']} corner {v['corner_clearance_mm']} mm -> dense "
                             f"{v['dense_clearance_mm']} mm (selected {v['selected']})" for k, v in cases.items())
                 + f" -- {'PASS' if st.get('pass') else 'FAIL'}")
    else:
        L.append("- dense-recheck self-test: not run (python -B floor_dense.py --selftest)")
    # only the checks of parts whose shared result file that run still owns (a re-run part supersedes the old run's)
    owned = None
    if provenance:
        owned = {(v.get("part"), Path(str(v.get("run"))).name) for v in provenance.values()}
    for rn, checks in checks_by_run.items():
        for p, c in checks["parts"].items():
            if owned is not None and (p, rn) not in owned:
                continue
            L.append(f"- [{rn}] part {p}: FK vs body_pos_w max {c['fk']['max_mm']} mm over {c['fk']['n_states']} states "
                     f"({'PASS' if c['fk']['pass_le_5mm'] else 'FAIL'} <= 5 mm); corner re-cast (CPU vs Isaac) max |d| "
                     f"{c['terrain_recheck']['max_abs_diff_c_min_mm']} / {c['terrain_recheck']['max_abs_diff_c_low_mm']} "
                     f"mm (min / lowest-point; {'PASS' if c['terrain_recheck']['pass_le_1mm'] else 'FAIL'} <= 1 mm); "
                     f"leg-distance quantisation max err {c['legs']['quantisation_check']['max_abs_err_mm']} mm")
            dl = dense_line(p, c)
            if dl:
                L.append("  " + dl)
    for p, po in parts_out.items():
        L += ["", f"## Part {p} ({po['n_episodes']} episodes, {po['n_states']} states)", ""]
        if p == "a" or p.startswith("a "):
            if "per_seed" in po:
                for sd, ps in po["per_seed"].items():
                    tr = ps.get("triggers") or {}
                    L.append(f"- seed {sd} (`{ps['run']}`): {ps.get('n_episodes')} episodes; crab_failure triggers held "
                             f"{tr.get('hold_steps')} steps: {len(tr.get('events', []))} ended, {len(tr.get('open', []))} "
                             f"open at close; replay vs recorded: {json.dumps(ps.get('replay_vs_recorded'))}")
            else:
                tr = po["triggers"]
                L.append(f"crab_failure triggers held {tr['hold_steps']} steps: {len(tr['events'])} ended, "
                         f"{len(tr['open'])} open at close; test trigger step {tr['test_trigger_step']}. Replay vs the "
                         f"recorded stamp: {json.dumps(po.get('replay_vs_recorded'))}")
            L.append("")
        if p == "b":
            L.append(f"max |applied torque| over the run: {po.get('applied_torque_absmax')} (drives off -> 0)")
            L.append("")
        for sp in [k for k in next(iter(po["cameras"].values())).keys() if not k.startswith("strikes")]:
            L += [f"### {p} / {sp}", "",
                  "| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 "
                  "| n<=3 (eps) | n<10 (eps) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for nm in names:
                r = po["cameras"][nm].get(sp)
                if r is None:
                    continue
                t, tc, lg = r["terrain"], r.get("terrain_corner", {}), r["legs"]
                L.append(f"| {nm} | {fmt(t.get('min_mm'))} | {fmt(tc.get('min_mm'))} | {fmt(t.get('p0.1_mm'))} | "
                         f"{fmt(t.get('p1_mm'))} | {t.get('n_le0', '-')} ({t.get('episodes_le0', '-')}) | "
                         f"{t.get('n_lt10', '-')} ({t.get('episodes_lt10', '-')}) | {fmt(lg.get('min_mm'))} | "
                         f"{fmt(lg.get('p0.1_mm'))} | {fmt(lg.get('p1_mm'))} | {lg.get('n_le0', '-')} "
                         f"({lg.get('episodes_le0', '-')}) | {lg.get('n_lt10', '-')} ({lg.get('episodes_lt10', '-')}) |")
            L.append("")
        skey = next((k for k in next(iter(po["cameras"].values())) if k.startswith("strikes")), None)
        if skey and p != "b":
            L += [f"### {p} / strike episodes ({skey.split('_', 1)[1]}; terrain dense <= 0, legs <= {LEG_CONTACT_MM:g} mm)",
                  ""]
            any_ = False
            for nm in names:
                st = po["cameras"][nm][skey]
                for what in ("terrain", "legs"):
                    s = st[what]
                    if s["n_episodes_strike"]:
                        any_ = True
                        w = s["episodes"][:3]
                        L.append(f"- {nm} {what}: {s['n_episodes_strike']} / {s['n_episodes']} episodes ({s['n_steps_le']} "
                                 "steps, info); worst: " + "; ".join(
                                     f"{e['cell']} first {e['first_strike_t_s']} s"
                                     + (f" (trigger k {e['trigger_k']})" if e.get("trigger_k") is not None else "")
                                     + (f", protrusion {e['max_protrusion_mm']} mm" if what == "terrain"
                                        else f", min {e['min_mm']} mm") for e in w))
            if not any_:
                L.append("- none")
            L.append("")
        if p == "b":
            cb = po["cells_b"]
            L += ["### b / strikes per CELL (terrain dense <= 0; one env per cell)", "",
                  "| camera | cells with strike | of which relief-flagged | earliest first strike (s) | max protrusion (mm) "
                  "| cells relief-flagged (all) | steps <= 0 (info) | cells with leg contact |",
                  "|---|---|---|---|---|---|---|---|"]
            for nm in names:
                c = cb[nm]
                L.append(f"| {nm} | {c['n_cells_strike']} / {c['n_cells']} | {c['n_cells_strike_flagged']} | "
                         f"{fmt(c['first_strike_t_s_min'])} | {c['max_protrusion_mm']:.1f} | {c['n_cells_flagged']} | "
                         f"{c['n_steps_le0_info']} | {c['n_cells_legs_contact']} |")
            L.append("")
            L += ["### b / struck cells per camera (cell: first strike s, max protrusion mm, relief at min mm; "
                  "* = relief >= |min clearance|, the margin judged)", ""]
            for nm in names:
                sk = [r for r in cb[nm]["cells"] if r["strike"]]
                if sk:
                    L.append(f"- {nm}: " + "; ".join(
                        f"{r['cell']} {r['first_strike_t_s']} s, {r['max_protrusion_mm']} mm, relief {fmt(r['relief_at_min_mm'])}"
                        f"{'*' if r['relief_flag'] else ''}" for r in sk[:8]) + (" ..." if len(sk) > 8 else ""))
            L.append("")
            cells = po["cells"]
            rs = sorted({c["roll_deg"] for c in cells})
            ps = sorted({c["pitch_deg"] for c in cells})
            by = {(c["roll_deg"], c["pitch_deg"]): c for c in cells}
            L += ["### b / per-cell episode length the env WOULD have run (steps; crab_failure / no_goals; - = never "
                  f"in {cells[0]['episode_len_steps_run']} steps)", "",
                  "| roll / pitch | " + " | ".join(f"{x:+.0f}" for x in ps) + " |",
                  "|---|" + "---|" * len(ps)]
            for r_ in rs:
                L.append(f"| {r_:+.0f} | " + " | ".join(
                    f"{by[(r_, p_)]['episode_len_steps_crab_failure'] or '-'} / "
                    f"{by[(r_, p_)]['episode_len_steps_no_goals'] or '-'}" for p_ in ps) + " |")
            L.append("")
            noms = [n for n in names if is_nominal(n)]
            keys = cand_keys(noms)
            flag = {(r["cell"], nm): r["relief_flag"] for nm in names for r in cb[nm]["cells"]}
            relief_cell = {}
            for nm in noms:
                for r in cb[nm]["cells"]:
                    relief_cell[r["cell"]] = max(relief_cell.get(r["cell"], 0.0), r["relief_max_mm"] or 0.0)
            for what, field in (("TERRAIN (dense; * = relief-flagged on the worse side)", "terrain_min_mm"),
                                ("TERRAIN corner", "terrain_corner_min_mm"), ("LEGS", "legs_min_mm")):
                L += [f"### b / per cell: min {what} (mm, worse side; nominal cameras)", "",
                      "| roll | pitch | relief max | " + " | ".join(keys) + " |", "|---|---|---|" + "---|" * len(keys)]
                wc = po["cell_minima"]
                for c in cells:
                    lab = f"roll{c['roll_deg']:+.0f}_pitch{c['pitch_deg']:+.0f}"
                    vals = []
                    for k in keys:
                        v = pair_min(wc[lab], noms, k, field)
                        mark = ""
                        if field == "terrain_min_mm":
                            mount, toe, pit = k.split("|")
                            sides = [n for n in noms if n.split("|")[0] == mount and n.split("|")[2] == toe
                                     and n.split("|")[3] == pit]
                            worst = min(sides, key=lambda n: float(str(wc[lab][n][field]).lstrip(">=")))
                            mark = "*" if flag.get((lab, worst)) else ""
                        vals.append(fmt(v) + mark)
                    L.append(f"| {c['roll_deg']:+.0f} | {c['pitch_deg']:+.0f} | {relief_cell.get(lab, 0.0):.1f} | "
                             + " | ".join(vals) + " |")
                L.append("")
        if p.startswith("c_s"):
            noms = [n for n in names if is_nominal(n)]
            keys = cand_keys(noms)
            for what, field in (("TERRAIN (dense)", "terrain_min_mm"), ("TERRAIN corner", "terrain_corner_min_mm"),
                                ("LEGS", "legs_min_mm")):
                L += [f"### {p} / per K3 cell: min {what} (mm, worse side; nominal cameras)", "",
                      "| cell | n envs | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
                for cell, v in po["per_cell"].items():
                    L.append(f"| {cell} | {v['n_envs']} | "
                             + " | ".join(fmt(pair_min(v["cameras"], noms, k, field)) for k in keys) + " |")
                L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
