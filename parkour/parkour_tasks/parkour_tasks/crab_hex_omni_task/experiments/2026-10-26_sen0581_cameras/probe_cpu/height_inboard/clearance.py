"""Exact walking leg clearance + static feasibility for every height-vs-inboard camera pose.

Reuses probe_cpu/clearance_dense.py unchanged (states, de-duplication, branch-and-bound exact point-to-mesh distance):
  walk = every recorded F19 joint state (tstar + c28000) at stride 2, per-leg de-duplicated at 0.5 / 1 deg.
Parts per pose:
  env   = the registry envelope (camera box + 10 mm bracket slab, cam_geometry.place_camera);
  post  = the extra bracket plate the mount needs to reach the chassis (positions.extra_plate: side-face drop plate
          or belly outrigger), empty for flush mounts. (clearance_dense names the second part "post".)
Static checks: chassis-box penetration of env + plate; distance to every same-side leg link at the USD rest pose
(q = 0) and at the per-leg median walking pose; mount surface / bracket description.
Writes results/clearance.json.  Run: CUDA_VISIBLE_DEVICES= NPROC=24 python -B clearance.py
"""
from __future__ import annotations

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
sys.path.insert(0, str(HERE))
import clearance_dense as cd  # noqa: E402
import data  # noqa: E402
import positions  # noqa: E402
from usd_model import LEG_TAGS  # noqa: E402

KINDS = cd.KINDS


def main():
    t0 = time.time()
    cams, info = positions.build()
    jn = data.meta(data.runs("tstar")[0])["joint_names"]
    q = np.concatenate([cd.load_states(g) for g in ("tstar", "c28000")])
    legsets = {"walk": {}}
    med = {}
    for tag in LEG_TAGS:
        st, idx = cd.leg_states(q, jn, tag)
        st.pop("raw_range_deg")
        legsets["walk"][tag] = st
        med[tag] = np.degrees(np.median(q[:, list(idx)].astype(np.float64), axis=0))
    print("walk states", len(q), "%.0f s" % (time.time() - t0), flush=True)
    poses = {}
    for c in cams:
        poses.setdefault(f"{c.mount}|{c.side}|t{c.toe:g}|p{c.pitch:g}", c)
    only = os.environ.get("ONLY")       # debugging: comma-separated pose keys (writes results/clearance_only.json)
    if only:
        poses = {k: v for k, v in poses.items() if k in only.split(",")}
    jobs = [(k, c.env, positions.extra_plate(c)) for k, c in poses.items()]
    res = {}
    with get_context("fork").Pool(int(os.environ.get("NPROC", "24")), initializer=cd._init, initargs=(jn, legsets)) as pool:
        for k, out in pool.imap_unordered(cd._job, jobs):
            res[k] = out["walk"]
            if len(res) % 10 == 0 or len(res) == len(jobs):
                print("pose", len(res), "/", len(jobs), "%.0f s" % (time.time() - t0), flush=True)
    # static checks in this process
    cd._init(jn, None)
    summ = {}
    for k, c in poses.items():
        plate = positions.extra_plate(c)
        rec = res[k]
        s = dict(lens=np.round(c.lens, 5).tolist(), S=np.round(c.S, 5).tolist(), n=c.n.tolist(),
                 env_zmin=round(float(min(c.env[:, 2].min(), plate[:, 2].min() if len(plate) else 9)), 5),
                 mount=positions.mount_description(c),
                 chassis_penetration_mm=dict(env=round(positions.chassis_penetration(c.env) * 1000, 2),
                                             plate=round(positions.chassis_penetration(plate) * 1000, 2)),
                 n_plate_pts=int(len(plate)))
        for part in ("env", "post"):
            items = {kk: v for kk, v in rec.items() if kk.startswith(part + "|")}
            if not items:
                continue
            kk, (d, arg) = min(items.items(), key=lambda kv: kv[1][0])
            s[f"walk|{part}"] = dict(min_mm=round(d * 1000, 1), at=kk.split("|", 1)[1], state_deg=arg,
                                     per_kind_mm={kind: round(min(v[0] for q_, v in items.items() if q_.endswith("|" + kind)) * 1000, 1)
                                                  for kind in KINDS},
                                     per_link_mm={q_.split("|", 1)[1]: round(v[0] * 1000, 1) for q_, v in items.items()})
        both = [s[f"walk|{p}"]["min_mm"] for p in ("env", "post") if f"walk|{p}" in s]
        s["walk_min_mm"] = min(both)
        same = [t for t in LEG_TAGS if (t[1] == "R") == (c.side == "hwright")]
        pts = np.concatenate([c.env, plate]) if len(plate) else c.env
        for nm, st in (("rest_q0", {t: np.zeros((1, 3)) for t in same}), ("median_walk", {t: med[t][None] for t in same})):
            dd = {}
            for t in same:
                for kind in KINDS:
                    d, _ = cd._bnb(pts, t, kind, st[t])
                    dd[f"{t}|{kind}"] = round(d * 1000, 1)
            s[f"static|{nm}_mm"] = dd
            s[f"static|{nm}_min_mm"] = min(dd.values())
            s[f"static|{nm}_argmin"] = min(dd, key=dd.get)
        summ[k] = s
    out = dict(method=__doc__, n_states=int(len(q)), median_walk_pose_deg={t: np.round(v, 2).tolist() for t, v in med.items()},
               families=info, infeasible_corner=positions.infeasible_corner(), summary=summ)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("clearance_only.json" if only else "clearance.json")).write_text(json.dumps(out, indent=1, default=float))
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
