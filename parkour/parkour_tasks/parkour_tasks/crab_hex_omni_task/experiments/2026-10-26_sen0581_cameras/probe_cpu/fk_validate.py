"""Step-7 gate 0: FK from joint_pos + root pose vs the saved body_pos_w (all 24 leg links + body), all four groups.
Pass = max error <= 5 mm. Writes results/fk_validation.json.
Run: ~/krabby/isaac_venv/bin/python -B fk_validate.py
"""
import json
from pathlib import Path

import numpy as np

import data
from usd_model import LINKS, CrabModel

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def main():
    m = CrabModel()
    res = {"conventions": {
        "usd": str(m.prims and "assets/crab.usda (worktree)"),
        "revolute": "child-prim pivot (child translate + R_child0 @ localPos1), axis R_child0 @ localRot1 @ e_axis",
        "sign": "USD-R legs (FR, MR, RR) Hip_Femur angle negated; yaw and knee use +q on all legs",
        "frame": "body frame = chassis/body = root (root_pos_w, root_quat_w wxyz)"}, "groups": {}}
    allerr = []
    for g in data.GROUPS:
        man = data.sample(g, eps_per_label=3, eps_per_run=6, stride=7, cap=40, seed=123)
        fr, jn, bn = data.load_frames(man)
        P = m.fk_body(fr["joint_pos"], jn)
        W = m.to_world(P, fr["root_pos"], fr["root_quat"])
        per = {}
        errs = []
        for n in LINKS:
            e = np.linalg.norm(W[n][1] - fr["body_pos_w"][:, bn.index(n)], axis=1) * 1000
            per[n] = dict(max_mm=round(float(e.max()), 4), p99_mm=round(float(np.percentile(e, 99)), 4))
            errs.append(e)
        e = np.concatenate(errs)
        allerr.append(e)
        kind = {}
        for k in ("Hip", "Femur", "Tibia", "Footpad"):
            ek = np.concatenate([errs[LINKS.index(n)] for n in LINKS if n.endswith(k)])
            kind[k] = dict(max_mm=round(float(ek.max()), 4), p99_mm=round(float(np.percentile(ek, 99)), 4))
        # foot_pos_w (the saved foot position) vs the FK footpad origin too
        fe = np.concatenate([np.linalg.norm(W[f"{t}_Footpad"][1] - fr["foot_pos_w"][:, i], axis=1)
                             for i, t in enumerate(("FL", "FR", "ML", "MR", "RL", "RR"))]) * 1000
        res["groups"][g] = dict(n_frames=len(man), n_link_samples=int(len(e)), max_mm=round(float(e.max()), 4),
                                p99_mm=round(float(np.percentile(e, 99)), 4), per_kind=kind,
                                foot_pos_w_max_mm=round(float(fe.max()), 4), per_link=per)
        print(g, len(man), "frames  max %.4f mm  p99 %.4f mm" % (e.max(), np.percentile(e, 99)), kind, flush=True)
    e = np.concatenate(allerr)
    res["overall"] = dict(max_mm=round(float(e.max()), 4), p99_mm=round(float(np.percentile(e, 99)), 4),
                          n=int(len(e)), pass_le_5mm=bool(e.max() <= 5.0))
    (OUT / "fk_validation.json").write_text(json.dumps(res, indent=1))
    print("OVERALL", res["overall"])


if __name__ == "__main__":
    main()
