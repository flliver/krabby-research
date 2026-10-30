#!/usr/bin/env python3
"""STOP-1b trench_regression, part 5: counterfactual actions on IDENTICAL states.  CPU teacher forward
(scripts/teacher_load.py) of pilot-2 model_27991 and T* model_25992 on the observation banks of both teachers'
site_trench_d00_03__omni es1 rows (site_rec/bank_w00.npz, every 10th step).  States are classed by the bank's own
foot_pos_w / foot_force on the row's kind raster: DROP = some foot loaded (> 1 N) on a KIND_TRENCH cell; CLEAN =
no foot within 0.45 m of the ring centre line (r = 2.4 m) and the robot moving (|vel_command_b xy| >= 0.1).
Reports: own-network reproduction of the bank action; mean |a_p2 - a_T*| per joint group on DROP vs CLEAN; on
DROP states the signed difference on the dropped leg's three channels and on the other legs.
Usage: trench_cf_actions.py OUT.json"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
CK = {"pilot2": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
                "crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2/model_27991.pt",
      "tstar": "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
               "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt"}
BANKS = {"pilot2": "SITE7b_pilot2", "tstar": "SITE9_tstar"}
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")
GROUPS = {"camshaft": slice(0, 6), "hip_femur": slice(6, 12), "femur_tibia": slice(12, 18)}


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


TL = _mod(CAMP / "scripts" / "teacher_load.py", "diag_teacher_load")
AT = _mod(CAMP / "scripts" / "attribution.py", "diag_attribution")


def stamp(who):
    d = LR / who / "site_trench_d00_03__omni" / "seed001"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(st) == 1
    return st[0]


def main():
    nets = {k: TL.load(v) for k, v in CK.items()}
    res = {}
    for src, who in BANKS.items():
        st = stamp(who)
        R = AT.Raster.from_dump(st / "site_rec" / "layers.npz")
        with np.load(st / "site_rec" / "layers.npz", allow_pickle=True) as z:
            org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)
        with np.load(st / "site_rec" / "bank_w00.npz") as z:
            obs = np.asarray(z["obs"], np.float32)
            act = np.asarray(z["action"], np.float32)
            alive = np.asarray(z["alive"], bool)
            fpw = np.asarray(z["foot_pos_w"], np.float64)
            ffo = np.asarray(z["foot_force"], np.float64)
            rpw = np.asarray(z["root_pos_w"], np.float64)
            vcb = np.asarray(z["vel_command_b"], np.float64)
        # tile centre per sample: nearest origin to the root (the spawn tile; the robot never leaves it here)
        k = np.argmin(np.linalg.norm(org[None, :, :2] - rpw[:, None, :2], axis=2), axis=1)
        o = org[k, :2]
        foot_r = np.linalg.norm(fpw[..., :2] - o[:, None, :], axis=2)
        void = R.kind_at(fpw[..., 0], fpw[..., 1]) == R.K["KIND_TRENCH"]
        loaded = ffo > 1.0
        drop = alive & (void & loaded).any(axis=1)
        moving = np.linalg.norm(vcb[:, :2], axis=1) >= 0.1
        clean = alive & moving & (np.abs(foot_r - 2.4) > 0.45).all(axis=1)
        x = torch.from_numpy(obs)
        with torch.no_grad():
            A = {n: torch.cat([TL.eval_forward(a, e, l, x[i:i + 4096]) for i in range(0, len(x), 4096)]).numpy()
                 for n, (a, e, l) in nets.items()}
        # the Student-Play runner clips actions to +-1 (clip_actions 1.0); the bank stores the clipped action
        A = {n: np.clip(v, -1.0, 1.0) for n, v in A.items()}
        own = A[src]
        rep = float(np.abs(own[alive] - act[alive]).max())
        diff = A["pilot2"] - A["tstar"]
        out = {"stamp": str(st), "n_alive": int(alive.sum()), "n_drop": int(drop.sum()), "n_clean": int(clean.sum()),
               "own_net_vs_bank_action_max_abs": rep}
        for cls, m in (("drop", drop), ("clean", clean)):
            out[f"mean_abs_diff_{cls}"] = {g: float(np.abs(diff[m][:, s]).mean()) for g, s in GROUPS.items()}
            out[f"mean_abs_action_{cls}"] = {n: {g: float(np.abs(A[n][m][:, s]).mean()) for g, s in GROUPS.items()}
                                             for n in A}
        # signed difference on the dropped leg's channels vs the other legs' (DROP states with exactly one void foot)
        one = drop & ((void & loaded).sum(axis=1) == 1)
        f_idx = np.argmax(void & loaded, axis=1)
        dl, ol = {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
        for j in np.nonzero(one)[0]:
            f = f_idx[j]
            for g, s in GROUPS.items():
                ch = np.arange(18)[s]
                dl[g].append(diff[j, ch[f]])
                ol[g].extend(diff[j, np.delete(ch, f)].tolist())
        out["one_void_foot_states"] = int(one.sum())
        out["signed_diff_dropped_leg"] = {g: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / math.sqrt(len(v)))}
                                          for g, v in dl.items() if len(v) > 1}
        out["signed_diff_other_legs"] = {g: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / math.sqrt(len(v)))}
                                         for g, v in ol.items() if len(v) > 1}
        # same, clean states, per leg (baseline offset of the two policies' commands)
        out["signed_diff_clean_per_group"] = {g: float(diff[clean][:, s].mean()) for g, s in GROUPS.items()}
        res[f"bank_of_{src}"] = out
        print(json.dumps(out, indent=1, default=float))
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
