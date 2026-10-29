"""Question B, schedule part: does the eval schedule force the robot into the blockers, and what does the slack
predicate say along the approach.

* commanded path: integrate the eval command (cmd_applied, body frame, rotated by the heading the robot actually had)
  from the spawn; the min distance of that path's root to a blocker cell (geometric necessity if the policy obeyed).
* actual path: min root distance to a blocker cell over the episode.
* the slack predicate (blocked_probe_points on the eval command) in the 5 s before the first crash, and by root
  distance band to the nearest blocker while the root is closing on it with a planar command.
* paired pilot vs T* es1 per-episode crash-step difference (same terrain / env seed).

Writes ../blk_path_diag.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
CAMP = DIAG.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
sys.path.insert(0, str(HERE))
import attribution as AT  # noqa: E402
from blk_crash_diag import STAMPS, CRASH_N, q  # noqa: E402

stm = AT.site_task_math()
BANDS = [(0.0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4), (2.4, 2.8), (2.8, 3.5)]


def main():
    out = {"rows": {}}
    per_row_steps = {}
    for label, stamp in STAMPS.items():
        eps = AT.load_episodes(stamp)
        R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
        AT.attach_crash(eps, AT.load_crash(stamp / "site_rec"))
        blk = np.isin(R.kind, R.K["BLOCKER_KINDS"])
        dist_blk = R.dist_m("blk", lambda: blk)
        crash = AT.crash_attribution(eps, R, CRASH_N)["per_episode"]
        cmd_min, act_min, pre5, band = [], [], [], {b: [0, 0] for b in BANDS}
        steps = {}
        for ep in eps:
            n = ep["n_steps"]
            if n <= 1:
                continue
            ei = ep["env_index"]
            steps[ei] = crash[ei]["crash_steps"]
            with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
                cmd = z["cmd_applied"][:n].astype(np.float64)
            hd = ep["crash"]["heading"][:n].astype(np.float64)
            root = ep["root_pos_w"][:n, :2].astype(np.float64)
            c, s = np.cos(hd), np.sin(hd)
            vw = np.stack([c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1]], -1)
            path = root[0] + np.cumsum(vw * ep["dt"], axis=0)
            cmd_min.append(float(R.value_at(dist_blk, path[:, 0], path[:, 1], off=np.inf).min()))
            rd = R.value_at(dist_blk, root[:, 0], root[:, 1], off=np.inf)
            act_min.append(float(rd.min()))
            pp, act = stm.blocked_probe_points(torch.as_tensor(root, dtype=torch.float64),
                                               torch.as_tensor(hd, dtype=torch.float64),
                                               torch.as_tensor(cmd[:, :2], dtype=torch.float64))
            pk = R.kind_at(pp[..., 0].numpy(), pp[..., 1].numpy())
            blocked = stm.blocked_from_kinds(torch.as_tensor(pk), act).numpy()
            # closing with a planar command: root distance falling over 0.5 s and |cmd_xy| >= 0.05
            closing = np.zeros(n, bool)
            closing[25:] = (rd[25:] - rd[:-25]) < -0.02
            moving = np.linalg.norm(cmd[:, :2], axis=1) >= 0.05
            for lo, hi in BANDS:
                m = closing & moving & (rd >= lo) & (rd < hi)
                band[(lo, hi)][0] += int(m.sum())
                band[(lo, hi)][1] += int((m & blocked).sum())
            if crash[ei]["crash"]:
                # first crash step (official rule, outside the fall window)
                cs = AT.crash_steps(ep, R, CRASH_N)
                if AT.is_fall(ep):
                    cs = cs[:AT.fall_window(ep)[0]]
                t = int(np.argmax(cs))
                w = blocked[max(0, t - 250):t + 1]
                pre5.append({"any": bool(w.any()), "frac": float(w.mean()), "at": bool(blocked[t])})
        per_row_steps[label] = steps
        cm, am = np.array(cmd_min), np.array(act_min)
        out["rows"][label] = {
            "n": int(len(cm)),
            "commanded_path_min_root_dist": {**q(cm, (0.1, 0.25, 0.5, 0.75, 0.9)),
                                             "share_le_1.2m": float((cm <= 1.2).mean()),
                                             "share_le_1.45m": float((cm <= 1.45).mean()),
                                             "share_le_0.6m": float((cm <= 0.6).mean())},
            "actual_path_min_root_dist": {**q(am, (0.1, 0.25, 0.5, 0.75, 0.9)),
                                          "share_le_1.2m": float((am <= 1.2).mean()),
                                          "share_le_1.45m": float((am <= 1.45).mean())},
            "slack_5s_before_first_crash": {"n": len(pre5), "any_blocked": float(np.mean([p["any"] for p in pre5])),
                                            "blocked_frac_mean": float(np.mean([p["frac"] for p in pre5])),
                                            "blocked_at_first": float(np.mean([p["at"] for p in pre5]))},
            "blocked_share_when_closing_by_root_dist": {f"{lo}-{hi}": {"steps": v[0], "blocked_share":
                                                                       (v[1] / v[0]) if v[0] else None}
                                                        for (lo, hi), v in band.items()},
        }
        print(label, json.dumps(out["rows"][label]))
    a, b = per_row_steps["pilot_es1"], per_row_steps["tstar_es1"]
    common = sorted(set(a) & set(b))
    da = np.array([a[e] for e in common], float)
    db = np.array([b[e] for e in common], float)
    out["paired_pilot_vs_tstar_es1"] = {
        "n": len(common), "pilot_mean_crash_steps": float(da.mean()), "tstar_mean_crash_steps": float(db.mean()),
        "diff_mean": float((da - db).mean()), "diff_se": float((da - db).std(ddof=1) / np.sqrt(len(common))),
        "both_crash": int(((da > 0) & (db > 0)).sum()), "pilot_only": int(((da > 0) & (db == 0)).sum()),
        "tstar_only": int(((da == 0) & (db > 0)).sum()), "neither": int(((da == 0) & (db == 0)).sum())}
    print(out["paired_pilot_vs_tstar_es1"])
    (DIAG / "blk_path_diag.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
