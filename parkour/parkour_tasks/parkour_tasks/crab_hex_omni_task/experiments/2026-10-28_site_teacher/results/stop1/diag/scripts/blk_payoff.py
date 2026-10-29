"""Question B, incentive part: at the eval rows' crash steps, the per-second value of the two dominant planar
tracking terms plus the blocker term (pilot env.yaml weights) for what the robot did vs an ideal stop.

Terms (weights from logs/.../2026-10-29_03-14-29_SITE7_pilot/params/env.yaml): track_lin_vel_xy_exp 1.25, std 0.2
(exp(-|c - v|^2 / 0.04)); penalty_tracking_error_l1 -2.0 (|c - v|, Euclidean); penalty_site_blocker_contact -0.5 per
non-foot body in blocker contact. v = root_lin_vel_b xy (approximation of _vel_travel_xy), c = eval cmd_applied xy, or
0 where the slack predicate (blocked_probe_points on the eval command) is true. Yaw / facing, gait and smoothness terms
are NOT included (stopping planar motion leaves the yaw terms unchanged; the rest is not modelled).

Writes ../blk_payoff.json.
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
W_TRACK, STD, W_L1, W_BLK = 1.25, 0.2, -2.0, -0.5


def planar(c, v):
    e = np.linalg.norm(c - v, axis=-1)
    return W_TRACK * np.exp(-(e * e) / (STD * STD)) + W_L1 * e


def main():
    out = {"weights": {"track": W_TRACK, "std": STD, "l1": W_L1, "blocker": W_BLK}, "rows": {}}
    for label, stamp in STAMPS.items():
        eps = AT.load_episodes(stamp)
        R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
        AT.attach_crash(eps, AT.load_crash(stamp / "site_rec"))
        near_mask = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(R.kind), px=AT.BLOCKER_DILATE_PX).numpy(), bool)
        acc = {k: [] for k in ("push", "stop", "push_slack", "stop_slack", "nb", "blocked", "moving")}
        for ep in eps:
            n = ep["n_steps"]
            if n <= 1:
                continue
            cr = ep["crash"]
            names = cr["body_names"]
            ci = names.index("body")
            f = cr["f_xy"][:n].astype(np.float64)
            xy = cr["xy"][:n].astype(np.float64)
            hd = cr["heading"][:n].astype(np.float64)
            near = R.mask_at(near_mask, xy[..., 0], xy[..., 1])
            pts = stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                                     torch.as_tensor(hd, dtype=torch.float32)).numpy()
            near[:, ci] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(axis=1)
            hit = near & (f > CRASH_N)
            a = AT.fall_window(ep)[0] if AT.is_fall(ep) else n
            nb = hit[:a].sum(axis=1)
            idx = np.where(nb > 0)[0]
            if idx.size == 0:
                continue
            with np.load(stamp / "raw" / f"episode_{ep['env_index']:02d}.npz") as z:
                cmd = z["cmd_applied"][:n].astype(np.float64)
                vb = z["root_lin_vel_b"][:n].astype(np.float64)
            root = ep["root_pos_w"][:n, :2].astype(np.float64)
            pp, act = stm.blocked_probe_points(torch.as_tensor(root, dtype=torch.float64),
                                               torch.as_tensor(hd, dtype=torch.float64),
                                               torch.as_tensor(cmd[:, :2], dtype=torch.float64))
            pk = R.kind_at(pp[..., 0].numpy(), pp[..., 1].numpy())
            blocked = stm.blocked_from_kinds(torch.as_tensor(pk), act).numpy()
            c, v = cmd[idx, :2], vb[idx, :2]
            ceff = np.where(blocked[idx, None], 0.0, c)
            acc["push"].append(planar(c, v) + W_BLK * nb[idx])
            acc["stop"].append(planar(c, np.zeros_like(v)))
            acc["push_slack"].append(planar(ceff, v) + W_BLK * nb[idx])
            acc["stop_slack"].append(planar(ceff, np.zeros_like(v)))
            acc["nb"].append(nb[idx].astype(float))
            acc["blocked"].append(blocked[idx].astype(float))
            acc["moving"].append((np.linalg.norm(c, axis=1) >= 0.05).astype(float))
        A = {k: np.concatenate(v) for k, v in acc.items()}
        mv = A["moving"] > 0
        row = {"crash_steps": int(len(A["nb"])), "moving_cmd_share": float(mv.mean()),
               "bodies_per_crash_step": float(A["nb"].mean()), "blocked_share": float(A["blocked"].mean()),
               "per_second_moving_cmd": {
                   "push_as_done_slack_as_computed": float(A["push_slack"][mv].mean()),
                   "stop_slack_as_computed": float(A["stop_slack"][mv].mean()),
                   "push_as_done_no_slack": float(A["push"][mv].mean()),
                   "stop_no_slack": float(A["stop"][mv].mean()),
                   "share_steps_push_beats_stop_slack_as_computed": float((A["push_slack"][mv] > A["stop_slack"][mv]).mean()),
                   "blocker_term_mean": float((W_BLK * A["nb"][mv]).mean())},
               "per_second_zero_planar_cmd (turn holds)": {
                   "push_as_done": float(A["push"][~mv].mean()) if (~mv).any() else None,
                   "stop": float(A["stop"][~mv].mean()) if (~mv).any() else None}}
        # the blocker weight at which stopping would beat pushing on average (moving-cmd crash steps, slack as computed)
        base_push = A["push_slack"][mv] - W_BLK * A["nb"][mv]
        gap = A["stop_slack"][mv].mean() - base_push.mean()          # = -(w_needed * nb.mean())
        row["blocker_w_breakeven_mean"] = float(gap / A["nb"][mv].mean())
        out["rows"][label] = row
        print(label, json.dumps(row))
    (DIAG / "blk_payoff.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
