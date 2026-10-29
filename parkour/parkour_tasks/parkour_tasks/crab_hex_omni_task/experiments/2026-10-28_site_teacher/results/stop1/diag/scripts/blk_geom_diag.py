"""Question B, geometry part: where on the robot the crash contacts are (body frame, per leg), whether the v1 / v2
scans could see the blocker before / at the first crash, the distance-to-blocker of the 'far' high-force non-foot
contacts (missed blocker contacts vs ground), and the slack probe's reach vs the contact distance.

CPU only; reads the same three blocker rows as blk_crash_diag.py. Writes ../blk_geom_diag.json.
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
OL = AT.obs_layout()
GRID = {lay: OL.scan_grid_points(lay) for lay in ("v1", "v2")}


def rot_to_body(dx, dy, h):
    c, s = np.cos(h), np.sin(h)
    return c * dx + s * dy, -s * dx + c * dy


def to_world(px, py, h, root):
    c, s = np.cos(h), np.sin(h)
    return root[0] + c * px - s * py, root[1] + s * px + c * py


def main():
    out = {"scan_extent": {lay: {"x": [float(g[:, 0].min()), float(g[:, 0].max())],
                                 "y": [float(g[:, 1].min()), float(g[:, 1].max())], "n": int(len(g))}
                           for lay, g in GRID.items()},
           "toe_envelope_xy": [1.1814935985173498, 1.9932508126705648],
           "slack_envelope_xy": [stm.ENVELOPE_AX_M, stm.ENVELOPE_AY_M], "rows": {}}
    for label, stamp in STAMPS.items():
        eps = AT.load_episodes(stamp)
        R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
        AT.attach_crash(eps, AT.load_crash(stamp / "site_rec"))
        names = None
        blk = np.isin(R.kind, R.K["BLOCKER_KINDS"])
        near_mask = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(R.kind), px=AT.BLOCKER_DILATE_PX).numpy(), bool)
        dist_blk = R.dist_m("blk", lambda: blk)
        leg_counts, side_xy, far_d = {}, [], []
        vis = {"v1_at": [], "v1_pre": [], "v2_at": [], "v2_pre": [], "v1_pre_any": [], "v2_pre_any": []}
        first_pos, first_rootdist, first_lookahead = [], [], []
        dead = {e["env_index"] for e in eps if e["n_steps"] <= 1}
        for ep in eps:
            n = ep["n_steps"]
            if ep["env_index"] in dead:
                continue
            cr = ep["crash"]
            names = cr["body_names"]
            ci = names.index("body")
            f = cr["f_xy"][:n].astype(np.float64)
            xy = cr["xy"][:n].astype(np.float64)
            hd = cr["heading"][:n].astype(np.float64)
            root = ep["root_pos_w"][:n, :2].astype(np.float64)
            near = R.mask_at(near_mask, xy[..., 0], xy[..., 1])
            pts = stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                                     torch.as_tensor(hd, dtype=torch.float32)).numpy()
            near[:, ci] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(axis=1)
            a = AT.fall_window(ep)[0] if AT.is_fall(ep) else n
            hit = (near & (f > CRASH_N))[:a]
            farhit = ((~near) & (f > CRASH_N))[:a]
            tt, bb = np.where(farhit)
            if tt.size:
                far_d.append(R.value_at(dist_blk, xy[tt, bb, 0], xy[tt, bb, 1], off=np.inf))
            tt, bb = np.where(hit)
            for b in np.unique(bb):
                leg_counts[names[b]] = leg_counts.get(names[b], 0) + int((bb == b).sum())
            # body-frame xy of crash body origins (non-chassis)
            m = np.array([names[b] != "body" for b in bb], bool)
            if m.any():
                bx, by = rot_to_body(xy[tt[m], bb[m], 0] - root[tt[m], 0], xy[tt[m], bb[m], 1] - root[tt[m], 1], hd[tt[m]])
                side_xy.append(np.stack([bx, by], -1))
            st = hit.any(axis=1)
            if not st.any():
                continue
            t = int(np.argmax(st))
            b0 = int(np.where(hit[t])[0][0])
            bx, by = rot_to_body(xy[t, b0, 0] - root[t, 0], xy[t, b0, 1] - root[t, 1], hd[t])
            first_pos.append((bx, by, names[b0]))
            first_rootdist.append(float(R.value_at(dist_blk, root[t, 0], root[t, 1], off=np.inf)))
            for lay in ("v1", "v2"):
                g = GRID[lay]
                for key, tq in (("at", t), ("pre", max(0, t - 25))):
                    wx, wy = to_world(g[:, 0], g[:, 1], hd[tq], root[tq])
                    vis[f"{lay}_{key}"].append(bool(R.mask_at(blk, wx, wy).any()))
                # any time in the 2 s before
                anyv = False
                for tq in range(max(0, t - 100), t + 1, 5):
                    wx, wy = to_world(g[:, 0], g[:, 1], hd[tq], root[tq])
                    if R.mask_at(blk, wx, wy).any():
                        anyv = True
                        break
                vis[f"{lay}_pre_any"].append(anyv)
        sx = np.concatenate(side_xy) if side_xy else np.zeros((0, 2))
        fd = np.concatenate(far_d) if far_d else np.zeros(0)
        fp = np.array([(p[0], p[1]) for p in first_pos]) if first_pos else np.zeros((0, 2))
        row = {
            "crash_bodystep_by_body": dict(sorted(leg_counts.items(), key=lambda kv: -kv[1])),
            "crash_link_body_frame": {"n": int(len(sx)), "abs_x": q(np.abs(sx[:, 0]), (0.1, 0.5, 0.9)),
                                      "abs_y": q(np.abs(sx[:, 1]), (0.1, 0.5, 0.9)),
                                      "share_abs_y_gt_v1_scan_1.6": float((np.abs(sx[:, 1]) > 1.6).mean()),
                                      "share_abs_x_gt_v1_scan_1.2": float((np.abs(sx[:, 0]) > 1.2).mean())},
            "first_crash_body_frame": {"n": int(len(fp)), "x": q(fp[:, 0], (0.1, 0.5, 0.9)),
                                       "y": q(fp[:, 1], (0.1, 0.5, 0.9)),
                                       "share_abs_y_gt_x": float((np.abs(fp[:, 1]) > np.abs(fp[:, 0])).mean())},
            "first_root_dist_blk": q(first_rootdist, (0.1, 0.5, 0.9)),
            "first_root_dist_lt_slack_probe_start_fwd": float((np.array(first_rootdist) < stm.ENVELOPE_AX_M + 0.1).mean())
            if first_rootdist else None,
            "scan_sees_blocker_at_first_crash": {k: float(np.mean(v)) if v else None for k, v in vis.items()},
            "far_highforce_dist_to_blocker": {**q(fd, (0.1, 0.25, 0.5, 0.75, 0.9)),
                                              "share_le_0.5m": float((fd <= 0.5).mean()) if fd.size else None,
                                              "share_le_1.0m": float((fd <= 1.0).mean()) if fd.size else None,
                                              "share_gt_2m": float((fd > 2.0).mean()) if fd.size else None},
        }
        out["rows"][label] = row
        print(label, json.dumps(row)[:1500])
    (DIAG / "blk_geom_diag.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
