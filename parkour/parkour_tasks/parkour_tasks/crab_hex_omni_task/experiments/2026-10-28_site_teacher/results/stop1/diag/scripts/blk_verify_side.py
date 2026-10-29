"""Verifier follow-up: (1) which side of the body the R / L tibias sit on in the heading frame (resolves the
right-side dominance), (2) v1 / v2 scan extents vs the slack probe distances, (3) blocked-window vs scan: at the
steps where the slack predicate is TRUE, is the triggering blocker cell inside the v1 scan footprint?
Writes ../blk_verify_side.json. CPU only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
CAMP = DIAG.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
sys.path.insert(0, str(HERE))
import attribution as AT  # noqa: E402
from blk_verify_rows import STAMPS, probe_pts, rot, BLOCKER_KINDS, MIN_SPEED  # noqa: E402

OL = AT.obs_layout()


def main():
    out = {}
    for v in ("v1", "v2"):
        try:
            pts = np.asarray(OL.scan_grid_points(v))
            out[f"scan_{v}"] = {"n": int(len(pts)), "x_min": float(pts[:, 0].min()), "x_max": float(pts[:, 0].max()),
                                "y_min": float(pts[:, 1].min()), "y_max": float(pts[:, 1].max())}
        except Exception as e:  # noqa: BLE001
            out[f"scan_{v}"] = f"not available: {e}"
    print(out)
    for label, stamp in STAMPS.items():
        rm = json.loads((stamp / "run_meta.json").read_text())
        holds = rm["hold_labels"]
        eps = AT.load_episodes(stamp)
        R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
        with np.load(stamp / "site_rec" / "crash_w00.npz", allow_pickle=False) as z:
            crash = {k: z[k] for k in z.files}
        names = [str(s) for s in crash["body_names"]]
        tib = {n: i for i, n in enumerate(names) if n.endswith("Tibia")}
        blk = np.isin(R.kind, BLOCKER_KINDS)
        near = ndimage.maximum_filter(blk.astype(np.uint8), size=5, mode="constant") > 0
        side_y = {n: [] for n in tib}
        v1 = out.get("scan_v1")
        in_scan = {"blocked_steps": 0, "trigger_in_v1": 0, "trigger_in_v2": 0}
        first_side = {}
        for ep in eps:
            ei, n = ep["env_index"], ep["n_steps"]
            if n <= 1:
                continue
            xy = crash["xy"][:n, ei].astype(np.float64)
            hd = crash["heading"][:n, ei].astype(np.float64)
            f = crash["f_xy"][:n, ei].astype(np.float64)
            root = ep["root_pos_w"][:n].astype(np.float64)
            for nm, i in tib.items():
                dx, dy = xy[:, i, 0] - root[:, 0], xy[:, i, 1] - root[:, 1]
                _bx, by = rot(dx, dy, -hd)
                side_y[nm].append(by[::50])
            with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
                cmd = z["cmd_applied"][:n].astype(np.float64)
                seg = z["segment_id"][:n].astype(int)
            pp, act, _r = probe_pts(root[:, :2], hd, cmd[:, :2])
            pk = R.kind_at(pp[..., 0], pp[..., 1])
            hitp = np.isin(pk, BLOCKER_KINDS) & act[:, None]
            bl = hitp.any(1)
            # the triggering probe points, in the body frame: inside the scan footprint?
            for t in np.where(bl)[0]:
                in_scan["blocked_steps"] += 1
                px = pp[t][hitp[t]]
                bx, by = rot(px[:, 0] - root[t, 0], px[:, 1] - root[t, 1], -hd[t])
                if isinstance(v1, dict):
                    if ((bx >= v1["x_min"]) & (bx <= v1["x_max"]) & (by >= v1["y_min"]) & (by <= v1["y_max"])).any():
                        in_scan["trigger_in_v1"] += 1
                v2 = out.get("scan_v2")
                if isinstance(v2, dict):
                    if ((bx >= v2["x_min"]) & (bx <= v2["x_max"]) & (by >= v2["y_min"]) & (by <= v2["y_max"])).any():
                        in_scan["trigger_in_v2"] += 1
            # first crash: tibia side and hold
            nr = R.mask_at(near, xy[..., 0], xy[..., 1])
            hit = nr & (f > 50.0)
            a = AT.fall_window(ep)[0] if AT.is_fall(ep) else n
            st = hit[:a].any(1)
            if st.any():
                t = int(np.argmax(st))
                bodies = [names[b] for b in np.where(hit[t])[0] if names[b].endswith("Tibia")]
                h = holds[seg[t]] if 0 <= seg[t] < len(holds) else "prologue"
                for b in bodies:
                    k = (h, "R" if b[1] == "R" else "L")
                    first_side[f"{k[0]}:{k[1]}"] = first_side.get(f"{k[0]}:{k[1]}", 0) + 1
        res = {"tibia_bodyframe_y_mean": {nm: float(np.concatenate(v).mean()) for nm, v in side_y.items()},
               "blocked_trigger_in_scan": {**in_scan,
                                           "share_v1": in_scan["trigger_in_v1"] / max(1, in_scan["blocked_steps"]),
                                           "share_v2": in_scan["trigger_in_v2"] / max(1, in_scan["blocked_steps"])},
               "first_crash_tibia_side_by_hold": first_side}
        out[label] = res
        print(label, json.dumps(res))
    (DIAG / "blk_verify_side.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
