"""Exploration: body-frame extents of non-foot link origins and feet; command yaw values per hold."""
import json, sys
from pathlib import Path
import numpy as np
CAMP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CAMP / "scripts"))
import attribution as AT
ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
st = ROWS / "SITE6_tstar/site_blockers__omni/seed001/2026-10-29_05-14-56"
rm = json.loads((st / "run_meta.json").read_text())
eps = AT.load_episodes(st)
cr = AT.load_crash(st / "site_rec")
names = [str(s) for s in cr["body_names"]]
print(names)
BX, BY, FX, FY = [], [], [], []
holds = rm["hold_labels"]
wz = {h: [] for h in holds}
for ep in eps[:40]:
    n, ei = ep["n_steps"], ep["env_index"]
    if n <= 1: continue
    xy = cr["xy"][:n, ei].astype(float); hd = cr["heading"][:n, ei].astype(float)
    root = ep["root_pos_w"][:n, :2].astype(float)
    c, s = np.cos(-hd), np.sin(-hd)
    d = xy - root[:, None]
    bx = c[:, None] * d[..., 0] - s[:, None] * d[..., 1]; by = s[:, None] * d[..., 0] + c[:, None] * d[..., 1]
    BX.append(bx[::10]); BY.append(by[::10])
    fp = ep["foot_pos_w"][:n, :, :2].astype(float) - root[:, None]
    fx = c[:, None] * fp[..., 0] - s[:, None] * fp[..., 1]; fy = s[:, None] * fp[..., 0] + c[:, None] * fp[..., 1]
    FX.append(fx[::10]); FY.append(fy[::10])
    with np.load(st / "raw" / f"episode_{ei:02d}.npz") as z:
        cmd = z["cmd_applied"][:n]; w = z["root_ang_vel_b"][:n, 2]; seg = z["segment_id"][:n]; he = z["heading_err"][:n]
    for k, h in enumerate(holds):
        m = seg == k
        if m.any(): wz[h].append(np.c_[np.linalg.norm(cmd[m, :2], axis=1), cmd[m, 2], w[m], he[m]])
BX = np.concatenate(BX); BY = np.concatenate(BY); FX = np.concatenate(FX); FY = np.concatenate(FY)
for i, nm in enumerate(names):
    r = np.hypot(BX[:, i], BY[:, i])
    print(f"{nm:10s} x p1/p50/p99 {np.percentile(BX[:,i],1):+.2f} {np.median(BX[:,i]):+.2f} {np.percentile(BX[:,i],99):+.2f}  y {np.percentile(BY[:,i],1):+.2f} {np.median(BY[:,i]):+.2f} {np.percentile(BY[:,i],99):+.2f}  r p99 {np.percentile(r,99):.2f} max {r.max():.2f}")
rf = np.hypot(FX, FY)
print("feet |x| p99", np.percentile(np.abs(FX), 99), "|y| p99", np.percentile(np.abs(FY), 99), "r p99", np.percentile(rf, 99))
for h in holds:
    if wz[h]:
        a = np.concatenate(wz[h])
        print(h, "n", len(a), "|cmd_xy| p50", np.median(a[:, 0]).round(3), "cmd_wz p10/50/90", np.percentile(a[:, 1], [10, 50, 90]).round(3), "wz p50", np.median(a[:, 2]).round(3), "heading_err p10/50/90", np.percentile(a[:, 3], [10, 50, 90]).round(3))
