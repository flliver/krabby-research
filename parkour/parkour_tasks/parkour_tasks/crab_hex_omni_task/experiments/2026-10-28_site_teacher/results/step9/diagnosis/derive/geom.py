import json, sys, os, importlib.util
from pathlib import Path
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = ""
CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
spec = importlib.util.spec_from_file_location("site_teacher_attribution", str(CAMP / "scripts/attribution.py"))
AT = importlib.util.module_from_spec(spec); sys.modules["site_teacher_attribution"] = AT; spec.loader.exec_module(AT)
for sc, kind in (("site_trench_d00_03__omni", "trench"), ("site_trench_d03_06__omni", "trench"), ("site_ledge_down_d00_03__omni", "ledge_down"), ("site_ledge_down_d03_06__omni", "ledge_down"), ("site_trench__omni", "trench"), ("site_ledge_down__omni", "ledge_down")):
    for who in ("SITE9_new", "SITE9_tstar"):
        st = sorted((LR / who / sc / "seed001").glob("*"))[-1]
        Rr = AT.Raster.from_dump(st / "site_rec/layers.npz")
        with np.load(st / "site_rec/layers.npz", allow_pickle=True) as z:
            org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]; cr = np.asarray(z["tile_cross_r"]).reshape(-1); td = np.asarray(z["tile_d"]).reshape(-1)
        hk = [Rr.K[n] for n in AT.HAZARD_PIXEL_KINDS[kind]]
        rads = np.arange(0.0, 3.6, 0.02); inner = []; width = []
        for t in range(len(org)):
            fr = []; wd = []
            for ang in np.linspace(0, 2*np.pi, 16, endpoint=False):
                x = org[t,0] + rads*np.cos(ang); y = org[t,1] + rads*np.sin(ang)
                if kind == "ledge_down":
                    lv0 = Rr.level_at(np.array([org[t,0]]), np.array([org[t,1]]))[0]; hit = Rr.level_at(x, y) < lv0 - AT.LEDGE_DROP_M
                else:
                    hit = np.isin(Rr.kind_at(x, y), hk)
                if hit.any():
                    fr.append(float(rads[np.argmax(hit)])); wd.append(float(hit.sum()*0.02))
            inner.append(min(fr) if fr else np.nan); width.append(np.median(wd) if wd else np.nan)
        # episodes r_max and where falls happen
        eps = json.loads((st / "scenario_metrics.json").read_text())["episodes"]
        rm = []; rfall = []
        for e in eps:
            i = int(e["env_index"])
            with np.load(st / "raw" / f"episode_{i:02d}.npz") as z:
                xy = np.asarray(z["root_pos_w"], np.float64)[:, :2]
            t = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
            r = np.linalg.norm(xy - org[t], axis=1); rm.append(r.max())
            if e["termination_reason"] == "fall": rfall.append(r[-1])
        print(sc, who, "d", (round(td.min(),2), round(td.max(),2)), "inner_r", (round(np.nanmin(inner),2), round(np.nanmax(inner),2)), "ring_width_med", round(float(np.nanmedian(width)),2), "cross_r", (round(cr.min(),3), round(cr.max(),3)), "r_max mean/max", (round(np.mean(rm),2), round(np.max(rm),2)), "n_cross", int(sum(np.array(rm) >= cr[0]-1e-9)), "falls", len(rfall), "r_at_fall mean/min/max", (round(np.mean(rfall),2) if rfall else None, round(np.min(rfall),2) if rfall else None, round(np.max(rfall),2) if rfall else None))
