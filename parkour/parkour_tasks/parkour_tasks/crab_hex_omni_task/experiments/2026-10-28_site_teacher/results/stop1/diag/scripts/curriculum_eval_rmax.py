"""Per-row crossing / fall / time-out read of the saved eval rows (CPU, read-only).

For every stamp under rows/lr/{SITE6_tstar,SITE7_pilot}/<scenario>/seed00K/<stamp>/: per episode r_max (root distance
from the nearest tile origin at spawn, every policy step), the tile's tile_cross_r (site rows), the time at which
r first reaches cross_r, termination_reason, n_steps. Also the eval schedule's reachable radius on flat ground
(the schedule integrated at tracking 1.0, no terrain). Writes curriculum_eval_rmax.json.
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = Path(__file__).resolve().parents[1] / "curriculum_eval_rmax.json"
MAN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
           "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/manifests/scenarios_site.yaml")


def stamps():
    for who in ("SITE6_tstar", "SITE7_pilot"):
        for sc in sorted((ROOT / who).iterdir()):
            for sd in sorted(sc.glob("seed*")):
                for st in sorted(sd.iterdir()):
                    if (st / "scenario_metrics.json").exists():
                        yield who, sc.name, sd.name, st


def read(st: Path):
    m = json.loads((st / "scenario_metrics.json").read_text())
    lay_p = st / "site_rec" / "layers.npz"
    lay = None
    if lay_p.exists():
        with np.load(lay_p, allow_pickle=True) as z:
            lay = {k: z[k] for k in ("terrain_origins", "tile_cross_r", "tile_d", "tile_kind") if k in z.files}
    rows = []
    for e in m["episodes"]:
        i = int(e["env_index"])
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            xy = np.asarray(z["root_pos_w"], np.float64)[:, :2]
            dt = float(z["dt"]) if "dt" in z.files else 0.02
        rec = {"env_index": i, "term": e["termination_reason"], "n_steps": int(e["n_steps"]), "dt": dt}
        if lay is not None:
            org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
            k = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
            r = np.linalg.norm(xy - org[k], axis=1)
            cr = float(np.asarray(lay["tile_cross_r"]).reshape(-1)[k])
            rec.update(r_max=float(r.max()), r0=float(r[0]), cross_r=cr,
                       d=float(np.asarray(lay["tile_d"]).reshape(-1)[k]),
                       crossed=bool(np.isfinite(cr) and r.max() >= cr - 1e-12),
                       t_cross=(float(np.argmax(r >= cr) * dt) if np.isfinite(cr) and r.max() >= cr else None))
        else:
            r = np.linalg.norm(xy - xy[0], axis=1)
            rec.update(r_max_from_spawn=float(r.max()))
        rows.append(rec)
    return rows


def schedule_reach():
    """Max radius of the manifest schedule on flat ground, tracking 1.0 (heading control ignored: dir is relative
    to the spawn facing, which 'first_face' fixes; turns change facing only)."""
    import yaml  # noqa: PLC0415
    man = yaml.safe_load(MAN.read_text())
    out = {}
    for s in man["scenarios"]:
        if not s["id"].startswith("site_trench__omni") and s["id"] != "site_pits__omni":
            continue
        x = y = 0.0
        rmax = 0.0
        t = 0.0
        prologue = float(man["defaults"].get("prologue_s", 0.0))
        face = 0.0
        for h in s["schedule"]:
            n = int(round(float(h["hold_s"]) / 0.02))
            # world travel = facing at hold start + dir (body-relative); the facing target is h["face"]
            ang = face + float(h["dir"])
            for _ in range(n):
                x += float(h["speed"]) * math.cos(ang) * 0.02
                y += float(h["speed"]) * math.sin(ang) * 0.02
                rmax = max(rmax, math.hypot(x, y))
            face = float(h["face"]) if h["label"].startswith("turn") or h["label"] == "move_turn" else face
            t += float(h["hold_s"])
        out[s["id"]] = {"r_max_tracking1": rmax, "schedule_s": t, "prologue_s": prologue,
                        "episode_length_s": s.get("episode_length_s")}
    return out


res = {"rows": {}, "summary": {}}
for who, sc, sd, st in stamps():
    try:
        rows = read(st)
    except Exception as exc:  # noqa: BLE001
        res["summary"][f"{who}/{sc}/{sd}"] = {"error": repr(exc)}
        continue
    key = f"{who}/{sc}/{sd}"
    res["rows"][key] = rows
    n = len(rows)
    terms = {}
    for r in rows:
        terms[r["term"]] = terms.get(r["term"], 0) + 1
    s = {"stamp": str(st), "n": n, "terms": terms}
    if "r_max" in rows[0]:
        rm = np.array([r["r_max"] for r in rows])
        cr = np.array([r["cross_r"] for r in rows])
        cro = np.array([r["crossed"] for r in rows])
        fell = np.array([r["term"] == "fall" for r in rows])
        s.update(r_max_p10_50_90=[float(np.percentile(rm, q)) for q in (10, 50, 90)],
                 cross_r_min_max=[float(np.nanmin(cr)), float(np.nanmax(cr))] if np.isfinite(cr).any() else None,
                 crossed=float(cro.mean()), fell=float(fell.mean()),
                 crossed_and_not_fell=float((cro & ~fell).mean()),
                 fell_not_crossed=float((fell & ~cro).mean()),
                 not_fell_not_crossed=float((~fell & ~cro).mean()),
                 d_min_max=[float(min(r["d"] for r in rows)), float(max(r["d"] for r in rows))])
    else:
        rm = np.array([r["r_max_from_spawn"] for r in rows])
        s.update(r_max_from_spawn_p10_50_90=[float(np.percentile(rm, q)) for q in (10, 50, 90)])
    res["summary"][key] = s
try:
    res["schedule_reach"] = schedule_reach()
except Exception as exc:  # noqa: BLE001
    res["schedule_reach"] = {"error": repr(exc)}
OUT.write_text(json.dumps(res, indent=1))
for k, v in res["summary"].items():
    print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "stamp"}))
print("schedule_reach", res["schedule_reach"])
