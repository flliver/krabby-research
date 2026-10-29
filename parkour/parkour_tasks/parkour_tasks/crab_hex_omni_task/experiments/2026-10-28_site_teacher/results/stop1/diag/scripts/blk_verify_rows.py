"""Adversarial verifier of results/stop1/diag/blockers.md (question B): an INDEPENDENT re-derivation of the blocker
crash statistic on the three site_blockers__omni rows. Re-implements the crash test (dilation, chassis points,
force test), the slack probe geometry, the commanded-path integration and the payoff arithmetic from
site_task_math's documented formulas WITHOUT calling site_task_math, then cross-checks against
attribution.crash_attribution (the official gate-e arithmetic). Also: raster-alignment check (height field under the
feet vs the raw terrain_z), command-frame check, left/right tibia share by hold, blocker-top heights.

CPU only; read-only on the rows. Writes ../blk_verify_rows.json.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
CAMP = DIAG.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
import attribution as AT  # noqa: E402  (loaders + the official crash_attribution for the identity check only)

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
STAMPS = {
    "pilot_es1": ROWS / "SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29",
    "tstar_es1": ROWS / "SITE6_tstar/site_blockers__omni/seed001/2026-10-29_05-14-56",
    "tstar_es2": ROWS / "SITE6_tstar/site_blockers__omni/seed002/2026-10-29_05-20-42",
}
CRASH_N = 50.0
BLOCKER_KINDS = (7, 8)
DILATE_PX = 2
CHASSIS = (0.7112, 1.2192)
AX, AY = 1.4315, 2.2433
PROBE_K = 6
PROBE_STEP = 0.1
PROBE_LAT = (-0.4, 0.0, 0.4)
MIN_SPEED = 0.05
W_TRACK, STD, W_L1, W_BLK = 1.25, 0.2, -2.0, -0.5
ALT_BLK = (-1.0, -2.0)
DT = 0.02


def q(v, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs},
            "max": float(v.max())}


def rot(vx, vy, h):
    c, s = np.cos(h), np.sin(h)
    return c * vx - s * vy, s * vx + c * vy


def chassis_pts(xy, h):
    hx, hy = CHASSIS[0] / 2, CHASSIS[1] / 2
    loc = np.array([[0, 0], [hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy], [hx, 0], [0, -hy], [-hx, 0], [0, hy]])
    wx, wy = rot(loc[None, :, 0], loc[None, :, 1], h[:, None])
    return np.stack([wx + xy[:, None, 0], wy + xy[:, None, 1]], -1)


def probe_pts(root, h, cmd_b):
    sp = np.linalg.norm(cmd_b, axis=1)
    act = sp >= MIN_SPEED
    ch = np.where(act[:, None], cmd_b / np.maximum(sp, 1e-9)[:, None], np.array([[1.0, 0.0]]))
    nh = np.stack([-ch[:, 1], ch[:, 0]], 1)
    phi = np.arctan2(ch[:, 1], ch[:, 0])
    r_env = 1.0 / np.sqrt(np.cos(phi) ** 2 / AX ** 2 + np.sin(phi) ** 2 / AY ** 2)
    dist = r_env[:, None] + PROBE_STEP * np.arange(1, PROBE_K + 1)[None]          # (n, K)
    lat = np.array(PROBE_LAT)
    px = ch[:, 0, None, None] * dist[:, None, :] + nh[:, 0, None, None] * lat[None, :, None]
    py = ch[:, 1, None, None] * dist[:, None, :] + nh[:, 1, None, None] * lat[None, :, None]
    px, py = px.reshape(len(root), -1), py.reshape(len(root), -1)
    wx, wy = rot(px, py, h[:, None])
    return np.stack([wx + root[:, None, 0], wy + root[:, None, 1]], -1), act, r_env


def planar(c, v):
    e = np.linalg.norm(c - v, axis=-1)
    return W_TRACK * np.exp(-(e * e) / (STD * STD)) + W_L1 * e


def side(name):
    return "L" if name.split("_")[0].endswith("L") else "R"


def analyse(label, stamp):
    rm = json.loads((stamp / "run_meta.json").read_text())
    body_all = rm["body_names"]
    if isinstance(body_all, str):
        body_all = ast.literal_eval(body_all)
    holds = rm["hold_labels"]
    eps = AT.load_episodes(stamp)
    R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")          # world->pixel only
    with np.load(stamp / "site_rec" / "crash_w00.npz", allow_pickle=False) as z:
        crash = {k: z[k] for k in z.files}
    AT.attach_crash(eps, crash)
    official = AT.crash_attribution(eps, R, CRASH_N)["per_episode"]
    names = [str(s) for s in crash["body_names"]]
    grp = np.array(["chassis" if n == "body" else n.split("_")[1].lower() for n in names])
    sd = np.array([side(n) if n != "body" else "-" for n in names])
    ci = names.index("body")
    tib_z_idx = [body_all.index(n) for n in names]
    with np.load(stamp / "site_rec" / "layers.npz", allow_pickle=False) as L:
        vs, hs = float(L["vs"]), float(L["hs"])
        hf = L["height_field"].astype(np.float64) * vs
        kind = L["kind"]
        tile_d = L["tile_d"]
        tnames = L["terrain_names"]
        origins = L["terrain_origins"].astype(np.float64)
    blk = np.isin(kind, BLOCKER_KINDS)
    near_mask = ndimage.maximum_filter(blk.astype(np.uint8), size=2 * DILATE_PX + 1, mode="constant") > 0
    dist_blk = ndimage.distance_transform_edt(~blk) * hs
    top = ndimage.maximum_filter(np.where(blk, hf, -1e9), size=7, mode="nearest")
    floor = ndimage.minimum_filter(np.where(blk, 1e9, hf), size=7, mode="nearest")
    # blocker heights above the local floor, per tile (eval geometry)
    bh = (hf - floor)[blk]
    out = {"n_eps": len(eps), "blocker_cells": int(blk.sum()), "blocker_height_m": q(bh, (0.1, 0.5, 0.9)),
           "chest_cells": int((kind == 7).sum()), "wall_cells": int((kind == 8).sum()),
           "chest_height_m": q((hf - floor)[kind == 7], (0.1, 0.5, 0.9)),
           "wall_height_m": q((hf - floor)[kind == 8], (0.1, 0.5, 0.9))}

    recs, bs, mism = [], [], []
    align_err = []
    ctrl = {"far_steps": 0, "far_hits": 0, "near_steps": 0, "near_hits": 0, "far_hits_within_0.5m": 0}
    frame = {h: {"cmd": [], "head": [], "vb": []} for h in holds}
    band = {}
    for ep in eps:
        ei, n = ep["env_index"], ep["n_steps"]
        f = crash["f_xy"][:n, ei].astype(np.float64)                 # (n, B)
        xy = crash["xy"][:n, ei].astype(np.float64)                  # (n, B, 2)
        hd = crash["heading"][:n, ei].astype(np.float64)
        near = R.mask_at(near_mask, xy[..., 0], xy[..., 1])
        pts = chassis_pts(xy[:, ci], hd)
        near[:, ci] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(1)
        hit = near & (f > CRASH_N)
        st = hit.any(1)
        fall = AT.is_fall(ep)
        a = AT.fall_window(ep)[0] if fall else n
        my_crash = bool(st[:a].any())
        if my_crash != bool(official[ei]["crash"]) or int(st[:a].sum()) != int(official[ei]["crash_steps"]):
            mism.append(ei)
        if n <= 1:
            recs.append({"env": ei, "n": n, "dead0": True})
            continue
        with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
            cmd = z["cmd_applied"][:n].astype(np.float64)
            vb = z["root_lin_vel_b"][:n].astype(np.float64)
            bp = z["body_pos_w"][:n].astype(np.float64)
            fp = z["foot_pos_w"][:n].astype(np.float64)
            tz = z["terrain_z"][:n].astype(np.float64)
            seg = z["segment_id"][:n].astype(int)
        root = ep["root_pos_w"][:n].astype(np.float64)
        # raster alignment: height field under the foot xy vs the harness's terrain_z (steps with feet on ground kind)
        hf_feet = R.value_at(hf, fp[..., 0], fp[..., 1], off=np.nan)
        kf = R.kind_at(fp[..., 0], fp[..., 1])
        m = (kf == 0) & np.isfinite(hf_feet)
        if m.any():
            align_err.append(np.abs(hf_feet[m] - tz[m]))
        # command frame check: per hold mean cmd / heading / body velocity
        for s_ in np.unique(seg):
            if 0 <= s_ < len(holds):
                mm = seg == s_
                frame[holds[s_]]["cmd"].append(cmd[mm, :2].mean(0))
                frame[holds[s_]]["head"].append(np.arctan2(np.sin(hd[mm]).mean(), np.cos(hd[mm]).mean()))
                frame[holds[s_]]["vb"].append(vb[mm, :2].mean(0))
        # slack replay on the eval command (body frame)
        pp, act, r_env = probe_pts(root[:, :2], hd, cmd[:, :2])
        pk = R.kind_at(pp[..., 0], pp[..., 1])
        blocked = np.isin(pk, BLOCKER_KINDS).any(1) & act
        rd = R.value_at(dist_blk, root[:, 0], root[:, 1], off=np.inf)
        bd = R.value_at(dist_blk, xy[..., 0], xy[..., 1], off=np.inf)
        bd[:, ci] = R.value_at(dist_blk, pts[..., 0], pts[..., 1], off=np.inf).min(1)
        # ground control (outside the fall window)
        ctrl["far_steps"] += int((~near[:a]).sum())
        fh = (~near[:a]) & (f[:a] > CRASH_N)
        ctrl["far_hits"] += int(fh.sum())
        ctrl["far_hits_within_0.5m"] += int((fh & (bd[:a] <= 0.5)).sum())
        ctrl["near_steps"] += int(near[:a].sum())
        ctrl["near_hits"] += int(hit[:a].sum())
        # commanded path (cmd rotated by the actual heading) from the spawn
        vw = np.stack(rot(cmd[:, 0], cmd[:, 1], hd), 1)
        path = root[0, :2] + np.cumsum(vw * DT, axis=0)
        cmd_min = float(R.value_at(dist_blk, path[:, 0], path[:, 1], off=np.inf).min())
        # the same with a fixed heading 0 for the moving holds (facing 0) -> pure schedule geometry
        closing = np.zeros(n, bool)
        closing[25:] = (rd[25:] - rd[:-25]) < -0.02
        moving = np.linalg.norm(cmd[:, :2], axis=1) >= MIN_SPEED
        for lo, hi in [(0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 2.4), (2.4, 2.8)]:
            mm = closing & moving & (rd >= lo) & (rd < hi)
            b = band.setdefault(f"{lo}-{hi}", [0, 0])
            b[0] += int(mm.sum())
            b[1] += int((mm & blocked).sum())
        rec = {"env": ei, "n": n, "dead0": False, "reason": ep["reason"], "fall": fall, "crash": my_crash,
               "crash_steps": int(st[:a].sum()), "cmd_path_min": cmd_min, "act_path_min": float(rd.min()),
               "spawn_root_dist": float(rd[0]), "spawn_body_min": float(bd[0].min()),
               "groups": {g: int(hit[:a][:, grp == g].any(1).sum()) for g in ("chassis", "hip", "femur", "tibia")},
               "blocked_frac": float(blocked[:a].mean())}
        tile = np.unravel_index(np.argmin(np.linalg.norm(origins[..., :2] - root[0, :2], axis=-1)), origins.shape[:2])
        rec["tile_name"], rec["tile_d"] = str(tnames[tile]), float(tile_d[tile])
        if my_crash:
            t = int(np.argmax(st[:a]))
            t0 = max(0, t - 25)
            bodies = [names[b] for b in np.where(hit[t])[0]]
            rec["first"] = {"t": t, "t_s": t * DT, "hold": holds[seg[t]] if 0 <= seg[t] < len(holds) else "prologue",
                            "bodies": bodies, "f_max": float(f[t][hit[t]].max()),
                            "dist_from_spawn": float(np.linalg.norm(root[t, :2] - root[0, :2])),
                            "root_dist_blk": float(rd[t]), "root_dist_lt_probe_start": bool(rd[t] < r_env[t]),
                            "speed_pre": float(np.linalg.norm(vb[t0:t + 1, :2], axis=1).mean()),
                            "cmd_speed": float(np.linalg.norm(cmd[t, :2])),
                            "closing": bool((rd[t] - rd[t0]) < -0.02) if t > 0 else False,
                            "blocked": bool(blocked[t]), "blocked_5s_any": bool(blocked[max(0, t - 250):t + 1].any()),
                            "v_along_cmd": float(np.dot(vb[t, :2], cmd[t, :2]) / max(1e-6, np.linalg.norm(cmd[t, :2])))}
        # body-step records
        tt, bb = np.where(hit[:a])
        for t, b in zip(tt, bb):
            z = bp[t, tib_z_idx[b], 2]
            if b == ci:
                tp = float(R.value_at(top, pts[t, :, 0], pts[t, :, 1], off=-1e9).max())
                fl = float(R.value_at(floor, pts[t, :, 0], pts[t, :, 1], off=1e9).min())
            else:
                tp = float(R.value_at(top, xy[t, b, 0], xy[t, b, 1], off=-1e9))
                fl = float(R.value_at(floor, xy[t, b, 0], xy[t, b, 1], off=1e9))
            c, v = cmd[t, :2], vb[t, :2]
            cs = np.linalg.norm(c)
            nb = int(hit[t].sum())
            ceff = np.zeros(2) if blocked[t] else c
            # body-frame position of the link
            dx, dy = xy[t, b] - root[t, :2]
            bx, by = rot(dx, dy, -hd[t])
            bs.append({"ep": ei, "t": int(t), "grp": grp[b], "side": sd[b], "f": float(f[t, b]), "z_top": z - tp,
                       "z_floor": z - fl, "hold": holds[seg[t]] if 0 <= seg[t] < len(holds) else "prologue",
                       "cmd_speed": float(cs), "speed": float(np.linalg.norm(v)),
                       "v_along": float(np.dot(v, c) / cs) if cs > 1e-6 else float("nan"),
                       "blocked": bool(blocked[t]), "nb": nb, "bx": float(bx), "by": float(by),
                       "push": float(planar(c, v) + W_BLK * nb), "stop": float(planar(c, np.zeros(2))),
                       "push_s": float(planar(ceff, v) + W_BLK * nb), "stop_s": float(planar(ceff, np.zeros(2))),
                       "base_push_s": float(planar(ceff, v))})
        recs.append(rec)
    out["mismatch_vs_official"] = mism
    live = [r for r in recs if not r["dead0"]]
    cr = [r for r in live if r["crash"]]
    out["dead0"] = sorted(r["env"] for r in recs if r["dead0"])
    out["n_live"] = len(live)
    out["crash_rate_live"] = float(np.mean([r["crash"] for r in live]))
    out["fall_rate_live"] = float(np.mean([r["fall"] for r in live]))
    out["crash_rate_all"] = float(np.mean([bool(official[r["env"]]["crash"]) for r in recs]))
    out["raster_align_abs_err_m"] = q(np.concatenate(align_err), (0.5, 0.9, 0.99)) if align_err else None
    out["frame_by_hold"] = {h: {"cmd_mean": np.mean(v["cmd"], 0).round(3).tolist() if v["cmd"] else None,
                                "heading_mean": float(np.mean(v["head"])) if v["head"] else None,
                                "vb_mean": np.mean(v["vb"], 0).round(3).tolist() if v["vb"] else None}
                           for h, v in frame.items()}
    out["ep_rate_by_group"] = {g: float(np.mean([r["groups"][g] > 0 for r in live])) for g in
                               ("chassis", "hip", "femur", "tibia")}
    out["ep_rate_excl_tibia"] = float(np.mean([any(r["groups"][g] > 0 for g in ("chassis", "hip", "femur"))
                                               for r in live]))
    out["crash_steps_per_crash_ep"] = q([r["crash_steps"] for r in cr])
    out["crash_step_frac"] = q([r["crash_steps"] / r["n"] for r in cr])
    out["spawn_root_dist"] = q([r["spawn_root_dist"] for r in live])
    out["spawn_body_min"] = {"min": float(min(r["spawn_body_min"] for r in live)),
                             **q([r["spawn_body_min"] for r in live], (0.1, 0.5))}
    cm = np.array([r["cmd_path_min"] for r in live])
    am = np.array([r["act_path_min"] for r in live])
    out["cmd_path_min"] = {**q(cm, (0.1, 0.5, 0.9)), "le_1.2": float((cm <= 1.2).mean()),
                           "le_0.6": float((cm <= 0.6).mean()), "le_1.45": float((cm <= 1.45).mean())}
    out["act_path_min"] = {**q(am, (0.1, 0.5, 0.9)), "le_1.2": float((am <= 1.2).mean())}
    # crash vs commanded-path proximity (does geometry predict the crash?)
    for thr in (1.0, 1.2, 1.45):
        near_ = cm <= thr
        cr_ = np.array([r["crash"] for r in live])
        out[f"crash_rate_cmdpath_le_{thr}"] = float(cr_[near_].mean()) if near_.any() else None
        out[f"crash_rate_cmdpath_gt_{thr}"] = float(cr_[~near_].mean()) if (~near_).any() else None
        out[f"n_cmdpath_gt_{thr}"] = int((~near_).sum())
    out["noncrash_cmd_path_min"] = q([r["cmd_path_min"] for r in live if not r["crash"]], (0.1, 0.5, 0.9))
    out["tile_counts"] = {}
    for r in live:
        d = out["tile_counts"].setdefault(r["tile_name"], [0, 0])
        d[0] += 1
        d[1] += int(r["crash"])
    fr = [r["first"] for r in cr]
    out["first"] = {k: q([x[k] for x in fr]) for k in ("t_s", "dist_from_spawn", "root_dist_blk", "speed_pre",
                                                         "cmd_speed", "f_max", "v_along_cmd")}
    out["first_hold"] = {h: sum(x["hold"] == h for x in fr) for h in holds + ["prologue"]}
    out["first_tibia_share"] = float(np.mean([any("Tibia" in b for b in x["bodies"]) for x in fr]))
    out["first_closing"] = float(np.mean([x["closing"] for x in fr]))
    out["first_stopped(speed_pre<0.05)"] = float(np.mean([x["speed_pre"] < 0.05 for x in fr]))
    out["first_blocked"] = float(np.mean([x["blocked"] for x in fr]))
    out["first_blocked_5s_any"] = float(np.mean([x["blocked_5s_any"] for x in fr]))
    out["first_root_lt_probe_start"] = float(np.mean([x["root_dist_lt_probe_start"] for x in fr]))
    out["first_cmd_zero"] = float(np.mean([x["cmd_speed"] < 0.05 for x in fr]))
    # body-step summaries
    g = np.array([b["grp"] for b in bs])
    s_ = np.array([b["side"] for b in bs])
    F = np.array([b["f"] for b in bs])
    hold = np.array([b["hold"] for b in bs])
    out["bodystep_n"] = int(len(bs))
    out["bodystep_group_share"] = {k: float((g == k).mean()) for k in ("chassis", "hip", "femur", "tibia")}
    out["bodystep_force"] = q(F, (0.25, 0.5, 0.9))
    out["bodystep_force_by_group"] = {k: q(F[g == k], (0.5, 0.9)) for k in ("chassis", "femur", "tibia")}
    out["tibia_side_share_R"] = float((s_[g == "tibia"] == "R").mean())
    out["tibia_side_share_R_by_hold"] = {h: float((s_[(g == "tibia") & (hold == h)] == "R").mean())
                                         for h in holds if ((g == "tibia") & (hold == h)).any()}
    out["bodystep_hold_share"] = {h: float((hold == h).mean()) for h in holds + ["prologue"] if (hold == h).any()}
    out["bodystep_cmd_zero_share"] = float(np.mean([b["cmd_speed"] < MIN_SPEED for b in bs]))
    out["bodystep_blocked_share"] = float(np.mean([b["blocked"] for b in bs]))
    out["bodystep_speed"] = q([b["speed"] for b in bs], (0.1, 0.5, 0.9))
    out["bodystep_stopped_share(speed<0.05)"] = float(np.mean([b["speed"] < 0.05 for b in bs]))
    out["bodystep_v_along_cmd"] = q([b["v_along"] for b in bs], (0.1, 0.5, 0.9))
    out["tibia_z_minus_top"] = q([b["z_top"] for b in bs if b["grp"] == "tibia"], (0.1, 0.5, 0.9))
    out["tibia_z_minus_floor"] = q([b["z_floor"] for b in bs if b["grp"] == "tibia"], (0.1, 0.5, 0.9))
    out["chassis_z_minus_top"] = q([b["z_top"] for b in bs if b["grp"] == "chassis"], (0.1, 0.5, 0.9))
    out["chassis_above_top_share"] = float(np.mean([b["z_top"] > 0 for b in bs if b["grp"] == "chassis"]))
    out["tibia_bodyframe_abs_y"] = q([abs(b["by"]) for b in bs if b["grp"] == "tibia"], (0.1, 0.5, 0.9))
    out["tibia_bodyframe_abs_x"] = q([abs(b["bx"]) for b in bs if b["grp"] == "tibia"], (0.1, 0.5, 0.9))
    # threshold sensitivity (episode level)
    sens = {}
    for thr in (50, 100, 300, 500, 1000):
        hitF = {}
        for b in bs:
            if b["f"] > thr:
                hitF.setdefault(b["ep"], set()).add(b["grp"])
        sens[str(thr)] = {"all": float(np.mean([r["env"] in hitF for r in live])),
                          "excl_tibia": float(np.mean([bool(hitF.get(r["env"], set()) - {"tibia"}) for r in live])),
                          "chassis": float(np.mean(["chassis" in hitF.get(r["env"], set()) for r in live]))}
    out["ep_rate_vs_threshold"] = sens
    out["ground_control"] = {**ctrl, "far_rate": ctrl["far_hits"] / max(1, ctrl["far_steps"]),
                             "near_rate": ctrl["near_hits"] / max(1, ctrl["near_steps"]),
                             "far_hits_within_0.5m_share": ctrl["far_hits_within_0.5m"] / max(1, ctrl["far_hits"])}
    out["blocked_share_closing_by_band"] = {k: (v[1] / v[0] if v[0] else None) for k, v in band.items()}
    # payoff (per second) over crash body-steps -> per crash STEP (dedupe by (ep, t))
    seen, steps = set(), []
    for b in bs:
        if (b["ep"], b["t"]) in seen:
            continue
        seen.add((b["ep"], b["t"]))
        steps.append(b)
    mv = np.array([b["cmd_speed"] >= MIN_SPEED for b in steps])
    nb = np.array([b["nb"] for b in steps], float)
    pay = {"crash_steps": len(steps), "moving_share": float(mv.mean()), "nb_mean": float(nb.mean()),
           "push_slack": float(np.mean([b["push_s"] for b in steps if b["cmd_speed"] >= MIN_SPEED])),
           "stop_slack": float(np.mean([b["stop_s"] for b in steps if b["cmd_speed"] >= MIN_SPEED])),
           "push_noslack": float(np.mean([b["push"] for b in steps if b["cmd_speed"] >= MIN_SPEED])),
           "stop_noslack": float(np.mean([b["stop"] for b in steps if b["cmd_speed"] >= MIN_SPEED]))}
    base = np.array([b["base_push_s"] for b in steps if b["cmd_speed"] >= MIN_SPEED])
    stop = np.array([b["stop_s"] for b in steps if b["cmd_speed"] >= MIN_SPEED])
    pay["breakeven_w"] = float((stop.mean() - base.mean()) / nb[mv].mean())
    pay["push_beats_stop_share_at_-0.5"] = float(np.mean(np.array([b["push_s"] for b in steps if b["cmd_speed"] >= MIN_SPEED]) > stop))
    # what a stop BEFORE contact costs per second: tracking at full command vs standing (slack off), e = |c|
    for cs in (0.22, 0.25):
        pay[f"stop_cost_per_s_slack_off_cmd{cs}"] = float(planar(np.array([cs, 0]), np.array([cs, 0])) - planar(np.array([cs, 0]), np.zeros(2)))
    out["payoff"] = pay
    out["hold_labels"] = holds
    out["per_episode"] = recs
    return out


def main():
    res = {}
    for label, st in STAMPS.items():
        r = analyse(label, st)
        res[label] = r
        print(f"== {label}: live {r['n_live']} crash {r['crash_rate_live']:.3f} fall {r['fall_rate_live']:.3f} "
              f"mismatch {r['mismatch_vs_official']} align p50/p99 {r['raster_align_abs_err_m']}")
        for k in ("ep_rate_by_group", "ep_rate_excl_tibia", "crash_steps_per_crash_ep", "bodystep_group_share",
                  "bodystep_force", "tibia_side_share_R", "tibia_side_share_R_by_hold", "bodystep_hold_share",
                  "bodystep_cmd_zero_share", "bodystep_blocked_share", "bodystep_stopped_share(speed<0.05)",
                  "bodystep_v_along_cmd", "first", "first_hold", "first_tibia_share", "first_closing",
                  "first_stopped(speed_pre<0.05)", "first_blocked", "first_blocked_5s_any", "first_root_lt_probe_start",
                  "cmd_path_min", "act_path_min", "crash_rate_cmdpath_le_1.2", "crash_rate_cmdpath_gt_1.2",
                  "n_cmdpath_gt_1.2", "crash_rate_cmdpath_le_1.45", "crash_rate_cmdpath_gt_1.45", "n_cmdpath_gt_1.45",
                  "noncrash_cmd_path_min", "ep_rate_vs_threshold", "ground_control", "blocked_share_closing_by_band",
                  "payoff", "tibia_z_minus_top", "tibia_z_minus_floor", "chassis_above_top_share",
                  "tibia_bodyframe_abs_y", "spawn_body_min", "blocker_height_m", "chest_height_m", "wall_height_m",
                  "frame_by_hold", "tile_counts"):
            print(f"  {k}: {json.dumps(r[k], default=float)}")
    # paired pilot vs T* es1
    a = {r["env"]: r["crash_steps"] for r in res["pilot_es1"]["per_episode"] if not r["dead0"]}
    b = {r["env"]: r["crash_steps"] for r in res["tstar_es1"]["per_episode"] if not r["dead0"]}
    common = sorted(set(a) & set(b))
    da = np.array([a[e] for e in common], float)
    db = np.array([b[e] for e in common], float)
    res["paired_es1"] = {"n": len(common), "diff_mean": float((da - db).mean()),
                         "diff_se": float((da - db).std(ddof=1) / np.sqrt(len(common))),
                         "both": int(((da > 0) & (db > 0)).sum()), "pilot_only": int(((da > 0) & (db == 0)).sum()),
                         "tstar_only": int(((da == 0) & (db > 0)).sum()), "neither": int(((da == 0) & (db == 0)).sum())}
    print("paired", res["paired_es1"])
    (DIAG / "blk_verify_rows.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
