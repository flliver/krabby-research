#!/usr/bin/env python3
"""Step-9 episode reading (CPU, read-only on the rows). SITE9_new vs SITE9_tstar.

Per episode features on the hazard rows (trench / ledge_down primaries + low bands, terraces) and blockers.
Writes episodes.json (per-episode records) + summary.json, prints tables.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/"
           "scratchpad/b9diag/episodes")
WHO = {"new": "SITE9_new", "tstar": "SITE9_tstar"}
DT = 0.02
CRASH_N = 50.0

spec = importlib.util.spec_from_file_location("diag_attribution", str(CAMP / "scripts" / "attribution.py"))
AT = importlib.util.module_from_spec(spec)
sys.modules["diag_attribution"] = AT
spec.loader.exec_module(AT)

LADDERS = {"trench": {"width_m": (0.15, 0.45), "depth_m": (0.10, 0.45)}, "ledge_down": {"height_m": (0.05, 0.35)},
           "terraces": {"riser_m": (0.05, 0.20)}}
CAPS = {("ledge_down", "height_m"): 0.35, ("trench", "width_m"): 0.45}
B4 = {("trench", "width_m"): 0.05, ("trench", "depth_m"): 0.03, ("ledge_down", "height_m"): 0.02,
      ("terraces", "riser_m"): 0.02}


def ladder(kind, p, d, b4):
    if b4 and (kind, p) in B4 and d < 0.6:
        knee = ladder(kind, p, 0.6, False)
        return B4[(kind, p)] + (knee - B4[(kind, p)]) * d / 0.6
    lo, hi = LADDERS[kind][p]
    v = lo + (hi - lo) * d
    c = CAPS.get((kind, p))
    return v if c is None else min(v, c)


def stamp_of(who, row, es):
    d = LR / WHO[who] / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(st) == 1, d
    return st[0]


def body_z(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def smooth(v, k):
    if len(v) < k:
        return v.copy()
    return np.convolve(v, np.ones(k) / k, mode="same")


def first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def tsec(i):
    return None if i is None else round(i * DT, 3)


def analyse(who, row, es):
    st = stamp_of(who, row, es)
    kind = row.split("__")[0][len("site_"):]
    band = None
    for b in ("_d00_03", "_d03_06"):
        if kind.endswith(b):
            kind, band = kind[: -len(b)], b[1:]
    rm = json.loads((st / "run_meta.json").read_text())
    sm = json.loads((st / "scenario_metrics.json").read_text())
    b4 = (rm.get("env_vars_manifest") or {}).get("KRABBY_SITE_LADDER") == "b4"
    lay = np.load(st / "site_rec" / "layers.npz", allow_pickle=True)
    org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)
    cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
    td = np.asarray(lay["tile_d"], np.float64).reshape(-1)
    tk = np.asarray(lay["tile_kind"]).reshape(-1)
    tcl = np.asarray(lay["tile_centre_level_m"], np.float64).reshape(-1)
    R = AT.Raster.from_dump(st / "site_rec" / "layers.npz")
    eps = AT.load_episodes(st)
    crash = AT.load_crash(st / "site_rec")
    AT.attach_crash(eps, crash)
    cnames = [str(s) for s in crash["body_names"]]
    at_kind = "blockers" if kind == "blockers" else kind
    labels = rm["hold_labels"]
    speeds = rm["hold_speeds"]
    leg_names = rm["leg_link_names"]
    hip_cols = [i for i, n in enumerate(leg_names) if n.endswith("_Hip")]
    fem_cols = [i for i, n in enumerate(leg_names) if n.endswith("_Femur")]
    tib_cols = [i for i, n in enumerate(leg_names) if n.endswith("_Tibia")]
    # hazard masks
    if kind in ("trench",):
        hz_mask = R.kind_mask([R.K["KIND_TRENCH"]])
    elif kind in ("ledge_down",):
        hz_mask = R.kind_mask([R.K["KIND_LEDGE"]])
    elif kind == "terraces":
        hz_mask = R.riser_mask()
    else:
        hz_mask = R.kind_mask(R.K["BLOCKER_KINDS"])
    hz_dist = R.dist_m("hzmask", lambda: hz_mask)
    out = []
    for ep in eps:
        i, n = ep["env_index"], ep["n_steps"]
        with np.load(st / "raw" / f"episode_{i:02d}.npz") as z:
            cmd = np.asarray(z["cmd_applied"], np.float64)[:n]
            seg = np.asarray(z["segment_id"])[:n]
            q = np.asarray(z["root_quat_w"], np.float64)[:n]
            vb = np.asarray(z["root_lin_vel_b"], np.float64)[:n]
        rp = ep["root_pos_w"].astype(np.float64)
        fp = ep["foot_pos_w"].astype(np.float64)
        ff = ep["foot_force_norm"].astype(np.float64)
        lc = ep["leg_contact_force"].astype(np.float64)
        rec = {"env": i, "n": n, "t_end": round(n * DT, 3), "term": ep["reason"],
               "completed": ep["reason"] == "schedule_complete", "fall": AT.is_fall(ep)}
        if n <= 1:
            rec["step0_dead"] = True
            out.append(rec)
            continue
        k = int(np.argmin(np.linalg.norm(org[:, :2] - rp[0, :2], axis=1)))
        o = org[k, :2]
        d = float(td[k])
        rec.update(tile=k, tile_d=d, tile_kind=int(tk[k]), cross_r=float(cr[k]),
                   spawn_off=float(np.linalg.norm(rp[0, :2] - o)))
        xy = rp[:, :2] - o
        r = np.linalg.norm(xy, axis=1)
        foot_r = np.linalg.norm(fp[..., :2] - o[None, None], axis=2)
        lead = foot_r.max(axis=1)
        if kind == "trench":
            w = ladder("trench", "width_m", d, b4)
            rim, far = 2.4 - w / 2, 2.4 + w / 2
            rec.update(width=w, depth=ladder("trench", "depth_m", d, b4))
        elif kind == "ledge_down":
            rim = far = 1.7
            rec.update(drop=ladder("ledge_down", "height_m", d, b4), pad_level=float(tcl[k]))
        elif kind == "terraces":
            rim = far = 1.7
            a = ladder("terraces", "riser_m", d, b4)
            lv2 = float(R.level_at(np.array([o[0] + 2.6]), np.array([o[1]]))[0])
            rec.update(riser=a, variant="down" if lv2 < 0 else "up")
        else:
            rim = far = None
        if np.isfinite(cr[k]):
            rec["crossed"] = bool(r.max() >= cr[k] - 1e-6)
        rec.update(r_max=float(r.max()), r_end=float(r[-1]), lead_r_max=float(lead.max()), rim=rim)
        # schedule
        # segment_id: -1 = prologue (0-1.5 s), k = hold labels[k] (checked: 0 stand 1.5-9.5 s, 1 fwd 9.5-17.5 s, ...)
        hold = np.array(["prologue"] + labels)[np.clip(seg.astype(np.int64) + 1, 0, len(labels))]
        rec["hold_end"] = str(hold[-1])
        # speeds
        v = np.zeros(n)
        if n > 2:
            v[1:-1] = np.linalg.norm(rp[2:, :2] - rp[:-2, :2], axis=1) / (2 * DT)
            v[0], v[-1] = v[1], v[-2]
        vs = smooth(v, 25)
        cmd_sp = np.linalg.norm(cmd[:, :2], axis=1)
        # fwd hold tracking (before any hazard): steps of hold fwd, after 1 s
        fwd = np.flatnonzero(hold == "fwd")
        # attribution events
        evt = AT.events(ep, at_kind, R) if at_kind != "blockers" else np.zeros(n, bool)
        # per-foot hazard (void / lower level) for loaded-contact timing
        if kind == "trench":
            pf = np.isin(R.kind_at(fp[..., 0], fp[..., 1]), R.K["VOID_KINDS"])
        elif kind in ("ledge_down", "terraces"):
            lroot = R.level_at(rp[:, 0], rp[:, 1])
            pf = R.level_at(fp[..., 0], fp[..., 1]) < lroot[:, None] - AT.LEDGE_DROP_M
        else:
            pf = np.zeros((n, 6), bool)
        loaded = pf & (ff > 1.0)
        i_ev0 = first(evt)
        i_vc0 = first(loaded.any(1))
        i_rim = first(lead > rim) if rim is not None else None
        i_root_rim = first(r > rim) if rim is not None else None
        a_fw, b_fw = AT.fall_window(ep)
        pre = a_fw if rec["fall"] else n
        rec["loaded_steps_pre_fw"] = int(loaded[:pre].any(1).sum())
        rec["event_steps_pre_fw"] = int(evt[:pre].sum())
        if kind == "trench":
            far_loaded = (foot_r > far) & (ff > 1.0)
            rec["t_foot_far_loaded"] = tsec(first(far_loaded.any(1)))
            rec["n_feet_far_loaded"] = int(far_loaded.any(0).sum())
        rec.update(t_event0=tsec(i_ev0), t_loaded0=tsec(i_vc0), t_lead_rim=tsec(i_rim), t_root_rim=tsec(i_root_rim),
                   hold_at_lead_rim=(str(hold[i_rim]) if i_rim is not None else None),
                   ev_in_fall_window=bool(evt[a_fw:].any()) if rec["fall"] else None,
                   loaded_in_fall_window=bool(loaded[a_fw:].any()) if rec["fall"] else None,
                   n_loaded_feet_max_fw=int(loaded[a_fw:].sum(1).max()) if rec["fall"] else None,
                   fall_after_loaded0=(round((n - i_vc0) * DT, 3) if (rec["fall"] and i_vc0 is not None) else None),
                   fall_after_event0=(round((n - i_ev0) * DT, 3) if (rec["fall"] and i_ev0 is not None) else None))
        # first event inside the fall window (attribution's causal event)
        if rec["fall"]:
            idx = np.flatnonzero(evt[a_fw:])
            rec["fw_first_event_lead_s"] = round((len(evt) - (a_fw + idx[0])) * DT, 3) if idx.size else None
        # body contacts in the fall window
        cf = ep["crash"]["f_xy"][:n].astype(np.float64)
        chassis = cf[:, cnames.index("body")]
        last = slice(a_fw, n) if rec["fall"] else slice(max(0, n - 50), n)
        rec.update(chassis_fxy_max_fw=float(chassis[last].max()),
                   chassis_fxy_gt50_fw=bool((chassis[last] > 50).any()),
                   hip_max_fw=float(lc[last][:, hip_cols].max()), femur_max_fw=float(lc[last][:, fem_cols].max()),
                   tibia_max_fw=float(lc[last][:, tib_cols].max()),
                   link_gt50_fw=bool((lc[last] > 50).any()),
                   hip_end3=float(lc[-3:, hip_cols].max()))
        bz = body_z(q)
        tilt = np.arccos(np.clip(bz[:, 2], -1, 1))
        rec.update(tilt_end=float(tilt[-1]), pitch_end=float(AT.quat_pitch(q[-1])))
        # tilt direction vs radial outward (cos): +1 = body tips outward (toward / over the hazard)
        h = bz[-1, :2]
        rad = xy[-1] / max(1e-6, np.linalg.norm(xy[-1]))
        rec["tip_cos_radial"] = float(np.dot(h, rad) / max(1e-9, np.linalg.norm(h)))
        # tilt direction vs motion direction over the last 1 s
        mv = rp[-1, :2] - rp[max(0, n - 50), :2]
        rec["tip_cos_motion"] = float(np.dot(h, mv) / max(1e-9, np.linalg.norm(h) * np.linalg.norm(mv))) if np.linalg.norm(mv) > 1e-3 else None
        # tilt time course: when did tilt first exceed 0.2 rad
        i_t2 = first(tilt > 0.2)
        rec["t_tilt_gt0p2"] = tsec(i_t2)
        rec["root_z_drop_end"] = float(rp[0, 2] - rp[-1, 2])
        # speed / approach
        if len(fwd) > 60:
            a0 = fwd[0] + 50
            b0 = fwd[-1] if i_rim is None else min(fwd[-1], i_rim - 50)
            rec["fwd_speed"] = float(v[a0:b0].mean()) if b0 - a0 > 10 else None
            rec["fwd_cmd"] = float(cmd_sp[a0:b0].mean()) if b0 - a0 > 10 else None
            rec["fwd_vx_b"] = float(vb[a0:b0, 0].mean()) if b0 - a0 > 10 else None
        if i_rim is not None:
            rec["speed_1s_before_rim"] = float(v[max(0, i_rim - 50):i_rim].mean())
            rec["rad_speed_1s_before_rim"] = float(np.diff(r[max(0, i_rim - 51):i_rim + 1]).mean() / DT) if i_rim > 2 else None
            rec["speed_min_after_rim"] = float(vs[i_rim:].min())
            rec["speed_1s_after_rim"] = float(v[i_rim:i_rim + 50].mean())
            # stop at the rim: smoothed speed < 0.05 for >= 0.5 s within [rim - 1.5 s, end] while commanded
            win = slice(max(0, i_rim - 75), n)
            slow = (vs[win] < 0.05) & (cmd_sp[win] > 0.1)
            run, best = 0, 0
            for s in slow:
                run = run + 1 if s else 0
                best = max(best, run)
            rec["stop_near_rim_s"] = best * DT
            rec["time_lead_over_rim_s"] = round(float((lead[i_rim:] > rim).sum()) * DT, 3)
        # hazard proximity of the lead foot at the fall: min distance foot -> hazard cell (blockers: chassis)
        fdist = R.value_at(hz_dist, fp[..., 0], fp[..., 1], off=np.inf)
        rec["foot_hz_dist_min_end"] = float(fdist[-1].min())
        rec["reached_hazard"] = bool((fdist.min(1) <= 0.0 + 1e-9).any()) if kind != "blockers" else None
        rec["t_foot_on_hazard"] = tsec(first(fdist.min(1) <= 1e-9))
        rec["t_end_minus_lead_rim"] = round((n - i_rim) * DT, 3) if i_rim is not None else None
        # pitch/tilt during the step (crossing) phase: max tilt between lead rim and lead rim + 3 s
        if i_rim is not None:
            rec["tilt_max_cross3s"] = float(tilt[i_rim:i_rim + 150].max())
            rec["zdrop_cross3s"] = float(rp[i_rim, 2] - rp[i_rim:i_rim + 150, 2].min())
            rec["loaded_steps_cross3s"] = int(loaded[i_rim:i_rim + 150].any(1).sum())
            # number of distinct loaded void/lower feet within 3 s after the rim
            rec["feet_loaded_cross3s"] = int(loaded[i_rim:i_rim + 150].any(0).sum())
            rec["t_root_rim_minus_lead_rim"] = (round((i_root_rim - i_rim) * DT, 3) if i_root_rim is not None else None)
        # blockers: gate-e crash steps, which bodies, hold, speed, stuck
        if kind == "blockers":
            cs = AT.crash_steps(ep, R, CRASH_N)
            if rec["fall"]:
                cs_out = cs.copy(); cs_out[a_fw:] = False
            else:
                cs_out = cs
            ic = first(cs_out)
            rec.update(crash=bool(cs_out.any()), crash_steps=int(cs_out.sum()), t_crash0=tsec(ic),
                       hold_crash0=(str(hold[ic]) if ic is not None else None))
            if ic is not None:
                # which body groups push at crash steps (|F_xy| > 50 near blocker): recompute per body
                import torch
                stm = AT.site_task_math()
                near_mask = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(R.kind), px=AT.BLOCKER_DILATE_PX).numpy(), bool)
                cxy = ep["crash"]["xy"][:n].astype(np.float64)
                near = R.mask_at(near_mask, cxy[..., 0], cxy[..., 1])
                b = cnames.index("body")
                pts = stm.chassis_points(torch.as_tensor(cxy[:, b], dtype=torch.float32),
                                         torch.as_tensor(ep["crash"]["heading"][:n], dtype=torch.float32)).numpy()
                near[:, b] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(1)
                hit = near & (cf > CRASH_N)
                hit[~cs_out] = False
                grp = {"chassis": [b], "hip": [j for j, s in enumerate(cnames) if s.endswith("_Hip")],
                       "femur": [j for j, s in enumerate(cnames) if s.endswith("_Femur")],
                       "tibia": [j for j, s in enumerate(cnames) if s.endswith("_Tibia")]}
                rec["crash_body_steps"] = {g: int(hit[:, js].any(1).sum()) for g, js in grp.items()}
                rec["crash_first_bodies"] = [cnames[j] for j in np.flatnonzero(hit[ic])]
                rec["crash_fmax"] = float(cf[cs_out].max())
                rec["speed_1s_before_crash"] = float(v[max(0, ic - 50):ic].mean()) if ic > 5 else None
                rec["cmd_speed_at_crash"] = float(cmd_sp[ic])
                rec["crash_holds"] = dict(Counter(str(h) for h in hold[cs_out]))
                rec["n_crash_holds"] = len(rec["crash_holds"])
                # stuck: commanded > 0.1, speed (0.5 s smoothed) < 0.05, during crash steps
                rec["stuck_steps_during_crash"] = int(((vs < 0.05) & (cmd_sp > 0.1) & cs_out).sum())
                # chassis distance to blocker at crash (chassis centre)
                rec["chassis_hz_dist_crash0"] = float(R.value_at(hz_dist, cxy[ic, b, 0:1], cxy[ic, b, 1:2], off=np.inf)[0])
            # chassis hazard distance at spawn
            rec["spawn_hz_dist"] = float(R.value_at(hz_dist, rp[0:1, 0], rp[0:1, 1], off=np.inf)[0])
            if rec["fall"]:
                rec["fall_window_blocker_contact"] = bool(cs[a_fw:].any())
                rec["chassis_hz_dist_end"] = float(R.value_at(hz_dist, rp[-1:, 0], rp[-1:, 1], off=np.inf)[0])
        out.append(rec)
    att = AT.attribute_row(st, at_kind, crash_n=CRASH_N if at_kind == "blockers" else None)
    att_small = {"falls": {k: v for k, v in att["falls"].items() if k != "fall_envs_with_event"},
                 "scan_visibility": att.get("scan_visibility"),
                 "crash": ({k: v for k, v in att["crash"].items() if k != "per_episode"} if "crash" in att else None),
                 "rules_sha256": att["rules_sha256"]}
    return {"stamp": str(st), "kind": kind, "band": band, "b4": b4, "episodes": out, "attribution": att_small}


def main():
    rows = sys.argv[1:] or ["site_trench__omni", "site_ledge_down__omni", "site_trench_d00_03__omni",
                            "site_trench_d03_06__omni", "site_ledge_down_d00_03__omni",
                            "site_ledge_down_d03_06__omni", "site_blockers__omni", "site_terraces__omni"]
    res = {}
    for row in rows:
        for who in WHO:
            for es in (1, 2):
                key = f"{who}|{row}|es{es}"
                res[key] = analyse(who, row, es)
                a = res[key]["attribution"]["falls"]
                print("done", key, "falls", a["n_falls"], "fw_rate", a["fall_window_rate"], "base",
                      a["base"].get("rate"), a["base"]["source"], "hazard_caused", a.get("hazard_caused"), flush=True)
    tag = "_".join(r.replace("site_", "").replace("__omni", "") for r in rows) if sys.argv[1:] else "all"
    (OUT / f"episodes_v2_{tag}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
