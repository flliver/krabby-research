"""Question B diagnostic: what the gate-e blocker crash statistic counts on the site_blockers__omni rows.

CPU only, read-only on the rows. Re-uses attribution.py's loaders and W5's site_task_math (the same arithmetic as
gate e and the training term), then decomposes every crash body-step: which body, force, when, where, command, speed,
approach, z vs blocker top, slack probe state, and a ground-contact control (the same |F_xy| > F test far from blockers).

    python blk_crash_diag.py            -> ../blk_crash_diag.json (+ a printed summary)
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
CAMP = DIAG.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
import attribution as AT  # noqa: E402

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
STAMPS = {
    "pilot_es1": ROWS / "SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29",
    "tstar_es1": ROWS / "SITE6_tstar/site_blockers__omni/seed001/2026-10-29_05-14-56",
    "tstar_es2": ROWS / "SITE6_tstar/site_blockers__omni/seed002/2026-10-29_05-20-42",
}
CRASH_N = 50.0
DEAD = {13, 22, 27, 28, 78}          # stop1_read.json step0_dead (union of both arms, es1)
stm = AT.site_task_math()
sr = AT.site_raster()


def q(v, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs},
            "max": float(v.max())}


def group(name):
    if name == "body":
        return "chassis"
    return name.split("_")[1].lower()          # hip / femur / tibia


def runs(mask):
    """number of contiguous True runs and the longest run length."""
    m = np.asarray(mask, bool).astype(np.int8)
    if m.size == 0 or not m.any():
        return 0, 0
    d = np.diff(np.concatenate([[0], m, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    return int(len(st)), int((en - st).max())


def analyse(label, stamp: Path):
    rm = json.loads((stamp / "run_meta.json").read_text())
    body_names_all = rm["body_names"]
    if isinstance(body_names_all, str):
        body_names_all = ast.literal_eval(body_names_all)
    hold_labels = rm["hold_labels"]
    eps = AT.load_episodes(stamp)
    R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    AT.attach_crash(eps, crash)
    names = [str(s) for s in crash["body_names"]]
    groups = np.array([group(n) for n in names])
    dump = sr.load_layers_dump(stamp / "site_rec" / "layers.npz")
    vs = float(np.asarray(dump["vs"]))
    hf = np.asarray(dump["height_field"], np.float64) * vs
    origins = np.asarray(dump["terrain_origins"], np.float64)
    tile_kind = np.asarray(dump["tile_kind"])
    tile_d = np.asarray(dump["tile_d"])
    tnames = np.asarray(dump["terrain_names"])
    blk = np.isin(R.kind, R.K["BLOCKER_KINDS"])
    near_mask = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(R.kind), px=AT.BLOCKER_DILATE_PX).numpy(), bool)
    dist_blk = R.dist_m("blk", lambda: blk)
    from scipy import ndimage
    # local blocker top: max height of blocker cells within 3 px (0.24 m); -inf where none
    top = ndimage.maximum_filter(np.where(blk, hf, -1e9), size=7, mode="nearest")
    # ground: min height within 3 px of non-blocker cells (the floor next to the blocker)
    floor = ndimage.minimum_filter(np.where(blk, 1e9, hf), size=7, mode="nearest")
    # official per-episode attribution (identity check)
    off = AT.crash_attribution(eps, R, CRASH_N)["per_episode"]

    per_ep = []
    crash_rec = []          # every crash body-step: group, force, dist of the body origin to a blocker cell, z rel.
    ctrl = {"far_steps": 0, "far_hits": 0, "near_steps": 0, "near_hits": 0}
    for ep in eps:
        ei, n = ep["env_index"], ep["n_steps"]
        cr = ep["crash"]
        f = cr["f_xy"][:n].astype(np.float64)                         # (n, B)
        xy = cr["xy"][:n].astype(np.float64)                          # (n, B, 2)
        head = cr["heading"][:n].astype(np.float64)
        near = R.mask_at(near_mask, xy[..., 0], xy[..., 1])
        ci = names.index("body")
        pts = stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                                 torch.as_tensor(head, dtype=torch.float32)).numpy()
        near[:, ci] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(axis=1)
        hit = near & (f > CRASH_N)                                    # (n, B) per body
        st = hit.any(axis=1)
        fall = AT.is_fall(ep)
        a = AT.fall_window(ep)[0] if fall else n
        st_c = st[:a]
        assert bool(st_c.any()) == bool(off[ei]["crash"]), (label, ei)
        # ground-contact control: the same force test on bodies whose xy is NOT near a blocker (outside fall window)
        ctrl["far_steps"] += int((~near[:a]).sum())
        ctrl["far_hits"] += int(((~near[:a]) & (f[:a] > CRASH_N)).sum())
        ctrl["near_steps"] += int(near[:a].sum())
        ctrl["near_hits"] += int(hit[:a].sum())
        root = ep["root_pos_w"]
        r0 = root[0, :2].astype(np.float64)
        # tile of the spawn: nearest terrain origin
        dd = np.linalg.norm(origins[..., :2] - r0[None, None], axis=-1)
        ti, tj = np.unravel_index(np.argmin(dd), dd.shape)
        seg = np.asarray(ep["segment_id"])
        cmd = None
        with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
            cmd = z["cmd_applied"][:n].astype(np.float64)
            vb = z["root_lin_vel_b"][:n].astype(np.float64)
            bp = z["body_pos_w"][:n].astype(np.float64)
        # blocked probe state (the training slack's predicate) at every step on the eval command
        pp, act = stm.blocked_probe_points(torch.as_tensor(root[:, :2], dtype=torch.float64),
                                           torch.as_tensor(head, dtype=torch.float64),
                                           torch.as_tensor(cmd[:, :2], dtype=torch.float64))
        pk = R.kind_at(pp[..., 0].numpy(), pp[..., 1].numpy())
        blocked = stm.blocked_from_kinds(torch.as_tensor(pk), act).numpy()
        rd = R.value_at(dist_blk, root[:, 0], root[:, 1], off=np.inf)  # root -> nearest blocker cell (m)
        # min distance of any non-foot body origin / chassis point to a blocker cell
        bd = R.value_at(dist_blk, xy[..., 0], xy[..., 1], off=np.inf)
        bd[:, ci] = R.value_at(dist_blk, pts[..., 0], pts[..., 1], off=np.inf).min(axis=1)
        # step-0 deaths: the row's own (n_steps <= 1; es1: equal to stop1_read's union {13,22,27,28,78} in both arms)
        rec = {"env": ei, "n_steps": n, "reason": ep["reason"], "fall": fall, "dead0": n <= 1,
               "tile": [int(ti), int(tj)], "tile_kind": int(tile_kind[ti, tj]), "tile_name": str(tnames[ti, tj]),
               "tile_d": float(tile_d[ti, tj]), "spawn_root_dist_blk": float(rd[0]),
               "spawn_body_min_dist_blk": float(bd[0].min()),
               "crash": bool(st_c.any()), "crash_steps": int(st_c.sum()), "blocked_frac": float(blocked[:a].mean()),
               "near_any_frac": float(near[:a].any(axis=1).mean())}
        nr, lr = runs(st_c)
        rec.update(crash_runs=nr, crash_longest=lr)
        rec["groups"] = {g: int(hit[:a][:, groups == g].any(axis=1).sum()) for g in ("chassis", "hip", "femur", "tibia")}
        if st_c.any():
            t = int(np.argmax(st_c))
            bodies = [names[b] for b in np.where(hit[t])[0]]
            sp = float(np.linalg.norm(vb[t, :2]))
            cs = float(np.linalg.norm(cmd[t, :2]))
            # approach: d(root dist to blocker)/dt over the 0.5 s before (m/s; negative = closing)
            t0 = max(0, t - 25)
            appr = float((rd[t] - rd[t0]) / max(1, t - t0) / ep["dt"]) if t > 0 else float("nan")
            # body-dist closing rate for the first crash body
            b0 = np.where(hit[t])[0][0]
            bappr = float((bd[t, b0] - bd[t0, b0]) / max(1, t - t0) / ep["dt"]) if t > 0 else float("nan")
            # speed over the 0.5 s before the crash
            sp_pre = float(np.linalg.norm(vb[t0:t + 1, :2], axis=1).mean())
            rec["first"] = {"t": t, "t_s": t * ep["dt"], "seg": int(seg[t]),
                            "hold": hold_labels[int(seg[t])] if 0 <= int(seg[t]) < len(hold_labels) else "prologue",
                            "bodies": bodies, "groups": sorted({group(b) for b in bodies}),
                            "f_max": float(f[t][hit[t]].max()), "dist_from_spawn": float(np.linalg.norm(root[t, :2] - r0)),
                            "root_dist_blk": float(rd[t]), "speed": sp, "speed_pre": sp_pre, "cmd": cmd[t].tolist(),
                            "cmd_speed": cs, "approach_root": appr, "approach_body": bappr,
                            "blocked": bool(blocked[t]), "blocked_any_pre": bool(blocked[t0:t + 1].any())}
        # per crash body-step records
        tt, bb = np.where(hit[:a])
        for t, b in zip(tt, bb):
            nm = names[b]
            if nm == "body":
                z = float(root[t, 2])
                x_, y_ = pts[t, :, 0], pts[t, :, 1]
                tp = float(R.value_at(top, x_, y_, off=-1e9).max())
                fl = float(R.value_at(floor, x_, y_, off=1e9).min())
                on = bool(R.mask_at(blk, x_, y_).any())
            else:
                z = float(bp[t, body_names_all.index(nm), 2])
                tp = float(R.value_at(top, xy[t, b, 0], xy[t, b, 1], off=-1e9))
                fl = float(R.value_at(floor, xy[t, b, 0], xy[t, b, 1], off=1e9))
                on = bool(R.mask_at(blk, xy[t, b, 0], xy[t, b, 1]))
            crash_rec.append((group(nm), float(f[t, b]), float(bd[t, b]), z - tp, z - fl, on, int(seg[t]),
                              float(np.linalg.norm(vb[t, :2])), float(np.linalg.norm(cmd[t, :2])), bool(blocked[t]),
                              ei, int(t)))
        per_ep.append(rec)
    return per_ep, crash_rec, ctrl, names, hold_labels


def summarise(label, per_ep, crash_rec, ctrl, hold_labels):
    live = [r for r in per_ep if not r["dead0"]]
    out = {"n": len(per_ep), "n_live": len(live)}
    out["crash_rate_live"] = float(np.mean([r["crash"] for r in live]))
    out["fall_rate_live"] = float(np.mean([r["fall"] for r in live]))
    out["dead0"] = [{"env": r["env"], "tile": r["tile"], "tile_name": r["tile_name"],
                     "spawn_root_dist_blk": r["spawn_root_dist_blk"], "spawn_body_min_dist_blk": r["spawn_body_min_dist_blk"]}
                    for r in per_ep if r["dead0"]]
    out["tile_kind_counts"] = {}
    for r in live:
        out["tile_kind_counts"].setdefault(r["tile_name"], [0, 0])
        out["tile_kind_counts"][r["tile_name"]][0] += 1
        out["tile_kind_counts"][r["tile_name"]][1] += int(r["crash"])
    # crash rate by group (episode has a crash step of that group)
    out["ep_rate_by_group"] = {g: float(np.mean([r["groups"][g] > 0 for r in live])) for g in
                               ("chassis", "hip", "femur", "tibia")}
    out["ep_rate_excl_tibia"] = float(np.mean([any(r["groups"][g] > 0 for g in ("chassis", "hip", "femur"))
                                               for r in live]))
    out["ep_rate_chassis_only"] = out["ep_rate_by_group"]["chassis"]
    cr = [r for r in live if r["crash"]]
    out["crash_steps_per_crash_ep"] = q([r["crash_steps"] for r in cr])
    out["crash_runs_per_crash_ep"] = q([r["crash_runs"] for r in cr])
    out["crash_longest_run"] = q([r["crash_longest"] for r in cr])
    out["crash_step_frac_of_ep"] = q([r["crash_steps"] / r["n_steps"] for r in cr])
    out["spawn_root_dist_blk"] = q([r["spawn_root_dist_blk"] for r in live])
    out["spawn_body_min_dist_blk"] = q([r["spawn_body_min_dist_blk"] for r in live])
    out["blocked_frac_of_ep"] = q([r["blocked_frac"] for r in live])
    out["near_any_frac_of_ep"] = q([r["near_any_frac"] for r in live])
    fr = [r["first"] for r in cr]
    out["first"] = {k: q([x[k] for x in fr]) for k in ("t_s", "dist_from_spawn", "root_dist_blk", "speed", "speed_pre",
                                                         "cmd_speed", "f_max", "approach_root", "approach_body")}
    hc = {}
    for x in fr:
        hc[x["hold"]] = hc.get(x["hold"], 0) + 1
    out["first_hold_counts"] = hc
    gc = {}
    for x in fr:
        k = "+".join(x["groups"])
        gc[k] = gc.get(k, 0) + 1
    out["first_group_counts"] = gc
    out["first_blocked_frac"] = float(np.mean([x["blocked"] for x in fr])) if fr else None
    out["first_blocked_any_pre_frac"] = float(np.mean([x["blocked_any_pre"] for x in fr])) if fr else None
    out["first_closing_frac"] = float(np.mean([x["approach_root"] < -0.02 for x in fr])) if fr else None
    out["first_stopped_frac"] = float(np.mean([x["speed_pre"] < 0.05 for x in fr])) if fr else None
    out["first_cmd_zero_frac"] = float(np.mean([x["cmd_speed"] < 0.05 for x in fr])) if fr else None
    # body-step records
    if crash_rec:
        a = np.array([(r[1], r[2], r[3], r[4], float(r[5]), r[6], r[7], r[8], float(r[9])) for r in crash_rec])
        g = np.array([r[0] for r in crash_rec])
        out["bodystep_n"] = int(len(g))
        out["bodystep_group_share"] = {k: float((g == k).mean()) for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_force_by_group"] = {k: q(a[g == k, 0], (0.5, 0.9, 0.99)) for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_force_all"] = q(a[:, 0], (0.25, 0.5, 0.75, 0.9, 0.99))
        out["bodystep_on_blocker_cell_share"] = {k: float(a[g == k, 4].mean()) if (g == k).any() else None
                                                 for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_dist_body_blk"] = {k: q(a[g == k, 1], (0.5, 0.9)) for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_z_minus_top"] = {k: q(a[g == k, 2], (0.1, 0.5, 0.9)) for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_z_minus_floor"] = {k: q(a[g == k, 3], (0.1, 0.5, 0.9)) for k in ("chassis", "hip", "femur", "tibia")}
        out["bodystep_above_top_share"] = {k: float((a[g == k, 2] > 0).mean()) if (g == k).any() else None
                                           for k in ("chassis", "hip", "femur", "tibia")}
        hs = {}
        for s in np.unique(a[:, 5]).astype(int):
            hs[hold_labels[s] if 0 <= s < len(hold_labels) else "prologue"] = float((a[:, 5] == s).mean())
        out["bodystep_hold_share"] = hs
        out["bodystep_speed"] = q(a[:, 6], (0.1, 0.5, 0.9))
        out["bodystep_cmd_zero_share"] = float((a[:, 7] < 0.05).mean())
        out["bodystep_blocked_share"] = float(a[:, 8].mean())
        # threshold sensitivity on episodes (any body-step of the ep with force > F)
        ep_f = {}
        for r in crash_rec:
            ep_f.setdefault(r[10], []).append((r[0], r[1]))
        sens = {}
        for F in (50, 100, 200, 300, 500, 1000):
            sens[str(F)] = {"all": float(np.mean([any(fv > F for _g, fv in ep_f.get(rr["env"], [])) for rr in live])),
                            "chassis": float(np.mean([any(fv > F and gg == "chassis" for gg, fv in ep_f.get(rr["env"], []))
                                                      for rr in live])),
                            "excl_tibia": float(np.mean([any(fv > F and gg != "tibia" for gg, fv in ep_f.get(rr["env"], []))
                                                         for rr in live]))}
        out["ep_rate_vs_threshold"] = sens
        # min crash steps per episode needed (episode-level persistence)
        out["ep_rate_ge_k_steps"] = {str(k): float(np.mean([r["crash_steps"] >= k for r in live])) for k in (1, 5, 25, 50, 250)}
    out["ground_control"] = {**ctrl, "far_rate": ctrl["far_hits"] / max(1, ctrl["far_steps"]),
                             "near_rate": ctrl["near_hits"] / max(1, ctrl["near_steps"])}
    # stand hold: crash during the first (stand) hold
    out["ep_rate_crash_in_stand_or_prologue"] = None
    return out


def main():
    res = {"crash_n": CRASH_N, "dead_excluded": sorted(DEAD), "rows": {}}
    for label, st in STAMPS.items():
        per_ep, crash_rec, ctrl, names, hold_labels = analyse(label, st)
        s = summarise(label, per_ep, crash_rec, ctrl, hold_labels)
        # crash steps inside the stand hold / prologue only
        segs_stand = {i for i, h in enumerate(hold_labels) if h == "stand"}
        by_ep = {}
        for r in crash_rec:
            by_ep.setdefault(r[10], set()).add(r[6])
        live = [r for r in per_ep if not r["dead0"]]
        s["ep_rate_crash_in_stand_or_prologue"] = float(np.mean([bool(by_ep.get(r["env"], set()) & (segs_stand | {-1}))
                                                                 for r in live]))
        s["ep_rate_crash_only_in_moving_holds"] = float(np.mean([bool(by_ep.get(r["env"], set()) - (segs_stand | {-1, 5, 6}))
                                                                for r in live]))
        s["hold_labels"] = hold_labels
        s["per_episode"] = per_ep
        res["rows"][label] = s
        print(f"== {label}: crash_live {s['crash_rate_live']:.3f} fall {s['fall_rate_live']:.3f} "
              f"by group {s['ep_rate_by_group']} excl_tibia {s['ep_rate_excl_tibia']:.3f}")
    (DIAG / "blk_crash_diag.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
