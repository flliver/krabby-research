"""Probe C (1a): replay the CURRENT site promotion rule and the candidates on every per-episode eval record of T*
(SITE6_tstar) and the step-7 pilot (SITE7_pilot). CPU only, read-only on the rows.

Per episode (raw/episode_XX.npz, trimmed to scenario_metrics n_steps, as attribution.load_episodes):
  tile      nearest terrain origin to the spawn (readout.crossed_of's rule); R = tile_cross_r, d = tile_d, kind =
            tile_kind (site_raster.SITE_KINDS), class = SITE_KIND_POLICY
  failed    attribution.is_fall (termination_reason not schedule_complete / timeout / running); cross-checked
            against any(crab_failure)
  crossed   max_t |root_xy - origin| >= R  (training rule site_task_math.crossed)
  ratio     the TRAINING ratio: sum clamp(v_b . c_hat, 0) dt / sum |cmd_xy| dt over the episode, c_hat from
            cmd_applied (= vel_command_b), v_b = root_lin_vel_b (omni_parkour_event.py:413-419); active = cmd >= 1 m
  crash     attribution.crash_attribution(..., crash_n = 50) (gate e's frozen value), blocker tiles only
  ghost     the commanded velocity rotated to world by the root yaw and integrated from the spawn: causal r_max
            (what a training accumulator could know at episode end)
Rules (up, down):
  CUR   site_task_math.promotion_site (the product function, path-loaded), up 0.7 / down 0.4 / min_cmd 1.0
  B3    CROSS + VOID: up as CUR; down = failed & ~crossed & ghost_rmax >= R (episodes whose command never reached
        the crossing radius hold). BLOCKER / LEGACY as CUR.
  B3h   as B3 but the reach test uses the hazard's inner radius r_haz (a fall votes only if the command had taken the
        robot to the hazard)
  B3loc as B3 but a fall votes only if the root ended within L_REACH = 1.2 m of the hazard's inner radius
        (r_fall >= r_haz - 1.2): a hazard-localised fall
  F19   omni_exposure.promotion_mask (KRABBY_SITE_PROMOTE=0): up = active & ratio > 0.7; down = active & ratio < 0.4
INDICATIVE ONLY: the eval schedules (scenarios_site.yaml, 80 s, fixed holds, d_site 0.6-1) are not the training
pool (40 s, random 10-s segments, d_site = level/9). Writes ../promo_replay.json.

PRODUCT MODE (PLAN_rev1 C4; ``--product [--out PATH]``): every rule above, plus ``LOC`` -- the PRODUCT rule,
``site_task_math.promotion_site_rule("loc", ...)`` (B2 for the blocker kinds, B3loc for CROSS / VOID, today's row for
LEGACY) on the same per-episode records, ``r_end`` = the root's last distance from the tile centre and ``r_haz`` =
``site_task_math.hazard_inner_radius(kind, R)`` (checked equal to :func:`r_haz`). Writes ../promo_replay_product.json
with a C4 block: LOC drift on trench / ledge_down / pits (T* and pilot; line <= -0.99), on T*'s chests / walls (line >
0), and |LOC - B3loc| on the CROSS / VOID kinds (exactly 0 expected; C4's +-0.01). The default run is unchanged.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[2]
sys.path.insert(0, str(CAMP / "scripts"))
import attribution as AT  # noqa: E402

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = HERE.parent / "promo_replay.json"
stm = AT.site_task_math()
sr = AT.site_raster()
UP, DOWN, MIN_CMD, CRASH_N = 0.7, 0.4, 1.0, 50.0
L_REACH = 1.2   # root-to-toe reach margin (spawn feet at 0.98-1.06 m, diag curriculum_spawn_feet.json)
CLS_NAME = {0: "LEGACY", 1: "CROSS", 2: "VOID", 3: "BLOCKER"}


def r_haz(kind: str, d: float, R: float) -> float:
    """Inner radius of the kind's hazard (site_terrains.py radii; trench / straddle from R)."""
    if kind == "trench":
        w = R - 0.5 - 2.4                     # R = 2.4 + w/2 + 0.5
        return 2.4 - w
    if kind == "straddle":
        w = R - 0.5 - 2.6
        return 2.6 - w
    return {"pits": 2.0, "rubble": 2.0, "ramps": 2.0, "ledge_down": 1.7, "ledge_up": 1.7, "terraces": 1.7,
            "snags": 2.2 - 0.08}.get(kind, math.nan)


def pick_stamps(arm: str, scen: str) -> list[Path]:
    out = []
    for sd in sorted(glob.glob(str(ROWS / arm / scen / "seed*"))):
        st = [Path(p) for p in sorted(glob.glob(sd + "/*/")) if (Path(p) / "scenario_metrics.json").exists()]
        if st:
            out.append(st[-1])
    return out


def episode_records(stamp: Path) -> list[dict]:
    lay = np.load(stamp / "site_rec" / "layers.npz", allow_pickle=True)
    org = np.asarray(lay["terrain_origins"], np.float64)
    nr, nc = org.shape[:2]
    org2 = org.reshape(-1, 3)[:, :2]
    cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
    td = np.asarray(lay["tile_d"], np.float64).reshape(-1)
    tk = np.asarray(lay["tile_kind"]).reshape(-1)
    eps = AT.load_episodes(stamp)
    crash_per = None
    blk_any = any(sr.SITE_KIND_POLICY[int(k)] == 3 for k in tk if int(k) >= 0)
    if blk_any:
        R = AT.Raster.from_dump(stamp / "site_rec" / "layers.npz")
        AT.attach_crash(eps, AT.load_crash(stamp / "site_rec"))
        crash_per = AT.crash_attribution(eps, R, CRASH_N)["per_episode"]
    recs = []
    for ep in eps:
        ei, n = ep["env_index"], ep["n_steps"]
        if n <= 1:                                     # reset-frame deaths (gate e drops them too)
            continue
        with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
            cmd = z["cmd_applied"][:n, :2].astype(np.float64)
            vb = z["root_lin_vel_b"][:n, :2].astype(np.float64)
            cf = z["crab_failure"][:n].astype(bool)
            quat = z["root_quat_w"][:n]
            dt = float(z["dt"])
        xy = ep["root_pos_w"][:, :2].astype(np.float64)
        k = int(np.argmin(np.linalg.norm(org2 - xy[0], axis=1)))
        o = org2[k]
        r = np.linalg.norm(xy - o, axis=1)
        cn = np.linalg.norm(cmd, axis=1)
        chat = cmd / (cn[:, None] + 1e-6)
        track = float((np.clip((vb * chat).sum(1), 0, None) * dt).sum())
        cmd_d = float((cn * dt).sum())
        yaw = AT.quat_yaw(quat)
        cw = np.stack([np.cos(yaw) * cmd[:, 0] - np.sin(yaw) * cmd[:, 1],
                       np.sin(yaw) * cmd[:, 0] + np.cos(yaw) * cmd[:, 1]], 1)
        ghost = np.cumsum(cw * dt, axis=0)
        kind_i = int(tk[k])
        kind = sr.SITE_KINDS[kind_i] if kind_i >= 0 else "?"
        fell = AT.is_fall(ep)
        recs.append({
            "env": ei, "n": n, "t_s": n * dt, "kind": kind, "cls": int(sr.SITE_KIND_POLICY[kind_i]) if kind_i >= 0 else 0,
            "R": float(cr[k]), "d": float(td[k]), "row": int(k // nc),
            "failed": bool(fell), "crab_failure_any": bool(cf.any()),
            "r_max": float(r.max()), "r_fall": float(r[-1]) if fell else None, "r_end": float(r[-1]),
            "track": track, "cmd": cmd_d, "ratio": track / max(cmd_d, 1e-6),
            "ghost_rmax": float(np.linalg.norm(ghost, axis=1).max()),
            "crash": bool(crash_per[ei]["crash"]) if crash_per is not None else False,
        })
    return recs


def rules(recs: list[dict]) -> dict:
    t = lambda key, dt=torch.float64: torch.as_tensor([r[key] for r in recs], dtype=dt)  # noqa: E731
    track, cmd = t("track"), t("cmd")
    failed, crash = t("failed", torch.bool), t("crash", torch.bool)
    R = torch.as_tensor([r["R"] for r in recs], dtype=torch.float64)
    crossed = stm.crossed(t("r_max"), R)
    pc = t("cls", torch.long)
    up_c, dn_c = stm.promotion_site(track, cmd, failed, crossed, crash, pc, UP, DOWN, MIN_CMD)
    active = cmd >= MIN_CMD
    ratio = track / torch.clamp(cmd, min=1e-6)
    ghost = t("ghost_rmax")
    rh = torch.as_tensor([r_haz(r["kind"], r["d"], r["R"]) for r in recs], dtype=torch.float64)
    is_cv = (pc == 1) | (pc == 2)
    track_up = active & (ratio > UP) & ~failed
    up_b3 = torch.where(is_cv, track_up & crossed, up_c)
    dn_b3 = torch.where(is_cv, failed & ~crossed & (ghost >= R), dn_c)
    dn_b3h = torch.where(is_cv, failed & ~crossed & (ghost >= rh), dn_c)
    # B3loc: a fall votes only if the root was within L_REACH of the hazard's inner radius when it ended
    rf = torch.as_tensor([r["r_fall"] if r["r_fall"] is not None else -1.0 for r in recs], dtype=torch.float64)
    dn_b3loc = torch.where(is_cv, failed & ~crossed & (rf >= rh - L_REACH), dn_c)
    up_f, dn_f = active & (ratio > UP), active & (ratio < DOWN)
    table = {"CUR": (up_c, dn_c), "B3": (up_b3, dn_b3), "B3h": (up_b3, dn_b3h), "B3loc": (up_b3, dn_b3loc),
             "F19": (up_f, dn_f)}
    if PRODUCT:
        # the PRODUCT rule loc: r_haz through site_task_math (checked against this probe's r_haz), r_end every episode
        rh_p = torch.as_tensor([float(stm.hazard_inner_radius(r["kind"], r["R"])) for r in recs], dtype=torch.float64)
        same = (rh_p == rh) | (torch.isnan(rh_p) & torch.isnan(rh))
        if not bool(same.all()):
            raise AssertionError(f"hazard_inner_radius != r_haz on {int((~same).sum())} episodes")
        table["LOC"] = stm.promotion_site_rule("loc", track, cmd, failed, crossed, crash, pc, t("r_end"), rh_p, UP, DOWN,
                                               MIN_CMD)
    out = {}
    for name, (u, d) in table.items():
        u, d = u.numpy().astype(float), d.numpy().astype(float)
        n = len(u)
        diff = u - d
        out[name] = {"p_up": float(u.mean()), "p_down": float(d.mean()), "drift": float(diff.mean()),
                     "drift_se": float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
                     "vote_frac": float((u + d).mean()),
                     "up_share": float(u.sum() / (u.sum() + d.sum())) if (u.sum() + d.sum()) > 0 else None}
    out["facts"] = {
        "n": len(recs), "failed": float(failed.double().mean()), "crossed": float(crossed.double().mean()),
        "crossed_and_failed": float((crossed & failed).double().mean()),
        "crossed_not_failed": float((crossed & ~failed).double().mean()),
        "failed_not_crossed": float((failed & ~crossed).double().mean()),
        "ratio_p50": float(ratio.median()), "ratio_gt_0.7": float((ratio > UP).double().mean()),
        "ratio_lt_0.4": float((ratio < DOWN).double().mean()), "active": float(active.double().mean()),
        "ghost_reach_R": float((ghost >= R).double().mean()), "ghost_reach_rhaz": float((ghost >= rh).double().mean()),
        "crash": float(crash.double().mean()),
        "fall_check_mismatch": int(sum(r["failed"] != r["crab_failure_any"] for r in recs)),
        "d_range": [float(min(r["d"] for r in recs)), float(max(r["d"] for r in recs))],
        "R_range": [float(np.nanmin([r["R"] for r in recs])), float(np.nanmax([r["R"] for r in recs]))],
        "classes": sorted({CLS_NAME[r["cls"]] for r in recs}),
    }
    return out


#: PRODUCT MODE (module docstring): set by ``--product``
PRODUCT = False
#: C4's kinds: the drift lines on the CROSS / VOID primaries and pits, and the blocker kinds
C4_LOC_KINDS = ("trench", "ledge_down", "pits")
C4_BLOCKER_KINDS = ("chests", "walls")


def c4_block(res: dict) -> dict:
    """PLAN_rev1 C4's read on the product replay: LOC drift per arm on trench / ledge_down / pits (line <= -0.99), on
    T*'s blocker kinds (line > 0), and the largest |LOC - B3loc| drift / up / down difference on CROSS / VOID kinds
    (exact agreement expected; C4 allows +-0.01). F* is fstar_rules.py --product's."""
    out = {"loc_drift": {}, "blocker_drift_tstar": {}, "loc_vs_b3loc_max_abs": 0.0, "lines": {
        "loc_drift_max": -0.99, "blocker_drift_min_exclusive": 0.0, "vs_probe_c_tol": 0.01}}
    for key, v in res.items():
        arm = key.split("/")[0]
        for kind, r in v["kinds"].items():
            if "LOC" not in r:
                continue
            if kind in C4_LOC_KINDS:
                out["loc_drift"].setdefault(kind, {}).setdefault(arm, []).append(
                    {"row": key, "drift": r["LOC"]["drift"], "pass": r["LOC"]["drift"] <= -0.99 + 1e-12})
            if kind in C4_BLOCKER_KINDS and arm == "SITE6_tstar":
                f = r["facts"]["failed"]
                out["blocker_drift_tstar"].setdefault(kind, []).append(
                    {"row": key, "drift": r["LOC"]["drift"], "one_minus_2F": 1.0 - 2.0 * f,
                     "pass": r["LOC"]["drift"] > 0.0})
            if set(r["facts"]["classes"]) <= {"CROSS", "VOID"}:
                for q in ("drift", "p_up", "p_down"):
                    out["loc_vs_b3loc_max_abs"] = max(out["loc_vs_b3loc_max_abs"], abs(r["LOC"][q] - r["B3loc"][q]))
    oks = [x["pass"] for d in out["loc_drift"].values() for a in d.values() for x in a] + \
          [x["pass"] for a in out["blocker_drift_tstar"].values() for x in a]
    out["pass"] = bool(oks) and all(oks) and out["loc_vs_b3loc_max_abs"] <= 0.01
    return out


def main():
    global PRODUCT
    out_path = OUT
    if "--product" in sys.argv[1:]:
        PRODUCT = True
        args = sys.argv[1:]
        out_path = Path(args[args.index("--out") + 1]) if "--out" in args else HERE.parent / "promo_replay_product.json"
    res = {}
    for arm in ("SITE6_tstar", "SITE7_pilot"):
        for sd in sorted(glob.glob(str(ROWS / arm / "*"))):
            scen = Path(sd).name
            stamps = pick_stamps(arm, scen)
            if not stamps:
                continue
            recs = []
            for st in stamps:
                try:
                    recs += [dict(r, stamp=str(st)) for r in episode_records(st)]
                except Exception as exc:  # noqa: BLE001
                    print("SKIP", st, type(exc).__name__, exc)
            if not recs:
                continue
            by_kind = {}
            for r in recs:
                by_kind.setdefault(r["kind"], []).append(r)
            res[f"{arm}/{scen}"] = {"stamps": [str(s) for s in stamps],
                                    "kinds": {k: rules(v) for k, v in sorted(by_kind.items())}}
            for k, v in res[f"{arm}/{scen}"]["kinds"].items():
                print(f"{arm:12s} {scen:28s} {k:12s} n={v['facts']['n']:3d} F={v['facts']['failed']:.2f} "
                      f"X={v['facts']['crossed']:.2f} " +
                      " ".join(f"{nm}={v[nm]['drift']:+.2f}" for nm in ("CUR", "B3", "B3h", "B3loc", "F19")
                               + (("LOC",) if PRODUCT else ())))
    if PRODUCT:
        c4 = c4_block(res)
        res = {"mode": "product", "c4": c4, "rows": res}
        print("PROMO_REPLAY_PRODUCT C4", "PASS" if c4["pass"] else "FAIL", json.dumps(
            {"loc_vs_b3loc_max_abs": c4["loc_vs_b3loc_max_abs"]}))
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
