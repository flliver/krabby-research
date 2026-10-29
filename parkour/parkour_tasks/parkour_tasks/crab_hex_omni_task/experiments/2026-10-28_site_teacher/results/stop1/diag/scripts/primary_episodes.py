#!/usr/bin/env python3
"""STOP-1 diagnostic P: per-episode anatomy of the two primary rows (trench, ledge_down) and their _flat twins,
pilot (SITE7_pilot) vs T* (SITE6_tstar), env seeds 1-2.  CPU only, read-only on the rows.

Writes ../primary_episodes.json (per-episode records + per-row summaries) and prints the summary tables.

Per episode (raw/episode_XX.npz root_pos_w / foot_pos_w / foot_force_norm / leg_contact_force / root_quat_w,
site_rec/layers.npz kind + level raster through attribution.Raster):
  tile        = the terrain origin nearest the spawn (readout.crossed_of's rule); its tile_d, tile_cross_r
  geometry    = trench width w = 0.15 + 0.30 d, depth 0.10 + 0.35 d (site_terrains.LADDERS); ledge h = 0.05 + 0.30 d
  rim         = trench inner edge 2.4 - w/2; ledge pad edge 1.7 (KRABBY_FIELD_PAD_R / PAD_R_M)
  r(t)        = |root_xy - tile origin|;  r_max, r_end
  hold_end    = schedule hold at the last step (prologue 1.5 s, then hold_s from run_meta / manifest)
  tilt_end    = angle between body z and world z at the last step (crab_failure limit_angle 0.5 rad)
  hip_end     = max hip contact force over the last 3 steps (crab_failure threshold 500 N)
  void        = trench: foot xy on a KIND_TRENCH cell (attribution's void rule); ledge: foot xy on a cell whose
                level < level(root) - 0.05 (attribution's ledge_down rule)
  t_void0     = first step with a void event (any foot); t_void_contact0 = first void event with that foot's
                force > 1 N; t_fall - t_void0
  speed       = |d root_xy / dt| (finite difference, 0.2 s centred moving mean)
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = CAMP / "results" / "stop1" / "diag" / "primary_episodes.json"
WHO = {"pilot": "SITE7_pilot", "tstar": "SITE6_tstar"}
ROWS = ["site_trench__omni", "site_trench__omni_flat", "site_ledge_down__omni", "site_ledge_down__omni_flat"]
DT = 0.02
PROLOGUE_S = 1.5
SMOOTH = 10   # steps (0.2 s)

spec = importlib.util.spec_from_file_location("diag_attribution", str(CAMP / "scripts" / "attribution.py"))
AT = importlib.util.module_from_spec(spec)
sys.modules["diag_attribution"] = AT
spec.loader.exec_module(AT)


def stamp_of(who, row, es):
    d = LR / WHO[who] / row / f"seed{es:03d}"
    st = sorted(p for p in d.iterdir() if p.is_dir())
    if len(st) != 1:
        raise RuntimeError(f"{d}: {len(st)} stamps")
    return st[0]


def tilt(q):
    # q = (w, x, y, z); body z axis in world: third column of R
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zz = 1 - 2 * (x * x + y * y)
    return np.arccos(np.clip(zz, -1, 1))


def smooth(v, k=SMOOTH):
    if len(v) < k:
        return v
    ker = np.ones(k) / k
    return np.convolve(v, ker, mode="same")


def hold_at(t, holds):
    if t < PROLOGUE_S:
        return "prologue"
    acc = PROLOGUE_S
    for lab, hs in holds:
        acc += hs
        if t < acc:
            return lab
    return "end"


def analyse_row(who, row, es):
    st = stamp_of(who, row, es)
    kind = "trench" if "trench" in row else "ledge_down"
    R = AT.Raster.from_dump(st / "site_rec" / "layers.npz")
    with np.load(st / "site_rec" / "layers.npz", allow_pickle=True) as z:
        org = np.asarray(z["terrain_origins"], np.float64).reshape(-1, 3)
        cr = np.asarray(z["tile_cross_r"], np.float64).reshape(-1)
        td = np.asarray(z["tile_d"], np.float64).reshape(-1)
        cl = np.asarray(z["tile_centre_level_m"], np.float64).reshape(-1)
        sdr = [float(v) for v in z["site_d_range"]]
        gdr = [float(v) for v in z["gen_d_range"]]
    rm = json.loads((st / "run_meta.json").read_text())
    sm = json.loads((st / "scenario_metrics.json").read_text())
    term = {int(e["env_index"]): e["termination_reason"] for e in sm["episodes"]}
    labels = rm["hold_labels"]
    # hold seconds from the manifest schedule (stand 8, fwd 8, lat_l 8, diag 8, back 8, turn 12, 12, move_turn 8)
    hs = {"stand": 8.0, "fwd": 8.0, "lat_l": 8.0, "diag": 8.0, "back": 8.0, "turn_l90": 12.0, "turn_r90": 12.0,
          "move_turn": 8.0}
    holds = [(lab, hs[lab]) for lab in labels]
    T_TRENCH = R.K["KIND_TRENCH"]
    hip_cols = [i for i, n in enumerate(rm["leg_link_names"]) if n.endswith("_Hip")]
    eps = []
    for i in range(int(rm["num_envs"])):
        with np.load(st / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            rp = np.asarray(z["root_pos_w"], np.float64)
            fp = np.asarray(z["foot_pos_w"], np.float64)
            ff = np.asarray(z["foot_force_norm"], np.float64)
            lc = np.asarray(z["leg_contact_force"], np.float64)
            q = np.asarray(z["root_quat_w"], np.float64)
            cmd = np.asarray(z["cmd_applied"], np.float64)
            cf = np.asarray(z["crab_failure"], bool)
        n = len(rp)
        k = int(np.argmin(np.linalg.norm(org[:, :2] - rp[0, :2], axis=1)))
        o = org[k, :2]
        d = td[k]
        if kind == "trench":
            w = 0.15 + 0.30 * d
            geom = {"width_m": w, "depth_m": 0.10 + 0.35 * d}
            rim = 2.4 - 0.5 * w
            far = 2.4 + 0.5 * w
        else:
            h = 0.05 + 0.30 * d
            geom = {"drop_m": h, "centre_level_m": float(cl[k])}
            rim = 1.7
            far = 1.7
        xy = rp[:, :2] - o
        r = np.linalg.norm(xy, axis=1)
        # void events per step and foot
        fx, fy = fp[..., 0], fp[..., 1]
        if kind == "trench":
            void = R.kind_at(fx, fy) == T_TRENCH
        else:
            lv_root = R.level_at(rp[:, 0], rp[:, 1])
            void = R.level_at(fx, fy) < (lv_root[:, None] - AT.LEDGE_DROP_M)
        foot_r = np.linalg.norm(fp[..., :2] - o[None, None, :], axis=2)
        vc = void & (ff > 1.0)
        any_void = void.any(axis=1)
        any_vc = vc.any(axis=1)
        t_void0 = float(np.argmax(any_void) * DT) if any_void.any() else None
        t_vc0 = float(np.argmax(any_vc) * DT) if any_vc.any() else None
        # first step the leading foot passes the rim (foot r > rim)
        lead = foot_r.max(axis=1)
        t_lead_rim = float(np.argmax(lead > rim) * DT) if (lead > rim).any() else None
        v = np.zeros(n)
        if n > 2:
            v[1:-1] = np.linalg.norm(rp[2:, :2] - rp[:-2, :2], axis=1) / (2 * DT)
            v[0], v[-1] = v[1], v[-2]
        vs = smooth(v)
        cmd_sp = np.linalg.norm(cmd[:, :2], axis=1)
        t_end = n * DT
        tl = tilt(q)
        rec = {
            "env": i, "n_steps": n, "t_end_s": round(t_end, 3), "term": term.get(i), "crab_failure_last": bool(cf[-1]),
            "hold_end": hold_at((n - 1) * DT, holds), "tile": k, "tile_d": d, "cross_r": cr[k], **geom,
            "rim_r": rim, "far_r": far,
            "r_max": float(r.max()), "r_end": float(r[-1]), "r_max_minus_cross": float(r.max() - cr[k]),
            "crossed": bool(r.max() >= cr[k] - 1e-9),
            "root_beyond_far_rim": bool(r.max() > far),
            "lead_foot_r_max": float(lead.max()),
            "tilt_end_rad": float(tl[-1]), "tilt_max_rad": float(tl.max()),
            "hip_end_N": float(lc[-3:, hip_cols].max()) if n >= 1 else None,
            "root_z_drop_m": float(rp[0, 2] - rp[-1, 2]),
            "t_void0_s": t_void0, "t_void_contact0_s": t_vc0, "t_lead_rim_s": t_lead_rim,
            "fall_after_void0_s": (t_end - t_void0) if t_void0 is not None else None,
            "fall_after_void_contact0_s": (t_end - t_vc0) if t_vc0 is not None else None,
            "void_steps_last1s": int(any_void[-50:].sum()), "void_contact_steps_last1s": int(any_vc[-50:].sum()),
            "void_contact_steps_total": int(any_vc.sum()),
            "speed_fwd_hold_mean": float(v[int((PROLOGUE_S + 8.0) / DT) + 50: min(n, int((PROLOGUE_S + 16.0) / DT))].mean())
            if n > int((PROLOGUE_S + 8.0) / DT) + 60 else None,
            "speed_last1s_before_lead_rim": float(v[max(0, int(t_lead_rim / DT) - 50): int(t_lead_rim / DT)].mean())
            if t_lead_rim is not None and t_lead_rim > 1.0 else None,
            "speed_1s_after_lead_rim": float(v[int(t_lead_rim / DT): int(t_lead_rim / DT) + 50].mean())
            if t_lead_rim is not None else None,
            "speed_last1s": float(v[-50:].mean()),
            "speed_min_after_lead_rim": float(vs[int(t_lead_rim / DT):].min()) if t_lead_rim is not None else None,
            "cmd_speed_last": float(cmd_sp[-1]),
            "root_theta_end": float(math.atan2(xy[-1, 1], xy[-1, 0])),
            "_r": r.astype(np.float32), "_v": v.astype(np.float32), "_lead": lead.astype(np.float32),
            "_rp": rp.astype(np.float32),
        }
        eps.append(rec)
    return {"stamp": str(st), "kind": kind, "site_d_range": sdr, "gen_d_range": gdr, "episodes": eps}


def summarise(res):
    E = res["episodes"]

    def q(key, qs=(0.1, 0.5, 0.9)):
        a = np.array([e[key] for e in E if e[key] is not None], float)
        if not len(a):
            return None
        return {"n": int(len(a)), "mean": float(a.mean()), **{f"p{int(x * 100)}": float(np.quantile(a, x)) for x in qs},
                "min": float(a.min()), "max": float(a.max())}

    out = {"n": len(E),
           "term": {t: sum(e["term"] == t for e in E) for t in sorted({e["term"] for e in E})},
           "hold_end": {h: sum(e["hold_end"] == h for e in E) for h in sorted({e["hold_end"] for e in E})},
           "crossed": sum(e["crossed"] for e in E),
           "root_beyond_far_rim": sum(e["root_beyond_far_rim"] for e in E),
           "tilt_end_gt_0.5": sum(e["tilt_end_rad"] > 0.5 for e in E),
           "hip_end_gt_500": sum(e["hip_end_N"] > 500 for e in E),
           "any_void_event": sum(e["t_void0_s"] is not None for e in E),
           "any_void_contact": sum(e["t_void_contact0_s"] is not None for e in E),
           "void_contact_in_last1s": sum(e["void_contact_steps_last1s"] > 0 for e in E),
           }
    for k in ("tile_d", "cross_r", "rim_r", "width_m", "depth_m", "drop_m", "t_end_s", "r_max", "r_end",
              "r_max_minus_cross", "lead_foot_r_max", "tilt_end_rad", "hip_end_N", "root_z_drop_m", "t_void0_s",
              "t_void_contact0_s", "t_lead_rim_s", "fall_after_void0_s", "fall_after_void_contact0_s",
              "speed_fwd_hold_mean", "speed_last1s_before_lead_rim", "speed_1s_after_lead_rim", "speed_last1s",
              "speed_min_after_lead_rim"):
        if k in E[0]:
            out[k] = q(k)
    # speed vs root distance to the rim (r - rim), bins of 0.1 m, over steps with commanded speed (fwd hold)
    bins = np.round(np.arange(-2.0, 1.01, 0.1), 2)
    sp = {}
    for e in E:
        r, v = e["_r"].astype(float), e["_v"].astype(float)
        t = np.arange(len(r)) * DT
        m = (t >= PROLOGUE_S + 8.0 + 1.0)                # fwd hold onward, after 1 s of acceleration
        dist = r - e["rim_r"]
        b = np.digitize(dist[m], bins)
        for bi, vv in zip(b, v[m]):
            sp.setdefault(int(bi), []).append(vv)
    out["speed_vs_root_minus_rim"] = {f"{bins[bi - 1]:+.1f}..{bins[bi - 1] + 0.1:+.1f}" if 0 < bi < len(bins) else str(bi):
                                      {"n_steps": len(vv), "mean": float(np.mean(vv)), "p50": float(np.median(vv))}
                                      for bi, vv in sorted(sp.items()) if len(vv) >= 20}
    return out


def strip(res):
    return {**{k: v for k, v in res.items() if k != "episodes"},
            "episodes": [{k: v for k, v in e.items() if not k.startswith("_")} for e in res["episodes"]]}


def twin_compare(a, b):
    """Normal row a vs its _flat twin b, same teacher and env seed: per env, n_steps equal? max |root diff|?"""
    same_n = 0
    maxd = []
    first_div = []
    for ea, eb in zip(a["episodes"], b["episodes"]):
        assert ea["env"] == eb["env"]
        same_n += ea["n_steps"] == eb["n_steps"]
        m = min(ea["n_steps"], eb["n_steps"])
        d = np.linalg.norm(ea["_rp"][:m].astype(float) - eb["_rp"][:m].astype(float), axis=1)
        maxd.append(float(d.max()))
        idx = np.nonzero(d > 1e-3)[0]
        first_div.append(float(idx[0] * DT) if len(idx) else None)
    md = np.array(maxd)
    fd = [x for x in first_div if x is not None]
    return {"n": len(maxd), "same_n_steps": int(same_n), "bitwise_root_equal": int((md == 0).sum()),
            "max_root_diff_m": {"p50": float(np.median(md)), "max": float(md.max())},
            "diverged_gt_1mm": len(fd), "first_divergence_s": {"p50": float(np.median(fd)) if fd else None,
                                                             "min": float(min(fd)) if fd else None},
            "n_steps_diff_s": {"mean": float(np.mean([(ea["n_steps"] - eb["n_steps"]) * DT for ea, eb in
                                                      zip(a["episodes"], b["episodes"])])),
                               "mean_abs": float(np.mean([abs(ea["n_steps"] - eb["n_steps"]) * DT for ea, eb in
                                                          zip(a["episodes"], b["episodes"])]))}}


def paired(a, b):
    """pilot (a) vs T* (b), same row and env seed: pairing on env_index (tile and spawn equal?) and differences."""
    same_tile = sum(ea["tile"] == eb["tile"] and abs(ea["tile_d"] - eb["tile_d"]) < 1e-9
                    for ea, eb in zip(a["episodes"], b["episodes"]))
    dt_end = np.array([ea["t_end_s"] - eb["t_end_s"] for ea, eb in zip(a["episodes"], b["episodes"])])
    drmax = np.array([ea["r_max"] - eb["r_max"] for ea, eb in zip(a["episodes"], b["episodes"])])
    dvf = np.array([(ea["speed_fwd_hold_mean"] or np.nan) - (eb["speed_fwd_hold_mean"] or np.nan)
                    for ea, eb in zip(a["episodes"], b["episodes"])])
    dvr = np.array([(ea["speed_last1s_before_lead_rim"] if ea["speed_last1s_before_lead_rim"] is not None else np.nan)
                    - (eb["speed_last1s_before_lead_rim"] if eb["speed_last1s_before_lead_rim"] is not None else np.nan)
                    for ea, eb in zip(a["episodes"], b["episodes"])])
    dfv = np.array([(ea["fall_after_void_contact0_s"] if ea["fall_after_void_contact0_s"] is not None else np.nan)
                    - (eb["fall_after_void_contact0_s"] if eb["fall_after_void_contact0_s"] is not None else np.nan)
                    for ea, eb in zip(a["episodes"], b["episodes"])])

    def st(x):
        x = x[np.isfinite(x)]
        if not len(x):
            return None
        return {"n": int(len(x)), "mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None,
                "p50": float(np.median(x)), "pos_frac": float((x > 0).mean())}

    return {"same_tile_and_d": int(same_tile), "t_end_diff_s": st(dt_end), "r_max_diff_m": st(drmax),
            "speed_fwd_hold_diff": st(dvf), "speed_before_rim_diff": st(dvr),
            "fall_after_void_contact_diff_s": st(dfv)}


def main():
    full = {}
    raw = {}
    for who in WHO:
        for row in ROWS:
            for es in (1, 2):
                key = f"{who}|{row}|es{es}"
                res = analyse_row(who, row, es)
                raw[key] = res
                full[key] = {"summary": summarise(res), **strip(res)}
                print("done", key, flush=True)
    twins = {}
    for who in WHO:
        for base in ("site_trench__omni", "site_ledge_down__omni"):
            for es in (1, 2):
                twins[f"{who}|{base}|es{es}"] = twin_compare(raw[f"{who}|{base}|es{es}"],
                                                             raw[f"{who}|{base}_flat|es{es}"])
    pairs = {}
    for row in ROWS:
        for es in (1, 2):
            pairs[f"{row}|es{es}"] = paired(raw[f"pilot|{row}|es{es}"], raw[f"tstar|{row}|es{es}"])
    OUT.write_text(json.dumps({"rows": full, "twins": twins, "pilot_vs_tstar": pairs}, indent=1, default=float))
    for key, v in full.items():
        s = v["summary"]
        print("\n==", key)
        for k2, v2 in s.items():
            if k2 != "speed_vs_root_minus_rim":
                print("  ", k2, json.dumps(v2, default=float)[:300])
    print("\n== twins")
    for k, v in twins.items():
        print(k, json.dumps(v))
    print("\n== pilot vs T*")
    for k, v in pairs.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
