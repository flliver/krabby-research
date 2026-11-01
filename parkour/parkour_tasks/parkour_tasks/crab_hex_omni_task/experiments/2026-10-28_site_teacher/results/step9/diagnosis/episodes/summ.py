#!/usr/bin/env python3
"""Summaries of ep_read.py output: python summ.py episodes_X.json [out.json]"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

src = Path(sys.argv[1])
res = json.loads(src.read_text())
OUTJ = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem.replace("episodes", "summary") + ".json")


def vals(E, k):
    return np.array([e[k] for e in E if e.get(k) is not None], float)


def q(E, k):
    a = vals(E, k)
    if not len(a):
        return None
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "p10": round(float(np.quantile(a, .1)), 4),
            "p50": round(float(np.median(a)), 4), "p90": round(float(np.quantile(a, .9)), 4)}


def share(E, f):
    E2 = [e for e in E if f(e) is not None]
    if not E2:
        return None
    return {"n": len(E2), "k": int(sum(bool(f(e)) for e in E2)), "share": round(sum(bool(f(e)) for e in E2) / len(E2), 4)}


def live(E):
    return [e for e in E if not e.get("step0_dead")]


def succ(e):
    return bool(e["completed"] and e.get("crossed", False))


def hazard_summary(E, kind):
    E = live(E)
    F = [e for e in E if e["fall"]]
    s = {"n": len(E), "completed": share(E, lambda e: e["completed"]), "crossed": share(E, lambda e: e.get("crossed")),
         "success": share(E, succ), "falls": len(F),
         "t_end_falls": q(F, "t_end"), "hold_end_falls": dict(Counter(e["hold_end"] for e in F)),
         "foot_reached_hazard": share(E, lambda e: e.get("reached_hazard")),
         "lead_foot_past_rim": share(E, lambda e: e.get("t_lead_rim") is not None),
         "root_past_rim": share(E, lambda e: e.get("t_root_rim") is not None),
         "hold_at_lead_rim": dict(Counter(e.get("hold_at_lead_rim") for e in E)),
         "t_lead_rim": q(E, "t_lead_rim"), "t_root_rim": q(E, "t_root_rim"),
         "t_root_rim_minus_lead_rim": q(E, "t_root_rim_minus_lead_rim"),
         "fwd_speed": q(E, "fwd_speed"), "fwd_cmd": q(E, "fwd_cmd"), "fwd_vx_b": q(E, "fwd_vx_b"),
         "speed_1s_before_rim": q(E, "speed_1s_before_rim"), "rad_speed_1s_before_rim": q(E, "rad_speed_1s_before_rim"),
         "speed_1s_after_rim": q(E, "speed_1s_after_rim"), "speed_min_after_rim": q(E, "speed_min_after_rim"),
         "stop_near_rim_ge0p5s": share(E, lambda e: (e["stop_near_rim_s"] >= 0.5) if e.get("stop_near_rim_s") is not None else None),
         "t_loaded0": q(E, "t_loaded0"), "fall_after_loaded0": q(F, "fall_after_loaded0"),
         "fall_after_event0": q(F, "fall_after_event0"), "fall_after_lead_rim": q(F, "t_end_minus_lead_rim"),
         "fw_first_event_lead_s": q(F, "fw_first_event_lead_s"),
         "falls_event_in_fw": share(F, lambda e: e.get("ev_in_fall_window")),
         "falls_loaded_hazard_foot_in_fw": share(F, lambda e: e.get("loaded_in_fall_window")),
         "falls_chassis_fxy_gt50_fw": share(F, lambda e: e.get("chassis_fxy_gt50_fw")),
         "falls_link_gt50_fw": share(F, lambda e: e.get("link_gt50_fw")),
         "falls_hip_end3_gt500": share(F, lambda e: e["hip_end3"] > 500 if "hip_end3" in e else None),
         "falls_tilt_end": q(F, "tilt_end"), "falls_tip_cos_radial": q(F, "tip_cos_radial"),
         "falls_tip_outward": share(F, lambda e: (e["tip_cos_radial"] > 0.5) if "tip_cos_radial" in e else None),
         "falls_tip_cos_motion": q(F, "tip_cos_motion"),
         "falls_r_end_minus_rim": q([dict(x=e["r_end"] - e["rim"]) for e in F if e.get("rim") is not None], "x"),
         "falls_foot_hz_dist_min_end": q(F, "foot_hz_dist_min_end"),
         "falls_root_z_drop_end": q(F, "root_z_drop_end"),
         "tilt_max_cross3s": q(E, "tilt_max_cross3s"), "zdrop_cross3s": q(E, "zdrop_cross3s"),
         "feet_loaded_cross3s": q(E, "feet_loaded_cross3s"), "loaded_steps_cross3s": q(E, "loaded_steps_cross3s"),
         "time_lead_over_rim_s": q(E, "time_lead_over_rim_s"),
         "r_max": q(E, "r_max"), "tile_d": q(E, "tile_d"),
         "loaded_steps_pre_fw": q(E, "loaded_steps_pre_fw"),
         "any_loaded_pre_fw": share(E, lambda e: e.get("loaded_steps_pre_fw", 0) > 0),
         "event_steps_pre_fw": q(E, "event_steps_pre_fw"),
         "foot_loaded_beyond_far_rim": share(E, lambda e: (e.get("t_foot_far_loaded") is not None) if kind == "trench" else None),
         "n_feet_far_loaded": q(E, "n_feet_far_loaded"),
         "falls_foot_loaded_beyond_far_rim": share(F, lambda e: (e.get("t_foot_far_loaded") is not None) if kind == "trench" else None)}
    for g in ("width", "depth", "drop", "riser"):
        if any(g in e for e in E):
            s[g] = q(E, g)
    # success-only / completed-only crossing anatomy
    S = [e for e in E if succ(e)]
    if S:
        s["succ_tilt_max_cross3s"] = q(S, "tilt_max_cross3s")
        s["succ_speed_1s_before_rim"] = q(S, "speed_1s_before_rim")
        s["succ_feet_loaded_cross3s"] = q(S, "feet_loaded_cross3s")
        s["succ_hold_at_lead_rim"] = dict(Counter(e.get("hold_at_lead_rim") for e in S))
        s["succ_t_root_rim_minus_lead_rim"] = q(S, "t_root_rim_minus_lead_rim")
        s["succ_stop_near_rim_ge0p5s"] = share(S, lambda e: (e["stop_near_rim_s"] >= 0.5) if e.get("stop_near_rim_s") is not None else None)
    if kind == "terraces":
        for var in ("down", "up"):
            V = [e for e in E if e.get("variant") == var]
            FV = [e for e in V if e["fall"]]
            s[f"variant_{var}"] = {"n": len(V), "completed": share(V, lambda e: e["completed"]),
                                   "success": share(V, succ), "t_end_falls": q(FV, "t_end"),
                                   "hold_end_falls": dict(Counter(e["hold_end"] for e in FV)),
                                   "falls_event_in_fw": share(FV, lambda e: e.get("ev_in_fall_window")),
                                   "falls_r_end": q(FV, "r_end"),
                                   "falls_riser_nearest": dict(Counter(min((1.7, 2.3, 2.9, 3.5), key=lambda rr: abs(rr - e["r_end"])) for e in FV)),
                                   "falls_tilt_end": q(FV, "tilt_end"), "falls_tip_cos_radial": q(FV, "tip_cos_radial"),
                                   "falls_link_gt50_fw": share(FV, lambda e: e.get("link_gt50_fw")),
                                   "fwd_speed": q(V, "fwd_speed"), "speed_1s_before_rim": q(V, "speed_1s_before_rim"),
                                   "fall_after_lead_rim": q(FV, "t_end_minus_lead_rim"),
                                   "fall_after_loaded0": q(FV, "fall_after_loaded0")}
    return s


def d_bins(E, edges):
    E = live(E)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        B = [e for e in E if lo <= e["tile_d"] < hi + (1e-9 if hi == edges[-1] else 0)]
        F = [e for e in B if e["fall"]]
        out[f"{lo:.2f}-{hi:.2f}"] = {"n": len(B), "success": share(B, succ), "completed": share(B, lambda e: e["completed"]),
                                     "t_end_falls_p50": (q(F, "t_end") or {}).get("p50"),
                                     "fall_after_loaded0_p50": (q(F, "fall_after_loaded0") or {}).get("p50"),
                                     "r_max_p50": (q(B, "r_max") or {}).get("p50"),
                                     "root_past_rim": share(B, lambda e: e.get("t_root_rim") is not None)}
    return out


def blockers_summary(E):
    E = live(E)
    F = [e for e in E if e["fall"]]
    C = [e for e in E if e.get("crash")]
    s = {"n": len(E), "completed": share(E, lambda e: e["completed"]), "falls": len(F),
         "crash": share(E, lambda e: e.get("crash")),
         "crash_by_tile_kind": {str(tk): share([e for e in E if e["tile_kind"] == tk], lambda e: e.get("crash"))
                                for tk in sorted({e["tile_kind"] for e in E})},
         "fall_by_tile_kind": {str(tk): share([e for e in E if e["tile_kind"] == tk], lambda e: e["fall"])
                               for tk in sorted({e["tile_kind"] for e in E})},
         "t_crash0": q(C, "t_crash0"), "hold_crash0": dict(Counter(e["hold_crash0"] for e in C)),
         "crash_steps": q(C, "crash_steps"), "n_crash_holds": q(C, "n_crash_holds"),
         "crash_fmax": q(C, "crash_fmax"),
         "crash_first_bodies_group": dict(Counter(
             ("chassis" if "body" in e["crash_first_bodies"] else "") + ("+" if "body" in e["crash_first_bodies"] and len(e["crash_first_bodies"]) > 1 else "") +
             ("legs" if any(b != "body" for b in e["crash_first_bodies"]) else "") for e in C)),
         "crash_body_steps_share": {g: round(float(np.mean([e["crash_body_steps"][g] > 0 for e in C])), 3)
                                    for g in ("chassis", "hip", "femur", "tibia")} if C else None,
         "crash_body_steps_sum": {g: int(sum(e["crash_body_steps"][g] for e in C)) for g in ("chassis", "hip", "femur", "tibia")} if C else None,
         "speed_1s_before_crash": q(C, "speed_1s_before_crash"), "cmd_speed_at_crash": q(C, "cmd_speed_at_crash"),
         "stuck_steps_during_crash": q(C, "stuck_steps_during_crash"),
         "stuck_ge1s": share(C, lambda e: e["stuck_steps_during_crash"] >= 50),
         "chassis_hz_dist_crash0": q(C, "chassis_hz_dist_crash0"), "spawn_hz_dist": q(E, "spawn_hz_dist"),
         "crash_hold_steps_total": dict(sum((Counter(e["crash_holds"]) for e in C), Counter())),
         "t_end_falls": q(F, "t_end"), "hold_end_falls": dict(Counter(e["hold_end"] for e in F)),
         "falls_blocker_contact_fw": share(F, lambda e: e.get("fall_window_blocker_contact")),
         "falls_crash_before": share(F, lambda e: e.get("crash")),
         "falls_tilt_end": q(F, "tilt_end"), "falls_hip_end3_gt500": share(F, lambda e: e["hip_end3"] > 500),
         "falls_chassis_hz_dist_end": q(F, "chassis_hz_dist_end"),
         "fwd_speed": q(E, "fwd_speed"), "step0_dead": sum(1 for e in res_eps_all if e.get("step0_dead"))}
    return s


def paired(A, B):
    """new (A) vs tstar (B), same row + env seed, on env index."""
    a = {e["env"]: e for e in live(A)}
    b = {e["env"]: e for e in live(B)}
    ks = sorted(set(a) & set(b))
    same = sum(a[k].get("tile") == b[k].get("tile") and abs(a[k].get("tile_d", 0) - b[k].get("tile_d", 0)) < 1e-9 for k in ks)
    tab = Counter((succ(a[k]), succ(b[k])) for k in ks)
    dt = np.array([a[k]["t_end"] - b[k]["t_end"] for k in ks])
    new_only = [a[k]["tile_d"] for k in ks if succ(a[k]) and not succ(b[k])]
    t_only = [a[k]["tile_d"] for k in ks if succ(b[k]) and not succ(a[k])]
    disc = [k for k in ks if succ(a[k]) and not succ(b[k])]
    both_rim = [k for k in ks if a[k].get("speed_1s_before_rim") is not None and b[k].get("speed_1s_before_rim") is not None]
    dsp = np.array([a[k]["speed_1s_before_rim"] - b[k]["speed_1s_before_rim"] for k in both_rim]) if both_rim else np.array([])

    def med(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.median(xs)), 4) if xs else None
    mech = {"n": len(disc),
            "tstar_t_end_p50": med([b[k]["t_end"] for k in disc]),
            "tstar_hold_end": dict(Counter(b[k].get("hold_end") for k in disc)),
            "tstar_fall_after_loaded0_p50": med([b[k].get("fall_after_loaded0") for k in disc]),
            "tstar_root_past_rim": sum(b[k].get("t_root_rim") is not None for k in disc),
            "new_root_past_rim": sum(a[k].get("t_root_rim") is not None for k in disc),
            "new_hold_at_lead_rim": dict(Counter(a[k].get("hold_at_lead_rim") for k in disc)),
            "tstar_hold_at_lead_rim": dict(Counter(b[k].get("hold_at_lead_rim") for k in disc)),
            "speed_before_rim_new_p50": med([a[k].get("speed_1s_before_rim") for k in disc]),
            "speed_before_rim_tstar_p50": med([b[k].get("speed_1s_before_rim") for k in disc]),
            "tilt_max_cross3s_new_p50": med([a[k].get("tilt_max_cross3s") for k in disc]),
            "tilt_max_cross3s_tstar_p50": med([b[k].get("tilt_max_cross3s") for k in disc]),
            "zdrop_cross3s_new_p50": med([a[k].get("zdrop_cross3s") for k in disc]),
            "zdrop_cross3s_tstar_p50": med([b[k].get("zdrop_cross3s") for k in disc]),
            "feet_loaded_cross3s_new_p50": med([a[k].get("feet_loaded_cross3s") for k in disc]),
            "feet_loaded_cross3s_tstar_p50": med([b[k].get("feet_loaded_cross3s") for k in disc]),
            "root_rim_lag_new_p50": med([a[k].get("t_root_rim_minus_lead_rim") for k in disc]),
            "root_rim_lag_tstar_p50": med([b[k].get("t_root_rim_minus_lead_rim") for k in disc]),
            "time_lead_over_rim_new_p50": med([a[k].get("time_lead_over_rim_s") for k in disc]),
            "time_lead_over_rim_tstar_p50": med([b[k].get("time_lead_over_rim_s") for k in disc]),
            "t_lead_rim_new_p50": med([a[k].get("t_lead_rim") for k in disc]),
            "t_lead_rim_tstar_p50": med([b[k].get("t_lead_rim") for k in disc])}
    return {"n": len(ks), "same_tile_d": int(same), "discordant_new_only_mechanism": mech,
            "speed_before_rim_diff": ({"n": int(len(dsp)), "mean": round(float(dsp.mean()), 4),
                                       "se": round(float(dsp.std(ddof=1) / math.sqrt(len(dsp))), 4)} if len(dsp) > 1 else None),
            "succ_both": tab[(True, True)], "succ_new_only": tab[(True, False)], "succ_tstar_only": tab[(False, True)],
            "succ_neither": tab[(False, False)],
            "d_new_only_p50": float(np.median(new_only)) if new_only else None,
            "d_tstar_only_p50": float(np.median(t_only)) if t_only else None,
            "t_end_diff_mean": round(float(dt.mean()), 3), "t_end_diff_se": round(float(dt.std(ddof=1) / math.sqrt(len(dt))), 3),
            "t_end_new_longer_frac": round(float((dt > 0).mean()), 3)}


summary = {}
rows = sorted({k.split("|")[1] for k in res})
for row in rows:
    kind = res[f"new|{row}|es1"]["kind"]
    band = res[f"new|{row}|es1"]["band"]
    for who in ("new", "tstar"):
        global res_eps_all
        Eall = res[f"{who}|{row}|es1"]["episodes"] + res[f"{who}|{row}|es2"]["episodes"]
        res_eps_all = Eall
        if kind == "blockers":
            summary[f"{who}|{row}"] = blockers_summary(Eall)
        else:
            summary[f"{who}|{row}"] = hazard_summary(Eall, kind)
            edges = {None: [0.6, 0.7, 0.8, 0.9, 1.0], "d00_03": [0.0, 0.1, 0.2, 0.3], "d03_06": [0.3, 0.4, 0.5, 0.6]}[band]
            summary[f"{who}|{row}"]["d_bins"] = d_bins(Eall, edges)
        summary[f"{who}|{row}"]["attribution"] = {f"es{es}": res[f"{who}|{row}|es{es}"]["attribution"] for es in (1, 2)}
        for es in (1, 2):
            E = res[f"{who}|{row}|es{es}"]["episodes"]
            summary[f"{who}|{row}"][f"es{es}_quick"] = {"success": share(live(E), succ),
                                                        "completed": share(live(E), lambda e: e["completed"]),
                                                        "t_end_p50": (q(live(E), "t_end") or {}).get("p50")}
    summary[f"paired|{row}"] = {f"es{es}": paired(res[f"new|{row}|es{es}"]["episodes"], res[f"tstar|{row}|es{es}"]["episodes"])
                                for es in (1, 2)}
OUTJ.write_text(json.dumps(summary, indent=1, default=float))
for k, v in summary.items():
    print("\n==", k)
    for k2, v2 in v.items():
        print("  ", k2, json.dumps(v2, default=float)[:700])
