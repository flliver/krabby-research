#!/usr/bin/env python3
"""sn3 step 5: the EVAL GATES (Nick 2026-12-10 round 2, "Adopt as proposed") from an eval.json of
``sn3_train.py --mode eval`` (paired executors: every plant draw runs once per executor, env e -> draw e % n_draw).

Gates (student = executor ``net``; control = ``res0``, the posture map only, on the SAME draws):

G1 level, per axis (roll, pitch), on the NON-NOMINAL draws (box + fitted plant; uneven floors + tilt randomised): statistic = the true body
   tilt (sim quaternion euler, deg; no IMU bias) averaged over the LAST 1 s of the 60-s hold, per episode; among the
   draws where |control| > 1 deg on that axis, the share with |student| <= |control| - 0.5 deg must be >= 0.75.
G2 belly (scoring: Nick 2026-12-10, after the corrected teacher re-check: RUN-LIKE draws = the nominal + the
   fitted-plant draws; the box-spread share is reported beside the control's, no gate): the change of the mean of the
   four belly-corner gaps above the table plane, step N's start -> its END (the robot's "top", typed
   by Nick before the hold) within +-1 in of the commanded rise, in >= 90 % of student episodes on the run-like draws
   (nominal + fitted plant).
G3 every leg loaded: the longest stretch with toe load < 0.05 of the leg's share AFTER that leg's touchdown, over
   step N and the hold, >= 0.5 s in <= 2 % of student episodes.
G4 falls: 0 student episodes with |roll| or |pitch| > 15 deg at any time, or a belly corner below the table plane
   by more than 0.5 in.
G5 run-like (the NOMINAL draws only, not the fitted-plant draws: 23.0-in table, the robot's fitted floors, homes 0, tilt 2.6 deg): 0 student episodes
   with a policy-caused step-N stop (roll / pitch change > 4 deg from step N's start; the residual at +-1 for > 1 s;
   NaN; the 60-s limit cannot fire: step N lasts t_ramp + T_end); plant-driven stops (the wrapper's stop flag: a
   pause not cleared in 10 s) no more than the control's on the same draws. Pauses reported per joint with the
   far-hip share (denominator: all pauses), no gate.
G6 no onset crouch: 0 student episodes whose raw hip outputs a_net are all <= -0.08 at one tick within step N's
   first 2 s.

    python -I sn3_gates.py EVAL_DIR [--out gates.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

JOINTS = ("FLHL", "FRHL", "MLHL", "MRHL", "RLHL", "RRHL", "FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--out")
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--share", type=float, default=0.75)
    ap.add_argument("--tilted", type=float, default=1.0)
    o = ap.parse_args(argv)
    r = json.loads((Path(o.eval_dir) / "eval.json").read_text())
    nd = int(r["n_draw"])
    ex = np.array(r["env_executor"])
    nom_all = np.array(r["draws"]["nominal"], dtype=bool)
    fit_all = np.array(r["draws"].get("fit_plant", [False] * len(nom_all)), dtype=bool)
    roll = np.array(r["roll_hold_last1s_deg"])
    pitch = np.array(r["pitch_hold_last1s_deg"])
    gap0 = np.array(r["gaps0_in"]).mean(axis=1)
    gapN = np.array(r["gaps_N_in"]).mean(axis=1) - gap0      # belly rise: mean corner gap change from the start
    gapH = np.array(r["gaps_hold_in"]).mean(axis=1) - gap0
    rise = np.array(r["rise_in"])
    unl = np.array(r["unloaded_max_s_all"]).max(axis=1)
    tmax = np.array(r["tilt_abs_max_deg_all"])
    cmin = np.array(r["corner_gap_min_in_all"])
    tdev = np.array(r["tilt_dev_N_deg"])
    sat = np.array(r["sat_max_s"])
    nan = np.array(r["nan"], dtype=bool)
    stop = np.array(r["plant_stop_N"], dtype=bool)
    crouch = np.array(r["onset_crouch"], dtype=bool)
    pauses = np.array(r["stats_N"]["pauses"])
    far = np.array(r["stats_N"]["pauses_far_hip"])
    clamps = np.array(r["stats_N"]["clamps"])

    def idx(name):
        return np.nonzero(ex == name)[0]

    S, C = idx("net"), idx("res0")
    T = idx("teacher")
    if S.size != nd or C.size != nd:
        raise SystemExit("eval must hold one net and one res0 env per draw")
    draw = np.arange(nd)
    nom = nom_all[S]
    fitp = fit_all[S]
    runlike = nom | fitp
    spread = ~nom
    out = {"schema": "sn3-gates-v0", "eval_dir": o.eval_dir, "n_draw": nd, "n_nominal": int(nom.sum()),
           "n_fit_plant": int(fitp.sum()),
           "n_non_nominal": int(spread.sum()), "n_box": int((~(nom | fitp)).sum()), "statistics": {}, "gates": {}}
    # ---- G1 level
    g1 = {}
    for axis, v in (("roll", roll), ("pitch", pitch)):
        s, c = np.abs(v[S]), np.abs(v[C])
        m = spread & (c > o.tilted)
        beat = s <= c - o.margin
        share = float(beat[m].mean()) if m.any() else None
        g1[axis] = {"n_control_tilted": int(m.sum()), "share_beating": share,
                    "pass": (share is not None and share >= o.share),
                    "student_abs_median": float(np.median(s[spread])), "control_abs_median": float(np.median(c[spread])),
                    "student_abs_p90": float(np.percentile(s[spread], 90)),
                    "control_abs_p90": float(np.percentile(c[spread], 90)),
                    "nominal_student": [float(x) for x in v[S][nom]], "nominal_control": [float(x) for x in v[C][nom]]}
        if T.size == nd:
            t_ = np.abs(v[T])
            g1[axis]["teacher_share_beating"] = float((t_ <= c - o.margin)[m].mean()) if m.any() else None
            g1[axis]["teacher_abs_median"] = float(np.median(t_[spread]))
    out["gates"]["G1_level"] = {"pass": all(g1[a]["pass"] for a in ("roll", "pitch")), **g1,
                                "rule": f"non-nominal draws (box + fitted plant), |control| > {o.tilted} deg: share(|s| <= |c| - {o.margin}) >= "
                                        f"{o.share}; true tilt, mean over the hold's last 1 s"}
    # ---- G2 belly (run-like draws: nominal + fitted plant)
    err = np.abs(gapN[S] - rise[S])
    errc = np.abs(gapN[C] - rise[C])
    ok, okc = err <= 1.0, errc <= 1.0
    sh = float(ok[runlike].mean()) if runlike.any() else None
    box = ~runlike
    out["gates"]["G2_belly"] = {"n_runlike": int(runlike.sum()), "share_within_1in_runlike": sh,
                                "pass": bool(sh is not None and sh >= 0.9),
                                "control_share_runlike": float(okc[runlike].mean()) if runlike.any() else None,
                                "box_spread_share_student": float(ok[box].mean()) if box.any() else None,
                                "box_spread_share_control": float(okc[box].mean()) if box.any() else None,
                                "err_median_in_runlike": float(np.median(err[runlike])) if runlike.any() else None,
                                "student_rise_N_median_in": float(np.median(gapN[S])),
                                "hold_end_share_within_1in_runlike": float((np.abs(gapH[S] - rise[S]) <= 1.0)[runlike].mean())
                                if runlike.any() else None,
                                "rule": "run-like = nominal + fitted-plant draws: share(|rise - command| <= 1 in) >= 0.9"}
    # ---- G3 loaded
    u = unl[S] >= 0.5
    out["gates"]["G3_loaded"] = {"share_unloaded_ge_0p5s": float(u.mean()), "pass": bool(u.mean() <= 0.02),
                                 "control_share": float((unl[C] >= 0.5).mean()),
                                 "student_max_s_p99": float(np.percentile(unl[S], 99))}
    # ---- G4 falls
    fall_s = (tmax[S] > 15.0) | (cmin[S] < -0.5)
    out["gates"]["G4_falls"] = {"n_falls": int(fall_s.sum()), "pass": bool(fall_s.sum() == 0),
                                "control_falls": int(((tmax[C] > 15.0) | (cmin[C] < -0.5)).sum()),
                                "student_tilt_max_deg": float(tmax[S].max())}
    # ---- G5 run-like
    pol_stop = (tdev[S] > 4.0) | (sat[S] > 1.0) | nan[S]
    sn = S[nom]
    cn = C[nom]
    out["gates"]["G5_runlike"] = {
        "n_nominal": int(nom.sum()),
        "policy_stops": int(pol_stop[nom].sum()),
        "policy_stop_causes": {"imu_change_gt4deg": int((tdev[sn] > 4.0).sum()), "saturation_gt1s": int((sat[sn] > 1.0).sum()),
                               "nan": int(nan[sn].sum())},
        "plant_stops_student": int(stop[sn].sum()), "plant_stops_control": int(stop[cn].sum()),
        "pass": bool(pol_stop[nom].sum() == 0 and stop[sn].sum() <= stop[cn].sum()),
        "pauses_per_run_student": float(pauses[sn].sum(1).mean()), "pauses_per_run_control": float(pauses[cn].sum(1).mean()),
        "pauses_by_joint_student": dict(zip(JOINTS, pauses[sn].sum(0).tolist())),
        "pauses_by_joint_control": dict(zip(JOINTS, pauses[cn].sum(0).tolist())),
        "far_hip_share_student": float(far[sn].sum() / max(1, pauses[sn].sum())),
        "far_hip_share_student_denominator": "all pauses (0 of 0 reads 0.0 = n/a)",
        "clamps_per_run_student": float(clamps[sn].sum(1).mean()), "clamps_per_run_control": float(clamps[cn].sum(1).mean()),
        "joints_paused_at_T_end_student": int(np.array(r["paused_at_T_end"])[sn].sum()),
        "joints_paused_at_T_end_control": int(np.array(r["paused_at_T_end"])[cn].sum()),
        "paused_at_T_end_rule": "a joint still paused at T_end is NOT a plant stop (the stop flag needs 10 s of pause inside step N); it is counted here",
        "all_draws_policy_stops": int(pol_stop.sum()), "all_draws_plant_stops_student": int(stop[S].sum()),
        "all_draws_plant_stops_control": int(stop[C].sum()),
        "all_draws_pauses_per_run_student": float(pauses[S].sum(1).mean()),
        "all_draws_pauses_per_run_control": float(pauses[C].sum(1).mean())}
    # ---- G6 crouch
    out["gates"]["G6_onset_crouch"] = {"n": int(crouch[S].sum()), "pass": bool(crouch[S].sum() == 0)}
    out["pass_all"] = all(g["pass"] for g in out["gates"].values())
    out["n0_band"] = r.get("n0_band")
    out["lab_hip_min_teacher_envs"] = (float(np.min(np.array(r["lab_hip_min"])[T])) if T.size else None)
    out["lab_hip_min_all_envs"] = float(np.min(np.array(r["lab_hip_min"])))
    # ---- FYIs for Nick before the export (host train-check items 1-2, STEP4 check items 13-14); not gates
    LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
    fyi = {}
    act = np.array(r["teacher_hleg_below_q_floor"]["active_ticks"], dtype=float) if "teacher_hleg_below_q_floor" in r else None
    if act is not None:
        groups = {"teacher_runlike": T[(nom_all | fit_all)[T]] if T.size else T, "teacher_box": T[~(nom_all | fit_all)[T]] if T.size else T,
                  "all_envs": np.arange(len(ex))}
        for key, tag in (("teacher_hleg_below_q_floor", "below_0p70"), ("teacher_hleg_above_q_top", "above_0p90")):
            ticks = np.array(r[key]["ticks"], dtype=float)
            ext = np.array(r[key]["hleg_min_m" if tag == "below_0p70" else "hleg_max_m"], dtype=float)
            fyi[tag] = {"what": r[key]["what"]}
            for g, ids in groups.items():
                if ids.size == 0:
                    continue
                fyi[tag][g] = {"n_envs": int(ids.size),
                               "tick_share_per_leg": {l: float(ticks[ids, i].sum() / max(act[ids].sum(), 1)) for i, l in enumerate(LEGS)},
                               "env_share_any_per_leg": {l: float((ticks[ids, i] > 0).mean()) for i, l in enumerate(LEGS)},
                               "extreme_m_per_leg": {l: float(np.min(ext[ids, i]) if tag == "below_0p70" else np.max(ext[ids, i]))
                                                     for i, l in enumerate(LEGS)}}
    if "hip_headroom" in r:
        hh = r["hip_headroom"]
        cap = np.array(hh["cap"], dtype=float)
        out_end = np.array(hh["hip_out_end"], dtype=float)
        capt = np.array(hh["cap_ticks"], dtype=float)
        fyi["hip_headroom"] = {"what": hh["what"], "cap": [float(x) for x in cap]}
        for name, ids in (("net", S), ("teacher", T), ("res0", C)):
            if ids.size == 0:
                continue
            rl = ids[(nom_all | fit_all)[ids]]
            if rl.size == 0:
                continue
            room = cap[None, :] - out_end[rl]
            fyi["hip_headroom"][f"{name}_runlike"] = {
                "n_envs": int(rl.size),
                "headroom_counts_median_per_leg": {l: float(np.nanmedian(room[:, i])) for i, l in enumerate(LEGS)},
                "headroom_counts_min_per_leg": {l: float(np.nanmin(room[:, i])) for i, l in enumerate(LEGS)},
                "cap_tick_share_per_leg": {l: float(capt[rl, i].sum() / max(act[rl].sum() if act is not None else 1, 1))
                                           for i, l in enumerate(LEGS)},
                "clamps_mean": float(clamps[rl].sum(axis=1).mean())}
    out["fyi_before_export"] = fyi
    tst = np.array(r["plant_stop_N"], dtype=bool)
    out["plant_stops_by_executor_scope"] = "all draws; G5 scores nominal only"
    out["plant_stops_by_executor"] = {n: int(tst[ids].sum()) for n, ids in (("net", S), ("res0", C), ("teacher", T)) if ids.size}
    if o.out:
        Path(o.out).write_text(json.dumps(out, indent=1) + "\n")
    for k, g in out["gates"].items():
        brief = {kk: vv for kk, vv in g.items() if not isinstance(vv, (dict, list))}
        print(k, json.dumps(brief))
    print("PASS ALL" if out["pass_all"] else "NOT ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
