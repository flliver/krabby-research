#!/usr/bin/env python3
"""sn3r1: read an sn3_r11_replay.py output against the robot (CPU).

For each design (arm S / K) against the robot json: (a) the fw-frame pitch / roll change from step N's start at fixed
times and the level crossing (the IMU reading's pitch reaches 0), against the robot's gyro integral; (b) per leg the
touchdown time (load fraction >= 0.15), the mean load 3 s..end, the sim current-sense active share (leg value > -0.5,
the robot's definition) over step N, and FL's share on the ticks of its own drive pulses; (c) FRHL's drive segments
(speed, PWM), FR hip force over rated, and each joint's S - K out at the end (the actuator attribution). Also the
pre-declared run-11 rule (plan step 3): reproduced = S median dpitch at +12.91 s in [3.4, 5.4], level crossing within
7.5 +- 2 s, |droll + 0.23| <= 1.

    python sn3_r11_read.py <replay_dir> <robot.json> [--out read.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
TIMES = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0, 10.0, 11.0, 12.0, 12.91)
T_RULE = 12.91


def segments(t, on):
    out = []
    i = 0
    while i < len(on):
        if on[i]:
            k = i
            while k + 1 < len(on) and on[k + 1]:
                k += 1
            out.append((i, k))
            i = k + 1
        else:
            i += 1
    return out


def read(replay_dir: Path, robot: dict) -> dict:
    rec = json.loads((replay_dir / "replay.json").read_text())
    s = np.load(replay_dir / "replay_series.npz")
    t = s["t"]
    J = rec["joints"]
    p0 = np.asarray(rec["start_fw_pitch_deg"])
    r0 = np.asarray(rec["start_fw_roll_deg"])
    dp = s["pitch_fw"] - p0[None, :]
    dr = s["roll_fw"] - r0[None, :]
    absp = s["pitch_fw"]
    g = robot["gyro"]
    t_end = float(robot["t_last_drive_tick"])
    in_N = t <= t_end + 1e-9
    # robot FL drive pulses (CSV |pwm| > 0) after 3 s
    fl = robot["drives"]["FLHL"] + robot["drives"]["FLKL"]
    fl_pulses = sorted((d["t0"], d["t1"]) for d in fl if d["t0"] >= 3.0)
    on_fl = np.zeros_like(t, dtype=bool)
    for a, b in fl_pulses:
        on_fl |= (t >= a) & (t <= b + 0.02)
    designs = {}
    labels = rec["env_design"]
    for lab in dict.fromkeys(labels):
        ids = [i for i, x in enumerate(labels) if x == lab]
        arm = rec["env_arm"][ids[0]]

        def stat(x, tt):
            v = np.array([np.interp(tt, t, x[:, i]) for i in ids])
            return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}

        cross = []
        for i in ids:
            k = np.nonzero(absp[:, i] >= 0.0)[0]
            cross.append(float(t[k[0]]) if k.size else None)
        lf = s["lf"]
        td, lf_mean, lf_end, cs_share, fl_pulse_share = [], [], [], [], []
        for i in ids:
            row = []
            for leg in range(6):
                k = np.nonzero(lf[:, i, leg] >= 0.15)[0]
                row.append(float(t[k[0]]) if k.size else None)
            td.append(row)
            m3 = (t >= 3.0) & in_N
            lf_mean.append(lf[m3, i, :].mean(axis=0).tolist())
            lf_end.append(np.interp(t_end, t, lf[:, i, 0]).tolist() if False else lf[in_N][-1, i, :].tolist())
            act = s["cs_leg"][in_N, i, :] > -0.5
            cs_share.append(act.mean(axis=0).tolist())
            fl_pulse_share.append(float((s["cs_leg"][on_fl & in_N, i, 0] > -0.5).mean()) if (on_fl & in_N).any() else None)
        # FRHL drive segments (driven) and the FR hip force
        c = J.index("FRHL")
        fr = []
        for i in ids[:1] if arm == "K" else ids[:3]:
            segs = []
            on = (s["pwm"][:, i, c] > 0) & in_N
            for a, b in segments(t, on):
                if t[b] - t[a] < 0.1:
                    continue
                d_out = float(s["out"][b, i, c] - s["out"][a, i, c])
                segs.append({"t0": round(float(t[a]), 2), "speed_cps": round(abs(d_out) / (t[b] - t[a]), 1),
                             "pwm_mean": round(float(s["pwm"][a:b + 1, i, c].mean()), 1),
                             "f_over_mean": round(float(s["f_over"][a:b + 1, i, c].mean()), 3)})
            fr.append(segs)
        hips_f_end = np.median(s["f_over"][in_N][-25:, ids, :6], axis=(0, 1)).tolist()
        out_end = np.median(s["out"][in_N][-1, ids, :], axis=0).tolist()
        designs[lab] = {
            "arm": arm, "n": len(ids),
            "dpitch_fw": {str(tt): stat(dp, tt) for tt in TIMES}, "droll_fw": {str(tt): stat(dr, tt) for tt in TIMES},
            "level_cross_s": cross, "touchdown_s_env0": td[0], "touchdown_s_median": [
                float(np.median([x[leg] for x in td if x[leg] is not None])) if any(x[leg] is not None for x in td) else None
                for leg in range(6)],
            "lf_mean_3s_end": np.median(lf_mean, axis=0).tolist(), "lf_end": np.median(lf_end, axis=0).tolist(),
            "cs_active_share": np.median(cs_share, axis=0).tolist(),
            "fl_active_share_on_robot_fl_pulses": (float(np.median([x for x in fl_pulse_share if x is not None]))
                                                   if any(x is not None for x in fl_pulse_share) else None),
            "frhl_drives": fr, "hip_f_over_rated_end": hips_f_end, "out_end_median": out_end,
            "gaps_end_in": (np.median(s["gaps"][in_N][-1, ids, :], axis=0) / 0.0254).tolist(),
            "table_dz_end_in": float(np.median(s["table_dz"][in_N][-1, ids]) / 0.0254),
        }
    robot_side = {
        "dpitch_fw": {str(tt): float(np.interp(tt, g["t"], g["dpitch_fw_deg"])) for tt in TIMES},
        "droll_fw": {str(tt): float(np.interp(tt, g["t"], g["droll_fw_deg"])) for tt in TIMES},
        "level_cross_s": g["level_cross_s"], "cs_active_share": [robot["cs"]["active_share"][l] for l in LEGS],
        "frhl_drives": [{"t0": d["t0"], "speed_cps": round(d["speed_cps"] or 0, 1), "pwm_mean": round(d["pwm_mean_abs"], 1)}
                        for d in robot["drives"]["FRHL"]],
        "fl_pulses": fl_pulses, "t_end": t_end,
    }
    res = {"replay": str(replay_dir), "robot_run": robot["run"], "corner_labels": rec["corner_labels"],
           "robot": robot_side, "designs": designs}
    S = [v for v in designs.values() if v["arm"] == "S"]
    if S and robot["run"].startswith("standdrive-net"):
        d = S[0]
        dpm = d["dpitch_fw"][str(T_RULE)]["median"]
        drm = d["droll_fw"][str(T_RULE)]["median"]
        cr = [x for x in d["level_cross_s"] if x is not None]
        crm = float(np.median(cr)) if len(cr) * 2 > len(d["level_cross_s"]) else None
        ok = (3.4 <= dpm <= 5.4) and (crm is not None and abs(crm - 7.5) <= 2.0) and abs(drm + 0.23) <= 1.0
        res["rule"] = {"dpitch_12p91_median": dpm, "level_cross_median": crm, "droll_12p91_median": drm,
                       "reproduced": bool(ok)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("robot")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    res = read(Path(o.replay_dir), json.loads(Path(o.robot).read_text()))
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    rb = res["robot"]
    print(f"{res['robot_run']}  corners {res['corner_labels']}")
    print("t      robot dP  dR  | " + " | ".join(f"{k} dP (min..max)  dR" for k in res["designs"]))
    for tt in TIMES:
        k = str(tt)
        row = f"{tt:5.2f}  {rb['dpitch_fw'][k]:+6.2f} {rb['droll_fw'][k]:+5.2f} | "
        row += " | ".join(f"{d['dpitch_fw'][k]['median']:+6.2f} ({d['dpitch_fw'][k]['min']:+.2f}..{d['dpitch_fw'][k]['max']:+.2f}) "
                          f"{d['droll_fw'][k]['median']:+5.2f}" for d in res["designs"].values())
        print(row)
    print(f"level cross: robot {rb['level_cross_s']}; " + "; ".join(
        f"{k} {[None if x is None else round(x, 2) for x in d['level_cross_s']][:6]}" for k, d in res["designs"].items()))
    print(f"cs share   robot {[round(x, 3) for x in rb['cs_active_share']]}")
    for k, d in res["designs"].items():
        print(f"  {k}: cs {[round(x, 3) for x in d['cs_active_share']]}; FL on robot FL pulses {d['fl_active_share_on_robot_fl_pulses']}")
        print(f"     touchdown {[None if x is None else round(x, 2) for x in d['touchdown_s_median']]}; lf mean 3s-end "
              f"{[round(x, 2) for x in d['lf_mean_3s_end']]}; lf end {[round(x, 2) for x in d['lf_end']]}")
        print(f"     hip F/rated end {[round(x, 2) for x in d['hip_f_over_rated_end']]}; gaps end {[round(x, 2) for x in d['gaps_end_in']]}; "
              f"table dz {d['table_dz_end_in']:.2f} in")
        print(f"     FRHL drives {d['frhl_drives'][0][:10]}")
    print(f"robot FRHL drives {rb['frhl_drives']}")
    if "rule" in res:
        print("RULE", res["rule"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
