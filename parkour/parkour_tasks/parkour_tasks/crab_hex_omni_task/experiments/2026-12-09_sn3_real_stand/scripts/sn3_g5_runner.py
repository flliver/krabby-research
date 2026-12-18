"""sn3 step 5: G5's IMU stop scored on the RUNNER's rule (Nick 12-10: replay G5, then export), and G1's second reading.

The eval's G5 statistic is the instantaneous true-tilt peak against one sample at step N's start. The laptop's runner
(stand_drive.py md5 915b0416, NET_IMU_DEG 4.0) stops when d = max(|droll|, |dpitch|) > 4.0, strictly, where droll and
dpitch are 1-s trailing medians of the FRONT IMU's OK frames (at least 5) minus the reference, the trailing 1-s median
taken before step N's first T write; it checks every tick through J0 and the settle.

Here, from imu_all.pt (sn3_train --mode eval --record-imu; the eval replays bit-identically):
* frames: every tick whose FRONT line fired (the sim's board model), accel in the firmware frame with the eval's
  mount bias, gravity scale and noise; roll = atan2(ay, az), pitch = atan2(-ax, sqrt(ay^2 + az^2));
* reference: the median of the fired frames with t in [t_N0 - 1, t_N0) (the body is still: N0 motors-off + pre-roll);
* window: step N's first frame through J0 + 1 s (the settle) and, reported apart, through the hold's end;
* a 1-s window is the fired frames with t in (t_k - 1, t_k].

G5 (nominal draws only, as the gate): 0 student runs with a runner stop; plant stops as before (from gates.json).
G1, second reading (Nick 12-10: "Pass, both readings shown"): the non-nominal student runs the runner would have stopped
during step N counted as non-beats.

usage: sn3_g5_runner.py <eval_dir> --gates <gates.json> --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

NET_IMU_DEG = 4.0
WIN_S = 1.0
MIN_FRAMES = 5
SETTLE_S = 1.0


def runner_d(t, roll, pitch, fired, t_n0, t_j0, chunk=48):
    """Per env: max d over the window [t_N0, t_J0 + SETTLE_S] and [t_N0, end]; first trip time from t_N0 (or nan)."""
    T, N = roll.shape
    out = {"d_max_settle": np.zeros(N), "d_max_all": np.zeros(N), "t_trip_s": np.full(N, np.nan),
           "n_ref": np.zeros(N, dtype=int), "ref_roll": np.zeros(N), "ref_pitch": np.zeros(N)}
    for e in range(N):
        f = fired[:, e]
        tt, rr, pp = t[f], roll[f, e], pitch[f, e]
        ref = (tt >= t_n0 - WIN_S) & (tt < t_n0)
        out["n_ref"][e] = int(ref.sum())
        r0, p0 = np.median(rr[ref]), np.median(pp[ref])
        out["ref_roll"][e], out["ref_pitch"][e] = r0, p0
        ks = np.nonzero(tt >= t_n0)[0]
        lo = np.searchsorted(tt, tt[ks] - WIN_S, side="right")
        for k, l in zip(ks, lo):
            if k - l + 1 < MIN_FRAMES:
                continue
            d = max(abs(np.median(rr[l:k + 1]) - r0), abs(np.median(pp[l:k + 1]) - p0))
            if tt[k] <= t_j0[e] + SETTLE_S:
                out["d_max_settle"][e] = max(out["d_max_settle"][e], d)
                if d > NET_IMU_DEG and np.isnan(out["t_trip_s"][e]):
                    out["t_trip_s"][e] = tt[k] - t_n0
            out["d_max_all"][e] = max(out["d_max_all"][e], d)
    return out


def g1_reading(r, stopped_student):
    nd = r["n_draw"]
    nom = np.array(r["draws"]["nominal"], dtype=bool)[:nd]
    out = {}
    for axis, key in (("roll", "roll_hold_last1s_deg"), ("pitch", "pitch_hold_last1s_deg")):
        v = np.abs(np.array(r[key]))
        c, s = v[:nd], v[2 * nd:3 * nd]
        m = (~nom) & (c > 1.0)
        beat = s <= c - 0.5
        st = stopped_student[2 * nd:3 * nd]
        out[axis] = {"n_control_tilted": int(m.sum()), "share_as_defined": float(beat[m].mean()),
                     "share_stopped_as_loss": float((beat & ~st)[m].mean()),
                     "share_stopped_excluded": float(beat[m & ~st].mean()) if (m & ~st).any() else None,
                     "n_stopped_in_population": int((m & st).sum())}
        out[axis]["pass_as_defined"] = out[axis]["share_as_defined"] >= 0.75
        out[axis]["pass_stopped_as_loss"] = out[axis]["share_stopped_as_loss"] >= 0.75
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--gates", required=True)
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    ev = Path(o.eval_dir)
    r = json.loads((ev / "eval.json").read_text())
    g = json.loads(Path(o.gates).read_text())
    ia = torch.load(ev / "imu_all.pt", map_location="cpu", weights_only=False)
    t = ia["t"].numpy()
    acc = ia["acc"].numpy().astype(np.float64)
    fired = ia["fired"].numpy().astype(bool)
    ax, ay, az = acc[..., 0], acc[..., 1], acc[..., 2]
    roll = np.degrees(np.arctan2(ay, az))
    pitch = np.degrees(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
    t_n0 = float(ia["t_N0"])                  # frames are stamped t_rx = t_sim - 0.001: before step N < t_N0 <= step N
    t_j0 = t_n0 + np.array(r["t_end_N_s"])
    R = runner_d(t, roll, pitch, fired, t_n0, t_j0)
    nd = r["n_draw"]
    ex = np.array(r["env_executor"])
    nom = np.array(r["draws"]["nominal"], dtype=bool)
    fit = np.array(r["draws"]["fit_plant"], dtype=bool)
    tdev = np.array(r["tilt_dev_N_deg"])
    stop = R["d_max_settle"] > NET_IMU_DEG
    per = {}
    for e_ in ("res0", "teacher", "net"):
        m = ex == e_
        per[e_] = {"nominal_runner_stops": int((m & nom & stop).sum()),
                   "nominal_runner_d_max": float(R["d_max_settle"][m & nom].max()),
                   "nominal_raw_tilt_dev_max": float(tdev[m & nom].max()),
                   "fit_runner_stops": int((m & fit & stop).sum()), "box_runner_stops": int((m & ~nom & ~fit & stop).sum()),
                   "all_runner_stops": int((m & stop).sum()), "all_raw_stops": int((m & (tdev > NET_IMU_DEG)).sum()),
                   "all_runner_stops_through_hold": int((m & (R["d_max_all"] > NET_IMU_DEG)).sum())}
    S = np.arange(2 * nd, 3 * nd)
    worst = int(S[nom[S]][np.argmax(R["d_max_settle"][S][nom[S]])])
    g5 = g["gates"]["G5_runlike"]
    pol_runner = int(stop[S][nom[S]].sum())
    sat_nan = g5["policy_stop_causes"]["saturation_gt1s"] + g5["policy_stop_causes"]["nan"]
    res = {
        "schema": "sn3-g5-runner-v1", "eval_dir": str(ev), "rule": __doc__.split("\n\n")[1].replace("\n", " "),
        "frames": {"n_ticks": int(len(t)), "fired_share": float(fired.mean()), "ref_frames_min": int(R["n_ref"].min()),
                   "settle_s_after_J0": SETTLE_S},
        "raw_vs_runner_student": {"raw_minus_runner_deg": {
            "min": float((tdev[S] - R["d_max_settle"][S]).min()), "median": float(np.median(tdev[S] - R["d_max_settle"][S])),
            "max": float((tdev[S] - R["d_max_settle"][S]).max())},
            "classification_disagreements": int(((tdev[S] > NET_IMU_DEG) != stop[S]).sum())},
        "per_executor": per,
        "student_nominal": {"worst_env": worst, "worst_draw": worst - 2 * nd, "worst_runner_d": float(R["d_max_settle"][worst]),
                            "worst_raw_tilt_dev": float(tdev[worst]),
                            "env_293_runner_d": float(R["d_max_settle"][293]), "env_293_raw_tilt_dev": float(tdev[293]),
                            "runner_d_all": [round(float(x), 3) for x in R["d_max_settle"][S][nom[S]]]},
        "G5_runner_rule": {"policy_stops": pol_runner + sat_nan, "imu_runner_stops": pol_runner,
                           "saturation_or_nan": sat_nan, "plant_stops_student": g5["plant_stops_student"],
                           "plant_stops_control": g5["plant_stops_control"],
                           "pass": bool(pol_runner + sat_nan == 0 and g5["plant_stops_student"] <= g5["plant_stops_control"]),
                           "note": "the plant-stop half is 0 vs 0 (a 10-s uncleared pause needs ~10 consecutive trips; "
                                   "coast-over-40 and wrong-way are not modelled)"},
        "G1_second_reading": g1_reading(r, stop),
    }
    Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("raw_vs_runner_student", "per_executor", "student_nominal", "G5_runner_rule",
                                          "G1_second_reading")}, indent=1))


if __name__ == "__main__":
    main()
