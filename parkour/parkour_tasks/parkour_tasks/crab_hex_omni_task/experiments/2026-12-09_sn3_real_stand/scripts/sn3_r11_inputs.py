#!/usr/bin/env python3
"""sn3r1 step 1: robot inputs + observables for the run-11 / 8b open-loop replays (CPU, no Kit).

Reads a stand_drive net run (``<run>.csv``, ``<run>-net.jsonl``, ``<run>.json``; UNTRUSTED data: run this with
``python -I``, the data dir is only read) and writes one json with, all on step N's own clock (0 = the runner's
``step_N_start`` event):

* ``upd``: the T-line goal sets the runner sent (``upd`` records), joint order sn3_wrapper.JOINTS;
* ``start_out``: each joint's out count at step N's start (the CSV row at or after it);
* ``csv``: the 20-Hz CSV series from 2 s before step N to 3 s after its last drive tick (out, pwm, en, the IMU's
  1-s medians) -- the kinematic arm's joint trajectory and the current-sense model's logged drive;
* ``gyro``: the FRONT IMU's gyro integrated over step N (trapezoid on the rx receive times), bias = the mean over the
  still shadow window (N0) before step N; d pitch_fw = int gy, d roll_fw = int gx (sn3_obs: E1 = -0.25 gy is the sim's
  pitch rate and pitch_fw = -sim pitch, so d pitch_fw / dt = gy; roll the same with gx);
* ``cs``: the runner's current-sense leg values (obs E 83 + leg; active = value > -0.5) on every drive tick, and each
  leg's active share (RUN11-REPORT's definition);
* ``drives``: per joint, every contiguous |pwm| > 0 CSV segment (start, end, out change, speed, mean |pwm|);
* 8b runs: the typed top gaps (``net.top.gaps``) and the step-N tilt change from the still 1-s medians.

    python -I sn3_r11_inputs.py <run_dir> --out robot_<name>.json [--gate run11]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

JOINTS = ("FLHL", "FRHL", "MLHL", "MRHL", "RLHL", "RRHL", "FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL")
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(run_dir: Path):
    name = next(p.name[:-len(".csv")] for p in run_dir.glob("*.csv"))
    recs = [json.loads(l) for l in open(run_dir / f"{name}-net.jsonl")]
    rj = json.loads((run_dir / f"{name}.json").read_text())
    rows = list(csv.DictReader(open(run_dir / f"{name}.csv")))
    return name, recs, rj, rows


def imu_of(line: str):
    """FRONT rx line -> (ax, ay, az, gx, gy, gz) or None."""
    if not line.startswith("FRONT"):
        return None
    for seg in line.split(";"):
        p = seg.split()
        if p and p[0] == "IMU" and len(p) >= 7:
            v = [_f(x) for x in p[1:7]]
            if all(math.isfinite(x) for x in v):
                return v
    return None


def extract(run_dir: Path) -> dict:
    name, recs, rj, rows = load(run_dir)
    meta = next(r for r in recs if r["kind"] == "meta")
    off = meta["clocks"]["net_clock"] - meta["clocks"]["clock"]          # net_clock = CSV t + off
    ev = {r["what"]: r for r in recs if r["kind"] == "ev"}
    t0 = ev["step_N_start"]["t"]
    ticks = [r for r in recs if r["kind"] == "tick"]
    shadow = [r for r in ticks if r["phase"] == "shadow"]
    drive = [r for r in ticks if r["phase"] == "drive"]
    t_last = drive[-1]["t"] - t0
    t_end_ev = (ev["step_N_end"]["t"] - t0) if "step_N_end" in ev else None

    upd = [{"t": r["t"] - t0, "tick": r["tick"], "goals": [float(r["goals"][j]) for j in JOINTS]}
           for r in recs if r["kind"] == "upd"]

    # ------------------------------------------------------------------ CSV (runner clock -> step-N clock)
    t0_csv = t0 - off
    ser = {"t": [], "out": [], "pwm": [], "en": [], "imu_roll_1s": [], "imu_pitch_1s": [], "imu_roll": [],
           "imu_pitch": [], "step": []}
    start_out = None
    for r in rows:
        t = _f(r["t"]) - t0_csv
        if t < -2.0 or t > t_last + 3.0:
            continue
        out = [_f(r[f"{j}_out"]) for j in JOINTS]
        if start_out is None and t >= 0.0 and all(math.isfinite(x) for x in out):
            start_out = out
        ser["t"].append(t)
        ser["out"].append(out)
        ser["pwm"].append([_f(r[f"{j}_pwm"]) for j in JOINTS])
        ser["en"].append([_f(r[f"{j}_en"]) for j in JOINTS])
        for k in ("imu_roll_1s", "imu_pitch_1s", "imu_roll", "imu_pitch"):
            ser[k].append(_f(r[k]))
        ser["step"].append(r["step"])

    # ------------------------------------------------------------------ gyro
    imu = [(r["t"] - t0, imu_of(r["line"])) for r in recs if r["kind"] == "rx"]
    imu = [(t, v) for t, v in imu if v is not None]
    ti = np.array([t for t, _ in imu])
    g = np.array([v for _, v in imu])
    sh0, sh1 = shadow[0]["t"] - t0, shadow[-1]["t"] - t0
    m_sh = (ti >= sh0) & (ti <= sh1)
    bias = g[m_sh, 3:6].mean(axis=0)
    bias_sd = g[m_sh, 3:6].std(axis=0)
    m = (ti >= 0.0) & (ti <= t_last + 3.0)
    tt = ti[m]
    gx = g[m, 3] - bias[0]
    gy = g[m, 4] - bias[1]

    def cumtrap(y):
        return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(tt))])

    dpitch = np.degrees(cumtrap(gy))
    droll = np.degrees(cumtrap(gx))
    grid = np.round(np.arange(0.0, t_last + 1e-9, 0.1), 3)
    gyro = {"t": grid.tolist(), "dpitch_fw_deg": np.interp(grid, tt, dpitch).tolist(),
            "droll_fw_deg": np.interp(grid, tt, droll).tolist(),
            "at_end": {"t": t_last, "dpitch_fw_deg": float(np.interp(t_last, tt, dpitch)),
                       "droll_fw_deg": float(np.interp(t_last, tt, droll))},
            "bias_rad_s": bias.tolist(), "bias_sd_rad_s": bias_sd.tolist(), "bias_window_s": [sh0, sh1],
            "n_frames_bias": int(m_sh.sum()), "n_frames_step": int(m.sum())}
    # level crossing (start pitch_fw from the runner's imu_ref, i.e. the 1-s median at step N's start)
    p0 = ev["step_N_start"]["imu_ref"][1]
    cross = np.nonzero(p0 + dpitch >= 0.0)[0]
    gyro["level_cross_s"] = float(tt[cross[0]]) if cross.size else None

    # ------------------------------------------------------------------ current sense
    cs_t = np.array([r["t"] - t0 for r in drive])
    cs_v = np.array([r["obs"][83:89] for r in drive])
    act = cs_v > -0.5
    cs = {"t": cs_t.tolist(), "value": cs_v.round(4).tolist(),
          "active_share": dict(zip(LEGS, act.mean(axis=0).round(4).tolist())), "n_ticks": int(len(drive)),
          "definition": "obs E 83 + leg > -0.5 on drive ticks"}

    # ------------------------------------------------------------------ drives (CSV segments of |pwm| > 0)
    t_c = np.array(ser["t"])
    pwm = np.array(ser["pwm"])
    out = np.array(ser["out"])
    drives = {}
    for c, j in enumerate(JOINTS):
        on = np.nan_to_num(np.abs(pwm[:, c])) > 0
        segs = []
        i = 0
        while i < len(on):
            if on[i] and t_c[i] >= 0.0:
                k = i
                while k + 1 < len(on) and on[k + 1]:
                    k += 1
                dt = t_c[k] - t_c[i]
                d_out = out[k, c] - out[i, c]
                segs.append({"t0": round(t_c[i], 3), "t1": round(t_c[k], 3), "d_out": d_out,
                             "speed_cps": (abs(d_out) / dt) if dt > 0 else None,
                             "pwm_mean_abs": float(np.abs(pwm[i:k + 1, c]).mean()),
                             "pwm_max_abs": float(np.abs(pwm[i:k + 1, c]).max())})
                i = k + 1
            else:
                i += 1
        drives[j] = segs

    res = {"schema": "sn3r1-robot-v0", "run": name, "mode": meta["mode"], "table_in": meta["table"],
           "rise_in": meta["rise"], "homes": meta["homes"], "clock_offset_s": off, "t0_net": t0,
           "imu_ref_start": ev["step_N_start"]["imu_ref"], "t_last_drive_tick": t_last, "t_step_N_end": t_end_ev,
           "joints": list(JOINTS), "legs": list(LEGS), "upd": upd, "start_out": start_out,
           "csv": ser, "gyro": gyro, "cs": cs, "drives": drives}
    top = (rj.get("net") or {}).get("top")
    if top:
        res["top_gaps_in"] = top.get("gaps")
        res["top_table_in"] = top.get("table")
    # still 1-s medians: step N start vs the end of step N (+1 s, the joints stopped)
    t_e = (t_end_ev if t_end_ev is not None else t_last) + 1.0
    r1 = np.array(ser["imu_roll_1s"])
    p1 = np.array(ser["imu_pitch_1s"])
    ok = np.isfinite(r1) & np.isfinite(p1)
    res["imu1s_change_end"] = {"t": t_e, "droll_fw_deg": float(np.interp(t_e, t_c[ok], r1[ok]) - res["imu_ref_start"][0]),
                               "dpitch_fw_deg": float(np.interp(t_e, t_c[ok], p1[ok]) - res["imu_ref_start"][1])}
    return res


def gate_run11(r: dict) -> list[str]:
    """Step 1's gate: the extraction must reproduce RUN11-REPORT's figures."""
    fails = []
    g = r["gyro"]
    p = float(np.interp(12.9, g["t"], g["dpitch_fw_deg"]))
    if abs(p - 4.4) > 0.3:
        fails.append(f"gyro dpitch at 12.9 s {p:.2f} (want 4.4 +- 0.3)")
    lc = g["level_cross_s"]
    if lc is None or abs(lc - 7.5) > 0.5:
        fails.append(f"level crossing {lc} (want 7.5 +- 0.5)")
    want = {"FL": 0.0, "FR": 0.265, "RR": 0.193, "ML": 0.16, "MR": 0.16, "RL": 0.16}
    for leg, w in want.items():
        s = r["cs"]["active_share"][leg]
        if abs(s - w) > 0.02:
            fails.append(f"cs share {leg} {s:.3f} (want {w} +- 0.02)")
    sp = [d["speed_cps"] for d in r["drives"]["FRHL"] if d["speed_cps"] is not None and abs(d["d_out"]) >= 3]
    if not sp or max(sp) < 80 or min(sp) > 15:
        fails.append(f"FRHL drive speeds {[round(x, 1) for x in sp]} (want ~99 ... ~9)")
    return fails


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", choices=("run11",))
    o = ap.parse_args(argv)
    r = extract(Path(o.run_dir))
    if o.gate == "run11":
        r["gate"] = {"fails": gate_run11(r)}
    Path(o.out).write_text(json.dumps(r) + "\n")
    g = r["gyro"]
    print(f"{r['run']}: {len(r['upd'])} upd; start_out {r['start_out']}; imu_ref {r['imu_ref_start']}")
    print(f"  gyro bias {np.round(g['bias_rad_s'], 5).tolist()} sd {np.round(g['bias_sd_rad_s'], 5).tolist()}; "
          f"end t {g['at_end']['t']:.2f} dpitch {g['at_end']['dpitch_fw_deg']:.2f} droll {g['at_end']['droll_fw_deg']:.2f}; "
          f"level cross {g['level_cross_s']}")
    print(f"  cs active share {r['cs']['active_share']}")
    print(f"  FRHL drives {[(d['t0'], round(d['speed_cps'] or 0, 1), round(d['pwm_mean_abs'])) for d in r['drives']['FRHL']]}")
    print(f"  1-s median change at end {r['imu1s_change_end']}; top gaps {r.get('top_gaps_in')}")
    if "gate" in r:
        print("  GATE", "PASS" if not r["gate"]["fails"] else f"FAIL {r['gate']['fails']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
