#!/usr/bin/env python3
"""A2: check the port offline (PLAN A2), CPU only, no Isaac. Run in both desktop venvs:

    CUDA_VISIBLE_DEVICES= isaac_venv/bin/python a2_port_check.py      # the real rsl_rl (reference)
    CUDA_VISIBLE_DEVICES= fwtest-venv/bin/python a2_port_check.py     # the runner's rsl_rl shim

1. Golden: the smoke capture's 570 stand rows (model_100) through the runner's net path (StandNet.forward), against
   the stored trainer actions: cams within 1e-4, hips / knees within 1e-5, and the deadband's zero pattern exact.
2. Neutral rows: model_1500 on rows built by the runner's own ObsBuilder from synthetic telemetry (every joint at
   the posture map's counts), pinned inputs, at h 0.80 / 0.85 / 0.9134 m; raw residual and cam outputs logged.
   Gate: the largest hip / knee residual < 0.1.
3. Sweep: how far each synthesised input can move before a residual leaves the 0.25 deadband, plus the runner's
   observation choices (joint velocity, last-action cams, action delay, history column 15) on a ramp.

Writes ``../results/a2_<venv>.json`` and prints a summary.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
sys.path.insert(0, str(RUNNER))

RUNS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs")
CAPTURE = RUNS / "SH_HW1124_FT_smoke3" / "smoke_capture.pt"
STROKES = {"FLKL": 765.0, "FRKL": 785.0, "MLKL": 801.0, "MRKL": 770.0, "RLKL": 790.0, "RRKL": 780.0}
DEADBAND = 0.25


def golden(netpath, torch) -> dict:
    cap = torch.load(str(CAPTURE), map_location="cpu", weights_only=False)
    net = netpath.StandNet(cap["ckpt"], cap["ckpt_sha256"], deadband=float(cap["residual_deadband"]))
    e = cap["stand_eff"]
    out = net.forward(cap["obs"][e].float(), cap["h_lim"][e], restoring=cap["restoring"][e])
    g = cap["actions_trainer"][e].to(out.a_stand.dtype)
    d = (out.a_stand - g).abs()
    res_r = (out.a_stand.double() - out.q18)[:, 6:]
    res_g = (g.double() - out.q18)[:, 6:]
    zero_r, zero_g = res_r == 0, res_g.abs() < 1e-7
    cam, hk = float(d[:, :6].max()), float(d[:, 6:].max())
    return {"rows": int(e.sum()), "ckpt": cap["ckpt"], "rsl_rl": net.rsl_mode, "cam_max_abs": cam,
            "hip_knee_max_abs": hk, "zero_pattern_equal": bool((zero_r == zero_g).all()),
            "n_zeroed": int(zero_r.sum()),
            "pass": cam <= 1e-4 and hk <= 1e-5 and bool((zero_r == zero_g).all())}


class Twin:
    """The runner's observation builder + net + bridge on synthetic telemetry (joints wherever we put them)."""

    def __init__(self, netpath, torch, ckpt, sha, pins=None, period=0.1):
        from snr.bridge import Bridge
        from snr.kin import Kin
        from snr.obs import ObsBuilder, Pins

        self.torch = torch
        self.net = netpath.StandNet(ckpt, sha, deadband=DEADBAND)
        self.sh = self.net.sh
        self.kin = Kin(self.sh)
        self.bridge = Bridge(self.kin, STROKES, max_step_counts=None)
        self.Pins = Pins
        self.ObsBuilder = ObsBuilder
        self.period = period
        self.pins = pins or Pins()

    def posture_counts(self, h: float) -> dict:
        torch = self.torch
        a, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([h], dtype=torch.float64), deadband=DEADBAND)
        return self.bridge.desired_counts([float(x) for x in a[0]])

    def run(self, h_seq, *, pins=None, joint_offsets=None, follow=False, imu=None, steps_hold=12):
        """Run the net over a height schedule. Joints sit at the posture map of the limited height (``follow``:
        of the previous step's limited height = a perfect one-step lag), + per-joint count offsets."""
        from snr.obs import JointState
        from snr import layout as L

        torch = self.torch
        b = self.ObsBuilder(self.kin, pins or self.pins, period_s=self.period)
        lim = self.sh.HeightLimiter(1, "cpu", dt=self.period, init=float(h_seq[0]))
        recs = []
        for h_t in list(h_seq) + [h_seq[-1]] * steps_hold:
            h_prev = float(lim.state[0])
            h_lim = float(lim.step(torch.tensor([float(h_t)], dtype=torch.float64))[0])
            c = self.posture_counts(h_prev if follow else h_lim)
            if joint_offsets:
                c = {k: v + joint_offsets.get(k, 0.0) for k, v in c.items()}
            js = JointState([c[x] for x in L.HIPS], [c[x] for x in L.KNEES])
            row = b.build(js, imu, h_prev)
            out = self.net.forward(torch.from_numpy(row)[None], torch.tensor([h_lim], dtype=torch.float64))
            b.note_action([float(x) for x in out.a_stand[0]])
            mu = [float(x) for x in out.mu[0]]
            recs.append({"h_lim": h_lim, "mu": mu, "row": row})
        return recs

    @staticmethod
    def max_res(recs, last_only=False):
        rr = recs[-1:] if last_only else recs
        return max(max(abs(max(-1.0, min(1.0, x))) for x in r["mu"][6:18]) for r in rr)


def neutral_rows(twin) -> dict:
    out = {}
    for h in (0.80, 0.85, float(twin.sh.H_SETTLED)):
        recs = twin.run([h])
        first, last = recs[0], recs[-1]
        out[f"{h:g}"] = {
            "first_step_max_res": Twin.max_res([first]), "steady_max_res": Twin.max_res(recs),
            "res_hips": [round(x, 4) for x in last["mu"][6:12]], "res_knees": [round(x, 4) for x in last["mu"][12:18]],
            "cams": [round(x, 4) for x in last["mu"][0:6]]}
    worst = max(v["steady_max_res"] for v in out.values())
    return {"rows": out, "max_res": worst, "pass": worst < 0.1}


def threshold(fn, values):
    """The first value (in order) whose max residual reaches the deadband; also every value's residual."""
    rows = []
    first = None
    for v in values:
        m = fn(v)
        rows.append((v, round(m, 4)))
        if first is None and m >= DEADBAND:
            first = v
    return {"exit_at": first, "grid": rows}


def sweep(twin) -> dict:
    hs = float(twin.sh.H_SETTLED)
    P = twin.pins
    from snr import layout as L

    def at(pins=None, h=hs, **kw):
        return Twin.max_res(twin.run([h], pins=pins, **kw))

    res = {}
    res["height_bias_m"] = threshold(lambda v: at(P.with_(height_bias=v)),
                                     [0.0, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3])
    res["lin_vel_x_m_s"] = threshold(lambda v: at(P.with_(lin_vel=(v, 0.0))), [0.0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2,
                                                                                0.4, -0.4, 0.8, -0.8])
    res["lin_vel_y_m_s"] = threshold(lambda v: at(P.with_(lin_vel=(0.0, v))), [0.0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2,
                                                                                0.4, -0.4, 0.8, -0.8])
    res["mass_kg"] = threshold(lambda v: at(P.with_(mass_kg=v)), [88.5, 87.5, 89.5, 80, 100, 60, 120, 40, 140, 20, 159,
                                                                  0])
    res["tile_flags"] = {str(tf): round(at(P.with_(tile_flags=tf)), 4) for tf in ((0.0, 1.0), (1.0, 0.0), (0.0, 0.0),
                                                                                  (1.0, 1.0))}
    from snr.obs import ImuSample
    res["imu_roll_rad"] = threshold(lambda v: at(imu=ImuSample((0.0, 0.0, 0.0), v, 0.0)),
                                    [0.0, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2])
    res["imu_pitch_rad"] = threshold(lambda v: at(imu=ImuSample((0.0, 0.0, 0.0), 0.0, v)),
                                     [0.0, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2])
    res["imu_gyro_z_rad_s"] = threshold(lambda v: at(imu=ImuSample((0.0, 0.0, v), 0.0, 0.0)),
                                        [0.0, 0.1, -0.1, 0.3, -0.3, 1.0, -1.0])
    res["commands_yaw_rate"] = threshold(lambda v: at(P.with_(commands=(v, 0, 0, 0, 0, 0))), [0.0, 0.1, -0.1, 0.3, -0.3])
    # per-joint pose errors of 20-59 edges, both signs, at 0.9134 and 0.80 m
    pose = {}
    for h in (hs, 0.80):
        worst = {}
        for j in L.HIPS_KNEES:
            for e in (20, -20, 40, -40, 59, -59):
                m = at(h=h, joint_offsets={j: float(e)})
                worst.setdefault(j, []).append((e, round(m, 4)))
        exits = {j: [e for e, m in v if m >= DEADBAND] for j, v in worst.items()}
        pose[f"{h:g}"] = {"per_joint": worst, "exits": {j: v for j, v in exits.items() if v},
                          "max": max(m for v in worst.values() for _, m in v)}
    res["pose_error_edges"] = pose
    # the observation choices, at steady state and on a ramp 0.9134 -> 0.80 -> 0.9134 (joints lag one step)
    ramp = [hs] * 3 + [0.80] * 25 + [hs] * 25
    choices = {}
    for name, pins in (("default", P), ("joint_vel=fd", P.with_(joint_vel="fd")),
                       ("last_action_cams=zero", P.with_(last_action_cams="zero")),
                       ("action_delay=1", P.with_(action_delay=1)),
                       ("hist_col15=encoded@0.80", P.with_(hist_col15=(0.80 - hs) / 0.4))):
        choices[name] = {"steady_0.9134": round(at(pins), 4), "steady_0.80": round(at(pins, h=0.80), 4),
                         "ramp_max": round(Twin.max_res(twin.run(ramp, pins=pins, follow=True)), 4)}
    res["choices"] = choices
    return res


def main() -> int:
    import torch
    from snr import netpath
    from snr.config import MODEL_1500, MODEL_1500_SHA

    torch.set_num_threads(4)
    venv = Path(sys.prefix).name
    t0 = time.time()
    doc = {"python": sys.version.split()[0], "torch": torch.__version__, "venv": venv,
           "rsl_rl_mode": None}
    doc["golden"] = gold = golden(netpath, torch)
    doc["rsl_rl_mode"] = gold["rsl_rl"]
    print(f"[{venv}] golden ({gold['rsl_rl']} rsl_rl): {gold['rows']} rows, cam {gold['cam_max_abs']:.3g}, "
          f"hip/knee {gold['hip_knee_max_abs']:.3g}, zero pattern {gold['zero_pattern_equal']} "
          f"({gold['n_zeroed']} zeroed) -> {'PASS' if gold['pass'] else 'FAIL'}")
    twin = Twin(netpath, torch, MODEL_1500, MODEL_1500_SHA)
    doc["neutral"] = neu = neutral_rows(twin)
    for h, v in neu["rows"].items():
        print(f"  neutral h={h}: first {v['first_step_max_res']:.4f} steady {v['steady_max_res']:.4f} "
              f"hips {v['res_hips']} knees {v['res_knees']} cams {v['cams']}")
    print(f"[{venv}] neutral gate (max hip/knee residual < 0.1): {neu['max_res']:.4f} -> "
          f"{'PASS' if neu['pass'] else 'FAIL'}")
    doc["gate"] = "PASS" if gold["pass"] and neu["pass"] else "FAIL"
    if "--no-sweep" not in sys.argv:
        doc["sweep"] = sw = sweep(twin)
        for k, v in sw.items():
            if isinstance(v, dict) and "exit_at" in v:
                print(f"  sweep {k}: exits the deadband at {v['exit_at']}  grid {v['grid']}")
        print(f"  sweep tile_flags: {sw['tile_flags']}")
        for h, v in sw["pose_error_edges"].items():
            print(f"  sweep pose errors h={h}: max {v['max']:.4f}; exits {v['exits']}")
        for k, v in sw["choices"].items():
            print(f"  choice {k}: {v}")
    doc["seconds"] = round(time.time() - t0, 1)
    out = RUNNER / "results" / f"a2_{venv}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"[{venv}] A2 gate {doc['gate']}  ({doc['seconds']} s) -> {out}")
    return 0 if doc["gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
