#!/usr/bin/env python3
"""sn3 step 5: the EXPORTS for the laptop's runner (REQ export list; the laptop's DATA of 2026-12-10), Kit-free.

From a trained checkpoint and an eval directory (sn3_train.py --mode eval, which records the golden envs' frames):

* ``stand_net.onnx`` -- StandForward (the full forward: estimator write with E 15 = 0 for its input, the A-mask on
  E 65-82 in the current step and the 10 history frames, encoders, backbone), one input ``obs`` [batch, 1149] float32,
  one output ``a_net`` [batch, 18] float32, opset 17; parity vs torch on every golden row (ONNX reference evaluator).
* ``golden/seq_XX.json`` (schema ``sn3-golden-v0``): setup (table, rise, runner homes, knee S, L, the shared
  function's seeds B / P0 per joint and direction, as the function used them), fw3 telemetry ``lines`` (t_rx on the
  ticks' clock) from the step-N pre-roll on, and per tick ``obs`` (the runner row, BEFORE the ONNX's mask and estimator
  write), ``a_net``, ``a_stand``. Each sequence is REPLAYED here through sn3_obs.LineRunner (numpy, lines in) +
  sn3_cs.CurrentSense + the ONNX; the max abs errors vs the sim's own rows are recorded (must be <= 1e-5).
* ``sn3_export.json`` -- every key of the laptop's section 2 list with units and conventions.

    python -I sn3_export.py --ckpt MODEL.pt --eval-dir DIR --out EXPORT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
IN = 0.0254
ROOT_ABOVE_BELLY_M = 0.15875
STEP4 = EXP / "exports" / "step4"
T0_CLOCK = 100.0
#: the runner-side C SEEK homes written into the golden lines (arbitrary raw counts; count = home + OUT_SIGN x out)
GOLDEN_HOMES = {"FLHL": 3011, "FRHL": 2987, "MLHL": 3105, "MRHL": 2950, "RLHL": 3042, "RRHL": 3077,
                "FLKL": -812, "FRKL": -790, "MLKL": -805, "MRKL": -821, "RLKL": -799, "RRKL": -808}


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class NpMaps:
    """numpy count -> obs angle (rad, minus default, right knees negated), from maps.json (same rule as
    sn3_wrapper.CountMaps)."""

    def __init__(self, path=STEP4 / "maps.json"):
        m = json.loads(Path(path).read_text())
        self.hip = np.array([r[1] for r in m["hip"]["rows"]], dtype=np.float64)
        self.knee = np.array([r[1] for r in m["knee"]["rows"]], dtype=np.float64)
        self.hd = float(m["hip"]["default_rad"])
        self.kd = float(m["knee"]["default_left_rad"])
        W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
        self.S = dict(W.S_KNEE)
        self.KS = int(W.KNEE_SWITCH)

    @staticmethod
    def _interp(tab, x):
        n = tab.size - 1
        x = min(max(float(x), 0.0), float(n))
        i0 = min(int(np.floor(x)), n - 1)
        f = x - i0
        return tab[i0] * (1.0 - f) + tab[i0 + 1] * f

    def __call__(self, joint: str, out: float) -> float:
        leg, jt = joint[:2], joint[2:]
        side = -1.0 if leg in ("FR", "MR", "RR") else 1.0
        if jt == "HL":
            return float(np.float32(self._interp(self.hip, out) - self.hd))
        k = out + self.KS - self.S[leg]
        return float(np.float32((self._interp(self.knee, k) - self.kd) * side))


class NpQ:
    def __init__(self, path=STEP4 / "q_table.json"):
        d = json.loads(Path(path).read_text())
        r = np.array(d["rows"], dtype=np.float64)
        self.h, self.qh, self.qk = r[:, 0], r[:, 1], r[:, 2]
        self.lo, self.hi, self.step = float(self.h[0]), float(self.h[-1]), float(d["grid_step_m"])

    def __call__(self, h: float) -> np.ndarray:
        x = (min(max(h, self.lo), self.hi) - self.lo) / self.step
        n = self.h.size - 1
        i0 = min(int(np.floor(x)), n - 1)
        f = x - i0
        qh = self.qh[i0] * (1 - f) + self.qh[i0 + 1] * f
        qk = self.qk[i0] * (1 - f) + self.qk[i0 + 1] * f
        side = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        return np.concatenate([np.full(6, qh), qk * side]).astype(np.float32)


def onnx_runner(path):
    import onnx  # noqa: PLC0415
    from onnx.reference import ReferenceEvaluator  # noqa: PLC0415

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    ev = ReferenceEvaluator(model)
    return lambda x: ev.run(None, {"obs": np.asarray(x, dtype=np.float32)})[0], model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadband", type=float, default=0.25)
    ap.add_argument("--rate", type=float, default=0.005)
    o = ap.parse_args(argv)
    NET = _load(HERE / "sn3_net.py", "sn3_net")
    OB = _load(HERE / "sn3_obs.py", "sn3_obs")
    CS = _load(HERE / "sn3_cs.py", "sn3_cs")
    W = _load(HERE / "sn3_wrapper.py", "sn3_wrapper")
    # guards first, before anything is written (host STEP4 check item 11): the checkpoint must come from train_v2,
    # the eval must be of this checkpoint, and STEP4's q table must be the one train_v2 trained on
    ck = torch.load(o.ckpt, map_location="cpu", weights_only=False)
    ck_args = ((ck.get("infos") or {}).get("sn3") or {}).get("args") or {}
    if ck_args.get("mode") != "train" or Path(str(ck_args.get("out", ""))).resolve() != TRAINED_RUN_DIR.resolve():
        raise SystemExit(f"checkpoint {o.ckpt} is not from {TRAINED_RUN_DIR} (args.out {ck_args.get('out')!r})")
    q_sha = sha256(STEP4 / "q_table.json")
    if q_sha != TRAINED_Q_SHA:
        raise SystemExit(f"STEP4 q_table.json sha {q_sha[:16]} != the table train_v2 trained on ({TRAINED_Q_SHA[:16]})")
    ev_json = json.loads((Path(o.eval_dir) / "eval.json").read_text())
    ev_args = ev_json["args"]
    if (ev_json.get("q_table") or {}).get("sha256") != TRAINED_Q_SHA:
        raise SystemExit(f"eval {o.eval_dir} ran on q_table sha {(ev_json.get('q_table') or {}).get('sha256')!r}, not {TRAINED_Q_SHA[:16]}")
    if Path(str(ev_args.get("ckpt"))).resolve() != Path(o.ckpt).resolve():
        raise SystemExit(f"eval {o.eval_dir} is of {ev_args.get('ckpt')!r}, not {o.ckpt}")
    out = Path(o.out)
    (out / "golden").mkdir(parents=True, exist_ok=True)
    pol, est, rec = NET.build("cpu")
    pol.load_state_dict(ck["model_state_dict"], strict=True)
    fwd = NET.forward_module(pol, est).eval()
    onnx_path = out / "stand_net.onnx"
    NET.export_onnx(fwd, onnx_path, opset=17)
    run_onnx, model = onnx_runner(onnx_path)
    raw = torch.load(Path(o.eval_dir) / "golden_raw.pt", map_location="cpu", weights_only=False)
    ev = json.loads((Path(o.eval_dir) / "eval.json").read_text())
    g = raw["golden"]
    fr = g["frames"]
    ticks = g["ticks"]
    t_N0 = float(g["t_N0"])
    dt = float(g["dt"])
    maps_np = NpMaps()
    qn = NpQ()
    home = json.loads((EXP / "exports" / "step5" / "bodyhip_cam_home.json").read_text())["E17_28"]
    J = list(W.JOINTS)
    n_g = int(raw["ids"].numel())
    report = {"n_sequences": n_g, "n_ticks": len(ticks), "max_abs": {}, "per_seq": []}
    worst = {"obs_runner_vs_sim": 0.0, "a_net_onnx_vs_torch_cpu": 0.0, "a_stand_vs_sim": 0.0,
             "info_a_net_cpu_vs_sim_gpu": 0.0}
    for gi in range(n_g):
        seeds = {j: {"out": [float(raw["seeds"]["b_out"][gi, i]), float(raw["seeds"]["p_out"][gi, i])],
                     "in": [float(raw["seeds"]["b_in"][gi, i]), float(raw["seeds"]["p_in"][gi, i])]}
                 for i, j in enumerate(J)}
        # ---- lines
        lines = []
        for k in range(len(fr["t"])):
            t_rx = T0_CLOCK + (float(fr["t"][k]) - t_N0)
            fb = fr["fired"][k][gi]
            vals = {key: {j: float(fr[key][k][gi][i]) for i, j in enumerate(J)} for key in ("out", "is", "pwm", "en")}
            for b, board in enumerate(OB.BOARDS):
                if bool(fb[b]):
                    imu = tuple(float(x) for x in fr["imu"][k][gi]) if board == "FRONT" else None
                    lines.append([round(t_rx, 6), OB.frame_lines(board, vals["out"], vals["is"], vals["pwm"],
                                                                 vals["en"], GOLDEN_HOMES, imu=imu)])
        lines.sort(key=lambda x: x[0])
        # ---- replay through the numpy runner
        cs = CS.CurrentSense()
        for j in J:
            cs.set_seed(j, "out", *seeds[j]["out"])
            cs.set_seed(j, "in", *seeds[j]["in"])
        lr = OB.LineRunner(maps_np, cs, GOLDEN_HOMES, home)
        lr.reset()
        tab = float(raw["table_in"][gi])
        rise = float(raw["rise_in"][gi])
        h_start = tab * IN + ROOT_ABOVE_BELLY_M
        h_cmd = h_start + rise * IN
        li = 0
        last_a = np.zeros(18, dtype=np.float32)
        tick_out = []
        e = {k_: 0.0 for k_ in worst}
        for kt, tk in enumerate(ticks):
            t_tick = T0_CLOCK + kt * dt
            while li < len(lines) and lines[li][0] <= t_tick:
                lr.feed(lines[li][0], lines[li][1])
                li += 1
            h_lim = min(h_start + o.rate * (kt + 1) * dt, h_cmd)   # step-first
            row = lr.build(h_lim, last_a)
            sim_row = tk["obs"][gi].numpy()
            e["obs_runner_vs_sim"] = max(e["obs_runner_vs_sim"], float(np.abs(row - sim_row).max()))
            with torch.no_grad():
                a_t = fwd(torch.from_numpy(row)[None])[0].numpy()
            a_o = run_onnx(row[None])[0]
            a_sim = tk["a_net"][gi].numpy()
            e["a_net_onnx_vs_torch_cpu"] = max(e["a_net_onnx_vs_torch_cpu"], float(np.abs(a_o - a_t).max()))
            e["info_a_net_cpu_vs_sim_gpu"] = max(e["info_a_net_cpu_vs_sim_gpu"], float(np.abs(a_t - a_sim).max()))
            r = np.clip(a_t[6:], -1.0, 1.0)
            r = np.where(np.abs(r) < o.deadband, 0.0, r)
            a_st = np.zeros(18, dtype=np.float32)
            a_st[6:] = qn(h_lim) + r
            e["a_stand_vs_sim"] = max(e["a_stand_vs_sim"], float(np.abs(a_st - tk["a_stand"][gi].numpy()).max()))
            last_a = a_st
            tick_out.append({"t": round(t_tick, 6), "h_lim": h_lim, "obs": [float(x) for x in row],
                             "a_net": [float(x) for x in a_t], "a_stand": [float(x) for x in a_st]})
        for k_ in worst:
            worst[k_] = max(worst[k_], e[k_])
        draws = {k_: v[gi].tolist() for k_, v in raw["draws"].items()}
        doc = {"schema": "sn3-golden-v0",
               "setup": {"table_in": tab, "rise_in": rise, "h_start_m": h_start, "h_cmd_m": h_cmd,
                         "homes": GOLDEN_HOMES, "knee_S": dict(W.S_KNEE), "L": 150, "cs_seeds": seeds,
                         "cs_G": CS.G, "cs_alpha": dict(CS.ALPHA), "limiter_rate_m_s": o.rate, "tick_dt_s": dt,
                         "t_tick0": T0_CLOCK, "deadband": o.deadband,
                         "notes": "lines start at the builder / function reset (the 0.12-s pre-roll before tick 0); "
                                  "feed every line with t_rx <= a tick's t before that tick; seeds before the first "
                                  "line; obs = the runner row BEFORE the ONNX's mask and estimator write; a_stand "
                                  "= q18(h_lim) + deadband(clamp(a_net[6:], +-1), 0.25), cams 0; tick 0 uses "
                                  "h_lim = min(h_start + 0.005 x 0.02, h_cmd) (step-first) and last action 0",
                         "sim_draws": draws},
               "lines": lines, "ticks": tick_out,
               "replay_max_abs": e}
        (out / "golden" / f"seq_{gi:02d}.json").write_text(json.dumps(doc) + "\n")
        report["per_seq"].append({"seq": gi, **e, "n_lines": len(lines)})
    report["max_abs"] = worst
    report["pass_1e-5"] = all(v <= 1e-5 for k_, v in worst.items() if not k_.startswith("info_"))
    report["golden_values"] = ("obs = the numpy LineRunner row from the lines (float32); a_net = the torch CPU float32 "
                               "forward on it; a_stand from that a_net; the sim ran the same net on the GPU (TF32), "
                               "its a_net differs by info_a_net_cpu_vs_sim_gpu")
    report["onnx"] = {"path": str(onnx_path), "sha256": sha256(onnx_path), "opset": int(model.opset_import[0].version),
                      "inputs": [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                                 for i in model.graph.input],
                      "outputs": [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                                  for i in model.graph.output]}
    report["ckpt"] = {"path": o.ckpt, "sha256": sha256(o.ckpt), "iter": ck.get("iter")}
    report["eval_dir"] = o.eval_dir
    (out / "golden_report.json").write_text(json.dumps(report, indent=1) + "\n")
    write_keys(out, ev, ck, report, o, CS, W)
    print(json.dumps({k: report[k] for k in ("n_sequences", "n_ticks", "max_abs", "pass_1e-5", "onnx")}, indent=1))
    return 0 if report["pass_1e-5"] else 1


# the q table train_v2 trained on (exports/step4/q_table.json at 7bb27eff, mtime 11:33:48 before the 12:04:09 launch)
TRAINED_Q_SHA = "6fe94e38022a1f531bc8084c1f5d66eff0864db64416b5155dc5ed986ab08b9b"
TRAINED_RUN_DIR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/sn3_real/train_v2")

def write_keys(out: Path, ev: dict, ck: dict, report: dict, o, CS, W):
    """sn3_export.json: every key of the laptop's DATA section 2 list, with units and conventions."""
    import shutil  # noqa: PLC0415

    q_sha = sha256(STEP4 / "q_table.json")     # checked against TRAINED_Q_SHA at the top of main()
    for name in ("q_table.json", "maps.json"):
        shutil.copyfile(STEP4 / name, out / name)
    shutil.copyfile(HERE / "sn3_cs.py", out / "sn3_cs.py")
    probe = json.loads((EXP / "results" / "step5_probe" / "probe_summary.json").read_text())
    home = json.loads((EXP / "exports" / "step5" / "bodyhip_cam_home.json").read_text())
    q = json.loads((STEP4 / "q_table.json").read_text())
    n0 = ev.get("n0_band") or {}
    hl = ev.get("hip_label_teacher") or {}
    cs = CS.CurrentSense()
    keys = {
        "schema": "sn3-export-v0",
        "plant": "A15+B_hw1124 + L1 (Nick 2026-12-10)",
        "onnx": {"path": "stand_net.onnx", "sha256": report["onnx"]["sha256"], "opset": report["onnx"]["opset"],
                 "input": "obs [batch, 1149] float32 (the runner's ENV-layout row)", "output": "a_net [batch, 18] float32",
                 "full_forward": True,
                 "forward": "est = estimator(obs[:, 0:75] with col 15 = 0); x = obs with E 65-82 = 0 in the current step "
                            "and in the 10 history frames (259 + 89 j + 65..82) and E 207-215 = est; a_net = "
                            "actor(x, hist_encoding=True). The runner passes its row unmasked, E 207-215 = 0."},
        "checkpoint": {"path": o.ckpt, "sha256": report["ckpt"]["sha256"], "iter": report["ckpt"]["iter"]},
        "golden_folder": "golden/", "golden_schema": "sn3-golden-v0", "golden_report": "golden_report.json",
        "joint_names": probe["joint_names"], "action_joint_names": probe["action_joint_names"],
        "obs_joint_order_E17_64": "E 17-28 Body_Hip / CamShaft pairs FL FR ML MR RL RR; E 29-34 hips FL FR ML MR RL RR; "
                                  "E 35-40 knees (same order, right knees negated); velocities +24",
        "h0": q["h0_m"], "height_obs_scale": q["height_obs_scale"],
        "e15": "E 15 = (h_lim - h0) / height_obs_scale, current row only; history frames hold 0",
        "q": {"file": "q_table.json", "sha256": q_sha, "trained_on_sha256": TRAINED_Q_SHA, "schema": q["schema"], "h_range_m": q["h_range_m"], "grid_step_m": q["grid_step_m"],
              "columns": q["columns"], "node_at_h0_has_q0": False,
              "note": "h0 = 0.9134 lies outside the table's range; q is absolute about the mid-stroke defaults"},
        "maps": {"file": "maps.json", "per": "joint TYPE (one hip table over out 0..1069, one knee table over "
                                             "k = out + knee_switch_count - S[leg], 0..785); per leg only via S",
                 "knee_S": dict(W.S_KNEE), "angle_convention": "knee angles LEFT convention for every leg; the obs "
                 "column and the action of FR, MR, RR knees are -left (the runner negates them)"},
        "knee_switch_count": int(W.KNEE_SWITCH),
        "deadband": float(o.deadband), "deadband_rule": "after clamp(a_net[6:18], +-1): r <- 0 where |r| < 0.25; hips "
                                                        "and knees only; cams not executed",
        "a_stand": "a_stand[0:6] = 0 (cams); a_stand[6:18] = q18(h_lim) + deadband(clamp(a_net[6:18], +-1))",
        "command_rise_in": [2.0, 4.0], "command_rule": "h_cmd = h_start + rise (in) x 0.0254, rise in [2, 4] belly inches, "
                                                       "fixed for step N; h_start = table_in x 0.0254 + 0.15875 m",
        "t_end_s": 5.0,
        "limiter_rate_m_s": float(o.rate), "limiter_step_first": True,
        "limiter_rule": "STEP-FIRST, as the trainer runs: tick k (0.02 s apart, k = 0 at step N's first tick) uses h_lim_k = "
                        "min(h_start + 0.005 x 0.02 (k + 1), h_cmd) (sh_core's order). (Step-last would be "
                        "min(h_start + 0.005 x 0.02 k, h_cmd); not used.) Re-exported at DONE if the trainer changes",
        "goal_rule": "each T line (>= 0.10 s apart; 0.109 s in training) sends the PREVIOUS tick's a_stand[6:18] -> "
                     "hw1124 angle -> out counts as the 12 goals; envelope clamp per IO-MAP section 2",
        "n0_band": {"joints": n0.get("joints"), "lo": n0.get("lo"), "hi": n0.get("hi"), "n0_band_units": "action",
                    "definition": "a_stand - q18(h_start) per joint, over the first 1 s of N0 from reset (motors off, "
                                  "h_lim HELD at h_start, frames live), all student eval episodes ("
                                  f"{ev['args']['n_nominal']} nominal + {ev['args'].get('n_fit', 0)} fitted-plant + "
                                  f"{ev['args']['n_spread']} box draws); then reset() before step N"},
        "lowest_hip_label": hl.get("min"), "lowest_hip_label_units": "action (hip residual, pre-deadband)",
        "hip_label_percentiles": hl,
        "tile_flags": home["tile_flags_E11_12"],
        "bodyhip_cam_E17_28": home["E17_28"], "bodyhip_cam_E41_52": home["E41_52"],
        "current_sense": {"file": "sn3_cs.py", "sha256": sha256(out / "sn3_cs.py"), "constants": cs.constants(),
                          "adapter": "reset(); update(joint, t, is_, pwm, en) on every board frame (pwm = pwmR - pwmL, "
                                     "fw sign); joint_value(joint); leg_values(legs) -> [max(hip, knee) - 0.5]; "
                                     "set_seed(joint, 'out'|'in', B, P0)",
                          "alpha": cs.constants()["alpha"], "G": cs.G,
                          "t_d_start": "t0 = the time of the first DRIVEN frame of a stretch (en 1 and |pwm| >= 60); a "
                                       "sign change starts a new stretch",
                          "frame_below_60_inside_a_move": "ends the stretch: state reset, value 0 (leg value -0.5 if "
                                                          "both joints stopped)",
                          "P": "the mean |pwm| of the same K frames as the IS mean (K-frame boxcar), not per frame",
                          "K": "6; 8 on the LEFT / RIGHT knees (RLKL MLKL RRKL MRKL); FRONT knees 6",
                          "seed_min_frames": CS.SEED_MIN_FRAMES},
        "input_contract": {
            "runner_applies_mask": False, "last_action_cols_10_17": "zero", "scan_refresh_ticks": 1,
            "scan_rule": "E 89-196 = clip(h_lim - 0.3, -1, 1) every tick",
            "history_refill_ticks": [0, 1],
            "history_rule": "tick 0 sees zeros; after building ticks 0 and 1 all 10 frames are set to that tick's frame; "
                            "from tick 2 a normal push (frames oldest first, 89 wide = E 0-88 with col 15 = 0)",
            "base_lin_vel_E197_199": 0.0, "E206": 100.0, "E5_10_13_14_16": 0.0,
            "E0_2": "[-0.25 gx, -0.25 gy, +0.25 gz] of the FRONT IMU (fw frame, rad/s)",
            "E3_4": "[-roll_fw, -pitch_fw] rad, roll_fw = atan2(ay, az), pitch_fw = atan2(-ax, hypot(ay, az))",
            "E53_64": "0.05 x (angle(newest frame) - angle(previous frame of that board)) / (max(1, round(gap / "
                      "0.051)) x 0.051), gap = their t_rx difference; 0 until the board has two frames",
            "E65_74": "the previous tick's a_stand cols 0-9 (E 65-70 = 0: cams), 0 on tick 0",
            "E83_88": "the shared function's leg values, held between frames",
            "frames_used": "a tick uses every line with t_rx <= the tick's t",
            "reset": "reset() clears the history, the tick counter, the last action and the function's stretches; "
                     "the goldens start at reset with each board's lines from the 0.12-s pre-roll"},
        "envelope": {"hips": [175, 650], "knees": [175, 380], "rising_hip": "goal > current out -> goal <= 755 - L "
                     "(605 at L 150), judged against the current out (Q-ENVELOPE)"},
    }
    keys["answers_laptop_section7"] = {
        "Q-BODYHIP": "E 17-28 and E 41-52 all 0: Body_Hip at its cam-0 crank value IS 0 (crank atan2(K sin 0, 1 + K cos 0) "
                     "= 0, and every Body_Hip / CamShaft default is 0; sn3_train --mode probe).",
        "Q-SCAN": "clip(h_lim - 0.3, -1, 1) every tick, from the limited command (not the raw command, not held).",
        "Q-HIST": "Yes: tick 0 sees zeros; ticks 0 and 1 refill all 10 frames; limiter_step_first TRUE (tick 0 uses "
                  "h_lim = min(h_start + 0.005 x 0.02, h_cmd)).",
        "Q-TILE": "(0, 1) 'flat': the sn3 env itself reads (0, 1) on every env (probe), and the fine-tune fed (0, 1).",
        "Q-RIGHTKNEE": "maps.json takes LEFT-convention knee angles for every leg; the runner negates the right knees "
                       "(FR, MR, RR) in E 35-40 / E 59-64 and in action cols 13, 15, 17.",
        "Q-N0": "with h_lim HELD at h_start (motors off), over the first 1 s from reset; then reset() before step N.",
        "Q-ENVELOPE": "rising judged against the current out: a hip goal above the joint's current out is capped at "
                      "755 - L (605 at L 150); otherwise 650 (sn3_wrapper.LeadServo.clamp_goals)."}
    (out / "sn3_export.json").write_text(json.dumps(keys, indent=1) + "\n")
    return keys


if __name__ == "__main__":
    raise SystemExit(main())
