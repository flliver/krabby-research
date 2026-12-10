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
    out = Path(o.out)
    (out / "golden").mkdir(parents=True, exist_ok=True)
    pol, est, rec = NET.build("cpu")
    ck = torch.load(o.ckpt, map_location="cpu", weights_only=False)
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
            h_lim = min(h_start + o.rate * kt * dt, h_cmd)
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
                                  "h_lim = h_start and last action 0",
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
    print(json.dumps({k: report[k] for k in ("n_sequences", "n_ticks", "max_abs", "pass_1e-5", "onnx")}, indent=1))
    return 0 if report["pass_1e-5"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
