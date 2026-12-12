#!/usr/bin/env python3
"""sn3r1 step 4: the joint refit of FL's floor + homes, the table rise and the IMU zero on 12-07 RUN-SU, 8b runs 2-3 and
run 11 (CPU; the sims come from Kit jobs this script writes the designs for).

Parameters (theta): FL clearance (in, the 23.5-in basis of L1_CELL), FL home_h / home_k (counts, robot convention),
table rise A (in: the table top sits A x (1 - belly load fraction) above its typed loaded height), IMU zero roll /
pitch (deg, firmware frame: the IMU reads the attitude + this; physically it only moves the start tilt, true = reading -
zero). Score test only (never adopted): the other five legs' clearances.

Datasets and rows (weights = 1 / sigma):
* 12-07 RUN-SU, servo replay (sn3_replay.py --combos, cell = L1): sn3_floor_fit's 14 rows (gaps 0.25 in, tilt 0.75 deg);
* 8b runs 2-3, arm K (sn3_r11_replay.py): the 4 typed top gaps (0.25 in, measured from the risen table) and the step-N
  tilt change from the still 1-s medians (0.5 deg), both at step-N end + 1 s;
* run 11, arm K: the gyro d pitch / d roll at 3, 6, 9, 12.91 s (0.4 deg); FL's sim current-sense active share on the
  robot's FL drive pulses (target 0, sigma 0.1: the robot read FL inactive there).
Priors: A = 0.5 +- 0.15 in (Nick); IMU zero 0 +- 1 deg. Bounds: FL clear 0..3, home_h +-10, home_k -25..+10, A 0..1,
IMU zero +-2.

FL's clearance is clamped at 23.0 in (floor_clear_in: max(0, c - 0.5)), so it is SCANNED (0, 0.235, 0.5, 0.75, 1.25, 2.0,
3.0) and enters as a piecewise-linear profile; every other parameter enters linearly (central or one-sided differences
around the centre). The fit: for each FL on a 0.01-in grid, bounded linear least squares (lsq_linear) over the rest with
the priors as rows; the best FL; 1-sigma from the FL profile (delta chi2 = 1) and (A^T A)^-1 x max(1, chi2/dof) for the
rest. Verified by a replay at theta-hat (``designs --center``), never trusted from the linear model alone.

    python sn3_r11_fit.py designs --out-dir D [--center theta.json]      # writes the 4 Kit jobs' design files
    python sn3_r11_fit.py fit --runs runs.json --out fit.json             # runs.json: {"r11": dir, "b8_2": dir, ...}
    python sn3_r11_fit.py check --runs runs.json --theta fit.json         # residuals of a verification run
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "run11_replay"
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
L1 = {"mass": 159.3, "play": 7.0, "kv": [4000.0, 4000.0, 4000.0, 4000.0, 4000.0, 5522.0],
      "clear": [0.235, 1.562, 2.5, 2.125, 1.036, 0.0]}
P_NAMES = ("FL_clear", "FL_home_h", "FL_home_k", "table_rise", "imu_zero_roll", "imu_zero_pitch")
CENTER0 = {"FL_clear": 0.235, "FL_home_h": 0.0, "FL_home_k": 0.0, "table_rise": 0.0, "imu_zero_roll": 0.0,
           "imu_zero_pitch": 0.0}
FL_SCAN = (0.0, 0.235, 0.5, 0.75, 1.25, 2.0, 3.0)
#: finite-difference steps (two-sided unless the centre sits at a bound)
STEP = {"FL_home_h": 5.0, "FL_home_k": 10.0, "table_rise": 0.5, "imu_zero_roll": 0.75, "imu_zero_pitch": 0.75}
BOUNDS = {"FL_clear": (0.0, 3.0), "FL_home_h": (-10.0, 10.0), "FL_home_k": (-25.0, 10.0), "table_rise": (0.0, 1.0),
          "imu_zero_roll": (-2.0, 2.0), "imu_zero_pitch": (-2.0, 2.0)}
PRIORS = {"table_rise": (0.5, 0.15), "imu_zero_roll": (0.0, 1.0), "imu_zero_pitch": (0.0, 1.0)}
OTHER = ("FR", "ML", "MR", "RL", "RR")
OTHER_STEP = 0.5
R11_TIMES = (3.0, 6.0, 9.0, 12.91)
SIG = {"gap": 0.25, "tilt_1207": 0.75, "tilt_8b": 0.5, "tilt_r11": 0.4, "fl_cs": 0.1}
DATASETS = ("r1207", "b8_2", "b8_3", "r11")
ROBOT = {"b8_2": "robot_8b_210915.json", "b8_3": "robot_8b_212118.json", "r11": "robot_run11.json"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================================== designs
def theta_design(th: dict, label: str, other: dict | None = None) -> dict:
    clear = list(L1["clear"])
    clear[0] = float(th["FL_clear"])
    for leg, v in (other or {}).items():
        clear[LEGS.index(leg)] = float(v)
    hh = [0.0] * 6
    hk = [0.0] * 6
    hh[0] = float(th["FL_home_h"])
    hk[0] = float(th["FL_home_k"])
    return {"label": label, "clear": clear, "home_h": hh, "home_k": hk, "table_rise_in": float(th["table_rise"]),
            "imu_zero_deg": [float(th["imu_zero_roll"]), float(th["imu_zero_pitch"])], "theta": dict(th),
            "other": other or {}}


def design_set(center: dict, scan: bool = True) -> list[dict]:
    """The centre, FL's scan (the others at the centre), +- steps of the linear parameters, the other legs' +- 0.5."""
    out = [theta_design(center, "center")]
    if scan:
        for c in FL_SCAN:
            if abs(c - center["FL_clear"]) > 1e-9:
                out.append(theta_design({**center, "FL_clear": c}, f"FL_clear={c}"))
    for p, h in STEP.items():
        lo, hi = BOUNDS[p]
        for s in (+1, -1):
            v = center[p] + s * h
            if v < lo - 1e-9 or v > hi + 1e-9:          # at a bound: one-sided, the second step at 2h instead
                v = center[p] - s * 2 * h
                if v < lo - 1e-9 or v > hi + 1e-9:
                    continue
            out.append(theta_design({**center, p: v}, f"{p}={v:g}"))
    for leg in OTHER:
        c0 = L1["clear"][LEGS.index(leg)]
        steps = (+OTHER_STEP, -OTHER_STEP) if c0 >= 0.5 + OTHER_STEP else (+1.0, +1.5)   # RR (0.0): beyond the clamp
        for s in steps:
            out.append(theta_design(center, f"{leg}_clear={c0 + s:g}", other={leg: c0 + s}))
    seen, uniq = set(), []
    for d in out:
        if d["label"] not in seen:
            seen.add(d["label"])
            uniq.append(d)
    return uniq


def write_designs(out_dir: Path, center: dict, scan: bool = True, verify: bool = False, flagged: dict | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = [theta_design(center, "center")] if verify else design_set(center, scan)
    if verify and flagged:     # the score test's flagged legs, each alone and together (reported, never adopted)
        moved = {leg: L1["clear"][LEGS.index(leg)] + v["step_in"] for leg, v in flagged.items()}
        for leg, c in moved.items():
            ds.append(theta_design(center, f"{leg}_free", other={leg: max(0.0, c)}))
        if len(moved) > 1:
            ds.append(theta_design(center, "+".join(moved) + "_free", other={k: max(0.0, v) for k, v in moved.items()}))
    if verify:                 # the unidentified FL homes held at nominal (their sigma exceeds their bounds)
        ds.append(theta_design({**center, "FL_home_h": 0.0, "FL_home_k": 0.0}, "center_homes0"))
    # 12-07: sn3_replay --combos (the L1 cell + the design's keys)
    combos = [{"mass": L1["mass"], "kv": L1["kv"], "play": L1["play"], "clear": d["clear"], "home_h": d["home_h"],
               "home_k": d["home_k"], "table_rise_in": d["table_rise_in"], "imu_zero_deg": d["imu_zero_deg"]}
              for d in ds]
    (out_dir / "combos_1207.json").write_text(json.dumps(combos) + "\n")
    # 8b / run 11: sn3_r11_replay designs, arm K x1 each (+ nominal S x4 on the first round, for the report)
    kd = [{**{k: d[k] for k in ("label", "clear", "home_h", "home_k", "table_rise_in", "imu_zero_deg")}, "arm": "K",
           "reps": 1} for d in ds]
    if not verify:
        kd.append({"arm": "S", "reps": 4, "label": "S_center", **{k: ds[0][k] for k in ("clear", "home_h", "home_k",
                                                                                       "table_rise_in", "imu_zero_deg")}})
    (out_dir / "designs_k.json").write_text(json.dumps(kd) + "\n")
    (out_dir / "design_index.json").write_text(json.dumps({"center": center, "designs": ds}, indent=1) + "\n")
    return ds


# ============================================================================================== observables
def y_1207(FF, rec, e):
    return FF.sim_y(rec, e)


def y_robot_1207(FF):
    return FF.robot_y()


def series(run_dir: Path):
    rec = json.loads((run_dir / "replay.json").read_text())
    s = np.load(run_dir / "replay_series.npz")
    return rec, s


def y_8b(rec, s, e, robot):
    t = s["t"]
    te = robot["imu1s_change_end"]["t"]
    lab = rec["corner_labels"]
    g = np.array([np.interp(te, t, s["gaps"][:, e, lab.index(c)]) for c in ("FL", "FR", "RL", "RR")]) / 0.0254
    dp = np.interp(te, t, s["pitch_fw"][:, e]) - rec["start_fw_pitch_deg"][e]
    dr = np.interp(te, t, s["roll_fw"][:, e]) - rec["start_fw_roll_deg"][e]
    return np.concatenate([g, [dr, dp]])


def y_robot_8b(robot):
    g = [robot["top_gaps_in"][c] for c in ("FL", "FR", "RL", "RR")]
    return np.array(g + [robot["imu1s_change_end"]["droll_fw_deg"], robot["imu1s_change_end"]["dpitch_fw_deg"]])


def fl_pulse_mask(t, robot):
    fl = robot["drives"]["FLHL"] + robot["drives"]["FLKL"]
    m = np.zeros_like(t, dtype=bool)
    for d in fl:
        if d["t0"] >= 3.0:
            m |= (t >= d["t0"]) & (t <= d["t1"] + 0.02)
    return m


def y_r11(rec, s, e, robot):
    t = s["t"]
    out = []
    for tt in R11_TIMES:
        out += [np.interp(tt, t, s["pitch_fw"][:, e]) - rec["start_fw_pitch_deg"][e],
                np.interp(tt, t, s["roll_fw"][:, e]) - rec["start_fw_roll_deg"][e]]
    m = fl_pulse_mask(t, robot) & (t <= robot["t_last_drive_tick"])
    out.append(float((s["cs_leg"][m, e, 0] > -0.5).mean()))
    return np.array(out)


def y_robot_r11(robot):
    g = robot["gyro"]
    out = []
    for tt in R11_TIMES:
        out += [np.interp(tt, g["t"], g["dpitch_fw_deg"]), np.interp(tt, g["t"], g["droll_fw_deg"])]
    out.append(0.0)
    return np.array(out)


def weights(ds_name):
    if ds_name == "r1207":
        return np.array([1 / SIG["gap"]] * 12 + [1 / SIG["tilt_1207"]] * 2)
    if ds_name.startswith("b8"):
        return np.array([1 / SIG["gap"]] * 4 + [1 / SIG["tilt_8b"]] * 2)
    return np.array([1 / SIG["tilt_r11"]] * 8 + [1 / SIG["fl_cs"]])


def row_names(ds_name):
    if ds_name == "r1207":
        return [f"gap_{c}@up{u}" for u in (4, 5, 6) for c in ("FL", "FR", "RL", "RR")] + ["droll_fw", "dpitch_fw"]
    if ds_name.startswith("b8"):
        return [f"gap_{c}" for c in ("FL", "FR", "RL", "RR")] + ["droll_fw", "dpitch_fw"]
    return [f"{a}@{t}" for t in R11_TIMES for a in ("dpitch_fw", "droll_fw")] + ["FL_cs_on_pulses"]


def collect(runs: dict) -> dict:
    """{dataset: {"robot": y_r, "w": w, "sim": {label: y}}} from the Kit run dirs."""
    FF = _load(HERE / "sn3_floor_fit.py", "sn3_floor_fit")
    out = {}
    for ds_name, d in runs.items():
        d = Path(d)
        if ds_name == "r1207":
            rec = json.loads((d / "replay.json").read_text())
            idx = json.loads((Path(runs["_designs"]) / "design_index.json").read_text())["designs"] \
                if "_designs" in runs else None
            labels = [x["label"] for x in idx] if idx else [str(i) for i in range(rec["N"])]
            acc = {}
            for e in range(rec["N"]):       # combo-major: env e = design e % n, rep e // n (--crn pairs the reps)
                acc.setdefault(labels[e % len(labels)], []).append(y_1207(FF, rec, e))
            sim = {k: np.mean(v, axis=0) for k, v in acc.items()}
            out[ds_name] = {"robot": y_robot_1207(FF), "sim": sim}
        elif ds_name.startswith("_"):
            continue
        else:
            robot = json.loads((RES / ROBOT[ds_name]).read_text())
            rec, s = series(d)
            sim = {}
            for e, lab in enumerate(rec["env_design"]):
                if rec["env_arm"][e] != "K":
                    continue
                sim[lab] = (y_8b if ds_name.startswith("b8") else y_r11)(rec, s, e, robot)
            out[ds_name] = {"robot": (y_robot_8b if ds_name.startswith("b8") else y_robot_r11)(robot), "sim": sim}
        out[ds_name]["w"] = weights(ds_name)
        out[ds_name]["rows"] = row_names(ds_name)
    return out


# ============================================================================================== the fit
def fit(data: dict, center: dict) -> dict:
    lin = list(STEP)
    names = [n for n in DATASETS if n in data]
    W = np.concatenate([data[n]["w"] for n in names])
    yr = np.concatenate([data[n]["robot"] for n in names])
    seg = np.cumsum([0] + [len(data[n]["w"]) for n in names])

    def y_of(label):
        return np.concatenate([data[n]["sim"][label] for n in names])

    y_c = y_of("center")
    # FL profile: scan points (the centre included), sorted
    scan = {center["FL_clear"]: y_c}
    for c in FL_SCAN:
        lab = f"FL_clear={c}"
        if lab in data[names[0]]["sim"]:
            scan[c] = y_of(lab)
    xs = np.array(sorted(scan))
    Ys = np.stack([scan[x] for x in xs])

    def y_fl(c):
        return np.array([np.interp(c, xs, Ys[:, i]) for i in range(Ys.shape[1])])

    # linear Jacobian of the rest (central where both sides exist)
    J = np.zeros((len(yr), len(lin)))
    for k, p in enumerate(lin):
        pts = {}
        for lab in data[names[0]]["sim"]:
            if lab.startswith(p + "="):
                pts[float(lab.split("=")[1])] = y_of(lab)
        vs = sorted(pts)
        if len(vs) >= 2 and vs[0] < center[p] < vs[-1]:
            J[:, k] = (pts[vs[-1]] - pts[vs[0]]) / (vs[-1] - vs[0])
        elif vs:
            J[:, k] = (pts[vs[0]] - y_c) / (vs[0] - center[p])
    # priors as rows on the linear parameters
    P_rows, P_y = [], []
    for k, p in enumerate(lin):
        if p in PRIORS:
            mu, sd = PRIORS[p]
            r = np.zeros(len(lin))
            r[k] = 1.0 / sd
            P_rows.append(r)
            P_y.append((mu - center[p]) / sd)
    P_rows, P_y = np.array(P_rows), np.array(P_y)
    lo = np.array([BOUNDS[p][0] - center[p] for p in lin])
    hi = np.array([BOUNDS[p][1] - center[p] for p in lin])

    def solve(c_fl, extra_cols=None):
        y0 = y_fl(c_fl)
        A = W[:, None] * J
        b = W * (yr - y0)
        lo_, hi_ = lo, hi
        if extra_cols is not None:
            A = np.concatenate([A, W[:, None] * extra_cols], axis=1)
            lo_ = np.concatenate([lo, [-np.inf] * extra_cols.shape[1]])
            hi_ = np.concatenate([hi, [np.inf] * extra_cols.shape[1]])
        Pr = np.zeros((len(P_rows), A.shape[1]))
        Pr[:, :len(lin)] = P_rows
        AA = np.concatenate([A, Pr])
        bb = np.concatenate([b, P_y])
        r = lsq_linear(AA, bb, bounds=(lo_, hi_))
        res = AA @ r.x - bb
        return float((res ** 2).sum()), r.x, y0

    grid = np.round(np.arange(BOUNDS["FL_clear"][0], BOUNDS["FL_clear"][1] + 1e-9, 0.01), 3)
    prof = np.array([solve(c)[0] for c in grid])
    i_best = int(prof.argmin())
    c_best = float(grid[i_best])
    cost, x, y0 = solve(c_best)
    n_data0 = len(W)
    dof0 = max(1, n_data0 + len(P_rows) - (len(lin) + 1))
    inside = grid[prof <= prof[i_best] + max(1.0, prof[i_best] / dof0)]   # delta chi2 = 1, scaled like the cov
    theta = {"FL_clear": c_best, **{p: center[p] + float(x[k]) for k, p in enumerate(lin)}}
    pred = y0 + J @ x
    n_data = len(yr)
    dof = max(1, n_data + len(P_rows) - (len(lin) + 1))
    A = W[:, None] * J
    AA = np.concatenate([A, P_rows])
    cov = np.linalg.pinv(AA.T @ AA) * max(1.0, cost / dof)
    sig = {p: float(np.sqrt(cov[k, k])) for k, p in enumerate(lin)}
    sig["FL_clear"] = [float(inside.min()), float(inside.max())]
    # which dataset pins each parameter: Fisher shares (linear: per-dataset A_d^T A_d diag; FL: local slope^2 sums)
    share = {}
    for k, p in enumerate(lin):
        tot = [float(((W[seg[i]:seg[i + 1]] * J[seg[i]:seg[i + 1], k]) ** 2).sum()) for i in range(len(names))]
        pri = (1 / PRIORS[p][1]) ** 2 if p in PRIORS else 0.0
        s = sum(tot) + pri
        share[p] = {**{names[i]: tot[i] / s for i in range(len(names))}, "prior": pri / s}
    h = 0.05
    dfl = (y_fl(min(c_best + h, 3.0)) - y_fl(max(c_best - h, 0.0))) / (min(c_best + h, 3.0) - max(c_best - h, 0.0))
    tot = [float(((W[seg[i]:seg[i + 1]] * dfl[seg[i]:seg[i + 1]]) ** 2).sum()) for i in range(len(names))]
    share["FL_clear"] = {names[i]: (tot[i] / sum(tot) if sum(tot) > 0 else None) for i in range(len(names))}
    # per-dataset residuals
    per = {}
    for i, n in enumerate(names):
        sl = slice(seg[i], seg[i + 1])
        per[n] = {"rows": data[n]["rows"], "robot": yr[sl].round(3).tolist(), "sim_center": y_c[sl].round(3).tolist(),
                  "pred_fit": pred[sl].round(3).tolist(),
                  "chi2_center": float(((W[sl] * (y_c[sl] - yr[sl])) ** 2).sum()),
                  "chi2_fit_pred": float(((W[sl] * (pred[sl] - yr[sl])) ** 2).sum())}
    # score test: free one other leg's clearance at a time (its column from its +- designs)
    other = {}
    for leg in OTHER:
        pts = {}
        for lab in data[names[0]]["sim"]:
            if lab.startswith(leg + "_clear="):
                pts[float(lab.split("=")[1])] = y_of(lab)
        if not pts:
            continue
        c0 = L1["clear"][LEGS.index(leg)]
        vs = sorted(pts)
        col = ((pts[vs[-1]] - pts[vs[0]]) / (vs[-1] - vs[0]) if vs[0] < c0 < vs[-1]
               else (pts[vs[0]] - y_c) / (vs[0] - c0))
        c2, x2, _ = solve(c_best, col[:, None])
        other[leg] = {"d_chi2": cost - c2, "step_in": float(x2[-1]), "flag": bool(cost - c2 > 4.0)}
    return {"center": center, "theta_hat": theta, "sigma": sig, "chi2": cost, "dof": dof, "n_rows": n_data,
            "chi2_center": float(((W * (y_c - yr)) ** 2).sum()), "fl_profile": {"grid": grid[::10].tolist(),
            "chi2": prof[::10].round(2).tolist()}, "fl_scan_points": xs.tolist(), "fisher_share": share,
            "per_dataset": per, "free_other_leg": other, "params_linear": lin}


def check(data: dict, fitres: dict) -> dict:
    """A verification run (each dataset's 'center' = theta-hat): the true chi2 against the linear prediction."""
    names = [n for n in DATASETS if n in data]
    out = {}
    tot = 0.0
    for n in names:
        y = data[n]["sim"]["center"]
        c2 = float(((data[n]["w"] * (y - data[n]["robot"])) ** 2).sum())
        tot += c2
        out[n] = {"chi2_verified": c2, "chi2_pred": fitres["per_dataset"][n]["chi2_fit_pred"],
                  "sim": np.round(y, 3).tolist(), "robot": np.round(data[n]["robot"], 3).tolist(),
                  "rows": data[n]["rows"]}
    pred = sum(fitres["per_dataset"][n]["chi2_fit_pred"] for n in names)
    return {"per_dataset": out, "chi2_verified_data": tot, "chi2_pred_data": pred,
            "off_by": (tot - pred) / max(pred, 1e-9), "second_round": bool(abs(tot - pred) > 0.2 * pred)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("designs")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--center")
    a.add_argument("--verify", action="store_true", help="only the centre (a verification run)")
    a.add_argument("--no-scan", action="store_true")
    b = sub.add_parser("fit")
    b.add_argument("--runs", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--runs", required=True)
    c.add_argument("--theta", required=True)
    c.add_argument("--out")
    o = ap.parse_args(argv)
    if o.cmd == "designs":
        center = dict(CENTER0)
        flagged = None
        if o.center:
            fj = json.loads(Path(o.center).read_text())
            center.update(fj.get("theta_hat", {}))
            flagged = {k: v for k, v in fj.get("free_other_leg", {}).items() if v.get("flag")}
        ds = write_designs(Path(o.out_dir), center, scan=not o.no_scan, verify=o.verify, flagged=flagged)
        print(f"{len(ds)} designs around {center} -> {o.out_dir}")
        return 0
    runs = json.loads(Path(o.runs).read_text())
    data = collect(runs)
    if o.cmd == "fit":
        center = json.loads((Path(runs["_designs"]) / "design_index.json").read_text())["center"]
        res = fit(data, center)
        res["runs"] = runs
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: res[k] for k in ("theta_hat", "sigma", "chi2", "dof", "chi2_center", "free_other_leg")},
                         indent=1))
        for n, v in res["per_dataset"].items():
            print(n, f"chi2 centre {v['chi2_center']:.1f} -> fit (pred) {v['chi2_fit_pred']:.1f}")
            for r, a1, b1, c1 in zip(v["rows"], v["robot"], v["sim_center"], v["pred_fit"]):
                print(f"   {r:18s} robot {a1:+7.2f} sim {b1:+7.2f} fit {c1:+7.2f}")
        print("fisher share", json.dumps(res["fisher_share"], indent=None))
        print("FL profile", res["fl_profile"])
        return 0
    fr = json.loads(Path(o.theta).read_text())
    res = check(data, fr)
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("chi2_verified_data", "chi2_pred_data", "off_by", "second_round")}))
    for n, v in res["per_dataset"].items():
        print(n, f"verified {v['chi2_verified']:.1f} pred {v['chi2_pred']:.1f}")
        for r, a1, b1 in zip(v["rows"], v["robot"], v["sim"]):
            print(f"   {r:18s} robot {a1:+7.2f} sim {b1:+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
