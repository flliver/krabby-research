#!/usr/bin/env python3
"""sn3 step 4: joint fit to the 12-07 stand-up of SIM-MATCH's FITTED knobs -- row 17's six per-leg floors (toe clearance
at the hover, in) and section 2's sim-only IS gain a_type (hip) -- plus, where the run perturbs them, row 11's per-leg
series spring kv inside its stated 4-8 kN/m (setting a row's value inside its range).

Input: a replay dir from ``sn3_replay.py --combos`` where each plant cell has a base clearance vector and six
single-leg +STEP perturbations (several reps each; the run's cs_series.npz has F_m / F_rated at a_type 1).
Observables (medians over reps):
* 12 belly corners (FL FR RL RR after ups 4-6, in) and the roll / pitch change (firmware frame, deg) -- as sn3_floor_fit;
* 18 hip loads: per leg and up 4-6, the median F_m / F_rated over the hip's gate-1 frames, against the robot's median
  u over its gate-1 frames (sn3_cs_trace, the shared function at air1), model ``robot u = a_hip x sim F_m / F_rated``
  (a leg-up with no gate-1 frame on either side is left out).
Weights: 1 / 0.25 in (gaps), 1 / 0.75 deg (tilt), 1 / 0.10 (u: G 1.5 x 0.1 = the 0.15 trace band).
Alternating least squares: a_hip by the closed-form scale given the floors; the floors by bounded linear least squares
given a_hip; 30 rounds. The fit is re-run in sim (never trusted from the linear model).

    python sn3_joint_fit.py <sens dir> --robot-cache robot_cs.json [--out fit.json]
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


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(HERE / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FF = _load("sn3_floor_fit")
TR = _load("sn3_cs_trace")
LEGS = TR.LEGS
UPS = ("up 4", "up 5", "up 6")
W_U = 1 / 0.10
CLEAR_LO, CLEAR_HI = 0.0, 2.5
KV_LO, KV_HI = 4.0, 8.0          # kN/m, SIM-MATCH row 11


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sens")
    ap.add_argument("--robot-cache", required=True)
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    d = Path(o.sens)
    rec = json.loads((d / "replay.json").read_text())
    robot = json.loads(Path(o.robot_cache).read_text())
    sim = TR.sim_stats(d)["cells"]
    y_r = FF.robot_y()
    u_keys = [(n, l) for n in UPS for l in LEGS]
    u_r = np.array([robot["stats"][n][l]["u_hip"] if robot["stats"][n][l]["u_hip"] is not None else np.nan
                    for n, l in u_keys])
    # group envs: plant cell (all but clear / kv) -> parameter vector (clear 6 in, kv 6 kN/m) -> env ids
    def pvec(cell):
        kv = cell["kv"] if isinstance(cell["kv"], list) else [cell["kv"]] * 6
        return list(cell["clear"]) + [x / 1000.0 for x in kv]

    groups = {}
    for e, cell in enumerate(rec["env_cell"]):
        pk = json.dumps({k: v for k, v in cell.items() if k not in ("clear", "kv")}, sort_keys=True)
        groups.setdefault(pk, {}).setdefault(json.dumps(pvec(cell)), []).append(e)
    lo = np.array([CLEAR_LO] * 6 + [KV_LO] * 6)
    hi = np.array([CLEAR_HI] * 6 + [KV_HI] * 6)
    names = [f"clear_{l}" for l in LEGS] + [f"kv_{l}" for l in LEGS]
    out = []
    for pk, designs in groups.items():
        dk = list(designs)
        P = [np.array(json.loads(k)) for k in dk]
        base_i = max(range(len(dk)), key=lambda i: sum(int((np.abs(c - P[i]) > 1e-9).sum() == 1) for c in P))
        base = P[base_i]

        def obs(i):
            envs = designs[dk[i]]
            y = np.median(np.stack([FF.sim_y(rec, e) for e in envs]), axis=0)
            st = sim[json.dumps(rec["env_cell"][envs[0]], sort_keys=True)]
            f = np.array([st[n][l]["f_over_hip"] if st[n][l]["f_over_hip"] is not None else np.nan for n, l in u_keys])
            return y, f

        y0, f0 = obs(base_i)
        npar = len(base)
        Jy = np.zeros((14, npar))
        Jf = np.zeros((18, npar))
        free = np.zeros(npar, dtype=bool)
        for i, c in enumerate(P):
            if i == base_i:
                continue
            diff = c - base
            if int((np.abs(diff) > 1e-9).sum()) != 1:
                continue
            k = int(np.argmax(np.abs(diff)))
            step = float(diff[k])
            y, f = obs(i)
            Jy[:, k] = (y - y0) / step
            Jf[:, k] = np.nan_to_num((f - f0) / step)
            free[k] = True
        ok = ~np.isnan(u_r) & ~np.isnan(f0)
        w_y = np.array([FF.W_GAP] * 12 + [FF.W_TILT] * 2)
        lo_d = np.where(free, lo - base, -1e-12)
        hi_d = np.where(free, hi - base, 1e-12)
        dlt = np.zeros(npar)
        a = 0.15
        for _ in range(40):
            f = f0 + Jf @ dlt
            a = float(np.dot(f[ok], u_r[ok]) / max(np.dot(f[ok], f[ok]), 1e-9))
            A = np.vstack([w_y[:, None] * Jy, W_U * a * Jf[ok]])
            b = np.concatenate([w_y * (y_r - y0), W_U * (u_r[ok] - a * f0[ok])])
            dlt = lsq_linear(A, b, bounds=(lo_d, hi_d)).x
        y_fit = y0 + Jy @ dlt
        f_fit = f0 + Jf @ dlt
        cost = lambda yy, ff, aa: float(((w_y * (yy - y_r)) ** 2).sum() + ((W_U * (aa * ff[ok] - u_r[ok])) ** 2).sum())
        a0 = float(np.dot(f0[ok], u_r[ok]) / max(np.dot(f0[ok], f0[ok]), 1e-9))
        fit = base + dlt
        out.append({"cell": json.loads(pk), "free": [n for n, fr in zip(names, free) if fr],
                    "base": dict(zip(names, base.round(3).tolist())),
                    "clear_fit_in": fit[:6].round(3).tolist(), "kv_fit_n_per_m": (fit[6:] * 1000).round(0).tolist(),
                    "a_hip_fit_on_force": a, "a_hip_at_base_on_force": a0,
                    "cost_base": cost(y0, f0, a0), "cost_fit": cost(y_fit, f_fit, a),
                    "pred_gaps": y_fit[:12].round(2).tolist(), "pred_tilt_fw": y_fit[12:].round(2).tolist(),
                    "pred_u_hip": {f"{n}/{l}": round(a * float(f_fit[k]), 3) for k, (n, l) in enumerate(u_keys) if ok[k]},
                    "robot_u_hip": {f"{n}/{l}": round(float(u_r[k]), 3) for k, (n, l) in enumerate(u_keys) if ok[k]},
                    "Jy": Jy.round(3).tolist(), "Jf": Jf.round(3).tolist()})
    out.sort(key=lambda r: r["cost_fit"])
    res = {"robot_y": y_r.round(3).tolist(), "weights": {"gap_in": 0.25, "tilt_deg": 0.75, "u": 0.10},
           "bounds_in": [CLEAR_LO, CLEAR_HI], "cells": out}
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1) + "\n")
    for r in out:
        print(f"{r['cell']} free {len(r['free'])} cost {r['cost_base']:.1f}->{r['cost_fit']:.1f} a(force) "
              f"{r['a_hip_at_base_on_force']:.3f}->{r['a_hip_fit_on_force']:.3f} clear {r['clear_fit_in']} kv "
              f"{r['kv_fit_n_per_m']} gaps {r['pred_gaps']} tilt {r['pred_tilt_fw']}")
        print("    u pred", r["pred_u_hip"])
    print("    u robot", out[0]["robot_u_hip"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
