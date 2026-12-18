#!/usr/bin/env python3
"""sn3 step 4: SIM-MATCH section 2's current-sense traces, robot vs sim, through the SAME shared function (sn3_cs).

Robot: RUN-SU's board frames (derived/frames_joint.csv.gz: t_log, joint, is, en, pwm_fw), every frame of the run fed in
time order through ``sn3_cs.CurrentSense`` at its defaults (air1 OUT seeds, the "nominal B_j"); increment windows =
the union of each increment's records [t0, t0 + seconds] (moves.csv, csv clock -> log clock by clock_align.csv).
Sim: the replay's cs_series.npz (the torch mirror of the same function on the IS generator's frames, nominal B_j).

Statistics, identical on both sides, per leg and increment, over the leg's board frames inside the window:
* ``med``  -- the median of E[83 + leg] = max(g c hip, g c knee) - 0.5 over the frames where one of the leg's joints has
  gate == 1 (fully gated); NaN when there is none;
* ``t_gate`` -- seconds with the leg's max gate > 0 (frame count / board frame rate);
* per joint, ``u`` over its gate-1 frames (median), for the a_type fit (sim-only knob per joint type):
  a_type = median robot u / median sim u at a_type 1, over ups 4-6, corner and middle joints pooled per type.
Pass (SIM-MATCH section 2, ASSUMED there): per leg and up 4-6 |sim median over episodes - robot| <= 0.15; corners
(FL FR RL RR) above the middles (ML MR) in the mean over ups 4-6, on both; the downs' medians below the air level
(-0.4 = c 0.1 fully gated); t_gate within +-20 % per leg and up 4-6.

    python sn3_cs_trace.py --robot-cache robot_cs.json [--sim <replay dir> ...] [--out cs_cmp.json]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DER = Path("/home/nickmagus/krabby/sn3-data/bundle/derived")
RUN_SU = "standdrive-standup-20261207-164438"
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
CORNERS = ("FL", "FR", "RL", "RR")
MIDDLES = ("ML", "MR")
BOARD_OF_LEG = {"FL": "FRONT", "FR": "FRONT", "ML": "LEFT", "RL": "LEFT", "MR": "RIGHT", "RR": "RIGHT"}
SIM_FRAME_HZ = 19.5
AIR_LEVEL = 0.1 - 0.5
TOL_MED = 0.15
TOL_TGATE = 0.20


def _cs():
    spec = importlib.util.spec_from_file_location("sn3_cs", str(HERE / "sn3_cs.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sn3_cs"] = mod
    spec.loader.exec_module(mod)
    return mod


def inc_name(direction, level):
    return f"{direction} {level}"


def robot_windows():
    off = next(float(r["csv_minus_log_s"]) for r in csv.DictReader(open(DER / "clock_align.csv"))
               if r["run_id"] == RUN_SU)
    win = {}
    for r in csv.DictReader(open(DER / "moves.csv")):
        if r["run_id"] != RUN_SU or not r["label"].startswith("S climb "):
            continue
        parts = r["label"].split()
        key = inc_name(parts[2], int(parts[-1]))
        t0 = float(r["t0"]) - off
        win.setdefault(key, {})[r["rec_idx"]] = (t0, t0 + float(r["seconds"]))
    return {k: sorted(v.values()) for k, v in win.items()}


def robot_frames():
    """Every RUN-SU frame of the 12 pitch joints, through the shared function, in log order."""
    cs = _cs()
    f = cs.CurrentSense()
    rows = []
    with gzip.open(DER / "frames_joint.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            if r["run_id"] != RUN_SU:
                continue
            j = r["joint"]
            if j[2:] not in ("HL", "KL"):
                continue
            rows.append((float(r["t_log"]), int(r["line_no"]), j, float(r["is"] or 0), float(r["pwm_fw"] or 0),
                         int(r["en"] or 0), r["board"]))
    rows.sort(key=lambda x: (x[0], x[1]))
    out = []
    for t, _, j, is_, pwm, en, board in rows:
        f.update(j, t, is_, pwm, en)
        s = f.st[j]
        out.append((t, j, board, s.value, s.g, s.c, s.u if s.g > 0 else float("nan")))
    return out, f.constants()


def board_rate(frames, board):
    ts = sorted({fr[0] for fr in frames if fr[2] == board})
    d = np.diff(ts)
    return 1.0 / float(np.median(d[d > 0]))


def robot_stats():
    frames, const = robot_frames()
    win = robot_windows()
    rates = {b: board_rate(frames, b) for b in ("FRONT", "LEFT", "RIGHT")}
    # per board-frame state: the latest value / gate per joint (held), evaluated at each frame of the leg's board
    state = {}
    per = {}
    for t, j, board, val, g, c, u in frames:
        state[j] = (val, g, c, u)
        leg = j[:2]
        h = state.get(leg + "HL", (0.0, 0.0, 0.0, float("nan")))
        k = state.get(leg + "KL", (0.0, 0.0, 0.0, float("nan")))
        if not j.endswith("KL"):
            continue                      # one leg sample per board frame: at the leg's knee slot (after its hip)
        for key, spans in win.items():
            if any(a <= t <= b for a, b in spans):
                d = per.setdefault(key, {l: {"v": [], "n_g": 0, "u_h": [], "u_k": []} for l in LEGS})[leg]
                mg = max(h[1], k[1])
                if mg > 0:
                    d["n_g"] += 1
                if mg >= 1.0:
                    d["v"].append(max(h[0], k[0]) - 0.5)
                if h[1] >= 1.0:
                    d["u_h"].append(h[3])
                if k[1] >= 1.0:
                    d["u_k"].append(k[3])
                break
    out = {}
    for key, legs in per.items():
        out[key] = {}
        for l, d in legs.items():
            out[key][l] = {"med": st.median(d["v"]) if d["v"] else None,
                           "t_gate": d["n_g"] / rates[BOARD_OF_LEG[l]],
                           "u_hip": st.median(d["u_h"]) if d["u_h"] else None,
                           "u_knee": st.median(d["u_k"]) if d["u_k"] else None, "n_full": len(d["v"])}
    return {"constants": const, "board_rate_hz": rates, "windows": win, "stats": out}


def sim_stats(replay_dir: Path):
    rec = json.loads((replay_dir / "replay.json").read_text())
    z = np.load(replay_dir / "cs_series.npz")
    seq = [inc_name(d, l) for d, l in rec["cs"]["seq"]]
    joints = rec["cs"]["joints"]
    ih = [joints.index(l + "HL") for l in LEGS]
    ik = [joints.index(l + "KL") for l in LEGS]
    inc = z["inc"]
    fired, val, gate, u_fn, f_over = z["fired"], z["value"], z["gate"], z["u"], z["f_over"]
    N = val.shape[1]
    cells = {}
    for e in range(N):
        cells.setdefault(json.dumps(rec["env_cell"][e], sort_keys=True), []).append(e)
    res = {}
    for ck, envs in cells.items():
        r = {}
        for k_inc, name in enumerate(seq):
            m = inc == k_inc
            r[name] = {}
            for li, l in enumerate(LEGS):
                fr = fired[m][:, envs, ik[li]]                    # the leg's board frames (knee slot)
                vh, vk = val[m][:, envs, ih[li]], val[m][:, envs, ik[li]]
                gh, gk = gate[m][:, envs, ih[li]], gate[m][:, envs, ik[li]]
                mg = np.maximum(gh, gk)
                v = np.maximum(vh, vk) - 0.5
                meds, tg, uh, uk, fh, fk = [], [], [], [], [], []
                for ei in range(len(envs)):
                    sel = fr[:, ei] & (mg[:, ei] >= 1.0)
                    meds.append(float(np.median(v[sel, ei])) if sel.any() else np.nan)
                    tg.append(float((fr[:, ei] & (mg[:, ei] > 0)).sum()) / SIM_FRAME_HZ)
                    sh = fr[:, ei] & (gh[:, ei] >= 1.0)
                    sk = fr[:, ei] & (gk[:, ei] >= 1.0)
                    uh.append(float(np.median(u_fn[m][sh, envs[ei], ih[li]])) if sh.any() else np.nan)
                    uk.append(float(np.median(u_fn[m][sk, envs[ei], ik[li]])) if sk.any() else np.nan)
                    fh.append(float(np.median(f_over[m][sh, envs[ei], ih[li]])) if sh.any() else np.nan)
                    fk.append(float(np.median(f_over[m][sk, envs[ei], ik[li]])) if sk.any() else np.nan)

                def nmed(x):
                    x = [y for y in x if not np.isnan(y)]
                    return float(np.median(x)) if x else None

                r[name][l] = {"med": nmed(meds), "t_gate": nmed(tg), "u_hip": nmed(uh), "u_knee": nmed(uk),
                              "f_over_hip": nmed(fh), "f_over_knee": nmed(fk), "n_eps": len(envs)}
        res[ck] = r
    return {"a_type": rec["cs"]["a_type"], "cells": res}


def compare(robot, sim_cell):
    ups = [inc_name("up", k) for k in (4, 5, 6)]
    downs = [inc_name("down", k) for k in (5, 4, 3)]
    rows = {"med": [], "t_gate": []}
    fails = []
    for name in ups:
        for l in LEGS:
            rr, ss = robot["stats"].get(name, {}).get(l), sim_cell.get(name, {}).get(l)
            if rr is None or ss is None:
                continue
            if rr["med"] is not None and ss["med"] is not None:
                d = ss["med"] - rr["med"]
                rows["med"].append((name, l, rr["med"], ss["med"], d))
                if abs(d) > TOL_MED:
                    fails.append(f"med {name} {l} robot {rr['med']:.2f} sim {ss['med']:.2f}")
            elif (rr["med"] is None) != (ss["med"] is None):
                fails.append(f"med {name} {l} gated on one side only (robot {rr['med']}, sim {ss['med']})")
            if rr["t_gate"] > 0:
                q = ss["t_gate"] / rr["t_gate"]
                rows["t_gate"].append((name, l, rr["t_gate"], ss["t_gate"], q))
                if abs(q - 1) > TOL_TGATE:
                    fails.append(f"t_gate {name} {l} robot {rr['t_gate']:.2f} sim {ss['t_gate']:.2f}")

    def mean_group(src, group):
        x = [src[n][l]["med"] for n in ups for l in group if src.get(n, {}).get(l, {}).get("med") is not None]
        return float(np.mean(x)) if x else None

    order = {}
    for side, src in (("robot", robot["stats"]), ("sim", sim_cell)):
        c, m = mean_group(src, CORNERS), mean_group(src, MIDDLES)
        order[side] = {"corners": c, "middles": m, "ok": c is not None and m is not None and c > m}
    down_vals = {n: {l: sim_cell.get(n, {}).get(l, {}).get("med") for l in LEGS} for n in downs}
    down_ok = all(v is None or v < AIR_LEVEL for d in down_vals.values() for v in d.values())
    down_robot = {n: {l: robot["stats"].get(n, {}).get(l, {}).get("med") for l in LEGS} for n in downs}
    return {"pass": not fails and order["sim"]["ok"] and down_ok, "fails": fails, "order": order,
            "downs_sim": down_vals, "downs_robot": down_robot, "downs_below_air_sim": down_ok, "rows": rows}


def a_type_fit(robot, sim_cell):
    ups = [inc_name("up", k) for k in (4, 5, 6)]
    out = {}
    for typ, ku, kf in (("hip", "u_hip", "f_over_hip"), ("knee", "u_knee", "f_over_knee")):
        ru = [robot["stats"][n][l][ku] for n in ups for l in LEGS if robot["stats"].get(n, {}).get(l, {}).get(ku) is not None]
        sf = [sim_cell[n][l][kf] for n in ups for l in LEGS if sim_cell.get(n, {}).get(l, {}).get(kf) is not None]
        su = [sim_cell[n][l][ku] for n in ups for l in LEGS if sim_cell.get(n, {}).get(l, {}).get(ku) is not None]
        mr, mf, ms = (float(np.median(x)) if x else None for x in (ru, sf, su))
        out[typ] = {"robot_u_median": mr, "sim_f_over_rated_median": mf, "sim_u_median_at_current_a": ms,
                    "a_type_fit": (mr / mf) if (mr is not None and mf not in (None, 0.0)) else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-cache", required=True)
    ap.add_argument("--sim", nargs="*", default=[])
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    rc = Path(o.robot_cache)
    if rc.exists():
        robot = json.loads(rc.read_text())
    else:
        robot = robot_stats()
        rc.write_text(json.dumps(robot, indent=1) + "\n")
    print("robot per-leg gated medians, ups 4-6 / downs 5-3:")
    for n in ("up 4", "up 5", "up 6", "down 5", "down 4", "down 3"):
        s = robot["stats"].get(n, {})
        print(" ", n, {l: (None if s.get(l, {}).get("med") is None else round(s[l]["med"], 2)) for l in LEGS},
              "t_gate", {l: round(s.get(l, {}).get("t_gate", 0), 2) for l in LEGS})
    res = {"robot": robot["stats"], "sims": {}}
    for d in o.sim:
        sim = sim_stats(Path(d))
        for ck, cell in sim["cells"].items():
            cmp = compare(robot, cell)
            fit = a_type_fit(robot, cell)
            res["sims"][f"{d}::{ck}"] = {"a_type": sim["a_type"], "compare": cmp, "a_type_fit": fit, "stats": cell}
            print(f"{'PASS' if cmp['pass'] else 'fail'} {ck} a_type {sim['a_type']} order {cmp['order']} "
                  f"downs<air {cmp['downs_below_air_sim']} fit {{hip: {fit['hip']['a_type_fit']}, knee: "
                  f"{fit['knee']['a_type_fit']}}} nfail {len(cmp['fails'])}")
            for f in cmp["fails"][:8]:
                print("    ", f)
    if o.out:
        Path(o.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
