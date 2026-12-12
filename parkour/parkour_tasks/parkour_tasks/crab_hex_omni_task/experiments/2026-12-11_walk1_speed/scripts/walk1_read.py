#!/usr/bin/env python3
"""walk1 read-out (CPU, numpy): the per-cell table from walk1_sweep.py's json/npz.

    python3 walk1_read.py --root /home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/walk1 --out results/

Per cell (64 envs):
* success ("a few steps") = no fall (hold or walker), forward progress dx >= 0.3 m (root x, world = the pinned spawn
  heading, handover -> last step), and STANDING at the end (alive, tilt <= 20 deg, root >= 0.60 m above the surface);
* dx median; speed ratio = median over envs of the mean world-x root velocity over walk seconds 3-10 / v;
* tilt p95 (deg), pooled over alive env-steps from handover to the end;
* stance rod-force demand: hip / knee |F| (N) via sh_kin.rod_forces (coupled, measured leg) on the walk phase's alive
  env-steps of feet carrying > 50 N, p50 / p90; flag = p50 > 500 N (the rods' rating). The sim does not enforce rod
  drive force (applied_torque is the implicit-actuator estimate).
The answer: per arm, the gravel speeds with success >= 0.90.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXPS = HERE.parents[1]
TASKS = EXPS.parents[1]
SH_KIN = EXPS / "2026-10-13_stand_height" / "scripts" / "sh_kin.py"
PHASES = TASKS / "crab_hex_forward_task" / "config" / "crab_hex" / "crab_hex_phases.py"
DX_MIN, TILT_MAX, H_MIN, STANCE_N, RATED_N, SUCCESS_LINE = 0.3, 20.0, 0.60, 50.0, 500.0, 0.90


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sh_kin():
    """sh_kin under the A15+B_hw1124 plant: KRABBY_PLANT expanded by crab_hex_phases.activate_phase (this process)."""
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    os.environ["KRABBY_PLANT"] = "A15+B_hw1124"
    ph = load(PHASES, "_walk1_phases")
    applied = ph.activate_phase(os.environ)
    kin = load(SH_KIN, "_walk1_sh_kin")
    if not kin.HW_LEG:
        raise SystemExit("sh_kin did not load the measured leg")
    return kin, applied


def cell_rows(js: dict, z, kin) -> list[dict]:
    pe = js["per_env"]
    grp = np.asarray(pe["group"])
    steps = js["timeline_steps"]
    dt = float(js["step_dt"])
    n_pre, n_walk = steps["pre"], steps["walk"]
    alive = z["alive"]
    tilt = z["tilt_deg"]
    pos = z["root_pos"]
    rows = []
    for g, cell in enumerate(js["cells"]):
        m = grp == g
        fell = np.asarray(pe["fell_hold"])[m] | (np.asarray(pe["fell_step"])[m] >= 0)
        end_alive = np.asarray(pe["end_alive"])[m]
        dx = np.asarray(pe["dx_m"])[m]
        stand = end_alive & (np.asarray(pe["tilt_end_deg"])[m] <= TILT_MAX) & (np.asarray(pe["h_surf_end_m"])[m] >= H_MIN)
        ok = (~fell) & (dx >= DX_MIN) & stand
        a = alive[:, m]
        tl = tilt[:, m][a]
        # speed: walk seconds 3-10
        s0, s1 = n_pre + min(int(round(3.0 / dt)), n_walk // 2), n_pre + n_walk  # smoke's 2 s walk: second half
        vx = (pos[s1 - 1, m, 0] - pos[s0, m, 0]) / ((s1 - 1 - s0) * dt)
        aw = alive[s0:s1, m].all(axis=0)
        v = float(cell["v"])
        # rod forces, walk phase, alive, stance feet
        w = slice(n_pre, n_pre + n_walk)
        side = np.asarray(kin.SIDE)
        th = z["q_hip"][w][:, m].astype(float)
        tk = z["q_knee"][w][:, m].astype(float) * side
        tau_h = z["tau_hip"][w][:, m].astype(float)
        tau_k = z["tau_knee"][w][:, m].astype(float) * side
        fh, fk = kin.rod_forces(th, tk, tau_h, tau_k)
        st = (z["foot_f"][w][:, m] > STANCE_N) & alive[w][:, m][..., None]
        fh, fk = np.abs(np.asarray(fh))[st], np.abs(np.asarray(fk))[st]

        def pct(x, p):
            return float(np.percentile(x, p)) if x.size else float("nan")

        rows.append({
            "arm": cell["arm"], "v": v, "n": int(m.sum()), "success": float(ok.mean()), "falls": int(fell.sum()),
            "standing_end": float(stand.mean()), "dx_median_m": float(np.median(dx)),
            "dx_p10_m": float(np.percentile(dx, 10)),
            "speed_ratio_median": (float(np.median(vx[aw])) / v) if aw.any() and v > 0 else float("nan"),
            "tilt_p95_deg": pct(tl, 95),
            "hip_rod_n": {"p50": pct(fh, 50), "p90": pct(fh, 90)},
            "knee_rod_n": {"p50": pct(fk, 50), "p90": pct(fk, 90)},
            "hip_flag_over_500n": bool(pct(fh, 50) > RATED_N),
            "stance_samples": int(st.sum()),
        })
    return rows


def answer(gravel: list[dict]) -> dict:
    out = {}
    for arm in ("Z", "C"):
        out[arm] = [{"v": r["v"], "success": r["success"], "hip_p50_n": r["hip_rod_n"]["p50"],
                     "hip_flag": r["hip_flag_over_500n"]}
                    for r in gravel if r["arm"] == arm and r["success"] >= SUCCESS_LINE]
    if out["Z"]:
        best = max(x["v"] for x in out["Z"])
        out["sentence"] = f"yes at {best:.2f} m/s"
    elif out["C"]:
        out["sentence"] = "only with the command trick"
    else:
        out["sentence"] = "no speed works"
    return out


def fmt_table(rows: list[dict], title: str) -> str:
    s = [f"**{title}**", "",
         "| arm | v (m/s) | success | falls | standing at end | dx median (p10) m | speed ratio | tilt p95 deg | "
         "hip rod p50 / p90 N | knee rod p50 / p90 N | hip > 500 N |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s.append(f"| {r['arm']} | {r['v']:.2f} | {r['success']:.2f} | {r['falls']}/{r['n']} | {r['standing_end']:.2f} | "
                 f"{r['dx_median_m']:.2f} ({r['dx_p10_m']:.2f}) | {r['speed_ratio_median']:.2f} | {r['tilt_p95_deg']:.1f} | "
                 f"{r['hip_rod_n']['p50']:.0f} / {r['hip_rod_n']['p90']:.0f} | "
                 f"{r['knee_rod_n']['p50']:.0f} / {r['knee_rod_n']['p90']:.0f} | "
                 f"{'FLAG' if r['hip_flag_over_500n'] else '-'} |")
    return "\n".join(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    kin, applied = sh_kin()
    root = Path(o.root)
    res = {"plant_expansion": applied, "rules": {"dx_min_m": DX_MIN, "tilt_max_deg": TILT_MAX, "h_min_m": H_MIN,
                                                 "stance_n": STANCE_N, "rated_n": RATED_N, "success_line": SUCCESS_LINE}}
    md = []
    for key, rel in (("gravel", "gravel/walk1_gravel_sweep"), ("flat", "flat/walk1_flat_sweep"),
                     ("anchor", "anchor/walk1_flat_anchor"), ("smoke", "smoke/walk1_gravel_smoke")):
        jp = root / f"{rel}.json"
        if not jp.is_file():
            continue
        js = json.loads(jp.read_text())
        if not js.get("complete"):
            raise SystemExit(f"{jp}: incomplete")
        z = np.load(root / f"{rel}.npz")
        rows = cell_rows(js, z, kin)
        res[key] = {"rows": rows, "asserts": js["asserts"], "all_asserts_pass": js["all_asserts_pass"],
                    "source": str(jp), "wall_s": js.get("wall_s")}
        md.append(fmt_table(rows, key))
    if "gravel" in res:
        res["answer"] = answer(res["gravel"]["rows"])
        md.append("Answer: " + res["answer"]["sentence"])
    outp = Path(o.out)
    outp.mkdir(parents=True, exist_ok=True)
    (outp / "walk1_table.json").write_text(json.dumps(res, indent=1))
    (outp / "walk1_table.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
