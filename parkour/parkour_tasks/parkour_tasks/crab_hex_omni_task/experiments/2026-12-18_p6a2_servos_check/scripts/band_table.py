#!/usr/bin/env python3
"""P6a2 PR D: the DRAFT provisional band table (plan section 4, "Provisional bands"; DESIGN decision 6), read from the
code that draws each part, so the table cannot drift from the draws: the duty law's priors (``duty_actuator.py``, PR B),
the hip pin widths (``pin_knobs.py``, PR A, u widened here), the contract's sensor and bus bands
(``firmware/stm/obs_contract.json``, PR C) and sn3's scenario draws. P6b replaces the numbers and owns G1.

Each row: part, joint or scope, centre, low, high, the draw's shape, its source (as the code states it), and ``pilot?``:
whether step 9's pilot may move it (``yes`` = the pilot reads it directly; ``maybe`` = the pilot's result bears on it).

  python3 band_table.py [--out ../results/bands_draft.md]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parents[1]
TASKS = EXPS.parents[1]
REPO = TASKS.parents[2]
MDP = TASKS / "crab_hex_forward_task" / "mdp"
PIN_KNOBS = TASKS / "crab_hex_omni_task/config/crab_hex/pin_knobs.py"
CONTRACT = REPO / "firmware/stm/obs_contract.json"

#: (part key) -> pilot? : the numbers step 9's pilot reads or bears on (plan step 9: "before the pass numbers and the
#: provisional pin and stall bands are fixed").
PILOT = {("sla08", "f_stall"): "yes", ("sla08", "k_f"): "yes", ("sla08", "i_lim"): "maybe",
         ("sla08", "f_hold"): "yes", ("sla08", "creep"): "yes", ("sla08", "creep_p"): "yes",
         ("yh8", "i_lim"): "yes", ("yh8", "f_stall"): "maybe", ("yh8", "f_hold"): "maybe",
         ("pins", "u_in"): "yes", ("pins", "d_in"): "yes", ("pins", "r_in"): "maybe", ("pins", "phase_deg"): "maybe",
         ("env", "duty_cap"): "maybe", ("sla08", "v_max"): "maybe"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def rows():
    da = _load(MDP / "duty_actuator.py", "_bt_duty")
    pk = _load(PIN_KNOBS, "_bt_pins")
    hp = _load(MDP / "hip_pin_dr.py", "_bt_hip_pin_dr")
    out = []
    joint_of = {"sla08": "hip (SLA08)", "yh8": "knee (YH8; also hip on the legacy / hw1124 plants)",
                "z5d120": "yaw (Z5D120, at the cam)"}
    units = {"v_max": "m/s (rad/s yaw)", "f_stall": "N (N.m yaw)", "k_f": "N/A", "i_idle": "A", "i_lim": "A",
             "f_hold": "N", "creep": "m/s per N past the hold", "creep_p": "chance a robot creeps"}
    for motor, pri in da.MOTOR_PRIORS.items():
        for name, (c, lo, hi, src) in pri.items():
            shape = "Bernoulli" if name == "creep_p" else "triangular, per env and joint"
            out.append(("motor law", f"{joint_of[motor]}: {name} [{units.get(name, '')}]", c, lo, hi, shape, src,
                        PILOT.get((motor, name), "")))
    for role, pri in da.ROLE_PRIORS.items():
        for name, (c, lo, hi, src) in pri.items():
            out.append(("motor law", f"{role}: {name} [s]", c, lo, hi, "triangular, per env and joint", src, ""))
    for name, (c, lo, hi, src) in da.COMMON_PRIORS.items():
        out.append(("motor law", f"all: {name}", c if c is not None else "k_f I_idle / (F_stall + k_f I_idle)", lo,
                    hi, "triangular, per env and joint", src, ""))
    for name, (c, lo, hi, src) in da.ENV_PRIORS.items():
        shape = "triangular, per env and joint type" if name == "duty_cap" else "triangular, per env"
        out.append(("firmware / runtime", name, c, lo, hi, shape, src, PILOT.get(("env", name), "")))
    c, lo, hi, src = da.VREF_OF_RECORD_MV["yh8"]
    out.append(("motor law", "knee (YH8): VREF band [mV] -> i_lim at 3.3 mA/mV (da.VREF_OF_RECORD_MV: the band's "
                "centre, not a VREF of record)", c, lo, hi, "triangular (as i_lim)",
                src + ". No knee VREF of record yet: P3a sitting 1 recorded only a provisional YH8 seek pair (400 mV "
                "at duty 0.5), and P3b's ladder sets the knee's pair; the sitting-1 strokes ran at 1000 mV, the "
                "pilot's case c (Nick 12-18); Nick 12-18: keep 1000-3000 mV", "yes"))
    m = hp.MEASURED_MOUNT_2026_12_18
    for key in pk.SPEC_KEYS:
        half = pk.DEFAULT_HALF_WIDTHS[key]
        src = {"u_in": f"PR A's 1.0 in widened to 1.25 in by PR D: the measured body pin is {abs(m['du'])} in inboard "
                       "(step 5a, mount-check/READINGS.md; Nick 12-18: make sure the range covers it)",
               "d_in": f"PR A (CAD hole + clevis, the plate ~1.7 in shorter than CAD); the measured pin is {m['dd']} in "
                       "lower, inside",
               "r_in": "PR A (~10% of 4.74 in; the knee lever came out 1.76 in off CAD); not measured",
               "phase_deg": "PR A (the measured leg's fit put its hip pin 3.2 deg off the femur axis); not measured"}[key]
        out.append(("hip pins (SLA08 plant)", f"body/femur pin offset {key}", 0.0, -half, half,
                    "uniform, per env and leg", src, PILOT.get(("pins", key), "")))
    contract = json.loads(CONTRACT.read_text())

    def walk(node, path):
        if isinstance(node, dict):
            if "centre" in node and "lo" in node:
                out.append(("contract (sensors, bus, IMUs)", path, node["centre"], node["lo"], node["hi"],
                            "triangular", str(node.get("source", "")), ""))
                return
            if "value" in node:
                out.append(("contract (sensors, bus, IMUs)", path, node["value"], None, None, "fixed",
                            str(node.get("source", "")), ""))
                return
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)

    walk(contract["sim"], "")
    sn3 = "sn3's scenario (sn3_train.py / sn3_res0.py), carried over by the P6a2 plan; the check's draws"
    out += [("scenario", "table height [in]", 23.0, 22.5, 24.0, "uniform", sn3 + " (DESIGN decision 4); centre = sn3's nominal 23.0, the check's centre "
             "draw (the band's midpoint is 23.25)", ""),
            ("scenario", "rise [in]", 3.0, 2.0, 4.0, "uniform", sn3 + " at 5 mm/s, hold 5 s, then duty 0", ""),
            ("scenario", "table pitch, front up [deg]", 2.6, 1.5, 3.5, "uniform", sn3 + " (TILT_NOMINAL 2.6)", ""),
            ("scenario", "table roll [deg]", 0.0, -1.0, 1.0, "uniform", sn3, ""),
            ("scenario", "per-leg floor clearance [mm]", 0.0, -25.0, 25.0, "uniform, per leg",
             sn3 + " (clear_in U(-25, 25) mm about the fitted clearance); the pilot ran level pads", "maybe"),
            ("scenario", "robot mass [kg]", 159.3, 128.0, 159.3, "uniform", "sn3's mass band; DESIGN decision 6 "
             "(Nick 12-18: keep the weight estimates); the pilot ran the plant's 159.3 kg", "maybe")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "results" / "bands_draft.md"))
    a = ap.parse_args()
    lines = ["# P6a2 PR D: DRAFT provisional band table", "",
             "Generated by `scripts/band_table.py` from the code that draws each part (do not edit by hand). DRAFT: "
             "P6b replaces the numbers and owns G1. Nick 12-18, after the pilot: keep sn3's pass numbers; the SLA08 "
             "stall band's low end 700 N (was 450); the knee VREF band stays 1000-3000 mV. `pilot?`: yes = the "
             "pilot reads it directly, maybe = the pilot's result bears on it.", "",
             "Not drawn on the SLA08 plant: leg slop (its knobs refuse the SLA08 geometry), so the check runs "
             "without slop; SLA08 slop is its own PR after PR D (Nick 12-18).", "",
             "| part | what | centre | low | high | draw | pilot? | source |", "|---|---|---|---|---|---|---|---|"]
    for part, what, c, lo, hi, shape, src, pilot in rows():
        src = " ".join(str(src).split()).replace("|", "/")
        lines.append(f"| {part} | {what} | {fmt(c)} | {fmt(lo)} | {fmt(hi)} | {shape} | {pilot} | {src} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(lines) - 8} rows)")


if __name__ == "__main__":
    main()
