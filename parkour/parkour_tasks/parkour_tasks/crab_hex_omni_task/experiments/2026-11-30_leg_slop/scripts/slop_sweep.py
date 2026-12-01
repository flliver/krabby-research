#!/usr/bin/env python3
"""Leg slop, PLAN step 5: the zero-shot stress sweep (eval only), one detached serial runner.

Every cell is the H19 stand net (SH, deadband 0.25, beside TDR) or R_h through the bake's own row / table launchers
(``slop_rows.py``), with the slop knobs and D4 layered on the walker stamp. ROD_OBS=1 in every cell (the robot's
encoders are rod-side); SH cells add SH_RUNNER_OBS (zeros; live in the IMU cell). Mass draws go to rows only (the table
test runs DR-off at 159.3 kg). Per-leg / per-joint knobs are drawn per leg in every cell (an end cell draws over that
end of the range, never one value for all legs). CHARTER "Step 5 cells" lists the cells, rows and the budget.

    python -I -B slop_sweep.py run   [--only CELL,...]   # serial; one SWEEP line per part in the log
    python -I -B slop_sweep.py manifest                  # results/step5_manifest.json (+ slop_read.py on it)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent

FULL = {"KV": "2500:10000", "RATIO": "0.3333333:3", "ZETA": "0.1:1.0", "PLAY": "0:7", "YAW": "15:40",
        "HOME_HIP": "0:15", "HOME_KNEE": "0:20", "TOE": "0:5.5", "DEADZONE": "5:20", "BREAKAWAY": "0:0.8",
        "RAMP": "0.2:1.0"}
CENTRE = {"KV": "4500:5500", "RATIO": "0.8:1.25", "ZETA": "0.45:0.55", "PLAY": "3:4", "YAW": "25:29",
          "HOME_HIP": "6:9", "HOME_KNEE": "8:12", "TOE": "2.6:3.3", "DEADZONE": "11:13", "BREAKAWAY": "0.25:0.35",
          "RAMP": "0.45:0.55"}
FAMILIES = {
    "spring_soft": {"KV": "2500:3200", "RATIO": "0.3333333:3", "ZETA": "0.1:0.3", "PLAY": "5:7"},
    "spring_stiff": {"KV": "8000:10000", "RATIO": "0.3333333:3", "ZETA": "0.7:1.0", "PLAY": "0:1"},
    "offsets_hi": {"HOME_HIP": "10:15", "HOME_KNEE": "14:20", "TOE": "4:5.5"},
    "actuator_hi": {"DEADZONE": "16:20", "BREAKAWAY": "0.6:0.8", "RAMP": "0.8:1.0"},
    "yaw_hi": {"YAW": "34:40"},
    "mass_lo": {},
}
H_ALL = ["hwalkstop__omni@1", "hwalkstop__omni@2", "hraise__omni@1", "hraise__omni@2"]
H_LITE = ["hwalkstop__omni@1", "hraise__omni@1"]
H_FAM = ["hwalkstop__omni@1"]
TABLE_CELLS = "table_0p635__knee_folded,table_0p635__random"


def knobs(d: dict) -> dict:
    out = {f"KRABBY_DR_SLOP_{k}": v for k, v in d.items()}
    out["KRABBY_DR_SLOP_ROD_OBS"] = "1"
    return out


def cells() -> list[dict]:
    """(name, policy, rows, table?, knobs, row-only extra) in run order: the key cells first."""
    c = []
    for pol, d4 in (("sh", {"SH_RUNNER_OBS": "zeros"}), ("rh", {})):
        rows = H_ALL if pol == "sh" else H_LITE
        c.append({"cell": f"{pol}_rigid", "policy": pol, "rows": rows, "table": True, "knobs": {**knobs({}), **d4},
                  "row_extra": {}})
        c.append({"cell": f"{pol}_centre", "policy": pol, "rows": rows, "table": True,
                  "knobs": {**knobs(CENTRE), **d4}, "row_extra": {"KRABBY_DR_MASS": "-18:-13"}})
        c.append({"cell": f"{pol}_full", "policy": pol, "rows": rows, "table": True, "knobs": {**knobs(FULL), **d4},
                  "row_extra": {"KRABBY_DR_MASS": "-31.3:0"}})
    c.append({"cell": "sh_centre_imu_live", "policy": "sh", "rows": H_LITE, "table": True,
              "knobs": {**knobs(CENTRE), "SH_RUNNER_OBS": "live"}, "row_extra": {"KRABBY_DR_MASS": "-18:-13"}})
    for fam, d in FAMILIES.items():
        c.append({"cell": f"sh_{fam}", "policy": "sh", "rows": H_FAM, "table": fam != "mass_lo",
                  "knobs": {**knobs(d), "SH_RUNNER_OBS": "zeros"},
                  "row_extra": {"KRABBY_DR_MASS": "-31.3:-25"} if fam == "mass_lo" else {}})
    return c


def load_rows():
    spec = importlib.util.spec_from_file_location("_slop_rows", str(HERE / "slop_rows.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def say(log: Path, msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with log.open("a") as f:
        f.write(line + "\n")


def name_of(cell: str) -> str:
    return "SLOPZS_" + cell.upper()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    SR = load_rows()
    cfg, walker, PS, R, bake, head = SR.ctx()
    log = SR.OUT / "logs" / "sweep.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    plan = cells()
    if argv and argv[0] == "run":
        only = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
        say(log, f"SWEEP START {len(plan)} cells")
        for c in plan:
            if only and c["cell"] not in only:
                continue
            nm = name_of(c["cell"])
            todo = [r for r in c["rows"] if not R.complete_stamp(nm, r.split("@")[0], int(r.split("@")[1]))]
            if todo:
                t0 = time.time()
                rc = SR.run_rows(R, head, nm, c["policy"], todo, {**c["knobs"], **c["row_extra"]},
                                 SR.OUT / "logs" / f"rows.{nm}.log")
                say(log, f"SWEEP CELL {c['cell']} rows rc={rc} n={len(todo)} {time.time() - t0:.0f}s")
            if c["table"] and not (SR.OUT / "tables" / nm / "LATEST").is_file():
                t0 = time.time()
                tdir = SR.run_table(R, head, nm, c["policy"], TABLE_CELLS, 100, c["knobs"],
                                    SR.OUT / "logs" / f"table.{nm}.log")
                say(log, f"SWEEP CELL {c['cell']} table rc={0 if tdir else 1} {time.time() - t0:.0f}s")
        say(log, "SWEEP DONE")
        return 0
    if argv and argv[0] == "manifest":
        man = {"cells": {}}
        lr = R.LROUT
        R.LROUT = bake["LROUT"]
        man["cells"]["sh_bake_rigid_sim"] = {
            "policy": "sh", "knobs": {}, "note": "the bake's own rows (D4 off, ROD_OBS off)",
            "rows": [str(R.complete_stamp(bake["SH"], r.split("@")[0], int(r.split("@")[1]))) for r in H_ALL],
            "table": json.loads((SR.H19 / "results" / "H19" / "stand" / "main" / "sh_table.json").read_text())["dir"]}
        R.LROUT = lr
        for c in plan:
            nm = name_of(c["cell"])
            rows = [R.complete_stamp(nm, r.split("@")[0], int(r.split("@")[1])) for r in c["rows"]]
            lat = SR.OUT / "tables" / nm / "LATEST"
            man["cells"][c["cell"]] = {"policy": c["policy"], "knobs": {**c["knobs"], **c["row_extra"]},
                                       "rows": [str(r) for r in rows if r],
                                       "missing_rows": [r for r, s in zip(c["rows"], rows) if not s],
                                       "table": str(SR.OUT / "tables" / nm / lat.read_text().strip())
                                       if c["table"] and lat.is_file() else None}
        p = CAMP / "results" / "step5_manifest.json"
        p.write_text(json.dumps(man, indent=1) + "\n")
        print(f"wrote {p}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
