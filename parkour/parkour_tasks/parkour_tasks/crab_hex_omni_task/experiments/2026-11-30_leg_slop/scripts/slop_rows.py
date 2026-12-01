#!/usr/bin/env python3
"""Leg slop, PLAN steps 4-5: the H19 stand net (SH) and R_h through the bake's own row / table / DAgger launchers,
with the slop knobs and D4 layered on the walker stamp (builder B), outputs under this campaign's own root.

The walker env, row names, recipe and launchers are the H19 bake's (``hw_p2_stand.setup()`` on
``results/H19/chain_config.json``, line main = TDR, the walker the SH head carries the estimator of). Only the output
roots move (``outputs/omni_plan/leg_slop/``) and every row runs with ``P2_REANCHOR=1``: the code-state guard compares the
live code with the bake's anchor, and this branch moved the code on purpose (the default path's equality is shown by
the ``replay`` row, bitwise against the bake's own stamp).

    python -I -B slop_rows.py replay                       # step 4: SH hwalkstop@1, no knob, vs the bake row, bitwise
    python -I -B slop_rows.py rows NAME POLICY ROWS [K=V ...]     # one cell's rows (POLICY sh | rh; ROWS a,b,...)
    python -I -B slop_rows.py table NAME POLICY CELLS ENVS [K=V ...]  # one cell's table test
    python -I -B slop_rows.py dagger NAME [K=V ...]        # step 4: a 2-iteration DAgger smoke under the knobs

K=V: KRABBY_DR_SLOP_* / KRABBY_DR_MASS / SH_RUNNER_OBS only.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
EXPS = CAMP.parent
H19 = EXPS / "2026-11-25_hw1124_full_retrain"
MAIN = Path("/home/nickmagus/krabby/krabby-research")
OUT = MAIN / "parkour" / "outputs" / "omni_plan" / "leg_slop"
ALLOWED = ("KRABBY_DR_SLOP_", "KRABBY_DR_MASS", "SH_RUNNER_OBS")
BAKE_ROW = ("hwalkstop__omni", 1)


def ctx():
    os.environ["HWC_CONFIG"] = str(H19 / "results" / "H19" / "chain_config.json")
    os.environ["HWC_LINE"] = "main"
    spec = importlib.util.spec_from_file_location("_slop_hw_p2_stand", str(H19 / "scripts" / "hw_p2_stand.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cfg, line, walker, PS = mod.setup()
    R = PS.R
    bake = {"LROUT": Path(R.LROUT), "SH": PS.SH, "RH": PS.RH}
    R.P2_OUT = OUT / "phase2"
    R.LROUT = R.P2_OUT / "lr"
    R.SH_OUT = OUT / "stand_height"
    R.LROUT.mkdir(parents=True, exist_ok=True)
    head = json.loads((H19 / "results" / "H19" / "stand" / "main" / "sh_head.json").read_text())
    return cfg, walker, PS, R, bake, head


def layer(kv: list[str]) -> dict:
    out = {}
    for x in kv:
        k, v = x.split("=", 1)
        if not k.startswith(ALLOWED):
            raise SystemExit(f"{k}: only {ALLOWED}")
        out[k] = v
    return out


def child_env(R, extra: dict) -> dict:
    return R.child_env({**R.walker_env(), "P2_OUT": str(R.P2_OUT), "P2_REANCHOR": "1", **extra})


def run_rows(R, head, name: str, policy: str, rows: list[str], extra: dict, log: Path) -> int:
    if policy == "sh":
        cmd = ["bash", R.SH_SCRIPTS / "sh_eval_rows.sh", "--deadband", "0.25", name, "stand_net", "manifest", "armed",
               head["ckpt"], "1", *rows]
    elif policy == "rh":
        cmd = ["bash", R.SH_SCRIPTS / "sh_eval_rows.sh", name, "r_h", "manifest", "armed", "-", "-", *rows]
    else:
        raise SystemExit(f"policy {policy}")
    return R.run(cmd, child_env(R, extra), log, f"slop rows {name} {policy} {rows} {extra}")


def run_table(R, head, name: str, policy: str, cells: str, envs: int, extra: dict, log: Path) -> Path | None:
    out = OUT / "tables" / name
    ctrl = "stand_net" if policy == "sh" else "r_h"
    cmd = ["bash", R.SH_SCRIPTS / "sh_table_test.sh", "--wait-idle", "--foreground", "--controllers", ctrl,
           "--videos", "", "--cells", cells, "--envs-per-cell", str(envs), "--label", name]
    if policy == "sh":
        cmd += ["--stand-ckpt", head["ckpt"], "--deadband", "0.25"]
    t0 = time.time()
    rc = R.run(cmd, child_env(R, {**extra, "SH_TABLE_OUT": str(out)}), log, f"slop table {name} {extra}")
    latest = out / "LATEST"
    tdir = (out / latest.read_text().strip()) if latest.is_file() else None
    if rc != 0 or tdir is None or not tdir.is_dir() or tdir.stat().st_mtime < t0 - 1:
        print(f"SLOP table {name} rc={rc} LATEST -> {tdir}", flush=True)
        return None
    return tdir


def compare_raw(a: Path, b: Path) -> dict:
    import numpy as np  # noqa: PLC0415

    fa, fb = sorted((a / "raw").glob("*.npz")), sorted((b / "raw").glob("*.npz"))
    if [p.name for p in fa] != [p.name for p in fb]:
        return {"equal": False, "why": f"raw files differ: {[p.name for p in fa]} vs {[p.name for p in fb]}"}
    bad = []
    n = 0
    for pa, pb in zip(fa, fb):
        za, zb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
        if set(za.files) != set(zb.files):
            bad.append(f"{pa.name}: keys differ {sorted(set(za.files) ^ set(zb.files))[:4]}")
            continue
        for k in za.files:
            n += 1
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                bad.append(f"{pa.name}:{k}")
    return {"equal": not bad, "arrays": n, "first_differences": bad[:10], "n_files": len(fa)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    cfg, walker, PS, R, bake, head = ctx()
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if cmd == "replay":
        name = (rest[0] if rest else "SLOPRB") + "_" + walker["sha256"][:8]
        sc, es = BAKE_ROW
        if not R.complete_stamp(name, sc, es):
            rc = run_rows(R, head, name, "sh", [f"{sc}@{es}"], {}, logs / "replay.log")
            if rc != 0:
                print(f"SLOP replay rc={rc}", flush=True)
                return 1
        new = R.complete_stamp(name, sc, es)
        lr = R.LROUT
        R.LROUT = bake["LROUT"]
        old = R.complete_stamp(bake["SH"], sc, es)
        R.LROUT = lr
        res = {"new": str(new), "bake": str(old), **compare_raw(Path(new), Path(old))}
        (CAMP / "results" / f"step4_replay_{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1), flush=True)
        return 0 if res["equal"] else 3
    if cmd == "rows":
        name, policy, rows = rest[0], rest[1], rest[2].split(",")
        extra = layer(rest[3:])
        rc = run_rows(R, head, name, policy, rows, extra, logs / f"rows.{name}.log")
        miss = [r for r in rows if not R.complete_stamp(name, r.split("@")[0], int(r.split("@")[1]))]
        print(f"SLOP rows {name} rc={rc} missing={miss}", flush=True)
        return 0 if rc == 0 and not miss else 1
    if cmd == "table":
        name, policy, cells, envs = rest[0], rest[1], rest[2], int(rest[3])
        extra = layer(rest[4:])
        tdir = run_table(R, head, name, policy, cells, envs, extra, logs / f"table.{name}.log")
        print(f"SLOP table {name} -> {tdir}", flush=True)
        return 0 if tdir else 1
    if cmd == "dagger":
        name = rest[0]
        extra = layer(rest[1:])
        st = R.spec().stage("sh")
        args = ["--mode", "dagger", "--arm", "mask", "--seed", "19", "--iterations", "2", "--num-envs", "64",
                "--deadband", str(st.get("deadband", "0.25")), "--warm-start", head["ckpt"], "--warm-sha",
                head["sha256"]]
        cmd_ = ["bash", R.SH_SCRIPTS / "sh_dagger.sh", name, "--", *args]
        env = child_env(R, {**extra, "SH_OUT": str(OUT / "stand_height"), "SH_TIMEOUT": "1800"})
        rc = R.run(cmd_, env, logs / f"dagger.{name}.log", f"slop dagger smoke {name} {extra}")
        print(f"SLOP dagger {name} rc={rc}", flush=True)
        return 0 if rc == 0 else 1
    print(f"unknown command {cmd}", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
