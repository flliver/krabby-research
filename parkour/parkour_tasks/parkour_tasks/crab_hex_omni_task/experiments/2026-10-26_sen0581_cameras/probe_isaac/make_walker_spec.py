"""SN_WALKER_SPEC for the stand-net rows beside T* -- exactly what the Task 4 pipeline set for the SH_T4F19 rows
(experiments/tools/pipeline/pipeline.py ``walker_spec_env``: the T* head of F19/stage_reads, the F19 candidates.yaml,
chain ``F19_p2a``, the p2a stage overlay of pipeline.yaml, REFS name ``REFS_T4F19``), rebuilt from those records
without importing the pipeline, then checked with the stand tools' own parser (``sn_dagger_spec.walker_spec_override``).

    python3 make_walker_spec.py [--out envs/stand_walker_spec.json]     (CPU; prints the JSON)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
T4 = EXP / "2026-10-16_task4_pipeline"
SNS = EXP / "2026-10-11_stand_network" / "scripts" / "sn_dagger_spec.py"


def build() -> dict:
    spec = yaml.safe_load((T4 / "pipeline.yaml").read_text())
    stage = {s["id"]: s for s in spec["stages"]}
    ts = json.loads((T4 / "F19" / "stage_reads" / "tstar.json").read_text())
    h = json.loads((T4 / "F19" / "stage_reads" / f"{ts['stage']}.json").read_text())
    sh = stage["sh"]
    if sh.get("walker") != "tstar":
        raise SystemExit(f"pipeline stage sh walker is {sh.get('walker')!r}, not tstar")
    ckpt = Path(h["ckpt"])
    return {"S1_CKPT": str(ckpt), "S1_SHA256": h["sha256"], "S1_AGENT_YAML": str(ckpt.parent / "params" / "agent.yaml"),
            "REFS_ENV_STAMP": h["driver_stamp"], "CANDIDATES": str(T4 / "F19" / "candidates.yaml"),
            "OVERLAY_CHAIN": spec["chain_name"].format(run="F19", stage="p2a"),
            "S1_OVERLAY": {k: ("" if v is None else str(v)) for k, v in stage["p2a"]["overlay"].items()},
            "REFS_NAME": "REFS_T4F19"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "envs" / "stand_walker_spec.json"))
    a = ap.parse_args()
    d = build()
    txt = json.dumps(d, sort_keys=True)
    m = importlib.util.spec_from_file_location("sn_dagger_spec_check", SNS)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    parsed = mod.walker_spec_override({mod.WALKER_SPEC_VAR: txt})
    missing = [k for k in ("S1_CKPT", "S1_AGENT_YAML", "REFS_ENV_STAMP", "CANDIDATES") if not Path(parsed[k]).exists()]
    if missing:
        raise SystemExit(f"walker spec paths missing: {missing}")
    Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
