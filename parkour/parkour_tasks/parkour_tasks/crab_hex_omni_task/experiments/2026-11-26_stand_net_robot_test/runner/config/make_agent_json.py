#!/usr/bin/env python3
"""Desktop only (needs PyYAML): read the run's ``params/agent.yaml`` once into the committed JSON the runner loads.

The laptop has no yaml (CARD "Two desktop venvs"), so the runner reads ``agent_SH_HW1124_FT_s19.json``; the test
``tests/unit/test_stand_runner_agent_pin.py`` pins the JSON to the yaml file's sha256 and content.

    isaac_venv/bin/python make_agent_json.py [path/to/agent.yaml]
"""
import hashlib
import json
import sys
from pathlib import Path

import yaml

DEFAULT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs/"
               "SH_HW1124_FT_s19/params/agent.yaml")
OUT = Path(__file__).resolve().parent / "agent_SH_HW1124_FT_s19.json"


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    raw = src.read_bytes()
    cfg = yaml.safe_load(raw)
    doc = {"source": str(src), "source_sha256": hashlib.sha256(raw).hexdigest(), "agent": cfg}
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(OUT, doc["source_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
