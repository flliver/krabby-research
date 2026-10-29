"""Dump the site telemetry tags of the step-7 pilot's tfevents (CPU only, read-only).

Writes curriculum_tb.json (every site/terrain tag: steps + values) next to the diag dir, and prints
a tag list plus a windowed table.
"""
import json
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
           "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
OUT = Path(__file__).resolve().parents[1] / "curriculum_tb.json"

ea = EventAccumulator(str(RUN), size_guidance={"scalars": 0})
ea.Reload()
tags = ea.Tags()["scalars"]
keep = [t for t in tags if any(s in t for s in ("site_", "terrain", "promote", "demote", "fail", "track",
                                                  "Episode_Termination", "episode_length", "r_max", "reach"))]
print(f"{len(tags)} scalar tags, {len(keep)} kept")
for t in keep:
    print("  ", t, len(ea.Scalars(t)))
data = {t: [[e.step, e.value] for e in ea.Scalars(t)] for t in keep}
OUT.write_text(json.dumps(data))
print("wrote", OUT)
if "--all" in sys.argv:
    for t in tags:
        print("ALL", t)
