"""Validation of readout_v1_2.gate_a_shallow on real rows (pilot-2 as 'new' vs SITE9_tstar); not a gate read.

Fix round 2026-10-30 (results/r7/CHECK.md B1): the shallow gate moved from readout.py (frozen, pinned by
step8_early_lines.json) to scripts/readout_v1_2.py; this script now loads that module."""
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
spec = importlib.util.spec_from_file_location("site_teacher_readout_v1_2", str(CAMP / "scripts/readout_v1_2.py"))
R12 = importlib.util.module_from_spec(spec)
sys.modules["site_teacher_readout_v1_2"] = R12
spec.loader.exec_module(R12)
RO = R12.RO
th = json.loads(R12.THRESHOLDS.read_text())
th["names"] = {**th["names"], "new": "SITE7b_pilot2", "tstar": "SITE9_tstar"}
th["ckpts"] = {"tstar": "model_25992.pt", "new": "model_27991.pt"}
ctx = RO.Ctx(th, Path(th["rows_root"]))
a = R12.gate_a(ctx, only=("shallow",))
res = {"what": "pilot-2 (SITE7b_pilot2 model_27991) read as 'new' vs SITE9_tstar under thresholds v1.2 "
               "gate_a.shallow_rows on the existing pre-check rows: a validation of the line's code on real rows, "
               "NOT a gate read",
       "thresholds": str(R12.THRESHOLDS), "thresholds_sha256": RO.L.sha256_file(R12.THRESHOLDS),
       "a": a, "decision_inputs": R12.a_decision_inputs(ctx, a, "new"), "rows": ctx.rows()}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=str) + "\n")
for ln in a["lines"]:
    print(ln["id"], ln["status"], {k: ln.get(k) for k in ("new", "tstar", "diff", "se", "margin", "line", "n")},
          ln.get("why"))
print("a", a["status"], a["fail_lines"])
