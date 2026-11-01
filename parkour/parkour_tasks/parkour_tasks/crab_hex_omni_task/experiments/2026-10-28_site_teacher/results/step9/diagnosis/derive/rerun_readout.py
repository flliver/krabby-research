#!/usr/bin/env python3
"""Re-run readout_v1_2.gates_mode(es12) on the fill-9 thresholds and deep-diff it against the recorded gates_es12.json;
also re-run readout.lowband_rows and the side22 read."""
import json, sys, os, importlib.util
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
OUT = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/derive")
spec = importlib.util.spec_from_file_location("readout_v1_2", str(CAMP / "scripts/readout_v1_2.py"))
V = importlib.util.module_from_spec(spec)
sys.modules["readout_v1_2"] = V
spec.loader.exec_module(V)
RO = V.RO
th = json.loads((CAMP / "thresholds_site_v1_2_fill9.json").read_text())
ctx = RO.Ctx(th, Path(th["rows_root"]))
res = V.gates_mode(ctx, "es12")
res["roots"] = {"rows_root": th["rows_root"], "thresholds": str(CAMP / "thresholds_site_v1_2_fill9.json"),
                "thresholds_sha256": RO.L.sha256_file(CAMP / "thresholds_site_v1_2_fill9.json"),
                "readout_py_sha256": RO.L.sha256_file(CAMP / "scripts/readout.py"),
                "readout_v1_2_py_sha256": RO.L.sha256_file(CAMP / "scripts/readout_v1_2.py")}
res["rows"] = ctx.rows()
rec = json.loads((CAMP / "results/step9/gates_es12.json").read_text())
got = RO._norm(res)
diff = RO.deep_diff(rec, got)
(OUT / "rerun_gates_es12.json").write_text(json.dumps(got, indent=1))
print("deep_diff entries:", len(diff))
for d in diff[:50]:
    print("  ", d)
# side22 detail
s = th["gate_a"]["side22"]
r = ctx.r("new", s["scenario"], int(s["env_seed"]))
sd = RO.TH.side22_read(RO.L.side22_mod(), Path(r["stamp"]))
print("side22:", {k: sd[k] for k in ("median", "class", "n")})
# lowband rerun vs recorded
LN, _ = RO.load_lines(RO.LINES)
low = RO.lowband_rows(ctx, "new", ["site_trench_d00_03__omni", "site_trench_d03_06__omni", "site_ledge_down_d00_03__omni", "site_ledge_down_d03_06__omni"], (1, 2))
reclow = json.loads((CAMP / "results/step9/lowband_new.json").read_text())
dl = RO.deep_diff(reclow["scenarios"], RO._norm(low)["scenarios"])
print("lowband deep_diff entries:", len(dl))
for d in dl[:20]:
    print("  ", d)
print("recorded rows list length", len(rec["rows"]), "rerun", len(res["rows"]))
print("bad rows:", [x["label"] for x in res["rows"] if x["status"] != "OK"])
