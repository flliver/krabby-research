"""Write C2's dump inputs: each env file's ^KRABBY_ lines with $REPO resolved to the worktree root (one literal for
both trees), plus T*'s field_hard es1 composed env (gate_row.sh TP_ROW_DRY output, saved separately)."""
import hashlib
import json
import sys
from pathlib import Path

W = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras"
CAMP = Path(W) / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"
OUT = CAMP / "results/r3/c2_dumps/envs"
srcs = {"pilot": CAMP / "envs/pilot.train.env"}
for st in ("s1", "c4", "c5", "c6", "c6x", "p2a", "p3a", "p3b"):
    srcs[f"chainA_{st}"] = CAMP / f"chain/A/envs/{st}.train.env"
rec = {}
for name, src in srcs.items():
    lines = [l for l in src.read_text().splitlines() if l.startswith("KRABBY_")]
    n_repo = sum("$REPO" in l for l in lines)
    res = [l.replace("$REPO", W) for l in lines]
    dst = OUT / f"{name}.env"
    dst.write_text("\n".join(res) + "\n")
    rec[name] = {"src": str(src), "src_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "krabby_lines": len(lines),
                 "repo_resolved": n_repo, "dst": str(dst)}
# T*: the dry gate_row composition, captured to a file by the caller
dry = Path(sys.argv[1]).read_text().splitlines()
lines = [l for l in dry if l.startswith("KRABBY_")]
(OUT / "tstar_field_hard_es1.env").write_text("\n".join(lines) + "\n")
rec["tstar_field_hard_es1"] = {"src": "gate_row.sh TP_ROW_DRY=1 (F19 p3b.field_hard.env - 19 strip keys)",
                               "krabby_lines": len(lines), "stripped_line": [l for l in dry if l.startswith("# stripped")],
                               "dst": str(OUT / "tstar_field_hard_es1.env")}
(OUT / "inputs.json").write_text(json.dumps(rec, indent=1))
print(json.dumps({k: (v["krabby_lines"], v.get("repo_resolved")) for k, v in rec.items()}))
