"""Relative parameter change ||W_end - W_T*|| / ||W_T*|| per actor / critic module, T* (model_25992) -> pilot-1 and
pilot-2 (model_27991), plus the intermediate pilot-2 checkpoints (every 100 its: is the movement steady or a random
walk?). CPU only. argv: out.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

LOGS = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
            "crab_hex_omni_teacher")
TSTAR = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
             "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt")
RUNS = {"pilot1": LOGS / "2026-10-29_03-14-29_SITE7_pilot", "pilot2": LOGS / "2026-10-29_21-14-18_SITE7b_pilot2"}


def sd(p):
    return {k: v.float() for k, v in torch.load(str(p), map_location="cpu", weights_only=False)["model_state_dict"].items()}


def group(k):
    parts = k.split(".")
    if parts[0] == "actor":
        return "actor." + parts[1]
    return parts[0] if parts[0] != "critic" else "critic"


def rel(a, b):
    num, den = defaultdict(float), defaultdict(float)
    for k in a:
        g = group(k)
        num[g] += float(((a[k] - b[k]) ** 2).sum())
        den[g] += float((b[k] ** 2).sum())
    return {g: (num[g] / den[g]) ** 0.5 if den[g] > 0 else None for g in num}


base = sd(TSTAR)
out = {"groups": sorted({group(k) for k in base}), "end": {}, "pilot2_path": {}}
for name, run in RUNS.items():
    out["end"][name] = rel(sd(run / "model_27991.pt"), base)
prev = base
for it in list(range(26000, 28000, 100)) + [27991]:
    p = RUNS["pilot2"] / f"model_{it}.pt"
    if not p.exists():
        continue
    cur = sd(p)
    out["pilot2_path"][it] = {"from_tstar": rel(cur, base), "step": rel(cur, prev)}
    prev = cur
json.dump(out, open(sys.argv[1], "w"), indent=1)
for name, r in out["end"].items():
    print(name, {g: round(v, 4) for g, v in r.items() if v is not None})
its = sorted(out["pilot2_path"])
for g in ("actor.scan_encoder", "actor.actor_backbone", "actor.history_encoder", "critic"):
    if g in out["pilot2_path"][its[0]]["from_tstar"]:
        print(g, "from T*:", [round(out["pilot2_path"][i]["from_tstar"][g], 4) for i in its[::4]],
              "sum of steps:", round(sum(out["pilot2_path"][i]["step"][g] for i in its[1:]), 4))
