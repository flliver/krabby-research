"""Relative Frobenius weight change per actor module, pilot-1 / pilot-2 heads vs T* (model_25992), and the scan
encoder's first layer on the TRUE scan columns (v1 network slice 75:207 -> true scan 89:197 = local cols 14:122).
CPU only. Usage: cur2_weight_change.py OUT_JSON"""
import json
import sys
from pathlib import Path

import torch

CK = {"tstar": "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
               "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt",
      "pilot1": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
                "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/model_27991.pt",
      "pilot2": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
                "crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2/model_27991.pt"}
sd = {k: torch.load(v, map_location="cpu", weights_only=False)["model_state_dict"] for k, v in CK.items()}
base = sd["tstar"]
out = {"checkpoints": CK, "modules": {}}
groups = {}
for name, w in base.items():
    if not name.endswith("weight") or w.ndim != 2 or name.startswith("critic"):
        continue
    mod = ".".join(name.split(".")[:2])
    for who in ("pilot1", "pilot2"):
        d = (sd[who][name] - w).float()
        g = groups.setdefault(mod, {}).setdefault(who, [0.0, 0.0])
        g[0] += float((d ** 2).sum())
        g[1] += float((w.float() ** 2).sum())
for mod, g in groups.items():
    out["modules"][mod] = {who: (v[0] / v[1]) ** 0.5 for who, v in g.items()}
# scan encoder first linear: find the 132-input layer
for name, w in base.items():
    if w.ndim == 2 and w.shape[1] == 132 and not name.startswith("critic"):
        r = {}
        for who in ("pilot1", "pilot2"):
            d = (sd[who][name] - w)[:, 14:122]
            r[who] = float(d.norm() / w[:, 14:122].norm())
        out["scan_encoder_first_layer_true_scan_cols"] = {"param": name, **r}
        break
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
