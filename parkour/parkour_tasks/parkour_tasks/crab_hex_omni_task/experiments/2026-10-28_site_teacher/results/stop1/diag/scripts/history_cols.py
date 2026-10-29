#!/usr/bin/env python3
"""Aside check: do the bank observations' history columns vary (so a constant history latent is the encoder's doing,
not the recorder's)?  Prints per-block std and, for T*, the history encoder's per-layer activation std. CPU only."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
spec = importlib.util.spec_from_file_location("diag_sew2", str(CAMP / "results/stop1/diag/scripts/scan_encoder_weights.py"))
SEW = importlib.util.module_from_spec(spec)
sys.modules["diag_sew2"] = SEW
spec.loader.exec_module(SEW)

for who in ("tstar", "pilot"):
    x = SEW.bank_obs(SEW.BANKS[who])
    for name, (a, b) in {"prop": (0, 89), "scan": (89, 197), "priv_explicit": (197, 206), "priv_latent": (206, 259),
                         "history_true": (259, 1149), "history_net_slice": (399, 1149)}.items():
        print(who, name, "mean col std", round(float(x[:, a:b].std(0).mean()), 4), "max col std", round(float(x[:, a:b].std(0).max()), 4))
    actor, est, layout = SEW.TL.load(SEW.CK[who])
    h = torch.tensor(x[:, -750:]).view(-1, 10, 75)
    he = actor.history_encoder
    with torch.no_grad():
        z = h
        print("  history_encoder modules:", [type(m).__name__ for m in he.modules()][:12])
        e = he.encoder(h.reshape(-1, 75))
        print("  after encoder: std", round(float(e.std(0).mean()), 5), "frac zero", round(float((e == 0).float().mean()), 4),
              "min", round(float(e.min()), 4), "max", round(float(e.max()), 4))
