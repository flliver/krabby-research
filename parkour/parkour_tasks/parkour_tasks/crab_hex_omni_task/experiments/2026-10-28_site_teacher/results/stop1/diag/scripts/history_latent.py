#!/usr/bin/env python3
"""Aside to P(e): why is the eval-forward gradient w.r.t. the history block ~0?  For T* and the pilot on the
trench + ledge_down es1 bank states: the history latent (history_encoder(obs[:, -750:])) std across states, and the
backbone gradient w.r.t. that latent vs w.r.t. the scan latent and the prop slice. CPU only. Prints only."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
spec = importlib.util.spec_from_file_location("diag_sew", str(CAMP / "results/stop1/diag/scripts/scan_encoder_weights.py"))
SEW = importlib.util.module_from_spec(spec)
sys.modules["diag_sew"] = SEW
spec.loader.exec_module(SEW)
TL = SEW.TL

for who, ck in SEW.CK.items():
    actor, est, layout = TL.load(ck)
    x = torch.tensor(SEW.bank_obs(SEW.BANKS[who]))
    s = layout.sizes
    np_, ns, npe = s["num_prop"], s["num_scan"], s["num_priv_explicit"]
    est_in, est_out = layout.estimator_io()
    xe = x.clone()
    with torch.no_grad():
        xe[:, est_out] = est(x[:, est_in])
        lat = actor.infer_hist_latent(xe)
        sl = actor.scan_encoder(xe[:, np_:np_ + ns])
    prop = xe[:, :np_].clone().requires_grad_(True)
    slr = sl.clone().requires_grad_(True)
    pe = xe[:, np_ + ns:np_ + ns + npe].clone().requires_grad_(True)
    latr = lat.clone().requires_grad_(True)
    a = actor.actor_backbone(torch.cat([prop, slr, pe, latr], dim=1))
    G = {"prop": 0.0, "scan_latent": 0.0, "priv_explicit": 0.0, "hist_latent": 0.0}
    for j in range(a.shape[1]):
        g = torch.autograd.grad(a[:, j].sum(), [prop, slr, pe, latr], retain_graph=True)
        for name, gg in zip(G, g):
            G[name] += float(gg.abs().mean(0).sum())
    print(who, "hist latent dim", lat.shape[1], "latent std across states (mean over dims)",
          round(float(lat.std(0).mean()), 5), "latent |mean|", round(float(lat.mean(0).abs().mean()), 4),
          "| scan latent std", round(float(sl.std(0).mean()), 5))
    print("   backbone sum_j |da_j/d input| per group:", {k: round(v, 3) for k, v in G.items()})
