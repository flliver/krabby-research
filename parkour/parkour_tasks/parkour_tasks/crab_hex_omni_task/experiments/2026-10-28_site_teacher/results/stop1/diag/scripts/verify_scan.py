#!/usr/bin/env python3
"""Adversarial re-check of P(e): v1 network slices vs true blocks; scan-encoder first-layer effective input shares;
pilot vs T* weight change; eval-forward gradient saliency per block (via scripts/teacher_load.eval_forward);
history-latent std across states.  CPU only.  Writes ../verify_scan.json."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
OUT = CAMP / "results" / "stop1" / "diag" / "verify_scan.json"
CK = {"tstar": "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
               "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt",
      "pilot": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
               "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/model_27991.pt"}
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
spec = importlib.util.spec_from_file_location("v_teacher_load", str(CAMP / "scripts" / "teacher_load.py"))
TL = importlib.util.module_from_spec(spec); sys.modules["v_teacher_load"] = TL; spec.loader.exec_module(TL)
OL = TL.obs_layout()

G = {"prop_tail_75_89": (75, 89), "scan_89_197": (89, 197), "privexp_197_206": (197, 206), "mass_206": (206, 207)}
B = {"prop": (0, 89), "scan": (89, 197), "priv_explicit": (197, 206), "priv_latent": (206, 259), "history": (259, 1149)}


def bank(who, rows, n=3000, seed=1):
    xs = []
    for row in rows:
        d = LR / {"pilot": "SITE7_pilot", "tstar": "SITE6_tstar"}[who] / row / "seed001"
        st = sorted(p for p in d.iterdir() if p.is_dir())[0]
        with np.load(st / "site_rec" / "bank_w00.npz") as z:
            xs.append(np.asarray(z["obs"], np.float32)[np.asarray(z["alive"], bool)])
    x = np.concatenate(xs); rng = np.random.default_rng(seed)
    return x[rng.choice(len(x), min(n, len(x)), replace=False)]


def main():
    res = {"v1_true_blocks": {k: list(OL.block_slices("v1")[k].indices(1149)[:2]) for k in OL.block_slices("v1")},
           "v1_network_sizes": OL.network_sizes("v1", 10) if callable(getattr(OL, "network_sizes", None)) else None}
    sd, nets = {}, {}
    for who, ck in CK.items():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        sd[who] = d["model_state_dict"]; nets[who] = TL.load(ck)
        res[f"ckpt_keys_{who}"] = [k for k in sd[who] if "scan_encoder.0" in k or "history_encoder" in k][:6]
    W = {w: sd[w]["actor.scan_encoder.0.weight"].numpy() for w in sd}
    res["W0_shape"] = list(W["tstar"].shape)
    for who in ("tstar", "pilot"):
        x = bank(who, ["site_trench__omni", "site_ledge_down__omni"])
        std = x.std(axis=0)
        rec = {}
        for g, (a, b) in G.items():
            cn = np.linalg.norm(W[who][:, a - 75:b - 75], axis=0)
            rec[g] = {"ncols": b - a, "colnorm_mean": float(cn.mean()), "std_mean": float(std[a:b].mean()),
                      "eff": float((cn * std[a:b]).sum())}
        tot = sum(v["eff"] for v in rec.values())
        for v in rec.values():
            v["eff_share"] = v["eff"] / tot
        res[f"enc_inputs_{who}"] = rec
        # also: std of the true scan on these states, and share of scan columns saturated at |1|
        res[f"scan_abs_eq1_frac_{who}"] = float((np.abs(x[:, 89:197]) >= 0.999).mean())
        res[f"scan_std_{who}"] = float(std[89:197].mean())
        actor, est, layout = nets[who]
        xt = torch.tensor(x, requires_grad=True)
        a = TL.eval_forward(actor, est, layout, xt)
        Gs = np.zeros(x.shape[1])
        for j in range(a.shape[1]):
            Gs += torch.autograd.grad(a[:, j].sum(), xt, retain_graph=True)[0].abs().numpy().mean(axis=0)
        res[f"saliency_blocks_{who}"] = {k: float(Gs[s:e].sum()) for k, (s, e) in B.items()}
        res[f"saliency_groups_{who}"] = {k: float(Gs[s:e].sum()) for k, (s, e) in G.items()}
        # history latent std across states
        with torch.no_grad():
            h = actor.infer_hist_latent(torch.tensor(x))
            res[f"hist_latent_std_{who}"] = float(h.std(dim=0).mean())
            res[f"hist_latent_absmean_{who}"] = float(h.abs().mean())
            p = actor.infer_priv_latent(torch.tensor(x))
            res[f"priv_latent_std_{who}"] = float(p.std(dim=0).mean())
        res[f"n_states_{who}"] = int(len(x))
    ch = {}
    for k in sd["tstar"]:
        a, b = sd["tstar"][k].float(), sd["pilot"][k].float()
        if a.ndim == 0 or not (k.startswith("actor.")):
            continue
        ch[k] = float((b - a).norm() / (a.norm() + 1e-12))
    res["rel_change"] = ch
    res["enc0_rel_change_groups"] = {g: float(np.linalg.norm(W["pilot"][:, a - 75:b - 75] - W["tstar"][:, a - 75:b - 75]) /
                                              np.linalg.norm(W["tstar"][:, a - 75:b - 75])) for g, (a, b) in G.items()}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k != "rel_change":
            print(k, json.dumps(v)[:500])
    print("rel_change (weights):", {k: round(v, 4) for k, v in ch.items() if k.endswith("weight")})


if __name__ == "__main__":
    main()
