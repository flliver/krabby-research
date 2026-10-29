#!/usr/bin/env python3
"""Question P(e): under obs layout v1 what does the network's 'scan' encoder actually read, and did the pilot's
2000 site iterations change how it weighs the true scan?  CPU only.

The v1 true blocks (obs_layout.py docstring): prop 0:89 | scan 89:197 | priv_explicit 197:206 | priv_latent 206:259 |
history 259:1149.  The network slices (V1_NETWORK_SIZES 75/132/9/41/10, actor_critic_with_encoder.py forward):
prop 0:75, scan-encoder input 75:207, priv_explicit 207:216, priv_latent 216:257, history = last 750 = 399:1149.

For T* (model_25992) and the pilot (model_27991):
  * the scan encoder's first Linear (132 inputs): per input-group L2 norm of the weight columns, and
    'effective' = column norm x the column's std over the trench + ledge_down es1 bank states (the eval inputs);
  * the pilot - T* relative weight change per module (Frobenius), to see where the 2000 iterations went;
  * gradient saliency of the eval forward (teacher_load.eval_forward) per true block AND per scan-encoder input
    group, on the same bank states (sum |d a / d x| over actions and columns, mean over states).
Writes ../scan_encoder_weights.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
            "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
OUT = CAMP / "results" / "stop1" / "diag" / "scan_encoder_weights.json"
CK = {"tstar": "/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
               "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt",
      "pilot": "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
               "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/model_27991.pt"}
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
BANKS = {"pilot": [LR / "SITE7_pilot/site_trench__omni/seed001", LR / "SITE7_pilot/site_ledge_down__omni/seed001"],
         "tstar": [LR / "SITE6_tstar/site_trench__omni/seed001", LR / "SITE6_tstar/site_ledge_down__omni/seed001"]}

spec = importlib.util.spec_from_file_location("diag_teacher_load", str(CAMP / "scripts" / "teacher_load.py"))
TL = importlib.util.module_from_spec(spec)
sys.modules["diag_teacher_load"] = TL
spec.loader.exec_module(TL)

# scan-encoder input groups, in TRUE-column terms (network slice 75:207)
ENC_GROUPS = {"prop_tail_75_89": (75, 89), "true_scan_89_197": (89, 197), "true_priv_explicit_197_206": (197, 206),
              "true_priv_latent_col206_mass": (206, 207)}
TRUE_BLOCKS = {"prop": (0, 89), "scan": (89, 197), "priv_explicit": (197, 206), "priv_latent": (206, 259),
               "history": (259, 1149)}


def bank_obs(dirs, n_max=4000, seed=0):
    xs = []
    for d in dirs:
        st = sorted(p for p in d.iterdir() if p.is_dir())[0]
        with np.load(st / "site_rec" / "bank_w00.npz") as z:
            m = np.asarray(z["alive"], bool)
            xs.append(np.asarray(z["obs"], np.float32)[m])
    x = np.concatenate(xs)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(n_max, len(x)), replace=False)
    return x[idx]


def main():
    sd = {}
    res = {"groups": ENC_GROUPS, "true_blocks": TRUE_BLOCKS}
    nets = {}
    for who, ck in CK.items():
        d = torch.load(ck, map_location="cpu", weights_only=False)
        sd[who] = d["model_state_dict"]
        nets[who] = TL.load(ck)
    W = {who: sd[who]["actor.scan_encoder.0.weight"].numpy() for who in sd}
    res["scan_encoder_first_layer_shape"] = list(W["tstar"].shape)
    for who in ("tstar", "pilot"):
        x = bank_obs(BANKS[who])
        std = x[:, 75:207].std(axis=0)
        rec = {}
        for g, (a, b) in ENC_GROUPS.items():
            cols = slice(a - 75, b - 75)
            cn = np.linalg.norm(W[who][:, cols], axis=0)
            rec[g] = {"n_cols": b - a, "weight_col_norm_sum": float(cn.sum()), "weight_col_norm_mean": float(cn.mean()),
                      "effective_sum(norm*std)": float((cn * std[cols]).sum()),
                      "input_std_mean": float(std[cols].mean())}
        tot = sum(v["effective_sum(norm*std)"] for v in rec.values())
        for v in rec.values():
            v["effective_share"] = v["effective_sum(norm*std)"] / tot
        res[f"scan_encoder_inputs_{who}"] = rec
        # gradient saliency, eval forward
        actor, est, layout = nets[who]
        xt = torch.tensor(x, requires_grad=True)
        a = TL.eval_forward(actor, est, layout, xt)
        # sum_j |da_j/dx_c| (per action)
        G = np.zeros(x.shape[1])
        for j in range(a.shape[1]):
            gj = torch.autograd.grad(a[:, j].sum(), xt, retain_graph=True)[0].abs().numpy()
            G += gj.mean(axis=0)
        res[f"saliency_true_blocks_{who}"] = {k: float(G[s:e].sum()) for k, (s, e) in TRUE_BLOCKS.items()}
        res[f"saliency_enc_groups_{who}"] = {k: float(G[s:e].sum()) for k, (s, e) in ENC_GROUPS.items()}
        res[f"n_states_{who}"] = int(len(x))
    # where did the pilot's 2000 iterations change the weights?
    ch = {}
    for k in sd["tstar"]:
        if not k.startswith("actor.") and not k.startswith("critic"):
            continue
        a, b = sd["tstar"][k].float(), sd["pilot"][k].float()
        if a.ndim == 0:
            continue
        ch[k] = {"rel_change": float((b - a).norm() / (a.norm() + 1e-12)), "numel": int(a.numel())}
    res["rel_weight_change_pilot_vs_tstar"] = ch
    # per input-group change of the scan encoder first layer
    res["scan_encoder_first_layer_rel_change_by_group"] = {
        g: float(np.linalg.norm(W["pilot"][:, a - 75:b - 75] - W["tstar"][:, a - 75:b - 75]) /
                 (np.linalg.norm(W["tstar"][:, a - 75:b - 75]) + 1e-12)) for g, (a, b) in ENC_GROUPS.items()}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k == "rel_weight_change_pilot_vs_tstar":
            for kk, vv in v.items():
                if kk.endswith("weight"):
                    print("  change", kk, round(vv["rel_change"], 4))
        else:
            print(k, json.dumps(v)[:600])


if __name__ == "__main__":
    main()
