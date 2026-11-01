"""Report-only: terrain-input saturation (|x| >= 0.999 = at the obs clip) vs saliency on hazard states."""
import sys
sys.dont_write_bytecode = True
import importlib.util, json
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(16)
SCRIPTS = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/"
               "parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/scripts")
spec = importlib.util.spec_from_file_location("site_teacher_probes", str(SCRIPTS / "probes.py"))
P = importlib.util.module_from_spec(spec); sys.modules["site_teacher_probes"] = P; spec.loader.exec_module(P)
TL, AT = P.TL, P.AT
OL = TL.obs_layout()


def rank(v):
    o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v)); return r


def spear(a, b):
    if len(a) < 3:
        return None
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


out = {}
args = sys.argv[2:]
for spec_ in args:
    name, ck, kind, label, bank_dir = spec_.split("=")
    actor, est, layout = TL.load(Path(ck))
    for p in (*actor.parameters(), *est.parameters()):
        p.requires_grad_(False)
    sl = OL.block_slices(layout.name)
    bank = P.load_bank(Path(bank_dir))
    x = torch.as_tensor(np.asarray(bank["obs"], np.float32))
    if kind == "suite":
        m = P.moving_mask(bank)
    else:
        R = AT.Raster.from_dump(Path(bank_dir) / "layers.npz")
        cls, _ = P.gate_d_classes(bank, kind, R)
        m = cls == 1
    xs = x[m]
    scan = xs[:, sl["scan"]].numpy()
    sat = (np.abs(scan) >= 0.999).mean(1)
    S = P.saliency(actor, est, layout, xs, OL.terrain_slice(layout.name))
    q = np.quantile(sat, [0.25, 0.5, 0.75])
    lo, hi = sat <= q[0], sat >= q[2]
    rec = {"n": int(m.sum()), "scan_sat_frac_mean": float(sat.mean()), "scan_sat_frac_q": q.tolist(),
           "scan_abs_mean": float(np.abs(scan).mean()), "S_mean": float(S.mean()),
           "spearman_S_vs_sat": spear(S, sat),
           "spearman_S_vs_scan_abs": spear(S, np.abs(scan).mean(1)),
           "S_mean_low_absq": float(S[np.abs(scan).mean(1) <= np.quantile(np.abs(scan).mean(1), 0.25)].mean()),
           "S_mean_high_absq": float(S[np.abs(scan).mean(1) >= np.quantile(np.abs(scan).mean(1), 0.75)].mean()),
           "S_mean_low_sat_quartile": float(S[lo].mean()) if lo.any() else None,
           "S_mean_high_sat_quartile": float(S[hi].mean()) if hi.any() else None}
    if "foot_patches" in sl:
        pt = xs[:, sl["foot_patches"]].numpy()
        rec["patch_sat_frac_mean"] = float((np.abs(pt) >= 0.999).mean())
    out[f"{name}.{label}"] = rec
    print(name, label, json.dumps(rec), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
