"""Q4 (STOP 1b diag, angle "blockers"): did pilot-2's ACTOR change specifically on GB-latched states? CPU forward
(``scripts/teacher_load.py``, the harness's teacher branch) of T* (model_25992), pilot-1 and pilot-2 (model_27991 each)
on the observation banks of the es1 blocker rows (``site_rec/bank_w00.npz``, every 10th step), with each bank sample
classed by the product GB predicate (probe S PRODUCT MODE) on its own episode:

  lat   moving hold, GB latched, before the episode's first crash step, no crash at that step;
  free  moving hold, neither latched nor yaw-blocked, before the first crash;
  stand the stand hold (segment 0).

Per class and model pair: RMS over action dims of mu_A - mu_B (same observation). The command counterfactual
obs0 = obs with the observed command zeroed (prop slots 5 / 8 / 9 and the same slots of all 10 history frames, true
v1 blocks: prop 89, history 259 + 89 f) gives each model's own stop direction d_X = mu_X(obs0) - mu_X(obs); the
'conditioning ratio' ||mu_X(obs) - mu_X(obs0)|| on lat / on free (1 = the latch changes nothing about how the policy
follows the command; < 1 = it follows the command less where it is latched), and the projection of
(mu_pilot - mu_T*) on d_T* (share of the T* stop direction the pilot moved along). Policy std from the checkpoint.

argv: out.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[3]
sys.path.insert(0, str(CAMP / "results" / "replan" / "scripts"))
sys.path.insert(0, str(CAMP / "scripts"))
import probe_slack as PS  # noqa: E402
import teacher_load as TL  # noqa: E402

AT = PS.AT
ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
LOGS = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
            "crab_hex_omni_teacher")
CKPT = {
    "tstar": Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/"
                  "2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt"),
    "pilot1": LOGS / "2026-10-29_03-14-29_SITE7_pilot/model_27991.pt",
    "pilot2": LOGS / "2026-10-29_21-14-18_SITE7b_pilot2/model_27991.pt",
}
STAMPS = {
    "pilot2_es1": ROWS / "SITE7b_pilot2/site_blockers__omni/seed001/2026-10-30_02-34-47",
    "tstar9_es1": ROWS / "SITE9_tstar/site_blockers__omni/seed001/2026-10-30_00-43-01",
}
MOVING_SEGS = (1, 2, 3, 4, 7)
CMD_SLOTS = (8, 9, 5)             # obs slot of cmd col 0 / 1 / 2 (run_meta observed_command_slots)
PROP, HIST0, NF = 89, 259, 10
OUT = Path(sys.argv[1])


def classes(stamp):
    PS.use_product()
    GB = PS.variants()["GB_w1.4_lead0.5"]
    eps = AT.load_episodes(stamp)
    R = PS.Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    AT.attach_crash(eps, crash)
    cls = {}
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(stamp, ep, crash)
        hit = PS.crash_bodysteps(ep, R, crash, n)
        st = hit.any(1)
        pr = PS.predicate(R, A, GB)
        tf = int(np.argmax(st)) if st.any() else n
        mov = np.isin(A["seg"], MOVING_SEGS) & (np.linalg.norm(A["cmd"][:, :2], axis=1) >= 0.05)
        pre = (np.arange(n) < tf) & ~st
        c = np.full(n, "", dtype=object)
        c[mov & pre & pr["lat"]] = "lat"
        c[mov & pre & ~pr["lat"] & ~pr["yaw"]] = "free"
        c[A["seg"] == 0] = "stand"
        c[0] = ""
        cls[int(A["ei"])] = c
    return cls


def zero_cmd(x):
    x0 = x.clone()
    for s in CMD_SLOTS:
        x0[:, s] = 0.0
        for f in range(NF):
            x0[:, HIST0 + PROP * f + s] = 0.0
    return x0


def rms(a):
    return float(torch.sqrt((a ** 2).mean()).item())


def main():
    models = {k: TL.load(p) for k, p in CKPT.items()}
    std = {}
    for k, p in CKPT.items():
        d = torch.load(str(p), map_location="cpu", weights_only=False)["model_state_dict"]
        sk = [kk for kk in d if "std" in kk.lower()]
        std[k] = {kk: d[kk].float().tolist() for kk in sk}
    res = {"ckpt": {k: str(v) for k, v in CKPT.items()}, "std_params": std, "rows": {}}
    for label, stamp in STAMPS.items():
        cls = classes(stamp)
        b = np.load(stamp / "site_rec" / "bank_w00.npz")
        keep = []
        lab = []
        for i, (e, t, al) in enumerate(zip(b["env_index"], b["t"], b["alive"])):
            c = cls.get(int(e))
            if c is None or not al or t >= len(c) or c[t] == "":
                continue
            keep.append(i)
            lab.append(c[t])
        keep = np.asarray(keep)
        lab = np.asarray(lab)
        x = torch.as_tensor(b["obs"][keep])
        # check: history frames carry the command in the same slots
        chk = {f: float(np.corrcoef(b["obs"][keep, 8], b["obs"][keep, HIST0 + PROP * f + 8])[0, 1]) for f in (0, 9)}
        x0 = zero_cmd(x)
        mu, mu0 = {}, {}
        with torch.no_grad():
            for k, (a, e, lay) in models.items():
                mu[k] = TL.eval_forward(a, e, lay, x)
                mu0[k] = TL.eval_forward(a, e, lay, x0)
        # sanity: the recorded action equals T*/pilot's own forward on its own row
        own = "pilot2" if label.startswith("pilot2") else "tstar"
        rec_act = torch.as_tensor(b["action"][keep])
        r = {"n": {c: int((lab == c).sum()) for c in ("lat", "free", "stand")}, "hist_cmd_corr": chk,
             "own_forward_vs_recorded_action_max_abs": float((mu[own] - rec_act).abs().max().item())}
        for c in ("lat", "free", "stand"):
            m = torch.as_tensor(lab == c)
            if not bool(m.any()):
                continue
            rc = {}
            for A_, B_ in (("pilot2", "tstar"), ("pilot1", "tstar"), ("pilot2", "pilot1")):
                rc[f"rms_mu_{A_}-{B_}"] = rms(mu[A_][m] - mu[B_][m])
            for k in models:
                rc[f"rms_follow_cmd_{k}"] = rms(mu[k][m] - mu0[k][m])   # ||mu(obs) - mu(obs0)||
            d = (mu0["tstar"][m] - mu["tstar"][m])
            for k in ("pilot1", "pilot2"):
                delta = mu[k][m] - mu["tstar"][m]
                rc[f"proj_{k}_on_tstar_stopdir"] = float(((delta * d).sum() / (d * d).sum()).item())
                rc[f"cos_{k}_vs_tstar_stopdir"] = float(((delta * d).sum() / (delta.norm() * d.norm())).item())
            rc["rms_action_mu_tstar"] = rms(mu["tstar"][m])
            r[c] = rc
        for k in models:
            if "lat" in r and "free" in r:
                r[f"conditioning_ratio_{k}"] = r["lat"][f"rms_follow_cmd_{k}"] / r["free"][f"rms_follow_cmd_{k}"]
        res["rows"][label] = r
        print(label, json.dumps(r, indent=1), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
