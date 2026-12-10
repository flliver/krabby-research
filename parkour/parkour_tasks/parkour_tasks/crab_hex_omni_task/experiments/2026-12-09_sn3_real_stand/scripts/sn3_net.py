#!/usr/bin/env python3
"""sn3 step 5: the stand network, Kit-free (torch + rsl_rl only).

* :func:`build` -- the policy (``CrabHexActorCriticRMA`` from the H19 TDR walker's agent.yaml) with the WARM START
  loaded strictly (Nick 2026-12-10 round 2: the H19 SH stand net model_5000, sha 3cdde4bf), and its estimator, which
  must equal the H19 TDR walker's (S1, sha a3b201c1) bitwise when that file is present. Trainable (round 2):
  ``actor.actor_backbone``, ``actor.scan_encoder``, ``actor.history_encoder``; the estimator, the priv encoder, the
  critic and the std stay frozen.
* :class:`StandForward` -- the FULL forward the robot runs (the ONNX): the runner's 1149-wide ENV-layout row in
  (E 15 = the height code, E 207-215 = 0, E 65-88 unmasked) -> the 18 raw actions ``a_net`` out:

  1. ``est = estimator(E[0:75] with col 15 = 0)`` (the estimator never saw the height code: its walker hid col 15);
  2. ``x = obs`` with E 65-82 = 0 in the current step and in each of the 10 history frames (259 + 89 j + 65..82),
     E 207-215 = est (the A-mask, now on the last action only: E 83-88, current sense, stays live, IO-MAP Q3);
  3. ``a_net = actor(x, hist_encoding=True)`` (scan encoder on E 75-206, history encoder on E 399-1148 as 10 x 75,
     backbone on cat(E 0-74, scan latent, E 207-215, hist latent)).

  It equals the repo's stand-net path (``sn_common.stand_net_input`` + ``stand_mask_obs`` + ``act_inference``) except
  that E 83-88 is not overwritten with -0.5 (:func:`selftest` checks both, against an independent re-implementation).

    python -I sn3_net.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
OMNI = HERE.parents[2]
REPO = OMNI.parents[3]
NUM_OBS, NUM_ACT = 1149, 18
NUM_PROP, P0, P1 = 75, 207, 216
HIST0, FRAME, N_HIST = 259, 89, 10
HEIGHT_COL = 15
MASK_COLS = tuple(range(65, 83))                 # last action, cols 0-17 (E 65-82); E 83-88 live
WARM = OMNI / "policy" / "h19_stand_net" / "model_5000.pt"
WARM_SHA = "3cdde4bfc3646583"                    # prefix; full sha recorded in every record
WALKER_SPEC = OMNI / "experiments" / "2026-11-25_hw1124_full_retrain" / "results" / "H19" / "stand" / "main" / "walker_spec.json"
TRAINABLE = ("actor.actor_backbone", "actor.scan_encoder", "actor.history_encoder")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _classes():
    p = str(REPO / "parkour" / "scripts" / "rsl_rl")
    if p not in sys.path:
        sys.path.insert(0, p)
    from modules.crab_actor_critic_with_encoder import CrabHexActorCriticRMA  # noqa: PLC0415
    from modules.feature_extractors.estimator import DefaultEstimator  # noqa: PLC0415
    return CrabHexActorCriticRMA, DefaultEstimator


def walker_spec() -> dict:
    return json.loads(WALKER_SPEC.read_text())["spec"]


def agent_cfg(path=None) -> tuple[dict, dict]:
    import yaml  # noqa: PLC0415
    path = Path(path or walker_spec()["S1_AGENT_YAML"])
    cfg = yaml.safe_load(path.read_text())
    pc = copy.deepcopy(cfg["policy"])
    pc.pop("class_name", None)
    ec = copy.deepcopy(cfg["estimator"])
    ec.pop("class_name", None)
    return pc, ec


def mask_vector(device="cpu") -> torch.Tensor:
    m = torch.ones(NUM_OBS, device=device)
    for c in MASK_COLS:
        m[c] = 0.0
        for j in range(N_HIST):
            m[HIST0 + FRAME * j + c] = 0.0
    m[P0:P1] = 0.0
    return m


class StandForward(nn.Module):
    """runner row (B, 1149) -> a_net (B, 18). See the module doc."""

    def __init__(self, actor: nn.Module, estimator: nn.Module):
        super().__init__()
        self.actor = actor
        self.estimator = estimator
        self.register_buffer("mask", mask_vector())
        e = torch.ones(NUM_PROP)
        e[HEIGHT_COL] = 0.0
        self.register_buffer("est_mask", e)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        est = self.estimator(obs[:, :NUM_PROP] * self.est_mask)
        x = obs * self.mask
        x = torch.cat([x[:, :P0], est, x[:, P1:]], dim=1)
        return self.actor(x, True)


def build(device="cpu", warm_path=WARM, *, check_s1=True, agent_yaml=None):
    """-> (policy, estimator, record). The policy carries the warm start; requires_grad only on TRAINABLE."""
    Pol, Est = _classes()
    pc, ec = agent_cfg(agent_yaml)
    pol = Pol(NUM_OBS, NUM_ACT, **pc)
    ck = torch.load(str(warm_path), map_location="cpu", weights_only=False)
    pol.load_state_dict(ck["model_state_dict"], strict=True)
    est = Est(**ec)
    est.load_state_dict(ck["estimator_state_dict"], strict=True)
    rec = {"warm_path": str(warm_path), "warm_sha256": sha256_file(warm_path), "warm_iter": ck.get("iter")}
    if not rec["warm_sha256"].startswith(WARM_SHA) and Path(warm_path) == WARM:
        raise RuntimeError(f"warm start sha {rec['warm_sha256'][:16]} != {WARM_SHA}")
    if check_s1:
        sp = walker_spec()
        s1 = Path(sp["S1_CKPT"])
        if s1.is_file():
            s1k = torch.load(str(s1), map_location="cpu", weights_only=False)
            for k, v in s1k["estimator_state_dict"].items():
                if not torch.equal(v.cpu(), ck["estimator_state_dict"][k].cpu()):
                    raise RuntimeError(f"warm start estimator differs from S1's at {k}")
            rec["s1_estimator_equal"] = True
            rec["s1_path"] = str(s1)
        else:
            rec["s1_estimator_equal"] = None
        rec["s1_sha256_spec"] = sp["S1_SHA256"]
    pol.requires_grad_(False)
    est.requires_grad_(False)
    for name in TRAINABLE:
        mod = pol.get_submodule(name)
        mod.requires_grad_(True)
    rec["trainable"] = list(TRAINABLE)
    rec["n_trainable"] = int(sum(p.numel() for p in pol.parameters() if p.requires_grad))
    return pol.to(device), est.to(device).eval(), rec


def forward_module(pol, est) -> StandForward:
    return StandForward(pol.actor, est)


def export_onnx(fwd: StandForward, path, opset: int = 17):
    fwd = copy.deepcopy(fwd).cpu().eval()
    x = torch.zeros(1, NUM_OBS)
    torch.onnx.export(fwd, (x,), str(path), input_names=["obs"], output_names=["a_net"], opset_version=int(opset),
                      dynamic_axes={"obs": {0: "batch"}, "a_net": {0: "batch"}}, do_constant_folding=True,
                      dynamo=False)
    return str(path)


# ============================================================================================== checks
def _reference(pol, est, obs):
    """Independent re-implementation of the repo's stand-net path with the mask on E 65-82 only."""
    x = obs.clone()
    e_in = obs[:, :NUM_PROP].clone()
    e_in[:, HEIGHT_COL] = 0.0
    x[:, P0:P1] = est(e_in)
    x[:, 65:83] = 0.0
    for j in range(N_HIST):
        b = HIST0 + FRAME * j
        x[:, b + 65:b + 83] = 0.0
    return pol.act_inference(x, hist_encoding=True)


def selftest(n=64, seed=0) -> dict:
    pol, est, rec = build("cpu")
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, NUM_OBS, generator=g) * 0.5
    obs[:, P0:P1] = 0.0
    fwd = forward_module(pol, est).eval()
    with torch.no_grad():
        a = fwd(obs)
        b = _reference(pol, est, obs)
    out = {"max_abs_vs_reference": float((a - b).abs().max())}
    # E 83-88 reaches the output (scan encoder), E 65-82 does not (masked), E 207-215 input ignored
    with torch.no_grad():
        o2 = obs.clone(); o2[:, 83:89] += 0.3
        out["e83_88_effect"] = float((fwd(o2) - a).abs().max())
        o3 = obs.clone(); o3[:, 75:83] += 0.3; o3[:, 259 + 65:259 + 83] += 0.3
        out["e75_82_effect"] = float((fwd(o3) - a).abs().max())
        o4 = obs.clone(); o4[:, P0:P1] += 1.0
        out["e207_215_effect"] = float((fwd(o4) - a).abs().max())
        o5 = obs.clone(); o5[:, 65:75] += 0.3
        out["e65_74_effect_via_estimator"] = float((fwd(o5) - a).abs().max())
    out["record"] = rec
    ok = (out["max_abs_vs_reference"] < 1e-6 and out["e83_88_effect"] > 1e-4 and out["e75_82_effect"] == 0.0
          and out["e207_215_effect"] == 0.0 and out["e65_74_effect_via_estimator"] > 0.0)
    out["ok"] = bool(ok)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    o = ap.parse_args(argv)
    if o.selftest:
        r = selftest()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
