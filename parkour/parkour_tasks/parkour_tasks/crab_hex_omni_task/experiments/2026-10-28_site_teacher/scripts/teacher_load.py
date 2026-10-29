#!/usr/bin/env python3
"""Load an omni TEACHER checkpoint on the CPU and run the harness's eval forward (DESIGN §8.3; no Isaac).

    actor, estimator, layout = load(ckpt)
    a = eval_forward(actor, estimator, layout, x)          # x: (n, total_width) raw policy observations

The network is ``CrabHexActorCriticRMA`` with the omni teacher runner's LITERAL dims (actor 512-256-128, scan
encoder 128-64-32, priv encoder 64-20, ELU, history channel 10, ``soft`` std; estimator 128-64) and the NETWORK
slices of ``obs_layout.network_sizes(layout, H)`` -- ``layout`` / ``H`` from the checkpoint's ``omni_obs_layout``
record, absent = v1 (T*). Both state dicts load STRICTLY.

EVAL FORWARD = the harness's teacher branch exactly (``eval_crab_hex_gait.py``: ``obs[:, num_prop + num_scan :
+ num_priv_explicit] = estimator.inference(obs[:, :num_prop]); actions = policy(obs, hist_encoding=True)``), with
the offsets from ``obs_layout.estimator_io`` (the NETWORK sizes; v1 ``0:75 -> 207:216``, v2 ``0:89 -> 952:961``).
Never the true priv_explicit block for v1 (197:206): the harness never runs that forward. :func:`eval_forward` is
differentiable w.r.t. the raw ``x`` (the estimator runs its plain ``forward``, not the ``no_grad`` inference
wrapper), so a gradient through the overwritten columns ``est_out`` is zero and the estimator inputs carry the
estimator path's share.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib  # noqa: E402
import importlib.util  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OMNI = CAMP.parents[1]                                     # .../crab_hex_omni_task
REPO = OMNI.parents[3]                                     # the checkout root
MODULES = REPO / "parkour" / "scripts" / "rsl_rl" / "modules"
OBS_LAYOUT_PY = OMNI / "config" / "crab_hex" / "obs_layout.py"
#: the private package name the unit tests use for ``parkour/scripts/rsl_rl/modules`` (one module identity)
PKG = "_krabby_rsl_rl_modules"

#: The omni teacher runner's literal network (T* ``params/agent.yaml``; DESIGN §8.3).
ACTOR_HIDDEN = (512, 256, 128)
CRITIC_HIDDEN = (512, 256, 128)
SCAN_ENCODER = (128, 64, 32)
PRIV_ENCODER = (64, 20)
ESTIMATOR_HIDDEN = (128, 64)
HISTORY_CHANNEL = 10
ACTIVATION = "elu"
STD_TYPE = "soft"
INIT_STD = 0.8
NUM_ACTIONS = 18


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def obs_layout():
    return _load(OBS_LAYOUT_PY, "site_teacher_obs_layout")


def modules():
    """``parkour/scripts/rsl_rl/modules`` under :data:`PKG` -> (crab actor-critic module, estimator module)."""
    if str(REPO / "parkour") not in sys.path:
        sys.path.insert(0, str(REPO / "parkour"))
    if PKG not in sys.modules:
        spec = importlib.util.spec_from_file_location(PKG, MODULES / "__init__.py",
                                                      submodule_search_locations=[str(MODULES)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[PKG] = pkg
        spec.loader.exec_module(pkg)
    return (importlib.import_module(f"{PKG}.crab_actor_critic_with_encoder"),
            importlib.import_module(f"{PKG}.feature_extractors.estimator"))


@dataclass(frozen=True)
class Layout:
    """The checkpoint's observation layout: ``name`` v1 / v2, ``hist_frames``, the record (None for v1)."""
    name: str
    hist_frames: int
    record: dict | None

    @property
    def sizes(self) -> dict:
        return obs_layout().network_sizes(self.name, self.hist_frames)

    @property
    def width(self) -> int:
        return obs_layout().total_width(self.name)

    def estimator_io(self) -> tuple[slice, slice]:
        return obs_layout().estimator_io(self.name)


def layout_of(ckpt_dict: dict) -> Layout:
    rec = ckpt_dict.get("omni_obs_layout")
    if rec is None:
        return Layout("v1", 10, None)
    return Layout(str(rec["layout"]), int(rec.get("hist_frames", 10)), dict(rec))


def build(layout: Layout, num_actions: int = NUM_ACTIONS, critic_extra: int = 0):
    """An untrained (actor-critic, estimator) pair of the omni teacher's shape for ``layout`` (CPU, eval mode).
    ``critic_extra``: the critic-only group's extra columns (PLAN_rev1 rec 7; 0 = no group), so a critic-armed
    checkpoint's critic (policy width + 4) loads strictly too."""
    crab, est = modules()
    s = layout.sizes
    policy = crab.CrabHexActorCriticRMA(
        layout.width + int(critic_extra), num_actions, actor_hidden_dims=list(ACTOR_HIDDEN),
        critic_hidden_dims=list(CRITIC_HIDDEN),
        activation=ACTIVATION, init_noise_std=INIT_STD, noise_std_type=STD_TYPE,
        priv_encoder_dims=list(PRIV_ENCODER), scan_encoder_dims=list(SCAN_ENCODER), tanh_encoder_output=False,
        actor={"num_prop": s["num_prop"], "num_scan": s["num_scan"], "num_priv_explicit": s["num_priv_explicit"],
               "num_priv_latent": s["num_priv_latent"], "num_hist": s["num_hist"], "class_name": "Actor",
               "state_history_encoder": {"class_name": "StateHistoryEncoder", "channel_size": HISTORY_CHANNEL}})
    estimator = est.DefaultEstimator(num_prop=s["num_prop"], num_priv_explicit=s["num_priv_explicit"],
                                     hidden_dims=list(ESTIMATOR_HIDDEN), activation=ACTIVATION)
    return policy.eval(), estimator.eval()


def load(ckpt):
    """``(actor, estimator, layout)`` of a teacher checkpoint (CPU, eval mode, strict state-dict loads)."""
    import torch  # noqa: PLC0415

    d = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    layout = layout_of(d)
    msd = d["model_state_dict"]
    n_act = int(msd["actor.actor_backbone.6.bias"].shape[0]) if "actor.actor_backbone.6.bias" in msd else NUM_ACTIONS
    crec = d.get("omni_critic_obs")                    # the runner's CRITIC_OBS_CKPT_KEY (absent = no critic group)
    policy, estimator = build(layout, n_act, critic_extra=int(crec["extra_dim"]) if crec else 0)
    policy.load_state_dict(msd, strict=True)
    estimator.load_state_dict(d["estimator_state_dict"], strict=True)
    return policy.actor.eval(), estimator.eval(), layout


def eval_forward(actor, estimator, layout: Layout, x):
    """The harness's teacher forward on raw observations ``x`` (n, width): the estimator writes the network's
    priv_explicit slice from the network's prop slice, then ``actor(x_e, hist_encoding=True)``. Differentiable."""
    est_in, est_out = layout.estimator_io()
    x_e = x.clone()
    x_e[:, est_out] = estimator(x[:, est_in])
    return actor(x_e, hist_encoding=True)


def harness_forward(actor, estimator, layout: Layout, x):
    """The harness's literal code path (in place on a copy, ``estimator.inference``, sizes from the estimator's own
    cfg = ``network_sizes``): the reference :func:`eval_forward` is tested against."""
    import torch  # noqa: PLC0415

    s = layout.sizes
    num_prop, num_scan, npe = s["num_prop"], s["num_scan"], s["num_priv_explicit"]
    obs = x.clone()
    with torch.no_grad():
        obs[:, num_prop + num_scan: num_prop + num_scan + npe] = estimator.inference(obs[:, :num_prop])
        return actor(obs, hist_encoding=True)


if __name__ == "__main__":
    import torch

    a, e, lay = load(sys.argv[1])
    x = torch.zeros(2, lay.width)
    print(f"TEACHER_LOAD layout={lay.name} H={lay.hist_frames} width={lay.width} sizes={lay.sizes} "
          f"estimator_io={lay.estimator_io()} a0={eval_forward(a, e, lay, x)[0, :3].tolist()}")
