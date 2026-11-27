"""The stand net's forward path, through the trainer's own code (PLAN A1 "Net", CARD "Stand net").

* ``sh_dagger_core`` (and through it ``sh_core`` and ``sn_common``) is loaded by path, after the plant variables are
  set; the runner refuses to start unless ``sh_core.H_SETTLED`` reads 0.9134.
* The policy classes come from ``parkour/scripts/rsl_rl/modules`` through a synthetic package that bypasses its
  ``__init__`` (which imports the PPO runner and isaaclab), as audit probe P1 does.
* ``rsl_rl.utils.resolve_nn_activation`` -- the one rsl_rl symbol those module files import -- comes from the real
  rsl_rl when it is importable, else from :func:`install_rsl_rl_shim` (the laptop has no rsl_rl, CARD D5).
* The checkpoint path and its sha256 are runner settings; the sha256 is checked before ``torch.load`` (AUDIT 14).
* The forward is ``sh_core.stand_net_input`` (estimate on the unmasked prop, mask, column 15) ->
  ``act_inference(hist_encoding=True)`` -> ``sh_core.stand_action`` (clamp, 0.25 deadband, + q(h), rod clamps).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

from . import layout

SHIM_NAME = "rsl_rl"
_PKG = "_snr_rslmods"
_LOADED: dict = {}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- the rsl_rl shim
def resolve_nn_activation(act_name: str):
    """The same mapping as ``rsl_rl.utils.resolve_nn_activation`` (rsl_rl 2.x; pinned by the shim test)."""
    import torch  # noqa: PLC0415

    act_dict = {
        "elu": torch.nn.ELU(),
        "selu": torch.nn.SELU(),
        "relu": torch.nn.ReLU(),
        "crelu": torch.nn.CELU(),
        "lrelu": torch.nn.LeakyReLU(),
        "tanh": torch.nn.Tanh(),
        "sigmoid": torch.nn.Sigmoid(),
        "softplus": torch.nn.Softplus(),
        "gelu": torch.nn.GELU(),
        "swish": torch.nn.SiLU(),
        "mish": torch.nn.Mish(),
        "identity": torch.nn.Identity(),
    }
    act_name = act_name.lower()
    if act_name in act_dict:
        return act_dict[act_name]
    raise ValueError(f"Invalid activation function '{act_name}'. Valid activations are: {list(act_dict.keys())}")


def real_rsl_rl_available() -> bool:
    mod = sys.modules.get(SHIM_NAME)
    if mod is not None:
        return not getattr(mod, "__snr_shim__", False)
    return importlib.util.find_spec(SHIM_NAME) is not None


def install_rsl_rl_shim(*, force: bool = False) -> str:
    """Make ``from rsl_rl.utils import resolve_nn_activation`` work. Returns "real" or "shim".

    Without ``force`` the real rsl_rl wins when it is importable. The shim is two empty module objects in
    ``sys.modules`` (``rsl_rl`` and ``rsl_rl.utils``) carrying only :func:`resolve_nn_activation`.
    """
    if not force and real_rsl_rl_available():
        return "real"
    pkg = types.ModuleType(SHIM_NAME)
    pkg.__path__ = []  # a package, so "rsl_rl.utils" resolves to the submodule below
    pkg.__snr_shim__ = True
    utils = types.ModuleType(SHIM_NAME + ".utils")
    utils.resolve_nn_activation = resolve_nn_activation
    utils.__snr_shim__ = True
    pkg.utils = utils
    sys.modules[SHIM_NAME] = pkg
    sys.modules[SHIM_NAME + ".utils"] = utils
    return "shim"


def remove_rsl_rl_shim() -> None:
    for name in (SHIM_NAME + ".utils", SHIM_NAME):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "__snr_shim__", False):
            del sys.modules[name]


# --------------------------------------------------------------------------- loaders
def _load_by_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = old
    return mod


def load_trainer_code(*, force_shim: bool = False):
    """``(sh_dagger_core, sh_core, policy_cls, est_cls, rsl_mode)``, loaded once per process."""
    if "dc" in _LOADED:
        return _LOADED["dc"], _LOADED["dc"].SH, _LOADED["policy_cls"], _LOADED["est_cls"], _LOADED["rsl_mode"]
    missing = layout.missing_files()
    if missing:
        raise FileNotFoundError(f"the runner needs these files of the repo layout: {missing}")
    layout.apply_plant_env()
    rsl_mode = install_rsl_rl_shim(force=force_shim)
    dc = _load_by_path(layout.SH_DAGGER_CORE_PATH, "_snr_sh_dagger_core")
    sh = dc.SH
    if float(sh.H_SETTLED) != layout.H_SETTLED_EXPECTED or not sh.HW_LEG:
        raise RuntimeError(f"sh_core reads H_SETTLED {sh.H_SETTLED} (hw leg {sh.HW_LEG}); the stand net needs "
                           f"{layout.H_SETTLED_EXPECTED} on A15+B_hw1124 (is this robot-stand-network-retrain?)")
    # sh_core loads sh_kin, its q table and R's module lazily, and sh_kin reads the plant variables at ITS import:
    # force every lazy load now, while the plant variables are set (and refuse a mismatch at start, not mid-run)
    import torch  # noqa: PLC0415

    sh._kin()
    sh.stand_action(torch.zeros(1, 18), torch.tensor([sh.H_SETTLED], dtype=torch.float64), deadband=0.25)
    sh.SN.load_rst()
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [str(layout.RSL_MODULES_DIR)]
    sys.modules[_PKG] = pkg
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        crab = importlib.import_module(_PKG + ".crab_actor_critic_with_encoder")
        est_mod = importlib.import_module(_PKG + ".feature_extractors.estimator")
    finally:
        sys.dont_write_bytecode = old
    _LOADED.update(dc=dc, policy_cls=crab.CrabHexActorCriticRMA, est_cls=est_mod.DefaultEstimator,
                   rsl_mode=rsl_mode)
    return dc, sh, crab.CrabHexActorCriticRMA, est_mod.DefaultEstimator, rsl_mode


def load_agent_cfg(path=None) -> dict:
    doc = json.loads(Path(path or layout.AGENT_JSON).read_text())
    return doc["agent"]


# --------------------------------------------------------------------------- the net
@dataclass
class NetOut:
    mu: "object"          # (N, 18) raw actor mean (unclipped)
    a_stand: "object"     # (N, 18) the executed stand action: q(h) + deadband(clamp(mu, +-1)); rods +-4.8, cams +-1
    q18: "object"         # (N, 18) the posture map at h


class StandNet:
    """The stand network + its estimator, loaded strictly from a sha-checked checkpoint (CPU)."""

    def __init__(self, ckpt_path, ckpt_sha256: str | None, *, agent_cfg: dict | None = None,
                 deadband: float = 0.25, force_shim: bool = False, check_sha: bool = True):
        import torch  # noqa: PLC0415

        self.dc, self.sh, policy_cls, est_cls, self.rsl_mode = load_trainer_code(force_shim=force_shim)
        self.cfg = agent_cfg if agent_cfg is not None else load_agent_cfg()
        self.ckpt_path = str(ckpt_path)
        self.ckpt_sha256 = sha256_file(ckpt_path)
        if check_sha and ckpt_sha256 and self.ckpt_sha256 != ckpt_sha256:
            raise RuntimeError(f"checkpoint {ckpt_path} sha256 {self.ckpt_sha256} != the configured {ckpt_sha256}")
        if check_sha and not ckpt_sha256:
            raise RuntimeError("no checkpoint sha256 configured (AUDIT 14: check model_1500.pt's sha256 at load)")
        self.deadband = self.sh.check_deadband(deadband)
        self.p0, self.p1, self.num_prop, self.num_hist = self.dc.priv_cols(self.cfg)
        with torch.no_grad():         # never torch.set_grad_enabled(False): that switches autograd off process-wide
            self.policy, self.estimator, ck = self.dc.load_strict(ckpt_path, policy_cls, est_cls, self.cfg, "cpu")
        self.iter = ck.get("iter")
        self.torch = torch

    def forward(self, obs, h_lim, *, restoring=None) -> NetOut:
        """``obs`` (N, 1149) float32, ``h_lim`` (N,) or scalar (float64). ``restoring``: the golden's restore rows."""
        torch = self.torch
        if obs.dim() != 2 or int(obs.shape[1]) != layout.NUM_OBS:
            raise ValueError(f"obs must be (N, {layout.NUM_OBS}), got {tuple(obs.shape)}")
        n = int(obs.shape[0])
        h = torch.as_tensor(h_lim, dtype=torch.float64).reshape(-1)
        if h.numel() == 1 and n > 1:
            h = h.expand(n).clone()
        with torch.inference_mode():
            x = self.sh.stand_net_input(obs, self.estimator, p0=self.p0, p1=self.p1, num_prop=self.num_prop,
                                        mask=1, h_cmd_limited=h, restoring=restoring)
            mu = self.policy.act_inference(x, hist_encoding=True)
            a_stand, q = self.sh.stand_action(mu, h, deadband=self.deadband)
        return NetOut(mu, a_stand, q)
