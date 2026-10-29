"""Observation layout v2 and the scan-ablation knob on the REAL omni term (site teacher DESIGN §4-§5, §10).

The harness of ``test_crab_hex_omni_observations.py``, widened to everything the v2 term reads: the shipped forward
``CrabHexParkourObservations.__call__`` (and its hooks) and the library base's ``_get_heights`` / ``reset`` are lifted
out of their sources with ``ast`` and exec'd onto a stub base class; the omni module is exec'd statement by
statement (imports skipped) on top of it, so the shipped ``__init__`` / ``__call__`` / overrides run unmodified. The
W1 / W3 producers (``site_raster.level_under`` / ``surface_under``, ``site_dr.foot_mu_eff`` /
``action_delay_steps`` / ``apply_prop_noise_``) and ``omni_events.payload_term`` are replaced in that namespace by
stubs, so this file never imports a sibling worker's module.

``V1_*_DIGEST`` pin the knob-off omni and forward outputs as they were BEFORE the v2 edit (DESIGN §10.1.2):
three steps, the first and third with fresh-episode rows, a scan refresh on steps 0 and 5.

Nothing is registered under ``isaaclab.*`` / ``parkour_isaaclab.*``.
"""

import ast
import hashlib
import importlib.util
import os
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
FWD_OBS_PY = TASKS / "crab_hex_forward_task/mdp/observations.py"
OMNI_OBS_PY = TASKS / "crab_hex_omni_task/mdp/crab_hex_omni_observations.py"
OBS_LAYOUT_PY = TASKS / "crab_hex_omni_task/config/crab_hex/obs_layout.py"
BASE_OBS_PY = REPO / "parkour/parkour_isaaclab/envs/mdp/observations.py"
TRAVEL_FRAME_PY = REPO / "parkour/parkour_isaaclab/envs/mdp/travel_frame.py"
PARKOUR_MDP_CFG_PY = TASKS / "crab_hex_forward_task/config/crab_hex/agents/parkour_mdp_cfg.py"

N = 6
NJ, NA, NC = 24, 18, 6
HISTORY = 10
N_PROP = 89


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is not None and Path(getattr(mod, "__file__", "")) == path:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ol = _load(OBS_LAYOUT_PY, "crab_hex_omni_obs_layout")
travel_frame = _load(TRAVEL_FRAME_PY, "travel_frame__site_obs_v2_test")
wrap_to_pi = travel_frame.wrap_to_pi


def _euler_xyz_from_quat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def _method_source(path: Path, cls: str, name: str) -> str | None:
    src = path.read_text()
    tree = ast.parse(src, str(path))
    body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls][0].body
    nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not nodes:
        return None
    node = nodes[0]
    return textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))


def _exec_methods(path: Path, cls: str, names, ns: dict) -> dict:
    out = {}
    for name in names:
        src = _method_source(path, cls, name)
        if src is None:
            continue
        local = dict(ns)
        exec(compile("from __future__ import annotations\n" + src, str(path), "exec"), local)
        out[name] = local[name]
    return out


_FWD_NS = {"torch": torch, "os": os, "wrap_to_pi": wrap_to_pi, "yaw_error": travel_frame.yaw_error,
           "euler_xyz_from_quat": _euler_xyz_from_quat, "warn_if_nonfinite": lambda *a, **k: None}
_FWD = _exec_methods(FWD_OBS_PY, "CrabHexParkourObservations",
                     ("__call__", "_steering_channels", "_command_channels", "_extra_head_dim",
                      "_extra_head_channels", "_clock_channels", "_obs_buf_hook"), _FWD_NS)
_BASE = _exec_methods(BASE_OBS_PY, "ExtremeParkourObservations", ("_get_heights", "reset"), {"torch": torch})


# --------------------------------------------------------------------------------------------- stubs
class _Data:
    pass


class _Asset:
    BODY_NAMES = ["body"] + [f"{leg}_Footpad" for leg in ("RR", "FL", "MR", "FR", "RL", "ML")]

    def __init__(self):
        self.data = _Data()
        self.body_names = list(self.BODY_NAMES)

    def find_bodies(self, names, preserve_order=False):
        names = [names] if isinstance(names, str) else list(names)
        ids = [self.body_names.index(n) for n in names]
        return ids, names


class _Ray:
    def __init__(self):
        self.data = _Data()


class _CmdTerm:
    def __init__(self, heading_target):
        self.heading_target = heading_target
        self.slot_id = torch.ones(len(heading_target), dtype=torch.long)

    def stand_mask(self):
        return self.slot_id == 0


class _CommandManager:
    def __init__(self, cmd, term):
        self._cmd, self._term = cmd, term

    def get_command(self, name):
        return self._cmd

    def get_term(self, name):
        return self._term


class _JointAction:
    def __init__(self, n):
        self.clock_phase = torch.linspace(0.0, 3.0, n)
        self.action_history_buf = torch.zeros(n, 2, NA)


class _ActionManager:
    def __init__(self, term):
        self._term = term

    def get_term(self, name):
        return self._term


class _EnvCfg:
    seed = 42


class _ParkourEvent:
    def __init__(self, n):
        self.env_per_terrain_name = np.array([["parkour_flat"], ["omni_field"]] * (n // 2))
        self.target_yaw = torch.zeros(n)
        self.next_target_yaw = torch.zeros(n)


class _Env:
    def __init__(self, n, n_rays, seed=11):
        g = torch.Generator().manual_seed(seed)
        self.cfg = _EnvCfg()
        self.num_envs = n
        self.n_rays = n_rays
        self.common_step_counter = 0
        self.episode_length_buf = torch.ones(n, dtype=torch.long)
        cmd = torch.zeros(n, 4)
        cmd[:, 0:3] = (torch.rand(n, 3, generator=g) - 0.5) * 0.6
        self.command_manager = _CommandManager(cmd, _CmdTerm((torch.rand(n, generator=g) - 0.5) * 6.0))
        self.action_manager = _ActionManager(_JointAction(n))
        self.extras = {}
        # the stub priv_latent: col 0 = the body mass the base reads (raw kg), the rest arbitrary
        self.latent = torch.randn(n, 53, generator=g)
        self.latent[:, 0] = 158.76 + torch.arange(n, dtype=torch.float32) * 30.0


class _StubBase:
    """Only what the shipped forward ``__call__`` / the base methods / the omni term touch."""

    ZERO_STEERING_HISTORY = True
    __call__ = _FWD["__call__"]
    _steering_channels = _FWD["_steering_channels"]
    _command_channels = _FWD["_command_channels"]
    _extra_head_dim = _FWD["_extra_head_dim"]
    _extra_head_channels = _FWD["_extra_head_channels"]
    _clock_channels = _FWD["_clock_channels"]
    if "_obs_buf_hook" in _FWD:
        _obs_buf_hook = _FWD["_obs_buf_hook"]
    _get_heights = _BASE["_get_heights"]
    reset = _BASE["reset"]

    def __init__(self, cfg, env):
        n = env.num_envs
        self.num_envs = n
        self.device = "cpu"
        self.history_length = HISTORY
        self._env = env
        self.env = env
        self.parkour_event = _ParkourEvent(n)
        self.asset = _Asset()
        self.ray_sensor = _Ray()
        self._cam_shaft_obs_ids = list(range(6))
        self.delta_yaw = torch.zeros(n)
        self.delta_next_yaw = torch.zeros(n)
        self.measured_heights = torch.zeros(n, 132, device=self.device)
        self._obs_history_buffer = torch.zeros(n, HISTORY, N_PROP + self._extra_head_dim())
        _randomise(self, env, 0)

    def _get_contact_fill(self):
        return self._contact

    def _get_priv_explicit(self):
        v = self.asset.data.root_lin_vel_b
        return torch.cat((v * 2.0, 0 * v, 0 * v), dim=-1)

    def _get_priv_latent(self):
        return self._env.latent.clone()


def _randomise(term, env, step: int) -> None:
    """Deterministic per-step robot / sensor state (seeded by the step)."""
    g = torch.Generator().manual_seed(1000 + step)
    n = env.num_envs
    d = term.asset.data
    d.root_quat_w = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n)
                                                  + 0.05 * torch.randn(n, 4, generator=g), dim=-1)
    d.heading_w = (torch.rand(n, generator=g) - 0.5) * 6.0
    d.root_ang_vel_b = torch.randn(n, 3, generator=g)
    d.root_lin_vel_b = torch.randn(n, 3, generator=g)
    d.joint_pos = torch.randn(n, NJ, generator=g)
    d.default_joint_pos = torch.zeros(n, NJ)
    d.joint_vel = torch.randn(n, NJ, generator=g)
    d.body_pos_w = torch.randn(n, len(_Asset.BODY_NAMES), 3, generator=g)
    term._contact = torch.randn(n, NC, generator=g)
    rd = term.ray_sensor.data
    rd.pos_w = torch.cat([torch.randn(n, 2, generator=g), 1.0 + torch.rand(n, 1, generator=g)], dim=-1)
    rd.ray_hits_w = torch.randn(n, env.n_rays, 3, generator=g) * 0.4
    rd.ray_hits_w[0, 3, 2] = float("nan")
    rd.ray_hits_w[1, 4, 2] = float("inf")


# ----------------------------------------------------------------------------- the omni module, exec'd
class _Stub:
    pass


def _omni_namespace() -> dict:
    ns = {
        "__name__": "crab_hex_omni_observations__site_test",
        "torch": torch, "os": os, "F": F, "wrap_to_pi": wrap_to_pi,
        "SceneEntityCfg": object, "ParkourManagerBasedRLEnv": object, "ManagerTermBase": object,
        "CrabHexParkourObservations": _StubBase, "ramp_value": None, "restance": None, "linkage": None,
        "_CURRENT_SENSE_GATE_FRACTION": 0.3,
        "__file__": str(OMNI_OBS_PY), "Path": Path, "sys": sys, "importlib": importlib,
    }
    src = OMNI_OBS_PY.read_text()
    tree = ast.parse(src, str(OMNI_OBS_PY))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        seg = ast.get_source_segment(src, node)
        exec(compile("from __future__ import annotations\n" + seg, str(OMNI_OBS_PY), "exec"), ns)
    return ns


NS = _omni_namespace()
OmniObs = NS["CrabHexOmniParkourObservations"]


class _ParamCfg:
    def __init__(self, **params):
        self.params = dict(params)


def _call(term, env, **kw):
    return term(env, None, None, "base_parkour", HISTORY, **kw)


def _run3(term, env, **kw):
    """Three steps: counter 0 (refresh, all fresh), 1 (mid), 5 (refresh, rows 0-1 fresh). Returns the outputs."""
    outs = []
    for k, (counter, ep) in enumerate(((0, [1] * N), (1, [2] * N), (5, [1, 1] + [3] * (N - 2)))):
        _randomise(term, env, k)
        env.common_step_counter = counter
        env.episode_length_buf = torch.tensor(ep, dtype=torch.long)
        outs.append(_call(term, env, **kw).clone())
    return outs


def _digest(outs, term) -> str:
    h = hashlib.sha256()
    for o in outs:
        h.update(o.detach().cpu().numpy().astype(np.float32).tobytes())
    h.update(term._obs_history_buffer.detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


#: DESIGN §10.1.2: pinned from the UNEDITED code (HEAD 2bcc01ae), every knob unset.
V1_OMNI_DIGEST = "9b2a81840cd9139cbd158ef6229b72ecfd429f960983d7ee01c819f5c3b8f6cd"
V1_FORWARD_DIGEST = "cd9da3864313870b44453b5fd030a594fced39bc5242342e8f295e250a273057"


def test_v1_omni_and_forward_outputs_are_bitwise_head(monkeypatch):
    monkeypatch.delenv("KRABBY_HEADING", raising=False)
    env = _Env(N, 108)
    term = OmniObs(None, env)
    outs = _run3(term, env)
    assert outs[0].shape == (N, 1149)
    fenv = _Env(N, 108)
    fwd = _StubBase(None, fenv)
    fouts = _run3(fwd, fenv)
    assert (_digest(outs, term), _digest(fouts, fwd)) == (V1_OMNI_DIGEST, V1_FORWARD_DIGEST)


def test_v1_knob_off_overrides_return_supers_tensor(monkeypatch):
    """DESIGN §4.8: knob off, ``_get_priv_latent`` returns the base's tensor itself, ``_get_heights`` the base's
    values and the row hook its argument (the digest above pins the whole output)."""
    monkeypatch.delenv("KRABBY_HEADING", raising=False)
    env = _Env(N, 108)
    term = OmniObs(None, env)
    sentinel = torch.randn(N, 53)
    monkeypatch.setattr(_StubBase, "_get_priv_latent", lambda self: sentinel)
    assert term._get_priv_latent() is sentinel
    assert torch.equal(term._get_heights(), _BASE["_get_heights"](term))
    row = torch.randn(N, 89)
    assert term._obs_buf_hook(env, row) is row
    assert (term.obs_layout, term.scan_ablate, term.prop_noise) == ("v1", "off", 0.0)


# ------------------------------------------------------------------------------------- the site producer stubs
class _Producers:
    """Stand-ins for ``site_raster`` / ``site_dr`` / the payload term, recording what the term asked."""

    PROP_NOISE_SALT = 0x7369746E6F697365

    def __init__(self, n):
        self.n = n
        self.level = torch.zeros(n)
        self.surface = lambda x, y: torch.zeros_like(x)
        self.mu = torch.arange(n * 6, dtype=torch.float32).reshape(n, 6) / 100.0
        self.delay = torch.arange(n, dtype=torch.float32) % 3
        self.payload = None
        self.refresh_calls = []
        self.surface_calls = []
        self.level_calls = []
        self.noise_calls = []

    # site_raster
    def level_under(self, env, x, y):
        self.level_calls.append((x.clone(), y.clone()))
        return self.level.clone()

    def surface_under(self, env, x, y):
        self.surface_calls.append((x.clone(), y.clone()))
        return self.surface(x, y)

    # site_dr
    def foot_mu_eff(self, env, *, refresh=False):
        self.refresh_calls.append(bool(refresh))
        return self.mu.clone()

    def action_delay_steps(self, env):
        return self.delay.clone()

    def apply_prop_noise_(self, obs_buf, level, generator):
        self.noise_calls.append((float(level), generator))
        obs_buf += level * torch.rand(obs_buf.shape, generator=generator)


@pytest.fixture
def prod(monkeypatch):
    monkeypatch.delenv("KRABBY_HEADING", raising=False)
    p = _Producers(N)
    monkeypatch.setitem(NS, "_site_raster", lambda: p)
    monkeypatch.setitem(NS, "_site_dr", lambda: p)
    monkeypatch.setitem(NS, "_payload_term", lambda env: p.payload)
    return p


def _v2(prod, **params):
    env = _Env(N, 713)
    term = OmniObs(_ParamCfg(obs_layout="v2", **params), env)
    return term, env


# ------------------------------------------------------------------------------------------- layout v2
def test_v2_width_blocks_and_flat_ground(prod):
    term, env = _v2(prod)
    rd = term.ray_sensor.data
    rd.pos_w[:, 2] = 1.05
    rd.ray_hits_w[..., 2] = 0.0
    obs = _call(term, env, obs_layout="v2")
    assert obs.shape == (N, 1924) == (N, ol.total_width("v2"))
    assert term._obs_history_buffer.shape == (N, HISTORY, 89)
    terrain = obs[:, ol.terrain_slice("v2")]
    assert terrain.shape == (N, 863)
    assert torch.allclose(terrain, torch.zeros_like(terrain), atol=1e-6)      # z_s - level = 1.05 -> ~0
    # a 0.3 m pit under every ray reads +0.3, a 0.2 m rise under the patches -0.2
    rd.ray_hits_w[..., 2] = -0.3
    prod.surface = lambda x, y: torch.full_like(x, 0.2)
    env.common_step_counter = 5
    obs = _call(term, env, obs_layout="v2")
    s = ol.block_slices("v2")
    assert torch.allclose(obs[:, s["scan"]], torch.full((N, 713), 0.3), atol=1e-6)
    assert torch.allclose(obs[:, s["foot_patches"]], torch.full((N, 150), -0.2), atol=1e-6)


def test_v2_scan_matches_the_formula_and_clips(prod):
    term, env = _v2(prod)
    obs = _call(term, env, obs_layout="v2")
    rd = term.ray_sensor.data
    want = torch.nan_to_num(rd.pos_w[:, 2:3] - rd.ray_hits_w[..., 2] - 1.05, nan=0.0, posinf=1.0, neginf=-1.0)
    assert torch.equal(obs[:, ol.block_slices("v2")["scan"]], torch.clip(want, -1, 1))
    assert obs[0, 89 + 3] == 0.0 and obs[1, 89 + 4] == -1.0        # nan -> 0; +inf hit -> -inf reading -> -1


def test_v2_foot_patch_points_follow_the_named_feet_and_the_heading(prod):
    term, env = _v2(prod)
    prod.surface = lambda x, y: 0.1 * x - 0.05 * y
    obs = _call(term, env, obs_layout="v2")
    x, y = prod.surface_calls[-1]
    assert x.shape == (N, 150)
    d = term.asset.data
    off = torch.as_tensor(ol.patch_offsets(), dtype=torch.float32)
    c, s = torch.cos(d.heading_w), torch.sin(d.heading_w)
    for f, leg in enumerate(ol.FEET):
        body = _Asset.BODY_NAMES.index(f"{leg}_Footpad")          # by NAME, not by body / sensor order
        for k in (0, 7, 24):
            col = 25 * f + k
            ex = d.body_pos_w[:, body, 0] + c * off[k, 0] - s * off[k, 1]
            ey = d.body_pos_w[:, body, 1] + s * off[k, 0] + c * off[k, 1]
            assert torch.allclose(x[:, col], ex, atol=1e-6) and torch.allclose(y[:, col], ey, atol=1e-6)
    z_s = term.ray_sensor.data.pos_w[:, 2:3]
    want = torch.clip(z_s - (0.1 * x - 0.05 * y) - 1.05, -1, 1)
    assert torch.allclose(obs[:, 802:952], want, atol=1e-6)


def test_v2_mass_column_and_reserved_channels(prod):
    term, env = _v2(prod)
    obs = _call(term, env, obs_layout="v2")
    s = ol.block_slices("v2")
    assert torch.allclose(obs[:, 961], (env.latent[:, 0] - 158.76) / 100.0)
    assert torch.equal(obs[:, 962:1014], env.latent[:, 1:])
    r = obs[:, s["reserved"]]
    assert torch.equal(r[:, 0:6], prod.mu)
    assert torch.equal(r[:, 6], torch.zeros(N))                       # payload off -> 0
    assert torch.equal(r[:, 7], prod.delay)
    assert torch.equal(r[:, 8:20], torch.zeros(N, 12))                # soil: exact zeros in P1
    prod.payload = types.SimpleNamespace(payload_kg=torch.tensor([0.0, 45.0, 90.0, 135.0, 180.0, 12.5],
                                                                 dtype=torch.float64))
    obs = _call(term, env, obs_layout="v2")
    assert torch.allclose(obs[:, 1014 + 6], torch.tensor([0.0, 0.45, 0.9, 1.35, 1.8, 0.125]))
    # v1 keeps the raw mass (T*)
    v1 = OmniObs(None, _Env(N, 108))
    assert torch.equal(_call(v1, v1._env)[:, 197 + 9], v1._env.latent[:, 0])


def test_v2_mu_eff_refresh_on_the_first_call_after_the_first_reset(prod):
    term, env = _v2(prod)
    _call(term, env, obs_layout="v2")                        # the manager's dimension probe
    term.reset(None)
    _call(term, env, obs_layout="v2")
    term.reset([0, 1])
    _call(term, env, obs_layout="v2")
    _call(term, env, obs_layout="v2")
    assert prod.refresh_calls == [False, True, False, False]


def test_v2_tile_flags_are_the_constant_field_pair_in_obs_and_history(prod):
    term, env = _v2(prod)
    assert set(term.parkour_event.env_per_terrain_name.reshape(-1)) == {"parkour_flat", "omni_field"}
    for counter in range(3):
        env.common_step_counter = counter
        env.episode_length_buf = torch.full((N,), counter + 1)
        obs = _call(term, env, obs_layout="v2")
    assert torch.equal(obs[:, 11], torch.ones(N)) and torch.equal(obs[:, 12], torch.zeros(N))
    hist = obs[:, 1034:].reshape(N, 10, 89)
    assert torch.equal(hist[..., 11], torch.ones(N, 10)) and torch.equal(hist[..., 12], torch.zeros(N, 10))
    assert torch.equal(term._obs_history_buffer[..., 11:13], torch.tensor([1.0, 0.0]).expand(N, 10, 2))
    # v1 carries the live flags
    v1 = OmniObs(None, _Env(N, 108))
    o1 = _call(v1, v1._env)
    assert not torch.equal(o1[:, 11], torch.ones(N))


def test_v2_refuses_head_extensions_and_checks_its_width(prod):
    for key in ("stand_obs", "lpf_obs", "stand_bit_clock", "stand_proxy_hold", "stand_mask"):
        with pytest.raises(ValueError, match="v2 refuses"):
            OmniObs(_ParamCfg(obs_layout="v2", **{key: True}), _Env(N, 713))
    # clock_hide / cmd_obs_scalar are allowed
    OmniObs(_ParamCfg(obs_layout="v2", clock_hide=True, cmd_obs_scalar=True), _Env(N, 713))
    with pytest.raises(ValueError, match="obs_layout"):
        OmniObs(_ParamCfg(obs_layout="v3"), _Env(N, 713))
    # a v1 scanner (108 rays) under the v2 param: the first call's width assert names both numbers
    term = OmniObs(_ParamCfg(obs_layout="v2"), _Env(N, 108))
    with pytest.raises(AssertionError, match=r"1319.*1924"):
        _call(term, term._env, obs_layout="v2")


def test_site_params_are_construction_time_only(prod):
    term, env = _v2(prod)
    with pytest.raises(ValueError, match="construction-time"):
        _call(term, env)                                    # obs_layout defaulted to v1 at call time
    v1 = OmniObs(None, _Env(N, 108))
    for kw in ({"obs_layout": "v2"}, {"scan_ablate": "zero"}, {"prop_noise": 0.5}):
        with pytest.raises(ValueError, match="construction-time"):
            _call(v1, v1._env, **kw)


# ------------------------------------------------------------------------------------------- prop noise
def test_prop_noise_hook_is_called_with_a_private_generator(prod):
    a, env = _v2(prod, prop_noise=0.5)
    assert prod.noise_calls == []
    state = torch.random.get_rng_state()
    obs_a = _call(a, env, obs_layout="v2", prop_noise=0.5)
    assert torch.equal(torch.random.get_rng_state(), state)          # the global stream is untouched
    level, gen = prod.noise_calls[-1]
    assert level == 0.5 and gen is a._noise_gen and gen is not None
    assert gen.initial_seed() == (42 + _Producers.PROP_NOISE_SALT) % (1 << 63)
    b = OmniObs(_ParamCfg(obs_layout="v2"), env)
    obs_b = _call(b, env, obs_layout="v2")
    diff = (obs_a[:, :89] - obs_b[:, :89]).abs()
    assert diff.max() > 0 and diff.max() <= 0.5
    # the noisy row is what the history saw (slot 5 is re-written after the hook, as always)
    keep = [c for c in range(89) if c != 5]
    assert torch.equal(a._obs_history_buffer[:, -1, keep], obs_a[:, keep])
    # v1 + noise: the hook runs in both layouts
    v1 = OmniObs(_ParamCfg(prop_noise=0.25), _Env(N, 108))
    _call(v1, v1._env, prop_noise=0.25)
    assert prod.noise_calls[-1][0] == 0.25
    with pytest.raises(ValueError, match="prop_noise"):
        OmniObs(_ParamCfg(prop_noise=-1.0), _Env(N, 108))
    with pytest.raises(ValueError, match="prop_noise"):
        OmniObs(_ParamCfg(prop_noise=0.5, lpf_obs=True), _Env(N, 108))


# ------------------------------------------------------------------------------------------- scan ablation
@pytest.mark.parametrize("layout,n_rays", [("v1", 108), ("v2", 713)])
def test_ablation_flat_writes_each_envs_own_flat_reading(prod, layout, n_rays):
    base = {} if layout == "v1" else {"obs_layout": "v2"}
    params = dict(base, scan_ablate="flat")
    term = OmniObs(_ParamCfg(**params), _Env(N, n_rays))
    prod.level = torch.tensor([0.0, 0.2, -0.3, 0.0, 0.5, 0.0])
    obs = _call(term, term._env, **params)
    pos = term.ray_sensor.data.pos_w
    x, y = prod.level_calls[-1]
    assert torch.equal(x, pos[:, 0]) and torch.equal(y, pos[:, 1])        # the scanner xy, i.e. the body
    want = torch.clip(pos[:, 2] - prod.level - ol.SCAN[layout]["offset_m"], -1, 1)
    terrain = obs[:, ol.terrain_slice(layout)]
    assert torch.allclose(terrain, want[:, None].expand_as(terrain), atol=1e-6)
    # nothing else moves: the same term without the ablation gives the same other columns
    ref = OmniObs(_ParamCfg(**base), _Env(N, n_rays))
    ref_obs = _call(ref, ref._env, **base)
    keep = torch.ones(obs.shape[1], dtype=torch.bool)
    keep[ol.terrain_slice(layout)] = False
    assert torch.equal(obs[:, keep], ref_obs[:, keep])
    assert not torch.equal(obs[:, ~keep], ref_obs[:, ~keep])


def test_ablation_zero(prod):
    term, env = _v2(prod, scan_ablate="zero")
    obs = _call(term, env, obs_layout="v2", scan_ablate="zero")
    assert torch.equal(obs[:, 89:952], torch.zeros(N, 863))
    assert len(prod.surface_calls) == 1          # the real block is still computed (same reads in every mode)


def test_ablation_freeze_is_per_env_under_staggered_resets(prod):
    """DESIGN §5 (B6): each env holds its own first post-reset capture; resets between refreshes are per env."""
    env = _Env(N, 108)
    term = OmniObs(_ParamCfg(scan_ablate="freeze"), env)

    def step(counter, seed):
        _randomise(term, env, seed)
        env.common_step_counter = counter
        obs = _call(term, env, scan_ablate="freeze")
        return obs[:, 89:197].clone(), _BASE["_get_heights"](term)

    held0, live0 = step(0, 0)
    assert torch.equal(held0, live0)                         # the first capture is the live block
    held1, live1 = step(5, 1)
    assert not torch.equal(live1, live0) and torch.equal(held1, held0)    # held, not refreshed
    term.reset([1, 4])                                       # staggered resets between refreshes
    mid, _ = step(7, 2)                                      # no refresh: every env still shows its old block
    assert torch.equal(mid, held0)
    held2, live2 = step(10, 3)
    for i in range(N):
        assert torch.equal(held2[i], live2[i] if i in (1, 4) else live0[i]), i
    term.reset(None)
    held3, live3 = step(15, 4)
    assert torch.equal(held3, live3)


def test_ablation_modes_are_validated(prod):
    with pytest.raises(ValueError, match="scan_ablate"):
        OmniObs(_ParamCfg(scan_ablate="blur"), _Env(N, 108))
