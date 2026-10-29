"""The network side of observation layout v2 (site teacher DESIGN §4.4, §10.1.3, §10.2).

* v1 stays bitwise: the T*-shaped ``CrabHexActorCriticRMA`` state_dict keys / shapes are pinned as they were at HEAD
  ``2bcc01ae`` (before the edit), its seeded forward on a 1149 input equals the HEAD modules' (loaded from git into
  a temp dir), and a synthetic T* state_dict loads strictly;
* the short-history branch: ``StateHistoryEncoder(tsteps=3)``, an ``Actor`` with v2 sizes on (N, 1924) and
  ``infer_hist_latent`` with H = 3 reading exactly the last 267 columns; the v2 estimator write at 952:961;
* ``rsl_rl_ppo_cfg._apply_obs_layout`` (its source exec'd on cfg stand-ins: the module imports isaaclab): v1 writes
  nothing, v2 writes agreeing sizes into the actor, its encoder and the estimator plus the record; its call is last
  in all three omni runners;
* the runner record: width assert, save / load matrix (v1 <-> v1 ok, v2 ckpt under v1 raises, v1 ckpt under v2
  raises), on ``OnPolicyRunnerWithExtractor.save`` / ``load`` themselves with a stub ``self``;
* the omni student refuses a v2 runner.
"""

import ast
import copy
import hashlib
import importlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
MODULES = REPO / "parkour/scripts/rsl_rl/modules"
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
OBS_LAYOUT_PY = TASKS / "crab_hex_omni_task/config/crab_hex/obs_layout.py"
RUNNER_CFG_PY = TASKS / "crab_hex_omni_task/config/crab_hex/agents/rsl_rl_ppo_cfg.py"
#: HEAD before the site-teacher code (DESIGN's design-time HEAD).
BASELINE = "2bcc01ae"

if str(REPO / "parkour") not in sys.path:
    sys.path.insert(0, str(REPO / "parkour"))  # parkour_isaaclab.utils.nonfinite_logging


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is not None and Path(getattr(mod, "__file__", "")) == path:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_pkg(name: str, directory: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                      submodule_search_locations=[str(directory)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        spec.loader.exec_module(pkg)
    return sys.modules[name]


PKG = "_site_v2_rsl_modules"
_load_pkg(PKG, MODULES)
fe = importlib.import_module(f"{PKG}.feature_extractors")
acm = importlib.import_module(f"{PKG}.actor_critic_with_encoder")
cacm = importlib.import_module(f"{PKG}.crab_actor_critic_with_encoder")
runner_mod = importlib.import_module(f"{PKG}.on_policy_runner_with_extractor")
step_mod = importlib.import_module(f"{PKG}.omni_student_step")
ol = _load(OBS_LAYOUT_PY, "crab_hex_omni_obs_layout")

#: The T*-shaped policy (the omni teacher runner's literal dims), keys / shapes digest at HEAD 2bcc01ae.
V1_STATE_DICT_DIGEST = "fdd693af554101de2709d3394732148ed37fa9a549f56a47843f454355e47290"


def _actor_cfg(sizes: dict) -> dict:
    return dict(class_name="Actor", **{k: sizes[k] for k in ("num_prop", "num_scan", "num_hist", "num_priv_latent",
                                                               "num_priv_explicit")},
                state_history_encoder=dict(class_name="StateHistoryEncoder", channel_size=10))


def _policy(module, sizes: dict, width: int, seed: int = 0):
    torch.manual_seed(seed)
    return module.CrabHexActorCriticRMA(width, 18, init_noise_std=0.8, actor_hidden_dims=[512, 256, 128],
                                        critic_hidden_dims=[512, 256, 128], activation="elu",
                                        scan_encoder_dims=[128, 64, 32], priv_encoder_dims=[64, 20],
                                        tanh_encoder_output=False, noise_std_type="scalar",
                                        actor=_actor_cfg(sizes))


def _digest(sd) -> str:
    return hashlib.sha256("\n".join(f"{k}:{tuple(v.shape)}" for k, v in sd.items()).encode()).hexdigest()


# ------------------------------------------------------------------------------------------- v1 bitwise
def test_v1_state_dict_keys_and_shapes_are_heads():
    pol = _policy(cacm, ol.network_sizes("v1"), 1149)
    assert _digest(pol.state_dict()) == V1_STATE_DICT_DIGEST
    assert pol.actor.in_features == 1007                       # bug (a): not 1149


def _head_modules(tmp: Path):
    try:
        files = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", BASELINE,
                                "parkour/scripts/rsl_rl/modules"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"commit {BASELINE} unavailable: {exc}")
    for rel in files.stdout.split():
        if rel.endswith(".py"):
            dst = tmp / Path(rel).relative_to("parkour/scripts/rsl_rl/modules")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE}:{rel}"], check=True,
                                          capture_output=True, text=True).stdout)
    _load_pkg("_site_v2_head_modules", tmp)
    return importlib.import_module("_site_v2_head_modules.crab_actor_critic_with_encoder")


def test_v1_forward_equals_the_head_modules_and_loads_strictly(tmp_path):
    head = _head_modules(tmp_path / "head_modules")
    sizes = ol.network_sizes("v1")
    cur, ref = _policy(cacm, sizes, 1149, seed=5), _policy(head, sizes, 1149, seed=5)
    x = torch.randn(7, 1149, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for hist in (True, False):
            assert torch.equal(cur.act_inference(x, hist_encoding=hist), ref.act_inference(x, hist_encoding=hist))
        assert torch.equal(cur.evaluate(x), ref.evaluate(x))
    # the T* checkpoint path: a synthetic state_dict of the same shapes loads strictly
    fresh = _policy(cacm, sizes, 1149, seed=9)
    fresh.load_state_dict(copy.deepcopy(ref.state_dict()), strict=True)
    with torch.no_grad():
        assert torch.equal(fresh.act_inference(x, hist_encoding=True), ref.act_inference(x, hist_encoding=True))


# ------------------------------------------------------------------------------------------- the short history
def test_three_step_history_encoder():
    enc = fe.StateHistoryEncoder(torch.nn.ELU(), 89, 3, 20, 10)
    out = enc(torch.randn(4, 3 * 89))
    assert out.shape == (4, 20)
    conv = enc.conv_layers[0]
    assert (conv.in_channels, conv.out_channels, conv.kernel_size) == (30, 10, (1,))
    assert enc.linear_output[0].in_features == 30
    with pytest.raises(ValueError, match="3, 10, 20 or 50"):
        fe.StateHistoryEncoder(torch.nn.ELU(), 89, 4, 20, 10)


@pytest.mark.parametrize("hist", [10, 3])
def test_v2_actor_shapes_and_history_reads_the_newest_frames(hist):
    sizes = ol.network_sizes("v2", hist)
    pol = _policy(cacm, sizes, 1924)
    assert pol.actor.in_features == {10: 1924, 3: 1301}[hist]
    x = torch.randn(5, 1924)
    with torch.no_grad():
        a = pol.act_inference(x, hist_encoding=True)
        assert a.shape == (5, 18)
        assert pol.evaluate(x).shape == (5, 1)
        lat = pol.actor.infer_hist_latent(x)
        y = x.clone()
        y[:, : 1924 - hist * 89] += 1.0                          # everything but the newest H frames
        assert torch.equal(pol.actor.infer_hist_latent(y), lat)
        z = x.clone()
        z[:, 1924 - hist * 89] += 1.0                            # the oldest frame the encoder reads
        assert not torch.equal(pol.actor.infer_hist_latent(z), lat)
    assert pol.actor.scan_encoder[0].in_features == 863 and pol.actor.priv_encoder[0].in_features == 73


def test_v2_estimator_io():
    sizes = ol.network_sizes("v2")
    est = fe.DefaultEstimator(num_prop=sizes["num_prop"], num_priv_explicit=sizes["num_priv_explicit"],
                              hidden_dims=[128, 64])
    est_in, est_out = ol.estimator_io("v2")
    x = torch.randn(3, 1924)
    xe = x.clone()
    with torch.no_grad():
        xe[:, est_out] = est(x[:, est_in])
    changed = (xe != x).any(dim=0).nonzero().reshape(-1).tolist()
    assert changed == list(range(952, 961))


# ------------------------------------------------------------------------------------------- the runner cfg applier
def _apply_obs_layout_fn():
    src = RUNNER_CFG_PY.read_text()
    tree = ast.parse(src)
    ns = {"_knobs": types.SimpleNamespace(_ol=ol), "OBS_LAYOUT_SIZE_KEYS": None}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "OBS_LAYOUT_SIZE_KEYS" for t in node.targets):
            exec(compile(ast.get_source_segment(src, node), str(RUNNER_CFG_PY), "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_obs_layout":
            exec(compile(ast.get_source_segment(src, node), str(RUNNER_CFG_PY), "exec"), ns)
    return ns["_apply_obs_layout"]


def _runner_cfg():
    base = dict(num_prop=75, num_scan=132, num_priv_explicit=9, num_priv_latent=41, num_hist=10)
    enc = types.SimpleNamespace(class_name="StateHistoryEncoder", channel_size=10, **base)
    actor = types.SimpleNamespace(class_name="Actor", state_history_encoder=enc, **base)
    return types.SimpleNamespace(policy=types.SimpleNamespace(actor=actor),
                                 estimator=types.SimpleNamespace(class_name="DefaultEstimator", **base))


def _flat(cfg) -> dict:
    a = cfg.policy.actor
    return {"actor": {k: v for k, v in vars(a).items() if k != "state_history_encoder"},
            "enc": dict(vars(a.state_history_encoder)), "est": dict(vars(cfg.estimator)),
            "rest": {k: v for k, v in vars(cfg).items() if k not in ("policy", "estimator")}}


@pytest.mark.parametrize("environ", [{}, {"KRABBY_OMNI_OBS_LAYOUT": "v1"},
                                     {"KRABBY_OMNI_OBS_LAYOUT": "v1", "KRABBY_OMNI_HIST_FRAMES": "10"}])
def test_apply_obs_layout_v1_writes_nothing(environ, capsys):
    apply = _apply_obs_layout_fn()
    cfg = _runner_cfg()
    before = copy.deepcopy(_flat(cfg))
    apply(cfg, environ)
    assert _flat(cfg) == before and not hasattr(cfg, "obs_layout")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("hist", [None, "3"])
def test_apply_obs_layout_v2_sizes_agree(hist, capsys):
    apply = _apply_obs_layout_fn()
    cfg = _runner_cfg()
    environ = {"KRABBY_OMNI_OBS_LAYOUT": "v2"}
    if hist:
        environ["KRABBY_OMNI_HIST_FRAMES"] = hist
    apply(cfg, environ)
    h = 3 if hist else 10
    want = ol.network_sizes("v2", h)
    a, enc, est = cfg.policy.actor, cfg.policy.actor.state_history_encoder, cfg.estimator
    for key in ("num_prop", "num_scan", "num_priv_explicit", "num_priv_latent"):
        assert getattr(a, key) == getattr(enc, key) == getattr(est, key) == want[key], key
    assert a.num_hist == enc.num_hist == h
    assert est.num_prop == 89 and est.num_prop + est.num_scan == 952           # the estimator write starts at 952
    assert cfg.obs_layout == ol.layout_record("v2", h)
    out = capsys.readouterr().out
    assert "[KNOB] KRABBY_OMNI_OBS_LAYOUT=v2 consumed" in out
    assert ("[KNOB] KRABBY_OMNI_HIST_FRAMES=3 consumed" in out) == bool(hist)


def test_apply_obs_layout_refuses_3_frames_under_v1():
    with pytest.raises(ValueError, match="v1"):
        _apply_obs_layout_fn()(_runner_cfg(), {"KRABBY_OMNI_HIST_FRAMES": "3"})


def test_apply_obs_layout_is_last_in_all_three_runners():
    tree = ast.parse(RUNNER_CFG_PY.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in ("CrabHexOmniFlatWalkPPORunnerCfg", "CrabHexOmniTeacherPPORunnerCfg",
                 "CrabHexOmniStudentPPORunnerCfg"):
        post = [n for n in classes[name].body if isinstance(n, ast.FunctionDef) and n.name == "__post_init__"][0]
        calls = [ast.unparse(s.value.func) for s in post.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)]
        assert calls[-1] == "_apply_obs_layout", (name, calls)
        if name != "CrabHexOmniStudentPPORunnerCfg":
            # PLAN_rev1 rec 7 (2026-10-29): the critic-group record, before the layout (test_site_critic_obs.py)
            assert calls == ["super().__post_init__", "_repoint_symmetry", "_apply_exploration_knobs",
                             "_apply_critic_obs", "_apply_obs_layout"]
        else:
            # the critic record too: a critic-armed teacher on Student-Play loads through this runner
            assert calls == ["_student_spec.apply_student_runner_knobs", "_apply_camera_layout",
                             "_apply_critic_obs", "_apply_obs_layout"]


# ------------------------------------------------------------------------------------------- the runner record
def test_width_check():
    rec = ol.layout_record("v2", 3)
    policy = {"actor": _actor_cfg(ol.network_sizes("v2", 3))}
    runner_mod.check_obs_layout_width(rec, 1924, policy)
    runner_mod.check_obs_layout_width(None, 1149, {})                    # v1: nothing read
    with pytest.raises(ValueError, match="1149 wide"):
        runner_mod.check_obs_layout_width(rec, 1149, policy)
    with pytest.raises(ValueError, match="tile"):
        runner_mod.check_obs_layout_width(rec, 1924, {"actor": _actor_cfg(ol.network_sizes("v1"))})


class _Alg:
    def __init__(self, sizes, width):
        self.policy = _policy(cacm, sizes, width)
        self.estimator = fe.DefaultEstimator(num_prop=sizes["num_prop"], num_priv_explicit=9, hidden_dims=[16])
        self.optimizer = torch.optim.Adam(self.policy.parameters())
        self.rnd = None

    def resume_state(self):
        return {}


def _runner(record):
    sizes = ol.network_sizes("v1") if record is None else ol.network_sizes("v2", record["hist_frames"])
    width = 1149 if record is None else 1924
    cfg = {"depth_encoder": None}
    if record is not None:
        cfg["obs_layout"] = record
    return types.SimpleNamespace(alg=_Alg(sizes, width), cfg=cfg, current_learning_iteration=7,
                                 empirical_normalization=False, depth_encoder_cfg=None, logger_type="tensorboard",
                                 disable_logs=True)


def _save(record, path):
    runner_mod.OnPolicyRunnerWithExtractor.save(_runner(record), str(path))
    return torch.load(str(path), weights_only=False)


def _load_into(record, path):
    r = _runner(record)
    runner_mod.OnPolicyRunnerWithExtractor.load(r, str(path), load_optimizer=False)
    return r


V2 = ol.layout_record("v2", 10)
V2H3 = ol.layout_record("v2", 3)


def test_save_writes_the_record_for_v2_only(tmp_path):
    assert "omni_obs_layout" not in _save(None, tmp_path / "v1.pt")
    assert _save(V2, tmp_path / "v2.pt")["omni_obs_layout"] == V2


def test_load_matrix(tmp_path):
    _save(None, tmp_path / "v1.pt")
    _save(V2, tmp_path / "v2.pt")
    _save(V2H3, tmp_path / "v2h3.pt")
    _load_into(None, tmp_path / "v1.pt")                       # v1 <-> v1
    _load_into(V2, tmp_path / "v2.pt")                         # v2 <-> v2
    _load_into(V2H3, tmp_path / "v2h3.pt")
    with pytest.raises(ValueError, match=r"layout 'v2'.*'v1'"):
        _load_into(None, tmp_path / "v2.pt")                   # v2 checkpoint under a v1 cfg
    with pytest.raises(ValueError, match=r"layout 'v1'.*'v2'"):
        _load_into(V2, tmp_path / "v1.pt")                     # v1 checkpoint under a v2 cfg
    with pytest.raises(ValueError, match="hist_frames"):
        _load_into(V2, tmp_path / "v2h3.pt")


# ------------------------------------------------------------------------------------------- the student guard
def test_omni_student_refuses_a_v2_runner():
    cfg = {"depth_encoder": {"omni_student": True}, "estimator": {}, "empirical_normalization": False,
           "obs_layout": V2}
    with pytest.raises(ValueError, match="v1-only"):
        step_mod.OmniStudentStep.from_runner(types.SimpleNamespace(cfg=cfg, alg=None, device="cpu"))
