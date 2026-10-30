"""The critic-only observation group (site teacher PLAN_rev1 rec 7, the knob table; probe_stand.md §4). CPU only.

``KRABBY_SITE_CRITIC_OBS=1`` -> ``observations.critic`` = a deep copy of the final policy group + one term
(``site_rewards.slack_critic_features``: raw / latched / yaw flags and the nearest blocker distance clipped at 2.5 m);
the agent cfg records it (``critic_obs``) and ``OnPolicyRunnerWithExtractor`` checks the width and saves / checks the
record in checkpoints. Pinned here:

* the knob: parse spellings; no parent; NOT a strip key (``site_keys`` 15 -> 19 strip keys, the four training-only
  ones last) but an eval-CARRY key (``site_keys.EVAL_CARRY_KEYS``, ``run_phases.EVAL_CARRY`` with default ``0``);
* the env applier: blank / ``0`` writes nothing (the cfg and its ``class_to_dict`` dump bit-identical, no ``critic``
  group, no print); armed: the policy group (actor input) untouched, the critic group = the policy's terms + the
  feature term, critic width = policy + 4 (v1 1149 -> 1153, v2 1924 -> 1928); refusals; called right after
  ``apply_omni_knobs`` in both omni train cfgs;
* the agent applier: blank writes nothing, armed writes the record; its place in the two RL runners;
* the runner: width check, save writes the record only with one, strict save -> load round trip (the eval runner's
  ``runner.load`` path) and the refusals of a mismatched record; the critic-armed policy's actor is the blank one's;
* mirror invariance of the four columns (mirrored scene + mirrored command, several steps, latch included);
* the Student-Play load fix (CHARTER 2026-10-29, results/r3/R3_fix2_distill_critic.md): the REAL runner constructor
  on a stand-in env -- a distillation runner from the omni student train dict carrying the critic record sizes its
  critic from the env's ``critic`` group and strictly loads a critic-armed teacher (synthetic, and PF2's real p3a
  head when present), actor forward = the RL runner's; without the record (T*) and on the RL branch the seeded
  construction is bitwise the pre-fix module's (``PRE_FIX`` loaded from git); record without the group raises.

The stand-in env and the site modules come from ``test_site_rewards.py`` (path-loaded as helpers); the policy and
runner modules from ``test_site_network_v2.py``'s package load.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import re
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
OMNI = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
CRAB_HEX = OMNI / "config/crab_hex"
ENV_CFG_PY = CRAB_HEX / "crab_hex_omni_env_cfg.py"
RUNNER_CFG_PY = CRAB_HEX / "agents/rsl_rl_ppo_cfg.py"
SITE_KEYS_PY = CRAB_HEX / "site_keys.py"
RUN_PHASES_PY = OMNI / "experiments/tools/run_phases.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is not None and Path(getattr(mod, "__file__", "")) == path:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load(REPO / "tests/unit/test_site_rewards.py", "site_rewards_helpers_for_critic_obs")
NV2 = _load(REPO / "tests/unit/test_site_network_v2.py", "site_network_v2_helpers_for_critic_obs")
stk, rew, sr = H.stk, H.rew, H.sr
keys = _load(SITE_KEYS_PY, "site_keys__critic_test")
VAR = "KRABBY_SITE_CRITIC_OBS"


# ============================================================================ the knob and the key lists
def test_parse_spellings():
    for off in (None, "", "  ", "0", " 0 "):
        assert stk.parse_site_critic_obs(off) is None
    assert stk.parse_site_critic_obs("1") is True and stk.parse_site_critic_obs(" 1 ") is True
    for bad in ("2", "true", "on", "yes", "1.0"):
        with pytest.raises(ValueError, match=VAR):
            stk.parse_site_critic_obs(bad)
    assert stk.SITE_CRITIC_KNOB_PARSERS == {VAR: stk.parse_site_critic_obs}


def test_carried_not_stripped_and_needs_no_parent():
    assert stk.SITE_CRITIC_OBS_VAR == VAR and stk.EVAL_CARRY_VARS == (VAR,) == keys.EVAL_CARRY_KEYS
    assert keys.eval_carry_keys() == (VAR,)
    assert VAR not in stk.SITE_TASK_VARS and VAR not in stk.EVAL_STRIP_VARS and VAR not in stk.SITE_TASK_KNOB_PARSERS
    assert VAR not in keys.EVAL_STRIP_KEYS
    # no parent: the site-task parse sees nothing armed, the critic applier needs nothing else
    assert stk.parse_site_task_knobs({VAR: "1"}) is None
    assert (stk.CRITIC_GROUP, stk.CRITIC_TERM, stk.CRITIC_EXTRA_DIM) == ("critic", "site_critic_obs", 4)
    assert stk.critic_obs_record() == {"group": "critic", "term": "site_critic_obs", "extra_dim": 4,
                                       "columns": ["corridor_raw", "corridor_latched", "yaw_blocked", "blocker_dist_m"]}


def test_site_keys_strip_list_grew_by_the_four_training_only_keys():
    assert len(keys.EVAL_STRIP_KEYS) == 19 == len(set(keys.EVAL_STRIP_KEYS))
    assert keys.EVAL_STRIP_KEYS[15:] == ("KRABBY_SITE_SLACK_GEOM", "KRABBY_SITE_SLACK_HALFW",
                                         "KRABBY_SITE_PROMOTE_RULE", "KRABBY_MAX_INIT_TERRAIN_LEVEL")
    assert keys.eval_strip_keys() is keys.EVAL_STRIP_KEYS


def _literal(path: Path, name: str):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path.name}")


def test_run_phases_carries_it_with_the_off_default():
    carry, defaults = _literal(RUN_PHASES_PY, "EVAL_CARRY"), _literal(RUN_PHASES_PY, "EVAL_CARRY_DEFAULTS")
    assert carry[-1] == VAR and carry.count(VAR) == 1
    assert defaults[VAR] == "0" and stk.parse_site_critic_obs(defaults[VAR]) is None


# ============================================================================ the env applier
@dataclass
class ObsTerm:
    """IsaacLab ``ObservationTermCfg``'s fields (stand-in; the dump reads ``__dict__``)."""

    func: object = None
    params: dict = field(default_factory=dict)
    modifiers: object = None
    noise: object = None
    clip: object = None
    scale: object = None
    history_length: int = 0
    flatten_history_dim: bool = True


@dataclass
class ObsGroup:
    concatenate_terms: bool = True
    concatenate_dim: int = -1
    enable_corruption: bool = False
    history_length: object = None
    flatten_history_dim: bool = True


def _omni_obs(width):
    """The omni observation term's stand-in: ``(N, width)`` from a seeded draw on the term's params."""
    def omni_observations(env, **params):
        g = torch.Generator().manual_seed(int(params["history_length"]))
        return torch.randn(env.num_envs, width, generator=g)

    omni_observations.OBSERVED_COMMAND_SLOTS = {8: 0}
    return omni_observations


GROUP_SETTINGS = ("concatenate_terms", "concatenate_dim", "enable_corruption", "history_length",
                  "flatten_history_dim")


def _cfg(width=1924, ramp=None):
    params = {"history_length": 10, "facing_obs_encoding": "raw", "facing_obs_clip": 0.6, "obs_layout": "v2"}
    if ramp is not None:
        params["clock_hide_ramp"] = ramp
    policy = ObsGroup()
    policy.extreme_parkour_observations = ObsTerm(func=_omni_obs(width), params=params, clip=(-100, 100))
    cfg = types.SimpleNamespace(observations=types.SimpleNamespace(policy=policy))
    return cfg


API = {"ObsTerm": ObsTerm, "features": rew.slack_critic_features}


def _dump_fn():
    ns = H._lift(H.ISAACLAB / "utils/string.py", ("callable_to_string",), {"inspect": inspect, "re": re})
    ns.update(torch=torch)
    return H._lift(H.ISAACLAB / "utils/dict.py", ("class_to_dict",), ns)["class_to_dict"]


@H.needs_isaaclab_src
@pytest.mark.parametrize("environ", [{}, {VAR: ""}, {VAR: "0"}, {VAR: " 0 ", "KRABBY_SITE_SLACK": "1"}])
def test_env_applier_off_writes_nothing(environ, capsys):
    dump = _dump_fn()
    cfg = _cfg()
    before, snap = dump(cfg), copy.deepcopy(vars(cfg.observations))
    stk.apply_site_critic_obs(cfg, environ, api={})        # an empty api: off never reaches it
    assert dump(cfg) == before and set(vars(cfg.observations)) == {"policy"}
    assert not hasattr(cfg.observations, "critic")
    assert vars(cfg.observations.policy).keys() == snap["policy"].__dict__.keys()
    assert capsys.readouterr().out == ""


def _group_out(env, group):
    """The observation manager's concatenation of a group's terms (in ``__dict__`` order, settings skipped)."""
    outs = [t.func(env, **t.params) for n, t in vars(group).items() if n not in GROUP_SETTINGS and t is not None]
    return torch.cat(outs, dim=-1)


@H.needs_isaaclab_src
@pytest.mark.parametrize("width", [1149, 1924])
def test_env_applier_armed_adds_the_critic_group_only(width, capsys):
    dump = _dump_fn()
    cfg = _cfg(width)
    policy_before = dump(cfg.observations.policy)
    stk.apply_site_critic_obs(cfg, {VAR: "1"}, api=API)
    obs = cfg.observations
    assert dump(obs.policy) == policy_before                                       # actor input untouched
    critic = obs.critic
    assert critic is not obs.policy and type(critic) is type(obs.policy)
    names = [n for n in vars(critic) if n not in GROUP_SETTINGS]
    assert names == ["extreme_parkour_observations", "site_critic_obs"]            # policy terms, then the 4 columns
    pt, ct = obs.policy.extreme_parkour_observations, critic.extreme_parkour_observations
    assert ct is not pt and ct.params == pt.params and ct.params is not pt.params and ct.clip == pt.clip
    extra = critic.site_critic_obs
    assert extra.func is rew.slack_critic_features and extra.params == {} and extra.clip is None
    d = dump(cfg)["observations"]
    assert d["critic"]["site_critic_obs"]["func"] == "parkour_tasks.crab_hex_omni_task.mdp.site_rewards:" \
                                                     "slack_critic_features"
    assert {k: v for k, v in d["critic"].items() if k != "site_critic_obs"} == d["policy"]
    # widths through the manager's concatenation: actor W, critic W + 4, the first W columns the policy's
    env = H._corridor_env(n=3, armed=False)
    H._advance(env)
    pol, cri = _group_out(env, obs.policy), _group_out(env, critic)
    assert pol.shape == (3, width) and cri.shape == (3, width + 4)
    assert torch.equal(cri[:, :width], pol)
    assert cri[:, width:].tolist() == [[0.0, 0.0, 0.0, 2.5]] * 3                   # constant without the corridor
    assert f"[KNOB] {VAR}=1 consumed" in capsys.readouterr().out


def test_env_applier_refusals():
    cfg = types.SimpleNamespace(observations=types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="no observations.policy"):
        stk.apply_site_critic_obs(cfg, {VAR: "1"}, api=API)
    cfg = _cfg()
    cfg.observations.critic = ObsGroup()
    with pytest.raises(RuntimeError, match="already carries an observations.critic"):
        stk.apply_site_critic_obs(cfg, {VAR: "1"}, api=API)
    cfg = _cfg(ramp=(0, 1000))
    with pytest.raises(RuntimeError, match="clock-hide ramp"):
        stk.apply_site_critic_obs(cfg, {VAR: "1"}, api=API)
    assert not hasattr(cfg.observations, "critic")
    with pytest.raises(ValueError, match=VAR):
        stk.apply_site_critic_obs(_cfg(), {VAR: "yes"}, api=API)


def _post_init_calls(path: Path, cls: str) -> list[str]:
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    post = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__post_init__")
    return [ast.unparse(s.value.func) for s in post.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)]


def test_env_cfgs_apply_it_right_after_the_omni_knobs():
    """After every knob that edits the policy group (the copy carries them), before ``_check_omni``; the PLAY and
    student cfgs inherit it through ``super().__post_init__()``."""
    for cls in ("CrabHexOmniTeacherEnvCfg", "CrabHexOmniFlatWalkEnvCfg"):
        calls = _post_init_calls(ENV_CFG_PY, cls)
        i = calls.index("apply_omni_knobs")
        assert calls[i:] == ["apply_omni_knobs", "_apply_site_critic_obs", "_check_omni"], (cls, calls)
    src = ENV_CFG_PY.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_apply_site_critic_obs")
    assert "_omni_knobs._stk.apply_site_critic_obs(cfg, os.environ)" in ast.get_source_segment(src, fn)


# ============================================================================ the agent applier
def _apply_critic_obs_fn():
    src = RUNNER_CFG_PY.read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_apply_critic_obs")
    ns = {"_knobs": types.SimpleNamespace(_stk=stk)}
    exec(compile(ast.get_source_segment(src, node), str(RUNNER_CFG_PY), "exec"), ns)  # noqa: S102
    return ns["_apply_critic_obs"]


@pytest.mark.parametrize("environ", [{}, {VAR: ""}, {VAR: "0"}])
def test_agent_applier_off_writes_nothing(environ, capsys):
    cfg = NV2._runner_cfg()
    before = copy.deepcopy(NV2._flat(cfg))
    _apply_critic_obs_fn()(cfg, environ)
    assert NV2._flat(cfg) == before and not hasattr(cfg, "critic_obs") and not hasattr(cfg, "obs_groups")
    assert capsys.readouterr().out == ""


def test_agent_applier_armed_writes_the_record_only(capsys):
    cfg = NV2._runner_cfg()
    before = copy.deepcopy(NV2._flat(cfg))
    _apply_critic_obs_fn()(cfg, {VAR: "1"})
    after = NV2._flat(cfg)
    assert after["rest"].pop("critic_obs") == stk.critic_obs_record() and after == before   # actor sizes unchanged
    assert f"[KNOB] {VAR}=1 consumed" in capsys.readouterr().out


def test_agent_applier_is_in_all_three_runners():
    """The student runner too: a critic-armed teacher on Student-Play (``--policy-role teacher``, every paired gate
    row) is loaded through it, and ``runner.load`` refuses a checkpoint whose critic record the cfg lacks."""
    for cls in ("CrabHexOmniFlatWalkPPORunnerCfg", "CrabHexOmniTeacherPPORunnerCfg", "CrabHexOmniStudentPPORunnerCfg"):
        calls = _post_init_calls(RUNNER_CFG_PY, cls)
        assert calls[-2:] == ["_apply_critic_obs", "_apply_obs_layout"], (cls, calls)


# ============================================================================ the runner record + strict load
runner_mod, ol = NV2.runner_mod, NV2.ol
REC = stk.critic_obs_record()


def test_width_check():
    runner_mod.check_critic_obs_width(None, 1924, None)                      # no record: nothing read
    runner_mod.check_critic_obs_width(None, 1924, 1999)                      # (another task's own critic group)
    runner_mod.check_critic_obs_width(REC, 1924, 1928)
    runner_mod.check_critic_obs_width(REC, 1149, 1153)
    with pytest.raises(ValueError, match="the env has none"):
        runner_mod.check_critic_obs_width(REC, 1924, None)
    with pytest.raises(ValueError, match="1924 \\+ 4 = 1928"):
        runner_mod.check_critic_obs_width(REC, 1924, 1924)


def _runner(layout, critic_record):
    """A stub runner (``save`` / ``load`` only): the actor on ``layout``'s sizes, the critic on policy (+ 4)."""
    sizes = ol.network_sizes("v1") if layout is None else ol.network_sizes("v2", layout["hist_frames"])
    width = (1149 if layout is None else 1924) + (0 if critic_record is None else 4)
    cfg = {"depth_encoder": None}
    if layout is not None:
        cfg["obs_layout"] = layout
    if critic_record is not None:
        cfg["critic_obs"] = critic_record
    return types.SimpleNamespace(alg=NV2._Alg(sizes, width), cfg=cfg, current_learning_iteration=7,
                                 empirical_normalization=False, depth_encoder_cfg=None, logger_type="tensorboard",
                                 disable_logs=True)


def _save(runner, path):
    runner_mod.OnPolicyRunnerWithExtractor.save(runner, str(path))
    return torch.load(str(path), weights_only=False)


def _load_into(runner, path):
    runner_mod.OnPolicyRunnerWithExtractor.load(runner, str(path), load_optimizer=False)
    return runner


@pytest.mark.parametrize("layout", [None, NV2.V2], ids=["v1", "v2"])
def test_actor_unchanged_critic_plus_four(layout):
    blank, armed = _runner(layout, None).alg.policy, _runner(layout, REC).alg.policy
    w = 1149 if layout is None else 1924
    sd_b, sd_a = blank.state_dict(), armed.state_dict()
    assert sd_b.keys() == sd_a.keys()
    differ = {k for k in sd_b if sd_b[k].shape != sd_a[k].shape}
    assert differ == {"critic.0.weight"}
    assert tuple(sd_b["critic.0.weight"].shape) == (512, w) and tuple(sd_a["critic.0.weight"].shape) == (512, w + 4)
    assert armed.actor.in_features == blank.actor.in_features                   # the actor's own input width
    # the strict load is why the knob is carried: a W + 4 critic cannot load into a W one, and back
    with pytest.raises(RuntimeError, match="critic.0.weight"):
        blank.load_state_dict(sd_a)
    with pytest.raises(RuntimeError, match="critic.0.weight"):
        armed.load_state_dict(sd_b)


@pytest.mark.parametrize("layout", [None, NV2.V2], ids=["v1", "v2"])
def test_strict_save_load_round_trip(layout, tmp_path):
    """Train-side save -> the eval runner's ``runner.load`` (built from the Play env carrying the knob)."""
    src = _runner(layout, REC)
    with torch.no_grad():
        for p in src.alg.policy.parameters():
            p.add_(torch.randn_like(p))
    ck = _save(src, tmp_path / "armed.pt")
    assert ck["omni_critic_obs"] == REC
    assert ("omni_obs_layout" in ck) == (layout is not None)
    dst = _load_into(_runner(layout, REC), tmp_path / "armed.pt")
    for (k, a), (k2, b) in zip(src.alg.policy.state_dict().items(), dst.alg.policy.state_dict().items()):
        assert k == k2 and torch.equal(a, b), k
    # without the record: the checkpoint is unchanged (no key), and loads as before
    assert "omni_critic_obs" not in _save(_runner(layout, None), tmp_path / "blank.pt")
    _load_into(_runner(layout, None), tmp_path / "blank.pt")


def test_record_compares_as_plain_data(tmp_path):
    """A tuple-valued record (a cfg that kept ``CRITIC_COLUMNS``' tuple) loads a list-valued checkpoint record."""
    _save(_runner(NV2.V2, REC), tmp_path / "armed.pt")
    _load_into(_runner(NV2.V2, dict(REC, columns=tuple(REC["columns"]))), tmp_path / "armed.pt")
    assert runner_mod.critic_obs_record({"critic_obs": dict(REC, columns=tuple(REC["columns"]))}) == REC
    assert runner_mod.critic_obs_record({}) is None and runner_mod.critic_obs_record({"critic_obs": None}) is None


def test_mismatched_records_are_refused_before_the_strict_load(tmp_path):
    _save(_runner(NV2.V2, REC), tmp_path / "armed.pt")
    _save(_runner(NV2.V2, None), tmp_path / "blank.pt")
    with pytest.raises(ValueError, match="KRABBY_SITE_CRITIC_OBS"):
        _load_into(_runner(NV2.V2, None), tmp_path / "armed.pt")           # an eval that forgot the carry
    with pytest.raises(ValueError, match="KRABBY_SITE_CRITIC_OBS"):
        _load_into(_runner(NV2.V2, REC), tmp_path / "blank.pt")            # e.g. pilot-2's T* warm start, armed
    other = dict(REC, extra_dim=5)
    ck = torch.load(str(tmp_path / "armed.pt"), weights_only=False)
    ck["omni_critic_obs"] = other
    torch.save(ck, str(tmp_path / "other.pt"))
    with pytest.raises(ValueError, match="extra_dim"):
        _load_into(_runner(NV2.V2, REC), tmp_path / "other.pt")


# ============================================================================ mirror invariance
ROOT_PX = 63                   # a pixel centre: world 0.08 * 63 - 5 = 0.04 m on both axes
ROOT_XY = (0.08 * ROOT_PX - 5.0, 0.08 * ROOT_PX - 5.0)


def _scene(rng) -> np.ndarray:
    kind = np.zeros(H.TILE_PX, np.int8)
    for _ in range(int(rng.integers(1, 6))):
        ix, iy = (int(v) for v in rng.integers(ROOT_PX - 30, ROOT_PX + 31, size=2))
        w, h = (int(v) for v in rng.integers(1, 6, size=2))
        kind[ix:ix + w, iy:iy + h] = rng.choice([sr.KIND_BLOCKER_CHEST, sr.KIND_BLOCKER_WALL])
    return kind


def _mirror_kind(kind: np.ndarray) -> np.ndarray:
    """``y -> 2 y_root - y`` about the root's pixel centre: column ``iy -> 2 * ROOT_PX - iy``."""
    out = np.zeros_like(kind)
    iy = np.arange(kind.shape[1])
    ok = (2 * ROOT_PX - iy >= 0) & (2 * ROOT_PX - iy < kind.shape[1])
    out[:, 2 * ROOT_PX - iy[ok]] = kind[:, iy[ok]]
    return out


def _placed(kind):
    env = H._corridor_env(n=1, kind=kind)
    env.scene.robot.data.root_pos_w[0, :2] = torch.tensor(ROOT_XY)
    return env


def test_columns_are_mirror_invariant():
    """The L/R mirror (heading 0 along +x: y, vy, wz flip) of the scene and the command leaves all four columns
    unchanged, step by step through the latch; the bearing (``to_blocker_w``, deliberately not a column) flips."""
    rng = np.random.default_rng(7)
    live = {"raw": 0, "latched": 0, "yaw": 0, "near": 0}
    for _scene_i in range(40):
        kind = _scene(rng)
        env, env_m = _placed(kind), _placed(_mirror_kind(kind))
        for _t in range(6):
            vx, vy = rng.uniform(-0.35, 0.35, size=2)
            vy = float(np.sign(vy) * max(abs(vy), 0.02))        # off the axis: no half-pixel corridor columns
            wz = float(rng.choice([0.0, rng.uniform(-0.3, 0.3)]))
            env.command_manager.cmd = torch.tensor([[vx, vy, wz, 0.0]], dtype=torch.float32)
            env_m.command_manager.cmd = torch.tensor([[vx, -vy, -wz, 0.0]], dtype=torch.float32)
            if rng.random() < 0.2:                               # a resample, on both
                env.command_manager.term.command_counter += 1
                env_m.command_manager.term.command_counter += 1
            H._advance(env)
            H._advance(env_m)
            f, f_m = rew.slack_critic_features(env), rew.slack_critic_features(env_m)
            assert torch.equal(f, f_m), (f.tolist(), f_m.tolist())
            s, s_m = rew.slack_state(env), rew.slack_state(env_m)
            assert torch.equal(s.to_blocker_w[:, 0], s_m.to_blocker_w[:, 0])
            assert torch.equal(s.to_blocker_w[:, 1], -s_m.to_blocker_w[:, 1])
            live["raw"] += int(f[0, 0])
            live["latched"] += int(f[0, 1] > f[0, 0])
            live["yaw"] += int(f[0, 2])
            live["near"] += int(f[0, 3] < stm_clip())
    assert all(v > 0 for v in live.values()), live           # every column took a non-trivial value


def stm_clip() -> float:
    return float(H.stm.BLOCKER_DIST_CLIP_M)


# ============================================================================ the Student-Play load fix (real runner)
#: The commit before the fix (CHARTER 2026-10-29 "PF2 PASS; the Student-Play load check FAILS"): its runner module is
#: loaded from git to pin the unchanged paths bitwise.
PRE_FIX = "1bdd3c6e"
TSTAR_CKPT = OMNI / "policy/f19_8_p3b_payload180/model_25992.pt"
#: PF2's p3a head (critic-armed, layout v2; untracked run dir: the test skips without it).
PF2_P3A_CKPT = REPO / ("parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_18-05-28_seed19_X04_p3a_A15pB/"
                       "model_196.pt")
CRAB_RUNNER_PY = REPO / "parkour/scripts/rsl_rl/crab_on_policy_runner.py"
SIZE_KEYS = ("num_prop", "num_scan", "num_hist", "num_priv_latent", "num_priv_explicit")


def _crab_runner_cls(runner_module, crab_module):
    """``crab_on_policy_runner.OnPolicyRunnerCrabHex`` on a module copy (its body is the resolver only, pinned below)."""
    class _CrabRunner(runner_module.OnPolicyRunnerWithExtractor):
        def _resolve_policy_class(self, class_name):
            if class_name == "CrabHexActorCriticRMA":
                return crab_module.CrabHexActorCriticRMA
            return super()._resolve_policy_class(class_name)
    return _CrabRunner


Runner = _crab_runner_cls(runner_mod, NV2.cacm)


def test_crab_runner_only_resolves_the_policy_class():
    """The eval's ``make_on_policy_runner`` builds ``OnPolicyRunnerCrabHex``: it inherits ``__init__`` / ``load``."""
    node = next(n for n in ast.parse(CRAB_RUNNER_PY.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "OnPolicyRunnerCrabHex")
    assert [n.name for n in node.body if isinstance(n, ast.FunctionDef)] == ["_resolve_policy_class"]


class _GroupsEnv:
    """The ``VecEnv`` surface the runner's constructor reads: ``policy`` (+ a ``critic`` = policy + extra) groups."""

    def __init__(self, width, critic_extra=None, n=4, seed=3):
        self.num_envs, self.num_actions, self.device, self.cfg = n, 18, "cpu", None
        self.unwrapped = types.SimpleNamespace(common_step_counter=0, step_dt=0.02)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        g = torch.Generator().manual_seed(seed)
        self.obs = torch.randn(n, width, generator=g) * 0.5
        self.groups = {"policy": self.obs}
        if critic_extra is not None:
            self.groups["critic"] = torch.cat([self.obs, torch.rand(n, critic_extra, generator=g)], dim=1)

    def get_observations(self):
        return self.obs, {"observations": dict(self.groups)}


def _blocks(sizes):
    return {k: sizes[k] for k in SIZE_KEYS}


def _train_dict(kind, *, v2, critic):
    """The train dict ``agent_cfg_to_train_dict`` gives for the omni STUDENT (``kind="student"``: Student-Play's cfg,
    DistillationWithExtractor + the K = 4 v0 encoder) or TEACHER (``"teacher"``: PPOWithExtractor) runner cfg --
    the fields of the runs' ``agent.yaml`` dumps; v2 sizes / record as ``_apply_obs_layout`` writes them, the critic
    record from the cfgs' own ``_apply_critic_obs`` (armed with ``KRABBY_SITE_CRITIC_OBS=1``)."""
    sizes = ol.network_sizes("v2", 10) if v2 else ol.network_sizes("v1")
    b = _blocks(sizes)
    cfg = dict(
        policy=dict(class_name="CrabHexActorCriticRMA", init_noise_std=0.8, noise_std_type="soft",
                    actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu",
                    tanh_encoder_output=False, scan_encoder_dims=[128, 64, 32], priv_encoder_dims=[64, 20],
                    actor=dict(class_name="Actor", **b,
                               state_history_encoder=dict(class_name="StateHistoryEncoder", channel_size=10, **b))),
        estimator=dict(class_name="DefaultEstimator", **b, hidden_dims=[128, 64], learning_rate=1e-4,
                       train_with_estimated_states=True),
        num_steps_per_env=24, save_interval=100, empirical_normalization=False, logger="tensorboard",
        resume_alg_state=True,
    )
    if kind == "student":
        cfg["algorithm"] = dict(class_name="DistillationWithExtractor", learning_rate=2e-4, max_grad_norm=1.0,
                                schedule="adaptive", entropy_coef=0.01)
        cfg["depth_encoder"] = dict(backbone_class_name="DepthOnlyFCBackbone58x87",
                                    encoder_class_name="RecurrentMultiDepthBackbone", **dict(b, num_prop=89),
                                    depth_shape=(58, 87), hidden_dims=512, learning_rate=1e-3, num_steps_per_env=120,
                                    num_cameras=4, latent_dim=32, grad_checkpoint=True, omni_student=True)
    else:
        cfg["algorithm"] = dict(class_name="PPOWithExtractor", learning_rate=3e-4, schedule="adaptive",
                                num_learning_epochs=5, num_mini_batches=4, entropy_coef=0.0025, desired_kl=0.01,
                                max_grad_norm=1.0, dagger_update_freq=20)
        cfg["depth_encoder"] = None
    if v2:
        cfg["obs_layout"] = ol.layout_record("v2", 10)
    if critic:
        ns = types.SimpleNamespace()
        _apply_critic_obs_fn()(ns, {VAR: "1"})
        cfg["critic_obs"] = dict(ns.critic_obs)
    return cfg


def _build(cls, kind, env, *, v2, critic, seed=0):
    torch.manual_seed(seed)
    return cls(env, copy.deepcopy(_train_dict(kind, v2=v2, critic=critic)), log_dir=None, device="cpu")


def _perturbed_save(runner, path):
    with torch.no_grad():
        for p in runner.alg.policy.parameters():
            p.add_(0.1 * torch.randn_like(p))
        for p in runner.alg.estimator.parameters():
            p.add_(0.1 * torch.randn_like(p))
    runner.logger_type = "tensorboard"                     # (set by learn(); save() reads it)
    runner.save(str(path))
    return path


def _cpu_copy(src: Path, dst: Path) -> Path:
    """A CPU copy of a (cuda-saved) checkpoint; ``runner.load`` uses ``torch.load`` without ``map_location``."""
    torch.save(torch.load(str(src), weights_only=False, map_location="cpu"), str(dst))
    return dst


def _assert_same_policy(a, b):
    sa, sb = a.alg.policy.state_dict(), b.alg.policy.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


def _actor_out(runner, obs):
    with torch.no_grad():
        return runner.get_inference_policy(device="cpu")(obs.clone(), hist_encoding=True)


def _loaded_pair(ckpt, *, v2, critic_extra):
    """(the Student-Play teacher-role runner, the RL runner) after ``runner.load(ckpt)`` -- the eval's call."""
    width = 1924 if v2 else 1149
    env = _GroupsEnv(width, critic_extra)
    armed = critic_extra is not None
    st = _build(Runner, "student", env, v2=v2, critic=armed, seed=1)
    rl = _build(Runner, "teacher", env, v2=v2, critic=armed, seed=2)
    assert (st.training_type, rl.training_type) == ("distillation", "rl")
    st.load(str(ckpt))
    rl.load(str(ckpt))
    return st, rl, env


def test_distillation_runner_sizes_the_critic_from_the_critic_group():
    env = _GroupsEnv(1924, critic_extra=4)
    st = _build(Runner, "student", env, v2=True, critic=True)
    assert st.training_type == "distillation" and st.privileged_obs_type is None
    sd = st.alg.policy.state_dict()
    assert tuple(sd["critic.0.weight"].shape) == (512, 1928)                  # the critic group's width
    blank = _build(Runner, "student", _GroupsEnv(1924), v2=True, critic=False).alg.policy.state_dict()
    assert {k for k in sd if sd[k].shape != blank[k].shape} == {"critic.0.weight"}   # the actor is untouched
    # the privileged-obs normaliser is not the critic's: still the pre-fix one (Identity, no empirical norm)
    assert isinstance(st.privileged_obs_normalizer, torch.nn.Identity)


def test_distillation_runner_strictly_loads_a_critic_armed_teacher(tmp_path):
    """Synthetic: the RL runner's critic-armed save -> Student-Play's distillation runner, strict, actor = RL's."""
    env = _GroupsEnv(1924, critic_extra=4)
    ck = _perturbed_save(_build(Runner, "teacher", env, v2=True, critic=True, seed=9), tmp_path / "armed.pt")
    saved = torch.load(str(ck), weights_only=False)
    assert saved["omni_critic_obs"] == REC and tuple(saved["model_state_dict"]["critic.0.weight"].shape) == (512, 1928)
    st, rl, env = _loaded_pair(ck, v2=True, critic_extra=4)
    _assert_same_policy(st, rl)
    for k, v in saved["model_state_dict"].items():
        assert torch.equal(st.alg.policy.state_dict()[k], v), k
    assert torch.equal(_actor_out(st, env.obs), _actor_out(rl, env.obs))
    # the student's depth actor is the loaded actor (no depth_actor_state_dict in a teacher checkpoint)
    for k, v in st.alg.policy.actor.state_dict().items():
        assert torch.equal(st.alg.depth_actor.state_dict()[k], v), k


def test_pre_fix_module_reproduces_the_pf2_failure(tmp_path):
    """The defect as PF2's Student-Play row hit it: the pre-fix constructor refuses the critic-armed student cfg."""
    head = _pre_fix_modules(tmp_path / "pre_fix")
    with pytest.raises(ValueError, match="but the env has none"):
        _build(head.Runner, "student", _GroupsEnv(1924, critic_extra=4), v2=True, critic=True)


@pytest.mark.skipif(not PF2_P3A_CKPT.is_file(), reason="PF2's p3a head (untracked run dir) is not on this machine")
def test_distillation_runner_strictly_loads_the_real_pf2_p3a_head(tmp_path):
    ck = _cpu_copy(PF2_P3A_CKPT, tmp_path / "model_196.pt")
    saved = torch.load(str(ck), weights_only=False)
    assert saved["omni_critic_obs"] == REC and saved["omni_obs_layout"] == ol.layout_record("v2", 10)
    st, rl, env = _loaded_pair(ck, v2=True, critic_extra=4)
    for k, v in saved["model_state_dict"].items():
        assert torch.equal(st.alg.policy.state_dict()[k], v), k
    for k, v in saved["estimator_state_dict"].items():
        assert torch.equal(st.alg.estimator.state_dict()[k], v), k
    _assert_same_policy(st, rl)
    assert torch.equal(_actor_out(st, env.obs), _actor_out(rl, env.obs))


def test_record_without_a_critic_group_still_raises():
    with pytest.raises(ValueError, match="the env has none: the env and runner cfgs disagree on " + VAR):
        _build(Runner, "student", _GroupsEnv(1924), v2=True, critic=True)
    with pytest.raises(ValueError, match="1924 \\+ 4 = 1928"):                 # a wrong-width group: the same check
        _build(Runner, "student", _GroupsEnv(1924, critic_extra=5), v2=True, critic=True)


def test_distillation_with_a_critic_group_but_no_record_is_unchanged():
    """No record: the env's critic group is ignored by a distillation runner exactly as before (critic = policy)."""
    st = _build(Runner, "student", _GroupsEnv(1924, critic_extra=4), v2=True, critic=False)
    assert tuple(st.alg.policy.state_dict()["critic.0.weight"].shape) == (512, 1924)


def test_distillation_without_the_record_loads_tstar_as_before(tmp_path):
    """T*-like (v1, no records, no critic group): critic = the policy width; a synthetic and the real T* load."""
    env = _GroupsEnv(1149)
    st = _build(Runner, "student", env, v2=False, critic=False)
    assert tuple(st.alg.policy.state_dict()["critic.0.weight"].shape) == (512, 1149)
    ck = _perturbed_save(_build(Runner, "teacher", env, v2=False, critic=False, seed=9), tmp_path / "tstar_like.pt")
    assert "omni_critic_obs" not in torch.load(str(ck), weights_only=False)
    paths = [ck] + ([_cpu_copy(TSTAR_CKPT, tmp_path / "tstar.pt")] if TSTAR_CKPT.is_file() else [])
    for path in paths:
        st, rl, env = _loaded_pair(path, v2=False, critic_extra=None)
        _assert_same_policy(st, rl)
        assert torch.equal(_actor_out(st, env.obs), _actor_out(rl, env.obs))


def _pre_fix_modules(tmp: Path):
    """The ``PRE_FIX`` commit's ``modules`` package (read via ``git show``), under a private name."""
    name = "_site_critic_pre_fix_modules"
    if name not in sys.modules:
        try:
            files = NV2.subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", PRE_FIX,
                                        "parkour/scripts/rsl_rl/modules"], check=True, capture_output=True, text=True)
        except (OSError, NV2.subprocess.CalledProcessError) as exc:
            pytest.skip(f"commit {PRE_FIX} unavailable: {exc}")
        for rel in files.stdout.split():
            if rel.endswith(".py"):
                dst = tmp / Path(rel).relative_to("parkour/scripts/rsl_rl/modules")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(NV2.subprocess.run(["git", "-C", str(REPO), "show", f"{PRE_FIX}:{rel}"], check=True,
                                                  capture_output=True, text=True).stdout)
        NV2._load_pkg(name, tmp)
    rm = importlib.import_module(f"{name}.on_policy_runner_with_extractor")
    crab = importlib.import_module(f"{name}.crab_actor_critic_with_encoder")
    return types.SimpleNamespace(Runner=_crab_runner_cls(rm, crab), runner_mod=rm)


def _nets_sd(runner) -> dict:
    out = {f"policy.{k}": v for k, v in runner.alg.policy.state_dict().items()}
    out.update({f"estimator.{k}": v for k, v in runner.alg.estimator.state_dict().items()})
    if runner.depth_encoder_cfg is not None:
        out.update({f"depth_actor.{k}": v for k, v in runner.alg.depth_actor.state_dict().items()})
        out.update({f"depth_encoder.{k}": v for k, v in runner.alg.depth_encoder.state_dict().items()})
    return out


@pytest.mark.parametrize("kind,v2,critic,critic_extra", [
    ("student", False, False, None),        # T* on Student-Play (every existing teacher-role row)
    ("student", True, False, None),         # a blank v2 teacher on Student-Play (pilot-2's arm)
    ("student", True, False, 4),            # a critic group in the env, no record in the cfg
    ("teacher", False, False, None),        # the RL branch: T*'s training / eval runner
    ("teacher", True, True, 4),             # the RL branch: a critic-armed teacher (PF2's stage rows)
    ("teacher", True, False, 4),            # the RL branch: another task's own critic group, no record
], ids=["student-v1", "student-v2", "student-v2-group-no-record", "rl-v1", "rl-v2-armed", "rl-v2-group-no-record"])
def test_unchanged_paths_are_bitwise_the_pre_fix_runner(kind, v2, critic, critic_extra, tmp_path):
    """Seeded construction on the same env: every network bitwise the pre-fix module's, the same privileged-obs type,
    and (RL) the same rollout-storage shapes."""
    head = _pre_fix_modules(tmp_path / "pre_fix")
    width = 1924 if v2 else 1149
    cur = _build(Runner, kind, _GroupsEnv(width, critic_extra), v2=v2, critic=critic)
    old = _build(head.Runner, kind, _GroupsEnv(width, critic_extra), v2=v2, critic=critic)
    a, b = _nets_sd(cur), _nets_sd(old)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].shape == b[k].shape and torch.equal(a[k], b[k]), k
    assert cur.privileged_obs_type == old.privileged_obs_type and cur.training_type == old.training_type
    assert type(cur.privileged_obs_normalizer) is type(old.privileged_obs_normalizer)
    if kind == "teacher":
        sa, sb = cur.alg.storage, old.alg.storage
        shapes = {k: tuple(v.shape) for k, v in sa.observations.items()}
        assert shapes == {k: tuple(v.shape) for k, v in sb.observations.items()}
        assert shapes["critic"][-1] == width + (4 if critic_extra else 0)     # the RL critic group, as before
        for attr in ("actions", "values"):
            assert getattr(sa, attr).shape == getattr(sb, attr).shape, attr
