"""Site physics DR in the crab-hex action term (DESIGN §6.3), on CPU: per-env action delay, rod-speed scale, cam-effort
scale, the realised-delay producer, and bitwise neutrality with the knobs off.

``CrabHexDelayedJointPositionAction.__init__`` needs Isaac, so the methods are LIFTED from the real source with
``ast`` (the ``test_rsi_cam_stage.py`` / ``test_crab_hex_omni_motion_knobs.py`` pattern) into a class whose base
``reset`` is ``DelayedJointPositionAction.reset``, and the attributes ``__init__`` would build are set by hand. The
knob-off reference is the same methods lifted from the design-time HEAD (``git show``), so "unarmed = HEAD, bitwise"
is checked against the code as it was, not against a copy kept in this file.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour/parkour_tasks/parkour_tasks"
FWD_MDP = TASKS / "crab_hex_forward_task/mdp"
ACTIONS_PY = FWD_MDP / "parkour_actions.py"
ACTIONS_REL = "parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp/parkour_actions.py"
JOINT_ACTIONS_PY = REPO / "parkour/parkour_isaaclab/envs/mdp/parkour_actions/joint_actions.py"
MDP_CFG_PY = TASKS / "crab_hex_forward_task/config/crab_hex/agents/parkour_mdp_cfg.py"
ENV_CFG_PY = TASKS / "crab_hex_forward_task/config/crab_hex/crab_hex_env_cfg.py"
SITE_DR_PY = TASKS / "crab_hex_omni_task/mdp/site_dr.py"
#: The design-time HEAD (site_teacher DESIGN.md): the knob-off reference for the action term.
HEAD_COMMIT = "2bcc01ae"

if str(FWD_MDP) not in sys.path:
    sys.path.insert(0, str(FWD_MDP))
import crab_hex_clock_reward as clock  # noqa: E402
import crab_hex_linkage as linkage  # noqa: E402


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


sd = _load(SITE_DR_PY, "site_dr__test")


def _node_src(src: str, cls: str | None, name: str) -> str:
    tree = ast.parse(src)
    body = tree.body
    if cls is not None:
        body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls][0].body
    node = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name][0]
    return textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))


SITE_METHODS = ("reset", "_site_dr_setup", "_cam_actuator", "_site_dr_reset", "realised_delay_steps",
                "process_actions", "_apply_pitch_linkage")
HEAD_METHODS = ("reset", "process_actions", "_apply_pitch_linkage")


def _term_class(actions_src: str, methods: tuple[str, ...]):
    """A class whose BASE ``reset`` is ``DelayedJointPositionAction.reset`` and whose methods are the crab-hex term's,
    lifted from ``actions_src`` (``super()`` then resolves as in the real hierarchy)."""
    base = _node_src(JOINT_ACTIONS_PY.read_text(), "DelayedJointPositionAction", "reset")
    body = "\n".join(textwrap.indent(_node_src(actions_src, "CrabHexDelayedJointPositionAction", m), "    ")
                     for m in methods)
    ns = {"torch": torch, "math": math, "Sequence": object, "linkage": linkage,
          "park_clock_phase": clock.park_clock_phase, "clock_command_speed": clock.clock_command_speed}
    if "_first_delay_steps" in actions_src:
        exec(compile("from __future__ import annotations\n" + _node_src(actions_src, None, "_first_delay_steps"),
                     str(ACTIONS_PY), "exec"), ns)
    code = ("from __future__ import annotations\n"
            "class _Base:\n" + textwrap.indent(base, "    ") + "\n"
            "class _Term(_Base):\n" + body + "\n")
    exec(compile(code, str(ACTIONS_PY), "exec"), ns)
    return ns["_Term"], ns


Term, NS = _term_class(ACTIONS_PY.read_text(), SITE_METHODS)


def _head_src() -> str | None:
    try:
        return subprocess.run(["git", "show", f"{HEAD_COMMIT}:{ACTIONS_REL}"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


N_ACT = 18
CAM_COLS = [1, 4, 7, 10, 13, 16]
PITCH_COLS, KNEE_COLS = [0, 3, 6, 9, 12, 15], [2, 5, 8, 11, 14, 17]
CAM_SHAFT_IDS = [0, 3, 6, 9, 12, 15]
JOINT_NAMES = [f"J{i}" for i in range(24)]
for _leg, _i in zip(("FL", "FR", "ML", "MR", "RL", "RR"), CAM_SHAFT_IDS):
    JOINT_NAMES[_i] = f"{_leg}_Body_CamShaft_RevoluteJoint"
CAM_NAMES = [JOINT_NAMES[i] for i in CAM_SHAFT_IDS]


class _Asset:
    def __init__(self, n, *, sat_tensor=True, split=False):
        g = torch.Generator().manual_seed(2)
        self.data = types.SimpleNamespace(joint_pos=0.1 * torch.randn(n, 24, generator=g),
                                          default_joint_pos=torch.zeros(n, 24))
        self.joint_names = list(JOINT_NAMES)
        cam = types.SimpleNamespace(joint_names=list(CAM_NAMES), effort_limit=torch.full((n, 6), 20.0),
                                    _saturation_effort=torch.full((n, 6), 24.0) if sat_tensor else 24.0)
        legs = types.SimpleNamespace(joint_names=["J1", "J2"], effort_limit=torch.full((n, 2), 99.0),
                                     _saturation_effort=torch.full((n, 2), 99.0))
        self.actuators = {"body_hip_yaw": cam, "legs": legs}
        if split:
            cam.joint_names = CAM_NAMES[:3]
            legs.joint_names = CAM_NAMES[3:] + ["J1"]
        self.pos_targets, self.vel_targets = {}, {}

    def set_joint_position_target(self, t, joint_ids):
        self.pos_targets[tuple(joint_ids)] = t.clone()

    def set_joint_velocity_target(self, t, joint_ids):
        self.vel_targets[tuple(joint_ids)] = t.clone()


def _make(cls=Term, n=6, *, use_delay=True, hist=8, seed=17, **asset_kw):
    """The attributes the lifted methods touch, shaped like the real term's."""
    t = cls.__new__(cls)
    t.num_envs, t.device = n, "cpu"
    t.cfg = types.SimpleNamespace(clip=None, history_length=hist)
    cmd = torch.zeros(n, 3)
    env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_command=lambda name: cmd),
                                cfg=types.SimpleNamespace(seed=seed), step_dt=0.02, physics_dt=0.005,
                                common_step_counter=1)
    t._env = t.env = env
    t._asset = _Asset(n, **asset_kw)
    t._cam_action_cols = list(CAM_COLS)
    t._cam_shaft_joint_ids = list(CAM_SHAFT_IDS)
    t._pitch_joint_ids, t._knee_joint_ids = [1, 4, 7, 10, 13, 16], [2, 5, 8, 11, 14, 17]
    t._pitch_action_cols, t._knee_action_cols = list(PITCH_COLS), list(KNEE_COLS)
    t._knee_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unsqueeze(0)
    t._hip_rod_len = torch.full((n, 6), (linkage.HIP_LEN_MIN_M + linkage.HIP_LEN_MAX_M) / 2)
    t._knee_rod_len = torch.full((n, 6), (linkage.KNEE_LEN_MIN_M + linkage.KNEE_LEN_MAX_M) / 2)
    t._rod_sync_needed = torch.ones(n, dtype=torch.bool)
    t._lpf_alpha = None
    t._stand_park = False
    t.clock_phase = torch.linspace(0.1, 6.0, n)
    t._delay_update_global_steps = 1000
    t._action_delay_steps = []
    t._use_delay = use_delay
    t.delay = torch.tensor(1.0)
    t._clip_raw_actions = lambda a: a
    g = torch.Generator().manual_seed(3)
    t._action_history_buf = torch.randn(n, hist, N_ACT, generator=g)
    t._raw_actions = torch.zeros(n, N_ACT)
    t._scale = torch.full((n, N_ACT), 0.25)
    t._offset = torch.zeros(n, N_ACT)
    t._cam_vel_applied = torch.zeros(n, 6)
    t.rsi_clock_staged = torch.full((n,), float("nan"))
    t.rsi_cam_vel_staged = torch.full((n, 6), float("nan"))
    t.rsi_cam_stage_pending = False
    t.rsi_cam_debug_jv = torch.full((n, 6), float("nan"))
    t.rsi_cam_debug_pending = False
    t.nominal_delay_steps = 1.0 if use_delay else 0.0
    return t


def _state(t) -> dict:
    out = {}
    for k, v in vars(t).items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
    for k, v in t._asset.pos_targets.items():
        out[f"pos{k}"] = v.clone()
    for k, v in t._asset.vel_targets.items():
        out[f"vel{k}"] = v.clone()
    return out


def _assert_same_state(a, b):
    sa, sb = _state(a), _state(b)
    assert set(sa) == set(sb)
    bits = {torch.float32: torch.int32, torch.float64: torch.int64}
    for k in sa:
        x, y = sa[k].contiguous(), sb[k].contiguous()
        assert x.dtype == y.dtype and x.shape == y.shape, k
        if x.dtype in bits:                                  # bit patterns: NaN == NaN, -0.0 != +0.0
            x, y = x.view(bits[x.dtype]), y.view(bits[y.dtype])
        assert torch.equal(x, y), k


def _arm(t, delay=(0, 2), rod=(0.8, 1.2), cam=(0.8, 1.2)):
    t._site_dr_setup(t.env, sd, delay, rod, cam)
    return t


# ============================================================ knob off == HEAD, bitwise
def test_unarmed_term_is_bitwise_the_design_time_head():
    src = _head_src()
    if src is None:
        pytest.skip(f"git show {HEAD_COMMIT} unavailable: the HEAD reference cannot be lifted")
    head_cls, _ = _term_class(src, HEAD_METHODS)
    for use_delay in (True, False):
        new, old = _make(Term, use_delay=use_delay), _make(head_cls, use_delay=use_delay)
        g = torch.Generator().manual_seed(8)
        for step in range(4):
            act = 3.0 * torch.randn(new.num_envs, N_ACT, generator=g)
            for t in (new, old):
                t.env.common_step_counter = step
                t.process_actions(act.clone())
                for _ in range(4):                      # decimation: the substep linkage
                    t._apply_pitch_linkage()
            _assert_same_state(new, old)
        torch.manual_seed(5)
        new.reset(torch.tensor([0, 2]))
        torch.manual_seed(5)
        old.reset(torch.tensor([0, 2]))
        _assert_same_state(new, old)
        assert not any(hasattr(new, a) for a in ("_site_gen", "_site_delay", "_rod_scale", "_cam_scale"))


def test_first_delay_and_the_phase_mode_nominal():
    f = NS["_first_delay_steps"]
    assert f([1, 1]) == 1.0 and f([2]) == 2.0 and f(3) == 3.0 and f((0, 1)) == 0.0 and f([]) == 0.0
    # every phase mode: use_delay True (``_apply_crab_hex_full_actions``) on the class default [1, 1] schedule
    full = _node_src(ENV_CFG_PY.read_text(), None, "_apply_crab_hex_full_actions")
    assert "cfg.actions.joint_pos.use_delay = True" in full
    actions_cfg = MDP_CFG_PY.read_text()
    cls = actions_cfg[actions_cfg.index("class CrabHexFlatWalkActionsCfg"):]
    assert "action_delay_steps=[1, 1]," in cls[: cls.index("@configclass")]
    # the __init__ reads it before any pop, unconditionally (cheap; no buffer, no draw)
    init = _node_src(ACTIONS_PY.read_text(), "CrabHexDelayedJointPositionAction", "__init__")
    assert ("self.nominal_delay_steps = _first_delay_steps(cfg.action_delay_steps) if cfg.use_delay else 0.0"
            in init)
    # the site module is imported on the armed path only
    src = ACTIONS_PY.read_text()
    assert "site_dr" not in "".join(ast.get_source_segment(src, n) for n in ast.parse(src).body
                                     if isinstance(n, (ast.Import, ast.ImportFrom)))


def test_realised_delay_steps_fallbacks():
    t = _make()
    del t.delay                                            # the dimension probe runs before any process_actions
    t._action_delay_steps = [1, 1]
    assert t.realised_delay_steps().tolist() == [1.0] * 6 and t.realised_delay_steps().dtype == torch.float32
    t.env.common_step_counter = 0
    t.process_actions(torch.zeros(6, N_ACT))               # the base term's first pop creates self.delay
    assert float(t.delay) == 1.0 and t._action_delay_steps == [1]
    assert t.realised_delay_steps().tolist() == [1.0] * 6
    t.delay = torch.tensor(2.0)
    assert t.realised_delay_steps().tolist() == [2.0] * 6
    off = _make(use_delay=False)
    assert off.realised_delay_steps().tolist() == [0.0] * 6     # undelayed: 0 even with a scalar delay present
    armed = _arm(_make())
    armed.reset(torch.arange(6))
    assert torch.equal(armed.realised_delay_steps(), armed._site_delay.to(torch.float32))


# ============================================================ per-env delay
def test_per_env_delay_reads_its_own_history_slot():
    n, hist = 6, 8
    t = _arm(_make(n=n, hist=hist), rod=None, cam=None)
    t._site_delay = torch.tensor([0, 1, 2, 0, 1, 2])
    plain = _make(n=n, hist=hist)                          # scalar delay 1, unarmed
    act = torch.randn(n, N_ACT)
    for x in (t, plain):
        x.process_actions(act.clone())
    for i in range(n):
        assert torch.equal(t._raw_actions[i], t._action_history_buf[i, hist - 1 - int(t._site_delay[i])])
    assert torch.equal(t._raw_actions[0], act[0])                            # delay 0 = this step's action
    rows = t._site_delay == 1
    assert torch.equal(t._raw_actions[rows], plain._raw_actions[rows])       # delay 1 = the scalar path, bitwise
    assert torch.equal(t._processed_actions, t._raw_actions * t._scale + t._offset)


# ============================================================ rod-speed scale
def test_rod_scale_scales_both_slew_limits_per_env():
    n = 3
    armed = _arm(_make(n=n), delay=None, cam=None)
    armed._rod_scale = torch.tensor([[0.8], [1.0], [1.2]])
    plain = _make(n=n)
    cmd = torch.zeros(n, N_ACT)
    cmd[:, PITCH_COLS] = 0.9                       # far beyond one substep of travel
    cmd[:, KNEE_COLS] = -0.9
    for t in (armed, plain):
        t._processed_actions = cmd.clone()
        t._apply_pitch_linkage()
    dt = 0.005
    hip = armed.hip_rod_speed.abs() * dt           # |dlam| per substep
    knee = armed.knee_rod_speed.abs() * dt
    for i, s in enumerate((0.8, 1.0, 1.2)):
        assert torch.allclose(hip[i], torch.full((6,), linkage.HIP_SPEED_M_S * dt * s), rtol=1e-5)
        assert torch.allclose(knee[i], torch.full((6,), linkage.KNEE_SPEED_M_S * dt * s), rtol=1e-5)
    for name in ("_hip_rod_len", "_knee_rod_len", "hip_rod_speed", "knee_rod_speed"):
        assert torch.equal(getattr(armed, name)[1], getattr(plain, name)[1]), name     # scale 1.0 = unarmed


# ============================================================ setup, reset draws, cam rows
def test_reset_draws_ranges_rows_and_private_stream():
    n = 64
    t = _arm(_make(n=n))
    assert t._site_delay.tolist() == [0] * n and torch.equal(t._rod_scale, torch.ones(n, 1))
    nom_eff, nom_sat = t._cam_nom_effort.clone(), t._cam_nom_sat.clone()
    torch.manual_seed(0)
    t.reset(torch.arange(n))
    rng_armed = torch.get_rng_state()
    u = _make(n=n)
    torch.manual_seed(0)
    u.reset(torch.arange(n))
    assert torch.equal(torch.get_rng_state(), rng_armed)            # the global stream: the clock draw only
    assert torch.equal(t.clock_phase, u.clock_phase)
    assert set(t._site_delay.tolist()) == {0, 1, 2}
    for s in (t._rod_scale, t._cam_scale):
        assert s.shape == (n, 1) and bool(((s >= 0.8) & (s <= 1.2)).all())
    cam = t._asset.actuators["body_hip_yaw"]
    assert torch.equal(cam.effort_limit, nom_eff * t._cam_scale)
    assert torch.equal(cam._saturation_effort, nom_sat * t._cam_scale)
    assert torch.equal(t._asset.actuators["legs"].effort_limit, torch.full((n, 2), 99.0))   # other groups untouched
    # a partial reset re-draws only its rows
    before = {k: v.clone() for k, v in (("d", t._site_delay), ("r", t._rod_scale), ("c", t._cam_scale),
                                         ("e", cam.effort_limit), ("s", cam._saturation_effort))}
    t.reset(torch.tensor([3, 40]))
    others = [i for i in range(n) if i not in (3, 40)]
    for k, now in (("d", t._site_delay), ("r", t._rod_scale), ("c", t._cam_scale), ("e", cam.effort_limit),
                   ("s", cam._saturation_effort)):
        assert torch.equal(now[others], before[k][others]), k
    assert not torch.equal(t._rod_scale[[3, 40]], before["r"][[3, 40]])
    assert torch.equal(cam.effort_limit[[3, 40]], nom_eff[[3, 40]] * t._cam_scale[[3, 40]])
    # deterministic at a fixed env seed, different at another
    a, b, c = _arm(_make(n=n)), _arm(_make(n=n)), _arm(_make(n=n, seed=18))
    for x in (a, b, c):
        x.reset(torch.arange(n))
    assert torch.equal(a._site_delay, b._site_delay) and torch.equal(a._cam_scale, b._cam_scale)
    assert not torch.equal(a._rod_scale, c._rod_scale)
    a.reset(None)                                                    # env_ids None = every env
    assert not torch.equal(a._rod_scale, b._rod_scale)


def test_setup_refusals():
    with pytest.raises(ValueError, match="use_delay"):
        _arm(_make(use_delay=False), rod=None, cam=None)
    _arm(_make(hist=3), delay=(0, 2), rod=None, cam=None)
    with pytest.raises(ValueError, match="history_length - 1 = 2"):
        _arm(_make(hist=3), delay=(0, 3), rod=None, cam=None)
    with pytest.raises(RuntimeError, match="_saturation_effort"):
        _arm(_make(sat_tensor=False), delay=None, rod=None)
    with pytest.raises(RuntimeError, match="exactly one actuator group"):
        _arm(_make(split=True), delay=None, rod=None)
    only_rod = _arm(_make(), delay=None, cam=None)
    assert not hasattr(only_rod, "_site_delay") and not hasattr(only_rod, "_cam_scale")
    only_rod.reset(torch.arange(6))
    assert torch.equal(only_rod._asset.actuators["body_hip_yaw"].effort_limit, torch.full((6, 6), 20.0))
