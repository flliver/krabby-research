"""Leg-slop campaign (``2026-11-30_leg_slop``) D4 on CPU: ``scripts/sh_runner_obs.py`` + its arming in ``sh_core``,
and the stand specs' slop layer (DESIGN section 4 / section 5).

Pinned here:

* PARITY with the robot runner (f8699f9f): rows made ONCE by the runner's own ``ObsBuilder``
  (``fixtures/sh_runner_obs_parity.npz``, ``fixtures/gen_sh_runner_obs_parity.py``; the runner is never imported here)
  equal, column for column and bitwise, ``RunnerObs`` applied to env-layout rows that share only the runner's hip /
  knee angles, last actions (and, live, IMU) and the same ``h_prev`` -- every other column is junk before the apply;
  3 envs x 13 steps with episode restarts at different global steps (the 5-step refresh per episode), both IMU modes;
* the exact columns written and left alone, in the frame and in all 10 history frames;
* idempotence within a step, the per-env refresh, zeros vs live;
* ``sh_core``: unset = ``stand_net_input`` / ``HeightLimiter`` bitwise as at 125ac5d6 (when git has it); armed = the
  runner's row reaches the estimator, h = the limiter state BEFORE the step; set-but-unarmed refuses;
* the specs: the slop knobs and ``KRABBY_DR_MASS`` pass when named (and are layered / recorded), typos and conflicts
  are refused, unset is today's env exactly; the table test's KRABBY replacement layers them; the rows script's guard.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1].parent
TASK = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task"
SCRIPTS = TASK / "experiments/2026-10-13_stand_height/scripts"
PRED = TASK / "experiments/2026-10-11_stand_network/scripts"
RO_PATH = SCRIPTS / "sh_runner_obs.py"
CORE_PATH = SCRIPTS / "sh_core.py"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sh_runner_obs_parity.npz"
ROWS_SH = SCRIPTS / "sh_eval_rows.sh"
BASE_COMMIT = "125ac5d6"
W, P0, P1, NP_ = 1149, 207, 216, 75


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture(scope="module")
def RO():
    return _load(RO_PATH, "_t_sh_runner_obs")


@pytest.fixture()
def C(monkeypatch):
    monkeypatch.delenv("SH_RUNNER_OBS", raising=False)
    mod = _load(CORE_PATH, "_t_sro_sh_core")
    yield mod
    mod.disarm_runner_obs()


@pytest.fixture(scope="module")
def SPEC():
    return _load(PRED / "sn_dagger_spec.py", "_t_sro_sn_spec")


def bits(a):
    return a.contiguous().view(torch.int32) if a.dtype == torch.float32 else a.contiguous().view(torch.int64)


def beq(a, b) -> bool:
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(bits(a), bits(b))


def hist_cols(c):
    return [259 + 89 * j + c for j in range(10)]


#: frame columns the runner takes from the robot (pass-through for D4)
PASS = list(range(29, 41)) + list(range(65, 83))
IMU = list(range(0, 5))


# ===================================================================================== constants vs the commit
def test_module_is_stdlib_at_import_and_cites_the_commit(RO):
    src = RO_PATH.read_text()
    assert "f8699f9f" in src and RO.SOURCE == "f8699f9f"
    for f in ("snr/obs.py", "snr/layout.py", "config/runner_settings.json", "snr/runner.py"):
        assert f in src
    code = subprocess.run([sys.executable, "-B", "-c",
                           "import importlib.util,sys;s=importlib.util.spec_from_file_location('x',sys.argv[1]);"
                           "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                           "print(int('torch' in sys.modules), int('numpy' in sys.modules))", str(RO_PATH)],
                          capture_output=True, text=True, timeout=60)
    assert code.returncode == 0 and code.stdout.split() == ["0", "0"], code.stderr


def test_frozen_constants(RO):
    assert (RO.NUM_OBS, RO.HEIGHTS0, RO.PRIV_EXPLICIT0, RO.PRIV_LATENT0, RO.HIST0) == (1149, 89, 197, 206, 259)
    assert RO.PRIV_TAIL == tuple([-1.0, 0.0] * 6 + [0.0] * 12 + [-1.0] * 12 + [0.0] * 12)
    assert RO.PINS["mass_kg"] == 88.5 and RO.PINS["friction"] == 1.0 and RO.PINS["tile_flags"] == (0.0, 1.0)
    assert RO.SETTINGS == {"imu_mode": "zeros", "joint_vel": "zero", "last_action_cams": "net", "action_delay": 0,
                           "tile_flags": [0.0, 1.0]}


def test_written_columns_exactly(RO):
    """The documented column set: frame + every history frame, heights, priv; nothing else."""
    frame = set(range(5, 29)) | set(range(41, 65)) | set(range(83, 89))
    for mode, imu in (("zeros", set(IMU)), ("live", set())):
        cols = RO.constant_columns(mode)
        want = set(frame | imu)
        for j in range(10):
            want |= {259 + 89 * j + c for c in frame | imu}
        want |= set(range(197, 259))
        assert set(cols) == want, mode
        assert set(cols).isdisjoint(RO.HEIGHT_COLUMNS)
        written = set(cols) | set(RO.HEIGHT_COLUMNS)
        untouched = set(range(W)) - written
        expect_untouched = set(PASS) | (set(IMU) if mode == "live" else set())
        for j in range(10):
            expect_untouched |= {259 + 89 * j + c for c in PASS + (IMU if mode == "live" else [])}
        assert untouched == expect_untouched, mode
        v = cols
        assert v[11] == 0.0 and v[12] == 1.0 and all(v[c] == -0.5 for c in range(83, 89))
        assert v[206] == 88.5 and v[210] == 1.0 and [v[211 + i] for i in range(48)] == list(RO.PRIV_TAIL)
        assert all(v[c] == 0.0 for c in hist_cols(15) + hist_cols(16))


# ===================================================================================== parity with the runner
def _fixture():
    if not FIXTURE.is_file():
        pytest.fail(f"missing fixture {FIXTURE} (tests/unit/fixtures/gen_sh_runner_obs_parity.py)")
    d = np.load(FIXTURE)
    assert str(d["source"]) == "f8699f9f"
    return d


@pytest.mark.parametrize("mode", ["zeros", "live"])
def test_parity_with_the_runner_obsbuilder(RO, mode):
    d = _fixture()
    rows = torch.from_numpy(d[f"rows_{mode}"])            # (T, N, 1149) float32, the runner's rows
    h_prev = torch.from_numpy(d["h_prev"])                  # (T, N) float64
    start = torch.from_numpy(d["episode_start"])            # (T, N) bool
    T, N, _ = rows.shape
    keep = list(PASS) + (IMU if mode == "live" else [])
    keep_cols = keep + [c for k in keep for c in hist_cols(k)]
    ro = RO.RunnerObs(mode)
    g = torch.Generator().manual_seed(7)
    saw_hold = saw_refresh_mid = False
    for t in range(T):
        env_rows = torch.randn(N, W, generator=g) * 3.0      # junk wherever the env could differ
        env_rows[:, keep_cols] = rows[t][:, keep_cols]       # the robot-real columns: the same angles / actions / IMU
        out = ro(env_rows, h_body=h_prev[t], step_id=1000 + t, episode_start=start[t])
        for c in range(W):                                   # column by column
            assert beq(out[:, c], rows[t][:, c]), (mode, t, c)
        if t > 0:
            held = (rows[t][:, 89] == rows[t - 1][:, 89]) & ~start[t]
            saw_hold |= bool(held.any())
            saw_refresh_mid |= bool(((ro.k % 5 == 0) & ~start[t] & (ro.k > 0)).any())
    assert saw_hold and saw_refresh_mid
    assert bool((rows[..., 89] == 1.0).any())                # the +1 clip was exercised


def test_parity_fixture_covers_resets_and_refresh_phases():
    d = _fixture()
    s = d["episode_start"]
    assert s[0].all() and s[1:].sum() == 2 and s[3, 2] and s[7, 1]


# ===================================================================================== RunnerObs behaviour
def _env_rows(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, W, generator=g)


def test_apply_never_writes_obs_and_history_frames(RO):
    ro = RO.RunnerObs("zeros")
    obs = _env_rows(5, 1)
    keep = obs.clone()
    out = ro(obs, h_body=torch.full((5,), 0.9, dtype=torch.float64), step_id=3,
             episode_start=torch.zeros(5, dtype=torch.bool))
    assert beq(obs, keep) and out.data_ptr() != obs.data_ptr()
    for j in range(10):
        b = 259 + 89 * j
        assert torch.all(out[:, b:b + 5] == 0) and torch.all(out[:, b + 5:b + 11] == 0)
        assert torch.all(out[:, b + 11] == 0) and torch.all(out[:, b + 12] == 1)
        assert torch.all(out[:, b + 13:b + 29] == 0) and torch.all(out[:, b + 41:b + 65] == 0)
        assert torch.all(out[:, b + 83:b + 89] == -0.5)
        assert beq(out[:, b + 29:b + 41], keep[:, b + 29:b + 41])       # hip / knee history untouched
        assert beq(out[:, b + 65:b + 83], keep[:, b + 65:b + 83])       # last-action history untouched
    assert torch.all(out[:, 89:197] == np.float32(0.9 - 0.3))
    assert torch.all(out[:, 197:206] == 0) and torch.all(out[:, 206] == 88.5)


def test_live_vs_zeros_imu(RO):
    obs = _env_rows(3, 2)
    kw = dict(h_body=torch.full((3,), 1.0, dtype=torch.float64), step_id=0, episode_start=torch.ones(3, dtype=torch.bool))
    z = RO.RunnerObs("zeros")(obs, **kw)
    li = RO.RunnerObs("live")(obs, **kw)
    imu_all = IMU + [c for k in IMU for c in hist_cols(k)]
    assert torch.all(z[:, imu_all] == 0)
    assert beq(li[:, imu_all], obs[:, imu_all])
    other = [c for c in range(W) if c not in imu_all]
    assert beq(z[:, other], li[:, other])
    with pytest.raises(ValueError):
        RO.RunnerObs("on")


def test_idempotent_within_a_step_and_per_env_refresh(RO):
    ro = RO.RunnerObs("zeros")
    n = 3
    f = torch.zeros(n, dtype=torch.bool)
    h = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    a = ro(_env_rows(n, 3), h_body=h([0.8, 0.9, 1.0]), step_id=10, episode_start=f)      # first call: all start
    b = ro(_env_rows(n, 4), h_body=h([1.2, 1.2, 1.2]), step_id=10, episode_start=f)      # same step, other h / obs
    assert beq(a[:, 89:197], b[:, 89:197]) and ro.steps == 1 and ro.calls == 2
    syn = sorted(ro._cols)
    assert beq(a[:, syn], b[:, syn])
    # env 1 restarts at step 12; then every env refreshes on its own 5-step phase
    seen = []
    for sid, hv, st in ((11, [0.81, 0.91, 1.01], [0, 0, 0]), (12, [0.82, 0.92, 1.02], [0, 1, 0]),
                        (13, [0.83, 0.93, 1.03], [0, 0, 0]), (14, [0.84, 0.94, 1.04], [0, 0, 0]),
                        (15, [0.85, 0.95, 1.05], [0, 0, 0]), (16, [0.86, 0.96, 1.06], [0, 0, 0]),
                        (17, [0.87, 0.97, 1.07], [0, 0, 0])):
        out = ro(_env_rows(n, sid), h_body=h(hv), step_id=sid, episode_start=torch.tensor(st, dtype=torch.bool))
        seen.append(out[:, 89].double())
    v = lambda x: float(np.float32(x - 0.3))  # noqa: E731
    # env 0: refresh at 10, 15; env 1: at 10, 12 (restart), 17; env 2: at 10, 15
    assert [float(s[0]) for s in seen] == [v(0.8)] * 4 + [v(0.85)] * 3
    assert [float(s[1]) for s in seen] == [v(0.9), v(0.92), v(0.92), v(0.92), v(0.92), v(0.92), v(0.97)]
    assert [float(s[2]) for s in seen] == [v(1.0)] * 4 + [v(1.05)] * 3
    with pytest.raises(ValueError):
        ro(_env_rows(2, 0), h_body=h([1.0, 1.0]), step_id=18, episode_start=torch.zeros(2, dtype=torch.bool))


def test_check_mode(RO):
    assert RO.check_mode(None) is None and RO.check_mode(" ") is None
    assert RO.check_mode("zeros") == "zeros" and RO.check_mode(" live ") == "live"
    for bad in ("1", "on", "Zeros"):
        with pytest.raises(ValueError):
            RO.check_mode(bad)
    assert RO.record(None) is None and RO.record("zeros")["source"] == "f8699f9f"


# ===================================================================================== sh_core arming
class SpyEst:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(NP_, P1 - P0, generator=g) * 0.1
        self.seen = []

    def inference(self, x):
        self.seen.append(x.detach().clone())
        return x @ self.w


class FakeEnv:
    def __init__(self, n):
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)


def _base_core():
    """sh_core.py exactly as at 125ac5d6, executed with the real path (so its relative loads resolve); None if git
    does not have the commit (a shallow CI clone)."""
    rel = CORE_PATH.relative_to(REPO).as_posix()
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:{rel}"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    mod = types.ModuleType("_t_sro_sh_core_base")
    mod.__file__ = str(CORE_PATH)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        exec(compile(r.stdout, str(CORE_PATH), "exec"), mod.__dict__)  # noqa: S102
    finally:
        sys.dont_write_bytecode = old
    return mod


def test_default_off_is_bitwise_today(C):
    base = _base_core()
    if base is None:
        pytest.skip(f"git has no {BASE_COMMIT}")
    assert C._RUNNER_OBS is None and C.arm_runner_obs(FakeEnv(8)) is None and C.runner_obs_record() is None
    g = torch.Generator().manual_seed(11)
    obs = torch.randn(64, W, generator=g)
    keep = obs.clone()
    h = torch.linspace(0.719, 1.346, 64, dtype=torch.float64)
    rest = torch.arange(64) % 3 == 0
    for mask in (0, 1):
        a = C.stand_net_input(obs, SpyEst(1), p0=P0, p1=P1, num_prop=NP_, mask=mask, h_cmd_limited=h, restoring=rest)
        b = base.stand_net_input(obs, SpyEst(1), p0=P0, p1=P1, num_prop=NP_, mask=mask, h_cmd_limited=h,
                                 restoring=rest)
        assert beq(a, b)
    assert beq(obs, keep)
    la, lb = C.HeightLimiter(64, "cpu", dt=0.02), base.HeightLimiter(64, "cpu", dt=0.02)
    for tgt in (h, h.flip(0), torch.full((64,), 1.064, dtype=torch.float64)):
        for _ in range(30):
            assert beq(la.step(tgt), lb.step(tgt))


def test_set_but_unarmed_refuses_and_bad_value_refuses(C, monkeypatch):
    obs = torch.zeros(2, W)
    monkeypatch.setenv("SH_RUNNER_OBS", "zeros")
    with pytest.raises(RuntimeError, match="never armed"):
        C.stand_net_input(obs, SpyEst(), p0=P0, p1=P1, num_prop=NP_, mask=1, h_cmd_limited=1.064)
    monkeypatch.setenv("SH_RUNNER_OBS", "yes")
    with pytest.raises(ValueError):
        C.arm_runner_obs(FakeEnv(2))
    monkeypatch.setenv("SH_RUNNER_OBS", "zeros")
    with pytest.raises(RuntimeError, match="common_step_counter"):
        C.arm_runner_obs(types.SimpleNamespace())


def test_armed_runner_row_reaches_the_estimator_with_the_pre_step_h(C, RO, monkeypatch):
    monkeypatch.setenv("SH_RUNNER_OBS", "zeros")
    n = 4
    env = FakeEnv(n)
    rec = C.arm_runner_obs(types.SimpleNamespace(unwrapped=env))
    assert rec["mode"] == "zeros" and rec["source"] == "f8699f9f" and rec["module_sha256"]
    with pytest.raises(RuntimeError, match="already armed"):
        C.arm_runner_obs(env)
    ctl = C.HeightController(n, "cpu", dt=0.02)
    ctl.reset(None, "walk", h_cmd=0.9)                                  # limiter at 0.9, ramps to 1.2
    g = torch.Generator().manual_seed(5)
    rows = []
    for step in range(7):
        env.common_step_counter = step
        env.episode_length_buf = torch.full((n,), step, dtype=torch.long)
        obs = torch.randn(n, W, generator=g)
        h_prev = ctl.limiter.state.clone()
        hs = ctl.step(torch.ones(n, dtype=torch.bool), 1.2, obs)
        assert not torch.equal(h_prev, hs.h_lim)                         # a ramp: pre-step != post-step
        est = SpyEst(2)
        x = C.stand_net_input(obs, est, p0=P0, p1=P1, num_prop=NP_, mask=1, h_cmd_limited=hs.h_lim,
                              restoring=hs.restoring)
        x2 = C.stand_net_input(obs.clone(), SpyEst(2), p0=P0, p1=P1, num_prop=NP_, mask=1, h_cmd_limited=hs.h_lim,
                               restoring=hs.restoring)
        assert beq(x, x2)                                                # twice in one step: the same input
        seen = est.seen[0]                                               # the estimator read the runner's prop
        assert torch.all(seen[:, 0:5] == 0) and torch.all(seen[:, 11] == 0) and torch.all(seen[:, 12] == 1)
        assert torch.all(seen[:, 41:65] == 0) and beq(seen[:, 29:41], obs[:, 29:41])
        assert torch.allclose(x[:, 15], C.encode_height(hs.h_lim), atol=0)  # col 15 as today (post-step h_lim)
        assert torch.all(x[:, hist_cols(15)] == 0)
        rows.append((x[:, 89].clone(), h_prev))
    for step, (hcol, hp) in enumerate(rows):
        src = rows[(step // 5) * 5][1]                                   # refreshed at 0 and 5, from h_prev
        assert beq(hcol, (src - 0.3).clamp(-1, 1).to(torch.float32)), step
    r = C.runner_obs_record()
    assert r["steps"] == 7 and r["calls"] == 14 and r["limiter_notes"] == 7 and r["h_prev_fallback_steps"] == 0


def test_armed_call_before_the_limiter_steps_falls_back_to_h_cmd(C, monkeypatch):
    monkeypatch.setenv("SH_RUNNER_OBS", "live")
    env = FakeEnv(2)
    C.arm_runner_obs(env)
    x = C.stand_net_input(torch.zeros(2, W), SpyEst(), p0=P0, p1=P1, num_prop=NP_, mask=1,
                          h_cmd_limited=torch.tensor([1.0, 1.1], dtype=torch.float64))
    assert torch.allclose(x[:, 89], torch.tensor([0.7, 0.8], dtype=torch.float32))
    assert C.runner_obs_record()["h_prev_fallback_steps"] == 1 and C.runner_obs_record()["mode"] == "live"


# ===================================================================================== the stand specs' slop layer
LAYER = {"KRABBY_DR_SLOP_KV": "2500:10000", "KRABBY_DR_SLOP_ROD_OBS": "1", "KRABBY_DR_MASS": "-31.3:0"}


def test_slop_knob_names_are_design_section_1(SPEC):
    assert SPEC.SLOP_KNOBS == tuple(f"KRABBY_DR_SLOP_{k}" for k in (
        "KV", "RATIO", "ZETA", "PLAY", "YAW", "HOME_HIP", "HOME_KNEE", "TOE", "DEADZONE", "BREAKAWAY", "RAMP",
        "ROD_OBS"))
    knobs = TASK / "config/crab_hex/slop_knobs.py"
    if knobs.is_file():                                 # builder A's parser: the same names
        src = knobs.read_text()
        for k in SPEC.SLOP_KNOBS:
            assert f'"{k}"' in src, k


def test_spec_unset_is_today_and_layer_is_accepted(SPEC):
    base = SPEC.expected_krabby_env()
    assert SPEC.expected_krabby_env({}) == base and SPEC.expected_krabby_env(None) == base
    assert SPEC.slop_layer({"PATH": "/x"}) == {}
    assert SPEC.train_env({"PATH": "/x"}) == {**{"PATH": "/x"}, **SPEC.PROCESS_ENV, **base}
    env = SPEC.train_env({"PATH": "/x", **LAYER, "KRABBY_OTHER": "1"})
    assert {k: env[k] for k in LAYER} == LAYER and "KRABBY_OTHER" not in env
    assert SPEC.env_reasons(env) == []
    assert SPEC.env_reasons(SPEC.train_env({})) == []
    assert SPEC.expected_krabby_env(LAYER) == {**base, **LAYER}


@pytest.mark.parametrize("extra, needle", [
    ({"KRABBY_DR_SLOP_KVV": "1:2"}, "unknown slop knob"),
    ({"KRABBY_DR_SLOP": "1"}, "unknown slop knob"),
    ({"KRABBY_DR_SLOP_KV": " "}, "blank"),
    ({"KRABBY_DR_PUSH": "0.5"}, "not part of the trainer env"),
])
def test_spec_refuses_anything_else(SPEC, extra, needle):
    env = {**SPEC.train_env({}), **extra}
    assert any(needle in r for r in SPEC.env_reasons(env)), SPEC.env_reasons(env)
    if "SLOP" in next(iter(extra)):
        with pytest.raises(ValueError):
            SPEC.train_env(extra)


def test_spec_conflict_with_the_walker_overlay_is_refused(SPEC, monkeypatch):
    monkeypatch.setitem(SPEC.S1_OVERLAY, "KRABBY_DR_MASS", "-0.5:1.5")
    with pytest.raises(ValueError, match="conflicts"):
        SPEC.expected_krabby_env({"KRABBY_DR_MASS": "-31.3:0"})
    assert SPEC.expected_krabby_env({"KRABBY_DR_MASS": "-0.5:1.5"})["KRABBY_DR_MASS"] == "-0.5:1.5"
    assert SPEC.layer_conflicts({"KRABBY_DR_MASS": "1:2"}, {"KRABBY_DR_MASS": "1:2"}) == []


def test_sh_dagger_spec_reexports_and_mass_reaches_the_cfg(monkeypatch):
    sh_spec = _load(SCRIPTS / "sh_dagger_spec.py", "_t_sro_sh_spec")
    monkeypatch.setattr(sh_spec.PRED, "cfg_reasons", lambda env_cfg, agent_cfg: [])   # a thin cfg: only the new check
    assert sh_spec.SLOP_KNOBS == sh_spec.PRED.SLOP_KNOBS and sh_spec.slop_layer is sh_spec.PRED.slop_layer

    def cfg(mass):
        ev = types.SimpleNamespace(randomize_rigid_body_mass=(
            None if mass is None else types.SimpleNamespace(params={"mass_distribution_params": mass})))
        return types.SimpleNamespace(events=ev)

    agent = types.SimpleNamespace(clip_actions=1.0, policy=types.SimpleNamespace(noise_std_type="soft",
                                                                                 init_noise_std=0.8))
    mass_reasons = lambda c, e: [r for r in sh_spec.cfg_reasons(c, agent, e) if "KRABBY_DR_MASS" in r]  # noqa: E731
    base = [r for r in sh_spec.cfg_reasons(cfg(None), agent)]
    assert base == [r for r in sh_spec.cfg_reasons(cfg(None), agent, {})]      # unnamed: no new reason
    assert mass_reasons(cfg((-31.3, 0.0)), {"KRABBY_DR_MASS": "-31.3:0"}) == []
    assert mass_reasons(cfg(None), {"KRABBY_DR_MASS": "-31.3:0"})
    assert mass_reasons(cfg((-0.5, 1.5)), {"KRABBY_DR_MASS": "-31.3:0"})
    assert any("unknown slop" in r for r in sh_spec.cfg_reasons(cfg(None), agent, {"KRABBY_DR_SLOP_X": "1"}))


def test_table_test_layers_the_slop_env_over_the_stamp(monkeypatch):
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        monkeypatch.delenv(k)
    sht = _load(SCRIPTS / "sh_table_test.py", "_t_sro_sh_table_test")
    stamp = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_OMNI_STAND_OBS": "0"}
    slop_only = {k: v for k, v in LAYER.items() if k != "KRABBY_DR_MASS"}
    environ = {"PATH": "/x", "KRABBY_PLANT": "A15+B", "KRABBY_JUNK": "1", **slop_only}
    slop, dropped = sht.replace_krabby_env(environ, stamp)
    assert slop == slop_only and dropped == ["KRABBY_JUNK", "KRABBY_PLANT"]
    assert {k: v for k, v in environ.items() if k.startswith("KRABBY_")} == {**stamp, **slop_only}
    environ = {"PATH": "/x"}
    assert sht.replace_krabby_env(environ, stamp) == ({}, []) and environ == {"PATH": "/x", **stamp}
    with pytest.raises(SystemExit, match="conflicts"):
        sht.replace_krabby_env({"KRABBY_DR_SLOP_ROD_OBS": "1"}, {**stamp, "KRABBY_DR_SLOP_ROD_OBS": "0"})
    with pytest.raises(SystemExit, match="unknown slop"):
        sht.replace_krabby_env({"KRABBY_DR_SLOP_TYPO": "1"}, stamp)
    with pytest.raises(SystemExit, match="ROD_OBS"):                     # review M3
        sht.replace_krabby_env({"KRABBY_DR_SLOP_TOE": "0:4"}, stamp)


def test_table_test_refuses_the_mass_knob(monkeypatch, tmp_path):
    """Review M4: the table test runs DR-off, so KRABBY_DR_MASS is refused (helper, pre-Kit, launcher)."""
    for k in [k for k in os.environ if k.startswith(("KRABBY_", "SH_RUNNER"))]:
        monkeypatch.delenv(k)
    sht = _load(SCRIPTS / "sh_table_test.py", "_t_sro_sh_table_test_m4")
    stamp = {"KRABBY_PLANT": "A15+B_hw1124"}
    with pytest.raises(SystemExit, match="DR-off"):
        sht.replace_krabby_env({"KRABBY_DR_MASS": "-31.3:0", "KRABBY_DR_SLOP_ROD_OBS": "1"}, stamp)
    o, _ = sht.parse(["--controller", "r_h", "--out", str(tmp_path / "o")])
    monkeypatch.setenv("KRABBY_DR_MASS", "-31.3:0")
    assert any("DR-off" in r for r in sht.pre_kit_reasons(o, []))
    monkeypatch.delenv("KRABBY_DR_MASS")
    assert not any("DR-off" in r for r in sht.pre_kit_reasons(o, []))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "SH_", "SN_"))}
    env["SH_PY"] = sys.executable  # the dry run needs no Isaac; CI has no desktop Isaac venv (P6a1, 12-18)
    sh = SCRIPTS / "sh_table_test.sh"
    r = subprocess.run(["bash", str(sh), "--dry-run", "--smoke"], capture_output=True, text=True, timeout=60,
                       env={**env, "KRABBY_DR_MASS": "-31.3:0", "SH_TABLE_OUT": str(tmp_path / "t")})
    assert r.returncode != 0 and "KRABBY_DR_MASS" in r.stderr, (r.stdout, r.stderr)
    r = subprocess.run(["bash", str(sh), "--dry-run", "--smoke"], capture_output=True, text=True, timeout=60,
                       env={**env, "SH_TABLE_OUT": str(tmp_path / "t")})
    assert r.returncode == 0 and "KRABBY_DR_MASS" not in r.stderr, (r.stdout, r.stderr)


@pytest.mark.parametrize("layer, ok", [
    ({"KRABBY_DR_SLOP_ROD_OBS": "1"}, True),                                   # the rigid control
    ({"KRABBY_DR_SLOP_KV": "2500:10000", "KRABBY_DR_SLOP_ROD_OBS": "1"}, True),
    ({"KRABBY_DR_MASS": "-31.3:0"}, True),                                     # mass alone is not a joint knob
    ({"KRABBY_DR_SLOP_KV": "2500:10000"}, False),
    ({"KRABBY_DR_SLOP_TOE": "0:4"}, False),
    ({"KRABBY_DR_SLOP_HOME_HIP": "0:12"}, False),
    ({"KRABBY_DR_SLOP_PLAY": "0:0.5", "KRABBY_DR_SLOP_ROD_OBS": "0"}, False),
    ({"KRABBY_DR_SLOP_DEADZONE": "0:10"}, False),
    ({"KRABBY_DR_SLOP_BREAKAWAY": "0:0.5"}, False),
    ({"KRABBY_DR_SLOP_RATIO": "0.333:3"}, False),
])
def test_m3_physics_knobs_need_the_rod_side_obs(SPEC, layer, ok):
    assert SPEC.SLOP_PHYSICS_KNOBS == tuple(k for k in SPEC.SLOP_KNOBS if k != "KRABBY_DR_SLOP_ROD_OBS")
    if ok:
        assert SPEC.slop_layer(layer) == layer
        assert SPEC.env_reasons(SPEC.train_env(layer)) == []
    else:
        with pytest.raises(ValueError, match="ROD_OBS"):
            SPEC.slop_layer(layer)
        with pytest.raises(ValueError, match="ROD_OBS"):
            SPEC.train_env(layer)
        env = {**SPEC.train_env({}), **layer}
        assert any("ROD_OBS" in r for r in SPEC.env_reasons(env))


def test_m3_arming_d4_with_physics_knobs_needs_the_rod_side_obs(C, RO, monkeypatch):
    assert RO.rod_obs_reasons({"KRABBY_DR_SLOP_ROD_OBS": "1"}) == []
    assert RO.rod_obs_reasons({"KRABBY_DR_SLOP_KV": "1:2", "KRABBY_DR_SLOP_ROD_OBS": "1"}) == []
    assert RO.rod_obs_reasons({"KRABBY_DR_SLOP_KV": "1:2"})
    monkeypatch.setenv("SH_RUNNER_OBS", "zeros")
    monkeypatch.setenv("KRABBY_DR_SLOP_TOE", "0:4")
    with pytest.raises(RuntimeError, match="ROD_OBS"):
        C.arm_runner_obs(FakeEnv(2))
    monkeypatch.setenv("KRABBY_DR_SLOP_ROD_OBS", "1")
    assert C.arm_runner_obs(FakeEnv(2))["mode"] == "zeros"


def test_rows_mass_event_record_and_refusal():
    shl = _load(SCRIPTS / "sh_eval_crab_hex_gait.py", "_t_sro_sh_launcher_m4")

    def cfg(mdp, mode="startup"):
        ev = None if mdp is None else types.SimpleNamespace(
            mode=mode, func=types.SimpleNamespace(__name__="randomize_rigid_body_mass"),
            params={"mass_distribution_params": mdp, "operation": "add",
                    "asset_cfg": types.SimpleNamespace(body_names="body")})
        return types.SimpleNamespace(events=types.SimpleNamespace(randomize_rigid_body_mass=ev))

    rec = shl.mass_event_record(cfg((-31.3, 0.0)))
    assert rec == {"mode": "startup", "func": "randomize_rigid_body_mass", "mass_distribution_params": [-31.3, 0.0],
                   "operation": "add", "recompute_inertia": None, "body_names": "body"}
    assert shl.mass_event_record(cfg(None)) is None and shl.mass_event_record(None) is None
    named = {"KRABBY_DR_MASS": "-31.3:0"}
    assert shl.mass_event_reasons(rec, named) == [] and shl.mass_event_reasons(None, {}) == []
    assert shl.mass_event_reasons(None, named)
    assert shl.mass_event_reasons(shl.mass_event_record(cfg((-0.5, 1.5))), named)
    assert shl.mass_event_reasons(shl.mass_event_record(cfg((-31.3, 0.0), mode="reset")), named)


def test_rows_harness_parse_records_runner_obs_and_slop(monkeypatch):
    shl = _load(SCRIPTS / "sh_eval_crab_hex_gait.py", "_t_sro_sh_launcher")
    env = {"KRABBY_OMNI_STAND_OBS": "0", **shl.SN.ENV4}
    args = ["--sh-controller", "r_h", "--sh-command", "zero", "--sh-restore", "armed"]
    o, _ = shl.parse_sh_args(args, env)
    assert o.runner_obs_mode is None and o.slop_env == {}
    o, _ = shl.parse_sh_args(args, {**env, "SH_RUNNER_OBS": "zeros", **LAYER})
    assert o.runner_obs_mode == "zeros" and o.slop_env == LAYER
    assert shl.make_mode_class.__name__                       # (the snap carries slop_env; Kit-side arming: step 4)
    for bad in ({"SH_RUNNER_OBS": "on"}, {"KRABBY_DR_SLOP_TYPO": "1"},
                {"SH_RUNNER_OBS": "zeros", "KRABBY_DR_SLOP_KV": "2500:10000"}):
        with pytest.raises(SystemExit):
            shl.parse_sh_args(args, {**env, **bad})


def test_rows_script_slop_and_runner_obs_guards(tmp_path):
    ck = tmp_path / "walker.pt"
    ck.write_bytes(b"x")
    st = tmp_path / "stamp"
    st.mkdir()
    (st / "run_meta.json").write_text(json.dumps({"env_vars": {"KRABBY_PLANT": "A15+B_hw1124",
                                                                "KRABBY_DR_MASS": "-31.3:0"}}))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("P2R_", "P2_", "SH_", "SN_", "KRABBY_"))}
    env.update(SN_WALKER_CK=str(ck), SN_WALKER_ST=str(st))
    args = ["bash", str(ROWS_SH), "--dry-run", "SH_X", "r_h", "manifest", "armed", "-", "-", "hwalkstop__omni@1"]
    run = lambda extra: subprocess.run(args, capture_output=True, text=True, timeout=60, env={**env, **extra})  # noqa
    r = run({})
    assert r.returncode == 0, r.stderr
    r = run({"SH_RUNNER_OBS": "zeros", "KRABBY_DR_SLOP_KV": "2500:10000", "KRABBY_DR_SLOP_ROD_OBS": "1",
             "KRABBY_DR_MASS": "-31.3:0"})
    assert r.returncode == 0, r.stderr
    r = run({"SH_RUNNER_OBS": "zeros", "KRABBY_DR_SLOP_ROD_OBS": "1"})                  # the rigid control
    assert r.returncode == 0, r.stderr
    for extra, needle in (({"SH_RUNNER_OBS": "on"}, "SH_RUNNER_OBS"), ({"SH_COMMAND": "zero"}, "SH_"),
                          ({"KRABBY_DR_SLOP_TYPO": "1"}, "unknown slop"),
                          ({"SH_RUNNER_OBS": "zeros", "KRABBY_DR_SLOP_KV": "2500:10000"}, "ROD_OBS"),
                          ({"KRABBY_DR_MASS": "-10:0"}, "conflicts")):
        r = run(extra)
        assert r.returncode == 2 and needle in r.stderr, (extra, r.stderr)
