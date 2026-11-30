"""Stand-net runner: the observation builder (history ring, 5-step height refresh, columns vs smoke_capture rows),
the height limiter at the runner's dt and the restore constants of robot-stand-network-retrain (f6a19e90)."""
from __future__ import annotations

import math

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)


@pytest.fixture(scope="module")
def trainer():
    return S.trainer_fixture()


@pytest.fixture(scope="module")
def kin(trainer):
    from snr.kin import Kin

    return Kin(trainer[1])


def _js(kin, trainer, h=0.9134, offsets=None):
    import torch
    from snr.bridge import Bridge
    from snr.obs import JointState
    from snr import layout as L

    sh = trainer[1]
    a, _ = sh.stand_action(torch.zeros(1, 18), torch.tensor([h], dtype=torch.float64), deadband=0.25)
    c = Bridge(kin, S.STROKES).desired_counts([float(x) for x in a[0]])
    for k, v in (offsets or {}).items():
        c[k] += v
    return JointState([c[x] for x in L.HIPS], [c[x] for x in L.KNEES])


def test_env_restored_after_load(trainer):
    import os

    for k in S.PLANT_KEYS:
        assert os.environ.get(k) == S.ENV_BEFORE[k]          # the fixture restored the environment
    assert trainer[1].HW_LEG and trainer[1].H_SETTLED == 0.9134


def test_history_replicated_on_first_step_then_oldest_first(trainer, kin):
    import numpy as np
    from snr import layout as L
    from snr.obs import ObsBuilder

    b = ObsBuilder(kin, period_s=0.1)
    rows, frames = [], []
    for i in range(12):
        js = _js(kin, trainer, offsets={"FLHL": float(i)})
        rows.append(b.build(js, None, 0.9134))
        frames.append(rows[-1][:L.OBS_BUF].copy())
        b.note_action([0.01 * (i + 1)] * 18)
    hist0 = rows[0][L.HIST0:].reshape(L.N_HIST, L.OBS_BUF)
    assert np.array_equal(hist0, np.repeat(frames[0][None], L.N_HIST, 0)), "first step: the current frame x 10"
    # step k's history holds the frames before it, oldest first (frame k-1 last)
    for k in (1, 5, 11):
        hist = rows[k][L.HIST0:].reshape(L.N_HIST, L.OBS_BUF)
        assert np.array_equal(hist[-1], frames[k - 1])
        want = [frames[max(0, k - L.N_HIST + j)] for j in range(L.N_HIST)]
        assert np.array_equal(hist, np.stack(want))
    # history frames are raw (unmasked): the last action / proxy blocks are not the mask values
    assert not np.all(hist[:, 65:83] == 0.0)


def test_history_push_keeps_steering_like_the_omni_env_and_sets_col15(trainer, kin):
    from snr import layout as L
    from snr.obs import ObsBuilder, Pins

    b = ObsBuilder(kin, Pins(commands=(0.0, 0.3, -0.2, 0.0, 0.0, 0.0), hist_col15=0.5), period_s=0.1)
    r0 = b.build(_js(kin, trainer), None, 0.9134)
    r1 = b.build(_js(kin, trainer), None, 0.9134)
    assert r1[6] == pytest.approx(0.3) and r1[7] == pytest.approx(-0.2)      # current frame keeps them
    hist = r1[L.HIST0:].reshape(L.N_HIST, L.OBS_BUF)
    assert hist[-1, 6] == pytest.approx(0.3) and hist[-1, 7] == pytest.approx(-0.2)   # omni: ZERO_STEERING_HISTORY False
    assert (hist[:, 15] == 0.5).all() and r0[15] == 0.0


def test_heights_refresh_every_5_steps(trainer, kin):
    from snr import layout as L
    from snr.obs import ObsBuilder

    b = ObsBuilder(kin, period_s=0.1)
    seen = []
    for i in range(11):
        row = b.build(_js(kin, trainer), None, 0.80 + 0.01 * i)
        hts = row[L.HEIGHTS0:L.HEIGHTS0 + L.N_HEIGHTS]
        assert (hts == hts[0]).all()
        seen.append(float(hts[0]))
    # refreshed at steps 0, 5, 10 from that step's body height (h - 0.3), held in between
    assert seen[0:5] == [pytest.approx(0.50)] * 5
    assert seen[5:10] == [pytest.approx(0.55)] * 5
    assert seen[10] == pytest.approx(0.60)


def test_pinned_columns(trainer, kin):
    from snr import layout as L
    from snr.obs import ObsBuilder, PRIV_TAIL

    row = ObsBuilder(kin, period_s=0.1).build(_js(kin, trainer), None, 0.9134)
    assert row.shape == (1149,)
    assert row[L.MASS_COL] == pytest.approx(88.5)
    assert list(row[211:259]) == PRIV_TAIL
    assert (row[0:11] == 0).all() and tuple(row[11:13]) == (0.0, 1.0) and (row[13:17] == 0).all()
    assert all(row[c] == 0.0 for c in L.HIP_YAW_POS + L.CAM_POS)
    assert (row[41:65] == 0).all()                         # joint velocities: zeros (the runner's choice)
    assert (row[89:197] == pytest.approx(0.9134 - 0.3))
    assert (row[197:206] == 0).all()


def test_builder_columns_match_smoke_capture_rows(trainer, kin):
    """Decode a stand row's joint and IMU state, rebuild it, compare every column except the synthesised ones."""
    torch = pytest.importorskip("torch")
    if not S.CAPTURE.exists():
        pytest.skip("smoke_capture.pt not on this machine")
    import numpy as np
    from snr import layout as L
    from snr.obs import ImuSample, JointState, ObsBuilder, Pins

    cap = torch.load(str(S.CAPTURE), map_location="cpu", weights_only=False)
    rows = cap["obs"][cap["stand_eff"]].double().numpy()
    checked = 0
    for r in rows[:: max(1, len(rows) // 60)]:
        hips, knees = [], []
        for i in range(6):
            hc, kc = kin.counts_from_obs(r[29 + i], r[35 + i], i)
            hips.append(hc)
            knees.append(kc)
        b = ObsBuilder(kin, Pins(tile_flags=tuple(r[11:13]), commands=tuple(r[5:11]),
                                 lin_vel=tuple(r[13:15] / 2.0)), period_s=0.02)
        imu = ImuSample(tuple(r[0:3] / 0.25), float(r[3]), float(r[4]))
        vel = r[41:65].copy()
        b.actions = [r[65:83].astype(np.float32)]
        out = b.build(JointState(hips, knees), imu, 0.9134, joint_vel_override=vel)
        cols = [0, 1, 2, 3, 4] + list(range(5, 17)) + list(L.HIP_POS) + list(L.KNEE_POS) \
            + [c + 24 for c in L.HIP_POS + L.KNEE_POS] + list(range(65, 83)) + list(range(200, 206)) \
            + list(range(211, 259))
        d = np.abs(out[cols].astype(np.float64) - r[cols])
        assert d.max() < 2e-6, (cols[int(d.argmax())], float(d.max()))
        checked += 1
    assert checked >= 50


def test_limiter_moves_rate_times_runner_dt(trainer):
    torch = pytest.importorskip("torch")
    sh = trainer[1]
    for dt in (0.05, 0.1, 0.2):
        lim = sh.HeightLimiter(1, "cpu", dt=dt)
        assert float(lim.state[0]) == 0.9134
        seq = [float(lim.step(torch.tensor([0.80], dtype=torch.float64))[0]) for _ in range(40)]
        assert seq[0] == pytest.approx(0.9134 - 0.08 * dt)
        assert seq[1] - seq[0] == pytest.approx(-0.08 * dt)
        n = math.ceil((0.9134 - 0.80) / (0.08 * dt) - 1e-9)
        assert seq[n - 1] == 0.80 and seq[-1] == 0.80                  # snaps exactly onto the target


def test_restore_constants_are_robot_stand_network_retrain(trainer):
    sh = trainer[1]
    assert sh.H_SETTLED == 0.9134 and sh.H_MIN == 0.602 and sh.H_MAX == 1.289
    assert sh.RESTORE_TIMEOUT_S == pytest.approx(5.695)                 # (1.289 - 0.9134) / 0.08 + 1
    assert sh.RESTORE_ROD_TOL_M == 0.008 and sh.RESTORE_ENGAGE_M == 0.02 and sh.HEIGHT_RATE_M_S == 0.08
    assert sh.encode_height(0.80, dtype=None) is not None


def test_restore_ramp_at_runner_dt_completes_inside_the_timeout(trainer):
    """A restore from h_max at the runner's dt reaches walking height within RESTORE_TIMEOUT_S (f6a19e90 values)."""
    torch = pytest.importorskip("torch")
    sh = trainer[1]
    for dt in (0.1, 0.05):
        lim = sh.HeightLimiter(1, "cpu", dt=dt, init=sh.H_MAX)
        t = 0.0
        while float(lim.state[0]) != sh.H_SETTLED:
            lim.step(torch.tensor([sh.H_SETTLED], dtype=torch.float64))
            t += dt
            assert t < 100
        assert t <= sh.RESTORE_TIMEOUT_S - 1.0 + dt + 1e-9
