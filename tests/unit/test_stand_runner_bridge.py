"""Stand-net runner: the action bridge against the trainer-kinematics oracle (audit probe P3), the firmware's T
arithmetic, the finite check, the envelopes and the per-step change limit."""
from __future__ import annotations

import math

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)

#: audit probe P3 (the trainer's kinematics), PLAN A3: hips / knee c_sim at 0.9134 and 0.80 m
ORACLE = {0.9134: {"hip": 534.5, "knee_c": 389.5, "q_knee_left": 0.0},
          0.80: {"hip": 396.9, "knee_c": 306.5, "q_knee_left": 0.7242}}


@pytest.fixture(scope="module")
def trainer():
    return S.trainer_fixture()


@pytest.fixture(scope="module")
def bridge(trainer):
    from snr.bridge import Bridge
    from snr.kin import Kin

    return Bridge(Kin(trainer[1]), S.STROKES, max_step_counts=None)


def _posture(trainer, h):
    import torch

    a, q = trainer[1].stand_action(torch.zeros(1, 18), torch.tensor([h], dtype=torch.float64), deadband=0.25)
    return [float(x) for x in a[0]]


@pytest.mark.parametrize("h", sorted(ORACLE))
def test_bridge_matches_the_oracle(trainer, bridge, h):
    from snr import layout as L
    from snr.bridge import fw_target

    a = _posture(trainer, h)
    o = ORACLE[h]
    # the policy knee columns alternate sign by SIDE
    for i in range(6):
        assert a[12 + i] == pytest.approx(L.SIDE[i] * o["q_knee_left"], abs=1e-4)
    counts = bridge.desired_counts(a)
    out = bridge.to_t(counts, stage="table", limit=False)
    for i, leg in enumerate(L.LEGS):
        assert counts[f"{leg}HL"] == pytest.approx(o["hip"], abs=0.1)
        assert counts[f"{leg}KL"] == pytest.approx(o["knee_c"], abs=0.1)
        assert out.t_values[f"{leg}HL"] == pytest.approx(o["hip"] / 1069, abs=1e-4)
        s = S.STROKES[f"{leg}KL"]
        assert out.t_values[f"{leg}KL"] == pytest.approx(1 - o["knee_c"] / s, abs=1e-4)
        # through the SDK's 3 decimals and the firmware's truncation: within +-2 counts
        assert abs(fw_target(f"{leg}HL", round(out.t_values[f"{leg}HL"], 3)) - o["hip"]) <= 2
        assert abs(fw_target(f"{leg}KL", round(out.t_values[f"{leg}KL"], 3), s) - o["knee_c"]) <= 2


def test_neutral_t_values(trainer, bridge):
    out = bridge.to_t(bridge.desired_counts(_posture(trainer, 0.9134)), stage="table", limit=False)
    assert round(out.t_values["FLHL"], 3) == 0.500
    assert round(out.t_values["FLKL"], 3) == round(1 - 389.5 / 765, 3)
    assert round(out.t_values["MLKL"], 3) == round(1 - 389.5 / 801, 3)
    low = bridge.to_t(bridge.desired_counts(_posture(trainer, 0.80)), stage="table", limit=False)
    assert round(low.t_values["FLHL"], 3) == pytest.approx(0.3713, abs=6e-4)
    for k in ("FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL"):          # toward curl, left and right alike
        assert low.t_values[k] > out.t_values[k] and 0.58 < low.t_values[k] < 0.63


def test_fw_target_arithmetic():
    from snr.bridge import fw_target

    assert fw_target("FLHL", 0.5) == 534                  # (long)(0.5 * 1069) truncates
    assert fw_target("FLHL", 0.0) == 8 and fw_target("FLHL", 1.0) == 1059
    assert fw_target("FLKL", 0.5, 785) == 393             # c = 785 - (long)(0.5 * 785) = 785 - 392
    assert fw_target("FLKL", 1.0, 785) == 25 and fw_target("FLKL", 0.0, 785) == 777


def test_finite_check_refuses_nan(bridge):
    from snr.bridge import BridgeAbort

    a = [0.0] * 18
    a[7] = float("nan")
    with pytest.raises(BridgeAbort):
        bridge.desired_counts(a)
    a[7] = float("inf")
    with pytest.raises(BridgeAbort):
        bridge.desired_counts(a)


def test_table_envelope_clamps_and_floor_envelope_aborts(trainer, bridge):
    from snr.bridge import BridgeAbort

    a = _posture(trainer, 0.9134)
    a[6] += 0.25                                           # a +0.25 hip residual at neutral routes to ~575
    c = bridge.desired_counts(a)
    assert c["FLHL"] > 565
    out = bridge.to_t(c, stage="table", limit=False)
    assert out.sent_counts["FLHL"] == 560.0 and out.clamped and out.clamped[0][0] == "FLHL"
    out2 = bridge.to_t(c, stage="floor", limit=False)      # 575 is inside 337-594 on the floor
    assert out2.sent_counts["FLHL"] == pytest.approx(c["FLHL"])
    a[6] += 0.5
    with pytest.raises(BridgeAbort, match="floor envelope"):
        bridge.to_t(bridge.desired_counts(a), stage="floor", limit=False)
    a = _posture(trainer, 0.80)
    a[6] -= 0.8                                            # below 337
    with pytest.raises(BridgeAbort, match="floor envelope"):
        bridge.to_t(bridge.desired_counts(a), stage="floor", limit=False)


def test_change_limit(trainer):
    from snr.bridge import Bridge
    from snr.kin import Kin

    b = Bridge(Kin(trainer[1]), S.STROKES, max_step_counts=10.0)
    hi = b.desired_counts(_posture(trainer, 0.9134))
    lo = b.desired_counts(_posture(trainer, 0.80))
    b.reset_limit(hi)
    o1 = b.to_t(lo, stage="table")
    assert o1.sent_counts["FLHL"] == pytest.approx(hi["FLHL"] - 10.0) and o1.limited
    o2 = b.to_t(lo, stage="table")
    assert o2.sent_counts["FLHL"] == pytest.approx(hi["FLHL"] - 20.0)
    raw = b.to_t(lo, stage="table", limit=False)           # C1's raw loaded step goes past the limit
    assert raw.sent_counts["FLHL"] == pytest.approx(lo["FLHL"])
    shadow = b.to_t(hi, stage="table", commit=False)
    assert shadow.sent_counts["FLHL"] == pytest.approx(lo["FLHL"] + 10.0)
    assert b.last_sent["FLHL"] == pytest.approx(lo["FLHL"])          # shadow does not advance the limit


def test_plant_at_oracle_counts_reads_the_posture_map(trainer):
    """A plant set to the oracle's counts reads the posture map back in the observation, with SIDE applied."""
    import torch
    from snr import layout as L
    from snr.kin import Kin
    from snr.obs import JointState, ObsBuilder

    kin = Kin(trainer[1])
    for h, o in ORACLE.items():
        _, q = trainer[1].stand_action(torch.zeros(1, 18), torch.tensor([h], dtype=torch.float64), deadband=0.25)
        q = [float(x) for x in q[0]]
        row = ObsBuilder(kin, period_s=0.1).build(JointState([o["hip"]] * 6, [o["knee_c"]] * 6), None, h)
        for i in range(6):
            assert row[29 + i] == pytest.approx(0.25 * q[6 + i], abs=2e-4)
            assert row[35 + i] == pytest.approx(0.25 * q[12 + i], abs=2e-4)
        if h == 0.80:   # right knees carry the opposite sign (SIDE)
            assert [math.copysign(1, row[35 + i]) for i in range(6)] == [math.copysign(1, s) for s in L.SIDE]
