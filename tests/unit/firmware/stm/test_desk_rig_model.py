"""The desk rig's joint model: duty gives speed past a deadband, between two hard ends."""

from __future__ import annotations

import pytest

from firmware.sim.desk_rig import JointModel, JointModelParams, LAYOUTS
from firmware.stm import ids


def test_speed_follows_duty_past_the_deadband() -> None:
    model = JointModel()
    p = model.params
    assert model.speed(0.0) == 0.0
    assert model.speed(p.deadband) == 0.0
    assert model.speed(-p.deadband) == 0.0
    assert model.speed(1.0) == pytest.approx(p.vmax_stroke_s)
    assert model.speed(-1.0) == pytest.approx(-p.vmax_stroke_s)
    assert model.speed(0.5) == pytest.approx(p.vmax_stroke_s * 0.45 / 0.95)
    assert model.speed(2.0) == pytest.approx(p.vmax_stroke_s)  # never past full speed


def test_pot_and_hall_follow_position() -> None:
    model = JointModel(x=0.5)
    pot0, hall0 = model.pot, model.hall
    model.step(1.0, 0.4)  # +0.1 stroke
    assert model.x == pytest.approx(0.6)
    assert model.pot - pot0 == pytest.approx(0.1 * model.params.pot_span, abs=1)
    assert model.hall - hall0 == pytest.approx(0.1 * model.params.counts_per_stroke, abs=1)
    model.step(-1.0, 0.4)
    assert model.x == pytest.approx(0.5)


def test_ends_clamp_and_stall_current() -> None:
    model = JointModel(x=0.95)
    model.step(0.5, 0.01)
    assert not model.stalled
    assert model.current_ma == model.params.idle_ma + model.params.ma_per_duty * 0.5
    model.step(1.0, 1.0)
    assert model.x == 1.0
    assert model.stalled and model.current_ma == model.params.stall_ma
    model.step(-1.0, 0.01)  # backing off the end is free running again
    assert not model.stalled and model.x < 1.0
    model.step(0.0, 0.1)
    assert model.current_ma == 0


def test_the_pot_never_reads_zero_so_the_stuck_pot_rule_stays_quiet() -> None:
    model = JointModel(x=0.0)
    assert model.pot == model.params.pot_low > 0
    model.x = 1.0
    assert model.pot <= 4095


def test_losing_the_encoder_zero_restarts_the_hall_count_where_the_joint_is() -> None:
    model = JointModel(x=0.7)
    assert model.hall > 0
    model.lose_encoder_zero()
    assert model.hall == 0
    model.step(-1.0, 0.4)
    assert model.hall < 0


def test_layouts_match_decision_8_and_the_robot_bus_map() -> None:
    assert LAYOUTS["six"].buses == (("vcan0", (1, 2, 3, 4, 5, 6)),)
    assert LAYOUTS["bench"].buses == (("can0", (1,)), ("can1", (2,)))
    robot = LAYOUTS["robot"]
    for leg in ids.LEG_IDS:
        assert robot.bus_of(leg) == ids.LEG_BUS_BY_ID[leg]
    assert LAYOUTS["six"].on_interface("vcan0").buses[0][0] == "vcan0"
    with pytest.raises(ValueError):
        LAYOUTS["robot"].on_interface("vcan0")


def test_params_are_one_replaceable_dataclass() -> None:
    model = JointModel(JointModelParams(counts_per_stroke=778), x=1.0)
    assert model.hall == 778
