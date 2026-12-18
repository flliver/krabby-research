"""The desk rig's joint model (P2 B2; P3a A9): duty gives speed past a deadband, VREF caps the
current, switch ends cut the motor, mechanical ends hold the current at the VREF limit, and below
a no-load current the joint doesn't move."""

from __future__ import annotations

from dataclasses import replace

import pytest

from firmware.sim.desk_rig import LAYOUTS, PRESETS, JointModel, JointModelParams, vref_mv_from_dac_code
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


def test_free_running_current_follows_duty_under_the_vref_limit() -> None:
    model = JointModel(x=0.5)
    p = model.params
    model.step(0.5, 0.01)  # no VREF given: the firmware's 3000 mV maximum
    assert model.state == "free" and model.current_ma == p.idle_ma + p.ma_per_duty * 0.5
    model.step(1.0, 0.01, vref_mv=300)  # 990 mA limit, under the 2050 mA it would draw
    assert model.state == "free" and model.current_ma == round(300 * p.ma_per_vref_mv)
    model.step(0.0, 0.01, vref_mv=300)
    assert model.state == "idle" and model.current_ma == p.floor_ma


@pytest.mark.parametrize("x, duty", [(1.0, 1.0), (0.0, -1.0)])
def test_a_switch_end_cuts_the_motor(x, duty) -> None:
    model = JointModel(JointModelParams(low_end="switch", high_end="switch", floor_ma=40), x=x)
    model.step(duty, 1.0, vref_mv=1000)
    assert model.x == x, "position holds"
    assert model.state == "switch" and model.current_ma == 40, "current falls to the floor"
    model.step(-duty, 0.1, vref_mv=1000)  # driving away is free running again
    assert model.state == "free" and model.x != x


@pytest.mark.parametrize("x, duty", [(1.0, 1.0), (0.0, -1.0)])
def test_a_mechanical_end_holds_the_current_at_the_vref_limit(x, duty) -> None:
    model = JointModel(JointModelParams(low_end="mechanical", high_end="mechanical"), x=x)
    for vref in (500, 1000):
        model.step(duty, 1.0, vref_mv=vref)
        assert model.x == x
        assert model.state == "mechanical" and model.current_ma == round(vref * model.params.ma_per_vref_mv)


def test_ends_come_from_running_into_them() -> None:
    model = JointModel(JointModelParams(high_end="switch"), x=0.99)
    model.step(1.0, 1.0)
    assert model.x == 1.0 and model.state == "free"  # the step that reached it
    model.step(1.0, 0.02)
    assert model.state == "switch" and model.stalled


def test_below_the_no_load_current_the_joint_does_not_move() -> None:
    params = PRESETS["sla08"]  # 1800 mA no-load
    model = JointModel(params, x=0.5)
    model.step(0.3, 0.4, vref_mv=500)  # 1650 mA limit
    assert model.x == 0.5 and model.state == "below_no_load"
    assert model.current_ma == round(500 * params.ma_per_vref_mv)
    model.step(0.3, 0.4, vref_mv=600)  # 1980 mA
    assert model.x > 0.5 and model.state == "free"


def test_signs_reverse_the_motor_and_each_sensor() -> None:
    plain = JointModel(x=0.5)
    pot0, hall0 = plain.pot, plain.hall
    plain.step(0.5, 0.4)
    assert plain.x > 0.5 and plain.pot > pot0 and plain.hall > hall0
    backwards = JointModel(JointModelParams(drive_sign=-1), x=0.5)
    backwards.step(0.5, 0.4)
    assert backwards.x < 0.5, "+ retracts"
    falling = JointModel(JointModelParams(pot_sign=-1, hall_sign=-1), x=0.5)
    pot0, hall0 = falling.pot, falling.hall
    falling.step(0.5, 0.4)
    assert falling.x > 0.5 and falling.pot < pot0 and falling.hall < hall0, "+ extends, both counts fall"


def test_params_refuse_an_unknown_end_or_sign() -> None:
    with pytest.raises(ValueError):
        JointModelParams(low_end="spring")
    with pytest.raises(ValueError):
        JointModelParams(hall_sign=0)


def test_vref_from_the_dac_code_inverts_the_boards_formula() -> None:
    from firmware.stm.calibration_file import vref_dac_code

    for mv in (100, 500, 1000, 3000):
        assert vref_mv_from_dac_code(vref_dac_code(mv)) == pytest.approx(mv, abs=1.0)


def test_the_pot_never_reads_zero_so_the_stuck_pot_rule_stays_quiet() -> None:
    model = JointModel(x=0.0)
    assert model.pot == model.params.pot_low > 0
    model.x = 1.0
    assert model.pot <= 4095


def test_the_measured_sla08s_pot_reads_0_in_its_dead_zone() -> None:
    """P3a sitting 1: 2 to 594 over the stroke, and 0 over the rod's last 3 mm at the - end."""
    p = PRESETS["sla08"]
    assert (p.pot_low, p.pot_low + p.pot_span, p.pot_zero_below) == (2, 594, 0.015)
    model = JointModel(p, x=0.0)
    assert model.pot == 0, "at the - switch: in the dead zone"
    model.x = 0.014
    assert model.pot == 0
    model.x = 0.016
    assert model.pot == round(2 + 592 * 0.016) > 0
    model.x = 1.0
    assert model.pot == 594
    assert JointModel(replace(p, pot_sign=-1), x=1.0).pot == 0, "the dead zone is at the pot's 0 rail"
    with pytest.raises(ValueError):
        JointModelParams(pot_zero_below=1.0)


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
