"""Drive safety in core/ (plan D2, D4, D8) through libkrabby_stm_host on the sim clock.

Bench constants (stuck-pot threshold and time, step-0b DATA) are read from the library's exported
constants, never repeated here.
"""

from __future__ import annotations

import ctypes

import pytest

from firmware.stm import codec, ids

from tests.unit.firmware.stm.stm_host_harness import Board, exported_u32, load_stm_host_lib, placeholder

WATCHDOG_TIMEOUT = 1
TELEMETRY_MS = 2
FEEDBACK_SOURCE = 1
CURRENT_VREF_MV = 4
LOWER_LIMIT = 5
UPPER_LIMIT = 6
CALIBRATION_MIN = 7
CALIBRATION_MAX = 8
SAFE_STATE = 10
TRAVEL_LIMITS = 11
OUTPUT_REVERSED = 12
NORMALIZED_LIMITS = 13

SET_DUTY_PERIOD_MS = 50  # host stream rate (20 Hz), well inside the default timeout
KEEPALIVE_50HZ_MS = 20


@pytest.fixture(scope="module")
def lib():
    return load_stm_host_lib()


@pytest.fixture(scope="module")
def stuck(lib) -> tuple[int, int]:
    return (
        placeholder(lib, "krabby_pot_stuck_threshold_counts"),
        placeholder(lib, "krabby_pot_stuck_time_ms"),
    )


def timeout_ms(board: Board) -> int:
    return board.get(0, WATCHDOG_TIMEOUT) * 10


def stream(board: Board, ms: int, duty: tuple[float, float, float]) -> None:
    """Send SET_DUTY now and every SET_DUTY_PERIOD_MS while the clock runs ms milliseconds."""
    board.set_duty(*duty)
    last = board.now
    for _ in range(ms):
        if board.now - last >= SET_DUTY_PERIOD_MS:
            board.set_duty(*duty)
            last = board.now
        board.tick(1)


def logical_duty(board: Board, motor: int) -> float:
    return float(board.telemetry()[f"J{motor + 1}_DUTY"])


# ---------------------------------------------------------------- D2 command timeout


def test_boot_stays_off_and_hi_z_until_first_set_duty(lib) -> None:
    board = Board(lib, 1)
    board.tick(1000)
    status = board.status()
    assert status["CMD_TIMEOUT"] == 0
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    board.set_duty(0.5, 0.0, 0.0)
    assert board.duty(0) == pytest.approx(0.5)


def test_silence_stops_at_the_timeout_and_next_set_duty_resumes(lib) -> None:
    board = Board(lib, 1)
    board.set_ok(2, SAFE_STATE, 1)  # motor 2 Hi-Z; motors 1 and 3 keep the brake default
    limit = timeout_ms(board)
    board.set_duty(0.5, -0.25, 0.0)
    last_frame = board.now
    board.tick(limit - 1)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.duty(1) == pytest.approx(-0.25)
    assert board.status()["CMD_TIMEOUT"] == 0

    board.tick(1)
    assert board.now - last_frame == limit
    for motor in range(3):
        assert board.duty(motor) == 0.0
    assert board.status()["CMD_TIMEOUT"] == 1
    telemetry = board.telemetry()
    assert telemetry["J1_DUTY"] == 0.0 and telemetry["J2_DUTY"] == 0.0
    assert [board.brake(m) for m in range(3)] == [True, False, True]  # configured safe states

    board.tick(500)
    assert board.duty(0) == 0.0
    assert board.status()["CMD_TIMEOUT"] == 1

    board.set_duty(0.5, -0.25, 0.0)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.duty(1) == pytest.approx(-0.25)
    assert board.status()["CMD_TIMEOUT"] == 0


def test_streaming_set_duty_keeps_driving(lib) -> None:
    board = Board(lib, 2)
    stream(board, 3 * timeout_ms(board), (0.0, 0.7, 0.0))
    assert board.duty(1) == pytest.approx(0.7)
    assert board.status()["CMD_TIMEOUT"] == 0


def test_timeout_follows_the_configured_watchdog(lib) -> None:
    board = Board(lib, 3)
    board.set_ok(0, WATCHDOG_TIMEOUT, 1)
    limit = timeout_ms(board)
    board.set_duty(0.0, 0.0, 0.4)
    board.tick(limit - 1)
    assert board.duty(2) == pytest.approx(0.4)
    board.tick(1)
    assert board.duty(2) == 0.0


def test_truncated_set_duty_does_not_refresh_the_timeout(lib) -> None:
    board = Board(lib, 4)
    limit = timeout_ms(board)
    board.set_duty(0.5, 0.0, 0.0)
    start = board.now
    board.tick(limit - 10)
    _fid, data = codec.encode_set_duty(codec.set_duty_values_from_grid(((0.9, 0.9, 0.9),) * 6))
    board.frame(ids.set_duty_can_id(), data[:-1])
    board.tick(start + limit - board.now)
    assert board.duty(0) == 0.0
    assert board.status()["CMD_TIMEOUT"] == 1


def test_timeout_aborts_a_calibration_drive(lib) -> None:
    board = Board(lib, 5)
    board.set_duty(0.0, 0.0, 0.0)
    board.frame(ids.calibrate_can_id(5), bytes([3]))
    last = board.now
    limit = timeout_ms(board)
    for _ in range(limit - 1):
        board.set_pot(2, 1000 + 2 * (board.now - last))  # keeps moving: no stall ends the phase
        board.tick(1)
    assert board.lib.calibration_joint_calibrating(board.leg, 3)
    assert board.duty(2) > 0.0
    board.tick(1)
    assert not board.lib.calibration_joint_calibrating(board.leg, 3)
    assert board.duty(2) == 0.0
    assert board.status()["CMD_TIMEOUT"] == 1


# ---------------------------------------------------------------- D4 limits and polarity

LIMIT_SETUPS = {
    # name: (config writes on motor page 2, sensor kind, positions below/at-lower/mid/at-upper/above)
    "native_pot": (
        [(UPPER_LIMIT, 3000), (LOWER_LIMIT, 1000)],
        "pot",
        (900, 1000, 2000, 3000, 3100),
    ),
    "normalized_pot": (
        [
            (CALIBRATION_MIN, 1000),
            (CALIBRATION_MAX, 3000),
            (UPPER_LIMIT, 49152),
            (LOWER_LIMIT, 16384),
            (NORMALIZED_LIMITS, 1),
        ],
        "pot",
        # (pot - 1000) * 65535 / 2000: 1500 -> 16383, 2600 -> 52428
        (1400, 1500, 2000, 2600, 2700),
    ),
    "native_encoder": (
        [(FEEDBACK_SOURCE, 1), (LOWER_LIMIT, -500), (UPPER_LIMIT, 500)],
        "hall",
        (-600, -500, 0, 500, 600),
    ),
}


def _limit_board(lib, setup: str, reversed_: int) -> tuple[Board, str, tuple[int, ...]]:
    writes, sensor, positions = LIMIT_SETUPS[setup]
    board = Board(lib, 2)
    for field, value in writes:
        board.set_ok(2, field, value)
    board.set_ok(2, TRAVEL_LIMITS, 1)
    board.set_ok(2, OUTPUT_REVERSED, reversed_)
    board.set_pot(1, 2000)
    return board, sensor, positions


def _place(board: Board, sensor: str, value: int) -> None:
    if sensor == "pot":
        board.set_pot(1, value)
    else:
        board.set_hall(1, value)


@pytest.mark.parametrize("reversed_", [0, 1])
@pytest.mark.parametrize("setup", sorted(LIMIT_SETUPS))
def test_limits_block_and_allow_retreat(lib, setup: str, reversed_: int) -> None:
    board, sensor, (below, at_lower, mid, at_upper, above) = _limit_board(lib, setup, reversed_)
    sign = -1.0 if reversed_ else 1.0
    cases = [
        (below, -0.5, 0.0, (1, 0)),
        (below, 0.5, 0.5, (1, 0)),
        (at_lower, -0.5, 0.0, (1, 0)),
        (at_lower, 0.5, 0.5, (1, 0)),
        (mid, -0.5, -0.5, (0, 0)),
        (mid, 0.5, 0.5, (0, 0)),
        (at_upper, 0.5, 0.0, (0, 1)),
        (at_upper, -0.5, -0.5, (0, 1)),
        (above, 0.5, 0.0, (0, 1)),
        (above, -0.5, -0.5, (0, 1)),
    ]
    for position, command, applied, (lower_flag, upper_flag) in cases:
        _place(board, sensor, position)
        board.set_duty(0.0, command, 0.0)
        # Limits judge the logical command; output_reversed flips only the electrical PH.
        assert logical_duty(board, 1) == pytest.approx(applied), (position, command)
        assert board.duty(1) == pytest.approx(sign * applied), (position, command)
        status = board.status()
        assert (status["J2_LOWER"], status["J2_UPPER"]) == (lower_flag, upper_flag), position
        assert status["J2_INHIBITED"] == (1 if applied == 0.0 else 0)


@pytest.mark.parametrize("reversed_", [0, 1])
def test_limit_reached_while_driving_stops_without_a_new_frame(lib, reversed_: int) -> None:
    board, sensor, (_b, _l, mid, at_upper, _a) = _limit_board(lib, "native_pot", reversed_)
    _place(board, sensor, mid)
    board.set_duty(0.0, 0.5, 0.0)
    board.tick(5)
    assert logical_duty(board, 1) == pytest.approx(0.5)
    _place(board, sensor, at_upper)
    board.tick(1)
    assert board.duty(1) == 0.0
    assert board.status()["J2_UPPER"] == 1


def test_limits_off_ignore_positions(lib) -> None:
    board = Board(lib, 2)
    board.set_ok(2, UPPER_LIMIT, 3000)
    board.set_ok(2, LOWER_LIMIT, 1000)
    for pot in (0, 500, 3500, 4095):
        board.set_pot(1, pot)
        for command in (-0.5, 0.5):
            board.set_duty(0.0, command, 0.0)
            assert board.duty(1) == pytest.approx(command), (pot, command)
        status = board.status()
        assert status["J2_LOWER"] == 0 and status["J2_UPPER"] == 0


# ---------------------------------------------------------------- D4 pot-0 rule


def test_pot_zero_with_limits_on_counts_as_at_lower(lib) -> None:
    board = Board(lib, 3)
    board.set_ok(3, LOWER_LIMIT, -100)  # pot 0 is above this lower limit numerically
    board.set_ok(3, TRAVEL_LIMITS, 1)
    board.set_pot(2, 0)
    board.set_duty(0.0, 0.0, -0.5)
    assert board.duty(2) == 0.0
    board.set_duty(0.0, 0.0, 0.5)
    assert board.duty(2) == pytest.approx(0.5)
    assert board.status()["J3_LOWER"] == 1


def test_pot_railed_with_limits_on_inhibits_both_ways(lib) -> None:
    board = Board(lib, 3)
    board.set_ok(3, TRAVEL_LIMITS, 1)
    board.set_ok(3, UPPER_LIMIT, 1_000_000)
    board.set_pot(2, 4095)
    for command in (-0.5, 0.5):
        board.set_duty(0.0, 0.0, command)
        assert board.duty(2) == 0.0
    assert board.status()["J3_INHIBITED"] == 1


def test_pot_zero_with_limits_off_drives_both_ways(lib) -> None:
    board = Board(lib, 3)
    board.set_pot(2, 0)
    for command in (-0.5, 0.5):
        board.set_duty(0.0, 0.0, command)
        assert board.duty(2) == pytest.approx(command)


# ---------------------------------------------------------------- D4 stuck pot


def _stuck_board(lib, limits_on: bool, pot: int) -> Board:
    board = Board(lib, 4)
    if limits_on:
        board.set_ok(3, TRAVEL_LIMITS, 1)
    board.set_pot(2, pot)
    return board


def _latch(board: Board, stuck_ms: int) -> None:
    """Extend for one tick less than the stuck time, check still driving, then latch on time."""
    stream(board, stuck_ms - 1, (0.0, 0.0, 0.5))
    assert board.duty(2) == pytest.approx(0.5)
    assert board.status()["J3_POT_STUCK"] == 0
    board.tick(1)
    assert board.duty(2) == 0.0
    status = board.status()
    assert status["J3_POT_STUCK"] == 1
    assert status["J3_INHIBITED"] == 1


@pytest.mark.parametrize("limits_on", [False, True])
def test_stuck_pot_latches_and_zero_duty_does_not_clear(lib, stuck, limits_on: bool) -> None:
    threshold, stuck_ms = stuck
    board = _stuck_board(lib, limits_on, threshold)
    _latch(board, stuck_ms)
    stream(board, 3 * SET_DUTY_PERIOD_MS, (0.0, 0.0, 0.0))
    assert board.status()["J3_POT_STUCK"] == 1
    for command in (0.5, -0.5):
        stream(board, SET_DUTY_PERIOD_MS, (0.0, 0.0, command))
        assert board.duty(2) == 0.0
    # Other motors keep driving.
    stream(board, SET_DUTY_PERIOD_MS, (0.3, 0.0, 0.5))
    assert board.duty(0) == pytest.approx(0.3)
    assert board.duty(2) == 0.0


@pytest.mark.parametrize("limits_on", [False, True])
def test_stuck_pot_clears_when_the_pot_rises(lib, stuck, limits_on: bool) -> None:
    threshold, stuck_ms = stuck
    board = _stuck_board(lib, limits_on, threshold)
    _latch(board, stuck_ms)
    board.set_pot(2, threshold + 1)
    stream(board, 2, (0.0, 0.0, 0.5))
    assert board.status()["J3_POT_STUCK"] == 0
    assert board.duty(2) == pytest.approx(0.5)


@pytest.mark.parametrize("limits_on", [False, True])
def test_stuck_pot_clears_on_reset(lib, stuck, limits_on: bool) -> None:
    threshold, stuck_ms = stuck
    board = _stuck_board(lib, limits_on, threshold)
    if limits_on:
        board.set_ok(0, TELEMETRY_MS, 0)
        assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    _latch(board, stuck_ms)
    board.reset()
    assert board.status()["J3_POT_STUCK"] == 0
    board.set_duty(0.0, 0.0, 0.5)
    assert board.duty(2) == pytest.approx(0.5)


@pytest.mark.parametrize("limits_on", [False, True])
def test_stuck_pot_clears_on_config_write(lib, stuck, limits_on: bool) -> None:
    threshold, stuck_ms = stuck
    board = _stuck_board(lib, limits_on, threshold)
    _latch(board, stuck_ms)
    board.set_ok(0, TELEMETRY_MS, 100)
    assert board.status()["J3_POT_STUCK"] == 0
    board.set_duty(0.0, 0.0, 0.5)
    assert board.duty(2) == pytest.approx(0.5)


def test_stuck_pot_needs_extend_and_a_low_pot(lib, stuck) -> None:
    threshold, stuck_ms = stuck
    retract = _stuck_board(lib, False, 0)
    stream(retract, 2 * stuck_ms, (0.0, 0.0, -0.5))
    assert retract.duty(2) == pytest.approx(-0.5)
    assert retract.status()["J3_POT_STUCK"] == 0

    healthy = _stuck_board(lib, False, threshold + 1)
    stream(healthy, 2 * stuck_ms, (0.0, 0.0, 0.5))
    assert healthy.duty(2) == pytest.approx(0.5)
    assert healthy.status()["J3_POT_STUCK"] == 0


def test_stuck_pot_never_applies_to_encoder_motors(lib, stuck) -> None:
    _threshold, stuck_ms = stuck
    board = _stuck_board(lib, False, 0)
    board.set_ok(3, FEEDBACK_SOURCE, 1)
    stream(board, 2 * stuck_ms, (0.0, 0.0, 0.5))
    assert board.duty(2) == pytest.approx(0.5)
    assert board.status()["J3_POT_STUCK"] == 0


def test_stuck_pot_applies_during_calibration(lib, stuck) -> None:
    """The joint moves (hall) but its pot reads 0: the extend phase must not record a stall
    at the pot's 0 (the stall rule defers to D4), so POT_STUCK latches and calibration ends
    without writing anything. Zero-duty keep-alives keep the stream live meanwhile."""
    _threshold, stuck_ms = stuck
    board = Board(lib, 4)
    board.set_pot(1, 0)
    writes = board.write_count()
    board.set_duty(0.0, 0.0, 0.0)
    board.frame(ids.calibrate_can_id(4), bytes([2]))
    assert board.lib.calibration_joint_calibrating(board.leg, 2)
    t0 = board.now
    last = board.now
    while board.lib.calibration_joint_calibrating(board.leg, 2) and board.now - t0 < 2 * stuck_ms:
        if board.now - last >= SET_DUTY_PERIOD_MS:
            board.set_duty(0.0, 0.0, 0.0)
            last = board.now
        board.set_hall(1, board.now)
        board.tick(1)
    assert board.now - t0 >= stuck_ms
    assert board.lib.safety_pot_stuck(board.leg, 1)
    assert not board.lib.calibration_joint_calibrating(board.leg, 2)
    assert board.duty(1) == 0.0
    assert board.status()["J2_POT_STUCK"] == 1
    assert board.write_count() == writes
    assert board.get(2, CALIBRATION_MIN) == 0 and board.get(2, CALIBRATION_MAX) == 4095


# ---------------------------------------------------------------- fault latch


def latch_fault_while_driving(board: Board, motor: int = 0) -> None:
    board.set_duty(0.5, 0.4, 0.0)
    board.set_fault(motor, True)
    board.tick(1)
    assert board.status()["FAULT_LATCHED"] == 1


def test_driver_fault_while_driving_latches_and_no_set_duty_clears(lib) -> None:
    """The latch is sticky: zero-duty slices and keep-alives never clear it, not even once the
    driver stops reporting its fault."""
    board = Board(lib, 5)
    latch_fault_while_driving(board)
    status = board.status()
    assert status["J1_DRIVER_FAULT"] == 1
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    board.set_duty(0.5, 0.4, 0.0)
    assert board.duty(1) == 0.0
    board.set_duty(0.0, 0.0, 0.0)
    status = board.status()
    assert status["FAULT_LATCHED"] == 1
    assert status["J1_DRIVER_FAULT"] == 1  # a zero slice no longer pulses the driver's fault clear
    board.set_fault(0, False)
    stream(board, 1000, (0.0, 0.0, 0.0))
    assert board.status()["FAULT_LATCHED"] == 1
    board.set_duty(0.5, 0.4, 0.0)
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    assert board.status()["FAULT_LATCHED"] == 1


def test_fault_on_an_idle_hi_z_motor_does_not_latch(lib) -> None:
    """An asleep driver's fault does not count (uno-v0.3 qualifies nFAULT on awake drivers), and
    STATUS cannot show it either: the MCU's read_fault is the same qualified read."""
    board = Board(lib, 5)
    board.set_ok(3, SAFE_STATE, 1)  # motor 3 Hi-Z when idle
    board.set_duty(0.5, 0.0, 0.0)
    assert not board.brake(2)
    board.set_fault(2, True)
    board.tick(1)
    status = board.status()
    assert status["FAULT_LATCHED"] == 0
    assert status["J3_DRIVER_FAULT"] == 0
    assert board.duty(0) == pytest.approx(0.5)


def test_fault_before_the_first_set_duty_does_not_latch(lib) -> None:
    """Boot is Hi-Z on every motor (no brake until a SET_DUTY), so nothing is awake."""
    board = Board(lib, 5)
    board.set_fault(0, True)
    board.tick(10)
    assert board.status()["FAULT_LATCHED"] == 0


def test_fault_on_an_idle_motor_held_in_brake_latches_and_stays_asleep(lib) -> None:
    """uno-v0.3 app_service.c:652-656: a zero-duty driver held awake in brake that reports
    nFAULT stops the whole board, not only a commanded motor. Under a 50 Hz zero keep-alive
    stream the faulted driver stays asleep (Hi-Z) and the latch holds."""
    board = Board(lib, 5)
    board.set_duty(0.5, 0.0, 0.0)
    assert board.brake(2)  # default safe state 0 = brake
    board.set_fault(2, True)
    board.tick(1)
    status = board.status()
    assert status["FAULT_LATCHED"] == 1
    assert status["J3_DRIVER_FAULT"] == 1
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    for _ in range(50):  # 1 s of keep-alives at 50 Hz
        board.set_duty(0.0, 0.0, 0.0)
        for _ in range(KEEPALIVE_50HZ_MS):
            board.tick(1)
            for motor in range(3):
                assert board.duty(motor) == 0.0
                assert not board.brake(motor)
    status = board.status()
    assert status["FAULT_LATCHED"] == 1
    assert status["J3_DRIVER_FAULT"] == 1


def config_write_over_can(board: Board, op: str) -> None:
    if op == "set":
        board.set_ok(0, TELEMETRY_MS, 20)
    elif op == "defaults":
        assert board.config_raw(ids.CONFIG_OP_DEFAULTS, ids.CONFIG_PAGE_ALL)["result"] == ids.CONFIG_RESULT_OK
    else:
        assert board.config_raw(ids.CONFIG_OP_LOAD)["result"] == ids.CONFIG_RESULT_OK


def assert_not_driving(board: Board) -> None:
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)


@pytest.mark.parametrize("op", ["set", "defaults", "load"])
def test_config_write_over_can_clears_the_fault_latch(lib, op: str) -> None:
    """Only a config write (or reset) clears the latch. GET and SAVE are not config writes.
    The write clears the latch and leaves every driver asleep (the DRV8262 fault reset), so
    the board is not driving and a still-present nFAULT is not visible. A driver fault that
    persists re-latches on the next drive; once it is gone, CAN drives on its next SET_DUTY."""
    board = Board(lib, 5)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK  # for LOAD
    latch_fault_while_driving(board)
    board.get(0, TELEMETRY_MS)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    assert board.status()["FAULT_LATCHED"] == 1
    config_write_over_can(board, op)  # the driver fault is still present
    status = board.status()
    assert status["FAULT_LATCHED"] == 0
    assert status["J1_DRIVER_FAULT"] == 0  # asleep: not qualified
    assert_not_driving(board)
    board.tick(10)
    assert_not_driving(board)
    assert board.status()["FAULT_LATCHED"] == 0
    board.set_duty(0.5, 0.4, 0.0)  # wakes the faulted driver: the fault re-latches
    board.tick(1)
    status = board.status()
    assert status["FAULT_LATCHED"] == 1 and status["J1_DRIVER_FAULT"] == 1
    assert_not_driving(board)

    board.set_fault(0, False)
    config_write_over_can(board, op)
    assert board.status()["FAULT_LATCHED"] == 0
    board.set_duty(0.5, 0.4, 0.0)
    board.tick(1)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.duty(1) == pytest.approx(0.4)
    assert board.status()["FAULT_LATCHED"] == 0


def test_reset_clears_the_fault_latch(lib) -> None:
    """A reset clears the latch too; a driver fault that persists re-latches on the next drive."""
    board = Board(lib, 5)
    latch_fault_while_driving(board)
    board.reset()
    status = board.status()
    assert status["FAULT_LATCHED"] == 0
    assert status["J1_DRIVER_FAULT"] == 0
    assert_not_driving(board)
    board.set_duty(0.5, 0.0, 0.0)
    board.tick(1)
    assert board.status()["FAULT_LATCHED"] == 1
    assert_not_driving(board)
    board.set_fault(0, False)
    board.reset()
    board.set_duty(0.5, 0.0, 0.0)
    board.tick(1)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.status()["FAULT_LATCHED"] == 0


def test_a_fault_still_present_after_the_clear_relatches(lib) -> None:
    """The clear is not a bypass: a driver that faults again once awake latches again."""
    board = Board(lib, 5)
    latch_fault_while_driving(board)
    board.set_fault(0, False)
    board.set_ok(0, TELEMETRY_MS, 20)
    assert board.status()["FAULT_LATCHED"] == 0
    board.set_duty(0.5, 0.0, 0.0)
    board.set_fault(0, True)
    board.tick(1)
    assert board.status()["FAULT_LATCHED"] == 1
    assert_not_driving(board)


def test_a_fault_pulse_seen_once_is_reported_until_the_config_write(lib) -> None:
    """The board's fault-seen record: a qualified nFAULT that releases before the next read
    still shows as DRIVER_FAULT with the latch, until the config write clears both."""
    board = Board(lib, 5)
    latch_fault_while_driving(board)
    board.set_fault(0, False)
    board.tick(10)
    status = board.status()
    assert status["FAULT_LATCHED"] == 1 and status["J1_DRIVER_FAULT"] == 1
    board.set_ok(0, TELEMETRY_MS, 20)
    status = board.status()
    assert status["FAULT_LATCHED"] == 0 and status["J1_DRIVER_FAULT"] == 0


# ---------------------------------------------------------------- board errors


@pytest.mark.parametrize("flag_name", ["krabby_board_error_sensor", "krabby_board_error_output"])
def test_board_error_stops_every_motor_hi_z(lib, flag_name: str) -> None:
    """uno-v0.3 motor_poll: hw_error or sensor_error disarms with every driver asleep. The
    output error is the board's own (the sim releases it here); the sensor error latches in
    core and needs a config write once the board stops reporting it."""
    flag = exported_u32(lib, flag_name)
    sensor = exported_u32(lib, "krabby_board_error_sensor")
    board = Board(lib, 4)
    board.set_duty(0.5, -0.3, 0.0)
    assert board.brake(2)
    board.set_board_errors(flag)
    board.tick(1)
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    status = board.status()
    assert status["READY"] == 0
    assert status["SENSOR_ERROR"] == (1 if flag & sensor else 0)
    assert status["J1_INHIBITED"] == 1 and status["J2_INHIBITED"] == 1
    board.set_duty(0.5, -0.3, 0.0)
    assert board.duty(0) == 0.0

    board.set_board_errors(0)
    if flag & sensor:
        board.set_duty(0.5, -0.3, 0.0)
        assert board.duty(0) == 0.0
        assert board.status()["SENSOR_ERROR"] == 1
        board.set_ok(0, TELEMETRY_MS, 20)
    board.set_duty(0.5, -0.3, 0.0)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.duty(1) == pytest.approx(-0.3)
    status = board.status()
    assert (status["READY"], status["SENSOR_ERROR"]) == (1, 0)
    assert status["J1_INHIBITED"] == 0


def latch_sensor_error(board: Board) -> None:
    """One board tick of sensor error while driving, then the board recovers."""
    board.set_duty(0.5, -0.3, 0.0)
    board.set_board_errors(exported_u32(board.lib, "krabby_board_error_sensor"))
    board.tick(1)
    board.set_board_errors(0)
    board.tick(1)
    assert_not_driving(board)
    assert board.status()["SENSOR_ERROR"] == 1


def assert_sensor_latched(board: Board) -> None:
    """Held under a 50 Hz stream, nonzero commands included: every motor off and Hi-Z."""
    for _ in range(10):
        board.set_duty(0.5, -0.3, 0.4)
        for _ in range(KEEPALIVE_50HZ_MS):
            board.tick(1)
            assert_not_driving(board)
    status = board.status()
    assert status["SENSOR_ERROR"] == 1 and status["READY"] == 0
    assert status["J1_INHIBITED"] == 1


@pytest.mark.parametrize("op", ["set", "defaults", "load"])
def test_sensor_error_latches_until_a_config_write(lib, op: str) -> None:
    """Sticky like the fault latch (Denny disarms on sensor_error): the latch holds after the board stops reporting
    it; GET and SAVE leave it; SET, DEFAULTS and LOAD clear it (CAN drives on the next frame)."""
    board = Board(lib, 4)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK  # for LOAD
    latch_sensor_error(board)
    assert_sensor_latched(board)
    board.get(0, TELEMETRY_MS)
    board.set_duty(0.0, 0.0, 0.0)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    assert_sensor_latched(board)
    config_write_over_can(board, op)
    status = board.status()
    assert status["SENSOR_ERROR"] == 0 and status["READY"] == 1
    assert_not_driving(board)
    board.set_duty(0.5, -0.3, 0.0)
    board.tick(1)
    assert board.duty(0) == pytest.approx(0.5)
    assert board.duty(1) == pytest.approx(-0.3)


def test_sensor_error_latch_clears_on_reset(lib) -> None:
    board = Board(lib, 4)
    latch_sensor_error(board)
    board.reset()
    assert board.status()["SENSOR_ERROR"] == 0
    board.set_duty(0.5, 0.0, 0.0)
    assert board.duty(0) == pytest.approx(0.5)


def test_sensor_error_still_reported_relatches_after_the_clear(lib) -> None:
    board = Board(lib, 4)
    board.set_board_errors(exported_u32(lib, "krabby_board_error_sensor"))
    board.set_ok(0, TELEMETRY_MS, 20)
    assert board.status()["SENSOR_ERROR"] == 1
    board.set_duty(0.5, 0.0, 0.0)
    assert_not_driving(board)


def test_a_one_tick_sensor_error_latches_with_every_motor_idle(lib) -> None:
    """Boot is Hi-Z (no motor evaluated nonzero): safety_tick still records it."""
    board = Board(lib, 4)
    board.set_board_errors(exported_u32(lib, "krabby_board_error_sensor"))
    board.tick(1)
    board.set_board_errors(0)
    board.tick(10)
    assert board.status()["SENSOR_ERROR"] == 1
    board.set_duty(0.5, 0.0, 0.0)
    assert_not_driving(board)


# ---------------------------------------------------------------- D8 node invalid


@pytest.mark.parametrize("node", [0, 7])
def test_unprovisioned_node_never_drives(lib, node: int) -> None:
    board = Board(lib, node)
    assert board.lib.safety_node_invalid(board.leg)
    assert board.leg.leg_index == ids.LEG_INDEX_UNASSIGNED
    board.set_duty(1.0, -1.0, 1.0, all_legs=True)
    for can_id in range(ids.CAN_ID_CALIBRATE_BASE, ids.CAN_ID_CALIBRATE_BASE + 8):
        board.frame(can_id, bytes([2]))
    board.tick(100)
    for motor in range(3):
        assert board.duty(motor) == 0.0
        assert not board.brake(motor)
    for joint in (1, 2, 3):
        assert not board.lib.calibration_joint_calibrating(board.leg, joint)
    assert board.drain() == []


# ---------------------------------------------------------------- STATUS


def _doc_dac_code(vref_mv: int) -> int:
    # APPLICATION_PROTOCOL.md: round-to-nearest VREF_mV*4096*101/(3300*100).
    return round(vref_mv * 4096 * 101 / (3300 * 100))


def test_status_boot_flags_and_motor_fields(lib) -> None:
    board = Board(lib, 6)
    board.lib.krabby_sim_set_current_ma(board.leg, 1, 1234)
    status = board.status()
    assert status["uptime_ms"] == board.now
    assert (status["READY"], status["NO_CONFIG"], status["CMD_TIMEOUT"]) == (1, 1, 0)
    assert (status["FAULT_LATCHED"], status["SENSOR_ERROR"], status["NODE_INVALID"]) == (0, 0, 0)
    assert status["J2_CURRENT_MA"] == 1234
    vref = board.get(1, CURRENT_VREF_MV)
    for joint in (1, 2, 3):
        assert status[f"J{joint}_DAC_CODE"] == _doc_dac_code(vref)
        assert status[f"J{joint}_ACTIVE"] == 0
    board.set_ok(2, CURRENT_VREF_MV, 1000)
    assert board.status()["J2_DAC_CODE"] == _doc_dac_code(1000)
    board.set_duty(0.0, 0.0, -0.2)
    status = board.status()
    assert status["J3_ACTIVE"] == 1 and status["J1_ACTIVE"] == 0


def test_status_rides_with_telemetry_every_50_ms(lib) -> None:
    board = Board(lib, 6)
    board.drain()
    sent: list[tuple[int, int]] = []
    for _ in range(300):
        board.tick(1)
        sent.extend((board.now, cid) for cid, _payload in board.drain())
    telemetry_times = [t for t, cid in sent if cid == ids.telemetry_can_id(6)]
    status_times = [t for t, cid in sent if cid == ids.status_can_id(6)]
    assert len(telemetry_times) >= 5
    assert status_times == telemetry_times
    assert all(b - a == 50 for a, b in zip(telemetry_times, telemetry_times[1:]))
    order = [cid for _t, cid in sent if cid in (ids.telemetry_can_id(6), ids.status_can_id(6))]
    assert order[0::2] == [ids.status_can_id(6)] * len(status_times)


def test_placeholders_are_exported(lib, stuck) -> None:
    threshold, stuck_ms = stuck
    assert threshold >= 0  # D4: exactly 0 is legal (a pot that holds at 0)
    assert stuck_ms >= 1000  # D4: at least 1 s
    assert ctypes.c_uint32.in_dll(lib, "krabby_pot_stuck_time_ms").value == stuck_ms
