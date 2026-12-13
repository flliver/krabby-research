"""On-board stall calibration (plan D5) through libkrabby_stm_host on the sim clock.

A small Python plant moves each calibrated joint's feedback between hard stops from the
board's applied duty, so the firmware finds the ends itself. Every threshold, window,
timeout and minimum span is read from the library's exported constants, never repeated.

Rewritten from Bruce's send-once tests in test_stm_handlers.py (CALIBRATE with no SET_DUTY
stream, hall-only stall, joint 1 refused):
  calibrate_rejects_joint_one          -> test_pot_calibration_saves_the_true_ends[1],
                                          test_calibrate_rejects_bad_joint_ids
  calibrate_joint_two/three_stall      -> test_pot_calibration_saves_the_true_ends[2, 3]
  calibrated_reflects_persisted_pin... -> test_pot_calibration_saves_the_true_ends (reset)
  set_duty_during_cal_aborts_and_...   -> test_nonzero_duty_aborts_and_keeps_manual_endpoints
  calibrate_never_stall_times_out_...  -> test_phase_timeout_*
  telemetry_position_uses_hall_...     -> test_encoder_calibration_saves_encoder_ends
  flat_pot_does_not_calibrate_a_pot... -> test_minimum_span (flat pot = span 0 case)
  telemetry_joint_position_at_cal...   -> test_pot_calibration_saves_the_true_ends (position)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from firmware.stm import codec, ids

from tests.unit.firmware.stm.dbc_test_utils import dbc_float64
from tests.unit.firmware.stm.stm_host_harness import Board, exported_u32, load_stm_host_lib, placeholder

WATCHDOG_TIMEOUT = 1
FEEDBACK_SOURCE = 1
LOWER_LIMIT = 5
UPPER_LIMIT = 6
CALIBRATION_MIN = 7
CALIBRATION_MAX = 8
TRAVEL_LIMITS = 11
OUTPUT_REVERSED = 12
NORMALIZED_LIMITS = 13

KEEPALIVE_MS = 50  # host zero-duty keep-alive rate during calibration (20 Hz)


@pytest.fixture(scope="module")
def lib():
    return load_stm_host_lib()


@dataclass(frozen=True)
class Consts:
    stall_pot: int
    stall_encoder: int
    window_ms: int
    phase_timeout_ms: int
    drive_power: int
    min_span_pot: int
    min_span_encoder: int
    pot_stuck_threshold: int
    pot_stuck_ms: int


@pytest.fixture(scope="module")
def k(lib) -> Consts:
    return Consts(
        stall_pot=placeholder(lib, "krabby_cal_stall_pot_counts"),
        stall_encoder=placeholder(lib, "krabby_cal_stall_encoder_counts"),
        window_ms=exported_u32(lib, "krabby_cal_stall_window_ms"),
        phase_timeout_ms=exported_u32(lib, "krabby_cal_phase_timeout_ms"),
        drive_power=exported_u32(lib, "krabby_cal_drive_power"),
        min_span_pot=exported_u32(lib, "krabby_cal_min_span_pot_counts"),
        min_span_encoder=exported_u32(lib, "krabby_cal_min_span_encoder_counts"),
        pot_stuck_threshold=placeholder(lib, "krabby_pot_stuck_threshold_counts"),
        pot_stuck_ms=placeholder(lib, "krabby_pot_stuck_time_ms"),
    )


class Plant:
    """One actuator between hard stops lo..hi: feedback moves `rate` counts/ms per unit of
    electrical duty (wired_reversed flips it), on the pot or the encoder."""

    def __init__(
        self,
        board: Board,
        motor: int,
        lo: int,
        hi: int,
        start: int,
        *,
        encoder: bool = False,
        rate: float = 4.0,
        retract_rate: float | None = None,
        wired_reversed: bool = False,
    ) -> None:
        self.board = board
        self.motor = motor
        self.lo = lo
        self.hi = hi
        self.pos = float(start)
        self.encoder = encoder
        self.rate = rate
        self.retract_rate = rate if retract_rate is None else retract_rate
        self.wired_reversed = wired_reversed
        self.frozen = False
        self.write()

    def write(self) -> None:
        value = int(round(self.pos))
        if self.encoder:
            self.board.set_hall(self.motor, value)
        else:
            self.board.set_pot(self.motor, value)

    def step(self) -> None:
        if self.frozen:
            return
        duty = self.board.duty(self.motor)
        if self.wired_reversed:
            duty = -duty
        rate = self.rate if duty >= 0 else self.retract_rate
        self.pos = min(self.hi, max(self.lo, self.pos + rate * duty))
        self.write()


class Run:
    """Clock driver: plants, optional zero-duty keep-alives, and every CONFIG_REPLY collected."""

    def __init__(self, board: Board, plants: list[Plant]) -> None:
        self.board = board
        self.plants = plants
        self.reports: list[dict] = []
        self.last_keepalive = board.now

    def keepalive(self) -> None:
        self.board.set_duty(0.0, 0.0, 0.0)
        self.last_keepalive = self.board.now
        self.collect()

    def collect(self) -> None:
        reply_id = ids.config_reply_can_id(self.board.leg_id)
        for cid, payload in self.board.drain():
            if cid == reply_id:
                self.reports.append(codec.decode_config_reply(self.board.leg_id, payload))

    def ms(self, count: int, *, keepalive: bool = True, until=None) -> None:
        for _ in range(count):
            for plant in self.plants:
                plant.step()
            if keepalive and self.board.now - self.last_keepalive >= KEEPALIVE_MS:
                self.keepalive()
            self.board.tick(1)
            self.collect()
            if until is not None and until():
                return


def calibrating(board: Board, joint: int) -> bool:
    return bool(board.lib.calibration_joint_calibrating(board.leg, joint))


def start_calibration(board: Board, run: Run, joint: int) -> None:
    """Host order: zero keep-alive first (stream live), then CALIBRATE."""
    run.keepalive()
    board.frame(ids.calibrate_can_id(board.leg_id), bytes([joint]))
    run.collect()
    assert calibrating(board, joint)


def finish(board: Board, run: Run, joint: int, k: Consts, *, keepalive: bool = True) -> None:
    run.ms(2 * k.phase_timeout_ms + 10, keepalive=keepalive, until=lambda: not calibrating(board, joint))
    assert not calibrating(board, joint)


def report(joint: int, result: int, span: int) -> dict:
    return {
        "seq": 0,
        "op": ids.CONFIG_OP_SAVE,
        "page": joint,
        "field": CALIBRATION_MIN,
        "result": result,
        "value": span,
    }


def endpoints(board: Board, joint: int) -> tuple[int, int]:
    return board.get(joint, CALIBRATION_MIN), board.get(joint, CALIBRATION_MAX)


def saved_endpoints(board: Board, joint: int) -> tuple[int, int]:
    """Fields 7/8 as stored in the flash page (what a reset loads)."""
    board.reset()
    return endpoints(board, joint)


DEFAULT_ENDPOINTS = (0, 4095)
POT_LO, POT_HI, POT_START = 500, 3300, 1500


# ---------------------------------------------------------------- pot and encoder joints


@pytest.mark.parametrize("joint", [1, 2, 3])
def test_pot_calibration_saves_the_true_ends(lib, k, joint: int) -> None:
    """Joint 1 (yaw, pot-only like the SLA08) is allowed; 2 and 3 as before."""
    board = Board(lib, 2)
    motor = joint - 1
    plant = Plant(board, motor, POT_LO, POT_HI, POT_START)
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, joint)
    run.ms(5)
    assert board.duty(motor) == pytest.approx(k.drive_power / 1000)
    run.ms(k.phase_timeout_ms, until=lambda: board.duty(motor) < 0)
    assert board.duty(motor) == pytest.approx(-k.drive_power / 1000)
    finish(board, run, joint, k)

    assert run.reports == [report(joint, ids.CONFIG_RESULT_OK, POT_HI - POT_LO)]
    assert board.write_count() == writes + 1
    assert board.last_write_hiz()
    assert board.duty(motor) == 0.0
    assert endpoints(board, joint) == (POT_LO, POT_HI)

    telem = board.telemetry()
    assert telem[f"J{joint}_CALIBRATED"] == 1
    assert telem[f"J{joint}_CALIBRATING"] == 0
    for other in {1, 2, 3} - {joint}:
        assert telem[f"J{other}_CALIBRATED"] == 0
        assert math.isnan(dbc_float64(telem[f"J{other}_POSITION"]))
    for pot, expected in ((POT_LO, 0.0), ((POT_LO + POT_HI) // 2, 0.5), (POT_HI, 1.0)):
        board.set_pot(motor, pot)
        assert dbc_float64(board.telemetry()[f"J{joint}_POSITION"]) == pytest.approx(expected)

    assert saved_endpoints(board, joint) == (POT_LO, POT_HI)
    assert lib.calibration_joint_calibrated(board.leg, joint)


def test_encoder_calibration_saves_encoder_ends(lib, k) -> None:
    board = Board(lib, 4)
    board.set_ok(2, FEEDBACK_SOURCE, 1)
    board.set_pot(1, 1500)  # flat pot: ignored on an encoder joint
    plant = Plant(board, 1, -700, 900, 0, encoder=True, rate=2.0)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    assert run.reports == [report(2, ids.CONFIG_RESULT_OK, 1600)]
    assert endpoints(board, 2) == (-700, 900)
    board.set_hall(1, 100)
    assert dbc_float64(board.telemetry()["J2_POSITION"]) == pytest.approx(0.5)
    assert saved_endpoints(board, 2) == (-700, 900)


@pytest.mark.parametrize("joint", [0, 4, 255])
def test_calibrate_rejects_bad_joint_ids(lib, joint: int) -> None:
    board = Board(lib, 1)
    board.set_duty(0.0, 0.0, 0.0)
    board.frame(ids.calibrate_can_id(1), bytes([joint]))
    board.tick(5)
    assert not lib.calibration_active(board.leg)
    for motor in range(3):
        assert board.duty(motor) == 0.0


# ---------------------------------------------------------------- stall rule


@pytest.mark.parametrize("encoder", [False, True], ids=["pot", "encoder"])
def test_stall_threshold_and_window(lib, k, encoder: bool) -> None:
    """Moving less than the threshold for the window is a stall; moving the threshold is not."""
    threshold = k.stall_encoder if encoder else k.stall_pot
    rest = 0 if encoder else 2000

    def setup() -> tuple[Board, Run]:
        board = Board(lib, 3)
        if encoder:
            board.set_ok(2, FEEDBACK_SOURCE, 1)
        set_fb(board, rest)
        run = Run(board, [])
        start_calibration(board, run, 2)
        return board, run

    def set_fb(board: Board, value: int) -> None:
        (board.set_hall if encoder else board.set_pot)(1, value)

    def wobble(board: Board, run: Run, amplitude: int, ms: int, start: int) -> None:
        for _ in range(ms):
            set_fb(board, rest + (amplitude if ((board.now - start) // 100) % 2 else 0))
            run.ms(1)

    board, run = setup()
    t0 = board.now
    wobble(board, run, threshold - 1, k.window_ms - 1, t0)
    assert board.duty(1) > 0  # still extending one ms before the window ends
    wobble(board, run, threshold - 1, 1, t0)
    assert board.duty(1) < 0  # stalled exactly at the window: retracting

    board, run = setup()
    t0 = board.now
    wobble(board, run, threshold, 4 * k.window_ms, t0)
    assert board.duty(1) > 0
    assert calibrating(board, 2)


# ---------------------------------------------------------------- D2 supervision


def test_calibrate_needs_a_live_set_duty_stream(lib, k) -> None:
    board = Board(lib, 5)
    cal = ids.calibrate_can_id(5)
    board.frame(cal, bytes([2]))  # boot: no SET_DUTY yet
    board.tick(5)
    assert not calibrating(board, 2)
    assert board.duty(1) == 0.0

    board.set_duty(0.0, 0.0, 0.0)
    board.tick(board.get(0, WATCHDOG_TIMEOUT) * 10 + 1)
    assert board.status()["CMD_TIMEOUT"] == 1
    board.frame(cal, bytes([2]))  # stream dead
    board.tick(5)
    assert not calibrating(board, 2)

    board.set_duty(0.0, 0.0, 0.0)
    board.frame(cal, bytes([2]))
    assert calibrating(board, 2)


def test_keepalives_keep_calibration_alive_and_silence_aborts(lib, k) -> None:
    board = Board(lib, 6)
    timeout = board.get(0, WATCHDOG_TIMEOUT) * 10
    plant = Plant(board, 1, 0, 4000, 1000, rate=0.2)  # crawls: never stalls in this test
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, 2)
    run.ms(8 * timeout)
    assert calibrating(board, 2)  # zero-duty keep-alives refreshed the timeout
    assert board.duty(1) > 0

    last = run.last_keepalive
    run.ms(2 * timeout, keepalive=False, until=lambda: not calibrating(board, 2))
    assert board.now - last == timeout
    assert board.duty(1) == 0.0
    assert board.status()["CMD_TIMEOUT"] == 1
    assert run.reports == []
    assert board.write_count() == writes
    assert endpoints(board, 2) == DEFAULT_ENDPOINTS


@pytest.mark.parametrize("duty", [(0.0, 0.3, 0.0), (0.2, 0.0, 0.0), (0.0, 0.0, -0.4)])
def test_nonzero_duty_aborts_and_keeps_manual_endpoints(lib, k, duty) -> None:
    """Any nonzero duty in this leg's slice aborts; Denny's manual endpoints (SET 7/8 + SAVE)
    survive. The calibrating joint's duty in that frame is dropped; others apply."""
    board = Board(lib, 1)
    board.set_ok(2, CALIBRATION_MIN, 700)
    board.set_ok(2, CALIBRATION_MAX, 3000)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    writes = board.write_count()
    board.set_pot(0, 2000)
    board.set_pot(2, 2000)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, rate=1.0)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    run.ms(300)
    assert calibrating(board, 2)

    board.set_duty(*duty)
    assert not calibrating(board, 2)
    assert board.duty(1) == 0.0
    for motor in (0, 2):
        assert board.duty(motor) == pytest.approx(duty[motor])
    run.ms(k.window_ms * 2)
    assert run.reports == []
    assert board.write_count() == writes
    assert endpoints(board, 2) == (700, 3000)
    assert saved_endpoints(board, 2) == (700, 3000)


# ---------------------------------------------------------------- travel limits


LIMIT_CASES = {
    "native": ([(LOWER_LIMIT, 1500), (UPPER_LIMIT, 2500), (TRAVEL_LIMITS, 1)], False),
    "normalized": (
        [
            (CALIBRATION_MIN, 1000),
            (CALIBRATION_MAX, 3000),
            (UPPER_LIMIT, 49152),
            (LOWER_LIMIT, 16384),
            (NORMALIZED_LIMITS, 1),
            (TRAVEL_LIMITS, 1),
        ],
        False,
    ),
    "native_reversed": (
        [(LOWER_LIMIT, 1500), (UPPER_LIMIT, 2500), (OUTPUT_REVERSED, 1), (TRAVEL_LIMITS, 1)],
        True,
    ),
}


@pytest.mark.parametrize("case", sorted(LIMIT_CASES))
def test_limits_on_still_drive_to_and_save_the_true_ends(lib, k, case: str) -> None:
    writes_cfg, wired_reversed = LIMIT_CASES[case]
    board = Board(lib, 3)
    for field, value in writes_cfg:
        board.set_ok(2, field, value)
    plant = Plant(board, 1, POT_LO, POT_HI, 2000, wired_reversed=wired_reversed)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    assert run.reports == [report(2, ids.CONFIG_RESULT_OK, POT_HI - POT_LO)]
    assert endpoints(board, 2) == (POT_LO, POT_HI)
    assert saved_endpoints(board, 2) == (POT_LO, POT_HI)


# ---------------------------------------------------------------- SAVE rule and span


@pytest.mark.parametrize("held", [(0.0, 0.0, 0.3), (0.0, 0.3, 0.0), (-0.2, 0.0, 0.0)])
def test_calibrate_refused_while_a_duty_is_commanded(lib, k, held) -> None:
    """CALIBRATE never starts while any command in this leg's SET_DUTY slice is nonzero (the
    calibrating joint's or another's): a nonzero duty would abort it anyway (D5). Nothing
    starts, nothing is reported, the held drive is untouched. Once the slice is all zero the
    same CALIBRATE runs. (So the end-of-calibration SAVE can no longer meet an applied duty;
    a CONFIG SAVE while driving still gets BUSY_ARMED, test_stm_config.py.)"""
    board = Board(lib, 2)
    board.set_ok(0, WATCHDOG_TIMEOUT, 255)
    board.set_pot(2, 2000)  # joint 3 rests well above the stuck threshold
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, rate=20.0)
    run = Run(board, [plant])
    board.set_duty(*held)
    board.frame(ids.calibrate_can_id(2), bytes([2]))
    run.collect()
    assert not calibrating(board, 2)
    for motor in range(3):
        assert board.duty(motor) == pytest.approx(held[motor])
    board.tick(k.window_ms)
    run.collect()
    assert not calibrating(board, 2)
    assert run.reports == []

    start_calibration(board, run, 2)  # zero keep-alive, then CALIBRATE
    finish(board, run, 2, k)
    assert run.reports == [report(2, ids.CONFIG_RESULT_OK, POT_HI - POT_LO)]
    assert saved_endpoints(board, 2) == (POT_LO, POT_HI)


@pytest.mark.parametrize("encoder", [False, True], ids=["pot", "encoder"])
@pytest.mark.parametrize("short", [1, 0], ids=["below", "at"])
def test_minimum_span(lib, k, encoder: bool, short: int) -> None:
    min_span = k.min_span_encoder if encoder else k.min_span_pot
    lo = 0 if encoder else 1000
    hi = lo + min_span - short
    board = Board(lib, 5)
    if encoder:
        board.set_ok(2, FEEDBACK_SOURCE, 1)
    plant = Plant(board, 1, lo, hi, (lo + hi) // 2, encoder=encoder, rate=1.0)
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    if short:
        assert run.reports == [report(2, ids.CONFIG_RESULT_RANGE_MODE, hi - lo)]
        assert board.write_count() == writes
        assert endpoints(board, 2) == DEFAULT_ENDPOINTS
        assert not lib.calibration_joint_calibrated(board.leg, 2)
    else:
        assert run.reports == [report(2, ids.CONFIG_RESULT_OK, hi - lo)]
        assert endpoints(board, 2) == (lo, hi)


def test_flat_pot_fails_the_span_check(lib, k) -> None:
    board = Board(lib, 4)
    board.set_pot(1, 1500)
    run = Run(board, [])
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    assert run.reports == [report(2, ids.CONFIG_RESULT_RANGE_MODE, 0)]
    assert endpoints(board, 2) == DEFAULT_ENDPOINTS
    assert math.isnan(dbc_float64(board.telemetry()["J2_POSITION"]))


def test_wrong_polarity_reports_a_negative_span(lib, k) -> None:
    """Positive duty must increase feedback (D4). Wired reversed without output_reversed:
    the extend stop reads low, the span is negative, nothing is written."""
    board = Board(lib, 6)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, wired_reversed=True)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    assert run.reports == [report(2, ids.CONFIG_RESULT_RANGE_MODE, POT_LO - POT_HI)]
    assert endpoints(board, 2) == DEFAULT_ENDPOINTS


# ---------------------------------------------------------------- phase timeout


def test_phase_timeout_aborts_an_extend_that_never_stalls(lib, k) -> None:
    board = Board(lib, 1)
    plant = Plant(board, 1, 0, 4000, 1000, rate=0.1)  # crawls past the stall threshold
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, 2)
    t0 = board.now
    run.ms(k.phase_timeout_ms - 1)
    assert calibrating(board, 2)
    assert board.duty(1) > 0
    run.ms(2)
    assert not calibrating(board, 2)
    assert board.now - t0 <= k.phase_timeout_ms + 1
    assert board.duty(1) == 0.0
    assert run.reports == []
    assert board.write_count() == writes


def test_phase_timeout_is_per_phase(lib, k) -> None:
    """Extend stalls quickly; the retract crawls and gets its own full phase timeout."""
    board = Board(lib, 1)
    plant = Plant(board, 1, 0, 3000, 2000, rate=8.0, retract_rate=0.1)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    t0 = board.now
    run.ms(k.phase_timeout_ms, until=lambda: board.duty(1) < 0)
    t_retract = board.now
    assert t_retract - t0 > 2  # so a whole-calibration timer would end before the checks below
    run.ms(k.phase_timeout_ms - 3)
    assert calibrating(board, 2)
    assert board.now > t0 + k.phase_timeout_ms
    run.ms(3)
    assert not calibrating(board, 2)
    assert board.duty(1) == 0.0
    assert run.reports == []


# ---------------------------------------------------------------- inhibits and fault stop


def test_invalid_sensor_inhibits_and_aborts_calibration(lib, k) -> None:
    board = Board(lib, 2)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, rate=1.0)
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, 2)
    run.ms(200)
    assert board.duty(1) > 0
    plant.frozen = True
    board.set_pot(1, 4095)
    run.ms(1)
    assert board.duty(1) == 0.0
    assert not calibrating(board, 2)
    run.ms(k.window_ms * 2)
    assert run.reports == []
    assert board.write_count() == writes


def test_board_sensor_error_aborts_calibration(lib, k) -> None:
    board = Board(lib, 2)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, rate=1.0)
    run = Run(board, [plant])
    writes = board.write_count()
    start_calibration(board, run, 2)
    run.ms(200)
    assert board.duty(1) > 0
    board.set_board_errors(exported_u32(lib, "krabby_board_error_sensor"))
    run.ms(1)
    assert board.duty(1) == 0.0
    assert not calibrating(board, 2)
    board.set_board_errors(0)
    run.ms(k.window_ms * 2)
    assert run.reports == []
    assert board.write_count() == writes


def test_driver_fault_during_calibration_latches_despite_keepalives(lib, k) -> None:
    """The fault stop holds: a zero keep-alive in the same tick does not clear the fault, and
    the latch stays set (driver asleep) under the keep-alive stream that follows."""
    board = Board(lib, 3)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START, rate=1.0)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    run.ms(200)
    board.set_fault(1, True)
    run.keepalive()  # RX before calibration_tick and safety_tick in the same app_tick
    assert board.status()["FAULT_LATCHED"] == 1
    assert not calibrating(board, 2)
    assert board.duty(1) == 0.0
    run.ms(k.window_ms * 2)
    assert run.reports == []
    status = board.status()
    assert status["FAULT_LATCHED"] == 1 and status["J2_DRIVER_FAULT"] == 1
    assert board.duty(1) == 0.0 and not board.brake(1)


def test_manual_endpoints_still_work_after_calibration(lib, k) -> None:
    board = Board(lib, 4)
    plant = Plant(board, 1, POT_LO, POT_HI, POT_START)
    run = Run(board, [plant])
    start_calibration(board, run, 2)
    finish(board, run, 2, k)
    assert endpoints(board, 2) == (POT_LO, POT_HI)
    board.set_ok(2, CALIBRATION_MIN, 600)
    board.set_ok(2, CALIBRATION_MAX, 3200)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    assert saved_endpoints(board, 2) == (600, 3200)
