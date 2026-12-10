"""fw3 round 8 (HOST_REVIEW_7.md), SDK items: 1 (send_command_joints_hold says whether the H
went out whole, S7-1), 4 (an exception inside connect()'s wait does not leave the automatic
hold off, S7-4), 6 (the automatic hold's notice says whether its H went out, S7-5), and
item 5's SDK cases (M7-1: O3; M7-4 and T7-1: O10, O17, N18; M7-6: O26, N11). No serial port
is opened: every port here is a fake."""

import logging
import threading
import time

import pytest
import serial

from firmware import krabby_mcu
from firmware.krabby_mcu import CONNECT_MIN_WAIT_S, UNREQUESTED_CAL_NOTICE
from tests.unit.firmware.test_fw3_round6_sdk import FRAME, MOVE, START, _holds, _sdk, _stop
from tests.unit.firmware.test_fw3_round7_sdk import (
    _feed_settled,
    _sync_connect,
    sync_sleep,
)

H_ONLY = [b"H\n"]


@pytest.fixture
def stop_after():
    """Stops every SDK handed to it at teardown, also when the test failed: a reader left
    running would keep reading (and, on a copy of the old code, write) after the test."""
    made = []
    yield made.append
    for sdk in made:
        _stop(sdk)


# --- item 1: send_command_joints_hold returns True only for a whole H ---------------------------


class TestTheHoldSaysWhetherItWentOut:
    def test_a_whole_h_returns_true_and_moves_the_epoch(self):
        sdk, clock = _sdk()
        assert sdk.send_command_joints_hold() is True
        assert sdk.ser.data() == H_ONLY
        assert sdk.hold_count == 1

    def test_a_short_h_of_no_bytes_returns_false(self):
        sdk, clock = _sdk()
        sdk.ser.mode = "short"
        sdk.ser.short_by = len(b"H\n")  # the write returns 0, no exception
        assert sdk.send_command_joints_hold() is False
        assert sdk.hold_count == 0

    def test_a_cut_resynced_h_returns_false(self):
        sdk, clock = _sdk()
        sdk._resync_pending = True
        sdk._resync_not_before = 0.0
        sdk.ser.mode = "short"
        sdk.ser.short_by = 2  # "~\n" went, "H\n" did not
        assert sdk.send_command_joints_hold() is False
        assert sdk.ser.data() == [b"~\n"]
        assert sdk.hold_count == 0

    def test_a_closed_port_returns_false(self):
        sdk, clock = _sdk()
        sdk.ser.is_open = False
        assert sdk.send_command_joints_hold() is False
        assert sdk.ser.data() == [] and sdk.hold_count == 0

    def test_a_raising_write_still_raises(self):  # keep
        sdk, clock = _sdk()
        sdk.ser.mode = "raise_after_first_byte"
        with pytest.raises(serial.SerialTimeoutException):
            sdk.send_command_joints_hold()
        assert sdk.hold_count == 0

    def test_cmd_h_is_logged_only_for_a_whole_h(self, caplog):
        sdk, clock = _sdk()
        with caplog.at_level(logging.INFO, logger=krabby_mcu.logger.name):
            sdk.send_command_joints_hold()
            assert [r.getMessage() for r in caplog.records if r.getMessage() == "CMD -> H"]
            caplog.clear()
            sdk.ser.mode = "short"
            sdk.ser.short_by = len(b"H\n")
            sdk.send_command_joints_hold()
        assert not [r for r in caplog.records if r.getMessage() == "CMD -> H"]
        assert [r for r in caplog.records
                if r.levelno == logging.ERROR and "did not go out whole" in r.getMessage()]


# --- item 4: connect() restores the ready flag on every exit ----------------------------------------


def _raising_sleep(when, exc):
    """A _sleep hook that raises ``exc`` on the call ``when(seconds)`` picks; else sync."""

    def make(clock, port):
        inner = sync_sleep(clock, port)

        def sleep(seconds):
            if when(seconds):
                raise exc
            inner(seconds)

        return sleep

    return make


def _a_run_afterwards_draws_the_hold(sdk, port, clock):
    """An unrequested START then MOVE after connect() gave up: the automatic hold goes."""
    t = clock.now
    port.add(t + 0.1, START)
    port.add(t + 0.2, MOVE)
    sync_sleep(clock, port)(0.3)
    deadline = time.monotonic() + 2.0
    while sdk.auto_hold_count < 1 and time.monotonic() < deadline:
        time.sleep(0.001)
    return port.data(), sdk.auto_hold_count


class TestTheReadyFlagOnEveryExit:
    def test_a_keyboard_interrupt_in_the_5_s_pause(self, stop_after):
        sdk, port, clock = _sync_connect(
            [(0.5, FRAME, 0.05)],
            sleep=_raising_sleep(lambda s: s == CONNECT_MIN_WAIT_S, KeyboardInterrupt()),
        )
        stop_after(sdk)
        with pytest.raises(KeyboardInterrupt):
            sdk.connect()
        assert sdk._connect_ready is True
        assert sdk.thread.is_alive() and port.is_open  # unchanged this round
        data, count = _a_run_afterwards_draws_the_hold(sdk, port, clock)
        assert data == [b"~\nH\n"] and count == 1
        _stop(sdk)

    def test_an_exception_in_the_5_s_pause(self, stop_after):
        sdk, port, clock = _sync_connect(
            [(0.5, FRAME, 0.05)],
            sleep=_raising_sleep(lambda s: s == CONNECT_MIN_WAIT_S, RuntimeError("pause")),
        )
        stop_after(sdk)
        assert sdk.connect() is False
        assert sdk._connect_ready is True
        data, count = _a_run_afterwards_draws_the_hold(sdk, port, clock)
        assert data == [b"~\nH\n"] and count == 1
        _stop(sdk)

    def test_an_exception_in_a_later_frame_wait_pause(self, stop_after):
        sdk, port, clock = _sync_connect(
            [],  # no frame: connect() waits in 0.02 s pauses
            sleep=_raising_sleep(lambda s: s == 0.02, RuntimeError("pause")),
        )
        stop_after(sdk)
        assert sdk.connect() is False
        assert sdk._connect_ready is True
        data, count = _a_run_afterwards_draws_the_hold(sdk, port, clock)
        assert data == [b"~\nH\n"] and count == 1
        _stop(sdk)


# --- item 6: the automatic hold's notice ----------------------------------------------------------


def _notices(sdk):
    """(the "H sent" notices, every other unrequested-calibration notice)."""
    lines = [n for n in sdk.recent_notice_lines()
             if n.startswith("ERR HOST unrequested calibration")]
    sent = [n for n in lines if n.startswith(UNREQUESTED_CAL_NOTICE)]
    return sent, [n for n in lines if n not in sent]


class TestTheAutomaticHoldsNotice:
    @pytest.mark.parametrize("fault", ["raise", "short"])
    def test_a_failed_automatic_h_says_so_and_is_retried_after_the_rearm(self, stop_after, fault):
        sdk, clock = _sdk(reader=True)
        stop_after(sdk)
        if fault == "raise":
            sdk.ser.mode = "raise_after_first_byte"
        else:
            sdk.ser.mode = "short"
            sdk.ser.short_by = len(b"~\nH\n")  # a count of 0, no exception
        _feed_settled(sdk, clock, 1000.0, START)
        sent, failed = _notices(sdk)
        failed_notice = f"{krabby_mcu.UNREQUESTED_CAL_FAILED_NOTICE} ({START})"
        assert sent == [] and failed == [failed_notice]
        assert _holds(sdk) == []
        writes = len(sdk.ser.writes)
        _feed_settled(sdk, clock, 1000.5, MOVE)
        assert len(sdk.ser.writes) == writes  # inside AUTO_HOLD_REARM_S: nothing
        _feed_settled(sdk, clock, 1001.05, MOVE)
        assert sdk.ser.data()[-1] == b"~\nH\n"
        sent, failed = _notices(sdk)
        assert sent == [f"{UNREQUESTED_CAL_NOTICE} ({MOVE})"] and len(failed) == 1
        assert sdk.auto_hold_count == 2  # attempts
        _stop(sdk)

    def test_a_whole_automatic_h_records_only_the_sent_notice(self, stop_after):  # keep
        sdk, clock = _sdk(reader=True)
        stop_after(sdk)
        _feed_settled(sdk, clock, 1000.0, START)
        assert sdk.ser.data() == [b"~\nH\n"]
        assert _notices(sdk) == ([f"{UNREQUESTED_CAL_NOTICE} ({START})"], [])
        _stop(sdk)

    def test_a_closed_port_records_the_failed_notice(self):
        sdk, clock = _sdk()
        sdk.ser.is_open = False
        sdk._automatic_hold(START)
        assert sdk.ser.data() == []
        assert _notices(sdk) == ([], [f"{krabby_mcu.UNREQUESTED_CAL_FAILED_NOTICE} ({START})"])
        assert sdk.auto_hold_count == 1

    def test_the_failed_notice_keeps_the_notices_start(self):
        notice = krabby_mcu.UNREQUESTED_CAL_FAILED_NOTICE
        assert notice.startswith("ERR HOST unrequested calibration")
        assert "retried after 1 s" in notice


# --- item 5: the review's SDK cases (tests only) -----------------------------------------------


def test_the_epoch_moves_inside_the_write_lock():  # M7-1: O3
    sdk, clock = _sdk()
    real = sdk._write_lock
    fired = []

    class FireOnExit:
        """Releases the lock, then (once an H is on the wire) sends a stale-epoch jog."""

        def __enter__(self):
            real.acquire()
            return self

        def __exit__(self, *exc):
            real.release()
            if not fired and any(d.endswith(b"H\n") for d in sdk.ser.data()):
                fired.append(1)
                sdk.send_command_jog("FLKL", -200, hold_epoch=0)

    sdk._write_lock = FireOnExit()
    sdk.send_command_joints_hold()
    assert fired == [1]
    assert sdk.ser.data() == H_ONLY


class TestConnectsWaitDeterministically:  # M7-4 and T7-1
    def test_a_line_after_the_pause_before_the_first_frame_draws_nothing(self, stop_after):  # O10
        sdk, port, clock = _sync_connect([(5.3, MOVE, None), (6.0, FRAME, 0.05)])
        stop_after(sdk)
        assert sdk.connect() is True
        assert port.data() == H_ONLY
        assert port.writes[0][0] >= 6.0
        assert sdk.auto_hold_count == 0
        assert sdk._test_cal_returns[0] == 1  # the MOVE was handled inside the wait
        _stop(sdk)

    def test_the_rearm_clock_does_not_start_inside_the_wait(self, stop_after):  # O17
        sdk, port, clock = _sync_connect([(5.3, MOVE, None), (6.0, FRAME, 0.05)])
        stop_after(sdk)
        assert sdk.connect() is True
        t_move = clock.now + 0.05
        assert t_move - 5.3 < 1.0  # inside AUTO_HOLD_REARM_S of the wait-time line
        port.add(t_move, MOVE)
        sync_sleep(clock, port)(0.1)
        assert port.data() == [b"H\n", b"~\nH\n"]
        assert port.writes[1][0] - 5.3 < 1.0
        _stop(sdk)

    def test_the_flag_is_cleared_before_the_reader_starts(self, stop_after, monkeypatch):  # N18
        real_thread = threading.Thread
        handled = threading.Event()
        box = {}

        class GatedThread(real_thread):
            """start() returns only after the reader has handled the first CAL line."""

            def start(self):
                super().start()
                handled.wait(2.0)

        def on_write(sdk, data):
            box.setdefault("first", (sdk._clock(), data))

        sdk, port, clock = _sync_connect([(0.0, MOVE, None), (6.0, FRAME, 0.05)],
                                         on_write=on_write)
        stop_after(sdk)
        orig = sdk._on_cal_line

        def wrapped(line):
            try:
                return orig(line)
            finally:
                handled.set()

        sdk._on_cal_line = wrapped
        monkeypatch.setattr(krabby_mcu.threading, "Thread", GatedThread)
        ok = sdk.connect()
        monkeypatch.undo()
        assert handled.is_set()
        assert ok is True
        assert box["first"][1] == b"H\n"  # no write before connect's H
        assert box["first"][0] >= 6.0
        assert port.data() == H_ONLY
        _stop(sdk)


class TestTheClosingWindowsEdges:  # M7-6
    def test_busy_inside_a_closing_window_does_not_extend_it(self, stop_after):  # O26
        sdk, clock = _sdk(reader=True)
        stop_after(sdk)
        sdk.send_command_calibrate()
        _feed_settled(sdk, clock, 1000.1, START, MOVE)
        clock.now = 1000.2
        sdk.send_command_joints_hold()  # closing until 1002.2
        _feed_settled(sdk, clock, 1001.7, "CAL ROBOT BUSY")
        _feed_settled(sdk, clock, 1002.5, MOVE)
        assert _holds(sdk) == [b"H\n", b"~\nH\n"]
        _stop(sdk)

    def test_an_h_after_the_window_expired_does_not_reopen_it(self, stop_after):  # N11
        sdk, clock = _sdk(reader=True)
        stop_after(sdk)
        sdk.send_command_calibrate()  # open until 1002.0, no START
        clock.now = 1003.0
        sdk.send_command_joints_hold()
        _feed_settled(sdk, clock, 1003.5, MOVE)
        assert _holds(sdk) == [b"H\n", b"~\nH\n"]
        _stop(sdk)
