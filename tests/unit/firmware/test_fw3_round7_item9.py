"""fw3 round 7, item 9 (HOST_REVIEW_6 M-1, M-5, M-6, M-7; tests only, no behaviour
change): tests for mutants the round-6 suite let survive. Each passes at 62e60739 and
fails on its mutant (X18, M20, X3, X4, M21, X16, Y15, Y19, X32; ids from the reviewers'
mutation/specs). The M-4 lines, T-2 and Y14 are in test_fw3_round6_sdk.py, the Tk
wiring (T-3, M-2) in test_fw3_round7_tk_wiring.py and test_gui_calibration.py, and the
doc pins (mutation D-1) in test_fw3_round7_docs.py. No serial port is opened."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from firmware.gui.calibration_logic import knee_guard_from_joints
from firmware.krabby_mcu import CONNECT_FRAME_TIMEOUT_S, FRONT_FRAME_MAX_AGE_S, KrabbyMCUSDK
from tests.unit.firmware.test_fw3_round6_sdk import (
    DONE,
    MOVE,
    START,
    BootPort,
    Clock,
    _count_ka,
    _feed_at,
    _holds,
    _sdk,
    _start_ka,
    _stop,
    _wait,
)

END_LINE = "CAL FRONT END FLKL curl hall=0 travel=-3"


# --- M-1: a long own run (X18) ------------------------------------------------------------


class TestALongOwnRun:
    def test_a_run_far_longer_than_the_2_s_window_gets_nothing(self):
        # The round-6 test fed its whole run inside the 2 s, so a START that left the
        # window's close time set was never seen.
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()  # C at 1000.0
        _feed_at(sdk, clock, 1000.5, START)
        _feed_at(sdk, clock, 1010.0, MOVE)
        _feed_at(sdk, clock, 1100.0, END_LINE)
        assert sdk.ser.data() == [b"C\n"]
        assert sdk.auto_hold_count == 0
        _stop(sdk)


# --- M-5: the window and the live state ----------------------------------------------------


class TestTheWindowAndTheLiveState:
    @pytest.mark.parametrize("late", [END_LINE.replace("FRONT", "LEFT"), "CAL LEFT PARK FLHL"])
    def test_a_late_follower_line_1_s_after_our_done_gets_nothing(self, late):
        # The DONE keeps the window open 2 s (M20 closed it at once).
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.5, START, DONE)
        _feed_at(sdk, clock, 1001.5, late)
        assert _holds(sdk) == []
        _stop(sdk)

    @pytest.mark.parametrize("line", ["CAL ROBOT ERROR usage", "CAL ROBOT BUSY"])
    def test_an_error_or_busy_before_start_keeps_the_window_2_s_after_it(self, line):
        # C at 1000.0 opens the window to 1002.0; the line at 1001.9 moves it to 1003.9, so
        # the START at 1003.0 is still ours (X3 for ERROR, X4 for BUSY).
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1001.9, line)
        _feed_at(sdk, clock, 1003.0, START)
        assert _holds(sdk) == []
        assert sdk.calibration_live is True
        _stop(sdk)

    def test_a_failed_connect_ends_a_live_run_left_from_before(self):
        # A good connect's own H also ends the live state, which hid M21: here no frame
        # comes, so connect writes nothing and only its own reset can end it.
        clock = Clock(start=0.0)
        sdk = KrabbyMCUSDK(target=Mock())
        sdk._clock = clock
        sdk._sleep = clock.sleep
        sdk._cal_live = True  # a START seen on an earlier connection
        sdk._cal_request = {"started": True, "close_at": None, "closing": False}
        assert sdk.calibration_live is True
        port = BootPort(clock, [(3.0, "--- SYNC ---", None)])
        sdk.target.open.return_value = port
        assert sdk.connect() is False
        assert port.writes == []
        assert sdk.calibration_live is False
        assert getattr(sdk, "_cal_request", None) is None
        _stop(sdk)

    def test_a_lone_unkwn_frame_makes_frames_fresh(self):
        # A board that has not learned its role prints UNKWN frames (X16).
        sdk, clock = _sdk(reader=True)
        sdk.front_frame_monotonic = None
        assert sdk.front_frames_fresh() is False
        sdk.ser.feed("UNKWN; ")
        assert _wait(lambda: sdk.front_frame_monotonic is not None)
        assert sdk.front_frames_fresh() is True
        _stop(sdk)

    def test_running_false_with_a_live_thread_reads_stale(self):
        # close() clears running before the reader thread has ended (Y15).
        sdk, clock = _sdk()  # an AliveThread and a frame stamped now
        assert sdk.front_frames_fresh() is True
        sdk.running = False
        assert sdk.thread.is_alive()
        assert sdk.front_frames_fresh() is False


# --- M-6: the frame-age boundary (Y19) -----------------------------------------------------


class TestTheFrameAgeBoundary:
    def test_frames_fresh_at_0_5_s_and_stale_at_0_71_s(self):
        sdk, clock = _sdk()
        sdk.front_frame_monotonic = clock.now - 0.5
        assert sdk.front_frames_fresh() is True
        sdk.front_frame_monotonic = clock.now - (FRONT_FRAME_MAX_AGE_S + 0.01)
        assert sdk.front_frames_fresh() is False

    def test_a_0_5_s_old_frame_keeps_c_ka_going_and_0_71_s_pauses_it(self):
        sdk, clock = _sdk()
        _start_ka(sdk)
        sdk.front_frame_monotonic = clock.now - 0.5  # the fake clock does not move
        time.sleep(0.15)
        n = len(sdk.ser.writes)
        time.sleep(0.5)
        assert _count_ka(sdk, n) >= 3  # about every 100 ms
        sdk.front_frame_monotonic = clock.now - 0.71
        time.sleep(0.15)
        n = len(sdk.ser.writes)
        time.sleep(0.6)
        assert _count_ka(sdk, n) == 0
        _stop(sdk)


# --- M-7: the knee note names its own hip (X32) ---------------------------------------------


class TestTheKneeNote:
    @pytest.mark.parametrize("knee", ["RRKL", "MLKL", "FRKL", "FLKL"])
    @pytest.mark.parametrize("pwm", [None, -200])  # a T, and an uncurl jog
    def test_the_note_names_the_knees_own_hip(self, knee, pwm):
        hip = knee[:2] + "HL"
        note = knee_guard_from_joints(knee, {hip: SimpleNamespace(pos=0.9)}, pwm)
        assert note is not None, knee
        assert f"its hip {hip} reads" in note and f"Jog {hip} to its curl end" in note
        others = {"RRHL", "MLHL", "FRHL", "FLHL", "RLHL", "MRHL"} - {hip}
        assert not any(o in note for o in others)

    @pytest.mark.parametrize("knee", ["RRKL", "MLKL", "FRKL"])
    def test_another_legs_hip_out_does_not_refuse_this_knee(self, knee):
        # Only FLHL is out: a guard that read FLHL for every knee would refuse these.
        assert knee_guard_from_joints(knee, {"FLHL": SimpleNamespace(pos=0.9)}, -200) is None
