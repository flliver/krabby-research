"""fw3 round 6 (HOST_REVIEW_5.md), SDK items: 1 (resync after a torn write), 2 (an
unrequested calibration, the live run, the stale label), 3 (the keep-alive gated on a
live reader and fresh FRONT frames; connect() lets a reset FRONT boot), 7 (an ERROR
during a run is not its end), 9 (the console never blocks the reader) and 10 (stale
write errors). No serial port is opened: every port here is a fake."""

import logging
import queue
import sys
import threading
import time
from unittest.mock import Mock

import pytest
import serial

from firmware import krabby_mcu
from firmware.krabby_mcu import (
    AUTO_HOLD_REARM_S,
    CAL_REQUEST_GRACE_S,
    CONNECT_FRAME_TIMEOUT_S,
    FRONT_FRAME_MAX_AGE_S,
    KrabbyMCUSDK,
    RESYNC_PAUSE_S,
    cal_status_line,
    calibration_run_end,
)
from tests.unit.firmware.fw3_sdk_fakes import AliveThread

FRAME = "FRONT; "
ALL_WDOG = (
    "WDOG FRONT on timeout_ms=750 state=idle cal=on fw=x pins=REV3",
    "WDOG LEFT on timeout_ms=750 state=idle cal=on fw=x pins=REV3",
    "WDOG RIGHT on timeout_ms=750 state=idle cal=on fw=x pins=REV3",
)


class Clock:
    """A monotonic clock under test control; sleep advances it."""

    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        # In steps, so a reader sees each scripted line at its own time.
        left = max(seconds, 0.0)
        while True:
            step = min(left, 0.05)
            self.now += step
            left -= step
            time.sleep(0.001)
            if left <= 0:
                break


class Port:
    """A fake port: scripted replies, every write recorded with the fake time."""

    def __init__(self, clock=None):
        self.clock = clock
        self.is_open = True
        self.writes = []  # (fake time, bytes)
        self.rx = queue.Queue()
        self.mode = None  # None, "raise_after_first_byte", "short"
        self.short_by = 1
        self.returns_none = False

    def write(self, data):
        t = self.clock() if self.clock else time.monotonic()
        if self.mode == "raise_after_first_byte":
            self.mode = None
            self.writes.append((t, bytes(data[:1])))
            raise serial.SerialTimeoutException("Write timeout")
        if self.mode == "short":
            self.mode = None
            taken = len(data) - self.short_by
            self.writes.append((t, bytes(data[:taken])))
            return taken
        self.writes.append((t, bytes(data)))
        return None if self.returns_none else len(data)

    def flush(self):
        pass

    def readline(self):
        try:
            return self.rx.get(timeout=0.02)
        except queue.Empty:
            return b""

    def cancel_read(self):
        pass

    def close(self):
        self.is_open = False

    def feed(self, *lines):
        for line in lines:
            self.rx.put(line.encode() + b"\n")

    def data(self):
        return [d for _t, d in self.writes]


def _sdk(clock=None, reader=False):
    clock = clock or Clock()
    sdk = KrabbyMCUSDK(target=Mock())
    sdk.ser = Port(clock)
    sdk._clock = clock
    sdk._sleep = clock.sleep
    sdk.running = True
    if reader:
        sdk.thread = threading.Thread(target=sdk._reader_loop, daemon=True)
        sdk.thread.start()
    else:
        sdk.thread = AliveThread()
    sdk.front_frame_monotonic = clock.now
    return sdk, clock


def _stop(sdk):
    sdk.running = False
    sdk.stop_keepalive()
    if isinstance(sdk.thread, threading.Thread):
        sdk.thread.join(timeout=1.0)


def _wait(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


# --- item 1: a torn write ----------------------------------------------------------------


class TestResyncAfterATornWrite:
    @pytest.mark.parametrize("mode", ["raise_after_first_byte", "short"])
    def test_the_next_hold_writes_exactly_tilde_then_h(self, mode):
        sdk, clock = _sdk()
        sdk.ser.mode = mode
        if mode == "raise_after_first_byte":
            with pytest.raises(serial.SerialTimeoutException):
                sdk.send_command_calibrate(None, "SEEK")
        else:
            sdk.send_command_calibrate(None, "SEEK")
        assert sdk.ser.data()[-1].startswith(b"C")
        sdk.send_command_joints_hold()
        assert sdk.ser.data()[-1] == b"~\nH\n"

    @pytest.mark.parametrize(
        "send",
        [
            lambda s: s.send_command_joints({"FLHL": 0.5}),
            lambda s: s.send_command_jog("FLHL", 100),
            lambda s: s.send_commands_jog({"FLHL": 100}),
            lambda s: s.query_watchdog(timeout=0.01),
            lambda s: s._send_keepalive_unless_quiet(),
        ],
        ids=["T", "J", "B", "C WDOG", "keep-alive"],
    )
    def test_every_kind_of_next_write_starts_with_the_resync(self, send):
        sdk, clock = _sdk()
        sdk.ser.mode = "short"
        sdk.send_command_jog("FLKL", 50)
        send(sdk)
        assert sdk.ser.data()[1].startswith(b"~\n")
        assert sdk.ser.data()[1].count(b"~\n") == 1

    def test_after_one_whole_write_there_is_no_prefix(self):
        sdk, clock = _sdk()
        sdk.ser.mode = "short"
        sdk.send_command_jog("FLKL", 50)
        sdk.send_command_joints_hold()
        sdk.send_command_joints({"FLHL": 0.5})
        assert sdk.ser.data()[1] == b"~\nH\n"
        assert sdk.ser.data()[2] == b"T FLHL 0.500\n"

    def test_a_write_returning_none_counts_as_whole(self):
        sdk, clock = _sdk()
        sdk.ser.returns_none = True
        sdk.send_command_jog("FLKL", 50)
        sdk.send_command_joints_hold()
        assert sdk.ser.data() == [b"JFLKL 50\n", b"H\n"]

    def test_no_prefix_without_a_failed_write(self):
        sdk, clock = _sdk()
        sdk.send_command_joints({"FLHL": 0.5})
        sdk.send_command_joints_hold()
        assert sdk.ser.data() == [b"T FLHL 0.500\n", b"H\n"]

    def test_a_short_jfl_is_followed_by_the_hold_no_sooner_than_150_ms(self):
        sdk, clock = _sdk()
        sdk.ser.mode = "short"
        sdk.ser.short_by = len(b"JFLKL 100\n") - 3  # the port took "JFL"
        sdk.send_command_jog("FLKL", 100)
        torn_at = clock.now
        assert sdk.ser.data() == [b"JFL"]
        clock.now += 0.010  # the hold comes 10 ms later
        sdk.send_command_joints_hold()
        when, data = sdk.ser.writes[-1]
        assert data == b"~\nH\n"
        assert when >= torn_at + RESYNC_PAUSE_S - 1e-9

    def test_the_automatic_hold_writes_exactly_one_resync(self):
        sdk, clock = _sdk()
        sdk._automatic_hold("CAL ROBOT START pwm=128")
        assert sdk.ser.data() == [b"~\nH\n"]
        sdk.ser.mode = "short"
        sdk.send_command_jog("FLKL", 50)
        clock.now += 1.0
        sdk._last_auto_hold_at = None
        sdk._automatic_hold("CAL FRONT MOVE FLKL curl")
        assert sdk.ser.data()[-1] == b"~\nH\n"

    def test_the_keepalive_text_is_unchanged(self):
        sdk, clock = _sdk()
        sdk._send_keepalive_unless_quiet()
        assert sdk.ser.data() == [b"C KA\n"]


# --- item 2: an unrequested calibration -------------------------------------------------

START = "CAL ROBOT START pwm=128 passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR"
MOVE = "CAL FRONT MOVE FLKL curl"
DONE = "CAL ROBOT DONE passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR"


def _feed_at(sdk, clock, t, *lines):
    clock.now = t
    before = sdk.cal_line_count
    sdk.ser.feed(*lines)
    assert _wait(lambda: sdk.cal_line_count >= before + len(lines))
    time.sleep(0.02)  # let _on_cal_line finish its write


def _holds(sdk):
    return [d for d in sdk.ser.data() if d.endswith(b"H\n")]


class TestUnrequestedCalibration:
    def test_an_unrequested_start_gets_exactly_one_hold(self):
        sdk, clock = _sdk(reader=True)
        _feed_at(sdk, clock, 1000.0, START)
        assert sdk.ser.data() == [b"~\nH\n"]
        assert sdk.auto_hold_count == 1
        assert any("unrequested calibration" in n for n in sdk.recent_notice_lines())
        _stop(sdk)

    def test_a_lone_move_with_its_start_lost_gets_the_hold(self):
        sdk, clock = _sdk(reader=True)
        _feed_at(sdk, clock, 1000.0, MOVE)
        assert sdk.ser.data() == [b"~\nH\n"]
        _stop(sdk)

    def test_the_sdks_own_run_gets_nothing(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.5, START, MOVE, "CAL FRONT END FLKL curl hall=0 travel=-3", DONE)
        assert sdk.ser.data() == [b"C\n"]
        _stop(sdk)

    @pytest.mark.parametrize(
        "line",
        [
            "CAL LEFT PASS_DONE SEEK",
            "CAL LEFT ABORTED H",
            "CAL RIGHT FAIL FLKL x",
            # Round 7, item 9 (M-4): every robot-level and follower result, error and busy
            # line, also with no window open (mutants Y1-Y6 and M4 widened the pattern).
            DONE,
            "CAL ROBOT ABORTED H",
            "CAL ROBOT FAIL LEFT: no link, no SWEEP until every board is linked",
            "CAL ROBOT ERROR usage: C [pwm] [SEEK|SWEEP] [legs]",
            "CAL ROBOT BUSY",
            "CAL LEFT ERROR usage",
            "CAL LEFT BUSY",
            "CAL LEFT FAIL FLKL x",
            "CAL RIGHT ABORTED H",
        ],
    )
    @pytest.mark.parametrize("case", ["1.2 s after our run", "3 s after our run", "never sent a C"])
    def test_result_lines_never_trigger(self, line, case):
        sdk, clock = _sdk(reader=True)
        if case != "never sent a C":
            sdk.send_command_calibrate()
            _feed_at(sdk, clock, 1000.2, START, DONE)
            t = 1000.2 + (1.2 if case.startswith("1.2") else 3.0)
        else:
            t = 1000.0
        _feed_at(sdk, clock, t, line)
        assert _holds(sdk) == []
        _stop(sdk)

    def test_no_start_within_2_s_closes_the_window(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.0 + CAL_REQUEST_GRACE_S + 0.1, START)
        assert _holds(sdk) == [b"~\nH\n"]
        _stop(sdk)

    def test_an_error_or_busy_before_start_closes_it_2_s_later(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.1, "CAL ROBOT BUSY")
        _feed_at(sdk, clock, 1000.1 + CAL_REQUEST_GRACE_S + 0.1, START)
        assert _holds(sdk) == [b"~\nH\n"]
        _stop(sdk)

    def test_a_run_that_keeps_going_is_held_again_after_a_second(self):
        sdk, clock = _sdk(reader=True)
        _feed_at(sdk, clock, 1000.0, START)
        _feed_at(sdk, clock, 1000.5, MOVE)  # 0.5 s later: no second hold
        assert len(_holds(sdk)) == 1
        _feed_at(sdk, clock, 1000.0 + 1.5, MOVE)  # 1.5 s after the first hold
        assert _holds(sdk) == [b"~\nH\n", b"~\nH\n"]
        assert AUTO_HOLD_REARM_S == 1.0
        _stop(sdk)

    def test_the_keepalive_keeps_running(self):
        sdk, clock = _sdk(reader=True)
        for line in ALL_WDOG:
            sdk._record_wdog_line(line)
        assert sdk.start_keepalive(heartbeat_max_age_s=None)
        _feed_at(sdk, clock, 1000.0, START)
        sdk.front_frame_monotonic = clock.now
        assert sdk.keepalive_running
        _stop(sdk)


class TestTheLiveRun:
    def test_a_start_makes_it_live_whoever_sent_the_c(self):
        sdk, clock = _sdk(reader=True)
        sdk.ser.mode = None
        _feed_at(sdk, clock, 1000.0, "CAL ROBOT START pwm=128")  # unrequested: held
        # the automatic H ended it at once (an H aborts any run)
        assert sdk.calibration_live is False
        sdk2, clock2 = _sdk(reader=True)
        sdk2.send_command_calibrate()
        _feed_at(sdk2, clock2, 1000.1, START)
        assert sdk2.calibration_live is True
        _stop(sdk)
        _stop(sdk2)

    @pytest.mark.parametrize("way_out", ["hold", "close", "end line"])
    def test_the_ways_out(self, way_out):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.1, START, MOVE)  # then FRONT resets: no end line
        assert sdk.calibration_live
        if way_out == "hold":
            sdk.send_command_joints_hold()
        elif way_out == "close":
            sdk.close()
        else:
            _feed_at(sdk, clock, 1001.0, DONE)
        assert sdk.calibration_live is False
        _stop(sdk)

    def test_an_error_after_start_does_not_end_it(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.1, START, "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm]")
        assert sdk.calibration_live is True
        _stop(sdk)

    def test_hold_count_rises_with_every_h(self):
        sdk, clock = _sdk()
        sdk.send_command_joints_hold()
        sdk._automatic_hold(START)
        assert sdk.hold_count == 2


class TestStatusLine:
    def test_a_new_runs_line_beats_an_earlier_runs_done(self):
        lines = ["CAL ROBOT DONE passes=SEEK", "CAL ROBOT START pwm=128", MOVE]
        assert cal_status_line(lines) == MOVE

    def test_its_own_end_line_is_shown(self):
        lines = ["CAL ROBOT DONE x", "CAL ROBOT START pwm=128", MOVE, "CAL ROBOT DONE y", "CAL LEFT ABORTED H"]
        assert cal_status_line(lines) == "CAL ROBOT DONE y"

    def test_without_a_start_the_old_rule_stands(self):
        assert cal_status_line(["CAL ROBOT BUSY", "CAL FRONT x"]) == "CAL FRONT x"
        assert cal_status_line(["CAL ROBOT FAIL FRONT: no SENS", "CAL LEFT y"]) == "CAL ROBOT FAIL FRONT: no SENS"


# --- item 7: an ERROR during a run is not its end --------------------------------------


class TestRunEnd:
    USAGE = "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm]"

    def test_an_error_before_start_ends_the_wait(self):
        assert calibration_run_end([self.USAGE]) == self.USAGE

    def test_after_start_only_done_fail_or_aborted(self):
        assert calibration_run_end([START, MOVE, self.USAGE, DONE]) == DONE
        assert calibration_run_end([START, self.USAGE]) is None

    def test_a_new_start_begins_a_new_run(self):
        assert calibration_run_end([DONE, START, MOVE]) is None

    def test_cal_robot_finished_keeps_its_meaning(self):
        assert krabby_mcu.cal_robot_finished(self.USAGE)  # arming_reason still reads it


# --- item 3: the keep-alive and connect() -----------------------------------------------


def _count_ka(sdk, since):
    return sum(1 for t, d in sdk.ser.writes[since:] if d == b"C KA\n")


def _start_ka(sdk):
    for line in ALL_WDOG:
        sdk._record_wdog_line(line)
    assert sdk.start_keepalive(heartbeat_max_age_s=None)


class TestKeepAliveGates:
    def test_a_dead_reader_gives_no_keepalive(self):
        sdk, clock = _sdk()
        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        _start_ka(sdk)
        n = len(sdk.ser.writes)
        sdk.thread = dead
        time.sleep(1.0)
        assert _count_ka(sdk, n + 1) == 0  # the first one was sent at the start
        _stop(sdk)

    def test_stale_frames_pause_it_and_fresh_ones_resume_it(self):
        sdk, clock = _sdk()
        _start_ka(sdk)
        clock.now += FRONT_FRAME_MAX_AGE_S + 0.1  # no frame since
        time.sleep(0.15)
        n = len(sdk.ser.writes)
        time.sleep(1.0)
        assert _count_ka(sdk, n) == 0
        sdk.front_frame_monotonic = clock.now  # a frame arrives
        time.sleep(0.25)
        assert _count_ka(sdk, n) >= 1
        _stop(sdk)

    def test_c_wdog_and_v_wait_while_stale(self):
        sdk, clock = _sdk()
        clock.now += FRONT_FRAME_MAX_AGE_S + 0.1
        assert sdk.query_watchdog(timeout=0.05) == {}
        assert sdk.read_version(timeout=0.05) is None
        assert sdk.ser.writes == []

    def test_a_wall_clock_step_back_cannot_make_old_frames_fresh(self, monkeypatch):
        # Round 7, item 9 (T-2): on the real clock source. No _clock is set, so the
        # reader stamps the frame with the real _now() (a fake clock could not see
        # _real_monotonic = time.time).
        sdk = KrabbyMCUSDK(target=Mock())
        sdk.ser = Port()
        sdk.running = True
        sdk.thread = threading.Thread(target=sdk._reader_loop, daemon=True)
        sdk.thread.start()
        try:
            sdk.ser.feed(FRAME)
            assert _wait(lambda: sdk.front_frame_monotonic is not None)
            assert abs(sdk.front_frame_monotonic - time.monotonic()) < 1.0
            real_time = time.time
            monkeypatch.setattr(krabby_mcu.time, "time", lambda: real_time() - 3600.0)
            assert sdk.front_frames_fresh() is True  # the wall clock does not age it
            real_monotonic = krabby_mcu._real_monotonic
            monkeypatch.setattr(
                krabby_mcu, "_real_monotonic",
                lambda: real_monotonic() + FRONT_FRAME_MAX_AGE_S + 0.1,
            )
            assert sdk.front_frames_fresh() is False  # the monotonic clock does
        finally:
            _stop(sdk)

    def test_the_operators_hold_still_goes_out(self):
        sdk, clock = _sdk()
        clock.now += 30.0
        sdk.send_command_joints_hold()
        assert sdk.ser.data() == [b"H\n"]


class BootPort(Port):
    """A board that boots on the fake clock: lines become readable at their times."""

    def __init__(self, clock, script):
        super().__init__(clock)
        self.script = list(script)  # (time, line, repeat_every or None)

    def readline(self):
        time.sleep(0.001)
        now = self.clock()
        for i, (t, line, every) in enumerate(self.script):
            if now >= t:
                if every:
                    self.script[i] = (t + every, line, every)
                else:
                    self.script.pop(i)
                return line.encode() + b"\n"
        return b""


def _connect(script, timeout=CONNECT_FRAME_TIMEOUT_S + 5):
    clock = Clock(start=0.0)
    sdk = KrabbyMCUSDK(target=Mock())
    sdk._clock = clock
    sdk._sleep = clock.sleep
    port = BootPort(clock, script)
    sdk.target.open.return_value = port
    ok = sdk.connect()
    return sdk, port, ok


class TestConnectLetsFrontBoot:
    def test_no_byte_before_the_first_frame_after_the_boot_wait(self):
        sdk, port, ok = _connect(
            [(3.0, "--- SYNC ---", None), (3.1, "Krabby FRONT boot", None), (8.0, FRAME, 0.05)]
        )
        assert ok is True
        assert port.data() == [b"H\n"]
        assert port.writes[0][0] >= 8.0
        _stop(sdk)

    def test_boot_lines_after_the_wait_do_not_count_as_a_frame(self):
        # A board still electing repeats its "--- SYNC ---" banner, and one that reset
        # during the wait prints its boot lines again: none of that is FRONT running.
        sdk, port, ok = _connect(
            [(3.0, "--- SYNC ---", 0.5), (6.0, "Krabby FRONT boot", None),
             (6.2, "Calibration v2 loaded", None), (9.0, FRAME, 0.05)]
        )
        assert ok is True
        assert port.data() == [b"H\n"]
        assert port.writes[0][0] >= 9.0
        _stop(sdk)

    def test_a_frame_before_the_5_s_does_not_count(self):
        sdk, port, ok = _connect([(1.0, FRAME, None), (6.5, FRAME, 0.05)])
        assert ok is True
        assert port.writes[0][0] >= 6.5
        _stop(sdk)

    def test_no_frame_in_20_s_writes_nothing_and_fails(self):
        sdk, port, ok = _connect([(3.0, "--- SYNC ---", None)])
        assert ok is False
        assert port.writes == []
        assert port.is_open is False
        assert isinstance(sdk.last_error, TimeoutError)
        assert sdk.running is False

    def test_the_bound_covers_the_bootloader_election_and_imu(self):
        assert CONNECT_FRAME_TIMEOUT_S >= 16.0
        assert krabby_mcu.CONNECT_MIN_WAIT_S == 5.0

    def test_the_frame_age_limit_is_in_the_spec_range(self):
        assert 0.5 <= FRONT_FRAME_MAX_AGE_S <= 0.9


# --- item 9: the console never blocks the reader -----------------------------------------


class _BlockingStream:
    def __init__(self):
        self.release = threading.Event()
        self.text = []

    def write(self, s):
        self.release.wait()
        self.text.append(s)

    def flush(self):
        pass


class TestTheConsoleNeverBlocksTheReader:
    def test_fifty_cal_lines_are_recorded_while_stderr_is_blocked(self, monkeypatch):
        blocked = _BlockingStream()
        monkeypatch.setattr(sys, "stderr", blocked)
        root = logging.getLogger()
        console = logging.StreamHandler()  # what basicConfig puts on the root logger
        console.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(console)
        old_level = logging.getLogger("KrabbySDK").level
        logging.getLogger("KrabbySDK").setLevel(logging.INFO)
        try:
            krabby_mcu.install_nonblocking_console()
            sdk, clock = _sdk(reader=True)
            sdk.send_command_calibrate()  # our own run: no automatic hold
            lines = [f"CAL FRONT MOVE FLKL curl {i}" for i in range(50)]
            sdk.ser.feed(*lines)
            assert _wait(lambda: sdk.cal_line_count == 50, timeout=1.0)
            blocked.release.set()
            assert krabby_mcu._CONSOLE.drain(2.0)
            logged = [t for t in "".join(blocked.text).splitlines() if "CAL FRONT MOVE" in t]
            assert logged == [f"[MCU] {line}" for line in lines]
            _stop(sdk)
        finally:
            blocked.release.set()
            krabby_mcu._CONSOLE.drain(2.0)
            for h in list(root.handlers):
                if h is console or getattr(h, "inner", None) is console:
                    root.removeHandler(h)
            logging.getLogger("KrabbySDK").setLevel(old_level)

    def test_raw_rx_goes_through_the_queue(self, monkeypatch):
        blocked = _BlockingStream()
        monkeypatch.setattr(sys, "stderr", blocked)
        monkeypatch.setenv("KRABBY_MCU_RAW_RX", "1")
        try:
            sdk, clock = _sdk(reader=True)
            sdk.send_command_calibrate()
            sdk.ser.feed(*[f"CAL FRONT MOVE FLKL curl {i}" for i in range(20)])
            assert _wait(lambda: sdk.cal_line_count == 20, timeout=1.0)
            blocked.release.set()
            assert krabby_mcu._CONSOLE.drain(2.0)
            assert sum("[serial rx] CAL FRONT MOVE" in t for t in blocked.text) == 20
            _stop(sdk)
        finally:
            blocked.release.set()
            krabby_mcu._CONSOLE.drain(2.0)


class _FakeKernel32:
    def __init__(self, mode=0x1F7):
        self.mode = mode
        self.set_to = None
        self.calls = []

    def GetStdHandle(self, which):
        self.calls.append(("GetStdHandle", which))
        return 7

    def GetConsoleMode(self, handle, ref):
        self.calls.append(("GetConsoleMode", handle))
        ref._obj.value = self.mode
        return 1

    def SetConsoleMode(self, handle, mode):
        self.calls.append(("SetConsoleMode", handle, mode))
        self.set_to = mode
        return 1


class TestQuickEdit:
    # Round 7, item 9 (M-7, Y14): also from a mode with 0x80 clear, where only the code
    # can set it (a SetConsoleMode without ENABLE_EXTENDED_FLAGS leaves QuickEdit's
    # clearing without effect).
    @pytest.mark.parametrize("start", [0x1F7, 0x177])  # QuickEdit on; extended flags on, off
    def test_quick_edit_cleared_and_extended_flags_set(self, start):
        k = _FakeKernel32(mode=start)
        assert krabby_mcu.disable_console_quick_edit(kernel32=k, platform="win32") is True
        assert k.set_to & 0x40 == 0
        assert k.set_to & 0x80 == 0x80
        assert k.set_to == (start & ~0x40) | 0x80
        assert ("GetStdHandle", -10) in k.calls

    def test_the_flag_values_are_the_windows_api_ones(self):
        assert krabby_mcu.ENABLE_QUICK_EDIT_MODE == 0x0040
        assert krabby_mcu.ENABLE_EXTENDED_FLAGS == 0x0080
        assert krabby_mcu.STD_INPUT_HANDLE == -10

    def test_off_win32_nothing_is_called(self):
        k = _FakeKernel32()
        assert krabby_mcu.disable_console_quick_edit(kernel32=k, platform="linux") is False
        assert k.calls == []

    def test_no_console_is_a_no_op(self):
        k = _FakeKernel32()
        k.GetConsoleMode = lambda handle, ref: 0
        assert krabby_mcu.disable_console_quick_edit(kernel32=k, platform="win32") is False
        assert k.set_to is None


# --- item 10: stale errors ---------------------------------------------------------------


class _FailingPort(Port):
    def write(self, data):
        raise OSError("port gone")


class TestStaleErrors:
    def test_a_keepalive_write_failure_clears_when_the_keepalive_restarts(self):
        sdk, clock = _sdk()
        good = sdk.ser
        sdk.ser = _FailingPort(clock)
        _start_ka(sdk)
        assert _wait(lambda: not sdk.keepalive_running)
        assert isinstance(sdk.last_error, OSError)
        sdk.ser = good
        assert sdk.start_keepalive(heartbeat_max_age_s=None)
        assert sdk.last_error is None
        _stop(sdk)

    def test_a_write_failure_clears_on_the_next_whole_write(self):
        sdk, clock = _sdk()
        good = sdk.ser
        sdk.ser = _FailingPort(clock)
        _start_ka(sdk)
        assert _wait(lambda: not sdk.keepalive_running)
        assert sdk.last_error is not None
        sdk.ser = good
        sdk.send_command_joints_hold()
        assert sdk.last_error is None

    def test_a_reader_error_is_not_cleared_by_a_later_write(self):
        sdk, clock = _sdk()

        def broken_readline():
            raise serial.SerialException("device reports readiness to read but returned no data")

        sdk.ser.readline = broken_readline
        sdk.thread = threading.Thread(target=sdk._reader_loop, daemon=True)
        sdk.thread.start()
        sdk.thread.join(timeout=1.0)
        assert isinstance(sdk.last_error, serial.SerialException)
        sdk.ser.readline = lambda: b""
        sdk.send_command_joints_hold()
        assert isinstance(sdk.last_error, serial.SerialException)
