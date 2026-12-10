"""fw3 round 7 (HOST_REVIEW_6.md), SDK items: 5 (the hold epoch: no jog re-send lands
after an H), 7 (our own H gives the run's in-flight lines a closing window), 10 (no
automatic hold inside connect()'s boot wait) and 11 (the run label shows an ERROR during
a run as a damaged line). No serial port is opened: every port here is a fake."""

import random
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import serial

from firmware import krabby_mcu
from firmware.gui.jog_hold import JogHold
from firmware.krabby_mcu import (
    CAL_REQUEST_GRACE_S,
    DAMAGED_LINE_TEXT,
    KrabbyMCUSDK,
    cal_status_view,
)
from tests.unit.firmware.test_fw3_round6_sdk import (
    DONE,
    FRAME,
    MOVE,
    START,
    BootPort,
    Clock,
    _connect as _connect_r6,
    _feed_at,
    _holds,
    _sdk,
    _stop,
)

ROOT = Path(__file__).resolve().parents[3]
APP_SRC = (ROOT / "firmware" / "gui" / "app.py").read_text(encoding="utf-8")
USAGE = "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm]"
# The real sleep, kept for the reader-side helpers below: the menu tests monkeypatch the
# global time.sleep to step their script, and a reader left running must not step it.
_real_sleep = time.sleep


def _jog_send(sdk):
    """The GUI's _jog_joint as round 7 wires it, without the Tk gates."""

    def send(name, pwm, hold_epoch=None):
        wrote = sdk.send_command_jog(name, pwm, hold_epoch=hold_epoch)
        return None if wrote is False else True

    return send


def _j_after_h(data, joint=b"JFLKL -200"):
    """Nonzero lines of ``joint`` written after the first H."""
    for i, d in enumerate(data):
        if d.endswith(b"H\n"):
            return [x for x in data[i + 1:] if x.startswith(joint)]
    return []


def _count_returns(sdk):
    """A test-side wrapper on ``sdk._on_cal_line`` that counts the calls that returned
    (round 8, item 5, T7-4: ``cal_line_count`` rises before ``_on_cal_line`` runs, so a
    count-based wait can look before the automatic hold has been written)."""
    box = getattr(sdk, "_test_cal_returns", None)
    if box is None:
        box = sdk._test_cal_returns = [0]
        orig = sdk._on_cal_line

        def wrapped(line):
            try:
                return orig(line)
            finally:
                box[0] += 1

        sdk._on_cal_line = wrapped
    return box


def _feed_settled(sdk, clock, t, *lines):
    """``_feed_at`` without the fixed 20 ms: waits (bounded) until ``_on_cal_line`` has
    returned for every line fed, so a hold it writes is already on the wire."""
    box = _count_returns(sdk)
    clock.now = t
    before = box[0]
    sdk.ser.feed(*lines)
    deadline = time.monotonic() + 2.0
    while box[0] < before + len(lines) and time.monotonic() < deadline:
        _real_sleep(0.001)
    assert box[0] >= before + len(lines), "the reader did not handle the lines in 2 s"


class SyncBootPort(BootPort):
    """A board that boots on the fake clock and is read in time order (a serial stream is
    FIFO), whose ``drained()`` says when the reader has handled every line due."""

    def __init__(self, clock, script):
        super().__init__(clock, script)
        self.lock = threading.Lock()
        self.handed = 0  # lines returned by readline
        self.handed_at_last_idle = 0  # ``handed`` at the last empty read

    def readline(self):
        _real_sleep(0.0005)
        with self.lock:
            now = self.clock()
            due = [(t, i) for i, (t, _line, _every) in enumerate(self.script) if t <= now]
            if not due:
                self.handed_at_last_idle = self.handed
                return b""
            t, i = min(due)
            _t, line, every = self.script[i]
            if every:
                self.script[i] = (t + every, line, every)
            else:
                self.script.pop(i)
            self.handed += 1
            return line.encode() + b"\n"

    def drained(self):
        """Nothing due is unread, and the reader came back for more after the last line
        (the reader handles one line before it reads the next)."""
        with self.lock:
            now = self.clock()
            if any(t <= now for t, _line, _every in self.script):
                return False
            return self.handed_at_last_idle == self.handed

    def add(self, t, line, every=None):
        with self.lock:
            self.script.append((t, line, every))


def sync_sleep(clock, port):
    """A sleep for the SDK's ``_sleep`` hook: the fake clock advances in 50 ms steps, and
    after each step the reader handles every line due before the clock moves on."""

    def sleep(seconds):
        left = max(seconds, 0.0)
        while True:
            step = min(left, 0.05)
            clock.now += step
            left -= step
            deadline = time.monotonic() + 2.0
            while not port.drained() and time.monotonic() < deadline:
                _real_sleep(0.0005)
            if left <= 1e-12:
                break

    return sleep


# Every SDK _sync_connect or _connect makes; the autouse fixture below stops them at
# teardown, so a test that fails before its own _stop leaves no reader running into the
# next test (the menu tests patch time.sleep, which such a reader would call).
_SYNC_MADE = []


def _connect(script, **kwargs):
    sdk, port, ok = _connect_r6(script, **kwargs)
    _SYNC_MADE.append(sdk)
    return sdk, port, ok


@pytest.fixture(autouse=True)
def _stop_sync_sdks():
    yield
    while _SYNC_MADE:
        _stop(_SYNC_MADE.pop())


def _sync_connect(script, sleep=None, on_write=None):
    """connect() against a SyncBootPort. ``sleep(clock, port)`` may wrap sync_sleep (it
    returns the hook); ``on_write(sdk, data)`` runs before each write is recorded."""
    clock = Clock(start=0.0)
    sdk = KrabbyMCUSDK(target=Mock())
    _SYNC_MADE.append(sdk)
    sdk._clock = clock
    port = SyncBootPort(clock, script)
    sdk._sleep = (sleep or (lambda c, p: sync_sleep(c, p)))(clock, port)
    if on_write is not None:
        real_write = port.write

        def write(data):
            on_write(sdk, bytes(data))
            return real_write(data)

        port.write = write
    sdk.target.open.return_value = port
    _count_returns(sdk)
    return sdk, port, clock


# --- item 5: the hold epoch ------------------------------------------------------------------


class TestTheHoldEpoch:
    def test_a_hold_between_joghold_and_the_sdk_drops_the_resend(self):
        # (a) P4: JogHold has checked hold_count; the reader's H lands before the SDK call.
        sdk, clock = _sdk()
        send = _jog_send(sdk)
        fire = {"now": False}

        def send_with_a_hold_first(name, pwm, hold_epoch=None):
            if fire["now"]:
                fire["now"] = False
                sdk._automatic_hold(START)
            return send(name, pwm, hold_epoch)

        t = [0.0]
        hold = JogHold(send_with_a_hold_first, clock=lambda: t[0], is_pressed=lambda n: True,
                       hold_count=lambda: sdk.hold_count, frames_fresh=lambda: True)
        assert hold.on_press("FLKL", -200)
        t[0] += 0.1
        fire["now"] = True
        hold.tick()  # the re-send: dropped
        assert sdk.ser.data() == [b"JFLKL -200\n", b"~\nH\n"]
        t[0] += 0.05
        hold.tick()  # the next tick sees the moved hold_count: the hold ends, nothing sent
        hold.on_release("FLKL")
        assert _j_after_h(sdk.ser.data()) == []
        assert hold.active is None

    def test_a_hold_after_send_command_jog_entered_drops_it(self):
        # (b) the H takes the lock first; the J's epoch is checked under the lock.
        sdk, clock = _sdk()
        real = sdk._write_lock

        class FireOnFirstAcquire:
            armed = False

            def __enter__(self):
                if FireOnFirstAcquire.armed:
                    FireOnFirstAcquire.armed = False
                    sdk._automatic_hold(START)
                real.acquire()
                return self

            def __exit__(self, *exc):
                real.release()

        sdk._write_lock = FireOnFirstAcquire()
        FireOnFirstAcquire.armed = True
        assert sdk.send_command_jog("FLKL", -200, hold_epoch=0) is False
        assert sdk.ser.data() == [b"~\nH\n"]

    def test_a_hold_right_after_the_ticks_read_drops_the_resend(self):
        # (c) the tick read the old hold_count, then the H landed: the epoch the hold saw
        # when it began is what goes with the re-send, never a fresh read.
        sdk, clock = _sdk()
        fire = {"now": False}

        def hold_count():
            value = sdk.hold_count
            if fire["now"]:
                fire["now"] = False
                sdk._automatic_hold(START)
            return value

        t = [0.0]
        hold = JogHold(_jog_send(sdk), clock=lambda: t[0], is_pressed=lambda n: True,
                       hold_count=hold_count, frames_fresh=lambda: True)
        assert hold.on_press("FLKL", -200)
        t[0] += 0.1
        fire["now"] = True
        hold.tick()
        assert _j_after_h(sdk.ser.data()) == []

    def test_a_zero_and_a_line_with_no_epoch_always_go(self):
        sdk, clock = _sdk()
        sdk.send_command_joints_hold()
        assert sdk.send_command_jog("FLKL", 0, hold_epoch=0) is True
        assert sdk.send_command_jog("FLKL", -200) is True
        assert sdk.send_command_jog("FLKL", -200, hold_epoch=1) is True
        assert sdk.ser.data() == [b"H\n", b"JFLKL 0\n", b"JFLKL -200\n", b"JFLKL -200\n"]

    def test_a_failed_automatic_h_moves_nothing_and_the_hold_stays(self):
        sdk, clock = _sdk()
        t = [0.0]
        hold = JogHold(_jog_send(sdk), clock=lambda: t[0], is_pressed=lambda n: True,
                       hold_count=lambda: sdk.hold_count, frames_fresh=lambda: True)
        assert hold.on_press("FLKL", -200)
        sdk.ser.mode = "raise_after_first_byte"
        sdk._automatic_hold(START)  # its write raises (swallowed and logged)
        assert sdk.hold_count == 0
        t[0] += 0.1
        hold.tick()
        assert hold.active == ("FLKL", -200)  # no H reached the boards: the hold stays
        assert sdk.ser.data()[-1] == b"~\nJFLKL -200\n"  # the next J resyncs
        hold.on_release("FLKL")
        assert sdk.ser.data()[-1] == b"JFLKL 0\n"

    def test_a_short_h_moves_nothing(self):
        sdk, clock = _sdk()
        sdk.ser.mode = "short"
        sdk.send_command_joints_hold()
        assert sdk.hold_count == 0

    def test_the_operators_h_raising_moves_nothing_and_propagates(self):
        sdk, clock = _sdk()
        sdk.ser.mode = "raise_after_first_byte"
        with pytest.raises(serial.SerialTimeoutException):
            sdk.send_command_joints_hold()
        assert sdk.hold_count == 0
        sdk.send_command_joints_hold()
        assert sdk.hold_count == 1

    def test_the_gui_passes_the_epoch(self):
        assert "wrote = self._mcu.send_command_jog(name, pwm, hold_epoch=hold_epoch)" in APP_SRC
        assert "def _jog_joint(self, name: str, pwm: int, hold_epoch: Optional[int] = None)" in APP_SRC

    def test_real_threads_never_put_a_nonzero_j_after_an_h(self):
        # race_m8.py's gilrelease interleaving: is_pressed drops the GIL like a Tcl call.
        bad = 0
        trials = 100
        for _ in range(trials):
            sdk, clock = _sdk(reader=True)
            sdk._clock = time.monotonic
            sdk.front_frame_monotonic = time.monotonic()

            def pressed(name):
                time.sleep(0)
                return True

            hold = JogHold(_jog_send(sdk), is_pressed=pressed,
                           hold_count=lambda: sdk.hold_count, frames_fresh=lambda: True)
            hold.on_press("FLKL", -200)
            t_resend = time.monotonic() + 0.1
            off = random.uniform(-0.0015, 0.0005)

            def feeder():
                while time.monotonic() < t_resend + off:
                    pass
                sdk.ser.feed(START)

            th = threading.Thread(target=feeder)
            th.start()
            while time.monotonic() < t_resend:
                pass
            hold.tick()
            th.join()
            time.sleep(0.04)
            hold.tick()
            hold.on_release("FLKL")
            if _j_after_h(sdk.ser.data()):
                bad += 1
            _stop(sdk)
        assert bad == 0, f"{bad} of {trials} trials put a nonzero J after the H"


# --- item 7: our own H gives the run's lines a closing window ----------------------------------

END_LEFT = "CAL LEFT END RLKL curl switch"


class TestOurHoldClosesTheWindow:
    def test_a_line_in_flight_after_our_hold_draws_nothing(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate(150)
        _feed_settled(sdk, clock, 1000.1, START, MOVE)
        clock.now = 1000.2
        sdk.send_command_joints_hold()
        assert sdk.calibration_live is False  # the live run ends at the H
        _feed_settled(sdk, clock, 1000.7, END_LEFT)
        assert sdk.ser.data() == [b"C 150\n", b"H\n"]
        assert sdk.auto_hold_count == 0
        assert not any("unrequested" in n for n in sdk.recent_notice_lines())
        _stop(sdk)

    def test_the_same_runs_move_after_the_2_s_draws_the_hold(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_settled(sdk, clock, 1000.1, START, MOVE)
        clock.now = 1000.2
        sdk.send_command_joints_hold()
        _feed_settled(sdk, clock, 1000.7, MOVE)
        assert _holds(sdk) == [b"H\n"]
        _feed_settled(sdk, clock, 1000.2 + 2.1, MOVE)
        assert _holds(sdk) == [b"H\n", b"~\nH\n"]
        _stop(sdk)

    def test_a_start_inside_the_closing_window_does_not_reopen_it(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        sdk.send_command_joints_hold()  # +0 ms
        _feed_settled(sdk, clock, 1000.3, START)
        assert _holds(sdk) == [b"H\n"]
        _feed_settled(sdk, clock, 1000.0 + 2.5, MOVE)
        assert _holds(sdk) == [b"H\n", b"~\nH\n"]
        _stop(sdk)

    def test_start_then_aborted_after_our_hold_draws_nothing(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        sdk.send_command_joints_hold()
        _feed_settled(sdk, clock, 1000.3, START, "CAL ROBOT ABORTED H")
        assert _holds(sdk) == [b"H\n"]
        assert sdk.auto_hold_count == 0
        _stop(sdk)

    def test_a_failed_hold_drops_the_window_at_once(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_settled(sdk, clock, 1000.1, START)
        sdk.ser.mode = "raise_after_first_byte"
        with pytest.raises(serial.SerialTimeoutException):
            sdk.send_command_joints_hold()
        assert sdk.calibration_live is False
        _feed_settled(sdk, clock, 1000.6, MOVE)
        assert sdk.ser.data()[-1] == b"~\nH\n"  # the lost H's retry
        _stop(sdk)

    def test_a_start_one_second_after_our_done_is_another_run(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_settled(sdk, clock, 1000.1, START, DONE)
        _feed_settled(sdk, clock, 1001.1, START)  # no new C
        assert _holds(sdk) == []
        _feed_settled(sdk, clock, 1000.1 + 2.5, MOVE)
        assert _holds(sdk) == [b"~\nH\n"]
        _stop(sdk)

    def test_the_cs_own_window_still_opens_on_its_start(self):
        # A long run: its START opens the window until its end line.
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_settled(sdk, clock, 1000.5, START)
        _feed_settled(sdk, clock, 1010.0, MOVE)
        _feed_settled(sdk, clock, 1100.0, "CAL FRONT END FLKL curl hall=0 travel=-3")
        assert sdk.ser.data() == [b"C\n"]
        _stop(sdk)


# --- item 10: no automatic hold inside connect()'s wait -----------------------------------------


class TestNoAutomaticHoldInsideConnect:
    def test_a_stale_cal_line_first_then_frames_from_6_s(self):
        sdk, port, ok = _connect([(0.1, "CAL LEFT MOVE RLKL curl", None), (6.0, FRAME, 0.05)])
        assert ok is True
        assert port.data() == [b"H\n"]
        assert port.writes[0][0] >= 6.0
        _stop(sdk)

    def test_start_and_move_during_the_wait_with_frames_flowing(self):
        # Round 8, item 5 (T7-1): the port is read in time order and the clock waits for
        # the reader, so START and MOVE are handled during the wait, after the first
        # frame; that is checked at the moment connect's H is written.
        at_h = []

        def on_write(sdk, data):
            if data == b"H\n":
                at_h.append((sdk.cal_line_count, sdk._test_cal_returns[0],
                             sdk.front_frame_monotonic is not None))

        sdk, port, clock = _sync_connect(
            [(0.5, FRAME, 0.05), (2.0, START, None), (2.5, "CAL FRONT MOVE FLKL curl", None)],
            on_write=on_write,
        )
        assert sdk.connect() is True
        assert at_h == [(2, 2, True)]  # both lines handled before connect's H, frames seen
        assert port.data() == [b"H\n"]
        assert port.writes[0][0] >= 5.0
        assert sdk.calibration_live is False
        assert sdk.auto_hold_count == 0
        _stop(sdk)

    def test_a_matching_line_after_connect_gets_the_hold(self):
        sdk, port, ok = _connect([(0.5, FRAME, 0.05)])
        assert ok is True
        port.script.append((sdk._clock() + 0.01, "CAL FRONT MOVE FLKL curl", None))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and b"~\nH\n" not in port.data():
            sdk._clock.now += 0.05
            time.sleep(0.01)
        assert port.data() == [b"H\n", b"~\nH\n"]
        _stop(sdk)


# --- item 11: the label shows an ERROR during a run as a damaged line ---------------------------


class TestTheRunLabel:
    def test_an_error_during_a_live_run_is_a_damaged_line(self):
        text, state = cal_status_view([START, MOVE, USAGE])
        assert state == "running"
        assert "damaged line" in text and USAGE in text
        assert text == DAMAGED_LINE_TEXT + USAGE

    def test_an_error_alone_is_a_failure(self):
        assert cal_status_view([USAGE]) == (USAGE, "fail")

    def test_an_error_then_done_shows_done(self):
        assert cal_status_view([START, USAGE, DONE]) == (DONE, "done")

    def test_cal_status_line_is_unchanged(self):
        assert krabby_mcu.cal_status_line([START, MOVE, USAGE]) == USAGE

    def test_the_gui_label_uses_it(self):
        assert "line, state = cal_status_view(recent())" in APP_SRC
