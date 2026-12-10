"""fw3 round 8 (HOST_REVIEW_7.md), JogHold items: 1 (a Hold All whose H came back short owes
its zeros, S7-1), 2 (a failed owed zero does not drop the other owed joints, S7-3), 3 (a press
in the same tick period as an H sends nothing on stale frames, S7-2), and item 5's rig cases
(M7-3 a-c, T7-2).

The module under test is ``firmware.gui.jog_hold`` unless JOG_HOLD_MODULE names another (the
mutation runs import a scratch copy that way). The board-model case runs the real SDK, reader
and keep-alive threads with JogHold wired as firmware/gui/app.py wires it."""

import importlib
import os
import threading
import time

import pytest

jog_hold = importlib.import_module(os.environ.get("JOG_HOLD_MODULE", "firmware.gui.jog_hold"))
JogHold = jog_hold.JogHold

from tests.unit.firmware.test_fw3_round6_jog_hold import Rig  # noqa: E402
from tests.unit.firmware.test_fw3_round7_jog_hold import _Board  # noqa: E402


def _rig():
    r = Rig()
    if JogHold is not r.hold.__class__:
        r.hold = JogHold(r.send, clock=lambda: r.t, is_pressed=lambda n: r.pressed,
                         hold_count=lambda: r.hold_count, frames_fresh=lambda: r.fresh)
    return r


def _short():
    return False  # send_command_joints_hold's answer for an H that did not go out whole


def _boom():
    raise OSError("H write failed")


# --- item 1: a Hold All whose H came back short ------------------------------------------------


class TestAShortHoldAllOwesItsZeros:
    def test_the_held_joint_is_owed_and_paid_twice_on_fresh_frames(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        assert r.hold.hold_all(_short) is False
        assert r.hold.active is None
        assert r.hold.owed_zero_joints == ["FLKL"]
        assert r.lines == []  # nothing until the next call
        r.run(0.05)
        assert r.texts() == ["FLKL 0"]  # the owed zero on the next fresh tick
        r.run(0.15)
        assert r.texts() == ["FLKL 0", "FLKL 0"]  # and its repeat 150 ms later
        assert r.lines[1][0] == pytest.approx(r.lines[0][0] + 0.15, abs=1e-6)
        r.hold.on_release("FLKL")
        r.run(0.5)
        assert len(r.lines) == 2  # the release finds no hold: nothing more

    def test_a_pending_zero_and_the_held_joint_are_both_owed(self):  # case (i)
        r = _rig()
        r.press_hold_run("FLHL", -200, 0.2)
        r.hold.on_release("FLHL")  # FLHL's second zero is pending
        r.t += 0.05
        assert r.hold.on_press("FLKL", -200)  # within 150 ms
        assert r.hold.pending_zero_joints == ["FLHL"]
        assert r.hold.hold_all(_short) is False
        assert r.hold.owed_zero_joints == ["FLHL", "FLKL"]
        assert r.hold.pending_zero_joints == []
        r.lines.clear()
        r.run(0.25)
        assert r.texts().count("FLHL 0") == 2 and r.texts().count("FLKL 0") == 2

    def test_an_owed_and_a_pending_zero_with_nothing_held_are_both_owed(self):  # case (ii)
        r = _rig()
        r.press_hold_run("FLHL", -200, 0.2)
        r.hold.on_release("FLHL")  # FLHL pending
        assert r.hold.on_press("FRKL", -200)
        r.fresh = False
        r.t += 0.05
        r.hold.tick()  # stale: FRKL ends with one zero and is owed; FLHL stays pending
        assert r.hold.active is None
        assert r.hold.owed_zero_joints == ["FRKL"]
        assert r.hold.pending_zero_joints == ["FLHL"]
        assert r.hold.hold_all(_short) is False
        assert r.hold.owed_zero_joints == ["FLHL", "FRKL"]
        assert r.hold.pending_zero_joints == []

    @pytest.mark.parametrize("answer", [None, True])
    def test_a_whole_or_unknown_answer_owes_nothing(self, answer):  # keep
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        assert r.hold.hold_all(lambda: answer) is answer
        assert r.hold.active is None and r.hold.owed_zero_joints == []
        r.run(0.5)
        assert r.lines == []

    def test_none_is_not_a_failure(self):  # keep: the STM adapter's H returns None
        r = _rig()
        assert r.hold.hold_all(lambda: None) is not False

    def test_a_raising_h_still_owes_and_propagates(self):  # keep
        r = _rig()
        r.press_hold_run(seconds=0.25)
        with pytest.raises(OSError):
            r.hold.hold_all(_boom)
        assert r.hold.owed_zero_joints == ["FLKL"]


def test_s7_1_hold_all_whose_h_came_back_short_owes_the_zero():
    """The reviewers' S7-1 rig test, committed: the SDK's short H through JogHold."""
    from unittest.mock import Mock

    from firmware.krabby_mcu import KrabbyMCUSDK

    class ShortPort:
        is_open = True

        def __init__(self):
            self.writes = []

        def write(self, data):
            self.writes.append(bytes(data))
            return 0  # short, no exception

        def flush(self):
            pass

    sdk = KrabbyMCUSDK(target=Mock())
    sdk.ser = ShortPort()
    r = _rig()
    r.hold_count = sdk.hold_count
    r.press_hold_run("FLKL", -200, 0.25)
    r.lines.clear()
    assert r.hold.hold_all(sdk.send_command_joints_hold) is False
    assert sdk.hold_count == 0  # the SDK itself says: no H was written
    r.hold.on_release("FLKL")
    r.run(1.0)
    assert "FLKL 0" in r.texts(), "no H reached the boards and no J FLKL 0 follows"


# --- item 2: a failed owed zero does not drop the other owed joints ---------------------------------


def _two_owed():
    """FLHL released (pending), FLKL pressed, then a Hold All whose H raised: both owed."""
    r = _rig()
    r.press_hold_run("FLHL", -200, 0.2)
    r.hold.on_release("FLHL")
    r.t += 0.05
    assert r.hold.on_press("FLKL", -200)
    with pytest.raises(OSError):
        r.hold.hold_all(_boom)
    assert r.hold.owed_zero_joints == ["FLHL", "FLKL"]
    r.lines.clear()
    return r


def _failing(r, *messages):
    """Make the next len(messages) sends raise OSError(message), in order."""
    orig = r.hold._send
    left = list(messages)

    def send(name, pwm, hold_epoch=None):
        if left:
            raise OSError(left.pop(0))
        return orig(name, pwm, hold_epoch)

    r.hold._send = send


class TestEveryOwedJointIsPaid:
    def test_the_first_zero_raising_still_pays_the_second_and_arms_both_repeats(self):
        r = _two_owed()
        _failing(r, "first")
        r.t += 0.05
        with pytest.raises(OSError, match="first"):
            r.hold.tick()
        assert r.texts() == ["FLKL 0"]  # the second owed joint, in the same call
        assert r.hold.pending_zero_joints == ["FLHL", "FLKL"]
        assert r.hold.owed_zero_joints == []
        r.run(0.15)
        assert r.texts() == ["FLKL 0", "FLHL 0", "FLKL 0"]  # both repeats, 150 ms later

    def test_both_raising_propagates_the_first_and_both_repeats_go(self):
        r = _two_owed()
        _failing(r, "first", "second")
        r.t += 0.05
        with pytest.raises(OSError, match="first"):
            r.hold.tick()
        assert r.lines == []
        assert r.hold.pending_zero_joints == ["FLHL", "FLKL"]
        assert r.hold.owed_zero_joints == []
        r.run(0.15)
        assert r.texts() == ["FLHL 0", "FLKL 0"]


def test_s7_3_a_failed_owed_zero_does_not_drop_the_other_owed_joint():
    """The reviewers' S7-3 rig test, committed."""
    r = _rig()
    r.press_hold_run("FLHL", -200, 0.2)
    r.hold.on_release("FLHL")
    r.t += 0.05
    assert r.hold.on_press("FLKL", -200)
    with pytest.raises(OSError):
        r.hold.hold_all(_boom)
    assert r.hold.owed_zero_joints == ["FLHL", "FLKL"]
    r.lines.clear()
    orig, state = r.hold._send, {"n": 0}

    def send(name, pwm, hold_epoch=None):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("write timeout")
        return orig(name, pwm, hold_epoch)

    r.hold._send = send
    r.t += 0.05
    with pytest.raises(OSError):
        r.hold.tick()
    r.run(1.0)
    assert "FLKL 0" in r.texts(), "FLKL was the joint being held when the H failed"


# --- item 3: a press in the same tick period as an H, on stale frames ---------------------------------


class TestAPressAfterAnHWhileStale:
    def test_the_press_is_refused_and_nothing_goes_out(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.fresh = False
        r.hold_count += 1  # Hold All or the automatic hold, before the next tick
        assert r.hold.on_press("FRKL", 200) is False
        assert r.lines == []
        assert r.hold.active is None  # the press still settled the H
        assert r.hold.owed_zero_joints == [] and r.hold.pending_zero_joints == []
        r.fresh = True
        r.run(0.5)
        assert r.lines == []

    def test_with_fresh_frames_a_press_after_an_h_goes_out(self):  # keep
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.hold_count += 1
        assert r.hold.on_press("FRKL", 200) is True
        assert r.texts() == ["FRKL 200"]

    def test_the_automatic_hold_through_the_real_sdk(self):
        from tests.unit.firmware.test_fw3_round6_sdk import START, _sdk
        from tests.unit.firmware.test_fw3_round7_sdk import _jog_send

        sdk, clock = _sdk()
        t = [0.0]
        hold = JogHold(_jog_send(sdk), clock=lambda: t[0], is_pressed=lambda n: True,
                       hold_count=lambda: sdk.hold_count, frames_fresh=sdk.front_frames_fresh)
        assert hold.on_press("FLKL", -200)
        clock.now += 1.0  # FRONT's frames go stale (no tick yet)
        sdk._automatic_hold(START)
        assert hold.on_press("FRKL", 200) is False
        data = sdk.ser.data()
        assert data[data.index(b"~\nH\n"):] == [b"~\nH\n"]  # the H only
        assert hold.active is None


def test_s7_2_a_press_in_the_same_tick_as_an_h_sends_nothing_while_stale():
    """The reviewers' S7-2 rig test, committed."""
    r = _rig()
    r.run(0.1)
    r.fresh = False
    r.run(1.0)
    r.hold_count += 1
    assert r.hold.on_press("FLKL", -200) is False
    assert r.lines == []


# --- item 5: the review's rig cases (tests only) ------------------------------------------------------


class TestItemOnesBookkeeping:  # M7-3
    def test_a_raising_hold_all_owes_a_pending_zero(self):  # (a): O6, N37
        r = _rig()
        assert r.hold.on_press("FLKL", -200)
        r.hold.on_release("FLKL")
        assert r.hold.pending_zero_joints == ["FLKL"]
        with pytest.raises(OSError):
            r.hold.hold_all(_boom)
        assert r.hold.owed_zero_joints == ["FLKL"]

    def test_a_pending_zero_survives_paying_an_owed_one(self):  # (b): N38
        r = _rig()
        assert r.hold.on_press("FRKL", -200)
        r.hold.on_release("FRKL")  # FRKL 0 now, its second due 150 ms later
        assert r.hold.on_press("FLKL", -200)
        r.fresh = False
        r.t += 0.05
        r.hold.tick()  # stale: FLKL ends with one zero and is owed
        assert r.hold.owed_zero_joints == ["FLKL"]
        assert r.hold.pending_zero_joints == ["FRKL"]
        r.t += 1.0
        r.fresh = True
        r.t += 0.05
        r.hold.tick()  # pays FLKL; FRKL's second zero is due too
        r.run(0.3)
        assert r.texts().count("FRKL 0") == 2, r.lines
        assert r.texts().count("FLKL 0") == 3, r.lines

    def test_an_h_and_stale_frames_in_one_tick_send_and_owe_nothing(self):  # (c): O25
        r = _rig()
        assert r.hold.on_press("FLKL", -200)
        before = len(r.lines)
        r.fresh = False
        r.hold_count += 1
        r.t += 0.05
        r.hold.tick()
        assert r.lines[before:] == []
        assert r.hold.owed_zero_joints == []
        r.fresh = True
        r.run(0.5)
        assert r.lines[before:] == []


def test_a_press_as_the_first_fresh_call_pays_the_owed_zero_first():  # T7-2
    r = _rig()
    r.press_hold_run(seconds=0.25)
    r.lines.clear()
    r.fresh = False
    r.run(0.1)
    assert r.texts() == ["FLKL 0"]  # the stale end
    r.fresh = True
    assert r.hold.on_press("FRKL", 200)  # the first fresh call
    r.run(0.3)
    texts = r.texts()
    assert texts[:3] == ["FLKL 0", "FLKL 0", "FRKL 200"]
    zeros = [t for t, line in r.lines if line == "FLKL 0"]
    assert len(zeros) == 3
    assert zeros[2] == pytest.approx(zeros[1] + 0.15, abs=1e-6)


# --- the board model: a short Hold All ends with the joint stopped ---------------------------------


class _ShortHBoard(_Board):
    """Round 7's board, whose next H write comes back with a count of 0 (no exception)."""

    short_h = False

    def write(self, data):
        if self.short_h and bytes(data).endswith(b"H\n"):
            self.short_h = False
            with self.lock:
                self.log.append((self.t(), b"<short H>"))
            return 0
        return super().write(data)


def test_the_board_model_with_a_short_hold_all_ends_with_the_joint_stopped():
    from firmware.krabby_mcu import KrabbyMCUSDK

    board = _ShortHBoard(time.monotonic(), 0.0)
    board.gap = (99.0, 99.0)  # no silence
    sdk = KrabbyMCUSDK()
    sdk.ser = board
    sdk.running = True
    sdk.thread = threading.Thread(target=sdk._reader_loop, daemon=True)
    sdk.thread.start()
    for role in ("FRONT", "LEFT", "RIGHT"):
        sdk._record_wdog_line(f"WDOG {role} on timeout_ms=750 state=idle cal=on fw=x pins=REV3")
    time.sleep(0.15)
    assert sdk.front_frames_fresh()
    assert sdk.start_keepalive()

    def jog(name, pwm, hold_epoch=None):  # app.py's _jog_joint without the Tk gates
        wrote = sdk.send_command_jog(name, pwm, hold_epoch=hold_epoch)
        return None if wrote is False else True

    pressed = {"FLKL": False}
    hold = JogHold(jog, is_pressed=lambda n: pressed[n], hold_count=lambda: sdk.hold_count,
                   frames_fresh=sdk.front_frames_fresh)
    done = set()
    answer = "unset"
    try:
        while board.t() < 3.0:
            sdk.keepalive_heartbeat()
            if "press" not in done and board.t() >= 0.3:
                pressed["FLKL"] = True
                assert hold.on_press("FLKL", -200)
                done.add("press")
            if "hold" not in done and board.t() >= 1.0:
                board.short_h = True
                answer = hold.hold_all(sdk.send_command_joints_hold)
                done.add("hold")
            if "release" not in done and board.t() >= 1.3:
                pressed["FLKL"] = False
                hold.on_release("FLKL")
                done.add("release")
            hold.tick()
            time.sleep(0.05)
        with board.lock:
            board._watchdog()
            drive = dict(board.drive)
            short = [d for _, d in board.log if d == b"<short H>"]
    finally:
        sdk.close()
    assert short == [b"<short H>"]
    assert answer is False and sdk.hold_count == 0
    assert drive.get("FLKL") == 0, drive
