"""fw3 round 9 (HOST_REVIEW_8.md), JogHold: item 1 (the owed zero's repeat is timed from when
that zero's write returned or raised, S8-2) and item 4(b) (``on_press`` checks freshness before
the missed-release ``_stop``, M8-3).

The module under test is ``firmware.gui.jog_hold`` unless JOG_HOLD_MODULE names another (the
mutation runs import a scratch copy that way). The board-model case is round 8's, copied: it
runs the real SDK, reader and keep-alive threads with JogHold wired as firmware/gui/app.py wires
it, and now also times the owed zero's repeat."""

import importlib
import os
import threading
import time

import pytest

jog_hold = importlib.import_module(os.environ.get("JOG_HOLD_MODULE", "firmware.gui.jog_hold"))
JogHold = jog_hold.JogHold

from tests.unit.firmware.test_fw3_round8_jog_hold import _ShortHBoard, _rig, _short  # noqa: E402

RESYNC_S = 0.15  # the SDK's RESYNC_PAUSE_S: a write after a torn H waits this long


def _slow_first(r, raise_first=False):
    """The first send from now on advances the fake clock 0.15 s before the line is recorded,
    as the SDK's resync pause after a torn H does, and then raises when ``raise_first``."""
    orig = r.hold._send
    state = {"n": 0}

    def send(name, pwm, hold_epoch=None):
        state["n"] += 1
        if state["n"] == 1:
            r.t += RESYNC_S
            if raise_first:
                raise OSError("Write timeout")
        return orig(name, pwm, hold_epoch)

    r.hold._send = send
    return state


def _two_owed(r):
    """Case (i) of round 8: FLHL's second zero pending and FLKL held, then a short Hold All."""
    r.press_hold_run("FLHL", -200, 0.2)
    r.hold.on_release("FLHL")
    r.t += 0.05
    assert r.hold.on_press("FLKL", -200)
    assert r.hold.hold_all(_short) is False
    assert r.hold.owed_zero_joints == ["FLHL", "FLKL"]
    r.lines.clear()


# --- item 1: the owed zero's repeat -------------------------------------------------------------


class TestTheOwedRepeatIsTimedFromItsSend:
    def test_a_the_repeat_does_not_go_out_in_the_paying_call(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        assert r.hold.hold_all(_short) is False
        _slow_first(r)
        r.t += 0.05
        r.hold.tick()  # pays the owed zero, whose write takes 0.15 s
        assert r.texts() == ["FLKL 0"], r.lines  # no repeat in the same call
        r.run(0.5)
        assert r.texts() == ["FLKL 0", "FLKL 0"]
        # the first tick at or after the owed zero's time + 0.15 s
        assert r.lines[1][0] >= r.lines[0][0] + RESYNC_S - 1e-6, r.lines
        assert r.lines[1][0] <= r.lines[0][0] + RESYNC_S + 0.05 + 1e-6, r.lines

    def test_b_two_owed_joints_each_repeat_after_its_own_zero(self):
        r = _rig()
        _two_owed(r)
        _slow_first(r)
        r.t += 0.05
        r.hold.tick()
        assert r.texts() == ["FLHL 0", "FLKL 0"], r.lines  # no repeat in the paying call
        r.run(0.5)
        for joint in ("FLHL", "FLKL"):
            times = [t for t, line in r.lines if line == f"{joint} 0"]
            assert len(times) == 2, r.lines
            assert times[1] >= times[0] + RESYNC_S - 1e-6, (joint, r.lines)

    def test_c_a_raising_owed_zero_keeps_its_repeat_and_the_other_joint(self):
        r = _rig()
        _two_owed(r)
        _slow_first(r, raise_first=True)  # FLHL's zero: 0.15 s, then a write timeout
        r.t += 0.05
        with pytest.raises(OSError, match="Write timeout"):
            r.hold.tick()
        raised_at = round(r.t - 100.0, 3)
        assert r.texts() == ["FLKL 0"], r.lines  # the second owed joint, in the same call
        assert r.hold.pending_zero_joints == ["FLHL", "FLKL"]  # both repeats armed
        r.run(0.5)
        flhl = [t for t, line in r.lines if line == "FLHL 0"]
        assert len(flhl) == 1 and flhl[0] >= raised_at + RESYNC_S - 1e-6, (raised_at, r.lines)
        flkl = [t for t, line in r.lines if line == "FLKL 0"]
        assert len(flkl) == 2 and flkl[1] >= flkl[0] + RESYNC_S - 1e-6, r.lines

    def test_d_a_release_keeps_its_timing(self):  # passes at 683360fe; kills mutant 3
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        _slow_first(r)
        r.hold.on_release("FLKL")  # the zero's write takes 0.15 s
        assert r.texts() == ["FLKL 0"]
        r.run(0.5)
        assert r.texts() == ["FLKL 0", "FLKL 0"]
        assert r.lines[1][0] >= r.lines[0][0] + RESYNC_S - 1e-6, r.lines


def test_e_the_board_model_with_a_short_hold_all_times_the_repeat_from_the_zero():
    """Round 8's board-model case (test_fw3_round8_jog_hold.py), copied with its assertions,
    plus the gap between the owed zero and its repeat on the board's own clock."""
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
            log = list(board.log)
    finally:
        sdk.close()
    short = [d for _, d in log if d == b"<short H>"]
    assert short == [b"<short H>"]
    assert answer is False and sdk.hold_count == 0
    assert drive.get("FLKL") == 0, drive
    at = next(i for i, (_, d) in enumerate(log) if d == b"<short H>")
    zeros = [t for t, d in log[at + 1:] if b"JFLKL 0\n" in d]
    assert len(zeros) >= 2, log[at:]
    # 683360fe: 0.050-0.052 s apart (one GUI tick); the fix: 0.150 s, and load only widens it
    assert zeros[1] - zeros[0] >= 0.10, zeros


# --- item 4(b): on_press reads freshness before the missed-release _stop --------------------------


def test_a_press_on_stale_frames_leaves_the_missed_release_hold_alone():  # M8-3
    r = _rig()
    r.press_hold_run("FLKL", -200, 0.2)
    r.lines.clear()
    script = [True, False]  # _check_automatic_ends reads True, on_press's own read False
    r.hold._frames_fresh = lambda: script.pop(0) if script else r.fresh
    assert r.hold.on_press("FRKL", 200) is False
    assert r.lines == []  # no J FLKL 0 from the missed-release _stop, and no FRKL 200
    assert r.hold.active == ("FLKL", -200)
    assert r.hold.pending_zero_joints == [] and r.hold.owed_zero_joints == []
    r.fresh = False
    r.t += 0.05
    r.hold.tick()  # the next tick ends it the stale way: one zero, owed
    assert r.texts() == ["FLKL 0"]
    assert r.hold.active is None and r.hold.owed_zero_joints == ["FLKL"]
