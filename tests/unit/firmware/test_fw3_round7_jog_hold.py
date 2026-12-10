"""fw3 round 7, item 1 (S-1, D-3 critical; S-4): a GUI jog hold that ends without an H
must not leave its joint driving. The zero is paid at once and again on fresh frames.
Round 6's "nothing sent" on stale frames was the host's spec error.

The module under test is ``firmware.gui.jog_hold`` unless JOG_HOLD_MODULE names another
(the mutation runs import a scratch copy that way). The board-model test runs the real
SDK, reader and keep-alive with JogHold wired as firmware/gui/app.py wires it."""

import importlib
import os
import threading
import time
from pathlib import Path

import pytest

jog_hold = importlib.import_module(os.environ.get("JOG_HOLD_MODULE", "firmware.gui.jog_hold"))
JogHold = jog_hold.JogHold

from tests.unit.firmware.test_fw3_round6_jog_hold import Rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
APP_SRC = (ROOT / "firmware" / "gui" / "app.py").read_text(encoding="utf-8")


def _rig():
    r = Rig()
    if JogHold is not r.hold.__class__:
        r.hold = JogHold(r.send, clock=lambda: r.t, is_pressed=lambda n: r.pressed,
                         hold_count=lambda: r.hold_count, frames_fresh=lambda: r.fresh)
    return r


class TestTheZeroIsPaidOnStaleFrames:
    def test_one_zero_at_the_stale_end_then_two_on_fresh_frames(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.fresh = False
        r.run(0.05)
        assert r.texts() == ["FLKL 0"]  # exactly one zero at the stale tick
        r.run(1.0)
        assert r.texts() == ["FLKL 0"]  # nothing more while stale
        r.fresh = True
        r.run(0.05)
        assert r.texts() == ["FLKL 0", "FLKL 0"]  # the owed zero on the first fresh tick
        r.run(0.15)
        assert r.texts() == ["FLKL 0", "FLKL 0", "FLKL 0"]  # and its repeat 150 ms later
        first_fresh = r.lines[1][0]
        assert r.lines[2][0] == pytest.approx(first_fresh + 0.15, abs=1e-6)
        r.hold.on_release("FLKL")
        r.run(0.5)
        assert len(r.lines) == 3 and r.nonzero() == []  # a later release sends nothing

    def test_a_release_while_stale_sends_nothing_extra(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.fresh = False
        r.run(0.1)
        r.hold.on_release("FLKL")
        r.hold.on_leave("FLKL")
        r.hold.on_focus_out()
        r.run(0.5)
        assert r.texts() == ["FLKL 0"]

    def test_a_release_before_the_stall_defers_its_second_zero(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.hold.on_release("FLKL")
        r.lines.clear()
        r.run(0.05)
        r.fresh = False  # +50 ms: stale before the repeat is due
        r.run(0.5)
        assert r.lines == []  # not sent while stale
        r.fresh = True
        r.run(0.05)
        assert r.texts() == ["FLKL 0"]  # on the first fresh tick

    def test_a_hold_all_while_a_zero_is_owed_settles_it(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.fresh = False
        r.run(0.1)
        # Round 8, item 5 (T7-5): the stale end and the owed zero first, so the test
        # fails where a stale end is silent (62e60739).
        assert r.texts() == ["FLKL 0"] and r.hold.owed_zero_joints == ["FLKL"]
        r.lines.clear()
        r.hold_count += 1  # the H went out (Hold All or the automatic hold)
        r.fresh = True
        r.run(0.5)
        assert r.lines == []

    def test_end_for_hold_then_a_whole_h_drops_the_owed_zero(self):
        lines = []
        t = [0.0]
        fresh = {"v": True}
        h = JogHold(lambda n, p, e=None: lines.append((n, p)) or True, clock=lambda: t[0],
                    is_pressed=lambda n: True, frames_fresh=lambda: fresh["v"])
        assert h.on_press("FLKL", 200)
        fresh["v"] = False
        t[0] += 0.05
        h.tick()  # stale: one zero, one owed
        assert lines == [("FLKL", 200), ("FLKL", 0)]  # round 8, item 5 (T7-5)
        assert h.owed_zero_joints == ["FLKL"]
        lines.clear()
        h.end_for_hold()  # the H that follows goes out whole (no hold_count here)
        fresh["v"] = True
        for _ in range(10):
            t[0] += 0.05
            h.tick()
        assert lines == []

    def test_hold_all_whose_h_raises_owes_the_zero(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()

        def write_h():
            raise OSError("port gone")

        with pytest.raises(OSError):
            r.hold.hold_all(write_h)
        assert r.hold.active is None
        r.run(0.05)
        assert r.texts() == ["FLKL 0"]  # on the next fresh tick
        r.run(0.15)
        assert r.texts() == ["FLKL 0", "FLKL 0"]

    def test_hold_all_writes_the_h_and_sends_no_zero(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        calls = []
        r.hold.hold_all(lambda: calls.append("H"))
        r.hold_count += 1
        r.run(0.5)
        assert calls == ["H"] and r.lines == []

    def test_a_release_whose_zero_raises_is_repeated(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        orig = r.send
        state = {"raise": True}

        def send(name, pwm, hold_epoch=None):
            if pwm == 0 and state["raise"]:
                state["raise"] = False
                raise OSError("write timeout")
            return orig(name, pwm, hold_epoch)

        r.hold._send = send
        with pytest.raises(OSError):
            r.hold.on_release("FLKL")
        r.run(0.15)
        assert r.texts() == ["FLKL 0"]  # the repeat, 150 ms later

    def test_a_press_while_stale_sends_nothing_and_no_nonzero_after_the_fresh_zeros(self):
        r = _rig()
        r.press_hold_run(seconds=0.25)
        r.lines.clear()
        r.fresh = False
        r.run(0.1)
        assert r.texts() == ["FLKL 0"] and r.hold.owed_zero_joints == ["FLKL"]  # T7-5
        r.lines.clear()
        assert not r.hold.on_press("FLKL", 200)
        assert r.lines == []
        r.fresh = True
        r.run(1.0)
        assert r.nonzero() == []  # the hold ended, it is not paused

    def test_the_epoch_goes_with_every_nonzero_send_and_none_with_a_zero(self):
        r = _rig()
        r.hold_count = 3
        r.hold._seen_hold_count = 3
        r.press_hold_run(seconds=0.25)
        r.hold.on_release("FLKL")
        assert set(r.epochs[:-1]) == {3}
        assert r.epochs[-1] is None


class TestTheGuiWiresIt:
    def test_hold_all_goes_through_joghold(self):
        assert "self._jog_hold.hold_all(self._mcu.send_command_joints_hold)" in APP_SRC

    def test_on_close_tries_the_h_twice(self):
        i = APP_SRC.index("    def _on_close(self):")
        body = APP_SRC[i:APP_SRC.index("self._mcu.close()", i)]
        assert body.count("self._mcu.send_command_joints_hold()") == 2
        assert "self._jog_hold.end_for_hold()" in body


# --- the board model ------------------------------------------------------------------------


class _Board:
    """Port and board: the last J per joint latches (manualDrive), H stops everything, a
    750 ms host-silence watchdog fed by J, C KA and H. Frames stop for ``gap`` seconds."""

    def __init__(self, t0, gap):
        self.t0 = t0
        self.gap = (1.0, 1.0 + gap)
        self.is_open = True
        self.lock = threading.Lock()
        self.log = []
        self.drive = {}
        self.last_fed = time.monotonic()
        self.tripped = False

    def t(self):
        return time.monotonic() - self.t0

    def write(self, data):
        with self.lock:
            self._watchdog()
            self.log.append((self.t(), bytes(data)))
            for line in bytes(data).decode().split("\n"):
                line = line.strip()
                if not line or line.startswith("~"):
                    continue
                if line.startswith("J"):
                    name, pwm = line[1:].split()
                    if not self.tripped or int(pwm) == 0:
                        self.drive[name] = int(pwm)
                    self.last_fed = time.monotonic()
                elif line == "C KA":
                    self.last_fed = time.monotonic()
                elif line == "H":
                    self.drive = {k: 0 for k in self.drive}
                    self.tripped = False
                    self.last_fed = time.monotonic()
        return len(data)

    def _watchdog(self):
        if not self.tripped and time.monotonic() - self.last_fed > 0.75:
            self.tripped = True
            self.drive = {k: 0 for k in self.drive}

    def flush(self):
        pass

    def readline(self):
        time.sleep(0.05)
        with self.lock:
            self._watchdog()
        if self.gap[0] <= self.t() < self.gap[1]:
            return b""
        return b"FRONT; \n" if self.is_open else b""

    def cancel_read(self):
        pass

    def close(self):
        self.is_open = False


def _board_run(gap):
    from firmware.krabby_mcu import KrabbyMCUSDK

    t0 = time.monotonic()
    board = _Board(t0, gap)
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
    did_press = did_release = False
    while board.t() < 4.5:
        sdk.keepalive_heartbeat()
        if not did_press and board.t() >= 0.3:
            pressed["FLKL"] = True
            assert hold.on_press("FLKL", -200)
            did_press = True
        if did_press and not did_release and board.t() >= 2.5:
            pressed["FLKL"] = False
            hold.on_release("FLKL")
            did_release = True
        hold.tick()
        time.sleep(0.05)
    with board.lock:
        board._watchdog()
        zeros_after_gap = [ts for ts, d in board.log if d.endswith(b"JFLKL 0\n") and ts >= 1.0 + gap]
        drive = dict(board.drive)
    sdk.close()
    return zeros_after_gap, drive


@pytest.mark.parametrize("gap", [0.5, 1.0, 1.6])
def test_the_board_model_ends_with_the_joint_stopped(gap):
    zeros, drive = _board_run(gap)
    assert drive.get("FLKL", 0) == 0, (gap, drive)
    if gap == 1.0:
        assert zeros, "a J FLKL 0 must be on the wire after the gap"
