"""fw3 round 6, items 4 and 5 (H11, H16): a GUI jog must not outlive its button, and
the release is repeated. tk-free: the logic is firmware.gui.jog_hold.JogHold.

The module under test is ``firmware.gui.jog_hold`` unless the environment variable
JOG_HOLD_MODULE names another (the mutation runs import a scratch copy that way).
"""

import importlib
import os

import pytest

jog_hold = importlib.import_module(
    os.environ.get("JOG_HOLD_MODULE", "firmware.gui.jog_hold")
)
JogHold = jog_hold.JogHold


class Rig:
    """A fake clock, the lines JogHold sends, and the knobs the GUI would supply."""

    def __init__(self):
        self.t = 100.0
        self.lines = []  # (time, line)
        self.refuse_nonzero = False
        self.pressed = True
        self.hold_count = 0
        self.fresh = True
        self.hold = JogHold(
            self.send,
            clock=lambda: self.t,
            is_pressed=lambda name: self.pressed,
            hold_count=lambda: self.hold_count,
            frames_fresh=lambda: self.fresh,
        )

    def send(self, name, pwm, hold_epoch=None):
        # Round 7, item 5: JogHold passes the hold's epoch (None for a zero).
        self.epochs = getattr(self, "epochs", []) + [hold_epoch]
        if pwm != 0 and self.refuse_nonzero:
            return False
        self.lines.append((round(self.t - 100.0, 3), f"{name} {pwm}"))  # the wire line is J<name> <pwm>
        return True

    def run(self, seconds, step=0.05):
        """Advance the clock in 50 ms ticks, ticking after each step."""
        n = int(round(seconds / step))
        for _ in range(n):
            self.t += step
            self.hold.tick()

    def texts(self):
        return [line for _, line in self.lines]

    def nonzero(self):
        return [(t, l) for t, l in self.lines if not l.endswith(" 0")]

    def press_hold_run(self, name="FLKL", pwm=-200, seconds=0.35):
        assert self.hold.on_press(name, pwm)
        self.run(seconds)


def test_press_sends_at_once_and_resends_every_100ms():
    r = Rig()
    assert r.hold.on_press("FLKL", -200)
    assert r.lines == [(0.0, "FLKL -200")]
    r.run(0.35)
    assert [t for t, _ in r.lines] == [0.0, 0.1, 0.2, 0.3]
    assert set(r.texts()) == {"FLKL -200"}


def test_release_sends_zero_then_the_repeat_150ms_later():
    r = Rig()
    r.press_hold_run(seconds=0.2)
    r.lines.clear()
    r.hold.on_release("FLKL")
    assert r.texts() == ["FLKL 0"]
    t0 = r.lines[0][0]
    r.run(0.5)
    assert r.texts() == ["FLKL 0", "FLKL 0"]
    assert r.lines[1][0] - t0 == pytest.approx(0.15, abs=1e-6)
    assert r.nonzero() == []


@pytest.mark.parametrize("how", ["leave", "focus_out", "lost_press"])
def test_leave_focus_out_and_lost_press_send_zero_and_nothing_nonzero_after(how):
    r = Rig()
    r.press_hold_run(seconds=0.25)
    r.lines.clear()
    if how == "leave":
        r.hold.on_leave("FLKL")
    elif how == "focus_out":
        r.hold.on_focus_out()
    else:
        r.pressed = False
        r.run(0.05)
    assert r.texts() == ["FLKL 0"]
    r.pressed = True  # even a button that is down again does not revive the hold
    r.run(0.6)
    assert r.nonzero() == []
    assert r.texts() == ["FLKL 0", "FLKL 0"]
    assert r.hold.active is None


def test_gate_refusal_mid_hold_ends_it_with_zero():
    r = Rig()
    r.press_hold_run(seconds=0.15)  # sent at 0 and 0.1
    r.lines.clear()
    r.refuse_nonzero = True
    r.run(0.1)  # the 0.2 re-send is refused
    assert r.texts() == ["FLKL 0"]
    r.refuse_nonzero = False
    r.run(0.6)
    assert r.nonzero() == []
    assert r.texts() == ["FLKL 0", "FLKL 0"]


def test_refused_press_starts_nothing_and_sends_nothing():
    r = Rig()
    r.refuse_nonzero = True
    assert not r.hold.on_press("FLKL", 200)
    r.run(0.5)
    r.hold.on_release("FLKL")
    r.hold.on_leave("FLKL")
    r.hold.on_focus_out()
    r.run(0.5)
    assert r.lines == []


def test_hold_all_mid_hold_no_nonzero_line_follows_the_h():
    r = Rig()
    r.press_hold_run(seconds=0.25)
    r.lines.clear()
    r.hold.end_for_hold()  # the GUI calls this just before it writes H
    r.hold_count += 1  # ... and the SDK counts the H
    r.pressed = True
    r.run(1.0)
    assert r.lines == []  # no J 0 either: the H stopped every joint
    r.hold.on_release("FLKL")  # a late release event changes nothing
    r.hold.on_leave("FLKL")
    r.run(0.5)
    assert r.lines == []


def test_hold_all_ends_the_hold_without_any_hold_count():
    # an SDK without hold_count: end_for_hold alone must end the hold before the H
    lines = []
    t = [0.0]
    h = JogHold(
        lambda n, p, e=None: lines.append((n, p)) or True,  # round 7: the epoch is passed
        clock=lambda: t[0],
        is_pressed=lambda n: True,
    )
    assert h.on_press("FLKL", 200)
    t[0] += 0.1
    h.tick()
    lines.clear()
    h.end_for_hold()
    for _ in range(20):
        t[0] += 0.05
        h.tick()
    assert lines == []
    assert h.active is None


def test_hold_count_change_alone_ends_the_hold_silently():
    # the SDK reader's automatic hold: nothing calls end_for_hold
    r = Rig()
    r.press_hold_run(seconds=0.25)
    r.lines.clear()
    r.hold_count += 1
    r.run(1.0)
    assert r.lines == []
    assert r.hold.active is None


def test_hold_all_drops_a_pending_second_zero():
    r = Rig()
    r.press_hold_run(seconds=0.1)
    r.hold.on_release("FLKL")
    r.lines.clear()
    r.hold.end_for_hold()
    r.run(0.5)
    assert r.lines == []


def test_stale_frames_end_the_hold_and_returning_frames_do_not_resume_it():
    # Rewritten in round 7 (item 1): round 6's "nothing sent" was the host's spec error.
    # The hold ends with one zero while stale; the zero is owed and paid again (with its
    # repeat) on the first fresh tick; nothing nonzero follows until a new press.
    r = Rig()
    r.press_hold_run(seconds=0.25)
    r.lines.clear()
    r.fresh = False
    r.run(0.5)
    assert r.texts() == ["FLKL 0"]  # one zero at the stale end, then nothing
    assert r.hold.active is None
    r.fresh = True
    r.run(1.0)
    assert r.texts() == ["FLKL 0", "FLKL 0", "FLKL 0"]  # the owed zero and its repeat
    assert r.nonzero() == []  # no nonzero line until a new press
    r.pressed = True
    r.lines.clear()
    assert r.hold.on_press("FLKL", 200)  # a new press works again
    assert r.texts() == ["FLKL 200"]


def test_stale_frames_send_no_delayed_zero_and_no_press_goes_out():
    # Rewritten in round 7 (item 1): a pending second zero is deferred while stale, never
    # dropped, and goes on the first fresh tick; a press while stale sends nothing.
    r = Rig()
    r.press_hold_run(seconds=0.1)
    r.hold.on_release("FLKL")
    r.lines.clear()
    r.fresh = False
    r.run(0.5)
    assert r.lines == []  # the repeat waits while stale
    assert not r.hold.on_press("FLKL", 200)
    assert r.lines == []
    r.fresh = True
    r.run(0.05)
    assert r.texts() == ["FLKL 0"]  # the deferred second zero


def test_focus_out_with_nothing_held_sends_nothing():
    r = Rig()
    r.hold.on_focus_out()
    r.hold.on_leave("FLKL")
    r.hold.on_release("FLKL")
    r.run(1.0)  # ticks with nothing held, and the button not pressed
    r.pressed = False
    r.run(1.0)
    assert r.lines == []


def test_leave_and_release_after_the_hold_ended_send_no_third_zero():
    r = Rig()
    r.press_hold_run(seconds=0.1)
    r.hold.on_release("FLKL")
    r.hold.on_leave("FLKL")  # the mouse leaves right after the release
    r.hold.on_focus_out()
    r.run(1.0)
    assert r.texts().count("FLKL 0") == 2
    assert r.nonzero() == [(0.0, "FLKL -200"), (0.1, "FLKL -200")]


def test_release_of_a_then_press_on_b_within_150ms_still_sends_a_second_zero():
    r = Rig()
    r.press_hold_run("FLKL", -200, seconds=0.1)
    r.hold.on_release("FLKL")
    r.lines.clear()
    r.run(0.05)
    assert r.hold.on_press("FRKL", 200)
    r.run(0.35)
    zeros_a = [(t, l) for t, l in r.lines if l == "FLKL 0"]
    assert len(zeros_a) == 1  # the repeat, 150 ms after the release
    assert zeros_a[0][0] == pytest.approx(0.1 + 0.15, abs=1e-6)  # release at 0.1
    assert ("FRKL 200") in r.texts()


def test_release_of_a_then_press_on_a_within_150ms_sends_no_zero_after_the_new_press():
    r = Rig()
    r.press_hold_run("FLKL", -200, seconds=0.1)
    r.hold.on_release("FLKL")
    r.lines.clear()
    r.run(0.05)
    assert r.hold.on_press("FLKL", -200)
    press_t = r.lines[-1][0]
    r.run(0.1)  # past the 150 ms mark, the new hold is still going
    assert [t for t, l in r.lines if l == "FLKL 0" and t >= press_t] == []
    assert r.hold.active == ("FLKL", -200)
    r.run(0.2)
    assert [l for _, l in r.lines if l == "FLKL 0"] == []


def test_a_press_on_another_joint_ends_a_hold_whose_release_was_missed():
    r = Rig()
    r.press_hold_run("FLKL", -200, seconds=0.1)
    r.lines.clear()
    assert r.hold.on_press("FRKL", 200)
    assert r.texts() == ["FLKL 0", "FRKL 200"]
    r.pressed = False
    r.run(0.05)
    assert r.hold.active is None
    r.run(0.4)
    assert [l for _, l in r.lines].count("FLKL 0") == 2


def test_resend_goes_through_send_every_time_so_the_gate_runs_each_time():
    r = Rig()
    calls = []
    orig = r.send
    r.hold._send = lambda n, p, e=None: (calls.append((n, p)), orig(n, p, e))[1]
    r.press_hold_run(seconds=0.45)
    assert calls == [("FLKL", -200)] * 5


def test_missing_interfaces_fall_back_to_fresh_and_no_hold_count():
    # an SDK without front_frames_fresh / hold_count, and no is_pressed query
    lines = []
    t = [0.0]
    h = JogHold(lambda n, p, e=None: lines.append((n, p)) or True, clock=lambda: t[0])
    assert h.on_press("FLKL", 200)
    for _ in range(4):
        t[0] += 0.05
        h.tick()
    assert lines == [("FLKL", 200)] * 3
