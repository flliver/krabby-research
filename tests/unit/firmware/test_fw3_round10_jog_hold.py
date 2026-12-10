"""fw3 round 10 (HOST_REVIEW_9.md), JogHold: item 6 (M9-6, tests only).

Each owed joint's repeat is timed from its own send. Round 9's (b) and (c) slow only the first
owed send, so a repeat armed from another joint's clock read passed them; here each of the first
two owed sends waits out the SDK's 0.15 s resync pause."""

from tests.unit.firmware.test_fw3_round8_jog_hold import _rig
from tests.unit.firmware.test_fw3_round9_jog_hold import RESYNC_S, _two_owed

STEP = 0.05  # one rig step


def _slow_first_two(r):
    """Each of the first two sends from now on advances the fake clock 0.15 s before its line
    is recorded, as the SDK's resync pause after a torn H does (round 9's ``_slow_first`` slows
    only the first)."""
    orig = r.hold._send
    state = {"n": 0}

    def send(name, pwm, hold_epoch=None):
        state["n"] += 1
        if state["n"] <= 2:
            r.t += RESYNC_S
        return orig(name, pwm, hold_epoch)

    r.hold._send = send


def test_6_each_owed_joint_repeats_after_its_own_zero():
    r = _rig()
    _two_owed(r)  # round 9's: FLHL and FLKL owed after a short Hold All
    _slow_first_two(r)
    r.t += STEP
    r.hold.tick()  # pays both
    # FLHL's repeat falls due exactly 0.15 s after its own zero, which is when FLKL's slow send
    # returns, so the same call sends it; FLKL's is not due yet.
    assert r.texts() == ["FLHL 0", "FLKL 0", "FLHL 0"], r.lines
    r.run(0.6)
    for joint in ("FLHL", "FLKL"):
        times = [t for t, line in r.lines if line == f"{joint} 0"]
        assert len(times) == 2, (joint, r.lines)  # its zero and exactly one repeat
        gap = times[1] - times[0]
        assert RESYNC_S - 1e-6 <= gap <= RESYNC_S + STEP + 1e-6, (joint, gap, r.lines)
