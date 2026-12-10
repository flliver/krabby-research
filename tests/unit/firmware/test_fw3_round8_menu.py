"""fw3 round 8 (HOST_REVIEW_7.md), the menu: item 1 (a SPACE whose H did not go out whole
leaves the joints as they were and says so, a host decision), and item 5's menu and knee
cases (M7-6: N15, O34)."""

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu  # noqa: E402
from firmware.gui.calibration_logic import knee_guard_from_targets  # noqa: E402
from tests.unit.firmware import test_fw3_round7_menu_silent as ms  # noqa: E402
from tests.unit.firmware.test_fw3_round6_hosts import _SilentGateMcu  # noqa: E402
from tests.unit.firmware.test_main_menu_calibration import _on, _run_menu  # noqa: E402

NOT_WHOLE = "Hold (H) did not go out whole. Press SPACE again."


class _HoldAnswerMcu(_SilentGateMcu):
    """The menu's fake SDK, whose H answers ``h_answer`` and whose C WDOG and V queries
    are recorded among the frames, so their order can be checked."""

    def __init__(self, h_answer, fresh=True):
        super().__init__([_on()], fresh=fresh)
        self.neutral = (dict(ms.NEUTRAL), [])
        self.h_answer = h_answer

    def send_command_joints_hold(self):
        super().send_command_joints_hold()
        return self.h_answer

    def query_watchdog(self, beat_heartbeat=False):
        self.events.append(("query",))
        return super().query_watchdog(beat_heartbeat)

    def read_version(self):
        self.events.append(("V",))
        return super().read_version()


def _after_first_hold(mcu):
    events = [e for e in mcu.events if e[0] in ("jog", "hold", "query", "V", "T")]
    return events[events.index(("hold",)) + 1:]


def _space_then(key, h_answer=False, start="q"):
    """``start`` held (a jog key, or 0 for Neutral), then SPACE, then ``key``, then idle."""
    return [
        lambda m, p: (p.discard(start), p.add(" ")),
        lambda m, p: (p.discard(" "), p.add(key)),
        lambda m, p: p.discard(key),
        lambda m, p: None,
    ]


class TestALostSpaceH:
    # Round 9, item 2: after a lost SPACE H, K and V are refused (HOST_REVIEW_8.md). The
    # refused pass sends the idle frame, so the jogged joint gets the whole zero frame, not
    # the one-joint stop frame, and no query or V follows.
    @pytest.mark.parametrize("key, query", [("k", ("query",)), ("v", ("V",))])
    def test_the_jogged_joint_stops_and_the_query_is_refused(self, monkeypatch, capsys, key, query):
        mcu = _HoldAnswerMcu(False)
        _run_menu(monkeypatch, _space_then(key), initial_pressed={"q"}, mcu=mcu)
        after = _after_first_hold(mcu)
        assert after[0][0] == "jog" and len(after[0][1]) == 18 and ms._zero(after[0][1])
        assert menu.HOLD_NOT_WHOLE_REFUSED_TEXT in capsys.readouterr().out
        assert query not in after and ("query",) not in after

    def test_a_live_neutral_stops_with_a_whole_zero_frame_and_the_query_is_refused(self, monkeypatch, capsys):
        mcu = _HoldAnswerMcu(False)
        _run_menu(monkeypatch, _space_then("k", start="0"), initial_pressed={"0"}, mcu=mcu)
        events = [e for e in mcu.events if e[0] in ("jog", "hold", "query", "V", "T")]
        assert ("T", ms.NEUTRAL) in events[:events.index(("hold",))]  # Neutral went first
        after = _after_first_hold(mcu)
        assert after[0][0] == "jog" and ms._zero(after[0][1])
        assert menu.HOLD_NOT_WHOLE_REFUSED_TEXT in capsys.readouterr().out
        assert ("query",) not in after

    def test_silence_after_it_gets_one_whole_zero_frame(self, monkeypatch):
        mcu = _HoldAnswerMcu(False)
        steps = [
            lambda m, p: (p.discard("q"), p.add(" ")),
            lambda m, p: (p.discard(" "), setattr(m, "fresh", False)),
            lambda m, p: None,
            lambda m, p: None,
        ]
        _run_menu(monkeypatch, steps, initial_pressed={"q"}, mcu=mcu)
        after = _after_first_hold(mcu)
        frames = [e[1] for e in after if e[0] == "jog"]
        assert len(frames) == 1 and ms._zero(frames[0])  # the first silent pass, once
        assert ("query",) not in after

    def test_the_note_is_printed(self, monkeypatch, capsys):
        mcu = _HoldAnswerMcu(False)
        _run_menu(monkeypatch, _space_then("k"), initial_pressed={"q"}, mcu=mcu)
        assert capsys.readouterr().out.count(NOT_WHOLE) == 1

    @pytest.mark.parametrize("answer", [None, True])
    def test_a_whole_or_unknown_h_keeps_todays_path(self, monkeypatch, capsys, answer):  # keep
        mcu = _HoldAnswerMcu(answer)
        _run_menu(monkeypatch, _space_then("k"), initial_pressed={"q"}, mcu=mcu)
        after = _after_first_hold(mcu)
        assert after[0] == ("query",)  # SPACE's own re-check, as before round 8
        assert after[1] == ("query",)  # K: no frame, nothing was running
        assert NOT_WHOLE not in capsys.readouterr().out


# --- item 5: the review's menu and knee cases (tests only) -------------------------------------


def test_a_hipless_knee_does_not_end_the_list_check():  # M7-6: N15
    notes = knee_guard_from_targets([("FLKL", 0.1), ("FRHL", 0.6), ("FRKL", -0.2)])
    assert len(notes) == 1, notes


@pytest.mark.parametrize("key", ["k", "v", "9"])
def test_k_v_or_9_held_in_silence_stops_a_live_neutral(monkeypatch, key):  # M7-6: O34
    def edit(m, p):
        m.fresh = False
        p.discard("0")
        p.add(key)

    passes = ms._go(monkeypatch, ms._mcu(), edit, ms.nothing, ms.nothing, initial="0")
    assert len(ms._ts(passes[0])) == 1
    zero = ms._frames(passes[1])
    assert len(zero) == 1 and ms._zero(zero[0]), passes
    assert ms._frames(passes[2]) == []
