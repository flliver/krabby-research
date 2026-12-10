"""fw3 round 10 (HOST_REVIEW_9.md), the menu: items 1 to 5 (M9-1 to M9-5) and item 9 (the
host's). Tests only: round 9's rule holds, and these cases pin parts of it no test watched.

Every case uses round 9's fake, ``_HoldAnswerMcu(False)`` with ``_home_joints()``, unless the case
says otherwise. "The note" is ``HOLD_NOT_WHOLE_REFUSED_TEXT``. A key "held to the end" stays down
until the script ends, so the frame seen is the refused pass's own. "Sent" means a query, ``V``,
``T`` or ``cal`` event. Each case runs for each of ``K``, ``V``, ``0`` and ``9`` unless it says
otherwise."""

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu  # noqa: E402
from tests.unit.firmware.test_fw3_round8_menu import NOT_WHOLE, _HoldAnswerMcu  # noqa: E402
from tests.unit.firmware.test_fw3_round9_menu import (  # noqa: E402
    REFUSED,
    REFUSED_KEYS,
    _after_hold,
    _mcu,
    _run_then_lost_h,
    _sent,
    _whole_zero,
)
from tests.unit.firmware.test_main_menu_calibration import _home_joints, _run_menu  # noqa: E402

OLD_REFUSALS = (
    menu.RECHECK_REFUSED_TEXT,
    menu.V_REFUSED_WHILE_LIVE,
    menu.NEUTRAL_REFUSED_WHILE_JOGGING,
    menu.CALIBRATE_REFUSED_WHILE_JOGGING,
)
# The hip check's note has no constant (calibration_logic.neutral_refusal_message builds it).
# "Neutral refused" is no marker: NEUTRAL_REFUSED_WHILE_JOGGING begins with it too.
HIP_NOTE = "a hip may still be out"
OWN_SEND = {"k": "query", "v": "V", "0": "T", "9": "cal"}  # what each key sends when not refused


def _passes(*keys_per_pass):
    """Script steps as round 9's (h) builds them: pass i holds exactly the keys in
    ``keys_per_pass[i]`` ("" for none), after the first pass's ``initial_pressed``."""
    return [(lambda keys: lambda m, p: (p.clear(), p.update(keys)))(k) for k in keys_per_pass]


def _jog_frame(event):
    """The 18-joint jog frame with FLKL at JOG_PWM (key q)."""
    return event[0] == "jog" and len(event[1]) == 18 and event[1]["FLKL"] == menu.JOG_PWM


def _holds(events):
    return [e for e in events if e == ("hold",)]


# --- item 1: two lost SPACE H in a row (M9-1) -----------------------------------------------------


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_1_two_lost_space_h_in_a_row(monkeypatch, capsys, key):
    """SPACE (False), release, SPACE (False), release, then the key held to the end."""
    mcu = _mcu()
    _run_menu(monkeypatch, _passes("", " ", "", key), initial_pressed={" "}, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(NOT_WHOLE) == 2
    assert out.count(REFUSED) == 1
    assert _sent(_after_hold(mcu, nth=2)) == []


# --- item 2: a jog key held together with a refused key (M9-2) --------------------------------------


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_2a_idle_a_jog_key_with_a_refused_key_keeps_its_frame(monkeypatch, capsys, key):
    """SPACE (False), then q and the key held together to the end."""
    mcu = _mcu()
    _run_menu(monkeypatch, _passes("q" + key), initial_pressed={" "}, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(REFUSED) == 1
    for text in OLD_REFUSALS:
        assert text not in out, text
    after = _after_hold(mcu)
    assert _jog_frame(after[0]), after
    assert _sent(after) == [], after


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_2b_a_run_then_a_knee_guarded_jog_key_with_a_refused_key(monkeypatch, capsys, key):
    """9 starts a run, SPACE (False), then a and the key held together to the end. FLHL at 0.80
    makes the knee guard zero FLKL's uncurl (key a), so the jog frame is all zeros."""
    mcu = _HoldAnswerMcu(False)
    mcu.joints = _home_joints(FLHL=0.80)
    steps = _run_then_lost_h() + [lambda m, p: (p.clear(), p.update("a" + key))]
    _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(REFUSED) == 1
    for text in OLD_REFUSALS:
        assert text not in out, text
    after = _after_hold(mcu)
    assert _whole_zero(after[0]), after  # the whole zero frame: it aborts the run
    assert _sent(after) == [], after


# --- item 3: 0 with the hips not home (M9-3) ----------------------------------------------------------


def test_3_zero_after_a_run_with_the_hips_not_home(monkeypatch, capsys):
    """9 starts a run, SPACE (False), then 0 held to the end. The fake's default joints ({}):
    no hall hip has a position, which the hip check counts as not home."""
    mcu = _HoldAnswerMcu(False)
    steps = _run_then_lost_h() + [lambda m, p: (p.discard(" "), p.add("0"))]
    _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(REFUSED) == 1
    assert HIP_NOTE not in out
    after = _after_hold(mcu)
    assert _whole_zero(after[0]), after
    assert _sent(after) == [], after


# --- item 4: Ctrl-C's H (M9-4) ------------------------------------------------------------------------


@pytest.mark.parametrize("silent", [False, True], ids=["fresh", "silent"])
@pytest.mark.parametrize("answer", [True, False], ids=["whole", "lost"])
def test_4_ctrl_c_sends_h_then_closes(monkeypatch, answer, silent):
    """A whole or a lost SPACE, then Ctrl-C (KeyboardInterrupt from the fake sleep), with FRONT
    fresh or silent when it comes. Not run per key."""
    mcu = _HoldAnswerMcu(answer)
    mcu.joints = _home_joints()
    mcu.close = lambda: mcu.events.append(("close",))  # the fake's own close() records nothing

    def ctrl_c(m, p):
        m.fresh = not silent
        raise KeyboardInterrupt

    steps = [lambda m, p: p.discard(" "), ctrl_c]
    try:
        returned = _run_menu(monkeypatch, steps, initial_pressed={" "}, mcu=mcu)
    except KeyboardInterrupt:  # only under a broken handler; fail here, do not stop pytest
        pytest.fail("main() let KeyboardInterrupt out")
    assert returned is mcu
    assert len(_holds(mcu.events)) == 2  # SPACE's, then Ctrl-C's
    assert mcu.events[-2:] == [("hold",), ("close",)], mcu.events[-4:]
    assert mcu.events.count(("close",)) == 1


# --- item 5: a jog key does not clear the owed state (M9-5) -----------------------------------------


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_5_a_jog_key_does_not_clear_it(monkeypatch, capsys, key):
    """SPACE (False), q held one pass, released one pass, then the key held to the end."""
    mcu = _mcu()
    _run_menu(monkeypatch, _passes("q", "", key), initial_pressed={" "}, mcu=mcu)
    out = capsys.readouterr().out
    after = _after_hold(mcu)
    assert _jog_frame(after[0]), after
    assert out.count(REFUSED) == 1
    assert _sent(after) == [], after


# --- item 9: SPACE during silence, and SPACE held with a refused key ----------------------------------


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_9a_an_h_lost_while_front_is_silent_is_owed(monkeypatch, capsys, key):
    """One idle pass; FRONT silent and SPACE (False); then SPACE released, FRONT fresh again and
    the key held to the end."""
    mcu = _mcu()
    steps = [
        lambda m, p: (p.add(" "), setattr(m, "fresh", False)),
        lambda m, p: (p.clear(), p.add(key), setattr(m, "fresh", True)),
    ]
    _run_menu(monkeypatch, steps, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(NOT_WHOLE) == 1
    assert out.count(REFUSED) == 1
    assert _sent(_after_hold(mcu)) == []


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_9b_a_whole_h_while_front_is_silent_goes_out_and_clears_it(monkeypatch, capsys, key):
    """SPACE (False) with fresh frames; SPACE released, FRONT silent and the answer True; SPACE
    again; then SPACE released, FRONT fresh and the key held to the end."""
    mcu = _mcu()
    steps = [
        lambda m, p: (p.clear(), setattr(m, "fresh", False), setattr(m, "h_answer", True)),
        lambda m, p: p.add(" "),
        lambda m, p: (p.clear(), p.add(key), setattr(m, "fresh", True)),
    ]
    _run_menu(monkeypatch, steps, initial_pressed={" "}, mcu=mcu)
    out = capsys.readouterr().out
    assert len(_holds(mcu.events)) == 3  # the lost one, the whole one, ESC's
    assert out.count(NOT_WHOLE) == 1
    assert REFUSED not in out
    sent = _sent(_after_hold(mcu, nth=2))
    assert [e[0] for e in sent] == [OWN_SEND[key]], sent  # exactly one: the key's own


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_9c_space_held_with_a_refused_key_still_sends_its_h(monkeypatch, capsys, key):
    """SPACE (False), released one pass, then SPACE and the key held together to the end (the
    answer stays False)."""
    mcu = _mcu()
    _run_menu(monkeypatch, _passes("", " " + key), initial_pressed={" "}, mcu=mcu)
    out = capsys.readouterr().out
    assert out.count(NOT_WHOLE) == 2
    assert REFUSED not in out
    after = _after_hold(mcu)
    assert len(_holds(after)) == 2  # that pass's H, then ESC's
    assert _sent(after) == [], after
