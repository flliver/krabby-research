"""fw3 round 9 (HOST_REVIEW_8.md), the menu, item 2 (M8-1, C3 and S8-1: a host decision).

After a SPACE whose ``H`` answered False, ``K``, ``V``, ``0`` and ``9`` are refused, with
their own note printed once per press, until a later SPACE's ``H`` goes out whole (True, or
None from the STM adapter). A refused key's pass sends what an idle pass sends
(``send_jog_frame()`` with no arguments) and debounces. Jog keys and ESC are unchanged.

FRONT is fresh (the fake's default) unless a case says otherwise. A key "held to the end"
stays down until the script ends, so no idle pass follows it and the frame seen is the
refused pass's own. The cases are the fix list's (a) to (h)."""

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu  # noqa: E402
from tests.unit.firmware import test_fw3_round7_menu_silent as ms  # noqa: E402
from tests.unit.firmware.test_fw3_round8_menu import NOT_WHOLE, _after_first_hold, _HoldAnswerMcu  # noqa: E402
from tests.unit.firmware.test_main_menu_calibration import _home_joints, _run_menu  # noqa: E402

REFUSED = "Refused: the last Hold (H) did not go out whole. Press SPACE again first."
START = "CAL ROBOT START pwm=128 passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR"
KINDS = ("jog", "hold", "query", "V", "T", "cal")
SENT = ("query", "V", "T", "cal")  # what K, V, 0 and 9 send when they are not refused
REFUSED_KEYS = ["k", "v", "0", "9"]


def _mcu(answer=False):
    mcu = _HoldAnswerMcu(answer)
    mcu.joints = _home_joints()  # every hall hip home: at 683360fe a 0 sends its T
    return mcu


def _after_hold(mcu, nth=1):
    """The jog, hold, query, V, T and cal events after the ``nth`` H."""
    events = [e for e in mcu.events if e[0] in KINDS]
    at = [i for i, e in enumerate(events) if e == ("hold",)][nth - 1]
    return events[at + 1:]


def _whole_zero(event):
    return event[0] == "jog" and len(event[1]) == 18 and ms._zero(event[1])


def _sent(events):
    return [e for e in events if e[0] in SENT]


def _run_then_lost_h():
    """9 starts a run (the fake says START), then SPACE answers False."""
    return [
        lambda m, p: (p.discard("9"), m.say(START)),
        lambda m, p: p.add(" "),
    ]


def test_the_note_is_a_module_constant():
    assert menu.HOLD_NOT_WHOLE_REFUSED_TEXT == REFUSED


# --- (a) a run, then idle -----------------------------------------------------------------------


def test_a_a_run_then_idle_gets_the_whole_zero_frame(monkeypatch, capsys):
    mcu = _mcu()
    steps = _run_then_lost_h() + [lambda m, p: p.discard(" "), lambda m, p: None]
    _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
    assert capsys.readouterr().out.count(NOT_WHOLE) == 1
    after = _after_hold(mcu)
    assert _whole_zero(after[0]), after  # the watch stopped: the idle pass aborts the run


# --- (b) a run, then K, V, 0 or 9 held to the end -------------------------------------------------


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_b_a_run_then_a_refused_key(monkeypatch, capsys, key):
    mcu = _mcu()
    steps = _run_then_lost_h() + [lambda m, p: (p.discard(" "), p.add(key))]
    _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
    assert capsys.readouterr().out.count(REFUSED) == 1
    after = _after_hold(mcu)
    assert _sent(after) == [], after  # no query, V, T or second C
    assert _whole_zero(after[0]), after  # the refused pass's own frame


# --- (c) a jogged joint or a live Neutral, then K or 9 held to the end -------------------------------


@pytest.mark.parametrize("start", ["q", "0"])
@pytest.mark.parametrize("key", ["k", "9"])
def test_c_a_live_joint_then_a_refused_key(monkeypatch, capsys, key, start):
    mcu = _mcu()
    steps = [
        lambda m, p: (p.discard(start), p.add(" ")),
        lambda m, p: (p.discard(" "), p.add(key)),
    ]
    _run_menu(monkeypatch, steps, initial_pressed={start}, mcu=mcu)
    assert capsys.readouterr().out.count(REFUSED) == 1
    after = _after_hold(mcu)
    assert _whole_zero(after[0]), after  # all 18 joints, not the one-joint stop frame
    assert _sent(after) == [], after


# --- (d) the state clears on a whole H ---------------------------------------------------------------


@pytest.mark.parametrize("answer", [True, None])
def test_d_a_whole_h_clears_it(monkeypatch, capsys, answer):
    mcu = _mcu()
    steps = [
        lambda m, p: setattr(m, "h_answer", answer),  # SPACE still down: a second H
        lambda m, p: (p.discard(" "), p.add("k")),
        lambda m, p: p.discard("k"),
        lambda m, p: None,
    ]
    _run_menu(monkeypatch, steps, initial_pressed={" "}, mcu=mcu)
    assert REFUSED not in capsys.readouterr().out
    after = [e for e in _after_hold(mcu, nth=2) if e[0] in ("hold", "query")]
    # SPACE's own re-check, then K's: one alone would pass with the state never cleared
    assert after[:2] == [("query",), ("query",)], after


# --- (e) a jog key still works ------------------------------------------------------------------------


def test_e_a_jog_key_still_sends_its_frame(monkeypatch, capsys):
    mcu = _mcu()
    steps = [
        lambda m, p: (p.discard(" "), p.add("q")),
        lambda m, p: p.discard("q"),
        lambda m, p: None,
    ]
    _run_menu(monkeypatch, steps, initial_pressed={" "}, mcu=mcu)
    after = _after_first_hold(mcu)
    assert after[0][0] == "jog" and after[0][1]["FLKL"] == menu.JOG_PWM, after
    assert REFUSED not in capsys.readouterr().out


# --- (f) silence after the lost H: a jogged joint, and a live Neutral ---------------------------------


@pytest.mark.parametrize("start", ["q", "0"])
@pytest.mark.parametrize("key", [None] + REFUSED_KEYS)
def test_f_silence_after_it_gets_one_whole_zero_frame(monkeypatch, capsys, start, key):
    mcu = _mcu()
    steps = [
        lambda m, p: (p.discard(start), p.add(" ")),
        lambda m, p: (p.discard(" "), key and p.add(key), setattr(m, "fresh", False)),
        lambda m, p: None,
        lambda m, p: None,
    ]
    _run_menu(monkeypatch, steps, initial_pressed={start}, mcu=mcu)
    after = _after_hold(mcu)[:-1]  # ESC's H ends the script
    frames = [e for e in after if e[0] == "jog"]
    assert len(frames) == 1 and _whole_zero(frames[0]), after
    assert _sent(after) == [], after
    if key:
        assert capsys.readouterr().out.count(REFUSED) == 1


# --- (g) silence after the lost H: a run ----------------------------------------------------------------


@pytest.mark.parametrize("key", [None] + REFUSED_KEYS)
def test_g_a_run_in_silence_gets_nothing_until_frames_return(monkeypatch, key):
    mcu = _mcu()
    back = {}
    steps = _run_then_lost_h() + [
        lambda m, p: (p.discard(" "), key and p.add(key), setattr(m, "fresh", False)),
        lambda m, p: None,  # silent one more pass
        lambda m, p: (back.setdefault("at", len(m.events)), setattr(m, "fresh", True)),
        lambda m, p: None,
    ]
    _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
    hold_at = mcu.events.index(("hold",))
    silent = [e for e in mcu.events[hold_at + 1:back["at"]] if e[0] in KINDS]
    assert silent == [], silent  # nothing at all while FRONT is silent
    returned = [e for e in mcu.events[back["at"]:] if e[0] in KINDS]
    assert _whole_zero(returned[0]), returned
    assert _sent(returned) == [], returned


# --- (h) once per press ------------------------------------------------------------------------------------


def _count_refusals(monkeypatch, capsys, keys_per_pass):
    """SPACE answers False, then each pass holds exactly the keys named ("" = none)."""
    mcu = _mcu()
    steps = [(lambda keys: lambda m, p: (p.clear(), p.update(keys)))(k) for k in keys_per_pass]
    _run_menu(monkeypatch, steps, initial_pressed={" "}, mcu=mcu)
    assert _sent(_after_hold(mcu)) == []
    return capsys.readouterr().out.count(REFUSED)


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_h_a_key_held_three_passes_prints_once(monkeypatch, capsys, key):
    assert _count_refusals(monkeypatch, capsys, [key, key, key, ""]) == 1


@pytest.mark.parametrize("key", REFUSED_KEYS)
def test_h_a_key_pressed_again_prints_again(monkeypatch, capsys, key):
    assert _count_refusals(monkeypatch, capsys, [key, "", key, ""]) == 2


@pytest.mark.parametrize("first, then", [("k", "v"), ("k", "9"), ("9", "k"), ("v", "k"), ("0", "k"), ("9", "v")])
def test_h_another_refused_key_prints_again(monkeypatch, capsys, first, then):
    assert _count_refusals(monkeypatch, capsys, [first, then, ""]) == 2
