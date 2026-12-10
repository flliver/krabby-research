"""Round 7, item 6: while FRONT's telemetry is stale the menu sends one whole zero frame when a
joint is still driven (a held or just-released jog key, or a live Neutral), and nothing else."""

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu
from firmware import krabby_mcu
from tests.unit.firmware.test_fw3_round6_hosts import _SilentGateMcu
from tests.unit.firmware.test_main_menu_calibration import _on, _run_menu

NEUTRAL = {"FLHL": 0.5, "FLKL": 0.25}


def _mcu(fresh=True, answers=None):
    mcu = _SilentGateMcu([_on()] if answers is None else answers, fresh=fresh)
    mcu.neutral = (dict(NEUTRAL), [])
    return mcu


def _go(monkeypatch, mcu, *edits, initial=()):
    """Run the menu; ``edits[i]`` is applied after pass i (it may add or drop keys, or set
    ``m.fresh``). Returns the events of each pass: pass i is edits[i]'s predecessor."""
    marks = []

    def step(edit):
        def run(m, p):
            m.events.append(("mark", len(marks)))
            marks.append(None)
            edit(m, p)

        return run

    _run_menu(monkeypatch, [step(e) for e in edits], initial_pressed=set(initial), mcu=mcu)
    passes, cur = [], []
    for ev in mcu.events:
        if ev[0] == "mark":
            passes.append(cur)
            cur = []
        else:
            cur.append(ev)
    return passes  # events after the last mark (the ESC H) are dropped


def _zero(frame):
    return len(frame) == 18 and not any(frame.values())


def _frames(events):
    return [e[1] for e in events if e[0] == "jog"]


def _ts(events):
    return [e for e in events if e[0] == "T"]


def stale(m, p):
    m.fresh = False


def fresh(m, p):
    m.fresh = True


def nothing(m, p):
    pass


def release(*keys):
    return lambda m, p: [p.discard(k) for k in keys]


def both(*edits):
    return lambda m, p: [e(m, p) for e in edits]


class TestAJogKeyStillDriven:
    # Round 8, item 5 (spec S7-4): also with an empty watchdog status (old firmware).
    @pytest.mark.parametrize("answers", [[_on()], []], ids=["watchdog_on", "no_status"])
    def test_a_held_key_gets_one_whole_zero_frame_on_the_silence_pass_and_none_after(self, monkeypatch, answers):
        passes = _go(monkeypatch, _mcu(answers=answers), stale, nothing, nothing, nothing, initial="q")
        assert [f["FLKL"] for f in _frames(passes[0])] == [menu.JOG_PWM]  # fresh: the key's frame
        zero = _frames(passes[1])
        assert len(zero) == 1 and _zero(zero[0])  # the silence pass: one whole zero frame
        assert all(_frames(p) == [] for p in passes[2:])  # none after while silent

    def test_a_key_released_as_silence_begins_gets_one_zero_frame(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(), both(stale, release("q")), nothing, nothing, initial="q")
        assert [len(_frames(p)) for p in passes] == [1, 1, 0]
        assert _zero(_frames(passes[1])[0])

    def test_frames_back_with_the_key_held_send_its_frame_again(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(), stale, nothing, fresh, nothing, initial="q")
        assert _zero(_frames(passes[1])[0]) and _frames(passes[2]) == []  # silent: nothing more
        back = _frames(passes[3])
        assert back and back[0]["FLKL"] == menu.JOG_PWM

    def test_a_zero_frame_is_not_repeated_by_a_second_silent_spell_with_nothing_driven(self, monkeypatch):
        # silent, zeroed; frames back with nothing held; silent again: nothing was driven
        passes = _go(monkeypatch, _mcu(), stale, nothing, both(fresh, release("q")), stale, nothing, nothing, initial="q")
        assert len(_frames(passes[1])) == 1 and _zero(_frames(passes[1])[0])
        assert len(_frames(passes[3])) == 1  # fresh again: the ordinary idle frame
        assert _frames(passes[4]) == [] and _frames(passes[5]) == []  # silent, nothing was driven


class TestNeutralStillLive:
    def test_neutral_then_silence_sends_one_zero_frame_when_0_is_released(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(), both(stale, release("0")), nothing, nothing, initial="0")
        assert len(_ts(passes[0])) == 1  # the Neutral T went while fresh
        assert _frames(passes[0]) == []
        zero = _frames(passes[1])
        assert len(zero) == 1 and _zero(zero[0])
        assert all(_frames(p) == [] for p in passes[2:])

    def test_a_neutral_started_during_silence_stops_on_the_first_pass_after_0_is_released(self, monkeypatch):
        mcu = _mcu(fresh=False)
        passes = _go(monkeypatch, mcu, release("0"), nothing, nothing, nothing, initial="0")
        assert len(_ts(passes[0])) == 1 and _frames(passes[0]) == []
        assert len(_frames(passes[1])) == 1 and _zero(_frames(passes[1])[0])
        assert _frames(passes[2]) == [] and _frames(passes[3]) == []

    def test_neutral_re_sent_after_a_zero_frame_in_the_same_silence_is_stopped_again(self, monkeypatch):
        mcu = _mcu(fresh=False)
        passes = _go(
            monkeypatch, mcu,
            release("0"), nothing, lambda m, p: p.add("0"), release("0"), nothing, nothing,
            initial="0",
        )
        assert len(_frames(passes[1])) == 1  # first Neutral stopped
        assert _frames(passes[2]) == []
        assert len(_ts(passes[3])) == 1 and _frames(passes[3]) == []  # re-sent during silence
        assert len(_frames(passes[4])) == 1 and _zero(_frames(passes[4])[0])  # and stopped again
        assert _frames(passes[5]) == []

    def test_held_0_through_the_onset_and_three_more_passes_keeps_its_t_lines_with_no_zero_frame(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(), stale, nothing, nothing, nothing, release("0"), nothing, nothing, initial="0")
        for i in range(5):  # the fresh pass, the onset pass and three more
            assert len(_ts(passes[i])) == 1, i
            assert _frames(passes[i]) == [], i  # no zero frame between the T lines
        assert _ts(passes[5]) == [] and _ts(passes[6]) == []
        zero = _frames(passes[5])
        assert len(zero) == 1 and _zero(zero[0])  # 0 released while still silent: exactly one
        assert _frames(passes[6]) == []

    def test_the_accepted_0_alone_never_sends_a_zero_frame_in_silence(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(fresh=False), nothing, nothing, nothing, initial="0")
        assert all(_frames(p) == [] for p in passes)
        assert all(len(_ts(p)) == 1 for p in passes)


class TestNothingDriven:
    def test_idle_then_silence_sends_no_frame(self, monkeypatch):
        passes = _go(monkeypatch, _mcu(), stale, nothing, nothing)
        assert len(_frames(passes[0])) == 1 and _zero(_frames(passes[0])[0])  # the fresh idle frame
        assert _frames(passes[1]) == [] and _frames(passes[2]) == []  # silence: nothing was driven

    def test_silent_from_the_start_with_nothing_held_sends_no_frame(self, monkeypatch):
        mcu = _mcu(fresh=False)
        _go(monkeypatch, mcu, nothing, nothing, nothing)
        assert mcu.jog_frames() == []
        assert ("T", NEUTRAL) not in mcu.events

    def test_the_silent_note_is_still_printed_once(self, monkeypatch, capsys):
        _go(monkeypatch, _mcu(), stale, nothing, nothing, initial="q")
        assert capsys.readouterr().out.count(krabby_mcu.FRONT_SILENT_TEXT) == 1
