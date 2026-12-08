"""fw3 round 6, item 6 (H3): the Windows menu must not read a key's scan code as a jog key,
and the board select (1 LEFT, 2 RIGHT, 3 FRONT, 4 all 18) is a latch, not a 150 ms hold.

The keyboard menu is driven headlessly (a fake MCU, a fake clock and a scripted key feed)
through the real ``_read_keys``, ``is_pressed`` and ``send_jog_frame``."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu
from tests.unit.firmware.test_main_menu_calibration import _FakeMenuMcu

ROOT = Path(__file__).resolve().parents[3]
SETUP = ROOT / "firmware" / "SETUP.md"

# The real two-character sequences msvcrt.getwch() returns (prefix, scan code), and the
# jog key the scan code would be misread as (the cross-check's table).
SCAN_KEYS = [
    ("Up", "\xe0", "H", "FRKL retract"),
    ("Del", "\xe0", "S", "FLHL retract"),
    ("F10", "\x00", "D", "FLHY retract"),
    ("F7", "\x00", "A", "FLKL retract"),
    ("Home", "\xe0", "G", "FRHL retract"),
    ("PgDn", "\xe0", "Q", "FLKL extend"),
    ("Ins", "\xe0", "R", "FRHY extend"),
    ("Left", "\xe0", "K", "the K re-check"),
]


def _win32_feed(chars):
    """getwch/kbhit stand-ins over a queue of characters."""
    queue = list(chars)

    def getwch():
        return queue.pop(0)

    def kbhit():
        return bool(queue)

    return getwch, kbhit, queue


@pytest.fixture
def keys(monkeypatch):
    """A clean key table and quit flag; the decoder is wired in like win32's _read_keys."""
    monkeypatch.setattr(menu, "_last_seen", {})
    monkeypatch.setattr(menu, "_quit", False)
    monkeypatch.setattr(menu, "_board_select", "front")


def _read_through_decoder(monkeypatch, chars):
    getwch, kbhit, queue = _win32_feed(chars)
    monkeypatch.setattr(menu, "_pending_keys", lambda: menu.decode_win32_keys(getwch, kbhit))
    menu._read_keys()
    return queue


class TestWin32ScanCodes:
    @pytest.mark.parametrize("name,prefix,scan,was", SCAN_KEYS, ids=[k[0] for k in SCAN_KEYS])
    def test_a_function_key_pair_records_nothing(self, monkeypatch, keys, name, prefix, scan, was):
        leftover = _read_through_decoder(monkeypatch, [prefix, scan])
        assert menu._last_seen == {}, f"{name} ({was}) must not become a key"
        assert menu._quit is False
        assert leftover == []  # both characters were consumed
        assert not menu.is_pressed(scan.lower())

    @pytest.mark.parametrize("name,prefix,scan,was", SCAN_KEYS, ids=[k[0] for k in SCAN_KEYS])
    def test_the_decoder_returns_no_character_for_the_pair(self, name, prefix, scan, was):
        getwch, kbhit, queue = _win32_feed([prefix, scan])
        assert menu.decode_win32_keys(getwch, kbhit) == []
        assert queue == []

    def test_a_pair_between_plain_keys_leaves_the_plain_keys(self, monkeypatch, keys):
        _read_through_decoder(monkeypatch, ["q", "\xe0", "H", "w"])
        assert set(menu._last_seen) == {"q", "w"}

    def test_a_plain_q_is_still_recorded(self, monkeypatch, keys):
        _read_through_decoder(monkeypatch, ["q"])
        assert set(menu._last_seen) == {"q"}
        assert menu.is_pressed("q")

    def test_escape_still_quits(self, monkeypatch, keys):
        _read_through_decoder(monkeypatch, ["\x1b"])
        assert menu._quit is True
        assert menu._last_seen == {}

    def test_a_scan_code_that_is_escape_does_not_quit(self, monkeypatch, keys):
        # No scan code is 0x1b, but the second character is never interpreted at all.
        _read_through_decoder(monkeypatch, ["\xe0", "\x1b"])
        assert menu._quit is False

    def test_the_win32_path_of_read_keys_uses_the_decoder(self, monkeypatch, keys):
        """Load the module as win32 would (a fake msvcrt) and drive its own _read_keys."""
        getwch, kbhit, queue = _win32_feed(["\xe0", "H", "\x00", "D", "q"])
        fake_msvcrt = types.SimpleNamespace(getwch=getwch, kbhit=kbhit)
        monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
        monkeypatch.setattr(sys, "platform", "win32")
        spec = importlib.util.spec_from_file_location(
            "firmware_main_win32_probe", Path(menu.__file__)
        )
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        probe._read_keys()
        assert set(probe._last_seen) == {"q"}
        assert queue == []


# ---- the latched board select, driven through the menu loop ----------------------------

T0 = 100.0
LOOP_S = 0.04  # the menu's own sleep per pass


class _TimedMcu(_FakeMenuMcu):
    """Records the clock time of every jog frame."""

    def __init__(self, clock):
        super().__init__()
        self._clock = clock
        self.timed = []

    def send_commands_jog(self, frame):
        self.timed.append((self._clock["now"] - T0, dict(frame)))
        super().send_commands_jog(frame)


def _run(monkeypatch, events, until):
    """Run menu.main() until ``until`` seconds, delivering ``events`` [(t, char)] through
    the real _read_keys at their time (so is_pressed's 150 ms window is the real one)."""
    clock = {"now": T0}
    pending = sorted(events)
    mcu = _TimedMcu(clock)

    def feed():
        out = []
        while pending and pending[0][0] <= clock["now"] - T0 + 1e-9:
            out.append(pending.pop(0)[1])
        return out

    def fake_sleep(seconds):
        clock["now"] += seconds
        if clock["now"] - T0 >= until:
            monkeypatch.setattr(menu, "_quit", True)

    monkeypatch.setattr(menu, "KrabbyMCUSDK", lambda: mcu)
    monkeypatch.setattr(menu, "_pending_keys", feed)
    monkeypatch.setattr(menu, "_last_seen", {})
    monkeypatch.setattr(menu, "_quit", False)
    monkeypatch.setattr(menu.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(menu.time, "sleep", fake_sleep)
    monkeypatch.setattr(menu.sys, "argv", ["krabby-firmware"])
    monkeypatch.setattr(menu.sys, "platform", "win32")  # skip termios setup
    menu.main()
    return mcu


def _typematic(char, start, until, period=0.033):
    """A held key: down at ``start``, then repeating every ``period`` s until ``until``."""
    out, t = [], start
    while t < until:
        out.append((t, char))
        t += period
    return out


def _driven(frame):
    return {name for name, pwm in frame.items() if pwm}


class TestLatchedBoardSelect:
    def test_one_then_a_held_q_drives_left_for_the_whole_two_seconds(self, monkeypatch):
        # 1 goes down at 0 and never repeats (only the last-pressed key repeats); q goes
        # down at 0.30 and repeats every 33 ms until 2 s.
        events = [(0.0, "1")] + _typematic("q", 0.30, 2.0)
        mcu = _run(monkeypatch, events, until=2.0)
        with_q = [(t, f) for t, f in mcu.timed if f["RLKL"] or f["FLKL"]]
        assert with_q, "q was never driven"
        assert with_q[0][0] <= 0.35
        assert with_q[-1][0] >= 1.9  # still driving at the end
        for t, frame in mcu.timed:
            assert frame["FLKL"] == 0, f"FRONT's FLKL driven at {t:.2f} s"
            assert frame["FRKL"] == 0
        # every frame from 0.35 s on drives RLKL (no lapse after the 150 ms window)
        late = [f for t, f in mcu.timed if t >= 0.35]
        assert late and all(f["RLKL"] == menu.JOG_PWM for f in late)
        assert all(_driven(f) == {"RLKL"} for f in late)

    def test_without_a_select_key_it_is_front(self, monkeypatch):
        mcu = _run(monkeypatch, _typematic("q", 0.0, 0.5), until=0.5)
        assert any(f["FLKL"] == menu.JOG_PWM for _, f in mcu.timed)
        assert all(f["RLKL"] == 0 and f["RRKL"] == 0 for _, f in mcu.timed)

    def test_two_selects_right(self, monkeypatch):
        events = [(0.0, "2")] + _typematic("q", 0.2, 1.0)
        mcu = _run(monkeypatch, events, until=1.0)
        late = [f for t, f in mcu.timed if t >= 0.3]
        assert all(_driven(f) == {"RRKL"} for f in late)

    def test_four_selects_all_eighteen_and_three_returns_to_front(self, monkeypatch):
        events = [(0.0, "4")] + _typematic("q", 0.2, 2.0) + [(1.0, "3")]
        mcu = _run(monkeypatch, events, until=2.0)
        during = [f for t, f in mcu.timed if 0.3 <= t < 0.95]
        assert all(_driven(f) == {"FLKL", "RLKL", "RRKL"} for f in during)
        after = [f for t, f in mcu.timed if t >= 1.1]
        assert all(_driven(f) == {"FLKL"} for f in after)

    def test_a_held_select_key_repeating_never_flips_the_selection(self, monkeypatch, capsys):
        events = _typematic("1", 0.0, 1.5) + _typematic("q", 0.1, 1.5)
        mcu = _run(monkeypatch, events, until=1.5)
        late = [f for t, f in mcu.timed if t >= 0.2]
        assert all(_driven(f) == {"RLKL"} for f in late)
        # the change is announced once, not on every repeat
        assert capsys.readouterr().out.count("Board select: LEFT") == 1

    def test_a_change_with_q_held_zeroes_the_board_just_left(self, monkeypatch, capsys):
        events = _typematic("q", 0.0, 1.4) + [(0.50, "1"), (0.90, "2")]
        mcu = _run(monkeypatch, events, until=1.4)
        frames = mcu.timed

        def first_frame_at(t):
            return next(f for ft, f in frames if ft >= t - 1e-9)

        before = [f for t, f in frames if 0.2 <= t < 0.48]
        assert all(f["FLKL"] == menu.JOG_PWM and f["RLKL"] == 0 for f in before)
        # the very first frame at or after the key: FRONT's joint is 0, LEFT's is driven
        changed = first_frame_at(0.50)
        assert changed["FLKL"] == 0 and changed["RLKL"] == menu.JOG_PWM
        # LEFT -> RIGHT: the left joint is zeroed in the first frame after the change
        changed = first_frame_at(0.90)
        assert changed["RLKL"] == 0 and changed["RRKL"] == menu.JOG_PWM
        # the frame still names all 18 joints (that is what carries the zeros)
        assert len(changed) == 18
        out = capsys.readouterr().out
        assert out.count("Board select: LEFT") == 1
        assert out.count("Board select: RIGHT") == 1

    def test_the_start_up_selection_is_front_even_after_a_session_that_left_it_elsewhere(
        self, monkeypatch
    ):
        _run(monkeypatch, [(0.0, "4")], until=0.2)
        assert menu._board_select == "all"
        mcu = _run(monkeypatch, _typematic("q", 0.0, 0.4), until=0.4)
        assert all(_driven(f) <= {"FLKL"} for _, f in mcu.timed)

    def test_esc_still_sends_hold_and_jog_pwm_is_255(self, monkeypatch):
        mcu = _run(monkeypatch, [(0.0, "q"), (0.2, "\x1b")], until=5.0)
        assert mcu.events[-1] == ("hold",)
        assert menu.JOG_PWM == 255


class TestHelpAndDoc:
    def test_the_menu_help_line_names_the_latched_keys(self, monkeypatch, capsys):
        _run(monkeypatch, [], until=0.1)
        out = capsys.readouterr().out
        assert "1 LEFT" in out and "2 RIGHT" in out and "3 FRONT" in out and "4 all 18" in out
        assert "Hold 1" not in out and "No 1/2" not in out

    def test_setup_md_states_the_latched_scheme(self):
        if not SETUP.is_file():
            pytest.skip("firmware/SETUP.md is not in this checkout")
        text = SETUP.read_text(encoding="utf-8")
        bullets = [l for l in text.splitlines() if l.strip().startswith("- Keyboard menu (`python -m firmware`)")]
        assert len(bullets) == 1
        b = bullets[0]
        assert "**Board select is latched, never held:**" in b
        assert "`1` selects LEFT, `2` selects RIGHT, `3` selects FRONT (the start-up default) and `4` selects all 18 joints" in b
        assert "auto-repeat never changes it" in b
        assert "zeroes the joints of the board just left" in b
        assert "`\\x00` or `\\xe0` prefix" in b
        assert "Hold 1" not in b
