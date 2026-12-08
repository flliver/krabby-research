"""fw3 round 6 (HOST_REVIEW_5.md), the GUI's and the menu's parts: item 2 (the live run,
tk-free), item 3 (a silent FRONT: no re-check, no frame; H still goes), item 7 (the
menu's calibration watch), item 8 (the knee guard), item 10 (the notice after Hold All)
and item 11 (the GUI dialog's 150). The GUI itself needs tkinter, which this machine
lacks: its decisions are tested here through the tk-free functions it calls, and its
source is pinned where it wires them."""

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from firmware import __main__ as menu
from firmware import krabby_mcu
from firmware.gui import calibration_logic as logic
from firmware.gui.calibration_logic import (
    calibrate_gate,
    decide_neutral,
    front_silent,
    knee_guard_from_joints,
    knee_guard_note,
    notice_clears_after_recheck,
    run_live,
)
from tests.unit.firmware.fw3_sdk_fakes import AliveThread
from tests.unit.firmware.test_main_menu_calibration import _GateMcu, _on, _run_menu
from tests.unit.firmware.test_fw3_round6_sdk import START, Clock, Port, _feed_at, _sdk, _stop

ROOT = Path(__file__).resolve().parents[3]
APP_SRC = (ROOT / "firmware" / "gui" / "app.py").read_text(encoding="utf-8")


def _edges(n):
    return n / 1069


# --- item 2: the live run ------------------------------------------------------------------


class TestRunLive:
    def test_the_guis_run_state_is_true_after_an_unsolicited_start(self):
        # A START that came within a second of the last automatic hold gets no new H, so
        # the run is live although this window sent no C.
        sdk, clock = _sdk(reader=True)
        _feed_at(sdk, clock, 1000.0, START)  # held: the H ends it
        assert run_live(False, sdk) is False
        _feed_at(sdk, clock, 1000.4, START)  # inside the 1 s re-arm: not held again
        assert sdk.calibration_live is True
        assert run_live(False, sdk) is True
        _stop(sdk)

    def test_a_live_run_refuses_calibrate_and_hold_all_ends_it(self):
        sdk, clock = _sdk(reader=True)
        sdk.send_command_calibrate()
        _feed_at(sdk, clock, 1000.1, START)  # then FRONT resets: no end line comes
        assert run_live(False, sdk) is True
        assert not calibrate_gate(calibrating=run_live(False, sdk)).allowed
        sdk.send_command_joints_hold()  # Hold All
        assert run_live(False, sdk) is False
        assert calibrate_gate(calibrating=run_live(False, sdk)).allowed
        _stop(sdk)

    def test_the_own_run_keeps_counting(self):
        assert run_live(True, SimpleNamespace()) is True
        assert run_live(False, SimpleNamespace()) is False

    def test_the_gui_uses_it_and_the_run_end_helper(self):
        assert "return run_live(self._own_run_in_progress(), self._mcu)" in APP_SRC
        assert "end = calibration_run_end(lines)" in APP_SRC


# --- item 3: a silent FRONT ------------------------------------------------------------------


class _SilentGateMcu(_GateMcu):
    def __init__(self, *a, fresh=False, **kw):
        super().__init__(*a, **kw)
        self.fresh = fresh

    def front_frames_fresh(self):
        return self.fresh


class TestFrontSilent:
    def test_front_silent_reads_the_sdk(self):
        assert front_silent(SimpleNamespace(front_frames_fresh=lambda: False)) is True
        assert front_silent(SimpleNamespace(front_frames_fresh=lambda: True)) is False
        assert front_silent(SimpleNamespace()) is False  # an adapter without the check

    def test_the_menu_sends_no_frame_and_no_recheck_while_front_is_silent(self, monkeypatch, capsys):
        mcu = _SilentGateMcu([_on(), _on()])
        steps = [lambda m, p: p.add("q"), lambda m, p: (p.clear(), p.add("k")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert mcu.jog_frames() == []
        # the connect-time query only: K while FRONT is silent sends no C WDOG
        assert mcu.calls.count("query") == 1
        out = capsys.readouterr().out
        assert krabby_mcu.FRONT_SILENT_TEXT in out

    def test_space_still_holds_and_warns(self, monkeypatch, capsys):
        mcu = _SilentGateMcu([_on(), _on()])
        _run_menu(monkeypatch, [lambda m, p: p.clear()], initial_pressed={" "}, mcu=mcu)
        assert ("hold",) in mcu.events
        assert logic.HOLD_WHILE_FRONT_SILENT_NOTE in capsys.readouterr().out

    def test_frames_resume_when_front_is_back(self, monkeypatch):
        mcu = _SilentGateMcu([_on()], fresh=True)
        _run_menu(monkeypatch, [lambda m, p: None] * 2, mcu=mcu)
        assert len(mcu.jog_frames()) >= 2

    def test_the_gui_skips_its_recheck_and_shows_the_state(self):
        assert "if front_silent(self._mcu):\n            # Round 6, item 3: no C WDOG" in APP_SRC
        assert 'self._status_var.set(f"{FRONT_SILENT_TEXT}{suffix}")' in APP_SRC
        assert "self._show_note(HOLD_WHILE_FRONT_SILENT_NOTE)" in APP_SRC


# --- item 7: the menu's calibration watch -------------------------------------------------------


class _WatchMcu:
    def __init__(self):
        self.lines = []
        self.notice_line_count = 0

    @property
    def cal_line_count(self):
        return len(self.lines)

    def recent_cal_lines(self, limit=None):
        return self.lines[-limit:] if limit else list(self.lines)

    def recent_notice_lines(self, limit=None):
        return []


class TestMenuWatchIgnoresAnErrorDuringTheRun:
    USAGE = "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm]"

    def test_an_error_after_start_is_not_the_end(self):
        mcu = _WatchMcu()
        watch = menu.CalibrationWatch(mcu, clock=lambda: 0.0)
        watch.start()
        mcu.lines += [START, "CAL FRONT MOVE FLKL curl", self.USAGE]
        assert watch.poll() is None and watch.active
        mcu.lines.append("CAL ROBOT DONE passes=SEEK")
        assert watch.poll() == "CAL ROBOT DONE passes=SEEK"

    def test_an_error_before_start_still_ends_it(self):
        mcu = _WatchMcu()
        watch = menu.CalibrationWatch(mcu, clock=lambda: 0.0)
        watch.start()
        mcu.lines.append(self.USAGE)
        assert watch.poll() == self.USAGE


# --- item 8: the knee guard ----------------------------------------------------------------------


def _joints(**pos):
    return {name: SimpleNamespace(pos=p) for name, p in pos.items()}


UNCURL = -200 if krabby_mcu.JOINT_CURL_PWM_SIGN["KL"] > 0 else 200
CURL = -UNCURL


class TestKneeGuard:
    def test_uncurl_refused_at_561_and_allowed_at_560(self):
        assert knee_guard_note("FLKL", 0.525, UNCURL) is not None  # 561 edges
        assert "FLHL" in knee_guard_note("FLKL", 0.525, UNCURL)
        assert knee_guard_note("FLKL", 0.524, UNCURL) is None  # 560 edges

    def test_a_curl_jog_passes_with_the_hip_far_out(self):
        assert knee_guard_note("FLKL", 0.9, CURL) is None

    def test_a_hip_with_no_position_does_not_block(self):
        assert knee_guard_note("FLKL", None, UNCURL) is None
        assert knee_guard_note("FLKL", float("nan")) is None
        assert knee_guard_from_joints("FLKL", {}, UNCURL) is None

    def test_a_knee_t_is_checked_too_and_another_leg_does_not_block(self):
        assert knee_guard_note("FLKL", 0.525) is not None
        assert knee_guard_from_joints("FLKL", _joints(RRHL=0.9), UNCURL) is None
        assert knee_guard_from_joints("FLKL", _joints(FLHL=0.9), UNCURL) is not None
        assert knee_guard_note("FLHL", 0.9, UNCURL) is None  # not a knee

    def test_armed_with_no_position_still_refuses_neutral(self):
        assert not decide_neutral(True, {"FLHL": None}).allowed

    def test_unarmed_neutral_refused_with_a_hip_at_600(self):
        decision = decide_neutral(False, {"RRHL": _edges(600)})
        assert not decision.allowed and decision.blocking == ("RRHL",)
        assert decide_neutral(False, {"RRHL": _edges(560)}).allowed
        assert decide_neutral(False, {"RRHL": None}).allowed  # unknown does not block

    def test_the_menu_frame_zeroes_the_uncurl(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()])
        mcu.joints = _joints(FLHL=0.9)
        key = "a" if UNCURL < 0 else "q"  # FLKL retract (uncurl) on FRONT
        _run_menu(monkeypatch, [lambda m, p: None] * 2, initial_pressed={key}, mcu=mcu)
        frames = mcu.jog_frames()
        assert frames and all(f["FLKL"] == 0 for f in frames)
        assert "FLKL uncurl jog refused" in capsys.readouterr().out

    def test_the_menu_frame_keeps_a_curl(self, monkeypatch):
        mcu = _GateMcu([_on()])
        mcu.joints = _joints(FLHL=0.9)
        key = "q" if UNCURL < 0 else "a"
        _run_menu(monkeypatch, [lambda m, p: None] * 2, initial_pressed={key}, mcu=mcu)
        assert all(f["FLKL"] != 0 for f in mcu.jog_frames())

    def test_the_gui_jog_runs_the_guard(self):
        # Round 7, item 2: the guard also gets the SENS states (a pot hip is skipped).
        assert 'name, getattr(self._mcu, "joints", {}), pwm, states=self._sensor_states()' in APP_SRC


# --- item 10: the notice after Hold All ----------------------------------------------------------


class TestNoticeAfterHoldAll:
    def test_cleared_when_no_board_is_stopped(self):
        assert notice_clears_after_recheck(_on()) is True

    def test_kept_while_a_board_is_stopped(self):
        assert notice_clears_after_recheck(_on(state="stopped")) is False
        status = _on()
        status["LEFT"]["state"] = "stopped"
        assert notice_clears_after_recheck(status) is False

    def test_kept_on_an_empty_answer(self):
        assert notice_clears_after_recheck({}) is False
        assert notice_clears_after_recheck(None) is False

    def test_the_gui_clears_it_only_after_hold_alls_recheck(self):
        assert "if self._recheck_after_hold and notice_clears_after_recheck(self._wdog_status):" in APP_SRC


# --- item 11: the GUI dialog's default speed ----------------------------------------------------


class TestCalibrationSpeed:
    def test_the_host_default_is_150_and_the_firmware_mirror_stays_128(self):
        assert krabby_mcu.HOST_CAL_DEFAULT_PWM == 150
        assert krabby_mcu.CAL_DEFAULT_PWM == 128

    def test_the_dialog_defaults_to_it(self):
        assert "self._speed_var = tk.StringVar(value=str(HOST_CAL_DEFAULT_PWM))" in APP_SRC
        assert krabby_mcu.build_calibrate_command(krabby_mcu.HOST_CAL_DEFAULT_PWM, "SEEK") == "C SEEK 150"


# --- item 9: the menu and the GUI switch QuickEdit off at start -------------------------------


class TestQuickEditAtStart:
    def test_the_menu_calls_it_before_anything_else(self, monkeypatch):
        calls = []
        monkeypatch.setattr(menu, "disable_console_quick_edit", lambda: calls.append("qe"))
        monkeypatch.setattr(menu, "KrabbyMCUSDK", lambda *a, **k: (_ for _ in ()).throw(SystemExit(0)))
        monkeypatch.setattr(menu.sys, "argv", ["krabby-firmware"])
        with pytest.raises(SystemExit):
            menu.main()
        assert calls == ["qe"]

    def test_the_gui_calls_it(self):
        assert "        disable_console_quick_edit()\n" in APP_SRC
