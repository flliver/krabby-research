"""firmware.gui.calibration_logic: the GUI's and the menu's decisions, no tkinter needed."""

import math
import subprocess
import sys

import pytest

pytest.importorskip("serial")

from firmware.gui import calibration_logic as logic
from firmware.gui.calibration_logic import (
    CalibrationChoice,
    LeftOut,
    NoLegsSelected,
    arming_reason,
    cal_log_class,
    choice_command,
    choice_from_dialog,
    choice_summary,
    classify_notice,
    decide_neutral,
    filter_cal_log,
    hip_is_home,
    hip_positions,
    hip_report,
    left_out_joints,
    legs_from_checks,
    neutral_refusal_message,
    notice_text,
    parse_left_out,
    version_summary,
    watchdog_summary,
)
from firmware.krabby_mcu import LEG_NAMES

ALL = {leg: True for leg in LEG_NAMES}
HIPS = logic.HIP_NAMES


def _positions(**overrides):
    base = {name: 0.30 for name in HIPS}
    base.update(overrides)
    return base


class TestImportsNoTk:
    def test_module_imports_without_tkinter(self):
        code = (
            "import sys\n"
            "sys.modules['tkinter'] = None\n"  # any tkinter import now raises ImportError
            "import firmware.gui.calibration_logic\n"
            "print('ok')\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=None
        )
        assert out.stdout.strip() == "ok", out.stderr


class TestLegsFromChecks:
    def test_all_ticked_is_none(self):
        assert legs_from_checks(ALL) is None

    def test_some_ticked_in_wire_order(self):
        checks = dict(ALL, FR=False, RL=False, ML=False, MR=False)
        assert legs_from_checks(checks) == ("FL", "RR")

    def test_one_ticked(self):
        assert legs_from_checks({leg: leg == "MR" for leg in LEG_NAMES}) == ("MR",)

    def test_none_ticked_raises(self):
        with pytest.raises(NoLegsSelected) as exc:
            legs_from_checks({leg: False for leg in LEG_NAMES})
        assert str(exc.value) == "tick at least one leg to calibrate"
        assert isinstance(exc.value, ValueError)

    def test_empty_mapping_counts_as_none_ticked(self):
        with pytest.raises(NoLegsSelected):
            legs_from_checks({})

    def test_missing_legs_count_as_unticked(self):
        assert legs_from_checks({"FL": True, "FR": True}) == ("FL", "FR")


class TestChoice:
    def test_default_dialog_is_the_bare_run(self):
        choice = choice_from_dialog("128", False, ALL)
        assert choice == CalibrationChoice(128, None, None)
        assert choice_command(choice) == "C 128"

    def test_curl_only_and_legs(self):
        checks = dict(ALL, FL=False)
        choice = choice_from_dialog(" 150 ", True, checks)
        assert choice == CalibrationChoice(150, "SEEK", ("FR", "RL", "ML", "RR", "MR"))
        assert choice_command(choice) == "C FR,RL,ML,RR,MR SEEK 150"

    def test_sweep_of_two_legs_command(self):
        choice = CalibrationChoice(150, "SWEEP", ("FL", "RR"))
        assert choice_command(choice) == "C FL,RR SWEEP 150"

    def test_bad_speed_message_names_the_range(self):
        with pytest.raises(ValueError) as exc:
            choice_from_dialog("90", False, ALL)
        assert "110" in str(exc.value) and "150" in str(exc.value)

    def test_bad_speed_is_reported_before_the_missing_legs(self):
        with pytest.raises(ValueError) as exc:
            choice_from_dialog("90", False, {})
        assert not isinstance(exc.value, NoLegsSelected)

    def test_no_legs_with_a_good_speed(self):
        with pytest.raises(NoLegsSelected):
            choice_from_dialog("128", False, {})

    def test_two_field_choices_still_work(self):
        # older callers build CalibrationChoice(pwm, passes)
        assert CalibrationChoice(130, None) == CalibrationChoice(130, None, None)
        assert CalibrationChoice(130, None).legs is None

    def test_summary_line(self):
        assert choice_summary(CalibrationChoice(128, None)) == (
            "started: C 128  (SEEK + SWEEP, all legs, PWM 128)"
        )
        assert choice_summary(CalibrationChoice(150, "SEEK", ("FL", "RR"))) == (
            "started: C FL,RR SEEK 150  (curl only (SEEK), FL,RR, PWM 150)"
        )


class TestCalLog:
    def test_filter_keeps_only_cal_lines_in_order(self):
        lines = ["CAL ROBOT START", "SENS FRONT FLHL:E", "ERR STALL FLHL", "CAL FRONT MOVE FLKL curl", "", "CALX"]
        assert filter_cal_log(lines) == ["CAL ROBOT START", "CAL FRONT MOVE FLKL curl"]

    @pytest.mark.parametrize(
        "line,cls",
        [
            ("CAL ROBOT DONE passes=SEEK,SWEEP legs=FL", "done"),
            ("CAL ROBOT FAIL FRONT: FLHL no motion", "fail"),
            ("CAL ROBOT ABORTED H", "fail"),
            ("CAL ROBOT ERROR watchdog stopped: send H first", "fail"),
            ("CAL ROBOT BUSY", "fail"),
            ("CAL FRONT FAIL FLKL travel 800 edges, outside 765-801: stopped before the park, inspect", "fail"),
            ("CAL LEFT ABORTED W", "fail"),
            ("CAL FRONT WARN FLHL left out at 812 edges: jog it to its curl end", "warn"),
            ("CAL FRONT WARN FLKL travel 780 edges, outside 765-801: T and Neutral off by -3", "warn"),
            ("CAL LEFT WARN RLKL nudged out, not driven back: jog it to its curl end", "warn"),
            ("CAL FRONT KNEE FLKL home=0 sw=-780 travel=780 park=513 pwm=128 (nominal 777)", ""),
            ("CAL FRONT PARK FLKL fromSwitch=513", ""),
            ("CAL FRONT END FLHL curl by=switch", ""),
            ("CAL FRONT PASS SEEK pwm=128 legs=RL", ""),
            ("CAL ROBOT START pwm=128 passes=SEEK legs=FL", ""),
            ("", ""),
            (None, ""),
        ],
    )
    def test_highlight_class(self, line, cls):
        assert cal_log_class(line) == cls


class TestLeftOut:
    def test_left_out_line(self):
        item = parse_left_out("CAL FRONT WARN FLHL left out at 812 edges: jog it to its curl end")
        assert item == LeftOut("FRONT", "FLHL", "left out", 812)

    def test_negative_and_odd_positions(self):
        assert parse_left_out("CAL LEFT WARN RLKL left out at -264 edges: jog it").edges == -264
        assert parse_left_out("CAL LEFT WARN RLKL left out at ? edges").edges is None

    def test_nudged_out_line(self):
        item = parse_left_out(
            "CAL RIGHT WARN MRKL nudged out, not driven back: jog it to its curl end"
        )
        assert item == LeftOut("RIGHT", "MRKL", "nudged out", None)

    @pytest.mark.parametrize(
        "line",
        [
            None,
            "",
            "CAL FRONT WARN FLKL travel 780 edges, outside 765-801: T and Neutral off by -3",
            "CAL FRONT WARN FLHL home moved by 12",
            "CAL FRONT FAIL FLHL left out at 812",
            "WARN T clamped FLHL (to its limits)",
            "CAL ROBOT FAIL FRONT: x",
            "CAL FRONT WARN FLHL left",
        ],
    )
    def test_other_lines_are_none(self, line):
        assert parse_left_out(line) is None

    def test_latest_line_per_joint_wins(self):
        found = left_out_joints(
            [
                "CAL FRONT WARN FLHL left out at 812 edges: jog it",
                "CAL FRONT MOVE FLHL x",
                "CAL FRONT WARN FLHL left out at 790 edges: jog it",
                "CAL LEFT WARN RLKL nudged out, not driven back: jog it",
            ]
        )
        assert list(found) == ["FLHL", "RLKL"]
        assert found["FLHL"].edges == 790

    def test_text(self):
        text = logic.left_out_text(
            [LeftOut("FRONT", "FLHL", "left out", 812), LeftOut("LEFT", "RLKL", "nudged out", None)]
        )
        assert text == "FLHL at 812 edges, RLKL nudged out"


class TestHipHome:
    def test_limit_is_560_of_1069(self):
        assert logic.HIP_RANGE_EDGES == 1069
        assert hip_is_home(560 / 1069)
        assert hip_is_home(0.0)
        assert hip_is_home(0.30)
        assert not hip_is_home(561 / 1069)
        assert not hip_is_home(0.711)  # the X1 limit is not "home"
        assert not hip_is_home(1.0)

    @pytest.mark.parametrize("pos", [None, math.nan, math.inf, -math.inf, "x", object()])
    def test_unknown_is_not_home(self, pos):
        assert not hip_is_home(pos)

    def test_six_hips_in_joint_order(self):
        assert HIPS == ("FLHL", "FRHL", "RLHL", "MLHL", "RRHL", "MRHL")

    def test_positions_from_an_sdk_joints_dict(self):
        from types import SimpleNamespace

        joints = {name: SimpleNamespace(pos=0.4) for name in HIPS}
        joints["FLHL"] = SimpleNamespace(pos=math.nan)
        del joints["MRHL"]
        pos = hip_positions(joints)
        assert pos["FRHL"] == 0.4
        assert pos["FLHL"] is None  # nan -> no position
        assert pos["MRHL"] is None
        assert hip_positions(None) == {name: None for name in HIPS}
        assert hip_positions(object()) == {name: None for name in HIPS}

    def test_report_skips_pot_hips(self):
        report = hip_report(_positions(FLHL=0.9), {"FLHL": "P"})
        assert [h.name for h in report] == [n for n in HIPS if n != "FLHL"]

    def test_report_edges(self):
        report = {h.name: h for h in hip_report(_positions(FRHL=0.80, RLHL=None))}
        assert report["FRHL"].edges == 855 and not report["FRHL"].home
        assert report["RLHL"].edges is None and not report["RLHL"].home
        assert report["FLHL"].home


class TestArmingReason:
    @pytest.mark.parametrize(
        "line,reason",
        [
            ("CAL ROBOT FAIL FRONT: FLHL no motion", logic.ARM_RUN_FAILED),
            ("CAL ROBOT FAIL LEFT: ABORTED W", logic.ARM_RUN_FAILED),
            ("CAL ROBOT ABORTED H", logic.ARM_RUN_ABORTED),
            ("CAL ROBOT DONE passes=SEEK legs=FL", None),
            ("CAL ROBOT ERROR watchdog stopped: send H first", None),
            ("CAL ROBOT BUSY", None),
            ("CAL FRONT FAIL FLHL stuck", None),  # a board line is not the run's end
            ("CAL LEFT ABORTED H", None),
            ("", None),
            (None, None),
        ],
    )
    def test_reason(self, line, reason):
        assert arming_reason(line) == reason


class TestDecideNeutral:
    def test_unarmed_is_always_allowed(self):
        d = decide_neutral(False, _positions(FLHL=0.95, RRHL=None))
        assert d.allowed and d.message == "" and d.blocking == ()

    def test_armed_with_every_hip_home_is_allowed(self):
        d = decide_neutral(True, _positions())
        assert d.allowed and d.blocking == ()

    def test_armed_blocks_on_a_hip_past_560(self):
        d = decide_neutral(True, _positions(FLHL=0.80), reason=logic.ARM_HOLD_ALL)
        assert not d.allowed
        assert d.blocking == ("FLHL",)
        assert d.message.startswith("Neutral refused after Hold All: a hip may still be out.")
        assert "FLHL at 855 counts" in d.message

    def test_armed_blocks_on_a_hip_with_no_position(self):
        d = decide_neutral(True, _positions(MLHL=None))
        assert not d.allowed and d.blocking == ("MLHL",)
        assert "MLHL no position" in d.message

    def test_every_blocking_hip_is_named_in_joint_order(self):
        d = decide_neutral(True, _positions(MRHL=0.9, FRHL=0.7, RLHL=None))
        assert d.blocking == ("FRHL", "RLHL", "MRHL")
        assert d.message.index("FRHL") < d.message.index("RLHL") < d.message.index("MRHL")

    def test_missing_telemetry_is_not_home(self):
        d = decide_neutral(True, {})
        assert not d.allowed and len(d.blocking) == 6

    def test_boundary(self):
        assert decide_neutral(True, _positions(FLHL=560 / 1069)).allowed
        assert not decide_neutral(True, _positions(FLHL=560.5 / 1069)).allowed

    def test_left_out_joints_are_named(self):
        left = left_out_joints(
            [
                "CAL FRONT WARN FLHL left out at 812 edges: jog it to its curl end",
                "CAL LEFT WARN RLKL nudged out, not driven back: jog it to its curl end",
            ]
        )
        d = decide_neutral(True, _positions(FLHL=812 / 1069), left_out=left)
        assert "The run left out: FLHL at 812 edges, RLKL nudged out." in d.message

    def test_message_never_offers_hold_all(self):
        d = decide_neutral(True, _positions(FLHL=0.9), reason=logic.ARM_RUN_FAILED)
        for phrase in ("press Hold All", "Hold All to", "or Hold All", "use Hold All"):
            assert phrase not in d.message
        assert "Retract until its switch stops it" in d.message
        assert "Calibrate > Curl only" in d.message
        assert "560 counts or less" in d.message

    def test_reasons_appear_in_the_message(self):
        for reason in (
            logic.ARM_RUN_FAILED,
            logic.ARM_RUN_ABORTED,
            logic.ARM_HOLD_ALL,
            logic.ARM_JOG_ABORT,
        ):
            assert f"after {reason}" in decide_neutral(True, _positions(FLHL=0.9), reason=reason).message

    def test_pot_hips_do_not_block(self):
        d = decide_neutral(True, _positions(FLHL=0.95), states={"FLHL": "P"})
        assert d.allowed

    def test_message_function_without_a_reason(self):
        hips = [h for h in hip_report(_positions(FLHL=0.9)) if not h.home]
        text = neutral_refusal_message(hips)
        assert text.startswith("Neutral refused: a hip may still be out.")


class TestWatchdogSummary:
    @staticmethod
    def _status(**overrides):
        base = {
            role: {"enabled": True, "timeout_ms": 750, "state": "idle", "cal": "on", "fw": "x"}
            for role in ("FRONT", "LEFT", "RIGHT")
        }
        for role, patch in overrides.items():
            if patch is None:
                del base[role]
            else:
                base[role] = dict(base[role], **patch)
        return base

    def test_all_on_and_running(self):
        assert watchdog_summary(self._status(), True) == (
            "Watchdog: on, 750 ms, FRONT LEFT RIGHT; keep-alive running",
            "ok",
        )

    def test_all_on_but_the_thread_is_dead(self):
        text, level = watchdog_summary(self._status(), False)
        assert text.endswith("keep-alive NOT running") and level == "bad"

    def test_no_lines_at_all_is_old_firmware(self):
        text, level = watchdog_summary({}, False)
        assert "none (old firmware)" in text and "no keep-alive" in text
        assert level == "warn"

    def test_a_missing_follower_is_named(self):
        text, level = watchdog_summary(self._status(LEFT=None), False)
        assert "no answer from LEFT" in text and "no keep-alive" in text
        assert level == "warn"

    def test_a_compiled_out_board(self):
        text, level = watchdog_summary(self._status(RIGHT={"enabled": False}), False)
        assert "watchdog compiled out on RIGHT" in text and level == "warn"

    def test_different_firmware_is_called_out(self):
        text, level = watchdog_summary(self._status(LEFT={"fw": "old"}), True)
        assert "boards run different firmware" in text and "LEFT old" in text
        assert level == "warn"

    def test_a_stopped_board_is_bad(self):
        text, level = watchdog_summary(self._status(FRONT={"state": "stopped"}), True)
        assert "FRONT STOPPED: press Hold All" in text and level == "bad"


class TestVersionSummary:
    GOOD = "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br abc1234-REV3|abc1234-REV3|abc1234-REV3"

    def test_all_rev3(self):
        text, level = version_summary(self.GOOD)
        assert text == (
            "Version: FRONT hallcal-1130 REV3 | LEFT hallcal-1130 REV3 | RIGHT hallcal-1130 REV3"
        )
        assert level == "ok"

    def test_no_reply(self):
        assert version_summary(None) == ("Version: no reply to V", "warn")
        assert version_summary("garbage")[1] == "warn"

    def test_a_follower_on_old_firmware_has_no_rev_suffix(self):
        reply = "VER hallcal-1130|hallcal-1125|hallcal-1130 b|b|b abc-REV3|6cb51640|abc-REV3"
        text, level = version_summary(reply)
        assert level == "warn"
        assert "LEFT has no -REV suffix" in text and "boards run different versions" in text

    def test_a_rev2_board(self):
        reply = "VER v|v|v b|b|b abc-REV2|abc-REV3|abc-REV3"
        text, level = version_summary(reply)
        assert "FRONT is Rev 2, expected Rev 3" in text and level == "warn"

    def test_a_missing_board(self):
        text, level = version_summary("VER v|v|- b|b|- abc-REV3|abc-REV3|-")
        assert "RIGHT not reporting" in text and level == "warn"

    def test_a_single_board_reply(self):
        text, level = version_summary("VER dev-local dev-local dev-local-REV3")
        assert "LEFT not reporting" in text and level == "warn"


class TestNotices:
    TRIP = "ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm"

    def test_classification(self):
        assert classify_notice(self.TRIP) == "stop"
        assert classify_notice("ERR WDOG LEFT stopped: T refused, send H") == "stop"
        assert classify_notice("ERR T refused FLHL (hip limit 760)") == "stop"
        assert classify_notice("ERR T refused FLKL (hip FLHL left out at 812: jog it home)") == "stop"
        assert classify_notice("ERR J refused FLKL (hip FLHL left out at 812: jog it home)") == "stop"
        assert classify_notice("ERR T refused FLHL (no position)") == "stop"
        assert classify_notice("ERR STALL FLHL") == "stop"
        assert classify_notice("WARN T clamped FLHL (to its limits)") == "report"
        assert classify_notice("CAL ROBOT DONE") == ""
        assert classify_notice("") == ""
        assert classify_notice(None) == ""

    def test_relay_overflow_is_a_report_during_c_and_a_stop_otherwise(self):
        line = "ERR FWD LEFT: line overflow (>337 B), discarded"
        assert logic.is_relay_loss(line)
        assert classify_notice(line, calibrating=True) == "report"
        assert classify_notice(line, calibrating=False) == "stop"
        assert not logic.is_relay_loss("ERR FWD LEFT: something else")

    def test_trip_text_points_at_h(self):
        text, level = notice_text(self.TRIP)
        assert text.startswith(self.TRIP) and "press Hold All (H) to re-arm" in text
        assert level == "bad"

    def test_latched_refusals_point_at_h(self):
        text, _ = notice_text("ERR WDOG RIGHT stopped: jog refused, send H")
        assert "press Hold All (H) to re-arm" in text

    def test_overflow_during_c_says_the_run_carries_on(self):
        text, level = notice_text("ERR FWD RIGHT: line overflow (>337 B), discarded", True)
        assert "relay loss, not a board fault" in text and level == "warn"

    def test_clamp_is_a_warning(self):
        assert notice_text("WARN T clamped FLHL (to its limits)") == (
            "WARN T clamped FLHL (to its limits)",
            "warn",
        )

    def test_watchdog_trip_detector(self):
        assert logic.is_watchdog_trip(self.TRIP)
        assert not logic.is_watchdog_trip("ERR WDOG LEFT stopped: T refused, send H")

    def test_cut_short_t_says_every_board_is_held(self):
        line = "ERR T refused (line cut short): send each line in one write"
        text, level = notice_text(line)
        assert text.startswith(line) and "every board is held" in text and level == "bad"
