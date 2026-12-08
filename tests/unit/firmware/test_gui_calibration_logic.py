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
    def test_unarmed_is_allowed_unless_a_hip_reads_past_560(self):
        d = decide_neutral(False, _positions(FLHL=None, RRHL=None))
        assert d.allowed and d.message == "" and d.blocking == ()
        # Round 6, item 8 (F9): a hip known past 560 refuses Neutral armed or not.
        d = decide_neutral(False, _positions(FLHL=0.95, RRHL=None))
        assert not d.allowed and d.blocking == ("FLHL",)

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
            "Version: FRONT hallcal-1130 abc1234 REV3 | LEFT hallcal-1130 abc1234 REV3 "
            "| RIGHT hallcal-1130 abc1234 REV3"
        )
        assert level == "ok"

    def test_the_commit_token_is_shown_so_a_superseded_hex_is_visible(self):
        # Round 3 (B4): the version tag is reused by every round of a build day; the
        # commit is what tells this round's hex from a superseded one.
        old = "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br f4bbe61b-REV3|f4bbe61b-REV3|f4bbe61b-REV3"
        text, level = version_summary(old)
        assert "FRONT hallcal-1130 f4bbe61b REV3" in text and "abc1234" not in text
        assert level == "ok"  # uniform, so the match gate passes: the operator must read it
        mixed = "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br f4bbe61b-REV3|abc1234-REV3|abc1234-REV3"
        text, level = version_summary(mixed)
        assert "FRONT hallcal-1130 f4bbe61b REV3 | LEFT hallcal-1130 abc1234 REV3" in text
        assert level == "warn"
        # an older build with no -REV suffix still shows what it reports
        text, _ = version_summary("VER a|a|a b|b|b dev-local|dev-local|dev-local")
        assert "FRONT a dev-local (no -REV)" in text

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

    def test_equal_tags_with_different_commits_warn(self):
        reply = "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br f4bbe61b-REV3|c7f305fe-REV3|c7f305fe-REV3"
        text, level = version_summary(reply)
        assert level == "warn"
        assert "boards run different commits (c7f305fe, f4bbe61b)" in text
        assert "boards run different versions" not in text

    def test_commit_without_rev(self):
        from firmware.gui.calibration_logic import commit_without_rev

        assert commit_without_rev("c7f305fe-REV3") == "c7f305fe"
        assert commit_without_rev("dev-local-REV3") == "dev-local"
        assert commit_without_rev("6cb51640") == "6cb51640"
        assert commit_without_rev("abc-REVx") == "abc-REVx"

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


# --- round 2: watchdog state, retries, gates (B1, B4, U03) -----------------------------

from types import SimpleNamespace  # noqa: E402
from unittest.mock import Mock  # noqa: E402

from firmware.gui.calibration_logic import (  # noqa: E402
    Gate,
    apply_watchdog_notices,
    calibrate_gate,
    jog_gate,
    keepalive_gate,
    neutral_gate,
    new_notice_lines,
    recheck_watchdog,
    version_gate,
    versions_match,
)

REV3_OK = "VER hallcal-1130|hallcal-1130|hallcal-1130 b|b|b abc-REV3|abc-REV3|abc-REV3"
REV2_FRONT = "VER hallcal-1130|hallcal-1130|hallcal-1130 b|b|b abc-REV2|abc-REV3|abc-REV3"
OLD_LEFT = "VER hallcal-1130|hallcal-1125|hallcal-1130 b|b|b abc-REV3|6cb51640|abc-REV3"


def _on(state="idle", **override):
    status = {
        r: {"enabled": True, "timeout_ms": 750, "state": state, "fw": "x", "pins": "REV3"}
        for r in ("FRONT", "LEFT", "RIGHT")
    }
    for role, fields in override.items():
        status[role].update(fields)
    return status


class _Sdk:
    """A minimal SDK double for the gates: hips, SENS codes and CAL lines."""

    def __init__(self, hip_pos=0.30, lines=()):
        self.joints = {n: SimpleNamespace(pos=hip_pos) for n in HIPS}
        self._lines = list(lines)

    def recent_cal_lines(self, limit=None):
        return list(self._lines)

    def sensor_states(self):
        return {}


class TestApplyWatchdogNotices:
    TRIP = "ERR WDOG LEFT no host command for 760 ms: motors off, homes kept; send H to re-arm"

    def test_a_trip_turns_that_board_stopped_and_the_readout_red(self):
        after = apply_watchdog_notices(_on(), [self.TRIP])
        assert after["LEFT"]["state"] == "stopped"
        assert after["FRONT"]["state"] == "idle" and after["RIGHT"]["state"] == "idle"
        text, level = watchdog_summary(after, True)
        assert level == "bad" and "LEFT STOPPED: press Hold All" in text

    def test_before_the_notice_it_was_green(self):
        assert watchdog_summary(_on(), True)[1] == "ok"

    def test_a_latched_refusal_also_marks_the_board_stopped(self):
        after = apply_watchdog_notices(_on(), ["ERR WDOG RIGHT stopped: jog refused, send H"])
        assert after["RIGHT"]["state"] == "stopped"

    def test_the_input_is_not_changed_and_other_lines_are_ignored(self):
        status = _on()
        after = apply_watchdog_notices(status, ["WARN T clamped FLHL (to its limits)", "ERR STALL FLHL"])
        assert after == status and after is not status
        apply_watchdog_notices(status, [self.TRIP])
        assert status["LEFT"]["state"] == "idle"

    def test_an_empty_status_stays_empty(self):
        assert apply_watchdog_notices({}, [self.TRIP]) == {}


class TestNewNoticeLines:
    def test_returns_only_the_new_lines_and_the_new_count(self):
        sdk = SimpleNamespace(
            notice_line_count=5, recent_notice_lines=lambda n: ["a", "b", "c", "d", "e"][-n:]
        )
        assert new_notice_lines(sdk, 3) == (["d", "e"], 5)
        assert new_notice_lines(sdk, 5) == ([], 5)
        assert new_notice_lines(sdk, 9) == ([], 9)

    def test_an_sdk_without_the_buffer_gives_nothing(self):
        assert new_notice_lines(object(), 0) == ([], 0)
        assert new_notice_lines(Mock(notice_line_count=Mock()), 0) == ([], 0)


class TestRefusedCLine:
    """F6: ``ERR C refused (line cut short)`` answers a C that started nothing."""

    CUT_C = "ERR C refused (line cut short): send each line in one write"

    def _mcu(self, notices, cal_count=0):
        return SimpleNamespace(
            cal_line_count=cal_count,
            notice_line_count=len(notices),
            recent_notice_lines=lambda n: list(notices)[-n:],
        )

    def test_a_cut_c_since_the_send_is_found(self):
        assert logic.refused_c_line(self._mcu([self.CUT_C]), 0, 0) == self.CUT_C

    def test_only_notices_after_the_send_count(self):
        assert logic.refused_c_line(self._mcu([self.CUT_C]), 0, 1) is None
        mcu = self._mcu(["ERR STALL FLHL", self.CUT_C])
        assert logic.refused_c_line(mcu, 0, 1) == self.CUT_C

    def test_a_cal_line_since_the_send_means_a_run_is_live(self):
        assert logic.refused_c_line(self._mcu([self.CUT_C], cal_count=3), 2, 0) is None

    @pytest.mark.parametrize(
        "line",
        [
            "ERR T refused (line cut short): every board is held",
            "ERR B refused (line cut short): send each line in one write",
            "ERR WDOG FRONT no host command for 760 ms",
            "WARN T clamped FLHL",
        ],
    )
    def test_other_notices_do_not_count(self, line):
        assert logic.refused_c_line(self._mcu([line]), 0, 0) is None

    def test_a_double_without_the_buffers_gives_none(self):
        assert logic.refused_c_line(object(), 0, 0) is None
        assert logic.refused_c_line(Mock(), 0, 0) is None

    def test_the_note_says_nothing_moved(self):
        assert "nothing started and nothing moved" in logic.C_REFUSED_NOTE
        assert logic.arming_reason(self.CUT_C) is None  # no HOST-1 hip check


class TestRecheckWatchdog:
    def _mcu(self, answers, ready=True, running=False):
        mcu = Mock()
        mcu.query_watchdog.side_effect = list(answers)
        mcu.watchdog_ready.return_value = ready
        mcu.keepalive_running = running
        return mcu

    def test_stops_at_the_first_complete_answer_and_starts_the_keepalive(self):
        mcu = self._mcu([_on(), _on()])
        status = recheck_watchdog(mcu)
        assert status == _on() and mcu.query_watchdog.call_count == 1
        mcu.start_keepalive.assert_called_once_with(
            heartbeat_max_age_s=logic.KEEPALIVE_HEARTBEAT_MAX_AGE_S
        )

    def test_the_query_beats_no_heartbeat_unless_the_caller_asks(self):
        # F9: the GUI's worker thread must not mask a hung Tk loop
        mcu = self._mcu([_on()])
        recheck_watchdog(mcu)
        mcu.query_watchdog.assert_called_once_with()
        blocking = self._mcu([_on()])
        recheck_watchdog(blocking, beat_heartbeat=True)
        blocking.query_watchdog.assert_called_once_with(beat_heartbeat=True)

    def test_a_lost_reply_is_retried_up_to_three_times(self):
        mcu = self._mcu([{"FRONT": {}}, {"FRONT": {}, "LEFT": {}}, _on()])
        assert recheck_watchdog(mcu) == _on()
        assert mcu.query_watchdog.call_count == 3
        mcu.start_keepalive.assert_called_once()

    def test_three_misses_leave_the_keepalive_off(self):
        mcu = self._mcu([{}, {}, {}], ready=False)
        assert recheck_watchdog(mcu) == {}
        assert mcu.query_watchdog.call_count == 3
        mcu.start_keepalive.assert_not_called()

    def test_a_running_keepalive_is_not_started_twice(self):
        mcu = self._mcu([_on()], running=True)
        recheck_watchdog(mcu)
        mcu.start_keepalive.assert_not_called()

    def test_an_sdk_without_the_query_gives_an_empty_status(self):
        assert recheck_watchdog(object()) == {}


class TestKeepaliveGate:
    def test_no_status_means_old_firmware_or_not_checked_and_is_allowed(self):
        assert keepalive_gate(None, False, "Jog").allowed
        assert keepalive_gate({}, False, "Calibrate").allowed

    def test_on_and_fed_is_allowed(self):
        assert keepalive_gate(_on(), True, "Neutral").allowed

    @pytest.mark.parametrize("what", ["Calibrate", "Neutral", "Jog"])
    def test_on_without_a_keepalive_is_refused_for_all_three(self, what):
        gate = keepalive_gate(_on(), False, what)
        assert not gate.allowed and gate.reason == "keepalive" and not gate.overridable
        assert gate.message.startswith(f"{what} refused:")
        assert "keep-alive is not running" in gate.message and "0.75 s" in gate.message
        assert "Re-check the watchdog" in gate.message

    def test_one_board_on_is_enough(self):
        status = {"FRONT": {"enabled": False}, "LEFT": {"enabled": True}}
        assert not keepalive_gate(status, False, "Jog").allowed

    def test_all_off_needs_no_keepalive(self):
        status = {r: {"enabled": False} for r in ("FRONT", "LEFT", "RIGHT")}
        assert keepalive_gate(status, False, "Jog").allowed

    def test_a_stopped_board_is_refused_even_with_the_keepalive_running(self):
        gate = keepalive_gate(_on(state="idle", RIGHT={"state": "stopped"}), True, "Calibrate")
        assert not gate.allowed and gate.reason == "stopped"
        assert "RIGHT STOPPED" in gate.message and "Hold All (H)" in gate.message


class TestVersionGate:
    def test_a_matched_rev3_set_passes(self):
        assert versions_match(REV3_OK)
        assert version_gate(REV3_OK).allowed

    @pytest.mark.parametrize("reply", [REV2_FRONT, OLD_LEFT, None, "garbage"])
    def test_every_other_set_is_blocked_and_overridable(self, reply):
        gate = version_gate(reply, what="Neutral")
        assert not gate.allowed and gate.reason == "version" and gate.overridable
        assert gate.message.startswith("Neutral blocked: all three boards must report the same version and -REV3.")
        assert "override on purpose" in gate.message

    def test_a_rev2_board_is_named(self):
        assert "FRONT is Rev 2, expected Rev 3" in version_gate(REV2_FRONT).message

    # F1: a round-2 hex reuses the tag hallcal-1130 with a different commit.
    MIXED_ROUNDS = (
        "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br "
        "f4bbe61b-REV3|c7f305fe-REV3|c7f305fe-REV3"
    )

    def test_equal_tags_with_different_commits_are_blocked(self):
        assert not versions_match(self.MIXED_ROUNDS)
        gate = version_gate(self.MIXED_ROUNDS, what="Calibrate")
        assert not gate.allowed and gate.reason == "version" and gate.overridable
        assert gate.message.startswith(
            "Calibrate blocked: all three boards must report the same version and -REV3."
        )
        assert "boards run different commits (c7f305fe, f4bbe61b)" in gate.message

    @pytest.mark.parametrize("odd", ["FRONT", "LEFT", "RIGHT"])
    def test_one_odd_commit_on_any_board_is_blocked(self, odd):
        commits = ["c7f305fe-REV3"] * 3
        commits[("FRONT", "LEFT", "RIGHT").index(odd)] = "f4bbe61b-REV3"
        reply = "VER t|t|t b|b|b " + "|".join(commits)
        assert not version_gate(reply).allowed

    def test_the_rev_suffix_is_not_part_of_the_commit(self):
        # the same commit on all three, each with its own (equal) suffix: allowed
        reply = "VER t|t|t b|b|b c7f305fe-REV3|c7f305fe-REV3|c7f305fe-REV3"
        assert version_gate(reply).allowed

    def test_the_override_still_allows_mixed_commits(self):
        assert version_gate(self.MIXED_ROUNDS, override=True).allowed

    def test_a_dev_local_set_still_passes(self):
        assert version_gate("VER d|d|d b|b|b dev-local-REV3|dev-local-REV3|dev-local-REV3").allowed

    def test_a_mixed_set_and_a_missing_board_are_named(self):
        mixed = "VER hallcal-1130|hallcal-1125|hallcal-1130 b|b|b abc-REV3|def-REV3|abc-REV3"
        assert "boards run different versions" in version_gate(mixed).message
        missing = "VER v|v|- b|b|- abc-REV3|abc-REV3|-"
        assert "RIGHT not reporting" in version_gate(missing).message

    def test_the_override_allows_it(self):
        assert version_gate(REV2_FRONT, override=True).allowed
        assert version_gate(None, override=True).allowed

    def test_not_checked_yet_is_allowed(self):
        # the connect-time check is still running: the startup gate covers that
        assert version_gate(None, checked=False).allowed

    def test_uses_the_sdk_parse_and_commit_helpers(self):
        # the pin-revision suffix is read with krabby_mcu.pin_revision, the reply with parse_ver_reply
        src = open(logic.__file__, encoding="utf-8").read()
        assert "pin_revision(commit)" in src and "parse_ver_reply(reply)" in src


class TestJogGate:
    def test_a_release_always_passes(self):
        assert jog_gate(0, startup_busy=True, status=_on(state="idle", LEFT={"state": "stopped"})).allowed
        assert jog_gate(0, status=_on(), keepalive_running=False).allowed

    def test_a_nonzero_jog_during_startup_is_refused_quietly_by_reason(self):
        gate = jog_gate(200, startup_busy=True)
        assert not gate.allowed and gate.reason == "startup" and gate.message == logic.STARTUP_NOTE

    def test_a_nonzero_jog_without_a_keepalive_is_refused(self):
        gate = jog_gate(-200, status=_on(), keepalive_running=False)
        assert not gate.allowed and gate.message.startswith("Jog refused:")

    def test_a_nonzero_jog_with_the_keepalive_passes(self):
        assert jog_gate(200, status=_on(), keepalive_running=True).allowed

    def test_old_firmware_jogs_freely(self):
        assert jog_gate(200, status={}, keepalive_running=False).allowed


class TestCalibrateGate:
    def _ok(self, **kw):
        args = dict(status=_on(), keepalive_running=True, ver_reply=REV3_OK, ver_checked=True)
        args.update(kw)
        return calibrate_gate(**args)

    def test_everything_in_order_is_allowed(self):
        assert self._ok().allowed

    def test_order_of_the_refusals(self):
        assert self._ok(startup_busy=True, checking=True, calibrating=True).reason == "startup"
        assert self._ok(checking=True, calibrating=True).reason == "checking"
        assert self._ok(calibrating=True, keepalive_running=False).reason == "running"
        assert self._ok(keepalive_running=False, ver_reply=REV2_FRONT).reason == "keepalive"
        assert self._ok(ver_reply=REV2_FRONT).reason == "version"

    def test_messages(self):
        assert self._ok(startup_busy=True).message == logic.STARTUP_NOTE
        assert self._ok(calibrating=True).message == logic.CALIBRATION_RUNNING_NOTE

    def test_version_override_lets_it_through_but_not_the_keepalive_refusal(self):
        assert self._ok(ver_reply=REV2_FRONT, version_override=True).allowed
        assert not self._ok(keepalive_running=False, version_override=True).allowed

    def test_a_stopped_board_is_refused(self):
        assert self._ok(status=_on(LEFT={"state": "stopped"})).reason == "stopped"

    def test_the_version_is_not_checked_until_the_connect_check_has_read_it(self):
        assert calibrate_gate(status=_on(), keepalive_running=True, ver_reply=None, ver_checked=False).allowed


class TestNeutralGateU03:
    """U03: the whole call-site decision of the GUI's Neutral and the menu's key 0 lives
    here, so these tests fail if the HOST-1 refusal branch (or any other) is disabled."""

    def _gate(self, mcu=None, **kw):
        args = dict(
            armed=True, arm_reason=logic.ARM_RUN_FAILED, status=_on(), keepalive_running=True,
            ver_reply=REV3_OK, ver_checked=True,
        )
        args.update(kw)
        return neutral_gate(mcu if mcu is not None else _Sdk(), **args)

    def test_armed_with_a_hip_out_is_refused_by_the_hip_branch(self):
        sdk = _Sdk()
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.80)
        gate = self._gate(sdk)
        assert isinstance(gate, Gate) and not gate.allowed and gate.reason == "hip"
        assert gate.message.startswith("Neutral refused after a failed calibration run")
        assert "FLHL at 855 counts" in gate.message
        assert "Hold All" not in gate.message.split("Not home")[1]

    def test_armed_with_a_hip_with_no_position_is_refused(self):
        sdk = _Sdk()
        sdk.joints["FRHL"] = SimpleNamespace(pos=float("nan"))
        gate = self._gate(sdk)
        assert not gate.allowed and "FRHL no position" in gate.message

    def test_the_refusal_names_what_the_run_left_out(self):
        sdk = _Sdk(lines=["CAL FRONT WARN FLKL left out at 640 edges: jog it to its curl end"])
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.80)
        assert "The run left out: FLKL at 640 edges." in self._gate(sdk).message

    def test_logged_lines_are_read_too(self):
        sdk = _Sdk()
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.80)
        gate = self._gate(sdk, logged_lines=["CAL LEFT WARN RLHL nudged out, not driven back: jog it to its curl end"])
        assert "RLHL nudged out" in gate.message

    def test_not_armed_blocks_only_on_a_hip_known_past_560(self):
        sdk = _Sdk()
        sdk.joints["FLHL"] = SimpleNamespace(pos=None)
        assert self._gate(sdk, armed=False).allowed  # no position: not known out
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.95)
        assert not self._gate(sdk, armed=False).allowed  # round 6, item 8

    def test_armed_and_every_hip_home_is_allowed(self):
        assert self._gate(_Sdk(hip_pos=0.30)).allowed

    def test_a_hip_exactly_at_the_limit_is_home_and_one_past_is_not(self):
        assert self._gate(_Sdk(hip_pos=560 / 1069)).allowed
        assert not self._gate(_Sdk(hip_pos=561 / 1069)).allowed

    def test_the_double_without_telemetry_blocks_while_armed(self):
        assert not self._gate(object()).allowed

    def test_order_of_the_refusals(self):
        sdk = _Sdk()
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.80)
        assert self._gate(sdk, startup_busy=True).reason == "startup"
        assert self._gate(sdk, checking=True).reason == "checking"
        running = self._gate(sdk, calibrating=True)
        assert running.reason == "running" and running.message == logic.NEUTRAL_DURING_CALIBRATION_NOTE
        assert self._gate(sdk, keepalive_running=False).reason == "keepalive"
        assert self._gate(sdk).reason == "hip"
        assert self._gate(_Sdk(), ver_reply=REV2_FRONT).reason == "version"

    def test_a_hip_refusal_is_not_overridable_but_a_version_refusal_is(self):
        sdk = _Sdk()
        sdk.joints["FLHL"] = SimpleNamespace(pos=0.80)
        assert not self._gate(sdk, ver_reply=REV2_FRONT).overridable
        assert self._gate(_Sdk(), ver_reply=REV2_FRONT).overridable
        assert self._gate(_Sdk(), ver_reply=REV2_FRONT, version_override=True).allowed
        assert not self._gate(sdk, ver_reply=REV2_FRONT, version_override=True).allowed

    def test_the_call_sites_act_on_the_gate(self):
        # the GUI and the menu send nothing unless the gate allows it
        root = __import__("pathlib").Path(logic.__file__).resolve().parents[1]
        gui = (root / "gui" / "app.py").read_text(encoding="utf-8")
        menu = (root / "__main__.py").read_text(encoding="utf-8")
        assert "neutral_gate(" in gui and "if not gate.allowed:" in gui
        assert "REASON_HIP" in gui
        assert "neutral_gate(" in menu and "if not gate.allowed:" in menu


class TestCutShortNotices:
    def test_cut_t_b_j_say_every_board_is_held(self):
        for cmd in "TBJ":
            line = f"ERR {cmd} refused (line cut short): send each line in one write"
            text, level = notice_text(line)
            assert text.startswith(line) and "every board is held" in text and level == "bad"

    def test_a_cut_c_says_nothing_started_and_nothing_stopped(self):
        line = "ERR C refused (line cut short): send each line in one write"
        text, level = notice_text(line, calibrating=True)
        assert "nothing started and nothing stopped" in text
        assert "a running calibration carries on" in text and level == "bad"
        assert classify_notice(line) == "stop"  # it starts with ERR: hosts abort
        assert not logic.cal_robot_finished(line) and logic.arming_reason(line) is None
