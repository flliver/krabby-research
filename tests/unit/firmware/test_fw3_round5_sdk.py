"""fw3 round 5 (HOST_REVIEW_4.md): the quiet-stop ``tgt`` the board prints, replicated by
``krabby_mcu.expected_quiet_stop_tgt``; the ranges and the heartbeat item in the docs.
No serial port is opened."""

import re
from pathlib import Path

import pytest

from firmware import krabby_mcu
from firmware.krabby_mcu import expected_quiet_stop_tgt

ROOT = Path(__file__).resolve().parents[3]
CONSTANTS = ROOT / "firmware" / "arduino" / "src" / "actuator" / "actuator_constants.h"
CAL_CONSTANTS = ROOT / "firmware" / "arduino" / "src" / "actuator" / "calibration_constants.h"


def _flat(text):
    return " ".join(text.split())


@pytest.fixture(scope="module")
def setup_text():
    return (ROOT / "firmware" / "SETUP.md").read_text(encoding="utf-8")


def _checklist_item(setup_text, number):
    start = setup_text.index("**Host-silence watchdog and keep-alive (fw3)**")
    section = setup_text[start : setup_text.index("**Status lines**", start)]
    lines = [ln.strip() for ln in section.splitlines() if ln.strip().startswith(f"{number}. ")]
    assert len(lines) == 1, number
    return _flat(lines[0])


class TestExpectedQuietStopTgt:
    @pytest.mark.parametrize(
        "joint,val,kw,expected",
        [
            ("FLHL", 0.0, {}, 8),  # hip T 0: 0, clamped to the curl-switch inset
            ("FLHL", 1.0, {}, 1059),  # 1069 - 10
            ("FLHL", 0.5, {}, 534),  # trunc(0.5 * 1069)
            ("RRHL", 0.398, {}, 425),  # the native WARN test's target
            ("FLKL", 1.0, {"stroke": 777}, -25),  # knee T 1: 0, clamped to the leg-stop inset
            ("FLKL", 0.0, {"stroke": 777}, -769),  # -777 + 8
            ("FLKL", 0.508, {"stroke": 777}, -383),  # the host's example
            ("FLKL", 0.508, {"stroke": -777}, -383),  # a stroke given as the JOINT line's min
            ("FRKL", 0.5, {"stroke": 790}, -395),
            ("FLHY", 0.5, {"pot_limits": (100, 900)}, 500),  # a yaw: raw pot counts, no clamp
            ("FLHY", 0.0, {"pot_limits": (100, 900)}, 100),
            ("FLHY", 1.0, {"pot_limits": (100, 900)}, 900),
        ],
    )
    def test_the_board_arithmetic(self, joint, val, kw, expected):
        assert expected_quiet_stop_tgt(joint, val, **kw) == expected

    @pytest.mark.parametrize("val,board,double", [(0.145, 216, 215), (0.265, 311, 312), (0.565, 552, 551)])
    def test_float32_edges_follow_the_board_not_double(self, val, board, double):
        # limits 100..900: the float32 product truncates on the other side of an integer
        assert expected_quiet_stop_tgt("MLHY", val, pot_limits=(100, 900)) == board
        assert 100 + int(float(f"{val:.3f}") * 800) == double

    def test_the_wire_value_is_the_three_decimal_one(self):
        # 0.5084 goes out as "0.508": the same target as 0.508
        assert expected_quiet_stop_tgt("FLKL", 0.5084, stroke=777) == -383
        assert expected_quiet_stop_tgt("FLKL", 0.5086, stroke=777) == expected_quiet_stop_tgt(
            "FLKL", 0.509, stroke=777
        )

    @pytest.mark.parametrize("val,same_as", [(-0.2, 0.0), (1.4, 1.0)])
    def test_out_of_range_values_clamp_first(self, val, same_as):
        assert expected_quiet_stop_tgt("FLHL", val) == expected_quiet_stop_tgt("FLHL", same_as)
        assert expected_quiet_stop_tgt("FLKL", val, stroke=777) == expected_quiet_stop_tgt(
            "FLKL", same_as, stroke=777
        )

    def test_a_hollow_stand_hip_takes_its_verified_stroke(self):
        assert expected_quiet_stop_tgt("FLHL", 1.0, stroke=1081) == 1071

    def test_an_unknown_range_gives_none(self):
        assert expected_quiet_stop_tgt("FLKL", 0.5) is None
        assert expected_quiet_stop_tgt("FLHY", 0.5) is None

    def test_lower_case_names_work_and_a_bad_name_raises(self):
        assert expected_quiet_stop_tgt("flhl", 0.0) == 8
        with pytest.raises(ValueError):
            expected_quiet_stop_tgt("FLXX", 0.5)

    def test_a_parsed_line_matches_within_one(self):
        joint, err, tgt = krabby_mcu.parse_quiet_stop_line("WARN T quiet stop FLKL err -12 tgt -383")
        assert abs(tgt - expected_quiet_stop_tgt(joint, 0.508, stroke=777)) <= 1


class TestTheSdkInsetsMatchTheFirmware:
    def _const(self, path, name):
        match = re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", path.read_text(encoding="utf-8"))
        assert match, name
        return int(match.group(1))

    def test_insets_and_the_hip_stroke(self):
        assert krabby_mcu.ENC_SWITCH_INSET_EDGES == self._const(CONSTANTS, "ACTUATOR_ENC_SWITCH_INSET_EDGES")
        assert krabby_mcu.ENC_HIP_EXTEND_INSET_EDGES == self._const(CONSTANTS, "ACTUATOR_ENC_HIP_EXTEND_INSET_EDGES")
        assert krabby_mcu.ENC_KNEE_STOP_INSET_EDGES == self._const(CONSTANTS, "ACTUATOR_ENC_STOP_INSET_EDGES")
        assert krabby_mcu.CAL_HIP_STROKE_EDGES == self._const(CAL_CONSTANTS, "CAL_HIP_STROKE_EDGES")


class TestRound5Docs:
    def test_item_10_states_the_board_rule_and_its_numbers(self, setup_text):
        item = _checklist_item(setup_text, 10)
        for phrase in (
            "`|tgt - expected| <= 1`",
            "`krabby_mcu.expected_quiet_stop_tgt(joint, T, stroke=S, pot_limits=(lo, hi))`",
            "`tgt = lo + (long)(float32(T) * float32(hi - lo))`",
            "**a hip** lo 0, hi 1069, clamp [8, 1059] (`T 0` gives 8)",
            "**a knee** lo -S, hi 0, clamp [-S+8, -25] (`T 1` gives -25; **FLKL at `T 0.508` with S 777 gives -383**)",
            "**a yaw** lo and hi are its saved pot limits, no clamp (limits 100..900 at `T 0.145` give 216, where double arithmetic gives 215)",
            "`CAL <ROLE> JOINT <knee> min=<-S> max=0 edges`",
            "**when S or the limits are unknown, match on the joint and PWM 0 alone**",
            "**4-59 on a Hall hip or knee**",
            "rarely print 3, or 60-61",
            "**10-29 on a pot yaw** (raw pot counts; rarely 9 or 30-31)",
        ):
            assert phrase in item, phrase
        assert "times the stroke, truncated, then kept inside the insets" not in item

    def test_the_documented_numbers_are_what_the_helper_computes(self, setup_text):
        # P2: the docs' worked numbers come from the board rule, not from prose
        assert expected_quiet_stop_tgt("FLHL", 0) == 8
        assert expected_quiet_stop_tgt("FLKL", 1, stroke=777) == -25
        assert expected_quiet_stop_tgt("FLKL", 0.508, stroke=777) == -383
        assert expected_quiet_stop_tgt("FLHY", 0.145, pot_limits=(100, 900)) == 216
        assert expected_quiet_stop_tgt("FLHL", 1) == 1059

    def test_item_4_carries_the_heartbeat(self, setup_text):
        item = _checklist_item(setup_text, 4)
        assert "**Beat the heartbeat:**" in item
        assert "**at least every 0.5 s and around any blocking wait**" in item
        assert "`heartbeat_max_age_s=None` knowingly" in item
        assert "sends **no `C KA` at all**" in item

    def test_the_sdk_and_decisions_say_it_too(self):
        sdk = _flat((ROOT / "firmware" / "krabby_mcu.py").read_text(encoding="utf-8"))
        assert "keepalive_heartbeat() beaten at least every # 0.5 s and around any blocking wait" in sdk
        assert "|err| 4-59 on a Hall joint (rarely # 3 or 60-61 on hardware) and 10-29 on a pot yaw" in sdk
        decisions = (ROOT / "firmware" / "fixround-outputs" / "hallcal-1130" / "DECISIONS.md").read_text(
            encoding="utf-8"
        )
        assert "C KA for the whole session with `keepalive_heartbeat()` beaten at least every 0.5 s" in decisions
        assert "## 13. Host review 4" in decisions
