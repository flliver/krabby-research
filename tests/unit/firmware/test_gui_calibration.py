"""Headless GUI tests: jog direction (B3), curl labels, Calibrate dialog, CAL status.

CI has no $DISPLAY so real Tk cannot start. These tests swap ``ttk``/``tk.StringVar``
in ``firmware.gui.app`` for fakes that record calls and keep the bound callbacks, so the
real ``JointRow`` / ``KrabbyTestGUI`` code runs unmodified.
"""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("tkinter")
pytest.importorskip("serial")

from firmware.gui import app
from firmware.gui.app import (
    CALIBRATE_EXPLANATION,
    EXTEND_DIRECTION,
    JOG_PWM,
    RETRACT_DIRECTION,
    CalibrateDialog,
    CalibrationChoice,
    JointRow,
    KrabbyTestGUI,
    cal_status_text,
    joint_button_labels,
)
from firmware.gui.calibration_logic import HIP_NAMES
from firmware.gui.jog_hold import JogHold
from firmware.krabby_mcu import (
    CAL_DEFAULT_PWM,
    CAL_PWM_MAX,
    CAL_PWM_MIN,
    HOST_CAL_DEFAULT_PWM,
    JOINT_GROUP_NAMES,
    LEG_NAMES,
    build_calibrate_command,
)


class _FakeStringVar:
    def __init__(self, value=""):
        self._value = value

    def set(self, value):
        self._value = value

    def get(self):
        return self._value


class _FakeWidget:
    def __init__(self, parent=None, **kwargs):
        self.kwargs = kwargs
        self.text = kwargs.get("text")
        self.bindings = {}

    def grid(self, **kwargs):
        return self

    def bind(self, sequence, callback):
        self.bindings[sequence] = callback

    def pack(self, **kwargs):
        return self

    def focus_set(self):
        pass

    def selection_range(self, start, end):
        pass

    def configure(self, **kwargs):
        self.kwargs.update(kwargs)

    def insert(self, index, text):
        self.inserted = getattr(self, "inserted", "") + text

    def yview(self, *args):
        pass

    def set(self, *args):
        pass


class _FakeTtk:
    Label = _FakeWidget
    Button = _FakeWidget


@pytest.fixture
def fake_tk(monkeypatch):
    monkeypatch.setattr(app, "ttk", _FakeTtk)
    monkeypatch.setattr(app.tk, "StringVar", _FakeStringVar)
    monkeypatch.setattr(app.tk, "BooleanVar", _FakeStringVar)


def _row(name, fake_tk_fixture=None):
    """A JointRow wired to a real JogHold (round 7, item 4: JointRow takes a JogHold,
    and press/release go through it). ``jogs`` records every (joint, pwm) it sends."""
    jogs = []
    hold = JogHold(lambda joint, pwm, hold_epoch=None: jogs.append((joint, pwm)))
    row = JointRow(object(), name, 1, hold)
    return row, jogs


def _press(widget):
    widget.bindings["<ButtonPress-1>"](None)


def _release(widget):
    widget.bindings["<ButtonRelease-1>"](None)


class TestJogDirection:
    """B3: the firmware's +PWM extends the rod, so Retract must send -PWM."""

    def test_constants(self):
        assert RETRACT_DIRECTION == -1
        assert EXTEND_DIRECTION == +1

    @pytest.mark.parametrize(
        "name", [n for _, names in JOINT_GROUP_NAMES for n in names]
    )
    def test_retract_sends_negative_pwm(self, fake_tk, name):
        row, jogs = _row(name)
        _press(row.btn_retract)
        assert jogs == [(name, -JOG_PWM)]

    @pytest.mark.parametrize(
        "name", [n for _, names in JOINT_GROUP_NAMES for n in names]
    )
    def test_extend_sends_positive_pwm(self, fake_tk, name):
        row, jogs = _row(name)
        _press(row.btn_extend)
        assert jogs == [(name, +JOG_PWM)]

    def test_release_stops_either_button(self, fake_tk):
        row, jogs = _row("FLHL")
        _press(row.btn_retract)
        _release(row.btn_retract)
        _press(row.btn_extend)
        _release(row.btn_extend)
        assert jogs == [
            ("FLHL", -JOG_PWM),
            ("FLHL", 0),
            ("FLHL", +JOG_PWM),
            ("FLHL", 0),
        ]

    def test_button_labels_match_actions(self, fake_tk):
        row, _ = _row("FLHL")
        assert "Retract" in row.btn_retract.text
        assert "Extend" in row.btn_extend.text


class TestCurlLabels:
    def test_hip_curl_tag_on_retract_only(self):
        retract, extend = joint_button_labels("FLHL")
        assert retract.endswith("Retract (curl)")
        assert "(curl)" not in extend
        assert "Extend" in extend

    def test_knee_curl_tag_on_extend_only(self):
        retract, extend = joint_button_labels("FLKL")
        assert "(curl)" not in retract
        assert "Retract" in retract
        assert extend.startswith("Extend (curl)")

    def test_yaw_has_no_curl_tag(self):
        retract, extend = joint_button_labels("FLHY")
        assert "curl" not in retract
        assert "curl" not in extend

    def test_every_leg_follows_the_same_rule(self):
        for _, names in JOINT_GROUP_NAMES:
            for name in names:
                retract, extend = joint_button_labels(name)
                if name.endswith("HL"):
                    assert "(curl)" in retract and "(curl)" not in extend, name
                elif name.endswith("KL"):
                    assert "(curl)" in extend and "(curl)" not in retract, name
                else:
                    assert "curl" not in retract + extend, name

    def test_row_buttons_carry_the_labels(self, fake_tk):
        hip, _ = _row("RLHL")
        knee, _ = _row("RLKL")
        assert "(curl)" in hip.btn_retract.text and "(curl)" not in hip.btn_extend.text
        assert "(curl)" in knee.btn_extend.text and "(curl)" not in knee.btn_retract.text


class TestCalibrateExplanation:
    def test_describes_the_new_sequence(self):
        text = CALIBRATE_EXPLANATION.lower()
        assert "one joint at a time" in text
        assert "curl" in text
        assert "yaw" in text and "never" in text
        assert "hold all" in text
        assert "hip curls on retract" in text
        assert "knee on extend" in text

    def test_no_stale_wording(self):
        assert "ALL limbs" not in CALIBRATE_EXPLANATION

    def test_mentions_the_curl_only_option(self):
        text = CALIBRATE_EXPLANATION.lower()
        assert "curl only" in text
        assert "saved" in text


class TestCalibrateExplanationEncoders:
    """Dialog text for the shipped default: hip and knee nudge (design 8.3, 13.1)."""

    def test_sensor_kind_is_detected_automatically(self):
        text = CALIBRATE_EXPLANATION.lower()
        assert "pot or encoder" in text
        assert "detected automatically" in text

    def test_encoder_joints_need_curl_only_after_every_power_up(self):
        text = CALIBRATE_EXPLANATION
        assert "homed with Curl only after every power-up before Neutral works" in text
        assert "Curl only" in text and "saved" in text  # Curl only still saves nothing

    def test_no_instruction_to_jog_before_curl_only_or_the_nudge(self):
        # The knee nudge is the shipped default: nothing is jogged before Curl only.
        text = " ".join(CALIBRATE_EXPLANATION.lower().split())
        assert "off its curl end" not in text
        assert "half a second" not in text
        assert "on its retract button" not in text

    def test_before_you_start_jog_every_hip_and_knee_to_its_curl_end(self):
        # HOST-3: "inside 0-560" cannot be checked on an unhomed hip.
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "inside 0-560" not in text
        assert (
            "jog every hip to its curl end (Retract until its switch stops it) and every "
            "knee to its curl end, before any run, Curl only included" in text
        )
        assert "After any reset or port reopen, do this again for any hip that may be out" in text
        assert "HOME line" in text and "limit switch" in text

    def test_parked_hips_and_knees_are_nudged_and_checked(self):
        text = CALIBRATE_EXPLANATION
        assert "A hip or knee resting fully curled is nudged out a little" in text
        assert "straight back so its sensor can be checked" in text

    def test_states_the_nudge_bounds_in_hall_counts(self):
        text = CALIBRATE_EXPLANATION
        assert "at most 24 hall counts for a hip, 12 for a knee" in text
        # The counts per millimetre is not measured yet: no millimetres.
        assert "mm" not in text
        assert "millimet" not in text.lower()

    def test_seek_order_is_knee_hip_knee_again(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "one leg at a time: knee, then hip, then the knee again" in text
        assert "The second knee curl is the proven one" in text

    def test_sweep_order_is_table_safe(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert (
            "knee curl, hip curl (home 0), knee curl again, knee uncurl to its switch (its travel "
            "from its home is checked against that knee's own nominal: a travel outside its quiet "
            "band stops the pass right there, before the park and the hip sweep, for you to "
            "inspect), knee park "
            f"{app.CAL_KNEE_SWITCH_PARK_EDGES} counts in from that switch ({app.CAL_KNEE_PARK_EDGES} "
            "out of its curl stop on the front-left leg), hip sweep to "
            f"{app.CAL_HIP_SWEEP_EDGES} hall counts with the knee held there, hip back to "
            "its curl switch" in text
        )
        assert (app.CAL_KNEE_SWITCH_PARK_EDGES, app.CAL_KNEE_PARK_EDGES, app.CAL_HIP_SWEEP_EDGES) == (521, 264, 840)
        assert "within 10 counts of 0, else counts were lost" in text
        assert text.endswith("nothing for the board in progress.")
        assert "knee curl. The hip moves past 560 counts only with its knee parked" in text
        assert "no automatic retry" in text
        assert (
            "During a run a knee never moves while its hip is known to be out past 560 counts"
            in text
        )
        assert "jog the hip to its curl end first" in text

    def test_hip_out_rule_outside_a_run_is_only_the_firmware_knee_refusal(self):
        # HOST-1: the dialog must not read like a general interlock.
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert (
            "outside a run the firmware refuses a knee T and a knee's uncurl jog only for a "
            "leg whose hip a failed or aborted run left out" in text
        )

    def test_describes_the_leg_boxes(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "the six boxes (FL, FR, RL, ML, RR, MR) choose which legs are calibrated" in text
        assert "All are ticked each time this window opens" in text
        assert "A leg left unticked never moves" in text
        assert "saves only the ticked legs' limits" in text
        assert "At least one box must be ticked" in text

    def test_describes_the_watchdog_and_the_neutral_refusal(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "750 ms" in text and "keep-alive every 100 ms" in text
        assert "ABORTED W" in text and "Hold All (H) re-arms it" in text
        assert "Neutral is refused until every hall hip reads 560 counts or less" in text
        assert "a hip with no position is not home" in text
        assert "WARN and FAIL highlighted" in text
        # The refusal is never described as something Hold All lifts.
        assert "Hold All lifts" not in text and "or press Hold All" not in text

    def test_new_text_keeps_the_forbidden_substrings_out(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "mm" not in text and "700" not in text and "70%" not in text

    def test_neutral_note_keeps_hips_at_or_below_560_on_a_stand(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "Neutral sends every hall hip to about 534 counts" in text
        assert "every knee to mid-stroke" in text
        assert "keep hip targets at or below 560 counts" in text
        assert "stand envelope" in text

    def test_old_sweep_claims_are_gone(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "70%" not in text and "700" not in text
        assert "Each hip goes out" not in text

    def test_hip_extend_limit_is_derived_not_switch_verified(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "never sought on a solid stand" in text
        assert f"derived ({app.CAL_HIP_STROKE_EDGES} hall counts" in text
        assert app.CAL_HIP_STROKE_EDGES == 1069
        assert "not switch-verified" in text
        assert "Every leg uses the front-left leg's values" in text

    def test_knee_spring_after_its_nudge_is_expected(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "A curled knee springs a little further after its nudge stops" in text
        assert "ends about 20 counts out" in text

    def test_flash_all_three_boards_and_wait_after_connecting(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "Flash all three boards together with the same firmware" in text
        assert "wait a few seconds after connecting" in text

    def test_advises_the_default_speed_and_a_curl_only_retry(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        # Round 6, item 11: the hosts' default is 150 (CAL_DEFAULT_PWM stays 128).
        assert f"Use the default speed (PWM {app.HOST_CAL_DEFAULT_PWM}, the speed of every run" in text
        assert app.CAL_DEFAULT_PWM == 128
        assert f"the range is {app.CAL_PWM_MIN}-{app.CAL_PWM_MAX}" in text
        assert f"{app.CAL_PWM_MIN}-{app.CAL_DEFAULT_PWM - 1} is not validated on the robot" in text
        assert "PWM 80 stalled mid-stroke with no current signature" in text
        assert f"nothing below {app.CAL_PWM_MIN} is accepted" in text
        assert 'If a knee stops with "curled back only", run Curl only again.' in text
        # The old low-speed advice is gone.
        assert "PWM 40-50" not in text
        assert "its ends are found by stall alone" not in text

    def test_end_detection_claims_are_corrected(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "(every hip curl, every knee uncurl, the hip's extended end)" in text
        assert "ends only when the motor current is flat at its switch-open level" in text
        assert "any stall without that signature stops the run as stuck mid-stroke" in text
        assert "A knee curl ends at its compliant leg stop" in text
        assert "an obstacle on a knee curl looks the same" in text
        assert "A hip sweep treats any stall as an obstacle" in text
        assert "never taken as an end" not in text

    def test_recovery_after_a_stuck_hip(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "never rerun at 128: jog the hip to its curl end, or rerun at 150" in text
        assert "more than 40 counts short of it fails instead of homing there" in text

    def test_run_stops_and_names_a_joint_that_shows_no_movement(self):
        text = CALIBRATE_EXPLANATION
        assert "A joint that still shows no movement stops the run" in text
        assert "the run names it" in text
        assert "cannot be verified" not in text

    def test_stand_and_hold_all(self):
        text = CALIBRATE_EXPLANATION
        assert "robot on its stand" in text
        assert "Hold All stops everything" in text


class _DialogHarness(CalibrateDialog):
    """CalibrateDialog without Tk: only the button logic is exercised."""

    def __init__(  # noqa: super().__init__ would need a display
        self, speed_text, curl_only=False, legs=None
    ):
        self._speed_var = _FakeStringVar(speed_text)
        self._curl_only_var = _FakeStringVar(curl_only)
        ticked = LEG_NAMES if legs is None else legs
        self._leg_vars = {leg: _FakeStringVar(leg in ticked) for leg in LEG_NAMES}
        self._error_var = _FakeStringVar("")
        self.result = None
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class TestCalibrateDialogLogic:
    def test_default_speed_constant(self):
        assert (CAL_DEFAULT_PWM, CAL_PWM_MIN, CAL_PWM_MAX) == (128, 110, 150)

    @pytest.mark.parametrize("text,expected", [("110", 110), (" 128", 128), ("150", 150)])
    def test_valid_speed_closes_with_result(self, text, expected):
        dialog = _DialogHarness(text)
        dialog._on_start()
        assert dialog.result == CalibrationChoice(expected, None)
        assert dialog.destroyed
        assert dialog._error_var.get() == ""

    @pytest.mark.parametrize("text", ["", "abc", "109", "80", "40", "151", "-80", "120.5", "0"])
    def test_invalid_speed_stays_open_with_error(self, text):
        dialog = _DialogHarness(text)
        dialog._on_start()
        assert dialog.result is None
        assert not dialog.destroyed
        assert str(CAL_PWM_MIN) in dialog._error_var.get()
        assert str(CAL_PWM_MAX) in dialog._error_var.get()

    def test_cancel(self):
        dialog = _DialogHarness("128")
        dialog.result = CalibrationChoice(99, None)
        dialog._on_cancel()
        assert dialog.result is None
        assert dialog.destroyed

    def test_curl_only_ticked_yields_seek(self):
        dialog = _DialogHarness("130", curl_only=True)
        dialog._on_start()
        assert dialog.result == CalibrationChoice(130, "SEEK")
        assert dialog.destroyed

    def test_curl_only_unticked_yields_the_full_run(self):
        dialog = _DialogHarness("130", curl_only=False)
        dialog._on_start()
        assert dialog.result == CalibrationChoice(130, None)

    def test_cancel_with_curl_only_ticked_returns_nothing(self):
        dialog = _DialogHarness("130", curl_only=True)
        dialog._on_cancel()
        assert dialog.result is None
        assert dialog.destroyed

    def test_invalid_speed_with_curl_only_ticked_stays_open(self):
        dialog = _DialogHarness("80", curl_only=True)
        dialog._on_start()
        assert dialog.result is None
        assert not dialog.destroyed

    def test_all_legs_ticked_yields_no_leg_list(self):
        dialog = _DialogHarness("128")
        dialog._on_start()
        assert dialog.result == CalibrationChoice(128, None, None)
        assert dialog.result.legs is None

    @pytest.mark.parametrize(
        "legs,expected",
        [
            (("FL",), ("FL",)),
            (("RR", "FL"), ("FL", "RR")),  # always in FL,FR,RL,ML,RR,MR order
            (("FL", "FR", "RL", "ML", "RR"), ("FL", "FR", "RL", "ML", "RR")),
        ],
    )
    def test_some_legs_ticked_yield_that_list(self, legs, expected):
        dialog = _DialogHarness("150", legs=legs)
        dialog._on_start()
        assert dialog.result == CalibrationChoice(150, None, expected)
        assert dialog.destroyed
        assert build_calibrate_command(
            dialog.result.pwm, dialog.result.passes, dialog.result.legs
        ) == "C " + ",".join(expected) + " 150"

    def test_no_leg_ticked_stays_open_with_a_message(self):
        dialog = _DialogHarness("128", legs=())
        dialog._on_start()
        assert dialog.result is None
        assert not dialog.destroyed
        assert dialog._error_var.get() == "tick at least one leg to calibrate"

    def test_legs_and_curl_only_combine(self):
        dialog = _DialogHarness("130", curl_only=True, legs=("MR",))
        dialog._on_start()
        assert dialog.result == CalibrationChoice(130, "SEEK", ("MR",))


class _RecordingTtk:
    """ttk stand-in that keeps every widget so the built dialog can be inspected."""

    def __init__(self):
        self.widgets = []

    def _make(self, kind):
        def build(parent=None, **kwargs):
            widget = _FakeWidget(parent, **kwargs)
            widget.kind = kind
            self.widgets.append(widget)
            return widget

        return build

    def __getattr__(self, name):
        if name in ("Frame", "Label", "Entry", "Button", "Checkbutton", "Scrollbar"):
            return self._make(name)
        raise AttributeError(name)


@pytest.fixture
def build_dialog(monkeypatch, fake_tk):
    """Construct the real CalibrateDialog without a display; returns a builder."""
    ttk = _RecordingTtk()
    monkeypatch.setattr(app, "ttk", ttk)
    monkeypatch.setattr(app.tk, "Text", ttk._make("Text"))
    monkeypatch.setattr(app.tk.Toplevel, "__init__", lambda self, parent=None: None)
    for name in ("title", "resizable", "transient", "protocol", "grab_set", "bind"):
        monkeypatch.setattr(CalibrateDialog, name, lambda self, *a, **k: None)
    monkeypatch.setattr(CalibrateDialog, "destroy", lambda self: None)

    def build():
        return CalibrateDialog(object()), ttk

    return build


class TestCalibrateDialogCurlOnlyBox:
    def test_checkbox_exists_unticked_and_bound_to_the_choice(self, build_dialog):
        dialog, ttk = build_dialog()
        boxes = [
            w for w in ttk.widgets
            if w.kind == "Checkbutton" and "curl only" in w.kwargs["text"].lower()
        ]
        assert len(boxes) == 1
        assert boxes[0].kwargs["variable"] is dialog._curl_only_var
        assert dialog._curl_only_var.get() is False

    def test_ticked_start_yields_seek(self, build_dialog):
        dialog, _ = build_dialog()
        dialog._curl_only_var.set(True)
        dialog._on_start()
        assert dialog.result == CalibrationChoice(HOST_CAL_DEFAULT_PWM, "SEEK")

    def test_unticked_start_yields_the_full_run(self, build_dialog):
        dialog, _ = build_dialog()
        dialog._on_start()
        assert dialog.result == CalibrationChoice(HOST_CAL_DEFAULT_PWM, None)

    def test_cancel_with_box_ticked_returns_nothing(self, build_dialog):
        dialog, _ = build_dialog()
        dialog._curl_only_var.set(True)
        dialog._on_cancel()
        assert dialog.result is None

    def test_reopened_dialog_starts_unticked(self, build_dialog):
        first, _ = build_dialog()
        first._curl_only_var.set(True)
        first._on_start()
        second, _ = build_dialog()
        assert second._curl_only_var.get() is False
        second._on_start()
        assert second.result == CalibrationChoice(HOST_CAL_DEFAULT_PWM, None)


class TestCalibrateDialogLegBoxes:
    """Six leg boxes, all ticked on every open; the command follows them."""

    def test_six_boxes_in_leg_order_all_ticked(self, build_dialog):
        dialog, ttk = build_dialog()
        boxes = [
            w for w in ttk.widgets
            if w.kind == "Checkbutton" and w.kwargs["text"] in LEG_NAMES
        ]
        assert [b.kwargs["text"] for b in boxes] == list(LEG_NAMES)
        for box in boxes:
            assert box.kwargs["variable"] is dialog._leg_vars[box.kwargs["text"]]
            assert dialog._leg_vars[box.kwargs["text"]].get() is True

    def test_untouched_start_sends_the_bare_run(self, build_dialog):
        dialog, _ = build_dialog()
        dialog._on_start()
        assert dialog.result == CalibrationChoice(HOST_CAL_DEFAULT_PWM, None, None)

    def test_unticking_legs_builds_the_leg_list(self, build_dialog):
        dialog, _ = build_dialog()
        for leg in ("FR", "RL", "ML", "MR"):
            dialog._leg_vars[leg].set(False)
        dialog._on_start()
        assert dialog.result.legs == ("FL", "RR")
        assert build_calibrate_command(
            dialog.result.pwm, dialog.result.passes, dialog.result.legs
        ) == "C FL,RR 150"

    def test_no_leg_ticked_is_refused(self, build_dialog):
        dialog, _ = build_dialog()
        for var in dialog._leg_vars.values():
            var.set(False)
        dialog._on_start()
        assert dialog.result is None
        assert "at least one leg" in dialog._error_var.get()

    def test_reopened_dialog_has_every_leg_ticked_again(self, build_dialog):
        first, _ = build_dialog()
        first._leg_vars["FL"].set(False)
        first._leg_vars["MR"].set(False)
        first._on_start()
        assert first.result.legs == ("FR", "RL", "ML", "RR")
        second, _ = build_dialog()
        assert all(var.get() is True for var in second._leg_vars.values())
        second._on_start()
        assert second.result.legs is None


class TestCalibrateDialogFitsTheScreen:
    """The explanation scrolls in a fixed-height box, so Start stays on a small screen."""

    def test_explanation_is_in_a_short_read_only_scrolling_box(self, build_dialog):
        dialog, ttk = build_dialog()
        boxes = [w for w in ttk.widgets if w.kind == "Text"]
        assert len(boxes) == 1
        box = boxes[0]
        assert box.inserted == CALIBRATE_EXPLANATION
        assert box.kwargs["state"] == "disabled"
        assert box.kwargs["height"] <= 16
        assert box.kwargs["yscrollcommand"] is not None
        assert [w for w in ttk.widgets if w.kind == "Scrollbar"]
        # The long text no longer sits in a Label that grows the dialog past the screen.
        assert not [w for w in ttk.widgets if w.kind == "Label" and w.text == CALIBRATE_EXPLANATION]

    def test_start_and_cancel_buttons_are_still_built(self, build_dialog):
        _, ttk = build_dialog()
        labels = [w.kwargs.get("text") for w in ttk.widgets if w.kind == "Button"]
        assert labels == ["Start calibration", "Cancel"]


class _FakeJogHold:
    """Stands in for ``gui._jog_hold`` in the ``__new__``-built GUIs below.

    ``hold_all(write_h)`` ends every hold and then calls ``write_h`` (the H is still
    written); the rest are no-ops a test may reach."""

    def __init__(self):
        self.calls = []

    def end_for_hold(self):
        self.calls.append("end_for_hold")

    def hold_all(self, write_h):
        self.calls.append("hold_all")
        return write_h()

    def on_press(self, name, pwm):
        return True

    def on_release(self, name):
        pass

    def on_leave(self, name):
        pass

    def on_focus_out(self):
        pass

    def tick(self):
        pass


def _gui(stm=False, connected=True):
    gui = KrabbyTestGUI.__new__(KrabbyTestGUI)
    gui._stm = stm
    gui._connected = connected
    gui._jog_hold = _FakeJogHold()
    gui._mcu = Mock()
    # A bare Mock's calibration_live is truthy, and run_live fails closed on an unknown
    # value (Calibrate and Neutral refused); these GUIs model a board with no live run.
    gui._mcu.calibration_live = False
    return gui


class TestCalibrateButton:
    def test_sends_chosen_speed(self, monkeypatch):
        gui = _gui()
        monkeypatch.setattr(
            app, "ask_calibration_settings", lambda parent: CalibrationChoice(130, None)
        )
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(130, None)
        assert build_calibrate_command(130, None) == "C 130"

    def test_curl_only_sends_seek(self, monkeypatch):
        gui = _gui()
        monkeypatch.setattr(
            app, "ask_calibration_settings", lambda parent: CalibrationChoice(130, "SEEK")
        )
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(130, "SEEK")
        assert build_calibrate_command(130, "SEEK") == "C SEEK 130"

    def test_default_speed_is_offered_as_128(self, monkeypatch):
        gui = _gui()
        seen = []

        def ask(parent):
            seen.append(parent)
            return CalibrationChoice(CAL_DEFAULT_PWM, None)

        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        assert seen == [gui]
        gui._mcu.send_command_calibrate.assert_called_once_with(128, None)

    def test_leg_selection_is_passed_to_the_sdk(self, monkeypatch):
        gui = _gui()
        monkeypatch.setattr(
            app,
            "ask_calibration_settings",
            lambda parent: CalibrationChoice(150, None, ("FL", "RR")),
        )
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(150, None, legs=("FL", "RR"))
        assert build_calibrate_command(150, None, ("FL", "RR")) == "C FL,RR 150"

    def test_cancel_sends_nothing(self, monkeypatch):
        gui = _gui()
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: None)
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_not_called()

    def test_not_connected_does_not_even_ask(self, monkeypatch):
        gui = _gui(connected=False)
        ask = Mock(return_value=CalibrationChoice(128, None))
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        ask.assert_not_called()
        gui._mcu.send_command_calibrate.assert_not_called()

    def test_rejected_speed_is_reported_not_raised(self, monkeypatch):
        gui = _gui()
        gui._mcu.send_command_calibrate.side_effect = ValueError("bad speed")
        monkeypatch.setattr(
            app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, None)
        )
        shown = Mock()
        monkeypatch.setattr(app.messagebox, "showerror", shown)
        gui._calibrate()
        shown.assert_called_once()
        assert "bad speed" in shown.call_args.args[1]

    def test_stm_path_unchanged(self, monkeypatch):
        gui = _gui(stm=True)
        gui._joint_rows = {"FLHL": object()}
        ask_settings = Mock()
        monkeypatch.setattr(app, "ask_calibration_settings", ask_settings)
        monkeypatch.setattr(app.simpledialog, "askstring", lambda *a, **k: "flhl")
        info = Mock()
        monkeypatch.setattr(app.messagebox, "showinfo", info)
        gui._calibrate()
        ask_settings.assert_not_called()
        gui._mcu.send_calibration_for_joint.assert_called_once_with("FLHL")
        gui._mcu.send_command_calibrate.assert_not_called()
        info.assert_called_once()


class TestCalibrateWhileARunIsInProgress:
    """R1-22: the modal dialog must not open (and block Hold All) during a run."""

    def _gui(self, lines):
        gui = _gui()
        gui._neutral_text = ""
        gui._neutral_until = 0.0
        gui._status_var = _FakeStringVar("Connected")
        gui._mcu.recent_cal_lines.return_value = lines
        return gui

    def _start(self, gui, monkeypatch, choice=CalibrationChoice(128, "SEEK")):
        ask = Mock(return_value=choice)
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        return ask

    def test_second_press_during_a_run_does_not_open_the_dialog(self, monkeypatch):
        gui = self._gui([])
        self._start(gui, monkeypatch)
        gui._mcu.recent_cal_lines.return_value = [
            "CAL ROBOT START pwm=128 passes=SEEK",
            "CAL FRONT MOVE FLKL curl",
        ]
        ask = self._start(gui, monkeypatch)
        ask.assert_not_called()
        gui._mcu.send_command_calibrate.assert_called_once_with(128, "SEEK")
        assert gui._status_var.get() == app.CALIBRATION_RUNNING_NOTE
        assert "Hold All" in app.CALIBRATION_RUNNING_NOTE
        assert gui._neutral_until > time.time()

    def test_no_reply_yet_still_counts_as_running(self, monkeypatch):
        gui = self._gui([])
        self._start(gui, monkeypatch)
        self._start(gui, monkeypatch).assert_not_called()

    @pytest.mark.parametrize(
        "end",
        ["CAL ROBOT DONE", "CAL ROBOT FAIL FRONT: FLKL no motion", "CAL ROBOT ABORTED H"],
    )
    def test_robot_end_line_allows_a_new_run(self, monkeypatch, end):
        gui = self._gui([])
        self._start(gui, monkeypatch)
        gui._mcu.recent_cal_lines.return_value = [end, "CAL LEFT ABORTED H"]
        self._start(gui, monkeypatch).assert_called_once_with(gui)
        assert gui._mcu.send_command_calibrate.call_count == 2

    def test_hold_all_ends_the_wait(self, monkeypatch):
        gui = self._gui([])
        self._start(gui, monkeypatch)
        gui._hold_all()
        gui._mcu.send_command_joints_hold.assert_called_once_with()
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_unsent_command_does_not_arm_the_guard(self, monkeypatch):
        gui = self._gui([])
        gui._mcu.send_command_calibrate.return_value = None  # no open port
        self._start(gui, monkeypatch)
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_cancelled_dialog_does_not_arm_the_guard(self, monkeypatch):
        gui = self._gui([])
        self._start(gui, monkeypatch, choice=None)
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_rejected_speed_does_not_arm_the_guard(self, monkeypatch):
        gui = self._gui([])
        gui._mcu.send_command_calibrate.side_effect = ValueError("bad speed")
        monkeypatch.setattr(app.messagebox, "showerror", Mock())
        self._start(gui, monkeypatch)
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_sdk_without_cal_lines_waits_for_hold_all(self, monkeypatch):
        gui = self._gui([])
        gui._mcu = Mock(spec=["send_command_calibrate", "send_command_joints_hold"])
        self._start(gui, monkeypatch)
        self._start(gui, monkeypatch).assert_not_called()
        gui._hold_all()
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_non_list_cal_lines_count_as_running(self, monkeypatch):
        gui = self._gui(Mock())
        self._start(gui, monkeypatch)
        self._start(gui, monkeypatch).assert_not_called()

    CUT_C = "ERR C refused (line cut short): send each line in one write"

    def _with_notices(self, gui):
        notices = []
        gui._mcu.cal_line_count = 0
        gui._mcu.notice_line_count = 0
        gui._mcu.recent_notice_lines = lambda n=None: list(notices if n is None else notices[-n:])

        def notice(line):
            notices.append(line)
            gui._mcu.notice_line_count = len(notices)

        return notice

    def test_a_refused_c_clears_the_wait_and_arms_no_hip_check(self, monkeypatch):
        # F6: nothing started and nothing moved, so there is no end line to wait for
        gui = self._gui([])
        notice = self._with_notices(gui)
        self._start(gui, monkeypatch)
        assert gui._calibration_in_progress()
        notice(self.CUT_C)
        assert not gui._calibration_in_progress()
        assert gui._status_var.get() == app.C_REFUSED_NOTE
        assert not gui._hip_check_armed
        # Calibrate opens its dialog again without Hold All
        self._start(gui, monkeypatch).assert_called_once_with(gui)

    def test_a_cut_c_while_a_run_is_live_does_not_end_the_wait(self, monkeypatch):
        gui = self._gui([])
        notice = self._with_notices(gui)
        self._start(gui, monkeypatch)
        gui._mcu.cal_line_count = 1  # a CAL line arrived: a run is live
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT START pwm=128 passes=SEEK"]
        notice(self.CUT_C)
        assert gui._calibration_in_progress()

    def test_hold_all_when_disconnected_sends_nothing(self):
        gui = _gui(connected=False)
        gui._cal_awaiting_end = True
        gui._hold_all()
        gui._mcu.send_command_joints_hold.assert_not_called()


def _neutral_gui(targets, skipped, connected=True):
    gui = _gui(connected=connected)
    gui._neutral_text = ""
    gui._neutral_until = 0.0
    gui._status_var = _FakeStringVar("Connected")
    gui._mcu.neutral_targets.return_value = (targets, skipped)
    return gui


ALL_HIPS_AND_KNEES = [
    n for _, names in JOINT_GROUP_NAMES for n in names if n.endswith(("HL", "KL"))
]


class TestNeutralButton:
    def test_sends_only_what_the_sdk_says_is_ready(self):
        targets = {"FLHL": 0.5, "FLKL": 0.5}
        gui = _neutral_gui(targets, ["FRHL"])
        gui._neutral()
        gui._mcu.neutral_targets.assert_called_once_with(0.5)
        gui._mcu.send_command_joints.assert_called_once_with(targets)

    def test_never_sends_a_yaw(self):
        from firmware.krabby_mcu import KrabbyMCUSDK
        from firmware.interfaces.joint_telemetry import JointTelemetry

        sdk = KrabbyMCUSDK(target=Mock())
        for _, names in JOINT_GROUP_NAMES:
            for n in names:
                sdk.joints[n] = JointTelemetry(
                    name=n, pos=0.3, pot=500, current=0, en=(0, 0), pwm=(0, 0), saf=0
                )
        gui = _gui()
        gui._neutral_text = ""
        gui._neutral_until = 0.0
        gui._status_var = _FakeStringVar()
        gui._mcu = sdk
        sdk.ser = Mock(is_open=True)
        gui._neutral()
        line = sdk.ser.write.call_args.args[0].decode()
        sent = line.split()[1::2]
        assert sorted(sent) == sorted(ALL_HIPS_AND_KNEES)
        assert not any(name.endswith("HY") for name in sent)

    def test_skipped_joints_are_named_on_the_status_bar(self):
        gui = _neutral_gui({"FLHL": 0.5}, ["FLKL", "RLHL"])
        gui._neutral()
        assert gui._status_var.get() == (
            "Neutral sent to 1 joints; no position, skipped: FLKL, RLHL"
        )
        assert gui._neutral_until > time.time()

    def test_nothing_ready_sends_nothing_and_says_so(self):
        gui = _neutral_gui({}, ALL_HIPS_AND_KNEES)
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get() == (
            "Neutral: no hip or knee has a position yet - run Calibrate (Curl only)"
        )

    def test_nothing_ready_with_no_saved_stroke_asks_for_the_full_run(self):
        # R1-20: after a fresh flash and a Curl only every hip and knee is "s";
        # repeating Curl only could never give them a position.
        gui = _neutral_gui({}, ALL_HIPS_AND_KNEES)
        gui._mcu.sensor_states.return_value = {n: "s" for n in ALL_HIPS_AND_KNEES}
        gui._neutral()
        assert gui._status_var.get() == (
            "Neutral: no hip or knee has a position yet - run Calibrate (full calibration)"
        )

    def test_nothing_ready_and_only_unhomed_asks_for_curl_only(self):
        gui = _neutral_gui({}, ALL_HIPS_AND_KNEES)
        gui._mcu.sensor_states.return_value = {n: "e" for n in ALL_HIPS_AND_KNEES}
        gui._neutral()
        assert gui._status_var.get().endswith("run Calibrate (Curl only)")

    def test_all_ready_is_silent_and_clears_an_old_note(self):
        gui = _neutral_gui({n: 0.5 for n in ALL_HIPS_AND_KNEES}, [])
        gui._neutral_text = "old"
        gui._status_var.set("Connected")
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()
        assert gui._neutral_text == ""
        assert gui._status_var.get() == "Connected"

    def test_not_connected_does_nothing(self):
        gui = _neutral_gui({"FLHL": 0.5}, [], connected=False)
        gui._neutral()
        gui._mcu.neutral_targets.assert_not_called()
        gui._mcu.send_command_joints.assert_not_called()


class TestNeutralDuringCalibration:
    """Host check of 78e18136 (e): Neutral is refused while a C sent from this
    window has no robot end line and no Hold All: its targets would move joints
    the run is driving or has parked."""

    def _running(self, monkeypatch, lines=()):
        gui = _neutral_gui({"FLHL": 0.5, "FLKL": 0.5}, [])
        gui._mcu.recent_cal_lines.return_value = list(lines)
        monkeypatch.setattr(app, "ask_calibration_settings", Mock(return_value=CalibrationChoice(128, None)))
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(128, None)
        return gui

    def test_refused_while_a_run_is_in_progress(self, monkeypatch):
        gui = self._running(monkeypatch)
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT START pwm=128 passes=SEEK,SWEEP"]
        gui._neutral()
        gui._mcu.neutral_targets.assert_not_called()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get() == app.NEUTRAL_DURING_CALIBRATION_NOTE
        assert "Hold All" in app.NEUTRAL_DURING_CALIBRATION_NOTE
        assert gui._neutral_until > time.time()

    def test_sent_once_a_run_has_ended_cleanly(self, monkeypatch):
        gui = self._running(monkeypatch)
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT DONE"]
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once_with({"FLHL": 0.5, "FLKL": 0.5})

    @pytest.mark.parametrize(
        "end", ["CAL ROBOT FAIL FRONT: FLKL no motion", "CAL ROBOT ABORTED H"]
    )
    def test_refused_after_a_failed_or_aborted_run_while_a_hip_is_out(self, monkeypatch, end):
        # HOST-1: the run may have left a hip out; Neutral would drive its knee.
        gui = self._running(monkeypatch)
        gui._mcu.joints = _hip_joints({"FLHL": 0.80})
        gui._mcu.recent_cal_lines.return_value = [end]
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        gui._mcu.neutral_targets.assert_not_called()
        assert gui._status_var.get().startswith("Neutral refused")
        assert "FLHL at 855 counts" in gui._status_var.get()

    @pytest.mark.parametrize(
        "end", ["CAL ROBOT FAIL FRONT: FLKL no motion", "CAL ROBOT ABORTED H"]
    )
    def test_sent_after_a_failed_or_aborted_run_once_every_hip_is_home(self, monkeypatch, end):
        gui = self._running(monkeypatch)
        gui._mcu.joints = _hip_joints({})
        gui._mcu.recent_cal_lines.return_value = [end]
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once_with({"FLHL": 0.5, "FLKL": 0.5})

    def test_hold_all_does_not_lift_the_refusal(self, monkeypatch):
        gui = self._running(monkeypatch)
        gui._mcu.joints = _hip_joints({"FLHL": 0.80})
        gui._hold_all()
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        gui._hold_all()  # pressing it again changes nothing
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert "Hold All" not in gui._status_var.get().split("Not home")[1]

    def test_sent_after_hold_all_once_every_hip_is_home(self, monkeypatch):
        gui = self._running(monkeypatch)
        gui._mcu.joints = _hip_joints({})
        gui._hold_all()
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once_with({"FLHL": 0.5, "FLKL": 0.5})

    def test_no_run_sent_from_this_window_does_not_block(self):
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once_with({"FLHL": 0.5})


def _hip_joints(positions, default=0.30):
    """SDK-style ``joints`` dict: every hip at ``default`` (home) except ``positions``."""
    return {
        name: SimpleNamespace(pos=positions.get(name, default))
        for name in HIP_NAMES
    }


class TestNeutralInterlock:
    """HOST-1: after a FAIL, an ABORTED run, Hold All or a jog abort, Neutral waits for
    every hall hip to be home (pos finite and <= 560/1069)."""

    def _armed(self, positions, reason_method="hold", warn_lines=()):
        gui = _neutral_gui({"FLHL": 0.5, "FLKL": 0.5}, [])
        gui._mcu.joints = _hip_joints(positions)
        gui._mcu.recent_cal_lines.return_value = list(warn_lines)
        if reason_method == "hold":
            gui._hold_all()
        return gui

    def test_unarmed_neutral_ignores_a_hip_with_no_position(self):
        # Round 6, item 8: not armed, a hip with no position does not block Neutral.
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._mcu.joints = _hip_joints({"FLHL": float("nan")})
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()
        assert not gui._hip_check_armed

    def test_unarmed_neutral_refuses_a_hall_hip_past_560(self):
        # Round 6, item 8: a hall hip known past 560 refuses Neutral, armed or not.
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._mcu.joints = _hip_joints({"FLHL": 0.95})
        assert not gui._hip_check_armed
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert "FLHL at 1016 counts" in gui._status_var.get()

    def test_hold_all_arms_it(self):
        gui = self._armed({"RRHL": 0.70})
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._hip_check_armed

    def test_hip_with_no_position_is_not_home(self):
        gui = self._armed({"MLHL": float("nan")})
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert "MLHL no position" in gui._status_var.get()

    def test_hip_exactly_at_the_limit_is_home(self):
        gui = self._armed({"FLHL": 560 / 1069})
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()

    def test_hip_a_hair_past_the_limit_blocks(self):
        gui = self._armed({"FLHL": 561 / 1069})
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()

    def test_refusal_names_every_blocking_hip_and_the_left_out_joints(self):
        warn = [
            "CAL FRONT WARN FLHL left out at 812 edges: jog it to its curl end",
            "CAL LEFT WARN RLKL nudged out, not driven back: jog it to its curl end",
        ]
        gui = self._armed({"FLHL": 812 / 1069, "RRHL": 0.9}, warn_lines=warn)
        gui._neutral()
        message = gui._status_var.get()
        assert "FLHL at 812 counts" in message and "RRHL at 962 counts" in message
        assert "The run left out: FLHL at 812 edges, RLKL nudged out." in message
        assert "Retract until its switch stops it" in message

    def test_refusal_does_not_offer_hold_all(self):
        gui = self._armed({"FLHL": 0.9})
        gui._neutral()
        message = gui._status_var.get()
        assert "press Hold All" not in message and "Hold All to" not in message
        assert "Jog each to its curl end" in message
        assert gui._neutral_until > time.time()

    def test_refusal_is_kept_in_the_cal_log(self):
        gui = self._armed({"FLHL": 0.9})
        gui._neutral()
        assert gui._cal_log_lines and gui._cal_log_lines[-1].startswith("[GUI] Neutral refused")

    def test_a_satisfied_check_disarms_it(self):
        gui = self._armed({"FLHL": 0.9})
        gui._neutral()
        gui._mcu.joints = _hip_joints({})
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()
        assert not gui._hip_check_armed
        # later: a hip with no position, but nothing re-armed the check (round 6, item 8:
        # unarmed, no position is allowed; a hall hip past 560 would be refused anyway)
        gui._mcu.joints = _hip_joints({"FLHL": float("nan")})
        gui._neutral()
        assert gui._mcu.send_command_joints.call_count == 2

    def test_jog_that_aborts_a_run_arms_it(self, monkeypatch):
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT START pwm=128 passes=SEEK,SWEEP"]
        monkeypatch.setattr(app, "ask_calibration_settings", Mock(return_value=CalibrationChoice(128, None)))
        gui._calibrate()
        gui._jog_joint("FLHL", 200)
        assert gui._hip_check_armed
        gui._mcu.send_command_jog.assert_called_once_with("FLHL", 200)

    def test_jog_release_does_not_arm_it(self, monkeypatch):
        gui = _neutral_gui({"FLHL": 0.5}, [])
        monkeypatch.setattr(app, "ask_calibration_settings", Mock(return_value=CalibrationChoice(128, None)))
        gui._calibrate()
        gui._jog_joint("FLHL", 0)
        assert not gui._hip_check_armed

    def test_jog_outside_a_run_does_not_arm_it(self):
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._jog_joint("FLHL", -200)
        assert not gui._hip_check_armed

    def test_pot_hips_are_not_checked(self):
        gui = self._armed({"FLHL": 0.95})
        gui._mcu.sensor_states.return_value = {"FLHL": "P"}
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()

    def test_done_does_not_arm_it(self, monkeypatch):
        # A hip with no position: unarmed Neutral sends (a hall hip past 560 is refused
        # armed or not, round 6 item 8, so it cannot show that DONE did not arm the check).
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._mcu.joints = _hip_joints({"FLHL": float("nan")})
        gui._mcu.recent_cal_lines.return_value = []
        monkeypatch.setattr(app, "ask_calibration_settings", Mock(return_value=CalibrationChoice(128, None)))
        gui._calibrate()
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT DONE"]
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()


class TestCalLogPane:
    """HOST-2: every CAL line of the current run is kept; the next C clears it."""

    class _Text:
        def __init__(self):
            self.rows = []  # (line, tags)

        def configure(self, **kwargs):
            pass

        def insert(self, index, text, tags=()):
            self.rows.append((text.rstrip("\n"), tuple(tags)))

        def delete(self, *a):
            self.rows.clear()

        def see(self, index):
            pass

    def _gui(self, lines=(), count=None):
        gui = _gui()
        gui._cal_log_text = self._Text()
        gui._mcu.recent_cal_lines = lambda limit=None: list(lines if limit is None else lines[-limit:])
        gui._mcu.cal_line_count = len(lines) if count is None else count
        return gui

    def test_every_new_line_is_appended_once_with_its_highlight(self):
        lines = [
            "CAL ROBOT START pwm=128 passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR",
            "CAL FRONT KNEE FLKL home=0 sw=-780 travel=780 park=513 pwm=128 (nominal 777)",
            "CAL FRONT WARN FLKL travel 780 edges, outside 765-801: T off by -3",
            "CAL FRONT FAIL FLHL stuck",
            "CAL ROBOT DONE passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR",
        ]
        gui = self._gui(lines)
        gui._update_cal_log()
        gui._update_cal_log()  # nothing new: no duplicates
        assert [r[0] for r in gui._cal_log_text.rows] == lines
        tags = [r[1] for r in gui._cal_log_text.rows]
        assert tags == [(), (), ("warn",), ("fail",), ("done",)]
        assert gui._cal_log_lines == tuple(lines)

    def test_later_lines_are_added_after_the_earlier_ones(self):
        lines = ["CAL ROBOT START pwm=128 passes=SEEK", "CAL FRONT MOVE FLKL curl"]
        gui = self._gui(lines)
        gui._update_cal_log()
        lines.append("CAL FRONT END FLKL curl")
        gui._mcu.cal_line_count = 3
        gui._update_cal_log()
        assert [r[0] for r in gui._cal_log_text.rows] == lines

    def test_non_cal_lines_never_enter_the_log(self):
        gui = self._gui(["CAL FRONT MOVE FLKL curl", "SENS FRONT FLKL:E"], count=2)
        gui._update_cal_log()
        assert [r[0] for r in gui._cal_log_text.rows] == ["CAL FRONT MOVE FLKL curl"]

    def test_a_robot_fail_line_arms_the_neutral_check(self):
        gui = self._gui(["CAL ROBOT FAIL FRONT: FLHL no motion"])
        gui._update_cal_log()
        assert gui._hip_check_armed

    def test_only_the_next_c_clears_the_log(self, monkeypatch):
        gui = self._gui(["CAL ROBOT FAIL FRONT: x"])
        gui._update_cal_log()
        gui._update_cal_status = lambda: None
        assert len(gui._cal_log_text.rows) == 1
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, None, ("FL",)))
        gui._mcu.send_command_calibrate.return_value = "C FL"
        gui._calibrate()
        rows = [r[0] for r in gui._cal_log_text.rows]
        assert len(rows) == 1 and rows[0].startswith("[GUI] started: C FL")
        assert "FL" in rows[0]

    def test_cancelled_c_leaves_the_log_alone(self, monkeypatch):
        gui = self._gui(["CAL ROBOT FAIL FRONT: x"])
        gui._update_cal_log()
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: None)
        gui._calibrate()
        assert len(gui._cal_log_text.rows) == 1

    def test_unsent_c_leaves_the_log_alone(self, monkeypatch):
        gui = self._gui(["CAL ROBOT FAIL FRONT: x"])
        gui._update_cal_log()
        gui._mcu.send_command_calibrate.return_value = None
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, None))
        gui._calibrate()
        assert len(gui._cal_log_text.rows) == 1

    def test_sdk_without_cal_lines_is_tolerated(self):
        gui = _gui()
        gui._mcu = SimpleNamespace()
        gui._update_cal_log()  # no exception

    def test_lines_since_the_send_are_counted_into_the_new_log(self, monkeypatch):
        class _Sdk:
            def __init__(self):
                self.lines = ["CAL ROBOT FAIL FRONT: old"]
                self.count = 1

            @property
            def cal_line_count(self):
                return self.count

            def recent_cal_lines(self, limit=None):
                return list(self.lines if not limit else self.lines[-limit:])

            def send_command_calibrate(self, pwm, passes, **kwargs):
                # the SDK clears its deque, then the leader's START line arrives
                self.lines = ["CAL ROBOT START pwm=128 passes=SEEK,SWEEP"]
                self.count += 1
                return "C"

        gui = _gui()
        gui._mcu = _Sdk()
        gui._cal_log_text = self._Text()
        gui._update_cal_log()
        monkeypatch.setattr(
            app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, None)
        )
        gui._calibrate()
        gui._update_cal_log()
        rows = [r[0] for r in gui._cal_log_text.rows]
        assert rows[0].startswith("[GUI] started: C")
        assert rows[1] == "CAL ROBOT START pwm=128 passes=SEEK,SWEEP"
        assert len(rows) == 2


class TestWatchdogReadout:
    def _gui(self):
        gui = _gui()
        gui._wdog_var = _FakeStringVar()
        gui._wdog_label = _FakeWidget()
        gui._ver_var = _FakeStringVar()
        gui._ver_label = _FakeWidget()
        gui._notice_var = _FakeStringVar()
        gui._notice_label = _FakeWidget()
        return gui

    def _status(self):
        return {
            r: {"enabled": True, "timeout_ms": 750, "state": "idle", "fw": "x", "pins": "REV3"}
            for r in ("FRONT", "LEFT", "RIGHT")
        }

    def test_nothing_shown_until_the_connect_check_finishes(self):
        gui = self._gui()
        gui._update_wdog_label()
        assert gui._wdog_var.get() == ""

    def test_session_result_is_shown(self):
        gui = self._gui()
        gui._mcu.keepalive_running = True
        reply = "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"
        gui._on_watchdog_session(self._status(), reply)
        assert gui._wdog_var.get() == "Watchdog: on, 750 ms, FRONT LEFT RIGHT; keep-alive running"
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_OK
        assert gui._ver_var.get().startswith("Version: FRONT a c REV3")
        assert not gui._startup_busy

    def test_old_firmware_says_so(self):
        gui = self._gui()
        gui._mcu.keepalive_running = False
        gui._on_watchdog_session({}, None)
        assert "none (old firmware)" in gui._wdog_var.get()
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_PENDING
        assert gui._ver_var.get() == "Version: no reply to V"

    def test_a_dead_keepalive_thread_turns_the_readout_red(self):
        gui = self._gui()
        gui._mcu.keepalive_running = False
        gui._on_watchdog_session(self._status(), None)
        assert "keep-alive NOT running" in gui._wdog_var.get()
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_STALE

    def test_session_worker_queries_then_reads_v_then_starts_the_keepalive(self, monkeypatch):
        gui = self._gui()
        calls = []
        gui._mcu.query_watchdog.side_effect = lambda: calls.append("query") or self._status()
        gui._mcu.read_version.side_effect = lambda: calls.append("V") or "VER x"
        gui._mcu.watchdog_ready.side_effect = lambda: calls.append("ready") or True
        gui._mcu.start_keepalive.side_effect = lambda *a, **k: calls.append("start") or True
        done = []
        gui.after = lambda ms, fn, *a: done.append((fn, a))

        class _Now:
            def __init__(self, target, daemon=None):
                self.target = target

            def start(self):
                self.target()

        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._start_watchdog_session()
        assert calls == ["query", "V", "ready", "start"]
        # Gated on _poll_telemetry's heartbeat: a hung GUI stops feeding the watchdogs.
        gui._mcu.start_keepalive.assert_called_once_with(
            heartbeat_max_age_s=app.KEEPALIVE_HEARTBEAT_MAX_AGE_S
        )
        assert done[0][0] == gui._on_watchdog_session

    def test_no_keepalive_without_every_board_reporting(self, monkeypatch):
        gui = self._gui()
        gui._mcu.query_watchdog.return_value = {}
        gui._mcu.read_version.return_value = None
        gui._mcu.watchdog_ready.return_value = False
        gui.after = lambda ms, fn, *a: None

        class _Now:
            def __init__(self, target, daemon=None):
                self.target = target

            def start(self):
                self.target()

        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._start_watchdog_session()
        gui._mcu.start_keepalive.assert_not_called()

    def test_jog_neutral_and_calibrate_wait_for_the_startup_check(self, monkeypatch):
        gui = _neutral_gui({"FLHL": 0.5}, [])
        gui._startup_busy = True
        gui._jog_joint("FLHL", 200)
        gui._mcu.send_command_jog.assert_not_called()
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get() == app.STARTUP_NOTE
        ask = Mock()
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        ask.assert_not_called()

    def test_notice_label_shows_the_newest_err_line(self):
        gui = self._gui()
        gui._mcu.notice_line_count = 2
        gui._mcu.recent_notice_lines = lambda limit=None: [
            "ERR WDOG LEFT no host command for 760 ms: motors off, homes kept; send H to re-arm"
        ]
        gui._update_notice()
        assert gui._notice_var.get().startswith("ERR WDOG LEFT no host command")
        assert "press Hold All (H) to re-arm" in gui._notice_var.get()
        assert gui._notice_label.kwargs["foreground"] == app.STATE_COLOR_STALE

    def test_notice_label_expires(self, monkeypatch):
        gui = self._gui()
        gui._mcu.notice_line_count = 1
        gui._mcu.recent_notice_lines = lambda limit=None: ["WARN T clamped FLHL (to its limits)"]
        gui._update_notice()
        assert gui._notice_var.get() == "WARN T clamped FLHL (to its limits)"
        monkeypatch.setattr(app.time, "time", lambda: gui._notice_until + 1)
        gui._update_notice()
        assert gui._notice_var.get() == ""

    def test_old_sdk_without_notices_is_tolerated(self):
        gui = self._gui()
        gui._mcu = SimpleNamespace()
        gui._update_notice()


class TestCalStatus:
    def test_empty_when_no_line(self):
        assert cal_status_text(None) == ("", "")
        assert cal_status_text("") == ("", "")

    def test_running_line_has_default_colour(self):
        text, colour = cal_status_text("CAL FRONT MOVE FLKL curl")
        assert text == "Calibration: CAL FRONT MOVE FLKL curl"
        assert colour == ""

    def test_failure_is_red(self):
        for line in (
            "CAL ROBOT FAIL LEFT: no CAL report for 135 s",
            "CAL FRONT ABORTED H",
            "CAL ROBOT BUSY",
        ):
            assert cal_status_text(line)[1] == app.STATE_COLOR_STALE

    def test_done_is_green(self):
        assert cal_status_text("CAL ROBOT DONE")[1] == app.STATE_COLOR_OK

    def test_gui_shows_latest_line(self):
        gui = _gui()
        gui._cal_var = _FakeStringVar()
        gui._cal_label = _FakeWidget()
        gui._mcu.recent_cal_lines = lambda: [
            "CAL FRONT MOVE FLHL curl",
            "CAL FRONT FAIL FLHL pot not connected",
            "CAL ROBOT FAIL FRONT: FLHL pot not connected",
        ]
        gui._update_cal_status()
        assert gui._cal_var.get() == (
            "Calibration: CAL ROBOT FAIL FRONT: FLHL pot not connected"
        )
        assert gui._cal_label.kwargs["foreground"] == app.STATE_COLOR_STALE

    def test_gui_keeps_the_robot_result_when_a_follower_line_follows(self):
        # The leader sends H before printing its FAIL; a still-running follower
        # answers "CAL LEFT ABORTED H" just after it.
        gui = _gui()
        gui._cal_var = _FakeStringVar()
        gui._cal_label = _FakeWidget()
        gui._mcu.recent_cal_lines = lambda: [
            "CAL LEFT MOVE RLHL uncurl",
            "CAL ROBOT FAIL LEFT: no CAL report for 135 s",
            "CAL LEFT ABORTED H",
        ]
        gui._update_cal_status()
        assert gui._cal_var.get() == (
            "Calibration: CAL ROBOT FAIL LEFT: no CAL report for 135 s"
        )

    def test_no_sens_refusal_is_shown_whole_in_red(self):
        line = (
            "CAL ROBOT FAIL LEFT: no SENS: flash all three boards with the same "
            "firmware, or wait a few seconds after connecting"
        )
        gui = _gui()
        gui._cal_var = _FakeStringVar()
        gui._cal_label = _FakeWidget()
        gui._mcu.recent_cal_lines = lambda: ["CAL ROBOT BUSY", line]
        gui._update_cal_status()
        assert gui._cal_var.get() == f"Calibration: {line}"
        assert gui._cal_label.kwargs["foreground"] == app.STATE_COLOR_STALE

    def test_status_label_wraps_to_the_window_width(self):
        gui = _gui()
        gui._cal_label = _FakeWidget()
        gui._wrap_cal_label(SimpleNamespace(width=900))
        assert gui._cal_label.kwargs["wraplength"] == 900 - app.CAL_LABEL_PADDING_PX
        gui._wrap_cal_label(SimpleNamespace(width=50))
        assert gui._cal_label.kwargs["wraplength"] == app.CAL_LABEL_MIN_WRAP_PX

    def test_gui_shows_progress_until_the_run_ends(self):
        gui = _gui()
        gui._cal_var = _FakeStringVar()
        gui._cal_label = _FakeWidget()
        gui._mcu.recent_cal_lines = lambda: [
            "CAL ROBOT START pwm=128 passes=SEEK,SWEEP",
            "CAL FRONT MOVE FLKL curl",
        ]
        gui._update_cal_status()
        assert gui._cal_var.get() == "Calibration: CAL FRONT MOVE FLKL curl"
        assert gui._cal_label.kwargs["foreground"] == ""

    def test_gui_clears_when_no_line(self):
        gui = _gui()
        gui._cal_var = _FakeStringVar("stale")
        gui._cal_label = _FakeWidget()
        gui._mcu.recent_cal_lines = lambda: []
        gui._update_cal_status()
        assert gui._cal_var.get() == ""

    def test_adapter_with_only_the_latest_line_is_shown(self):
        gui = _gui()
        gui._mcu = SimpleNamespace(latest_cal_line="CAL ROBOT DONE")
        gui._cal_var = _FakeStringVar()
        gui._cal_label = _FakeWidget()
        gui._update_cal_status()
        assert gui._cal_var.get() == "Calibration: CAL ROBOT DONE"

    def test_sdk_without_cal_support_is_tolerated(self):
        gui = _gui()
        gui._mcu = SimpleNamespace()  # e.g. an adapter with no latest_cal_line
        gui._cal_var = _FakeStringVar("old")
        gui._cal_label = _FakeWidget()
        gui._update_cal_status()
        assert gui._cal_var.get() == ""


# --- round 2: re-check, gates, version confirm (B1, B4, U03) -----------------------------

_REV3 = "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"
_REV2 = "VER a|a|a b|b|b c-REV2|c-REV3|c-REV3"


def _on(state="idle", **override):
    status = {
        r: {"enabled": True, "timeout_ms": 750, "state": state, "fw": "x", "pins": "REV3"}
        for r in ("FRONT", "LEFT", "RIGHT")
    }
    for role, fields in override.items():
        status[role].update(fields)
    return status


class _Now:
    """threading.Thread stand-in that runs the worker at once."""

    def __init__(self, target, daemon=None):
        self.target = target

    def start(self):
        self.target()


class _NoThread:
    """threading.Thread stand-in that never runs the worker (a Hold All re-check is not wanted)."""

    def __init__(self, target, daemon=None):
        pass

    def start(self):
        pass


def _checked_gui(status=None, reply=_REV3, keepalive=True):
    """A GUI whose connect-time check has finished: watchdog on, versions matched."""
    gui = _neutral_gui({"FLHL": 0.5, "FLKL": 0.5}, [])
    gui._wdog_var = _FakeStringVar()
    gui._wdog_label = _FakeWidget()
    gui._notice_var = _FakeStringVar()
    gui._notice_label = _FakeWidget()
    gui._wdog_status = _on() if status is None else status
    gui._ver_reply, gui._ver_checked = reply, True
    gui._mcu.keepalive_running = keepalive
    gui._mcu.joints = _hip_joints({})
    return gui


class TestWatchdogRecheck:
    def _after(self, gui):
        done = []
        gui.after = lambda ms, fn, *a: done.append((fn, a))
        return done

    def test_hold_all_asks_the_watchdog_again_and_refreshes_the_readout(self, monkeypatch):
        gui = _checked_gui(_on(state="stopped"))
        done = self._after(gui)
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._mcu.query_watchdog.return_value = _on()
        gui._mcu.watchdog_ready.return_value = True
        gui._hold_all()
        gui._mcu.send_command_joints_hold.assert_called_once()
        gui._mcu.query_watchdog.assert_called()
        assert gui._wdog_checking
        fn, args = done[0]
        fn(*args)
        assert not gui._wdog_checking and gui._wdog_status == _on()
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_OK

    def test_hold_all_before_the_connect_check_finished_does_not_query(self, monkeypatch):
        gui = _neutral_gui({}, [])  # _wdog_status is None
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._hold_all()
        gui._mcu.query_watchdog.assert_not_called()

    def test_hold_all_on_the_stm_path_does_not_query(self, monkeypatch):
        gui = _checked_gui()
        gui._stm = True
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._hold_all()
        gui._mcu.query_watchdog.assert_not_called()

    def test_a_lost_reply_is_retried_three_times_and_starts_the_keepalive(self, monkeypatch):
        gui = _checked_gui(status={}, keepalive=False)
        done = self._after(gui)
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._mcu.query_watchdog.side_effect = [{"FRONT": {}}, {}, _on()]
        gui._mcu.watchdog_ready.return_value = True
        gui._recheck_button()
        assert gui._mcu.query_watchdog.call_count == 3
        gui._mcu.start_keepalive.assert_called_once_with(
            heartbeat_max_age_s=app.KEEPALIVE_HEARTBEAT_MAX_AGE_S
        )
        done[0][0](*done[0][1])
        assert gui._wdog_status == _on()

    def test_the_button_is_refused_during_a_run(self, monkeypatch):
        gui = _checked_gui()
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._cal_awaiting_end = True
        gui._mcu.recent_cal_lines.return_value = ["CAL ROBOT START pwm=128 passes=SEEK"]
        gui._recheck_button()
        gui._mcu.query_watchdog.assert_not_called()
        assert gui._status_var.get() == app.RECHECK_DURING_CALIBRATION_NOTE

    def test_the_button_waits_for_the_connect_check(self, monkeypatch):
        gui = _checked_gui()
        gui._startup_busy = True
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._recheck_button()
        gui._mcu.query_watchdog.assert_not_called()
        assert gui._status_var.get() == app.STARTUP_NOTE

    def test_a_second_press_while_checking_does_nothing(self, monkeypatch):
        gui = _checked_gui()
        self._after(gui)
        gui._wdog_checking = True
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._recheck_button()
        gui._mcu.query_watchdog.assert_not_called()

    def test_calibrate_and_neutral_wait_for_a_running_recheck(self, monkeypatch):
        gui = _checked_gui()
        gui._wdog_checking = True
        ask = Mock()
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._neutral()
        gui._calibrate()
        gui._mcu.send_command_joints.assert_not_called()
        ask.assert_not_called()

    def test_a_trip_turns_the_readout_red_and_it_stays_red_until_a_requery(self):
        gui = _checked_gui()
        gui._update_wdog_label()
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_OK
        trip = "ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm"
        gui._mcu.notice_line_count = 1
        gui._mcu.recent_notice_lines.return_value = [trip]
        gui._notice_seen = 0
        gui._update_notice()
        assert "FRONT STOPPED: press Hold All" in gui._wdog_var.get()
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_STALE
        gui._update_wdog_label()  # the next poll must not turn it green again
        assert gui._wdog_label.kwargs["foreground"] == app.STATE_COLOR_STALE

    def test_session_stores_the_version_reply(self):
        gui = _checked_gui()
        gui._ver_var = _FakeStringVar()
        gui._ver_label = _FakeWidget()
        gui._ver_checked = False
        gui._on_watchdog_session(_on(), _REV2)
        assert gui._ver_reply == _REV2 and gui._ver_checked

    def test_the_session_query_is_retried(self, monkeypatch):
        gui = _checked_gui()
        gui._ver_var = _FakeStringVar()
        gui._ver_label = _FakeWidget()
        calls = []
        gui._mcu.query_watchdog.side_effect = lambda: calls.append("query") or (
            {"FRONT": {}} if len(calls) < 3 else _on()
        )
        gui._mcu.read_version.return_value = _REV3
        gui._mcu.watchdog_ready.return_value = True
        gui.after = lambda ms, fn, *a: None
        monkeypatch.setattr(app.threading, "Thread", _Now)
        gui._start_watchdog_session()
        assert calls == ["query"] * 3
        gui._mcu.start_keepalive.assert_called_once()


class TestMotionGatesInTheGui:
    def test_jog_is_refused_without_a_keepalive_and_says_why(self):
        gui = _checked_gui(keepalive=False)
        gui._jog_joint("FLHL", 200)
        gui._mcu.send_command_jog.assert_not_called()
        assert gui._status_var.get().startswith("Jog refused:")
        assert "keep-alive is not running" in gui._status_var.get()

    def test_a_release_still_goes_out(self):
        gui = _checked_gui(keepalive=False)
        gui._jog_joint("FLHL", 0)
        gui._mcu.send_command_jog.assert_called_once_with("FLHL", 0)

    def test_jog_goes_out_with_the_keepalive(self):
        gui = _checked_gui()
        gui._jog_joint("FLHL", 200)
        gui._mcu.send_command_jog.assert_called_once_with("FLHL", 200)

    def test_jog_is_refused_for_a_stopped_board(self):
        gui = _checked_gui(_on(LEFT={"state": "stopped"}))
        gui._jog_joint("RLHL", -200)
        gui._mcu.send_command_jog.assert_not_called()
        assert "LEFT STOPPED" in gui._status_var.get()

    def test_old_firmware_jogs_freely(self):
        gui = _checked_gui(status={}, keepalive=False)
        gui._jog_joint("FLHL", 200)
        gui._mcu.send_command_jog.assert_called_once_with("FLHL", 200)

    def test_neutral_is_refused_without_a_keepalive(self):
        gui = _checked_gui(keepalive=False)
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get().startswith("Neutral refused:")

    def test_calibrate_is_refused_without_a_keepalive_and_never_opens_the_dialog(self, monkeypatch):
        gui = _checked_gui(keepalive=False)
        ask = Mock()
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        ask.assert_not_called()
        gui._mcu.send_command_calibrate.assert_not_called()
        assert gui._status_var.get().startswith("Calibrate refused:")

    def test_everything_in_order_still_works(self, monkeypatch):
        gui = _checked_gui()
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, None))
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(128, None)
        gui2 = _checked_gui()
        gui2._neutral()
        gui2._mcu.send_command_joints.assert_called_once()


class TestVersionConfirmInTheGui:
    def _confirm(self, monkeypatch, answer):
        asked = []

        def fake(title, message, **kw):
            asked.append((title, message, kw))
            return answer

        monkeypatch.setattr(app.messagebox, "askyesno", fake, raising=False)
        return asked

    def test_a_rev2_hex_asks_before_neutral_and_no_sends_nothing(self, monkeypatch):
        gui = _checked_gui(reply=_REV2)
        asked = self._confirm(monkeypatch, False)
        gui._neutral()
        assert len(asked) == 1
        assert asked[0][0] == app.VERSION_CONFIRM_TITLE
        assert "Neutral blocked: all three boards must report the same version and -REV3" in asked[0][1]
        assert asked[0][2]["default"] == "no"
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get().startswith("Neutral blocked:")

    def test_yes_sends_it_once_and_asks_again_next_time(self, monkeypatch):
        gui = _checked_gui(reply=_REV2)
        asked = self._confirm(monkeypatch, True)
        gui._neutral()
        gui._mcu.send_command_joints.assert_called_once()
        gui._neutral()
        assert len(asked) == 2  # no sticky override

    def test_calibrate_asks_before_its_dialog(self, monkeypatch):
        gui = _checked_gui(reply=None)
        asked = self._confirm(monkeypatch, False)
        ask = Mock()
        monkeypatch.setattr(app, "ask_calibration_settings", ask)
        gui._calibrate()
        assert len(asked) == 1 and "Calibrate blocked" in asked[0][1]
        ask.assert_not_called()

    def test_calibrate_yes_opens_the_dialog_and_sends(self, monkeypatch):
        gui = _checked_gui(reply=_REV2)
        self._confirm(monkeypatch, True)
        monkeypatch.setattr(app, "ask_calibration_settings", lambda parent: CalibrationChoice(128, "SEEK"))
        gui._calibrate()
        gui._mcu.send_command_calibrate.assert_called_once_with(128, "SEEK")

    def test_a_matched_set_asks_nothing(self, monkeypatch):
        gui = _checked_gui()
        asked = self._confirm(monkeypatch, False)
        gui._neutral()
        assert asked == []
        gui._mcu.send_command_joints.assert_called_once()

    def test_the_confirm_never_overrides_a_hip_that_is_out(self, monkeypatch):
        gui = _checked_gui(reply=_REV2)
        monkeypatch.setattr(app.threading, "Thread", _NoThread)
        gui._hold_all()  # arms HOST-1 (the re-check worker is not run)
        assert gui._wdog_checking  # Hold All started a re-check ...
        gui._wdog_checking = False  # ... which has finished
        gui._mcu.joints = _hip_joints({"FLHL": 0.80})
        asked = self._confirm(monkeypatch, True)
        gui._neutral()
        assert asked == []  # refused by the hip branch before the version gate
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get().startswith("Neutral refused")


class TestNeutralCallSiteU03:
    """The tk twin of the logic tests: the GUI's Neutral acts on neutral_gate."""

    def test_the_gui_neutral_goes_through_neutral_gate(self, monkeypatch):
        gui = _checked_gui()
        seen = []
        real = app.neutral_gate

        def spy(mcu, **kw):
            seen.append(kw)
            return real(mcu, **kw)

        monkeypatch.setattr(app, "neutral_gate", spy)
        gui._neutral()
        assert seen and seen[0]["armed"] is False

    def test_a_refusing_gate_sends_nothing_and_a_hip_refusal_is_logged(self, monkeypatch):
        from firmware.gui.calibration_logic import Gate

        gui = _checked_gui()
        gui._cal_log_lines = ()
        monkeypatch.setattr(
            app, "neutral_gate", lambda mcu, **kw: Gate(False, "Neutral refused: test", app.REASON_HIP)
        )
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        gui._mcu.neutral_targets.assert_not_called()
        assert gui._status_var.get() == "Neutral refused: test"
        assert gui._cal_log_lines[-1] == "[GUI] Neutral refused: test"

    def test_the_hip_refusal_branch_is_live_in_the_real_gate(self, monkeypatch):
        gui = _checked_gui()
        monkeypatch.setattr(app.threading, "Thread", _NoThread)
        gui._hold_all()
        gui._wdog_checking = False
        gui._mcu.joints = _hip_joints({"FLHL": 0.80})
        gui._neutral()
        gui._mcu.send_command_joints.assert_not_called()
        assert gui._status_var.get().startswith("Neutral refused after Hold All")

    def test_explanation_text_describes_the_new_gates(self):
        text = " ".join(CALIBRATE_EXPLANATION.split())
        assert "Re-check watchdog button" in text
        assert "Calibrate, Neutral and every nonzero jog are refused" in text
        assert "same version and -REV3" in text
        assert "Never send C unless the robot is on its stand" in text


class _RecordingHold:
    """Records what JointRow's Tk bindings call."""

    def __init__(self):
        self.calls = []

    def on_press(self, name, pwm):
        self.calls.append(("press", name, pwm))
        return True

    def on_release(self, name):
        self.calls.append(("release", name))

    def on_leave(self, name):
        self.calls.append(("leave", name))


class TestTheJogHoldWiring:
    """Round 7, item 9 (HOST_REVIEW_6 T-3, M-2): the Tk wiring of the jog hold, by
    behaviour. test_fw3_round7_tk_wiring.py pins the same lines in the source where
    tkinter is missing. Mutants A1-A8, J4b2, J4c2 and the three-line deletion."""

    @pytest.mark.parametrize("button, sign", [("btn_retract", -1), ("btn_extend", +1)])
    def test_press_leave_and_release_reach_the_hold(self, fake_tk, button, sign):
        hold = _RecordingHold()
        row = JointRow(object(), "FLKL", 1, hold)
        widget = getattr(row, button)
        widget.bindings["<ButtonPress-1>"](None)
        widget.bindings["<Leave>"](None)
        widget.bindings["<ButtonRelease-1>"](None)
        assert hold.calls == [
            ("press", "FLKL", sign * JOG_PWM),
            ("leave", "FLKL"),
            ("release", "FLKL"),
        ]

    def test_the_window_wires_focus_out_the_tick_and_the_holds_inputs(self, fake_tk, monkeypatch):
        binds, afters = [], []
        monkeypatch.setattr(app.tk.Tk, "__init__", lambda self, *a, **k: None)
        stubs = {
            "title": lambda self, *a: None,
            "resizable": lambda self, *a: None,
            "protocol": lambda self, *a: None,
            "bind": lambda self, seq, cb: binds.append((seq, cb)),
            "after": lambda self, ms, cb: afters.append((ms, cb)),
            "_build_ui": lambda self: None,
            "_connect": lambda self: None,
        }
        for name, fn in stubs.items():
            monkeypatch.setattr(KrabbyTestGUI, name, fn, raising=False)
        mcu = Mock()
        mcu.hold_count = 7
        monkeypatch.setattr(app, "create_mcu_sdk", lambda **kw: mcu)
        gui = KrabbyTestGUI()
        assert ("<FocusOut>", gui._on_focus_out) in binds  # A1
        assert (app.JOG_TICK_MS, gui._jog_tick) in afters  # A2
        hold = gui._jog_hold
        assert isinstance(hold, JogHold)
        assert hold._send == gui._jog_joint
        assert hold._is_pressed == gui._jog_pressed  # A3
        assert hold._read_hold_count() == 7  # A4
        assert hold._frames_fresh == gui._front_frames_fresh  # A8

    def test_focus_out_of_a_child_widget_is_ignored(self):
        gui = _gui()
        gui._jog_hold = Mock()
        gui._on_focus_out(SimpleNamespace(widget=object()))
        gui._jog_hold.on_focus_out.assert_not_called()  # A7
        gui._on_focus_out(SimpleNamespace(widget=gui))
        gui._jog_hold.on_focus_out.assert_called_once_with()

    def test_the_tick_reschedules_itself_even_when_it_raises(self, monkeypatch):
        afters = []
        monkeypatch.setattr(
            KrabbyTestGUI, "after", lambda self, ms, cb: afters.append((ms, cb)), raising=False
        )
        gui = _gui()
        gui._jog_hold = Mock()
        gui._jog_hold.tick.side_effect = RuntimeError("tick failed")
        with pytest.raises(RuntimeError):
            gui._jog_tick()
        assert afters == [(app.JOG_TICK_MS, gui._jog_tick)]

    def test_hold_all_goes_through_the_joghold(self):
        gui = _gui()
        gui._hold_all()
        assert gui._jog_hold.calls == ["hold_all"]  # J4c2, on item 1's call site
        gui._mcu.send_command_joints_hold.assert_called_once_with()

    def test_hold_all_ends_the_jog_hold_before_the_h(self):
        # By behaviour, so it holds for round 6's end_for_hold() call and round 7's
        # hold_all (J4c2 at 62e60739 and re-expressed at HEAD).
        gui = _gui()
        gui._jog_hold = JogHold(lambda joint, pwm, hold_epoch=None: True)
        assert gui._jog_hold.on_press("FLKL", 200)
        seen = []
        gui._mcu.send_command_joints_hold.side_effect = lambda: seen.append(gui._jog_hold.active)
        gui._hold_all()
        assert seen == [None]

    def test_close_ends_the_hold_before_the_h(self, monkeypatch):  # A5
        order = []
        monkeypatch.setattr(
            KrabbyTestGUI, "destroy", lambda self: order.append("destroy"), raising=False
        )
        gui = _gui()
        gui._jog_hold = Mock()
        gui._jog_hold.end_for_hold.side_effect = lambda: order.append("end")
        gui._mcu.send_command_joints_hold.side_effect = lambda: order.append("H")
        gui._mcu.close.side_effect = lambda: order.append("close")
        gui._on_close()
        assert order == ["end", "H", "close", "destroy"]

    def test_close_tries_the_h_again_when_it_raises(self, monkeypatch):  # item 1
        order = []
        monkeypatch.setattr(
            KrabbyTestGUI, "destroy", lambda self: order.append("destroy"), raising=False
        )
        gui = _gui()
        gui._jog_hold = Mock()
        gui._jog_hold.end_for_hold.side_effect = lambda: order.append("end")
        answers = [OSError("write timeout"), None]

        def hold():
            order.append("H")
            answer = answers.pop(0)
            if answer is not None:
                raise answer

        gui._mcu.send_command_joints_hold.side_effect = hold
        gui._mcu.close.side_effect = lambda: order.append("close")
        gui._on_close()
        assert order == ["end", "H", "H", "close", "destroy"]  # A5, and item 1


class TestAShortHoldAll:
    """Round 8, item 1 (S7-1): send_command_joints_hold returning False (the H did not go
    out whole, no exception) is a failed Hold All, as a raise is. None stays whole: the
    STM adapter's H returns None."""

    @staticmethod
    def _hold_gui(hold, answer):
        gui = _gui()
        gui._jog_hold = hold
        gui._mcu.send_command_joints_hold.return_value = answer
        gui._cal_awaiting_end = True
        gui.notes, gui.armed = [], []
        gui._show_note = gui.notes.append
        gui._arm_hip_check = gui.armed.append
        return gui

    @staticmethod
    def _is_the_failed_note(notes):
        return (
            len(notes) == 1
            and notes[0].startswith("Hold (H) failed: ")
            and "did not go out whole" in notes[0]
            and notes[0].endswith("Press Hold All again.")
        )

    def test_a_short_h_with_a_jog_held_shows_the_note_and_owes_the_zero(self):
        hold = JogHold(lambda joint, pwm, hold_epoch=None: True)
        assert hold.on_press("FLKL", 200)
        gui = self._hold_gui(hold, False)
        gui._hold_all()
        assert self._is_the_failed_note(gui.notes)
        assert gui._cal_awaiting_end is True  # not cleared: no H reached the boards
        assert gui.armed == []  # no hip check
        assert hold.owed_zero_joints == ["FLKL"]

    def test_a_short_h_with_no_jog_hold_shows_the_note(self):
        gui = self._hold_gui(JogHold(lambda joint, pwm, hold_epoch=None: True), False)
        gui._hold_all()
        assert self._is_the_failed_note(gui.notes)
        assert gui._cal_awaiting_end is True and gui.armed == []

    def test_none_through_the_real_joghold_is_a_whole_h(self):
        gui = self._hold_gui(JogHold(lambda joint, pwm, hold_epoch=None: True), None)
        gui._hold_all()
        assert gui.notes == []
        assert gui._cal_awaiting_end is False
        assert gui.armed == [app.ARM_HOLD_ALL]

    @pytest.mark.parametrize("side_effect", [None, lambda: None])
    def test_a_mock_sdk_is_a_whole_h(self, side_effect):  # keep
        gui = _gui()
        gui._mcu.send_command_joints_hold.side_effect = side_effect
        gui._cal_awaiting_end = True
        gui.notes, gui.armed = [], []
        gui._show_note = gui.notes.append
        gui._arm_hip_check = gui.armed.append
        gui._hold_all()
        assert gui.notes == [] and gui._cal_awaiting_end is False
        assert gui.armed == [app.ARM_HOLD_ALL]

    def test_close_tries_the_h_again_when_it_comes_back_short(self, monkeypatch):
        order = []
        monkeypatch.setattr(
            KrabbyTestGUI, "destroy", lambda self: order.append("destroy"), raising=False
        )
        gui = _gui()
        gui._jog_hold = Mock()
        gui._jog_hold.end_for_hold.side_effect = lambda: order.append("end")
        answers = [False, True]
        gui._mcu.send_command_joints_hold.side_effect = lambda: (order.append("H"), answers.pop(0))[1]
        gui._mcu.close.side_effect = lambda: order.append("close")
        gui._on_close()
        assert order == ["end", "H", "H", "close", "destroy"]


class TestTheGuiKneeGuardReadsTheHipsState:
    """Round 8, item 5 (T7-3, spec S7-3): round 7 item 2's GUI call site, by behaviour. A
    pot hip (SENS state P) is skipped; a hall hip past 560 refuses the knee's uncurl."""

    @pytest.mark.parametrize("state, sent", [("P", True), ("H", False)])
    def test_an_flkl_uncurl_with_flhl_at_0_9(self, state, sent):
        from firmware import krabby_mcu

        uncurl = -200 if krabby_mcu.JOINT_CURL_PWM_SIGN["KL"] > 0 else 200
        gui = _checked_gui()
        gui._mcu.joints = {"FLHL": SimpleNamespace(pos=0.9)}
        gui._mcu.sensor_states = lambda: {"FLHL": state}
        gui._jog_joint("FLKL", uncurl)
        if sent:
            gui._mcu.send_command_jog.assert_called_once_with("FLKL", uncurl)
        else:
            gui._mcu.send_command_jog.assert_not_called()
            assert "FLKL uncurl jog refused" in gui._status_var.get()
