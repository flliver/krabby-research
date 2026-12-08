"""Menu option 9 (python -m firmware): the key loop must not break a calibration run."""

import math
from unittest.mock import Mock

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu
from firmware.interfaces.joint_telemetry import JointTelemetry
from firmware.krabby_mcu import JOINT_GROUP_NAMES, KrabbyMCUSDK


class _FakeMcu:
    def __init__(self):
        self.latest_cal_line = None
        self.cal_line_count = 0
        self.lines = []

    def say(self, line):
        self.latest_cal_line = line
        self.cal_line_count += 1
        self.lines.append(line)

    def recent_cal_lines(self, limit=None):
        return list(self.lines if limit is None else self.lines[-limit:])


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _watch():
    mcu = _FakeMcu()
    clock = _Clock()
    return menu.CalibrationWatch(mcu, clock=clock), mcu, clock


class TestCalibrationWatch:
    def test_inactive_until_started(self):
        watch, _, _ = _watch()
        assert not watch.active
        assert watch.poll() is None

    def test_active_after_start(self):
        watch, _, _ = _watch()
        watch.start()
        assert watch.active

    @pytest.mark.parametrize(
        "final",
        [
            "CAL ROBOT DONE",
            "CAL ROBOT FAIL LEFT: no CAL report for 135 s",
            "CAL ROBOT ABORTED H",
        ],
    )
    def test_ends_on_robot_end_line(self, final):
        watch, mcu, _ = _watch()
        watch.start()
        mcu.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")
        assert watch.poll() is None
        assert watch.active
        mcu.say(final)
        assert watch.poll() == final
        assert not watch.active
        assert watch.poll() is None

    def test_an_error_after_start_is_a_damaged_line_not_the_end(self):
        # Round 6, item 7 (H15): a damaged keep-alive during a run is a malformed C, which
        # the leader answers with CAL ROBOT ERROR <usage> while the run goes on.
        watch, mcu, _ = _watch()
        watch.start()
        mcu.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")
        assert watch.poll() is None
        mcu.say("CAL ROBOT ERROR usage: C [SEEK|SWEEP] [pwm], pwm 40-150")
        assert watch.poll() is None and watch.active
        mcu.say("CAL ROBOT DONE")
        assert watch.poll() == "CAL ROBOT DONE"

    def test_robot_end_line_followed_by_a_follower_line_still_ends_the_run(self):
        # The leader prints "CAL ROBOT FAIL" after sending H; a still-running
        # follower answers "CAL LEFT ABORTED H" right after, within one poll.
        watch, mcu, _ = _watch()
        watch.start()
        mcu.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")
        assert watch.poll() is None
        mcu.say("CAL ROBOT FAIL LEFT: no CAL report for 135 s")
        mcu.say("CAL LEFT ABORTED H")
        assert watch.poll() == "CAL ROBOT FAIL LEFT: no CAL report for 135 s"
        assert not watch.active

    def test_board_lines_do_not_end_the_run(self):
        watch, mcu, clock = _watch()
        watch.start()
        for line in (
            "CAL FRONT PASS SEEK pwm=80",
            "CAL FRONT FAIL FLKL pot not connected",
            "CAL LEFT PASS_DONE SWEEP saved",
        ):
            mcu.say(line)
            assert watch.poll() is None
        assert watch.active

    def test_busy_keeps_waiting(self):
        watch, mcu, _ = _watch()
        watch.start()
        mcu.say("CAL ROBOT BUSY")
        assert watch.poll() is None
        assert watch.active

    def test_long_silence_after_progress_does_not_end_the_run(self):
        # A single move can take 120 s with no line; only "no reply at all" times out.
        watch, mcu, clock = _watch()
        watch.start()
        mcu.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")
        clock.now += 600
        assert watch.poll() is None
        assert watch.active

    def test_no_reply_at_all_resumes_after_timeout(self):
        watch, _, clock = _watch()
        watch.start()
        clock.now += menu.CalibrationWatch.NO_REPLY_S - 1
        assert watch.poll() is None
        clock.now += 2
        message = watch.poll()
        assert message is not None and "no CAL reply" in message
        assert not watch.active

    def test_old_lines_do_not_count_as_a_reply(self):
        watch, mcu, clock = _watch()
        mcu.say("CAL ROBOT DONE")  # left over from an earlier run
        watch.start()
        assert watch.poll() is None  # stale terminal line is not this run's end
        clock.now += menu.CalibrationWatch.NO_REPLY_S + 1
        assert watch.poll() is not None

    def test_stop(self):
        watch, _, _ = _watch()
        watch.start()
        watch.stop()
        assert not watch.active


class _FakeMenuMcu:
    """Stands in for KrabbyMCUSDK in menu.main(); records what the key loop sends."""

    def __init__(self):
        self.latest_cal_line = None
        self.cal_line_count = 0
        self.lines = []
        self.events = []  # ("cal", cmd) / ("jog", frame) / ("hold",) / ("T", targets)
        self.neutral = ({}, [])  # what neutral_targets() answers: (targets, skipped)
        self.cal_legs = []  # the legs= each send_command_calibrate call got
        self.joints = {}  # telemetry, for the Neutral hip-home interlock

    def say(self, line):
        self.latest_cal_line = line
        self.cal_line_count += 1
        self.lines.append(line)

    def recent_cal_lines(self, limit=None):
        return list(self.lines if limit is None else self.lines[-limit:])

    def connect(self):
        return True

    def close(self):
        pass

    def send_command_calibrate(self, pwm=None, passes=None, legs=None):
        self.events.append(("cal", pwm, passes))
        self.cal_legs.append(legs)
        return "C"

    def neutral_targets(self, value=0.5):
        self.events.append(("neutral_targets", value))
        return self.neutral

    def send_command_joints(self, targets):
        self.events.append(("T", dict(targets)))

    def send_commands_jog(self, frame):
        self.events.append(("jog", dict(frame)))

    def send_command_joints_hold(self):
        self.events.append(("hold",))

    def jog_frames(self):
        return [e[1] for e in self.events if e[0] == "jog"]


def _home_joints(**positions):
    """Telemetry stand-in: every hip home (T 0.30) except the ones named."""
    from types import SimpleNamespace

    from firmware.gui.calibration_logic import HIP_NAMES

    return {
        name: SimpleNamespace(pos=positions.get(name, 0.30)) for name in HIP_NAMES
    }


def _run_menu(monkeypatch, steps, initial_pressed=(), mcu=None, argv=None):
    """Run menu.main() headlessly.

    ``steps`` is a list of callables(mcu, pressed); one runs each time the loop sleeps,
    so step N edits the world seen by loop iteration N+1. The loop quits when steps run
    out. Returns the fake MCU.
    """
    mcu = mcu if mcu is not None else _FakeMenuMcu()
    pressed = set(initial_pressed)
    script = iter(steps)

    def fake_sleep(_seconds):
        step = next(script, None)
        if step is None:
            monkeypatch.setattr(menu, "_quit", True)
        else:
            step(mcu, pressed)

    monkeypatch.setattr(menu, "KrabbyMCUSDK", lambda: mcu)
    monkeypatch.setattr(menu, "_read_keys", lambda: None)
    monkeypatch.setattr(menu, "is_pressed", lambda key: key in pressed)
    monkeypatch.setattr(menu, "_quit", False)
    monkeypatch.setattr(menu.time, "sleep", fake_sleep)
    monkeypatch.setattr(menu.sys, "argv", ["krabby-firmware"] + list(argv or []))
    monkeypatch.setattr(menu.sys, "platform", "win32")  # skip termios setup
    menu.main()
    return mcu


class TestMenuLoopDuringCalibration:
    def test_no_jog_frames_while_a_run_is_active(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")),
            lambda m, p: m.say("CAL FRONT MOVE FLKL curl"),
            lambda m, p: m.say("CAL FRONT END FLKL curl pot=1015 travel=0"),
            lambda m, p: m.say("CAL ROBOT DONE"),
            lambda m, p: None,  # the iteration that sees DONE
            lambda m, p: None,  # first iteration after the run: jog frames resume
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"})
        assert mcu.events[0] == ("cal", None, None)  # bare C = default speed
        # Only the two iterations after DONE send (all-zero) frames; none while it ran.
        frames = mcu.jog_frames()
        assert len(frames) == 2
        assert all(all(v == 0 for v in f.values()) for f in frames)
        # ESC (the loop's end here) always sends H, once, as the very last event.
        assert all(e[0] == "jog" for e in mcu.events[1:-1])
        assert mcu.events[-1] == ("hold",) and mcu.events.count(("hold",)) == 1

    def test_run_that_never_answers_resumes_jog_control(self, monkeypatch):
        clock = _Clock()
        monkeypatch.setattr(menu.time, "monotonic", clock)

        def tick(m, p):
            clock.now += 4.0

        mcu = _run_menu(
            monkeypatch,
            [lambda m, p: p.clear()] + [tick] * 6,
            initial_pressed={"9"},
        )
        assert mcu.jog_frames()  # resumed after the 10 s no-reply timeout

    def test_jog_key_takes_over_and_sends_its_frame(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")),
            lambda m, p: p.add("q"),  # Extend key for FLKL
            lambda m, p: None,
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"})
        frames = mcu.jog_frames()
        assert frames, "jog key pressed during a run must reach the firmware"
        assert frames[0]["FLKL"] == +menu.JOG_PWM

    def test_esc_during_a_run_sends_hold(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=80 passes=SEEK,SWEEP")),
            lambda m, p: None,
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"})
        assert mcu.events[-1] == ("hold",)
        assert mcu.jog_frames() == []

    def test_neutral_is_refused_while_a_run_is_active(self, monkeypatch, capsys):
        # Host review R3-1 (c): key 0 mid-run would send T, which aborts the run on
        # the firmware and drives the joints it has out. Refused, once per press,
        # with no neutral_targets() query and no T.
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: p.add("0"),  # pressed mid-run
            lambda m, p: None,  # still held
            lambda m, p: p.discard("0"),
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"})
        names = [e[0] for e in mcu.events]
        assert "neutral_targets" not in names and "T" not in names
        assert mcu.jog_frames() == []  # the run was not aborted either
        out = capsys.readouterr().out
        assert out.count(menu.NEUTRAL_DURING_CALIBRATION) == 1
        # HOST-5: ESC is the stop; a jog key is never offered.
        assert "press ESC to stop it" in menu.NEUTRAL_DURING_CALIBRATION
        assert "jog key" not in menu.NEUTRAL_DURING_CALIBRATION

    def test_neutral_works_again_once_the_run_has_ended(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: m.say("CAL ROBOT DONE"),
            lambda m, p: p.add("0"),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, [])
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert ("T", {"FLHL": 0.5}) in mcu.events

    def test_neutral_pressed_as_a_run_ends_in_a_fail_is_refused_while_a_hip_is_out(
        self, monkeypatch, capsys
    ):
        # HOST-1: the end line arrives with key 0 already down: the press polls the
        # watch, sees the run over, and the FAIL arms the hip-home check.
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: (m.say("CAL ROBOT FAIL FRONT: FLKL no motion"), p.add("0")),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, [])
        mcu.joints = _home_joints(FLHL=0.80)
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert not [e for e in mcu.events if e[0] in ("T", "neutral_targets")]
        out = capsys.readouterr().out
        assert "Neutral refused after a failed calibration run" in out
        assert "FLHL at 855 counts" in out
        assert "press Hold All" not in out

    def test_neutral_after_a_fail_is_sent_once_every_hip_is_home(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: (m.say("CAL ROBOT FAIL FRONT: FLKL no motion"), p.add("0")),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, [])
        mcu.joints = _home_joints()
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert ("T", {"FLHL": 0.5}) in mcu.events

    def test_a_hip_with_no_position_blocks_it_too(self, monkeypatch, capsys):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK")),
            lambda m, p: (m.say("CAL ROBOT ABORTED H"), p.add("0")),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.joints = _home_joints(RRHL=math.nan)
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert not [e for e in mcu.events if e[0] == "T"]
        assert "RRHL no position" in capsys.readouterr().out

    def test_refusal_names_the_joints_the_run_left_out(self, monkeypatch, capsys):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: (
                m.say("CAL FRONT WARN FLHL left out at 812 edges: jog it to its curl end"),
                m.say("CAL ROBOT ABORTED H"),
                p.add("0"),
            ),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.joints = _home_joints(FLHL=812 / 1069)
        _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert "The run left out: FLHL at 812 edges." in capsys.readouterr().out

    def test_jog_abort_of_a_run_arms_the_check(self, monkeypatch, capsys):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: p.add("q"),  # a jog key aborts the run on the firmware
            lambda m, p: (p.clear(), p.add("0")),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.joints = _home_joints(FLHL=0.9)
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert not [e for e in mcu.events if e[0] == "T"]
        assert "Neutral refused after a jog that aborted a calibration run" in capsys.readouterr().out

    def test_a_clean_done_leaves_neutral_alone(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK,SWEEP")),
            lambda m, p: (m.say("CAL ROBOT DONE passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR"), p.add("0")),
            lambda m, p: p.discard("0"),
        ]
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, [])
        # Unarmed: a hip with no position does not block (armed it would). Round 6, item 8:
        # a hip known past 560 now refuses Neutral armed or not.
        mcu.joints = _home_joints(FLHL=None)
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert ("T", {"FLHL": 0.5}) in mcu.events

    def test_neutral_without_any_run_is_never_blocked(self, monkeypatch):
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, [])
        mcu = _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        assert ("T", {"FLHL": 0.5}) in mcu.events

    def test_esc_without_a_run_still_sends_hold(self, monkeypatch):
        # DP-6: ESC always sends H (it re-arms a tripped board), run or no run.
        mcu = _run_menu(monkeypatch, [lambda m, p: None])
        assert mcu.events[-1] == ("hold",)
        assert mcu.events.count(("hold",)) == 1


class TestMenuJogDirection:
    """Menu keys follow the firmware convention: +PWM extends, -PWM retracts."""

    def test_extend_key_sends_positive_pwm(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"q"})
        assert mcu.jog_frames()[0]["FLKL"] == +menu.JOG_PWM

    def test_retract_key_sends_negative_pwm(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"a"})
        assert mcu.jog_frames()[0]["FLKL"] == -menu.JOG_PWM


ALL_NAMES = [n for _, names in JOINT_GROUP_NAMES for n in names]
HIPS_AND_KNEES = [n for n in ALL_NAMES if n.endswith(("HL", "KL"))]
YAWS = [n for n in ALL_NAMES if n.endswith("HY")]


class _SdkBackedMcu(_FakeMenuMcu):
    """Fake menu MCU whose neutral_targets() is the real SDK logic over set telemetry."""

    def __init__(self, positions, states=None):
        super().__init__()
        self._sdk = KrabbyMCUSDK(target=Mock())
        for name, pos in positions.items():
            self._sdk.joints[name] = JointTelemetry(
                name=name, pos=pos, pot=500, current=0, en=(0, 0), pwm=(0, 0), saf=0
            )
        self._sdk.joint_sensor_state.update(states or {})

    def neutral_targets(self, value=0.5):
        self.events.append(("neutral_targets", value))
        return self._sdk.neutral_targets(value)

    def sensor_states(self):
        return self._sdk.sensor_states()


def _neutral_sends(mcu):
    return [e[1] for e in mcu.events if e[0] == "T"]


class TestMenuNeutralKey:
    """Key 0: Neutral goes to hips and knees that have a position, never to a yaw."""

    def test_sends_exactly_the_ready_targets(self, monkeypatch):
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5, "FLKL": 0.5}, ["FRHL"])
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        assert _neutral_sends(mcu)
        assert all(sent == {"FLHL": 0.5, "FLKL": 0.5} for sent in _neutral_sends(mcu))
        assert ("neutral_targets", 0.5) in mcu.events

    def test_all_ready_never_includes_a_yaw(self, monkeypatch):
        mcu = _SdkBackedMcu({n: 0.4 for n in ALL_NAMES}, {n: "E" for n in HIPS_AND_KNEES})
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        sent = _neutral_sends(mcu)[0]
        assert set(sent) == set(HIPS_AND_KNEES)
        assert not set(sent) & set(YAWS)
        assert set(sent.values()) == {0.5}

    def test_unhomed_encoder_joints_are_skipped_and_named(self, monkeypatch, capsys):
        states = {n: "E" for n in HIPS_AND_KNEES}
        states.update({"FLHL": "e", "RRKL": "x"})
        mcu = _SdkBackedMcu({n: 0.4 for n in ALL_NAMES}, states)
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        sent = _neutral_sends(mcu)[0]
        assert "FLHL" not in sent and "RRKL" not in sent
        assert len(sent) == 10
        out = capsys.readouterr().out
        assert "Neutral sent to 10 joints; no position, skipped: FLHL, RRKL" in out

    def test_no_position_anywhere_sends_nothing_and_says_so(self, monkeypatch, capsys):
        mcu = _SdkBackedMcu({n: math.nan for n in ALL_NAMES})
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        assert _neutral_sends(mcu) == []
        assert "no hip or knee has a position yet" in capsys.readouterr().out

    def test_unhomed_after_power_up_is_sent_to_curl_only_not_to_9(self, monkeypatch, capsys):
        # R1-21: homing after a power-up needs only Curl only; key 9 sweeps and saves.
        mcu = _SdkBackedMcu(
            {n: math.nan for n in ALL_NAMES}, {n: "e" for n in HIPS_AND_KNEES}
        )
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        out = capsys.readouterr().out
        assert menu.NEUTRAL_NEEDS_CURL_ONLY in out
        assert menu.NEUTRAL_NEEDS_FULL_RUN not in out
        assert ("cal", None, None) not in mcu.events

    def test_all_ready_prints_no_note(self, monkeypatch, capsys):
        mcu = _FakeMenuMcu()
        mcu.neutral = ({n: 0.5 for n in HIPS_AND_KNEES}, [])
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
        out = capsys.readouterr().out
        assert "skipped" not in out
        assert "no hip or knee has a position" not in out
        assert len(_neutral_sends(mcu)[0]) == 12

    def test_holding_the_key_prints_the_note_once(self, monkeypatch, capsys):
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, ["FLKL"])
        steps = [lambda m, p: None] * 3
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        assert len(_neutral_sends(mcu)) == 4  # sent on every loop while held
        out = capsys.readouterr().out
        assert out.count("Neutral sent to 1 joints; no position, skipped: FLKL") == 1

    def test_pressing_again_after_a_release_prints_again(self, monkeypatch, capsys):
        mcu = _FakeMenuMcu()
        mcu.neutral = ({"FLHL": 0.5}, ["FLKL"])
        steps = [lambda m, p: p.clear(), lambda m, p: p.add("0")]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        out = capsys.readouterr().out
        assert out.count("Neutral sent to 1 joints; no position, skipped: FLKL") == 2

    def test_help_text_describes_the_new_key_and_the_nudge(self, monkeypatch, capsys):
        _run_menu(monkeypatch, [lambda m, p: None])
        out = capsys.readouterr().out
        assert "0: Neutral (0.5)" in out
        assert "never yaw" in out
        assert "a hip or knee" in out and "nudged out a little and straight back" in out
        assert "off its curl end" not in out  # no knee jog before 9 (knee nudge default)
        assert "stand" in out

    def test_help_does_not_send_power_up_homing_to_key_9(self, monkeypatch, capsys):
        # R1-21: key 9 is the full SEEK + SWEEP run that rewrites EEPROM.
        _run_menu(monkeypatch, [lambda m, p: None])
        out = capsys.readouterr().out
        assert "need 9 after every power-up" not in out
        assert "homed after every power-up with" in out
        assert "Calibrate > Curl only in the GUI" in out
        assert "9 is the FULL calibration" in out
        assert "Run 9 only with the robot on its stand" in out

    def test_help_describes_the_table_safe_sweep_and_flashing(self, monkeypatch, capsys):
        _run_menu(monkeypatch, [lambda m, p: None])
        out = " ".join(capsys.readouterr().out.split())
        assert "(per leg: knee, hip, knee again)" in out
        assert (
            "Each leg: knee curl, hip curl, knee curl, knee uncurl (its travel checked), "
            "knee park 521 counts in from its switch (264 out on the front-left leg), "
            "hip sweep to 840 with the knee parked, hip back to its curl switch, knee curl."
        ) in out
        assert "The hip's extend limit (1069) is derived, not switch-verified." in out
        assert "PWM 128 (range 110-150)" in out
        assert "70%" not in out and "end to end" not in out
        assert "inside 0-560" not in out
        assert (
            "Before 9, jog every hip to its curl end (retract until its switch stops it) and "
            "every knee to its curl end. After any reset or port reopen, do this again for any "
            "hip that may be out." in out
        )
        assert "Flash all three boards together with the same firmware." in out
        # Neutral on a solid stand: hips stay at or below 560 counts until the owner decides.
        assert "sends every hip to about 534 counts and every knee to mid-stroke" in out
        assert "keep hip targets at or below 560 counts" in out

    def test_help_and_warning_say_esc_stops_a_run_not_a_jog_key(self, monkeypatch, capsys):
        # HOST-5
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        _run_menu(monkeypatch, steps, initial_pressed={"9"})
        out = " ".join(capsys.readouterr().out.split())
        assert menu.STOP_A_RUN_TEXT in out
        assert "Press ESC to stop a run: it sends H and quits the menu" in out
        assert "do not use one to stop a run" in out
        assert "Any jog key or ESC stops it" not in out
        assert "Press any jog key or ESC to stop it" not in out
        assert out.count(menu.STOP_A_RUN_TEXT) == 2  # the help block and the key-9 warning

    def test_calibrate_warning_mentions_the_nudge_and_the_stand(self, monkeypatch, capsys):
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        _run_menu(monkeypatch, steps, initial_pressed={"9"})
        out = capsys.readouterr().out
        assert "robot on its stand" in out
        assert "A hip or knee resting fully curled" in out
        assert "nudged out a little and straight back so its sensor can be checked" in out
        assert "(at most 24 hall counts for a hip, 12 for a knee;" in out
        assert "springs out a little more, to about 20" in out
        assert "Hips sweep out 840 counts and back with the knee parked." in out
        assert "70%" not in out
        assert "flash all three boards with the same firmware, or wait" in out
        assert "a few seconds after connecting" in out
        assert "A joint that still" in out and "shows no movement stops the run" in out
        assert "jogged" not in out and "off its curl end" not in out
        assert " mm" not in out


class TestNeutralMessage:
    def test_nothing_sent(self):
        assert menu.neutral_message(0, ["FLHL"]) == (
            "Neutral: no hip or knee has a position yet - run auto-calibrate (9) with "
            "the robot on its stand"
        )

    def test_nothing_sent_and_only_unhomed_points_to_curl_only(self):
        message = menu.neutral_message(0, ["FLHL", "FLKL"], {"FLHL": "e", "FLKL": "x"})
        assert message == menu.NEUTRAL_NEEDS_CURL_ONLY
        assert "Curl only" in message and "in the GUI" in message
        assert "run auto-calibrate" not in message

    @pytest.mark.parametrize("state", ["s", "?"])
    def test_nothing_sent_with_no_stroke_or_unknown_needs_the_full_run(self, state):
        message = menu.neutral_message(0, ["FLHL", "FLKL"], {"FLHL": "e", "FLKL": state})
        assert message == menu.NEUTRAL_NEEDS_FULL_RUN
        assert "on its stand" in message

    def test_sensor_states_helper_tolerates_missing_or_odd_accessors(self):
        assert menu._sensor_states(object()) == {}
        assert menu._sensor_states(Mock(sensor_states=lambda: Mock())) == {}
        assert menu._sensor_states(Mock(sensor_states=lambda: {"FLHL": "e"})) == {
            "FLHL": "e"
        }

    def test_some_skipped(self):
        assert menu.neutral_message(11, ["MLKL"]) == (
            "Neutral sent to 11 joints; no position, skipped: MLKL"
        )

    def test_none_skipped(self):
        assert menu.neutral_message(12, []) == ""


class TestMenuLegSelection:
    """Key 9 takes a leg list (the menu's equivalent of the dialog's boxes)."""

    def test_default_is_every_leg_and_the_bare_command(self, monkeypatch):
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"})
        assert mcu.cal_legs == [None]
        assert mcu.events[0] == ("cal", None, None)

    def test_legs_option_reaches_the_sdk_in_leg_order(self, monkeypatch, capsys):
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, argv=["--legs", "rr,fl"])
        assert mcu.cal_legs == [("FL", "RR")]
        assert "Legs: FL,RR (the other legs never move)." in capsys.readouterr().out

    def test_all_six_legs_is_the_bare_command(self, monkeypatch):
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        mcu = _run_menu(
            monkeypatch, steps, initial_pressed={"9"}, argv=["--legs", "FL,FR,RL,ML,RR,MR"]
        )
        assert mcu.cal_legs == [None]

    def test_unknown_leg_is_rejected_before_connecting(self, monkeypatch, capsys):
        mcu = _FakeMenuMcu()
        monkeypatch.setattr(menu, "KrabbyMCUSDK", lambda: mcu)
        monkeypatch.setattr(menu.sys, "argv", ["krabby-firmware", "--legs", "FL,XX"])
        with pytest.raises(SystemExit):
            menu.main()
        assert "unknown leg" in capsys.readouterr().err
        assert mcu.events == []

    def test_help_mentions_the_option(self, monkeypatch, capsys):
        _run_menu(monkeypatch, [lambda m, p: None])
        out = " ".join(capsys.readouterr().out.split())
        assert "--legs FL,RR" in out


class _WatchdogMcu(_FakeMenuMcu):
    """A menu MCU that has the fw3 watchdog methods."""

    def __init__(self, status, ready, reply="VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"):
        super().__init__()
        self._status, self._ready, self._reply = status, ready, reply
        self.keepalive_running = False
        self.calls = []

    def query_watchdog(self, beat_heartbeat=False):
        self.calls.append("query")
        self.beat_flags = getattr(self, "beat_flags", []) + [beat_heartbeat]
        return self._status

    def read_version(self):
        self.calls.append("V")
        return self._reply

    def watchdog_ready(self):
        self.calls.append("ready")
        return self._ready

    def start_keepalive(self, period_s=None, heartbeat_max_age_s=None):
        self.calls.append("start")
        self.heartbeat_max_age_s = heartbeat_max_age_s
        self.keepalive_running = True
        return True

    def keepalive_heartbeat(self):
        self.heartbeats = getattr(self, "heartbeats", 0) + 1


_ON = {
    role: {"enabled": True, "timeout_ms": 750, "state": "idle", "fw": "x", "pins": "REV3"}
    for role in ("FRONT", "LEFT", "RIGHT")
}


class TestMenuKeepAlive:
    def test_started_after_connect_when_every_board_reports_the_watchdog(self, monkeypatch, capsys):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], mcu=_WatchdogMcu(_ON, True))
        assert mcu.calls == ["query", "V", "ready", "start"]
        # Gated on the menu loop's heartbeat: a hung menu stops feeding the watchdogs.
        assert mcu.heartbeat_max_age_s == menu.KEEPALIVE_HEARTBEAT_MAX_AGE_S
        out = capsys.readouterr().out
        assert "Watchdog: on, 750 ms, FRONT LEFT RIGHT; keep-alive running" in out
        assert "Version: FRONT a c REV3 | LEFT a c REV3 | RIGHT a c REV3" in out

    def test_the_menu_loop_beats_the_keepalive_heartbeat(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None, lambda m, p: None], mcu=_WatchdogMcu(_ON, True))
        assert getattr(mcu, "heartbeats", 0) >= 2

    def test_not_started_on_old_firmware(self, monkeypatch, capsys):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], mcu=_WatchdogMcu({}, False, None))
        assert "start" not in mcu.calls
        out = capsys.readouterr().out
        assert "Watchdog: none (old firmware)" in out

    def test_an_sdk_without_the_methods_is_left_alone(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None])  # _FakeMenuMcu has none
        assert mcu.events  # the loop still ran

    def test_v_is_refused_while_a_jog_key_is_held(self, monkeypatch, capsys):
        mcu = _WatchdogMcu(_ON, True)
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"v", "q"}, mcu=mcu)
        assert mcu.calls.count("V") == 1  # only the connect-time one
        assert menu.V_REFUSED_WHILE_LIVE in capsys.readouterr().out

    def test_v_is_refused_during_a_run(self, monkeypatch, capsys):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK")),
            lambda m, p: p.add("v"),
            lambda m, p: None,
        ]
        mcu = _WatchdogMcu(_ON, True)
        _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert mcu.calls.count("V") == 1
        assert menu.V_REFUSED_WHILE_LIVE in capsys.readouterr().out


# --- round 2: retries, gates, hold key, ESC, version blocking, key 9 wait ---------------

_REV3 = "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"
_REV2 = "VER a|a|a b|b|b c-REV2|c-REV3|c-REV3"


def _on(state="idle", **override):
    status = {
        role: {"enabled": True, "timeout_ms": 750, "state": state, "fw": "x", "pins": "REV3"}
        for role in ("FRONT", "LEFT", "RIGHT")
    }
    for role, fields in override.items():
        status[role].update(fields)
    return status


class _GateMcu(_WatchdogMcu):
    """A watchdog MCU whose queries answer from a script, with a notice buffer."""

    def __init__(self, answers, ready=True, reply=_REV3, running=False):
        super().__init__(answers[0] if answers else {}, ready, reply)
        self.answers = list(answers)
        self.keepalive_running = running
        self.notices = []
        self.starts = 0

    @property
    def notice_line_count(self):
        return len(self.notices)

    def recent_notice_lines(self, limit=None):
        return list(self.notices if limit is None else self.notices[-limit:])

    def query_watchdog(self, beat_heartbeat=False):
        self.calls.append("query")
        self.beat_flags = getattr(self, "beat_flags", []) + [beat_heartbeat]
        return self.answers.pop(0) if len(self.answers) > 1 else (self.answers[0] if self.answers else {})

    def start_keepalive(self, period_s=None, heartbeat_max_age_s=None):
        self.starts += 1
        return super().start_keepalive(period_s, heartbeat_max_age_s)


class TestMenuQueryRetries:
    def test_a_lost_reply_is_retried_and_the_keepalive_still_starts(self, monkeypatch):
        partial = {"FRONT": _on()["FRONT"]}
        mcu = _GateMcu([partial, partial, _on()])
        _run_menu(monkeypatch, [lambda m, p: None], mcu=mcu)
        assert mcu.calls[:4] == ["query", "query", "query", "V"]
        assert mcu.starts == 1

    def test_three_misses_leave_it_off_and_the_menu_says_so(self, monkeypatch, capsys):
        mcu = _GateMcu([{}], ready=False)
        _run_menu(monkeypatch, [lambda m, p: None], mcu=mcu)
        assert mcu.calls.count("query") == 3 and mcu.starts == 0
        assert "Watchdog: none (old firmware)" in capsys.readouterr().out

    def test_a_complete_answer_is_queried_once(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None], mcu=mcu)
        assert mcu.calls.count("query") == 1


class TestMenuHoldAndRecheckKeys:
    def test_space_sends_h_and_asks_the_watchdog_again(self, monkeypatch, capsys):
        mcu = _GateMcu([_on(), _on(state="stopped")])
        steps = [lambda m, p: (p.clear(), p.add(" ")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert ("hold",) in mcu.events[:-1]  # before ESC's own H
        assert mcu.calls.count("query") == 2
        out = capsys.readouterr().out
        assert "STOPPED: press Hold All" in out

    def test_space_works_with_no_run_and_no_jog(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={" "}, mcu=mcu)
        assert mcu.events[0] == ("hold",)

    def test_space_arms_the_hip_check_like_hold_all(self, monkeypatch, capsys):
        # HOST-1: after a hold, Neutral waits for every hip to be home
        mcu = _GateMcu([_on()])
        mcu.joints = _home_joints(FLHL=0.80)
        steps = [lambda m, p: (p.clear(), p.add(" ")), lambda m, p: (p.clear(), p.add("0")), lambda m, p: None]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert not any(e[0] in ("neutral_targets", "T") for e in mcu.events)
        assert "Neutral refused" in capsys.readouterr().out

    def test_space_ends_a_run(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK")),
            lambda m, p: p.add(" "),
            lambda m, p: p.clear(),
            lambda m, p: None,
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=_GateMcu([_on()]))
        assert mcu.events.count(("hold",)) == 2  # SPACE, then ESC
        assert mcu.jog_frames()  # jog control is back after the hold

    def test_k_rechecks_without_h(self, monkeypatch):
        mcu = _GateMcu([_on(), _on()])
        steps = [lambda m, p: (p.clear(), p.add("k")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert mcu.calls.count("query") == 2
        assert mcu.events.count(("hold",)) == 1  # only ESC's

    def test_k_is_refused_while_a_jog_key_is_held(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"k", "q"}, mcu=mcu)
        assert mcu.calls.count("query") == 1  # the connect-time one only
        assert menu.RECHECK_REFUSED_TEXT in capsys.readouterr().out

    def test_k_is_refused_during_a_run(self, monkeypatch, capsys):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK")),
            lambda m, p: p.add("k"),
            lambda m, p: None,
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=_GateMcu([_on()]))
        assert mcu.calls.count("query") == 1
        assert menu.RECHECK_REFUSED_TEXT in capsys.readouterr().out

    def test_the_hold_key_is_not_a_jog_key(self):
        assert menu.HOLD_KEY == " " and menu.HOLD_KEY not in menu.EXTEND_KEYS + menu.RETRACT_KEYS
        assert menu.RECHECK_KEY == "k" and menu.RECHECK_KEY not in menu.EXTEND_KEYS + menu.RETRACT_KEYS
        assert "h" in menu.RETRACT_KEYS  # why the hold key had to be SPACE

    def test_help_names_the_keys(self, monkeypatch, capsys):
        _run_menu(monkeypatch, [lambda m, p: None])
        out = " ".join(capsys.readouterr().out.split())
        assert "SPACE: Hold (H) and re-check the watchdog" in out
        assert "ESC: Hold (H) and quit" in out and "K: re-check watchdog" in out


class TestMenuEscAlwaysHolds:
    def test_esc_with_no_run_sends_h_last(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], mcu=_GateMcu([_on()]))
        assert mcu.events[-1] == ("hold",)

    def test_esc_after_a_trip_rearms_the_boards(self, monkeypatch):
        mcu = _GateMcu([_on()])
        steps = [lambda m, p: m.notices.append("ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm")]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert mcu.events[-1] == ("hold",)


class TestMenuMotionGates:
    def test_no_keepalive_while_the_watchdog_is_on_refuses_9_0_and_jogs(self, monkeypatch, capsys):
        # a missing WDOG reply or a dead thread: the boards would stop 0.75 s after any command
        mcu = _GateMcu([_on()], ready=False)  # ready False: the keep-alive never started
        steps = [
            lambda m, p: (p.clear(), p.add("9")),
            lambda m, p: (p.clear(), p.add("0")),
            lambda m, p: (p.clear(), p.add("q")),
            lambda m, p: p.clear(),
        ]
        _run_menu(monkeypatch, steps, initial_pressed=set(), mcu=mcu)
        names = [e[0] for e in mcu.events]
        assert "cal" not in names and "neutral_targets" not in names and "T" not in names
        assert all(all(v == 0 for v in f.values()) for f in mcu.jog_frames())
        out = capsys.readouterr().out
        assert "Calibrate refused:" in out and "Neutral refused:" in out and "Jog refused:" in out
        assert "keep-alive is not running" in out

    def test_a_running_keepalive_lets_them_through(self, monkeypatch):
        mcu = _GateMcu([_on()])
        steps = [lambda m, p: (p.clear(), p.add("q")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        assert mcu.events[0] == ("cal", None, None)

    def test_a_tripped_board_stops_the_gates_and_prints_the_hint(self, monkeypatch, capsys):
        mcu = _GateMcu([_on(), _on()])
        trip = "ERR WDOG LEFT no host command for 760 ms: motors off, homes kept; send H to re-arm"
        steps = [
            lambda m, p: m.notices.append(trip),
            lambda m, p: p.add("q"),          # refused: LEFT is stopped
            lambda m, p: (p.clear(), p.add(" ")),  # SPACE: H + re-check (answer: idle)
            lambda m, p: (p.clear(), p.add("q")),  # allowed again
            lambda m, p: None,
        ]
        _run_menu(monkeypatch, steps, mcu=mcu)
        out = capsys.readouterr().out
        assert menu.WATCHDOG_TRIPPED_HINT in out and out.count(menu.WATCHDOG_TRIPPED_HINT) == 1
        assert "Jog refused: LEFT STOPPED" in out
        frames = mcu.jog_frames()
        assert any(f["FLKL"] == 0 for f in frames[:3])
        assert frames[-2]["FLKL"] == menu.JOG_PWM  # after the re-check it moves

    def test_zero_frames_are_still_sent_while_refused(self, monkeypatch):
        mcu = _GateMcu([_on()], ready=False)
        _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"q"}, mcu=mcu)
        assert mcu.jog_frames() and all(all(v == 0 for v in f.values()) for f in mcu.jog_frames())

    def test_old_firmware_and_doubles_are_never_gated(self, monkeypatch):
        mcu = _run_menu(monkeypatch, [lambda m, p: None], initial_pressed={"q"})
        assert mcu.jog_frames()[0]["FLKL"] == menu.JOG_PWM


class TestMenuVersionBlock:
    def test_a_rev2_hex_blocks_calibrate_and_neutral(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()], reply=_REV2)
        steps = [lambda m, p: (p.clear(), p.add("0")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)
        names = [e[0] for e in mcu.events]
        assert "cal" not in names and "neutral_targets" not in names
        out = capsys.readouterr().out
        assert "Calibrate blocked: all three boards must report the same version and -REV3" in out
        assert "Neutral blocked: all three boards must report the same version and -REV3" in out
        assert "FRONT is Rev 2, expected Rev 3" in out

    def test_no_reply_to_v_blocks_too(self, monkeypatch):
        mcu = _GateMcu([_on()], reply=None)
        _run_menu(monkeypatch, [lambda m, p: p.clear()], initial_pressed={"9"}, mcu=mcu)
        assert "cal" not in [e[0] for e in mcu.events]

    def test_the_flag_overrides_it_and_says_so(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()], reply=_REV2)
        steps = [lambda m, p: p.clear(), lambda m, p: m.say("CAL ROBOT DONE")]
        _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu, argv=["--allow-version-mismatch"])
        assert mcu.events[0] == ("cal", None, None)
        assert menu.VERSION_OVERRIDE_TEXT in capsys.readouterr().out

    def test_the_flag_does_not_override_the_keepalive_gate(self, monkeypatch):
        mcu = _GateMcu([_on()], reply=_REV2, ready=False)
        _run_menu(monkeypatch, [lambda m, p: p.clear()], initial_pressed={"9"}, mcu=mcu,
                  argv=["--allow-version-mismatch"])
        assert "cal" not in [e[0] for e in mcu.events]

    def test_a_matched_rev3_set_is_not_blocked(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: p.clear()], initial_pressed={"9"}, mcu=mcu)
        assert mcu.events[0] == ("cal", None, None)

    def test_the_gate_uses_the_shared_logic(self):
        from firmware.gui import calibration_logic as logic

        assert menu.calibrate_gate is logic.calibrate_gate and menu.neutral_gate is logic.neutral_gate


class TestMenuKey9Wait:
    def test_the_wait_is_shorter_than_the_heartbeat_age_and_beats_around_it(self, monkeypatch):
        order = []
        monkeypatch.setattr(menu.time, "sleep", lambda s: order.append(("sleep", s)))
        beats = lambda: order.append(("beat",))
        menu._debounce(beats)
        assert order[0] == ("beat",) and order[-1] == ("beat",)
        slept = [x[1] for x in order if x[0] == "sleep"]
        assert len(slept) == 1 and slept[0] < menu.KEEPALIVE_HEARTBEAT_MAX_AGE_S
        assert slept[0] <= 0.3

    def test_key_9_uses_it_after_sending_c(self, monkeypatch):
        calls = []
        monkeypatch.setattr(menu, "_debounce", lambda hb=None, seconds=0.3: calls.append(hb))
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: p.clear()], initial_pressed={"9"}, mcu=mcu)
        assert calls and calls[0] == mcu.keepalive_heartbeat

    def test_no_half_second_sleep_is_left_in_the_menu(self):
        src = open(menu.__file__, encoding="utf-8").read()
        assert "time.sleep(0.5)" not in src

    def test_a_held_9_does_not_send_a_second_c_during_the_run(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None, lambda m, p: None, lambda m, p: None],
                  initial_pressed={"9"}, mcu=mcu)
        assert [e for e in mcu.events if e[0] == "cal"] == [("cal", None, None)]


# --- review 2: F3 (a released jog key stops while K, V or 0 is held), F6, F9 ---------------

_CUT_C = "ERR C refused (line cut short): send each line in one write"


def _zero(frame):
    return not any(frame.values())


class TestMenuReleasedJogStopsWhileAnotherKeyIsHeld:
    """The loop used to `continue` before sending the jog frame while K, V or 0 was held:
    the last nonzero frame kept the joint running after its key was released."""

    @pytest.mark.parametrize("key", ["k", "v", "0"])
    def test_a_zero_frame_follows_within_one_pass(self, monkeypatch, key):
        def swap(m, p):
            p.discard("q")
            p.add(key)

        steps = [swap] + [lambda m, p: None] * 6
        mcu = _GateMcu([_on()])
        mcu.neutral = ({}, [])
        _run_menu(monkeypatch, steps, initial_pressed={"q"}, mcu=mcu)
        events = mcu.events
        nonzero = [i for i, e in enumerate(events) if e[0] == "jog" and not _zero(e[1])]
        assert nonzero, "the first pass must jog FLKL"
        after = [e for e in events[nonzero[-1] + 1:] if e[0] == "jog"]
        # the very next jog frame after the last nonzero one is all zeros, and it arrives in
        # the first pass with the other key held (before the next sleep step)
        assert after and _zero(after[0][1])
        assert all(_zero(f[1]) for f in after)
        # round 3 (A1): exactly one zero frame, naming only the joint that was running;
        # the passes after it send no B at all (a B pair clears each joint's target and
        # stall window, so an idle zero frame every pass defeated ERR STALL)
        assert len(after) == 1
        assert set(after[0][1]) == {"FLKL"}

    @pytest.mark.parametrize("key", ["v", "0"])
    def test_the_zero_frame_precedes_the_v_and_the_neutral_target(self, monkeypatch, key):
        order = []
        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        orig_v = mcu.read_version
        orig_jog, orig_t = mcu.send_commands_jog, mcu.send_command_joints
        mcu.send_commands_jog = lambda f: (order.append("zero" if _zero(f) else "jog"), orig_jog(f))[0]
        mcu.send_command_joints = lambda t: (order.append("T"), orig_t(t))[0]
        mcu.read_version = lambda: (order.append("V"), orig_v())[1]
        order.clear()

        def swap(m, p):
            p.discard("q")
            p.add(key)

        _run_menu(monkeypatch, [swap, lambda m, p: p.discard(key)], initial_pressed={"q"}, mcu=mcu)
        loop = order[order.index("jog") + 1:]  # after the first pass's nonzero frame
        marker = "V" if key == "v" else "T"
        assert loop.index("zero") < loop.index(marker)

    def test_a_held_jog_key_keeps_its_frame_while_k_is_refused(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None, lambda m, p: None],
                  initial_pressed={"k", "q"}, mcu=mcu)
        frames = mcu.jog_frames()
        assert frames and all(f["FLKL"] == menu.JOG_PWM for f in frames)
        assert menu.RECHECK_REFUSED_TEXT in capsys.readouterr().out

    def test_space_sends_h_and_no_jog_frame(self, monkeypatch):
        mcu = _GateMcu([_on(), _on()])
        steps = [lambda m, p: (p.discard("q"), p.add(" ")), lambda m, p: None]
        _run_menu(monkeypatch, steps, initial_pressed={"q"}, mcu=mcu)
        holds = [i for i, e in enumerate(mcu.events) if e == ("hold",)]
        assert holds
        between = mcu.events[holds[0] + 1:holds[-1]] if len(holds) > 1 else []
        assert not any(e[0] == "jog" for e in between)

    def test_a_calibration_run_still_gets_no_jog_frames_with_k_held(self, monkeypatch):
        steps = [
            lambda m, p: (p.clear(), m.say("CAL ROBOT START pwm=128 passes=SEEK")),
            lambda m, p: p.add("k"),
            lambda m, p: None,
        ]
        mcu = _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=_GateMcu([_on()]))
        assert mcu.jog_frames() == []


class TestMenuIdlePassesSendNoJogFrame:
    """Round 3 A1: the K, V and 0 passes send a B frame only when it changes something."""

    @pytest.mark.parametrize("key", ["0", "v", "k"])
    def test_a_held_key_with_no_jog_key_writes_no_b_frame(self, monkeypatch, key):
        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        _run_menu(monkeypatch, [lambda m, p: None] * 6, initial_pressed={key}, mcu=mcu)
        assert mcu.jog_frames() == []
        if key == "0":
            assert len(_neutral_sends(mcu)) >= 5  # the T alone, every pass

    def test_a_gate_refused_neutral_writes_no_b_frame_either(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()], reply="VER a|a|a b|b|b c-REV2|c-REV2|c-REV2")
        _run_menu(monkeypatch, [lambda m, p: None] * 3, initial_pressed={"0"}, mcu=mcu)
        assert mcu.jog_frames() == []
        assert _neutral_sends(mcu) == []

    @pytest.mark.parametrize("key", ["0", "v", "k"])
    def test_a_jog_released_during_the_key_zeroes_only_its_joints_once(self, monkeypatch, key):
        def swap(m, p):
            p.discard("q")
            p.add(key)

        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        _run_menu(monkeypatch, [swap] + [lambda m, p: None] * 5, initial_pressed={"q"}, mcu=mcu)
        frames = mcu.jog_frames()
        zeros = [f for f in frames if _zero(f)]
        assert len(zeros) == 1 and set(zeros[0]) == {"FLKL"}
        assert frames[-1] is zeros[0] or frames[-1] == zeros[0]  # nothing after the zero
        assert len([f for f in frames if not _zero(f)]) >= 1

    def test_a_held_jog_key_still_sends_its_whole_frame_with_zero_held(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        _run_menu(monkeypatch, [lambda m, p: None] * 3, initial_pressed={"0", "q"}, mcu=mcu)
        frames = mcu.jog_frames()
        assert frames and all(len(f) == 18 and f["FLKL"] == menu.JOG_PWM for f in frames)
        # round-3 review F1: Neutral is refused (once) while a jog key is held, so no T
        # goes out beside a frame whose zero pairs would clear it every pass
        assert _neutral_sends(mcu) == []
        assert capsys.readouterr().out.count(menu.NEUTRAL_REFUSED_WHILE_JOGGING) == 1

    def test_neutral_goes_out_once_the_jog_key_is_released(self, monkeypatch):
        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        steps = [lambda m, p: None, lambda m, p: p.discard("q")] + [lambda m, p: None] * 3
        _run_menu(monkeypatch, steps, initial_pressed={"0", "q"}, mcu=mcu)
        events = [e for e in mcu.events if e[0] in ("jog", "T")]
        first_t = next(i for i, e in enumerate(events) if e[0] == "T")
        # the released key's stop frame (FLKL only) precedes the first T; no B after it
        assert [e for e in events[:first_t] if e[0] == "jog"][-1][1] == {"FLKL": 0}
        assert all(e[0] == "T" for e in events[first_t:])

    def test_the_normal_pass_still_sends_a_frame_every_time(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None] * 3, mcu=mcu)
        frames = mcu.jog_frames()
        assert len(frames) >= 3 and all(len(f) == 18 and _zero(f) for f in frames)


class TestMenuRefusedC:
    def _refused(self, monkeypatch, notice=_CUT_C, cal_line=None, extra_steps=()):
        def refuse(m, p):
            p.clear()
            if cal_line:
                m.say(cal_line)
            m.notices.append(notice)

        mcu = _GateMcu([_on()])
        mcu.neutral = ({"FLHL": 0.5}, [])
        steps = [refuse, lambda m, p: None, lambda m, p: None, *extra_steps]
        return _run_menu(monkeypatch, steps, initial_pressed={"9"}, mcu=mcu)

    def test_a_cut_short_c_ends_the_wait_at_once(self, monkeypatch, capsys):
        mcu = self._refused(monkeypatch)
        # jog frames resume without waiting for the 10 s no-reply timeout
        assert mcu.jog_frames()
        out = capsys.readouterr().out
        assert menu.C_REFUSED_NOTE in out

    def test_it_does_not_arm_the_hip_check(self, monkeypatch):
        # nothing moved: Neutral is not blocked by HOST-1 afterwards
        mcu = self._refused(
            monkeypatch,
            extra_steps=[lambda m, p: p.add("0"), lambda m, p: p.discard("0")],
        )
        assert ("T", {"FLHL": 0.5}) in mcu.events

    def test_a_cut_short_c_during_a_live_run_changes_nothing(self, monkeypatch):
        # a CAL line arrived: a run is live, the refused C was a second one
        mcu = self._refused(monkeypatch, cal_line="CAL ROBOT START pwm=128 passes=SEEK")
        assert mcu.jog_frames() == []

    def test_the_watch_object_reports_the_refusal_once(self):
        class Mcu(_FakeMenuMcu):
            notice_line_count = 0
            lines_ = []

            def recent_notice_lines(self, limit=None):
                return list(self.lines_)

        mcu = Mcu()
        watch = menu.CalibrationWatch(mcu)
        watch.start()
        assert watch.poll() is None and watch.active
        mcu.lines_.append(_CUT_C)
        mcu.notice_line_count = 1
        assert watch.poll() == _CUT_C
        assert not watch.active and watch.poll() is None


class TestMenuBlockingQueriesBeatTheHeartbeat:
    def test_connect_time_query_and_recheck_pass_beat_heartbeat(self, monkeypatch):
        mcu = _GateMcu([_on(), _on()])
        steps = [lambda m, p: (p.clear(), p.add("k")), lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, mcu=mcu)
        assert mcu.beat_flags and all(mcu.beat_flags)
        assert len(mcu.beat_flags) == 2


# --- round 3, A1: the menu's own writes into the single-board sim -----------------------


class _SimWire:
    """The SDK's serial port, wired to the sim's USB receive buffer."""

    is_open = True

    def __init__(self, host):
        self.host = host
        self.written = []

    def write(self, data):
        self.written.append(bytes(data))
        self.host.serial_usb_rx_write(bytes(data))

    def flush(self):
        pass


class _SimMenuMcu(_FakeMenuMcu):
    """A menu MCU whose jog and T writes are the real SDK's wire bytes, fed to the firmware.

    Each menu step calls advance(), which runs the firmware loop for one menu pass (0.3 s
    of sim time, 10 ms at a time) and collects every ERR line the board printed.
    """

    def __init__(self, host):
        super().__init__()
        self.host = host
        self._sdk = KrabbyMCUSDK(target=Mock())
        self._sdk.ser = _SimWire(host)
        self.lines_out = []  # (sim ms since the first T, line)
        self.first_t_ms = None
        self.wire = self._sdk.ser.written

    def send_commands_jog(self, frame):
        super().send_commands_jog(frame)
        self._sdk.send_commands_jog(frame)

    def send_command_joints(self, targets):
        super().send_command_joints(targets)
        if self.first_t_ms is None:
            self.first_t_ms = self.host.millis()
        self._sdk.send_command_joints(targets)

    def advance(self, ms=300):
        for _ in range(ms // 10):
            self.host.advance_millis(10)
            self.host.firmware_loop_once()
            chars = []
            while self.host.serial_usb_tx_available():
                byte = self.host.serial_usb_tx_read()
                if byte == ord("\n"):
                    self.lines_out.append((self.host.millis(), "".join(chars)))
                    chars = []
                elif byte != ord("\r"):
                    chars.append(chr(byte))

    def stall_lines(self, joint):
        return [(t, ln) for t, ln in self.lines_out if ln.startswith("ERR STALL " + joint)]


@pytest.fixture(scope="module")
def sim_host():
    from firmware.sim.host_bridge import HostLibraryNotBuiltError, load_host_bridge

    try:
        return load_host_bridge()
    except HostLibraryNotBuiltError as exc:
        pytest.skip(str(exc))


def _stuck_joint_sim(host):
    """FLHY with a pot held at one reading: a T target that the joint can never reach."""
    from firmware.sim.simulated_robot_config import SimulatedRobotConfig

    slot = SimulatedRobotConfig.front_board_rev3().slot_by_firmware_id("FLHY")
    host.reset()
    host.set_actuator_stops("FLHY", 100, 900)
    host.set_analog_read(slot.pin_pot, 100)
    host.firmware_setup()
    host.advance_millis(50)
    host.firmware_loop_once()
    while host.serial_usb_tx_available():
        host.serial_usb_tx_read()
    return slot


class TestMenuNeutralReachesErrStallInTheSim:
    def _hold_zero(self, monkeypatch, host, with_idle_zero_frame):
        _stuck_joint_sim(host)
        mcu = _SimMenuMcu(host)
        mcu.neutral = ({"FLHY": 0.5}, [])  # 500 against a pot stuck at 100
        if with_idle_zero_frame:
            # Round 2's menu: an all-zero 18-joint B frame before every Neutral T.
            real_t = mcu.send_command_joints

            def with_zero(targets):
                mcu._sdk.send_commands_jog({n: 0 for n in menu.JOINTS_FRONT})
                real_t(targets)

            mcu.send_command_joints = with_zero
        steps = [lambda m, p: m.advance()] * 14  # 4.2 s of a held key 0
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        return mcu

    def test_a_stuck_joint_under_a_held_key_0_trips_err_stall_within_about_a_second(
        self, monkeypatch, sim_host
    ):
        mcu = self._hold_zero(monkeypatch, sim_host, with_idle_zero_frame=False)
        # the menu wrote Ts and no B at all
        assert mcu.wire and all(w.startswith(b"T ") for w in mcu.wire), mcu.wire[:3]
        stalls = mcu.stall_lines("FLHY")
        assert stalls, "no ERR STALL FLHY: " + repr(mcu.lines_out[:8])
        assert stalls[0][0] - mcu.first_t_ms <= 1100

    def test_a_held_jog_key_with_key_0_sends_no_t_so_nothing_defeats_the_guard(
        self, monkeypatch, sim_host
    ):
        # Round-3 review F1: with 0 and a jog key held, round 3's menu still sent the full
        # 18-joint frame (17 zero pairs) before each Neutral T, and FLHY never tripped.
        # Now Neutral is refused while the jog key is held: only B frames go out.
        _stuck_joint_sim(sim_host)
        mcu = _SimMenuMcu(sim_host)
        mcu.neutral = ({"FLHY": 0.5}, [])
        steps = [lambda m, p: m.advance()] * 6
        _run_menu(monkeypatch, steps, initial_pressed={"0", "q"}, mcu=mcu)
        assert mcu.wire and all(w.startswith(b"B ") for w in mcu.wire), mcu.wire[:3]
        assert mcu.first_t_ms is None

    def test_the_sim_does_show_round_2s_defeat_so_the_test_can_fail(self, monkeypatch, sim_host):
        # The same run with the all-zero B frame in front of each T never trips.
        mcu = self._hold_zero(monkeypatch, sim_host, with_idle_zero_frame=True)
        assert any(w.startswith(b"B ") for w in mcu.wire)
        assert mcu.stall_lines("FLHY") == []


# --- round 4 (S3-1): a live Neutral stops before V, K or 9 -----------------------------------

_TRIP = "ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm"


class TestALiveNeutralStopsBeforeVKAnd9:
    """Round 3's only-if-needed frames skipped the zero frame when no jog key had run,
    so V or K pressed right after a tap of 0 went out with all of Neutral's targets
    live, and Neutral kept running while V or K was held."""

    def _mcu(self, answers=None):
        mcu = _GateMcu(answers or [_on()])
        mcu.neutral = ({"FLHL": 0.5, "FLKL": 0.25}, [])
        order = []
        orig_jog, orig_t = mcu.send_commands_jog, mcu.send_command_joints
        orig_v, orig_q, orig_c = mcu.read_version, mcu.query_watchdog, mcu.send_command_calibrate
        mcu.send_commands_jog = lambda f: (
            order.append("zero18" if len(f) == 18 and _zero(f) else ("zero" if _zero(f) else "jog")),
            orig_jog(f),
        )[1]
        mcu.send_command_joints = lambda t: (order.append("T"), orig_t(t))[1]
        mcu.read_version = lambda *a, **k: (order.append("V"), orig_v())[1]
        mcu.query_watchdog = lambda beat_heartbeat=False: (order.append("query"), orig_q(beat_heartbeat))[1]
        mcu.send_command_calibrate = lambda *a, **k: (order.append("C"), orig_c(*a, **k))[1]
        mcu.order = order
        return mcu

    @staticmethod
    def _after_neutral(order):
        return order[order.index("T"):]

    @staticmethod
    def _swap(old, new):
        def step(m, p):
            p.discard(old)
            p.add(new)

        return step

    def test_a_tap_of_0_then_v_sends_the_whole_zero_frame_before_the_v(self, monkeypatch):
        mcu = self._mcu()
        steps = [self._swap("0", "v"), lambda m, p: p.discard("v"), lambda m, p: None]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        tail = self._after_neutral(mcu.order)
        assert "V" in tail and "zero18" in tail
        assert tail.index("zero18") < tail.index("V"), tail

    def test_a_tap_of_0_then_k_sends_the_whole_zero_frame_before_the_query(self, monkeypatch):
        mcu = self._mcu([_on(), _on()])
        steps = [self._swap("0", "k"), lambda m, p: p.discard("k"), lambda m, p: None]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        tail = self._after_neutral(mcu.order)
        assert "query" in tail and "zero18" in tail
        assert tail.index("zero18") < tail.index("query"), tail

    def test_a_tap_of_0_then_9_stops_neutral_before_the_c(self, monkeypatch):
        mcu = self._mcu()
        steps = [self._swap("0", "9"), lambda m, p: p.clear(), lambda m, p: None]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        tail = self._after_neutral(mcu.order)
        assert "C" in tail and tail.index("zero18") < tail.index("C"), tail

    def test_a_refused_9_and_a_refused_0_stop_a_live_neutral(self, monkeypatch):
        for key in ("9", "0"):
            mcu = self._mcu()

            def trip(m, p, key=key):
                m.notices.append(_TRIP)  # FRONT reads as stopped: 9 and 0 are refused
                p.discard("0")
                p.add(key)
                m.order.append("|refused pass")

            def release(m, p):
                p.clear()
                m.order.append("|next pass")

            _run_menu(monkeypatch, [trip, release, lambda m, p: None], initial_pressed={"0"}, mcu=mcu)
            tail = self._after_neutral(mcu.order)
            assert "C" not in tail and tail.count("T") == 1, (key, tail)
            # the zero frame goes in the refused pass itself, not only in the normal pass after
            refused = tail[tail.index("|refused pass"):tail.index("|next pass")]
            assert "zero18" in refused, (key, tail)

    def test_the_flag_clears_so_one_zero_frame_is_enough(self, monkeypatch):
        mcu = self._mcu()
        steps = [self._swap("0", "v"), lambda m, p: None, lambda m, p: None, lambda m, p: p.clear()]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        tail = self._after_neutral(mcu.order)
        assert tail.count("V") >= 2  # V held for several passes
        first_v = tail.index("V")
        assert tail[:first_v].count("zero18") == 1
        assert "zero18" not in tail[first_v:first_v + 3]

    def test_hold_clears_it_too(self, monkeypatch):
        mcu = self._mcu([_on(), _on()])
        steps = [self._swap("0", " "), self._swap(" ", "v"), lambda m, p: p.clear(), lambda m, p: None]
        _run_menu(monkeypatch, steps, initial_pressed={"0"}, mcu=mcu)
        tail = self._after_neutral(mcu.order)
        assert "V" in tail and "zero18" not in tail[: tail.index("V")], tail

    def test_a_held_0_still_sends_no_frame_between_its_t_lines(self, monkeypatch):
        # Round 3, A1: the flag must not put a zero frame in front of each Neutral T.
        mcu = self._mcu()
        _run_menu(monkeypatch, [lambda m, p: None] * 5, initial_pressed={"0"}, mcu=mcu)
        assert mcu.order.count("T") >= 5
        tail = self._after_neutral(mcu.order)
        last_t = len(tail) - 1 - tail[::-1].index("T")
        assert all(x == "T" for x in tail[: last_t + 1]), tail


# --- round-4 review F4: 9 never sends C with a jog running ------------------------------------


class TestNineNeverGoesBehindAJog:
    def test_9_with_a_jog_key_held_is_refused_once_and_the_jog_keeps_its_frame(self, monkeypatch, capsys):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: None] * 4, initial_pressed={"9", "q"}, mcu=mcu)
        assert not any(e[0] == "cal" for e in mcu.events)
        frames = mcu.jog_frames()
        assert frames and all(f["FLKL"] == menu.JOG_PWM for f in frames)
        assert capsys.readouterr().out.count(menu.CALIBRATE_REFUSED_WHILE_JOGGING) == 1

    def test_a_jog_released_just_before_9_is_stopped_before_the_c(self, monkeypatch):
        def swap(m, p):
            p.discard("q")
            p.add("9")

        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [swap, lambda m, p: p.clear(), lambda m, p: None],
                  initial_pressed={"q"}, mcu=mcu)
        kinds = [(e[0], e[1] if e[0] == "jog" else None) for e in mcu.events if e[0] in ("jog", "cal")]
        cal_at = next(i for i, k in enumerate(kinds) if k[0] == "cal")
        assert kinds[cal_at - 1] == ("jog", {"FLKL": 0}), kinds[: cal_at + 1]

    def test_9_alone_sends_no_frame_before_the_c(self, monkeypatch):
        mcu = _GateMcu([_on()])
        _run_menu(monkeypatch, [lambda m, p: p.clear(), lambda m, p: None], initial_pressed={"9"}, mcu=mcu)
        before = []
        for e in mcu.events:
            if e[0] == "cal":
                break
            before.append(e)
        assert not any(e[0] == "jog" for e in before)
