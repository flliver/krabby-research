"""Round 7, item 2: single_joint_t's knee guard runs before every target, not once, and a pot hip
(SENS state P) is not judged as a hall hip. No serial port is opened; the SDK is a double."""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("serial")

from firmware import __main__ as menu
from firmware import krabby_mcu
from firmware.gui.calibration_logic import knee_guard_from_joints, knee_guard_from_targets
from firmware.scripts import single_joint_t as tool
from tests.unit.firmware.test_fw3_round2_tools import _Mcu, _run
from tests.unit.firmware.test_main_menu_calibration import _GateMcu, _on, _run_menu

UNCURL = -200 if krabby_mcu.JOINT_CURL_PWM_SIGN["KL"] > 0 else 200


class _Moving(_Mcu):
    """The round-2 double, plus: sending ``T <key>`` also moves ``moves[key]`` = (joint, pos)
    (a hip that goes out while an earlier target runs), and SENS states."""

    def __init__(self, moves=None, states=None, **kw):
        super().__init__(**kw)
        self.moves = moves or {}
        self.states = states or {}

    def send_command_joints(self, cmds):
        super().send_command_joints(cmds)
        for name in cmds:
            if name in self.moves:
                joint, pos = self.moves[name]
                self.joints[joint] = SimpleNamespace(pos=pos)

    def sensor_states(self):
        return dict(self.states)


def _sent(mcu):
    return [c[1] for c in mcu.calls if c[0] == "T"]


def _kinds(mcu):
    return [c[0] for c in mcu.calls]


class TestTheLiveGuardBeforeEachTarget:
    def test_a_hip_that_moves_during_an_earlier_target_stops_the_knee(self):
        mcu = _Moving(moves={"FRHL": ("FLHL", 0.6)})
        mcu.joints["FRHL"] = SimpleNamespace(pos=0.30)
        status, out = _run(mcu, [("FRHL", 0.1), ("FLKL", 0.5)])
        assert status == 1
        assert _sent(mcu) == [{"FRHL": 0.1}]  # T FRHL only
        assert _kinds(mcu)[-1] == "H"  # the finally H still goes
        text = "\n".join(out)
        assert "FLKL T refused" in text and "FLHL reads 641 counts" in text
        stop = [i for i, line in enumerate(out) if "no further target is sent" in line]
        assert stop and out.index(next(l for l in out if "FLKL T refused" in l)) < stop[0]

    def test_a_hip_that_stays_home_lets_every_target_go(self):
        mcu = _Moving()
        status, _ = _run(mcu, [("FLHL", 0.4), ("FLKL", 0.5)])
        assert status == 0
        assert _sent(mcu) == [{"FLHL": 0.4}, {"FLKL": 0.5}]

    def test_the_up_front_check_on_the_live_hip_still_sends_no_t(self):
        mcu = _Moving()
        mcu.joints["FLHL"] = SimpleNamespace(pos=0.9)
        status, out = _run(mcu, [("FLKL", 0.5)])
        assert status == 1 and _sent(mcu) == [] and _kinds(mcu)[-1] == "H"
        assert any("FLKL T refused" in line for line in out)


    def test_the_up_front_check_looks_at_every_target_not_only_the_first(self):
        # a knee anywhere in the list, with its hip already out: no T at all (Y13)
        mcu = _Moving()
        mcu.joints["FLHL"] = SimpleNamespace(pos=0.9)
        status, out = _run(mcu, [("FRHL", 0.1), ("FLKL", 0.5)])
        assert status == 1 and _sent(mcu) == []
        assert any("FLKL T refused" in line for line in out)


class TestTheListCheck:
    def test_a_hip_target_past_560_refuses_its_knee_before_any_t(self):
        mcu = _Moving()  # FLHL is live at 0.30: the live check passes
        status, out = _run(mcu, [("FLHL", 0.6), ("FLKL", 0.5)])
        assert status == 1
        assert _sent(mcu) == []  # not even the hip's T
        assert _kinds(mcu)[-1] == "H"
        assert any("FLKL T refused" in line for line in out)

    def test_the_boundary_is_in_edges_0_524_passes_and_0_525_does_not(self):
        ok = _Moving()
        status, _ = _run(ok, [("FLHL", 0.524), ("FLKL", 0.5)])
        assert status == 0 and _sent(ok) == [{"FLHL": 0.524}, {"FLKL": 0.5}]
        bad = _Moving()
        status, _ = _run(bad, [("FLHL", 0.525), ("FLKL", 0.5)])
        assert status == 1 and _sent(bad) == []

    def test_only_the_last_hip_target_before_the_knee_counts(self):
        mcu = _Moving()  # the double moves the hip to each T
        status, out = _run(mcu, [("FLHL", 0.6), ("FLHL", 0.1), ("FLKL", 0.5)])
        assert status == 0
        assert _sent(mcu) == [{"FLHL": 0.6}, {"FLHL": 0.1}, {"FLKL": 0.5}]
        assert not any("refused" in line for line in out)

    def test_a_late_hip_target_after_the_knee_does_not_count(self):
        mcu = _Moving()
        status, _ = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.5), ("FLHL", 0.6)])
        assert status == 0 and len(_sent(mcu)) == 3

    def test_another_legs_hip_target_does_not_refuse(self):
        mcu = _Moving()
        status, _ = _run(mcu, [("FRHL", 0.9), ("FLKL", 0.5)])
        assert status == 0 and _sent(mcu) == [{"FRHL": 0.9}, {"FLKL": 0.5}]

    def test_the_helper_alone(self):
        assert knee_guard_from_targets([("FLHL", 0.6), ("FLKL", 0.5)])
        assert not knee_guard_from_targets([("FLKL", 0.5), ("FLHL", 0.6)])
        assert not knee_guard_from_targets([("FLHL", 0.6), ("FLHL", 0.1), ("FLKL", 0.5)])
        assert not knee_guard_from_targets([("FLHL", 0.6), ("FLKL", 0.5)], {"FLHL": "P"})
        assert knee_guard_from_targets([("FLHL", 0.6), ("FLKL", 0.5)], {"FLHL": "E"})


class TestAPotHipIsNotJudgedAsAHallHip:
    def _hip(self, state, hip_pos=0.9):
        mcu = _Moving(states={"FLHL": state} if state else {})
        mcu.joints["FLHL"] = SimpleNamespace(pos=hip_pos)
        return mcu

    def test_the_function_skips_a_p_hip_and_judges_any_other(self):
        joints = {"FLHL": SimpleNamespace(pos=0.9)}
        assert knee_guard_from_joints("FLKL", joints, UNCURL) is not None  # no states: hall
        assert knee_guard_from_joints("FLKL", joints, UNCURL, states={"FLHL": "P"}) is None
        assert knee_guard_from_joints("FLKL", joints, None, states={"FLHL": "P"}) is None
        assert knee_guard_from_joints("FLKL", joints, UNCURL, states={"FLHL": "E"}) is not None
        assert knee_guard_from_joints("FLKL", joints, UNCURL, states={"FRHL": "P"}) is not None  # another hip

    def test_a_knee_t_goes_with_a_pot_hip_and_is_refused_with_a_hall_hip(self):
        pot = self._hip("P")
        status, _ = _run(pot, [("FLKL", 0.5)])
        assert status == 0 and _sent(pot) == [{"FLKL": 0.5}]
        hall = self._hip("H")
        status, out = _run(hall, [("FLKL", 0.5)])
        assert status == 1 and _sent(hall) == []
        assert any("FLHL reads 962 counts" in line for line in out)

    def test_the_list_check_skips_a_pot_hip_too(self):
        # FLHL is a pot hip: T FLHL 0.9 goes, and the knee after it is not refused by the
        # list check, nor by the live check once the (pot) hip has moved
        pot = _Moving(states={"FLHL": "P"})
        status, _ = _run(pot, [("FLHL", 0.9), ("FLKL", 0.5)])
        assert status == 0 and _sent(pot) == [{"FLHL": 0.9}, {"FLKL": 0.5}]
        hall = _Moving(states={"FLHL": "H"})
        status, _ = _run(hall, [("FLHL", 0.9), ("FLKL", 0.5)])
        assert status == 1 and _sent(hall) == []

    def test_a_double_without_sensor_states_judges_every_hip_as_hall(self):
        mcu = _Mcu()
        mcu.joints["FLHL"] = SimpleNamespace(pos=0.9)
        status, _ = _run(mcu, [("FLKL", 0.5)])
        assert status == 1

    def test_the_menu_frame_for_an_uncurl_jog_follows_the_state(self, monkeypatch, capsys):
        key = "a" if UNCURL < 0 else "q"  # FLKL retract (uncurl) on FRONT

        def frames(state):
            mcu = _GateMcu([_on()])
            mcu.joints = {"FLHL": SimpleNamespace(pos=0.9)}
            mcu.sensor_states = lambda: {"FLHL": state}
            _run_menu(monkeypatch, [lambda m, p: None] * 2, initial_pressed={key}, mcu=mcu)
            return mcu.jog_frames()

        pot = frames("P")
        assert pot and all(f["FLKL"] != 0 for f in pot)
        assert "FLKL uncurl jog refused" not in capsys.readouterr().out
        hall = frames("H")
        assert hall and all(f["FLKL"] == 0 for f in hall)
        assert "FLKL uncurl jog refused" in capsys.readouterr().out


ROOT = Path(__file__).resolve().parents[3]


class TestCallSitePins:
    """The GUI's call site (app.py) is pinned on its source: tk is not importable here."""

    def test_the_menu_passes_the_sensor_states(self):
        src = (ROOT / "firmware" / "__main__.py").read_text()
        assert "knee_guard_from_joints(name, joints, pwm, states=sens_states)" in src
        assert "sens_states = _sensor_states(mcu)" in src

    def test_single_joint_t_passes_the_sensor_states_at_both_checks(self):
        src = (ROOT / "firmware" / "scripts" / "single_joint_t.py").read_text()
        assert src.count("knee_guard_from_joints(name, mcu.joints, states=_sensor_states(mcu))") == 2
        assert "knee_guard_from_targets(targets, _sensor_states(mcu))" in src
