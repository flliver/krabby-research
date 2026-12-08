"""fw3 round 6 (HOST_REVIEW_5) host tools, single_joint_t's parts: the run end read in order
(item 7), the knee guard before any T (item 8), QuickEdit off at start (item 9), the 150
default speed (item 11) and tolerated relay losses that do not set the exit status
(item 12). No serial port is opened; the SDK is a double."""

from types import SimpleNamespace

import pytest

pytest.importorskip("serial")

from firmware.krabby_mcu import HOST_CAL_DEFAULT_PWM, build_calibrate_command
from firmware.scripts import single_joint_t as tool
from tests.unit.firmware.test_fw3_round2_tools import _Mcu, _run

RELAY_LOSS = "ERR FWD LEFT: line overflow (>337 B), discarded"
WDOG_ERR = "ERR WDOG FRONT no host command for 760 ms: motors off"
START = "CAL ROBOT START passes=SEEK legs=FL,FR,RL,ML,RR,MR"
MOVE = "CAL ROBOT MOVE FL knee curl"
ERROR = "CAL ROBOT ERROR usage: C [legs] [SEEK|SWEEP] [pwm]"
DONE = "CAL ROBOT DONE passes=SEEK legs=FL,FR,RL,ML,RR,MR"


class _ScriptedCalMcu(_Mcu):
    """C SEEK's CAL lines arrive one more at a time, one look at recent_cal_lines each."""

    def __init__(self, lines, **kw):
        super().__init__(seek_end=None, **kw)
        self._script = list(lines)
        self._looks = 0

    def recent_cal_lines(self, limit=None):
        self._looks += 1
        return self._script[: self._looks]


# --- item 7: wait_for_seek reads the run's end in order -----------------------------------


class TestWaitForSeekEnd:
    def _wait(self, lines, timeout=5.0):
        mcu = _ScriptedCalMcu(lines)
        out = []
        end = tool.wait_for_seek(mcu, timeout, lambda s: None, 0, out.append)
        return end, out

    def test_an_error_before_start_is_the_end(self):
        end, _ = self._wait([ERROR])
        assert end == ERROR

    def test_an_error_after_start_is_a_damaged_line_and_the_run_goes_on_to_done(self):
        end, out = self._wait([START, MOVE, ERROR, DONE])
        assert end == DONE
        assert any("damaged line" in line and ERROR in line for line in out)
        assert sum(ERROR in line for line in out) == 1  # logged once, not on every look

    def test_start_then_error_keeps_waiting_until_the_timeout(self):
        mcu = _ScriptedCalMcu([START, ERROR])
        out = []
        with pytest.raises(RuntimeError, match="no CAL ROBOT end line"):
            tool.wait_for_seek(mcu, 0.2, lambda s: None, 0, out.append)
        assert mcu._looks > 2  # it kept looking
        assert sum(ERROR in line for line in out) == 1

    @pytest.mark.parametrize("end", ["CAL ROBOT FAIL FL knee", "CAL ROBOT ABORTED"])
    def test_fail_and_aborted_after_start_still_end_it(self, end):
        got, _ = self._wait([START, ERROR, end])
        assert got == end

    def test_run_stops_on_an_error_before_start_and_sends_no_target(self):
        mcu = _ScriptedCalMcu([ERROR])
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1 and not any(c[0] == "T" for c in mcu.calls)
        assert mcu.calls[-1] == ("H",)

    def test_run_goes_through_a_damaged_line_to_its_targets(self):
        mcu = _ScriptedCalMcu([START, MOVE, ERROR, DONE])
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 0 and ("T", {"FLHL": 0.1}) in mcu.calls


# --- item 8: the knee guard, before any T ---------------------------------------------------


def _with_hip(edges=None, pos=None, knee=0.50):
    mcu = _Mcu()
    mcu.joints = {"FLKL": SimpleNamespace(pos=knee)}
    if edges is not None:
        mcu.joints["FLHL"] = SimpleNamespace(pos=edges / tool.HIP_EDGES)
    if pos is not None:
        mcu.joints["FLHL"] = SimpleNamespace(pos=pos)
    return mcu


class TestKneeGuard:
    def test_a_knee_target_with_its_hip_at_600_edges_stops_before_any_t(self):
        mcu = _with_hip(edges=600)
        status, out = _run(mcu, [("FLKL", 0.5)])
        assert status == 1
        assert not any(c[0] == "T" for c in mcu.calls)
        assert mcu.calls[-1] == ("H",)  # H still goes out
        assert any("FLKL" in line and "FLHL" in line and "600" in line for line in out)

    def test_the_same_target_goes_with_the_hip_at_0_524(self):
        mcu = _with_hip(pos=0.524)
        status, _ = _run(mcu, [("FLKL", 0.5)])
        assert status == 0 and ("T", {"FLKL": 0.5}) in mcu.calls

    def test_560_edges_goes_and_561_does_not(self):
        ok = _with_hip(edges=560)
        assert _run(ok, [("FLKL", 0.5)])[0] == 0
        refused = _with_hip(edges=561)
        assert _run(refused, [("FLKL", 0.5)])[0] == 1
        assert not any(c[0] == "T" for c in refused.calls)

    def test_a_hip_with_no_position_does_not_block(self):
        mcu = _with_hip()  # no FLHL in joints
        status, _ = _run(mcu, [("FLKL", 0.5)])
        assert status == 0 and ("T", {"FLKL": 0.5}) in mcu.calls
        nan = _with_hip(pos=float("nan"))
        assert _run(nan, [("FLKL", 0.5)])[0] == 0

    @pytest.mark.parametrize("value", [0.0, 0.5, 0.9, 1.0])
    def test_every_knee_t_is_checked_whatever_its_value(self, value):
        mcu = _with_hip(edges=600)
        status, _ = _run(mcu, [("FLKL", value)])
        assert status == 1 and not any(c[0] == "T" for c in mcu.calls)

    def test_a_later_refused_knee_stops_the_earlier_targets_too(self):
        mcu = _with_hip(edges=600)
        mcu.joints["FRKL"] = SimpleNamespace(pos=0.5)
        mcu.joints["FRHL"] = SimpleNamespace(pos=0.1)
        status, _ = _run(mcu, [("FRKL", 0.4), ("FLKL", 0.5)])
        assert status == 1 and not any(c[0] == "T" for c in mcu.calls)

    def test_another_legs_hip_and_a_hip_target_are_not_blocked(self):
        mcu = _with_hip(edges=600)
        mcu.joints["FRHL"] = SimpleNamespace(pos=0.1)
        mcu.joints["FRKL"] = SimpleNamespace(pos=0.5)
        status, _ = _run(mcu, [("FLHL", 0.1), ("FRKL", 0.4)])
        assert status == 0 and len([c for c in mcu.calls if c[0] == "T"]) == 2

    def test_the_hip_is_read_after_the_seek(self):
        mcu = _with_hip(edges=600)
        orig = mcu.send_command_calibrate

        def seek(pwm=None, passes=None, legs=None):
            r = orig(pwm, passes, legs)
            mcu.joints["FLHL"] = SimpleNamespace(pos=0.0)  # the SEEK homed the hip
            return r

        mcu.send_command_calibrate = seek
        status, _ = _run(mcu, [("FLKL", 0.5)], seek=True)
        assert status == 0 and ("T", {"FLKL": 0.5}) in mcu.calls


# --- items 9 and 11: main() --------------------------------------------------------------


class _MainMcu(_Mcu):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.closed = False

    def connect(self):
        return True

    def close(self):
        self.closed = True


class TestMain:
    def test_the_parser_default_speed_is_150(self):
        assert HOST_CAL_DEFAULT_PWM == 150
        args = tool.build_parser().parse_args(["--on-table", "--seek"])
        assert args.pwm == 150
        assert "150" in tool.build_parser().format_help()

    def test_pwm_can_still_be_given(self):
        assert tool.build_parser().parse_args(["--seek", "--on-table", "--pwm", "120"]).pwm == 120

    def test_on_table_seek_sends_c_seek_150(self, monkeypatch):
        mcu = _MainMcu()
        monkeypatch.setattr(tool, "KrabbyMCUSDK", lambda target=None, baud=None: mcu)
        rc = tool.main(["--on-table", "--seek", "--settle", "0.02"])
        assert rc == 0 and mcu.closed
        assert ("C", 150, "SEEK") in mcu.calls
        # and that call is the wire text C SEEK 150, not a bare C SEEK
        assert build_calibrate_command(150, "SEEK") == "C SEEK 150"

    def test_an_explicit_pwm_is_the_wire_pwm(self, monkeypatch):
        mcu = _MainMcu()
        monkeypatch.setattr(tool, "KrabbyMCUSDK", lambda target=None, baud=None: mcu)
        tool.main(["--on-table", "--seek", "--pwm", "120", "--settle", "0.02"])
        assert ("C", 120, "SEEK") in mcu.calls

    def test_quick_edit_is_switched_off_at_the_start(self, monkeypatch):
        order = []
        mcu = _MainMcu()
        monkeypatch.setattr(tool, "disable_console_quick_edit", lambda: order.append("quick-edit"))

        def sdk(target=None, baud=None):
            order.append("sdk")
            return mcu

        monkeypatch.setattr(tool, "KrabbyMCUSDK", sdk)
        tool.main(["FLHL=0.1", "--settle", "0.02"])
        assert order == ["quick-edit", "sdk"]


# --- item 12: a tolerated relay loss does not set the exit status ---------------------------


class _SeekWithNotices(_ScriptedCalMcu):
    """C SEEK posts ``notices`` as the C goes out, and its end line comes after a few looks."""

    def __init__(self, notices=(), **kw):
        super().__init__([START, MOVE, DONE], **kw)
        self._to_post = list(notices)

    def send_command_calibrate(self, pwm=None, passes=None, legs=None):
        r = super().send_command_calibrate(pwm, passes, legs)
        for line in self._to_post:
            self.notice(line)
        return r


class TestToleratedRelayLoss:
    TARGETS = [("FLHL", 0.1), ("FLKL", 0.9)]

    def test_a_relay_loss_during_c_seek_then_done_and_every_target_settles_is_exit_0(self):
        mcu = _SeekWithNotices([RELAY_LOSS])
        status, out = _run(mcu, self.TARGETS, seek=True)
        assert status == 0
        assert len([c for c in mcu.calls if c[0] == "T"]) == 2
        assert any("1 tolerated relay loss" in line for line in out)
        assert any(RELAY_LOSS in line for line in out)
        assert not any("so the exit status is 1" in line for line in out)

    def test_two_relay_losses_are_counted_as_two(self):
        mcu = _SeekWithNotices([RELAY_LOSS, RELAY_LOSS.replace("LEFT", "RIGHT")])
        status, out = _run(mcu, self.TARGETS, seek=True)
        assert status == 0 and any("2 tolerated relay loss" in line for line in out)

    def test_an_err_wdog_in_the_same_place_is_exit_1(self):
        mcu = _SeekWithNotices([WDOG_ERR])
        status, out = _run(mcu, self.TARGETS, seek=True)
        assert status == 1 and not any(c[0] == "T" for c in mcu.calls)
        assert any("stopped by ERR WDOG" in line for line in out)

    def test_a_relay_loss_beside_an_err_wdog_is_still_exit_1(self):
        mcu = _SeekWithNotices([RELAY_LOSS, WDOG_ERR])
        status, _ = _run(mcu, self.TARGETS, seek=True)
        assert status == 1

    def test_a_relay_loss_after_the_first_target_is_exit_1(self):
        mcu = _SeekWithNotices([RELAY_LOSS])
        orig = mcu.send_command_joints
        count = {"n": 0}

        def send(cmds):
            orig(cmds)
            count["n"] += 1
            if count["n"] == 1:
                mcu.notice(RELAY_LOSS)

        mcu.send_command_joints = send
        status, out = _run(mcu, self.TARGETS, seek=True)
        assert status == 1
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}]  # the second is not sent

    def test_a_relay_loss_on_the_last_target_is_exit_1_with_the_tolerated_one_counted_apart(self):
        mcu = _SeekWithNotices([RELAY_LOSS])
        orig = mcu.send_command_joints

        def send(cmds):
            orig(cmds)
            mcu.notice(RELAY_LOSS)

        mcu.send_command_joints = send
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1
        assert any("1 tolerated relay loss" in line for line in out)
        assert any("1 ERR line(s) arrived during the run, so the exit status is 1" in line for line in out)

    def test_a_relay_loss_during_v_with_no_seek_is_tolerated_too(self):
        mcu = _Mcu()
        orig = mcu.read_version

        def version(timeout=1.0):
            mcu.notice(RELAY_LOSS)
            return orig(timeout)

        mcu.read_version = version
        status, out = _run(mcu, [("FLHL", 0.1)])
        assert status == 0 and any("1 tolerated relay loss" in line for line in out)
