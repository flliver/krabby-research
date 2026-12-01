"""fw3 review round 2 host tools: the single-joint T script (acceptance step 5) and the bench
harness's motion script (B5). No serial port is opened; the SDK is a double."""

import json
import re
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("serial")

from firmware.scripts import single_joint_t as tool

ROOT = Path(__file__).resolve().parents[3]
HARNESS = ROOT / "bench" / "krabby_bench" / "_harness.py"


class _Mcu:
    """Records every call in order; scripted answers for the watchdog and the CAL lines."""

    def __init__(self, status=None, keepalive=True, seek_end="CAL ROBOT DONE passes=SEEK legs=FL,FR,RL,ML,RR,MR"):
        self.calls = []
        self._status = {r: {"enabled": True} for r in ("FRONT", "LEFT", "RIGHT")} if status is None else status
        self._keepalive = keepalive
        self.keepalive_running = False
        self.joints = {"FLHL": SimpleNamespace(pos=0.30), "FLKL": SimpleNamespace(pos=0.50)}
        self.notice_line_count = 0
        self._notices = []
        self._cal = []
        self._seek_end = seek_end
        self.beats = 0

    def start_keepalive_if_watchdog(self, tries=1):
        self.calls.append(("keepalive", tries))
        self.keepalive_running = bool(self._status) and self._keepalive and len(self._status) == 3
        return self._status

    def keepalive_heartbeat(self):
        self.beats += 1

    def send_command_calibrate(self, pwm=None, passes=None, legs=None):
        self.calls.append(("C", pwm, passes))
        if self._seek_end:
            self._cal = [self._seek_end]
        return "C SEEK"

    def recent_cal_lines(self, limit=None):
        return list(self._cal)

    def send_command_joints(self, cmds):
        self.calls.append(("T", dict(cmds)))
        for name, value in cmds.items():
            self.joints[name] = SimpleNamespace(pos=value)

    def send_command_joints_hold(self):
        self.calls.append(("H",))

    def recent_notice_lines(self, limit=None):
        return list(self._notices if limit is None else self._notices[-limit:])

    def notice(self, line):
        self._notices.append(line)
        self.notice_line_count += 1


def _run(mcu, targets, seek=False, settle=0.02, out=None):
    out = out if out is not None else []
    status = tool.run(
        mcu, targets, seek=seek, pwm=None, settle_s=settle, out=out.append, sleep=lambda s: None
    )
    return status, out


class TestParseTargets:
    def test_names_values_and_case(self):
        assert tool.parse_targets(["flhl=0.1", "FLKL=1"]) == [("FLHL", 0.1), ("FLKL", 1.0)]

    @pytest.mark.parametrize("bad", ["FLHL", "FLHL=", "FLHL=x", "FLHL=1.5", "FLHL=-0.1", "FL=0.5", "=0.5"])
    def test_bad_targets_are_usage_errors(self, bad):
        with pytest.raises(tool.UsageError):
            tool.parse_targets([bad])


class TestRun:
    def test_the_keepalive_comes_first_then_c_seek_then_each_t_then_h(self):
        mcu = _Mcu()
        status, out = _run(mcu, [("FLHL", 0.1), ("FLKL", 0.9)], seek=True)
        assert status == 0
        kinds = [c[0] for c in mcu.calls]
        assert kinds == ["keepalive", "C", "T", "T", "H"]
        assert mcu.calls[0] == ("keepalive", 3)  # three tries
        assert mcu.calls[1] == ("C", None, "SEEK")
        assert mcu.beats > 0  # the wait loops beat the keep-alive heartbeat
        assert any("keep-alive running" in line for line in out)

    def test_one_t_line_per_target(self):
        mcu = _Mcu()
        _run(mcu, [("FLHL", 0.1), ("FLHL", 0.03)])
        assert [c[1] for c in mcu.calls if c[0] == "T"] == [{"FLHL": 0.1}, {"FLHL": 0.03}]

    def test_old_firmware_runs_without_a_keepalive_and_says_so(self):
        mcu = _Mcu(status={})
        status, out = _run(mcu, [("FLHL", 0.1)])
        assert status == 0 and any("old firmware" in line for line in out)
        assert ("T", {"FLHL": 0.1}) in mcu.calls

    def test_a_half_covered_robot_is_never_driven(self):
        mcu = _Mcu(status={"FRONT": {"enabled": True}})
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1
        assert [c[0] for c in mcu.calls] == ["keepalive", "H"]  # nothing sent but the hold
        assert any("not every board is covered" in line for line in out)

    def test_h_is_sent_even_when_the_run_stops(self):
        mcu = _Mcu(seek_end="CAL ROBOT FAIL FRONT: ABORTED W")
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1 and mcu.calls[-1] == ("H",)
        assert not any(c[0] == "T" for c in mcu.calls)
        assert any("calibration did not finish" in line for line in out)

    def test_an_err_line_during_c_seek_aborts_it(self):
        mcu = _Mcu(seek_end=None)
        orig = mcu.send_command_calibrate

        def calibrate(*a, **k):
            r = orig(*a, **k)
            mcu.notice("ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm")
            return r

        mcu.send_command_calibrate = calibrate
        status, out = _run(mcu, [("FLHL", 0.1)], seek=True)
        assert status == 1 and any("stopped by ERR WDOG FRONT" in line for line in out)
        assert mcu.calls[-1] == ("H",)

    def test_notices_during_a_target_are_reported(self):
        mcu = _Mcu()
        orig = mcu.send_command_joints

        def send(cmds):
            orig(cmds)
            mcu.notice("ERR STALL FLHL")

        mcu.send_command_joints = send
        _, out = _run(mcu, [("FLHL", 0.1)])
        assert any("ERR STALL FLHL" in line for line in out)

    def test_the_readout_gives_edges_for_a_hip(self):
        text = tool.format_result({"joint": "FLHL", "target": 0.1, "start": 0.0, "end": 0.1, "notices": []})
        assert "hip 107 edges, target 107" in text
        assert "no position" in tool.format_result(
            {"joint": "FLKL", "target": 1.0, "start": None, "end": None, "notices": []}
        )

    def test_wait_beating_beats_before_after_and_in_between(self):
        mcu = _Mcu()
        slept = []
        tool.wait_beating(mcu, 0.35, slept.append, step=0.1)
        assert slept == pytest.approx([0.1, 0.1, 0.1, 0.05])
        assert mcu.beats == 5
        assert tool.BEAT_STEP_S < 0.5  # the SDK's heartbeat age limit


class TestMainRefusals:
    def test_seek_without_on_table_is_refused_before_anything_connects(self, monkeypatch, capsys):
        monkeypatch.setattr(tool, "KrabbyMCUSDK", lambda **k: pytest.fail("connected"))
        with pytest.raises(SystemExit) as exc:
            tool.main(["--seek", "FLHL=0.1"])
        assert exc.value.code == 2
        assert "unless --on-table" in capsys.readouterr().err

    def test_nothing_to_do_is_refused(self, monkeypatch):
        monkeypatch.setattr(tool, "KrabbyMCUSDK", lambda **k: pytest.fail("connected"))
        with pytest.raises(SystemExit):
            tool.main([])

    def test_a_bad_target_is_refused(self, monkeypatch):
        monkeypatch.setattr(tool, "KrabbyMCUSDK", lambda **k: pytest.fail("connected"))
        with pytest.raises(SystemExit):
            tool.main(["FLHL=2"])

    def test_the_docstring_carries_the_rules(self):
        doc = tool.__doc__
        assert "keep-alive" in doc and "--on-table" in doc and "never send" in doc.lower()


# --- B5: the bench harness's motion script ---------------------------------------------


def _motion_script():
    src = HARNESS.read_text(encoding="utf-8")
    m = re.search(r'_MOTION_SCRIPT = r"""(.*?)"""', src, re.S)
    assert m, "motion script not found"
    return m.group(1)


class _BenchMcu:
    def __init__(self, status):
        self.events = []
        self._status = status
        self.keepalive_running = False
        self.joints = {"FLHL": types.SimpleNamespace(pot=500, saf=10, pos=0.3, en=(1, 0), pwm=(0, 0))}

    def connect(self):
        return True

    def start_keepalive_if_watchdog(self, tries=1):
        self.events.append(("start_keepalive_if_watchdog", tries))
        self.keepalive_running = len(self._status) == 3
        return self._status

    def keepalive_heartbeat(self):
        self.events.append(("beat",))

    def send_command_jog(self, joint, pwm):
        self.events.append(("jog", joint, pwm))

    def send_command_joints_hold(self):
        self.events.append(("hold",))

    def close(self):
        self.events.append(("close",))


def _exec_motion(monkeypatch, capsys, status):
    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "time", lambda: clock["t"])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    mcu = _BenchMcu(status)
    stub = types.ModuleType("firmware.krabby_mcu")
    stub.KrabbyMCUSDK = lambda: mcu
    monkeypatch.setitem(sys.modules, "firmware.krabby_mcu", stub)
    monkeypatch.setattr(sys, "argv", ["-c", "FLHL", "100", "2.0"])
    code = 0
    try:
        exec(compile(_motion_script(), "<motion>", "exec"), {"__name__": "__main__"})
    except SystemExit as exc:
        code = exc.code or 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    return mcu, code, json.loads(lines[-1])


ALL_THREE = {r: {"enabled": True} for r in ("FRONT", "LEFT", "RIGHT")}


class TestBenchMotionScript:
    def test_it_starts_the_keepalive_before_the_first_jog(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(monkeypatch, capsys, ALL_THREE)
        assert code == 0 and result["ok"] and result["keepalive"] is True
        kinds = [e[0] for e in mcu.events]
        assert kinds.index("start_keepalive_if_watchdog") < kinds.index("jog")
        assert mcu.events[kinds.index("start_keepalive_if_watchdog")] == ("start_keepalive_if_watchdog", 3)

    def test_the_sampling_loop_beats_the_heartbeat_during_a_two_second_jog(self, monkeypatch, capsys):
        mcu, _, _ = _exec_motion(monkeypatch, capsys, ALL_THREE)
        first = next(i for i, e in enumerate(mcu.events) if e[0] == "jog" and e[2] != 0)
        stop = next(i for i, e in enumerate(mcu.events) if i > first and e[0] == "jog" and e[2] == 0)
        beats = sum(1 for e in mcu.events[first:stop] if e == ("beat",))
        assert beats >= 2.0 / 0.05 - 2  # one per 50 ms sample
        # no gap in the loop longer than the heartbeat age limit: sleeps are 50 ms
        assert "time.sleep(0.05)" in _motion_script()

    def test_old_firmware_still_jogs_without_a_keepalive(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(monkeypatch, capsys, {})
        assert code == 0 and result["ok"] and result["keepalive"] is False

    def test_a_half_covered_robot_is_not_jogged(self, monkeypatch, capsys):
        mcu, code, result = _exec_motion(monkeypatch, capsys, {"FRONT": {"enabled": True}})
        assert code == 1 and not result["ok"]
        assert "only, keep-alive not started" in result["detail"]
        assert not any(e[0] == "jog" for e in mcu.events)
        assert ("close",) in mcu.events

    def test_the_harness_file_names_the_fix(self):
        src = HARNESS.read_text(encoding="utf-8")
        assert "start_keepalive_if_watchdog(tries=3)" in src
        assert src.count("keepalive_heartbeat()") >= 3
