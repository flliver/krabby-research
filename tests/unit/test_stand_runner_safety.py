"""Stand-net runner, host review round 2: the H latch on every H path (T1), one test per surviving mutant of the
host's mutation run (T2: M02 ... M37), and the safety fixes S1-S11 / R2 / N4 / N5. The real :class:`snr.link.Link`
runs over a fake port (no pyserial, no serial device), so the wire is what the tests read."""
from __future__ import annotations

import math
import queue
import threading
import time
import types

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.test_stand_runner_runtime import BOARD_JOINTS, _line, answers, feed_ready, run_menu


# --------------------------------------------------------------------------- a real Link over a fake port
class FakePort:
    def __init__(self):
        self.writes: list[bytes] = []
        self.is_open = True
        self.fail = None                      # an exception to raise on write

    def write(self, data):
        if self.fail is not None:
            raise self.fail
        self.writes.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    def lines(self):
        return [ln for ln in b"".join(self.writes).decode().split("\n") if ln.strip()]


class FakeSDK:
    def __init__(self, ser):
        self.ser = ser
        self.running = True
        self.last_error = None

    def send_command_joints(self, cmds):
        self.ser.write(("T " + " ".join(f"{k} {max(0.0, min(1.0, v)):.3f}" for k, v in cmds.items()) + "\n").encode())

    def send_command_jog(self, j, pwm):
        self.ser.write(f"J{j} {pwm}\n".encode())

    def send_command_calibrate(self, pwm=None, passes=None):
        self.ser.write(b"C SEEK\n")
        return "C SEEK"

    def close(self):
        self.ser.is_open = False


def real_link(recorder):
    from snr.link import Link, TeeSerial

    link = Link.__new__(Link)
    port = FakePort()
    link.port_obj = port
    link.krabby_mcu = types.SimpleNamespace(cal_robot_finished=lambda ln: bool(ln) and ln.startswith("CAL ROBOT"))
    link.recorder = recorder
    link.rx = queue.Queue()
    link.port = "fake"
    link.armed = False
    link._lock = threading.Lock()
    link.connect_sleep_s = None
    link.n_tx_t = 0
    link.last_h_t = None
    link.sdk = FakeSDK(TeeSerial(port, link._on_rx, link._on_tx))
    return link, port


@pytest.fixture(scope="module")
def net():
    from tests.unit.test_stand_runner_runtime import net as _net  # noqa: F401  (same fixture body)
    S.trainer_fixture()
    import os

    from snr import netpath
    from snr.config import MODEL_1500, MODEL_1500_SHA

    if not os.path.exists(MODEL_1500):
        pytest.skip("model_1500.pt not on this machine")
    return netpath.StandNet(MODEL_1500, MODEL_1500_SHA)


@pytest.fixture
def rig(net, tmp_path):
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.recorder import Recorder
    from snr.runner import Runner

    rec = Recorder(tmp_path)
    link, port = real_link(rec)
    con = ScriptedConsole()
    r = Runner(Settings(out_dir=str(tmp_path), post_h_watch_s=0.5), Session(strokes=dict(S.STROKES)), con,
               link=link, recorder=rec, net=net)
    feed_ready(link)
    r.service()
    r.homed = True
    r.checks_ok.update(boards=True, version=True)
    r.recover_homes()
    return r, link, port, con


def fresh(link, pos="0.500", pwm=0, en=0):
    t = time.monotonic()
    for role, joints in BOARD_JOINTS.items():
        segs = [f"{j} {'nan' if j[2:] == 'HY' else pos} 19 0 {en} {en} 0 {pwm} -500 1" for j in joints]
        link.rx.put((t, {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[role] + " " + ";".join(segs)))


def t_lines(port, since=0):
    return [ln for ln in port.lines()[since:] if ln.startswith("T ")]


# --------------------------------------------------------------------------- G2
def test_loading_the_net_leaves_grad_mode_on(net):
    import torch

    assert torch.is_grad_enabled()


# --------------------------------------------------------------------------- T1: the H latch
def _h_paths():
    from snr.runner import Abort, OperatorHold, StopAndAsk

    def monitor_abort(r, link, con):
        link.rx.put((time.monotonic(), "ERR STALL FLHL"))
        with pytest.raises(Abort):
            r.service()

    def operator(r, link, con):
        con.press_h()
        with pytest.raises(OperatorHold):
            r.service()

    def stop(r, link, con):
        with pytest.raises(StopAndAsk):
            r.stop_and_ask("test")

    def tool(r, link, con):
        r.tool_h("test")

    def internal(r, link, con):
        from snr import steps

        def boom(r_, a):
            raise RuntimeError("t")
        old = steps.STEPS["b4"]
        steps.STEPS["b4"] = boom
        try:
            answers(con, [("snr>", "b4"), ("snr>", "quit")])
            run_menu(r)
        finally:
            steps.STEPS["b4"] = old
    return {"monitor_abort": monitor_abort, "operator_h": operator, "stop_and_ask": stop, "tool_h": tool,
            "internal_error": internal}


@pytest.mark.parametrize("path", sorted(_h_paths()))
def test_no_t_on_the_wire_after_any_h_until_rearmed(rig, path):
    from snr.link import Disarmed
    from snr.runner import HoldTicker

    r, link, port, con = rig
    link.armed = r.monitor.armed = True
    fresh(link)
    r.service()
    _h_paths()[path](r, link, con)
    assert "H" in port.lines()
    assert not link.armed                                      # the latch (M35)
    n0 = len(port.lines())
    with pytest.raises(Disarmed):
        r.send_t({"FLHL": 0.5})
    with pytest.raises(Disarmed):
        HoldTicker(r, r.posture_t(r.sh.H_SETTLED), label="t").tick(time.monotonic())
    # every menu T path, the operator declining every re-arm question
    answers(con, [("snr>", "run 1"), ("Re-arm", "n"), ("joint kept driving", "n"),
                  ("snr>", "fixed 1"), ("Re-arm", "n"), ("joint kept driving", "n"),
                  ("snr>", "neutral"), ("Re-arm", "n"), ("joint kept driving", "n"),
                  ("snr>", "b2 flhl 60"), ("Re-arm", "n"), ("joint kept driving", "n"),
                  ("snr>", "quit")])
    run_menu(r)
    r.stage = r.monitor.stage = "floor"
    answers(con, [("snr>", "d1"), ("28 in", "y"), ("Re-arm", "n"), ("joint kept driving", "n"),
                  ("snr>", "d2"), ("snr>", "d3"), ("snr>", "run 1"), ("snr>", "fixed 1"), ("snr>", "quit")])
    run_menu(r)
    assert t_lines(port, n0) == []


# --------------------------------------------------------------------------- T2: the surviving mutants
def test_m02_a_knee_leaving_E_aborts(rig):
    from snr.runner import Abort

    r, link, port, con = rig
    r.monitor.armed = True
    fresh(link)
    link.rx.put((time.monotonic(), "SENS FRONT FLHY:? FLHL:E FLKL:x FRHY:? FRHL:E FRKL:E"))
    with pytest.raises(Abort, match="FLKL"):
        r.service()


def test_m07_pre_stall_fires_on_retract_too(rig):
    from snr.telemetry import RobotState

    r, *_ = rig
    st = RobotState()
    for i in range(12):
        st.feed(_line("FRONT", BOARD_JOINTS["FRONT"]).replace("FLHL 0.500 19 0 0 0 0 0", "FLHL 0.500 19 0 1 1 80 0"),
                10 + 0.05 * i)
    r.monitor.armed = True
    assert [t.rule for t in r.monitor.prestall(st)] == ["pre_stall"]


def test_m10_leg_spread_signs_each_hip_by_its_own_direction(rig):
    from snr import layout as L

    r, *_ = rig
    m = r.monitor
    m.armed, m.stage = True, "floor"
    start = {h: 500.0 for h in L.HIPS}
    m.set_targets(dict(start), 0.0, start)
    m.wrong_way(0.5, start)
    m.set_targets({h: (600.0 if i % 2 else 400.0) for i, h in enumerate(L.HIPS)}, 1.0, start)
    meas = {h: (600.0 if i % 2 else 400.0) for i, h in enumerate(L.HIPS)}    # all arrived, half up, half down
    assert m.leg_spread(meas, driving=True) == []


def test_m11_tilt_by_pitch_alone(rig):
    from snr.telemetry import ImuRecord

    r, *_ = rig
    imu = ImuRecord((-9.81 * math.sin(0.15), 0.0, 9.81 * math.cos(0.15)), (0, 0, 0), 25.0, True, 1.0)
    assert [t.rule for t in r.monitor.tilt(imu)] == ["tilt"]


def test_m13_a_stale_imu_is_imu_lost(rig):
    from snr.telemetry import ImuRecord

    r, link, *_ = rig
    m = r.monitor
    m.armed, m.stage, m.imu_live = True, "floor", True
    fresh(link)
    r.service_no_abort = None
    r.state.imu = ImuRecord((0.0, 0.0, 9.81), (0, 0, 0), 25.0, True, time.monotonic() - 2.0)
    trig = m.periodic(time.monotonic(), r.state, r.S)
    assert any(t.rule == "imu_lost" for t in trig)


def test_m15_arm_refuses_a_knee_without_E(rig):
    from snr.runner import Refused

    r, link, port, con = rig
    r.state.sens["FLKL"] = "x"
    answers(con, [("Re-arm", "y")])
    with pytest.raises(Refused, match="FLKL"):
        r.arm(why="t")
    assert t_lines(port) == []


def test_m16_a_buffered_h_still_holds_at_the_next_prompt(rig):
    from snr.runner import OperatorHold

    r, link, port, con = rig
    con.press_h()                       # pressed while the runner was busy
    with pytest.raises(OperatorHold):
        r.confirm("anything?")
    assert "H" in port.lines()


def test_m17_a_dead_port_is_link_lost(rig):
    from snr.runner import Abort

    r, link, port, con = rig
    r.monitor.armed = True
    fresh(link)
    link.sdk.running = False
    with pytest.raises(Abort, match="link_lost"):
        r.service()


def test_m18_net_step_on_the_floor_uses_the_floor_envelope(rig):
    from snr.runner import Abort

    r, link, port, con = rig
    r.stage = r.monitor.stage = "floor"
    r.limiter.reset(None, 0.62)
    fresh(link, pos="0.300")
    r.service()
    with pytest.raises(Abort, match="floor envelope"):
        r.net_step(0.62, send=False, label="t")


def test_m19_a_floor_h_clears_the_in_process_passes(rig):
    r, *_ = rig
    r.stage = "floor"
    r.proc_pass = {"d1": {"snapshot": {}}, "d2": True}
    r.tool_h("t")
    r._hold("t", "t")
    assert r.proc_pass == {}


def test_m20_arm_seeds_the_change_limit_with_the_measured_positions(rig):
    r, link, port, con = rig
    fresh(link)
    r.service()
    answers(con, [("Re-arm", "y")])
    r.arm(why="t")
    meas, _ = r.state.positions(r.S)
    assert r.bridge.last_sent and all(r.bridge.last_sent[k] == pytest.approx(v) for k, v in meas.items())


def test_m22_a_late_tick_is_a_loop_stall(rig):
    from snr.runner import Abort, HoldTicker

    r, link, port, con = rig
    link.armed = r.monitor.armed = True
    fresh(link)
    r.service()
    tk = HoldTicker(r, r.posture_t(r.sh.H_SETTLED), label="t")
    tk.n = 1
    tk.next_t = time.monotonic() - (tk.period + 0.15)
    r.ticker = tk
    with pytest.raises(Abort, match="late"):
        r.service()


def test_m23_hold_drops_the_ticker(rig):
    from snr.runner import HoldTicker

    r, *_ = rig
    r.ticker = HoldTicker(r, {}, label="t")
    r._hold("t", "t")
    assert r.ticker is None


def test_m30_an_infinite_action_is_refused(rig):
    from snr.bridge import BridgeAbort

    r, *_ = rig
    a = r._posture_action(0.9134)
    a[6] = math.inf
    with pytest.raises(BridgeAbort):
        r.bridge.desired_counts(a)


def test_m31_m32_unseen_board_and_nan_position():
    from snr.telemetry import RobotState

    st = RobotState()
    assert st.age("LEFT", 1.0) == math.inf
    st.feed(_line("FRONT", BOARD_JOINTS["FRONT"], pos="nan"), 1.0)
    _, missing = st.positions(S.STROKES)
    assert "FLHL" in missing and "FLKL" in missing


def test_m36_close_sends_h_three_times_first(rig):
    r, link, port, con = rig
    link.close()
    assert port.lines().count("H") == 3 and not port.is_open


def test_m37_send_t_checks_the_range(rig):
    r, link, port, con = rig
    link.armed = True
    with pytest.raises(ValueError):
        link.send_t({"FLHL": 1.2})
    with pytest.raises(ValueError):
        link.send_t({"FLHL": float("nan")})
    assert t_lines(port) == []


# --------------------------------------------------------------------------- S1-S11, R2, N4
def test_s1_a_logging_failure_never_blocks_h(rig):
    r, link, port, con = rig
    rec = r.recorder
    rec._raw.close()
    rec._raw = open("/dev/full", "w", buffering=1) if __import__("os").path.exists("/dev/full") else rec._raw
    link.send_h()
    assert port.lines()[-1] == "H"
    if rec.logging_failed is not None:                         # the next service pass turns it into a stop-and-ask
        from snr.runner import StopAndAsk
        with pytest.raises(StopAndAsk, match="recorder"):
            r.service()


def test_s1_tee_writes_the_port_before_recording():
    from snr.link import TeeSerial

    port = FakePort()
    order = []

    def bad_tx(t, data):
        order.append("record")
        raise OSError(28, "No space left on device")
    tee = TeeSerial(port, lambda t, raw: None, bad_tx)
    tee.write(b"\nH\n")
    assert port.writes == [b"\nH\n"] and order == ["record"]


def test_s2_h_goes_out_with_a_leading_newline_and_is_repeated(rig):
    r, link, port, con = rig
    r.tool_h("t")
    assert b"".join(port.writes).startswith(b"\nH\n")
    r.wait(0.2)
    assert port.lines().count("H") == 3


def test_s2_a_joint_still_driving_after_h_gets_h_again_and_a_jog_stop(rig):
    r, link, port, con = rig
    r.tool_h("t", jogged=["MLHL"])
    t_end = time.monotonic() + 0.5
    while time.monotonic() < t_end:                 # MLHL keeps reporting PWM 150 after the H
        fresh(link, pwm=150, en=1)
        r.service()
        time.sleep(0.02)
    assert "JMLHL 0" in port.lines()
    assert port.lines().count("H") > 3
    assert any("STILL DRIVEN" in x for x in con.log)
    fresh(link)
    assert r.wait_post_h() is False                  # dirty: the next push / jog / re-arm must not just go on


def test_s3_a_prompt_clears_the_partial_buffer():
    from snr.console import WindowsConsole

    class M:
        keys = list("y")

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    con = WindowsConsole(M(), quickedit_off=False)
    assert con.poll() is None and con.buf == "y"
    assert con.clear_partial() == "y" and con.buf == ""


def test_s4_floor_neutral_d1_fixed_run_refuse_a_raw_step(rig):
    r, link, port, con = rig
    r.stage = r.monitor.stage = "floor"
    fresh(link, pos="0.371")                          # legs at the 0.80 m posture after a floor H
    r.service()
    answers(con, [("snr>", "neutral"), ("snr>", "d1"), ("28 in", "y"), ("snr>", "fixed 1"), ("snr>", "run 1"),
                  ("snr>", "quit")])
    run_menu(r)
    assert t_lines(port) == []
    assert sum("refused" in x and "34 in" in x for x in con.log) >= 4


def test_s5_a_push_that_never_drove_is_not_valid(rig, monkeypatch):
    from snr import steps

    r, link, port, con = rig
    stop = threading.Event()

    def feeder():                                     # live, undriven telemetry: the jog never shows up in it
        while not stop.is_set():
            fresh(link)
            time.sleep(0.03)
    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    answers(con, [("ready for the PWM", "y"), ("Settled scale", "5"), ("flexing", "n")])
    try:
        push = steps.c1_push(r, "FLHL", "FLKL", 80, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert push["applied"] is False and push["valid"] is False and push["scale_before_kg"] == 1.0


def test_s6_line_console_holds_on_esc_and_h_lines():
    from snr.console import line_is_hold

    assert line_is_hold("\x1b") and line_is_hold("h") and line_is_hold(" hh ") and line_is_hold("x\x1by")
    assert not line_is_hold("b2 flhl") and not line_is_hold("") and not line_is_hold("seek")


def test_s10_a_stage_change_asks_and_sends_h(rig):
    from snr import steps

    r, link, port, con = rig
    link.armed = True
    answers(con, [("FLOOR stage", "y")])
    steps.set_stage(r, "floor")
    assert r.stage == "floor" and not link.armed and "H" in port.lines()
    answers(con, [("TABLE stage", "y")])
    steps.set_stage(r, "table")
    assert any("TABLE stage" in p for p in con.prompts)


def test_s11_settings_out_of_range_refuse_to_start():
    from snr.config import Settings

    assert Settings().problems() == []
    bad = Settings(c1_push_s=5.0, follower_age_s=15.0, prestall_pwm=600, c1_pwms=(80, 255), deadband=0.2,
                   floor_residual_trigger=0.3)
    probs = " ".join(bad.problems())
    for k in ("c1_push_s", "follower_age_s", "pre-stall", "c1_pwms", "deadband"):
        assert k in probs


def test_s11_jog_pwm_capped(rig):
    r, link, port, con = rig
    link.armed = True
    with pytest.raises(ValueError):
        link.send_jog("FLHL", 200)


def test_r2_arm_refuses_before_a_completed_start(rig):
    from snr.runner import Refused

    r, link, port, con = rig
    r.homed = False
    with pytest.raises(Refused, match="seek"):
        r.arm(why="t")
    r.homed = True
    r.checks_ok["version"] = False
    with pytest.raises(Refused):
        r.arm(why="t")


def test_n5_the_start_self_check_passed(rig):
    r, *_ = rig
    sc = r.self_check
    assert sc["ok"] and abs(sc["neutral_residual"] - 0.0198) <= 0.002
    assert all(abs(x - 396.9) <= 0.5 for x in sc["hip_counts_0.80"])
