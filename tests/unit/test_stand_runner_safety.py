"""Stand-net runner, host review round 2: the H latch on every H path (T1), one test per surviving mutant of the
host's mutation run (T2: M02 ... M37), and the safety fixes S1-S11 / R2 / N4 / N5. The real :class:`snr.link.Link`
runs over a fake port (no pyserial, no serial device), so the wire is what the tests read."""
from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
import types

import pytest

from tests.unit import stand_runner_support as S
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)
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
    link._lock = threading.RLock()            # the production lock (M2)
    link.connect_sleep_s = None
    link.n_tx_t = 0
    link.last_h_t = None
    link.emergency_tx = []
    link.deferred_tx = []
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
    r.checks_ok.update(boards=True, version=True, hold_key=True)
    r.recover_homes()
    S.guard_service(r)
    return r, link, port, con


def fresh(link, pos="0.500", pwm=0, en=0):
    t = time.monotonic()
    for role, joints in BOARD_JOINTS.items():
        segs = [f"{j} {'nan' if j[2:] == 'HY' else pos} 19 0 {en} {en} 0 {pwm} -500 1" for j in joints]
        link.rx.put((t, {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[role] + " " + ";".join(segs)))


#: TeeSerial.readline stamps each line as it returns it: ~0.4-1 ms apart inside one read batch (review r4 #1)
LINE_DT = 0.0007


def batch(link, n=1, t=None, dt=LINE_DT, **kw):
    """One receipt batch: ``n`` frames per board, each LINE stamped ``dt`` after the previous one (the laptop's
    batching, read line by line). Returns the last stamp."""
    t = time.monotonic() if t is None else t
    k = 0
    for _ in range(n):
        for role, joints in BOARD_JOINTS.items():
            segs = [f"{j} {'nan' if j[2:] == 'HY' else kw.get('pos', '0.500')} 19 0 {kw.get('en', 0)} {kw.get('en', 0)} "
                    f"0 {kw.get('pwm', 0)} -500 1" for j in joints]
            link.rx.put((t + k * dt, {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[role] + " "
                         + ";".join(segs)))
            k += 1
    return t + max(0, k - 1) * dt


def past_first_batch(r, link):
    """After an H: the first receipt batch (ignored by the watch) and the skipped frames, all clean."""
    batch(link)
    r.service()
    time.sleep(r.s.post_h_first_batch_s + 0.02)       # past the first-batch window: a separate read batch
    batch(link, n=r.s.post_h_skip_frames)
    r.service()
    time.sleep(0.03)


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
    # the floor paths with every pass gate satisfied, so the latch is what stops them
    r.stage = r.monitor.stage = "floor"
    r.proc_pass = {"d1": {"snapshot": {}}, "d2": True}
    r.session.results.update(c1={"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}},
                             b5={"complete": True, "ramp_residual_exits": 0},
                             b2_summary={"reliable_knee_step_edges": 40.0})
    fresh(link)
    r.service()
    for cmd in ("d2", "d3", "run 1", "run 1 0.85", "fixed 1", "d1"):
        r.proc_pass = {"d1": {"snapshot": {}}, "d2": True}
        answers(con, [("snr>", cmd), ("28 in", "y"), ("snr>", "quit")])      # every other question: n
        run_menu(r)
        assert t_lines(port, n0) == [], cmd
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
    """In board time (review r4 #6): the IMU segment missing from more than joint_stale_lines FRONT frames."""
    from snr.telemetry import ImuRecord

    r, link, *_ = rig
    m = r.monitor
    m.armed, m.stage, m.imu_live = True, "floor", True
    st = r.state
    st.imu = ImuRecord((0.0, 0.0, 9.81), (0, 0, 0), 25.0, True, time.monotonic() - 2.0)   # host-old: irrelevant
    st.imu_front_at = st.front_frames
    for i in range(r.s.joint_stale_lines + 1):        # FRONT frames without an IMU segment
        st.feed(_line("FRONT", BOARD_JOINTS["FRONT"]), time.monotonic())
        st.feed(_line("LEFT", BOARD_JOINTS["LEFT"]), time.monotonic())
        st.feed(_line("RIGHT", BOARD_JOINTS["RIGHT"]), time.monotonic())
        trig = m.periodic(time.monotonic(), st, r.S)
        assert any(t.rule == "imu_lost" for t in trig) == (i == r.s.joint_stale_lines), i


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


@pytest.mark.parametrize("i", [0, 3, 5, 6, 17])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_m30_a_non_finite_action_is_refused(rig, i, bad):
    from snr.bridge import BridgeAbort

    r, *_ = rig
    a = r._posture_action(0.9134)
    a[i] = bad                                   # 0-5 (cams) are pinned by the finite check alone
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
class _FullDisk:
    closed = False

    def write(self, text):
        raise OSError(28, "No space left on device")

    def flush(self):
        raise OSError(28, "No space left on device")

    def fileno(self):
        return -1

    def close(self):
        pass


def test_s1_a_logging_failure_never_blocks_h_and_stops_the_session(rig):
    from snr.runner import Refused, StopAndAsk

    r, link, port, con = rig
    rec = r.recorder
    rec._raw = rec._events = rec._steps = _FullDisk()
    rec.raw("TX", 0.0, "x")                                   # never raises
    rec.event("x")
    link.send_h()
    assert port.lines()[-1] == "H" and rec.logging_failed is not None
    with pytest.raises(StopAndAsk, match="recorder"):
        r.service()
    with pytest.raises(Refused, match="recorder"):
        r.arm(why="t")


def test_s1_the_tee_readline_survives_a_recording_error():
    from snr.link import TeeSerial

    class P(FakePort):
        def readline(self):
            return b"SENS FRONT FLHL:E\n"

    def bad_rx(t, raw):
        raise OSError(28, "full")
    assert TeeSerial(P(), bad_rx, lambda t, d: None).readline() == b"SENS FRONT FLHL:E\n"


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
    bad = Settings(c1_push_s=5.0, link_silence_s=15.0, prestall_pwm=600, c1_pwms=(80, 255), deadband=0.2,
                   floor_residual_trigger=0.3, follower_stale_frames=40, post_h_skip_frames=0,
                   post_h_first_batch_s=0.5)
    probs = " ".join(bad.problems())
    for k in ("c1_push_s", "link_silence_s", "pre-stall", "c1_pwms", "deadband", "follower_stale_frames",
              "post_h_skip_frames", "post_h_first_batch_s"):
        assert k in probs


def test_s11_jog_pwm_capped(rig):
    r, link, port, con = rig
    link.armed = True
    with pytest.raises(ValueError):
        link.send_jog("FLHL", 200)


@pytest.mark.parametrize("missing", ["homed", "boards", "version", "hold_key"])
def test_r2_arm_refuses_before_a_completed_start(rig, missing):
    from snr.runner import Refused

    r, link, port, con = rig
    fresh(link)
    r.service()
    if missing == "homed":
        r.homed = False
    else:
        r.checks_ok[missing] = False
    answers(con, [("Re-arm", "y")])
    with pytest.raises(Refused, match="seek"):            # N09 / N10 / N11: each precondition on its own
        r.arm(why="t")
    assert con.prompts == [] and not link.armed and t_lines(port) == []


def test_n5_the_start_self_check_passed(rig):
    r, *_ = rig
    sc = r.self_check
    assert sc["ok"] and abs(sc["neutral_residual"] - 0.0198) <= 0.002
    assert all(abs(x - 396.9) <= 0.5 for x in sc["hip_counts_0.80"])


# --------------------------------------------------------------------------- round-2 review: pin the fixes
def test_floor_holdticker_goes_through_the_change_limit(rig):
    from snr.runner import HoldTicker

    r, link, port, con = rig
    r.stage = r.monitor.stage = "floor"
    link.armed = True
    fresh(link)
    r.service()
    r.bridge.reset_limit(r.state.positions(r.S)[0])
    HoldTicker(r, r.posture_t(0.80), label="t").tick(time.monotonic())
    t = {k: float(v) for k, v in zip(t_lines(port)[-1].split()[1::2], t_lines(port)[-1].split()[2::2])}
    assert t["FLHL"] * 1069 == pytest.approx(534.5 - r.s.max_step_counts, abs=1.0)   # 25 counts, not 137


def test_floor_run_gates(rig):
    from snr import steps
    from snr.runner import Refused

    r, link, port, con = rig
    r.stage = "floor"
    fresh(link)
    r.service()
    with pytest.raises(Refused, match="D1"):
        steps.floor_run_gate(r, None)
    r.proc_pass = {"d1": {"snapshot": {}}}
    steps.floor_run_gate(r, None)                               # at Neutral, staying there: allowed
    with pytest.raises(Refused, match="D2"):
        steps.floor_run_gate(r, 0.85)
    r.proc_pass["d2"] = True
    with pytest.raises(Refused, match="C1"):
        steps.floor_run_gate(r, 0.85)
    r.session.results["c1"] = {"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 30.0}]}}
    with pytest.raises(Refused, match="C1"):
        steps.floor_run_gate(r, 0.85)
    r.session.results["c1"]["FL"]["pushes"][0]["scale_kg"] = 20.0
    steps.floor_run_gate(r, 0.85)


def test_d1_checks_tracking_before_the_snapshot(rig, monkeypatch):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.stage = r.monitor.stage = "floor"
    fresh(link)
    r.service()
    monkeypatch.setattr(r, "settle", lambda **k: True)
    monkeypatch.setattr(r, "tracking_errors", lambda *a: {"FLHL": 30.0})
    answers(con, [("28 in", "y"), ("Re-arm", "y"), ("FLOOR: is the table", "y")])
    with pytest.raises(StopAndAsk, match="before the snapshot"):
        steps.d1(r, [])
    assert "d1_snapshot" not in r.session.results


def test_post_h_gates_on_arm_c1_jogback_and_seek(rig):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    dirty = {"clean": False, "driven": ["MLHL"], "unverified": []}
    r.post_h_result = dict(dirty)
    answers(con, [("Re-arm", "y"), ("kept driving", "y")])
    n0 = port.lines().count("H")
    with pytest.raises(StopAndAsk, match="post-H"):
        r.arm(why="t")
    assert con.prompts == [] and not link.armed                       # M1: no question, no override
    assert port.lines().count("H") > n0 and r.post_h is not None      # a fresh H and a new watch
    r.post_h = None
    for call in (lambda: steps.c1_push(r, "FLHL", "FLKL", 80, 1), lambda: r.jog_back("FLHL", target=540),
                 lambda: r.seek()):
        r.post_h_result = dict(dirty)
        with pytest.raises(StopAndAsk, match="not clean"):
            call()
    assert not [ln for ln in port.lines() if ln.startswith(("J", "C"))]


def test_post_h_unverified_and_never_ending_watches_are_not_clean(rig):
    r, link, port, con = rig
    r.tool_h("t")
    assert r.wait_post_h() is False and r.post_h_result["unverified"]          # no telemetry after H
    stop = threading.Event()

    def driven():
        while not stop.is_set():
            fresh(link, pwm=150, en=1)
            time.sleep(0.03)
    th = threading.Thread(target=driven, daemon=True)
    th.start()
    try:
        r.tool_h("t", jogged=["FLHL"])
        t0 = time.monotonic()
        assert r.wait_post_h() is False
        assert time.monotonic() - t0 < r.s.post_h_watch_s + 3.0
    finally:
        stop.set()
        th.join()


def test_hold_and_prompt_clear_the_partial_buffer(rig):
    from snr.console import WindowsConsole

    r, link, port, con = rig

    class M:
        keys = []

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    wc = WindowsConsole(M(), quickedit_off=False)
    r.console = wc
    wc.buf = "xy"
    r._hold("t", "t")
    assert wc.buf == ""
    wc.buf = "y"
    r.drain_input()
    assert wc.buf == ""


def test_start_and_seek_run_the_hold_key_self_test(rig, monkeypatch):
    r, link, port, con = rig
    calls = []
    for name in ("connect", "wait_boards", "check_version", "seek", "neutral"):
        monkeypatch.setattr(r, name, lambda *a, _n=name, **k: calls.append(_n))
    monkeypatch.setattr(r, "hold_key_self_test", lambda *a, **k: calls.append("self_test"))
    answers(con, [("Will the feet", "y"), ("Homed", "y")])
    r.start()
    assert calls.index("self_test") < calls.index("seek")
    calls.clear()
    r.checks_ok["hold_key"] = False
    answers(con, [("RE-HOME", "y"), ("Homed", "y")])
    r.home()
    assert calls.index("self_test") < calls.index("seek")


def test_emergency_h_and_a_second_ctrl_c_is_ignored_in_shutdown(rig):
    import signal

    r, link, port, con = rig
    link.armed = True
    r.emergency_h()
    assert port.lines()[-1] == "H" and not link.armed
    old = signal.getsignal(signal.SIGINT)
    try:
        r.shutdown()
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, old)


def test_runner_refuses_bad_settings_and_a_failed_self_check(net, tmp_path):
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.recorder import Recorder
    from snr.runner import Runner

    def make(**kw):
        rec = Recorder(tmp_path)
        link, _ = real_link(rec)
        return Runner(Settings(out_dir=str(tmp_path), **kw), Session(strokes=dict(S.STROKES)), ScriptedConsole(),
                      link=link, recorder=rec, net=net)
    with pytest.raises(SystemExit, match="c1_push_s"):
        make(c1_push_s=5.0)
    with pytest.raises(SystemExit, match="observation choices"):
        make(tile_flags=(0.0, 0.0))                 # C5: off A2's choices is refused by the settings check
    from snr import config
    orig = config.Settings.problems
    config.Settings.problems = lambda self, **k: []
    try:
        with pytest.raises(SystemExit, match="self-check"):
            make(tile_flags=(0.0, 0.0))             # and the self-check catches it on its own (Neutral residual 0.18)
    finally:
        config.Settings.problems = orig


def test_r10_stale_homes_ask_about_every_hip(rig, monkeypatch):
    r, link, port, con = rig
    for name in ("seek", "neutral"):
        monkeypatch.setattr(r, name, lambda *a, **k: None)
    r.homes_stale = True
    answers(con, [("RE-HOME", "y"), ("Homed", "y")])          # femur questions: default n
    r.home()
    assert sum("femur visibly past level" in p for p in con.prompts) == 6


def test_r8_d3_knee_steps_are_at_least_the_reliable_step(rig):
    from snr import layout as L
    from snr import steps
    from snr.bridge import fw_target

    r, *_ = rig
    r.session.results["b2_summary"] = {"reliable_knee_step_edges": 25.0}
    plan = steps.d3_plan(r)
    hs = [float(r.sh.H_SETTLED)] + plan["down"]
    cs = [min(fw_target(k, r.posture_t(h)[k], r.S[k]) for k in L.KNEES) for h in hs]
    assert plan["ok"] and len(plan["down"]) >= 2
    assert min(abs(b - a) for a, b in zip(cs, cs[1:])) >= 25


def test_n4_floor_residual_trigger_is_its_own_setting(rig):
    r, *_ = rig
    r.s.floor_residual_trigger = 0.1
    r.monitor.armed, r.monitor.stage = True, "floor"
    mu = [0.0] * 18
    mu[7] = 0.15
    assert [t.rule for t in r.monitor.net_output(mu)] == ["residual"] and r.s.deadband == 0.25


def test_d3_refuses_off_neutral_on_the_floor(rig):
    from snr import steps
    from snr.runner import Refused

    r, link, port, con = rig
    r.stage = "floor"
    r.proc_pass = {"d1": {"snapshot": {}}, "d2": True}
    fresh(link, pos="0.371")                     # legs at the 0.80 m posture
    r.service()
    with pytest.raises(Refused, match="d3"):
        steps.d3(r, [])
    assert t_lines(port) == []


class _SlowFlushPort(FakePort):
    def flush(self):
        time.sleep(0.2)                      # serialwin32.flush polls out_waiting in 50 ms sleeps; tcdrain waits too


def test_the_tee_never_waits_on_flush_but_close_drains():
    from snr.link import TeeSerial

    port = _SlowFlushPort()
    tee = TeeSerial(port, lambda t, raw: None, lambda t, d: None)
    t0 = time.monotonic()
    tee.write(b"T FLHL 0.500\n")
    tee.flush()
    assert time.monotonic() - t0 < 0.01
    t0 = time.monotonic()
    tee.drain()
    assert time.monotonic() - t0 >= 0.19


def test_send_t_and_send_h_return_fast_through_the_real_sdk(rig):
    pytest.importorskip("serial")
    from firmware.krabby_mcu import KrabbyMCUSDK
    from snr.link import TeeSerial

    r, link, port, con = rig
    slow = _SlowFlushPort()
    sdk = KrabbyMCUSDK.__new__(KrabbyMCUSDK)
    sdk.ser = TeeSerial(slow, link._on_rx, link._on_tx)
    sdk.last_cmd = {}
    sdk.running = True
    sdk.last_error = None
    link.sdk = sdk
    link.armed = True
    t0 = time.monotonic()
    link.send_t({"FLHL": 0.5})
    assert time.monotonic() - t0 < 0.01
    t0 = time.monotonic()
    link.send_h()
    assert time.monotonic() - t0 < 0.01
    assert [ln for ln in slow.lines() if ln.startswith(("T ", "H"))] == ["T FLHL 0.500", "H"]


# --------------------------------------------------------------------------- round 3 (HOST_REVIEW_2.md)
def _feeder(link, stop, **kw):
    def run():
        while not stop.is_set():
            fresh(link, **kw)
            time.sleep(0.03)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def test_m1_arm_never_rearms_after_a_dirty_or_unverified_watch(rig):
    """The verifier's cases: C (a joint still driven: EN 1 / PWM 150) and B2 (the watch ends unverified, then
    telemetry returns with the jog still running). 'y' to every question: arm must still refuse, no T."""
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    answers(con, [("Re-arm", "y"), ("kept driving", "y"), ("safe to re-arm", "y")])
    # case C
    stop = threading.Event()
    th = _feeder(link, stop, pwm=150, en=1)
    try:
        r.tool_h("t", jogged=["MLHL"])
        with pytest.raises(StopAndAsk):
            r.arm(why="t")
    finally:
        stop.set()
        th.join()
    assert not link.armed and t_lines(port) == []
    # case B2: unverified (no telemetry), then the jog shows up again
    r.post_h = None
    r.tool_h("t")
    r.wait_post_h()
    assert r.post_h_result["unverified"]
    stop = threading.Event()
    th = _feeder(link, stop, pwm=150, en=1)
    try:
        with pytest.raises(StopAndAsk):
            r.arm(why="t")
        assert r.post_h is not None                    # the fresh H's new watch
        with pytest.raises(StopAndAsk):
            r.arm(why="t")                             # that watch sees the joints driven: still no arm
        assert any("STILL DRIVEN" in x for x in con.log)
    finally:
        stop.set()
        th.join()
    assert not link.armed and t_lines(port) == []
    assert not any("kept driving" in q or "safe to re-arm" in q for q in con.prompts)
    # the joints stop: the next watch ends clean, and only then does arm ask its question
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        r.wait_post_h()
        if not r.post_h_clean():
            with pytest.raises(StopAndAsk):
                r.arm(why="t")
            assert r.wait_post_h()
        answers(con, [("Re-arm", "y")])
        r.arm(why="t")
    finally:
        stop.set()
        th.join()
    assert link.armed


def _alarm(seconds):
    """Fail instead of hang: SIGALRM interrupts a blocked lock acquire in the main thread (POSIX)."""
    import signal

    def boom(signum, frame):
        raise TimeoutError("blocked: the H path waited on a lock")
    old = signal.signal(signal.SIGALRM, boom)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    return old


def _alarm_off(old):
    import signal

    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


def _install_sigint(r):
    import signal

    def _int(signum, frame):                  # stand_runner.py's handler
        r.emergency_h()
        raise KeyboardInterrupt
    return signal.signal(signal.SIGINT, _int)


@pytest.mark.skipif(not hasattr(__import__("signal"), "setitimer"), reason="POSIX signals")
def test_m2_ctrl_c_while_the_recorder_lock_is_held_gets_h_out(rig):
    import signal

    r, link, port, con = rig
    link.armed = True
    old_int, old_alrm = _install_sigint(r), _alarm(1.0)
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            with r.recorder._lock:                 # the interrupted frame holds the recorder's lock
                signal.raise_signal(signal.SIGINT)
    finally:
        _alarm_off(old_alrm)
        signal.signal(signal.SIGINT, old_int)
    assert time.monotonic() - t0 < 1.0
    assert port.lines()[-1] == "H" and not link.armed
    r.service()                                   # recorded afterwards, outside the handler
    assert any(e["kind"] == "emergency_h" for e in r.recorder.events)


@pytest.mark.skipif(not hasattr(__import__("signal"), "setitimer"), reason="POSIX signals")
def test_m2_ctrl_c_during_send_t_gets_h_out(rig):
    import signal

    r, link, port, con = rig
    rec = r.recorder
    orig = rec.raw

    def raw(direction, t, line):               # SIGINT inside send_t -> tee -> _on_tx -> recorder.raw (link lock held;
        if direction == "TX" and line.startswith("T "):     # round 5 B3: raw() queues, it never takes the recorder lock)
            signal.raise_signal(signal.SIGINT)
        return orig(direction, t, line)
    rec.raw = raw
    link.armed = True
    old_int, old_alrm = _install_sigint(r), _alarm(1.0)
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            link.send_t({"FLHL": 0.5})
    finally:
        _alarm_off(old_alrm)
        signal.signal(signal.SIGINT, old_int)
        rec.raw = orig
    assert time.monotonic() - t0 < 1.0
    assert port.lines()[-2:] == ["T FLHL 0.500", "H"] and not link.armed


def test_m2_no_h_path_blocks_on_a_held_recorder_lock(rig):
    r, link, port, con = rig
    held, release = threading.Event(), threading.Event()

    def holder():
        with r.recorder._lock:
            held.set()
            release.wait(5)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    held.wait(2)
    try:
        t0 = time.monotonic()
        link.send_h()
        r._hold("t", "t")
        r.recorder.event("x")
        r.recorder.flush()
        assert time.monotonic() - t0 < 0.5
        assert r.recorder.dropped >= 3 and port.lines().count("H") >= 2
    finally:
        release.set()
        th.join()


def test_n16_close_sends_the_third_h_then_drains_then_closes(rig):
    r, link, port, con = rig
    order = []
    port.flush = lambda: order.append("drain")
    real_write = port.write

    def write(d):
        order.append(bytes(d).strip().decode())
        return real_write(d)
    port.write = write
    sdk_close = link.sdk.close
    link.sdk.close = lambda: (order.append("close"), sdk_close())
    link.close()
    assert order == ["H", "H", "H", "drain", "close"]


def test_n03_b2_driven_frames_in_the_first_batch_and_the_skipped_frames_are_not_still_driven(rig):
    """B2: the first receipt batch after the H (on the laptop it holds frames up to ~0.41 s old) and the next
    post_h_skip_frames frames may predate the H at the board: driven there is never STILL DRIVEN, however late
    on the host clock they arrive."""
    r, link, port, con = rig
    r.s.post_h_watch_s = 1.0                          # the default: room for batches after the excluded one
    r.tool_h("t")
    time.sleep(0.3)                                   # far past any host-time grace
    batch(link, n=6, pwm=150, en=1)                   # the first batch: 6 driven frames per board
    r.service()
    time.sleep(r.s.post_h_first_batch_s + 0.02)
    for _ in range(r.s.post_h_skip_frames):           # then the skipped frames, driven too
        batch(link, pwm=150, en=1)
        r.service()
        time.sleep(0.03)
    stop = threading.Event()
    th = _feeder(link, stop)                          # then clean frames
    try:
        assert r.wait_post_h() is True
    finally:
        stop.set()
        th.join()
    assert not any("STILL DRIVEN" in x for x in con.log)


def test_n03_b2_the_third_driven_frame_after_the_first_batch_is_still_driven(rig):
    r, link, port, con = rig
    r.tool_h("t", jogged=["MLHL"])
    batch(link)
    r.service()
    stop = threading.Event()
    th = _feeder(link, stop, pwm=150, en=1)           # every later frame driven
    try:
        assert r.wait_post_h() is False
    finally:
        stop.set()
        th.join()
    assert any("STILL DRIVEN" in x for x in con.log) and "JMLHL 0" in port.lines()


def test_n03_a_watch_whose_only_frames_are_in_the_first_batch_is_unverified(rig):
    r, link, port, con = rig
    r.tool_h("t")
    batch(link, n=8)                                  # one batch, then silence
    assert r.wait_post_h() is False and r.post_h_result["unverified"]


@pytest.mark.parametrize("gap", ["nan_position", "board_unseen"])
@pytest.mark.parametrize("cmd", ["neutral", "d1", "fixed 1", "run 1", "d3"])
def test_n08_floor_moves_refuse_with_a_position_missing(rig, gap, cmd):
    r, link, port, con = rig
    r.stage = r.monitor.stage = "floor"
    r.proc_pass = {"d1": {"snapshot": {}}, "d2": True}
    r.session.results.update(c1={"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}},
                             b5={"complete": True, "ramp_residual_exits": 0},
                             b2_summary={"reliable_knee_step_edges": 40.0})
    fresh(link)
    r.service()
    if gap == "nan_position":
        jr = r.state.joints["MLKL"]
        jr.pos = float("nan")
    else:
        for n in BOARD_JOINTS["RIGHT"]:
            r.state.joints.pop(n, None)
    answers(con, [("snr>", cmd), ("28 in", "y"), ("Re-arm", "y"), ("FLOOR: is the table", "y"), ("snr>", "quit")])
    run_menu(r)
    assert t_lines(port) == []
    assert any("would move loaded legs" in x for x in con.log), con.log[-5:]


def test_unanswered_prompts_fail_fast_instead_of_hanging(rig):
    """M16 / N09 / N11 were killed only by a test that waits for ever: an unanswered prompt now gets n (the menu
    quit) after 2 s, then Hold All."""
    r, link, port, con = rig
    t0 = time.monotonic()
    assert r.confirm("anything?") is False
    assert 1.5 < time.monotonic() - t0 < 4.0 and con.fallbacks == ["anything? [y/n]"]


def test_c1_a_knee_t_with_its_hip_out_is_refused_at_the_table(rig):
    from snr.runner import Abort, Refused

    r, link, port, con = rig
    fresh(link)
    r.service()
    r.state.joints["FLHL"].pos = 570 / 1069                     # a measured hip at 570 (561-580: under the abort)
    answers(con, [("snr>", "neutral"), ("snr>", "fixed 1"), ("snr>", "b2 frkl 60"), ("snr>", "run 1"),
                  ("Re-arm", "y"), ("snr>", "quit")])
    run_menu(r)
    assert t_lines(port) == []
    assert sum("hip measured above 560" in x for x in con.log) >= 4
    hip_only = {"FLHL": 0.45}
    link.armed = r.monitor.armed = True
    r.send_t(hip_only, label="t")                                # a hip-only T still goes out
    with pytest.raises(Abort, match="hip_out_knee_t"):
        r.send_t({"FLKL": 0.5}, label="t")                       # mid-command: H, no knee T
    assert t_lines(port) == ["T FLHL 0.450"] and port.lines()[-1] == "H"
    r.current_t = {}
    r.link.armed = True
    with pytest.raises(Refused):
        r.send_t({"FLKL": 0.5, "FLHL": 0.45}, label="t")         # first T of a command: refused, nothing sent
    assert t_lines(port) == ["T FLHL 0.450"] and not link.armed


def test_c2_an_h_path_never_fsyncs(rig, monkeypatch):
    r, link, port, con = rig
    calls = []
    monkeypatch.setattr(r.recorder, "flush", lambda **k: calls.append(k))
    r._hold("t", "t")
    assert calls == [{"fsync": False}]


def test_c3_b5_hands_on_prompt_needs_a_clean_watch(rig, monkeypatch):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    monkeypatch.setattr(r, "wait_post_h", lambda: False)
    answers(con, [])
    with pytest.raises(StopAndAsk, match="hands off"):
        steps.b5_inclinometer(r, {})
    assert not any("interior angle" in q for q in con.prompts)


def test_c4_no_path_arms_the_link_while_logging_is_down(rig):
    from snr import steps
    from snr.runner import Refused

    r, link, port, con = rig
    r.recorder.logging_failed = "OSError: full"
    r._logging_flagged = True
    answers(con, [("ready for the PWM", "y"), ("loaded T step", "y")])
    for call in (lambda: r.seek(), lambda: r.jog_back("FLHL", target=540),
                 lambda: steps.c1_push(r, "FLHL", "FLKL", 80, 1), lambda: r._arm_link("t")):
        with pytest.raises(Refused, match="recorder"):
            call()
    assert not link.armed and not [ln for ln in port.lines() if ln.startswith(("J", "C", "T"))]


def test_c5_settings_ranges():
    from snr.config import Settings

    for kw in (dict(floor_hip_band=(337.0, 620.0)), dict(target_still_s=300.0), dict(d2_run_s=6.0),
               dict(b5_knee_abs_tol_deg=90.0), dict(expected_commit=""), dict(expected_version=["a", "", "c"]),
               dict(joint_vel="fd"), dict(action_delay=1), dict(last_action_cams="zero")):
        assert Settings(**kw).problems(), kw
    assert Settings(d2_shadow_s=3.0, d2_run_s=4.0).problems(rehearsal=True) == []
    assert Settings(expected_version=["dev-local", "-", "-"], expected_commit=["dev-local", "-", "-"]).problems() == []


def test_c6_the_armed_check_is_inside_the_link_lock(rig):
    r, link, port, con = rig
    from snr.link import Disarmed

    class RacingLock:                              # an H from the console-close thread lands at the acquire
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            self.inner.acquire()
            link.armed = False
            return self

        def __exit__(self, *a):
            self.inner.release()

        def acquire(self, *a, **k):
            return self.inner.acquire(*a, **k)

        def release(self):
            self.inner.release()
    link._lock = RacingLock(threading.RLock())
    for call in (lambda: link.send_t({"FLHL": 0.5}), lambda: link.send_jog("FLHL", 100), lambda: link.send_seek()):
        link.armed = True
        with pytest.raises(Disarmed):
            call()
    assert not [ln for ln in port.lines() if ln.startswith(("T", "J", "C"))]


def test_c7_quit_sends_h_before_the_save(rig, monkeypatch):
    r, link, port, con = rig
    seen = []
    monkeypatch.setattr(r.session, "save", lambda: seen.append(list(port.lines())))
    answers(con, [("snr>", "quit")])
    run_menu(r)
    assert seen and seen[0] and seen[0][-1] == "H"


def test_c7_ctrl_c_as_a_key_sends_h_then_interrupts(rig):
    from snr.console import WindowsConsole

    class M:
        keys = list("ne\x03")

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    r, link, port, con = rig
    r.console = WindowsConsole(M(), quickedit_off=False)
    link.armed = True
    with pytest.raises(KeyboardInterrupt):
        r.service()
    assert port.lines()[-1] == "H" and not link.armed


def test_c7_out_dir_must_be_a_local_fixed_disk(tmp_path):
    from snr.recorder import out_dir_problem

    assert out_dir_problem(tmp_path) is None
    assert "sync" in out_dir_problem(tmp_path / "OneDrive" / "logs")
    assert "removable" in out_dir_problem("E:/logs", os_name="nt", drive_type=lambda root: 2)
    assert "network" in out_dir_problem("Z:/logs", os_name="nt", drive_type=lambda root: 4)
    assert out_dir_problem("C:/logs", os_name="nt", drive_type=lambda root: 3) is None


def test_c8_a_message_reprints_the_prompt_and_the_pending_buffer(capsys):
    from snr.console import WindowsConsole

    class M:
        keys = list("b2 fl")

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    con = WindowsConsole(M(), quickedit_off=False)
    con.prompt_text("snr>")
    con.poll()
    capsys.readouterr()
    con.say("STILL DRIVEN")
    out = capsys.readouterr().out
    assert out.endswith("snr> b2 fl") and "STILL DRIVEN\n" in out


def test_c11_a_stale_joint_segment_aborts(rig):
    """C11 in board time: MLKL's segment stops parsing while LEFT's lines keep coming; after more than
    joint_stale_lines (3) LEFT lines without it, abort -- all inside one receipt batch."""
    from snr.runner import Abort

    r, link, port, con = rig
    fresh(link)
    r.service()
    r.monitor.armed = True
    t = time.monotonic()

    def frame():
        link.rx.put((t, _line("FRONT", BOARD_JOINTS["FRONT"])))
        link.rx.put((t, _line("LEFT", [j for j in BOARD_JOINTS["LEFT"] if j != "MLKL"])))
        link.rx.put((t, _line("RIGHT", BOARD_JOINTS["RIGHT"])))
    for _ in range(3):
        frame()
    r.service()                                        # 3 lines behind: not yet
    frame()
    with pytest.raises(Abort, match="joint_age.*MLKL"):
        r.service()


def test_c11_one_corrupt_frame_is_not_still_driven(rig):
    r, link, port, con = rig
    r.tool_h("t")
    past_first_batch(r, link)
    fresh(link, pwm=150, en=1)                          # one frame with a wrong PWM / EN, past the skipped ones
    r.service()
    time.sleep(0.03)
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        assert r.wait_post_h() is True
    finally:
        stop.set()
        th.join()
    assert not any("STILL DRIVEN" in x for x in con.log)


# --------------------------------------------------------------------------- round 3: the round's fable review
def test_review_a_watch_never_ends_clean_on_a_driven_last_frame(rig):
    """Major 1, and S3-5: a single driven last frame re-sends H and J<joint> 0 once and extends the watch; the
    watch can never end clean on it."""
    r, link, port, con = rig
    r.tool_h("t", jogged=["MLHL"])
    past_first_batch(r, link)
    fresh(link, pwm=150, en=1)                          # one driven frame past the skipped ones, then silence
    n_h = port.lines().count("H")
    assert r.wait_post_h() is False
    assert not r.post_h_clean() and "FLHL" in r.post_h_result["driven"]
    assert port.lines().count("H") == n_h + 1 and "JMLHL 0" in port.lines()     # S3-5: one re-send
    assert any("H re-sent, watching on" in x for x in con.log)


def test_review_a_failed_fresh_h_keeps_the_watch_dirty(rig):
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.post_h_result = {"clean": False, "driven": ["MLHL"], "unverified": [], "jogged": []}
    port.fail = OSError(5, "write timeout")
    answers(con, [("Re-arm", "y")])
    with pytest.raises(OSError):
        r.arm(why="t")
    assert not r.post_h_clean()
    port.fail = None
    with pytest.raises(StopAndAsk):
        r.arm(why="t")                                 # still no arm: a fresh H and a new watch
    assert not link.armed and t_lines(port) == []


def test_review_one_commit_string_must_cover_all_three_boards():
    from snr.config import Settings

    assert Settings(expected_commit=["6cb51640"]).problems()
    assert Settings(expected_commit="6cb51640").problems() == []


def test_review_the_console_forgets_a_dead_question_and_reasks_after_a_bad_answer(rig, capsys):
    from snr.console import WindowsConsole

    class M:
        keys = []

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    wc = WindowsConsole(M(), quickedit_off=False)
    wc.prompt_text("Arm? [y/n]")
    wc.clear_partial()                                  # every hold does this
    capsys.readouterr()
    wc.say("ABORT -> H sent")
    assert "Arm?" not in capsys.readouterr().out
    r, link, port, con = rig
    answers(con, [("Proceed?", "maybe"), ("Proceed?", "y")])
    assert r.confirm("Proceed?") is True
    assert sum(q.startswith("Proceed?") for q in con.prompts) == 2


# --------------------------------------------------------------------------- round 4 (HOST_REVIEW_3.md)
def _batched_feeder(link, stop, *, gap=0.3, n=6, frame=None):
    """The laptop's batching: every ``gap`` s, ``n`` frames per board stamped at one host time. ``frame(k)`` ->
    kwargs for :func:`batch`-style lines per frame (default: undriven at 0.500)."""
    def run():
        k = 0
        while not stop.is_set():
            t = time.monotonic()
            i = 0
            for _ in range(n):
                kw = frame(k) if frame else {}
                k += 1
                for role, joints in BOARD_JOINTS.items():
                    link.rx.put((t + i * LINE_DT, kw.get("line", {}).get(role) or _seg_line(role, joints, kw)))
                    i += 1
            stop.wait(gap)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def _seg_line(role, joints, kw):
    over = kw.get("joint", {})
    segs = []
    for j in joints:
        pos, en, pwm, raw = kw.get("pos", "0.500"), kw.get("en", 0), kw.get("pwm", 0), kw.get("raw", -500)
        if j in over:
            pos, en, pwm, raw = (over[j].get("pos", pos), over[j].get("en", en), over[j].get("pwm", pwm),
                                 over[j].get("raw", raw))
        segs.append(f"{j} {'nan' if j[2:] == 'HY' else pos} 19 0 {en} {en} 0 {pwm} {raw} 1")
    return {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[role] + " " + ";".join(segs)


def _h_times(port):
    """Wrap the fake port: the monotonic time of every H write."""
    times = []
    real = port.write

    def write(d):
        if bytes(d).strip() == b"H":
            times.append(time.monotonic())
        return real(d)
    port.write = write
    return times


# ---- B1
def test_b1_an_armed_hold_survives_the_laptops_batching(rig):
    """B1: armed, holding, telemetry in batches 0.3-0.41 s apart (3-8 frames each): no staleness abort for 3 s."""
    r, link, port, con = rig
    stop = threading.Event()
    gaps = iter([0.156, 0.41, 0.33, 0.36, 0.156, 0.41, 0.05, 0.33, 0.41, 0.3, 0.156, 0.36] * 3)

    def run():
        while not stop.is_set():
            g = next(gaps, 0.3)
            stop.wait(g)
            batch(link, n=max(1, round(g * 19.5)))
    th = threading.Thread(target=run, daemon=True)
    batch(link)
    r.service()
    th.start()
    try:
        r._arm_link("t")
        r.monitor.armed = True
        r.wait(3.0)                                   # an Abort here fails the test
    finally:
        stop.set()
        th.join()
    assert r.monitor.armed and not any(e["kind"] == "abort" for e in r.recorder.events)


def test_b1_b3_gate_is_board_time_and_reports_the_batches(rig):
    from snr import steps

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 1.5, (10.0,)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    out = r.session.results["b3"]["10"]
    assert out["gate"] == "PASS"
    assert all(g["max"] == 1 for g in out["follower_front_frame_gaps"].values())
    assert 0.25 < out["batches"]["gaps_s"]["p50"] < 0.35 and out["batches"]["lines_per_batch"]["p50"] == 18


def test_b1_b3_fails_when_a_follower_skips_frames(rig):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 3.0, (10.0,)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6,
                         frame=lambda k: {"line": {"RIGHT": "INFO skipped"}} if 20 <= k < 25 else {})
    answers(con, [("Re-arm", "y")])
    try:
        with pytest.raises(StopAndAsk, match="B3 10 Hz gate fail.*telemetry_age.*RIGHT"):
            steps.b3(r, ())
    finally:
        stop.set()
        th.join()


def test_b1_soak_reads_only_and_reports_the_batches(tmp_path):
    from snr.config import Settings
    from snr.soak import analyse, soak

    class Ser:
        def __init__(self):
            self.t_next = time.monotonic()
            self.buf = []
            self.closed = False

        def readline(self):
            while not self.buf:
                now = time.monotonic()
                if now < self.t_next:
                    time.sleep(min(0.01, self.t_next - now))
                    continue
                self.t_next = now + 0.3
                for _ in range(6):
                    for role, joints in BOARD_JOINTS.items():
                        self.buf.append((_line(role, joints) + "\n").encode())
            return self.buf.pop(0)

        def write(self, data):
            raise AssertionError("the soak must never write")

        def close(self):
            self.closed = True

    class Target:
        def __init__(self):
            self.ser = Ser()

        def open(self, *, baud):
            return self.ser

        def __str__(self):
            return "fake"
    tgt = Target()
    said = []
    res = soak(tgt, baud=250000, seconds=1.3, out_dir=tmp_path, settings=Settings(), say=said.append)
    assert tgt.ser.closed and res["reader_error"] is None
    assert 0.25 < res["gaps_s"]["p50"] < 0.35 and res["lines_per_batch"]["p50"] == 18
    assert res["implied"]["batched"] and res["implied"]["follower_stale_frames"] == 2
    assert any("receipt batches (5 ms join)" in x for x in said) and list(tmp_path.glob("*_soak/raw.log"))
    # a batch max near fw3's watchdog is a stop-and-ask note
    rx = [(i * 0.7, _line(role, BOARD_JOINTS[role])) for i in range(5) for role in BOARD_JOINTS]
    assert any("fw3" in n for n in analyse(rx, Settings())["notes"])


# ---- B3
def test_b3_c1_push_is_valid_when_the_frames_come_in_batches(rig):
    """B3: a still, applied push whose frames arrive 6 to a batch every 0.3 s: valid (the round-3 reader took one
    record per pass and rejected ~45 % of these)."""
    from snr import steps

    r, link, port, con = rig
    stop = threading.Event()

    def frame(k):
        lines = port.lines()
        jog = any(ln.startswith("JFLHL") for ln in lines)
        h_after = jog and "H" in lines[max(i for i, ln in enumerate(lines) if ln.startswith("JFLHL")):]
        if jog and not h_after:
            return {"joint": {"FLHL": {"en": 1, "pwm": 80, "raw": -500}}}
        return {}
    th = _batched_feeder(link, stop, gap=0.3, n=6, frame=frame)
    answers(con, [("ready for the PWM", "y"), ("Settled scale", "5"), ("flexing", "n")])
    try:
        push = steps.c1_push(r, "FLHL", "FLKL", 80, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert push["applied"] and push["valid"] and push["still_span_edges"] == 0
    assert len([s for s in push["samples"] if s[4] == 1]) >= r.s.c1_still_frames


# ---- B4
ERR_FWD_LINE = "ERR FWD RIGHT: line overflow (>337 B), discarded"


def test_b4_err_fwd_disarmed_is_counted_never_an_h(rig):
    r, link, port, con = rig
    n_h = port.lines().count("H")
    link.rx.put((time.monotonic(), ERR_FWD_LINE))
    r.service()
    assert port.lines().count("H") == n_h and r.state.err_fwd["RIGHT"] == 1
    assert any(e["kind"] == "line_err_fwd" for e in r.recorder.events)
    r.stage = r.monitor.stage = "floor"
    r.proc_pass["d1"] = {"snapshot": {}}
    link.rx.put((time.monotonic(), ERR_FWD_LINE))
    r.service()
    assert "d1" in r.proc_pass and port.lines().count("H") == n_h     # idle on the floor: passes kept


def test_b4_err_fwd_armed_aborts(rig):
    from snr.runner import Abort

    r, link, port, con = rig
    fresh(link)
    r.service()
    r.monitor.armed = True
    link.rx.put((time.monotonic(), ERR_FWD_LINE))
    with pytest.raises(Abort, match="err_fwd_armed"):
        r.service()
    assert port.lines()[-1] == "H"


def test_b4_err_fwd_during_c_seek_no_h(rig):
    r, link, port, con = rig
    stop = threading.Event()

    def feeder():
        sent = False
        while not stop.is_set():
            if not sent and "C SEEK" in port.lines():
                link.rx.put((time.monotonic(), ERR_FWD_LINE))
                time.sleep(0.2)
                link.rx.put((time.monotonic(), "CAL ROBOT DONE"))
                sent = True
            fresh(link)
            time.sleep(0.03)
    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    try:
        i0 = len(port.lines())
        r.seek(timeout=10.0)
    finally:
        stop.set()
        th.join()
    after = port.lines()[i0:]
    assert "C SEEK" in after and "H" not in after[after.index("C SEEK"):] and r.homed
    assert r.state.err_fwd["RIGHT"] == 1


# ---- M4: the untested properties
@pytest.mark.parametrize("start", [None, "clean"])
def test_j2_a_failed_h_write_leaves_the_watch_dirty_and_arm_refuses(rig, start):
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    if start == "clean":
        r.post_h_result = {"clean": True, "driven": [], "unverified": [], "jogged": []}
    port.fail = OSError(5, "write timeout")
    with pytest.raises(OSError):
        r.operator_hold()
    assert r.post_h_result["clean"] is False and not r.post_h_clean()
    port.fail = None
    answers(con, [("Re-arm", "y")])
    with pytest.raises(StopAndAsk):
        r.arm(why="t")
    assert not link.armed and t_lines(port) == []


def test_j2_a_failed_h_write_during_a_running_watch_dirties_it(rig):
    r, link, port, con = rig
    r.tool_h("t")
    port.fail = OSError(5, "write timeout")
    with pytest.raises(OSError):
        r._hold("t", "t")
    port.fail = None
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        assert r.wait_post_h() is False
    finally:
        stop.set()
        th.join()


def test_c3b_c1_loaded_step_stops_on_a_dirty_watch(rig, monkeypatch):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    monkeypatch.setattr(steps, "d3_plan", lambda r_: {"ok": True, "hip_step_edges": 30})
    monkeypatch.setattr(r, "settle", lambda **k: False)
    stop = threading.Event()
    th = _feeder(link, stop)
    answers(con, [("Send the loaded T step", "y")])
    real = r.wait_post_h
    monkeypatch.setattr(r, "wait_post_h", lambda: (real(), False)[1])
    try:
        with pytest.raises(StopAndAsk, match="kept driving after the loaded step"):
            steps.c1_loaded_step(r, "FLHL")
    finally:
        stop.set()
        th.join()
    assert con.prompts.count("Send the loaded T step now? [y/n]") == 1 and len([p for p in con.prompts if p]) == 1


@pytest.mark.parametrize("state", ["running", "dirty", "unverified"])
def test_r02_arm_link_refuses_any_unclean_watch(rig, state):
    from snr.runner import Refused

    r, link, port, con = rig
    if state == "running":
        r.post_h = {"t0": 0, "t_w": 0, "t1": None, "until": time.monotonic() + 60, "jogged": set(), "dirty": False,
                    "last_resend": 0, "driven": [], "extended": False}
    elif state == "dirty":
        r.post_h_result = {"clean": False, "driven": ["MLHL"], "unverified": [], "jogged": []}
    else:
        r.post_h_result = {"clean": False, "driven": [], "unverified": ["MLHL"], "jogged": []}
    with pytest.raises(Refused, match="post-H"):
        r._arm_link("t")
    assert not link.armed
    fresh(link)
    with pytest.raises(Refused, match="post-H"):
        r.neutral(after_seek=True)
    assert not link.armed and t_lines(port) == []


def test_e05_emergency_h_waits_at_most_0_2_s_for_the_link_lock(rig):
    r, link, port, con = rig
    held, release = threading.Event(), threading.Event()

    def holder():
        with link._lock:
            held.set()
            release.wait(5)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    held.wait(2)
    done = []
    t0 = time.monotonic()
    th2 = threading.Thread(target=lambda: done.append(link.emergency_h()), daemon=True)
    th2.start()
    th2.join(1.0)
    try:
        assert done == [True] and port.lines()[-1] == "H" and time.monotonic() - t0 < 0.5
    finally:
        release.set()
        th.join()


def test_e03_recorder_close_returns_with_its_lock_held(tmp_path):
    from snr.recorder import Recorder

    rec = Recorder(tmp_path)
    held, release = threading.Event(), threading.Event()

    def holder():
        with rec._lock:
            held.set()
            release.wait(10)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    held.wait(2)
    th2 = threading.Thread(target=rec.close, daemon=True)
    t0 = time.monotonic()
    th2.start()
    th2.join(2.0)
    try:
        assert not th2.is_alive() and time.monotonic() - t0 < 2.0
    finally:
        release.set()
        th.join()


def test_c7c_ctrl_c_key_while_draining_input_sends_h_first(rig):
    from snr.console import WindowsConsole

    class M:
        keys = ["\x03"]

        def kbhit(self):
            return bool(self.keys)

        def getwch(self):
            return self.keys.pop(0)
    r, link, port, con = rig
    r.console = WindowsConsole(M(), quickedit_off=False)
    link.armed = True
    with pytest.raises(KeyboardInterrupt):
        r.drain_input()
    assert port.lines()[-1] == "H" and not link.armed


def test_e01_m2a_emergency_h_never_calls_the_recorder(rig):
    r, link, port, con = rig
    calls = []
    for name in ("raw", "event", "step", "flush", "_locked_write", "_locked"):
        setattr(r.recorder, name, lambda *a, _n=name, **k: calls.append(_n))
    link.armed = True
    assert link.emergency_h() is True
    r.emergency_h()
    assert calls == [] and port.lines()[-2:] == ["H", "H"] and not link.armed
    assert len(link.emergency_tx) == 2


@pytest.mark.parametrize("path", ["hold", "abort"])
def test_c2_h2_and_h3_within_0_2_s_with_a_slow_disk(rig, monkeypatch, path):
    import os

    from snr.monitor import Trigger
    from snr.runner import Abort

    r, link, port, con = rig
    times = _h_times(port)
    real_write = r.recorder._write
    monkeypatch.setattr(r.recorder, "_write", lambda fh, text: (time.sleep(0.25), real_write(fh, text))[1])
    monkeypatch.setattr(os, "fsync", lambda fd: time.sleep(0.25))
    r.service()                                        # a pass with the slow disk: nothing pending to record
    if path == "hold":
        r._hold("t", "t")
    else:
        with pytest.raises(Abort):
            r.abort([Trigger("x", "y")])
    assert len(times) >= 3 and times[2] - times[0] < 0.2, [round(t - times[0], 3) for t in times]


# ---- smaller fixes
@pytest.mark.parametrize("how", ["nan", "missing", "stale"])
def test_s3_2_a_hip_with_no_fresh_position_counts_as_out(rig, how):
    from snr.runner import Refused

    r, link, port, con = rig
    fresh(link)
    r.service()
    if how == "nan":
        r.state.joints["FLHL"].pos = float("nan")
    elif how == "missing":
        del r.state.joints["FLHL"]
    else:
        t = time.monotonic()
        for _ in range(r.s.joint_stale_lines + 1):     # FRONT keeps sending, FLHL's segment is gone
            link.rx.put((t, _line("FRONT", [j for j in BOARD_JOINTS["FRONT"] if j != "FLHL"])))
            link.rx.put((t, _line("LEFT", BOARD_JOINTS["LEFT"])))
            link.rx.put((t, _line("RIGHT", BOARD_JOINTS["RIGHT"])))
        r.service()
    assert "FLKL" in r.knees_with_hip_out(["FLKL"])
    with pytest.raises(Refused, match="no fresh hip position"):
        r.refuse_knee_with_hip_out(["FLKL"], what="t")
    with pytest.raises(Refused):
        r.neutral(after_seek=True)
    assert t_lines(port) == []


def test_s3_3_the_session_file_folder_is_checked_and_saves_never_block(net, tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from snr import config
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.recorder import Recorder
    from snr.runner import Runner

    sync = tmp_path / "OneDrive"
    sync.mkdir()
    rec = Recorder(tmp_path)
    link, port = real_link(rec)
    with pytest.raises(SystemExit, match="session file's folder"):
        Runner(Settings(out_dir=str(tmp_path)), Session(strokes=dict(S.STROKES), path=str(sync / "s.json")),
               ScriptedConsole(), link=link, recorder=rec, net=net)
    p = tmp_path / "s.json"
    s = Session(strokes=dict(S.STROKES), path=str(p))
    # N19 (round 5): slow the REAL write path (fsync and the rename the writer thread calls), not a function it
    # never calls; a synchronous save would take >= 0.5 s here
    real_fsync, real_replace = config.os.fsync, config.os.replace
    calls = []
    monkeypatch.setattr(config.os, "fsync", lambda fd: (calls.append("fsync"), time.sleep(0.5), real_fsync(fd))[2])
    monkeypatch.setattr(config.os, "replace", lambda a, b: (calls.append("replace"), time.sleep(0.25),
                                                            real_replace(a, b))[2])
    t0 = time.monotonic()
    s.results["x"] = 1
    s.save()
    s.results["x"] = 2
    s.save()
    assert time.monotonic() - t0 < 0.1                 # the slow disk is the writer thread's
    assert s.flush(5.0) and json.loads(p.read_text())["results"]["x"] == 2 and not (tmp_path / "s.json.tmp").exists()
    assert "fsync" in calls and "replace" in calls     # the slow path really ran (N19: never vacuous)


def test_s3_5_the_jogged_set_carries_into_the_stop_and_asks_fresh_watch(rig):
    r, link, port, con = rig
    r.post_h_result = {"clean": False, "driven": ["MLHL"], "unverified": [], "jogged": ["MLHL"]}
    r._hold("stop_and_ask", "t")
    assert "MLHL" in r.post_h["jogged"]


def test_s3_6_s3_9_c1_posture_h_needs_a_clean_watch_and_keeps_old_pushes(rig, monkeypatch):
    from snr import steps
    from snr.runner import Refused, StopAndAsk

    r, link, port, con = rig
    old = {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}
    r.session.results["c1"] = {"FL": old}
    stop = threading.Event()
    th = _feeder(link, stop)
    posture_h = []
    real_tool_h, real_wait = r.tool_h, r.wait_post_h
    monkeypatch.setattr(r, "tool_h", lambda why, **k: (posture_h.append(why), real_tool_h(why, **k))[1])
    monkeypatch.setattr(r, "wait_post_h", lambda: real_wait() and not posture_h)
    answers(con, [("Re-arm", "y")])
    try:
        with pytest.raises(StopAndAsk, match="hands off"):
            steps.c1(r, ["FL"])
    finally:
        stop.set()
        th.join()
    assert posture_h and not any("Scale display" in q for q in con.prompts)
    assert r.session.results["c1"]["FL"] is old                      # S3-9: the earlier pushes are kept
    r.state.joints["FLHL"].pos = 570 / 1069
    with pytest.raises(Refused):
        steps.c1(r, ["FL"])
    assert r.session.results["c1"]["FL"] is old


def test_s3_7_one_failed_h_never_skips_the_rest_of_close(rig):
    r, link, port, con = rig
    real = port.write
    n = {"i": 0}

    def write(d):
        n["i"] += 1
        if n["i"] == 1:
            raise OSError(5, "write timeout")
        return real(d)
    port.write = write
    closed = []
    sdk_close = link.sdk.close
    link.sdk.close = lambda: (closed.append(1), sdk_close())
    link.close()
    assert port.lines().count("H") == 2 and closed


def test_s3_8_the_first_dropped_row_is_said_once_and_the_total_at_exit(rig):
    r, link, port, con = rig
    r.recorder.dropped = 1
    r.service()
    r.recorder.dropped = 3
    r.service()
    assert sum("dropped a log row" in x for x in con.log) == 1
    r.shutdown()
    assert any("rows dropped on a lock timeout: 3" in x for x in con.log)


def _knee_pos_for_c(r, c):
    return {k: f"{1.0 - c / r.S[k]:.3f}" for k in ("FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL")}


@pytest.mark.parametrize("dev,ok", [((1.5, -1.5), True), ((3.0, 0.0), False), ((0.0, -2.5), False)])
def test_f7_b5_knees_are_read_against_their_measured_angle(rig, dev, ok):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    pos = _knee_pos_for_c(r, 306.5)                    # the 0.80 m posture: interior about 68 deg
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.05, n=1, frame=lambda k: {"joint": {k_: {"pos": v} for k_, v in pos.items()}})
    time.sleep(0.15)
    r.service()
    meas, _ = r.state.positions(r.S)
    want = {k: r.kin.dims.hw_knee_interior_deg(meas[k]) for k in ("MLKL", "MRKL")}
    answers(con, [("ML (LEFT) knee", f"{want['MLKL'] + dev[0]:.2f}"), ("MR (RIGHT) knee", f"{want['MRKL'] + dev[1]:.2f}")])
    res = {}
    try:
        if ok:
            steps.b5_inclinometer(r, res)
        else:
            with pytest.raises(StopAndAsk, match="B5 knees"):
                steps.b5_inclinometer(r, res)
    finally:
        stop.set()
        th.join()
    assert abs(want["MLKL"] - 68.0) < 3.0 and set(res["inclinometer"]["deviation"]) == {"MLKL", "MRKL"}


# ---- round 4: the round's fable review
@pytest.mark.parametrize("dt", [0.0, 0.0005, 0.001, 0.0156])
def test_review_r4_driven_first_batch_with_per_line_stamps_is_not_still_driven(rig, dt):
    """Major 1: a first batch of 8 driven pre-H frames per board, its lines stamped one by one (up to Windows'
    15.6 ms tick), is excluded whole: no false STILL DRIVEN."""
    r, link, port, con = rig
    r.s.post_h_watch_s = 1.0
    r.tool_h("t")
    time.sleep(0.3)
    batch(link, 8, pwm=150, en=1, dt=dt if dt < 0.015 else 0.0, t=time.monotonic())
    if dt >= 0.015:                                    # a batch read across a clock tick: two stamps 15.6 ms apart
        batch(link, 2, pwm=150, en=1, dt=0.0, t=time.monotonic() + dt)
    r.service()
    time.sleep(0.05)
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        assert r.wait_post_h() is True
    finally:
        stop.set()
        th.join()
    assert not any("STILL DRIVEN" in x for x in con.log)


@pytest.mark.parametrize("dt", [0.0, 0.0005, 0.001])
def test_review_r4_one_batch_then_silence_is_unverified(rig, dt):
    """Major 1, the fail-open side: one batch (lines stamped one by one), then silence: never clean."""
    r, link, port, con = rig
    r.tool_h("t")
    batch(link, 8, dt=dt)
    assert r.wait_post_h() is False and r.post_h_result["unverified"]


def test_review_r4_a_line_stamped_with_the_h_write_is_not_the_first_batch(rig):
    """A line read before the H write in the same clock tick (t == t_w) belongs to the batch already open: the
    first post-H batch is the next one, and its driven pre-H frames are excluded."""
    r, link, port, con = rig
    r.s.post_h_watch_s = 1.0
    r.tool_h("t")
    batch(link, n=1, t=r.post_h["t_w"], dt=0.0)
    r.service()
    time.sleep(0.3)
    batch(link, n=8, pwm=150, en=1)
    r.service()
    time.sleep(0.05)
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        assert r.wait_post_h() is True
    finally:
        stop.set()
        th.join()
    assert not any("STILL DRIVEN" in x for x in con.log)


def test_review_r4_a_failed_first_h_still_tries_h2_and_h3(rig):
    r, link, port, con = rig
    real = port.write
    n = {"i": 0}

    def write(d):
        n["i"] += 1
        if n["i"] == 1:
            raise OSError(5, "write timeout")
        return real(d)
    port.write = write
    with pytest.raises(OSError):
        r._hold("t", "t")
    assert port.lines().count("H") == 2 and not r.post_h_clean()


@pytest.mark.parametrize("how", ["follower_frames", "link_silence"])
def test_review_r4_a_silent_follower_hip_counts_as_out(rig, how):
    r, link, port, con = rig
    fresh(link)
    r.service()
    if how == "follower_frames":                        # FRONT streams, LEFT is gone
        for _ in range(r.s.follower_stale_frames + 1):
            r.state.feed(_line("FRONT", BOARD_JOINTS["FRONT"]), time.monotonic())
    else:
        r.state.board_t["LEFT"] = time.monotonic() - 1.0
    assert r.knees_with_hip_out(["MLKL"]) == {"MLKL": "stale"}
    assert r.knees_with_hip_out(["FLKL"]) == {}


def test_review_r4_a_session_write_error_is_said_and_shown(rig, tmp_path):
    from snr import steps

    r, link, port, con = rig
    bad = tmp_path / "is_a_dir"
    bad.mkdir()
    (bad / "x").write_text("x")                           # os.replace onto a non-empty directory fails
    r.session.path = str(bad)
    r.session.results["x"] = 1
    r.session.save()
    r.session.flush(5.0)
    assert r.session.write_error
    r.service()
    assert any("session file could not be written" in x for x in con.log)
    steps.status(r)
    assert any("session file write error" in x and "None" not in x.split("session file write error")[1] for x in con.log)


def test_review_r4_session_json_keeps_numpy_numbers(tmp_path):
    import json

    import numpy as np

    from snr.config import Session

    s = Session(strokes={}, path=str(tmp_path / "s.json"))
    s.results["a"] = {"n": np.int64(3), "f": np.float32(0.5), "v": np.array([1, 2])}
    s.save()
    assert s.flush(5.0)
    assert json.loads((tmp_path / "s.json").read_text())["results"]["a"] == {"n": 3, "f": 0.5, "v": [1, 2]}


def test_review_r4_c1_push_too_short_for_its_still_frames_is_refused():
    from snr.config import Settings

    assert any("c1_push_s" in p for p in Settings(c1_push_s=0.2).problems())
    assert Settings().problems() == []


def test_review_r4_soak_skips_the_start_up():
    from snr.config import Settings
    from snr.soak import analyse

    rx = [(0.0, "Krabby Ready PINS_REV3_UNO_V02. FLHY")]
    t = 2.5                                              # a 2.5 s reset / election, then streaming at 0.156 s batches
    for _ in range(40):
        for k in range(9):
            for role in BOARD_JOINTS:
                rx.append((t + 0.0007 * k, _line(role, BOARD_JOINTS[role])))
        t += 0.156
    a = analyse(rx, Settings())
    assert a["startup_s"] == pytest.approx(2.5) and a["gaps_s"]["max"] < 0.2 and not a["notes"]
    assert "batch_span_s" not in a and a["monotonic_resolution_s"] is not None      # HOST_REVIEW_5 B3: retired


def test_review_r4_an_undelayed_stream_still_verifies(rig):
    """The follow-up to the review's Major 1: lines arriving one by one every ~17 ms (no batching) must not chain
    into one endless "first batch": the watch verifies clean."""
    r, link, port, con = rig
    r.s.post_h_watch_s = 1.0
    stop = threading.Event()

    def run():
        while not stop.is_set():
            for role, joints in BOARD_JOINTS.items():
                link.rx.put((time.monotonic(), _line(role, joints)))
                stop.wait(0.017)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        r.tool_h("t")
        assert r.wait_post_h() is True
    finally:
        stop.set()
        th.join()


# --------------------------------------------------------------------------- round 5 (HOST_REVIEW_4.md)
# ---- B2
def test_b2_b3_gate_passes_after_more_than_20000_follower_lines(rig):
    """B2: B3 run on a connection > 17 minutes old (> 20000 lines per follower): the rate's own lines are counted
    (round 4 sliced capped lists at len() and FAILed every rate with 'a follower ... sent none')."""
    from snr import steps

    r, link, port, con = rig
    t = time.monotonic() - 20110 * 0.05 - 0.05
    for _ in range(20100):
        for role, joints in BOARD_JOINTS.items():
            r.state.feed(_line(role, joints), t)
        t += 0.05
    for k in range(10):                                # a 5-frame LEFT gap in the old history (review r5: pins marks)
        r.state.feed(_line("FRONT", BOARD_JOINTS["FRONT"]), t)
        if k >= 5:
            r.state.feed(_line("LEFT", BOARD_JOINTS["LEFT"]), t)
        r.state.feed(_line("RIGHT", BOARD_JOINTS["RIGHT"]), t)
        t += 0.05
    assert len(r.state.follower_front_gaps["LEFT"]) == 20000
    r.s.b3_seconds, r.s.b3_rates_hz = 1.5, (10.0,)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        r.wait(0.4)                                    # fresh frames on the old connection
        steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    out = r.session.results["b3"]["10"]
    assert out["gate"] == "PASS"
    assert all(0 < g["n"] < 100 and g["max"] == 1 for g in out["follower_front_frame_gaps"].values())
    assert out["batches"]["gaps_s"]["n"] > 0 and out["loop_gap_p50_s"] is not None


# ---- B3: the reader path
class _SlowPort(FakePort):
    """A port the reader drains one byte at a time (pyserial's readline), ``per_byte`` s each, with a backlog."""

    def __init__(self, per_byte=0.00005):
        super().__init__()
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.per_byte = per_byte

    def feed(self, lines):
        with self.lock:
            self.buf += "".join(ln + "\n" for ln in lines).encode()

    @property
    def in_waiting(self):
        with self.lock:
            return len(self.buf)

    def readline(self):
        out = bytearray()
        deadline = time.monotonic() + 0.5
        while True:
            with self.lock:
                b = bytes(self.buf[:1])
                del self.buf[:1]
            if not b:
                if time.monotonic() > deadline:
                    return bytes(out)
                time.sleep(0.001)
                continue
            out += b
            if len(out) % 10 == 0:
                time.sleep(self.per_byte * 10)
            if b == b"\n":
                return bytes(out)


def _frame_lines(n=6, **kw):
    return [_seg_line(role, joints, kw) for _ in range(n) for role, joints in BOARD_JOINTS.items()]


@pytest.mark.parametrize("backlog", [True, False])
def test_b3_a_slow_reader_and_a_held_recorder_lock_never_read_as_still_driven(net, tmp_path, backlog):
    """B3: the reader thread (TeeSerial.readline, the SDK's loop) drains a pre-H driven batch slowly (~0.25 s for
    18 lines) while another thread holds the recorder's lock (an H path's flush on a slow disk). With the port's
    backlog read after each line, the whole read-out is the first batch: clean. The control (no backlog reading:
    the fixed 60 ms window alone) false-trips, which is what the backlog rule fixes."""
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.link import TeeSerial
    from snr.recorder import Recorder
    from snr.runner import Runner

    rec = Recorder(tmp_path)
    link, _ = real_link(rec)
    port = _SlowPort()
    link.sdk = FakeSDK(TeeSerial(port, link._on_rx, link._on_tx, link._on_backlog if backlog else None))
    con = ScriptedConsole()
    r = Runner(Settings(out_dir=str(tmp_path), post_h_watch_s=0.8), Session(strokes=dict(S.STROKES)), con,
               link=link, recorder=rec, net=net)
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            link.sdk.ser.readline()
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    try:
        feed_ready(link)
        r.service()
        r.homed = True
        r.checks_ok.update(boards=True, version=True, hold_key=True)
        r.recover_homes()
        S.guard_service(r)
        port.feed(_frame_lines(2))
        r.wait(0.3)
        held = threading.Event()

        def hold_lock():
            with rec._lock:
                held.set()
                time.sleep(0.3)
        r.tool_h("t")
        port.feed(_frame_lines(6, joint={"FLHL": {"en": 1, "pwm": 80}}))      # made before the H, read after it
        threading.Thread(target=hold_lock, daemon=True).start()
        held.wait(1)
        t_end = time.monotonic() + 1.4
        while time.monotonic() < t_end:
            if port.in_waiting == 0:
                port.feed(_frame_lines(2))                                       # undriven from here on
            r.wait(0.1)
        clean = r.wait_post_h()
    finally:
        stop.set()
        th.join(2)
    still = any("STILL DRIVEN" in x for x in con.log)
    if backlog:
        assert clean and not still and r.post_h_result.get("first_readout_s", 0) > 0.06
    else:
        assert still and not clean


def test_b3_recorder_raw_rows_never_take_the_lock_and_keep_their_order(tmp_path):
    from snr.recorder import Recorder

    rec = Recorder(tmp_path)
    got = threading.Event()
    release = threading.Event()

    def holder():
        with rec._lock:
            got.set()
            release.wait(5)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    got.wait(2)
    t0 = time.monotonic()
    for i in range(200):
        rec.raw("RX" if i % 2 else "TX", float(i), f"line {i}")
    assert time.monotonic() - t0 < 0.02 and rec.dropped == 0
    release.set()
    th.join()
    rec.flush()
    rows = (rec.dir / "raw.log").read_text().splitlines()
    assert [r.split("\t")[3] for r in rows] == [f"line {i}" for i in range(200)]
    rec.close()


# ---- R4-3
def test_r4_3_a_line_cut_by_the_read_timeout_is_joined_never_fed_alone():
    from snr.link import TeeSerial

    class P(FakePort):
        reads = [b"FRONT; FLHL 0.5", b"00 19 0 0 0 0 0 -500 1\n", b"x" * 5000, b"tail\n"]

        def readline(self):
            return self.reads.pop(0) if self.reads else b""
    got = []
    tee = TeeSerial(P(), lambda t, raw: got.append(raw), lambda t, d: None)
    out = [tee.readline() for _ in range(4)]
    assert out == [b"", b"FRONT; FLHL 0.500 19 0 0 0 0 0 -500 1\n", b"", b""]
    assert got == [b"FRONT; FLHL 0.500 19 0 0 0 0 0 -500 1\n"]   # the 5000-byte line: dropped up to its newline
    assert tee._partial_dropped == 1
    # a partial older than PARTIAL_MAX_AGE_S (a reset mid-line) is dropped, never glued onto the next line
    P.reads = [b"FRONT; FLHL 0.5", b"Krabby Ready Rev3. FLHY\n"]
    tee2 = TeeSerial(P(), lambda t, raw: got.append(raw), lambda t, d: None)
    object.__setattr__(tee2, "PARTIAL_MAX_AGE_S", 0.05)     # TeeSerial forwards setattr to the port
    assert tee2.readline() == b""
    time.sleep(0.1)
    assert tee2.readline() == b"Krabby Ready Rev3. FLHY\n" and tee2._partial_dropped == 1


# ---- N30 / N31: C1 push validity negatives
def _jog_frames(port, during):
    """``frame(k)`` for _batched_feeder: ``during(i)`` -> FLHL overrides for the i-th frame of the jog (from the jog
    command to its H), undriven otherwise."""
    st = {"i": 0}

    def frame(k):
        lines = port.lines()
        jogs = [i for i, ln in enumerate(lines) if ln.startswith("JFLHL")]
        if jogs and "H" not in lines[jogs[-1]:]:
            o = during(st["i"])
            st["i"] += 1
            return {"joint": {"FLHL": o}} if o else {}
        return {}
    return frame


@pytest.mark.parametrize("case", ["not_applied", "not_still", "too_few_driven"])
def test_n30_n31_c1_push_validity_negatives(rig, case):
    from snr import steps

    r, link, port, con = rig
    during = {"not_applied": lambda i: {"en": 1, "pwm": 70, "raw": -500},           # 70 < 0.9 x 80
              "not_still": lambda i: {"en": 1, "pwm": 80, "raw": -500 + i},          # one edge a frame
              "too_few_driven": lambda i: {"en": 1, "pwm": 80, "raw": -500} if i < 3 else None}[case]
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6, frame=_jog_frames(port, during))
    answers(con, [("ready for the PWM", "y"), ("Settled scale", "5"), ("flexing", "n")])
    try:
        push = steps.c1_push(r, "FLHL", "FLKL", 80, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert push["valid"] is False
    if case == "not_applied":
        assert push["applied"] is False and any("NOT APPLIED" in x for x in con.log)
    elif case == "not_still":
        assert push["applied"] and push["still_span_edges"] >= r.s.c1_still_edges
        assert any("NOT still over its last" in x for x in con.log)
    else:
        assert push["applied"] and push["still_span_edges"] is None
        assert len([x for x in push["samples"] if x[4] == 1]) < r.s.c1_still_frames


# ---- F2: B2's watch and B3's latency read every frame of a batch
def _step_feeder(link, port, moved, *, n=6, gap=0.1):
    """Batches of ``n`` frames per board every ``gap`` s. After the first T line written since start, the next batch
    is unmoved and the one after moves from its 4th frame on (``moved(kw)`` -> the moved overrides)."""
    stop = threading.Event()
    emitted = threading.Event()               # set after every batch: sync the step to a fresh 0.1 s gap
    n_t0 = len([ln for ln in port.lines() if ln.startswith("T ")])
    st = {"batches_after_t": None}

    def run():
        while not stop.is_set():
            seen = len([ln for ln in port.lines() if ln.startswith("T ")]) > n_t0
            if seen and st["batches_after_t"] is None:
                st["batches_after_t"] = 0
            t = time.monotonic()
            i = 0
            for f in range(n):
                b = st["batches_after_t"]
                kw = moved({}) if b is not None and (b >= 2 or (b == 1 and f >= 3)) else {}
                for role, joints in BOARD_JOINTS.items():
                    link.rx.put((t + i * LINE_DT, _seg_line(role, joints, kw)))
                    i += 1
            if st["batches_after_t"] is not None:
                st["batches_after_t"] += 1
            emitted.set()
            stop.wait(gap)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return stop, th, emitted


def _just_after_a_batch(r, emitted):
    """Right after a feeder batch, with its frames processed: the next batch is ~0.1 s away (no frame in flight)."""
    emitted.clear()
    emitted.wait(2)
    r.service()


def test_f2_b2_lag_counts_the_first_moved_frame_inside_a_batch(rig):
    from snr import steps

    r, link, port, con = rig
    neutral = r.posture_t(float(r.sh.H_SETTLED))
    stop, th, emitted = _step_feeder(link, port, lambda kw: {"joint": {"FLHL": {"raw": -490}}})
    answers(con, [("Re-arm", "y"), ("move as expected", "y")])
    try:
        _just_after_a_batch(r, emitted)
        out = steps.b2_one(r, "FLHL", 10, neutral)
    finally:
        stop.set()
        th.join()
    assert out["out"]["lag_frames"] == 10          # the 6 frames of the unmoved batch, then the 4th of the next


def test_f2_t4_8_b3_latency_is_a_frame_range_from_every_frame(rig):
    from snr import steps
    from snr.runner import HoldTicker

    r, link, port, con = rig
    neutral = r.posture_t(float(r.sh.H_SETTLED))
    from snr import layout as L

    joints = {n: {"raw": -490} for n in L.HIPS_KNEES}
    stop, th, emitted = _step_feeder(link, port, lambda kw: {"joint": joints})
    r._arm_link("t")
    tk = HoldTicker(r, neutral, label="t", period=0.001)
    try:
        _just_after_a_batch(r, emitted)
        r.monitor.armed = True
        r.ticker = tk
        lat = steps.b3_latency(r, tk, neutral)
    finally:
        r.ticker = None
        stop.set()
        th.join()
    assert lat["n"] == 12
    assert lat["median_frames"] == [4, 10] and lat["max_frames"] == [4, 10]   # [after the window, from the send]


# ---- N34: the STILL DRIVEN re-send is rate-limited
def test_n34_still_driven_resends_h_about_ten_times_a_second(rig):
    r, link, port, con = rig
    r.tool_h("t")
    past_first_batch(r, link)
    n0 = port.lines().count("H")
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end:                    # a driven frame on every pass, passes every ~2 ms
        fresh(link, pwm=150, en=1)
        r.service()
        time.sleep(0.002)
    n = port.lines().count("H") - n0
    assert 7 <= n <= 13, n
    assert any("STILL DRIVEN" in x for x in con.log)


# ---- R4-2: a stopped C1 re-run keeps the earlier pushes
@pytest.mark.parametrize("reaches_128", [False, True, "invalid"])
def test_r4_2_a_stopped_c1_rerun_keeps_the_old_pushes_until_its_own_128(rig, monkeypatch, reaches_128):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    old = {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 27.0}]}
    r.session.results["c1"] = {"FL": old, "FR": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}}
    stop = threading.Event()
    th = _feeder(link, stop)
    r.s.c1_max_tries = 1
    seq = [80, 100, 128] if reaches_128 else [80]

    def push(r_, hip, knee, pwm, attempt, scale_before=None):
        if not seq:
            raise StopAndAsk("stopped mid-run")
        assert pwm == seq.pop(0)
        valid = not (reaches_128 == "invalid" and pwm == 128)
        return {"pwm": pwm, "attempt": attempt, "valid": valid, "scale_kg": 15.0, "flex_or_lift": False}
    monkeypatch.setattr(steps, "c1_push", push)
    answers(con, [("Re-arm", "y"), ("Scale display", "live"), ("Scale reading before", "0")])
    try:
        with pytest.raises(StopAndAsk, match="stopped mid-run|never stood still"):
            steps.c1(r, ["FL"])
    finally:
        stop.set()
        th.join()
    fl = r.session.results["c1"]["FL"]
    if reaches_128 == "invalid":                       # an invalid 128 never replaces, and the gate refuses
        assert fl is old and [p["pwm"] for p in r.session.results["c1_runs"]["FL"][-1]["pushes"]] == [80, 100, 128]
        assert steps.c1_force_at(r, 128) is None
    elif reaches_128:
        assert fl is not old and [p["pwm"] for p in fl["pushes"]] == [80, 100, 128]
        assert fl["replaced"]["pushes"] == old["pushes"] and steps.c1_force_at(r, 128) == 20.0
    else:
        assert fl is old and [p["pwm"] for p in r.session.results["c1_runs"]["FL"][-1]["pushes"]] == [80]
        assert steps.c1_force_at(r, 128) == 27.0     # D3's force gate still sees FL's 27 kg


# ---- R4-4: C SEEK warns at once when the link goes silent
def test_r4_4_seek_warns_on_link_silence_and_sends_no_h(rig):
    r, link, port, con = rig
    n_h = port.lines().count("H")
    stop = threading.Event()

    def run():
        stop.wait(0.9)                                 # 0.9 s of silence after C SEEK (link_silence_s 0.6)
        link.rx.put((time.monotonic(), "CAL ROBOT DONE"))
        while not stop.is_set():
            feed_ready(link)
            stop.wait(0.03)
    th = threading.Thread(target=run, daemon=True)
    r.wait(0.05)
    th.start()
    try:
        r.seek(timeout=10.0)
    finally:
        stop.set()
        th.join()
    warn = [x for x in con.log if "link silent during C SEEK" in x]
    assert warn and "FRONT" in warn[0]
    assert port.lines().count("H") == n_h and "C SEEK" in port.lines()
    assert any(e["kind"] == "seek_link_silent" for e in r.recorder.events)


# ---- T4-7 / B1 reports
def test_t4_7_shadow_gate_reports_the_observation_age(rig):
    from snr import steps

    r, link, port, con = rig
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    try:
        r.wait(0.4)
        gate = steps.shadow_gate(r, 1.0, label="t")
    finally:
        stop.set()
        th.join()
    a = gate["obs_age_s"]
    assert a["n"] >= 8 and 0.0 <= a["p50"] <= a["p95"] <= a["max"] < 0.45
    assert a["max"] > 0.1                             # the 0.3 s batches show in the age


def test_b1_status_and_exit_report_the_service_gaps(rig):
    from snr import steps

    r, link, port, con = rig
    r._arm_link("t")
    r.monitor.armed = True
    stop = threading.Event()
    th = _feeder(link, stop)
    try:
        r.wait(0.3)
    finally:
        stop.set()
        th.join()
    st = r.svc_gaps_armed.stats()
    assert st["n"] > 20 and st["max"] < 0.1 and st["limit_s"] == r.s.loop_stall_extra_s
    steps.status(r)
    assert any("service-pass gaps while armed" in x for x in con.log)


# ---- soak (B1 / B3 / T4-6)
def test_b3_t4_6_soak_reports_readout_spans_and_its_notes():
    from snr.config import Settings
    from snr.soak import analyse, readout_spans

    rx, t = [], 0.0
    for _ in range(30):                                # a 6-frame batch per 0.156 s, read out over 90 ms
        lines = [_line(role, BOARD_JOINTS[role]) for _ in range(6) for role in BOARD_JOINTS]
        for k, ln in enumerate(lines):
            rx.append((t + 0.005 * k, ln, (len(lines) - 1 - k) * 200))
        t += 0.156
    assert readout_spans(rx)[0] == pytest.approx(0.085)
    a = analyse(rx, Settings(), {"n": 100, "p50": 0.004, "p99": 0.03, "max": 0.06})
    assert a["readout_span_s"]["max"] == pytest.approx(0.085) and a["implied"]["post_h_first_batch_s"] > 0.12
    assert any("read-out span p99" in n for n in a["notes"])
    assert any("above half the 100 ms loop-stall" in n for n in a["notes"])
    # T4-6: a follower gap equal to the limit (3 FRONT frames) is a zero-margin note
    rx2, t = [], 0.0
    for k in range(40):
        rx2.append((t, _line("FRONT", BOARD_JOINTS["FRONT"]), 0))
        if k % 3 == 0:
            rx2.append((t, _line("LEFT", BOARD_JOINTS["LEFT"]), 0))
        rx2.append((t, _line("RIGHT", BOARD_JOINTS["RIGHT"]), 0))
        t += 0.05
    notes = analyse(rx2, Settings())["notes"]
    assert any("zero margin" in n for n in notes)


# --------------------------------------------------------------------------- round 5 review (fable·high)
class _ScriptPort(FakePort):
    """A port whose reads come from a script: each item is the bytes one readline returns, with the backlog
    ``in_waiting`` reports before and after it (``(data, before, after)``)."""

    def __init__(self):
        super().__init__()
        self.items = []
        self.cur = (0, 0)

    @property
    def in_waiting(self):
        return self.cur[0]

    def readline(self):
        data, before, after = self.items.pop(0)
        self.cur = (after, after)
        return data


def _scripted_tee(link, port):
    from snr.link import TeeSerial

    tee = TeeSerial(port, link._on_rx, link._on_tx, link._on_backlog)
    link.sdk = FakeSDK(tee)
    return tee


def _read(tee, port, lines, *, before_after):
    """Read ``lines`` through the tee, each with its (before, after) backlog."""
    for ln, (b, a) in zip(lines, before_after):
        port.cur = (b, b)
        port.items.append((ln.encode() + b"\n", b, a))
        tee.readline()


def test_review_r5_m1_a_batch_ending_mid_line_still_drains():
    """M1: a driver batch that ends inside a line leaves the backlog > 0 after its last whole line; the next line
    was not all there when its read began, so the PREVIOUS line is the drain."""
    from snr.link import Link, TeeSerial

    link = Link.__new__(Link)
    link._drained = None
    got = []
    port = _ScriptPort()
    tee = TeeSerial(port, lambda t, raw: got.append(t), lambda t, d: None, link._on_backlog)
    # batch 1: three whole lines, then 37 bytes of the 4th (backlog 37 after the 3rd); the 4th completes later
    for item in [(b"A" * 99 + b"\n", 300, 200), (b"B" * 99 + b"\n", 200, 100), (b"C" * 99 + b"\n", 137, 37)]:
        port.cur = (item[1], item[1])
        port.items.append(item)
        tee.readline()
    port.cur = (37, 37)
    port.items.append((b"D" * 99 + b"\n", 37, 5))
    tee.readline()
    assert link.first_drain_after(got[0] - 1) == got[2]          # line C drained batch 1
    assert link.first_drain_after(got[2]) is None                # D left 5 bytes: no drain yet


def test_review_r5_m2_the_60_ms_floor_holds_when_every_line_is_a_drain(rig):
    """M2: with the backlog reading 0 after every line (undelayed delivery), a pre-H driven batch read within
    60 ms of the first line after the H is still the first batch: no STILL DRIVEN; and a joint whose only frames
    are that batch stays unverified."""
    r, link, port0, con = rig
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t")
    driven = _frame_lines(6, joint={"FLHL": {"en": 1, "pwm": 80}})       # more than the 2 skipped frames
    _read(tee, port, driven, before_after=[(0, 0)] * len(driven))       # every line a drain, all within ms
    r.service()
    r.wait(0.3)
    assert not any("STILL DRIVEN" in x for x in con.log)
    r.wait(0.4)
    assert r.post_h is None and r.post_h_result["clean"] is False and "FLHL" in r.post_h_result["unverified"]
    # and with undriven frames after the window, the same start verifies clean
    r.post_h_result = None
    r.tool_h("t2")
    _read(tee, port, driven, before_after=[(0, 0)] * len(driven))
    r.wait(0.08)
    for _ in range(4):
        und = _frame_lines(1)
        _read(tee, port, und, before_after=[(0, 0)] * len(und))
        r.wait(0.06)
    assert r.wait_post_h() is True and not any("STILL DRIVEN" in x for x in con.log)


# ---- HOST_REVIEW_5 A2: a watch that never sees a drain still re-sends H past the cap
def _stream(r, tee, port, seconds, *, backlog, **kw):
    """One frame set every ~50 ms for ``seconds``, each line read with ``backlog`` (before, after) bytes waiting."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        lines = _frame_lines(1, **kw)
        _read(tee, port, lines, before_after=[backlog] * len(lines))
        r.wait(0.05)


def test_a2_a_never_draining_reader_with_a_driven_joint_resends_h_and_the_jog_stop(rig):
    r, link, port0, con = rig
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    n_h = port.lines().count("H")
    r.tool_h("t", jogged=["FLHL"])
    _stream(r, tee, port, 0.7, backlog=(900, 600), joint={"FLHL": {"en": 1, "pwm": 80}})
    _stream(r, tee, port, 1.2, backlog=(900, 600))                     # then undriven, still never drained
    r.wait_post_h()
    assert r.post_h_result["clean"] is False and "FLHL" in r.post_h_result["driven"]
    assert port.lines().count("H") - n_h > 3                        # past the 3 of the H itself: re-sent
    assert "JFLHL 0" in port.lines()
    assert any("STILL DRIVEN? - CUT POWER" in x and "could not be placed after it" in x for x in con.log)
    assert any("H NOT VERIFIED: frames arrived after the H but could not be placed after it" in x for x in con.log)
    assert r.post_h_result["note"].startswith("frames arrived after the H but could not be placed after it")


def test_a2_a_drain_seen_after_the_cap_with_undriven_frames_is_clean(rig):
    from snr.telemetry import post_h_drain_cap_s

    r, link, port0, con = rig
    r.s.post_h_watch_s = 1.0
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t")
    _stream(r, tee, port, post_h_drain_cap_s(r.s) + 0.15, backlog=(900, 600))   # past the cap, never drained
    assert r.post_h is not None and r.post_h.get("t_drain") is None
    _stream(r, tee, port, 0.1, backlog=(0, 0))                         # then the port drains
    _stream(r, tee, port, 0.4, backlog=(0, 0))
    assert r.wait_post_h() is True and not any("STILL DRIVEN" in x for x in con.log)


def test_a2_a_watch_that_ends_before_the_cap_still_judges_and_resends(rig):
    """post_h_watch_s 0.5 with post_h_first_batch_s 0.15: the cap (t1 + 0.45 s) lies past the watch's end; the
    end-of-watch path judges the frames past the window and re-sends H once (extend-once), never clean."""
    r, link, port0, con = rig
    r.s.post_h_first_batch_s = 0.15
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    n_h = port.lines().count("H")
    r.tool_h("t", jogged=["FLHL"])
    _stream(r, tee, port, 0.48, backlog=(900, 600), joint={"FLHL": {"en": 1, "pwm": 80}})
    r.wait(0.1)
    assert port.lines().count("H") - n_h > 3 and "JFLHL 0" in port.lines()
    _stream(r, tee, port, 0.6, backlog=(900, 600))
    assert r.wait_post_h() is False and "FLHL" in r.post_h_result["driven"]


def test_review_r5_the_raw_writer_thread_writes_without_a_flush(tmp_path):
    from snr.recorder import Recorder

    rec = Recorder(tmp_path)
    rec.raw("RX", 1.0, "hello")
    end = time.monotonic() + 0.5
    while time.monotonic() < end and "hello" not in (rec.dir / "raw.log").read_text():
        time.sleep(0.01)
    assert "hello" in (rec.dir / "raw.log").read_text()
    rec.close()


def test_review_r5_m3_c1_pwms_without_128_replaces_on_completion(rig, monkeypatch):
    from snr import steps

    r, link, port, con = rig
    old = {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 27.0}]}
    r.session.results["c1"] = {"FL": old}
    r.s.c1_pwms = (80,)
    stop = threading.Event()
    th = _feeder(link, stop)
    monkeypatch.setattr(steps, "c1_push", lambda r_, h, k, pwm, a, scale_before=None: {
        "pwm": pwm, "attempt": a, "valid": True, "scale_kg": 15.0, "flex_or_lift": False})
    monkeypatch.setattr(steps, "c1_loaded_step", lambda r_, hip: {"broke_away": True})
    answers(con, [("Re-arm", "y"), ("Scale display", "live"), ("Scale reading before", "0")])
    try:
        steps.c1(r, ["FL"])
    finally:
        stop.set()
        th.join()
    fl = r.session.results["c1"]["FL"]
    assert fl is not old and fl["replaced"]["pushes"] == old["pushes"]
    assert steps.c1_force_at(r, 128) is None                     # no 128 evidence left: D3 refuses


# ---- HOST_REVIEW_5 A1: D3's force gate stays shut after a PWM tried without a valid push
def _c1_run(r, con, monkeypatch, leg, plan, *, tries=1, complete=True):
    """One c1() run through the real code with c1_push stubbed: ``plan`` maps PWM -> list of (valid, kg) per try,
    or "stop" (the run stops at that push: the operator's n at the ready question); a PWM not in ``plan`` gets one
    valid push. Returns the StopAndAsk, if any."""
    from snr import steps
    from snr.runner import StopAndAsk

    r.s.c1_max_tries = tries
    left = {p: list(v) if v != "stop" else v for p, v in plan.items()}

    def push(r_, hip, knee, pwm, attempt, scale_before=None):
        todo = left.get(pwm, [(True, 15.0)])          # a PWM not in the plan: one valid push
        if todo == "stop" or not todo:               # a used-up list: the run stops before the next try
            raise StopAndAsk(f"stopped before PWM {pwm}")
        valid, kg = todo.pop(0)
        return {"pwm": pwm, "attempt": attempt, "valid": valid, "scale_kg": kg, "flex_or_lift": False,
                "samples": [(0.0, 100 + k, pwm, 0.5, 1) for k in range(30)]}
    monkeypatch.setattr(steps, "c1_push", push)
    monkeypatch.setattr(steps, "c1_loaded_step", lambda r_, hip: {"broke_away": True})
    answers(con, [("Re-arm", "y"), ("Scale display", "live"), ("Scale reading before", "0")])
    stop = threading.Event()
    th = _feeder(r.link, stop)
    try:
        steps.c1(r, [leg])
    except StopAndAsk as exc:
        return exc
    finally:
        stop.set()
        th.join()
    return None


@pytest.mark.parametrize("third", ["stops_at_first_push", "stops_after_80_and_100"])
def test_a1_c1_force_gate_stays_shut_after_a_rerun_that_tried_128_without_a_valid_push(rig, monkeypatch, third):
    from snr import steps

    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 20.0)]}) is None
    assert steps.c1_force_at(r, 128) == 20.0
    exc = _c1_run(r, con, monkeypatch, "FL", {80: ok * 3, 100: ok * 3, 128: [(False, 31.0)] * 3}, tries=3)
    assert exc is not None and "never stood still" in str(exc)
    assert steps.c1_force_at(r, 128) is None
    plan = {80: "stop"} if third == "stops_at_first_push" else {80: ok, 100: ok, 128: "stop"}
    assert _c1_run(r, con, monkeypatch, "FL", plan) is not None
    assert steps.c1_force_at(r, 128) is None                         # re-run 2's invalid 128 still counts
    runs = r.session.results["c1_runs"]["FL"]
    assert len(runs) == 3 and [p["scale_kg"] for p in runs[1]["pushes"] if p["pwm"] == 128] == [31.0] * 3
    r.session.path = os.path.join(r.s.out_dir, "session_a1.json")    # every run's pushes reach session.json
    r.session.save()
    assert r.session.flush()
    with open(r.session.path, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert len(saved["results"]["c1_runs"]["FL"]) == 3 and saved["results"]["c1_tried_unverified"] == {"FL": [128]}
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 22.0)]}) is None
    assert steps.c1_force_at(r, 128) == 22.0                         # measured again: the gate reads the new push


def test_a1_a_first_run_with_only_invalid_128_tries_shuts_the_gate(rig, monkeypatch):
    from snr import steps

    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 20.0)]}) is None
    assert _c1_run(r, con, monkeypatch, "FR", {80: ok, 100: ok, 128: [(False, 31.0)]}) is not None
    assert steps.c1_force_at(r, 128) is None                         # FL's 20 kg does not reopen it
    assert _c1_run(r, con, monkeypatch, "FR", {80: ok, 100: ok, 128: [(False, 31.0), (True, 22.0)]}, tries=2) is None
    assert steps.c1_force_at(r, 128) == 22.0


def test_a1_an_invalid_128_then_a_stop_shuts_the_gate(rig, monkeypatch):
    from snr import steps

    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 20.0)]}) is None
    # one invalid 128 try, then the run stops (Hold / restart) before the second try
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(False, 31.0)]}, tries=2) is not None
    assert steps.c1_force_at(r, 128) is None


def test_a1_a_128_jog_sent_but_never_recorded_shuts_the_gate(rig):
    """The real c1_push: the jog goes out, the post-H watch is dirty, and the push is never recorded."""
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.session.results["c1"] = {"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}}
    assert steps.c1_force_at(r, 128) == 20.0
    stop = threading.Event()
    th = _feeder(link, stop, pwm=150, en=1)            # FLHL keeps driving after the push's H
    answers(con, [("Re-arm", "y"), ("ready for the PWM", "y")])
    try:
        with pytest.raises(StopAndAsk, match="kept driving"):
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert any(ln.startswith("JFLHL 128") for ln in port.lines()), port.lines()    # the jog was sent
    assert steps.c1_force_at(r, 128) is None
    steps.c1_mark_try(r, "FL", 128, valid=True)                       # the next valid 128 push clears it
    assert steps.c1_force_at(r, 128) == 20.0



# ------------------------------------------------------------------ HOST_REVIEW_6 A: the mark is on disk first
def _c1_push_rig(rig, tmp_path, pwm=150, en=1):
    r, link, port, con = rig
    r.session.path = str(tmp_path / "session.json")
    r.session.results["c1"] = {"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}}
    r.session.save()
    assert r.session.flush()
    stop = threading.Event()
    th = _feeder(link, stop, pwm=pwm, en=en)
    answers(con, [("Re-arm", "y"), ("ready for the PWM", "y")])
    # the feeder drives every joint (c1() exempts only the hip): keep the pre-stall rule out of the jog's way
    r.monitor.prestall_exempt = {j for js in BOARD_JOINTS.values() for j in js}
    return r, link, port, con, stop, th


def test_r7_a_a_stalled_session_write_stops_the_push_with_nothing_sent(rig, tmp_path, monkeypatch):
    """os.fsync blocks: the mark never lands, so the push stops, disarmed, no J<hip> byte is written, and the push's
    own mark is taken back (it was never sent)."""
    from snr import config, steps
    from snr.runner import Refused, StopAndAsk

    r, link, port, con, stop, th = _c1_push_rig(rig, tmp_path, pwm=0, en=0)
    monkeypatch.setattr(steps, "C1_MARK_FLUSH_S", 0.25)
    release = threading.Event()
    real_fsync = os.fsync
    monkeypatch.setattr(config.os, "fsync", lambda fd: (release.wait(10), real_fsync(fd))[1])
    n0 = len(port.lines())
    try:
        t0 = time.monotonic()
        with pytest.raises(StopAndAsk, match="not sent: its tried-unverified mark did not reach the session file") \
                as ei:
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
        assert not isinstance(ei.value, Refused)       # the menu says "stopped", not "refused (nothing sent)"
        assert "re-run 'c1 FL'" in str(ei.value)
        assert 0.2 < time.monotonic() - t0 < 2.0
        assert not link.armed and not r.monitor.armed and r.jog_active is None
        assert not any(ln.startswith("J") for ln in port.lines()[n0:]), port.lines()[n0:]
        assert "FL" not in r.session.results.get("c1_tried_unverified", {})       # never sent: taken back
        assert [e["landed"] for e in r.recorder.events if e["kind"] == "c1_mark_not_saved"] == [False]
    finally:
        release.set()
        stop.set()
        th.join()
    assert r.session.flush()
    with open(r.session.path, encoding="utf-8") as fh:               # the disk recovers: the last state lands
        assert "FL" not in json.load(fh)["results"].get("c1_tried_unverified", {})


def test_r7_a_a_failing_session_write_stops_the_push_after_retrying(rig, tmp_path, monkeypatch):
    """os.replace always raises PermissionError (antivirus / indexer on Windows): retried within the budget, then the
    push stops with nothing sent."""
    from snr import config, steps
    from snr.runner import StopAndAsk

    r, link, port, con, stop, th = _c1_push_rig(rig, tmp_path, pwm=0, en=0)
    monkeypatch.setattr(steps, "C1_MARK_FLUSH_S", 0.4)
    calls = []

    def deny(src, dst):
        calls.append(dst)
        raise PermissionError(13, "file in use", dst)
    monkeypatch.setattr(config.os, "replace", deny)
    n0 = len(port.lines())
    try:
        with pytest.raises(StopAndAsk, match="PermissionError"):
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert not link.armed and not any(ln.startswith("J") for ln in port.lines()[n0:])
    ev = [e for e in r.recorder.events if e["kind"] == "c1_mark_not_saved"]
    assert len(ev) == 1 and ev[0]["tries"] >= 2 and len(calls) >= 2 and "PermissionError" in ev[0]["error"]
    with open(r.session.path, encoding="utf-8") as fh:
        assert "c1_tried_unverified" not in json.load(fh)["results"]


def test_r7_a_one_failed_write_then_a_good_one_sends_the_push(rig, tmp_path, monkeypatch):
    """Round 7 review: a single transient PermissionError is retried; the next write lands, write_error clears, and
    the push goes out with the mark on disk (a stale write_error would stop it)."""
    from snr import config, steps
    from snr.runner import StopAndAsk

    r, link, port, con, stop, th = _c1_push_rig(rig, tmp_path)
    real_replace = os.replace
    n = {"k": 0}

    def flaky(src, dst):
        n["k"] += 1
        if n["k"] == 1:
            raise PermissionError(13, "file in use", dst)
        return real_replace(src, dst)
    monkeypatch.setattr(config.os, "replace", flaky)
    try:
        with pytest.raises(StopAndAsk, match="kept driving"):           # the feeder drives on after the push's H
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert any(ln.startswith("JFLHL 128") for ln in port.lines())
    assert r.session.write_error is None and n["k"] >= 2
    with open(r.session.path, encoding="utf-8") as fh:
        assert json.load(fh)["results"]["c1_tried_unverified"] == {"FL": [128]}


@pytest.mark.parametrize("had", [False, True])
def test_r7_a_a_push_refused_at_the_arm_takes_back_only_its_own_mark(rig, tmp_path, monkeypatch, had):
    """Round 7 review: a push stopped after its mark is on disk but before its jog (_arm_link refuses) takes back
    the mark it set; a mark already there from an earlier, sent push stays."""
    from snr import steps
    from snr.runner import Refused

    r, link, port, con, stop, th = _c1_push_rig(rig, tmp_path, pwm=0, en=0)
    if had:
        r.session.results["c1_tried_unverified"] = {"FL": [128]}
        r.session.save()
        assert r.session.flush()
    seen = {}

    def refuse(why):
        with open(r.session.path, encoding="utf-8") as fh:
            seen["disk"] = json.load(fh)["results"].get("c1_tried_unverified")
        raise Refused(f"{why}: refused (test)")
    monkeypatch.setattr(r, "_arm_link", refuse)
    n0 = len(port.lines())
    try:
        with pytest.raises(Refused, match="refused \\(test\\)"):
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert seen["disk"] == {"FL": [128]}                       # the mark was durable before the arm
    assert not any(ln.startswith("J") for ln in port.lines()[n0:])
    assert r.session.results.get("c1_tried_unverified", {}).get("FL") == ([128] if had else None)
    assert r.session.flush()
    with open(r.session.path, encoding="utf-8") as fh:
        assert json.load(fh)["results"].get("c1_tried_unverified", {}).get("FL") == ([128] if had else None)


def test_r7_a_replace_is_durable(tmp_path, monkeypatch):
    """POSIX: after the rename, the directory is fsynced; Windows: MoveFileExW with write-through, no os.replace."""
    import stat

    from snr import config

    seen = []
    real = os.fsync
    monkeypatch.setattr(config.os, "fsync", lambda fd: (seen.append(stat.S_ISDIR(os.fstat(fd).st_mode)), real(fd))[1])
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("x")
    config.replace_durably(src, dst)
    assert dst.read_text() == "x" and seen == [True]
    moved = []
    monkeypatch.setattr(config, "_WINDOWS", True)
    monkeypatch.setattr(config, "_win_move_write_through", lambda a, b: moved.append((a, b)))
    monkeypatch.setattr(config.os, "replace", lambda a, b: (_ for _ in ()).throw(AssertionError("os.replace")))
    config.replace_durably(src, dst)
    assert moved == [(str(src), str(dst))]


@pytest.mark.parametrize("slow_disk_s", [0.0, 0.05, 0.2])
def test_r7_a_the_mark_is_on_disk_when_the_jog_reaches_the_wire(rig, tmp_path, monkeypatch, slow_disk_s):
    """The host's harness turned round: at the moment 'JFLHL 128' is written (and at send_jog), session.json holds
    the PWM in c1_tried_unverified (kills N09: the save after the jog)."""
    from snr import config, steps
    from snr.runner import StopAndAsk

    r, link, port, con, stop, th = _c1_push_rig(rig, tmp_path)
    if slow_disk_s:
        real_fsync = os.fsync
        monkeypatch.setattr(config.os, "fsync", lambda fd: (time.sleep(slow_disk_s), real_fsync(fd))[1])
    seen = {}
    real_write, real_send = port.write, link.send_jog

    def disk():
        with open(r.session.path, encoding="utf-8") as fh:
            return json.load(fh)["results"].get("c1_tried_unverified")

    def write(data):
        if b"JFLHL 128" in bytes(data) and "wire" not in seen:
            seen["wire"] = disk()
        return real_write(data)

    def send_jog(joint, p):
        seen["send_jog"] = disk()
        seen["armed"] = link.armed
        return real_send(joint, p)
    port.write = write
    link.send_jog = send_jog
    try:
        with pytest.raises(StopAndAsk, match="kept driving"):
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
    assert seen["send_jog"] == {"FL": [128]} and seen["wire"] == {"FL": [128]} and seen["armed"]

def test_review_r5_m1_soak_tells_never_drained_from_no_backlog():
    from snr.config import Settings
    from snr.soak import analyse

    rows = []
    t = 0.0
    for _ in range(20):
        for role in BOARD_JOINTS:
            rows.append((t, _line(role, BOARD_JOINTS[role]), 500, 600))
        t += 0.1
    a = analyse(rows, Settings())
    assert a["readout_span_s"]["note"] == "the backlog never read 0"
    assert any("never read 0" in n for n in a["notes"])
    a2 = analyse([x[:2] for x in rows], Settings())
    assert a2["readout_span_s"]["note"] == "the port reports no backlog"
    assert a2["undrained"] == {"n": 0, "note": "the port reports no backlog"}


def test_round5_the_runner_pins_torch_to_one_intra_op_thread(rig):
    """The A3 load run: with torch's default threads a forward beside busy processes took ~65 ms (p99 ~109 ms),
    tripping the 100 ms loop stall by itself; the runner runs the net on one thread."""
    import torch

    r, link, port, con = rig
    assert torch.get_num_threads() == 1 and r.torch_threads["intra"] == 1
    assert any(e["kind"] == "start" and e.get("torch_threads", {}).get("intra") == 1 for e in r.recorder.events)


def test_round5_review_the_pin_comes_before_the_first_forward_and_a_failed_pin_is_said(net, tmp_path, monkeypatch):
    import torch

    from snr import runner as runner_mod
    from snr.config import Session, Settings
    from snr.console import ScriptedConsole
    from snr.recorder import Recorder
    from snr.runner import Runner

    seen = []
    real = Runner.warm_up
    monkeypatch.setattr(Runner, "warm_up", lambda self: (seen.append(torch.get_num_threads()), real(self))[1])
    rec = Recorder(tmp_path)
    link, _ = real_link(rec)
    Runner(Settings(out_dir=str(tmp_path)), Session(strokes=dict(S.STROKES)), ScriptedConsole(), link=link,
           recorder=rec, net=net)
    assert seen == [1]                                # pinned before warm_up's first forward
    monkeypatch.setattr(runner_mod, "torch_threads", lambda t: {"intra": 16, "interop": 1})
    con = ScriptedConsole()
    rec2 = Recorder(tmp_path / "b")
    link2, _ = real_link(rec2)
    Runner(Settings(out_dir=str(tmp_path)), Session(strokes=dict(S.STROKES)), con, link=link2, recorder=rec2, net=net)
    assert any("would not run on one thread" in x for x in con.log)


# --------------------------------------------------------------------------- round 6 (HOST_REVIEW_5)
def _soak_rows(n_frames, dt, after, *, before=None, nbytes=True):
    rows, t = [], 0.0
    for _ in range(n_frames):
        for role in BOARD_JOINTS:
            ln = _line(role, BOARD_JOINTS[role])
            raw = len(ln) + 2                              # CRLF
            rows.append((t, ln, after, raw + 1000 if before is None else before, raw) if nbytes
                        else (t, ln, after, raw + 1000 if before is None else before))
            t += dt
    return rows


def test_b1_soak_a_slow_reader_draining_every_read_out_is_no_never_drained_note():
    """Lines >= 6 ms apart (a reader slower than the 5 ms join), every read-out ending at in_waiting 0."""
    from snr.config import Settings
    from snr.soak import analyse

    a = analyse(_soak_rows(60, 0.006, 0), Settings())
    assert a["undrained"]["over_limit"] == 0 and a["undrained"]["max_s"] < 0.01
    assert not any("between drains" in n or "never" in n for n in a["notes"])


def test_b1_soak_a_real_undrained_stretch_is_noted():
    from snr.config import Settings
    from snr.soak import analyse
    from snr.telemetry import undrained_limit_s

    rows = _soak_rows(10, 0.006, 0) + [(t + 0.06, ln, 500, b, n) for (t, ln, _a, b, n) in _soak_rows(70, 0.006, 0)]
    rows += [(t + 1.4, ln, 0, b, n) for (t, ln, _a, b, n) in _soak_rows(10, 0.006, 0)]
    rows.sort(key=lambda x: x[0])
    a = analyse(rows, Settings())
    assert a["undrained"]["over_limit"] == 1 and a["undrained"]["max_s"] > undrained_limit_s(Settings())
    assert any("without a drain" in n for n in a["notes"])


def test_b2_soak_a_crlf_line_one_byte_short_makes_the_previous_row_a_drain():
    from snr.soak import drains

    ln = _line("FRONT", BOARD_JOINTS["FRONT"])
    raw = len(ln) + 2                                  # CRLF
    rows = [(0.0, ln, 300, 2000, raw), (0.001, ln, 0, raw - 1, raw)]  # the fill ended between \r and \n
    assert drains(rows) == [True, True]
    rows[1] = (0.001, ln, 0, raw, raw)                 # all there: no drain before it
    assert drains(rows) == [False, True]


def test_b2_soak_implied_first_batch_uses_p99_and_flags_out_of_range():
    from snr.config import Settings
    from snr.soak import analyse

    rows, t = [], 0.0
    for i in range(200):                               # 200 read-outs of 18 lines over 22 ms; one of 0.33 s
        span = 0.33 if i == 100 else 0.022
        lines = [_line(role, BOARD_JOINTS[role]) for _ in range(6) for role in BOARD_JOINTS]
        for k, ln in enumerate(lines):
            rows.append((t + span * k / (len(lines) - 1), ln, (len(lines) - 1 - k) * 300, 9999, len(ln) + 2))
        t += 0.5
    a = analyse(rows, Settings())
    assert a["readout_span_s"]["max"] == pytest.approx(0.33)
    assert a["implied"]["post_h_first_batch_s"] < 0.06               # one split fill does not set it
    assert a["implied"]["batched"] is True and a["implied"]["batched_from"] == "drain intervals p50"
    rows2 = [(t, ln, w, b, n) for (t, ln, w, b, n) in rows]
    for i in range(len(rows2)):                        # every read-out 0.2 s: implied 0.315, outside 0.03-0.15
        t, ln, w, b, n = rows2[i]
        k = i % 18
        rows2[i] = ((i // 18) * 0.5 + 0.2 * k / 17, ln, w, b, n)
    a2 = analyse(rows2, Settings())
    assert a2["implied"]["post_h_first_batch_s"] > 0.15
    assert any("outside the settable 0.03-0.15" in n for n in a2["notes"])


def _reader_link(per_byte, tmp_path):
    from snr.link import TeeSerial
    from snr.recorder import Recorder

    rec = Recorder(tmp_path)
    link, _ = real_link(rec)
    port = _SlowPort(per_byte=per_byte)
    link.sdk = FakeSDK(TeeSerial(port, link._on_rx, link._on_tx, link._on_backlog))
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            link.sdk.ser.readline()
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    return link, port, stop, th


def test_b3_a_30_us_per_byte_reader_reads_out_above_the_window(tmp_path):
    """HOST_REVIEW_5 B3: the read-out span comes from the backlog, so a slow reader shows (the 5 ms join read 0)."""
    link, port, stop, th = _reader_link(0.00003, tmp_path)
    try:
        for _ in range(4):
            port.feed(_frame_lines(6))
            end = time.monotonic() + 2.0
            while port.in_waiting and time.monotonic() < end:
                time.sleep(0.01)
            time.sleep(0.05)
    finally:
        stop.set()
        th.join(2)
    ro = link.readout_stats()
    assert ro["n"] >= 4 and ro["max"] > 0.06 and ro["clock"] == "perf_counter"


def test_b3_a_long_read_out_on_a_15_6_ms_monotonic_clock_does_not_read_0(tmp_path, monkeypatch):
    from snr import link as link_mod

    real = time.monotonic
    monkeypatch.setattr(link_mod, "time", types.SimpleNamespace(
        monotonic=lambda: math.floor(real() / 0.0156) * 0.0156, perf_counter=time.perf_counter, sleep=time.sleep))
    link, port, stop, th = _reader_link(0.00003, tmp_path)
    try:
        port.feed(_frame_lines(6))
        end = real() + 2.0
        while port.in_waiting and real() < end:
            time.sleep(0.01)
        time.sleep(0.05)
    finally:
        stop.set()
        th.join(2)
    ro = link.readout_stats()
    assert ro["n"] >= 1 and ro["max"] > 0.06


def test_b3_status_and_b3_say_no_backlog_reported_without_in_waiting(rig):
    from snr import steps

    r, link, port, con = rig
    steps.status(r)
    assert any("read-out span (backlog, perf_counter) no backlog reported" in x for x in con.log)
    assert not any("span p99 / max s: 0" in x for x in con.log)


def test_b3_two_rates_each_count_only_their_own_values(rig):
    """M04-M08: B3's marks: the second rate's counts cover that rate only (batch gaps, lines per batch, follower
    gaps), and the read-out spans are windowed too."""
    from snr import steps

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 1.5, (10.0, 20.0)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    for hz in ("10", "20"):
        out = r.session.results["b3"][hz]
        assert out["gate"] == "PASS" and out["lost_values"] == 0
        assert 3 <= out["batches"]["gaps_s"]["n"] <= 7 and 3 <= out["batches"]["lines_per_batch"]["n"] <= 7
        assert all(3 <= g["n"] <= 40 for g in out["follower_front_frame_gaps"].values())
        assert out["readout_span_s"] == {"n": 0, "note": "no backlog reported"}


def test_m04_window_counts_match_in_the_monitor_state():
    from snr.telemetry import RobotState

    st = RobotState()
    t = 0.0
    for _ in range(30):
        for role, joints in BOARD_JOINTS.items():
            st.feed(_line(role, joints), t)
            t += 0.001
        t += 0.1
    m = st.marks()
    for _ in range(12):
        for role, joints in BOARD_JOINTS.items():
            st.feed(_line(role, joints), t)
            t += 0.001
        t += 0.1
    bs = st.batch_stats(m)
    assert bs["gaps_s"]["n"] == 12 and bs["lines_per_batch"]["n"] == 12 and bs["lines_per_batch"]["p50"] == 3
    assert st.lost(m) == 0


def test_m04_link_readouts_are_windowed_by_their_mark():
    from snr.link import Link

    link = Link.__new__(Link)
    for k in range(5):
        link._on_backlog(float(k), 0, float(k))
    m = link.readout_mark()
    for k in range(5, 8):
        link._on_backlog(float(k), 300, float(k))
        link._on_backlog(float(k) + 0.1, 0, float(k) + 0.1)
    ro = link.readout_stats(m)
    assert ro["n"] == 3 and ro["max"] == pytest.approx(0.1)        # each read-out began at its own first line
    assert link.readout_stats()["n"] == 8


def test_e_series_lost_flags_a_truncated_window():
    from snr.telemetry import Series

    s = Series(cap=10)
    m = s.mark()
    for i in range(25):
        s.append(i)
    assert s.lost(m) == 15 and len(s.since(m)) == 10 and s.lost(s.total - 5) == 0


def test_m16_a_batch_ending_on_a_newline_drains_only_at_its_last_line():
    """Each line's in_waiting before its read equals its own length, and the previous line left exactly that many
    bytes (non-zero): every line was all there, so only the last (backlog 0 after it) is a drain."""
    from snr.link import Link, TeeSerial

    link = Link.__new__(Link)
    got = []
    port = _ScriptPort()
    tee = TeeSerial(port, lambda t, raw: got.append(t), lambda t, d: None, link._on_backlog)
    data = [ch.encode() * 99 + b"\n" for ch in "ABCD"]
    for i, d in enumerate(data):
        port.cur = (len(d), len(d))
        port.items.append((d, len(d), len(d) if i < 3 else 0))
        tee.readline()
    assert list(link._drained) == [got[3]]


def test_m34_after_an_over_long_line_and_its_tail_the_next_line_is_fed():
    from snr.link import TeeSerial

    class P(FakePort):
        reads = [b"x" * 5000, b"tail\n", b"FRONT; FLHL 0.500 19 0 0 0 0 0 -500 1\n"]

        def readline(self):
            return self.reads.pop(0) if self.reads else b""
    got = []
    tee = TeeSerial(P(), lambda t, raw: got.append(raw), lambda t, d: None)
    out = [tee.readline() for _ in range(3)]
    assert out[2] == b"FRONT; FLHL 0.500 19 0 0 0 0 0 -500 1\n" and got == [out[2]]
    assert tee._discard_to_nl is False


def test_m33_a_partial_ages_from_its_first_fragment(monkeypatch):
    from snr import link as link_mod
    from snr.link import TeeSerial

    clock = [100.0]
    monkeypatch.setattr(link_mod, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0], perf_counter=lambda: clock[0], sleep=time.sleep))

    class P(FakePort):
        reads = [b"FRONT; FL", b"HL 0.5", b"00 19 0 0", b" 0 0 0 -500 1\n", b"RIGHT; ok\n"]

        def readline(self):
            return self.reads.pop(0) if self.reads else b""
    got = []
    tee = TeeSerial(P(), lambda t, raw: got.append(raw), lambda t, d: None)
    for _ in range(4):                                 # three fragments 0.4 s apart, then the tail at 1.2 s
        assert tee.readline() == b""
        clock[0] += 0.4
    assert got == [] and tee._partial_dropped == 1     # dropped, never fed (nor its tail: E)
    assert tee.readline() == b"RIGHT; ok\n" and got == [b"RIGHT; ok\n"]


def test_e_an_aged_partial_keeps_a_tail_that_starts_a_line(monkeypatch):
    from snr import link as link_mod
    from snr.link import TeeSerial

    clock = [100.0]
    monkeypatch.setattr(link_mod, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0], perf_counter=lambda: clock[0], sleep=time.sleep))

    class P(FakePort):
        reads = [b"FRONT; FLHL 0.5", b"ERR STALL FLHL\n", b"FRONT; FLHL 0.5", b"0 1\n", b"VER fw\n"]

        def readline(self):
            return self.reads.pop(0) if self.reads else b""
    got = []
    tee = TeeSerial(P(), lambda t, raw: got.append(raw), lambda t, d: None)
    tee.readline()
    clock[0] += 1.5
    assert tee.readline() == b"ERR STALL FLHL\n"           # a line of its own after the reset
    tee.readline()
    clock[0] += 1.5
    assert tee.readline() == b""                            # "0 1": a tail, discarded
    assert tee.readline() == b"VER fw\n" and got == [b"ERR STALL FLHL\n", b"VER fw\n"]


def test_m36_seek_warns_at_once_when_the_link_is_closed(rig):
    r, link, port, con = rig
    n_h = port.lines().count("H")
    stop = threading.Event()

    def run():
        while not stop.is_set():
            feed_ready(link)
            stop.wait(0.03)
            if link.sdk.running is False and time.monotonic() - t_closed[0] > 0.2:
                link.sdk.running = True
                link.rx.put((time.monotonic(), "CAL ROBOT DONE"))
    t_closed = [time.monotonic()]
    th = threading.Thread(target=run, daemon=True)
    th.start()
    orig = link.send_seek

    def seek_then_close():
        out = orig()
        link.sdk.running = False
        t_closed[0] = time.monotonic()
        return out
    link.send_seek = seek_then_close
    try:
        r.seek(timeout=10.0)
    finally:
        stop.set()
        th.join()
    warn = [x for x in con.log if "link silent during C SEEK" in x]
    assert warn and "the link is closed" in warn[0]
    assert [e for e in r.recorder.events if e["kind"] == "seek_link_silent"][0]["board"] == "link"
    assert port.lines().count("H") == n_h


def test_m37_m38_seek_warns_once_per_silence_and_again_when_it_returns(rig):
    r, link, port, con = rig
    n_h = port.lines().count("H")
    stop = threading.Event()

    def run():
        stop.wait(0.9)                                 # silence 1
        end = time.monotonic() + 0.2
        while time.monotonic() < end:                  # lines for ~0.2 s
            feed_ready(link)
            stop.wait(0.03)
        stop.wait(0.9)                                 # silence 2
        link.rx.put((time.monotonic(), "CAL ROBOT DONE"))
        while not stop.is_set():
            feed_ready(link)
            stop.wait(0.03)
    th = threading.Thread(target=run, daemon=True)
    r.wait(0.05)
    th.start()
    try:
        r.seek(timeout=10.0)
    finally:
        stop.set()
        th.join()
    front = [x for x in con.log if "link silent during C SEEK" in x and "FRONT" in x]
    assert len(front) == 2
    assert port.lines().count("H") == n_h


def test_m19_first_drain_after():
    import collections

    from snr.link import Link

    link = Link.__new__(Link)
    link._drained = collections.deque([1.0, 2.0, 3.0])
    assert link.first_drain_after(1.5) == 2.0 and link.first_drain_after(3.0) is None
    assert link.first_drain_after(0.5) == 1.0


def test_m14_the_raw_queue_stays_at_its_cap_and_counts_drops(tmp_path, monkeypatch):
    from snr import recorder as rec_mod
    from snr.recorder import Recorder

    monkeypatch.setattr(rec_mod, "RAW_QUEUE_MAX", 50)
    rec = Recorder(tmp_path)
    with rec._lock:                                    # the writer thread stalls on the lock
        for i in range(80):
            rec.raw("RX", float(i), f"line {i}")
        assert len(rec._raw_q) == 50 and rec.dropped == 30
    rec.close()


# --------------------------------------------------------------------------- round 6 review (fable·high)
def test_r6_a1_a_valid_push_on_one_leg_never_clears_another_legs_mark(rig, monkeypatch):
    from snr import steps

    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FR", {80: ok, 100: ok, 128: [(False, 31.0)]}) is not None
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 20.0)]}) is None
    assert steps.c1_force_at(r, 128) is None
    assert r.session.results["c1_tried_unverified"] == {"FR": [128]}


def test_r6_a1_a_hold_during_the_128_push_marks_the_leg(rig):
    """The real c1_push: the jog goes out and the operator presses Hold before the push's H."""
    from snr import steps
    from snr.runner import OperatorHold, StopAndAsk

    r, link, port, con = rig
    r.session.results["c1"] = {"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}}
    r.s.c1_push_s = 1.0
    stop = threading.Event()
    th = _feeder(link, stop)

    def hold_after_jog():
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(ln.startswith("JFLHL 128") for ln in port.lines()):
            time.sleep(0.005)
        time.sleep(0.05)
        con.press_h()
    hh = threading.Thread(target=hold_after_jog, daemon=True)
    hh.start()
    answers(con, [("Re-arm", "y"), ("ready for the PWM", "y")])
    try:
        with pytest.raises((OperatorHold, StopAndAsk)):
            steps.c1_push(r, "FLHL", "FLKL", 128, 1, scale_before=1.0)
    finally:
        stop.set()
        th.join()
        hh.join(2)
    assert any(ln.startswith("JFLHL 128") for ln in port.lines())
    assert steps.c1_force_at(r, 128) is None


def test_r6_a1_a_pre_round_6_session_rerun_still_shuts_the_gate(rig):
    from snr import steps

    r, link, port, con = rig
    r.session.results["c1"] = {"FL": {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}],
                                      "rerun": {"pushes": [{"pwm": 128, "valid": False, "scale_kg": 31.0}]}}}
    assert steps.c1_force_at(r, 128) is None


def test_r6_a2_the_drain_cap_is_anchored_at_the_first_line_and_sized_by_the_window(rig):
    """post_h_first_batch_s 0.15 (cap 0.45 s) and the first line 0.4 s after the write: with no drain, no STILL DRIVEN
    before t1 + 0.45 s (a t_w anchor, or a 0.3 s cap, fires ~0.2 s earlier); after it, H is re-sent."""
    r, link, port0, con = rig
    r.s.post_h_first_batch_s = 0.15
    r.s.post_h_watch_s = 1.5
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t", jogged=["FLHL"])
    t_w = r.post_h["t_w"]
    r.wait(0.4)
    fired_at = None
    end = time.monotonic() + 0.9
    while time.monotonic() < end:
        lines = _frame_lines(1, joint={"FLHL": {"en": 1, "pwm": 80}})
        _read(tee, port, lines, before_after=[(900, 600)] * len(lines))
        r.wait(0.02)
        if fired_at is None and any("STILL DRIVEN" in x for x in con.log):
            fired_at = time.monotonic() - t_w
    t1 = r.post_h["t1"] - t_w if r.post_h else None
    assert t1 is not None and t1 >= 0.38
    assert fired_at is not None and fired_at >= t1 + 0.44, (t1, fired_at)
    assert fired_at < t1 + 0.9


def test_r6_b1_soak_a_stretch_between_the_limit_and_the_watch_is_noted():
    from snr.config import Settings
    from snr.soak import analyse
    from snr.telemetry import undrained_limit_s

    lim = undrained_limit_s(Settings())
    assert lim < 0.9 < Settings().post_h_watch_s
    rows = _soak_rows(10, 0.006, 0)
    t_last = rows[-1][0]
    rows += [(t_last + 0.9, ln, 0, b, n) for (_t, ln, _a, b, n) in _soak_rows(1, 0.006, 0)[:1]]
    rows += [(t_last + 0.9 + 0.006 * (k + 1), ln, 0, b, n) for k, (_t, ln, _a, b, n) in enumerate(_soak_rows(5, 0.006, 0))]
    a = analyse(rows, Settings())
    assert a["undrained"]["over_limit"] == 1
    assert any("without a drain" in n for n in a["notes"])


def test_r6_b1_soak_a_reader_that_drains_early_then_never_is_noted():
    from snr.config import Settings
    from snr.soak import analyse

    rows = _soak_rows(5, 0.006, 0)
    t_last = rows[-1][0]
    rows += [(t_last + 0.006 * (k + 1), ln, 500, b, n) for k, (_t, ln, _a, b, n) in enumerate(_soak_rows(400, 0.006, 0))]
    a = analyse(rows, Settings())
    assert a["readout_span_s"].get("n") and a["undrained"]["tail_s"] > 5
    assert a["undrained"]["over_limit"] == 1 and any("without a drain" in n for n in a["notes"])


def test_r6_b2_the_soak_reader_records_each_lines_raw_byte_length(tmp_path, monkeypatch):
    from snr import soak as soak_mod
    from snr.config import Settings

    lines = [(_line(role, BOARD_JOINTS[role]) + "\r\n").encode() for _ in range(20) for role in BOARD_JOINTS]

    class Ser:
        in_waiting = 0

        def __init__(self):
            self.buf = list(lines)

        def readline(self):
            if self.buf:
                return self.buf.pop(0)
            time.sleep(0.01)
            return b""

        def write(self, d):
            raise AssertionError("never writes")

        def close(self):
            pass

    class T:
        def open(self, *, baud):
            return Ser()
    got = {}

    def capture(rx, settings=None, svc=None):
        got["rx"] = list(rx)
        return {"lines": len(rx), "notes": []}
    monkeypatch.setattr(soak_mod, "analyse", capture)
    soak_mod.soak(T(), baud=250000, seconds=0.3, out_dir=tmp_path, settings=Settings(), say=lambda *_: None)
    assert got["rx"] and all(row[4] == len(row[1]) + 2 for row in got["rx"])      # CRLF counted


def test_r6_e_line_joiner_keeps_a_banner_behind_a_glitch_after_an_aged_head():
    from snr.telemetry import LineJoiner

    j = LineJoiner(1.0, 4096)
    assert j.feed(b"FRONT; FLHL 0.5", 0.0) is None
    assert j.feed(b"\xff\xfe", 1.5) is None                           # aged head dropped; the glitch is held
    out = j.feed(b"Krabby Ready Rev3. FLHY\n", 1.6)
    assert out is not None and out.endswith(b"Krabby Ready Rev3. FLHY\n") and j.dropped == 1
    assert j.feed(b"FRONT; FLHL 0.5", 2.0) is None
    assert j.feed(b"ER", 3.5) is None                                  # a short line start, held
    assert j.feed(b"R STALL FLHL\n", 3.6) == b"ERR STALL FLHL\n"
    assert j.feed(b"FRONT; FLHL 0.5", 4.0) is None
    assert j.feed(b" 0 0 -500 1\n", 5.5) is None                       # a bare tail: dropped
    assert j.feed(b"RIGHT; x\n", 5.6) == b"RIGHT; x\n" and not j.discard


def test_r6_b3_a_mid_line_drain_closes_the_read_out_at_the_previous_line(monkeypatch):
    from snr import link as link_mod
    from snr.link import Link, TeeSerial

    clock = [1.0]
    monkeypatch.setattr(link_mod, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0], perf_counter=lambda: clock[0], sleep=time.sleep))
    link = Link.__new__(Link)
    port = _ScriptPort()
    tee = TeeSerial(port, lambda t, raw: None, lambda t, d: None, link._on_backlog)
    for item, t in [((b"A" * 99 + b"\n", 300, 200), 1.0), ((b"B" * 99 + b"\n", 200, 37), 1.1),
                    ((b"C" * 99 + b"\n", 37, 0), 2.0)]:
        clock[0] = t
        port.cur = (item[1], item[1])
        port.items.append(item)
        tee.readline()
    assert link.readouts.since(0) == [pytest.approx(0.1), pytest.approx(0.0)]


def test_r6_e_b3_fails_a_rate_whose_window_lost_values(rig, monkeypatch):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 1.0, (10.0,)
    monkeypatch.setattr(r.state, "lost", lambda marks: 5)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        with pytest.raises(StopAndAsk, match="fell out"):
            steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    assert r.session.results["b3"]["10"]["gate"] == "FAIL"


# --------------------------------------------------------------------------- round 6 follow-up check
def test_r6_b3_fails_a_rate_whose_read_out_window_lost_values(rig, monkeypatch):
    from snr import steps
    from snr.runner import StopAndAsk

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 1.0, (10.0,)
    link.readouts = types.SimpleNamespace(mark=lambda: 0, lost=lambda m: 3, since=lambda m: [])
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        with pytest.raises(StopAndAsk, match="fell out"):
            steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    assert r.session.results["b3"]["10"]["lost_values"] == 3


def test_r6_b1_soak_an_undrained_start_is_noted():
    from snr.config import Settings
    from snr.soak import analyse

    rows = [(t, ln, 500, b, n) for (t, ln, _a, b, n) in _soak_rows(60, 0.02, 0)]     # 3.6 s, never drained
    t_last = rows[-1][0]
    rows += [(t_last + 0.006 * (k + 1), ln, 0, b, n) for k, (_t, ln, _a, b, n) in enumerate(_soak_rows(5, 0.006, 0))]
    a = analyse(rows, Settings())
    assert a["undrained"]["head_s"] > 3 and a["undrained"]["tail_s"] < 0.2
    assert a["undrained"]["over_limit"] == 1 and any("without a drain" in n for n in a["notes"])


def test_r6_a2_no_frame_past_the_window_says_no_telemetry_not_frames_arrived(rig):
    """The port never drains and every frame after the H falls inside the first-batch window: unverified, and the
    message says no telemetry came (not "frames arrived ... could not be placed")."""
    r, link, port0, con = rig
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t")
    lines = _frame_lines(1)
    _read(tee, port, lines, before_after=[(900, 600)] * len(lines))
    assert r.wait_post_h() is False
    assert any("H NOT VERIFIED: no telemetry after the H" in x for x in con.log)
    assert not any("frames arrived after the H" in x for x in con.log)
    assert "note" not in r.post_h_result


# ------------------------------------------------------------------ HOST_REVIEW_6 B: the drain cap's 0.3 s floor
def test_r7_b_the_drain_cap_is_0_3_s_at_the_default_settings():
    from snr.config import Settings
    from snr.telemetry import post_h_drain_cap_s

    assert post_h_drain_cap_s(Settings()) == 0.3                                    # 3 x 0.06 = 0.18: the floor rules
    assert post_h_drain_cap_s(Settings(post_h_first_batch_s=0.15)) == pytest.approx(0.45)


def test_r7_b_a_0_28_s_pre_h_read_out_then_a_drain_ends_clean(rig):
    """N11 (the host's harness): driven pre-H frames read out over ~0.24 s, then the drain, then undriven frames:
    the drain lands inside the 0.3 s cap, the driven frames are placed before it, and the watch ends clean with no
    STILL DRIVEN (a 0.2 s floor judges them past the window: a false-dirty watch, 'CUT POWER' in C1)."""
    r, link, port0, con = rig
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    n_h = port.lines().count("H")
    r.tool_h("t", jogged=["FLHL"])
    r.wait(0.03)
    t_first = time.monotonic()
    while time.monotonic() - t_first < 0.21:         # the drain lands ~0.22-0.24 s after t1: 60 ms inside the cap,
        lines = _frame_lines(1, joint={"FLHL": {"en": 1, "pwm": 80}})       # past a 0.2 s floor (review r7)
        _read(tee, port, lines, before_after=[(900, 600)] * len(lines))
        r.wait(0.02)
    lines = _frame_lines(1, joint={"FLHL": {"en": 1, "pwm": 80}})
    _read(tee, port, lines, before_after=[(900, 600)] * (len(lines) - 1) + [(60, 0)])     # the drain
    drain_after_t1 = time.monotonic() - r.post_h["t1"]
    end = time.monotonic() + 1.3
    while time.monotonic() < end:
        lines = _frame_lines(1)
        _read(tee, port, lines, before_after=[(60, 0)] * len(lines))
        r.wait(0.02)
    assert 0.2 < drain_after_t1 < 0.29, drain_after_t1
    assert r.wait_post_h() is True and r.post_h_result["clean"] is True, r.post_h_result
    assert not any("STILL DRIVEN" in x or "NOT VERIFIED" in x for x in con.log)
    assert port.lines().count("H") - n_h == 3 and "JFLHL 0" not in port.lines()  # the H itself, none re-sent


def test_r7_b_a_never_draining_port_says_still_driven_from_t1_plus_0_3_s(rig):
    """N13: default settings, a port that never drains, FLHL driven from the first line on: STILL DRIVEN not before
    t1 + 0.3 s (the cap) and by about t1 + 0.35 s (a 0.5 s floor fires 0.2 s later)."""
    r, link, port0, con = rig
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t", jogged=["FLHL"])
    fired_at, t1 = None, None
    end = time.monotonic() + 0.75
    while time.monotonic() < end:
        lines = _frame_lines(1, joint={"FLHL": {"en": 1, "pwm": 80}})
        _read(tee, port, lines, before_after=[(900, 600)] * len(lines))
        if t1 is None and r.post_h and r.post_h.get("t1") is not None:
            t1 = r.post_h["t1"]
        r.wait(0.01)
        if t1 is None and r.post_h and r.post_h.get("t1") is not None:
            t1 = r.post_h["t1"]
        if fired_at is None and any("STILL DRIVEN" in x for x in con.log):
            fired_at = time.monotonic()
    assert t1 is not None and fired_at is not None
    assert t1 + 0.29 <= fired_at <= t1 + 0.48, fired_at - t1


@pytest.mark.parametrize("watch,first_batch", [(None, None), (0.5, 0.15)])
def test_r7_b_a_never_drained_undriven_watch_is_unverified_on_every_joint(rig, watch, first_batch):
    """The fix check's F1 probe: a port that never drains, undriven frames for longer than the watch: never clean,
    all 12 joints unverified, with the never-drained note (not 'no telemetry'). (0.5, 0.15): the watch ends before
    the cap (t1 + 0.45 s)."""
    r, link, port0, con = rig
    if watch is not None:
        r.s.post_h_watch_s, r.s.post_h_first_batch_s = watch, first_batch
    port = _ScriptPort()
    tee = _scripted_tee(link, port)
    r.tool_h("t")
    end = time.monotonic() + 1.2
    while time.monotonic() < end:
        lines = _frame_lines(1)
        _read(tee, port, lines, before_after=[(900, 600)] * len(lines))
        r.wait(0.05)
    assert r.wait_post_h() is False
    res = r.post_h_result
    assert res["clean"] is False and res["driven"] == [] and len(res["unverified"]) == 12, res
    assert any("H NOT VERIFIED: frames arrived after the H but could not be placed after it (the reader never "
               "drained" in x for x in con.log), [x for x in con.log if "VERIFIED" in x]
    assert not any("no telemetry after the H" in x for x in con.log)


# ------------------------------------------------------------------ HOST_REVIEW_6 B: B3's clock and per-rate mark
def test_r7_b_b3_read_out_spans_are_perf_counter_not_a_coarse_monotonic(tmp_path, monkeypatch):
    """N37: monotonic floored to 50 ms ticks, perf_counter fine: a ~22 ms read-out reads near 0.022 (a monotonic
    stamp reads 0 or 0.05)."""
    from snr import link as link_mod

    real = time.monotonic
    monkeypatch.setattr(link_mod, "time", types.SimpleNamespace(
        monotonic=lambda: math.floor(real() / 0.05) * 0.05, perf_counter=time.perf_counter, sleep=time.sleep))
    link, port, stop, th = _reader_link(0.00002, tmp_path)           # 6 lines: ~22 ms from the first to the drain
    try:
        port.feed(_frame_lines(2))
        end = real() + 2.0
        while port.in_waiting and real() < end:
            time.sleep(0.005)
        time.sleep(0.05)
    finally:
        stop.set()
        th.join(2)
    ro = link.readout_stats()
    assert ro["n"] == 1 and 0.015 < ro["max"] < 0.048, ro              # a 50 ms-floored stamp: 0 or 0.05


def test_r7_b_b3_each_rate_counts_only_its_own_read_outs(rig, monkeypatch):
    """N39: read-outs reported during each rate's window (3 per 40 service passes at 10 Hz, 1 per 40 at 20 Hz): each
    rate's readout_span_s['n'] is its own count (a mark of 0 gives the second rate both)."""
    from snr import steps

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 1.0, (10.0, 20.0)
    per = {"b3_10": 3, "b3_20": 1}
    sent = {k: 0 for k in per}
    passes = {k: 0 for k in per}
    real_service = r.service

    def service():
        real_service()
        lab = getattr(r.ticker, "label", None)
        if lab in per:
            passes[lab] += 1
            if passes[lab] % 40 == 0:
                for _ in range(per[lab]):
                    pc = time.perf_counter()
                    link._on_backlog(time.monotonic(), 300, pc)
                    link._on_backlog(time.monotonic(), 0, pc + 0.02)
                    sent[lab] += 1
    monkeypatch.setattr(r, "service", service)
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    assert sent["b3_10"] > 0 and sent["b3_20"] > 0 and sent["b3_10"] != sent["b3_20"]
    for hz, lab in (("10", "b3_10"), ("20", "b3_20")):
        ro = r.session.results["b3"][hz]["readout_span_s"]
        assert ro["n"] == sent[lab], (hz, ro, sent)


# ------------------------------------------------------------------ HOST_REVIEW_6 B: the soak's implied values
def _readout_rows(n_readouts, span, every, *, lines=18, line_dt=None):
    """``n_readouts`` read-outs ``every`` s apart, each ``lines`` lines over ``span`` s (or ``line_dt`` apart), the
    backlog reading 0 after the last line of each."""
    rows, t = [], 0.0
    ln = [_line(role, BOARD_JOINTS[role]) for _ in range(lines // 3) for role in BOARD_JOINTS]
    for _ in range(n_readouts):
        for k, x in enumerate(ln):
            dt = line_dt * k if line_dt is not None else span * k / (len(ln) - 1)
            rows.append((t + dt, x, (len(ln) - 1 - k) * 300, 9999, len(x) + 2))
        t += every
    return rows


def test_r7_b_soak_batched_comes_from_the_drains_not_the_5_ms_join():
    """N35: every line 6 ms after the last (the 5 ms join splits each one: join gap p50 0.006), the port draining
    every 0.2 s (33 lines): batched True from the drain intervals."""
    from snr.config import Settings
    from snr.soak import analyse

    rows = _readout_rows(30, None, 0.2, lines=33, line_dt=0.006)
    a = analyse(rows, Settings())
    assert a["gaps_s"]["p50"] < 0.03                                  # the join alone would say not batched
    assert a["drain_interval_s"]["p50"] == pytest.approx(0.2, abs=0.01)
    assert a["implied"]["batched"] is True and a["implied"]["batched_from"] == "drain intervals p50"


def test_r7_b_soak_implied_first_batch_is_never_below_0_03():
    """N33: read-outs of 5 ms: 1.5 x 0.005 + 0.015 = 0.0225, floored at the settable 0.03."""
    from snr.config import Settings
    from snr.soak import analyse

    a = analyse(_readout_rows(100, 0.005, 0.3), Settings())
    assert a["readout_span_s"]["p99"] == pytest.approx(0.005)
    assert a["implied"]["post_h_first_batch_s"] == 0.03


def test_r7_b_soak_an_implied_first_batch_above_0_15_is_noted():
    """N34: read-outs of 0.123 s imply ~0.2; with post_h_first_batch_s 0.15 the p99 note stays silent, so the
    out-of-range note alone shows it."""
    from snr.config import Settings
    from snr.soak import analyse

    a = analyse(_readout_rows(100, 0.1233, 0.5), Settings(post_h_first_batch_s=0.15))
    assert a["implied"]["post_h_first_batch_s"] == pytest.approx(0.2, abs=0.002)
    assert not any("is above post_h_first_batch_s" in n for n in a["notes"])
    assert any("outside the settable 0.03-0.15" in n for n in a["notes"]), a["notes"]


def test_r7_b_the_soak_readers_joiner_drops_an_aged_head(tmp_path, monkeypatch):
    """N57: the soak's reader: a fragment, nothing for 1.2 s, then the boot banner: the banner row is clean and one
    partial was dropped (with no age limit the banner would be glued to the fragment)."""
    from snr import soak as soak_mod
    from snr.config import Settings

    class Ser:
        in_waiting = 0

        def __init__(self):
            self.t0 = time.monotonic()
            self.step = 0

        def readline(self):
            if self.step == 0:
                self.step = 1
                return b"FRONT; FLHL 0.5"
            if self.step == 1 and time.monotonic() - self.t0 > 1.2:
                self.step = 2
                return b"Krabby Ready Rev3. FLHY\n"
            time.sleep(0.01)
            return b""

        def write(self, d):
            raise AssertionError("never writes")

        def close(self):
            pass

    class T:
        def open(self, *, baud):
            return Ser()
    got = {}

    def capture(rx, settings=None, svc=None):
        got["rx"] = list(rx)
        return {"lines": len(rx), "notes": []}
    monkeypatch.setattr(soak_mod, "analyse", capture)
    res = soak_mod.soak(T(), baud=250000, seconds=1.5, out_dir=tmp_path, settings=Settings(), say=lambda *_: None)
    assert [row[1] for row in got["rx"]] == ["Krabby Ready Rev3. FLHY"] and res["partials_dropped"] == 1


# ------------------------------------------------------------------ HOST_REVIEW_6 B (optional): N72, N53
def test_r7_b_gap_hist_keeps_the_16_largest():
    from snr.telemetry import GapHist

    h = GapHist()
    vals = [0.001 * (k + 1) for k in range(20)]
    for v in reversed(vals):
        h.add(v)
    top = h.stats(top=True)["top"]
    assert len(top) == 16 and top == [round(v, 4) for v in sorted(vals, reverse=True)[:16]]


def test_r7_b_line_joiner_holds_a_4096_byte_partial_and_drops_4097():
    from snr.telemetry import LineJoiner

    j = LineJoiner(1.0, 4096)
    head = b"FRONT; " + b"x" * (4096 - 7)
    assert len(head) == 4096 and j.feed(head, 0.0) is None and j.dropped == 0
    assert j.feed(b"y\n", 0.1) == head + b"y\n"
    j2 = LineJoiner(1.0, 4096)
    assert j2.feed(head + b"x", 0.0) is None and j2.dropped == 1 and j2.discard
    assert j2.feed(b"tail\n", 0.1) is None and j2.feed(b"RIGHT; x\n", 0.2) == b"RIGHT; x\n"


# ------------------------------------------------------------------ HOST_REVIEW_6 C: c1_runs, legacy gate, B3 marks
def test_r7_c_c1_runs_keep_no_samples_or_replaced_and_the_samples_stay_once(rig, monkeypatch, tmp_path):
    """S6-4: an adopted re-run: c1_runs' copies hold the pushes without samples and no replaced; the adopted result
    keeps its samples, and its replaced result the old run's."""
    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 20.0)]}) is None
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: [(True, 22.0)]}) is None
    r.session.path = str(tmp_path / "session.json")
    r.session.save()
    assert r.session.flush()
    with open(r.session.path, encoding="utf-8") as fh:
        saved = json.load(fh)["results"]
    runs = saved["c1_runs"]["FL"]
    assert len(runs) == 2 and all("replaced" not in run for run in runs)
    assert all("samples" not in p for run in runs for p in run["pushes"])
    assert [p["scale_kg"] for p in runs[1]["pushes"] if p["pwm"] == 128] == [22.0]
    adopted = saved["c1"]["FL"]
    assert all(len(p["samples"]) == 30 for p in adopted["pushes"])
    assert all(len(p["samples"]) == 30 for p in adopted["replaced"]["pushes"])
    assert "breakaway" in runs[1] and runs[1]["scale_behaviour"] == "live"


def test_r7_c_c1_runs_written_as_the_run_stands_when_it_stops(rig, monkeypatch):
    r, link, port, con = rig
    ok = [(True, 15.0)]
    assert _c1_run(r, con, monkeypatch, "FL", {80: ok, 100: ok, 128: "stop"}) is not None
    run = r.session.results["c1_runs"]["FL"][0]
    assert [p["pwm"] for p in run["pushes"]] == [80, 100] and "samples" not in run["pushes"][0]
    # the first push stops: no save() since the scale prompts; the finally writes them into the run (review r7)
    assert _c1_run(r, con, monkeypatch, "FR", {80: "stop"}) is not None
    run = r.session.results["c1_runs"]["FR"][0]
    assert run["pushes"] == [] and run["scale_behaviour"] == "live" and run["scale_before_kg"] == 0.0


def test_r7_c_a_legacy_first_run_with_only_invalid_128_shuts_the_gate():
    """S6-5 (the host's case): a pre-round-6 session.json, FR's first run tried 128 three times, never valid; FL has
    20 kg; no mark, no rerun key, no c1_runs."""
    from snr import steps

    def sess(results):
        return types.SimpleNamespace(session=types.SimpleNamespace(results=results))
    fr = {"pushes": [{"pwm": 80, "valid": True, "scale_kg": 15.0}] +
          [{"pwm": 128, "valid": False, "scale_kg": 31.0, "attempt": k} for k in (1, 2, 3)]}
    fl = {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}
    assert steps.c1_force_at(sess({"c1": {"FL": fl, "FR": fr}}), 128) is None
    assert steps.c1_force_at(sess({"c1": {"FL": fl, "FR": fr}}), 80) == 15.0
    assert steps.c1_force_at(sess({"c1": {"FL": fl}}), 128) == 20.0


def test_r7_c_c1_runs_evidence_shuts_the_gate_without_the_mark():
    """S6-5: c1_runs alone (the mark lost): a leg whose latest try at 128 is invalid shuts it; a later valid one on
    that leg reopens it."""
    from snr import steps

    fl = {"pushes": [{"pwm": 128, "valid": True, "scale_kg": 20.0}]}
    runs = {"FL": [fl, {"pushes": [{"pwm": 128, "valid": False, "scale_kg": 31.0}]}]}
    r = types.SimpleNamespace(session=types.SimpleNamespace(results={"c1": {"FL": fl}, "c1_runs": runs}))
    assert steps.c1_force_at(r, 128) is None
    runs["FL"].append({"pushes": [{"pwm": 128, "valid": False, "scale_kg": 30.0},
                                  {"pwm": 128, "valid": True, "scale_kg": 21.0}]})
    r.session.results["c1"]["FL"] = runs["FL"][-1]
    assert steps.c1_force_at(r, 128) == 21.0


def test_r7_c_b3_a_read_out_during_the_arm_prompt_is_not_in_the_rate(rig, monkeypatch):
    """S6-6: the marks are taken after the arm: a read-out reported while the arm prompt is open is not counted."""
    from snr import steps

    r, link, port, con = rig
    r.s.b3_seconds, r.s.b3_rates_hz = 0.5, (10.0,)
    real_arm = r.arm

    def arm(**kw):
        pc = time.perf_counter()
        link._on_backlog(time.monotonic(), 300, pc)
        link._on_backlog(time.monotonic(), 0, pc + 0.02)
        return real_arm(**kw)
    monkeypatch.setattr(r, "arm", arm)
    link.armed = False
    stop = threading.Event()
    th = _batched_feeder(link, stop, gap=0.3, n=6)
    answers(con, [("Re-arm", "y")])
    try:
        steps.b3(r, ())
    finally:
        stop.set()
        th.join()
    assert link.readout_stats()["n"] == 1
    assert r.session.results["b3"]["10"]["readout_span_s"]["n"] == 0
