"""Unit tests for firmware.gui.stm_adapter (mocked CAN SDK)."""

from __future__ import annotations

import threading
from unittest import mock

import pytest

from firmware.gui.stm_adapter import (
    KrabbyStmGuiAdapter,
    _GUI_JOINT_MAP,
    _duty_from_pwm,
    describe_calibration,
)
from firmware.krabby_mcu import KrabbyMCUSDK
from firmware.stm.mcu_can import (
    CalibrationOutcome,
    CalibrationReport,
    KrabbyMCUCANSDK,
)
from tests.unit.firmware.stm.stm_sdk_virtual_peer import (
    create_stm_sdk_virtual_peer,
    wait_with_peer,
)


# The Tk-dependent tests below skip when tkinter is missing (firmware.gui.app and
# firmware.gui.__main__ import it at module level); everything else tests the adapter alone.


def test_cli_help_lists_stm_and_virtual_flags() -> None:
    pytest.importorskip("tkinter")
    from firmware.gui.__main__ import build_parser

    parser = build_parser()
    for action in parser._actions:
        opts = action.option_strings
        if "--stm" in opts:
            break
    else:
        raise AssertionError("--stm not in argparse")
    for action in parser._actions:
        opts = action.option_strings
        if "--virtual" in opts:
            break
    else:
        raise AssertionError("--virtual not in argparse")


def test_cli_virtual_requires_stm() -> None:
    pytest.importorskip("tkinter")
    from firmware.gui.__main__ import parse_gui_args

    with pytest.raises(SystemExit):
        parse_gui_args(["--virtual"])


def test_app_stm_mode_uses_adapter() -> None:
    pytest.importorskip("tkinter")
    from firmware.gui.app import create_mcu_sdk

    mcu = create_mcu_sdk(stm=True, virtual=True)
    assert isinstance(mcu, KrabbyStmGuiAdapter)


def test_default_create_mcu_sdk_uses_mega_serial() -> None:
    pytest.importorskip("tkinter")
    from firmware.gui.app import create_mcu_sdk

    mcu = create_mcu_sdk(stm=False)
    assert isinstance(mcu, KrabbyMCUSDK)


def test_gui_adapter_virtual_can_jog_and_joint_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peer = create_stm_sdk_virtual_peer()
    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd",
        lambda _channel, **_kw: peer.host_bus,
    )
    adapter = KrabbyStmGuiAdapter(virtual=True)
    adapter.connect()
    try:
        pwm = 200
        expected_duty = pwm / 255.0
        adapter.send_command_jog("FLHY", pwm)
        wait_with_peer(
            lambda: abs(peer.leg_duty(1, 0) - expected_duty) < 0.05,
            peer,
        )

        def flhy_telemetry_ready() -> bool:
            jt = adapter.joints.get("FLHY")
            return jt is not None and "J1_POT" in (adapter._sdk.telemetry.get(1) or {})  # noqa: SLF001

        wait_with_peer(flhy_telemetry_ready, peer)
        jt = adapter.joints["FLHY"]
        assert jt is not None
        assert jt.pot >= 0
        assert jt.saf is not None
    finally:
        adapter.close()
        peer.close()


def _connected_adapter() -> tuple[KrabbyStmGuiAdapter, KrabbyMCUCANSDK, mock.Mock]:
    sdk = KrabbyMCUCANSDK(virtual=True)
    bus = mock.Mock()
    sdk._buses = [bus]  # noqa: SLF001
    return KrabbyStmGuiAdapter(sdk=sdk, virtual=True), sdk, bus


def test_keepalive_resends_the_current_jog_until_release() -> None:
    adapter, sdk, bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)
    with mock.patch.object(sdk, "resend_duties", wraps=sdk.resend_duties) as resend:
        for _ in range(5):
            adapter.keepalive()
    assert resend.call_count == 5
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0][1] == pytest.approx(200 / 255.0)  # still driving
    adapter.send_command_jog("FLHL", 0)  # release
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0] == [0.0, 0.0, 0.0]
    adapter.keepalive()  # the stream carries the zero


def test_keepalive_transmits_the_cached_grid_on_the_bus() -> None:
    from firmware.stm import codec, ids

    adapter, sdk, bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 128)
    bus.reset_mock()
    with mock.patch("firmware.stm.can_transport.send_fd_frame") as send:
        adapter.keepalive()
    assert send.call_count == 1
    frame_id, data = send.call_args.args[1:3]
    assert frame_id == ids.set_duty_can_id()
    decoded = codec.load_database().get_message_by_name("SET_DUTY").decode(bytes(data))
    assert decoded["L1_J2"] == pytest.approx(128 / 255.0, abs=0.01)


def test_keepalive_failure_is_recorded_once_and_clears_on_recovery() -> None:
    adapter, sdk, _bus = _connected_adapter()
    boom = OSError("bus off")
    with mock.patch.object(sdk, "resend_duties", side_effect=boom):
        adapter.keepalive()
        adapter.keepalive()
        assert adapter.last_error is boom
    adapter.keepalive()
    assert adapter.last_error is None


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def jog_clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr("firmware.gui.stm_adapter._monotonic", clock)
    return clock


def test_jog_dead_man_zeroes_a_jog_held_past_the_max_and_logs_once(jog_clock, caplog) -> None:
    from firmware.gui.stm_adapter import MAX_JOG_S

    adapter, sdk, _bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)
    adapter.send_command_jog("FLKL", -200)
    jog_clock.t += MAX_JOG_S - 0.5
    adapter.keepalive()
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0][1] != 0.0 and sdk._duty[0][2] != 0.0  # still held
    jog_clock.t += 1.0  # past the max
    with caplog.at_level("WARNING", logger="KrabbyStmGuiAdapter"):
        adapter.keepalive()
        adapter.keepalive()
        adapter.keepalive()
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0] == [0.0, 0.0, 0.0]
    assert sum("held longer than" in r.message for r in caplog.records) == 2  # one per joint
    assert adapter.last_cmd["FLHL"] == 0.0


def test_jog_dead_man_is_per_joint_and_a_release_or_new_press_resets_it(jog_clock) -> None:
    from firmware.gui.stm_adapter import MAX_JOG_S

    adapter, sdk, _bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)
    jog_clock.t += MAX_JOG_S - 1.0
    adapter.send_command_jog("FLKL", 200)  # a later jog on another joint
    adapter.send_command_jog("FLHL", 0)  # released in time
    adapter.send_command_jog("FLHL", 200)  # pressed again: the clock restarts
    jog_clock.t += 2.0  # FLHL held 2 s, FLKL 3 s
    adapter.keepalive()
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0][1] != 0.0 and sdk._duty[0][2] != 0.0
    jog_clock.t += MAX_JOG_S  # both now over
    adapter.keepalive()
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0] == [0.0, 0.0, 0.0]


def test_jog_dead_man_needs_no_timer_for_an_idle_adapter(jog_clock) -> None:
    from firmware.gui.stm_adapter import MAX_JOG_S

    adapter, sdk, _bus = _connected_adapter()
    jog_clock.t += 10 * MAX_JOG_S
    with mock.patch.object(sdk, "resend_duties") as resend:
        adapter.keepalive()
    resend.assert_called_once()


def test_stop_all_jogs_zeroes_every_leg_and_the_keepalive_streams_zeros(jog_clock) -> None:
    adapter, sdk, _bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)
    adapter.send_command_jog("MRKL", -200)  # another leg
    adapter.stop_all_jogs()
    with sdk._lock:  # noqa: SLF001
        assert all(row == [0.0, 0.0, 0.0] for row in sdk._duty)
    assert adapter.last_cmd["FLHL"] == 0.0 and adapter.last_cmd["MRKL"] == 0.0
    assert adapter._jog_since == {}  # noqa: SLF001
    with mock.patch("firmware.stm.can_transport.send_fd_frame") as send:
        adapter.keepalive()
    assert bytes(send.call_args.args[2]) == bytes(36)


def test_close_sends_a_final_zero_then_closes() -> None:
    adapter, sdk, _bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)
    order: list[str] = []
    with mock.patch.object(sdk, "set_duties", side_effect=lambda d: order.append(f"zero {set(d)}")):
        with mock.patch.object(sdk, "close", side_effect=lambda: order.append("close")):
            adapter.close()
    assert order == ["zero {0.0}", "close"]


class _CalibratingSdk:
    """Stands in for the SDK: ``calibrate`` blocks until the test releases it."""

    def __init__(self, outcome=None, error=None) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls: list[tuple] = []
        self.resends = 0
        self.holds: list = []
        self.outcome = outcome
        self.error = error

    def calibrate(self, leg_id, joint_id, **kw):
        self.calls.append((leg_id, joint_id))
        self.started.set()
        assert self.release.wait(5.0)
        if self.error is not None:
            raise self.error
        return self.outcome

    def resend_duties(self) -> None:
        self.resends += 1

    def set_duties(self, duties) -> None:
        self.holds.append(list(duties))


def _report_outcome(result: int, span: int = 640) -> CalibrationOutcome:
    return CalibrationOutcome("report", report=CalibrationReport(1, 2, result, span))


def test_calibrate_runs_sdk_calibrate_on_a_worker_and_pauses_the_resend() -> None:
    sdk = _CalibratingSdk(outcome=_report_outcome(0))
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)  # type: ignore[arg-type]
    done: list[tuple] = []
    finished = threading.Event()

    def on_done(outcome, error) -> None:
        done.append((outcome, error, adapter.calibrating))
        finished.set()

    thread = adapter.start_calibration("FLHL", on_done)
    assert sdk.started.wait(5.0)
    assert thread is not threading.current_thread()  # not the caller's (GUI) thread
    assert sdk.calls == [(1, 2)]
    assert adapter.calibrating
    assert sdk.holds == [[0.0] * 18]  # every duty zeroed before the SDK takes over
    adapter.keepalive()
    adapter.keepalive()
    assert sdk.resends == 0  # the GUI's resend does not fight the SDK's own keep-alives
    adapter.send_command_jog("FLKL", 200)  # a jog during calibration is dropped
    assert sdk.holds == [[0.0] * 18]
    sdk.release.set()
    assert finished.wait(5.0)
    thread.join(5.0)
    outcome, error, still_calibrating = done[0]
    assert error is None and outcome.report.ok
    assert still_calibrating is False  # the resend is back on before on_done runs
    adapter.keepalive()
    assert sdk.resends == 1


def test_calibrate_allows_joint_one_and_flags_it_for_a_confirm() -> None:
    sdk = _CalibratingSdk(outcome=_report_outcome(0))
    sdk.release.set()
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)  # type: ignore[arg-type]
    assert adapter.is_yaw_joint("FLHY") and adapter.is_yaw_joint("MRHY")
    assert not adapter.is_yaw_joint("FLHL") and not adapter.is_yaw_joint("FLKL")
    done = threading.Event()
    adapter.start_calibration("FLHY", lambda o, e: done.set()).join(5.0)
    assert done.is_set()
    assert sdk.calls == [(1, 1)]


def test_calibrate_reports_an_sdk_error_and_resumes_the_resend() -> None:
    sdk = _CalibratingSdk(error=RuntimeError("not connected"))
    sdk.release.set()
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)  # type: ignore[arg-type]
    done: list[tuple] = []
    adapter.start_calibration("FLHL", lambda o, e: done.append((o, e))).join(5.0)
    assert done[0][0] is None and isinstance(done[0][1], RuntimeError)
    assert not adapter.calibrating
    adapter.keepalive()
    assert sdk.resends == 1


def test_calibrate_refuses_a_second_run_and_unknown_joints() -> None:
    sdk = _CalibratingSdk(outcome=_report_outcome(0))
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown joint"):
        adapter.start_calibration("NOPE", lambda o, e: None)
    thread = adapter.start_calibration("FLHL", lambda o, e: None)
    assert sdk.started.wait(5.0)
    with pytest.raises(RuntimeError, match="already running"):
        adapter.start_calibration("FLKL", lambda o, e: None)
    sdk.release.set()
    thread.join(5.0)
    assert not adapter.calibrating


def test_calibrate_through_the_real_sdk_streams_zeros_not_the_gui_resend(monkeypatch) -> None:
    """End to end on a scripted bus: sdk.calibrate sends zero SET_DUTYs then CALIBRATE, and
    the GUI's keepalive adds nothing while it runs."""
    from firmware.stm import ids

    adapter, sdk, bus = _connected_adapter()
    adapter.send_command_jog("FLHL", 200)  # nonzero duty cached before the calibration
    sent: list = []
    monkeypatch.setattr(
        "firmware.stm.can_transport.send_fd_frame",
        lambda _bus, frame_id, data: sent.append((frame_id, bytes(data))),
    )
    real_calibrate = sdk.calibrate

    def calibrate(leg_id, joint_id, **kw):
        return real_calibrate(leg_id, joint_id, start_timeout_s=0.1, **kw)

    monkeypatch.setattr(sdk, "calibrate", calibrate)
    done = threading.Event()
    result: list = []
    thread = adapter.start_calibration("FLHL", lambda o, e: (result.append((o, e)), done.set()))
    adapter.keepalive()  # GUI thread tick while the worker runs: must be a no-op
    assert done.wait(5.0)
    thread.join(5.0)
    duty_frames = [d for f, d in sent if f == ids.set_duty_can_id()]
    assert duty_frames and all(d == bytes(len(d)) for d in duty_frames)  # zeros only
    assert result[0][0].state == "not_started"  # no board answered


@pytest.mark.parametrize(
    ("outcome", "needle"),
    [
        (_report_outcome(0), "OK"),
        (_report_outcome(7), "BUSY_ARMED"),
        (_report_outcome(4), "HARDWARE"),
        (_report_outcome(2), "RANGE_MODE"),
        (CalibrationOutcome("ended"), "ended"),
        (CalibrationOutcome("not_started"), "not_started"),
        (CalibrationOutcome("timeout"), "timeout"),
    ],
)
def test_describe_calibration_names_every_outcome(outcome, needle) -> None:
    text = describe_calibration("FLHL", outcome)
    assert text.startswith("FLHL: " + needle)
    if outcome.state == "report":
        assert "span 640" in text


def test_adapter_maps_flhy_to_leg_one_joint_one() -> None:
    assert _GUI_JOINT_MAP["FLHY"] == (1, 1)


def test_adapter_duty_from_pwm() -> None:
    assert _duty_from_pwm(255) == pytest.approx(1.0)
    assert _duty_from_pwm(128) == pytest.approx(128 / 255.0)


def test_jog_sends_set_duty_for_named_joint() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [mock.Mock()]  # noqa: SLF001
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    adapter.send_command_jog("FLHY", 128)
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0][0] == pytest.approx(128 / 255.0)
        assert sdk._duty[0][1] == pytest.approx(0.0)


def test_jog_preserves_other_joint_duty_on_same_leg() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [mock.Mock()]  # noqa: SLF001
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    sdk.set_duty(1, 0.5, 0.0, 0.0)
    adapter.send_command_jog("FLHL", 128)
    with sdk._lock:  # noqa: SLF001
        assert sdk._duty[0][0] == pytest.approx(0.5)
        assert sdk._duty[0][1] == pytest.approx(128 / 255.0)


def test_hold_zeros_all_duties() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [mock.Mock()]  # noqa: SLF001
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    sdk.set_duty(1, 0.5, -0.25, 0.1)
    sdk.set_duty(2, 0.3, 0.0, 0.0)
    adapter.send_command_joints_hold()
    with sdk._lock:  # noqa: SLF001
        for row in sdk._duty:
            assert row == [0.0, 0.0, 0.0]


def test_read_version_formats_board_info_ver_line() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    sdk._connected = True  # noqa: SLF001
    with sdk._lock:  # noqa: SLF001
        sdk._board_info[1] = {"major": 1, "minor": 2, "patch": 3, "commit": 99}
        sdk._board_info[2] = {"major": 1, "minor": 2, "patch": 3, "commit": 100}
    line = adapter.read_version(timeout=0.05)
    assert line == "VER 1.2.3|1.2.3|-|-|-|- -|-|-|-|-|- 99|100|-|-|-|-"


def test_read_version_returns_none_when_not_connected() -> None:
    adapter = KrabbyStmGuiAdapter(sdk=KrabbyMCUCANSDK(virtual=True), virtual=True)
    assert adapter.read_version() is None


def test_read_version_returns_none_on_timeout() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    sdk._connected = True  # noqa: SLF001
    assert adapter.read_version(timeout=0.05) is None


def test_joints_map_builds_joint_telemetry_from_can_fields() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    adapter = KrabbyStmGuiAdapter(sdk=sdk, virtual=True)
    with sdk._lock:  # noqa: SLF001
        sdk._telemetry[1] = {
            "J1_POT": 100,
            "J1_HALL": 42,
            "J1_DUTY": 0.5,
            "J1_POSITION": 0.12,
        }
    jt = adapter.joints["FLHY"]
    assert jt is not None
    assert jt.pot == 100
    assert jt.saf == 42
    assert jt.current == 0
    assert jt.pos == pytest.approx(0.12)
    assert jt.pwm == (128, 0)
    assert adapter.last_feedback_ts is not None