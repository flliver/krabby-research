"""krabby-firmware-stm CLI and codec helpers."""

from __future__ import annotations

import os
import time
from unittest import mock

import pytest

import argparse

from firmware.stm import codec, ids, mcu_can
from firmware.stm.cli import _build_parser, main
from firmware.stm import cli_stm
from firmware.stm.mcu_can import (
    CalibrationOutcome,
    CalibrationReport,
    ConfigReply,
    ConfigTimeoutError,
    KrabbyMCUCANSDK,
)


def test_cli_duty_parses() -> None:
    parser = _build_parser()
    args = parser.parse_args(["--virtual", "duty", "1", "0.5", "0.0", "0.0"])
    assert args.virtual is True
    assert args.command == "duty"
    assert args.leg_id == 1
    assert args.y == pytest.approx(0.5)


def _boom(_args):
    raise AssertionError("the CLI must refuse before it opens any bus")


def test_cli_calibrate_joint_one_needs_yaw_ok(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli_stm, "_sdk_from_args", _boom)
    args = argparse.Namespace(virtual=True, leg_id=1, joint=1, yaw_ok=False, timeout=30.0)
    assert cli_stm.cmd_calibrate(args) == 2
    assert "--yaw-ok" in capsys.readouterr().err


@pytest.mark.parametrize("joint", [0, 4])
def test_cli_calibrate_rejects_joints_outside_one_to_three(monkeypatch, joint) -> None:
    monkeypatch.setattr(cli_stm, "_sdk_from_args", _boom)
    args = argparse.Namespace(virtual=True, leg_id=1, joint=joint, yaw_ok=True, timeout=30.0)
    assert cli_stm.cmd_calibrate(args) == 2


def test_cli_calibrate_parses_yaw_ok_and_timeout() -> None:
    args = _build_parser().parse_args(["calibrate", "1", "1", "--yaw-ok", "--timeout", "12"])
    assert (args.joint, args.yaw_ok, args.timeout) == (1, True, 12.0)
    args = _build_parser().parse_args(["calibrate", "1", "3"])
    assert (args.yaw_ok, args.timeout) == (False, 30.0)


def test_encode_calibrate_frame_id() -> None:
    frame_id, data = codec.encode_calibrate(1, 2)
    assert frame_id == ids.calibrate_can_id(1)
    assert len(data) == 1
    assert data[0] == 2


def test_send_calibration_targets_leg_bus(monkeypatch) -> None:
    sent: list[tuple[str, int, bytes]] = []

    class FakeBus:
        def __init__(self, channel: str) -> None:
            self.channel = channel

        def shutdown(self) -> None:
            pass

        def send(self, msg) -> None:
            pass

    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd",
        lambda channel, **_kw: FakeBus(channel),
    )
    monkeypatch.setattr(
        "firmware.stm.can_transport.send_fd_frame",
        lambda bus, fid, data: sent.append((bus.channel, fid, data)),
    )
    monkeypatch.setattr("can.Notifier", lambda _bus, _listeners: mock.Mock(stop=mock.Mock()))

    sdk = KrabbyMCUCANSDK(virtual=False, interfaces=("can0", "can1"))
    sdk.connect()
    sdk.send_calibration(2, 3)
    sdk.close()
    assert len(sent) == 1
    channel, frame_id, _payload = sent[0]
    assert channel == ids.leg_bus(2)
    assert frame_id == ids.calibrate_can_id(2)


def _fake_bus_env(monkeypatch):
    captured: list[object] = []
    opened: list[str] = []

    class FakeBus:
        def __init__(self, channel: str) -> None:
            self.channel = channel
            opened.append(channel)

        def shutdown(self) -> None:
            pass

        def send(self, msg: object) -> None:
            captured.append(msg)

    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd",
        lambda channel, **_kw: FakeBus(channel),
    )
    monkeypatch.setattr("can.Notifier", lambda _bus, _listeners: mock.Mock(stop=mock.Mock()))
    return captured, opened


def _duty_args(**overrides) -> argparse.Namespace:
    values = dict(
        virtual=True, leg_id=1, y=0.5, h=0.0, k=0.0, duration=None, no_final_zero=False, once=False
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_cmd_duty_once_sends_one_fd_frame(monkeypatch) -> None:
    monkeypatch.delenv("KRABBY_CAN_BRS", raising=False)
    captured, opened = _fake_bus_env(monkeypatch)
    assert cli_stm.cmd_duty(_duty_args(once=True)) == 0
    assert opened == ["vcan0"]
    assert len(captured) == 1
    msg = captured[0]
    assert msg.arbitration_id == ids.set_duty_can_id()
    assert msg.is_fd is True
    assert msg.bitrate_switch is True
    assert msg.is_extended_id is False
    assert len(msg.data) == 36
    assert msg.data == (500).to_bytes(2, "little", signed=True) + b"\x00" * 34


def test_no_brs_flag_sends_frames_without_the_data_phase(monkeypatch) -> None:
    """--no-brs (before the subcommand) = KRABBY_CAN_BRS=0 for this process (Orin mttcan)."""
    monkeypatch.setenv("KRABBY_CAN_BRS", "1")  # registers the var so teardown restores it
    captured, _opened = _fake_bus_env(monkeypatch)
    assert main(["--no-brs", "--virtual", "duty", "1", "0.5", "0", "0", "--once"]) == 0
    assert os.environ["KRABBY_CAN_BRS"] == "0"
    (msg,) = captured
    assert msg.bitrate_switch is False
    assert msg.is_fd is True
    assert msg.is_extended_id is False


def test_no_brs_flag_parses_before_the_subcommand() -> None:
    assert _build_parser().parse_args(["--no-brs", "status", "1"]).no_brs is True
    assert _build_parser().parse_args(["status", "1"]).no_brs is False


def test_cmd_duty_streams_at_50_hz_and_closes_with_zero(monkeypatch) -> None:
    captured, _opened = _fake_bus_env(monkeypatch)
    clock = {"t": 0.0}
    monkeypatch.setattr(mcu_can, "_monotonic", lambda: clock["t"])
    monkeypatch.setattr(mcu_can, "_sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    assert cli_stm.cmd_duty(_duty_args(duration=0.1)) == 0
    assert len(captured) == 6  # 5 frames in 0.1 s at 50 Hz, then the closing zero
    assert all(m.is_fd and len(m.data) == 36 for m in captured)
    assert all(m.data == captured[0].data for m in captured[:5])
    assert captured[0].data == (500).to_bytes(2, "little", signed=True) + b"\x00" * 34
    assert captured[5].data == bytes(36)


def test_cmd_duty_no_final_zero_ends_on_a_duty_frame(monkeypatch, capsys) -> None:
    captured, _opened = _fake_bus_env(monkeypatch)
    clock = {"t": 0.0}
    monkeypatch.setattr(mcu_can, "_monotonic", lambda: clock["t"])
    monkeypatch.setattr(mcu_can, "_sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    assert cli_stm.cmd_duty(_duty_args(duration=0.1, no_final_zero=True)) == 0
    assert len(captured) == 5
    assert all(m.data != bytes(36) for m in captured)
    assert "without a closing zero" in capsys.readouterr().err


def test_cmd_duty_ctrl_c_stops_cleanly_with_closing_zero(monkeypatch) -> None:
    captured, _opened = _fake_bus_env(monkeypatch)
    sleeps = {"n": 0}

    def sleep(_s: float) -> None:
        sleeps["n"] += 1
        if sleeps["n"] == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(mcu_can, "_sleep", sleep)
    monkeypatch.setattr(mcu_can, "_monotonic", lambda: 0.0)
    assert cli_stm.cmd_duty(_duty_args()) == 0
    assert captured[-1].data == bytes(36)
    assert all(m.data != bytes(36) for m in captured[:-1])


def test_cli_duty_flag_defaults_and_parsing() -> None:
    args = _build_parser().parse_args(["--virtual", "duty", "1", "1.0", "0", "0"])
    assert (args.once, args.duration, args.no_final_zero) == (False, None, False)
    args = _build_parser().parse_args(
        ["duty", "2", "0", "0", "0.5", "--duration", "1.5", "--no-final-zero"]
    )
    assert (args.duration, args.no_final_zero) == (1.5, True)


def test_cli_duty_help_documents_streaming(capsys) -> None:
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["duty", "--help"])
    text = capsys.readouterr().out
    assert "50 Hz" in text and "--no-final-zero" in text and "--duration" in text and "--once" in text


@pytest.mark.parametrize(
    "extra",
    [["--once", "--duration", "1"], ["--once", "--no-final-zero"], ["--duration", "0"]],
)
def test_cli_duty_rejects_conflicting_flags(extra, monkeypatch) -> None:
    monkeypatch.setattr(cli_stm, "_sdk_from_args", _boom)
    assert main(["--virtual", "duty", "1", "0.5", "0", "0", *extra]) == 2


class _FakeSDK:
    """Stands in for KrabbyMCUCANSDK in handler tests; records calls, plays scripted results."""

    instance: "_FakeSDK"

    def __init__(self, **_kw) -> None:
        type(self).instance = self
        self.calls: list[tuple] = []
        self.closed = False
        self.reply = ConfigReply(1, 1, 0, 1, 0, 25)
        self.error: Exception | None = None
        self.outcome = CalibrationOutcome("report", CalibrationReport(1, 3, 0, 781))
        self.status: dict = {leg: {} for leg in ids.LEG_IDS}
        self.calibration_reports: list = []
        self.telemetry: dict = {leg: {} for leg in ids.LEG_IDS}
        self.board_info: dict = {leg: {} for leg in ids.LEG_IDS}
        self.clear = {"get": ConfigReply(1, 1, 0, 1, 0, 25), "set": ConfigReply(2, 2, 0, 1, 0, 25),
                      "before": {"FAULT_LATCHED": 1}, "after": {"FAULT_LATCHED": 0}}

    def connect(self) -> None:
        self.calls.append(("connect",))

    def close(self) -> None:
        self.closed = True

    def _config(self, name: str, *args, **kw):
        self.calls.append((name, *args, kw))
        if self.error is not None:
            raise self.error
        return self.reply

    def config_get(self, *a, **kw):
        return self._config("get", *a, **kw)

    def config_set(self, *a, **kw):
        return self._config("set", *a, **kw)

    def config_save(self, *a, **kw):
        return self._config("save", *a, **kw)

    def config_load(self, *a, **kw):
        return self._config("load", *a, **kw)

    def config_defaults(self, *a, **kw):
        return self._config("defaults", *a, **kw)

    def calibrate(self, *a, **kw):
        self.calls.append(("calibrate", *a, kw))
        return self.outcome

    def wait_status(self, leg_id, **kw):
        self.calls.append(("wait_status", leg_id, kw))
        return self.status.get(leg_id) or None

    def clear_fault(self, leg_id, **kw):
        self.calls.append(("clear_fault", leg_id, kw))
        if self.error is not None:
            raise self.error
        return self.clear


@pytest.fixture
def fake_sdk(monkeypatch):
    monkeypatch.setattr(cli_stm, "KrabbyMCUCANSDK", _FakeSDK)
    return _FakeSDK


def test_cli_calibrate_joint_one_with_yaw_ok_runs(fake_sdk, capsys) -> None:
    fake_sdk_report = CalibrationReport(1, 1, 0, 2870)
    args = argparse.Namespace(virtual=True, leg_id=1, joint=1, yaw_ok=True, timeout=12.0)
    # Prime the instance before the handler constructs it.
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.outcome = CalibrationOutcome("report", fake_sdk_report)

    fake_sdk.__init__ = init
    try:
        assert cli_stm.cmd_calibrate(args) == 0
    finally:
        fake_sdk.__init__ = original_init
    sdk = fake_sdk.instance
    assert ("calibrate", 1, 1, {"timeout_s": 12.0}) in sdk.calls
    assert sdk.closed
    assert "joint 1: calibration report: OK, span=2870" in capsys.readouterr().out


@pytest.mark.parametrize(
    "report,rc,needle",
    [
        (CalibrationReport(1, 3, 0, 781), 0, "OK, span=781"),
        (CalibrationReport(1, 3, 7, 781), 1, "BUSY_ARMED (7)"),
        (CalibrationReport(1, 3, 4, 781), 1, "flash write failed"),
        (CalibrationReport(1, 3, 2, -40), 1, "output_reversed"),
    ],
)
def test_cli_calibrate_prints_the_report_and_exits_by_its_result(fake_sdk, capsys, report, rc, needle) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.outcome = CalibrationOutcome("report", report)

    fake_sdk.__init__ = init
    try:
        args = argparse.Namespace(virtual=True, leg_id=1, joint=3, yaw_ok=False, timeout=30.0)
        assert cli_stm.cmd_calibrate(args) == rc
    finally:
        fake_sdk.__init__ = original_init
    out = capsys.readouterr().out
    assert needle in out
    if report.result == 7:
        assert "config save 1" in out


@pytest.mark.parametrize("state", ["ended", "not_started", "timeout"])
def test_cli_calibrate_without_a_report_fails(fake_sdk, capsys, state) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.outcome = CalibrationOutcome(state, None, telemetry_seen=True)

    fake_sdk.__init__ = init
    try:
        args = argparse.Namespace(virtual=True, leg_id=1, joint=3, yaw_ok=False, timeout=30.0)
        assert cli_stm.cmd_calibrate(args) == 1
    finally:
        fake_sdk.__init__ = original_init
    assert "leg 1 joint 3" in capsys.readouterr().err


def test_cli_config_parses_every_subcommand() -> None:
    p = _build_parser()
    a = p.parse_args(["config", "get", "1", "node", "watchdog_timeout"])
    assert (a.command, a.config_op, a.leg_id, a.page, a.field) == ("config", "get", 1, "node", "watchdog_timeout")
    a = p.parse_args(["config", "set", "2", "motor1", "lower_limit", "-5", "--timeout", "3"])
    assert (a.value, a.timeout) == (-5, 3.0)
    assert p.parse_args(["config", "save", "1"]).config_op == "save"
    assert p.parse_args(["config", "load", "1"]).config_op == "load"
    assert p.parse_args(["config", "defaults", "1"]).page is None
    assert p.parse_args(["config", "defaults", "1", "all"]).page == "all"


def test_cli_config_get_resolves_names_and_prints_the_value(fake_sdk, capsys) -> None:
    assert main(["config", "get", "1", "node", "watchdog_timeout"]) == 0
    sdk = fake_sdk.instance
    assert ("get", 1, 0, 1, {"timeout_s": 1.0}) in sdk.calls
    assert "node.watchdog_timeout (page 0 field 1): OK (0) value=25" in capsys.readouterr().out
    assert sdk.closed


def test_cli_config_set_by_motor_page_and_numeric_field(fake_sdk, capsys) -> None:
    assert main(["config", "set", "3", "motor2", "4", "150"]) == 0
    assert ("set", 3, 2, 4, 150, {"timeout_s": 1.0}) in fake_sdk.instance.calls
    assert main(["config", "set", "3", "3", "current_vref_mv", "-1"]) == 0
    assert ("set", 3, 3, 4, -1, {"timeout_s": 1.0}) in fake_sdk.instance.calls


def test_cli_config_prints_result_names_and_exits_nonzero_on_refusal(fake_sdk, capsys, monkeypatch) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.reply = ConfigReply(1, 3, 0, 0, ids.CONFIG_RESULT_BUSY_ARMED, 0)

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["config", "save", "1"]) == 1
    assert "BUSY_ARMED (7)" in capsys.readouterr().err


def test_cli_config_timeout_exits_one(fake_sdk, capsys, monkeypatch) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.error = ConfigTimeoutError("leg 1: no CONFIG_REPLY to GET page 0 field 1 within 1 s")

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["config", "get", "1", "0", "1"]) == 1
    assert "no CONFIG_REPLY" in capsys.readouterr().err


def test_cli_config_defaults_page_all_only_for_defaults(fake_sdk) -> None:
    assert main(["config", "defaults", "1"]) == 0
    assert ("defaults", 1, 255, {"timeout_s": 1.0}) in fake_sdk.instance.calls
    assert main(["config", "defaults", "1", "2"]) == 0
    assert ("defaults", 1, 2, {"timeout_s": 1.0}) in fake_sdk.instance.calls
    assert main(["config", "get", "1", "all", "0"]) == 2
    assert main(["config", "set", "1", "255", "0", "1"]) == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["config", "get", "1", "4", "0"],  # page out of range
        ["config", "get", "1", "node", "no_such_field"],
        ["config", "get", "1", "node", "99"],  # codec range check
        ["config", "get", "9", "node", "0"],  # leg out of range
    ],
)
def test_cli_config_rejects_bad_arguments_before_sending(fake_sdk, argv) -> None:
    assert main(argv) == 2


def _status_fields(**flags) -> dict:
    fields = {"uptime_ms": 4321}
    for name in ids.STATUS_NODE_FLAGS:
        fields[name] = 0
    for joint in ids.JOINT_IDS:
        for name in ids.STATUS_MOTOR_FLAGS:
            fields[f"J{joint}_{name}"] = 0
        fields[f"J{joint}_CURRENT_MA"] = 0
        fields[f"J{joint}_DAC_CODE"] = 0
    fields.update(flags)
    return fields


def test_cli_status_prints_flags_current_and_dac(fake_sdk, capsys, monkeypatch) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.status[2] = _status_fields(
            READY=1, CMD_TIMEOUT=1, J1_POT_STUCK=1, J3_ACTIVE=1, J3_UPPER=1, J3_CURRENT_MA=910, J3_DAC_CODE=409
        )

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["status", "2", "--wait", "0.01"]) == 0
    out = capsys.readouterr().out
    assert "leg 2 status: uptime_ms=4321" in out
    assert "node: READY CMD_TIMEOUT" in out
    assert "J1: POT_STUCK" in out
    assert "J3: ACTIVE UPPER" in out and "current_ma=910 dac_code=409" in out
    assert "FAULT_LATCHED" not in out


def test_cli_status_json_and_no_status(fake_sdk, capsys, monkeypatch) -> None:
    assert main(["status", "1", "--wait", "0.01"]) == 1
    assert "no STATUS" in capsys.readouterr().err
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.status[1] = _status_fields(FAULT_LATCHED=1)

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["status", "1", "--wait", "0.01", "--json"]) == 0
    import json

    decoded = json.loads(capsys.readouterr().out)
    assert decoded["1"]["FAULT_LATCHED"] == 1


def test_cli_status_prints_unsolicited_calibration_reports(fake_sdk, capsys, monkeypatch) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.status[1] = _status_fields()
        self.calibration_reports = [CalibrationReport(1, 2, 7, 640)]

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["status", "1", "--wait", "0.01"]) == 0
    out = capsys.readouterr().out
    assert "leg 1 joint 2: calibration report: BUSY_ARMED (7), span=640" in out


def test_cli_clear_fault_reports_the_latch_before_and_after(fake_sdk, capsys) -> None:
    assert main(["clear-fault", "1"]) == 0
    out = capsys.readouterr().out
    assert "FAULT_LATCHED before: yes" in out
    assert "FAULT_LATCHED after: no" in out
    assert "node.watchdog_timeout" in out
    # Only the latch is cleared: the output says what that does and does not prove.
    assert "latch cleared; drivers asleep; a persisting driver fault will re-latch on the next drive" in out
    assert ("clear_fault", 1, {"timeout_s": 1.0}) in fake_sdk.instance.calls


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(after={"FAULT_LATCHED": 1}),  # still latched
        lambda c: c.update(after=None),  # no STATUS to confirm
        lambda c: c.update(set=ConfigReply(2, 2, 0, 1, 2, 0), after=None),  # SET refused
    ],
)
def test_cli_clear_fault_fails_unless_the_latch_is_seen_clear(fake_sdk, capsys, monkeypatch, mutate) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        mutate(self.clear)

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["clear-fault", "1"]) == 1
    # No "latch cleared" claim when the latch was not seen clear.
    assert "latch cleared" not in capsys.readouterr().out


def test_cli_clear_fault_help_says_what_the_clear_means(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["clear-fault", "--help"])
    text = "".join(capsys.readouterr().out.split())  # argparse may wrap at the hyphen
    assert "driversasleep" in text and "re-latchonthenextdrive" in text


def test_cli_clear_fault_timeout_exits_one(fake_sdk, capsys, monkeypatch) -> None:
    original_init = fake_sdk.__init__

    def init(self, **kw):
        original_init(self, **kw)
        self.error = ConfigTimeoutError("leg 1: no CONFIG_REPLY")

    monkeypatch.setattr(fake_sdk, "__init__", init)
    assert main(["clear-fault", "1"]) == 1


def test_streaming_virtual_duty_moves_only_leg_one_joint_one(pumped_peer) -> None:
    """The plan's sim check: `--virtual duty 1 1.0 0 0` drives leg 1 joint 1 and nothing else,
    and the closing zero stops it."""
    args = _duty_args(y=1.0, duration=0.4)
    assert cli_stm.cmd_duty(args) == 0
    time.sleep(0.1)  # let the pump apply the closing zero
    samples = list(pumped_peer.duty_samples)
    driven = [s for s in samples if s[0] > 0.5]
    assert driven, "leg 1 joint 1 never moved"
    assert max(s[0] for s in samples) == pytest.approx(1.0)
    assert all(s[1:] == (0.0,) * 5 for s in samples)  # L1 J2/J3 and all of leg 2 stay at zero
    assert samples[-1] == (0.0,) * 6  # closing all-zero frame applied


def test_no_final_zero_leaves_the_stop_to_the_board_timeout(pumped_peer) -> None:
    """`--no-final-zero`: the last frame on the wire is still nonzero, and the joint stops
    anyway because the board's command timeout fires (D2)."""
    args = _duty_args(y=1.0, duration=0.3, no_final_zero=True)
    assert cli_stm.cmd_duty(args) == 0
    assert pumped_peer.last_set_duty["L1_J1"] == pytest.approx(1.0)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and pumped_peer.duty_samples[-1][0] != 0.0:
        time.sleep(0.02)
    assert pumped_peer.duty_samples[-1][0] == 0.0, "no timeout stop after the stream ended"
    assert any(s[0] > 0.5 for s in pumped_peer.duty_samples)
    assert pumped_peer.last_set_duty["L1_J1"] == pytest.approx(1.0)  # nobody sent a zero
