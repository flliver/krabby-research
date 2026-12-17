"""KrabbyMCUCANSDK duty cache, virtual CAN, and host leg sim."""

from __future__ import annotations

from unittest import mock

import pytest

from firmware.stm import ids
from firmware.stm.mcu_can import KrabbyMCUCANSDK

from tests.unit.firmware.stm.stm_sdk_virtual_peer import StmSdkVirtualPeer, wait_with_peer


def test_set_duty_updates_only_one_leg() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [mock.Mock()]  # noqa: SLF001 — unit test without SocketCAN
    sdk.set_duty(1, 0.5, 0.0, 0.0)
    sent = sdk._buses[0].send.call_args[0][0]  # noqa: SLF001
    assert sent.arbitration_id == ids.set_duty_can_id()
    assert sent.data[0:2] == (500).to_bytes(2, "little", signed=True)


def test_interfaces_for_virtual(monkeypatch) -> None:
    from firmware.stm import can_transport

    monkeypatch.delenv("KRABBY_CAN_INTERFACES", raising=False)
    monkeypatch.delenv("KRABBY_CAN_IFACE", raising=False)
    assert can_transport.interfaces_for_mode(virtual=True) == ("vcan0",)
    assert can_transport.interfaces_for_mode(virtual=False) == ("can0", "can1")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("can0", ("can0",)),
        ("can1", ("can1",)),
        (" can0 , can1 ", ("can0", "can1")),
        ("can0,,", ("can0",)),
        ("", ("can0", "can1")),
        (" , ", ("can0", "can1")),
    ],
)
def test_robot_interfaces_follow_krabby_can_interfaces(monkeypatch, raw, expected) -> None:
    from firmware.stm import can_transport

    monkeypatch.setenv("KRABBY_CAN_INTERFACES", raw)
    assert can_transport.interfaces_for_mode(virtual=False) == expected
    # The virtual/sim interface keeps its own variable.
    monkeypatch.delenv("KRABBY_CAN_IFACE", raising=False)
    assert can_transport.interfaces_for_mode(virtual=True) == ("vcan0",)


def _two_bus_sdk(can1_fails: bool) -> tuple[KrabbyMCUCANSDK, mock.Mock, mock.Mock]:
    sdk = KrabbyMCUCANSDK(virtual=False)
    can0, can1 = mock.Mock(), mock.Mock()
    if can1_fails:
        can1.send.side_effect = OSError("No buffer space available")
    sdk._buses = [can0, can1]  # noqa: SLF001
    sdk._buses_by_channel = {"can0": can0, "can1": can1}  # noqa: SLF001
    return sdk, can0, can1


def test_stop_zeros_the_buses_that_still_work(caplog) -> None:
    sdk, can0, can1 = _two_bus_sdk(can1_fails=True)
    sdk._duty[0] = [0.5, 0.0, 0.0]  # noqa: SLF001 — a live nonzero command
    with caplog.at_level("ERROR"):
        failed = sdk.stop()
    assert failed == ["can1"]
    sent = can0.send.call_args[0][0]
    assert sent.arbitration_id == ids.set_duty_can_id()
    assert not any(sent.data), "can0 must get an all-zero SET_DUTY"
    assert can1.send.called
    assert "can1" in caplog.text
    assert sdk._duty == [[0.0, 0.0, 0.0] for _ in range(6)]  # noqa: SLF001


def test_stop_with_every_bus_up_reports_no_failures() -> None:
    sdk, can0, can1 = _two_bus_sdk(can1_fails=False)
    assert sdk.stop() == []
    assert not any(can0.send.call_args[0][0].data)
    assert not any(can1.send.call_args[0][0].data)


def test_a_failed_duty_send_raises_naming_its_channel() -> None:
    from firmware.stm.mcu_can import CanSendError

    sdk, can0, _can1 = _two_bus_sdk(can1_fails=True)
    with pytest.raises(CanSendError, match="can1") as info:
        sdk.set_duty(1, 0.5, 0.0, 0.0)
    assert info.value.channel == "can1"
    assert isinstance(info.value, OSError)
    assert can0.send.called


def test_connect_opens_buses(monkeypatch) -> None:
    import can

    opened: list[str] = []

    class FakeBus:
        def __init__(self, channel: str) -> None:
            self.channel = channel
            opened.append(channel)

        def shutdown(self) -> None:
            pass

        def send(self, _msg) -> None:
            pass

    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd",
        lambda channel, **_kw: FakeBus(channel),
    )
    monkeypatch.setattr(can, "Notifier", lambda _bus, _listeners: mock.Mock(stop=mock.Mock()))

    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    assert opened == ["vcan0"]
    sdk.close()


def test_virtual_bus_set_duty_reaches_host_leg(stm_sdk_virtual_peer: StmSdkVirtualPeer) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        sdk.set_duty(1, 0.5, 0.0, 0.0)
        wait_with_peer(
            lambda: abs(stm_sdk_virtual_peer.leg_duty(1, 0) - 0.5) < 1e-5,
            stm_sdk_virtual_peer,
        )
        assert stm_sdk_virtual_peer.leg_duty(1, 0) == pytest.approx(0.5)
    finally:
        sdk.close()


def test_virtual_bus_second_leg_set_duty_keeps_first_leg(stm_sdk_virtual_peer: StmSdkVirtualPeer) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        sdk.set_duty(1, 0.5, 0.1, 0.0)
        sdk.set_duty(2, -0.25, 0.0, 0.3)
        wait_with_peer(
            lambda: abs(stm_sdk_virtual_peer.last_set_duty.get("L2_J1", 0.0) + 0.25) < 1e-5,
            stm_sdk_virtual_peer,
        )
        decoded = stm_sdk_virtual_peer.last_set_duty
        assert decoded["L1_J1"] == pytest.approx(0.5)
        assert decoded["L1_J2"] == pytest.approx(0.1)
        assert decoded["L2_J1"] == pytest.approx(-0.25)
        assert decoded["L2_J3"] == pytest.approx(0.3)
        assert stm_sdk_virtual_peer.leg_duty(1, 0) == pytest.approx(0.5)
        assert stm_sdk_virtual_peer.leg_duty(2, 0) == pytest.approx(-0.25)
    finally:
        sdk.close()


def test_virtual_bus_telemetry_returns_joint_fields(stm_sdk_virtual_peer: StmSdkVirtualPeer) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        sdk.set_duty(1, 0.42, 0.0, 0.0)

        def telemetry_has_duty() -> bool:
            fields = sdk.telemetry.get(1) or {}
            if "J1_DUTY" not in fields:
                return False
            return abs(float(fields["J1_DUTY"]) - 0.42) < 0.02

        wait_with_peer(telemetry_has_duty, stm_sdk_virtual_peer)
        joints = sdk.telemetry[1]
        assert joints["J1_DUTY"] == pytest.approx(0.42, abs=0.02)
        assert "J1_POT" in joints
        assert "J1_HALL" in joints
    finally:
        sdk.close()

# --- config, status, calibration report, keep-alive calibrate, streaming duty ---

import threading  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from firmware.stm import codec, mcu_can  # noqa: E402
from firmware.stm.mcu_can import (  # noqa: E402
    CalibrationReport,
    ConfigTimeoutError,
)


def _msg(frame_id: int, data: bytes) -> SimpleNamespace:
    return SimpleNamespace(arbitration_id=frame_id, data=data)


def _reply_msg(leg: int, seq: int, op: int, page: int, field: int, result: int, value: int = 0):
    return _msg(*codec.encode_config_reply(leg, seq, op, page, field, result, value))


def _status_msg(leg: int, **signals: int) -> SimpleNamespace:
    message = codec.load_database().get_message_by_name(f"STATUS_{leg}")
    values = message.decode(bytes(message.length), decode_choices=False)
    values.update(signals)
    return _msg(message.frame_id, message.encode(values))


def _telemetry_msg(leg: int, **signals: int) -> SimpleNamespace:
    message = codec.load_database().get_message_by_name(f"TELEMETRY_{leg}")
    values = message.decode(bytes(message.length), decode_choices=False)
    values.update(signals)
    return _msg(message.frame_id, message.encode(values))


class _ScriptedBus:
    """Records every TX frame; ``on_send(msg)`` plays the board's side."""

    def __init__(self) -> None:
        self.sent: list = []
        self.on_send = None

    def send(self, msg) -> None:
        self.sent.append(msg)
        if self.on_send is not None:
            self.on_send(msg)

    def shutdown(self) -> None:
        pass


def _scripted_sdk() -> tuple[KrabbyMCUCANSDK, _ScriptedBus]:
    sdk = KrabbyMCUCANSDK(virtual=True)
    bus = _ScriptedBus()
    sdk._buses = [bus]  # noqa: SLF001
    return sdk, bus


def _answer_config(sdk: KrabbyMCUCANSDK, bus: _ScriptedBus, handler) -> None:
    """On each CONFIG_REQUEST, ``handler(leg, req) -> list of reply Messages``."""

    def on_send(msg) -> None:
        leg = ids.config_request_leg_id_from_frame(int(msg.arbitration_id))
        if leg is None:
            return
        req = codec.decode_config_request(leg, bytes(msg.data))
        for reply in handler(leg, req):
            sdk._on_message(reply)  # noqa: SLF001

    bus.on_send = on_send


def test_config_get_sends_request_and_returns_matching_reply() -> None:
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], ids.CONFIG_RESULT_OK, 25)
        ],
    )
    reply = sdk.config_get(2, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT)
    assert (reply.page, reply.field, reply.value, reply.ok) == (0, 1, 25, True)
    assert reply.result_name == "OK"
    frame = bus.sent[0]
    assert frame.arbitration_id == ids.config_request_can_id(2)
    req = codec.decode_config_request(2, bytes(frame.data))
    assert (req["op"], req["page"], req["field"]) == (ids.CONFIG_OP_GET, 0, 1)
    assert req["seq"] != 0


def test_config_set_save_load_defaults_encode_their_ops() -> None:
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], ids.CONFIG_RESULT_OK, r["value"])
        ],
    )
    sdk.config_set(1, 2, 4, -150)
    sdk.config_save(1)
    sdk.config_load(1)
    sdk.config_defaults(1)
    sdk.config_defaults(1, 3)
    reqs = [codec.decode_config_request(1, bytes(m.data)) for m in bus.sent]
    assert [(r["op"], r["page"], r["field"], r["value"]) for r in reqs] == [
        (ids.CONFIG_OP_SET, 2, 4, -150),
        (ids.CONFIG_OP_SAVE, 0, 0, 0),
        (ids.CONFIG_OP_LOAD, 0, 0, 0),
        (ids.CONFIG_OP_DEFAULTS, 255, 0, 0),
        (ids.CONFIG_OP_DEFAULTS, 3, 0, 0),
    ]


def test_config_page_255_is_only_for_defaults() -> None:
    sdk, _bus = _scripted_sdk()
    with pytest.raises(ValueError):
        sdk.config_get(1, ids.CONFIG_PAGE_ALL, 0)
    with pytest.raises(ValueError):
        sdk.config_set(1, ids.CONFIG_PAGE_ALL, 0, 1)


def test_config_seq_increments_and_never_uses_zero() -> None:
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk, bus, lambda leg, r: [_reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0)]
    )
    sdk._config_seq = 254  # noqa: SLF001
    for _ in range(3):
        sdk.config_get(1, 0, 0)
    seqs = [codec.decode_config_request(1, bytes(m.data))["seq"] for m in bus.sent]
    assert seqs == [255, 1, 2]


def test_config_ignores_replies_that_do_not_match_the_request() -> None:
    """A late reply to an earlier request (other seq), or another leg's reply, is skipped."""
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, (r["seq"] % 255) + 1, r["op"], r["page"], r["field"], 0, 111),
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"] + 1, 0, 222),
            _reply_msg(leg + 1, r["seq"], r["op"], r["page"], r["field"], 0, 333),
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0, 25),
        ],
    )
    assert sdk.config_get(1, 0, 1).value == 25


def test_config_non_ok_result_is_returned_with_its_name() -> None:
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], ids.CONFIG_RESULT_BUSY_ARMED)
        ],
    )
    reply = sdk.config_save(1)
    assert reply.ok is False
    assert reply.result_name == "BUSY_ARMED"


def test_config_timeout_raises_and_a_late_reply_is_not_mistaken_for_the_next() -> None:
    sdk, bus = _scripted_sdk()
    with pytest.raises(ConfigTimeoutError):
        sdk.config_get(1, 0, 1, timeout_s=0.05)
    late_seq = codec.decode_config_request(1, bytes(bus.sent[0].data))["seq"]
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, late_seq, 1, 0, 1, 0, 999),  # the earlier request's reply, late
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0, 25),
        ],
    )
    assert sdk.config_get(1, 0, 1).value == 25


def test_config_request_requires_connect() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    with pytest.raises(RuntimeError):
        sdk.config_get(1, 0, 1)


# -- P3a A1: the non-blocking pair the bus owner uses --


def test_config_send_returns_at_once_and_poll_takes_the_matching_reply() -> None:
    sdk, bus = _scripted_sdk()
    ticket = sdk.config_send(1, ids.CONFIG_OP_SET, 1, 4, 150)
    req = codec.decode_config_request(1, bytes(bus.sent[0].data))
    assert (req["seq"], req["op"], req["page"], req["field"], req["value"]) == (ticket.seq, 2, 1, 4, 150)
    assert ticket.key == (ticket.seq, 2, 1, 4) and ticket.value == 150
    assert sdk.config_in_flight(1) and not sdk.config_in_flight(2)
    assert sdk.config_poll(ticket) is None, "nothing has arrived: None, never a wait"
    sdk._on_message(_reply_msg(1, ticket.seq, 2, 1, 5, 0, 1))  # another field: not it
    sdk._on_message(_reply_msg(2, ticket.seq, 2, 1, 4, 0, 2))  # another leg: not it
    assert sdk.config_poll(ticket) is None
    sdk._on_message(_reply_msg(1, ticket.seq, 2, 1, 4, 0, 150))
    reply = sdk.config_poll(ticket)
    assert reply is not None and reply.ok and reply.value == 150
    assert not sdk.config_in_flight(1), "the reply taken frees the leg"
    assert sdk.config_poll(ticket) is None, "taken once"


def test_config_send_one_in_flight_per_leg_and_legs_are_independent() -> None:
    sdk, bus = _scripted_sdk()
    first = sdk.config_send(1, ids.CONFIG_OP_GET, 0, 1)
    with pytest.raises(mcu_can.ConfigInFlightError):
        sdk.config_send(1, ids.CONFIG_OP_GET, 0, 2)
    other = sdk.config_send(2, ids.CONFIG_OP_GET, 0, 1)  # leg 2 isn't held up by leg 1
    assert len(bus.sent) == 2 and other.leg_id == 2
    sdk.config_cancel(first)
    assert not sdk.config_in_flight(1) and sdk.config_in_flight(2)
    # The cancelled request's late reply is dropped, never taken for the next request.
    second = sdk.config_send(1, ids.CONFIG_OP_GET, 0, 1)
    sdk._on_message(_reply_msg(1, first.seq, 1, 0, 1, 0, 999))
    assert sdk.config_poll(second) is None
    sdk._on_message(_reply_msg(1, second.seq, 1, 0, 1, 0, 25))
    assert sdk.config_poll(second).value == 25


def test_config_send_failure_leaves_nothing_in_flight() -> None:
    sdk, bus = _scripted_sdk()

    def boom(msg) -> None:
        raise OSError("bus down")

    bus.on_send = boom
    with pytest.raises(OSError):
        sdk.config_send(1, ids.CONFIG_OP_GET, 0, 1)
    assert not sdk.config_in_flight(1)
    with pytest.raises(ValueError):
        sdk.config_send(7, ids.CONFIG_OP_GET, 0, 1)
    with pytest.raises(RuntimeError):
        KrabbyMCUCANSDK(virtual=True).config_send(1, ids.CONFIG_OP_GET, 0, 1)


def test_blocking_config_request_waits_only_on_its_own_leg() -> None:
    """Leg 2's blocking request answers while leg 1's waits (one lock per leg)."""
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [] if leg == 1 else [_reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0, 7)],
    )
    errors: list[BaseException] = []

    def leg1() -> None:
        try:
            sdk.config_get(1, 0, 1, timeout_s=1.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=leg1)
    t.start()
    try:
        for _ in range(200):
            if sdk.config_in_flight(1):
                break
            threading.Event().wait(0.005)
        assert sdk.config_in_flight(1)
        assert sdk.config_get(2, 0, 1, timeout_s=0.5).value == 7
        assert t.is_alive(), "leg 1 still waiting"
    finally:
        t.join(2.0)
    assert len(errors) == 1 and isinstance(errors[0], ConfigTimeoutError)
    assert not sdk.config_in_flight(1)


def test_calibration_report_is_recognised_and_is_not_a_config_reply() -> None:
    sdk, _bus = _scripted_sdk()
    sdk._on_message(_reply_msg(3, 0, ids.CONFIG_OP_SAVE, 2, 7, 0, 781))  # noqa: SLF001
    sdk._on_message(_reply_msg(3, 0, ids.CONFIG_OP_SAVE, 3, 7, 7, 640))  # noqa: SLF001
    assert sdk.calibration_reports == [
        CalibrationReport(leg_id=3, joint_id=2, result=0, span=781),
        CalibrationReport(leg_id=3, joint_id=3, result=7, span=640),
    ]
    assert sdk.calibration_reports[1].result_name == "BUSY_ARMED"
    assert sdk.calibration_reports[0].ok is True


@pytest.mark.parametrize(
    "seq,op,page,field",
    [
        (1, ids.CONFIG_OP_SAVE, 1, 7),  # an ordinary seq: a reply to a host request
        (0, ids.CONFIG_OP_SAVE, 0, 7),  # page 0 is the node page, never a joint
        (0, ids.CONFIG_OP_SAVE, 1, 8),  # field 7 only
        (0, ids.CONFIG_OP_GET, 1, 7),  # op SAVE only
    ],
)
def test_other_config_replies_are_not_calibration_reports(seq, op, page, field) -> None:
    sdk, _bus = _scripted_sdk()
    sdk._on_message(_reply_msg(1, seq, op, page, field, 0, 5))  # noqa: SLF001
    assert sdk.calibration_reports == []


def test_status_frames_are_decoded_and_counted() -> None:
    sdk, _bus = _scripted_sdk()
    assert sdk.status_count(1) == 0
    assert sdk.wait_status(1, timeout_s=0.01) is None
    sdk._on_message(  # noqa: SLF001
        _status_msg(1, uptime_ms=1234, READY=1, CMD_TIMEOUT=1, J2_ACTIVE=1, J3_CURRENT_MA=777, J3_DAC_CODE=409)
    )
    status = sdk.status[1]
    assert (status["uptime_ms"], status["READY"], status["CMD_TIMEOUT"]) == (1234, 1, 1)
    assert (status["FAULT_LATCHED"], status["J2_ACTIVE"], status["J1_ACTIVE"]) == (0, 1, 0)
    assert (status["J3_CURRENT_MA"], status["J3_DAC_CODE"]) == (777, 409)
    assert sdk.status[2] == {}
    assert sdk.status_count(1) == 1
    assert sdk.wait_status(1, timeout_s=0.01)["uptime_ms"] == 1234
    assert sdk.wait_status(1, after_count=1, timeout_s=0.01) is None


def test_malformed_status_and_config_reply_frames_are_ignored() -> None:
    sdk, _bus = _scripted_sdk()
    sdk._on_message(_msg(ids.status_can_id(1), b"\x00" * 3))  # noqa: SLF001
    sdk._on_message(_msg(ids.config_reply_can_id(1), b"\x00" * 3))  # noqa: SLF001
    assert sdk.status_count(1) == 0
    assert sdk.calibration_reports == []


def _fire_later(delays_and_msgs, sdk: KrabbyMCUCANSDK) -> None:
    for delay, msg in delays_and_msgs:
        threading.Timer(delay, sdk._on_message, args=(msg,)).start()  # noqa: SLF001


def test_clear_fault_reads_then_sets_the_same_value_and_reports_the_latch() -> None:
    sdk, bus = _scripted_sdk()
    # The "before" snapshot is a STATUS that arrives after the call starts.
    _fire_later([(0.01, _status_msg(1, FAULT_LATCHED=1, J2_DRIVER_FAULT=1))], sdk)

    def handler(leg, r):
        value = 40 if r["op"] == ids.CONFIG_OP_GET else r["value"]
        replies = [_reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0, value)]
        if r["op"] == ids.CONFIG_OP_SET:
            # Board side: the write clears the latch; STATUS follows at its own pace.
            _fire_later([(0.02, _status_msg(1, FAULT_LATCHED=0)), (0.05, _status_msg(1))], sdk)
        return replies

    _answer_config(sdk, bus, handler)
    result = sdk.clear_fault(1, timeout_s=1.0)
    reqs = [codec.decode_config_request(1, bytes(m.data)) for m in bus.sent]
    assert [(r["op"], r["page"], r["field"]) for r in reqs] == [(1, 0, 1), (2, 0, 1)]
    assert reqs[1]["value"] == 40  # the value just read, written back unchanged
    assert result["before"]["FAULT_LATCHED"] == 1
    assert result["after"]["FAULT_LATCHED"] == 0
    assert result["set"].ok


def test_clear_fault_before_snapshot_is_fresh_on_a_long_lived_sdk() -> None:
    sdk, bus = _scripted_sdk()
    # An old STATUS from earlier use of this SDK: latched, and nothing newer yet.
    sdk._on_message(_status_msg(1, FAULT_LATCHED=1))  # noqa: SLF001
    assert sdk.status_count(1) == 1
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [_reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 2)],
    )
    # No new STATUS: the cached one must not be reported as "before".
    result = sdk.clear_fault(1, timeout_s=0.05)
    assert result["before"] is None
    # A newer STATUS (latch already gone) is what "before" reports.
    _fire_later([(0.01, _status_msg(1, FAULT_LATCHED=0))], sdk)
    result = sdk.clear_fault(1, timeout_s=0.5)
    assert result["before"]["FAULT_LATCHED"] == 0


def test_clear_fault_stops_when_the_get_or_set_fails() -> None:
    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk, bus, lambda leg, r: [_reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 2)]
    )
    result = sdk.clear_fault(1, timeout_s=0.05)
    assert result["set"] is None and result["after"] is None
    assert [m for m in bus.sent if True].__len__() == 1  # GET only

    sdk, bus = _scripted_sdk()
    _answer_config(
        sdk,
        bus,
        lambda leg, r: [
            _reply_msg(leg, r["seq"], r["op"], r["page"], r["field"], 0 if r["op"] == 1 else 2, 25)
        ],
    )
    result = sdk.clear_fault(1, timeout_s=0.05)
    assert result["set"].result_name == "RANGE_MODE"
    assert result["after"] is None


class _FakeClock:
    """Deterministic time: ``sleep`` advances it and plays scheduled events in order."""

    def __init__(self) -> None:
        self.t = 0.0
        self.events: list[tuple[float, object]] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        target = self.t + seconds
        while self.events and min(e[0] for e in self.events) <= target:
            self.events.sort(key=lambda e: e[0])
            when, fn = self.events.pop(0)
            self.t = max(self.t, when)
            fn()
        self.t = target

    def at(self, when: float, fn) -> None:
        self.events.append((when, fn))


@pytest.fixture
def fake_clock(monkeypatch) -> _FakeClock:
    clock = _FakeClock()
    monkeypatch.setattr(mcu_can, "_monotonic", clock.monotonic)
    monkeypatch.setattr(mcu_can, "_sleep", clock.sleep)
    return clock


def _timed_sdk(clock: _FakeClock) -> tuple[KrabbyMCUCANSDK, list[tuple[float, object]]]:
    sdk, bus = _scripted_sdk()
    log: list[tuple[float, object]] = []
    bus.on_send = lambda msg: log.append((clock.t, msg))
    return sdk, log


def _duty_frames(log) -> list[tuple[float, object]]:
    return [(t, m) for t, m in log if m.arbitration_id == ids.set_duty_can_id()]


def test_send_calibration_accepts_joints_one_to_three_only() -> None:
    sdk, bus = _scripted_sdk()
    for joint in (1, 2, 3):
        sdk.send_calibration(1, joint)
    assert [bytes(m.data)[0] for m in bus.sent] == [1, 2, 3]
    for joint in (0, 4):
        with pytest.raises(ValueError):
            sdk.send_calibration(1, joint)


def test_calibrate_zero_duty_first_then_calibrate_then_zero_keepalives_until_report(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    sdk.set_duty(1, 0.5, 0.2, 0.0)  # an earlier command must not leak into the keep-alives
    log.clear()
    fake_clock.at(0.3, lambda: sdk._on_message(_telemetry_msg(1, J3_CALIBRATING=1)))  # noqa: SLF001
    fake_clock.at(
        1.0,
        lambda: sdk._on_message(  # noqa: SLF001
            _reply_msg(1, 0, ids.CONFIG_OP_SAVE, 3, ids.CONFIG_FIELD_CALIBRATION_MIN, 0, 781)
        ),
    )
    outcome = sdk.calibrate(1, 3)
    assert outcome.state == "report"
    assert outcome.report == CalibrationReport(leg_id=1, joint_id=3, result=0, span=781)

    # Order: zero SET_DUTY, then CALIBRATE, then zero SET_DUTY at 50 Hz.
    assert log[0][1].arbitration_id == ids.set_duty_can_id()
    assert log[1][1].arbitration_id == ids.calibrate_can_id(1)
    assert bytes(log[1][1].data) == bytes([3])
    duty = _duty_frames(log)
    assert all(bytes(m.data) == bytes(36) for _t, m in duty)
    assert 48 <= len(duty) <= 52  # ~1 s at 50 Hz
    gaps = [b[0] - a[0] for a, b in zip(duty[1:], duty[2:])]
    assert all(abs(g - 0.02) < 1e-6 for g in gaps)
    # Stops sending when the report arrives, and the cache no longer holds the old duty.
    assert log[-1][0] <= 1.0 + 1e-6
    assert sdk._duty == [[0.0, 0.0, 0.0] for _ in range(6)]  # noqa: SLF001


def test_calibrate_returns_the_refused_save_report(fake_clock) -> None:
    sdk, _log = _timed_sdk(fake_clock)
    fake_clock.at(
        0.5,
        lambda: sdk._on_message(  # noqa: SLF001
            _reply_msg(1, 0, ids.CONFIG_OP_SAVE, 2, 7, ids.CONFIG_RESULT_BUSY_ARMED, 700)
        ),
    )
    outcome = sdk.calibrate(1, 2)
    assert outcome.report.result_name == "BUSY_ARMED"
    assert outcome.report.span == 700


def test_calibrate_ignores_old_and_other_joint_reports(fake_clock) -> None:
    sdk, _log = _timed_sdk(fake_clock)
    sdk._on_message(_reply_msg(1, 0, ids.CONFIG_OP_SAVE, 3, 7, 0, 100))  # noqa: SLF001 - earlier run
    fake_clock.at(0.3, lambda: sdk._on_message(_reply_msg(1, 0, 3, 2, 7, 0, 555)))  # noqa: SLF001
    fake_clock.at(0.6, lambda: sdk._on_message(_reply_msg(1, 0, 3, 3, 7, 0, 700)))  # noqa: SLF001
    outcome = sdk.calibrate(1, 3)
    assert outcome.report.span == 700


def test_calibrate_ended_without_report_after_calibrating_drops(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    fake_clock.at(0.3, lambda: sdk._on_message(_telemetry_msg(1, J3_CALIBRATING=1)))  # noqa: SLF001
    fake_clock.at(
        1.0, lambda: sdk._on_message(_telemetry_msg(1, J3_CALIBRATED=1))  # noqa: SLF001
    )
    outcome = sdk.calibrate(1, 3, report_grace_s=0.5)
    assert outcome.state == "ended"
    assert outcome.calibrated is True
    assert outcome.report is None
    assert 1.4 <= fake_clock.t <= 1.6  # the grace window waits for a late report


def test_calibrate_late_report_inside_the_grace_window_wins(fake_clock) -> None:
    sdk, _log = _timed_sdk(fake_clock)
    fake_clock.at(0.3, lambda: sdk._on_message(_telemetry_msg(1, J3_CALIBRATING=1)))  # noqa: SLF001
    fake_clock.at(1.0, lambda: sdk._on_message(_telemetry_msg(1)))  # noqa: SLF001
    fake_clock.at(1.2, lambda: sdk._on_message(_reply_msg(1, 0, 3, 3, 7, 0, 640)))  # noqa: SLF001
    outcome = sdk.calibrate(1, 3, report_grace_s=0.5)
    assert outcome.state == "report" and outcome.report.span == 640


def test_calibrate_not_started_when_calibrating_never_appears(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    fake_clock.at(0.1, lambda: sdk._on_message(_telemetry_msg(1)))  # noqa: SLF001
    outcome = sdk.calibrate(1, 3, start_timeout_s=2.0)
    assert outcome.state == "not_started"
    assert outcome.telemetry_seen is True
    assert 1.98 <= fake_clock.t <= 2.1
    assert len(_duty_frames(log)) >= 90  # keep-alives ran the whole time

    sdk, _log = _timed_sdk(fake_clock)
    assert sdk.calibrate(1, 3, start_timeout_s=1.0).telemetry_seen is False


def test_calibrate_times_out_while_calibrating_and_then_stops_sending(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    fake_clock.at(0.3, lambda: sdk._on_message(_telemetry_msg(1, J3_CALIBRATING=1)))  # noqa: SLF001
    outcome = sdk.calibrate(1, 3, timeout_s=5.0)
    assert outcome.state == "timeout"
    assert 5.0 <= fake_clock.t <= 5.1
    assert log[-1][0] <= 5.0 + 0.06  # at most one more keep-alive period after the deadline


def test_calibrate_validates_arguments_and_connection() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    with pytest.raises(RuntimeError):
        sdk.calibrate(1, 3)
    sdk, _bus = _scripted_sdk()
    with pytest.raises(ValueError):
        sdk.calibrate(7, 3)
    with pytest.raises(ValueError):
        sdk.calibrate(1, 4)


def _decoded_duties(msg) -> dict:
    return codec.load_database().get_message_by_name("SET_DUTY").decode(bytes(msg.data))


def test_stream_duty_resends_at_50_hz_then_sends_one_closing_zero(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    frames = sdk.stream_duty(2, 0.5, 0.0, -0.25, duration_s=1.0)
    assert frames == 50
    duty = _duty_frames(log)
    assert len(duty) == 51
    stream, closing = duty[:-1], duty[-1][1]
    assert [round(t, 6) for t, _m in stream] == [round(0.02 * k, 6) for k in range(50)]
    for _t, msg in stream:
        values = _decoded_duties(msg)
        assert values["L2_J1"] == pytest.approx(0.5)
        assert values["L2_J3"] == pytest.approx(-0.25)
        assert all(v == 0.0 for k, v in values.items() if not k.startswith("L2_"))
    assert bytes(closing.data) == bytes(36)


def test_stream_duty_no_final_zero_ends_on_the_last_duty_frame(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    sdk.stream_duty(1, 1.0, 0.0, 0.0, duration_s=0.5, final_zero=False)
    duty = _duty_frames(log)
    assert len(duty) == 25
    assert all(_decoded_duties(m)["L1_J1"] == pytest.approx(1.0) for _t, m in duty)


def test_stream_duty_keyboard_interrupt_still_sends_the_closing_zero(fake_clock, monkeypatch) -> None:
    sdk, log = _timed_sdk(fake_clock)
    calls = {"n": 0}
    real_sleep = fake_clock.sleep

    def interrupting_sleep(seconds: float) -> None:
        calls["n"] += 1
        if calls["n"] == 10:
            raise KeyboardInterrupt
        real_sleep(seconds)

    monkeypatch.setattr(mcu_can, "_sleep", interrupting_sleep)
    with pytest.raises(KeyboardInterrupt):
        sdk.stream_duty(1, 0.5, 0.0, 0.0)  # no duration: runs until interrupted
    duty = _duty_frames(log)
    assert len(duty) == 11  # 10 stream frames + the closing zero
    assert bytes(duty[-1][1].data) == bytes(36)
    assert all(bytes(m.data) != bytes(36) for _t, m in duty[:-1])

    sdk, log = _timed_sdk(fake_clock)
    calls["n"] = 0
    with pytest.raises(KeyboardInterrupt):
        sdk.stream_duty(1, 0.5, 0.0, 0.0, final_zero=False)
    assert all(bytes(m.data) != bytes(36) for _t, m in _duty_frames(log))


def test_stream_duty_does_not_burst_to_catch_up(fake_clock, monkeypatch) -> None:
    sdk, log = _timed_sdk(fake_clock)
    stalled = {"done": False}
    real_sleep = fake_clock.sleep

    def stalling_sleep(seconds: float) -> None:
        real_sleep(seconds)
        if fake_clock.t > 0.1 and not stalled["done"]:
            stalled["done"] = True
            fake_clock.t += 1.0  # the host stalled for a second

    monkeypatch.setattr(mcu_can, "_sleep", stalling_sleep)
    sdk.stream_duty(1, 0.5, 0.0, 0.0, duration_s=2.0, final_zero=False)
    times = [t for t, _m in _duty_frames(log)]
    assert min(b - a for a, b in zip(times, times[1:])) >= 0.02 - 1e-6


def test_stream_duty_holds_every_other_leg_at_zero_on_a_reused_sdk(fake_clock) -> None:
    sdk, log = _timed_sdk(fake_clock)
    sdk.set_duty(3, 0.7, -0.4, 0.2)  # earlier use of this SDK: leg 3 is cached
    log.clear()
    sdk.stream_duty(2, 0.5, 0.0, 0.0, duration_s=0.2)
    duty = _duty_frames(log)
    assert len(duty) == 11  # 10 stream frames + the closing zero
    for _t, msg in duty[:-1]:
        values = _decoded_duties(msg)
        assert values["L2_J1"] == pytest.approx(0.5)
        assert all(v == 0.0 for k, v in values.items() if not k.startswith("L2_"))
    assert bytes(duty[-1][1].data) == bytes(36)


def test_stream_duty_requires_a_connection() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    with pytest.raises(RuntimeError, match="not connected"):
        sdk.stream_duty(1, 0.5, 0.0, 0.0, duration_s=0.1)


def test_stream_duty_validates_arguments() -> None:
    sdk, _bus = _scripted_sdk()
    with pytest.raises(ValueError):
        sdk.stream_duty(0, 0.0, 0.0, 0.0, duration_s=0.1)
    with pytest.raises(ValueError):
        sdk.stream_duty(1, 0.0, 0.0, 0.0, duration_s=0.1, hz=0.0)


def test_virtual_bus_config_roundtrip_through_the_real_core(pumped_peer: StmSdkVirtualPeer) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        assert sdk.config_get(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT).value == 25
        assert sdk.config_set(1, 1, 4, 150).ok
        assert sdk.config_get(1, 1, 4).value == 150
        assert sdk.config_get(2, 1, 4).value != 150  # the other board is untouched
        bad = sdk.config_set(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT, 0)
        assert bad.result_name == "RANGE_MODE"  # timeout 0 is invalid (D2)
        assert sdk.config_get(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT).value == 25
        assert sdk.config_save(1).ok
    finally:
        sdk.close()


def test_virtual_bus_status_and_clear_fault_through_the_real_core(pumped_peer: StmSdkVirtualPeer) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        status = sdk.wait_status(1, timeout_s=2.0)
        assert status is not None and "uptime_ms" in status
        result = sdk.clear_fault(1, timeout_s=2.0)
        assert result["get"].ok and result["set"].ok
        assert result["after"] is not None and result["after"]["FAULT_LATCHED"] == 0
    finally:
        sdk.close()


def test_virtual_bus_calibrate_report_through_the_real_core(pumped_peer: StmSdkVirtualPeer) -> None:
    """Keep-alive calibrate against the real core: a pot that never moves stalls at once in both
    phases, so the board's end-of-calibration report is the span-too-small refusal (RANGE_MODE,
    span 0, nothing written). That exercises the unsolicited report on the wire."""
    pumped_peer.bridge.set_pot(pumped_peer.legs[1], 1, 2000)  # joint 2 (pot, well above 0)
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        outcome = sdk.calibrate(1, 2, timeout_s=10.0)
        assert outcome.state == "report"
        assert outcome.report.result_name == "RANGE_MODE"
        assert outcome.report.span == 0
        assert sdk.calibration_reports == [outcome.report]
        # The refused calibration wrote nothing: endpoints still at their defaults.
        assert sdk.config_get(1, 2, ids.CONFIG_FIELD_CALIBRATION_MIN).value == 0
    finally:
        sdk.close()
