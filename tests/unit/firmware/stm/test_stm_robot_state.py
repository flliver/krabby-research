"""Robot state (``firmware.stm.robot_state``) and the SDK's receive stamps it reads.

Live tests run the SDK against the host-build boards (``libkrabby_stm_host``) on an in-process
python-can virtual bus, pumped per leg so one board can freeze or reboot while the other keeps
going. Scripted tests feed codec-encoded frames to ``_on_message`` where the host boards can't
make a field differ between joints or buses.
"""

from __future__ import annotations

import json
import struct
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from firmware.stm import can_transport, codec, ids, mcu_can
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.robot_state import STALE_AFTER_S, robot_state

from tests.unit.firmware.stm.stm_sdk_virtual_peer import (
    StmSdkVirtualPeer,
    create_stm_sdk_virtual_peer,
    open_virtual_fd_bus,
)

VERSION_FILE = Path(__file__).resolve().parents[4] / "firmware" / "stm" / "VERSION"


# --- helpers -----------------------------------------------------------------------------


def _msg(frame_id: int, data: bytes, **extra: Any) -> SimpleNamespace:
    fields = {"arbitration_id": frame_id, "data": data, "timestamp": 1.0e9, "is_error_frame": False}
    fields.update(extra)
    return SimpleNamespace(**fields)


def _encode(name: str, **signals: Any) -> SimpleNamespace:
    message = codec.load_database().get_message_by_name(name)
    values = message.decode(bytes(message.length), decode_choices=False)
    for key, value in signals.items():
        if key.endswith("_POSITION"):  # float64 on the wire, a u64 signal in the DBC
            value = struct.unpack("<Q", struct.pack("<d", value))[0]
        values[key] = value
    return _msg(message.frame_id, message.encode(values))


def _all_keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


class _Clock:
    """Stands in for ``mcu_can._monotonic`` so stamps and ages share one fake clock."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(mcu_can, "_monotonic", fake)
    return fake


def _board(state: dict, leg_id: int) -> dict:
    return state["boards"][leg_id - 1]


def _joint(state: dict, leg_id: int, joint_id: int) -> dict:
    return _board(state, leg_id)["joints"][joint_id - 1]


class _LegPump:
    """Runs the host boards in real time, each leg on its own uptime clock.

    Unlike the shared peer pump, a leg can be frozen (``active``) or rebooted (``reboot``)
    on its own, and no clock cap stops the boards' periodic frames.
    """

    def __init__(self, peer: StmSdkVirtualPeer) -> None:
        self.peer = peer
        self.active = set(peer.legs)
        self.ticks = {leg: 0 for leg in peer.legs}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "_LegPump":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(2.0)

    def reboot(self, leg_id: int) -> None:
        with self._lock:
            self.peer.bridge.restart_leg_app(self.peer.legs[leg_id])
            self.ticks[leg_id] = 0

    def _tick_leg(self, leg_id: int, rx: tuple[int, bytes] | None) -> None:
        bridge, leg = self.peer.bridge, self.peer.legs[leg_id]
        if rx is not None:
            bridge.inject_rx(leg, *rx)
        bridge.set_tick_ms(self.ticks[leg_id])
        bridge.app_tick(leg, self.ticks[leg_id])
        for frame_id, payload in bridge.drain_tx(leg):
            can_transport.send_fd_frame(self.peer.peer_bus, frame_id, payload)

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            msg = self.peer.peer_bus.recv(timeout=0.0)
            rx = None
            if msg is not None and self.peer._forwarded(int(msg.arbitration_id)):  # noqa: SLF001
                rx = (int(msg.arbitration_id), bytes(msg.data))
            now = time.monotonic()
            step_ms = int((now - last) * 1000)
            with self._lock:
                if step_ms > 0 or rx is not None:
                    for leg_id in sorted(self.active):
                        self.ticks[leg_id] += step_ms
                        self._tick_leg(leg_id, rx)
                    if step_ms > 0:
                        last += step_ms / 1000.0
            time.sleep(0.002)


def _wait(predicate, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


@pytest.fixture
def live(monkeypatch) -> Iterator[tuple[KrabbyMCUCANSDK, StmSdkVirtualPeer, str]]:
    """An SDK (labelled vcan0) on an in-process virtual bus with host boards for legs 1 and 2."""
    channel = f"krabby-robot-state-{uuid.uuid4().hex}"
    peer = create_stm_sdk_virtual_peer(channel=channel)
    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd", lambda _ch, **_kw: peer.host_bus
    )
    monkeypatch.delenv("KRABBY_CAN_IFACE", raising=False)
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        yield sdk, peer, channel
    finally:
        sdk.close()
        peer.peer_bus.shutdown()


# --- each field against the host-build boards -----------------------------------------------


def test_joint_fields_follow_the_host_boards_motor_by_motor(live) -> None:
    sdk, peer, _channel = live
    values = {1: [(1000, 500), (2000, 1500), (3000, 2500)], 2: [(-7, 11), (-8, 22), (-9, 33)]}
    for leg_id, rows in values.items():
        for motor, (hall, pot) in enumerate(rows):
            peer.bridge.set_hall(peer.legs[leg_id], motor, hall)
            peer.bridge.set_pot(peer.legs[leg_id], motor, pot)
    duties = {1: (0.1, -0.2, 0.3), 2: (-0.15, 0.25, -0.35)}
    with _LegPump(peer):
        for leg_id, (j1, j2, j3) in duties.items():
            sdk.set_duty(leg_id, j1, j2, j3)

        def settled() -> bool:
            state = robot_state(sdk)
            return all(
                _joint(state, leg, j)["duty"] is not None
                and abs(_joint(state, leg, j)["duty"] - duties[leg][j - 1]) < 0.002
                for leg in (1, 2)
                for j in (1, 2, 3)
            )

        _wait(settled)
        for _ in range(20):  # a STATUS may land between the two reads: retry until they agree
            before = sdk.status
            state = robot_state(sdk)
            raw_status = sdk.status
            if before == raw_status:
                break
        else:
            raise AssertionError("no quiet moment between STATUS frames")

    for leg_id, rows in values.items():
        board = _board(state, leg_id)
        assert board["present"] is True
        assert board["stale"] is False
        assert board["bus"] == "vcan0"
        assert board["telemetry_age_s"] <= STALE_AFTER_S
        assert board["counts"]["telemetry"] > 0 and board["counts"]["status"] > 0
        for flag, value in board["node_flags"].items():
            assert value is bool(raw_status[leg_id][flag])
        assert board["uptime_ms"] == raw_status[leg_id]["uptime_ms"]
        for joint_id, (hall, pot) in enumerate(rows, start=1):
            joint = _joint(state, leg_id, joint_id)
            assert joint["name"] == "YHK"[joint_id - 1]
            assert (joint["hall"], joint["pot"]) == (hall, pot)
            assert joint["duty"] == pytest.approx(duties[leg_id][joint_id - 1], abs=0.002)
            assert joint["current_ma"] == raw_status[leg_id][f"J{joint_id}_CURRENT_MA"]
            assert joint["dac_code"] == raw_status[leg_id][f"J{joint_id}_DAC_CODE"]
            assert joint["position"] is None  # uncalibrated: NaN on the wire
            assert joint["board_cal_bit"] is False
            assert joint["homed_this_boot"] == "unknown"
    for absent in (3, 4, 5, 6):
        assert _board(state, absent)["present"] is False
        assert _board(state, absent)["stale"] is True
    assert "calibrated" not in set(_all_keys(state))
    json.dumps(state, allow_nan=False)


def test_firmware_version_comes_from_board_info(live) -> None:
    sdk, peer, _channel = live
    with _LegPump(peer):
        _wait(lambda: _board(robot_state(sdk), 1)["firmware"] is not None, timeout_s=4.0)
    firmware = _board(robot_state(sdk), 1)["firmware"]
    expected = VERSION_FILE.read_text().strip().split("-")[0]
    assert firmware["version"] == expected


def test_every_joint_field_and_the_bus_land_where_they_belong(clock) -> None:
    """Each per-joint field differs across J1..J3 and the legs sit on different buses."""
    sdk = KrabbyMCUCANSDK(virtual=True)
    joint_values = {
        1: dict(HALL=-5, DUTY=0.1, POT=100, FAULT=1, CALIBRATING=0, CALIBRATED=0, POSITION=0.25),
        2: dict(HALL=6, DUTY=-0.2, POT=200, FAULT=0, CALIBRATING=1, CALIBRATED=0, POSITION=float("nan")),
        3: dict(HALL=7, DUTY=0.3, POT=300, FAULT=0, CALIBRATING=0, CALIBRATED=1, POSITION=0.75),
    }
    status_values = {
        1: dict(ACTIVE=1, LOWER=1, UPPER=0, INHIBITED=0, DRIVER_FAULT=0, POT_STUCK=0, CURRENT_MA=101, DAC_CODE=11),
        2: dict(ACTIVE=0, LOWER=0, UPPER=1, INHIBITED=0, DRIVER_FAULT=1, POT_STUCK=0, CURRENT_MA=202, DAC_CODE=22),
        3: dict(ACTIVE=0, LOWER=0, UPPER=0, INHIBITED=1, DRIVER_FAULT=0, POT_STUCK=1, CURRENT_MA=303, DAC_CODE=33),
    }
    node_flags = {1: dict(READY=1, CMD_TIMEOUT=1), 2: dict(FAULT_LATCHED=1, SENSOR_ERROR=1)}
    buses = {1: "can0", 2: "can1"}
    for leg_id, bus in buses.items():
        telemetry = {f"J{j}_{k}": v for j, row in joint_values.items() for k, v in row.items()}
        status = {f"J{j}_{k}": v for j, row in status_values.items() for k, v in row.items()}
        status.update(node_flags[leg_id], uptime_ms=1000 * leg_id)
        clock.t = 0.0
        sdk._on_message(_encode(f"STATUS_{leg_id}", **status), channel=bus)  # noqa: SLF001
        clock.t = 0.02
        sdk._on_message(_encode(f"TELEMETRY_{leg_id}", **telemetry), channel=bus)  # noqa: SLF001
    clock.t = 0.05
    state = robot_state(sdk)

    for leg_id, bus in buses.items():
        board = _board(state, leg_id)
        assert board["bus"] == bus
        assert board["uptime_ms"] == 1000 * leg_id
        for flag, value in board["node_flags"].items():
            assert value is (node_flags[leg_id].get(flag, 0) == 1), flag
        for joint_id in (1, 2, 3):
            joint = _joint(state, leg_id, joint_id)
            tel, sta = joint_values[joint_id], status_values[joint_id]
            assert joint["hall"] == tel["HALL"]
            assert joint["pot"] == tel["POT"]
            assert joint["duty"] == pytest.approx(tel["DUTY"])
            assert joint["fault"] is (tel["FAULT"] == 1)
            assert joint["calibrating"] is (tel["CALIBRATING"] == 1)
            assert joint["board_cal_bit"] is (tel["CALIBRATED"] == 1)
            expected_position = None if joint_id == 2 else tel["POSITION"]
            assert joint["position"] == expected_position
            assert joint["current_ma"] == sta["CURRENT_MA"]
            assert joint["dac_code"] == sta["DAC_CODE"]
            for key, signal in (
                ("active", "ACTIVE"),
                ("lower", "LOWER"),
                ("upper", "UPPER"),
                ("inhibited", "INHIBITED"),
                ("driver_fault", "DRIVER_FAULT"),
                ("pot_stuck", "POT_STUCK"),
            ):
                assert joint[key] is (sta[signal] == 1), (leg_id, joint_id, key)
            assert joint["age_s"] == pytest.approx(0.03)  # TELEMETRY at 0.02
            assert joint["status_age_s"] == pytest.approx(0.05)  # STATUS at 0.0
    assert "calibrated" not in set(_all_keys(state))
    json.dumps(state, allow_nan=False)


# --- stale -----------------------------------------------------------------------------------


def test_a_board_is_stale_once_its_telemetry_is_older_than_150_ms(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._on_message(_encode("TELEMETRY_1", J1_HALL=1), channel="can0")  # noqa: SLF001 - at t=0
    assert _board(robot_state(sdk, now=0.149), 1)["stale"] is False
    assert _board(robot_state(sdk, now=STALE_AFTER_S), 1)["stale"] is False
    assert _board(robot_state(sdk, now=0.151), 1)["stale"] is True
    clock.t = 0.14
    sdk._on_message(_encode("STATUS_1", uptime_ms=140), channel="can0")  # noqa: SLF001
    assert _board(robot_state(sdk, now=0.151), 1)["stale"] is True, "STATUS never keeps a board fresh"
    clock.t = 0.151  # the default ``now`` reads the same clock as the stamps
    stale = _board(robot_state(sdk), 1)
    assert stale["stale"] is True
    assert stale["telemetry_age_s"] == pytest.approx(0.151)
    assert stale["joints"][0]["hall"] == 1, "a stale board keeps showing its last values"


def test_a_frozen_board_goes_stale_while_the_other_stays_fresh(live) -> None:
    sdk, peer, _channel = live
    with _LegPump(peer) as pump:
        _wait(lambda: not _board(robot_state(sdk), 2)["stale"])
        pump.active.discard(2)  # leg 2 stops sending; leg 1 keeps going
        time.sleep(0.2)
        state = robot_state(sdk)
        assert _board(state, 1)["stale"] is False
        frozen = _board(state, 2)
        assert frozen["stale"] is True
        assert frozen["present"] is True
        assert frozen["telemetry_age_s"] > STALE_AFTER_S
        assert frozen["joints"][0]["hall"] is not None
        later = _board(robot_state(sdk, now=state["now"] + 0.5), 2)
        assert later["telemetry_age_s"] == pytest.approx(frozen["telemetry_age_s"] + 0.5)


def test_undecodable_telemetry_never_refreshes_a_board(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._on_message(_encode("TELEMETRY_1", J1_HALL=5), channel="can0")  # noqa: SLF001
    for t in (0.05, 0.10, 0.15, 0.20):
        clock.t = t
        sdk._on_message(_msg(ids.telemetry_can_id(1), b"\x01\x02\x03"), channel="can0")  # noqa: SLF001
    state = robot_state(sdk)
    board = _board(state, 1)
    assert board["stale"] is True
    assert board["telemetry_age_s"] == pytest.approx(0.20)
    assert board["counts"]["telemetry"] == 1
    assert state["buses"]["can0"]["undecodable"] == 4


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_dead_receive_thread_shows_its_boards_stale(monkeypatch) -> None:
    telemetry = _encode("TELEMETRY_1", J1_HALL=9)

    class DyingBus:
        """Delivers one TELEMETRY, then its recv raises (the Notifier thread dies)."""

        channel_info = "dying"

        def __init__(self) -> None:
            self.calls = 0

        def recv(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                return telemetry
            raise OSError("bus went away")

        def fileno(self) -> int:
            return -1

        def shutdown(self) -> None:
            pass

    monkeypatch.setattr("firmware.stm.can_transport.open_socketcan_fd", lambda _ch, **_kw: DyingBus())
    monkeypatch.delenv("KRABBY_CAN_IFACE", raising=False)
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk.connect()
    try:
        _wait(lambda: robot_state(sdk)["buses"]["vcan0"]["receive_alive"] is False)
        assert _board(robot_state(sdk), 1)["present"] is True
        time.sleep(STALE_AFTER_S + 0.05)
        state = robot_state(sdk)
        assert _board(state, 1)["stale"] is True
        assert _board(state, 1)["joints"][0]["hall"] == 9
    finally:
        sdk.close()


# --- reboot ----------------------------------------------------------------------------------


def test_an_uptime_reset_sets_the_reboot_flag_on_that_board_only(live) -> None:
    sdk, peer, _channel = live
    with _LegPump(peer) as pump:
        _wait(lambda: (_board(robot_state(sdk), 2)["uptime_ms"] or 0) >= 300)
        assert _board(robot_state(sdk), 2)["rebooted"] is False
        pump.reboot(2)
        _wait(lambda: _board(robot_state(sdk), 2)["rebooted"])
        state = robot_state(sdk)
    assert _board(state, 2)["reboots"] == 1
    assert _board(state, 2)["last_reboot_age_s"] >= 0.0
    assert _board(state, 1)["rebooted"] is False
    assert _board(state, 1)["reboots"] == 0


def test_the_u32_uptime_wrap_is_not_a_reboot(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    for uptime in ((1 << 32) - 100, 50, 30):
        sdk._on_message(_encode("STATUS_3", uptime_ms=uptime), channel="can0")  # noqa: SLF001
    board = _board(robot_state(sdk), 3)
    assert board["reboots"] == 1, "the wrap is not a reboot; 50 -> 30 is"


# --- IMU slots -------------------------------------------------------------------------------


def test_both_imu_slots_read_invalid_with_no_placeholder_values(live) -> None:
    sdk, peer, _channel = live
    with _LegPump(peer):
        _wait(lambda: not _board(robot_state(sdk), 1)["stale"])
        imu = robot_state(sdk)["imu"]
    assert set(imu) == {"zed", "separate"}
    for slot in imu.values():
        assert slot == {
            "valid": False,
            "frame": None,
            "values": None,
            "sample_time": None,
            "receive_time": None,
        }


# --- foreign frames ---------------------------------------------------------------------------


def _foreign_frames() -> list[tuple[str, int, bytes]]:
    duty_id, duty = codec.encode_set_duty(codec.set_duty_values_flat((0.0,) * 18))
    cal_id, cal = codec.encode_calibrate(1, 2)
    req_id, req = codec.encode_config_request(1, 7, ids.CONFIG_OP_GET, 0, 1, 0)
    return [("SET_DUTY", duty_id, duty), ("CALIBRATE_1", cal_id, cal), ("CONFIG_REQUEST_1", req_id, req)]


def test_another_senders_frames_raise_the_event_and_the_sdks_own_never_do(live) -> None:
    import can

    sdk, _peer, channel = live
    # The SDK's own sends of every frame type the boards act on.
    sdk.set_duty(1, 0.2, 0.0, 0.0)
    sdk.send_calibration(1, 1)
    with pytest.raises(mcu_can.ConfigTimeoutError):
        sdk.config_get(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT, timeout_s=0.05)
    sdk.stop()
    time.sleep(0.1)
    assert sdk.foreign_frames_since(0).events == ()

    other = open_virtual_fd_bus(channel)
    try:
        for _name, frame_id, data in _foreign_frames():
            can_transport.send_fd_frame(other, frame_id, data)
        # Error frames whose ids equal SET_DUTY and CALIBRATE_1 are never foreign frames.
        for error_id in (0x100, 0x181):
            other.send(can.Message(arbitration_id=error_id, is_error_frame=True, is_extended_id=False))
        _wait(lambda: sdk.foreign_frames_since(0).last_seq >= 3)
        time.sleep(0.1)
    finally:
        other.shutdown()

    got = sdk.foreign_frames_since(0)
    assert [(e.name, e.channel, e.leg_id) for e in got.events] == [
        ("SET_DUTY", "vcan0", None),
        ("CALIBRATE_1", "vcan0", 1),
        ("CONFIG_REQUEST_1", "vcan0", 1),
    ]
    assert [e.seq for e in got.events] == [1, 2, 3]
    assert got.dropped == 0
    assert sdk.foreign_frames_since(got.last_seq).events == ()
    state = robot_state(sdk)
    assert state["foreign"]["total"] == 3
    assert state["foreign"]["last"]["frame"] == "CONFIG_REQUEST_1"
    assert state["buses"]["vcan0"]["error_frames"] == 2
    assert state["sent"]["nothing_sent_since_start"] is False
    assert state["sent"]["buses"]["vcan0"]["grid"][0] == [0.0, 0.0, 0.0]


def test_error_frames_are_dropped_before_any_id_match(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    telemetry_id = ids.telemetry_can_id(1)
    for error_id in (ids.CAN_ID_SET_DUTY, ids.calibrate_can_id(1), telemetry_id):
        sdk._on_message(_msg(error_id, b"\x00" * 8, is_error_frame=True), channel="can0")  # noqa: SLF001
    state = robot_state(sdk)
    assert state["foreign"]["total"] == 0
    assert _board(state, 1)["counts"]["telemetry"] == 0
    assert _board(state, 1)["present"] is False
    assert state["buses"]["can0"]["error_frames"] == 3


def test_foreign_events_report_what_the_bounded_queue_dropped(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    _name, frame_id, data = _foreign_frames()[0]
    for _ in range(mcu_can.FOREIGN_EVENTS_KEPT + 6):
        sdk._on_message(_msg(frame_id, data), channel="can1")  # noqa: SLF001
    got = sdk.foreign_frames_since(0)
    assert len(got.events) == mcu_can.FOREIGN_EVENTS_KEPT
    assert got.dropped == 6
    assert got.last_seq == mcu_can.FOREIGN_EVENTS_KEPT + 6
    assert got.events[0].seq == 7
    later = sdk.foreign_frames_since(got.last_seq - 2)
    assert [e.seq for e in later.events] == [got.last_seq - 1, got.last_seq]
    assert later.dropped == 0


# --- what was sent ---------------------------------------------------------------------------


def test_sent_shows_nothing_until_a_set_duty_goes_out(clock) -> None:
    class Bus:
        def send(self, _msg) -> None:
            pass

    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [Bus()]  # noqa: SLF001
    sdk._buses_by_channel = {"can0": sdk._buses[0]}  # noqa: SLF001
    assert robot_state(sdk)["sent"] == {"nothing_sent_since_start": True, "buses": {}}
    clock.t = 2.0
    sdk.set_duty(3, 0.5, 0.0, -0.25)
    clock.t = 2.5
    sent = robot_state(sdk)["sent"]
    assert sent["nothing_sent_since_start"] is False
    assert sent["buses"]["can0"]["grid"][2] == [0.5, 0.0, -0.25]
    assert sent["buses"]["can0"]["age_s"] == pytest.approx(0.5)


def test_periods_and_kernel_stamps_come_from_consecutive_frames(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._on_message(_encode("TELEMETRY_2", J1_HALL=1), channel="can1")  # noqa: SLF001
    first = _board(robot_state(sdk), 2)
    assert first["telemetry_period_s"] is None
    clock.t = 0.07
    sdk._on_message(_encode("TELEMETRY_2", J1_HALL=2), channel="can1")  # noqa: SLF001
    clock.t = 0.08
    sdk._on_message(_encode("STATUS_2", uptime_ms=80), channel="can1")  # noqa: SLF001
    board = _board(robot_state(sdk), 2)
    assert board["telemetry_period_s"] == pytest.approx(0.07)
    assert board["status_period_s"] is None
    assert board["counts"]["telemetry"] == 2
    stamp = sdk.rx_snapshot().stamps[(2, "telemetry")]
    assert (stamp.mono, stamp.prev_mono, stamp.kernel, stamp.channel) == (0.07, 0.0, 1.0e9, "can1")
    clock.t = 0.10
    sdk._on_message(_encode("TELEMETRY_2", J1_HALL=3), channel="can1")  # noqa: SLF001
    assert _board(robot_state(sdk), 2)["telemetry_period_s"] == pytest.approx(0.03)


def test_a_failed_send_is_not_recorded_as_sent(clock) -> None:
    class Bus:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def send(self, _msg) -> None:
            if self.fail:
                raise OSError("No buffer space available")

    sdk = KrabbyMCUCANSDK(virtual=True)
    can0, can1 = Bus(False), Bus(True)
    sdk._buses = [can0, can1]  # noqa: SLF001
    sdk._buses_by_channel = {"can0": can0, "can1": can1}  # noqa: SLF001
    assert sdk.stop() == ["can1"]
    with pytest.raises(mcu_can.CanSendError):
        sdk.set_duty(1, 0.3, 0.0, 0.0)
    sent = robot_state(sdk)["sent"]
    assert set(sent["buses"]) == {"can0"}
    assert sent["buses"]["can0"]["grid"][0] == [0.3, 0.0, 0.0]


def test_a_malformed_board_info_is_counted_not_fatal(clock) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._on_message(_msg(ids.board_info_can_id(1), b"\x01\x02\x03"), channel="can0")  # noqa: SLF001
    state = robot_state(sdk)
    assert state["buses"]["can0"]["undecodable"] == 1
    assert _board(state, 1)["firmware"] is None
    assert _board(state, 1)["present"] is False


@pytest.mark.parametrize(
    ("gap_s", "uptime_after", "rebooted"),
    [
        (25.0, 2_000, True),  # back after a gap with uptime lower: a reboot
        (2.0, 3_050, False),  # a receive stall (frames queued) is never a reboot
        (0.05, 3_050, False),  # the normal 50 ms step
        (25.0, 20_000, False),  # known limit: a power cycle in a gap with uptime above 3 s
    ],
)
def test_only_uptime_going_backwards_is_a_reboot(clock, gap_s, uptime_after, rebooted) -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._on_message(_encode("STATUS_4", uptime_ms=3_000), channel="can1")  # noqa: SLF001
    clock.t = gap_s
    sdk._on_message(_encode("STATUS_4", uptime_ms=uptime_after), channel="can1")  # noqa: SLF001
    assert _board(robot_state(sdk), 4)["rebooted"] is rebooted
