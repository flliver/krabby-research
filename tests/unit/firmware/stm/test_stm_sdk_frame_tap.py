"""The SDK's frame tap (P2 B3): every frame received and sent reaches the sink, raw.

Run on B2's in-process rig through a real ``KrabbyMCUCANSDK``. A sink that raises must never
reach the receive thread (python-can's Notifier dies on a listener exception).
"""

from __future__ import annotations

import threading
import time

import can

from firmware.sim.desk_rig import in_process_rig
from firmware.stm import codec, ids
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.robot_state import robot_state


def _wait(predicate, timeout_s: float = 3.0) -> None:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met before timeout")


class _Rows:
    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.lock = threading.Lock()

    def __call__(self, *row) -> None:
        with self.lock:
            self.rows.append(row)

    def of(self, direction: str) -> list[tuple]:
        with self.lock:
            return [r for r in self.rows if r[0] == direction]


def test_rx_and_tx_frames_reach_the_sink_with_the_sdk_stamps() -> None:
    rows = _Rows()
    with in_process_rig("bench") as rig:
        sdk = KrabbyMCUCANSDK(interfaces=("can0", "can1"))
        sdk.set_frame_sink(rows)
        sdk.connect()
        try:
            _wait(lambda: {r[1] for r in rows.of("rx")} == {"can0", "can1"})
            before = time.monotonic()
            sdk.set_duties((0.01,) * 18)
            after = time.monotonic()
            tx = rows.of("tx")
            assert sorted(r[1] for r in tx) == ["can0", "can1"]  # one SET_DUTY per bus
            for direction, channel, can_id, data, is_fd, brs, is_error, mono in tx:
                assert can_id == ids.CAN_ID_SET_DUTY
                assert is_fd and not is_error
                assert isinstance(data, bytes)
                assert before <= mono <= after
                name, fields = codec.decode_frame(can_id, data)
                assert name == "SET_DUTY"
                assert abs(fields["L1_J1"] - 0.01) < 1e-3
            # The stamp each rx row carries is the one B1's robot state ages from.
            _wait(lambda: robot_state(sdk)["boards"][0]["present"])
            stamp = sdk.rx_snapshot().stamps[(1, "telemetry")]
            rx = [r for r in rows.of("rx") if ids.telemetry_leg_id_from_frame(r[2]) == 1]
            assert any(r[7] == stamp.mono and r[1] == stamp.channel for r in rx)
            # A config request goes through the other send path, on its leg's bus.
            sdk.config_get(2, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT, timeout_s=1.0)
            config = [r for r in rows.of("tx") if r[2] != ids.CAN_ID_SET_DUTY]
            assert len(config) == 1 and config[0][1] == ids.leg_bus(2)
            replies = [r for r in rows.of("rx") if ids.config_reply_leg_id_from_frame(r[2]) == 2]
            assert replies, "the CONFIG_REPLY came in through the tap"
        finally:
            sdk.close()
        assert rig is not None


def test_error_frames_reach_the_sink_before_the_sdk_drops_them() -> None:
    rows = _Rows()
    sdk = KrabbyMCUCANSDK(interfaces=("can0",))
    sdk.set_frame_sink(rows)
    msg = can.Message(arbitration_id=ids.CAN_ID_SET_DUTY, is_error_frame=True, data=b"\x01\x02")
    sdk._on_message(msg, channel="can0")  # noqa: SLF001 - the receive callback itself
    assert rows.rows[0][0] == "rx" and rows.rows[0][6] is True
    assert sdk.rx_snapshot().error_frames == {"can0": 1}
    assert sdk.rx_snapshot().foreign_total == 0  # still dropped before any id match


def test_a_raising_sink_never_kills_receiving() -> None:
    calls = {"n": 0}

    def bad_sink(*_row) -> None:
        calls["n"] += 1
        raise RuntimeError("sink broke")

    with in_process_rig("one") as _rig:
        sdk = KrabbyMCUCANSDK(interfaces=("vcan0",))
        sdk.set_frame_sink(bad_sink)
        sdk.connect()
        try:
            _wait(lambda: calls["n"] > 20)
            sdk.set_duties((0.0,) * 18)  # the send path survives it too
            first = sdk.rx_snapshot().stamps[(1, "telemetry")].count
            _wait(lambda: sdk.rx_snapshot().stamps[(1, "telemetry")].count > first + 3)
            snap = sdk.rx_snapshot()
            assert all(snap.receive_alive.values())
            assert snap.sink_errors >= calls["n"] - 1
            assert not robot_state(sdk)["boards"][0]["stale"]
        finally:
            sdk.close()


def test_no_sink_changes_nothing() -> None:
    with in_process_rig("one") as _rig:
        sdk = KrabbyMCUCANSDK(interfaces=("vcan0",))
        sdk.connect()
        try:
            _wait(lambda: robot_state(sdk)["boards"][0]["present"])
            sdk.set_duties((0.0,) * 18)
            assert sdk.rx_snapshot().sink_errors == 0
        finally:
            sdk.close()


def test_tx_rows_carry_the_brs_actually_sent_and_a_failed_send_has_no_row(monkeypatch) -> None:
    import pytest

    from firmware.sim.desk_rig import _open_virtual
    from firmware.stm import can_transport
    from firmware.stm.mcu_can import CanSendError

    real_send = can_transport.send_fd_frame
    for brs_env, expected in (("0", False), ("1", True)):
        monkeypatch.setenv("KRABBY_CAN_BRS", brs_env)
        with in_process_rig("one") as rig:
            capture = _open_virtual(rig.channels["vcan0"])
            sdk = KrabbyMCUCANSDK(interfaces=("vcan0",))
            rows = _Rows()
            sdk.set_frame_sink(rows)
            sdk.connect()
            try:
                sdk.set_duties((0.01,) + (0.0,) * 17)
                _wait(lambda: rows.of("tx"))
                (row,) = rows.of("tx")
                assert row[5] is expected
                deadline = time.monotonic() + 3.0
                sent = None
                while sent is None and time.monotonic() < deadline:
                    msg = capture.recv(timeout=0.1)
                    if msg is not None and msg.arbitration_id == row[2] and bytes(msg.data) == row[3]:
                        sent = msg
                assert sent is not None and sent.bitrate_switch is expected
                sdk.config_get(1, 1, 0)  # the other send path (CONFIG_REQUEST, CALIBRATE)
                config_rows = [r for r in rows.of("tx") if r[2] != row[2]]
                assert config_rows and all(r[5] is expected for r in config_rows)
                n_tx = len(rows.of("tx"))

                def failing(*_a, **_k):
                    raise can.CanError("send failed (test)")

                monkeypatch.setattr(can_transport, "send_fd_frame", failing)
                with pytest.raises(CanSendError):
                    sdk.set_duties((0.02,) + (0.0,) * 17)
                with pytest.raises(Exception):
                    sdk.config_get(1, 1, 0)
                assert len(rows.of("tx")) == n_tx, "a failed send writes no tx row"
            finally:
                monkeypatch.setattr(can_transport, "send_fd_frame", real_send)
                sdk.close()
                capture.shutdown()
