"""Foreign-frame events on a real SocketCAN interface: the desktop's ``vcan0``.

The SDK's own socket never receives what it sent (SocketCAN ``recv_own_msgs`` is off), so a
``SET_DUTY``, ``CALIBRATE_n`` or ``CONFIG_REQUEST_n`` arriving on it came from another
socket. This shows that on the kernel's own loopback, which the in-process unit tests can't:
the HAL's frames never raise the event, error frames never do, and another socket's do.

Uses an existing ``vcan0`` only: it never creates an interface and refuses any other name,
so it never touches ``can0`` or ``can1``. It isn't run by the gating CI (``tests/unit``).
"""

from __future__ import annotations

import os
import platform
import subprocess
import time

import pytest

from firmware.stm import can_transport, codec, ids
from firmware.stm.mcu_can import ConfigTimeoutError, KrabbyMCUCANSDK

pytestmark = pytest.mark.socketcan

CHANNEL = "vcan0"


@pytest.fixture
def vcan0(monkeypatch) -> str:
    if platform.system() != "Linux":
        pytest.skip("SocketCAN tests require Linux")
    link = subprocess.run(
        ["ip", "-details", "link", "show", CHANNEL], capture_output=True, text=True, check=False
    )
    if link.returncode != 0 or " vcan " not in link.stdout or "UP" not in link.stdout:
        pytest.skip(f"{CHANNEL} is not an up vcan interface (create it: needs sudo)")
    assert CHANNEL == "vcan0"  # the only interface this test may open
    monkeypatch.setenv("KRABBY_CAN_IFACE", CHANNEL)
    monkeypatch.setenv("KRABBY_CAN_BRS", "0")
    assert can_transport.interfaces_for_mode(virtual=True) == (CHANNEL,)
    return CHANNEL


def _other_socket(channel: str):
    import can

    assert channel == "vcan0"
    return can.interface.Bus(channel=channel, interface="socketcan", fd=True)


def _wait(predicate, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


def test_only_another_sockets_frames_raise_the_foreign_event(vcan0: str) -> None:
    import can

    from hal.server.jetson.krabby_stm_mcusdk import KrabbyStmMCUSDK
    from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION

    hal = KrabbyStmMCUSDK(mcu_joints=KRABBY_HEX_DEFINITION.get_mcu_joints(), virtual=True)
    other = _other_socket(vcan0)
    second_sdk = KrabbyMCUCANSDK(interfaces=(vcan0,))
    try:
        # The HAL's own frames, every type the boards act on: no event.
        from hal.client.data_structures.hardware import JointCommand
        import numpy as np

        names = KRABBY_HEX_DEFINITION.get_mcu_joints()
        hal.apply_command(
            JointCommand(
                _joint_positions=np.zeros(len(names), dtype=np.float32),
                timestamp_ns=1,
                observation_timestamp_ns=1,
                joint_names=names,
            )
        )
        hal._sdk.send_calibration(1, 1)  # noqa: SLF001
        with pytest.raises(ConfigTimeoutError):
            hal._sdk.config_get(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT, timeout_s=0.05)  # noqa: SLF001
        hal.stop()
        time.sleep(0.2)
        assert hal.foreign_frames_since(0).events == ()
        assert hal.robot_state()["sent"]["buses"][vcan0]["grid"] == [[0.0, 0.0, 0.0]] * 6

        # Error frames whose ids equal SET_DUTY and CALIBRATE_1: counted, never foreign.
        for error_id in (ids.CAN_ID_SET_DUTY, ids.calibrate_can_id(1)):
            other.send(
                can.Message(
                    arbitration_id=error_id, is_error_frame=True, is_extended_id=False, data=bytes(8)
                )
            )
        _wait(lambda: hal.robot_state()["buses"][vcan0]["error_frames"] >= 2)
        assert hal.foreign_frames_since(0).events == ()

        # Another socket's SET_DUTY, CALIBRATE_1 and CONFIG_REQUEST_1: one event each.
        duty_id, duty = codec.encode_set_duty(codec.set_duty_values_flat((0.0,) * 18))
        cal_id, cal = codec.encode_calibrate(1, 2)
        req_id, req = codec.encode_config_request(1, 9, ids.CONFIG_OP_GET, 0, 1, 0)
        for frame_id, data in ((duty_id, duty), (cal_id, cal), (req_id, req)):
            can_transport.send_fd_frame(other, frame_id, data)
        _wait(lambda: hal.foreign_frames_since(0).last_seq >= 3)

        # A second SDK in the same process is another socket too.
        second_sdk.connect()
        second_sdk.stop()
        _wait(lambda: hal.foreign_frames_since(0).last_seq >= 4)
        time.sleep(0.1)

        got = hal.foreign_frames_since(0)
        assert [(e.name, e.channel, e.leg_id) for e in got.events] == [
            ("SET_DUTY", vcan0, None),
            ("CALIBRATE_1", vcan0, 1),
            ("CONFIG_REQUEST_1", vcan0, 1),
            ("SET_DUTY", vcan0, None),
        ]
        assert got.dropped == 0
        assert all(e.kernel is not None for e in got.events)
        state = hal.robot_state()
        assert state["foreign"]["total"] == 4
        assert state["buses"][vcan0]["error_frames"] == 2
        assert state["buses"][vcan0]["receive_alive"] is True
        assert [b["counts"]["telemetry"] for b in state["boards"]] == [0] * 6
    finally:
        second_sdk.close()
        other.shutdown()
        hal.close()
    assert os.environ["KRABBY_CAN_IFACE"] == "vcan0"
