"""Linux SocketCAN: virtual CLI SET_DUTY visible on a real vcan interface."""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path

import pytest

from firmware.stm import codec, ids
from firmware.stm.mcu_can import KrabbyMCUCANSDK

REPO_ROOT = Path(__file__).resolve().parents[3]
VCAN_LIFECYCLE = REPO_ROOT / "firmware" / "stm" / "scripts" / "vcan0-lifecycle.sh"
VCAN_IFACE = "vcan_stm_pytest"

pytestmark = pytest.mark.socketcan

SET_DUTY_LENGTH = 36
_SET_DUTY_PAYLOAD = (500).to_bytes(2, "little", signed=True) + b"\x00" * 34


def _lifecycle_env() -> dict[str, str]:
    env = os.environ.copy()
    env["KRABBY_CAN_IFACE"] = VCAN_IFACE
    return env


@pytest.fixture(scope="module")
def vcan_up():
    if platform.system() != "Linux":
        pytest.skip("SocketCAN tests require Linux")
    if not VCAN_LIFECYCLE.is_file():
        pytest.skip(f"missing {VCAN_LIFECYCLE}")
    env = _lifecycle_env()
    try:
        subprocess.run(
            [str(VCAN_LIFECYCLE), "up"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or "") + (exc.stdout or "")
        pytest.skip(f"cannot create {VCAN_IFACE} (need vcan + ip link; often sudo): {err.strip()}")
    yield VCAN_IFACE
    subprocess.run(
        [str(VCAN_LIFECYCLE), "down"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("brs", [True, False], ids=["brs_on", "brs_off"])
def test_sdk_set_duty_tx_on_socketcan_vcan(vcan_up: str, monkeypatch, brs: bool) -> None:
    """KRABBY_CAN_BRS=0 (Orin mttcan) clears BRS on the wire; IDs stay 11-bit either way."""
    import can

    monkeypatch.setenv("KRABBY_CAN_BRS", "1" if brs else "0")

    rx = can.interface.Bus(
        channel=vcan_up,
        interface="socketcan",
        fd=True,
        bitrate=1_000_000,
        data_bitrate=5_000_000,
        receive_own_messages=True,
    )
    received: list[can.Message] = []
    notifier = can.Notifier(rx, [received.append])
    try:
        sdk = KrabbyMCUCANSDK(virtual=True, interfaces=(vcan_up,))
        sdk.connect()
        sdk.set_duty(1, 0.5, 0.0, 0.0)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not received:
            time.sleep(0.02)
        sdk.close()
    finally:
        notifier.stop()
        rx.shutdown()

    assert received, f"no frames on {vcan_up}"
    msg = next(m for m in received if m.arbitration_id == ids.set_duty_can_id())
    assert msg.is_fd is True
    assert msg.bitrate_switch is brs
    assert msg.is_extended_id is False  # the boards filter 11-bit standard IDs
    # SocketCAN FD may pad msg.data to the next DLC bucket (e.g. 48); krabby.dbc SET_DUTY is 36 bytes.
    payload = bytes(msg.data)[:SET_DUTY_LENGTH]
    assert len(payload) == SET_DUTY_LENGTH
    assert payload == _SET_DUTY_PAYLOAD
    _, encoded = codec.encode_set_duty(
        codec.set_duty_values_from_grid(((0.5, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 5)
    )
    assert payload == encoded

def test_hal_stm_sdk_scales_duty_and_zeros_on_close(vcan_up: str, monkeypatch) -> None:
    """Jetson HAL adapter on vcan: full command -> max_duty on the wire; close() ends with zeros."""
    import can
    import numpy as np

    from hal.client.data_structures.hardware import JointCommand
    from hal.server.jetson.krabby_stm_mcusdk import KrabbyStmMCUSDK
    from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION

    monkeypatch.setenv("KRABBY_CAN_IFACE", vcan_up)
    names = KRABBY_HEX_DEFINITION.get_mcu_joints()
    positions = np.zeros(len(names), dtype=np.float32)
    positions[0] = 1.0  # full command on the first MCU joint (L1_J1)

    rx = can.interface.Bus(
        channel=vcan_up,
        interface="socketcan",
        fd=True,
        bitrate=1_000_000,
        data_bitrate=5_000_000,
        receive_own_messages=True,
    )
    received: list[can.Message] = []
    notifier = can.Notifier(rx, [received.append])
    try:
        sdk = KrabbyStmMCUSDK(mcu_joints=names, virtual=True, max_duty=0.3)
        sdk.apply_command(
            JointCommand(
                _joint_positions=positions,
                timestamp_ns=1,
                observation_timestamp_ns=1,
                joint_names=names,
            )
        )
        sdk.close()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(received) < 2:
            time.sleep(0.02)
    finally:
        notifier.stop()
        rx.shutdown()

    duty = [bytes(m.data)[:SET_DUTY_LENGTH] for m in received if m.arbitration_id == ids.set_duty_can_id()]
    assert len(duty) == 2, f"expected the command and the closing zero, got {len(duty)} frames"
    assert duty[0][0:2] == (300).to_bytes(2, "little", signed=True)
    assert not any(duty[0][2:])
    assert duty[-1] == b"\x00" * SET_DUTY_LENGTH
