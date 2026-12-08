"""Round 7 item 3: the Isaac fullsim serial_sdk transport connects (D-1).

``start_serial_sdk_session`` builds the HAL ``KrabbyMCUSDK`` whose ``connect()`` waits for
a FRONT telemetry frame received after its pause. The three-board sim emits telemetry only
when its owner ticks it, so the caller must keep ticking while ``connect()`` runs.

This drives ``start_serial_sdk_session`` against the real ``libkrabby_host`` three-board
firmware with a core that does what ``ThreeBoardRobotCore`` does minus Isaac physics:
``reset()`` = boot + three-board loop + ``firmware_setup()``;
``tick_firmware_without_physics()`` = ``advance_millis(10)`` + ``firmware_loop_once()``.
No Isaac. Skips when the host library is not built or zmq is missing (``hal.server``
imports zmq).
"""

from __future__ import annotations

import os
import time

import pytest

from firmware.sim.host_bridge import HostLibraryNotBuiltError, load_host_bridge
from tests.integration.firmware.test_mcu_sdk_pty_jog import _fast_connect_sleep

pytestmark = pytest.mark.skipif(not hasattr(os, "openpty"), reason="PTY requires Unix")

SESSION_UP_WITHIN_S = 8.0


class _TickingCore:
    """The firmware half of ``ThreeBoardRobotCore``: no articulation, no physics."""

    def __init__(self, bridge) -> None:
        self.bridge = bridge
        self.ticks = 0

    def reset(self) -> None:
        from firmware.sim.three_board_boot import boot_three_board_emulators

        boot_three_board_emulators(self.bridge)
        self.bridge.enable_three_board_firmware_loop(True)
        self.bridge.firmware_setup()

    def tick_firmware_without_physics(self) -> None:
        self.ticks += 1
        self.bridge.advance_millis(10)
        self.bridge.firmware_loop_once()

    def command_pwm_for_actuator(self, firmware_actuator_id: str) -> int:
        return int(self.bridge.three_board_actuator_command_pwm(firmware_actuator_id))


@pytest.fixture
def core():
    pytest.importorskip("zmq")  # hal.server imports zmq
    pytest.importorskip("serial")
    try:
        bridge = load_host_bridge()
    except HostLibraryNotBuiltError as exc:
        pytest.skip(str(exc))
    return _TickingCore(bridge)


def test_start_serial_sdk_session_connects_while_the_caller_ticks(core, monkeypatch):
    from hal.server.isaac.firmware_serial_loop import start_serial_sdk_session
    from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION

    _fast_connect_sleep(monkeypatch)
    started = time.monotonic()
    _loop, session = start_serial_sdk_session(
        core, KRABBY_HEX_DEFINITION, connect_timeout_s=10.0
    )
    try:
        elapsed = time.monotonic() - started
        assert elapsed < SESSION_UP_WITHIN_S, f"session took {elapsed:.1f} s"
        assert core.ticks > 0
        assert session.hal_krabby_sdk.is_connected()
        joints = session.hal_krabby_sdk._mcu.joints  # noqa: SLF001
        assert any(joints.get(name) is not None for name in ("FLHY", "RLHY", "RRHY")), (
            f"no FLHY/RLHY/RRHY joint in telemetry: {sorted(joints)}"
        )
    finally:
        session.close()
