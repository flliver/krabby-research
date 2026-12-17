"""Jetson HAL SDK: 18-joint commands to STM CAN-FD duties."""

from __future__ import annotations

import logging
from typing import Any

from hal.client.data_structures.hardware import JointCommand
from firmware.stm import robot_state as _robot_state
from firmware.stm.mcu_can import ForeignFrames, KrabbyMCUCANSDK

logger = logging.getLogger(__name__)

_DUTY_MIN = -1.0
_DUTY_MAX = 1.0


def _clamp_duty(value: float) -> float:
    if value < _DUTY_MIN:
        return _DUTY_MIN
    if value > _DUTY_MAX:
        return _DUTY_MAX
    return float(value)


class KrabbyStmMCUSDK:
    """Maps HAL ``JointCommand`` duties [-1, 1] to ``KrabbyMCUCANSDK.set_duties``.

    Each duty is clamped to [-1, 1], then scaled by ``max_duty``, so full stick
    sends ``±max_duty``.
    """

    def __init__(
        self,
        mcu_joints: tuple[str, ...],
        *,
        virtual: bool = False,
        auto_connect: bool = True,
        max_duty: float = 1.0,
        run_log: Any = None,
    ) -> None:
        if len(mcu_joints) != 18:
            raise ValueError(
                f"mcu_joints must have 18 names (STM expects 18 duties), got {len(mcu_joints)}"
            )
        max_duty = float(max_duty)
        if not 0.0 < max_duty <= 1.0:
            raise ValueError(f"max_duty must be in (0, 1], got {max_duty!r}")
        self._mcu_joints = mcu_joints
        self._max_duty = max_duty
        self._sdk = KrabbyMCUCANSDK(virtual=virtual)
        self._bus_up = False
        # The run log (``firmware.stm.run_log``), when configured: it taps every frame from
        # before connect. It never raises; a failure here only loses the log, never the SDK.
        self._run_log = run_log
        if run_log is not None:
            try:
                run_log.attach_sdk(self._sdk)
            except Exception:  # noqa: BLE001
                logger.warning("run log: could not attach to the CAN SDK", exc_info=True)

        logger.info(
            "KrabbyStmMCUSDK initialized (virtual=%s, auto_connect=%s, max_duty=%.2f)",
            virtual,
            auto_connect,
            max_duty,
        )
        if auto_connect:
            self.connect()

    def connect(self) -> bool:
        if self._bus_up:
            logger.warning("STM CAN SDK already connected")
            return True
        self._sdk.connect()
        self._bus_up = True
        logger.info("STM CAN SDK connected")
        if self._run_log is not None:
            try:
                self._run_log.sdk_connected(self._sdk.rx_snapshot().channels)
            except Exception:  # noqa: BLE001
                logger.warning("run log: could not record the CAN interfaces", exc_info=True)
        return True

    def _has_leg_telemetry(self) -> bool:
        telem = self._sdk.telemetry
        return any(fields for fields in telem.values())

    def is_connected(self) -> bool:
        """True after connect and at least one leg has reported telemetry."""
        if not self._bus_up:
            return False
        return self._has_leg_telemetry()

    def robot_state(self, now: float | None = None) -> dict[str, Any]:
        """The boards' state from their latest frames (``firmware.stm.robot_state``); sends nothing."""
        return _robot_state.robot_state(self._sdk, now)

    def all_buses_virtual(self) -> bool:
        """True when connected and every CAN bus passed the desk rig's virtual-only guard.

        Gates the rig-only hooks (the rig's IMU frames, the stand-in camera)."""
        return self._bus_up and self._sdk.rig_imu_accepted

    def foreign_frames_since(self, seq: int = 0) -> ForeignFrames:
        """SET_DUTY, CALIBRATE and CONFIG_REQUEST frames another sender put on the bus."""
        return self._sdk.foreign_frames_since(seq)

    @property
    def can_sdk(self) -> KrabbyMCUCANSDK:
        """The CAN SDK itself, for the bus owner (``--control-core``), which makes every send."""
        return self._sdk

    @property
    def max_duty(self) -> float:
        return self._max_duty

    def duties_for(self, command: JointCommand) -> tuple[float, ...]:
        """The 18 wire duties *command* maps to: each clamped to [-1, 1], times ``max_duty``."""
        cmd_dict = command.to_positions_dict()
        duties: list[float] = []
        for name in self._mcu_joints:
            if name not in cmd_dict:
                raise ValueError(
                    f"command must contain key {name!r} (and all names in mcu_joints)"
                )
            duties.append(_clamp_duty(float(cmd_dict[name])) * self._max_duty)
        return tuple(duties)

    def apply_command(self, command: JointCommand) -> None:
        if not self._bus_up:
            raise RuntimeError("STM CAN SDK is not connected. Call connect() first.")

        duties = self.duties_for(command)
        self._sdk.set_duties(duties)
        logger.debug(
            "KrabbyStmMCUSDK: set_duties for %d joints (timestamp_ns=%s)",
            len(duties),
            command.timestamp_ns,
        )

    def stop(self) -> None:
        """Send all-zero duties on every bus that still works (best effort)."""
        if not self._bus_up:
            return
        failed = self._sdk.stop()
        if failed:
            logger.error("STM CAN SDK: zero SET_DUTY not sent on %s", ", ".join(failed))

    def close(self) -> None:
        try:
            self.stop()
        except Exception:
            logger.error("STM CAN SDK: zeroing duties on close failed", exc_info=True)
        self._sdk.close()
        self._bus_up = False
        logger.info("STM CAN SDK connection closed")