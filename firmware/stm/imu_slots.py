"""The robot state's two IMU slots, and the desk rig's IMU frame (P2 B2).

``ImuSlots`` holds the latest sample per slot (``zed``, ``separate``) with the keys B1 fixed:
``valid``, ``frame``, ``values``, ``sample_time``, ``receive_time``. Until something writes a
slot it reads invalid and empty (never placeholder zeros). ``KrabbyMCUCANSDK`` owns one
(``sdk.imu``); ``firmware.stm.robot_state`` reads it. P2b's real IMU sources write here too.

On the desk the rig sends IMU samples as rig-only CAN frames (``RIG_IMU_IDS``), which the SDK
decodes only when every bus it opened is virtual (``firmware.sim.rig_guard``). On real buses
those ids are ignored like any id the SDK doesn't know. The value fields are the rig's guess
at P2b's; P2b's plan owns the final schema.
"""

from __future__ import annotations

import math
import struct
import threading
from typing import Any

IMU_SLOTS = ("zed", "separate")

# Rig-only ids, free in krabby.dbc and outside every id block the SDK matches.
RIG_IMU_IDS = {0x7E0: "zed", 0x7E1: "separate"}
RIG_IMU_ID_BY_SLOT = {slot: can_id for can_id, slot in RIG_IMU_IDS.items()}

# Frame names a rig IMU frame can carry, by code.
RIG_IMU_FRAMES = {1: "rig_body"}
_FRAME_CODE = {name: code for code, name in RIG_IMU_FRAMES.items()}

# sample_time (f64, host monotonic s), valid (u8), frame code (u8), roll, pitch (rad),
# gyro x/y/z (rad/s), accel x/y/z (m/s^2) as f32. 42 bytes, padded to the FD length 48.
_RIG_IMU_STRUCT = struct.Struct("<dBB8f")
RIG_IMU_FRAME_LEN = 48


def empty_slot() -> dict[str, Any]:
    return {"valid": False, "frame": None, "values": None, "sample_time": None, "receive_time": None}


def encode_rig_imu(
    *,
    sample_time: float,
    valid: bool,
    roll: float,
    pitch: float,
    gyro: tuple[float, float, float],
    accel: tuple[float, float, float],
    frame: str = "rig_body",
) -> bytes:
    """One rig IMU frame's payload (``RIG_IMU_FRAME_LEN`` bytes)."""
    payload = _RIG_IMU_STRUCT.pack(
        float(sample_time),
        1 if valid else 0,
        _FRAME_CODE[frame],
        float(roll),
        float(pitch),
        *(float(v) for v in gyro),
        *(float(v) for v in accel),
    )
    return payload.ljust(RIG_IMU_FRAME_LEN, b"\0")


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def decode_rig_imu(payload: bytes) -> dict[str, Any]:
    """A rig IMU payload as slot fields (without ``receive_time``). Raises on a bad frame."""
    if len(payload) < _RIG_IMU_STRUCT.size:
        raise ValueError(f"rig IMU frame too short: {len(payload)} bytes")
    sample_time, valid, code, roll, pitch, gx, gy, gz, ax, ay, az = _RIG_IMU_STRUCT.unpack_from(
        payload
    )
    if code not in RIG_IMU_FRAMES:
        raise ValueError(f"unknown rig IMU frame code {code}")
    return {
        "valid": bool(valid),
        "frame": RIG_IMU_FRAMES[code],
        "values": {
            "roll_rad": _finite(roll),
            "pitch_rad": _finite(pitch),
            "gyro_rad_s": [_finite(gx), _finite(gy), _finite(gz)],
            "accel_m_s2": [_finite(ax), _finite(ay), _finite(az)],
        },
        "sample_time": _finite(sample_time),
    }


class ImuSlots:
    """The latest sample per IMU slot, thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, dict[str, Any]] = {slot: empty_slot() for slot in IMU_SLOTS}

    def update(
        self,
        slot: str,
        *,
        valid: bool,
        frame: str | None,
        values: dict[str, Any] | None,
        sample_time: float | None,
        receive_time: float,
    ) -> None:
        if slot not in self._slots:
            raise ValueError(f"unknown IMU slot {slot!r}; slots are {IMU_SLOTS}")
        with self._lock:
            self._slots[slot] = {
                "valid": bool(valid),
                "frame": frame,
                "values": values,
                "sample_time": sample_time,
                "receive_time": receive_time,
            }

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """A deep-enough copy of both slots (values lists copied)."""
        with self._lock:
            out = {}
            for slot, fields in self._slots.items():
                copy = dict(fields)
                if isinstance(copy["values"], dict):
                    copy["values"] = {
                        k: list(v) if isinstance(v, list) else v
                        for k, v in copy["values"].items()
                    }
                out[slot] = copy
            return out
