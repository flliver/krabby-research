"""Host-side robot state for the v0.3 STM boards, built from the SDK's received frames.

Nothing here sends on CAN. The state is built when read: ``robot_state(sdk)`` takes one
consistent copy of what the SDK has received (``KrabbyMCUCANSDK.rx_snapshot``) and computes
every age against the SDK's monotonic clock hook at that moment. Nothing has to tick, so it
reads the same whether or not a control loop runs, and a dead receive thread shows up as
growing ages (stale boards), never as frozen values that look current.

The result is plain JSON types with no NaN, ready for the page and the SSH tool.

Rules worth knowing before reading a field:

- ``stale``: true unless the board's newest TELEMETRY is at most ``STALE_AFTER_S`` old. A
  board never seen reads ``present: false, stale: true``. It covers TELEMETRY only: STATUS
  has its own age (``status_age_s``), which anything reading STATUS flags (FAULT_LATCHED,
  CMD_TIMEOUT, current) must check too.
- ``board_cal_bit``: the board's CALIBRATED bit. It reads 1 after a power cycle that lost
  the encoder zero, so it is never shown as "calibrated". ``homed_this_boot`` stays
  ``"unknown"`` until a later stage fills it.
- ``duty``: the duty the board reports applying (TELEMETRY), not what was commanded. The
  board reports it in logical sign (``telemetry_handler.c``); what was sent is under
  ``sent``.
- ``rebooted``: set once a board's STATUS ``uptime_ms`` went backwards since the SDK started,
  and kept for the session (``reboots`` counts them).
- ``imu``: two slots, ``zed`` and ``separate`` (``firmware.stm.imu_slots``). Each stays invalid
  and empty until a source writes it (on the desk, the rig's IMU frames, accepted only when
  every bus is virtual); nothing writes placeholder values into them. ``receive_time`` is on
  the same clock as ``now``.
"""

from __future__ import annotations

import math
from typing import Any

from firmware.stm import ids, imu_slots, mcu_can

ROBOT_STATE_VERSION = 1

# Three TELEMETRY periods at the boards' 50 ms rate.
STALE_AFTER_S = 0.150

NODE_FLAGS = ("READY", "NO_CONFIG", "CMD_TIMEOUT", "FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID")

# Robot-state joint key -> (source frame, signal suffix after "J<n>_").
_TELEMETRY_JOINT_FIELDS = {
    "hall": "HALL",
    "pot": "POT",
    "duty": "DUTY",
    "fault": "FAULT",
    "calibrating": "CALIBRATING",
    "board_cal_bit": "CALIBRATED",
}
_STATUS_JOINT_FIELDS = {
    "current_ma": "CURRENT_MA",
    "dac_code": "DAC_CODE",
    "active": "ACTIVE",
    "lower": "LOWER",
    "upper": "UPPER",
    "inhibited": "INHIBITED",
    "driver_fault": "DRIVER_FAULT",
    "pot_stuck": "POT_STUCK",
}
_FLAG_KEYS = {
    "fault",
    "calibrating",
    "board_cal_bit",
    "active",
    "lower",
    "upper",
    "inhibited",
    "driver_fault",
    "pot_stuck",
}

IMU_SLOTS = imu_slots.IMU_SLOTS


def _age(stamp: mcu_can.RxStamp | None, now: float) -> float | None:
    return None if stamp is None else now - stamp.mono


def _period(stamp: mcu_can.RxStamp | None) -> float | None:
    if stamp is None or stamp.prev_mono is None:
        return None
    return stamp.mono - stamp.prev_mono


def _number(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    value = float(value)
    return value if math.isfinite(value) else None


def _flag(value: Any) -> bool | None:
    return None if value is None else bool(value)


def _joint(
    joint_id: int,
    telemetry: dict[str, Any],
    status: dict[str, Any],
    telemetry_age: float | None,
    status_age: float | None,
) -> dict[str, Any]:
    prefix = f"J{joint_id}_"
    joint: dict[str, Any] = {"joint_id": joint_id, "name": ids.JOINT_LETTERS[joint_id - 1]}
    for key, signal in _TELEMETRY_JOINT_FIELDS.items():
        raw = telemetry.get(prefix + signal)
        joint[key] = _flag(raw) if key in _FLAG_KEYS else _number(raw)
    # NaN on the wire when the joint has no calibration (calibration.c), so null here.
    joint["position"] = _number(telemetry.get(prefix + "POSITION"))
    for key, signal in _STATUS_JOINT_FIELDS.items():
        raw = status.get(prefix + signal)
        joint[key] = _flag(raw) if key in _FLAG_KEYS else _number(raw)
    joint["homed_this_boot"] = "unknown"
    joint["age_s"] = telemetry_age
    joint["status_age_s"] = status_age
    return joint


def _board(leg_id: int, rx: mcu_can.RxSnapshot, now: float) -> dict[str, Any]:
    stamps = {kind: rx.stamps.get((leg_id, kind)) for kind in mcu_can.RX_KINDS}
    telemetry_stamp = stamps["telemetry"]
    status_stamp = stamps["status"]
    telemetry_age = _age(telemetry_stamp, now)
    status_age = _age(status_stamp, now)
    telemetry = rx.telemetry.get(leg_id) or {}
    status = rx.status.get(leg_id) or {}
    info = rx.board_info.get(leg_id) or {}

    newest = max(
        (s for s in stamps.values() if s is not None), key=lambda s: s.mono, default=None
    )
    bus_stamp = telemetry_stamp or status_stamp or newest
    reboots = rx.uptime_resets.get(leg_id, 0)
    last_reboot = rx.last_uptime_reset_mono.get(leg_id)

    firmware = None
    if info:
        firmware = {
            "version": f"{info.get('major')}.{info.get('minor')}.{info.get('patch')}",
            "major": _number(info.get("major")),
            "minor": _number(info.get("minor")),
            "patch": _number(info.get("patch")),
            "commit": _number(info.get("commit")),
        }

    return {
        "leg_id": leg_id,
        "present": newest is not None,
        "bus": bus_stamp.channel if bus_stamp is not None else None,
        "stale": telemetry_age is None or telemetry_age > STALE_AFTER_S,
        "telemetry_age_s": telemetry_age,
        "status_age_s": status_age,
        "board_info_age_s": _age(stamps["board_info"], now),
        "telemetry_period_s": _period(telemetry_stamp),
        "status_period_s": _period(status_stamp),
        "board_info_period_s": _period(stamps["board_info"]),
        "counts": {kind: (s.count if s else 0) for kind, s in stamps.items()},
        "uptime_ms": _number(status.get("uptime_ms")),
        "rebooted": reboots > 0,
        "reboots": reboots,
        "last_reboot_age_s": None if last_reboot is None else now - last_reboot,
        "node_flags": {flag: _flag(status.get(flag)) for flag in NODE_FLAGS},
        "firmware": firmware,
        "joints": [
            _joint(joint_id, telemetry, status, telemetry_age, status_age)
            for joint_id in ids.JOINT_IDS
        ],
    }


def robot_state(sdk: mcu_can.KrabbyMCUCANSDK, now: float | None = None) -> dict[str, Any]:
    """The robot state as plain JSON types, every age against *now* (default: the SDK's clock).

    *now* defaults to ``mcu_can._monotonic()``, the hook the receive stamps use, so a test or
    rig that swaps the clock gets ages from one clock.
    """
    rx = sdk.rx_snapshot()
    if now is None:
        now = mcu_can._monotonic()  # noqa: SLF001 - the stamps' own clock
    sent = {
        channel: {"grid": [list(row) for row in record.grid], "age_s": now - record.mono}
        for channel, record in rx.sent.items()
    }
    last = rx.last_foreign
    buses = {}
    for channel in sorted(set(rx.channels) | set(rx.error_frames) | set(rx.undecodable)):
        buses[channel] = {
            "receive_alive": rx.receive_alive.get(channel),
            "error_frames": rx.error_frames.get(channel, 0),
            "undecodable": rx.undecodable.get(channel, 0),
        }
    return {
        "v": ROBOT_STATE_VERSION,
        "now": now,
        "stale_after_s": STALE_AFTER_S,
        "boards": [_board(leg_id, rx, now) for leg_id in ids.LEG_IDS],
        "imu": sdk.imu.snapshot(),
        "sent": {"nothing_sent_since_start": not sent, "buses": sent},
        "foreign": {
            "total": rx.foreign_total,
            "last": None
            if last is None
            else {
                "seq": last.seq,
                "frame": last.name,
                "leg_id": last.leg_id,
                "bus": last.channel,
                "age_s": now - last.mono,
            },
        },
        "buses": buses,
    }
