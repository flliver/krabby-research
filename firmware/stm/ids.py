"""Leg/joint numbers and krabby.dbc CAN ID helpers (11-bit)."""

from __future__ import annotations

from typing import Final

# --- Leg / joint IDs (1-based on the wire and in the CLI) ---

LEG_IDS: Final = (1, 2, 3, 4, 5, 6)
LEG_IDS_LEFT: Final = (1, 3, 5)
LEG_IDS_RIGHT: Final = (2, 4, 6)

JOINT_IDS: Final = (1, 2, 3)
JOINT_Y: Final = 1
JOINT_H: Final = 2
JOINT_K: Final = 3
JOINT_LETTERS: Final = "YHK"

LEG_CODE_UNASSIGNED: Final = 255
LEG_INDEX_UNASSIGNED: Final = 6

LEG_BUS_BY_ID: Final = {
    1: "can0",
    2: "can1",
    3: "can0",
    4: "can1",
    5: "can0",
    6: "can1",
}

LEG_ID_BY_DBC_SUFFIX: Final = {
    "FL": 1,
    "FR": 2,
    "ML": 3,
    "MR": 4,
    "RL": 5,
    "RR": 6,
}

# krabby.dbc message IDs
CAN_ID_SET_DUTY: Final = 0x100
CAN_ID_CALIBRATE_BASE: Final = 0x180
CAN_ID_TELEMETRY_BASE: Final = 0x200
CAN_ID_STATUS_BASE: Final = 0x280
CAN_ID_BOARD_INFO_BASE: Final = 0x300
CAN_ID_CONFIG_REQUEST_BASE: Final = 0x400
CAN_ID_CONFIG_REPLY_BASE: Final = 0x480

# CONFIG_REQUEST_n / CONFIG_REPLY_n ``op`` values (krabby.dbc value table).
CONFIG_OP_GET: Final = 1
CONFIG_OP_SET: Final = 2
CONFIG_OP_SAVE: Final = 3
CONFIG_OP_LOAD: Final = 4
CONFIG_OP_DEFAULTS: Final = 5
CONFIG_OPS: Final = (
    CONFIG_OP_GET,
    CONFIG_OP_SET,
    CONFIG_OP_SAVE,
    CONFIG_OP_LOAD,
    CONFIG_OP_DEFAULTS,
)

# CONFIG_REPLY_n ``result`` values (uno-v0.3 application protocol result codes).
CONFIG_RESULT_OK: Final = 0
CONFIG_RESULT_FORMAT: Final = 1
CONFIG_RESULT_RANGE_MODE: Final = 2
CONFIG_RESULT_DISARMED: Final = 3
CONFIG_RESULT_HARDWARE: Final = 4
CONFIG_RESULT_NO_SAVED_CONFIG: Final = 5
CONFIG_RESULT_REBOOT_AUTH: Final = 6
CONFIG_RESULT_BUSY_ARMED: Final = 7

CONFIG_PAGE_ALL: Final = 255
CONFIG_PAGES: Final = (0, 1, 2, 3)
CONFIG_FIELD_MAX: Final = 13

CONFIG_OP_NAMES: Final = {
    CONFIG_OP_GET: "GET",
    CONFIG_OP_SET: "SET",
    CONFIG_OP_SAVE: "SAVE",
    CONFIG_OP_LOAD: "LOAD",
    CONFIG_OP_DEFAULTS: "DEFAULTS",
}
# Same names as the krabby.dbc ``result`` value table.
CONFIG_RESULT_NAMES: Final = {
    CONFIG_RESULT_OK: "OK",
    CONFIG_RESULT_FORMAT: "FORMAT",
    CONFIG_RESULT_RANGE_MODE: "RANGE_MODE",
    CONFIG_RESULT_DISARMED: "DISARMED",
    CONFIG_RESULT_HARDWARE: "HARDWARE",
    CONFIG_RESULT_NO_SAVED_CONFIG: "NO_SAVED_CONFIG",
    CONFIG_RESULT_REBOOT_AUTH: "REBOOT_AUTH",
    CONFIG_RESULT_BUSY_ARMED: "BUSY_ARMED",
}

# Schema 4 field names (uno-v0.3 docs/config_schema.json). Page 0 is the node page (named
# fields 0..7; 8..11 are reserved wire fields); pages 1..3 are motors 1..3 = joints 1..3.
CONFIG_NODE_FIELD_NAMES: Final = (
    "watchdog_mode",
    "watchdog_timeout",
    "telemetry_ms",
    "board_filter_shift",
    "ntc_beta",
    "ntc_nominal_ohms",
    "ntc_pullup_ohms",
    "ntc_nominal_mC",
)
CONFIG_MOTOR_FIELD_NAMES: Final = (
    "control_mode",
    "feedback_source",
    "report_mode",
    "current_limit_mode",
    "current_vref_mv",
    "lower_limit",
    "upper_limit",
    "calibration_min",
    "calibration_max",
    "adc_filter_shift",
    "safe_state",
    "travel_limits_enabled",
    "output_reversed",
    "normalized_limits",
)
CONFIG_FIELD_WATCHDOG_TIMEOUT: Final = 1
CONFIG_FIELD_CALIBRATION_MIN: Final = 7

# End-of-calibration report: one unsolicited CONFIG_REPLY_n (firmware core/calibration.h).
# seq 0 (host requests never use it), op SAVE, page = joint 1..3, field 7, value = span.
CALIBRATION_REPORT_SEQ: Final = 0

# STATUS_n flag signal names, in bit order (krabby.dbc).
STATUS_NODE_FLAGS: Final = (
    "READY",
    "NO_CONFIG",
    "CMD_TIMEOUT",
    "FAULT_LATCHED",
    "SENSOR_ERROR",
    "NODE_INVALID",
)
STATUS_MOTOR_FLAGS: Final = (
    "ACTIVE",
    "LOWER",
    "UPPER",
    "INHIBITED",
    "DRIVER_FAULT",
    "POT_STUCK",
)


def config_field_name(page: int, field: int) -> str:
    """Schema-4 name of a field, or ``field<N>`` when it has none (reserved node fields)."""
    names = CONFIG_NODE_FIELD_NAMES if page == 0 else CONFIG_MOTOR_FIELD_NAMES
    if 0 <= field < len(names):
        return names[field]
    return f"field{field}"


def config_field_index(page: int, field: int | str) -> int:
    """Field number from an int, a numeric string or a schema-4 field name for *page*."""
    if isinstance(field, int):
        return field
    text = str(field).strip()
    try:
        return int(text, 0)
    except ValueError:
        pass
    names = CONFIG_NODE_FIELD_NAMES if page == 0 else CONFIG_MOTOR_FIELD_NAMES
    if text in names:
        return names.index(text)
    raise ValueError(f"unknown field {field!r} for page {page}")


def leg_id_to_index(leg_id: int) -> int:
    if not 1 <= leg_id <= 6:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return leg_id - 1


def leg_index_to_id(leg_index: int) -> int:
    if not 0 <= leg_index <= 5:
        raise ValueError(f"leg_index out of range: {leg_index!r}")
    return leg_index + 1


def joint_id_to_index(joint_id: int) -> int:
    if joint_id not in JOINT_IDS:
        raise ValueError(f"joint_id out of range: {joint_id!r}")
    return joint_id - 1


def joint_index_to_id(joint_index: int) -> int:
    if not 0 <= joint_index <= 2:
        raise ValueError(f"joint_index out of range: {joint_index!r}")
    return joint_index + 1


def set_duty_can_id() -> int:
    return CAN_ID_SET_DUTY


def calibrate_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_CALIBRATE_BASE + leg_id


def calibrate_can_id_for_index(leg_index: int) -> int:
    return calibrate_can_id(leg_index_to_id(leg_index))


def telemetry_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_TELEMETRY_BASE + leg_id


def telemetry_can_id_for_index(leg_index: int) -> int:
    return telemetry_can_id(leg_index_to_id(leg_index))


def status_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_STATUS_BASE + leg_id


def status_can_id_for_index(leg_index: int) -> int:
    return status_can_id(leg_index_to_id(leg_index))


def config_request_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_CONFIG_REQUEST_BASE + leg_id


def config_request_can_id_for_index(leg_index: int) -> int:
    return config_request_can_id(leg_index_to_id(leg_index))


def config_reply_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_CONFIG_REPLY_BASE + leg_id


def config_reply_can_id_for_index(leg_index: int) -> int:
    return config_reply_can_id(leg_index_to_id(leg_index))


def board_info_can_id(leg_id: int) -> int:
    if leg_id not in LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r}")
    return CAN_ID_BOARD_INFO_BASE + leg_id


def board_info_can_id_for_index(leg_index: int) -> int:
    return board_info_can_id(leg_index_to_id(leg_index))


def telemetry_leg_id_from_frame(can_id: int) -> int | None:
    """Inverse of ``telemetry_can_id``; ``None`` if *can_id* is not a leg telemetry frame."""
    leg_id = can_id - CAN_ID_TELEMETRY_BASE
    return leg_id if leg_id in LEG_IDS else None


def status_leg_id_from_frame(can_id: int) -> int | None:
    """Inverse of ``status_can_id``; ``None`` if *can_id* is not a leg status frame."""
    leg_id = can_id - CAN_ID_STATUS_BASE
    return leg_id if leg_id in LEG_IDS else None


def config_request_leg_id_from_frame(can_id: int) -> int | None:
    """Inverse of ``config_request_can_id``; ``None`` if *can_id* is not a config request."""
    leg_id = can_id - CAN_ID_CONFIG_REQUEST_BASE
    return leg_id if leg_id in LEG_IDS else None


def config_reply_leg_id_from_frame(can_id: int) -> int | None:
    """Inverse of ``config_reply_can_id``; ``None`` if *can_id* is not a config reply."""
    leg_id = can_id - CAN_ID_CONFIG_REPLY_BASE
    return leg_id if leg_id in LEG_IDS else None


def board_info_leg_id_from_frame(can_id: int) -> int | None:
    """Inverse of ``board_info_can_id``; ``None`` if *can_id* is not a leg board-info frame."""
    leg_id = can_id - CAN_ID_BOARD_INFO_BASE
    return leg_id if leg_id in LEG_IDS else None


def leg_bus(leg_id: int) -> str:
    return LEG_BUS_BY_ID[leg_id]
