"""krabby.dbc: IDs, FD format, integrity pin."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cantools

REPO_ROOT = Path(__file__).resolve().parents[4]
DBC_DIR = REPO_ROOT / "firmware" / "stm" / "dbc"
DBC_PATH = DBC_DIR / "krabby.dbc"
SHA_PATH = DBC_DIR / "krabby.sha256"
GENERATED_C = DBC_DIR / "generated" / "krabby.c"
GENERATED_H = DBC_DIR / "generated" / "krabby.h"

BO_RE = re.compile(r"^BO_\s+(\d+)\s+(\w+):")

EXPECTED_FRAME_IDS = {
    "SET_DUTY": 0x100,
    **{f"CALIBRATE_{n}": 0x180 + n for n in range(1, 7)},
    **{f"TELEMETRY_{n}": 0x200 + n for n in range(1, 7)},
    **{f"STATUS_{n}": 0x280 + n for n in range(1, 7)},
    **{f"BOARD_INFO_{n}": 0x300 + n for n in range(1, 7)},
    **{f"CONFIG_REQUEST_{n}": 0x400 + n for n in range(1, 7)},
    **{f"CONFIG_REPLY_{n}": 0x480 + n for n in range(1, 7)},
}

DBC_VERSION = "1.1.0"
# OpenBLT (uno-v0.3/Bootloader/main.c): RX 0x667+node, TX 0x7E1+node, node = switches 0..7.
OPENBLT_ID_RANGES = ((0x667, 0x667 + 7), (0x7E1, 0x7E1 + 7))
# uno-v0.3 application protocol (not carried on the merged firmware's CAN, kept collision-free).
UNO_V03_APP_ID_RANGES = ((0x500, 0x507), (0x580, 0x587), (0x600, 0x607))


def _parse_bo_names_and_ids(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = BO_RE.match(line.strip())
        if m:
            out[m.group(2)] = int(m.group(1))
    return out


def test_dbc_files_exist() -> None:
    assert DBC_PATH.is_file()
    assert SHA_PATH.is_file()


def test_dbc_sha256_pin() -> None:
    digest = hashlib.sha256(DBC_PATH.read_bytes()).hexdigest()
    pinned = SHA_PATH.read_text().strip()
    assert digest == pinned, "krabby.sha256 out of date; run make -C firmware stm-dbc"


def test_dbc_generated_c_sources_committed() -> None:
    assert GENERATED_C.is_file() and GENERATED_H.is_file()
    header = GENERATED_H.read_text(encoding="utf-8")
    assert "krabby_set_duty" in header.lower() or "SET_DUTY" in header


def test_dbc_message_ids_match_grant() -> None:
    parsed = _parse_bo_names_and_ids(DBC_PATH.read_text())
    assert len(parsed) == 37
    assert set(parsed) == set(EXPECTED_FRAME_IDS)
    for name, frame_id in EXPECTED_FRAME_IDS.items():
        assert parsed[name] == frame_id, name


def test_dbc_loads_and_set_duty_is_fd() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("SET_DUTY")
    assert msg.length == 36
    attrs = msg.dbc.attributes or {}
    assert attrs.get("VFrameFormat") is not None
    assert attrs["VFrameFormat"].value == 14


def test_set_duty_encode_leg1_yaw_half() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("SET_DUTY")
    assert msg.frame_id == 0x100
    data = msg.encode(
        {
            "L1_J1": 0.5,
            "L1_J2": 0.0,
            "L1_J3": 0.0,
            **{f"L{i}_J{j}": 0.0 for i in range(2, 7) for j in range(1, 4)},
        }
    )
    assert len(data) == 36
    # int16 scale 0.001 → 0.5 duty = 500; L1_J1 half-duty wire layout
    assert data == (500).to_bytes(2, "little", signed=True) + b"\x00" * 34


def test_dbc_version_pinned() -> None:
    assert (DBC_DIR / "VERSION").read_text().strip() == DBC_VERSION
    db = cantools.database.load_file(DBC_PATH, strict=False)
    assert db.version == DBC_VERSION


def test_dbc_all_messages_are_can_fd_standard_ids() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    assert len(db.messages) == 37
    for msg in db.messages:
        assert msg.frame_id < 0x800, msg.name
        assert not msg.is_extended_frame, msg.name
        assert msg.dbc.attributes["VFrameFormat"].value == 14, msg.name


def test_new_messages_lengths_and_senders() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    for n in range(1, 7):
        status = db.get_message_by_name(f"STATUS_{n}")
        request = db.get_message_by_name(f"CONFIG_REQUEST_{n}")
        reply = db.get_message_by_name(f"CONFIG_REPLY_{n}")
        assert (status.frame_id, status.length) == (0x280 + n, 24)
        assert (request.frame_id, request.length) == (0x400 + n, 8)
        assert (reply.frame_id, reply.length) == (0x480 + n, 12)
        assert status.senders == ["LEG_NODE"]
        assert reply.senders == ["LEG_NODE"]
        assert request.senders == ["KRABBY_HOST"]
        # Legal CAN-FD data lengths only.
        for msg in (status, request, reply):
            assert msg.length in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)


def test_dbc_ids_unique_and_no_openblt_or_uno_collision() -> None:
    parsed = _parse_bo_names_and_ids(DBC_PATH.read_text())
    ids_ = list(parsed.values())
    assert len(ids_) == len(set(ids_)), "duplicate CAN ID in krabby.dbc"
    for frame_id in ids_:
        for lo, hi in OPENBLT_ID_RANGES + UNO_V03_APP_ID_RANGES:
            assert not lo <= frame_id <= hi, f"0x{frame_id:X} collides with 0x{lo:X}..0x{hi:X}"


def test_new_ids_have_lower_priority_than_set_duty() -> None:
    """Lower CAN ID wins arbitration: every new ID must be numerically above SET_DUTY."""
    parsed = _parse_bo_names_and_ids(DBC_PATH.read_text())
    set_duty = parsed["SET_DUTY"]
    for name, frame_id in parsed.items():
        if name.startswith(("STATUS_", "CONFIG_REQUEST_", "CONFIG_REPLY_")):
            assert frame_id > set_duty, name


def test_config_value_tables() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    ops = {1: "GET", 2: "SET", 3: "SAVE", 4: "LOAD", 5: "DEFAULTS"}
    results = {
        0: "OK",
        1: "FORMAT",
        2: "RANGE_MODE",
        3: "DISARMED",
        4: "HARDWARE",
        5: "NO_SAVED_CONFIG",
        6: "REBOOT_AUTH",
        7: "BUSY_ARMED",
    }
    for n in range(1, 7):
        req = db.get_message_by_name(f"CONFIG_REQUEST_{n}")
        rep = db.get_message_by_name(f"CONFIG_REPLY_{n}")
        assert {k: str(v) for k, v in req.get_signal_by_name("op").choices.items()} == ops
        assert {k: str(v) for k, v in rep.get_signal_by_name("op").choices.items()} == ops
        assert {k: str(v) for k, v in rep.get_signal_by_name("result").choices.items()} == results


def test_config_request_byte_layout() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("CONFIG_REQUEST_2")
    data = msg.encode({"seq": 0x11, "op": 2, "page": 3, "field": 13, "value": -2})
    assert data == bytes([0x11, 2, 3, 13]) + (-2).to_bytes(4, "little", signed=True)
    back = msg.decode(data, decode_choices=False)
    assert back == {"seq": 0x11, "op": 2, "page": 3, "field": 13, "value": -2}


def test_config_reply_byte_layout() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("CONFIG_REPLY_6")
    data = msg.encode({"seq": 9, "op": 3, "page": 1, "field": 0, "result": 7, "value": 123456})
    assert len(data) == 12
    assert data[:5] == bytes([9, 3, 1, 0, 7])
    assert data[5:8] == b"\x00\x00\x00"
    assert data[8:12] == (123456).to_bytes(4, "little", signed=True)


def test_status_byte_layout() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("STATUS_3")
    values = {s.name: 0 for s in msg.signals}
    values.update(
        uptime_ms=0x01020304,
        READY=1,
        CMD_TIMEOUT=1,
        NODE_INVALID=1,
        J1_ACTIVE=1,
        J2_UPPER=1,
        J2_POT_STUCK=1,
        J3_LOWER=1,
        J3_DRIVER_FAULT=1,
        J1_CURRENT_MA=0x1234,
        J1_DAC_CODE=0x0ABC,
        J2_CURRENT_MA=0xFFFF,
        J2_DAC_CODE=4095,
        J3_CURRENT_MA=1,
        J3_DAC_CODE=2,
    )
    data = msg.encode(values)
    assert len(data) == 24
    assert data[0:4] == bytes([0x04, 0x03, 0x02, 0x01])
    assert data[4] == 0b100101  # READY | CMD_TIMEOUT | NODE_INVALID
    assert data[5] == 0b000001  # J1 ACTIVE
    assert data[6] == 0b100100  # J2 UPPER | POT_STUCK
    assert data[7] == 0b010010  # J3 LOWER | DRIVER_FAULT
    assert data[8:10] == (0x1234).to_bytes(2, "little")
    assert data[10:12] == (0x0ABC).to_bytes(2, "little")
    assert data[12:14] == b"\xff\xff"
    assert data[14:16] == (4095).to_bytes(2, "little")
    assert data[16:18] == (1).to_bytes(2, "little")
    assert data[18:20] == (2).to_bytes(2, "little")
    assert data[20:24] == b"\x00" * 4
    assert msg.decode(data) == values


def test_status_flag_bit_positions() -> None:
    db = cantools.database.load_file(DBC_PATH, strict=False)
    msg = db.get_message_by_name("STATUS_1")
    node = ("READY", "NO_CONFIG", "CMD_TIMEOUT", "FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID")
    motor = ("ACTIVE", "LOWER", "UPPER", "INHIBITED", "DRIVER_FAULT", "POT_STUCK")
    for bit, name in enumerate(node):
        assert msg.get_signal_by_name(name).start == 32 + bit
    for joint in (1, 2, 3):
        for bit, name in enumerate(motor):
            assert msg.get_signal_by_name(f"J{joint}_{name}").start == 40 + 8 * (joint - 1) + bit


def test_telemetry_unchanged_from_v1_0_0() -> None:
    """TELEMETRY_n stays byte-identical across the 1.0.0 -> 1.1.0 bump."""
    db = cantools.database.load_file(DBC_PATH, strict=False)
    for n in range(1, 7):
        msg = db.get_message_by_name(f"TELEMETRY_{n}")
        assert (msg.frame_id, msg.length) == (0x200 + n, 48)
        sigs = {s.name: (s.start, s.length, s.is_signed, s.scale) for s in msg.signals}
        assert len(sigs) == 21
        for j in (1, 2, 3):
            base = 128 * (j - 1)
            assert sigs[f"J{j}_HALL"] == (base, 32, True, 1)
            assert sigs[f"J{j}_DUTY"] == (base + 32, 16, True, 0.001)
            assert sigs[f"J{j}_POT"] == (base + 48, 12, False, 1)
            assert sigs[f"J{j}_FAULT"] == (base + 60, 1, False, 1)
            assert sigs[f"J{j}_CALIBRATING"] == (base + 61, 1, False, 1)
            assert sigs[f"J{j}_CALIBRATED"] == (base + 62, 1, False, 1)
            assert sigs[f"J{j}_POSITION"] == (base + 64, 64, False, 1)


def test_schema_json_snapshot_matches_dbc() -> None:
    import json

    snapshot = json.loads((DBC_DIR / "generated" / "krabby.schema.json").read_text())
    db = cantools.database.load_file(DBC_PATH, strict=False)
    assert snapshot["version"] == DBC_VERSION
    assert snapshot["message_count"] == len(db.messages) == len(snapshot["messages"])
    by_id = {m["frame_id"]: m for m in snapshot["messages"]}
    for msg in db.messages:
        entry = by_id[msg.frame_id]
        assert entry["name"] == msg.name
        assert entry["length_bytes"] == msg.length
        assert [s["name"] for s in entry["signals"]] == [s.name for s in msg.signals]


def test_generated_c_has_new_messages() -> None:
    header = GENERATED_H.read_text(encoding="utf-8")
    for n in range(1, 7):
        for name in ("status", "config_request", "config_reply"):
            assert f"struct krabby_{name}_{n}_t" in header
    assert "KRABBY_STATUS_1_FRAME_ID" in header
    assert "KRABBY_CONFIG_REQUEST_1_LENGTH (8u)" in header
    assert "KRABBY_CONFIG_REPLY_1_LENGTH (12u)" in header
    assert "KRABBY_STATUS_1_LENGTH (24u)" in header
