"""codec.py encode/decode for krabby.dbc."""

from __future__ import annotations

import math
import struct

import pytest

from firmware.stm import codec, ids

from tests.unit.firmware.stm.dbc_test_utils import dbc_float64


def test_encode_set_duty_matches_dbc_test_vector() -> None:
    payload = codec.set_duty_values_from_grid(((0.5, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 5)
    frame_id, data = codec.encode_set_duty(payload)
    assert frame_id == ids.set_duty_can_id()
    assert len(data) == 36
    assert data == (500).to_bytes(2, "little", signed=True) + b"\x00" * 34


def test_set_duty_flat_roundtrip_grid() -> None:
    duties = tuple(0.1 * i for i in range(18))
    payload = codec.set_duty_values_flat(duties)
    grid = codec.set_duty_values_from_grid(
        tuple(tuple(payload[f"L{leg}_J{j}"] for j in ids.JOINT_IDS) for leg in ids.LEG_IDS)
    )
    assert grid == payload


def test_decode_telemetry_message_name() -> None:
    db = codec.load_database()
    msg = db.get_message_by_name("TELEMETRY_1")
    zeros = bytes(msg.length)
    fields = codec.decode_telemetry(1, zeros)
    assert "J1_DUTY" in fields


def test_decode_telemetry_extreme_wire_values() -> None:
    """Pot extrema, negative duty, large |hall|, and NaN position on the wire."""
    db = codec.load_database()
    msg = db.get_message_by_name("TELEMETRY_1")
    base = msg.decode(bytes(msg.length))
    nan_bits = struct.unpack("<Q", struct.pack("<d", float("nan")))[0]
    base["J1_POT"] = 0
    base["J2_POT"] = 4095
    base["J1_DUTY"] = -0.5
    base["J1_HALL"] = -2_000_000_000
    base["J1_POSITION"] = nan_bits
    wire = msg.encode(base)

    fields = codec.decode_telemetry(1, wire)
    assert fields["J1_POT"] == 0
    assert fields["J2_POT"] == 4095
    assert fields["J1_DUTY"] == pytest.approx(-0.5)
    assert fields["J1_HALL"] == -2_000_000_000
    assert math.isnan(dbc_float64(fields["J1_POSITION"]))


def test_config_request_roundtrip_and_wire_bytes() -> None:
    frame_id, data = codec.encode_config_request(
        4, seq=7, op=ids.CONFIG_OP_SET, page=2, field=4, value=1000
    )
    assert frame_id == ids.config_request_can_id(4) == 0x404
    assert data == bytes([7, 2, 2, 4]) + (1000).to_bytes(4, "little")
    assert codec.decode_config_request(4, data) == {
        "seq": 7,
        "op": 2,
        "page": 2,
        "field": 4,
        "value": 1000,
    }
    assert codec.decode_frame(frame_id, data)[0] == "CONFIG_REQUEST_4"


def test_config_request_negative_value_and_defaults_all() -> None:
    _, data = codec.encode_config_request(1, 255, ids.CONFIG_OP_SET, 1, 5, -(2**31))
    assert codec.decode_config_request(1, data)["value"] == -(2**31)
    _, data = codec.encode_config_request(
        1, 1, ids.CONFIG_OP_DEFAULTS, page=ids.CONFIG_PAGE_ALL
    )
    assert codec.decode_config_request(1, data)["page"] == 255
    _, save = codec.encode_config_request(1, 2, ids.CONFIG_OP_SAVE)
    assert save == bytes([2, 3, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"leg_id": 0},
        {"leg_id": 7},
        {"op": 0},
        {"op": 6},
        {"page": 4},
        {"page": 255, "op": ids.CONFIG_OP_GET},
        {"field": 14},
        {"field": -1},
        {"seq": 256},
        {"value": 2**31},
        {"value": -(2**31) - 1},
    ],
)
def test_config_request_rejects_out_of_range(kwargs: dict) -> None:
    args = {"leg_id": 1, "seq": 0, "op": ids.CONFIG_OP_GET, "page": 1, "field": 0, "value": 0}
    args.update(kwargs)
    with pytest.raises(ValueError):
        codec.encode_config_request(**args)


def test_config_reply_roundtrip_and_busy_result() -> None:
    frame_id, data = codec.encode_config_reply(
        2,
        seq=9,
        op=ids.CONFIG_OP_SAVE,
        page=0,
        field=0,
        result=ids.CONFIG_RESULT_BUSY_ARMED,
        value=-5,
    )
    assert frame_id == ids.config_reply_can_id(2) == 0x482
    assert len(data) == 12
    assert data[:5] == bytes([9, 3, 0, 0, 7])
    assert data[8:] == (-5).to_bytes(4, "little", signed=True)
    fields = codec.decode_config_reply(2, data)
    assert fields == {
        "seq": 9,
        "op": ids.CONFIG_OP_SAVE,
        "page": 0,
        "field": 0,
        "result": 7,
        "value": -5,
    }
    name, decoded = codec.decode_frame(frame_id, data)
    assert name == "CONFIG_REPLY_2"
    assert str(decoded["result"]) == "BUSY_ARMED"


def test_decode_status_zero_and_flags() -> None:
    zeros = codec.decode_status(1, bytes(24))
    assert zeros["uptime_ms"] == 0
    assert zeros["READY"] == 0
    assert zeros["J3_POT_STUCK"] == 0
    db = codec.load_database()
    msg = db.get_message_by_name("STATUS_5")
    values = {s.name: 0 for s in msg.signals}
    values.update(uptime_ms=4_000_000_000, FAULT_LATCHED=1, J2_INHIBITED=1, J2_CURRENT_MA=1500)
    fields = codec.decode_status(5, msg.encode(values))
    assert fields["uptime_ms"] == 4_000_000_000
    assert fields["FAULT_LATCHED"] == 1
    assert fields["J2_INHIBITED"] == 1
    assert fields["J2_CURRENT_MA"] == 1500
    assert fields["J1_INHIBITED"] == 0


@pytest.mark.parametrize("fn", [codec.decode_status, codec.decode_config_reply, codec.decode_config_request])
def test_status_config_decoders_reject_bad_leg(fn) -> None:
    with pytest.raises(Exception):
        fn(0, bytes(24))


def test_encode_calibrate_accepts_joint_one_and_rejects_out_of_range() -> None:
    """D5: firmware calibrates joint 1 (yaw); the DBC range is 1..3."""
    frame_id, data = codec.encode_calibrate(3, 1)
    assert frame_id == ids.calibrate_can_id(3)
    assert data == bytes([1])
    for bad in (0, 4):
        with pytest.raises(Exception):
            codec.encode_calibrate(3, bad)


def test_config_result_and_op_names_match_the_dbc_value_tables() -> None:
    db = codec.load_database()
    reply = db.get_message_by_name("CONFIG_REPLY_1")
    request = db.get_message_by_name("CONFIG_REQUEST_1")
    results = {int(k): v.name if hasattr(v, "name") else str(v) for k, v in reply.get_signal_by_name("result").choices.items()}
    assert results == ids.CONFIG_RESULT_NAMES
    ops = {int(k): v.name if hasattr(v, "name") else str(v) for k, v in request.get_signal_by_name("op").choices.items()}
    assert ops == ids.CONFIG_OP_NAMES


def test_config_field_names_and_index_lookup() -> None:
    assert ids.config_field_index(0, "watchdog_timeout") == ids.CONFIG_FIELD_WATCHDOG_TIMEOUT
    assert ids.config_field_index(2, "calibration_min") == ids.CONFIG_FIELD_CALIBRATION_MIN
    assert ids.config_field_index(1, "13") == 13
    assert ids.config_field_index(1, "0x4") == 4
    assert ids.config_field_index(3, 5) == 5
    assert ids.config_field_name(0, 1) == "watchdog_timeout"
    assert ids.config_field_name(1, 12) == "output_reversed"
    assert ids.config_field_name(0, 9) == "field9"  # reserved node field
    with pytest.raises(ValueError):
        ids.config_field_index(0, "output_reversed")  # a motor field name on the node page
    with pytest.raises(ValueError):
        ids.config_field_index(1, "nope")


def test_calibration_report_wire_layout() -> None:
    """The unsolicited end-of-calibration reply: seq 0, op SAVE, page = joint, field 7,
    value = span (firmware core/calibration.h)."""
    frame_id, data = codec.encode_config_reply(
        2, ids.CALIBRATION_REPORT_SEQ, ids.CONFIG_OP_SAVE, 3, ids.CONFIG_FIELD_CALIBRATION_MIN,
        ids.CONFIG_RESULT_BUSY_ARMED, 781,
    )
    assert frame_id == ids.config_reply_can_id(2) == 0x482
    assert len(data) == 12
    assert data[:5] == bytes([0, 3, 3, 7, 7])
    assert int.from_bytes(data[8:12], "little", signed=True) == 781
    fields = codec.decode_config_reply(2, data)
    assert (fields["seq"], fields["op"], fields["page"], fields["field"]) == (0, 3, 3, 7)
    assert fields["result"] == 7 and fields["value"] == 781


def test_status_flag_names_match_the_dbc_signals() -> None:
    fields = codec.decode_status(1, bytes(24))
    for name in ids.STATUS_NODE_FLAGS:
        assert name in fields
    for joint in ids.JOINT_IDS:
        for name in ids.STATUS_MOTOR_FLAGS:
            assert f"J{joint}_{name}" in fields


def test_decode_telemetry_position_is_a_float_not_its_bit_pattern() -> None:
    """Jn_POSITION travels as float64 bits; decode returns the float (JSON prints 0.5636)."""
    import json

    db = codec.load_database()
    msg = db.get_message_by_name("TELEMETRY_1")
    base = msg.decode(bytes(msg.length))
    base["J1_POSITION"] = struct.unpack("<Q", struct.pack("<d", 0.5636))[0]
    base["J2_POSITION"] = struct.unpack("<Q", struct.pack("<d", float("nan")))[0]
    wire = msg.encode(base)

    for fields in (codec.decode_telemetry(1, wire), codec.decode_frame(msg.frame_id, wire)[1]):
        assert isinstance(fields["J1_POSITION"], float)
        assert fields["J1_POSITION"] == 0.5636
        assert math.isnan(fields["J2_POSITION"])
        assert json.loads(json.dumps(fields))["J1_POSITION"] == 0.5636
