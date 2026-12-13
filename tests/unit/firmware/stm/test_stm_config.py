"""Configuration schema 4 over CONFIG_REQUEST/REPLY: range checks, SAVE/LOAD, bench images.

Expected values for saved images come from `independent_decode` below, written from
uno-v0.3 docs/APPLICATION_PROTOCOL.md ("Configuration schema 4": 16-byte header
{magic 0x4B524346, schema, size, CRC32/ISO-HDLC} then the dataset; schema 2/3 is four
12-field pages, schema 3 keeps output_reversed/normalized_limits as node masks 8/9),
not from the firmware's C codec.
"""

from __future__ import annotations

import ctypes
import struct
import zlib

import pytest

from firmware.stm import ids

from tests.unit.firmware.stm.stm_host_harness import (
    UNO_BENCH,
    Board,
    c_decode_image,
    c_defaults,
    load_stm_host_lib,
)

MAGIC = 0x4B524346

# Schema-4 field numbers (docs/config_schema.json).
WATCHDOG_TIMEOUT = 1
TELEMETRY_MS = 2
FEEDBACK_SOURCE = 1
CURRENT_VREF_MV = 4
LOWER_LIMIT = 5
UPPER_LIMIT = 6
CALIBRATION_MIN = 7
CALIBRATION_MAX = 8
SAFE_STATE = 10
TRAVEL_LIMITS = 11
OUTPUT_REVERSED = 12
NORMALIZED_LIMITS = 13

# Compiled defaults, as documented in APPLICATION_PROTOCOL.md "Configuration schema 4",
# except current_vref_mv, which is a step-0b placeholder read from the library.
DOC_DEFAULT_NODE = [0, 25, 0, 3, 0, 10000, 10000, 25000, 0, 0, 0, 0, 0, 0]
DOC_DEFAULT_MOTOR = [0, 0, 0, 0, None, 0, 4095, 0, 4095, 3, 0, 0, 0, 0]


@pytest.fixture(scope="module")
def lib():
    lib = load_stm_host_lib()
    DOC_DEFAULT_MOTOR[CURRENT_VREF_MV] = int(ctypes.c_int32.in_dll(lib, "leg_config_default_vref_mv").value)
    return lib


def independent_decode(image: bytes) -> list[list[int]] | None:
    """Decode a config page from Denny's documented layout (no validation beyond the header)."""
    magic, schema, size, crc = struct.unpack_from("<4I", image, 0)
    if magic != MAGIC:
        return None
    data = image[16 : 16 + size]
    if zlib.crc32(data) & 0xFFFFFFFF != crc:
        return None
    if schema == 4 and size == 224:
        flat = struct.unpack("<56i", data)
        return [list(flat[p * 14 : (p + 1) * 14]) for p in range(4)]
    if schema in (2, 3) and size == 192:
        flat = struct.unpack("<48i", data)
        pages = [list(flat[p * 12 : (p + 1) * 12]) + [0, 0] for p in range(4)]
        reversed_mask, normalized_mask = pages[0][8], pages[0][9]
        for motor in range(3):
            pages[motor + 1][OUTPUT_REVERSED] = (reversed_mask >> motor) & 1
            pages[motor + 1][NORMALIZED_LIMITS] = (normalized_mask >> motor) & 1
        pages[0][8] = pages[0][9] = 0
        return pages
    return None


def schema_image(schema: int, pages: list[list[int]]) -> bytes:
    """Build a page the way the documented layout says (header, dataset, 0xFF fill)."""
    if schema == 4:
        data = struct.pack("<56i", *[v for page in pages for v in page[:14]])
    else:
        data = struct.pack("<48i", *[v for page in pages for v in page[:12]])
    header = struct.pack("<4I", MAGIC, schema, len(data), zlib.crc32(data) & 0xFFFFFFFF)
    image = header + data
    return image + b"\xff" * (4096 - len(image))


def doc_defaults() -> list[list[int]]:
    return [list(DOC_DEFAULT_NODE)] + [list(DOC_DEFAULT_MOTOR) for _ in range(3)]


def wire_view(pages: list[list[int]]) -> list[list[int]]:
    """The GET-visible fields: 12 on the node page, 14 on motor pages."""
    return [pages[0][:12]] + [list(p) for p in pages[1:]]


# ---------------------------------------------------------------- defaults / range


def test_compiled_defaults_match_documented_schema(lib) -> None:
    assert c_defaults(lib) == doc_defaults()
    board = Board(lib, 1)
    assert board.all_fields() == wire_view(doc_defaults())
    assert board.status()["NO_CONFIG"] == 1


@pytest.mark.parametrize(
    ("page", "field", "value"),
    [
        (0, WATCHDOG_TIMEOUT, 0),  # D2: 0 ("disabled") is invalid now
        (0, WATCHDOG_TIMEOUT, 256),
        (0, WATCHDOG_TIMEOUT, -1),
        (0, 0, 1),  # watchdog_mode must be 0
        (0, TELEMETRY_MS, 5),  # 0 or 10..60000
        (0, TELEMETRY_MS, 60001),
        (0, 8, 1),  # reserved node fields stay zero
        (1, CURRENT_VREF_MV, 0),
        (2, CURRENT_VREF_MV, 3001),
        (3, FEEDBACK_SOURCE, 2),
        (1, SAFE_STATE, 2),
        (1, TRAVEL_LIMITS, 2),
        (2, LOWER_LIMIT, 4095),  # lower must stay below upper (4095)
        (2, CALIBRATION_MIN, 4095),  # calibration_min must stay below calibration_max
        (3, OUTPUT_REVERSED, -1),
    ],
)
def test_config_set_range_rejects(lib, page: int, field: int, value: int) -> None:
    board = Board(lib, 2)
    before = board.get(page, field)
    reply = board.config_raw(ids.CONFIG_OP_SET, page, field, value)
    assert reply["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.get(page, field) == before


def test_config_set_accepts_watchdog_range_ends(lib) -> None:
    board = Board(lib, 2)
    for value in (1, 255):
        reply = board.config_raw(ids.CONFIG_OP_SET, 0, WATCHDOG_TIMEOUT, value)
        assert reply["result"] == ids.CONFIG_RESULT_OK
        assert reply["value"] == value
        assert board.get(0, WATCHDOG_TIMEOUT) == value


def test_config_request_shape_rejects(lib) -> None:
    board = Board(lib, 3)
    assert board.config_raw(ids.CONFIG_OP_GET, 0, 12)["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.config_raw(ids.CONFIG_OP_GET, 1, 14)["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.config_raw(ids.CONFIG_OP_GET, 4, 0)["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.config_raw(ids.CONFIG_OP_SET, 0, 12, 0)["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.config_raw(9, 0, 0)["result"] == ids.CONFIG_RESULT_RANGE_MODE
    assert board.config_raw(ids.CONFIG_OP_GET, 0, 1, 7)["result"] == ids.CONFIG_RESULT_FORMAT
    assert board.config_raw(ids.CONFIG_OP_SAVE, 1, 0)["result"] == ids.CONFIG_RESULT_FORMAT
    assert board.config_raw(ids.CONFIG_OP_LOAD, 0, 0, 1)["result"] == ids.CONFIG_RESULT_FORMAT
    assert board.config_raw(ids.CONFIG_OP_DEFAULTS, 4)["result"] == ids.CONFIG_RESULT_RANGE_MODE


def test_defaults_one_page_and_all(lib) -> None:
    board = Board(lib, 3)
    board.set_ok(0, TELEMETRY_MS, 100)
    board.set_ok(2, CURRENT_VREF_MV, 900)
    assert board.config_raw(ids.CONFIG_OP_DEFAULTS, 2)["result"] == ids.CONFIG_RESULT_OK
    assert board.get(2, CURRENT_VREF_MV) == DOC_DEFAULT_MOTOR[CURRENT_VREF_MV]
    assert board.get(0, TELEMETRY_MS) == 100
    assert board.config_raw(ids.CONFIG_OP_DEFAULTS, ids.CONFIG_PAGE_ALL)["result"] == ids.CONFIG_RESULT_OK
    assert board.all_fields() == wire_view(doc_defaults())


def test_config_on_other_leg_id_is_ignored(lib) -> None:
    board = Board(lib, 1)
    board.frame(ids.config_request_can_id(2), struct.pack("<BBBBi", 1, ids.CONFIG_OP_GET, 0, 1, 0))
    assert board.drain() == []


# ---------------------------------------------------------------- SAVE / LOAD


def test_save_load_round_trip(lib) -> None:
    board = Board(lib, 4)
    assert board.config_raw(ids.CONFIG_OP_LOAD)["result"] == ids.CONFIG_RESULT_NO_SAVED_CONFIG
    edits = [
        (0, WATCHDOG_TIMEOUT, 40),
        (0, TELEMETRY_MS, 20),
        (1, CURRENT_VREF_MV, 750),
        (2, FEEDBACK_SOURCE, 1),
        (2, CALIBRATION_MIN, -300),
        (2, CALIBRATION_MAX, 9000),
        (3, SAFE_STATE, 1),
        (3, OUTPUT_REVERSED, 1),
    ]
    for page, field, value in edits:
        board.set_ok(page, field, value)
    writes = board.write_count()
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    assert board.write_count() == writes + 1
    assert board.lib.krabby_sim_config_last_write_hiz(board.pins) == 1
    assert board.status()["NO_CONFIG"] == 0

    saved = independent_decode(board.page_bytes())
    expected = doc_defaults()
    for page, field, value in edits:
        expected[page][field] = value
    assert saved == expected

    board.set_ok(1, CURRENT_VREF_MV, 1500)
    assert board.config_raw(ids.CONFIG_OP_LOAD)["result"] == ids.CONFIG_RESULT_OK
    assert board.all_fields() == wire_view(expected)

    board.set_ok(0, WATCHDOG_TIMEOUT, 99)
    board.reset()
    assert board.all_fields() == wire_view(expected)
    assert board.status()["NO_CONFIG"] == 0


def test_save_refused_while_a_duty_is_applied(lib) -> None:
    board = Board(lib, 5)
    board.set_duty(0.3, 0.0, 0.0)
    assert board.duty(0) == pytest.approx(0.3)
    writes = board.write_count()
    for op in (ids.CONFIG_OP_SAVE, ids.CONFIG_OP_LOAD):
        assert board.config_raw(op)["result"] == ids.CONFIG_RESULT_BUSY_ARMED
    assert board.write_count() == writes
    assert board.duty(0) == pytest.approx(0.3)  # a refused SAVE leaves the drive alone

    board.set_duty(0.0, 0.0, 0.0)
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_OK
    assert board.write_count() == writes + 1


def test_save_refused_while_calibration_drives(lib) -> None:
    board = Board(lib, 5)
    board.set_pot(1, 2000)
    board.set_duty(0.0, 0.0, 0.0)  # calibration starts only with a live SET_DUTY stream
    board.frame(ids.calibrate_can_id(5), bytes([2]))
    board.tick(1)
    assert board.lib.calibration_joint_calibrating(board.leg, 2)
    assert board.duty(1) != 0.0
    assert board.config_raw(ids.CONFIG_OP_SAVE)["result"] == ids.CONFIG_RESULT_BUSY_ARMED


def test_config_write_stops_the_drive_until_next_set_duty(lib) -> None:
    board = Board(lib, 6)
    board.set_duty(0.4, 0.0, 0.0)
    board.set_ok(0, TELEMETRY_MS, 50)
    assert board.duty(0) == 0.0
    assert not board.brake(0)  # Hi-Z after a config write (Denny's disarm(1))
    board.tick(5)
    assert board.duty(0) == 0.0
    board.set_duty(0.4, 0.0, 0.0)
    assert board.duty(0) == pytest.approx(0.4)


# ---------------------------------------------------------------- saved images


def test_bench_config_final_schema2_decodes_like_independent_decode(lib) -> None:
    image = (UNO_BENCH / "application" / "config_final.bin").read_bytes()
    expected = independent_decode(image)
    assert expected is not None
    # The values the plan names, checked on the independent decode.
    assert struct.unpack_from("<I", image, 4)[0] == 2
    assert expected[0][WATCHDOG_TIMEOUT] == 25
    assert expected[0][TELEMETRY_MS] == 0
    for motor_page in expected[1:]:
        assert motor_page[FEEDBACK_SOURCE] == 0  # pot
        assert motor_page[CURRENT_VREF_MV] == 100
        assert motor_page[SAFE_STATE] == 1  # Hi-Z
        assert motor_page[TRAVEL_LIMITS] == 0
    assert c_decode_image(lib, image) == expected

    board = Board(lib, 1, page=image)
    assert board.all_fields() == wire_view(expected)
    assert board.status()["NO_CONFIG"] == 0


@pytest.mark.parametrize(
    "relpath",
    [
        "application/config_corrupt.bin",
        "application/erased.bin",
        "application/partial-header.bin",
        "openblt/config_page/config_before.bin",
        "openblt/config_page/pre_install_config.bin",
    ],
)
def test_invalid_bench_pages_fall_back_to_defaults(lib, relpath: str) -> None:
    image = (UNO_BENCH / relpath).read_bytes()
    if relpath.startswith("openblt/"):
        assert struct.unpack_from("<I", image, 0)[0] != MAGIC  # the no-magic pages
    assert c_decode_image(lib, image) is None
    board = Board(lib, 2, page=image)
    assert board.all_fields() == wire_view(doc_defaults())
    assert board.status()["NO_CONFIG"] == 1
    assert board.config_raw(ids.CONFIG_OP_LOAD)["result"] == ids.CONFIG_RESULT_NO_SAVED_CONFIG


def test_schema3_masks_migrate_into_motor_fields(lib) -> None:
    pages = doc_defaults()
    pages[0][8] = 0b101  # output_reversed on motors 1 and 3
    pages[0][9] = 0b010  # normalized_limits on motor 2
    image = schema_image(3, pages)
    expected = independent_decode(image)
    assert expected[1][OUTPUT_REVERSED] == 1 and expected[3][OUTPUT_REVERSED] == 1
    assert expected[2][NORMALIZED_LIMITS] == 1
    assert c_decode_image(lib, image) == expected


def test_schema2_with_masks_is_rejected(lib) -> None:
    pages = doc_defaults()
    pages[0][8] = 1
    assert c_decode_image(lib, schema_image(2, pages)) is None


def test_saved_watchdog_zero_is_rejected(lib) -> None:
    pages = doc_defaults()
    pages[0][WATCHDOG_TIMEOUT] = 0
    image = schema_image(4, pages)
    assert independent_decode(image) is not None
    assert c_decode_image(lib, image) is None
    assert Board(lib, 3, page=image).status()["NO_CONFIG"] == 1


def test_schema4_bad_crc_is_rejected(lib) -> None:
    image = bytearray(schema_image(4, doc_defaults()))
    image[16 + 4 * 15] ^= 1
    assert c_decode_image(lib, bytes(image)) is None


def test_c_encoder_matches_documented_layout(lib) -> None:
    pages = doc_defaults()
    pages[1][CURRENT_VREF_MV] = 321
    flat = (ctypes.c_int32 * 56)(*[v for page in pages for v in page])
    out = (ctypes.c_uint8 * 240)()
    assert lib.leg_config_encode_image(ctypes.byref(flat), out, 240) == 240
    assert bytes(out) == schema_image(4, pages)[:240]
