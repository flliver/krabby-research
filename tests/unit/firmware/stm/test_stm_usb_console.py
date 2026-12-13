"""USB console (plan D6) in core/usb_console.c + core/safety.c, through libkrabby_stm_host.

The request/reply bytes are Denny's protocol (firmware/stm/uno-v0.3/docs/APPLICATION_PROTOCOL.md);
its worked examples are the golden vectors below. Several tests drive the console with Denny's own
host library, uno-v0.3/tools/krabby.py, unchanged, over a fake serial link that feeds each written
byte to the firmware's line assembler (as the board's CDC poll does) and returns its reply lines.
Timing constants (watchdog, hold-off, reboot window) come from the board config or the library's
exported constants, never repeated here.
"""

from __future__ import annotations

import ctypes
import importlib.util
import struct
import sys

import pytest

from tests.unit.firmware.stm.stm_host_harness import REPO_ROOT, Board, exported_u32, load_stm_host_lib

TOOLS = REPO_ROOT / "firmware" / "stm" / "uno-v0.3" / "tools"

# Denny's opcodes and result codes (APPLICATION_PROTOCOL.md).
VERSION, STATUS, SENSORS, GET, SET, DEFAULTS, SAVE, LOAD, ARM, DISARM, MOTOR, REBOOT_ARM, REBOOT_NOW, UID = range(1, 15)
OK, FORMAT, RANGE, DISARMED, HARDWARE, NO_SAVED, REBOOT_AUTH, BUSY = range(8)
# STATUS node_status / motor_status bits.
NODE_READY, NODE_WATCHDOG_TIMEOUT, NODE_ARMED, NODE_HW_INHIBIT, NODE_OVERFLOW = 0x01, 0x04, 0x08, 0x10, 0x40
MOTOR_ACTIVE, MOTOR_UPPER, MOTOR_DRIVER_FAULT, MOTOR_INHIBITED, MOTOR_POT_STUCK = 0x02, 0x08, 0x20, 0x40, 0x80
APP_BASE = 0x08003000
REBOOT_KEY = 0x4B524242

WATCHDOG_TIMEOUT = 1
NTC_BETA = 4
REPORT_MODE = 2
CURRENT_VREF_MV = 4
UPPER_LIMIT = 6
SAFE_STATE = 10
TRAVEL_LIMITS = 11
OUTPUT_REVERSED = 12
POT_MID = 2000  # a healthy pot reading, well clear of the stuck threshold and the rail
MOTOR_PERIOD_MS = 20  # Denny's jog GUI repeat interval


@pytest.fixture(scope="module")
def lib():
    return load_stm_host_lib()


@pytest.fixture(scope="module")
def krabby():
    """Denny's tools/krabby.py, imported unchanged."""
    pytest.importorskip("serial")
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location("uno_krabby", TOOLS / "krabby.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(TOOLS))
    return module


class UsbLink:
    """Stands in for krabby.Node's serial.Serial: bytes written go to the firmware's line
    assembler at the board's current sim time; reply lines come back from readline()."""

    def __init__(self, board: Board) -> None:
        self.board = board
        self.lines: list[bytes] = []

    def reset_input_buffer(self) -> None:
        self.lines.clear()

    def write(self, data: bytes) -> int:
        for reply in self.board.usb_bytes(bytes(data)):
            self.lines.extend(reply.encode("ascii").splitlines(keepends=True))
        return len(data)

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""

    def close(self) -> None:
        pass


def usb_node(krabby, board: Board):
    node = krabby.Node.__new__(krabby.Node)
    node.usb, node.node, node.seq, node.link = True, 0, 0, UsbLink(board)
    return node


def board_with_pots(lib, node_id: int = 1) -> Board:
    board = Board(lib, node_id)
    for motor in range(3):
        board.set_pot(motor, POT_MID)
    return board


def request(board: Board, op: int, arg: int = 0, off: int = 0, count: int = 0, data: bytes = b"", **kw):
    reply = board.app(bytes((1, 7, op, arg, off, count)) + data, **kw)
    assert reply[:3] == bytes((1, 7, op)) and reply[4] == len(reply) - 5, reply.hex()
    return reply[3], reply[5:]


def motor(board: Board, a: int, b: int = 0, c: int = 0, **kw) -> int:
    return request(board, MOTOR, data=struct.pack("<3b", a, b, c), **kw)[0]


def arm(board: Board) -> int:
    return request(board, ARM)[0]


def node_status(board: Board) -> dict:
    _, p = request(board, STATUS)
    return dict(
        uptime=struct.unpack_from("<I", p)[0],
        node=p[4],
        node_status=p[5],
        motor_status=list(p[6:9]),
        commands=list(struct.unpack_from("<3b", p, 9)),
        samples=struct.unpack_from("<I", p, 12)[0],
        drops=struct.unpack_from("<I", p, 20)[0],
    )


def timeout_ms(board: Board) -> int:
    return board.get(0, WATCHDOG_TIMEOUT) * 10


# ------------------------------------------------------- golden vectors (APPLICATION_PROTOCOL.md)


def test_protocol_doc_examples(lib) -> None:
    board = board_with_pots(lib)
    # "Example node-0 ARM: ... `01 01 09 00 00 00`; reply ... `01 01 09 00 00`."
    assert board.app(bytes.fromhex("010109000000")) == bytes.fromhex("0101090000")
    # "Motor +127/-127/0: `01 02 0B 00 00 00 7F 81 00` padded with three zero bytes."
    assert board.app(bytes.fromhex("01020B0000007F8100000000")) == bytes.fromhex("01020B0000")
    assert [board.duty(m) for m in range(3)] == [pytest.approx(1.0), pytest.approx(-1.0), 0.0]
    # Unpadded (USB) form of the same snapshot.
    assert board.app(bytes.fromhex("01020B0000007F8100")) == bytes.fromhex("01020B0000")
    # "GET motor1 VREF: request `01 03 04 01 10 04`; response `01 03 04 00 04 64 00 00 00`."
    assert board.app(bytes.fromhex("010304011004")) == bytes.fromhex("010304000464000000")
    # "Raw binary service: `app 010102000000` queries STATUS with sequence 1."
    reply = board.usb("app 010102000000")
    assert reply.startswith("APP 0101020018") and reply.endswith("\r\n") and len(reply) == 4 + 2 * 29 + 2


def test_node_text_commands(lib) -> None:
    board = board_with_pots(lib)
    assert board.usb("node get 1 4") == "APP 010104000464000000\r\n"
    assert board.usb("node version") == "APP 0101010010" + "01000000" + "04000000" + "00300008" + "2F000000\r\n"
    page0 = bytes.fromhex(board.usb("node page 0")[4:-2])
    assert page0[3:5] == bytes((OK, 48)) and struct.unpack_from("<12i", page0, 5)[1] == 25
    page1 = bytes.fromhex(board.usb("node page 1")[4:-2])
    assert page1[3:5] == bytes((OK, 56))
    assert board.usb("node set 1 4 0x78") == "APP 0101050000\r\n"
    assert board.get(1, CURRENT_VREF_MV) == 120  # the same RAM config CAN reads
    assert board.usb("node motor 0 0 0") == "APP 01010B0300\r\n"  # not armed
    assert board.usb("node arm") == "APP 0101090000\r\n"
    assert board.usb("node motor 20 0 -20") == "APP 01010B0000\r\n"
    assert board.usb("node disarm") == "APP 01010A0000\r\n"
    assert board.usb("node defaults 255") == "APP 0101060000\r\n"
    assert board.get(1, CURRENT_VREF_MV) == 100


@pytest.mark.parametrize(
    "line",
    [
        "node ",
        "node bogus",
        "node get 1",
        "node get 1 14",
        "node get 0 12",
        "node sensors 256",
        "node motor 128 0 0",
        "node set 1 4 x",
        "node status 1",
        "node a b c d e f g h i",
    ],
)
def test_node_syntax_errors(lib, line: str) -> None:
    board = Board(lib, 1)
    assert board.usb(line) == "ERR node syntax; see docs/APPLICATION_PROTOCOL.md\r\n"


def test_app_hex_framing_and_other_lines(lib) -> None:
    board = Board(lib, 1)
    assert board.usb("app 0") == "ERR app hex\r\n"
    assert board.usb("app zz0102") == "ERR app hex\r\n"
    assert board.usb("app 0x01") == "ERR app hex\r\n"
    assert board.usb("app " + "00" * 65) == "ERR app packet too long\r\n"
    assert board.usb("app 01 01 09 00 00 00") == "APP 0101090000\r\n"  # spaces between bytes allowed
    assert board.usb("hello").startswith("Hello from Krabby v0.3")
    assert board.usb("status").startswith("STM32G474RBT3 uptime=") and "node=1" in board.usb("status")
    # Denny's CAN bridge and LED console are not in this image.
    for line in ("led on", "can status", "tx 123 00", "bogus", "node"):
        assert board.usb(line) == "ERR unknown command\r\n"


def test_request_validation(lib) -> None:
    board = Board(lib, 1)
    assert board.app(bytes((2, 5, STATUS, 0, 0, 0)))[3] == FORMAT  # protocol version
    assert board.app(bytes((1, 5, STATUS, 0, 0)))[3] == FORMAT  # short header
    assert board.app(bytes((1, 5, STATUS, 0, 0, 0, 1)))[3] == FORMAT  # nonzero padding
    assert board.app(bytes((1, 5, STATUS, 0, 4, 0)))[3] == FORMAT  # offset on a non-GET/SET
    assert board.app(bytes((1, 5, STATUS, 1, 0, 0)))[3] == FORMAT  # arg on an op without one
    assert board.app(bytes((1, 5, SET, 1, 16, 8, 1, 0, 0, 0)))[3] == FORMAT  # SET payload short
    assert board.app(bytes((1, 5, 99, 0, 0, 0)))[3] == RANGE  # unknown opcode
    assert request(board, SENSORS, 4)[0] == RANGE
    assert request(board, DEFAULTS, 4)[0] == RANGE
    assert request(board, MOTOR, data=bytes((0x80, 0, 0)))[0] == RANGE  # -128 invalid
    # Page access boundaries (uno-v0.3 tools/test_application.py cases).
    for page in range(4):
        size = 48 if page == 0 else 56
        for off, count in ((1, 4), (size, 4), (size - 4, 8), (0, 0), (0, size + 1)):
            assert request(board, GET, page, off, count)[0] == RANGE
    assert request(board, GET, 4, 0, 4)[0] == RANGE


def test_malformed_requests_neither_drive_nor_refresh_the_watchdog(lib) -> None:
    board = board_with_pots(lib)
    limit = timeout_ms(board)
    assert arm(board) == OK and motor(board, 64) == OK
    board.tick(limit // 2)
    assert board.app(bytes((1, 5, MOTOR, 0, 0, 0, 10, 0, 0, 9)))[3] == FORMAT
    assert board.usb("node motor 300 0 0").startswith("ERR node syntax")
    assert request(board, STATUS)[0] == OK  # queries do not refresh it either
    board.tick(limit - limit // 2)
    assert board.duty(0) == 0.0
    assert node_status(board)["node_status"] & NODE_WATCHDOG_TIMEOUT


# ------------------------------------------------------- Denny's host library, unchanged


def test_krabby_py_config_status_version(lib, krabby) -> None:
    board = board_with_pots(lib)
    node = usb_node(krabby, board)
    assert struct.unpack("<4I", node.request(krabby.VERSION))[:3] == (1, 4, APP_BASE)
    caps = struct.unpack("<4I", node.request(krabby.VERSION))[3]
    assert caps & 0x2F == 0x2F and not caps & 0x10  # UID yes; no 0x600 periodic telemetry
    assert len(node.page(0)) == 12 and node.page(0)[WATCHDOG_TIMEOUT] == 25
    assert node.page(1)[CURRENT_VREF_MV] == 100 and len(node.page(1)) == 14
    node.set(1, CURRENT_VREF_MV, 150)
    assert node.page(1)[CURRENT_VREF_MV] == 150 == board.get(1, CURRENT_VREF_MV)
    with pytest.raises(RuntimeError, match="range/mode"):
        node.set(1, CURRENT_VREF_MV, 0)
    with pytest.raises(RuntimeError, match="range/mode"):
        node.set(0, WATCHDOG_TIMEOUT, 0)  # plan D2: 0 is invalid in the merge
    page = list(node.page(2))
    page[CURRENT_VREF_MV], page[SAFE_STATE] = 145, 1
    node.write_page(2, page)
    assert node.page(2) == tuple(page)
    bad = list(page)
    bad[UPPER_LIMIT] = bad[5]  # lower >= upper: whole page rejected atomically
    with pytest.raises(RuntimeError, match="range/mode"):
        node.write_page(2, bad)
    assert node.page(2) == tuple(page)
    others = [node.page(i) for i in (0, 2, 3)]
    node.request(krabby.DEFAULTS, 1)
    assert node.page(1)[CURRENT_VREF_MV] == 100
    assert [node.page(i) for i in (0, 2, 3)] == others
    status = node.status()
    assert status["node"] == 1 and status["node_status"] & NODE_READY
    assert not status["node_status"] & NODE_ARMED
    assert all(m & MOTOR_INHIBITED for m in status["motor_status"])  # nobody drives
    assert node.uid() == "4B524142" "53494D00" "00000001"  # the sim twin's fixed identity


def test_krabby_py_motor_stream_and_status_commands(lib, krabby) -> None:
    board = board_with_pots(lib)
    node = usb_node(krabby, board)
    with pytest.raises(RuntimeError, match="disarmed"):
        node.motor(10, 0, 0)  # a motor command needs a USB ARM
    node.request(krabby.ARM)
    status = node.status()
    assert status["node_status"] & NODE_ARMED and status["commands"] == [0, 0, 0]
    assert [board.brake(m) for m in range(3)] == [False] * 3  # ARM alone stays Hi-Z
    for _ in range(3 * timeout_ms(board) // MOTOR_PERIOD_MS):
        node.motor(64, -64, 127)
        board.tick(MOTOR_PERIOD_MS)
    assert board.duty(0) == pytest.approx(64 / 127, abs=1e-3)
    assert board.duty(1) == pytest.approx(-64 / 127, abs=1e-3)
    assert board.duty(2) == pytest.approx(1.0)
    status = node.status()
    assert status["commands"] == [64, -64, 127]
    assert all(m & MOTOR_ACTIVE for m in status["motor_status"])
    before = status["samples"]
    board.tick(10)
    node.motor(0, 0, 0)
    assert node.status()["samples"] > before
    assert [board.brake(m) for m in range(3)] == [True] * 3  # a fresh zero follows safe_state 0


def test_krabby_py_sensors(lib, krabby) -> None:
    board = board_with_pots(lib)
    node = usb_node(krabby, board)
    board.set_pot(0, 1234)
    board.set_hall(0, -77)
    words = node.sensors(1)
    assert len(words) == 9
    assert words[3] == words[4] == 1234  # raw, filtered pot
    assert words[5] == -77  # encoder count
    assert words[6] == 1234  # native report_mode: position = selected feedback
    assert words[7] == board.status()["J1_DAC_CODE"]
    board.set_ok(1, REPORT_MODE, 1)
    assert node.sensors(1)[6] == 1234 * 65535 // 4095  # normalized over calibration 0..4095
    board0 = node.sensors(0)
    assert len(board0) == 9 and board0[8] == -(2**31)  # ntc_beta 0: no temperature
    board.set_ok(0, NTC_BETA, 3950)
    assert node.sensors(0)[8] == -(2**31)  # the sim NTC reads 0 (open): still no temperature


def test_krabby_py_reboot(lib, krabby) -> None:
    board = board_with_pots(lib)
    node = usb_node(krabby, board)
    delay = exported_u32(lib, "krabby_usb_reboot_delay_ms")
    assert node.request(krabby.REBOOT_ARM) == struct.pack("<I", REBOOT_KEY)
    node.reboot()
    assert board.reboot_count() == 0  # the reply goes out first
    board.tick(delay - 1)
    assert board.reboot_count() == 0
    board.tick(1)
    assert board.reboot_count() == 1


def test_reboot_authorization(lib) -> None:
    board = Board(lib, 1)
    window = exported_u32(lib, "krabby_usb_reboot_window_ms")
    key = struct.pack("<I", REBOOT_KEY)
    assert request(board, REBOOT_NOW, data=key)[0] == REBOOT_AUTH  # never armed
    request(board, REBOOT_ARM)
    assert request(board, REBOOT_NOW, data=b"\0\0\0\0")[0] == REBOOT_AUTH  # wrong key
    assert request(board, REBOOT_NOW, data=key)[0] == REBOOT_AUTH  # permission consumed
    request(board, REBOOT_ARM)
    board.tick(window)
    assert request(board, REBOOT_NOW, data=key)[0] == REBOOT_AUTH  # expired
    board.tick(100)
    assert board.reboot_count() == 0


def test_nothing_drives_between_reboot_now_and_the_reset(lib) -> None:
    """REBOOT_NOW disarms and sleeps every driver; until the reset neither a CAN SET_DUTY (which
    would otherwise auto-resume, D2) nor a USB ARM + MOTOR drives or wakes a driver."""
    board = board_with_pots(lib)
    delay = exported_u32(lib, "krabby_usb_reboot_delay_ms")
    key = struct.pack("<I", REBOOT_KEY)
    board.set_duty(0.5, -0.4, 0.0)
    assert board.duty(0) == pytest.approx(0.5)
    request(board, REBOOT_ARM)
    assert request(board, REBOOT_NOW, data=key)[0] == OK
    for _ in range(delay - 1):
        board.set_duty(0.5, -0.4, 0.3)
        board.tick(1)
        for m in range(3):
            assert board.duty(m) == 0.0 and not board.brake(m)
    assert board.reboot_count() == 0
    board.tick(1)
    assert board.reboot_count() == 1

    usb = board_with_pots(lib, 2)  # no SET_DUTY, so no hold-off: USB ARM is accepted
    request(usb, REBOOT_ARM)
    assert request(usb, REBOOT_NOW, data=key)[0] == OK
    assert arm(usb) == OK and motor(usb, 64, -64, 64) == OK
    usb.tick(delay - 1)
    for m in range(3):
        assert usb.duty(m) == 0.0 and not usb.brake(m)


# ------------------------------------------------------- D6 motor path and arbitration


def test_arm_is_required(lib) -> None:
    board = board_with_pots(lib)
    assert motor(board, 100) == DISARMED
    assert board.duty(0) == 0.0
    assert arm(board) == OK and motor(board, 100) == OK
    assert board.duty(0) == pytest.approx(100 / 127, abs=1e-3)
    assert request(board, DISARM)[0] == OK
    assert board.duty(0) == 0.0 and motor(board, 100) == DISARMED


def test_usb_refused_within_the_holdoff_after_a_set_duty(lib) -> None:
    board = board_with_pots(lib)
    holdoff = exported_u32(lib, "krabby_usb_can_holdoff_ms")
    board.set_duty(0.0, 0.0, 0.0)
    assert arm(board) == BUSY
    board.tick(holdoff - 1)  # the CAN command timeout fired long ago; still refused
    assert board.status()["CMD_TIMEOUT"] == 1
    assert arm(board) == BUSY
    assert motor(board, 50) == DISARMED
    board.tick(1)
    assert arm(board) == OK and motor(board, 50) == OK
    assert board.duty(0) > 0.0


def test_any_set_duty_disarms_usb(lib) -> None:
    board = board_with_pots(lib)
    assert arm(board) == OK and motor(board, 64) == OK
    assert board.duty(0) > 0.0
    board.set_duty(0.0, 0.25, 0.0)  # CAN takes over at once
    assert board.duty(0) == 0.0 and board.duty(1) == pytest.approx(0.25)
    assert not node_status(board)["node_status"] & NODE_ARMED
    assert motor(board, 64) == DISARMED
    assert board.duty(1) == pytest.approx(0.25)
    assert arm(board) == BUSY


def test_usb_watchdog_stops_and_needs_a_rearm(lib) -> None:
    board = board_with_pots(lib)
    board.set_ok(2, SAFE_STATE, 1)  # motor 2 Hi-Z; motors 1 and 3 brake
    limit = timeout_ms(board)
    assert arm(board) == OK and motor(board, 50, -50, 0) == OK
    board.tick(limit - 1)
    assert board.duty(0) > 0.0 and board.duty(1) < 0.0
    board.tick(1)
    assert [board.duty(m) for m in range(3)] == [0.0, 0.0, 0.0]
    assert [board.brake(m) for m in range(3)] == [True, False, True]  # configured safe states
    status = node_status(board)
    assert status["node_status"] & NODE_WATCHDOG_TIMEOUT and not status["node_status"] & NODE_ARMED
    assert board.status()["CMD_TIMEOUT"] == 0  # the CAN flag is CAN's alone
    assert motor(board, 50) == DISARMED
    board.tick(1000)
    assert board.duty(0) == 0.0
    assert arm(board) == OK
    assert not node_status(board)["node_status"] & NODE_WATCHDOG_TIMEOUT
    board.tick(limit)  # ARM starts the watchdog; with no MOTOR it fires again
    assert node_status(board)["node_status"] & NODE_WATCHDOG_TIMEOUT


def test_can_timeout_does_not_zero_a_usb_armed_drive(lib) -> None:
    board = board_with_pots(lib)
    board.set_ok(0, WATCHDOG_TIMEOUT, 255)  # both watchdogs 2.55 s: CAN still live at the hold-off
    limit = timeout_ms(board)
    holdoff = exported_u32(lib, "krabby_usb_can_holdoff_ms")
    assert limit > holdoff
    board.set_duty(0.5, 0.0, 0.0)
    last_set_duty = board.now
    board.tick(holdoff)
    assert board.duty(0) == pytest.approx(0.5)  # CAN still owns, its timeout not reached
    assert arm(board) == OK
    assert board.duty(0) == 0.0  # ARM ends CAN's drive, Hi-Z until a MOTOR
    while board.now - last_set_duty < 2 * limit:
        assert motor(board, 64) == OK
        board.tick(MOTOR_PERIOD_MS)
        assert board.duty(0) == pytest.approx(64 / 127, abs=1e-3)
    assert board.status()["CMD_TIMEOUT"] == 0
    assert node_status(board)["node_status"] & NODE_ARMED
    # D2 still holds for CAN: a SET_DUTY takes over and its silence stops the board.
    board.set_duty(0.3, 0.0, 0.0)
    board.tick(limit - 1)
    assert board.duty(0) == pytest.approx(0.3)
    board.tick(1)
    assert board.duty(0) == 0.0 and board.status()["CMD_TIMEOUT"] == 1


def test_stale_request_from_before_the_arm_is_refused(lib) -> None:
    board = board_with_pots(lib)
    before = board.usb_epoch()
    assert arm(board) == OK
    assert motor(board, 60, epoch=before) == DISARMED
    assert board.duty(0) == 0.0
    # The generation is captured at a line's first byte (Denny: "USB captures it at the first
    # line byte"), so a line that began before the ARM stays stale.
    board2 = board_with_pots(lib, 2)
    assert board2.usb_bytes(b"node mot") == []
    assert arm(board2) == OK
    assert board2.usb_bytes(b"or 60 0 0\n") == ["APP 01010B0300\r\n"]
    assert board2.usb_bytes(b"node motor 60 0 0\n") == ["APP 01010B0000\r\n"]


@pytest.mark.parametrize("node_id", [0, 7])
def test_unprovisioned_node_blocks_usb_jog_but_the_console_works(lib, krabby, node_id: int) -> None:
    board = board_with_pots(lib, node_id)
    node = usb_node(krabby, board)
    assert struct.unpack("<4I", node.request(krabby.VERSION))[:2] == (1, 4)
    node.set(1, CURRENT_VREF_MV, 130)
    assert node.page(1)[CURRENT_VREF_MV] == 130
    node.request(krabby.SAVE)
    assert board.write_count() == 1
    assert len(node.sensors(1)) == 9
    status = node.status()
    assert status["node"] == node_id and status["node_status"] & NODE_HW_INHIBIT
    assert arm(board) == HARDWARE
    assert motor(board, 100) == DISARMED
    assert [board.duty(m) for m in range(3)] == [0.0, 0.0, 0.0]


def test_save_is_refused_while_driving(lib) -> None:
    board = board_with_pots(lib)
    assert arm(board) == OK and motor(board, 64) == OK
    writes = board.write_count()
    assert request(board, SAVE)[0] == BUSY
    assert request(board, LOAD)[0] == BUSY
    assert board.write_count() == writes and board.duty(0) > 0.0
    assert motor(board, 0) == OK
    assert request(board, SAVE)[0] == OK
    assert board.write_count() == writes + 1 and board.last_write_hiz()
    assert not node_status(board)["node_status"] & NODE_ARMED  # SAVE disarms (Denny)
    # A CAN-driven board refuses a USB SAVE the same way.
    board.set_duty(0.5, 0.0, 0.0)
    assert request(board, SAVE)[0] == BUSY


def test_usb_drive_goes_through_polarity_and_travel_limits(lib) -> None:
    board = board_with_pots(lib)
    board.set_ok(1, OUTPUT_REVERSED, 1)
    board.set_ok(2, UPPER_LIMIT, 3000)
    board.set_ok(2, TRAVEL_LIMITS, 1)
    board.set_pot(1, 3500)  # motor 2 beyond its upper limit
    assert arm(board) == OK and motor(board, 127, 127, 0) == OK
    assert board.duty(0) == pytest.approx(-1.0)  # logical +, electrical PH low
    assert board.duty(1) == 0.0  # extend blocked at the upper limit
    status = node_status(board)
    assert status["motor_status"][1] & MOTOR_UPPER and status["motor_status"][1] & MOTOR_INHIBITED
    assert motor(board, 0, -127, 0) == OK
    assert board.duty(1) == pytest.approx(-1.0)  # retreat allowed


def test_usb_drive_hits_the_stuck_pot_latch(lib) -> None:
    board = board_with_pots(lib)
    stuck_ms = exported_u32(lib, "krabby_pot_stuck_time_ms")
    board.set_pot(0, 0)
    assert arm(board) == OK
    elapsed = 0
    while elapsed <= stuck_ms:
        assert motor(board, 50) == OK
        board.tick(MOTOR_PERIOD_MS)
        elapsed += MOTOR_PERIOD_MS
    assert board.duty(0) == 0.0
    status = node_status(board)
    assert status["motor_status"][0] & MOTOR_POT_STUCK and status["node_status"] & NODE_ARMED


def test_driver_fault_latches_disarms_usb_and_blocks_rearm(lib) -> None:
    board = board_with_pots(lib)
    assert arm(board) == OK and motor(board, 64) == OK
    board.set_fault(0, True)
    board.tick(1)
    assert board.duty(0) == 0.0
    status = node_status(board)
    assert status["node_status"] & NODE_HW_INHIBIT and not status["node_status"] & NODE_ARMED
    assert status["motor_status"][0] & MOTOR_DRIVER_FAULT
    assert arm(board) == HARDWARE  # USB ARM never clears the latch
    board.set_fault(0, False)
    assert arm(board) == HARDWARE
    board.set_ok(1, CURRENT_VREF_MV, 100)  # a config write clears it (core/safety.c rule)
    assert arm(board) == OK and motor(board, 64) == OK and board.duty(0) > 0.0


def latch_fault_under_usb(board: Board) -> None:
    assert arm(board) == OK and motor(board, 64) == OK
    board.set_fault(0, True)
    board.tick(1)
    assert node_status(board)["node_status"] & NODE_HW_INHIBIT


@pytest.mark.parametrize("op", [SET, DEFAULTS, LOAD])
def test_usb_config_write_clears_the_fault_latch_and_needs_a_new_arm(lib, op: int) -> None:
    board = board_with_pots(lib)
    assert request(board, SAVE)[0] == OK  # for LOAD
    latch_fault_under_usb(board)
    # Neither a USB keep-alive nor GET/SAVE clears it.
    assert motor(board, 0) == DISARMED
    assert request(board, GET, 0, 4, 4)[0] == OK
    assert request(board, SAVE)[0] == OK
    assert node_status(board)["node_status"] & NODE_HW_INHIBIT
    if op == SET:
        assert request(board, SET, 1, 16, 4, struct.pack("<i", 100))[0] == OK  # motor 1 CURRENT_VREF_MV
    elif op == DEFAULTS:
        assert request(board, DEFAULTS, 255)[0] == OK
    else:
        assert request(board, LOAD)[0] == OK
    status = node_status(board)
    assert not status["node_status"] & (NODE_HW_INHIBIT | NODE_ARMED)
    assert not status["motor_status"][0] & MOTOR_DRIVER_FAULT  # asleep: not qualified
    assert board.duty(0) == 0.0
    assert motor(board, 64) == DISARMED  # not driving after the clear: USB needs a new ARM
    # The driver fault is still present: the next drive wakes the driver and re-latches.
    assert arm(board) == OK and motor(board, 64) == OK
    board.tick(1)
    status = node_status(board)
    assert status["node_status"] & NODE_HW_INHIBIT and status["motor_status"][0] & MOTOR_DRIVER_FAULT
    assert board.duty(0) == 0.0
    board.set_fault(0, False)
    assert request(board, SET, 1, 16, 4, struct.pack("<i", 100))[0] == OK
    assert arm(board) == OK and motor(board, 64) == OK
    board.tick(1)
    assert board.duty(0) > 0.0


# ------------------------------------------------------- line assembly (CDC_AppPoll)


def test_line_assembly(lib) -> None:
    board = Board(lib, 1)
    assert board.usb_bytes(b"node version\r\n") == [board.usb("node version")]
    assert board.usb_bytes(b"\r\n\n") == []
    replies = board.usb_bytes(b"x" * 300 + b"\nnode get 1 4\n")
    assert replies == ["ERR invalid or too long command\r\n", "APP 010104000464000000\r\n"]
    assert board.usb_bytes(b"no\0de version\n") == ["ERR invalid or too long command\r\n"]
    assert board.usb_bytes(b"hello\n")[0].startswith("Hello")


def test_rx_overflow_drops_the_line_and_counts(lib) -> None:
    board = Board(lib, 1)
    board.usb_bytes(b"node arm")
    board.lib.usb_console_rx_overflow(ctypes.byref(board.leg))
    assert board.usb_bytes(b" junk\n") == []  # the damaged line never runs
    assert not node_status(board)["node_status"] & NODE_ARMED
    status = node_status(board)
    assert status["node_status"] & NODE_OVERFLOW and status["drops"] == 1
