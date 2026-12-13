"""Drive one leg board in libkrabby_stm_host (core + Isaac pins) for safety/config tests.

Time is the sim clock: every call sets krabby_sim_set_tick_ms(board.now) before it runs
firmware code, exactly as can_robot_core does each physics step.
"""

from __future__ import annotations

import ctypes
import struct
import subprocess
from pathlib import Path

from firmware.sim.can_board_bridge import Leg, stm_host_library_candidates
from firmware.stm import codec, ids

REPO_ROOT = Path(__file__).resolve().parents[4]
LIB_PATH = stm_host_library_candidates()[0]
UNO_BENCH = REPO_ROOT / "firmware" / "stm" / "uno-v0.3" / "bench"

LEG_P = ctypes.POINTER(Leg)
U8_P = ctypes.POINTER(ctypes.c_uint8)


def load_stm_host_lib() -> ctypes.CDLL:
    if not LIB_PATH.is_file():
        subprocess.run(["make", "-C", str(REPO_ROOT / "firmware"), "host-stm"], check=True)
    lib = ctypes.CDLL(str(LIB_PATH))
    sigs = {
        "board_pins_isaac_create": ([ctypes.c_uint8], ctypes.c_void_p),
        "app_init": ([LEG_P, ctypes.c_void_p], None),
        "app_tick": ([LEG_P, ctypes.c_uint32], None),
        "can_handler_on_frame": ([LEG_P, ctypes.c_uint32, U8_P, ctypes.c_uint8], None),
        "krabby_sim_inject_rx": ([LEG_P, ctypes.c_uint32, U8_P, ctypes.c_uint8], None),
        "telemetry_handler_tick": ([LEG_P, ctypes.c_uint32], None),
        "telemetry_handler_send_status": ([LEG_P, ctypes.c_uint32], None),
        "telemetry_handler_send_telemetry": ([LEG_P], None),
        "krabby_sim_set_tick_ms": ([ctypes.c_int], None),
        "krabby_sim_get_duty": ([LEG_P, ctypes.c_int], ctypes.c_float),
        "krabby_sim_set_pot": ([LEG_P, ctypes.c_int, ctypes.c_uint16], None),
        "krabby_sim_set_hall": ([LEG_P, ctypes.c_int, ctypes.c_int32], None),
        "krabby_sim_set_fault": ([LEG_P, ctypes.c_int, ctypes.c_int], None),
        "krabby_sim_get_safe_brake": ([LEG_P, ctypes.c_int], ctypes.c_int),
        "krabby_sim_set_current_ma": ([LEG_P, ctypes.c_int, ctypes.c_uint16], None),
        "krabby_sim_set_board_errors": ([LEG_P, ctypes.c_uint8], None),
        "krabby_sim_pop_tx": (
            [LEG_P, ctypes.POINTER(ctypes.c_uint32), U8_P, ctypes.POINTER(ctypes.c_uint8)],
            ctypes.c_int,
        ),
        "krabby_sim_config_page_load": ([ctypes.c_void_p, U8_P, ctypes.c_size_t], ctypes.c_int),
        "krabby_sim_config_page_read": ([ctypes.c_void_p, U8_P, ctypes.c_size_t], ctypes.c_int),
        "krabby_sim_config_write_count": ([ctypes.c_void_p], ctypes.c_uint32),
        "krabby_sim_config_last_write_hiz": ([ctypes.c_void_p], ctypes.c_int),
        "leg_config_decode_image": (
            [U8_P, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int32 * 56)],
            ctypes.c_bool,
        ),
        "leg_config_encode_image": (
            [ctypes.POINTER(ctypes.c_int32 * 56), U8_P, ctypes.c_size_t],
            ctypes.c_size_t,
        ),
        "leg_config_valid": ([ctypes.POINTER(ctypes.c_int32 * 56)], ctypes.c_bool),
        "leg_config_defaults_all": ([ctypes.POINTER(ctypes.c_int32 * 56)], None),
        "calibration_joint_calibrating": ([LEG_P, ctypes.c_uint8], ctypes.c_bool),
        "calibration_joint_calibrated": ([LEG_P, ctypes.c_uint8], ctypes.c_bool),
        "calibration_active": ([LEG_P], ctypes.c_bool),
        "safety_node_invalid": ([LEG_P], ctypes.c_bool),
        "safety_pot_stuck": ([LEG_P, ctypes.c_int], ctypes.c_bool),
        "safety_usb_epoch": ([LEG_P], ctypes.c_uint32),
        "usb_console_line": (
            [LEG_P, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32],
            ctypes.c_uint,
        ),
        "usb_console_rx_byte": (
            [LEG_P, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32],
            ctypes.c_uint,
        ),
        "usb_console_rx_overflow": ([LEG_P], None),
        "krabby_sim_reboot_count": ([ctypes.c_void_p], ctypes.c_uint32),
    }
    for name, (argtypes, restype) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def exported_u32(lib: ctypes.CDLL, name: str) -> int:
    """A compiled constant exported by core/ as `const uint32_t` (tests never repeat numbers)."""
    return int(ctypes.c_uint32.in_dll(lib, name).value)


def placeholder(lib: ctypes.CDLL, name: str) -> int:
    """A compiled PLACEHOLDER constant (step-0b DATA) exported by core/."""
    return exported_u32(lib, name)


def u8_buffer(data: bytes):
    return (ctypes.c_uint8 * max(len(data), 1)).from_buffer_copy(data or b"\0")


def c_decode_image(lib: ctypes.CDLL, image: bytes) -> list[list[int]] | None:
    out = (ctypes.c_int32 * 56)()
    if not lib.leg_config_decode_image(u8_buffer(image), len(image), ctypes.byref(out)):
        return None
    return [list(out[p * 14 : (p + 1) * 14]) for p in range(4)]


def c_defaults(lib: ctypes.CDLL) -> list[list[int]]:
    out = (ctypes.c_int32 * 56)()
    lib.leg_config_defaults_all(ctypes.byref(out))
    return [list(out[p * 14 : (p + 1) * 14]) for p in range(4)]


class Board:
    """One leg board (node switch value `node_id`) on its own sim clock."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        node_id: int,
        *,
        page: bytes | None = None,
        now: int = 1000,
    ) -> None:
        self.lib = lib
        self.node_id = node_id
        self.now = now
        self.seq = 0
        self.pins = lib.board_pins_isaac_create(node_id)
        assert self.pins
        if page is not None:
            assert lib.krabby_sim_config_page_load(self.pins, u8_buffer(page), len(page)) == 0
        self.leg = Leg()
        self._sync_clock()
        lib.app_init(ctypes.byref(self.leg), self.pins)
        lib.app_tick(ctypes.byref(self.leg), self.now)
        self.drain()

    # ---- clock ----
    def _sync_clock(self) -> None:
        self.lib.krabby_sim_set_tick_ms(self.now)

    def tick(self, ms: int = 1) -> None:
        """Advance the sim clock ms milliseconds, one app_tick per millisecond."""
        for _ in range(ms):
            self.now += 1
            self._sync_clock()
            self.lib.app_tick(ctypes.byref(self.leg), self.now)

    def reset(self) -> None:
        """Board reset: app_init again on the same pins (config page survives)."""
        self._sync_clock()
        self.lib.app_init(ctypes.byref(self.leg), self.pins)
        self.lib.app_tick(ctypes.byref(self.leg), self.now)
        self.drain()

    # ---- frames ----
    def frame(self, can_id: int, data: bytes) -> None:
        """Deliver one RX frame the way the sim does: queue it, then app_tick at the current time."""
        self._sync_clock()
        self.lib.krabby_sim_inject_rx(ctypes.byref(self.leg), can_id, u8_buffer(data), len(data))
        self.lib.app_tick(ctypes.byref(self.leg), self.now)

    def drain(self) -> list[tuple[int, bytes]]:
        frames = []
        can_id = ctypes.c_uint32()
        length = ctypes.c_uint8()
        buf = (ctypes.c_uint8 * 64)()
        while self.lib.krabby_sim_pop_tx(
            ctypes.byref(self.leg), ctypes.byref(can_id), buf, ctypes.byref(length)
        ):
            frames.append((int(can_id.value), bytes(buf[: length.value])))
        return frames

    @property
    def leg_id(self) -> int:
        return self.node_id

    def set_duty(self, j1: float, j2: float = 0.0, j3: float = 0.0, *, all_legs: bool = False) -> None:
        rows = []
        for lid in ids.LEG_IDS:
            if all_legs or lid == self.node_id:
                rows.append((j1, j2, j3))
            else:
                rows.append((0.0, 0.0, 0.0))
        _fid, data = codec.encode_set_duty(codec.set_duty_values_from_grid(tuple(rows)))
        self.frame(ids.set_duty_can_id(), data)

    def config_raw(self, op: int, page: int = 0, field: int = 0, value: int = 0) -> dict:
        """CONFIG_REQUEST packed by hand (out-of-range ops/pages allowed); returns the reply."""
        self.seq = (self.seq + 1) & 0xFF
        data = struct.pack("<BBBBi", self.seq, op, page, field, value)
        self.drain()
        self.frame(ids.config_request_can_id(self.leg_id), data)
        replies = [
            payload for cid, payload in self.drain() if cid == ids.config_reply_can_id(self.leg_id)
        ]
        assert len(replies) == 1, replies
        reply = codec.decode_config_reply(self.leg_id, replies[0])
        assert reply["seq"] == self.seq
        assert (reply["op"], reply["page"], reply["field"]) == (op, page, field)
        return reply

    def get(self, page: int, field: int) -> int:
        reply = self.config_raw(ids.CONFIG_OP_GET, page, field)
        assert reply["result"] == ids.CONFIG_RESULT_OK
        return int(reply["value"])

    def set(self, page: int, field: int, value: int) -> int:
        return int(self.config_raw(ids.CONFIG_OP_SET, page, field, value)["result"])

    def set_ok(self, page: int, field: int, value: int) -> None:
        assert self.set(page, field, value) == ids.CONFIG_RESULT_OK

    def all_fields(self) -> list[list[int]]:
        return [
            [self.get(page, field) for field in range(12 if page == 0 else 14)] for page in range(4)
        ]

    def status(self) -> dict:
        self.drain()
        self._sync_clock()
        self.lib.telemetry_handler_send_status(ctypes.byref(self.leg), self.now)
        frames = [p for cid, p in self.drain() if cid == ids.status_can_id(self.leg_id)]
        assert len(frames) == 1
        return codec.decode_status(self.leg_id, frames[0])

    def telemetry(self) -> dict:
        self.drain()
        self._sync_clock()
        self.lib.telemetry_handler_send_telemetry(ctypes.byref(self.leg))
        frames = [p for cid, p in self.drain() if cid == ids.telemetry_can_id(self.leg_id)]
        assert len(frames) == 1
        return codec.decode_telemetry(self.leg_id, frames[0])

    # ---- pins ----
    def duty(self, motor: int) -> float:
        return float(self.lib.krabby_sim_get_duty(ctypes.byref(self.leg), motor))

    def brake(self, motor: int) -> bool:
        return bool(self.lib.krabby_sim_get_safe_brake(ctypes.byref(self.leg), motor))

    def set_pot(self, motor: int, value: int) -> None:
        self.lib.krabby_sim_set_pot(ctypes.byref(self.leg), motor, value)

    def set_hall(self, motor: int, value: int) -> None:
        self.lib.krabby_sim_set_hall(ctypes.byref(self.leg), motor, value)

    def set_fault(self, motor: int, fault: bool) -> None:
        self.lib.krabby_sim_set_fault(ctypes.byref(self.leg), motor, 1 if fault else 0)

    def set_board_errors(self, flags: int) -> None:
        self.lib.krabby_sim_set_board_errors(ctypes.byref(self.leg), flags)

    def page_bytes(self, size: int = 4096) -> bytes:
        buf = (ctypes.c_uint8 * size)()
        assert self.lib.krabby_sim_config_page_read(self.pins, buf, size) == 0
        return bytes(buf)

    def write_count(self) -> int:
        return int(self.lib.krabby_sim_config_write_count(self.pins))

    def last_write_hiz(self) -> bool:
        return bool(self.lib.krabby_sim_config_last_write_hiz(self.pins))

    # ---- USB console (core/usb_console.c, as the board's CDC poll drives it) ----
    USB_RESPONSE_MAX = 320

    def usb_epoch(self) -> int:
        return int(self.lib.safety_usb_epoch(ctypes.byref(self.leg)))

    def usb(self, line: str, *, epoch: int | None = None) -> str:
        """One complete text line at the current sim time; `epoch` = the ARM generation the
        line's first byte was stamped with (default: current, i.e. not stale)."""
        self._sync_clock()
        out = ctypes.create_string_buffer(self.USB_RESPONSE_MAX)
        buf = ctypes.create_string_buffer(line.encode("ascii"), 256)
        stamp = self.usb_epoch() if epoch is None else epoch
        n = self.lib.usb_console_line(ctypes.byref(self.leg), buf, out, len(out), stamp, self.now)
        return out.raw[:n].decode("ascii")

    def usb_bytes(self, data: bytes) -> list[str]:
        """Feed raw received bytes one at a time; return every reply produced."""
        self._sync_clock()
        replies = []
        out = ctypes.create_string_buffer(self.USB_RESPONSE_MAX)
        for byte in data:
            n = self.lib.usb_console_rx_byte(
                ctypes.byref(self.leg), byte, self.usb_epoch(), out, len(out), self.now
            )
            if n:
                replies.append(out.raw[:n].decode("ascii"))
        return replies

    def app(self, packet: bytes, *, epoch: int | None = None) -> bytes:
        """`app <hex>`: one raw request; returns the decoded response bytes."""
        reply = self.usb("app " + packet.hex(), epoch=epoch)
        assert reply.startswith("APP ") and reply.endswith("\r\n"), reply
        return bytes.fromhex(reply[4:-2])

    def reboot_count(self) -> int:
        return int(self.lib.krabby_sim_reboot_count(self.pins))
