"""The desk rig (P2 B2, decision 8): the boards' own C core on virtual CAN, in wall time.

Each board is the firmware's host build (``libkrabby_stm_host`` via ``StmBoardBridge``), one
per node, laid out on one or two buses (``LAYOUTS``). A pump thread runs them in wall time:

- every board keeps its own uptime clock (``now - boot`` in ms, never 0), so TELEMETRY and
  STATUS come every 50 ms and CMD_TIMEOUT 250 ms after the last SET_DUTY, as on a real board,
  with no 10 s cap;
- host frames the boards act on (SET_DUTY, CALIBRATE_n, CONFIG_REQUEST_n) reach every board on
  their bus within about a millisecond, and the boards' frames go back out on their bus;
- a joint model per motor (``JointModel``, P3a A9) turns the board's applied duty and its VREF
  (the DAC code its config applied) into motion: the pot, hall count and current the board
  reads next tick follow it. Switch ends cut the motor, mechanical ends hold the current at the
  VREF limit, VREF caps the current, and below a no-load current the joint doesn't move.

Injection (``RigBoards`` methods): driver fault, sensor error, current value, pot reading (a pot
reading 0 while driven latches POT_STUCK), frozen board, board reboot, an erased config page
(NO_CONFIG), a SAVE that doesn't hold a field, a joint's model, dead bus, delayed frames, a reported applied duty, muted config
replies, and IMU samples (rig-only frames, see ``firmware.stm.imu_slots``).

Two forms: ``in_process_rig`` (python-can virtual buses, for CI and in-process tests) and the
``vcan0`` form (``python -m firmware.sim.desk_rig_cli run``), with the HAL as its own process.
Both refuse any bus that isn't virtual (``firmware.sim.rig_guard``).

The C library keeps per-process global state (one set of boards, one sim clock), so run one
rig per process at a time, and never alongside another user of ``StmBoardBridge``.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from firmware.sim.can_board_bridge import Leg, StmBoardBridge
from firmware.sim.rig_guard import NotVirtualError, require_virtual
from firmware.stm import can_transport, codec, ids, imu_slots

logger = logging.getLogger(__name__)

PUMP_PERIOD_S = 0.001  # poll for host frames this often
TICK_PERIOD_S = 0.002  # tick idle boards this often
KRABBY_BOARD_ERROR_SENSOR = 0x01


# --- layouts ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """Which board nodes sit on which bus. Bus names are the names the SDK opens."""

    name: str
    buses: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def nodes(self) -> tuple[int, ...]:
        return tuple(node for _bus, nodes in self.buses for node in nodes)

    def bus_of(self, node: int) -> str:
        for bus, nodes in self.buses:
            if node in nodes:
                return bus
        raise KeyError(node)

    def on_interface(self, interface: str) -> "Layout":
        """This one-bus layout with its bus named *interface* (the vcan0 form)."""
        if len(self.buses) != 1:
            raise ValueError(f"layout {self.name!r} has {len(self.buses)} buses; vcan0 runs one")
        return Layout(self.name, ((interface, self.buses[0][1]),))


LAYOUTS: dict[str, Layout] = {
    # Six boards on one bus.
    "six": Layout("six", (("vcan0", (1, 2, 3, 4, 5, 6)),)),
    # One board (node 1), as the bench Orin had on 12-14.
    "one": Layout("one", (("vcan0", (1,)),)),
    # The bench Orin's P2 layout: node 1 on can0, one even node on can1 (in-process only).
    "bench": Layout("bench", (("can0", (1,)), ("can1", (2,)))),
    # The robot: legs 1, 3, 5 on can0 and 2, 4, 6 on can1, as ids.LEG_BUS_BY_ID (in-process only).
    "robot": Layout("robot", (("can0", (1, 3, 5)), ("can1", (2, 4, 6)))),
}


# --- joint model ---------------------------------------------------------------------------

END_KINDS = ("switch", "mechanical")
VREF_MV_MAX = 3000  # the firmware's current_vref_mv maximum (config.c)


def vref_mv_from_dac_code(code: int) -> float:
    """The VREF (mV) a DAC code stands for: the inverse of the board's
    ``(mV*4096*101+165000)/330000`` (``board_pins_stm32.c``), unrounded."""
    return float(code) * 330000.0 / (4096.0 * 101.0)


@dataclass(frozen=True)
class JointModelParams:
    """One motor (P3a A9): duty gives speed past a deadband, VREF caps the current, and each end
    of the stroke is a limit switch or a mechanical stop.

    Position ``x`` is 0..1 of the stroke; + is extending (x rising). ``counts_per_stroke``: hip
    actuator 200 mm at 5.33 counts/mm (measured 2026-11-24).

    - Current: free running it is ``idle_ma + ma_per_duty * |duty|``, at least ``no_load_ma``
      and never above the limit VREF
      sets, ``vref_mv * ma_per_vref_mv`` (the board's nominal current-sense scaling: 3000 mV is
      about 9.9 A). With the drive off it reads ``floor_ma``, the channel's no-drive floor.
    - ``no_load_ma``: the current the joint needs to move at all. With the VREF limit below it,
      the joint doesn't move and the current sits at the limit.
    - ``low_end`` / ``high_end`` (``"switch"`` or ``"mechanical"``): a switch end cuts the motor
      (position holds, current falls to the floor); a mechanical end holds the current at the
      VREF limit. Driving away from an end is free running again.
    - ``drive_sign``: -1 for a motor wired so + duty retracts. ``pot_sign`` / ``hall_sign``: -1
      for a sensor that falls as the joint extends (M2's hall count is negated in board pins).
    - ``pot_zero_below``: a dead zone at the pot's 0 rail. It reads 0 while the joint is within this
      share of the stroke of that end (the bench SLA08's reads 0 over the rod's last few mm).
    """

    deadband: float = 0.05
    vmax_stroke_s: float = 0.25
    pot_low: int = 400
    pot_span: int = 3300
    counts_per_stroke: int = 1066
    idle_ma: int = 50
    ma_per_duty: int = 2000
    floor_ma: int = 0
    ma_per_vref_mv: float = 3.3
    no_load_ma: int = 200  # below the 330 mA a board's default 100 mV allows, so it still moves
    low_end: str = "mechanical"
    high_end: str = "mechanical"
    drive_sign: int = 1
    pot_sign: int = 1
    hall_sign: int = 1
    pot_zero_below: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.pot_zero_below < 1.0:
            raise ValueError(f"pot_zero_below must be in [0, 1), got {self.pot_zero_below!r}")
        for name in ("low_end", "high_end"):
            if getattr(self, name) not in END_KINDS:
                raise ValueError(f"{name} must be one of {END_KINDS}, got {getattr(self, name)!r}")
        for name in ("drive_sign", "pot_sign", "hall_sign"):
            if getattr(self, name) not in (1, -1):
                raise ValueError(f"{name} must be 1 or -1, got {getattr(self, name)!r}")


# The bench's two actuator types. Both have a limit switch at each end.
# - The SLA08, read on its pot, as measured at P3a's sitting 1 (12-18): the pot reads 2 at the - end
#   and 594 at the + end, 592 counts over 200 mm, and 0 over the rod's last 1 to 6 mm before the -
#   switch (here 3 mm, 0.015 of the stroke); it moved 164 to 176 counts/s at duty 0.5 (Y17), about
#   0.6 strokes/s at full duty. Its no-load 1.8 A is still a stand-in (P3a's audit, about 545 mV,
#   from a variant that doesn't exist; the bench unit moved at 500 mV).
# - The YH8, read on its hall count, is a stand-in: 203.2 mm at 5.33 counts/mm.
PRESETS: dict[str, JointModelParams] = {
    "default": JointModelParams(),
    "sla08": JointModelParams(
        pot_low=2, pot_span=592, pot_zero_below=0.015, vmax_stroke_s=0.6, no_load_ma=1800,
        low_end="switch", high_end="switch",
    ),
    "yh8": JointModelParams(counts_per_stroke=1083, no_load_ma=300, low_end="switch", high_end="switch"),
}


class JointModel:
    """Position from applied duty and VREF; the pot, hall count and current the board reads
    follow it (see ``JointModelParams``)."""

    def __init__(self, params: JointModelParams | None = None, x: float = 0.5) -> None:
        self.params = params or JointModelParams()
        self.x = min(1.0, max(0.0, float(x)))
        self.duty = 0.0
        self.hall_zero = 0
        # An injected jam (``RigBoards.jam``): the joint can't pass this x either way, and held
        # against it draws the VREF limit, as at a mechanical end.
        self.jam_x: float | None = None
        self.jam_from = 0  # the sign of the drive that brought it to the jam (0: not at it)
        self.state = "idle"  # idle, free, below_no_load, jammed, or the end it is held at: switch, mechanical
        self._current_ma = self.params.floor_ma

    def speed(self, duty: float) -> float:
        """Stroke per second for an applied (electrical) duty, free running (+ extends)."""
        p = self.params
        magnitude = abs(duty)
        if magnitude <= p.deadband:
            return 0.0
        scaled = min(1.0, (magnitude - p.deadband) / (1.0 - p.deadband))
        return p.vmax_stroke_s * scaled * (1.0 if duty > 0 else -1.0) * p.drive_sign

    def limit_ma(self, vref_mv: float) -> float:
        return max(0.0, float(vref_mv)) * self.params.ma_per_vref_mv

    def step(self, duty: float, dt: float, vref_mv: float = VREF_MV_MAX) -> None:
        p = self.params
        self.duty = float(duty)
        limit = self.limit_ma(vref_mv)
        v = self.speed(self.duty)
        if self.duty == 0.0:
            self.state, self._current_ma = "idle", p.floor_ma
            return
        free_ma = min(float(p.idle_ma + p.ma_per_duty * abs(self.duty)), limit)
        if v == 0.0:  # inside the deadband: driven, but nothing moves
            self.state, self._current_ma = "idle", free_ma
            return
        end = p.high_end if (v > 0 and self.x >= 1.0) else p.low_end if (v < 0 and self.x <= 0.0) else None
        if end == "switch":
            self.state, self._current_ma = "switch", p.floor_ma  # the switch cut the motor
        elif end == "mechanical":
            self.state, self._current_ma = "mechanical", limit
        elif limit < p.no_load_ma:
            self.state, self._current_ma = "below_no_load", limit
        elif self._jammed(v, max(0.0, dt)):
            self.x = self.jam_x  # driven into the jam: held there at the VREF limit
            self.state, self._current_ma = "jammed", limit
        else:
            self.x = min(1.0, max(0.0, self.x + v * max(0.0, dt)))
            # Running, it draws at least its no-load current.
            self.state, self._current_ma = "free", min(max(float(p.no_load_ma), free_ma), limit)

    def _jammed(self, v: float, dt: float) -> bool:
        """Whether a drive at speed *v* for *dt* meets the jam (and stays held against it)."""
        if self.jam_x is None:
            return False
        gap = self.jam_x - self.x
        if gap == 0.0:
            return self.jam_from != 0 and (v > 0) == (self.jam_from > 0)
        if gap * v > 0 and abs(gap) <= abs(v) * dt:
            self.jam_from = 1 if v > 0 else -1
            return True
        return False

    @property
    def stalled(self) -> bool:
        """Held at an end or below the no-load current while driven."""
        return self.state in ("switch", "mechanical", "below_no_load", "jammed")

    @property
    def pot(self) -> int:
        frac = self.x if self.params.pot_sign > 0 else 1.0 - self.x
        if frac < self.params.pot_zero_below:
            return 0  # the dead zone at the pot's 0 rail
        return int(round(self.params.pot_low + self.params.pot_span * frac))

    def _hall_raw(self) -> int:
        return int(round(self.x * self.params.counts_per_stroke)) * self.params.hall_sign

    @property
    def hall(self) -> int:
        return self._hall_raw() - self.hall_zero

    @property
    def current_ma(self) -> int:
        return int(round(self._current_ma))

    def lose_encoder_zero(self) -> None:
        """A board reset restarts its hall counter at 0 wherever the joint is."""
        self.hall_zero = self._hall_raw()


# --- boards -------------------------------------------------------------------------------


def _forwarded(can_id: int) -> bool:
    """Frames the boards act on: SET_DUTY, CALIBRATE_n and CONFIG_REQUEST_n."""
    return (
        can_id == ids.CAN_ID_SET_DUTY
        or ids.CAN_ID_CALIBRATE_BASE <= can_id < ids.CAN_ID_TELEMETRY_BASE
        or ids.CAN_ID_CONFIG_REQUEST_BASE <= can_id < ids.CAN_ID_CONFIG_REPLY_BASE
    )


@dataclass
class _Board:
    node: int
    bus: str
    leg: Leg
    boot: float
    joints: list[JointModel]
    last_model_t: float
    frozen: bool = False
    delay_s: float = 0.0
    current_override: dict[int, int] = field(default_factory=dict)
    pot_override: dict[int, int] = field(default_factory=dict)
    duty_report: dict[int, float] = field(default_factory=dict)  # TELEMETRY's J#_DUTY, rewritten
    mute_config_replies: bool = False
    # alter_next_save: (writes seen when armed, page, field, value): after the board's next SAVE,
    # its page keeps *value* in that field instead (a SAVE that didn't hold).
    alter_next_save: tuple[int, int, int, int] | None = None
    config_replies_muted: int = 0
    last_set_duty_uptime_ms: int | None = None
    frames_sent: int = 0
    last_frame_lag_s: float | None = None
    outq: collections.deque = field(default_factory=collections.deque)


@dataclass
class _ImuStream:
    slot: str
    period_s: float
    valid: bool
    roll: float
    pitch: float
    gyro: tuple[float, float, float]
    accel: tuple[float, float, float]
    buses: tuple[str, ...]
    next_at: float = 0.0
    sent: int = 0


class RigBoards:
    """The rig's boards on their buses, run in wall time by one pump thread.

    *buses* maps each layout bus name to the python-can bus the rig sends and receives on.
    Every one must pass the virtual-only guard. *boot_offsets_s* starts a node's uptime that
    far in (e.g. 20 s, to show there's no 10 s cap). *clock* is the monotonic clock.
    """

    def __init__(
        self,
        layout: Layout,
        buses: dict[str, Any],
        *,
        bridge: StmBoardBridge | None = None,
        clock: Callable[[], float] = time.monotonic,
        boot_offsets_s: dict[int, float] | None = None,
        joint_params: JointModelParams | None = None,
        start_x: float = 0.5,
    ) -> None:
        missing = {name for name, _ in layout.buses} - set(buses)
        if missing:
            raise ValueError(f"no bus given for {sorted(missing)}")
        for bus in buses.values():
            require_virtual(bus)
        self.layout = layout
        self._buses = dict(buses)
        self._bridge = bridge or StmBoardBridge()
        self._clock = clock
        self._lock = threading.RLock()  # every C call, and the boards' state
        self._dead: set[str] = set()
        self._imu: dict[str, _ImuStream] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        now = clock()
        offsets = boot_offsets_s or {}
        self._boards: dict[int, _Board] = {}
        for bus_name, nodes in layout.buses:
            for node in nodes:
                leg = self._bridge.create_leg(node)
                board = _Board(
                    node=node,
                    bus=bus_name,
                    leg=leg,
                    boot=now - float(offsets.get(node, 0.0)),
                    joints=[JointModel(joint_params, start_x) for _ in range(3)],
                    last_model_t=now,
                )
                self._boards[node] = board
                self._apply_model_locked(board)

    # -- lifecycle --

    def start(self) -> "RigBoards":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="desk-rig-pump", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
            if self._thread.is_alive():
                logger.warning("desk rig pump did not stop within 2 s")
        for bus in self._buses.values():
            with contextlib.suppress(Exception):
                bus.shutdown()

    def __enter__(self) -> "RigBoards":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- the pump --

    def _uptime_ms(self, board: _Board, now: float) -> int:
        # Never 0: telemetry_due() reads a last-sent time of 0 as "never sent".
        return max(1, int((now - board.boot) * 1000.0)) & 0xFFFFFFFF

    def _apply_model_locked(self, board: _Board) -> None:
        for m, joint in enumerate(board.joints):
            self._bridge.set_pot(board.leg, m, board.pot_override.get(m, joint.pot))
            self._bridge.set_hall(board.leg, m, joint.hall)
            self._bridge.set_current_ma(
                board.leg, m, board.current_override.get(m, joint.current_ma)
            )

    def _tick_locked(self, board: _Board, now: float, rx: list[tuple[int, bytes]]) -> None:
        uptime = self._uptime_ms(board, now)
        for can_id, data in rx:
            self._bridge.inject_rx(board.leg, can_id, data)
            if can_id == ids.CAN_ID_SET_DUTY:
                board.last_set_duty_uptime_ms = uptime
        self._bridge.set_tick_ms(uptime)
        self._bridge.app_tick(board.leg, uptime)
        if board.alter_next_save is not None:
            writes, page, fld, value = board.alter_next_save
            if self._bridge.config_write_count(board.leg) > writes:
                saved = self._bridge.saved_config(board.leg)
                if saved is not None:
                    saved[page][fld] = value
                    self._bridge.write_saved_config(board.leg, saved)
                board.alter_next_save = None
        for frame_id, payload in self._bridge.drain_tx(board.leg):
            if board.mute_config_replies and ids.config_reply_leg_id_from_frame(frame_id) == board.node:
                board.config_replies_muted += 1
                continue
            if board.duty_report and ids.telemetry_leg_id_from_frame(frame_id) == board.node:
                payload = _with_reported_duty(frame_id, payload, board.duty_report)
            board.outq.append((now + board.delay_s, now, frame_id, payload))
        dt = now - board.last_model_t
        board.last_model_t = now
        for m, joint in enumerate(board.joints):
            vref_mv = vref_mv_from_dac_code(self._bridge.dac_code(board.leg, m))
            joint.step(self._bridge.get_duty(board.leg, m), dt, vref_mv)
        self._apply_model_locked(board)

    def _send(self, bus_name: str, frame_id: int, payload: bytes) -> bool:
        if bus_name in self._dead:
            return False
        try:
            can_transport.send_fd_frame(self._buses[bus_name], frame_id, payload)
        except Exception:  # noqa: BLE001 - a full virtual queue must not kill the pump
            logger.debug("desk rig send failed on %s", bus_name, exc_info=True)
            return False
        return True

    def _flush_locked(self, board: _Board, now: float) -> None:
        while board.outq and board.outq[0][0] <= now:
            _release, made, frame_id, payload = board.outq.popleft()
            if self._send(board.bus, frame_id, payload):
                board.frames_sent += 1
                board.last_frame_lag_s = now - made

    def _send_imu_locked(self, now: float) -> None:
        for stream in self._imu.values():
            if now < stream.next_at:
                continue
            payload = imu_slots.encode_rig_imu(
                sample_time=now,
                valid=stream.valid,
                roll=stream.roll,
                pitch=stream.pitch,
                gyro=stream.gyro,
                accel=stream.accel,
            )
            for bus_name in stream.buses:
                self._send(bus_name, imu_slots.RIG_IMU_ID_BY_SLOT[stream.slot], payload)
            stream.sent += 1
            # A fixed schedule, so the pump's pass time doesn't slow the rate down; after a
            # gap of more than one period it restarts from now rather than bursting.
            stream.next_at += stream.period_s
            if stream.next_at < now:
                stream.next_at = now + stream.period_s

    def _receive(self) -> dict[str, list[tuple[int, bytes]]]:
        rx: dict[str, list[tuple[int, bytes]]] = {}
        for bus_name, bus in self._buses.items():
            while True:
                try:
                    msg = bus.recv(timeout=0.0)
                except Exception:  # noqa: BLE001 - a downed vcan0 must not kill the pump
                    logger.debug("desk rig receive failed on %s", bus_name, exc_info=True)
                    msg = None
                if msg is None:
                    break
                if bus_name in self._dead or getattr(msg, "is_error_frame", False):
                    continue
                can_id = int(msg.arbitration_id)
                if _forwarded(can_id):
                    rx.setdefault(bus_name, []).append((can_id, bytes(msg.data)))
        return rx

    def pump_once(self, now: float | None = None) -> None:
        """One pump pass: deliver host frames, tick the boards, send what is due."""
        rx = self._receive()
        with self._lock:
            now = self._clock() if now is None else now
            for board in self._boards.values():
                frames = rx.get(board.bus, [])
                if board.frozen:
                    continue  # a frozen board neither ticks nor keeps what arrives meanwhile
                if frames or now - board.last_model_t >= TICK_PERIOD_S:
                    self._tick_locked(board, now, frames)
                self._flush_locked(board, now)
            self._send_imu_locked(now)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.pump_once()
            except Exception:  # noqa: BLE001 - log loudly; a dead pump reads as frozen boards
                logger.exception("desk rig pump pass failed")
            time.sleep(PUMP_PERIOD_S)

    # -- reading --

    def board_uptime_ms(self, node: int) -> int:
        with self._lock:
            return self._uptime_ms(self._boards[node], self._clock())

    def last_set_duty_uptime_ms(self, node: int) -> int | None:
        """The board's uptime when it processed the newest SET_DUTY (None before any)."""
        with self._lock:
            return self._boards[node].last_set_duty_uptime_ms

    def joint(self, node: int, motor: int) -> JointModel:
        return self._boards[node].joints[motor]

    def frame_lag_s(self, node: int) -> float | None:
        """How long the board's newest sent frame waited after the board made it."""
        with self._lock:
            return self._boards[node].last_frame_lag_s

    def snapshot(self) -> dict[str, Any]:
        """The rig's own view (plain JSON types), for the CLI's ``status``."""
        with self._lock:
            now = self._clock()
            boards = []
            for board in self._boards.values():
                boards.append(
                    {
                        "node": board.node,
                        "bus": board.bus,
                        "uptime_ms": self._uptime_ms(board, now),
                        "frozen": board.frozen,
                        "delay_s": board.delay_s,
                        "frames_sent": board.frames_sent,
                        "joints": [
                            {
                                "x": round(j.x, 4),
                                "hall": j.hall,
                                "pot": j.pot,
                                "duty": round(j.duty, 4),
                                "state": j.state,
                                "current_ma": board.current_override.get(m, j.current_ma),
                            }
                            for m, j in enumerate(board.joints)
                        ],
                    }
                )
            return {
                "layout": self.layout.name,
                "dead_buses": sorted(self._dead),
                "imu": {s: {"sent": st.sent, "valid": st.valid} for s, st in self._imu.items()},
                "boards": boards,
            }

    # -- injection --

    def _board(self, node: int) -> _Board:
        try:
            return self._boards[node]
        except KeyError:
            raise ValueError(f"node {node} is not in layout {self.layout.name!r}") from None

    @staticmethod
    def _check_motor(motor: int) -> int:
        if not isinstance(motor, int) or not 0 <= motor < 3:
            raise ValueError(f"motor {motor!r} is not 0..2 (joints 1..3)")
        return motor

    def set_joint(self, node: int, motor: int, params: JointModelParams, x: float | None = None) -> None:
        """Put a new joint model on one motor (P3a A9), at *x* (default: where the old one was).
        The board's hall counter carries on from where it is."""
        self._check_motor(motor)
        with self._lock:
            board = self._board(node)
            old = board.joints[motor]
            joint = JointModel(params, old.x if x is None else x)
            joint.hall_zero = joint._hall_raw() - old.hall  # noqa: SLF001
            board.joints[motor] = joint
            self._apply_model_locked(board)

    def jam(self, node: int, motor: int, x: float | None) -> None:
        """Jam one joint at *x* (0..1 of its stroke; None clears it): it can't pass *x* either way,
        and held against it draws the VREF limit, like a mechanical end (P3a A7's "stuck")."""
        self._check_motor(motor)
        if x is not None and not 0.0 < float(x) < 1.0:
            raise ValueError(f"a jam is inside the stroke, 0 < x < 1, got {x!r}")
        with self._lock:
            joint = self._board(node).joints[motor]
            joint.jam_x, joint.jam_from = (None if x is None else float(x)), 0

    def erase_config(self, node: int) -> None:
        """A freshly flashed board: its config page erased, then a reset, so it boots with no
        saved config (NO_CONFIG) and the firmware's defaults."""
        with self._lock:
            self._bridge.erase_config_page(self._board(node).leg)
        self.reboot(node)

    def saved_config(self, node: int) -> list[list[int]] | None:
        """What the board's config page holds (pages x fields; page 1..3 = joint 1..3), or None."""
        with self._lock:
            return self._bridge.saved_config(self._board(node).leg)

    def config_writes(self, node: int) -> int:
        """How many SAVEs the board has written."""
        with self._lock:
            return self._bridge.config_write_count(self._board(node).leg)

    def alter_next_save(self, node: int, page: int, field: int, value: int) -> None:
        """After the board's next SAVE, its page holds *value* in (*page*, *field*) instead of
        what it saved: a SAVE that didn't hold, for a read-back check to catch."""
        with self._lock:
            board = self._board(node)
            board.alter_next_save = (self._bridge.config_write_count(board.leg), page, field, value)

    def set_driver_fault(self, node: int, motor: int, on: bool = True) -> None:
        """The driver's nFAULT; the board latches it once that driver is awake (driving)."""
        with self._lock:
            self._bridge.set_fault(self._board(node).leg, self._check_motor(motor), on)

    def set_sensor_error(self, node: int, on: bool = True) -> None:
        with self._lock:
            self._bridge.set_board_errors(
                self._board(node).leg, KRABBY_BOARD_ERROR_SENSOR if on else 0
            )

    def set_current(self, node: int, motor: int, milliamps: int | None) -> None:
        """Override the model's current for one motor (None clears the override)."""
        self._check_motor(motor)
        with self._lock:
            board = self._board(node)
            if milliamps is None:
                board.current_override.pop(motor, None)
            else:
                board.current_override[motor] = int(milliamps)
            self._apply_model_locked(board)

    def set_pot(self, node: int, motor: int, raw: int | None) -> None:
        """Override the pot reading the board's ADC sees for one motor (None clears it)."""
        self._check_motor(motor)
        with self._lock:
            board = self._board(node)
            if raw is None:
                board.pot_override.pop(motor, None)
            else:
                board.pot_override[motor] = int(raw)
            self._apply_model_locked(board)

    def report_duty(self, node: int, motor: int, duty: float | None) -> None:
        """Rewrite the applied duty the board's TELEMETRY reports for one motor (None clears it).

        Only the report changes: the board's own drive, and the joint model, follow what it
        really applies. For a host that must see applied duty before it acts."""
        self._check_motor(motor)
        with self._lock:
            board = self._board(node)
            if duty is None:
                board.duty_report.pop(motor, None)
            else:
                board.duty_report[motor] = float(duty)

    def mute_config_replies(self, node: int, muted: bool = True) -> None:
        """The board still acts on CONFIG_REQUEST, but its CONFIG_REPLY frames are dropped."""
        with self._lock:
            self._board(node).mute_config_replies = muted

    def config_replies_muted(self, node: int) -> int:
        with self._lock:
            return self._board(node).config_replies_muted

    def freeze(self, node: int, frozen: bool = True) -> None:
        """A frozen board stops ticking and sending; frames for it meanwhile are dropped."""
        with self._lock:
            board = self._board(node)
            board.frozen = frozen
            board.outq.clear()
            if not frozen:
                board.last_model_t = self._clock()

    def reboot(self, node: int) -> None:
        """Reset the board: app restart, uptime from 0 now, the hall counter's zero lost.

        The configuration page (and with it the board-cal bit) survives, as on a real board.
        """
        with self._lock:
            board = self._board(node)
            self._bridge.restart_leg_app(board.leg)
            now = self._clock()
            board.boot = now
            board.last_model_t = now
            board.outq.clear()
            board.last_set_duty_uptime_ms = None
            for joint in board.joints:
                joint.step(0.0, 0.0)  # the drive is off after a reset
                joint.lose_encoder_zero()
            self._apply_model_locked(board)

    def kill_bus(self, bus_name: str, dead: bool = True) -> None:
        """The rig goes silent on *bus_name*: nothing sent, and what arrives is dropped."""
        if bus_name not in self._buses:
            raise ValueError(f"no bus {bus_name!r} in layout {self.layout.name!r}")
        with self._lock:
            if dead:
                self._dead.add(bus_name)
            else:
                self._dead.discard(bus_name)

    def delay_frames(
        self, delay_s: float, *, node: int | None = None, bus: str | None = None
    ) -> None:
        """Hold one board's (or one bus's) outgoing frames *delay_s* before sending; 0 clears."""
        if (node is None) == (bus is None):
            raise ValueError("give exactly one of node or bus")
        with self._lock:
            targets = [b for b in self._boards.values() if b.node == node or b.bus == bus]
            if not targets:
                what = f"node {node}" if node is not None else f"bus {bus!r}"
                raise ValueError(f"{what} is not in layout {self.layout.name!r}")
            for board in targets:
                board.delay_s = max(0.0, float(delay_s))

    def imu_stream(
        self,
        slot: str,
        *,
        rate_hz: float = 100.0,
        valid: bool = True,
        roll: float = 0.0,
        pitch: float = 0.0,
        gyro: tuple[float, float, float] = (0.0, 0.0, 0.0),
        accel: tuple[float, float, float] = (0.0, 0.0, 9.81),
        buses: tuple[str, ...] | None = None,
    ) -> None:
        """Send rig IMU samples for *slot* at *rate_hz* (replacing any stream for it)."""
        if slot not in imu_slots.RIG_IMU_ID_BY_SLOT:
            raise ValueError(f"unknown IMU slot {slot!r}")
        if rate_hz <= 0:
            raise ValueError("rate_hz must be positive")
        with self._lock:
            self._imu[slot] = _ImuStream(
                slot=slot,
                period_s=1.0 / rate_hz,
                valid=valid,
                roll=roll,
                pitch=pitch,
                gyro=tuple(gyro),
                accel=tuple(accel),
                buses=tuple(buses) if buses else tuple(self._buses),
            )

    def imu_stop(self, slot: str) -> None:
        with self._lock:
            self._imu.pop(slot, None)


def _with_reported_duty(frame_id: int, payload: bytes, duties: dict[int, float]) -> bytes:
    """*payload* (a TELEMETRY frame) with J#_DUTY set for each motor in *duties*, other signals
    kept bit for bit (raw values, no scaling)."""
    message = codec.load_database().get_message_by_frame_id(frame_id)
    values = message.decode(payload, decode_choices=False, scaling=False)
    for motor, duty in duties.items():
        values[f"J{motor + 1}_DUTY"] = int(round(duty / 0.001))
    return bytes(message.encode(values, scaling=False))


# --- the in-process form ------------------------------------------------------------------


def _open_virtual(channel: str):
    import can

    return can.interface.Bus(
        interface="virtual",
        channel=channel,
        fd=True,
        bitrate=can_transport.ARBITRATION_BITRATE,
        data_bitrate=can_transport.DATA_BITRATE,
    )


class RigHostBus:
    """What an SDK or HAL gets in-process: its own python-can virtual bus on the rig's channel.

    Never ``InProcessVirtualCanFdBus``: a plain virtual bus never hands back its own sends, so
    the SDK's foreign-frame rule holds. When the rig kills this bus, every send raises
    python-can's ``CanOperationError``, as a downed interface does.
    """

    rig_virtual = True

    def __init__(self, name: str, bus: Any, dead: Callable[[], bool]) -> None:
        self.name = name
        self._bus = bus
        self._dead = dead

    @property
    def wrapped_bus(self) -> Any:
        """The python-can bus underneath, which the guard checks is a ``VirtualBus``."""
        return self._bus

    def send(self, msg: Any, timeout: float | None = None) -> None:
        if self._dead():
            import can

            raise can.CanOperationError(f"rig: {self.name} is down")
        self._bus.send(msg, timeout)

    def recv(self, timeout: float | None = None):
        return self._bus.recv(timeout)

    def shutdown(self) -> None:
        self._bus.shutdown()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._bus, item)


@dataclass
class InProcessRig:
    """``in_process_rig``'s handle: the boards, and the bus each layout name maps to."""

    boards: RigBoards
    channels: dict[str, str]
    host_buses: list[RigHostBus] = field(default_factory=list)


@contextlib.contextmanager
def in_process_rig(
    layout: Layout | str = "six",
    **board_kwargs: Any,
) -> Iterator[InProcessRig]:
    """Run the rig on python-can virtual buses in this process, for tests and CI.

    While it runs, ``can_transport.open_socketcan_fd(name)`` for a layout bus name (``vcan0``,
    or ``can0``/``can1``) returns a fresh virtual bus on that bus's rig channel (unique to this
    rig), so ``KrabbyMCUCANSDK`` and the HAL connect as they do on the robot; any other name is
    refused. The names stay the robot's, so the SDK's per-leg routing runs as on the robot.
    """
    layout = LAYOUTS[layout] if isinstance(layout, str) else layout
    tag = uuid.uuid4().hex[:12]
    channels = {name: f"desk-rig-{tag}-{name}" for name, _ in layout.buses}
    rig_buses = {name: _open_virtual(channel) for name, channel in channels.items()}
    handle: InProcessRig | None = None
    original = can_transport.open_socketcan_fd

    def opener(channel: str, **_kw: Any) -> RigHostBus:
        if channel not in channels:
            raise NotVirtualError(
                f"desk rig ({layout.name}): no bus {channel!r}; this rig has {sorted(channels)}"
            )
        assert handle is not None
        host = RigHostBus(
            channel,
            _open_virtual(channels[channel]),
            lambda name=channel: name in handle.boards._dead,  # noqa: SLF001
        )
        require_virtual(host)
        handle.host_buses.append(host)
        return host

    boards = RigBoards(layout, rig_buses, **board_kwargs)
    handle = InProcessRig(boards=boards, channels=channels)
    can_transport.open_socketcan_fd = opener
    try:
        with boards:
            yield handle
    finally:
        can_transport.open_socketcan_fd = original
        for host in handle.host_buses:
            with contextlib.suppress(Exception):
                host.shutdown()
