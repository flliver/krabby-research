"""KrabbyMCUCANSDK — CAN-FD leg bus."""

from __future__ import annotations

import collections
import functools
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from firmware.stm import can_transport, codec, ids, imu_slots

logger = logging.getLogger(__name__)

DutyGrid = list[list[float]]

# SET_DUTY resend rate. The board stops every motor when no valid SET_DUTY arrives for
# watchdog_timeout (default 250 ms), so anything that must keep moving, or keep a
# calibration alive, resends at 50 Hz.
STREAM_HZ = 50.0

# Indirection so tests can run the pacing loops on a fake clock. The receive stamps and the
# robot state's ages (``firmware.stm.robot_state``) read this same hook.
_monotonic = time.monotonic
_sleep = time.sleep

# Received-frame kinds the SDK stamps (``RxStamp``), per leg.
RX_KINDS = ("telemetry", "status", "board_info", "config_reply")

# STATUS ``uptime_ms`` is a u32. A drop from within this many ms of the top to under it is a
# wrap (about 49.7 days of uptime), not a reboot.
_UPTIME_WRAP_WINDOW_MS = 10_000
_UPTIME_TOP = 1 << 32

# Foreign-frame events kept for ``foreign_frames_since`` (older ones are counted as dropped).
FOREIGN_EVENTS_KEPT = 64


def _all_buses_virtual(buses: list[Any]) -> bool:
    """True only if every bus passes the desk rig's virtual-only guard. Never raises.

    Gates the rig's IMU frames (``imu_slots.RIG_IMU_IDS``). On any refusal or error (a real
    interface, a Jetson, no ``ip``, the guard missing) the answer is False and nothing else
    changes, so ``connect()`` behaves as before on the robot.
    """
    if not buses:
        return False
    try:
        from firmware.sim.rig_guard import is_virtual

        return all(is_virtual(bus) for bus in buses)
    except Exception:  # noqa: BLE001 - must never break connect()
        return False


# Id blocks of the frames the boards act on. The SDK's own socket never receives what it
# sent (SocketCAN's recv_own_msgs and python-can virtual's receive_own_messages are off), so
# one of these arriving on it came from another socket: another process, or another host.
_CALIBRATE_IDS = range(ids.CAN_ID_CALIBRATE_BASE, ids.CAN_ID_TELEMETRY_BASE)
_CONFIG_REQUEST_IDS = range(ids.CAN_ID_CONFIG_REQUEST_BASE, ids.CAN_ID_CONFIG_REPLY_BASE)


# The frame tap's signature (``set_frame_sink``): direction ("rx" or "tx"), the bus's channel
# name, the CAN id, the payload, is-FD, bit-rate switch, is-error-frame, and the frame's stamp
# on the host monotonic clock (``_monotonic``: B1's receive stamp, or the time after the send).
FrameSink = Callable[[str, "str | None", int, bytes, bool, bool, bool, float], None]


class ConfigTimeoutError(TimeoutError):
    """No matching CONFIG_REPLY arrived in time."""


class ConfigInFlightError(RuntimeError):
    """A CONFIG_REQUEST to that leg is already waiting for its reply (one per board)."""


class CanSendError(OSError):
    """A SET_DUTY send failed on one bus (``channel`` names it)."""

    def __init__(self, channel: str, cause: BaseException) -> None:
        super().__init__(f"SET_DUTY send failed on {channel}: {cause}")
        self.channel = channel


@dataclass(frozen=True)
class RxStamp:
    """When the newest frame of one kind from one leg arrived, and how many have.

    ``mono`` is the host monotonic clock (``_monotonic``) when the receive callback ran;
    ``prev_mono`` the one before it (``mono - prev_mono`` is the last period). ``kernel`` is
    python-can's ``msg.timestamp`` (SocketCAN's kernel receive time, a wall clock that jumps
    with NTP): kept for latency figures only, never for ages. ``channel`` is the bus it came on.
    """

    count: int
    mono: float
    prev_mono: float | None
    kernel: float | None
    channel: str | None


@dataclass(frozen=True)
class ForeignFrame:
    """A SET_DUTY, CALIBRATE_n or CONFIG_REQUEST_n this SDK didn't send (another sender)."""

    seq: int
    mono: float
    kernel: float | None
    channel: str | None
    name: str
    leg_id: int | None


@dataclass(frozen=True)
class ForeignFrames:
    """``foreign_frames_since`` result: events newer than the caller's seq, oldest first.

    ``dropped`` counts newer events no longer kept; ``last_seq`` is the newest seq so far
    (pass it back next time).
    """

    events: tuple[ForeignFrame, ...]
    dropped: int
    last_seq: int


@dataclass(frozen=True)
class SentDuty:
    """The SET_DUTY grid last sent on one bus (clamped duties, legs 1..6) and when."""

    grid: tuple[tuple[float, float, float], ...]
    mono: float


@dataclass(frozen=True)
class RxSnapshot:
    """One consistent copy of what the SDK has received and sent (``rx_snapshot``)."""

    telemetry: dict[int, dict[str, Any]]
    status: dict[int, dict[str, Any]]
    board_info: dict[int, dict[str, Any]]
    stamps: dict[tuple[int, str], RxStamp]
    uptime_resets: dict[int, int]
    last_uptime_reset_mono: dict[int, float]
    foreign_total: int
    last_foreign: ForeignFrame | None
    sent: dict[str, SentDuty]
    channels: tuple[str, ...]
    receive_alive: dict[str, bool]
    error_frames: dict[str, int]
    undecodable: dict[str, int]
    sink_errors: int = 0


def _channel_key(channel: str | None) -> str:
    return channel if channel is not None else "unknown"


def _notifier_alive(notifier: Any) -> bool:
    """False once a python-can Notifier's receive thread has died (or it was stopped)."""
    if getattr(notifier, "exception", None) is not None:
        return False
    if getattr(notifier, "_stopped", False):
        return False
    threads = [r for r in getattr(notifier, "_readers", []) if isinstance(r, threading.Thread)]
    return all(thread.is_alive() for thread in threads)


@dataclass(frozen=True)
class ConfigReply:
    """One CONFIG_REPLY_n (echoed seq/op/page/field, result code, value)."""

    seq: int
    op: int
    page: int
    field: int
    result: int
    value: int

    @property
    def ok(self) -> bool:
        return self.result == ids.CONFIG_RESULT_OK

    @property
    def result_name(self) -> str:
        return ids.CONFIG_RESULT_NAMES.get(self.result, f"RESULT_{self.result}")


@dataclass(frozen=True)
class ConfigTicket:
    """One CONFIG_REQUEST_n sent by ``config_send``: what to match its reply on, and when it went.

    ``sent_mono`` is on ``_monotonic``, taken after the send.
    """

    leg_id: int
    seq: int
    op: int
    page: int
    field: int
    value: int
    sent_mono: float

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.seq, self.op, self.page, self.field)


@dataclass(frozen=True)
class CalibrationReport:
    """Unsolicited end-of-calibration CONFIG_REPLY (seq 0, op SAVE, page joint, field 7).

    ``result``: 0 OK (saved), 7 BUSY_ARMED (endpoints in RAM only, SAVE refused), 4 HARDWARE
    (flash error), 2 RANGE_MODE (span too small or negative: wrong polarity). ``span`` is
    calibration_max minus calibration_min.
    """

    leg_id: int
    joint_id: int
    result: int
    span: int

    @property
    def ok(self) -> bool:
        return self.result == ids.CONFIG_RESULT_OK

    @property
    def result_name(self) -> str:
        return ids.CONFIG_RESULT_NAMES.get(self.result, f"RESULT_{self.result}")


@dataclass(frozen=True)
class CalibrationOutcome:
    """What ``KrabbyMCUCANSDK.calibrate`` saw.

    ``state``: ``report`` (the board reported the end), ``ended`` (CALIBRATING dropped with
    no report: aborted, or the report was lost), ``not_started`` (CALIBRATING never seen) or
    ``timeout``.
    """

    state: str
    report: CalibrationReport | None = None
    telemetry_seen: bool = False
    calibrated: bool = False


def _clamp_duty(value: float) -> float:
    if value < -1.0:
        return -1.0
    if value > 1.0:
        return 1.0
    return float(value)


class KrabbyMCUCANSDK:
    """Host SDK: dual-bus SET_DUTY TX and background telemetry decode."""

    def __init__(
        self,
        *,
        virtual: bool = False,
        interfaces: tuple[str, ...] | None = None,
    ) -> None:
        self._virtual = virtual
        self._interfaces = interfaces
        self._buses: list[Any] = []
        self._buses_by_channel: dict[str, Any] = {}
        self._notifiers: list[Any] = []
        self._notifiers_by_channel: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._duty: DutyGrid = [[0.0, 0.0, 0.0] for _ in range(6)]
        self._telemetry: dict[int, dict[str, Any]] = {leg: {} for leg in ids.LEG_IDS}
        self._board_info: dict[int, dict[str, Any]] = {leg: {} for leg in ids.LEG_IDS}
        self._connected = False
        # Config/status/calibration-report state. ``_cond`` shares ``_lock``.
        self._cond = threading.Condition(self._lock)
        self._status: dict[int, dict[str, Any]] = {leg: {} for leg in ids.LEG_IDS}
        self._status_count: dict[int, int] = {leg: 0 for leg in ids.LEG_IDS}
        self._cal_reports: list[CalibrationReport] = []
        # One CONFIG_REQUEST in flight per leg (the board's rule): ``_config_waiting`` holds its
        # match key until the reply is taken or the request is given up. Blocking callers of one
        # leg queue on that leg's lock; no leg's wait holds another's.
        self._config_leg_locks: dict[int, threading.Lock] = {leg: threading.Lock() for leg in ids.LEG_IDS}
        self._config_seq = 0
        self._config_waiting: dict[int, tuple[int, int, int, int]] = {}
        self._config_reply: dict[int, ConfigReply] = {}
        # Receive stamps, reboots, foreign frames and what was sent (``rx_snapshot``).
        self._stamps: dict[tuple[int, str], RxStamp] = {}
        self._uptime_resets: dict[int, int] = {leg: 0 for leg in ids.LEG_IDS}
        self._last_uptime_reset_mono: dict[int, float] = {}
        self._foreign: collections.deque[ForeignFrame] = collections.deque(
            maxlen=FOREIGN_EVENTS_KEPT
        )
        self._foreign_total = 0
        self._foreign_warned: set[tuple[str, str]] = set()
        self._sent: dict[str, SentDuty] = {}
        self._error_frames: dict[str, int] = {}
        self._undecodable: dict[str, int] = {}
        self._undecodable_warned: set[tuple[str, str]] = set()
        # The two IMU slots (``robot_state``'s ``imu``). The desk rig's IMU frames fill them only
        # when every bus is virtual (decided at connect); P2b's IMUs write here too.
        self.imu = imu_slots.ImuSlots()
        self._rig_imu = False
        # Optional frame tap (the run log, ``firmware.stm.run_log``): every frame received and
        # every frame sent, raw. Set before ``connect()``. It must not block; it never raises
        # into the SDK (counted in ``_sink_errors`` instead).
        self._frame_sink: FrameSink | None = None
        self._sink_errors = 0
        self._sink_errors_lock = threading.Lock()

    @property
    def telemetry(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            return {leg: dict(fields) for leg, fields in self._telemetry.items()}

    @property
    def board_info(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            return {leg: dict(fields) for leg, fields in self._board_info.items()}

    @property
    def status(self) -> dict[int, dict[str, Any]]:
        """Latest decoded STATUS_n per leg (flag bits as 0/1 ints; empty until one arrives)."""
        with self._lock:
            return {leg: dict(fields) for leg, fields in self._status.items()}

    def status_count(self, leg_id: int) -> int:
        """Number of STATUS_n frames received from *leg_id* so far."""
        with self._lock:
            return self._status_count[leg_id]

    @property
    def calibration_reports(self) -> list[CalibrationReport]:
        """Every end-of-calibration report received so far, oldest first."""
        with self._lock:
            return list(self._cal_reports)

    def set_frame_sink(self, sink: FrameSink | None) -> None:
        """Tap every frame received and sent (see ``FrameSink``). Call before ``connect()``.

        Receive: called first in the receive callback, error frames included, with the frame's
        receive stamp. Send: called after each send that succeeded, stamped after it. A sink
        that raises is counted (``rx_snapshot().sink_errors``) and never reaches the SDK.
        """
        self._frame_sink = sink

    def _tap(
        self,
        direction: str,
        channel: str | None,
        can_id: int,
        data: bytes,
        is_fd: bool,
        brs: bool,
        is_error: bool,
        mono: float,
    ) -> None:
        sink = self._frame_sink
        if sink is None:
            return
        try:
            sink(direction, channel, can_id, data, is_fd, brs, is_error, mono)
        except Exception:  # noqa: BLE001 - a raising sink would kill the receive thread
            self._count_sink_error()

    def _count_sink_error(self) -> None:
        with self._sink_errors_lock:
            self._sink_errors += 1

    def connect(self) -> None:
        if self._connected:
            return
        import can

        ifaces = self._interfaces
        if ifaces is None:
            ifaces = can_transport.interfaces_for_mode(virtual=self._virtual)
        codec.load_database()
        for channel in ifaces:
            bus = can_transport.open_socketcan_fd(channel)
            with self._lock:  # rx_snapshot reads these dicts from other threads
                self._buses.append(bus)
                self._buses_by_channel[channel] = bus
            notifier = can.Notifier(bus, [functools.partial(self._on_message, channel=channel)])
            with self._lock:
                self._notifiers.append(notifier)
                self._notifiers_by_channel[channel] = notifier
        self._rig_imu = _all_buses_virtual(list(self._buses))
        if self._rig_imu:
            logger.info("every CAN bus is virtual: accepting the desk rig's IMU frames")
        self._connected = True

    @property
    def rig_imu_accepted(self) -> bool:
        """True when ``connect()`` found every bus virtual, so rig IMU frames fill ``imu``."""
        return self._rig_imu

    def close(self) -> None:
        # Detach under the lock, then stop outside it: a receive callback takes the lock, so
        # stopping (joining) a notifier while holding it could deadlock.
        with self._lock:
            notifiers = list(self._notifiers)
            buses = list(self._buses)
            self._notifiers.clear()
            self._notifiers_by_channel.clear()
            self._buses.clear()
            self._buses_by_channel.clear()
        for notifier in notifiers:
            notifier.stop()
        for bus in buses:
            bus.shutdown()
        self._connected = False

    def rx_snapshot(self) -> RxSnapshot:
        """One consistent copy of the received frames, their stamps and what was sent.

        Taken under the SDK's lock, so every field belongs to the same instant.
        """
        with self._lock:
            channels = tuple(self._buses_by_channel)
            return RxSnapshot(
                telemetry={leg: dict(f) for leg, f in self._telemetry.items()},
                status={leg: dict(f) for leg, f in self._status.items()},
                board_info={leg: dict(f) for leg, f in self._board_info.items()},
                stamps=dict(self._stamps),
                uptime_resets=dict(self._uptime_resets),
                last_uptime_reset_mono=dict(self._last_uptime_reset_mono),
                foreign_total=self._foreign_total,
                last_foreign=self._foreign[-1] if self._foreign else None,
                sent=dict(self._sent),
                channels=channels,
                receive_alive={
                    ch: _notifier_alive(n) for ch, n in self._notifiers_by_channel.items()
                },
                error_frames=dict(self._error_frames),
                undecodable=dict(self._undecodable),
                sink_errors=self._sink_errors,
            )

    def foreign_frames_since(self, seq: int = 0) -> ForeignFrames:
        """Foreign-frame events with a seq above *seq*, oldest first (see ``ForeignFrames``)."""
        with self._lock:
            kept = tuple(e for e in self._foreign if e.seq > seq)
            newer = max(0, self._foreign_total - seq)
            return ForeignFrames(
                events=kept, dropped=max(0, newer - len(kept)), last_seq=self._foreign_total
            )

    def send_calibration(self, leg_id: int, joint_id: int) -> None:
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        if joint_id not in ids.JOINT_IDS:
            raise ValueError(f"joint_id must be 1, 2 or 3, got {joint_id!r}")
        frame_id, data = codec.encode_calibrate(leg_id, joint_id)
        self._send_on_leg_bus(leg_id, frame_id, data)

    def set_duty(self, leg_id: int, j1: float, j2: float, j3: float) -> None:
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        with self._lock:
            row = leg_id - 1
            self._duty[row] = [_clamp_duty(j1), _clamp_duty(j2), _clamp_duty(j3)]
            self._transmit_set_duty_locked()

    def set_duties(self, duties: tuple[float, ...] | list[float]) -> None:
        payload = codec.set_duty_values_flat(tuple(duties))
        with self._lock:
            for leg_id in ids.LEG_IDS:
                row = leg_id - 1
                self._duty[row] = [
                    _clamp_duty(payload[f"L{leg_id}_J{j}"]) for j in ids.JOINT_IDS
                ]
            self._transmit_set_duty_locked()

    def resend_duties(self) -> None:
        """Retransmit the cached SET_DUTY grid unchanged (the 50 Hz keep-alive)."""
        with self._lock:
            self._transmit_set_duty_locked()

    def stream_duty(
        self,
        leg_id: int,
        j1: float,
        j2: float,
        j3: float,
        *,
        duration_s: float | None = None,
        hz: float = STREAM_HZ,
        final_zero: bool = True,
    ) -> int:
        """Send one leg's duties, then resend them at *hz* for *duration_s* (forever if None).

        Every other leg is held at zero. Runs until *duration_s* elapses or the caller
        interrupts it (KeyboardInterrupt propagates). With ``final_zero`` (default) a closing
        all-zero frame follows; ``final_zero=False`` ends without it, so the board's own
        command timeout has to stop the joint (the timeout test rule). Returns the number of
        duty frames sent, not counting the closing one.
        """
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        if hz <= 0.0:
            raise ValueError(f"hz must be positive, got {hz!r}")
        if not self._buses:
            raise RuntimeError("not connected")
        period = 1.0 / hz
        start = _monotonic()
        end = None if duration_s is None else start + float(duration_s)
        next_at = start
        frames = 0
        try:
            while end is None or next_at < end - 1e-9:
                delay = next_at - _monotonic()
                if delay > 0.0:
                    _sleep(delay)
                if frames == 0:
                    # Other legs may hold cached duties from earlier calls: zero them first.
                    with self._lock:
                        self._duty = [[0.0, 0.0, 0.0] for _ in range(6)]
                    self.set_duty(leg_id, j1, j2, j3)
                else:
                    self.resend_duties()
                frames += 1
                next_at += period
                now = _monotonic()
                if next_at < now:  # fell behind: resync, no catch-up burst
                    next_at = now + period
        finally:
            if final_zero:
                try:
                    self.set_duties((0.0,) * 18)
                except OSError:
                    logger.warning("closing zero SET_DUTY frame failed", exc_info=True)
        return frames

    def _zero_duties_and_send(self) -> None:
        with self._lock:
            self._duty = [[0.0, 0.0, 0.0] for _ in range(6)]
            self._transmit_set_duty_locked()

    def stop(self) -> list[str]:
        """Zero every duty and send one all-zero SET_DUTY on each bus, best effort.

        A bus whose send fails is logged and skipped, so the buses that still work get
        their zero frame (a dead bus's legs stop on the board's own command timeout).
        Returns the channels whose send failed.
        """
        with self._lock:
            self._duty = [[0.0, 0.0, 0.0] for _ in range(6)]
            return self._transmit_set_duty_locked(best_effort=True)

    def calibrate(
        self,
        leg_id: int,
        joint_id: int,
        *,
        timeout_s: float = 30.0,
        start_timeout_s: float = 2.0,
        report_grace_s: float = 0.5,
        hz: float = STREAM_HZ,
    ) -> CalibrationOutcome:
        """Run the board's stall calibration for one joint and wait for its report.

        The board calibrates only while a SET_DUTY stream is live and aborts on command
        silence or any nonzero duty, so this sends one all-zero SET_DUTY, then CALIBRATE, then
        all-zero keep-alives at *hz* until the end-of-calibration report arrives, CALIBRATING
        drops (then *report_grace_s* more for the report), CALIBRATING is never seen within
        *start_timeout_s*, or *timeout_s* passes. It then stops sending; the board's command
        timeout stops anything still running. All six legs are held at zero meanwhile.
        """
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        if joint_id not in ids.JOINT_IDS:
            raise ValueError(f"joint_id must be 1, 2 or 3, got {joint_id!r}")
        if not self._buses:
            raise RuntimeError("not connected")
        period = 1.0 / hz
        calibrating_key = f"J{joint_id}_CALIBRATING"
        calibrated_key = f"J{joint_id}_CALIBRATED"
        with self._lock:
            reports_seen = len(self._cal_reports)
        self._zero_duties_and_send()
        _sleep(period)  # the board must see a live stream before CALIBRATE
        self.send_calibration(leg_id, joint_id)
        start = _monotonic()
        next_at = start + period
        seen_calibrating = False
        ended_at: float | None = None

        def outcome(state: str, report: CalibrationReport | None = None) -> CalibrationOutcome:
            fields = self.telemetry.get(leg_id) or {}
            return CalibrationOutcome(
                state,
                report=report,
                telemetry_seen=bool(fields),
                calibrated=bool(fields.get(calibrated_key)),
            )

        while True:
            with self._lock:
                fresh = [
                    r
                    for r in self._cal_reports[reports_seen:]
                    if r.leg_id == leg_id and r.joint_id == joint_id
                ]
            if fresh:
                return outcome("report", fresh[0])
            now = _monotonic()
            fields = self.telemetry.get(leg_id) or {}
            if fields.get(calibrating_key):
                seen_calibrating = True
                ended_at = None
            elif seen_calibrating and ended_at is None:
                ended_at = now
            if ended_at is not None and now - ended_at >= report_grace_s:
                return outcome("ended")
            if not seen_calibrating and now - start >= start_timeout_s:
                return outcome("not_started")
            if now - start >= timeout_s:
                return outcome("timeout")
            delay = next_at - now
            if delay > 0.0:
                _sleep(delay)
            self._zero_duties_and_send()
            next_at += period
            if next_at < _monotonic():  # fell behind: resync, no catch-up burst
                next_at = _monotonic() + period

    def config_request(
        self,
        leg_id: int,
        op: int,
        page: int = 0,
        field: int = 0,
        value: int = 0,
        *,
        timeout_s: float = 1.0,
    ) -> ConfigReply:
        """Send one CONFIG_REQUEST_n and wait for the reply with the same seq/op/page/field.

        Blocks up to *timeout_s*: for tools run with the HAL stopped, never for the bus owner,
        which uses ``config_send`` and ``config_poll``. One request is in flight per leg (the
        board's rule): a second caller for the same leg waits its turn, and another leg's
        request isn't held up. Raises ``ConfigTimeoutError`` if no matching reply arrives. A
        non-OK ``result`` is returned, not raised.
        """
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        if not self._buses:
            raise RuntimeError("not connected")
        with self._config_leg_locks[leg_id]:
            ticket = self.config_send(leg_id, op, page, field, value)
            reply = None
            try:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._matching_reply_locked(ticket) is not None, timeout_s
                    )
                reply = self.config_poll(ticket)
            finally:
                if reply is None:
                    self.config_cancel(ticket)
        if reply is None:
            raise ConfigTimeoutError(
                f"leg {leg_id}: no CONFIG_REPLY to {ids.CONFIG_OP_NAMES.get(op, op)} "
                f"page {page} field {field} within {timeout_s:g} s"
            )
        return reply

    def config_send(
        self, leg_id: int, op: int, page: int = 0, field: int = 0, value: int = 0
    ) -> ConfigTicket:
        """Send one CONFIG_REQUEST_n and return at once: ``config_poll`` takes its reply.

        Never waits for the board. Raises ``ConfigInFlightError`` while an earlier request to
        *leg_id* is unanswered and not given up (``config_cancel``): one per board. A failed
        send raises (and leaves nothing in flight).
        """
        if leg_id not in ids.LEG_IDS:
            raise ValueError(f"leg_id out of range: {leg_id!r}")
        if not self._buses:
            raise RuntimeError("not connected")
        with self._cond:
            if leg_id in self._config_waiting:
                raise ConfigInFlightError(f"leg {leg_id}: a CONFIG_REQUEST is already in flight")
            seq = self._config_seq % 255 + 1  # 1..255; seq 0 is the board's own
            frame_id, data = codec.encode_config_request(leg_id, seq, op, page, field, value)
            self._config_seq = seq
            key = (seq, op, page, field)
            self._config_waiting[leg_id] = key
            self._config_reply.pop(leg_id, None)
        try:
            self._send_on_leg_bus(leg_id, frame_id, data)
        except BaseException:
            with self._cond:
                if self._config_waiting.get(leg_id) == key:
                    del self._config_waiting[leg_id]
            raise
        return ConfigTicket(leg_id, seq, op, page, field, int(value), _monotonic())

    def config_poll(self, ticket: ConfigTicket) -> ConfigReply | None:
        """The reply to *ticket* once it has arrived (taken, so the leg is free again), else None.

        Never waits.
        """
        with self._cond:
            reply = self._matching_reply_locked(ticket)
            if reply is None:
                return None
            del self._config_reply[ticket.leg_id]
            if self._config_waiting.get(ticket.leg_id) == ticket.key:
                del self._config_waiting[ticket.leg_id]
            return reply

    def config_cancel(self, ticket: ConfigTicket) -> None:
        """Give up on *ticket*: its leg is free again, and a late reply to it is dropped."""
        with self._cond:
            if self._config_waiting.get(ticket.leg_id) == ticket.key:
                del self._config_waiting[ticket.leg_id]
            if self._matching_reply_locked(ticket) is not None:
                del self._config_reply[ticket.leg_id]

    def config_in_flight(self, leg_id: int) -> bool:
        """True while a request to *leg_id* waits for its reply (or the reply waits to be taken)."""
        with self._cond:
            return leg_id in self._config_waiting

    def _matching_reply_locked(self, ticket: ConfigTicket) -> ConfigReply | None:
        reply = self._config_reply.get(ticket.leg_id)
        if reply is None or (reply.seq, reply.op, reply.page, reply.field) != ticket.key:
            return None
        return reply

    def config_get(self, leg_id: int, page: int, field: int, **kw: Any) -> ConfigReply:
        return self.config_request(leg_id, ids.CONFIG_OP_GET, page, field, **kw)

    def config_set(self, leg_id: int, page: int, field: int, value: int, **kw: Any) -> ConfigReply:
        return self.config_request(leg_id, ids.CONFIG_OP_SET, page, field, value, **kw)

    def config_save(self, leg_id: int, **kw: Any) -> ConfigReply:
        return self.config_request(leg_id, ids.CONFIG_OP_SAVE, **kw)

    def config_load(self, leg_id: int, **kw: Any) -> ConfigReply:
        return self.config_request(leg_id, ids.CONFIG_OP_LOAD, **kw)

    def config_defaults(
        self, leg_id: int, page: int = ids.CONFIG_PAGE_ALL, **kw: Any
    ) -> ConfigReply:
        return self.config_request(leg_id, ids.CONFIG_OP_DEFAULTS, page, **kw)

    def wait_status(
        self, leg_id: int, *, after_count: int = 0, timeout_s: float = 1.0
    ) -> dict[str, Any] | None:
        """Latest STATUS_n once more than *after_count* have arrived (see ``status_count``).

        ``None`` on timeout. ``after_count=0`` returns the first STATUS_n seen at all.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._status_count[leg_id] > after_count, timeout_s)
            if self._status_count[leg_id] <= after_count:
                return None
            return dict(self._status[leg_id])

    def clear_fault(self, leg_id: int, *, timeout_s: float = 1.0) -> dict[str, Any]:
        """Clear the board's sticky fault latch with a harmless CONFIG write.

        The latch clears only on reset or a CONFIG SET/DEFAULTS/LOAD, so this reads node
        watchdog_timeout and SETs the same value back. Returns the GET and SET replies and
        the STATUS flags before (``None`` if none arrived) and after.
        """
        page, field = 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT
        before = self.wait_status(
            leg_id, after_count=self.status_count(leg_id), timeout_s=timeout_s
        )
        get = self.config_get(leg_id, page, field, timeout_s=timeout_s)
        result: dict[str, Any] = {"get": get, "set": None, "before": before, "after": None}
        if not get.ok:
            return result
        result["set"] = self.config_set(leg_id, page, field, get.value, timeout_s=timeout_s)
        if result["set"].ok:
            # STATUS frames already queued when the SET was applied can still arrive after its
            # reply (STATUS wins arbitration over CONFIG_REPLY), so take the second one after.
            seen = self.status_count(leg_id)
            result["after"] = self.wait_status(leg_id, after_count=seen + 1, timeout_s=timeout_s)
        return result

    def _send_on_leg_bus(self, leg_id: int, frame_id: int, data: bytes) -> None:
        channel = ids.leg_bus(leg_id)
        bus = self._buses_by_channel.get(channel)
        if bus is None and self._buses:
            bus = self._buses[0]
        if bus is None:
            return
        sent_on = channel if bus is self._buses_by_channel.get(channel) else self._channel_of(0, bus)
        can_transport.send_fd_frame(bus, frame_id, data)
        brs = can_transport.brs_enabled()  # what send_fd_frame just used
        self._tap("tx", sent_on, frame_id, bytes(data), True, brs, False, _monotonic())

    def _channel_of(self, index: int, bus: Any) -> str:
        for channel, known in self._buses_by_channel.items():
            if known is bus:
                return channel
        return f"bus[{index}]"

    def _transmit_set_duty_locked(self, *, best_effort: bool = False) -> list[str]:
        """Send the cached grid on every bus.

        Normally the first failed send raises :class:`CanSendError` naming its channel (the
        caller stops). With *best_effort* every bus is tried and the failed channels are
        logged and returned instead.
        """
        if not self._buses:
            return []
        grid = tuple(tuple(row) for row in self._duty)
        payload = codec.set_duty_values_from_grid(grid)
        frame_id, data = codec.encode_set_duty(payload)
        data = bytes(data)
        brs = can_transport.brs_enabled()  # what send_fd_frame uses (KRABBY_CAN_BRS)
        failed: list[str] = []
        for index, bus in enumerate(self._buses):
            channel = self._channel_of(index, bus)
            try:
                can_transport.send_fd_frame(bus, frame_id, data)
            except Exception as exc:
                if not best_effort:
                    raise CanSendError(channel, exc) from exc
                logger.error("SET_DUTY send failed on %s: %s", channel, exc)
                failed.append(channel)
            else:
                sent_at = _monotonic()
                self._sent[channel] = SentDuty(grid=grid, mono=sent_at)
                self._tap("tx", channel, frame_id, data, True, brs, False, sent_at)
        return failed

    def _stamp_locked(
        self, leg_id: int, kind: str, now: float, kernel: float | None, channel: str | None
    ) -> None:
        old = self._stamps.get((leg_id, kind))
        self._stamps[(leg_id, kind)] = RxStamp(
            count=(old.count if old else 0) + 1,
            mono=now,
            prev_mono=old.mono if old else None,
            kernel=kernel,
            channel=channel,
        )

    @staticmethod
    def _uptime_reset(previous: int, uptime: int) -> bool:
        """True if a STATUS uptime going from *previous* to *uptime* went backwards (a restart).

        Not across the u32 wrap. Known limit: a board that power-cycles during a receive gap
        and comes back with uptime above the last one seen isn't caught.
        """
        wrapped = previous >= _UPTIME_TOP - _UPTIME_WRAP_WINDOW_MS and uptime < _UPTIME_WRAP_WINDOW_MS
        return uptime < previous and not wrapped

    def _count_undecodable(self, channel: str | None, name: str, size: int) -> None:
        key = _channel_key(channel)
        with self._lock:
            self._undecodable[key] = self._undecodable.get(key, 0) + 1
            first = (key, name) not in self._undecodable_warned
            self._undecodable_warned.add((key, name))
        # Once per (bus, frame) at WARNING: a board on another DBC revision sends 20 a second.
        log = logger.warning if first else logger.debug
        log("undecodable %s frame on %s (%d bytes)", name, key, size)

    @staticmethod
    def _foreign_name(can_id: int) -> tuple[str, int | None] | None:
        if can_id == ids.CAN_ID_SET_DUTY:
            return "SET_DUTY", None
        for block, base, label in (
            (_CALIBRATE_IDS, ids.CAN_ID_CALIBRATE_BASE, "CALIBRATE"),
            (_CONFIG_REQUEST_IDS, ids.CAN_ID_CONFIG_REQUEST_BASE, "CONFIG_REQUEST"),
        ):
            if can_id in block:
                n = can_id - base
                return f"{label}_{n}", n if n in ids.LEG_IDS else None
        return None

    def _record_foreign(
        self, name: str, leg_id: int | None, now: float, kernel: float | None, channel: str | None
    ) -> None:
        key = (_channel_key(channel), name)
        with self._lock:
            self._foreign_total += 1
            self._foreign.append(
                ForeignFrame(
                    seq=self._foreign_total,
                    mono=now,
                    kernel=kernel,
                    channel=channel,
                    name=name,
                    leg_id=leg_id,
                )
            )
            first = key not in self._foreign_warned
            self._foreign_warned.add(key)
        if first:
            logger.warning(
                "%s on %s from another sender (this SDK didn't send it)", name, key[0]
            )
        else:
            logger.debug("%s on %s from another sender", name, key[0])

    def _on_message(self, msg: Any, channel: str | None = None) -> None:
        now = _monotonic()  # stamped on arrival, before any decoding
        kernel = getattr(msg, "timestamp", None)
        is_error = bool(getattr(msg, "is_error_frame", False))
        if self._frame_sink is not None:
            try:
                self._tap(
                    "rx",
                    channel,
                    int(msg.arbitration_id),
                    bytes(msg.data),
                    bool(getattr(msg, "is_fd", False)),
                    bool(getattr(msg, "bitrate_switch", False)),
                    is_error,
                    now,
                )
            except Exception:  # noqa: BLE001 - a malformed message must not kill the notifier
                self._count_sink_error()
        if is_error:
            # Before any id match: some error-class ids equal SET_DUTY (0x100) or CALIBRATE_n.
            with self._lock:
                key = _channel_key(channel)
                self._error_frames[key] = self._error_frames.get(key, 0) + 1
            return
        can_id = int(msg.arbitration_id)
        payload = bytes(msg.data)
        foreign = self._foreign_name(can_id)
        if foreign is not None:
            self._record_foreign(foreign[0], foreign[1], now, kernel, channel)
            return
        slot = imu_slots.RIG_IMU_IDS.get(can_id)
        if slot is not None:
            if self._rig_imu:  # on a real bus these ids mean nothing: ignored
                self._on_rig_imu(slot, payload, now, channel)
            return
        leg_id = ids.telemetry_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_telemetry(leg_id, payload)
            except Exception:  # noqa: BLE001 - a malformed frame must not kill the notifier
                self._count_undecodable(channel, f"TELEMETRY_{leg_id}", len(payload))
                return
            with self._cond:
                self._telemetry[leg_id] = fields
                self._stamp_locked(leg_id, "telemetry", now, kernel, channel)
                self._cond.notify_all()
            return
        leg_id = ids.status_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_status(leg_id, payload)
            except Exception:  # noqa: BLE001 - a malformed STATUS must not kill the notifier
                self._count_undecodable(channel, f"STATUS_{leg_id}", len(payload))
                return
            with self._cond:
                previous = self._status[leg_id].get("uptime_ms")
                uptime = fields.get("uptime_ms")
                if previous is not None and uptime is not None and self._uptime_reset(
                    previous, uptime
                ):
                    self._uptime_resets[leg_id] += 1
                    self._last_uptime_reset_mono[leg_id] = now
                self._status[leg_id] = fields
                self._status_count[leg_id] += 1
                self._stamp_locked(leg_id, "status", now, kernel, channel)
                self._cond.notify_all()
            return
        leg_id = ids.config_reply_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_config_reply(leg_id, payload)
            except Exception:  # noqa: BLE001
                self._count_undecodable(channel, f"CONFIG_REPLY_{leg_id}", len(payload))
                return
            with self._lock:
                self._stamp_locked(leg_id, "config_reply", now, kernel, channel)
            self._on_config_reply(leg_id, fields)
            return
        leg_id = ids.board_info_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_board_info(leg_id, payload)
            except Exception:  # noqa: BLE001 - a malformed frame must not kill the notifier
                self._count_undecodable(channel, f"BOARD_INFO_{leg_id}", len(payload))
                return
            with self._lock:
                self._board_info[leg_id] = fields
                self._stamp_locked(leg_id, "board_info", now, kernel, channel)

    def _on_rig_imu(self, slot: str, payload: bytes, now: float, channel: str | None) -> None:
        try:
            fields = imu_slots.decode_rig_imu(payload)
        except Exception:  # noqa: BLE001 - a malformed frame must not kill the notifier
            self._count_undecodable(channel, f"RIG_IMU_{slot}", len(payload))
            return
        self.imu.update(slot, receive_time=now, **fields)

    def _on_config_reply(self, leg_id: int, fields: dict[str, Any]) -> None:
        reply = ConfigReply(
            seq=int(fields["seq"]),
            op=int(fields["op"]),
            page=int(fields["page"]),
            field=int(fields["field"]),
            result=int(fields["result"]),
            value=int(fields["value"]),
        )
        with self._cond:
            key = (reply.seq, reply.op, reply.page, reply.field)
            if self._config_waiting.get(leg_id) == key:
                self._config_reply[leg_id] = reply
                self._cond.notify_all()
                return
            if (
                reply.seq == ids.CALIBRATION_REPORT_SEQ
                and reply.op == ids.CONFIG_OP_SAVE
                and reply.page in ids.JOINT_IDS
                and reply.field == ids.CONFIG_FIELD_CALIBRATION_MIN
            ):
                self._cal_reports.append(
                    CalibrationReport(leg_id, reply.page, reply.result, reply.value)
                )
                self._cond.notify_all()
            # Anything else is a late reply to a request that already timed out: dropped.
