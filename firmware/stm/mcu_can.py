"""KrabbyMCUCANSDK — CAN-FD leg bus."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from firmware.stm import can_transport, codec, ids

logger = logging.getLogger(__name__)

DutyGrid = list[list[float]]

# SET_DUTY resend rate. The board stops every motor when no valid SET_DUTY arrives for
# watchdog_timeout (default 250 ms), so anything that must keep moving, or keep a
# calibration alive, resends at 50 Hz.
STREAM_HZ = 50.0

# Indirection so tests can run the pacing loops on a fake clock.
_monotonic = time.monotonic
_sleep = time.sleep


class ConfigTimeoutError(TimeoutError):
    """No matching CONFIG_REPLY arrived in time."""


class CanSendError(OSError):
    """A SET_DUTY send failed on one bus (``channel`` names it)."""

    def __init__(self, channel: str, cause: BaseException) -> None:
        super().__init__(f"SET_DUTY send failed on {channel}: {cause}")
        self.channel = channel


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
        self._config_request_lock = threading.Lock()  # one request in flight per node
        self._config_seq = 0
        self._config_waiting: dict[int, tuple[int, int, int, int]] = {}
        self._config_reply: dict[int, ConfigReply] = {}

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
            self._buses.append(bus)
            self._buses_by_channel[channel] = bus
            self._notifiers.append(can.Notifier(bus, [self._on_message]))
        self._connected = True

    def close(self) -> None:
        for notifier in self._notifiers:
            notifier.stop()
        for bus in self._buses:
            bus.shutdown()
        self._notifiers.clear()
        self._buses.clear()
        self._buses_by_channel.clear()
        self._connected = False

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

        One request is in flight at a time (the board's rule). Raises ``ConfigTimeoutError``
        if no matching reply arrives. A non-OK ``result`` is returned, not raised.
        """
        if not self._buses:
            raise RuntimeError("not connected")
        with self._config_request_lock:
            self._config_seq = self._config_seq % 255 + 1  # 1..255; seq 0 is the board's own
            seq = self._config_seq
            frame_id, data = codec.encode_config_request(leg_id, seq, op, page, field, value)
            with self._cond:
                self._config_waiting[leg_id] = (seq, op, page, field)
                self._config_reply.pop(leg_id, None)
            try:
                self._send_on_leg_bus(leg_id, frame_id, data)
                with self._cond:
                    self._cond.wait_for(lambda: leg_id in self._config_reply, timeout_s)
                    reply = self._config_reply.pop(leg_id, None)
            finally:
                with self._cond:
                    self._config_waiting.pop(leg_id, None)
        if reply is None:
            raise ConfigTimeoutError(
                f"leg {leg_id}: no CONFIG_REPLY to {ids.CONFIG_OP_NAMES.get(op, op)} "
                f"page {page} field {field} within {timeout_s:g} s"
            )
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
        can_transport.send_fd_frame(bus, frame_id, data)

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
        failed: list[str] = []
        for index, bus in enumerate(self._buses):
            try:
                can_transport.send_fd_frame(bus, frame_id, data)
            except Exception as exc:
                channel = self._channel_of(index, bus)
                if not best_effort:
                    raise CanSendError(channel, exc) from exc
                logger.error("SET_DUTY send failed on %s: %s", channel, exc)
                failed.append(channel)
        return failed

    def _on_message(self, msg: Any) -> None:
        can_id = int(msg.arbitration_id)
        payload = bytes(msg.data)
        leg_id = ids.telemetry_leg_id_from_frame(can_id)
        if leg_id is not None:
            fields = codec.decode_telemetry(leg_id, payload)
            with self._cond:
                self._telemetry[leg_id] = fields
                self._cond.notify_all()
            return
        leg_id = ids.status_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_status(leg_id, payload)
            except Exception:  # noqa: BLE001 - a malformed STATUS must not kill the notifier
                logger.warning("undecodable STATUS_%d frame (%d bytes)", leg_id, len(payload))
                return
            with self._cond:
                self._status[leg_id] = fields
                self._status_count[leg_id] += 1
                self._cond.notify_all()
            return
        leg_id = ids.config_reply_leg_id_from_frame(can_id)
        if leg_id is not None:
            try:
                fields = codec.decode_config_reply(leg_id, payload)
            except Exception:  # noqa: BLE001
                logger.warning("undecodable CONFIG_REPLY_%d frame (%d bytes)", leg_id, len(payload))
                return
            self._on_config_reply(leg_id, fields)
            return
        leg_id = ids.board_info_leg_id_from_frame(can_id)
        if leg_id is not None:
            fields = codec.decode_board_info(leg_id, payload)
            with self._lock:
                self._board_info[leg_id] = fields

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
