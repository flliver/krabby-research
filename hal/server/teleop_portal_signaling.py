"""Outbound portal teleop (WebSocket signaling + WebRTC) using a dedicated HalClient for viewer frames."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any, Optional

import numpy as np
import zmq
from zmq.error import ContextTerminated

from hal.client.client import HalClient
from hal.client.config import HalClientConfig
from hal.client.data_structures.hardware import HardwareObservations
from hal.server.robot_definition import RobotDefinition
from hal.server.sensor_interface import SensorInterface
from controller.control_loop import ControlLoop, ControlLoopConfig, ControlMode
from teleop.edge.config import TeleopEdgeSettings
from teleop.edge.depth_preview import depth_meters_to_rgb24_u8
from teleop.edge.hal_rgb_track import HalRgbSnapshotVideoTrack
from teleop.edge.portal_client import portal_client_loop
from teleop.edge.qos import TeleopDegradationPolicy, TeleopQosController
from teleop.edge.viewer_catalog import parse_viewer_catalog_ids_from_payload
from teleop.edge.telemetry import build_telemetry_payload
from teleop.edge.webrtc_input_controller import WebRTCInputController

logger = logging.getLogger(__name__)

RecordTelemetryFn = Callable[[HardwareObservations], None]
TelemetryGetterFn = Callable[[], dict[str, Any] | None]

def merge_last_control_state(
    payload: dict[str, Any] | None,
    webrtc_input: "WebRTCInputController | None",
    *,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Add the input controller's current state as ``last_control`` (read-only echo).

    Only active when `enabled` (see `TeleopEdgeSettings.control_echo_enabled`,
    set via HAL `--teleop-control-echo`) -- lets the bench E2E harness confirm
    a control message was actually applied (not just sent) by polling this
    field on the existing telemetry channel, without adding a new ack message
    type to the `krabby-control-v1` protocol or changing what real operator
    sessions see.
    """
    if not enabled or payload is None or webrtc_input is None:
        return payload
    state = webrtc_input.get_state()
    merged = dict(payload)
    merged["last_control"] = {
        "LT": state.LT,
        "LB": state.LB,
        "LS": state.LS,
        "RS": state.RS,
        "RT": state.RT,
        "RB": state.RB,
        "LX": state.LX,
        "LY": state.LY,
        "RX": state.RX,
        "RY": state.RY,
    }
    return merged


def bind_telemetry_slot() -> tuple[RecordTelemetryFn, TelemetryGetterFn]:
    """Shared slot between the HAL poll thread and the WebRTC telemetry sender."""
    latest_telemetry: dict[str, Any] | None = None
    lock = threading.Lock()

    def record_observation(obs: HardwareObservations) -> None:
        nonlocal latest_telemetry
        with lock:
            latest_telemetry = build_telemetry_payload(
                timestamp_ns=int(obs.timestamp_ns),
                base_quat_w=obs.base_quat_w,
                base_ang_vel_b=obs.base_ang_vel_b,
                base_lin_vel_b=obs.base_lin_vel_b,
            )

    def get_telemetry_copy() -> dict[str, Any] | None:
        with lock:
            if latest_telemetry is None:
                return None
            return dict(latest_telemetry)

    return record_observation, get_telemetry_copy


class _ControlLatencyReporter:
    """Aggregate browser->robot control receive deltas from ``sent_browser_ms``."""

    _REPORT_INTERVAL_S = 5.0

    def __init__(self) -> None:
        self._samples_ms: list[float] = []
        self._total_samples = 0
        self._last_report_mono_s = time.monotonic()

    def observe_payload(self, payload: dict[str, Any]) -> None:
        raw_sent_ms = payload.get("sent_browser_ms")
        if isinstance(raw_sent_ms, bool) or not isinstance(raw_sent_ms, (int, float)):
            return
        sent_ms = float(raw_sent_ms)
        if not math.isfinite(sent_ms):
            return
        latency_ms = (time.time() * 1000.0) - sent_ms
        if not math.isfinite(latency_ms):
            return

        self._samples_ms.append(latency_ms)
        self._total_samples += 1

        now_mono_s = time.monotonic()
        if now_mono_s - self._last_report_mono_s >= self._REPORT_INTERVAL_S:
            self._report(now_mono_s)

    def _report(self, now_mono_s: float) -> None:
        if not self._samples_ms:
            self._last_report_mono_s = now_mono_s
            return
        samples = self._samples_ms
        p50_ms = self._percentile(samples, 50.0)
        p95_ms = self._percentile(samples, 95.0)
        max_ms = max(samples)
        latest_ms = samples[-1]
        logger.info(
            "teleop control latency: samples=%d total=%d p50=%.1fms p95=%.1fms max=%.1fms latest=%.1fms",
            len(samples),
            self._total_samples,
            p50_ms,
            p95_ms,
            max_ms,
            latest_ms,
        )
        self._samples_ms = []
        self._last_report_mono_s = now_mono_s

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            raise ValueError("percentile requires at least one value")
        ordered = sorted(values)
        if len(ordered) == 1:
            return ordered[0]
        rank = (percentile / 100.0) * (len(ordered) - 1)
        lo = math.floor(rank)
        hi = math.ceil(rank)
        if lo == hi:
            return ordered[lo]
        frac = rank - lo
        return ordered[lo] + ((ordered[hi] - ordered[lo]) * frac)


# Control payloads older than this (by the browser's sent_browser_ms, see _ControlFreshnessGate)
# are dropped, so a stalled link cannot replay a burst of stale gamepad state into the robot.
CONTROL_MAX_AGE_MS = 250.0


class _ControlFreshnessGate:
    """Drop gamepad payloads that are stale by the browser's ``sent_browser_ms`` (plan D9).

    The browser and robot clocks are not synchronised, so ``offset = robot_now_ms -
    sent_browser_ms`` includes an unknown clock skew plus the best-case link delay. The robot
    side uses ``time.monotonic()``: the skew cancels whatever the robot timebase is, and a
    monotonic one cannot step (an NTP step of the wall clock would otherwise make every later
    payload look stale). A payload's
    age is its offset minus the running minimum offset seen so far in this data-channel
    session; the minimum is the freshest payload yet, so the skew cancels. Payloads whose age
    exceeds ``max_age_ms`` are dropped. The baseline is the running minimum, not the first
    payload: a first payload that was itself delayed would otherwise make every later fresh
    payload look early, and a stalled link would look healthy.

    A payload without a usable ``sent_browser_ms`` (missing, bool, non-number, non-finite) is
    never dropped and does not move the baseline: it is handled exactly as before this gate
    existed.

    Drift limit (by design, not corrected): the baseline is a pure running minimum and only
    ever moves down. If the browser clock runs slow relative to the robot's, the offset grows
    without bound against that fixed minimum (50 ppm is 180 ms per hour), so after a long
    enough session every payload looks stale and is dropped (fails stopped). The gate does not
    try to absorb drift; a reconnect (a new offer) resets it.

    ``reset()`` starts a new session (the minimum is forgotten); it is called on each WebRTC
    offer, which is when a new data channel follows. The signaling loop closes the previous
    peer connection (and so its data channel) before it reports the new offer, and both run on
    the same event loop, so a late payload from the old channel cannot arrive after the reset
    and become the new baseline. Thread-safe.

    It also keeps when the session's first timed payload came (``since_first_ms``): P2 B4b's
    ``release`` and ``routine_start`` are refused until that baseline is 250 ms old.
    """

    def __init__(
        self,
        max_age_ms: float = CONTROL_MAX_AGE_MS,
        now_ms: Callable[[], float] = lambda: time.monotonic() * 1000.0,
    ) -> None:
        self._max_age_ms = max_age_ms
        self._now_ms = now_ms
        self._lock = threading.Lock()
        self._min_offset_ms: float | None = None
        self._first_ms: float | None = None
        self.dropped = 0

    def reset(self) -> None:
        with self._lock:
            self._min_offset_ms = None
            self._first_ms = None
            self.dropped = 0

    def admit(self, payload: dict[str, Any]) -> bool:
        """True if the payload should be applied, False if it is stale and must be dropped."""
        raw_sent_ms = payload.get("sent_browser_ms")
        if isinstance(raw_sent_ms, bool) or not isinstance(raw_sent_ms, (int, float)):
            return True
        sent_ms = float(raw_sent_ms)
        if not math.isfinite(sent_ms):
            return True
        return self.judge_ms(sent_ms) is None

    def judge_ms(self, sent_ms: float) -> float | None:
        """The rule for one finite send time, against the same baseline as ``control`` frames
        (P2 B4b's ``release`` and ``routine_start``): None if fresh, else its age in ms (and
        counted as dropped)."""
        now_ms = self._now_ms()
        offset_ms = now_ms - sent_ms
        if not math.isfinite(offset_ms):
            return None
        with self._lock:
            if self._first_ms is None:
                self._first_ms = now_ms
            if self._min_offset_ms is None or offset_ms < self._min_offset_ms:
                self._min_offset_ms = offset_ms
            age_ms = offset_ms - self._min_offset_ms
            if age_ms > self._max_age_ms:
                self.dropped += 1
                return age_ms
        return None

    def since_first_ms(self) -> float | None:
        """How long ago this session's first timed payload was judged, in ms (None if none)."""
        with self._lock:
            first = self._first_ms
        return None if first is None else self._now_ms() - first


class _OperatorOverrideGate:
    """Latest ``operator_override`` flag from portal control frames (thread-safe)."""

    __slots__ = ("_lock", "_value")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = False

    def set(self, value: bool) -> None:
        with self._lock:
            self._value = value

    def get(self) -> bool:
        with self._lock:
            return self._value


class _PageSession:
    """One local-page session (one offer) for the P2 commanders (B4b): its owner id
    (``page:<n>``), its liveness frames, its ``cmd`` messages and its ``state`` subscription.

    Called on the signalling event loop (``teleop.edge.rtc_session.PeerSession``). A ``control``
    frame is a liveness frame, stamped at its arrival before main's freshness check; once main's
    path has applied it (the push to the HAL's command socket), its ``operator_override`` goes to
    the bus owner, after the push, so a command pushed while the override was on can't count
    after the override is seen off. Acks may come from the bus owner's thread: they are handed to
    the loop, never sent from there.
    """

    def __init__(self, commanders: Any, apply_control: Callable[[dict[str, Any]], bool], freshness: Any) -> None:
        from firmware.stm import control_msgs  # the commanders come from firmware.stm

        self._msgs = control_msgs
        self._commanders = commanders
        self._apply_control = apply_control
        self._freshness = freshness
        self.owner = commanders.open("page")
        self._send: Callable[[str], None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribed = False
        self._task: asyncio.Task | None = None
        self._gone = False

    def on_open(self, send: Callable[[str], None]) -> None:
        self._send = send
        self._loop = asyncio.get_running_loop()
        self._task = self._loop.create_task(self._state_loop())

    def on_message(self, payload: dict[str, Any], arrival: float) -> None:
        kind = payload.get("type")
        if kind == "control":
            if self._gone:
                return  # a replaced session's frames in flight: they drive nothing
            self._commanders.liveness.frame(
                self.owner, arrival, self._msgs.send_time(payload.get("sent_browser_ms"))
            )
            admitted = self._apply_control(payload)
            bus_owner = self._commanders.bus_owner
            if admitted and bus_owner is not None:
                bus_owner.teleop_override(bool(payload.get("operator_override", False)), arrival)
        elif kind == "cmd":
            self._commanders.handle(
                self.owner,
                payload,
                arrival,
                judge=self._freshness.judge_ms,
                since_first=self._freshness.since_first_ms,
                reply=self._reply,
                subscribe=self._subscribe,
            )

    def on_gone(self, reason: str, arrival: float) -> None:
        if self._gone:
            return
        self._gone = True
        if self._task is not None:
            self._task.cancel()
        self._commanders.gone(self.owner, reason, arrival)

    def _reply(self, msg: dict[str, Any]) -> None:
        text = self._msgs.dumps(msg)
        if self._loop is None or self._send is None:
            return
        try:
            self._loop.call_soon_threadsafe(self._send, text)
        except RuntimeError:
            pass  # the loop has closed: the session is gone

    def _subscribe(self, on: bool) -> None:
        self._subscribed = on
        if on:
            self._send_state()

    def _send_state(self) -> None:
        self._reply(self._commanders.state(self.owner, self._freshness.dropped))

    async def _state_loop(self) -> None:
        while True:
            await asyncio.sleep(self._msgs.STATE_PERIOD_S)
            if self._subscribed:
                self._send_state()


class _ViewerCatalogIds:
    """Thread-safe catalog id list; browser updates via signaling ``catalog_ids``."""

    def __init__(self, bootstrap: list[str], teleop_settings: TeleopEdgeSettings) -> None:
        self._bootstrap = list(bootstrap)
        self._teleop_settings = teleop_settings
        self._lock = threading.Lock()
        self._active = list(bootstrap)
        self._viewer_picked = False  # True once the browser sent a non-empty ``catalog_ids``

    def apply_from_payload(self, payload: dict[str, Any]) -> None:
        parsed = parse_viewer_catalog_ids_from_payload(
            payload, max_lines=self._teleop_settings.max_video_m_lines
        )
        if parsed is None:
            return
        new_ids = list(self._bootstrap) if not parsed else list(parsed)
        with self._lock:
            self._active = new_ids
            self._viewer_picked = bool(parsed)

    def ids_for_track_count(self, track_count: int) -> list[str]:
        """Active ids for an offer with *track_count* recvonly video lines.

        When the browser has not picked ids (no ``catalog_ids`` yet, or ``[]``), an offer
        with fewer lines than the bootstrap list gets the first *track_count* bootstrap ids:
        the page sends ``[]`` with one line to mean "the robot's default camera". An
        explicit list is returned unchanged, so it must still match the line count.
        """
        with self._lock:
            if not self._viewer_picked and 1 <= track_count <= len(self._bootstrap):
                self._active = list(self._bootstrap[:track_count])
        return self.snapshot_poll_ids()

    def snapshot_poll_ids(self) -> list[str]:
        with self._lock:
            ids = list(self._active)
        return ids if ids else list(self._bootstrap)

    def catalog_id_for_track(self, track_index: int) -> str:
        """One recvonly ``m=video`` line ⇒ one catalog id by index (**no clamping**)."""
        ids = self.snapshot_poll_ids()
        if track_index < 0 or track_index >= len(ids):
            return ""
        return ids[track_index]


def start_hal_teleop_signaling_thread(
    hal_client_config: HalClientConfig,
    transport_context: zmq.Context,
    sensor_interface: SensorInterface,
    *,
    stop_event: threading.Event,
    bootstrap_sensor_catalog_ids: list[str],
    teleop_edge_settings: TeleopEdgeSettings,
    robot_definition: RobotDefinition,
    send_hal_commands: bool = True,
    stm: bool = False,
    commanders: Any = None,
) -> threading.Thread:
    """Start outbound teleop: HalClient poll thread + asyncio signaling; stop when ``stop_event`` is set.

    ``bootstrap_sensor_catalog_ids`` seeds HAL polling until the browser sends ``catalog_ids``
    on ``hello`` / ``offer`` (see portal viewer); empty list is invalid.

    ``robot_definition`` must match the HAL server's ``--robot`` topology so gamepad mapping
    produces the same joint count/order as ``apply_command``.

    When ``send_hal_commands`` is False, use ``HalClientConfig(..., command_endpoint=None)``
    so this thread only subscribes for WebRTC video (e.g. diagnostics). When inference and
    portal both PUSH to the HAL command socket, ``JointCommand.source`` (operator vs inference)
    selects precedence on the server.

    Portal ``operator_override`` (checkbox): when enabled, teleop sends operator joint commands
    (they win over autonomy when both queue); when disabled, teleop does not send commands.

    With ``commanders`` (P2 B4b, ``firmware.stm.control_link.Commanders``), each offer is a page
    session (``_PageSession``): its ``cmd`` messages reach the bus owner, it gets ``ack`` and,
    once asked, ``state`` on the telemetry channel, and its routine ends when it goes. Without
    it, the control channel is main's.
    """

    def _thread_main() -> None:
        settings = teleop_edge_settings
        if not settings.agent_enabled or not settings.server_signaling_ws_url:
            logger.error(
                "Teleop requires TELEOP_EDGE_MODE=\"agent\" and SERVER_SIGNALING_WS_URL in "
                "teleop/edge/robot_settings.py; signaling thread not started",
            )
            return

        if not bootstrap_sensor_catalog_ids:
            logger.error("Teleop requires non-empty bootstrap_sensor_catalog_ids; signaling thread not started")
            return

        if send_hal_commands:
            if hal_client_config.command_endpoint is None:
                logger.error(
                    "Teleop send_hal_commands=True requires a non-null HalClientConfig.command_endpoint"
                )
                return
        elif hal_client_config.command_endpoint is not None:
            logger.error(
                "Teleop send_hal_commands=False requires HalClientConfig.command_endpoint=None "
                "(observation-only client)"
            )
            return

        catalog_state = _ViewerCatalogIds(bootstrap_sensor_catalog_ids, settings)
        available_sensors = sensor_interface.list_sensors()
        sensors_by_id = {s.id: s for s in available_sensors}
        # Offer only streamable ids: RGB rows, or depth previews with depth_range_m.
        # Bare depth-only catalog rows (e.g. belly_*_tof) lack depth_range_m and fail offer validation.
        available_catalog_ids = [
            s.id
            for s in available_sensors
            if s.modality != "depth" or (s.extra or {}).get("depth_range_m") is not None
        ]

        def _validate_sensor_pipeline_binding(track_count: int) -> None:
            selected = catalog_state.ids_for_track_count(track_count)
            if len(selected) != track_count:
                raise ValueError(
                    "offer rejected: recvonly video m-line count "
                    f"({track_count}) must match catalog_ids length ({len(selected)}); "
                    f"snapshot={selected!r}"
                )
            for idx in range(track_count):
                cid = selected[idx]
                sensor = sensors_by_id.get(cid)
                if sensor is None:
                    raise ValueError(
                        f"offer rejected: catalog_id {cid!r} not found in SensorInterface.list_sensors()"
                    )
                if sensor.modality == "depth":
                    dr = (sensor.extra or {}).get("depth_range_m")
                    if (
                        not isinstance(dr, (list, tuple))
                        or len(dr) != 2
                        or not np.isfinite(float(dr[0]))
                        or not np.isfinite(float(dr[1]))
                        or float(dr[1]) <= float(dr[0])
                    ):
                        raise ValueError(
                            f"offer rejected: depth catalog_id {cid!r} requires "
                            f"SensorInfo.extra['depth_range_m'] = (d_min, d_max) with d_max > d_min"
                        )
                try:
                    handle = sensor_interface.get_gstreamer_handle(sensor)
                    pipeline = sensor_interface.build_pipeline(
                        handle,
                        encoding="h264",
                        output_element="fakesink",
                    )
                except Exception as e:
                    raise ValueError(
                        f"offer rejected: failed sensor pipeline preflight for catalog_id {cid!r}: {e}"
                    ) from e
                if "h264" not in pipeline.lower():
                    raise ValueError(
                        f"offer rejected: sensor pipeline for catalog_id {cid!r} is not H.264"
                    )

        latest_rgb: dict[str, np.ndarray] = {}
        latest_capture_ns: dict[str, int] = {}
        record_telemetry, get_telemetry_copy = bind_telemetry_slot()
        control_echo = settings.control_echo_enabled
        rgb_lock = threading.Lock()
        poll_stop = threading.Event()
        hal_teleop = HalClient(hal_client_config, context=transport_context)
        hal_client_lock = threading.Lock()
        operator_override_gate = _OperatorOverrideGate()
        webrtc_input: Optional[WebRTCInputController] = None
        control_loop: Optional[ControlLoop] = None
        if send_hal_commands:
            webrtc_input = WebRTCInputController()
            control_loop = ControlLoop(
                ControlLoopConfig(
                    mode=ControlMode.INPUT_CONTROLLER_WEBRTC,
                    webrtc_input_controller=webrtc_input,
                    hal_client_config=hal_client_config,
                    hal_transport_context=transport_context,
                    krabby_gamepad_robot_definition=robot_definition,
                    input_controller_update_rate_hz=50.0,
                    command_send_gate=operator_override_gate.get,
                    stm=stm,
                )
            )
            control_loop.start()

        def _poll_worker() -> None:
            try:
                while not poll_stop.is_set():
                    try:
                        with hal_client_lock:
                            obs = hal_teleop.poll(timeout_ms=15)
                    except ContextTerminated:
                        # Normal during shutdown when the shared ZMQ context is closed first.
                        logger.debug("teleop HAL client poll stopped (ZMQ context terminated)")
                        break
                    except Exception:
                        logger.warning(
                            "teleop HAL client poll failed; retrying",
                            exc_info=True,
                        )
                        continue
                    if obs is None:
                        continue
                    record_telemetry(obs)
                    if obs.rgbd_by_catalog_id is None:
                        continue
                    poll_ids = catalog_state.snapshot_poll_ids()
                    with rgb_lock:
                        for cid in poll_ids:
                            sensor = sensors_by_id.get(cid)
                            if (
                                sensor is not None
                                and sensor.modality == "depth"
                                and isinstance((sensor.extra or {}).get("gst_depth_source_catalog_id"), str)
                            ):
                                base = (sensor.extra or {})["gst_depth_source_catalog_id"]
                                chunk = obs.rgbd_by_catalog_id.get(base)
                                depth = (
                                    None
                                    if chunk is None
                                    else chunk.channels.get("depth")
                                )
                                if depth is None or depth.size == 0:
                                    continue
                                # depth_range_m: same contract as Gst depth sensors; validated in
                                # _validate_sensor_pipeline_binding before the offer is accepted.
                                dr = (sensor.extra or {})["depth_range_m"]
                                depth_range = (float(dr[0]), float(dr[1]))
                                preview = depth_meters_to_rgb24_u8(
                                    depth, depth_range_m=depth_range
                                )
                                latest_rgb[cid] = np.ascontiguousarray(preview, dtype=np.uint8)
                                latest_capture_ns[cid] = int(obs.timestamp_ns)
                                continue

                            chunk = obs.rgbd_by_catalog_id.get(cid)
                            rgb = None if chunk is None else chunk.channels.get("rgb")
                            if rgb is not None and rgb.size > 0:
                                latest_rgb[cid] = np.ascontiguousarray(rgb, dtype=np.uint8)
                                latest_capture_ns[cid] = int(obs.timestamp_ns)
            finally:
                with hal_client_lock:
                    hal_teleop.close()

        with hal_client_lock:
            hal_teleop.initialize()
        poller = threading.Thread(target=_poll_worker, name="hal-teleop-hal-poll", daemon=True)
        poller.start()

        def _rgb_copy(catalog_id: str) -> Optional[np.ndarray]:
            with rgb_lock:
                arr = latest_rgb.get(catalog_id)
                if arr is None:
                    return None
                return np.copy(arr)

        qos_policy = TeleopDegradationPolicy(
            stream_count=len(bootstrap_sensor_catalog_ids),
            kbps_budget_per_stream=settings.qos_kbps_budget_per_stream,
        )
        qos_controller = TeleopQosController(qos_policy)
        qos_controller.set_enabled(settings.qos_enabled)

        def _make_track_factory():
            def factory(track_index: int) -> HalRgbSnapshotVideoTrack:
                cid = catalog_state.catalog_id_for_track(track_index)
                if not cid:
                    logger.error(
                        "teleop: catalog_id_for_track(%d) empty after validation; black until renegotiation",
                        track_index,
                    )
                return HalRgbSnapshotVideoTrack(
                    frame_getter=lambda c=cid: _rgb_copy(c),
                    catalog_id=cid or None,
                    track_index=track_index,
                    qos_controller=qos_controller,
                )

            return factory

        factory = _make_track_factory()

        def _on_signaling_json(payload: dict[str, Any]) -> None:
            if payload.get("type") == "offer":
                # A new offer builds a new peer connection and data channel: new baseline.
                # The loop has already closed the old peer connection (see the gate docstring).
                control_freshness.reset()
            catalog_state.apply_from_payload(payload)

        def _hello_ack_payload() -> dict[str, Any]:
            return {"available_catalog_ids": available_catalog_ids}

        def _pong_payload() -> dict[str, Any]:
            with rgb_lock:
                cap = dict(latest_capture_ns)
            return {"capture_timestamps_ns": cap, "qos": qos_controller.snapshot()}

        def _telemetry_getter() -> dict[str, Any] | None:
            return merge_last_control_state(get_telemetry_copy(), webrtc_input, enabled=control_echo)

        def _apply_control(payload: dict[str, Any]) -> bool:
            """Main's control path; True once the frame passed the freshness gate (and its
            command, if any, was pushed)."""

            def _warn_rate_limited(msg: str) -> None:
                now = time.monotonic()
                if now - _last_bad_control_warn_mono[0] >= 10.0:
                    logger.warning(msg)
                    _last_bad_control_warn_mono[0] = now

            if payload.get("type") != "control":
                return False
            control_latency.observe_payload(payload)
            if not control_freshness.admit(payload):
                _warn_rate_limited(
                    "Dropped stale control message (older than "
                    f"{CONTROL_MAX_AGE_MS:.0f} ms by sent_browser_ms); "
                    f"{control_freshness.dropped} dropped this session"
                )
                return False
            operator_override_gate.set(bool(payload.get("operator_override", False)))
            st = payload.get("state")
            if not isinstance(st, dict):
                _warn_rate_limited("Rejected control message: missing or non-object 'state'")
                return True
            if webrtc_input is None:
                return True
            try:
                webrtc_input.update_from_payload(st)
            except Exception as e:
                _warn_rate_limited(f"Rejected control message: malformed controller payload ({e})")
            return True

        def _on_control_message(payload: dict[str, Any]) -> None:
            _apply_control(payload)

        _last_bad_control_warn_mono = [0.0]
        control_latency = _ControlLatencyReporter()
        control_freshness = _ControlFreshnessGate()

        async def _run() -> None:
            task = asyncio.create_task(
                portal_client_loop(
                    settings.server_signaling_ws_url,
                    teleop_edge_settings=settings,
                    video_track_factory=factory,
                    on_signaling_json=_on_signaling_json,
                    pre_offer_validator=lambda _payload, n: _validate_sensor_pipeline_binding(n),
                    hello_ack_payload_builder=_hello_ack_payload,
                    pong_payload_builder=_pong_payload,
                    control_message_handler=_on_control_message,
                    telemetry_getter=_telemetry_getter,
                    telemetry_hz=20.0,
                    qos_controller=qos_controller,
                    peer_factory=(
                        None
                        if commanders is None
                        else lambda: _PageSession(commanders, _apply_control, control_freshness)
                    ),
                )
            )
            await asyncio.to_thread(stop_event.wait)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        try:
            asyncio.run(_run())
        except Exception:
            logger.exception("Teleop signaling thread exited with error")
        finally:
            if control_loop is not None:
                control_loop.stop()
            poll_stop.set()
            poller.join(timeout=5.0)
            if poller.is_alive():
                logger.warning("Teleop HAL poll thread did not exit within timeout")

    t = threading.Thread(target=_thread_main, name="hal-teleop-signaling", daemon=True)
    t.start()
    return t
