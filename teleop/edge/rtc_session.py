"""Create WebRTC answers (aiortc) for a recvonly browser offer."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Optional, Protocol

from aiortc import RTCPeerConnection, RTCSessionDescription

from teleop.edge.ice_util import rtc_configuration_from_ice_servers
from teleop.edge.qos import TeleopQosController
from teleop.edge.qos_monitor import run_qos_stats_loop
from teleop.edge.telemetry import TELEMETRY_CHANNEL_LABEL
from teleop.edge.sdp_util import (
    count_video_m_lines,
    offer_has_h264_video,
    video_m_line_budget_error_json,
)

logger = logging.getLogger(__name__)

TelemetryGetter = Callable[[], Optional[dict[str, Any]]]

CONTROL_CHANNEL_LABEL = "krabby-control-v1"


class PeerSession(Protocol):
    """One page session (one offer), for a robot that tells its pages apart (P2 B4b).

    ``on_open(send)`` is called once on the event loop with a function that sends text on the
    robot's ``krabby-telemetry-v1`` channel (dropped while it isn't open; loop thread only).
    ``on_message(payload, arrival)`` gets each JSON object from ``krabby-control-v1`` with its
    arrival on ``time.monotonic`` (the HAL's ``mcu_can._monotonic``), stamped before anything
    else. ``on_gone(reason, arrival)`` is called when the control channel closes, the peer
    connection closes or fails, a newer offer replaces it, or the signalling socket closes; it
    may be called more than once (the first one counts).
    """

    def on_open(self, send: Callable[[str], None]) -> None: ...

    def on_message(self, payload: dict[str, Any], arrival: float) -> None: ...

    def on_gone(self, reason: str, arrival: float) -> None: ...


async def _telemetry_send_loop(
    pc: RTCPeerConnection,
    channel: Any,
    telemetry_getter: TelemetryGetter,
    hz: float,
) -> None:
    """Push JSON telemetry to the browser until the peer connection closes."""
    interval_s = 1.0 / max(hz, 1e-3)
    while pc.connectionState not in ("closed", "failed"):
        if getattr(channel, "readyState", "") == "open":
            try:
                payload = telemetry_getter()
            except Exception:
                logger.debug("teleop telemetry getter failed", exc_info=True)
                payload = None
            if payload is not None:
                try:
                    channel.send(json.dumps(payload))
                except Exception:
                    logger.debug("teleop telemetry send failed", exc_info=True)
        await asyncio.sleep(interval_s)


async def wait_for_gathering_complete(pc: RTCPeerConnection, timeout_s: float = 10.0) -> None:
    if pc.iceGatheringState == "complete":
        return
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[None] = loop.create_future()

    @pc.on("icegatheringstatechange")
    def _on_change() -> None:
        if pc.iceGatheringState == "complete" and not fut.done():
            fut.set_result(None)

    try:
        await asyncio.wait_for(fut, timeout=timeout_s)
    except asyncio.TimeoutError:
        logger.warning(
            "STUN/TURN candidate gathering did not complete within %ss; proceeding with partial SDP",
            timeout_s,
        )


async def create_answer_for_offer(
    offer_sdp: str,
    *,
    ice_servers: list[dict[str, Any]] | None = None,
    video_track_factory: Callable[[int], Any] | None = None,
    control_message_handler: Callable[[dict[str, Any]], None] | None = None,
    telemetry_getter: TelemetryGetter | None = None,
    telemetry_hz: float = 20.0,
    qos_controller: TeleopQosController | None = None,
    peer: PeerSession | None = None,
) -> tuple[str, RTCPeerConnection]:
    """Apply remote offer, attach one video track per ``m=video`` line, return (answer_sdp, pc).

    Caller must ``await pc.close()``. ``video_track_factory(i)`` is called once per recvonly video
    line (``i`` is 0 .. n-1). The factory must be provided when the offer requests video; there is
    no built-in synthetic source in production code.

    With *peer*, control-channel messages go to ``peer.on_message`` instead of
    ``control_message_handler``, and the session's close events to ``peer.on_gone``.
    """
    offer = RTCSessionDescription(sdp=offer_sdp, type="offer")
    rtc_cfg = rtc_configuration_from_ice_servers(ice_servers)
    pc = RTCPeerConnection(configuration=rtc_cfg) if rtc_cfg is not None else RTCPeerConnection()
    await pc.setRemoteDescription(offer)
    n_video = count_video_m_lines(offer_sdp)
    assert video_track_factory is not None or n_video == 0
    if qos_controller is not None and n_video > 0:
        qos_controller.configure_streams(n_video)
    for i in range(n_video):
        track: Any = video_track_factory(i)
        pc.addTrack(track)

    if qos_controller is not None and n_video > 0 and qos_controller.enabled:
        asyncio.create_task(run_qos_stats_loop(pc, qos_controller))

    telemetry_channel = None
    if telemetry_getter is not None or peer is not None:
        telemetry_channel = pc.createDataChannel(TELEMETRY_CHANNEL_LABEL, ordered=True)

    if peer is not None:

        @pc.on("connectionstatechange")
        def _on_connection_state() -> None:
            if pc.connectionState in ("closed", "failed"):
                peer.on_gone(f"peer {pc.connectionState}", time.monotonic())

    @pc.on("datachannel")
    def _on_datachannel(channel: Any) -> None:
        if channel.label != CONTROL_CHANNEL_LABEL:
            logger.info("Ignoring unexpected data channel label=%s", getattr(channel, "label", "<unknown>"))
            return

        if peer is not None:

            @channel.on("close")
            def _on_close() -> None:
                peer.on_gone("channel closed", time.monotonic())

        @channel.on("message")
        def _on_message(message: Any) -> None:
            arrival = time.monotonic()  # first: liveness counts from the arrival
            if control_message_handler is None and peer is None:
                return
            if not isinstance(message, str):
                logger.warning("Rejected control message on %s: payload is not text JSON", channel.label)
                return
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                logger.warning("Rejected control message on %s: invalid JSON", channel.label)
                return
            if not isinstance(payload, dict):
                logger.warning("Rejected control message on %s: JSON root is not an object", channel.label)
                return
            if peer is not None:
                peer.on_message(payload, arrival)
            else:
                control_message_handler(payload)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    await wait_for_gathering_complete(pc)
    if telemetry_channel is not None and telemetry_getter is not None:
        asyncio.create_task(
            _telemetry_send_loop(pc, telemetry_channel, telemetry_getter, telemetry_hz)
        )
    if peer is not None:
        assert telemetry_channel is not None

        def _send(text: str, channel: Any = telemetry_channel) -> None:
            if getattr(channel, "readyState", "") == "open":
                try:
                    channel.send(text)
                except Exception:
                    logger.debug("teleop peer send failed", exc_info=True)

        peer.on_open(_send)
    local = pc.localDescription
    assert local is not None
    return local.sdp, pc


async def handle_first_offer_message(
    payload: dict[str, Any],
    *,
    ice_servers: list[dict[str, Any]] | None = None,
    video_track_factory: Callable[[int], Any] | None = None,
    max_video_m_lines: int | None = None,
    control_message_handler: Callable[[dict[str, Any]], None] | None = None,
    telemetry_getter: TelemetryGetter | None = None,
    telemetry_hz: float = 20.0,
    qos_controller: TeleopQosController | None = None,
    peer: PeerSession | None = None,
) -> tuple[str | None, str | None, RTCPeerConnection | None]:
    """Parse offer JSON. Returns (error_json, answer_sdp, pc) — only one of error or answer set."""
    if payload.get("type") != "offer":
        return (
            json.dumps({"type": "error", "message": "expected type offer with sdp"}),
            None,
            None,
        )
    sdp = payload.get("sdp")
    if not isinstance(sdp, str):
        return json.dumps({"type": "error", "message": "missing sdp"}), None, None
    budget_err = video_m_line_budget_error_json(sdp, max_video_m_lines)
    if budget_err is not None:
        n = count_video_m_lines(sdp)
        logger.warning(
            "rejected offer: %d video m-lines exceeds max_video_m_lines=%s",
            n,
            max_video_m_lines,
        )
        return budget_err, None, None
    n_vid = count_video_m_lines(sdp)
    if n_vid > 0 and not offer_has_h264_video(sdp):
        return (
            json.dumps(
                {
                    "type": "error",
                    "message": "offer rejected: H.264 is required for teleop video",
                }
            ),
            None,
            None,
        )
    if n_vid > 0 and video_track_factory is None:
        return (
            json.dumps(
                {
                    "type": "error",
                    "message": (
                        "video requires HAL camera tracks (run krabby-hal-server-jetson with "
                        "--teleop-ip and teleop/edge/robot_settings for ICE/STUN)"
                    ),
                }
            ),
            None,
            None,
        )
    ans_sdp, pc = await create_answer_for_offer(
        sdp,
        ice_servers=ice_servers,
        video_track_factory=video_track_factory,
        control_message_handler=control_message_handler,
        telemetry_getter=telemetry_getter,
        telemetry_hz=telemetry_hz,
        qos_controller=qos_controller,
        peer=peer,
    )
    return None, ans_sdp, pc
