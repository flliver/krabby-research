import asyncio
import logging
import math
import threading
import time
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("av")

from hal.client.data_structures.hardware import HardwareObservations
from hal.client.config import HalClientConfig
from hal.server import teleop_portal_signaling
from hal.server.teleop_portal_signaling import (
    CONTROL_MAX_AGE_MS,
    _ControlFreshnessGate,
    _ControlLatencyReporter,
    bind_telemetry_slot,
    merge_last_control_state,
    start_hal_teleop_signaling_thread,
)
from teleop.edge.config import TeleopEdgeSettings
from teleop.edge.telemetry import TELEMETRY_MESSAGE_TYPE
from teleop.edge.webrtc_input_controller import RemoteGamepadState, WebRTCInputController


def test_control_latency_reporter_logs_window_percentiles(caplog) -> None:
    reporter = _ControlLatencyReporter()
    reporter._samples_ms = [10.0, 20.0, 30.0, 40.0, 50.0]
    reporter._total_samples = 5

    with caplog.at_level(logging.INFO):
        reporter._report(now_mono_s=123.0)

    assert "teleop control latency: samples=5 total=5" in caplog.text
    assert "p50=30.0ms" in caplog.text
    assert "p95=48.0ms" in caplog.text
    assert "max=50.0ms" in caplog.text
    assert "latest=50.0ms" in caplog.text
    assert reporter._samples_ms == []
    assert reporter._last_report_mono_s == 123.0


def test_control_latency_reporter_ignores_missing_or_invalid_timestamps() -> None:
    reporter = _ControlLatencyReporter()

    reporter.observe_payload({})
    reporter.observe_payload({"sent_browser_ms": "100"})
    reporter.observe_payload({"sent_browser_ms": True})
    reporter.observe_payload({"sent_browser_ms": math.nan})

    assert reporter._samples_ms == []
    assert reporter._total_samples == 0


def test_control_latency_reporter_records_valid_timestamp() -> None:
    reporter = _ControlLatencyReporter()
    reporter._last_report_mono_s = time.monotonic() + 9999.0

    reporter.observe_payload({"sent_browser_ms": (time.time() * 1000.0) - 10.0})

    assert reporter._total_samples == 1
    assert len(reporter._samples_ms) == 1
    assert 0.0 <= reporter._samples_ms[0] < 1000.0


def _sample_observation() -> HardwareObservations:
    return HardwareObservations(
        joint_positions=np.zeros(12, dtype=np.float32),
        camera_height=480,
        camera_width=640,
        timestamp_ns=1_500_000_000,
        base_ang_vel_b=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        base_lin_vel_b=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        base_quat_w=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        joint_velocities=np.zeros(12, dtype=np.float32),
        contact_forces=np.zeros(5, dtype=np.float32),
        previous_action=np.zeros(12, dtype=np.float32),
    )


def test_bind_telemetry_slot_getter_sees_hal_poll_update() -> None:
    """WebRTC getter must read telemetry written by the HAL poll path."""
    record, getter = bind_telemetry_slot()
    record(_sample_observation())
    payload = getter()
    assert payload is not None
    assert payload["type"] == TELEMETRY_MESSAGE_TYPE
    assert payload["timestamp_ns"] == 1_500_000_000
    assert payload["velocity"]["linear_m_s"] == [1.0, 0.0, 0.0]


def test_merge_last_control_state_passthrough_without_webrtc_input() -> None:
    payload = {"type": TELEMETRY_MESSAGE_TYPE}
    assert merge_last_control_state(payload, None, enabled=True) is payload
    assert merge_last_control_state(None, None, enabled=True) is None


def test_merge_last_control_state_disabled_by_default() -> None:
    """No operator-facing feature reads `last_control` -- real sessions must
    see byte-for-byte the same payload unless a caller opts in explicitly."""
    controller = WebRTCInputController()
    controller.start()
    controller.update_from_payload({"RS": True})

    payload = {"type": TELEMETRY_MESSAGE_TYPE}
    assert merge_last_control_state(payload, controller) is payload
    assert merge_last_control_state(payload, controller, enabled=False) is payload


def test_merge_last_control_state_adds_current_state_when_enabled() -> None:
    controller = WebRTCInputController()
    controller.start()
    controller.update_from_payload({"RS": True, "LX": 0.0, "LY": 0.0, "RX": 0.0, "RY": 0.0})

    payload = {"type": TELEMETRY_MESSAGE_TYPE}
    merged = merge_last_control_state(payload, controller, enabled=True)

    assert merged is not payload  # original telemetry dict left untouched
    assert "last_control" not in payload
    assert merged["last_control"] == {
        "LT": False, "LB": False, "LS": False, "RS": True,
        "RT": False, "RB": False, "LX": 0.0, "LY": 0.0, "RX": 0.0, "RY": 0.0,
    }


def test_merge_last_control_state_reflects_default_before_any_control_message() -> None:
    controller = WebRTCInputController()
    controller.start()

    merged = merge_last_control_state({"type": TELEMETRY_MESSAGE_TYPE}, controller, enabled=True)

    assert merged["last_control"] == {
        field: getattr(RemoteGamepadState(), field)
        for field in ("LT", "LB", "LS", "RS", "RT", "RB", "LX", "LY", "RX", "RY")
    }


# --- D9: drop stale gamepad payloads by sent_browser_ms (running-minimum baseline) ---


class _Clock:
    """Robot wall clock in ms, set by the test."""

    def __init__(self, now_ms: float = 1_000_000.0) -> None:
        self.now_ms = now_ms

    def __call__(self) -> float:
        return self.now_ms


def _gate_with_clock() -> tuple[_ControlFreshnessGate, _Clock]:
    clock = _Clock()
    return _ControlFreshnessGate(now_ms=clock), clock


def _sent_offset(clock: _Clock, offset_ms: float) -> dict:
    """A payload whose robot-now minus sent_browser_ms is exactly ``offset_ms``."""
    return {"type": "control", "sent_browser_ms": clock.now_ms - offset_ms, "state": {}}


def test_freshness_gate_max_age_is_250_ms() -> None:
    assert CONTROL_MAX_AGE_MS == 250.0


def test_freshness_gate_delayed_first_payload_is_not_the_baseline() -> None:
    """The first payload is 5 s late by the offset, but the baseline is the running minimum:
    once a fresh payload arrives, a payload as late as the first one is stale."""
    gate, clock = _gate_with_clock()
    # Skew 2000 ms (unknowable) plus a 3000 ms stall on the first payload: offset 5000.
    assert gate.admit(_sent_offset(clock, 5000.0)) is True  # nothing to compare with yet
    assert gate.admit(_sent_offset(clock, 2040.0)) is True  # fresh: lowers the minimum to 2040
    # Same 5000 ms offset as the first payload: with the first payload as baseline this would
    # be age 0 and pass; against the running minimum it is 2960 ms stale.
    assert gate.admit(_sent_offset(clock, 5000.0)) is False
    assert gate.dropped == 1


def test_freshness_gate_fresher_payload_lowers_the_minimum() -> None:
    gate, clock = _gate_with_clock()
    assert gate.admit(_sent_offset(clock, 300.0)) is True
    assert gate.admit(_sent_offset(clock, 100.0)) is True  # minimum 300 -> 100
    assert gate.admit(_sent_offset(clock, 340.0)) is True  # age 240 ms: kept
    assert gate.admit(_sent_offset(clock, 360.0)) is False  # age 260 ms: dropped
    # The same 340 ms offset against the old minimum of 300 would have been age 40.
    assert gate.admit(_sent_offset(clock, 100.0)) is True


def test_freshness_gate_age_exactly_250_ms_is_kept_and_above_is_dropped() -> None:
    gate, clock = _gate_with_clock()
    assert gate.admit(_sent_offset(clock, 40.0)) is True
    assert gate.admit(_sent_offset(clock, 40.0 + CONTROL_MAX_AGE_MS)) is True
    assert gate.admit(_sent_offset(clock, 40.0 + CONTROL_MAX_AGE_MS + 1.0)) is False


def test_freshness_gate_drops_a_stale_burst_then_recovers() -> None:
    """A stalled link replays old payloads in a burst; fresh ones after it are applied."""
    gate, clock = _gate_with_clock()
    assert gate.admit(_sent_offset(clock, 30.0)) is True
    burst = [gate.admit(_sent_offset(clock, 30.0 + 400.0 + 20.0 * i)) for i in range(5)]
    assert burst == [False] * 5
    assert gate.admit(_sent_offset(clock, 31.0)) is True
    assert gate.dropped == 5


def test_freshness_gate_tolerates_browser_clock_ahead_of_robot() -> None:
    gate, clock = _gate_with_clock()
    assert gate.admit(_sent_offset(clock, -3600_000.0)) is True  # negative offsets are fine
    assert gate.admit(_sent_offset(clock, -3600_000.0 + 100.0)) is True
    assert gate.admit(_sent_offset(clock, -3600_000.0 + 300.0)) is False


def test_freshness_gate_resets_per_session() -> None:
    gate, clock = _gate_with_clock()
    assert gate.admit(_sent_offset(clock, 50.0)) is True
    assert gate.admit(_sent_offset(clock, 1000.0)) is False
    assert gate.dropped == 1
    # New data-channel session: the old minimum (50) must not carry over, or a new session on
    # a browser whose clock is 10 s further behind would be dropped wholesale.
    gate.reset()
    assert gate.dropped == 0
    assert gate.admit(_sent_offset(clock, 10_050.0)) is True
    assert gate.admit(_sent_offset(clock, 10_100.0)) is True
    assert gate.admit(_sent_offset(clock, 10_500.0)) is False


def test_freshness_gate_counts_from_its_first_timed_payload() -> None:
    """P2 B4b: release and routine_start need a baseline at least 250 ms old, so the gate keeps
    when its session's first timed payload came; untimed payloads don't start it, and a new
    session (reset) forgets it."""
    gate, clock = _gate_with_clock()
    assert gate.since_first_ms() is None
    assert gate.admit({"type": "control", "state": {}}) is True
    assert gate.since_first_ms() is None
    assert gate.admit(_sent_offset(clock, 40.0)) is True
    clock.now_ms += 300.0
    assert gate.judge_ms(clock.now_ms - 40.0) is None
    assert gate.since_first_ms() == 300.0
    gate.reset()
    assert gate.since_first_ms() is None


def test_freshness_gate_keeps_payloads_without_a_usable_timestamp() -> None:
    """No sent_browser_ms (or an unusable one) behaves as before the gate: always applied,
    and it does not move the baseline."""
    gate, clock = _gate_with_clock()
    assert gate.admit({"type": "control", "state": {}}) is True
    assert gate.admit({"sent_browser_ms": "100"}) is True
    assert gate.admit({"sent_browser_ms": True}) is True
    assert gate.admit({"sent_browser_ms": math.nan}) is True
    assert gate.admit({"sent_browser_ms": math.inf}) is True
    assert gate.admit({"sent_browser_ms": None}) is True
    assert gate.dropped == 0
    # Still no baseline: the first timestamped payload sets it, however late it is.
    assert gate.admit(_sent_offset(clock, 9000.0)) is True


def test_freshness_gate_default_clock_is_monotonic(monkeypatch) -> None:
    """A wall-clock step (NTP) must not make payloads look stale: only time.monotonic counts."""
    wall = {"now": 5_000_000.0}
    monkeypatch.setattr(teleop_portal_signaling.time, "time", lambda: wall["now"])
    mono = {"now": 100.0}
    monkeypatch.setattr(teleop_portal_signaling.time, "monotonic", lambda: mono["now"])
    gate = _ControlFreshnessGate()
    assert gate.admit({"sent_browser_ms": 100_000.0 - 20.0}) is True
    wall["now"] += 3_600_000.0  # the robot's wall clock steps forward an hour
    mono["now"] += 0.05
    assert gate.admit({"sent_browser_ms": 100_050.0 - 20.0}) is True  # still fresh
    mono["now"] += 0.5
    assert gate.admit({"sent_browser_ms": 100_550.0 - 400.0}) is False  # genuinely stale


def test_signaling_loop_closes_the_old_peer_connection_before_the_offer_reset(monkeypatch) -> None:
    """D9 resets the baseline per data channel. The control handler receives no channel
    identity, so the guarantee is ordering: the previous peer connection (and its data channel)
    is closed before ``on_signaling_json(offer)`` runs the reset, on the same event loop, so a
    late payload from the old channel cannot land after the reset."""
    from teleop.edge import signaling_session
    from teleop.edge.config import TeleopEdgeSettings as Settings

    events: list[str] = []

    class FakePc:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            events.append(f"close {self.name}")

    made = iter([FakePc("old"), FakePc("new")])

    async def fake_first_offer(payload, **kwargs):
        pc = next(made)
        events.append(f"answer {pc.name}")
        return None, "sdp", pc

    class Msg:
        type = signaling_session.WSMsgType.TEXT

        def __init__(self, data: str) -> None:
            self.data = data

    class Ws:
        def __init__(self, msgs) -> None:
            self._msgs = msgs

        def __aiter__(self):
            async def gen():
                for m in self._msgs:
                    yield m

            return gen()

        async def send_str(self, _text: str) -> None:
            pass

    monkeypatch.setattr(signaling_session, "handle_first_offer_message", fake_first_offer)
    offer = '{"type": "offer", "sdp": "x"}'
    settings = Settings(
        mode="agent",
        server_signaling_ws_url="ws://127.0.0.1:1/ws",
        server_reconnect_s=1.0,
        max_video_m_lines=1,
        stun_turn_servers=[],
    )
    asyncio.run(
        signaling_session.run_robot_signaling_loop(
            Ws([Msg(offer), Msg(offer)]),
            teleop_settings=settings,
            on_signaling_json=lambda p: events.append(f"signaling {p['type']}"),
        )
    )
    assert events == [
        "signaling offer",
        "answer old",
        "close old",
        "signaling offer",  # the reset happens here, after the old channel is gone
        "answer new",
        "close new",  # loop teardown
    ]


class _WiredTeleop:
    """start_hal_teleop_signaling_thread with the network and HAL stubbed out, so a test can
    call the real control/signaling callbacks it hands to portal_client_loop."""

    def __init__(self, monkeypatch) -> None:
        self.captured: dict = {}
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.applied: list[dict] = []
        applied = self.applied

        async def fake_portal_client_loop(url, **kwargs) -> None:
            self.captured.update(kwargs)
            self.ready.set()
            await asyncio.Event().wait()

        class FakeInput:
            def start(self) -> None:
                pass

            def update_from_payload(self, state) -> None:
                applied.append(dict(state))

            def get_state(self):
                return RemoteGamepadState()

        hal_client = mock.MagicMock()
        hal_client.poll.side_effect = lambda timeout_ms=0: time.sleep(0.01)
        monkeypatch.setattr(teleop_portal_signaling, "portal_client_loop", fake_portal_client_loop)
        monkeypatch.setattr(teleop_portal_signaling, "WebRTCInputController", FakeInput)
        monkeypatch.setattr(teleop_portal_signaling, "ControlLoop", mock.MagicMock())
        monkeypatch.setattr(teleop_portal_signaling, "HalClient", lambda *a, **k: hal_client)
        sensors = mock.MagicMock()
        sensors.list_sensors.return_value = []
        self.thread = start_hal_teleop_signaling_thread(
            HalClientConfig(
                observation_endpoint="tcp://127.0.0.1:2", command_endpoint="tcp://127.0.0.1:1"
            ),
            mock.MagicMock(),
            sensors,
            stop_event=self.stop,
            bootstrap_sensor_catalog_ids=["cam0"],
            teleop_edge_settings=TeleopEdgeSettings(
                mode="agent",
                server_signaling_ws_url="ws://127.0.0.1:1/ws",
                server_reconnect_s=1.0,
                max_video_m_lines=1,
                stun_turn_servers=[],
            ),
            robot_definition=mock.MagicMock(),
        )
        assert self.ready.wait(5.0), "signaling loop did not start"
        self.on_control = self.captured["control_message_handler"]
        self.on_signaling = self.captured["on_signaling_json"]

    def close(self) -> None:
        self.stop.set()
        self.thread.join(5.0)


@pytest.fixture
def wired_teleop(monkeypatch):
    wired = _WiredTeleop(monkeypatch)
    yield wired
    wired.close()


def _control(sent_ms: float | None, marker: float) -> dict:
    payload: dict = {"type": "control", "state": {"LX": marker}}
    if sent_ms is not None:
        payload["sent_browser_ms"] = sent_ms
    return payload


def test_control_handler_drops_stale_payloads_and_resets_on_offer(wired_teleop) -> None:
    now_ms = time.monotonic() * 1000.0
    # Browser clock 7 s behind the robot's: a constant skew the gate must cancel.
    skew = 7000.0
    wired_teleop.on_control(_control(now_ms - skew - 5.0, 1.0))  # baseline ~7000
    wired_teleop.on_control(_control(now_ms - skew - 2000.0, 2.0))  # 2 s stale: dropped
    wired_teleop.on_control(_control(now_ms - skew - 10.0, 3.0))  # fresh
    wired_teleop.on_control(_control(None, 4.0))  # no timestamp: applied as before
    assert [a["LX"] for a in wired_teleop.applied] == [1.0, 3.0, 4.0]

    # A new offer starts a new data-channel session: a payload that would be stale against the
    # old minimum sets the new baseline instead.
    wired_teleop.on_signaling({"type": "offer", "sdp": "x"})
    wired_teleop.on_control(_control(now_ms - skew - 2000.0, 5.0))
    assert [a["LX"] for a in wired_teleop.applied] == [1.0, 3.0, 4.0, 5.0]
    # hello does not reset it.
    wired_teleop.on_signaling({"type": "hello"})
    wired_teleop.on_control(_control(now_ms - skew - 4000.0, 6.0))
    assert [a["LX"] for a in wired_teleop.applied][-1] == 5.0


def test_control_handler_stale_payload_does_not_change_operator_override(wired_teleop) -> None:
    now_ms = time.monotonic() * 1000.0
    first = _control(now_ms, 1.0)
    first["operator_override"] = True
    wired_teleop.on_control(first)
    stale = _control(now_ms - 5000.0, 2.0)
    stale["operator_override"] = False
    wired_teleop.on_control(stale)
    # Dropped before any state is touched: the override flag is still the fresh one.
    send_gate = teleop_portal_signaling.ControlLoop.call_args.args[0].command_send_gate
    assert send_gate() is True


def _catalog_state(bootstrap: list[str]):
    from hal.server.teleop_portal_signaling import _ViewerCatalogIds

    settings = TeleopEdgeSettings(
        mode="off",
        server_signaling_ws_url=None,
        server_reconnect_s=1.0,
        max_video_m_lines=8,
        stun_turn_servers=[],
    )
    return _ViewerCatalogIds(bootstrap, settings)


_BOOT5 = [
    "front_rgbd",
    "front_rgbd_gray16_depth",
    "belly_left_tof_gray16_depth",
    "belly_right_tof_gray16_depth",
    "rear_tof_gray16_depth",
]


def test_empty_catalog_ids_with_one_line_gets_the_default_camera() -> None:
    # The fleet page sends [] with one recvonly line to mean "the robot's default camera".
    state = _catalog_state(_BOOT5)
    state.apply_from_payload({"type": "offer", "catalog_ids": []})
    assert state.ids_for_track_count(1) == ["front_rgbd"]
    assert state.catalog_id_for_track(0) == "front_rgbd"
    assert state.catalog_id_for_track(1) == ""


def test_no_catalog_ids_field_takes_the_first_n_bootstrap_ids() -> None:
    state = _catalog_state(_BOOT5)
    state.apply_from_payload({"type": "offer"})
    assert state.ids_for_track_count(3) == _BOOT5[:3]
    # A later offer with more lines widens again from the bootstrap, not the trimmed list.
    assert state.ids_for_track_count(5) == _BOOT5


def test_explicit_catalog_ids_are_not_trimmed() -> None:
    picked = _BOOT5[1:]
    state = _catalog_state(_BOOT5)
    state.apply_from_payload({"type": "offer", "catalog_ids": picked})
    # Mismatch kept: the offer validator still rejects 1 line against 4 explicit ids.
    assert state.ids_for_track_count(1) == picked
    # Reverting with [] lets the default-camera rule apply again.
    state.apply_from_payload({"type": "offer", "catalog_ids": []})
    assert state.ids_for_track_count(1) == ["front_rgbd"]


def test_more_lines_than_bootstrap_ids_leaves_the_list_alone() -> None:
    state = _catalog_state(_BOOT5[:2])
    assert state.ids_for_track_count(4) == _BOOT5[:2]
    assert state.ids_for_track_count(0) == _BOOT5[:2]


def test_jetson_default_camera_is_the_front_rgb_stream() -> None:
    from hal.server.jetson.sensor_backend_jetson import JETSON_SENSOR_CATALOG
    from hal.server.rgbd_recording_catalog import (
        catalog_channels_from_hal_catalog,
        teleop_bootstrap_ids_from_catalog_channels,
    )

    boot = teleop_bootstrap_ids_from_catalog_channels(
        catalog_channels_from_hal_catalog(JETSON_SENSOR_CATALOG)
    )
    assert boot[0] == "front_rgbd"
