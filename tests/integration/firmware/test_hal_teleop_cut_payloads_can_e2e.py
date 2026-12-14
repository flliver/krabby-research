"""WebRTC/D9 e2e: a fake portal cuts the control payloads mid-drive; the board must stop itself.

Plan D9: the stop on a stale browser link does not come from the HAL or the host; it comes from
the board's command timeout (D2), because nothing resends the last command (``control_loop``
sends only on inbound messages, and the Jetson runtime applies only new commands). This test
proves it end to end, with the real code on every hop except the network:

    fake portal -> hal/server/teleop_portal_signaling.py control handler (the real D9 freshness
    gate, WebRTCInputController, ControlLoop with the STM gamepad mapper) -> HalClient ->
    IsaacSimHalServer command socket -> IsaacSimStmMCUSDK -> KrabbyStmMCUSDK -> SET_DUTY on
    vcan0 -> six virtual STM leg boards (the merged firmware, host build) -> Isaac joints.

The fake portal replaces only ``portal_client_loop`` (the WebSocket/WebRTC transport) and hands
the test the control handler it would have been given. The freshness gate is the real class with
its clock set to the sim clock (the Isaac twin is not real-time, so wall time would not line up
with the sim's 250 ms).

Two ways to cut the link, both checked with the timeout rule (see ``stm_timeout_probe``):
``silence`` (no more payloads) and ``stale`` (a delayed burst: payloads still arrive but carry
the old ``sent_browser_ms``, so the gate drops them once they are older than 250 ms).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from unittest import mock

import pytest
import torch

pytest.importorskip("av")

from compute.parkour.model_definition import PARKOUR_MODEL_OBSERVATION_DEFINITION  # noqa: E402
from firmware.sim.plant_jog_expectations import min_commanded_jog_travel_rad  # noqa: E402
from firmware.sim.simulated_robot_config import ThreeBoardSimConfigs  # noqa: E402
from hal.client.config import HalClientConfig  # noqa: E402
from hal.server import teleop_portal_signaling  # noqa: E402
from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION  # noqa: E402
from hal.server.teleop_portal_signaling import (  # noqa: E402
    CONTROL_MAX_AGE_MS,
    start_hal_teleop_signaling_thread,
)
from teleop.edge.config import TeleopEdgeSettings  # noqa: E402
from tests.integration.firmware.stm_timeout_probe import BoardProbe, check_timeout_rule  # noqa: E402

pytestmark = pytest.mark.isaacsim

PAYLOAD_PERIOD_MS = 20  # the browser sends control state at about 50 Hz
FRESH_PHASE_MS = 800  # fresh payloads drive FL hip yaw this long before the cut
CUT_PHASE_MS = 900  # sim time run after the cut (the stop is ~250 ms after the last admitted payload)
STICK_RY = 0.5  # hip-yaw stick; the STM mapper turns it into duty 0.5 on FL_hip_yaw
SKEW_MS = 1_234_567.0  # browser clock minus robot clock: an arbitrary constant the gate must cancel
LINK_MS = 20.0  # best-case link delay
OBS_ENDPOINT = "inproc://hal_cut_payloads_obs"
CMD_ENDPOINT = "inproc://hal_cut_payloads_cmd"


def _vcan0_up() -> bool:
    if shutil.which("ip") is None:
        return False
    return (
        subprocess.run(["ip", "link", "show", "vcan0"], capture_output=True, check=False).returncode == 0
    )


@pytest.fixture(scope="module")
def can_hal_server(crab_hex_play_env):
    if not _vcan0_up():
        pytest.skip("vcan0 required for CAN fullsim (firmware/stm/scripts/vcan0-lifecycle.sh up)")
    from firmware.sim.isaac_scene import configure_open_loop_velocity_drive, resolve_eighteen_joint_indices
    from hal.server import HalServerConfig
    from hal.server.isaac.hal_server import IsaacSimHalServer
    from hal.server.isaac.isaacsim_stm_mcusdk import IsaacSimStmMCUSDK

    env, get_robot, _resolve_front = crab_hex_play_env
    robot = get_robot(env)
    configs = ThreeBoardSimConfigs.rev3()
    indices = resolve_eighteen_joint_indices(robot, configs)
    configure_open_loop_velocity_drive(robot, list(indices.values()))

    obs_dims = PARKOUR_MODEL_OBSERVATION_DEFINITION.get_observation_dimensions(KRABBY_HEX_DEFINITION)
    server = IsaacSimHalServer(
        HalServerConfig(observation_bind=OBS_ENDPOINT, command_bind=CMD_ENDPOINT),
        KRABBY_HEX_DEFINITION,
        env=env,
        observation_dimensions=obs_dims,
        command_backend="fullsim",
        firmware_transport="can",
        command_timeout_s=10.0,
    )
    assert isinstance(server._mcusdk, IsaacSimStmMCUSDK)
    server.initialize()
    yield server, robot, indices
    server.close()


def _park(core, robot, *, settle_steps: int = 12) -> None:
    with torch.inference_mode():
        pos = robot.data.default_joint_pos.clone()
        vel = robot.data.default_joint_vel.clone()
        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_velocity_target(vel)
        robot.set_joint_position_target(pos)
    core.reset()
    for _ in range(settle_steps):
        core.step()


class _FakePortalTeleop:
    """``start_hal_teleop_signaling_thread`` with only the portal transport replaced."""

    def __init__(self, monkeypatch, server, core) -> None:
        self.captured: dict = {}
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.gate = None
        real_gate_cls = teleop_portal_signaling._ControlFreshnessGate

        def gate_on_sim_clock():
            self.gate = real_gate_cls(now_ms=lambda: float(core._sim_ms))
            return self.gate

        async def fake_portal_client_loop(url, **kwargs) -> None:
            import asyncio

            self.captured.update(kwargs)
            self.ready.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(teleop_portal_signaling, "portal_client_loop", fake_portal_client_loop)
        monkeypatch.setattr(teleop_portal_signaling, "_ControlFreshnessGate", gate_on_sim_clock)
        sensors = mock.MagicMock()
        sensors.list_sensors.return_value = []
        self.thread = start_hal_teleop_signaling_thread(
            HalClientConfig(observation_endpoint=OBS_ENDPOINT, command_endpoint=CMD_ENDPOINT),
            server.get_transport_context(),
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
            robot_definition=KRABBY_HEX_DEFINITION,
            stm=True,
        )
        assert self.ready.wait(10.0), "fake portal: the signaling loop did not start"
        self.on_control = self.captured["control_message_handler"]
        self.on_signaling = self.captured["on_signaling_json"]
        # Let the control loop's HalClient connect before the first payload.
        time.sleep(0.5)

    def close(self) -> None:
        self.stop.set()
        self.thread.join(10.0)


@pytest.mark.parametrize("cut", ["silence", "stale"])
def test_cut_control_payloads_stop_the_board_in_250_to_270_ms(
    can_hal_server, monkeypatch, record_property, cut
) -> None:
    server, robot, indices = can_hal_server
    core = server._three_board_core
    flhy_idx = indices[ThreeBoardSimConfigs.rev3().slot_by_firmware_id("FLHY").isaac_joint_name]
    _park(core, robot)

    teleop = _FakePortalTeleop(monkeypatch, server, core)
    try:
        # A new data channel: the freshness baseline starts from the first payload.
        teleop.on_signaling({"type": "offer", "sdp": "x"})
        assert teleop.gate is not None and teleop.gate.dropped == 0

        admitted_nonzero_ms: list[int] = []
        dropped_ms: list[int] = []

        def send_payload(sent_browser_ms: float) -> None:
            """One control payload through the real handler; if admitted, run the HAL's apply."""
            payload = {
                "type": "control",
                "operator_override": True,
                "sent_browser_ms": sent_browser_ms,
                "state": {"LT": True, "RY": STICK_RY},
            }
            before = teleop.gate.dropped
            teleop.on_control(payload)
            admitted = teleop.gate.dropped == before
            if admitted:
                # ControlLoop pushed a JointCommand (FL_hip_yaw = duty STICK_RY) to the HAL.
                command = server.get_joint_command(timeout_ms=2000)
                assert command is not None, "an admitted payload produced no HAL command"
                duty = command.to_positions_dict()["FL_hip_yaw"]
                assert duty == pytest.approx(STICK_RY, abs=1e-3), f"mapped duty {duty}"
                t_now = core._sim_ms  # the board stamps the frame with this tick
                server._mcusdk.apply_command(command, num_envs=1)  # SET_DUTY on vcan0 + one tick
                admitted_nonzero_ms.append(t_now)
            else:
                # A dropped payload must not reach the HAL at all.
                assert server.get_joint_command(timeout_ms=30) is None, "a stale payload reached the HAL"
                dropped_ms.append(core._sim_ms)

        with BoardProbe(core, lambda: robot.data.joint_pos[0, flhy_idx].item()) as probe:
            # Phase 1: fresh payloads, ~50 Hz, drive FL hip yaw for 800 ms (3x the timeout).
            start = core._sim_ms
            next_feed = start
            last_fresh_sent = None
            while core._sim_ms < start + FRESH_PHASE_MS:
                if core._sim_ms >= next_feed:
                    last_fresh_sent = core._sim_ms + SKEW_MS - LINK_MS
                    send_payload(last_fresh_sent)
                    next_feed += PAYLOAD_PERIOD_MS
                core.step()
            assert teleop.gate.dropped == 0, "fresh payloads were dropped"
            assert len(admitted_nonzero_ms) >= FRESH_PHASE_MS // PAYLOAD_PERIOD_MS - 3
            t_cut = core._sim_ms

            # Phase 2: the cut.
            end = t_cut + CUT_PHASE_MS
            while core._sim_ms < end:
                if cut == "stale" and core._sim_ms >= next_feed:
                    # The link is stalled: the browser's last state keeps arriving (a delayed
                    # burst) but still carries the old sent_browser_ms.
                    send_payload(last_fresh_sent)
                    next_feed += PAYLOAD_PERIOD_MS
                core.step()

            if cut == "silence":
                assert teleop.gate.dropped == 0 and not dropped_ms
            else:
                assert dropped_ms, "no stale payload was dropped by the gate"
                # The gate admits a payload until it is older than 250 ms; the last admitted
                # one therefore comes after the cut and before cut + 250 ms.
                after_cut = [t for t in admitted_nonzero_ms if t > t_cut]
                assert len(after_cut) >= 5, "the delayed burst was not replayed past the cut"
                assert admitted_nonzero_ms[-1] <= t_cut + CONTROL_MAX_AGE_MS
                assert dropped_ms[0] > admitted_nonzero_ms[-1]

            t_last_payload = admitted_nonzero_ms[-1]
            measured = check_timeout_rule(
                probe,
                min_move_rad=min_commanded_jog_travel_rad(robot),
                expected_last_nonzero_ms=t_last_payload,
            )
        # The stop is measured from the last admitted nonzero payload, the same instant.
        assert measured.t_last_nonzero == t_last_payload
        print(f"[{cut}] {measured.summary()}")
        record_property("timeout_rule", measured.summary())
        record_property("stop_delay_ms", measured.stop_delay_ms)
        record_property("payloads_admitted", len(admitted_nonzero_ms))
        record_property("payloads_dropped", len(dropped_ms))
    finally:
        teleop.close()
