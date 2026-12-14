"""Isaac + virtual CAN: SetDuty isolation, sensor readback, calibrate flags (leg 1).

The board stops every motor 250 ms after the last valid SET_DUTY (plan D2), and a calibration
needs a live SET_DUTY stream with this leg's slice at zero (plan D5). So every step in this file
goes through ``keep_alive_step``, which resends the current SET_DUTY at least every
``KEEPALIVE_MS`` of sim time, the way a streaming host (HAL, the streaming CLI) does.
"""

from __future__ import annotations

import math
import struct

import pytest

from firmware.sim.isaac_scene import physics_step_ms
from firmware.sim.plant_jog_expectations import (
    max_zero_pwm_joint_drift_rad,
    min_commanded_jog_travel_rad,
    skip_plant_jog_coupling_check,
)
from firmware.sim.simulated_robot_config import ThreeBoardSimConfigs
from firmware.stm import codec, ids, mcu_can
from firmware.stm.can_transport import send_fd_frame
from tests.integration.firmware.stm_timeout_probe import BoardProbe, check_timeout_rule

pytestmark = pytest.mark.isaacsim

DRIVE_STEPS = 90
SETTLE_STEPS = 25
OTHER_JOINT_RATIO = 4
CAL_MAX_STEPS = 600
# Resend the current SET_DUTY at least this often (sim ms); the board's timeout is 250 ms.
KEEPALIVE_MS = 100

# Per bus: [last SET_DUTY payload, physics steps since it was sent]. send_set_duty and
# send_zero_duty set it; keep_alive_step reads it.
_STREAM: dict[int, list] = {}


def _duty_grid_for_leg(leg_id: int, y: float, h: float, k: float) -> tuple[tuple[float, float, float], ...]:
    rows: list[tuple[float, float, float]] = []
    for lid in ids.LEG_IDS:
        rows.append((y, h, k) if lid == leg_id else (0.0, 0.0, 0.0))
    return tuple(rows)


def send_set_duty(bus, leg_id: int, y: float, h: float, k: float) -> None:
    grid = _duty_grid_for_leg(leg_id, y, h, k)
    frame_id, payload = codec.encode_set_duty(codec.set_duty_values_from_grid(grid))
    send_fd_frame(bus, frame_id, payload)
    _STREAM[id(bus)] = [(frame_id, payload), 0]


def send_zero_duty(bus) -> None:
    frame_id, payload = codec.encode_set_duty(codec.set_duty_values_from_grid(((0.0, 0.0, 0.0),) * 6))
    send_fd_frame(bus, frame_id, payload)
    _STREAM[id(bus)] = [(frame_id, payload), 0]


def keep_alive_step(core, bus) -> None:
    """Resend the current SET_DUTY if the next step would leave a gap over KEEPALIVE_MS, then step.

    The frame goes out before ``core.step()`` so the core's own bus poll consumes it; sent
    after a test's drain it would be eaten by that drain (the virtual bus's rx handle also
    receives frames sent on its tx handle).
    """
    state = _STREAM.get(id(bus))
    if state is not None:
        dt_ms = max(1, physics_step_ms(core.env))
        if (state[1] + 1) * dt_ms > KEEPALIVE_MS:
            send_fd_frame(bus, *state[0])
            state[1] = 0
        state[1] += 1
    core.step()


def send_calibrate(bus, leg_id: int, joint_id: int) -> None:
    frame_id, payload = codec.encode_calibrate(leg_id, joint_id)
    send_fd_frame(bus, frame_id, payload)


def drain_leg_telemetry(
    bus,
    leg_id: int,
    *,
    config_replies: list[dict] | None = None,
    statuses: list[dict] | None = None,
) -> dict | None:
    """Latest TELEMETRY_n; also appends decoded CONFIG_REPLY_n / STATUS_n frames when asked."""
    target = ids.telemetry_can_id(leg_id)
    reply_id = ids.config_reply_can_id(leg_id)
    status_id = ids.status_can_id(leg_id)
    latest = None
    while True:
        msg = bus.recv(timeout=0.0)
        if msg is None:
            break
        aid = int(msg.arbitration_id)
        if aid == target:
            latest = codec.decode_telemetry(leg_id, bytes(msg.data))
        elif aid == reply_id and config_replies is not None:
            config_replies.append(codec.decode_config_reply(leg_id, bytes(msg.data)))
        elif aid == status_id and statuses is not None:
            statuses.append(codec.decode_status(leg_id, bytes(msg.data)))
    return latest


def run_steps(core, bus, steps: int) -> None:
    for _ in range(steps):
        keep_alive_step(core, bus)


def step_and_tally_frames(
    core,
    bus,
    steps: int,
    *,
    watch_ids: frozenset[int],
) -> tuple[dict[int, int], list[int], dict | None]:
    """Run Isaac steps and count selected CAN RX frames; sample leg 1 J1_POT from telemetry."""
    counts: dict[int, int] = {}
    pots: list[int] = []
    latest_telem: dict | None = None
    telem_id = ids.telemetry_can_id(1)
    for _ in range(steps):
        keep_alive_step(core, bus)
        while True:
            msg = bus.recv(timeout=0.0)
            if msg is None:
                break
            aid = int(msg.arbitration_id)
            if aid not in watch_ids:
                continue
            counts[aid] = counts.get(aid, 0) + 1
            if aid == telem_id:
                decoded = codec.decode_telemetry(1, bytes(msg.data))
                pots.append(int(decoded["J1_POT"]))
                latest_telem = decoded
    return counts, pots, latest_telem


def _float_position(raw: int | float) -> float:
    if isinstance(raw, int):
        return struct.unpack("<d", struct.pack("<Q", raw & ((1 << 64) - 1)))[0]
    return float(raw)


def _wait_for_joint_calibrated(
    core,
    bus,
    leg_id: int,
    joint_id: int,
    *,
    max_steps: int = CAL_MAX_STEPS,
) -> tuple[dict, list[dict]]:
    """Wait for stall cal to finish; require a calibrating phase (session legs may already be calibrated).

    Steps with the keep-alive, so the stream the calibration needs (plan D5) stays live.
    Returns the telemetry that showed the end and every CONFIG_REPLY_n seen while waiting.
    """
    telem = None
    replies: list[dict] = []
    saw_calibrating = False
    for _ in range(max_steps):
        keep_alive_step(core, bus)
        telem = drain_leg_telemetry(bus, leg_id, config_replies=replies)
        if telem is None:
            continue
        if telem[f"J{joint_id}_CALIBRATING"] == 1:
            saw_calibrating = True
        if not saw_calibrating:
            continue
        if telem[f"J{joint_id}_CALIBRATING"] == 0 and telem[f"J{joint_id}_CALIBRATED"] == 1:
            # The report is sent in the tick that ends the calibration; give it a few steps
            # to reach the bus in case TELEMETRY (sent the same tick) was drained first.
            for _ in range(3):
                keep_alive_step(core, bus)
                drain_leg_telemetry(bus, leg_id, config_replies=replies)
            return telem, replies
    raise AssertionError(f"leg {leg_id} joint {joint_id} calibrate did not finish (calibrated bit)")


def _calibrate_joint(core, bus, leg_id: int, joint_id: int) -> tuple[dict, dict]:
    """CALIBRATE_n the way a host must (plan D5): a live SET_DUTY stream, this leg's slice zero.

    Sends one zero SET_DUTY (which the keep-alive then repeats), then CALIBRATE, then waits for
    the end. Asserts the end-of-calibration CONFIG_REPLY report (seq 0, op SAVE, page = joint,
    field 7, result OK, value = the span between the saved endpoints).
    Returns (telemetry at the end, the report).
    """
    send_zero_duty(bus)
    send_calibrate(bus, leg_id, joint_id)
    telem, replies = _wait_for_joint_calibrated(core, bus, leg_id, joint_id)
    reports = [
        r
        for r in replies
        if r["seq"] == ids.CALIBRATION_REPORT_SEQ
        and r["op"] == ids.CONFIG_OP_SAVE
        and r["page"] == joint_id
        and r["field"] == ids.CONFIG_FIELD_CALIBRATION_MIN
    ]
    assert len(reports) == 1, f"expected exactly one end-of-calibration report, got {replies}"
    report = reports[0]
    assert report["result"] == ids.CONFIG_RESULT_OK, f"calibration SAVE not OK: {report}"
    assert report["value"] > 0, f"calibration span must be positive: {report}"
    # The reported span is calibration_max - calibration_min (config fields 7 and 8).
    cal_min = _config_get(core, bus, leg_id, joint_id, ids.CONFIG_FIELD_CALIBRATION_MIN)
    cal_max = _config_get(core, bus, leg_id, joint_id, ids.CONFIG_FIELD_CALIBRATION_MIN + 1)
    assert cal_max - cal_min == report["value"]
    return telem, report


_CONFIG_SEQ = [0]


def _config_get(core, bus, leg_id: int, page: int, field: int, *, max_steps: int = 40) -> int:
    """CONFIG GET over the bus (steps with the keep-alive); returns the value."""
    _CONFIG_SEQ[0] = _CONFIG_SEQ[0] % 255 + 1
    seq = _CONFIG_SEQ[0]
    frame_id, payload = codec.encode_config_request(leg_id, seq, ids.CONFIG_OP_GET, page, field)
    send_fd_frame(bus, frame_id, payload)
    for _ in range(max_steps):
        keep_alive_step(core, bus)
        replies: list[dict] = []
        drain_leg_telemetry(bus, leg_id, config_replies=replies)
        for r in replies:
            if r["seq"] == seq:
                assert r["result"] == ids.CONFIG_RESULT_OK, r
                return int(r["value"])
    raise AssertionError(f"no CONFIG_REPLY for GET page {page} field {field}")


def _isaac_index_for_flhy(indices: dict[str, int]) -> int:
    slot = ThreeBoardSimConfigs.rev3().slot_by_firmware_id("FLHY")
    return indices[slot.isaac_joint_name]


def _park_stm(core, robot, bus) -> None:
    import torch

    send_zero_duty(bus)
    with torch.inference_mode():
        pos = robot.data.default_joint_pos.clone()
        vel = robot.data.default_joint_vel.clone()
        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_velocity_target(vel)
        robot.set_joint_position_target(pos)
    core.reset()
    for _ in range(SETTLE_STEPS):
        keep_alive_step(core, bus)


def test_set_duty_leg1_yaw_only_and_sensor_readback(stm_can_rig) -> None:
    core, robot, bus, indices, _bridge = stm_can_rig
    flhy_idx = _isaac_index_for_flhy(indices)
    _park_stm(core, robot, bus)

    telem_before = drain_leg_telemetry(bus, 1)
    pos_before = robot.data.joint_pos[0, flhy_idx].item()
    pot_before = telem_before["J1_POT"] if telem_before else 0
    hall_before = telem_before["J1_HALL"] if telem_before else 0

    send_set_duty(bus, 1, 1.0, 0.0, 0.0)
    before = {name: robot.data.joint_pos[0, idx].item() for name, idx in indices.items()}
    dt_ms = max(1, physics_step_ms(core.env))
    telem_id = ids.telemetry_can_id(1)
    info_id = ids.board_info_can_id(1)
    watch = frozenset({telem_id, info_id})
    counts, pots, telem_fwd = step_and_tally_frames(core, bus, DRIVE_STEPS, watch_ids=watch)
    sim_ms = DRIVE_STEPS * dt_ms
    min_telem_frames = max(1, sim_ms // 50 - 2)
    assert counts.get(telem_id, 0) >= min_telem_frames
    assert len(pots) >= 2 and pots[-1] != pots[0]
    if sim_ms < 1050:
        extra_steps = (1050 - sim_ms + dt_ms - 1) // dt_ms
        extra_counts, _, telem_latest = step_and_tally_frames(
            core, bus, extra_steps, watch_ids=frozenset({info_id, telem_id})
        )
        assert counts.get(info_id, 0) + extra_counts.get(info_id, 0) >= 1
        if telem_latest is not None:
            telem_fwd = telem_latest
    else:
        assert counts.get(info_id, 0) >= 1
    after = {name: robot.data.joint_pos[0, idx].item() - before[name] for name, idx in indices.items()}

    flhy_name = ThreeBoardSimConfigs.rev3().slot_by_firmware_id("FLHY").isaac_joint_name
    cmd_travel = after[flhy_name]
    min_travel = min_commanded_jog_travel_rad(robot)
    assert abs(cmd_travel) > min_travel, f"FLHY did not move: {after}"

    for name, delta in after.items():
        if name == flhy_name:
            continue
        if skip_plant_jog_coupling_check(robot, flhy_name, name):
            continue
        assert abs(delta) * OTHER_JOINT_RATIO < abs(cmd_travel), (
            f"duty on leg 1 yaw moved {name}: {after}"
        )

    assert robot.data.joint_pos[0, flhy_idx].item() > pos_before
    assert telem_fwd is not None
    assert telem_fwd["J1_POT"] > pot_before
    assert telem_fwd["J1_HALL"] > hall_before

    send_set_duty(bus, 1, -1.0, 0.0, 0.0)
    mid_pos = robot.data.joint_pos[0, flhy_idx].item()
    _, _, telem_rev = step_and_tally_frames(core, bus, DRIVE_STEPS, watch_ids=frozenset({telem_id}))
    assert robot.data.joint_pos[0, flhy_idx].item() < mid_pos

    assert telem_rev is not None
    assert telem_rev["J1_HALL"] < telem_fwd["J1_HALL"]

    send_set_duty(bus, 1, 0.0, 0.0, 0.0)
    stop_pos = robot.data.joint_pos[0, flhy_idx].item()
    run_steps(core, bus, SETTLE_STEPS)
    max_drift = max_zero_pwm_joint_drift_rad(robot, "FLHY")
    assert abs(robot.data.joint_pos[0, flhy_idx].item() - stop_pos) < max_drift


def test_calibrate_leg1_hip_flags_and_partial_drive(stm_can_rig) -> None:
    core, robot, bus, indices, _bridge = stm_can_rig
    flhl_idx = indices[ThreeBoardSimConfigs.rev3().slot_by_firmware_id("FLHL").isaac_joint_name]
    _park_stm(core, robot, bus)

    telem, report = _calibrate_joint(core, bus, 1, 2)
    assert report["result"] == ids.CONFIG_RESULT_OK

    pos = _float_position(telem["J2_POSITION"])
    assert pos == pytest.approx(0.0, abs=0.2)

    send_set_duty(bus, 1, 0.0, 0.5, 0.0)
    hip_before = robot.data.joint_pos[0, flhl_idx].item()
    _, _, telem_mid = step_and_tally_frames(
        core, bus, DRIVE_STEPS, watch_ids=frozenset({ids.telemetry_can_id(1)})
    )
    hip_after = robot.data.joint_pos[0, flhl_idx].item()
    min_travel = min_commanded_jog_travel_rad(robot)
    assert abs(hip_after - hip_before) > min_travel

    assert telem_mid is not None
    assert telem_mid["J2_CALIBRATED"] == 1


def test_calibrate_leg1_hip_position_ramp_and_restart(stm_can_rig) -> None:
    core, robot, bus, indices, bridge = stm_can_rig
    flhl_idx = indices[ThreeBoardSimConfigs.rev3().slot_by_firmware_id("FLHL").isaac_joint_name]
    _park_stm(core, robot, bus)

    # The restart below relies on the end-of-calibration SAVE having reached the board's config
    # page: the sim's page is in memory, held by the board's pins, so it survives
    # bridge.restart_leg_app (which re-runs app_init on the same pins). _calibrate_joint asserts
    # the report's result is OK (saved) and that its span equals calibration_max - calibration_min.
    telem, report = _calibrate_joint(core, bus, 1, 2)
    assert report["result"] == ids.CONFIG_RESULT_OK

    pos_retracted = _float_position(telem["J2_POSITION"])
    assert pos_retracted == pytest.approx(0.0, abs=0.2)

    send_set_duty(bus, 1, 0.0, 0.5, 0.0)
    hip_before = robot.data.joint_pos[0, flhl_idx].item()
    _, _, telem_mid = step_and_tally_frames(
        core, bus, DRIVE_STEPS, watch_ids=frozenset({ids.telemetry_can_id(1)})
    )
    assert abs(robot.data.joint_pos[0, flhl_idx].item() - hip_before) > min_commanded_jog_travel_rad(robot)

    assert telem_mid is not None
    pos_mid = _float_position(telem_mid["J2_POSITION"])
    assert pos_mid > 0.05
    assert pos_mid < 1.0
    assert telem_mid["J2_CALIBRATED"] == 1

    send_zero_duty(bus)
    run_steps(core, bus, SETTLE_STEPS)

    leg1 = core.legs[0]
    pos_before_restart = pos_mid
    saved_min = _config_get(core, bus, 1, 2, ids.CONFIG_FIELD_CALIBRATION_MIN)
    saved_max = _config_get(core, bus, 1, 2, ids.CONFIG_FIELD_CALIBRATION_MIN + 1)
    bridge.restart_leg_app(leg1)
    # After a restart the board is off until the next SET_DUTY (D2); the stream is still zero.
    _, _, telem_after = step_and_tally_frames(
        core, bus, SETTLE_STEPS, watch_ids=frozenset({ids.telemetry_can_id(1)})
    )
    # The restarted board loaded the endpoints the calibration saved, not the defaults.
    assert _config_get(core, bus, 1, 2, ids.CONFIG_FIELD_CALIBRATION_MIN) == saved_min
    assert _config_get(core, bus, 1, 2, ids.CONFIG_FIELD_CALIBRATION_MIN + 1) == saved_max
    assert saved_max > saved_min
    assert telem_after is not None
    assert telem_after["J2_CALIBRATED"] == 1
    pos_after = _float_position(telem_after["J2_POSITION"])
    assert not math.isnan(pos_after)
    assert pos_after == pytest.approx(pos_before_restart, abs=0.25)


def test_streaming_sdk_without_final_zero_stops_in_250_to_270_ms(stm_can_rig, monkeypatch, record_property) -> None:
    """The streaming duty path (``KrabbyMCUCANSDK.stream_duty``, what ``krabby-firmware-stm duty
    --no-final-zero`` runs) drives leg 1 joint 1 in the Isaac twin over the CAN transport and then
    ends without a closing zero. Only the board's own command timeout can stop the joint (plan D2).

    The SDK's pacing loop runs on the sim clock: its sleep steps the sim and its clock reads the sim
    time. The timeout rule is checked on what the board saw (see stm_timeout_probe).
    """
    core, robot, bus, indices, _bridge = stm_can_rig
    flhy_idx = _isaac_index_for_flhy(indices)
    _park_stm(core, robot, bus)
    _STREAM.pop(id(bus), None)  # the SDK stream below is the only sender: no test keep-alive
    assert max(1, physics_step_ms(core.env)) <= 20

    monkeypatch.setattr(mcu_can, "_monotonic", lambda: core._sim_ms / 1000.0)

    def sim_sleep(delay_s: float) -> None:
        target_ms = core._sim_ms + delay_s * 1000.0
        while core._sim_ms < target_ms - 1e-6:
            core.step()

    monkeypatch.setattr(mcu_can, "_sleep", sim_sleep)

    sdk = mcu_can.KrabbyMCUCANSDK(virtual=True)
    sdk._buses = [bus]
    sdk._buses_by_channel = {ids.leg_bus(1): bus}
    sdk._connected = True

    with BoardProbe(core, lambda: robot.data.joint_pos[0, flhy_idx].item()) as probe:
        frames = sdk.stream_duty(1, 0.5, 0.0, 0.0, duration_s=0.8, final_zero=False)
        assert frames >= 30, f"stream sent only {frames} frames"
        # No sender from here on: the board has to stop on its own. 500 ms covers the 250 ms
        # timeout plus a TELEMETRY/STATUS period (50 ms) with room to spare.
        for _ in range(500 // max(1, physics_step_ms(core.env))):
            core.step()
        measured = check_timeout_rule(probe, min_move_rad=min_commanded_jog_travel_rad(robot))

        # D2: the next SET_DUTY clears the flag and drives again (no ARM message on CAN).
        resumed_at = core._sim_ms
        sdk.set_duty(1, 0.5, 0.0, 0.0)
        for _ in range(120 // max(1, physics_step_ms(core.env))):
            core.step()
        resumed = [tk for tk in probe.ticks if tk.t_ms >= resumed_at]
        assert resumed and abs(resumed[-1].duties[0]) > 0.0, "the next SET_DUTY did not drive again"
        flags = [f["CMD_TIMEOUT"] for t, f in probe.statuses() if t > resumed_at]
        assert flags and flags[-1] == 0, f"CMD_TIMEOUT not cleared by the next SET_DUTY: {flags}"

    print(measured.summary())
    record_property("timeout_rule", measured.summary())
    record_property("stop_delay_ms", measured.stop_delay_ms)
