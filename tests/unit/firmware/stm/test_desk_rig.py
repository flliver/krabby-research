"""The desk rig, in-process (P2 B2): each layout, wall time, the drive path, every injection.

Every check reads B1's robot state (``firmware.stm.robot_state``) through a real
``KrabbyMCUCANSDK`` connected to the rig as it connects on the robot (``open_socketcan_fd``
by bus name), so what passes here is what later branches see.
"""

from __future__ import annotations

import contextlib
import time
from typing import Iterator

import can
import pytest

from firmware.sim import desk_rig_cli, rig_guard
from firmware.sim.desk_rig import LAYOUTS, in_process_rig
from firmware.stm import mcu_can
from firmware.stm.imu_slots import RIG_IMU_ID_BY_SLOT, encode_rig_imu
from firmware.stm.mcu_can import CanSendError, KrabbyMCUCANSDK
from firmware.stm.robot_state import robot_state


@contextlib.contextmanager
def rig_and_sdk(layout: str = "six", **kw) -> Iterator[tuple[object, KrabbyMCUCANSDK]]:
    with in_process_rig(layout, **kw) as rig:
        sdk = KrabbyMCUCANSDK(interfaces=tuple(name for name, _ in rig.boards.layout.buses))
        sdk.connect()
        try:
            yield rig, sdk
        finally:
            sdk.close()


def _board(sdk: KrabbyMCUCANSDK, leg: int) -> dict:
    return robot_state(sdk)["boards"][leg - 1]


def _wait(predicate, timeout_s: float = 3.0, period_s: float = 0.005) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if predicate():
            return time.monotonic()
        time.sleep(period_s)
    raise AssertionError("condition not met before timeout")


def _all_present(sdk: KrabbyMCUCANSDK, legs) -> bool:
    state = robot_state(sdk)
    return all(state["boards"][leg - 1]["present"] and not state["boards"][leg - 1]["stale"] for leg in legs)


def _stream(sdk: KrabbyMCUCANSDK, leg: int, duties: tuple[float, float, float], seconds: float) -> float:
    """SET_DUTY at 50 Hz for *seconds*, then one explicit zero. Returns the drive's length."""
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        sdk.set_duty(leg, *duties)
        time.sleep(0.02)
    sdk.stop()
    return time.monotonic() - start


# --- layouts ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["six", "bench", "robot"])
def test_each_layout_shows_its_boards_on_their_buses(name) -> None:
    layout = LAYOUTS[name]
    with rig_and_sdk(name) as (rig, sdk):
        _wait(lambda: _all_present(sdk, layout.nodes))
        state = robot_state(sdk)
        for board in state["boards"]:
            leg = board["leg_id"]
            if leg in layout.nodes:
                assert board["present"] and not board["stale"]
                assert board["bus"] == layout.bus_of(leg)
                assert board["node_flags"]["READY"] is True
                assert board["node_flags"]["NO_CONFIG"] is True  # fresh boards: erased config
            else:
                assert not board["present"] and board["stale"]
        assert sdk.rig_imu_accepted


def test_the_rig_refuses_a_bus_name_it_does_not_have() -> None:
    with in_process_rig("bench"):
        sdk = KrabbyMCUCANSDK(interfaces=("vcan0",))
        with pytest.raises(rig_guard.NotVirtualError):
            sdk.connect()
        sdk.close()


def test_two_rigs_never_share_channels() -> None:
    with in_process_rig("bench") as first:
        channels = set(first.channels.values())
    with in_process_rig("bench") as second:
        assert not channels & set(second.channels.values())


# --- wall time ----------------------------------------------------------------------------


def test_boards_keep_wall_time_telemetry_every_50_ms() -> None:
    with rig_and_sdk("one") as (_rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        start_count = _board(sdk, 1)["counts"]["telemetry"]
        start = time.monotonic()
        time.sleep(1.0)
        count = _board(sdk, 1)["counts"]["telemetry"] - start_count
        mean_period = (time.monotonic() - start) / count
        assert 0.045 <= mean_period <= 0.055, mean_period


def test_uptime_is_wall_time_with_no_10_s_cap() -> None:
    with rig_and_sdk("bench", boot_offsets_s={1: 20.0}) as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        assert _board(sdk, 1)["uptime_ms"] > 20_000
        assert _board(sdk, 2)["uptime_ms"] < 2_000
        before = _board(sdk, 1)["uptime_ms"]
        time.sleep(0.3)
        assert 250 <= _board(sdk, 1)["uptime_ms"] - before <= 400


def test_cmd_timeout_comes_250_ms_after_the_last_set_duty() -> None:
    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        for _ in range(10):
            sdk.set_duty(1, 0.0, 0.0, 0.0)
            time.sleep(0.02)
        sent_at = time.monotonic()
        sdk.set_duty(1, 0.0, 0.0, 0.0)
        _wait(lambda: rig.boards.last_set_duty_uptime_ms(1) is not None)
        _wait(lambda: not _board(sdk, 1)["node_flags"]["CMD_TIMEOUT"], timeout_s=0.2)
        seen_at = _wait(lambda: bool(sdk.status[1].get("CMD_TIMEOUT")), timeout_s=1.0, period_s=0.001)
        status_uptime = sdk.status[1]["uptime_ms"]
        board_ms = status_uptime - rig.boards.last_set_duty_uptime_ms(1)
        # On the board's clock: set at the first tick 250 ms on, shown in the next STATUS
        # (every ~50 ms, at the rig's 2 ms tick).
        assert 250 <= board_ms <= 250 + 52 + 4, board_ms
        assert 0.240 <= seen_at - sent_at <= 0.320, seen_at - sent_at


# --- the drive path -----------------------------------------------------------------------


def test_duty_moves_the_counts_by_the_models_amount() -> None:
    with rig_and_sdk("six") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (4,)))
        joint = rig.boards.joint(4, 2)
        hall0 = _board(sdk, 4)["joints"][2]["hall"]
        seconds = _stream(sdk, 4, (0.0, 0.0, 0.5), 1.0)
        time.sleep(0.15)
        hall1 = _board(sdk, 4)["joints"][2]["hall"]
        expected = joint.speed(0.5) * seconds * joint.params.counts_per_stroke
        assert hall1 - hall0 == pytest.approx(expected, rel=0.15)
        assert _board(sdk, 4)["joints"][2]["hall"] == joint.hall  # the board reports the model
        # Inside the deadband nothing moves.
        _stream(sdk, 4, (0.0, 0.0, 0.04), 0.5)
        time.sleep(0.15)
        assert _board(sdk, 4)["joints"][2]["hall"] == hall1


# --- injections ---------------------------------------------------------------------------


def test_driver_fault_latches_once_the_driver_is_awake() -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        rig.boards.set_driver_fault(1, 0)
        time.sleep(0.15)
        assert not _board(sdk, 1)["node_flags"]["FAULT_LATCHED"]  # an asleep driver's nFAULT
        _stream(sdk, 1, (0.3, 0.0, 0.0), 0.3)
        time.sleep(0.15)
        board = _board(sdk, 1)
        assert board["joints"][0]["fault"] is True
        assert board["joints"][0]["driver_fault"] is True
        assert board["node_flags"]["FAULT_LATCHED"] is True
        assert board["joints"][1]["fault"] is False
        assert not _board(sdk, 2)["node_flags"]["FAULT_LATCHED"]


def test_sensor_error_shows_and_clears_ready() -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        rig.boards.set_sensor_error(2)
        _wait(lambda: _board(sdk, 2)["node_flags"]["SENSOR_ERROR"] is True)
        assert _board(sdk, 2)["node_flags"]["READY"] is False
        assert _board(sdk, 1)["node_flags"]["READY"] is True


def test_injected_current_shows_on_its_joint() -> None:
    with rig_and_sdk("six") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (3,)))
        rig.boards.set_current(3, 1, 1234)
        _wait(lambda: _board(sdk, 3)["joints"][1]["current_ma"] == 1234)
        assert _board(sdk, 3)["joints"][0]["current_ma"] == 0
        rig.boards.set_current(3, 1, None)
        _wait(lambda: _board(sdk, 3)["joints"][1]["current_ma"] == 0)


def test_a_frozen_board_goes_stale_with_a_growing_age_and_comes_back() -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        rig.boards.freeze(2)
        time.sleep(0.2)
        first = _board(sdk, 2)
        assert first["stale"] and first["telemetry_age_s"] > 0.15
        time.sleep(0.1)
        assert _board(sdk, 2)["telemetry_age_s"] > first["telemetry_age_s"]
        assert not _board(sdk, 1)["stale"]
        rig.boards.freeze(2, False)
        _wait(lambda: not _board(sdk, 2)["stale"])


def test_a_frozen_board_drops_what_arrived_meanwhile() -> None:
    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        rig.boards.freeze(1)
        for _ in range(12):
            sdk.set_duty(1, 0.6, 0.0, 0.0)
            time.sleep(0.01)
        time.sleep(0.3)
        x = rig.boards.joint(1, 0).x
        rig.boards.freeze(1, False)
        time.sleep(0.3)
        assert rig.boards.joint(1, 0).x == pytest.approx(x)  # no stale SET_DUTY replayed


def test_a_reboot_sets_the_flag_resets_uptime_and_loses_the_encoder_zero() -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        _stream(sdk, 2, (0.6, 0.0, 0.0), 0.5)  # move off the start so the hall count is large
        time.sleep(0.4)
        before = _board(sdk, 2)
        assert before["uptime_ms"] > 800 and before["joints"][0]["hall"] > 533
        rig.boards.reboot(2)
        _wait(lambda: _board(sdk, 2)["rebooted"])
        after = _board(sdk, 2)
        assert after["reboots"] == 1
        assert after["uptime_ms"] < 300
        assert after["joints"][0]["hall"] == 0
        assert not _board(sdk, 1)["rebooted"]


def test_a_dead_bus_goes_silent_and_sends_fail() -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        rig.boards.kill_bus("can1")
        time.sleep(0.2)
        assert _board(sdk, 2)["stale"]
        assert not _board(sdk, 1)["stale"]
        with pytest.raises(CanSendError) as err:
            sdk.set_duty(1, 0.0, 0.0, 0.0)
        assert err.value.channel == "can1"
        rig.boards.kill_bus("can1", False)
        _wait(lambda: not _board(sdk, 2)["stale"])
        sdk.set_duty(1, 0.0, 0.0, 0.0)


def test_delayed_frames_show_as_a_gap_at_onset_then_steady_ages() -> None:
    delay = 0.3
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        rig.boards.delay_frames(delay, node=2)
        onset_max = 0.0
        start = time.monotonic()
        while time.monotonic() - start < delay + 0.2:
            onset_max = max(onset_max, _board(sdk, 2)["telemetry_age_s"])
            time.sleep(0.005)
        assert onset_max >= delay - 0.01
        steady_max = 0.0
        start = time.monotonic()
        while time.monotonic() - start < 0.5:
            steady_max = max(steady_max, _board(sdk, 2)["telemetry_age_s"])
            time.sleep(0.005)
        # B1's ages are receive-stamped: a steady delay is invisible in them (note for P4).
        assert steady_max < 0.1
        lag = rig.boards.frame_lag_s(2)
        assert delay <= lag < delay + 0.01, lag
        assert rig.boards.frame_lag_s(1) < 0.01


def test_imu_samples_fill_their_slot() -> None:
    with rig_and_sdk("six") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        state = robot_state(sdk)
        assert not state["imu"]["zed"]["valid"] and state["imu"]["zed"]["values"] is None
        rig.boards.imu_stream("zed", roll=0.1, pitch=-0.2, gyro=(0.01, 0.02, 0.03), accel=(0.1, 0.2, 9.8))
        _wait(lambda: robot_state(sdk)["imu"]["zed"]["valid"])
        state = robot_state(sdk)
        slot = state["imu"]["zed"]
        assert slot["frame"] == "rig_body"
        assert slot["values"]["roll_rad"] == pytest.approx(0.1)
        assert slot["values"]["pitch_rad"] == pytest.approx(-0.2)
        assert slot["values"]["gyro_rad_s"] == pytest.approx([0.01, 0.02, 0.03])
        assert slot["values"]["accel_m_s2"] == pytest.approx([0.1, 0.2, 9.8])
        assert slot["sample_time"] <= slot["receive_time"] <= state["now"]
        assert state["now"] - slot["receive_time"] < 0.1
        assert not state["imu"]["separate"]["valid"]
        rig.boards.imu_stream("zed", valid=False)
        _wait(lambda: robot_state(sdk)["imu"]["zed"]["valid"] is False)


def test_imu_frames_are_ignored_unless_every_bus_is_virtual(monkeypatch) -> None:
    # On a Jetson the SDK's check says "not virtual", even for a virtual bus.
    with monkeypatch.context() as m:
        m.setattr(rig_guard, "on_jetson", lambda: True)
        bus = can.Bus(interface="virtual", channel=f"jetson-check-{time.monotonic_ns()}")
        try:
            assert mcu_can._all_buses_virtual([bus]) is False  # noqa: SLF001
        finally:
            bus.shutdown()
    # The rig itself refuses to run on a Jetson, so the SDK side of that answer is faked here:
    # connect() still succeeds and rig IMU frames are ignored.
    with in_process_rig("bench") as rig:
        monkeypatch.setattr(rig_guard, "is_virtual", lambda _bus: False)
        sdk = KrabbyMCUCANSDK(interfaces=tuple(name for name, _ in rig.boards.layout.buses))
        sdk.connect()
        try:
            _imu_ignored(rig, sdk)
        finally:
            sdk.close()


def _imu_ignored(rig, sdk) -> None:
    assert not sdk.rig_imu_accepted
    _wait(lambda: _all_present(sdk, (1, 2)))
    rig.boards.imu_stream("zed", roll=0.3)
    time.sleep(0.2)
    assert robot_state(sdk)["imu"]["zed"] == {
        "valid": False, "frame": None, "values": None, "sample_time": None, "receive_time": None,
    }


def test_connect_never_fails_on_the_guard(monkeypatch) -> None:
    class SocketcanBus:  # stands in for python-can's, by class name
        channel = "can0"

    monkeypatch.setattr(rig_guard.shutil, "which", lambda _name: None)  # no `ip`
    assert mcu_can._all_buses_virtual([SocketcanBus()]) is False  # noqa: SLF001

    def boom(_bus):
        raise RuntimeError("guard blew up")

    monkeypatch.setattr(rig_guard, "is_virtual", boom)
    assert mcu_can._all_buses_virtual([SocketcanBus()]) is False  # noqa: SLF001
    with rig_and_sdk("one") as (_rig, sdk):
        assert sdk.rig_imu_accepted is False
        _wait(lambda: _all_present(sdk, (1,)))


def test_a_malformed_rig_imu_frame_is_counted_not_fatal() -> None:
    sdk = KrabbyMCUCANSDK(virtual=True)
    sdk._rig_imu = True  # noqa: SLF001

    class Msg:
        arbitration_id = RIG_IMU_ID_BY_SLOT["separate"]
        data = b"\x01\x02"
        is_error_frame = False
        timestamp = None

    sdk._on_message(Msg(), channel="vcan0")  # noqa: SLF001
    assert robot_state(sdk)["buses"]["vcan0"]["undecodable"] == 1
    Msg.data = encode_rig_imu(sample_time=1.0, valid=True, roll=0, pitch=0, gyro=(0, 0, 0), accel=(0, 0, 0))
    sdk._on_message(Msg(), channel="vcan0")  # noqa: SLF001
    assert robot_state(sdk)["imu"]["separate"]["valid"] is True


# --- the command interface (same commands the vcan0 socket serves) --------------------------


def test_socket_commands_reach_the_rig(tmp_path) -> None:
    with rig_and_sdk("bench") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1, 2)))
        path = tmp_path / "rig.sock"
        server = desk_rig_cli.serve_socket(rig.boards, path)
        try:
            assert oct(path.stat().st_mode & 0o777) == "0o600"
            send = lambda **req: desk_rig_cli.send_request(path, req)  # noqa: E731
            assert send(cmd="freeze", node=2)["ok"]
            _wait(lambda: _board(sdk, 2)["stale"])
            assert send(cmd="freeze", node=2, on=False)["ok"]
            assert send(cmd="current", node=1, joint=3, ma=777)["ok"]
            _wait(lambda: _board(sdk, 1)["joints"][2]["current_ma"] == 777)
            assert send(cmd="imu", slot="separate", roll=0.05)["ok"]
            _wait(lambda: robot_state(sdk)["imu"]["separate"]["valid"])
            status = send(cmd="status")["status"]
            assert [b["node"] for b in status["boards"]] == [1, 2]
            bad = send(cmd="freeze", node=5)
            assert not bad["ok"] and "not in layout" in bad["error"]
            # A target that matches nothing is refused, never a silent success.
            for req in (
                dict(cmd="delay", node=9, ms=80),
                dict(cmd="delay", bus="can7", ms=80),
                dict(cmd="fault", node=1, joint=0),
                dict(cmd="current", node=1, joint=9, ma=100),
            ):
                assert not send(**req)["ok"], req
            assert send(cmd="delay", bus="can1", ms=0)["ok"]
            assert not send(cmd="nope")["ok"]
        finally:
            server.shutdown()
            server.server_close()


def test_the_cli_refuses_can0_before_opening_anything(monkeypatch, tmp_path, capsys) -> None:
    from firmware.stm import can_transport

    def must_not_open(*_a, **_kw):
        raise AssertionError("opened a CAN socket")

    monkeypatch.setattr(can_transport, "open_socketcan_fd", must_not_open)
    rc = desk_rig_cli.main(["--socket", str(tmp_path / "s"), "run", "--iface", "can0", "--duration", "1"])
    assert rc == 2
    assert "refused" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_serve_socket_never_removes_a_file_that_isnt_a_socket(tmp_path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("keep me")
    with pytest.raises(RuntimeError, match="isn't a socket"):
        desk_rig_cli.serve_socket(object(), path)
    assert path.read_text() == "keep me"


def test_an_imu_stream_keeps_the_rate_asked_for() -> None:
    with in_process_rig("one") as rig:
        for rate in (100.0, 400.0):
            rig.boards.imu_stream("zed", rate_hz=rate)
            start_sent = rig.boards.snapshot()["imu"]["zed"]["sent"]
            start = time.monotonic()
            time.sleep(1.0)
            sent = rig.boards.snapshot()["imu"]["zed"]["sent"] - start_sent
            achieved = sent / (time.monotonic() - start)
            assert achieved == pytest.approx(rate, rel=0.05), (rate, achieved)
            rig.boards.imu_stop("zed")


# --- P3a A9: the joint model on the boards' own config, and its injections -------------------


def test_the_boards_vref_reaches_the_joint_model() -> None:
    """VREF is the DAC code the board's config applied: a low one caps the current the board
    reads, and below an SLA08's no-load current the joint doesn't move."""
    from firmware.sim.desk_rig import PRESETS

    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        rig.boards.set_joint(1, 0, PRESETS["sla08"])
        assert sdk.config_set(1, 1, 4, 500, timeout_s=1.0).ok  # current_vref_mv 500: 1650 mA
        x0 = rig.boards.joint(1, 0).x
        _stream(sdk, 1, (0.6, 0.0, 0.0), 0.4)
        assert rig.boards.joint(1, 0).x == x0, "below the SLA08's 1.8 A no-load current"
        assert sdk.config_set(1, 1, 4, 1000, timeout_s=1.0).ok  # 3300 mA
        _stream(sdk, 1, (0.6, 0.0, 0.0), 0.4)
        assert rig.boards.joint(1, 0).x > x0
        for vref, want in ((700, 2050), (400, 1320)):  # 1.0 draws 2050 mA free running
            assert sdk.config_set(1, 1, 4, vref, timeout_s=1.0).ok
            seen = []
            start = time.monotonic()
            while time.monotonic() - start < 0.4:
                sdk.set_duty(1, 1.0, 0.0, 0.0)
                seen.append(_board(sdk, 1)["joints"][0]["current_ma"])
                time.sleep(0.02)
            sdk.stop()
            # Under 2310 mA; capped at 1320 mA (VREF read back from the DAC code: within a few mA).
            assert seen[-1] == pytest.approx(want, abs=3), (vref, seen)


def test_switch_and_mechanical_ends_on_the_rig() -> None:
    from firmware.sim.desk_rig import JointModelParams

    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        rig.boards.set_joint(1, 0, JointModelParams(high_end="switch", floor_ma=30), x=1.0)
        rig.boards.set_joint(1, 1, JointModelParams(high_end="mechanical"), x=1.0)
        assert sdk.config_set(1, 2, 4, 400, timeout_s=1.0).ok  # joint 2: 1320 mA limit
        start = time.monotonic()
        while time.monotonic() - start < 0.4:
            sdk.set_duty(1, 0.5, 0.5, 0.0)
            time.sleep(0.02)
        b = _board(sdk, 1)
        sdk.stop()
        assert rig.boards.joint(1, 0).x == 1.0 and rig.boards.joint(1, 1).x == 1.0
        assert b["joints"][0]["current_ma"] == 30, "the switch cut the motor: the floor"
        assert b["joints"][1]["current_ma"] == pytest.approx(1320, abs=3), "the mechanical stop: the VREF limit"


def test_an_erased_config_page_boots_with_no_config_and_set_joint_keeps_the_count() -> None:
    from firmware.sim.desk_rig import PRESETS

    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        assert sdk.config_save(1, timeout_s=1.0).ok
        _wait(lambda: _board(sdk, 1)["node_flags"]["NO_CONFIG"] is False)
        hall = rig.boards.joint(1, 1).hall
        rig.boards.set_joint(1, 1, PRESETS["yh8"])
        assert rig.boards.joint(1, 1).hall == hall, "a new model doesn't jump the board's count"
        rig.boards.erase_config(1)
        assert rig.boards.saved_config(1) is None
        _wait(lambda: _board(sdk, 1)["node_flags"]["NO_CONFIG"] is True)


def test_a_save_that_does_not_hold_a_field() -> None:
    with rig_and_sdk("one") as (rig, sdk):
        _wait(lambda: _all_present(sdk, (1,)))
        writes = rig.boards.config_writes(1)
        rig.boards.alter_next_save(1, 2, 4, 777)
        assert sdk.config_set(1, 2, 4, 500, timeout_s=1.0).ok
        assert sdk.config_save(1, timeout_s=1.0).ok
        _wait(lambda: rig.boards.config_writes(1) == writes + 1)
        _wait(lambda: rig.boards.saved_config(1)[2][4] == 777)
        assert sdk.config_request(1, 4, timeout_s=1.0).ok  # LOAD
        assert sdk.config_get(1, 2, 4, timeout_s=1.0).value == 777
