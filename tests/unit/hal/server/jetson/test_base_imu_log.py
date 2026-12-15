"""Once-a-second base IMU log line in the Jetson HAL (how P1's G4 reads the ZED IMU)."""

from __future__ import annotations

import logging

import numpy as np

from hal.server.jetson.hal_server import _BaseImuLog
from hal.server.jetson.zed_imu import ZedImuSample


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _sample() -> ZedImuSample:
    return ZedImuSample(
        base_quat_w=np.array([0.007, 0.0003, 0.0094, 0.9999], dtype=np.float32),
        base_ang_vel_b=np.array([0.01, -0.02, 0.03], dtype=np.float32),
    )


def test_logs_at_most_once_per_period(caplog) -> None:
    clock = _Clock()
    log = _BaseImuLog(period_s=1.0, clock=clock)
    s = _sample()
    with caplog.at_level(logging.INFO, logger="hal.server.jetson.hal_server"):
        logged = []
        for t in (100.0, 100.3, 100.99, 101.0, 101.5, 102.2):
            clock.t = t
            logged.append(log.maybe_log(s, s.base_quat_w, s.base_ang_vel_b))
    assert logged == [True, False, False, True, False, True]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("base IMU:")]
    assert len(lines) == 3


def test_line_names_the_source_and_values(caplog) -> None:
    clock = _Clock()
    log = _BaseImuLog(period_s=1.0, clock=clock)
    s = _sample()
    placeholder_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    with caplog.at_level(logging.INFO, logger="hal.server.jetson.hal_server"):
        log.maybe_log(s, s.base_quat_w, s.base_ang_vel_b)
        clock.t += 1.0
        log.maybe_log(None, placeholder_q, np.zeros(3, dtype=np.float32))
    zed_line, placeholder_line = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("base IMU:")
    ]
    assert "source=zed" in zed_line
    assert "quat_xyzw=(+0.0070, +0.0003, +0.0094, +0.9999)" in zed_line
    assert "ang_vel_b=(+0.010, -0.020, +0.030) rad/s" in zed_line
    assert "source=placeholder" in placeholder_line
    assert "quat_xyzw=(+0.0000, +0.0000, +0.0000, +1.0000)" in placeholder_line


def test_expected_imu_without_a_sample_is_waiting_not_placeholder(caplog) -> None:
    clock = _Clock()
    log = _BaseImuLog(period_s=1.0, clock=clock)
    with caplog.at_level(logging.INFO, logger="hal.server.jetson.hal_server"):
        log.maybe_log(None, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), imu_expected=True)
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("base IMU:")]
    assert "source=waiting" in line


def _sources(caplog) -> list[str]:
    return [
        r.getMessage().split()[2]
        for r in caplog.records
        if r.getMessage().startswith("base IMU:")
    ]


def test_waiting_turns_to_placeholder_after_the_waiting_window(caplog) -> None:
    """A ZED IMU that never delivers is reported as placeholder once the window has passed."""
    clock = _Clock()
    log = _BaseImuLog(period_s=1.0, waiting_s=5.0, clock=clock)
    q, w = np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3)
    with caplog.at_level(logging.INFO, logger="hal.server.jetson.hal_server"):
        for dt in range(7):  # one line a second, t = 0..6 s after the first expected tick
            clock.t = 100.0 + dt
            log.maybe_log(None, q, w, imu_expected=True)
    assert _sources(caplog) == ["source=waiting"] * 5 + ["source=placeholder"] * 2


def test_imu_that_stops_after_a_sample_is_placeholder_at_once(caplog) -> None:
    clock = _Clock()
    log = _BaseImuLog(period_s=1.0, waiting_s=5.0, clock=clock)
    s = _sample()
    with caplog.at_level(logging.INFO, logger="hal.server.jetson.hal_server"):
        log.maybe_log(None, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), imu_expected=True)
        clock.t += 0.02
        log.maybe_log(s, s.base_quat_w, s.base_ang_vel_b, imu_expected=True)  # not logged: throttled
        clock.t += 1.0
        log.maybe_log(None, np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), imu_expected=True)
    assert _sources(caplog) == ["source=waiting", "source=placeholder"]
