"""Jetson control loop: one zero command after IDLE_ZERO_S with no new joint command."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[5]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from hal.server.jetson import runtime  # noqa: E402


class _FakeHal:
    """Feeds commands on a wall-clock script and records apply/stop times."""

    def __init__(self, command_windows: list[tuple[float, float]]) -> None:
        self._windows = command_windows
        self.t0 = time.monotonic()
        self.applied: list[float] = []
        self.stops: list[float] = []

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def set_observation(self) -> None:
        pass

    def get_joint_command(self, timeout_ms: int = 0):
        t = self.elapsed()
        return object() if any(a <= t < b for a, b in self._windows) else None

    def apply_command(self, _command) -> None:
        self.applied.append(self.elapsed())

    def stop_actuators(self) -> None:
        self.stops.append(self.elapsed())


def _run(hal: _FakeHal, until_s: float) -> None:
    runtime.run_control_loop(hal, lambda: hal.elapsed() < until_s)


def test_idle_sends_one_zero_after_the_timeout_and_resumes_on_the_next_command() -> None:
    hal = _FakeHal([(0.0, 0.05), (0.40, 0.42)])
    _run(hal, 0.80)

    assert hal.applied, "the scripted commands must reach apply_command"
    assert len(hal.stops) == 2, f"one zero per idle period, got {hal.stops}"
    last_cmd_1 = max(t for t in hal.applied if t < 0.3)
    last_cmd_2 = max(hal.applied)
    gap_1 = hal.stops[0] - last_cmd_1
    gap_2 = hal.stops[1] - last_cmd_2
    # A zero after more than IDLE_ZERO_S, within a few 10 ms loop ticks of it.
    for gap in (gap_1, gap_2):
        assert runtime.IDLE_ZERO_S <= gap <= runtime.IDLE_ZERO_S + 0.06, (gap, hal.stops)
    assert hal.stops[0] < 0.40 < hal.stops[1]


def test_fleet_channel_jitter_gap_does_not_trigger_a_zero() -> None:
    # Bench re-check 2026-12-13: the fleet data channel leaves up to ~140 ms between
    # commands mid-drive. A 150 ms gap must not cut the drive.
    hal = _FakeHal([(0.0, 0.05), (0.20, 0.25)])
    _run(hal, 0.40)
    assert hal.stops == [], hal.stops


def test_no_zero_before_the_first_command() -> None:
    hal = _FakeHal([])
    _run(hal, 0.25)
    assert hal.stops == []
    assert hal.applied == []


def test_steady_commands_never_trigger_a_zero() -> None:
    hal = _FakeHal([(0.0, 10.0)])
    _run(hal, 0.30)
    assert hal.stops == []
    assert len(hal.applied) > 10


def test_idle_zero_constant_is_below_the_board_timeout() -> None:
    # The HAL zero has to land before the board's 250 ms command timeout would.
    assert 0.0 < runtime.IDLE_ZERO_S < 0.25
    assert runtime.DEFAULT_STM_MAX_DUTY == pytest.approx(0.3)
