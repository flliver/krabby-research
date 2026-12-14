"""Board-side probe and the command-timeout rule check for the sim-twin tests (plan D2).

The rule (stated once in the v03merge plan; the sim, D9's e2e and the bench all use it):

* the sender ends without a closing zero frame (``--no-final-zero``, SIGKILL, or the link just
  stops), so the board's own timeout is the only thing that can stop the joint;
* the joint is moving during the 250 ms before the last nonzero SET_DUTY frame;
* the applied duty reaches 0 and CMD_TIMEOUT is set (TELEMETRY duty and STATUS both show it);
* the stop lands 250..270 ms after the last nonzero frame (sim; the bench uses 250..310 ms).

``BoardProbe`` wraps the real ``CanRobotCore`` and its bridge, so every number is the board's
own, in sim time, and nothing is inferred from the sender's intent: the SET_DUTY frames the
board actually received, the duty it applied after each tick, and the TELEMETRY / STATUS frames
it emitted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from firmware.stm import codec, ids

# Stop window, ms of sim time after the last nonzero SET_DUTY (D2: 25 x 10 ms timeout, + tolerance).
STOP_MIN_MS = 250
STOP_MAX_MS = 270
# TELEMETRY and STATUS go out every 50 ms.
REPORT_PERIOD_MS = 50
# The window above only holds for a physics step this small (N6 in the step-9 review).
MAX_DT_MS = 20


@dataclass(frozen=True)
class Tick:
    """State after one board tick (``t_ms`` is the tick's sim time, before the clock advanced)."""

    t_ms: int
    duties: tuple[float, ...]  # applied duty, every joint of the leg under test (motor order)
    all_zero: bool  # applied duty of all 18 joints is exactly 0
    others_max_abs: float  # largest |applied duty| of the other 17 joints
    pos: float  # position of the joint under test, rad


@dataclass(frozen=True)
class DutyArrival:
    """A SET_DUTY frame as the board received it (stamped with the tick that polled it)."""

    t_ms: int
    leg_values: tuple[float, float, float]  # the slice for the leg under test
    any_nonzero_anywhere: bool


@dataclass
class BoardProbe:
    """Attach to a ``CanRobotCore`` and record what leg ``leg_id`` receives, applies and sends."""

    core: Any
    read_pos: Callable[[], float]
    leg_id: int = 1
    motor_index: int = 0
    ticks: list[Tick] = field(default_factory=list)
    arrivals: list[DutyArrival] = field(default_factory=list)
    frames: list[tuple[int, int, bytes]] = field(default_factory=list)  # (t_ms, can_id, payload)
    _undo: list[Callable[[], None]] = field(default_factory=list, repr=False)

    def __enter__(self) -> BoardProbe:
        self.attach()
        return self

    def __exit__(self, *exc) -> None:
        self.detach()

    def attach(self) -> None:
        core = self.core
        bridge = core.bridge
        leg = core.legs[self.leg_id - 1]
        dt_ms = int(self._dt_ms())

        orig_inject = bridge.inject_rx

        def inject_rx(target, can_id, data):
            if target is leg and can_id == ids.set_duty_can_id():
                fields = codec.decode_frame(can_id, bytes(data))[1]
                row = tuple(float(fields[f"L{self.leg_id}_J{j}"]) for j in ids.JOINT_IDS)
                everything = any(abs(float(v)) > 0.0 for v in fields.values())
                self.arrivals.append(DutyArrival(core._sim_ms, row, everything))
            return orig_inject(target, can_id, data)

        orig_drain = bridge.drain_tx

        def drain_tx(target):
            frames = orig_drain(target)
            if target is leg:
                for can_id, payload in frames:
                    self.frames.append((core._sim_ms, can_id, bytes(payload)))
            return frames

        orig_apply = core._apply_duties

        def apply_duties():
            orig_apply()
            duties = tuple(float(bridge.get_duty(leg, m)) for m in range(3))
            every = [
                float(bridge.get_duty(core.legs[j.leg_id - 1], j.motor_index)) for j in core.joints
            ]
            others = [
                abs(float(bridge.get_duty(core.legs[j.leg_id - 1], j.motor_index)))
                for j in core.joints
                if (j.leg_id, j.motor_index) != (self.leg_id, self.motor_index)
            ]
            self.ticks.append(
                Tick(
                    t_ms=core._sim_ms - dt_ms,  # _apply_duties runs after the clock advanced
                    duties=duties,
                    all_zero=all(d == 0.0 for d in every),
                    others_max_abs=max(others, default=0.0),
                    pos=float(self.read_pos()),
                )
            )

        bridge.inject_rx = inject_rx
        bridge.drain_tx = drain_tx
        core._apply_duties = apply_duties
        self._undo = [
            lambda: delattr(bridge, "inject_rx"),
            lambda: delattr(bridge, "drain_tx"),
            lambda: delattr(core, "_apply_duties"),
        ]

    def detach(self) -> None:
        for undo in self._undo:
            try:
                undo()
            except AttributeError:
                pass
        self._undo = []

    def _dt_ms(self) -> int:
        from firmware.sim.isaac_scene import physics_step_ms

        return physics_step_ms(self.core.env)

    # -- decoded views -------------------------------------------------------------------
    def telemetry(self) -> list[tuple[int, dict]]:
        want = ids.telemetry_can_id(self.leg_id)
        return [(t, codec.decode_telemetry(self.leg_id, p)) for t, i, p in self.frames if i == want]

    def statuses(self) -> list[tuple[int, dict]]:
        want = ids.status_can_id(self.leg_id)
        return [(t, codec.decode_status(self.leg_id, p)) for t, i, p in self.frames if i == want]


@dataclass(frozen=True)
class TimeoutMeasurement:
    """What ``check_timeout_rule`` measured (all sim ms unless noted)."""

    t_first_nonzero: int
    t_last_nonzero: int
    t_stop: int
    stop_delay_ms: int  # t_stop - t_last_nonzero
    t_telemetry_zero: int  # first TELEMETRY with duty 0 at or after the stop
    t_status_timeout: int  # first STATUS with CMD_TIMEOUT at or after the stop
    moved_rad: float  # joint travel in the 250 ms before the last nonzero frame
    last_nonzero_value: float  # that frame's value for the joint under test
    stream_frames: int  # nonzero frames received
    dt_ms: int

    def summary(self) -> str:
        return (
            f"timeout rule: last nonzero SET_DUTY at t={self.t_last_nonzero} ms "
            f"(value {self.last_nonzero_value:+.3f}, {self.stream_frames} nonzero frames, first at "
            f"t={self.t_first_nonzero}); joint moved {self.moved_rad:+.4f} rad in the 250 ms before; "
            f"applied duty reached 0 at t={self.t_stop} ms = {self.stop_delay_ms} ms after the last "
            f"nonzero frame (window {STOP_MIN_MS}..{STOP_MAX_MS}); TELEMETRY duty 0 at "
            f"t={self.t_telemetry_zero}, STATUS CMD_TIMEOUT at t={self.t_status_timeout}; dt={self.dt_ms} ms"
        )


def check_timeout_rule(
    probe: BoardProbe,
    *,
    min_move_rad: float,
    expected_last_nonzero_ms: int | None = None,
) -> TimeoutMeasurement:
    """Assert the timeout rule on what ``probe`` recorded, and return the measurement.

    ``expected_last_nonzero_ms``: when the caller knows the sim time of the last nonzero command
    it sent or admitted (the WebRTC e2e), the board must have received its last nonzero frame at
    exactly that time.
    """
    m = probe.motor_index
    joint = m + 1
    dt_ms = int(probe._dt_ms())
    assert dt_ms <= MAX_DT_MS, f"physics step {dt_ms} ms: the 250..270 ms window needs dt <= {MAX_DT_MS}"

    # 0. Only the joint under test was ever driven (the other 17 stayed at 0 the whole time).
    assert probe.ticks, "no board ticks recorded"
    stray = max(tk.others_max_abs for tk in probe.ticks)
    assert stray == 0.0, f"another joint was driven (max |duty| {stray}): the command is not isolated"

    # 1. The last frame the board received was nonzero for this joint: no closing zero.
    assert probe.arrivals, "the board received no SET_DUTY at all"
    nonzero = [a for a in probe.arrivals if abs(a.leg_values[m]) > 0.0]
    assert nonzero, "no nonzero SET_DUTY for the joint under test reached the board"
    last = nonzero[-1]
    assert probe.arrivals[-1] is last, (
        "a SET_DUTY frame (a closing zero?) arrived after the last nonzero one: "
        f"{probe.arrivals[-1]} vs {last}"
    )
    assert abs(last.leg_values[m]) >= 0.1, f"last nonzero frame is too small to prove anything: {last}"
    t_last = last.t_ms
    if expected_last_nonzero_ms is not None:
        assert t_last == expected_last_nonzero_ms, (
            f"board's last nonzero SET_DUTY at {t_last} ms, sender's at {expected_last_nonzero_ms} ms"
        )
    t_first = nonzero[0].t_ms
    assert t_last - t_first >= STOP_MIN_MS, (
        f"the stream ran only {t_last - t_first} ms: too short to show the joint moving"
    )

    # 2. The joint was really moving during the 250 ms before the last nonzero frame.
    def tick_at_or_before(t: int) -> Tick:
        candidates = [tk for tk in probe.ticks if tk.t_ms <= t]
        assert candidates, f"no tick recorded at or before t={t} ms"
        return candidates[-1]

    window = [tk for tk in probe.ticks if t_last - STOP_MIN_MS <= tk.t_ms <= t_last]
    assert window, "no ticks recorded in the 250 ms before the last nonzero frame"
    assert all(abs(tk.duties[m]) > 0.0 for tk in window), "applied duty was 0 inside the 250 ms before"
    moved = tick_at_or_before(t_last).pos - tick_at_or_before(t_last - STOP_MIN_MS).pos
    assert abs(moved) >= min_move_rad, (
        f"joint moved only {moved:+.4f} rad in the 250 ms before the last nonzero frame "
        f"(need >= {min_move_rad}): the timeout test would be vacuous"
    )

    # 3. The applied duty reaches 0 within the window and stays there.
    after = [tk for tk in probe.ticks if tk.t_ms > t_last]
    stops = [tk for tk in after if tk.all_zero]
    assert stops, "applied duty never reached 0 after the last nonzero frame"
    t_stop = stops[0].t_ms
    delay = t_stop - t_last
    assert STOP_MIN_MS <= delay <= STOP_MAX_MS, (
        f"applied duty reached 0 {delay} ms after the last nonzero frame, window "
        f"{STOP_MIN_MS}..{STOP_MAX_MS} ms"
    )
    driven = [tk for tk in after if tk.t_ms < t_stop]
    assert driven and all(abs(tk.duties[m]) > 0.0 for tk in driven), (
        "the joint's applied duty dropped to 0 before the timeout"
    )
    assert all(tk.all_zero for tk in after if tk.t_ms >= t_stop), "applied duty came back without a SET_DUTY"
    assert probe.ticks[-1].t_ms >= t_stop + REPORT_PERIOD_MS + dt_ms, (
        "the run ended too soon after the stop to see TELEMETRY and STATUS report it"
    )

    # 4. TELEMETRY duty shows the stream and then the stop.
    key = f"J{joint}_DUTY"
    telem = probe.telemetry()
    assert any(abs(f[key]) > 0.0 for t, f in telem if t <= t_last), "no TELEMETRY ever showed the duty"
    before_stop = [(t, f) for t, f in telem if t < t_stop]
    assert before_stop and abs(before_stop[-1][1][key]) > 0.0, (
        f"TELEMETRY showed duty 0 before the timeout: {before_stop[-1:]}"
    )
    zero_after = [(t, f) for t, f in telem if t >= t_stop and f[key] == 0.0]
    assert zero_after, "TELEMETRY never reported duty 0 after the timeout"
    t_tel = zero_after[0][0]
    assert t_tel - t_stop <= REPORT_PERIOD_MS + dt_ms, f"TELEMETRY duty 0 came {t_tel - t_stop} ms late"
    assert all(f[key] == 0.0 for t, f in telem if t >= t_tel), "TELEMETRY duty came back without a SET_DUTY"

    # 5. STATUS shows CMD_TIMEOUT only from the stop on, and keeps showing it.
    status = probe.statuses()
    # (A board that has had no SET_DUTY yet may report CMD_TIMEOUT; judge from the first frame on.)
    during = [(t, f) for t, f in status if t_first < t < t_stop]
    assert during, "no STATUS during the stream"
    assert all(f["CMD_TIMEOUT"] == 0 for t, f in during), "STATUS reported CMD_TIMEOUT before the stop"
    flagged = [(t, f) for t, f in status if t >= t_stop and f["CMD_TIMEOUT"] == 1]
    assert flagged, "STATUS never reported CMD_TIMEOUT after the stop"
    t_status = flagged[0][0]
    assert t_status - t_stop <= REPORT_PERIOD_MS + dt_ms, f"STATUS CMD_TIMEOUT came {t_status - t_stop} ms late"
    assert all(f["CMD_TIMEOUT"] == 1 for t, f in status if t >= t_status), (
        "CMD_TIMEOUT cleared without a SET_DUTY"
    )

    return TimeoutMeasurement(
        t_first_nonzero=t_first,
        t_last_nonzero=t_last,
        t_stop=t_stop,
        stop_delay_ms=delay,
        t_telemetry_zero=t_tel,
        t_status_timeout=t_status,
        moved_rad=moved,
        last_nonzero_value=last.leg_values[m],
        stream_frames=len(nonzero),
        dt_ms=dt_ms,
    )
