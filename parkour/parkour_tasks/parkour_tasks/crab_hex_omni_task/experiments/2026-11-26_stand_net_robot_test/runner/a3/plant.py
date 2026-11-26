"""A3's 18-joint kinematic plant for the three-board host sim (libkrabby_host at 0b2ccfe4).

Per joint: a travel in edges from the retracted end (hip curl switch at 0, knee curl stop at the extended end S),
moved by the drive PWM through a simple speed model -- no motion from rest below ``breakaway_pwm`` (60-80 on the
robot), then ``speed_per_pwm x |PWM|`` edges/s while |PWM| >= 20 (the firmware's EN threshold). Raw hall counts
follow the firmware's sign (retract counts up, extend counts down) with a nonzero offset per joint, so every home
is nonzero (the counts are written read-modify-write, as ``pot_autocal_plant.add_hall_edges`` does, so a firmware
``hallHwInit`` that zeroes a board's counter stays in force; the offset is added once, after setup). Any joint can be blocked (no motion while driven: the IS reads the stall level), slowed or reversed
(the wrong-way rehearsal), or set to a count (the oracle read-back). The knee strokes S are the plant's.

The current-sense pin follows ``firmware/sim/pot_autocal_plant.calibration_is_adc`` (the levels the firmware's
calibration end detector was built on), so a full ``C`` and ``C SEEK`` run on this plant.

HOST-SIM LIMITATION (not the robot's): the sim keeps ONE digital / PWM pin record shared by the three boards, so a
joint's EN pin can be overwritten by the same slot on another board. The plant reads each actuator's PWM with
``three_board_actuator_command_pwm`` (the actuator's own ``currentPwm``, gated on that shared EN pin) and, when the
shared EN pin reads LOW, falls back to the PWM the actuator's own telemetry reported last (at most one 50 ms frame
old). The telemetry EN fields are shared-pin values for the same reason.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from firmware.sim.pot_autocal_plant import calibration_is_adc, hall_b_level
from firmware.sim.simulated_robot_config import BOARD_ID_BY_ROLE, _SLOTS_BY_ROLE

HIP_STROKE = 1069
DRIVE_MIN_PWM = 20
TELEMETRY_FALLBACK_S = 0.06


@dataclass
class Joint:
    name: str
    board: int
    slot: int
    pin_pot: int
    pin_is: int
    pin_en: int
    kind: str                      # HY / HL / KL
    stroke: float
    pos: float                     # edges from the retracted end
    offset: int                    # added to the board counter once, after setup (a nonzero home)
    moving: bool = False
    blocked: bool = False
    reversed: bool = False
    speed_factor: float = 1.0
    cur: int = 0
    counted: int | None = None
    driven_pwm: int = 0
    idle_ticks: int = 0


class Plant18:
    def __init__(self, bridge, strokes: dict, *, speed_per_pwm: float = 2 * 82.0 / 150.0, breakaway_pwm: int = 70,
                 seed: int = 7, start_frac: float = 0.35):
        self.b = bridge
        self.speed_per_pwm = float(speed_per_pwm)
        self.breakaway_pwm = int(breakaway_pwm)
        rng = random.Random(seed)
        self.joints: dict[str, Joint] = {}
        for role, slots in _SLOTS_BY_ROLE.items():
            for s in slots:
                n = s.firmware_actuator_id
                kind = n[2:]
                stroke = HIP_STROKE if kind == "HL" else float(strokes.get(n, 785))
                self.joints[n] = Joint(n, BOARD_ID_BY_ROLE[role], s.slot_index, s.pin_pot, s.pin_is, s.pin_en, kind,
                                       stroke, stroke * (start_frac + 0.1 * rng.random()), rng.randint(-4000, 4000))
        self.telemetry_pwm: dict[str, tuple[float, int]] = {}
        self.sim_ms = 0
        self.fallbacks = 0

    # ---------------------------------------------------------------- inputs to the firmware
    def raw(self, j: Joint) -> int:
        return self.b.board_hall_edge_count(j.board, j.slot)

    def apply_offsets(self) -> None:
        """Once, after the firmware's setup: every board counter starts at the joint's nonzero offset."""
        for j in self.joints.values():
            self.b.board_set_hall_edge_count(j.board, j.slot, self.raw(j) + j.offset)

    def write_counts(self) -> None:
        """Signed edges for the travel change since the last write (extend counts down), read-modify-write."""
        for j in self.joints.values():
            e = int(round(j.pos))
            if j.counted is None:
                j.counted = e
                continue
            d = e - j.counted
            if d:
                self.b.board_set_hall_edge_count(j.board, j.slot, self.raw(j) - d)
                j.counted = e

    def sync_inputs(self) -> None:
        for j in self.joints.values():
            self.b.set_board_analog_read(j.board, j.pin_pot, hall_b_level(self.raw(j)))
            self.b.set_board_analog_read(j.board, j.pin_is, j.cur)

    # ---------------------------------------------------------------- telemetry tap (the fallback PWM)
    def note_telemetry_line(self, line: str, now: float) -> None:
        role, sep, rest = line.partition(";")
        if not sep or role.strip() not in ("FRONT", "LEFT", "RIGHT"):
            return
        for seg in rest.split(";"):
            t = seg.split()
            if len(t) in (9, 10) and t[0] in self.joints:
                try:
                    self.telemetry_pwm[t[0]] = (now, int(t[7]) - int(t[6]))
                except ValueError:
                    pass

    def drive(self, j: Joint, now: float) -> int:
        cmd = self.b.three_board_actuator_command_pwm(j.name)
        if cmd == 0 and self.b.pin_digital(j.pin_en) == 0:
            t_pwm = self.telemetry_pwm.get(j.name)
            if t_pwm is not None and now - t_pwm[0] <= TELEMETRY_FALLBACK_S and abs(t_pwm[1]) >= DRIVE_MIN_PWM:
                cmd = t_pwm[1]
                self.fallbacks += 1
        return cmd if abs(cmd) >= DRIVE_MIN_PWM else 0

    # ---------------------------------------------------------------- one 10 ms step
    def advance(self, dt: float, now: float) -> None:
        self.sim_ms += int(round(dt * 1000))
        for j in self.joints.values():
            cmd = self.drive(j, now)
            j.driven_pwm = cmd
            old = j.pos
            if cmd == 0:
                # a joint counts as stopped (and needs the breakaway again) after 30 ms undriven: one missed
                # drive read (the shared-pin fallback) must not strand a moving joint below the breakaway
                j.idle_ticks += 1
                if j.idle_ticks >= 3:
                    j.moving = False
            elif not j.blocked and (j.moving or abs(cmd) >= self.breakaway_pwm):
                j.idle_ticks = 0
                v = self.speed_per_pwm * j.speed_factor * cmd * (-1.0 if j.reversed else 1.0)
                j.pos = min(j.stroke, max(0.0, old + v * dt))
                j.moving = j.pos != old
            else:
                j.idle_ticks = 0
            j.cur = calibration_is_adc(cmd, old / j.stroke, j.pos / j.stroke, extend_switch=(j.kind == "HL"))
        self.write_counts()

    # ---------------------------------------------------------------- rehearsal controls
    def frame_counts(self, name: str) -> float:
        """Hip counts from the curl switch / knee c from the curl stop (the firmware's frame)."""
        j = self.joints[name]
        return j.pos if j.kind == "HL" else j.stroke - j.pos

    def set_frame_counts(self, name: str, counts: float) -> None:
        j = self.joints[name]
        j.pos = float(counts) if j.kind == "HL" else j.stroke - float(counts)
        j.moving = False

    def strokes(self) -> dict:
        return {n: j.stroke for n, j in self.joints.items() if j.kind == "KL"}
