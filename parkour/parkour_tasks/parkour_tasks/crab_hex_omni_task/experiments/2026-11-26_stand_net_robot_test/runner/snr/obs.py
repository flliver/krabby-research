"""The 1149-wide observation row in the env's own layout (observations.py:285-334), built from telemetry.

Order per net step, as the env does it:
  1. the 89-wide frame from the robot's state now (joints, IMU) + the previous step's executed stand action;
  2. the row = frame | heights (108) | priv_explicit (9) | priv_latent (53) | history (10 x 89, oldest first,
     the frames BEFORE this step, raw/unmasked) -- on the first step the history is the current frame x 10;
  3. the frame is pushed into the history (the env zeroes the steering columns 6-7 before the push; they are 0 here);
  4. the heights refresh every 5 steps (the env's ``common_step_counter % 5 == 0``), from the height the body is
     commanded to (the limiter state before this step).

``sh_core.stand_net_input`` then writes the estimate, the stand mask (65-82 -> 0, 83-88 -> -0.5 in the frame and
in every history frame) and column 15 of the current frame; none of that is re-implemented here.

Synthesised inputs (PLAN A1 "Observation", AUDIT premises): flat floor, standing still. Every pinned value is a
:class:`Pins` field so A2's sweep can move it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from . import layout as L

#: priv_latent columns 211..258 (stiffness / damping ratios): constant on every row of the smoke capture
PRIV_TAIL = ([-1.0, 0.0] * 6 + [0.0] * 12 + [-1.0] * 12 + [0.0] * 12)
assert len(PRIV_TAIL) == 48


@dataclass(frozen=True)
class Pins:
    """The synthesised inputs. Defaults are the training values the audit pinned (A2 gate)."""
    height_offset: float = -0.3          # every height = h - 0.3 (+ this extra, for the sweep: height_bias)
    height_bias: float = 0.0
    lin_vel: tuple = (0.0, 0.0)          # body velocity (x2 in the frame, x2 in priv_explicit)
    lin_vel_z: float = 0.0
    mass_kg: float = 88.5                # the body alone (training 87.5-89.5); never the 159 kg plant
    com: tuple = (0.0, 0.0, 0.0)
    friction: float = 1.0                # col 210: inside the estimator's write [207, 216) -> no effect
    tile_flags: tuple = (0.0, 1.0)       # (not-flat, flat): a flat floor; training rows carry both (52 / 48 %)
    commands: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # cols 5-10: yaw-rate cmd, facing x2, command x3
    hist_col15: float = 0.0              # history frames' column 15 (the env's raw value: 0 on every capture row)
    proxy: float = -0.5                  # cols 83-88 raw (masked to -0.5 everywhere anyway)
    joint_vel: str = "zero"              # "zero" or "fd" (finite differences of the observed angles)
    last_action_cams: str = "net"        # "net" (clamp(mu_cam, +-1), what the env applied) or "zero"
    action_delay: int = 0                # 0: last action = the previous step's command; 1: the one before
    yaw_cam_pos: float = 0.0             # cams and hip-yaws: exactly 0 (homed default)
    priv_tail: tuple = tuple(PRIV_TAIL)

    def with_(self, **kw) -> "Pins":
        return replace(self, **kw)


@dataclass
class ImuSample:
    gyro: tuple          # rad/s, body x, y, z (mount axes unchecked: AUDIT 11)
    roll: float
    pitch: float


@dataclass
class JointState:
    """Firmware-frame positions: hip counts from the curl switch, knee c from the curl stop (both float)."""
    hip_counts: list
    knee_c: list


class ObsBuilder:
    def __init__(self, kin, pins: Pins | None = None, *, period_s: float):
        import numpy as np  # noqa: PLC0415

        self.np = np
        self.kin = kin
        self.pins = pins or Pins()
        self.period_s = float(period_s)
        self.reset()

    def reset(self) -> None:
        np = self.np
        self.history = None               # (10, 89) float32, oldest first
        self.step_count = 0
        self.heights_value = None
        self.prev_angles = None
        self.actions = []                 # executed stand actions, newest last (18,)

    # ------------------------------------------------------------------ pieces
    def joint_columns(self, js: JointState):
        hips, knees = self.kin.joint_obs(js.hip_counts, js.knee_c)
        return hips, knees

    def last_action(self):
        np = self.np
        k = 1 + int(self.pins.action_delay)
        if len(self.actions) >= k:
            a = np.array(self.actions[-k], dtype=np.float32)
        elif self.actions:
            a = np.array(self.actions[0], dtype=np.float32)
        else:
            a = None
        return a

    def note_action(self, a_stand18, mu18=None) -> None:
        """Record this step's executed stand action for the next step's last-action columns."""
        np = self.np
        a = np.array(a_stand18, dtype=np.float32).reshape(18).copy()
        if self.pins.last_action_cams == "zero":
            a[:6] = 0.0
        self.actions.append(a)
        del self.actions[:-4]

    def frame(self, js: JointState, imu: ImuSample | None, *, initial_action=None, joint_vel_override=None):
        np = self.np
        p = self.pins
        f = np.zeros(L.OBS_BUF, dtype=np.float32)
        if imu is not None:
            f[0:3] = np.asarray(imu.gyro, dtype=np.float32) * 0.25
            f[3] = imu.roll
            f[4] = imu.pitch
        f[5:11] = np.asarray(p.commands, dtype=np.float32)
        f[11:13] = np.asarray(p.tile_flags, dtype=np.float32)
        f[13:15] = np.asarray(p.lin_vel, dtype=np.float32) * 2.0
        f[15] = 0.0
        f[16] = 0.0
        for c in L.HIP_YAW_POS + L.CAM_POS:
            f[c] = p.yaw_cam_pos
        hips, knees = self.joint_columns(js)
        f[list(L.HIP_POS)] = hips
        f[list(L.KNEE_POS)] = knees
        angles = np.array(hips + knees, dtype=np.float64)
        if joint_vel_override is not None:
            f[L.JOINT_VEL0:L.JOINT_VEL0 + 24] = np.asarray(joint_vel_override, dtype=np.float32)
        elif p.joint_vel == "fd" and self.prev_angles is not None:
            vel = (angles - self.prev_angles) / self.period_s
            f[[c + 24 for c in L.HIP_POS]] = vel[:6] * 0.05
            f[[c + 24 for c in L.KNEE_POS]] = vel[6:] * 0.05
        elif p.joint_vel not in ("zero", "fd"):
            raise ValueError(f"joint_vel {p.joint_vel!r}")
        self.prev_angles = angles
        a = self.last_action()
        if a is None:
            a = np.zeros(18, dtype=np.float32) if initial_action is None else np.asarray(initial_action, np.float32)
        f[L.LAST_ACTION0:L.LAST_ACTION0 + 18] = a
        f[L.PROXY0:L.PROXY0 + 6] = p.proxy
        return f

    def priv(self):
        np = self.np
        p = self.pins
        pe = np.zeros(9, dtype=np.float32)
        pe[0:2] = np.asarray(p.lin_vel, dtype=np.float32) * 2.0
        pe[2] = p.lin_vel_z * 2.0
        pl = np.zeros(53, dtype=np.float32)
        pl[0] = p.mass_kg
        pl[1:4] = np.asarray(p.com, dtype=np.float32)
        pl[4] = p.friction
        pl[5:] = np.asarray(p.priv_tail, dtype=np.float32)
        return pe, pl

    def heights(self, h_body: float):
        np = self.np
        if self.heights_value is None or self.step_count % 5 == 0:
            v = float(h_body) + self.pins.height_offset + self.pins.height_bias
            self.heights_value = float(np.clip(v, -1.0, 1.0))
        return np.full(L.N_HEIGHTS, self.heights_value, dtype=np.float32)

    # ------------------------------------------------------------------ one step
    def build(self, js: JointState, imu: ImuSample | None, h_body: float, **frame_kw):
        """The (1149,) float32 row for this step; advances the history and the step counter."""
        np = self.np
        f = self.frame(js, imu, **frame_kw)
        if self.history is None:
            self.history = np.repeat(f[None, :], L.N_HIST, axis=0)
            self.history[:, 15] = self.pins.hist_col15
        hts = self.heights(h_body)
        pe, pl = self.priv()
        row = np.concatenate([f, hts, pe, pl, self.history.reshape(-1)]).astype(np.float32)
        assert row.shape == (L.NUM_OBS,)
        pushed = f.copy()
        pushed[6:8] = 0.0                      # ZERO_STEERING_HISTORY
        pushed[15] = self.pins.hist_col15
        self.history = np.concatenate([self.history[1:], pushed[None, :]], axis=0)
        self.step_count += 1
        return row
