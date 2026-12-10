#!/usr/bin/env python3
"""sn3 step 5: the RUNNER'S OBSERVATION BUILDER (IO-MAP section 1, every row), two independent implementations.

* :class:`TorchRunnerObs` -- batched over N sim envs, fed per-board telemetry FRAMES built from the sim state (the
  same frames the robot's boards send: hall counts as out, IS / PWM / EN from sn3_is, the FRONT IMU in the firmware
  frame); the trainer and the evals call it every 50-Hz net tick.
* :class:`LineRunner` -- numpy only, fed fw3 TELEMETRY LINES (README 5.1 format, the text the laptop's runner parses);
  the golden sequences are built by it from lines the sim wrote (:func:`frame_lines`), and the trainer asserts it
  agrees with the torch builder on every golden tick.

The row (ENV layout, before the ONNX's own mask and estimator write; IO-MAP section 1):

====== =================================================================================================
E      value
====== =================================================================================================
0-2    0.25 x body angular velocity in the SIM frame = [-0.25 gx, -0.25 gy, +0.25 gz] of the FRONT IMU (fw frame)
3-4    [-roll_fw, -pitch_fw] rad, roll_fw = atan2(ay, az), pitch_fw = atan2(-ax, hypot(ay, az)) of the FRONT IMU
5-10   0
11-12  TILE_FLAGS (0, 1)
13-14  0
15     (h_lim - H0) / 0.4 (current row only; history frames hold 0)
16     0
17-28  BODYHIP_CAM_HOME (the Body_Hip / CamShaft pairs as the sim reads them at cam home; constants)
29-40  hips FL FR ML MR RL RR, knees FL..RR: hw1124 angle(out) - default, right knees negated (sn3_wrapper.CountMaps)
       out = OUT_SIGN x (count - home), OUT_SIGN hip -1, knee +1; knees via k = out + 785 - S[leg]
41-52  0
53-64  0.05 x (angle(newest) - angle(previous frame of that board)) / (max(1, round(gap / 0.051)) x 0.051),
       gap = the two frames' receive-time difference; 0 until the board has two frames
65-74  the previous tick's a_stand, action cols 0-9 (cams 0 -> E 65-70 = 0; E 71-74 the FL FR ML MR hip entries);
       0 on tick 0
75-82  0
83-88  the shared current-sense function's leg values (sn3_cs; E 83 + leg = max(g_h c_h, g_k c_k) - 0.5), held
89-196 clip(h_lim - 0.3, -1, 1), every tick
197-205 0
206    100.0
207-258 0
259-1148 10 history frames of E 0-88 (col 15 = 0), oldest first, the buffer BEFORE this tick's push; tick 0 sees
       zeros; ticks 0 and 1 then fill all 10 frames with their own frame; from tick 2 a normal push
====== =================================================================================================

Frames arrive per board (FRONT = FL, FR + IMU; LEFT = RL, ML; RIGHT = RR, MR) at ~19.5 Hz; a tick uses the newest
frame with t_rx <= the tick's t.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NUM_OBS, FRAME, N_HIST, HIST0 = 1149, 89, 10, 259
H0, HEIGHT_SCALE = 0.9134, 0.4
TILE_FLAGS = (0.0, 1.0)
MASS_COL_VALUE = 100.0
FRAME_PERIOD_S = 0.051
#: sim joint order (sn3_wrapper.JOINTS): hips FL FR ML MR RL RR, then knees
JOINTS = ("FLHL", "FRHL", "MLHL", "MRHL", "RLHL", "RRHL", "FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL")
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
BOARDS = ("FRONT", "LEFT", "RIGHT")
BOARD_LEGS = {"FRONT": ("FL", "FR"), "LEFT": ("RL", "ML"), "RIGHT": ("RR", "MR")}     # slot order on the line
BOARD_OF_LEG = {"FL": 0, "FR": 0, "ML": 1, "RL": 1, "MR": 2, "RR": 2}
OUT_SIGN = {"HL": -1, "KL": +1}
#: E 17-28 at cam home: set from the sim (sn3_train --probe-home); None until measured
BODYHIP_CAM_HOME = None


def joint_board(j: str) -> int:
    return BOARD_OF_LEG[j[:2]]


# ============================================================================================== torch
class TorchRunnerObs:
    """Batched builder. ``reset(ids)``; ``frames(fired_b, t_rx, out_q, imu_fw)`` latches the boards that fired;
    ``build(h_lim, cs_legs, last_a)`` -> (N, 1149) and pushes the history."""

    def __init__(self, n, device, maps, home17_28):
        import torch  # noqa: PLC0415

        self.t = torch
        self.n, self.dev, self.maps = n, device, maps
        self.home = torch.as_tensor(home17_28, dtype=torch.float32, device=device).reshape(12)
        self.jb = torch.tensor([joint_board(j) for j in JOINTS], device=device)
        self.out = torch.zeros((n, 12), device=device)
        self.prev = torch.zeros((n, 12), device=device)
        self.t_rx = torch.full((n, 3), float("nan"), device=device)
        self.t_prev = torch.full((n, 3), float("nan"), device=device)
        self.imu = torch.zeros((n, 6), device=device)
        self.hist = torch.zeros((n, N_HIST, FRAME), device=device)
        self.k = torch.zeros(n, dtype=torch.long, device=device)

    def reset(self, ids):
        t = self.t
        ids = t.as_tensor(ids, device=self.dev).long()
        self.out[ids] = 0.0
        self.prev[ids] = 0.0
        self.t_rx[ids] = float("nan")
        self.t_prev[ids] = float("nan")
        self.imu[ids] = 0.0
        self.hist[ids] = 0.0
        self.k[ids] = 0

    def frames(self, fired_b, t_rx, out_q, imu_fw):
        """fired_b (N, 3) bool; t_rx (N,) frame receive time; out_q (N, 12) integer out counts; imu_fw (N, 6)
        quantised [ax ay az gx gy gz] firmware frame."""
        t = self.t
        fj = fired_b[:, self.jb]
        self.prev = t.where(fj, self.out, self.prev)
        self.out = t.where(fj, out_q, self.out)
        self.t_prev = t.where(fired_b, self.t_rx, self.t_prev)
        self.t_rx = t.where(fired_b, t_rx[:, None].expand(-1, 3), self.t_rx)
        self.imu = t.where(fired_b[:, :1], imu_fw, self.imu)

    def head(self, h_lim, cs_legs, last_a):
        t = self.t
        n = self.n
        h = t.zeros((n, FRAME), device=self.dev)
        ax, ay, az, gx, gy, gz = self.imu.unbind(-1)
        h[:, 0] = -0.25 * gx
        h[:, 1] = -0.25 * gy
        h[:, 2] = 0.25 * gz
        h[:, 3] = -t.atan2(ay, az)
        h[:, 4] = -t.atan2(-ax, t.sqrt(ay * ay + az * az))
        h[:, 11] = TILE_FLAGS[0]
        h[:, 12] = TILE_FLAGS[1]
        h[:, 17:29] = self.home
        ang = self.maps.out_to_obs(self.out)
        h[:, 29:41] = ang
        gap = (self.t_rx - self.t_prev)[:, self.jb]                                  # (N, 12)
        per = t.clamp(t.round(gap / FRAME_PERIOD_S), min=1.0) * FRAME_PERIOD_S
        v = (ang - self.maps.out_to_obs(self.prev)) / per * 0.05
        h[:, 53:65] = t.nan_to_num(v, nan=0.0)
        h[:, 65:75] = last_a[:, :10]
        h[:, 83:89] = cs_legs
        return h

    def build(self, h_lim, cs_legs, last_a):
        t = self.t
        n = self.n
        hd = self.head(h_lim, cs_legs, last_a)
        row = t.zeros((n, NUM_OBS), device=self.dev)
        row[:, :FRAME] = hd
        row[:, 15] = (h_lim - H0) / HEIGHT_SCALE
        row[:, 89:197] = (h_lim - 0.3).clamp(-1.0, 1.0)[:, None]
        row[:, 206] = MASS_COL_VALUE
        row[:, HIST0:] = self.hist.reshape(n, -1)
        # push: ticks 0 and 1 refill all 10 frames, then shift
        refill = self.k <= 1
        shifted = t.cat([self.hist[:, 1:], hd[:, None, :]], dim=1)
        self.hist = t.where(refill[:, None, None], hd[:, None, :].expand(-1, N_HIST, -1), shifted)
        self.k = self.k + 1
        return row


def imu_fw_from_sim(torch, quat_wxyz, ang_vel_b, bias_rp_rad, g_scale, gyro_bias, gen, noise=True):
    """The FRONT IMU in the FIRMWARE frame from the sim body state, quantised as fw3 prints it (accel 0.001 m/s^2,
    gyro 1e-4 rad/s): specific force = R^T (0, 0, 9.81) x g_scale tilted by the mount bias (roll, pitch), the
    sim -> fw rotation (x, y) -> (-x, -y), noise 0.012 m/s^2 / 7e-4 rad/s, gyro bias added."""
    from isaaclab.utils.math import quat_apply_inverse  # noqa: PLC0415

    n = quat_wxyz.shape[0]
    up = torch.tensor([0.0, 0.0, 9.81], device=quat_wxyz.device).expand(n, 3)
    f_b = quat_apply_inverse(quat_wxyz, up) * g_scale[:, None]
    # mount bias: small rotation about body x (roll) then y (pitch)
    br, bp = bias_rp_rad[:, 0], bias_rp_rad[:, 1]
    cr, sr, cp, sp = torch.cos(br), torch.sin(br), torch.cos(bp), torch.sin(bp)
    x, y, z = f_b.unbind(-1)
    y2, z2 = cr * y - sr * z, sr * y + cr * z
    x3, z3 = cp * x + sp * z2, -sp * x + cp * z2
    acc_sim = torch.stack([x3, y2, z3], dim=-1)
    acc = acc_sim * torch.tensor([-1.0, -1.0, 1.0], device=quat_wxyz.device)
    gyr = ang_vel_b * torch.tensor([-1.0, -1.0, 1.0], device=quat_wxyz.device) + gyro_bias
    if noise:
        acc = acc + 0.012 * torch.randn(acc.shape, device=acc.device, generator=gen)
        gyr = gyr + 7e-4 * torch.randn(gyr.shape, device=gyr.device, generator=gen)
    acc = torch.round(acc * 1000.0) / 1000.0
    gyr = torch.round(gyr * 10000.0) / 10000.0
    return torch.cat([acc, gyr], dim=-1)


# ============================================================================================== lines
def _seg(name, pos, is_, en, pwm_fw, count):
    pl = max(-int(pwm_fw), 0)
    pr = max(int(pwm_fw), 0)
    p = "nan" if pos is None else f"{pos:.3f}"
    return f"{name} {p} 0.000 {int(is_)} {int(en)} {int(en)} {pl} {pr} {int(count)} 1"


def frame_lines(board: str, out12: dict, is12: dict, pwm12: dict, en12: dict, homes: dict, imu=None,
                yaw_counts=None) -> str:
    """One fw3 telemetry line for ``board`` from per-joint values (dicts by joint name). count = home + OUT_SIGN x out.
    """
    segs = []
    for leg in BOARD_LEGS[board]:
        yc = 0 if yaw_counts is None else int(yaw_counts.get(leg, 0))
        segs.append(_seg(f"{leg}HY", None, 0, 0, 0, yc))
        for jt in ("HL", "KL"):
            j = leg + jt
            out = int(round(out12[j]))
            count = int(homes[j]) + OUT_SIGN[jt] * out
            pos = min(max(out / 1069.0, 0.0), 1.0)
            segs.append(_seg(j, pos, is12[j], en12[j], pwm12[j], count))
    role = {"FRONT": "FRONT;", "LEFT": "LEFT ;", "RIGHT": "RIGHT;"}[board]
    s = role + ";".join(segs)
    if board == "FRONT":
        ax, ay, az, gx, gy, gz = imu
        s += f";IMU {ax:.3f} {ay:.3f} {az:.3f} {gx:.4f} {gy:.4f} {gz:.4f} 30.0 1;BATT nan nan nan nan nan nan 1 0 0 0"
    return s


def parse_line(line: str):
    """-> (board, {joint: (count, is, enL, pwmL, pwmR)}, imu or None). Strict: the board's six joints in slot order."""
    role = line[:6]
    board = {"FRONT;": "FRONT", "LEFT ;": "LEFT", "RIGHT;": "RIGHT"}[role]
    parts = line[6:].split(";")
    want = []
    for leg in BOARD_LEGS[board]:
        want += [f"{leg}HY", f"{leg}HL", f"{leg}KL"]
    joints = {}
    for i, name in enumerate(want):
        f = parts[i].split(" ")
        if len(f) != 10 or f[0] != name:
            raise ValueError(f"bad segment {parts[i]!r}")
        joints[name] = (int(f[8]), float(f[3]), int(f[4]), int(f[6]), int(f[7]))
    imu = None
    if board == "FRONT":
        f = parts[6].split(" ")
        if f[0] != "IMU" or len(f) != 9:
            raise ValueError("bad IMU segment")
        imu = tuple(float(x) for x in f[1:7])
    return board, joints, imu


class LineRunner:
    """numpy reference: lines in, 1149 rows out (the laptop runner's job, written independently of the torch
    builder). ``maps`` = a numpy angle map ``obs_angle(joint, out) -> float`` (left convention for knees is applied
    inside: right knees negated); ``cs`` = an sn3_cs.CurrentSense with its seeds set."""

    def __init__(self, maps_np, cs, homes: dict, home17_28):
        self.m = maps_np
        self.cs = cs
        self.homes = dict(homes)
        self.home = np.asarray(home17_28, dtype=np.float64).reshape(12)
        self.reset()

    def reset(self):
        self.out = {j: 0.0 for j in JOINTS}
        self.prev = {j: 0.0 for j in JOINTS}
        self.t_rx = {b: None for b in BOARDS}
        self.t_prev = {b: None for b in BOARDS}
        self.imu = (0.0,) * 6
        self.hist = np.zeros((N_HIST, FRAME), dtype=np.float64)
        self.k = 0
        self.cs.reset()

    def feed(self, t_rx: float, line: str):
        board, joints, imu = parse_line(line)
        for name, (count, is_, en, pl, pr) in joints.items():
            if name.endswith("HY"):
                continue
            jt = name[2:]
            out = OUT_SIGN[jt] * (count - self.homes[name])
            self.prev[name] = self.out[name]
            self.out[name] = float(out)
            pwm_fw = float(pr - pl)
            self.cs.update(name, float(t_rx), float(is_), pwm_fw, int(en))
        self.t_prev[board] = self.t_rx[board]
        self.t_rx[board] = float(t_rx)
        if imu is not None:
            self.imu = imu

    def build(self, h_lim: float, last_a) -> np.ndarray:
        hd = np.zeros(FRAME, dtype=np.float64)
        ax, ay, az, gx, gy, gz = self.imu
        hd[0], hd[1], hd[2] = -0.25 * gx, -0.25 * gy, 0.25 * gz
        hd[3] = -math.atan2(ay, az)
        hd[4] = -math.atan2(-ax, math.hypot(ay, az))
        hd[11], hd[12] = TILE_FLAGS
        hd[17:29] = self.home
        for i, j in enumerate(JOINTS):
            a = self.m(j, self.out[j])
            hd[29 + i] = a
            b = ("FRONT", "LEFT", "RIGHT")[joint_board(j)]
            if self.t_prev[b] is None:
                v = 0.0
            else:
                gap = self.t_rx[b] - self.t_prev[b]
                per = max(1.0, float(np.round(gap / FRAME_PERIOD_S))) * FRAME_PERIOD_S
                v = (a - self.m(j, self.prev[j])) / per * 0.05
            hd[53 + i] = v
        hd[65:75] = np.asarray(last_a, dtype=np.float64)[:10]
        lv = self.cs.leg_values(LEGS)
        hd[83:89] = [lv[l] if isinstance(lv, dict) else lv[i] for i, l in enumerate(LEGS)]
        row = np.zeros(NUM_OBS, dtype=np.float64)
        row[:FRAME] = hd
        row[15] = (h_lim - H0) / HEIGHT_SCALE
        row[89:197] = min(max(h_lim - 0.3, -1.0), 1.0)
        row[206] = MASS_COL_VALUE
        row[HIST0:] = self.hist.reshape(-1)
        if self.k <= 1:
            self.hist[:] = hd
        else:
            self.hist = np.concatenate([self.hist[1:], hd[None, :]], axis=0)
        self.k += 1
        return row.astype(np.float32)
