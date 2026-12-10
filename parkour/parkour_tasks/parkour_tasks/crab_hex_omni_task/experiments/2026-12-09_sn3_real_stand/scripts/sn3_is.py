#!/usr/bin/env python3
"""sn3: the sim's current-sense chain (SIM-MATCH row 20, CS-FEED section 4), batched in torch.

Two parts:

* :class:`ISGenerator` -- the robot's IS reading per joint, per board frame:
  ``u = a_type F_m / F_rated`` (F_m = rod force signed along the commanded motion, u >= -0.4);
  ``x = B_j(p) (1 + u)`` with ``B_j(p) = B_j(100) (p / 100) ** alpha[type]`` (p = the wrapper's modelled drive PWM, never
  L), FRONT x ``(1 - k (n_driven - 1) / 11)``; x = 0 while the joint is not driven (fw3 holds motor-off: IS reads 0);
  a first-order lag (0.14 s FRONT, 0.04 s LEFT/RIGHT) on x; each board sampled at 19.5 Hz with its own phase
  (SIM-MATCH row 12) and held; per frame ``IS = floor(y (1 + 0.12 n) + alt)``, alt = +-0.30 y alternating frames on the
  LEFT/RIGHT knees; IS >= 0.
* :class:`TorchCS` -- the SHARED function (sn3_cs.CurrentSense) on (N, 12) tensors, frame for frame identical to the
  stdlib class (checked by :func:`selftest`): driven = en and |pwm_fw| >= 60, stretch clock, K-frame boxcar (8 on the
  LEFT/RIGHT knees), level law, ``c = clip(0.1 + G u, 0, 1.5)``, gate, ``E[83 + leg] = max(hip, knee) - 0.5``, held
  between the leg's frames.

Joint order here = sn3_wrapper.JOINTS (FLHL FRHL MLHL MRHL RLHL RRHL, FLKL ... RRKL); legs FL FR ML MR RL RR.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _cs():
    if "sn3_cs" in sys.modules:
        return sys.modules["sn3_cs"]
    spec = importlib.util.spec_from_file_location("sn3_cs", str(HERE / "sn3_cs.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sn3_cs"] = mod
    spec.loader.exec_module(mod)
    return mod


LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
JOINTS = tuple(f"{l}HL" for l in LEGS) + tuple(f"{l}KL" for l in LEGS)
BOARD_OF_LEG = {"FL": 0, "FR": 0, "ML": 1, "RL": 1, "MR": 2, "RR": 2}        # FRONT, LEFT, RIGHT
FRAME_HZ = 19.5
LAG_S = (0.14, 0.04, 0.04)
NOISE_CV = 0.12
ALT_FRAC = 0.30
U_MIN = -0.4


def joint_meta(device):
    cs = _cs()
    is_hip = torch.tensor([j.endswith("HL") for j in JOINTS], device=device)
    board = torch.tensor([BOARD_OF_LEG[j[:2]] for j in JOINTS], device=device)
    lr_knee = (~is_hip) & (board != 0)
    k = torch.tensor([cs.k_frames(j) for j in JOINTS], device=device)
    out_sign = torch.tensor([cs.OUT_PWM_SIGN[cs.joint_type(j)] for j in JOINTS], device=device)
    return is_hip, board, lr_knee, k, out_sign


class ISGenerator:
    """Per-env, per-joint IS frames. ``draw(ids, nominal)`` per episode; ``step(dt, p, sgn_out, driven, f_m_over_rated)``
    every env step returns ``(new_frame (N, 12) bool, is_ (N, 12), pwm_fw (N, 12), en (N, 12))`` -- the frame values the
    shared function sees on the joints whose board produced a frame this step."""

    def __init__(self, n, device, seed=0, alpha=None):
        cs = _cs()
        self.n, self.dev = n, device
        self.g = torch.Generator(device=device)
        self.g.manual_seed(int(seed))
        self.is_hip, self.board, self.lr_knee, self.k, self.out_sign = joint_meta(device)
        al = cs.ALPHA if alpha is None else alpha
        self.alpha = torch.where(self.is_hip, torch.full((12,), float(al["HL"]), device=device),
                                 torch.full((12,), float(al["KL"]), device=device))
        self.b100 = torch.zeros((n, 12), device=device)
        self.a_type = torch.ones((n, 12), device=device)
        self.k_front = torch.zeros(n, device=device)
        self.y = torch.zeros((n, 12), device=device)
        self.phase = torch.zeros((n, 3), device=device)
        self.t_next = torch.zeros((n, 3), device=device)
        self.alt = torch.ones((n, 12), device=device)
        self.lag = torch.tensor(LAG_S, device=device)[self.board]
        self.noise_on = True

    def _u(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, device=self.dev, generator=self.g)

    def draw(self, ids, *, nominal=False, a_type=(1.0, 1.0), b100=None):
        """Episode draws for envs ``ids``. nominal: B_j(100) = the shared function's default OUT seeds (air1), a_type
        x 1, FRONT k = mid-range, noise kept (the replay's 'nominal B_j, no error draw')."""
        cs = _cs()
        ids = torch.as_tensor(ids, device=self.dev).long()
        m = int(ids.numel())
        at = torch.where(self.is_hip, torch.full((12,), float(a_type[0]), device=self.dev),
                         torch.full((12,), float(a_type[1]), device=self.dev))
        if nominal:
            seeds = torch.tensor([cs.SEED_OUT_DEFAULT[j][0] for j in JOINTS], device=self.dev)
            self.b100[ids] = seeds if b100 is None else torch.as_tensor(b100, device=self.dev)
            self.a_type[ids] = at
            self.k_front[ids] = 0.275
        else:
            self.b100[ids] = self._u((m, 12), 6.0, 14.0) if b100 is None else torch.as_tensor(b100, device=self.dev)
            self.a_type[ids] = at * self._u((m, 12), 0.7, 1.3)
            self.k_front[ids] = self._u((m,), 0.15, 0.4)
        self.y[ids] = 0.0
        self.phase[ids] = self._u((m, 3), 0.0, 1.0 / FRAME_HZ)
        self.t_next[ids] = self.phase[ids]
        self.alt[ids] = torch.where(torch.rand((m, 12), device=self.dev, generator=self.g) < 0.5, 1.0, -1.0)

    def step(self, t, dt, p, sgn_out, driven, f_m_over_rated):
        """t: (N,) time at the END of this step; p: (N, 12) |PWM| modelled; sgn_out: (N, 12) +1 moving out, -1 in;
        driven: (N, 12) bool (en and |pwm| >= 60); f_m_over_rated: (N, 12) rod force along the commanded motion / rated.
        """
        u = (self.a_type * f_m_over_rated).clamp_min(U_MIN)
        level = self.b100 * (p.clamp_min(1e-6) / 100.0) ** self.alpha
        n_drv = driven.float().sum(dim=1, keepdim=True)
        front = (1.0 - self.k_front[:, None] * (n_drv - 1.0).clamp_min(0.0) / 11.0)
        fac = torch.where(self.board[None, :] == 0, front, torch.ones_like(front))
        x = torch.where(driven, level * (1.0 + u) * fac, torch.zeros_like(level))
        a = 1.0 - torch.exp(-dt / self.lag)
        self.y = self.y + (x - self.y) * a
        fired_b = t[:, None] >= self.t_next                                      # (N, 3)
        self.t_next = torch.where(fired_b, self.t_next + 1.0 / FRAME_HZ, self.t_next)
        fired = fired_b[:, self.board]                                            # (N, 12)
        if self.noise_on:
            nz = torch.randn((self.n, 12), device=self.dev, generator=self.g) * NOISE_CV
        else:
            nz = torch.zeros((self.n, 12), device=self.dev)
        self.alt = torch.where(fired, -self.alt, self.alt)
        alt = torch.where(self.lr_knee[None, :], ALT_FRAC * self.alt, torch.zeros_like(self.alt))
        is_ = torch.floor(self.y * (1.0 + nz + alt)).clamp_min(0.0)
        pwm_fw = sgn_out * p * self.out_sign                                     # fw sign: + extends
        en = driven.float()
        return fired, is_, pwm_fw, en


class TorchCS:
    """sn3_cs.CurrentSense on (N, 12) tensors. ``update(fired, t, is_, pwm_fw, en)`` once per env step (only fired
    joints update), ``leg_values()`` -> (N, 6) held values."""

    def __init__(self, n, device, *, alpha=None, g=None, seeds_out=None, seeds_in=None):
        cs = _cs()
        self.n, self.dev = n, device
        self.is_hip, self.board, self.lr_knee, self.kf, self.out_sign = joint_meta(device)
        al = cs.ALPHA if alpha is None else alpha
        self.alpha = torch.where(self.is_hip, torch.full((12,), float(al["HL"]), device=device),
                                 torch.full((12,), float(al["KL"]), device=device))
        self.G = torch.full((n, 1), float(cs.G if g is None else g), device=device)
        so = {**cs.SEED_OUT_DEFAULT, **(seeds_out or {})}
        si = {**cs.SEED_IN_DEFAULT, **(seeds_in or {})}
        self.b_out = torch.tensor([so[j][0] for j in JOINTS], device=device).expand(n, 12).clone()
        self.p_out = torch.tensor([so[j][1] for j in JOINTS], device=device).expand(n, 12).clone()
        self.b_in = torch.tensor([si[j][0] for j in JOINTS], device=device).expand(n, 12).clone()
        self.p_in = torch.tensor([si[j][1] for j in JOINTS], device=device).expand(n, 12).clone()
        self.KMAX = int(cs.K_LR_KNEE)
        self.buf_is = torch.zeros((n, 12, self.KMAX), device=device)
        self.buf_p = torch.zeros((n, 12, self.KMAX), device=device)
        self.cnt = torch.zeros((n, 12), dtype=torch.long, device=device)
        self.pos = torch.zeros((n, 12), dtype=torch.long, device=device)
        self.sign = torch.zeros((n, 12), device=device)
        self.t0 = torch.full((n, 12), float("nan"), device=device)
        self.value = torch.zeros((n, 12), device=device)
        self.c = torch.zeros((n, 12), device=device)
        self.gate = torch.zeros((n, 12), device=device)
        self.u = torch.zeros((n, 12), device=device)
        self.cs = cs

    def reset(self, ids):
        ids = torch.as_tensor(ids, device=self.dev).long()
        for t in (self.buf_is, self.buf_p, self.cnt, self.pos, self.sign, self.value, self.c, self.gate):
            t[ids] = 0
        self.t0[ids] = float("nan")

    def scale_seeds(self, ids, f_out, f_in=None):
        """Multiply the function's B seeds by per-joint factors (the B_j error draw, SIM-MATCH row 20)."""
        ids = torch.as_tensor(ids, device=self.dev).long()
        self.b_out[ids] = self.b_out[ids] * f_out
        self.b_in[ids] = self.b_in[ids] * (f_out if f_in is None else f_in)

    def update(self, fired, t, is_, pwm_fw, en):
        cs = self.cs
        drv = (en > 0.5) & (pwm_fw.abs() >= cs.DRIVEN_PWM)
        upd = fired
        stop = upd & ~drv
        sgn = torch.sign(pwm_fw)
        new = upd & drv & (torch.isnan(self.t0) | (sgn != self.sign))
        rs = stop | new
        self.cnt = torch.where(rs, torch.zeros_like(self.cnt), self.cnt)
        self.pos = torch.where(rs, torch.zeros_like(self.pos), self.pos)
        self.buf_is = torch.where(rs[..., None], torch.zeros_like(self.buf_is), self.buf_is)
        self.buf_p = torch.where(rs[..., None], torch.zeros_like(self.buf_p), self.buf_p)
        self.t0 = torch.where(stop, torch.full_like(self.t0, float("nan")), self.t0)
        self.t0 = torch.where(new, t[:, None].expand_as(self.t0), self.t0)
        self.sign = torch.where(stop, torch.zeros_like(self.sign), torch.where(new, sgn, self.sign))
        go = upd & drv
        slot = self.pos % self.kf[None, :]
        oh = torch.nn.functional.one_hot(slot, self.KMAX).bool() & go[..., None]
        self.buf_is = torch.where(oh, is_[..., None], self.buf_is)
        self.buf_p = torch.where(oh, pwm_fw.abs()[..., None], self.buf_p)
        self.pos = self.pos + go.long()
        self.cnt = torch.where(go, torch.minimum(self.cnt + 1, self.kf[None, :].expand_as(self.cnt)), self.cnt)
        n = self.cnt.clamp_min(1).float()
        is_f = self.buf_is.sum(-1) / n
        p = self.buf_p.sum(-1) / n
        is_out = (self.sign * self.out_sign[None, :]) > 0
        b0 = torch.where(is_out, self.b_out, self.b_in)
        p0 = torch.where(is_out, self.p_out, self.p_in)
        b = b0 * (p.clamp_min(1e-6) / p0) ** self.alpha[None, :]
        u = (is_f - b) / b
        c = (cs.C_OFFSET + self.G * u).clamp(0.0, cs.C_MAX)
        gt = ((t[:, None] - self.t0 - cs.GATE_T0) / cs.GATE_RAMP).clamp(0.0, 1.0)
        val = gt * c
        self.value = torch.where(go, val, torch.where(stop, torch.zeros_like(self.value), self.value))
        self.c = torch.where(go, c, torch.where(stop, torch.zeros_like(self.c), self.c))
        self.gate = torch.where(go, gt, torch.where(stop, torch.zeros_like(self.gate), self.gate))
        self.u = torch.where(go, u, torch.where(stop, torch.zeros_like(self.u), self.u))
        return self.value

    def leg_values(self):
        return torch.maximum(self.value[:, :6], self.value[:, 6:]) - 0.5


def selftest(n_frames=4000, seed=3):
    """Frame-for-frame equality with the stdlib shared function (sn3_cs) on random driven / stopped / flipping streams."""
    cs = _cs()
    g = torch.Generator().manual_seed(seed)
    tcs = TorchCS(1, "cpu")
    ref = cs.CurrentSense()
    t = 0.0
    worst = 0.0
    state_pwm = torch.zeros(12)
    for f in range(n_frames):
        t += 0.05 + 0.01 * float(torch.rand(1, generator=g))
        flip = torch.rand(12, generator=g)
        state_pwm = torch.where(flip < 0.03, -state_pwm, state_pwm)
        state_pwm = torch.where((flip > 0.97) | (state_pwm == 0), (torch.rand(12, generator=g) * 160 - 80).round(),
                                state_pwm)
        en = (torch.rand(12, generator=g) > 0.05).float()
        is_ = torch.floor(torch.rand(12, generator=g) * 20)
        fired = torch.rand(12, generator=g) < 0.8
        tcs.update(fired[None], torch.tensor([t]), is_[None], state_pwm[None], en[None])
        for i, j in enumerate(JOINTS):
            if bool(fired[i]):
                ref.update(j, t, float(is_[i]), float(state_pwm[i]), int(en[i]))
        a = torch.tensor([ref.joint_value(j) for j in JOINTS])
        worst = max(worst, float((a - tcs.value[0]).abs().max()))
    legs = torch.tensor(ref.leg_values(LEGS))
    return {"frames": n_frames, "max_abs_diff_joint": worst,
            "leg_diff": float((legs - tcs.leg_values()[0]).abs().max())}


if __name__ == "__main__":
    print(selftest())
