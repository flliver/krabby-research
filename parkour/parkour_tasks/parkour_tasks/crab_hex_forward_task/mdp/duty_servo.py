# SPDX-License-Identifier: BSD-3-Clause
"""The two servos of P6a2 PR D (2026-12-18): what turns a posture target into duty on the duty robot in sim.

Plan section 4 (``plans/orin-stand-net/P6-duty-retrain/P6a2-PLAN.md``):

* **The privileged servo** (:class:`PrivilegedServo`, P6c's DAgger executor). It reads the TRUE rod lengths (the action
  term's rod state, no delay), the episode's true motor parameters (``DutyActuator.laws[...].p``) and the true hip pins
  (``hip_pin_dr``), turns its posture targets into rod lengths through the true linkage, and inverts the motor law
  (:func:`duty_for_speed`) for the duty that moves each rod at the speed it wants: the target's own rate plus a
  proportional pull on the rod error, with no force feed-forward by default (:data:`PRIV_FORCE_FF`). Its targets come from sn3's teacher rule (:class:`TeacherRule`): q(h_lim) plus
  each leg's floor offset (ramped in over 1 s after the leg's touchdown) plus the tilt integral (gain 0.3 per 0.109 s
  goal tick on the tilt-induced hip-pivot heights once the belly is off the table, clamped +-40 mm).
* **The posture-only servo** (:class:`PostureServo`, G3's control and decision 5's 20 Hz test). Its targets are
  q(h_lim) alone (sn3 res0's rule); it reads rod lengths from the contract's delayed 20 Hz board frames and sets duty
  from the rod-length error with a dead band, at the 50 Hz tick.

The motor law (``duty_actuator.DutyLaw``) above its dead band ``d0``: ``share = (|d| - d0) / (1 - d0)``; the rod moves at
``v = sign(d) share v_max (1 - F_opp / (share F_stall))`` = ``sign(d) v_max (share - F_opp / F_stall)`` while ``F_opp``
(the opposing part of the rod's load) stays under both ``share F_stall`` and the current limit's ``k_f (I_lim -
I_idle)``. So the duty for a speed ``v`` at a load ``F`` is ``share = |v| / v_max + F_opp / F_stall``: exact on the
line, short of the breakaway, the ramp and the command delay, which the proportional term absorbs.

Pure: torch / math / json / pathlib only (runs on CPU without Isaac).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

#: sn3's teacher (``sn3_train.py``: ``--cl-gain 0.3 --cl-max 0.04``, the 0.109 s T line, the 1 s touchdown ramp, a leg
#: "loaded" at 0.15 of its share; ``sn3_wrapper.LOAD_FRAC_LOADED``), and "lifted" = every belly corner 0.1 in clear.
TEACHER = {"cl_gain": 0.3, "cl_max_m": 0.04, "goal_dt_s": 0.109, "td_ramp_s": 1.0, "load_frac_loaded": 0.15,
           "lift_gap_m": 0.1 * 0.0254}
#: The privileged servo's proportional gain on the rod error (1/s). With no force feed-forward the rod error itself
#: asks for the load's share of the duty, so the gain sets the lag under load: on the pilot's table rise (PR D phase 1,
#: round 2; RECORD.md) 5/s ended the rise 2-4 in short, 15/s about 1 in, 25/s 0.6 in (1.0 in with the knees at VREF
#: 1000 mV), 35/s 0.5 in (0.8 in); 50/s 0.4 in but left legs unloaded 0.6-0.7 s at lift-off with a 3000 N hip.
#: 35/s is the lowest tested gain that kept every case that can rise inside sn3's +-1 in (0.7 per 50 Hz tick).
PRIV_KP_PER_S = 35.0
#: The privileged servo's force feed-forward: ``"none"`` (the default since PR D phase 1's second round) asks only for
#: the speed (the target's rate plus kp x the rod error); ``"measured"`` adds the rod force it reads. With six feet on
#: the ground the legs form a closed chain, and the force it reads is partly the motors' own push, so "measured" drove
#: hips and knees against each other to their limits (the first pilot: duty saturated on 99 % of ticks, RECORD.md).
PRIV_FORCE_FF = "none"
PRIV_FORCE_FF_MODES = ("none", "measured")
#: The posture-only servo: duty per metre of rod error and its dead band (m). Chosen by P6a2 PR D's sweep at the centre
#: draw on sn3's floors (gains 50, 100, 200, 400, 800 /m x bands 0.5, 1, 2, 3 mm; tables 22.5 and 24 in x rises 2 and
#: 4 in; the contract's pot model at its centre: 5 mm of play, so the hip rod reads about 7 mm short going up): no
#: setting passed all four. 200 /m with a 3 mm band (the sweep's widest) passed three, with every rise within 1 in;
#: the fourth (24-in table, 4-in rise) tilted 5.1 deg and unloaded a leg 1.9 s. 50 /m stopped 1.2-1.8 in short; 400 /m
#: and up unloaded legs at the 24-in table (experiments/2026-12-18_p6a2_servos_check).
POSTURE_GAIN_PER_M = 200.0
POSTURE_DEAD_BAND_M = 0.003


# ------------------------------------------------------------------------------------------------ the posture map
class QMap:
    """q(h): the posture map's hip and knee angles (rad, the knee in the left convention) at root height h (m), linear
    between the table's rows and clamped to its feasible ends."""

    def __init__(self, h_m, hip_rad, knee_left_rad, device="cpu"):
        self.h = torch.as_tensor(h_m, dtype=torch.float64, device=device)
        self.hip = torch.as_tensor(hip_rad, dtype=torch.float64, device=device)
        self.knee = torch.as_tensor(knee_left_rad, dtype=torch.float64, device=device)
        if self.h.ndim != 1 or self.h.numel() < 2 or not bool((self.h[1:] > self.h[:-1]).all()):
            raise ValueError("QMap: h must rise strictly")

    @classmethod
    def from_json(cls, path, device="cpu"):
        """The feasible rows of a posture-map table (PR A's ``q_sla08_nominal.json``: ``rows[i]`` with ``h_m``,
        ``feasible``, ``hip_rad``, ``knee_left_rad``)."""
        rows = [r for r in json.loads(Path(path).read_text())["rows"] if r.get("feasible")]
        if len(rows) < 2:
            raise ValueError(f"{path}: fewer than two feasible rows")
        return cls([r["h_m"] for r in rows], [r["hip_rad"] for r in rows], [r["knee_left_rad"] for r in rows], device)

    @property
    def h_range(self) -> tuple[float, float]:
        return float(self.h[0]), float(self.h[-1])

    def __call__(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = h.to(torch.float64).clamp(float(self.h[0]), float(self.h[-1]))
        i = (torch.searchsorted(self.h, x.reshape(-1), right=True) - 1).clamp(0, self.h.numel() - 2).reshape(x.shape)
        w = (x - self.h[i]) / (self.h[i + 1] - self.h[i])
        hip = self.hip[i] + w * (self.hip[i + 1] - self.hip[i])
        knee = self.knee[i] + w * (self.knee[i + 1] - self.knee[i])
        return hip.to(h.dtype), knee.to(h.dtype)


def target_rods(linkage, qmap: QMap, h_leg: torch.Tensor, hip_pins=None, mount=None):
    """``(N, 6)`` hip and knee rod lengths (m) that put each leg at q(``h_leg``) through ``linkage``: the hip through
    ``hip_pins`` (a ``crab_hex_linkage.HipPins``, the true robot; None = the nominal pins), the knee on ``mount``."""
    th, tk = qmap(h_leg)
    rod_h = linkage.hip_actuator_length(th) if hip_pins is None else linkage.hip_actuator_length(th, pins=hip_pins)
    mount = linkage.DEFAULT_KNEE_MOUNT if mount is None else mount
    rod_k = linkage.knee_actuator_length(th, tk, mount=mount)
    return rod_h, rod_k


# ------------------------------------------------------------------------------------------------ the law, inverted
def duty_for_speed(p: dict, v_des: torch.Tensor, force: torch.Tensor, duty_cap) -> dict:
    """The duty that moves a rod at ``v_des`` (m/s, + = extend) against its load ``force`` (N, + = the rod pushes), on
    the motor law with parameters ``p`` (``DutyLaw.p``: ``v_max``, ``dead_band``, ``f_stall``, ``k_f``, ``i_lim``,
    ``i_idle``), clamped to ``duty_cap`` (broadcastable). Returns ``{"duty", "share", "saturated" (the cap cut it),
    "current_limited" (the opposing load is at or past the current limit's force: no duty moves it)}``."""
    sgn = torch.sign(v_des)
    f_opp = (sgn * force).clamp_min(0.0)
    share = v_des.abs() / p["v_max"].clamp_min(1e-9) + f_opp / p["f_stall"].clamp_min(1e-9)
    d0 = p["dead_band"]
    mag = torch.where(sgn != 0, d0 + share * (1.0 - d0), torch.zeros_like(share))
    cap = torch.as_tensor(duty_cap, dtype=mag.dtype, device=mag.device)
    f_lim = p["k_f"] * (p["i_lim"] - p["i_idle"])
    return {"duty": sgn * torch.minimum(mag, cap), "share": share, "saturated": mag > cap,
            "current_limited": (sgn != 0) & (f_opp >= f_lim)}


# ------------------------------------------------------------------------------------------------ sn3's teacher
class TeacherRule:
    """sn3's privileged teacher on the duty robot: per leg, ``h_leg = h_lim + w f_leg + I_cl``. ``f_leg`` (m) is the
    leg's floor offset from the robot's mean floor (+ = its floor lower, the leg reaches further), ``w`` ramps 0 -> 1 over
    :data:`TEACHER` ``td_ramp_s`` from the leg's touchdown (its load at or above ``load_frac_loaded`` of its share),
    ``I_cl`` integrates the tilt-induced height of each hip pivot (mean removed) at every goal tick once the belly is off
    the table and the leg has touched down: ``I_cl <- clamp(I_cl - cl_gain e, +-cl_max)``."""

    def __init__(self, num_envs: int, device, n_legs: int = 6, **overrides):
        self.cfg = {**TEACHER, **overrides}
        shape = (int(num_envs), int(n_legs))
        self.f_leg = torch.zeros(shape, device=device)
        self.t_td = torch.full(shape, math.inf, device=device)
        self.i_cl = torch.zeros(shape, device=device)
        self.next_goal = torch.zeros(int(num_envs), device=device)

    def reset(self, env_ids, f_leg: torch.Tensor, t0: float = 0.0) -> None:
        self.f_leg[env_ids] = f_leg.to(self.f_leg.dtype)
        self.t_td[env_ids] = math.inf
        self.i_cl[env_ids] = 0.0
        self.next_goal[env_ids] = float(t0)

    def step(self, t: float, load_frac: torch.Tensor, lifted: torch.Tensor, pivot_dz: torch.Tensor) -> None:
        """Advance to time ``t`` (s): touchdowns from ``load_frac`` ``(N, 6)``; at a goal tick the integral on
        ``pivot_dz`` ``(N, 6)`` (each hip pivot's tilt-induced height, m) where ``lifted`` ``(N,)``."""
        c = self.cfg
        self.t_td = torch.where((load_frac >= c["load_frac_loaded"]) & torch.isinf(self.t_td),
                                torch.full_like(self.t_td, float(t)), self.t_td)
        tick = float(t) + 1e-9 >= self.next_goal
        if bool(tick.any()):
            e = pivot_dz - pivot_dz.mean(dim=1, keepdim=True)
            upd = tick[:, None] & lifted[:, None] & torch.isfinite(self.t_td)
            self.i_cl = torch.where(upd, (self.i_cl - c["cl_gain"] * e).clamp(-c["cl_max_m"], c["cl_max_m"]),
                                    self.i_cl)
            self.next_goal = torch.where(tick, self.next_goal + c["goal_dt_s"], self.next_goal)

    def weight(self, t: float) -> torch.Tensor:
        return torch.nan_to_num(((float(t) - self.t_td) / self.cfg["td_ramp_s"]).clamp(0.0, 1.0), nan=0.0)

    def heights(self, h_lim: torch.Tensor, t: float) -> torch.Tensor:
        """``(N, 6)`` per-leg posture heights at time ``t`` for the ramp's ``h_lim`` ``(N,)``."""
        return h_lim[:, None] + self.weight(t) * self.f_leg + self.i_cl


# ------------------------------------------------------------------------------------------------ the servos
class PrivilegedServo:
    """Rod targets through the true linkage, duty from the inverted law with the true parameters (no delay, no
    sensors). One call per 50 Hz tick: :meth:`duty` for the hips and knees of every env."""

    def __init__(self, linkage, qmap: QMap, kp_per_s: float = PRIV_KP_PER_S, tick_s: float = 0.02,
                 force_ff: str = PRIV_FORCE_FF):
        if force_ff not in PRIV_FORCE_FF_MODES:
            raise ValueError(f"PrivilegedServo: force_ff {force_ff!r} is not one of {PRIV_FORCE_FF_MODES}")
        self.lk, self.qmap, self.kp, self.tick_s = linkage, qmap, float(kp_per_s), float(tick_s)
        self.force_ff = force_ff

    def duty(self, h_now: torch.Tensor, h_next: torch.Tensor, rod_h, rod_k, f_h, f_k, p_h: dict, p_k: dict, cap_h,
             cap_k, hip_pins=None, mount=None) -> dict:
        """``h_now`` / ``h_next``: ``(N, 6)`` per-leg posture heights now and one tick on (the target's rate);
        ``rod_*``: the true rod lengths; ``f_*``: the rods' loads (N, + = the rod pushes); ``p_*``: the laws' true
        parameters; ``cap_*``: the duty caps. The loads enter the inversion only with ``force_ff="measured"``. Returns ``{"hip": duty_for_speed(...), "knee": ..., "rod_h_tgt",
        "rod_k_tgt"}``."""
        th0, tk0 = target_rods(self.lk, self.qmap, h_now, hip_pins, mount)
        th1, tk1 = target_rods(self.lk, self.qmap, h_next, hip_pins, mount)
        out = {"rod_h_tgt": th0, "rod_k_tgt": tk0}
        for name, rod, t0, t1, f, p, cap in (("hip", rod_h, th0, th1, f_h, p_h, cap_h),
                                              ("knee", rod_k, tk0, tk1, f_k, p_k, cap_k)):
            v = (t1 - t0) / self.tick_s + self.kp * (t0 - rod)
            f_ff = f if self.force_ff == "measured" else torch.zeros_like(f)
            out[name] = duty_for_speed(p, v.to(f.dtype), f_ff, cap)
        return out


class PostureServo:
    """q(h_lim) alone (no floor offsets, no tilt integral), rod lengths from the contract's latest board frames (the
    nominal calibration's), duty = gain x rod error outside a dead band, clamped to the cap; at the 50 Hz tick."""

    def __init__(self, linkage, qmap: QMap, gain_per_m: float = POSTURE_GAIN_PER_M,
                 dead_band_m: float = POSTURE_DEAD_BAND_M):
        self.lk, self.qmap = linkage, qmap
        self.gain, self.band = float(gain_per_m), float(dead_band_m)

    def duty(self, h_lim: torch.Tensor, rod_h_read, rod_k_read, cap_h, cap_k, mount=None) -> dict:
        """``h_lim`` ``(N,)``; ``rod_*_read`` ``(N, 6)`` the contract's rods (term order). Nominal pins: the servo
        knows only the calibration."""
        tgt_h, tgt_k = target_rods(self.lk, self.qmap, h_lim[:, None].expand_as(rod_h_read), None, mount)
        out = {"rod_h_tgt": tgt_h, "rod_k_tgt": tgt_k}
        for name, rod, tgt, cap in (("hip", rod_h_read, tgt_h, cap_h), ("knee", rod_k_read, tgt_k, cap_k)):
            err = (tgt - rod).to(rod.dtype)
            raw = torch.where(err.abs() > self.band, self.gain * err, torch.zeros_like(err))
            cap_t = torch.as_tensor(cap, dtype=raw.dtype, device=raw.device)
            out[name] = {"duty": torch.maximum(torch.minimum(raw, cap_t), -cap_t), "saturated": raw.abs() > cap_t}
        return out
