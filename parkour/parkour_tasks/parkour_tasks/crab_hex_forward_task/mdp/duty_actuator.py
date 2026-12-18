# SPDX-License-Identifier: BSD-3-Clause
"""The duty actuator (P6a2 PR B, 2026-12-18): the network commands each motor's duty, and one motor law turns duty
and load into motion for the hips, the knees and the yaws. DEFAULT OFF.

Armed only by ``crab_hex_omni_task/config/crab_hex/action_mode_knobs.py`` (``KRABBY_ACTION_MODE=duty``), which writes
the action-cfg attribute :data:`DUTY_ACTUATOR_ATTR` and installs the :func:`cam_off_arc` termination. The crab action
term (``parkour_actions.py``) then builds one :class:`DutyActuator` and, in guarded blocks, lets it replace the rod
slew step (``dlam``, hips and knees) and the cam's slewed velocity target. Everything else on the rod path (the rod
integration, the joint targets and velocity feedforward, the leg-slop hooks) is unchanged.

This module is pure (torch / math / hashlib): the law, its priors and draws, the firmware's rules, the board's current
reading, the torch twin of ``sh_kin.rod_forces`` and the long-arc helpers all run on CPU without Isaac, and the replay
harness (``crab_hex_omni_task/experiments/tools/duty_replay.py``) loads this file by path.

The law (per joint; ``d`` is the duty the board applies, ``F`` the rod's load force, + = the rod pushes)
--------------------------------------------------------------------------------------------------------
* ``share = clamp((|d| - d0) / (1 - d0), 0, 1)``: the part of the duty above the dead band ``d0``.
* No-load speed ``v_nl = share * v_max``.
* The force the motor can give: ``F_eff = min(share * F_stall, k_f * (I_lim - I_idle))``, the duty's share of the
  motor's stall force or the force at the VREF current limit, whichever is smaller.
* Opposing load ``F_opp = max(0, sign(d) * F)``; speed ``v = sign(d) * v_nl * max(0, 1 - F_opp / F_eff)`` (0 if
  ``F_eff <= 0``). An assisting load does not speed it up.
* Duty 0: the screw holds up to ``F_hold``; past it the rod creeps back at ``creep * (|F| - F_hold)``, and a robot
  drawn as not creeping (``creep = 0``) never does. A driven, stalled motor does not creep.
* Breakaway: a drive that starts from rest waits ``t_brk``, then its speed ramps 0 -> 1 over ``t_ramp``. A reversal
  stops the rod first (then wake and breakaway). Coast: at duty 0 the speed decays as ``exp(-t / tau_coast)``.
* Firmware (``firmware/stm``): SET_DUTY in 0.001 steps clamped to +-1; the 250 ms watchdog (``safety.c``
  ``safety_check_timeout``: the command goes to 0 until the next SET_DUTY); with travel limits on, duty into a limit
  is refused (``evaluate``); a phase change or a start from sleep waits 2 ms asleep + 2 ms awake
  (``board_pins_stm32.c``, ``KRABBY_WAKE_MS``) with the output off; same-direction restarts from brake do not.
* Current: 0 with the output off; driving, ``I_idle * min(1, |d| / d0)`` plus ``F_motor / k_f`` (``F_motor`` the
  opposing load while moving, ``share * F_stall`` when stalled), capped at ``I_lim``. The board reads ``I * scale``
  through the 12-bit IPROPI ADC, filters it each 1 ms (``acc += (x*256 - acc) >> 3``, C truncation) and reports
  ``floor(filtered * 3300e6 / (4095 * 1430 * 212))`` mA in STATUS (``board_pins_stm32.c``).

Sign convention: positive duty extends the rod (its length grows), on every leg, left or right; on both leg geometries
``dL/dtheta > 0`` over the range of motion, so + duty raises the hip angle and the knee's left-convention angle. On the
yaw, positive duty turns the cam shaft's sim joint angle up, which on the long arc turns the Body_Hip angle up too.

The yaw runs on the long arc only, ``|wrap(theta_shaft)| < arccos(-K)`` (about 115 deg, where the hip's gain
``dtheta_hip / dtheta_shaft`` is positive) less a drawn margin; leaving it ends the episode (:func:`cam_off_arc`).
Resets put each off-arc cam on the long arc (the same hip angle on the long branch). The leg's load does not reach the
yaw motor in sim (today's cam is a velocity servo), so the yaw law runs at no load.

What the law misses (P6a2 plan): motor inductance and heat, extra speed from an assisting load, the leg's load on the
yaw, and a current-limited crawl (with ``I_lim`` above ``I_idle`` the steady no-load speed is the full share; below
it nothing moves).

Priors (provisional; PR D assembles the band table and P6b sets the widths): see :func:`law_priors` and
:data:`ENV_PRIORS`, every entry with its source. Every law parameter is drawn per env and per joint, the duty cap per
env and joint type, the command delay per env and the arc margin per env and cam, triangular on ``(lo, centre, hi)``
from a private CPU generator (the global RNG streams are never touched).
"""

from __future__ import annotations

import hashlib
import math

import torch

#: The action-cfg attribute the action-mode knob writes (absent / None = position mode, today's path).
DUTY_ACTUATOR_ATTR = "duty_actuator"
#: ``b"dutyact"``: mixed into the private generator's seed, apart from the other private streams.
DUTY_SEED_SALT = 0x64757479616374
#: Joint types, in the law's column-group order.
TYPES = ("hip", "knee", "yaw")

# ------------------------------------------------------------------------------------------------ the firmware
FW_TICK_S = 0.001  # the board's 1 ms loop (SysTick): safety_tick, the ADC read and the filter
WAKE_S = 0.004  # 2 ms asleep, then 2 ms KRABBY_WAKE_MS awake, before a new phase drives (board_pins_stm32.c)
WATCHDOG_S = 0.250  # LEG_CFG_WATCHDOG_TIMEOUT default 25 x 10 ms (safety.c safety_check_timeout)
DUTY_LSB = 0.001  # SET_DUTY int16 x 0.001, clamped to +-1000 (krabby.dbc, safety.c clamp_duty)
IPROPI_SHIFT = 3  # LEG_CFG_ADC_FILTER_SHIFT default
ADC_MAX = 4095
#: STATUS current: ``mA = adc * 3300e6 // (4095 * 1430 * 212)`` (1.43 k IPROPI resistor, 212 uA/A mirror)
MA_NUM, MA_DEN = 3300 * 1000000, 4095 * 1430 * 212
MA_PER_ADC = MA_NUM / MA_DEN  # 2.658 mA per count; full scale 10,885 mA
VREF_MA_PER_MV = 3.3  # nominal current limit per VREF mV (DESIGN table; desk rig JointModelParams.ma_per_vref_mv)
STATUS_PERIOD_S = 0.050


def vref_mv_from_dac(code: int) -> float:
    """VREF (mV) for a STATUS DAC code: the inverse of ``calibration_file.vref_dac_code``."""
    return float(code) * 330000.0 / (4096.0 * 101.0)


# ------------------------------------------------------------------------------------------------ priors
#: Motor classes: datasheet numbers (``hardware/Uno-v0.2/motor-sourcing-summary.md`` unless noted).
#: ``rho`` = no-load / loaded speed; ``i_idle`` no-load current (A); ``i_lim`` the current at the rated force, the
#: VREF limit's centre (DESIGN: "SLA08 2000 N at 10 A; YH8 500 N; Z5D120 7 A", and "VREF force limit: the ratings");
#: ``hold`` the self-locking force (N) or None (never creeps).
MOTOR_CLASSES = {
    "sla08": {
        "rho": 35.0 / 28.0, "i_idle": 1.8, "i_lim": 10.0, "hold": 2800.0,
        "source": "SLA08 2000 N datasheet: no-load 35 mm/s, 28 mm/s at 2000 N, 1.8 A no-load, 8 A full load, "
                  "10 A label max, self-lock ~2800 N (motor-sourcing-summary.md; realized_plant.SELF_LOCK_N); "
                  "DESIGN: 2000 N at 10 A",
    },
    "yh8": {
        "rho": 38.0 / 33.0, "i_idle": 0.3, "i_lim": 4.5, "hold": 4500.0,
        "source": "YH8-523D datasheet: no-load 38 mm/s, 33 mm/s at 500 N, 4.5 A full load, self-lock 4500 N "
                  "(motor-sourcing-summary.md; realized_plant.SELF_LOCK_N); no-load current not listed: 0.3 A, the "
                  "desk rig's yh8 preset (P3a A9)",
    },
    "z5d120": {
        "rho": 1.2, "i_idle": 0.5, "i_lim": 7.0, "hold": None,
        "source": "Z5D120 24 V 120 W brushed, 60:1, 30 rpm at 20 N.m (crab_hex_dimensions.YAW_MOTOR); 7 A (DESIGN); "
                  "no-load speed and current not read (the datasheet PDF is a scan): 1.2x and 0.5 A stand-ins",
    },
}

#: Per-role priors that are not the motor's datasheet: ``(centre, lo, hi, source)``.
ROLE_PRIORS = {
    "hip": {
        "t_brk": (0.23, 0.0, 0.3, "walk1b arm V breakaway, hips 0.23 s (old fw3 boards: includes their 5 PWM / 10 ms "
                                  "ramp, which v0.3 does not have)"),
        "t_ramp": (0.02, 0.005, 0.1, "walk1b arm V ramp 0.02 s"),
        "tau_coast": (0.05, 0.02, 0.1, "sn3 old-board coast end errors 4-13 counts air-up / rated 140 counts/s"),
    },
    "knee": {
        "t_brk": (0.04, 0.0, 0.1, "walk1b arm V breakaway, knees 0.04 s"),
        "t_ramp": (0.02, 0.005, 0.1, "walk1b arm V ramp 0.02 s"),
        "tau_coast": (0.05, 0.02, 0.1, "sn3 old-board coast end errors 4-13 counts air-up / rated 179 counts/s"),
    },
    "yaw": {
        "t_brk": (0.04, 0.0, 0.1, "stand-in (the knees' 0.04 s); no yaw measurement"),
        "t_ramp": (0.05, 0.01, 0.2, "stand-in: a gearmotor spin-up with the cam's inertia"),
        "tau_coast": (0.03, 0.005, 0.1, "stand-in; the 12-17 capture coasted under 1 count (a data point, not fitted)"),
    },
}

#: Shared priors (every role): ``(centre, lo, hi, source)``.
COMMON_PRIORS = {
    "dead_band": (None, 0.0, 0.15, "centre d0 = k_f I_idle / (F_stall + k_f I_idle), a DC motor's own dead band "
                                   "(I_idle R / V); the band reaches 0.15: the yaw test's ~20 counts/s at 0.15 needs "
                                   "d0 ~ 0.12 at the centre speed (DESIGN data point, not fitted)"),
    "read_scale": (2.0, 1.0, 3.0, "nominal 1 (3.3 mA/mV); the yaw read 2-3x high (DESIGN)"),
    "creep": (5e-7, 0.0, 2e-6, "stand-in, no measurement: 0.5 mm/s per kN past the hold; the old rods held (11-26)"),
}
#: Probability that a drawn rod creeps at all (else ``creep = 0``: it never does). Stand-in.
CREEP_P = 0.5

#: Per-env priors: ``(centre, lo, hi, source)``.
ENV_PRIORS = {
    "duty_cap": (1.0, 0.7, 1.0, "routine ceiling 1.0 (DESIGN); the runtime clamp, per joint type"),
    "delay_s": (0.005, 0.0, 0.015, "stand-in, under one 20 ms policy step (each step's duty lands inside that step); "
                                   "PR C models the bus, its 50 Hz ticks and missed ticks"),
    "arc_margin_rad": (math.radians(10.0), math.radians(5.0), math.radians(15.0), "stand-in"),
}

#: The law's per-joint parameters, in draw-column order.
LAW_PARAMS = ("v_max", "dead_band", "f_stall", "k_f", "i_idle", "i_lim", "f_hold", "creep", "t_brk", "t_ramp",
              "tau_coast", "read_scale")
#: A rod that never creeps holds any force.
NO_CREEP_HOLD = 1.0e12


def motor_priors(motor: str, role: str, rated_force: float, rated_speed: float) -> dict:
    """``{param: (centre, lo, hi, source)}`` for one joint: a motor class, the joint's role (breakaway / coast priors)
    and its rated force (N; N.m for the yaw) and loaded speed (m/s; rad/s for the yaw) at full duty.

    The speed-vs-load line runs through ``(0, v_max)`` and ``(F_rated, v_rated)``: ``v_max = rho v_rated`` and
    ``F_stall = F_rated / (1 - 1 / rho)``. The VREF limit's centre gives the rated force:
    ``k_f = F_rated / (I_lim - I_idle)`` (the datasheet's full-load current would make ``k_f`` up to 1.3x higher on the
    SLA08: inside the band)."""
    mc = MOTOR_CLASSES[motor]
    src = mc["source"]
    rho, i_idle, i_lim = mc["rho"], mc["i_idle"], mc["i_lim"]
    v_max = rho * float(rated_speed)
    f_stall = float(rated_force) / (1.0 - 1.0 / rho)
    k_f = float(rated_force) / (i_lim - i_idle)
    d0 = k_f * i_idle / (f_stall + k_f * i_idle)
    out = {
        "v_max": (v_max, 0.8 * v_max, 1.2 * v_max, f"{src}; rated speed {rated_speed:g} x rho {rho:.3f}"),
        "dead_band": (d0, COMMON_PRIORS["dead_band"][1], COMMON_PRIORS["dead_band"][2], COMMON_PRIORS["dead_band"][3]),
        "f_stall": (f_stall, 0.7 * f_stall, 1.3 * f_stall, f"{src}; F_rated {rated_force:g} / (1 - 1/rho)"),
        "k_f": (k_f, 0.8 * k_f, 1.35 * k_f, f"{src}; F_rated / (I_lim - I_idle)"),
        "i_idle": (i_idle, 0.5 * i_idle, 2.0 * i_idle, src),
        "i_lim": (i_lim, 0.8 * i_lim, 1.2 * i_lim, f"{src}; the VREF limit at the rating (DESIGN)"),
        "read_scale": COMMON_PRIORS["read_scale"],
    }
    if mc["hold"] is None:
        out["f_hold"] = (NO_CREEP_HOLD, NO_CREEP_HOLD, NO_CREEP_HOLD, f"{src}; no load reaches it in sim: never creeps")
        out["creep"] = (0.0, 0.0, 0.0, "never creeps")
    else:
        hold = float(mc["hold"])
        out["f_hold"] = (hold, 0.5 * hold, hold, f"{src}; the self-lock rating is the most it holds")
        out["creep"] = COMMON_PRIORS["creep"]
    for key, value in ROLE_PRIORS[role].items():
        out[key] = value
    return out


def law_priors(dims) -> dict:
    """``{type: {param: (centre, lo, hi, source)}}`` for the sim plant ``dims`` (``crab_hex_dimensions``): the hip's
    motor class from ``HIP_ACTUATOR_NAME`` (``sla08`` / ``yh8_500``), its rated force and loaded speed from
    ``HIP_ACTUATOR``; the knee a YH8 on ``KNEE_ACTUATOR``; the yaw the Z5D120 on ``YAW_MOTOR`` (cam shaft rad/s)."""
    hip_class = "sla08" if str(dims.HIP_ACTUATOR_NAME).startswith("sla08") else "yh8"
    yaw_speed = float(dims.YAW_MOTOR["speed_rpm"]) * 2.0 * math.pi / 60.0
    return {
        "hip": motor_priors(hip_class, "hip", dims.HIP_ACTUATOR["force_n"], dims.HIP_ACTUATOR["speed_loaded_m_s"]),
        "knee": motor_priors("yh8", "knee", dims.KNEE_ACTUATOR["force_n"], dims.KNEE_ACTUATOR["speed_loaded_m_s"]),
        "yaw": motor_priors("z5d120", "yaw", dims.YAW_MOTOR["torque_nm"], yaw_speed),
    }


def centre_params(priors: dict, shape, device="cpu", dtype=torch.float32) -> dict:
    """Every law parameter at its prior centre, as ``shape`` tensors (one joint type's ``priors``)."""
    return {k: torch.full(shape, float(priors[k][0]), device=device, dtype=dtype) for k in LAW_PARAMS}


def triangular(u: torch.Tensor, lo: float, mode: float, hi: float) -> torch.Tensor:
    """Inverse CDF of the triangular distribution on ``[lo, hi]`` with its mode at ``mode``, for uniforms ``u``."""
    lo, mode, hi = float(lo), float(mode), float(hi)
    if hi <= lo:
        return torch.full_like(u, lo)
    mode = min(max(mode, lo), hi)
    c = (mode - lo) / (hi - lo)
    left = lo + torch.sqrt(u * (hi - lo) * (mode - lo))
    right = hi - torch.sqrt((1.0 - u) * (hi - lo) * (hi - mode))
    return torch.where(u < c, left, right)


# ------------------------------------------------------------------------------------------------ the law
class DutyLaw:
    """One batch of motors, ``(N, J)``: the firmware's command handling, the motor law and the board's reading.

    ``params``: ``{name: (N, J) tensor}`` for every name in :data:`LAW_PARAMS` (written in place by redraws, so an
    alias stays live). Positions are the caller's: :meth:`step` returns the displacement, the caller integrates and
    tells the next step whether the joint sits at a travel limit."""

    def __init__(self, params: dict, travel_limits: bool = True):
        missing = [k for k in LAW_PARAMS if k not in params]
        if missing:
            raise ValueError(f"DutyLaw: missing params {missing}")
        self.p = params
        like = params["v_max"]
        self.shape, self.device, self.dtype = like.shape, like.device, like.dtype
        self.travel_limits = bool(travel_limits)
        z = torch.zeros(self.shape, device=self.device, dtype=self.dtype)
        self.cmd = z.clone()  # the board's command (after its watchdog)
        self.applied = z.clone()  # after the travel limits: what drives
        self.t_cmd = z.clone()  # time since the last SET_DUTY
        self.timed_out = torch.zeros(self.shape, dtype=torch.bool, device=self.device)
        self.v = z.clone()  # motor speed (units/s)
        self.speed = z.clone()  # this step's mean speed, creep included (displacement / dt)
        self.wake = z.clone()  # driver wake time left
        self.brk = z.clone()  # breakaway time left
        self.ramp_t = z.clone()  # driven time since the breakaway ended
        self.phase = z.clone()  # the driver's direction (-1 / 0 asleep / +1)
        self.prev_sign = z.clone()
        self.current = z.clone()  # true current (A), mean over the last step
        self.reading_ma = z.clone()  # the STATUS reading (mA) after the last step
        self._acc = torch.zeros(self.shape, dtype=torch.int64, device=self.device)
        self._seeded = torch.zeros(self.shape, dtype=torch.bool, device=self.device)

    def reset(self, mask=None) -> None:
        """Clear the state where ``mask`` (broadcastable to ``(N, J)``; None = all): a fresh, asleep, just-commanded
        board at rest."""
        m = torch.ones(self.shape, dtype=torch.bool, device=self.device) if mask is None else \
            torch.as_tensor(mask, device=self.device).expand(self.shape)
        for name in ("cmd", "applied", "t_cmd", "v", "speed", "wake", "brk", "ramp_t", "phase", "prev_sign",
                     "current", "reading_ma"):
            getattr(self, name)[m] = 0.0
        self.timed_out[m] = False
        self._acc[m] = 0
        self._seeded[m] = False

    def command(self, duty: torch.Tensor, mask=None) -> None:
        """A SET_DUTY arrives where ``mask`` (broadcastable; None = all): duty in 0.001 steps, clamped to +-1, and the
        watchdog refreshed."""
        q = torch.clamp(torch.round(duty.to(self.dtype) / DUTY_LSB) * DUTY_LSB, -1.0, 1.0)
        q = torch.broadcast_to(q, self.shape)
        if mask is None:
            self.cmd = q.clone()
            self.t_cmd.zero_()
            self.timed_out.zero_()
            return
        m = torch.as_tensor(mask, device=self.device).expand(self.shape)
        self.cmd = torch.where(m, q, self.cmd)
        self.t_cmd = torch.where(m, torch.zeros_like(self.t_cmd), self.t_cmd)
        self.timed_out = self.timed_out & ~m

    def step(self, dt: float, force=None, at_lower=None, at_upper=None) -> torch.Tensor:
        """Advance ``dt`` seconds; returns the displacement ``(N, J)`` (+ = extending / angle up).

        ``force``: the rod's load (+ = the rod pushes; None = no load). ``at_lower`` / ``at_upper``: bool, the joint
        sits at that travel limit (refused only with ``travel_limits``)."""
        p = self.p
        dt = float(dt)
        zero = torch.zeros_like(self.v)
        f = zero if force is None else torch.broadcast_to(force.to(self.dtype), self.shape)
        # --- the board: watchdog, travel limits
        expired = self.t_cmd >= WATCHDOG_S - 1e-9
        self.cmd = torch.where(expired, zero, self.cmd)
        self.timed_out = self.timed_out | expired
        applied = self.cmd
        if self.travel_limits:
            if at_lower is not None:
                applied = torch.where((applied < 0) & at_lower, zero, applied)
            if at_upper is not None:
                applied = torch.where((applied > 0) & at_upper, zero, applied)
        self.applied = applied
        sgn = torch.sign(applied)
        driving = sgn != 0
        start = driving & (sgn != self.prev_sign)
        # a reversal stops the rod first
        v = torch.where(start & (sgn * self.v < 0), zero, self.v)
        at_rest = v.abs() <= 1e-3 * p["v_max"]
        new_phase = start & (sgn != self.phase)
        wake = torch.where(new_phase, torch.full_like(v, WAKE_S), self.wake)
        brk = torch.where(start, torch.where(at_rest, p["t_brk"], zero), self.brk)
        ramp_t = torch.where(start & at_rest, zero, torch.where(start, p["t_ramp"], self.ramp_t))
        self.phase = torch.where(driving, sgn, self.phase)
        # --- the step's time budget: output off (wake), breakaway (energised, static), then driving
        snap = 1e-4 * dt  # float rounding of the timers: a sliver this small is no time at all
        wake = torch.where(wake <= snap, zero, wake)
        brk = torch.where(brk <= snap, zero, brk)
        t_wake = torch.where(driving, torch.minimum(wake, torch.full_like(v, dt)), zero)
        left = torch.where(dt - t_wake <= snap, zero, dt - t_wake)
        t_brk = torch.where(driving, torch.minimum(brk, left), zero)
        active = torch.where(driving, left - t_brk, zero)
        active = torch.where(active <= snap, zero, active)
        self.wake = torch.where(driving, wake - t_wake, zero)
        self.brk = torch.where(driving, brk - t_brk, zero)
        # --- the law
        a = applied.abs()
        d0 = p["dead_band"]
        share = ((a - d0) / (1.0 - d0).clamp_min(1e-6)).clamp(0.0, 1.0)
        v_nl = share * p["v_max"]
        f_lim = p["k_f"] * (p["i_lim"] - p["i_idle"])
        f_eff = torch.minimum(share * p["f_stall"], f_lim)
        f_opp = (sgn * f).clamp_min(0.0)
        frac = torch.where(f_eff > 0, (1.0 - f_opp / f_eff.clamp_min(1e-9)).clamp(0.0, 1.0), zero)
        # the ramp's mean over this step's driven time (exact for the linear ramp): F(s) = s^2 / 2T to T, then s - T/2
        t_r = p["t_ramp"].clamp_min(1e-9)
        ramp_end = torch.where(driving, ramp_t + active, zero)

        def _ramp_integral(s):
            return torch.where(s <= t_r, s * s / (2.0 * t_r), s - 0.5 * t_r)

        has_ramp = p["t_ramp"] > 0
        r_mean = torch.where(has_ramp & (active > 0),
                             (_ramp_integral(ramp_end) - _ramp_integral(ramp_t)) / active.clamp_min(1e-12),
                             torch.ones_like(v))
        r_end = torch.where(has_ramp, (ramp_end / t_r).clamp(0.0, 1.0), torch.ones_like(v))
        self.ramp_t = ramp_end
        v_full = sgn * v_nl * frac
        v_drive = v_full * r_end
        # coast where the output is off or braking (the whole step at duty 0; the wake / breakaway part when driving)
        t_coast = torch.where(driving, t_wake + t_brk, torch.full_like(v, dt))
        tau = p["tau_coast"].clamp_min(1e-6)
        decay = torch.exp(-t_coast / tau)
        dx = v * tau * (1.0 - decay) + v_full * r_mean * active
        v_new = torch.where(active > 0, v_drive, v * decay)
        v_new = torch.where(v_new.abs() <= 1e-3 * p["v_max"], zero, v_new)
        # creep: at duty 0 and at rest, a load past the hold backs the rod off
        over = f.abs() - p["f_hold"]
        creep = torch.where((~driving) & (v_new == 0) & (over > 0), -torch.sign(f) * p["creep"] * over, zero)
        dx = dx + creep * dt
        self.v = v_new
        self.speed = dx / dt
        self.prev_sign = sgn
        # --- current (A): 0 with the output off, the stall current through the breakaway, the law's while driving
        i_low = p["i_idle"] * torch.where(d0 > 0, (a / d0.clamp_min(1e-9)).clamp(max=1.0), torch.ones_like(v))
        i_stall = torch.minimum(p["i_lim"], i_low + share * p["f_stall"] / p["k_f"].clamp_min(1e-9))
        moving = (frac > 0) & (share > 0)
        i_run = torch.where(moving, torch.minimum(p["i_lim"], i_low + f_opp / p["k_f"].clamp_min(1e-9)), i_stall)
        self.current = torch.where(driving, (t_brk * i_stall + active * i_run) / dt, zero)
        self.t_cmd = self.t_cmd + dt
        self._read(dt)
        return dx

    def _read(self, dt: float) -> None:
        """The board's IPROPI reading over ``dt``: ADC counts of ``current * read_scale``, the integer filter once per
        1 ms tick, and the STATUS mA of the last tick."""
        target_ma = self.current * 1000.0 * self.p["read_scale"]
        adc = torch.clamp(torch.round(target_ma / MA_PER_ADC), 0, ADC_MAX).to(torch.int64) * 256
        acc = torch.where(self._seeded, self._acc, adc)
        self._seeded = torch.ones_like(self._seeded)
        for _ in range(max(1, int(round(dt / FW_TICK_S)))):
            acc = acc + torch.div(adc - acc, 1 << IPROPI_SHIFT, rounding_mode="trunc")
        self._acc = acc
        filtered = torch.div(acc + 128, 256, rounding_mode="floor")
        self.reading_ma = torch.div(filtered * MA_NUM, MA_DEN, rounding_mode="floor").to(self.dtype)


# ------------------------------------------------------------------------------------------------ the rod loads
def _signed(magnitude: torch.Tensor, plus: torch.Tensor, minus: torch.Tensor) -> torch.Tensor:
    """``magnitude`` (an analytic ``|dL/dtheta|``) with the sign of the central difference ``plus - minus``."""
    sign = torch.where(plus >= minus, torch.ones_like(magnitude), -torch.ones_like(magnitude))
    return sign * magnitude.clamp_min(1e-4)


def rod_forces(linkage, theta_h, theta_k, tau_h, tau_k, mount=None):
    """Torch twin of ``sh_kin.rod_forces``: the hip and knee rod forces (N, + = the rod pushes / extends) that hold the
    joint torques ``tau_h`` / ``tau_k`` (N.m, the actuator's torque on the joint, left-leg convention for the knee) at
    ``theta_h`` / ``theta_k`` (rad, left convention), through ``linkage`` (``crab_hex_linkage``, the active plant):
    ``tau_k = f_k dLk/dtheta_k`` and ``tau_h = f_h dLh/dtheta_h + f_k dLk/dtheta_h``.

    The moment arms are the linkage's own (``hip_moment_arm`` / ``knee_moment_arm``, magnitudes) with the sign of a
    central difference of its length maps; ``knee_hip_coupling`` is signed (0 on the femur mount)."""
    mount = linkage.DEFAULT_KNEE_MOUNT if mount is None else mount
    h = 1e-4
    a_h = _signed(linkage.hip_moment_arm(theta_h),
                  linkage.hip_actuator_length(theta_h + h), linkage.hip_actuator_length(theta_h - h))
    a_k = _signed(linkage.knee_moment_arm(theta_h, theta_k, mount=mount),
                  linkage.knee_actuator_length(theta_h, theta_k + h, mount=mount),
                  linkage.knee_actuator_length(theta_h, theta_k - h, mount=mount))
    c = linkage.knee_hip_coupling(theta_h, theta_k, mount=mount)
    f_k = tau_k / a_k
    f_h = (tau_h - c * f_k) / a_h
    return f_h, f_k


# ------------------------------------------------------------------------------------------------ the long arc
def arc_half_width(k: float) -> float:
    """``arccos(-K)``: the long arc's half width (rad), where the hip's gain ``dtheta_hip / dtheta_shaft > 0``."""
    return math.acos(-float(k))


def wrap_pi(theta: torch.Tensor) -> torch.Tensor:
    return torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi


def long_arc_twin(theta_shaft: torch.Tensor, k: float) -> torch.Tensor:
    """The long-arc cam angle with the same hip angle: ``theta_hip = atan2(K sin s, 1 + K cos s)``, then
    ``s' = theta_hip + asin(sin(theta_hip) / K)`` (the short branch is ``pi - asin(...)``)."""
    k = float(k)
    th = torch.atan2(k * torch.sin(theta_shaft), 1.0 + k * torch.cos(theta_shaft))
    return th + torch.asin((torch.sin(th) / k).clamp(-1.0, 1.0))


# ------------------------------------------------------------------------------------------------ the action term's
def _sha16(values: torch.Tensor) -> str:
    raw = values.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()[:16]


def duty_seed(env_seed) -> int:
    base = 0 if env_seed is None else int(env_seed)
    return (base + DUTY_SEED_SALT) % (1 << 63)


#: Draw columns per env: every law parameter for each joint of each type (creep takes two: does it creep, how
#: fast), then the duty cap per type, the command delay, and the arc margin per cam. The layout never depends on the
#: draws, so a reset draws the same number of uniforms whatever the priors.
def draw_columns(n_legs: int = 6) -> list[tuple]:
    cols = []
    for typ in TYPES:
        for name in LAW_PARAMS:
            for leg in range(n_legs):
                cols.append((typ, name, leg))
        for leg in range(n_legs):
            cols.append((typ, "creeps", leg))
    for typ in TYPES:
        cols.append(("env", "duty_cap", typ))
    cols.append(("env", "delay_s", 0))
    for leg in range(n_legs):
        cols.append(("env", "arc_margin_rad", leg))
    return cols


class DutyActuator:
    """The duty mode of the crab action term: three :class:`DutyLaw` batches (hips, knees, yaws; ``(N, 6)`` each, leg
    order of the term's joint lists), their per-env draws, the command delay and the long-arc latch.

    The term calls :meth:`on_actions` once per env step (after its history push), :meth:`begin_substep` at the top of
    every ``apply_actions``, :meth:`rod_dlam` in place of the hip and knee slew, :meth:`cam_velocity` in place of the
    cam's slewed velocity target, and :meth:`reset` from its own reset."""

    def __init__(self, num_envs: int, device, env_seed, linkage, physics_dt: float, n_legs: int = 6,
                 priors: dict | None = None, env_priors: dict | None = None):
        self.num_envs, self.device, self.n_legs = int(num_envs), device, int(n_legs)
        self.linkage = linkage
        self.dt = float(physics_dt)
        self.k = float(linkage.dims.YAW_K)
        self.priors = law_priors(linkage.dims) if priors is None else priors
        self.env_priors = ENV_PRIORS if env_priors is None else env_priors
        shape = (self.num_envs, self.n_legs)
        self.laws = {}
        for typ in TYPES:
            params = centre_params(self.priors[typ], shape, device=device)
            self.laws[typ] = DutyLaw(params, travel_limits=typ != "yaw")
        self.duty_cap = torch.ones((self.num_envs, len(TYPES)), device=device)
        self.delay_s = torch.zeros((self.num_envs,), device=device)
        self.arc_margin = torch.full(shape, float(self.env_priors["arc_margin_rad"][0]), device=device)
        self.pending = torch.zeros((self.num_envs, len(TYPES), self.n_legs), device=device)
        self.delivered = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        self.substep = 0
        self.off_arc = torch.zeros((self.num_envs,), dtype=torch.bool, device=device)
        self._knee_dlam = None
        self.columns = draw_columns(self.n_legs)
        self.seed = duty_seed(env_seed)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self.seed)
        self.resets = 0

    # -- draws
    @property
    def arc_limit(self) -> torch.Tensor:
        """``(N, 6)``: ``arccos(-K)`` less each cam's drawn margin."""
        return arc_half_width(self.k) - self.arc_margin

    def redraw(self, env_ids) -> torch.Tensor:
        """Draw every column for ``env_ids`` (in that order) and write them in place; returns the uniforms."""
        ids = torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).cpu()
        u = torch.rand((int(ids.numel()), len(self.columns)), generator=self.gen, dtype=torch.float32)
        dev_ids = ids.to(self.device)
        col = {c: i for i, c in enumerate(self.columns)}
        for typ in TYPES:
            law = self.laws[typ]
            for name in LAW_PARAMS:
                centre, lo, hi, _ = self.priors[typ][name]
                idx = [col[(typ, name, leg)] for leg in range(self.n_legs)]
                vals = triangular(u[:, idx], lo, centre, hi)
                if name == "creep":
                    creeps = u[:, [col[(typ, "creeps", leg)] for leg in range(self.n_legs)]] < CREEP_P
                    vals = torch.where(creeps, vals, torch.zeros_like(vals))
                law.p[name][dev_ids] = vals.to(self.device, law.dtype)
        for t, typ in enumerate(TYPES):
            centre, lo, hi, _ = self.env_priors["duty_cap"]
            self.duty_cap[dev_ids, t] = triangular(u[:, col[("env", "duty_cap", typ)]], lo, centre, hi).to(self.device)
        centre, lo, hi, _ = self.env_priors["delay_s"]
        self.delay_s[dev_ids] = triangular(u[:, col[("env", "delay_s", 0)]], lo, centre, hi).to(self.device)
        centre, lo, hi, _ = self.env_priors["arc_margin_rad"]
        idx = [col[("env", "arc_margin_rad", leg)] for leg in range(self.n_legs)]
        self.arc_margin[dev_ids] = triangular(u[:, idx], lo, centre, hi).to(self.device)
        return u

    # -- the term's hooks
    def reset(self, term, env_ids) -> None:
        """Redraw the reset envs, clear their boards and motors, and put every off-arc cam of theirs on the long arc."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        u = self.redraw(ids)
        mask = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        mask[ids] = True
        for law in self.laws.values():
            law.reset(mask)
        self.pending[ids] = 0.0
        self.delivered[ids] = True
        self.off_arc[ids] = False
        self._place_cams_on_arc(term, ids)
        if self.resets == 0:
            hip, knee, yaw = (self.laws[t].p for t in TYPES)
            print(f"[DUTY] n={int(ids.numel())} seed={self.seed} hip v_max mean {float(hip['v_max'][ids].mean()):.4f} "
                  f"m/s, knee {float(knee['v_max'][ids].mean()):.4f} m/s, yaw {float(yaw['v_max'][ids].mean()):.3f} "
                  f"rad/s; delay mean {1e3 * float(self.delay_s[ids].mean()):.2f} ms; arc limit mean "
                  f"{math.degrees(float(self.arc_limit[ids].mean())):.1f} deg sha16={_sha16(u)} module={__file__}",
                  flush=True)
        self.resets += 1

    def _place_cams_on_arc(self, term, ids) -> None:
        cam_ids = getattr(term, "_cam_shaft_joint_ids", None)
        if not cam_ids or ids.numel() == 0:
            return
        asset = term._asset
        pos = asset.data.joint_pos[ids][:, cam_ids].clone()
        lim = self.arc_limit[ids]
        off = wrap_pi(pos).abs() > lim
        if not bool(off.any()):
            return
        twin = long_arc_twin(pos, self.k)
        twin = torch.maximum(torch.minimum(twin, lim), -lim)
        vel = asset.data.joint_vel[ids][:, cam_ids].clone()
        pos = torch.where(off, twin, pos)
        vel = torch.where(off, torch.zeros_like(vel), vel)
        asset.write_joint_state_to_sim(pos, vel, joint_ids=cam_ids, env_ids=ids)

    def on_actions(self, term) -> None:
        """This env step's duty: the newest clipped action, by type, clamped to the drawn caps; it lands after the
        env's drawn delay (:meth:`begin_substep`)."""
        a = term._action_history_buf[:, -1]
        cols = (term._pitch_action_cols, term._knee_action_cols, term._cam_action_cols)
        for t, c in enumerate(cols):
            if c:
                cap = self.duty_cap[:, t:t + 1]
                self.pending[:, t] = torch.maximum(torch.minimum(a[:, c].clamp(-1.0, 1.0), cap), -cap)
        self.delivered[:] = False
        self.substep = 0
        self.off_arc[:] = False

    def begin_substep(self, term) -> None:
        """Deliver the SET_DUTY of every env whose delay has run out by this substep."""
        due = (~self.delivered) & (self.substep * self.dt + 1e-9 >= self.delay_s)
        if bool(due.any()):
            for t, typ in enumerate(TYPES):
                self.laws[typ].command(self.pending[:, t], due[:, None])
            self.delivered |= due
        self.substep += 1

    def rod_dlam(self, term, which: str, theta_h_live, theta_k_live, knee_mount, dt: float) -> torch.Tensor:
        """The rod-length step of ``which`` (``"hip"`` / ``"knee"``) for this substep. The hip call steps both laws
        (the loads couple them): each rod's load from the previous substep's applied joint torque through the linkage,
        its travel limits at the rod window's ends; the knee call returns the knee's step."""
        if which == "knee":
            out = self._knee_dlam
            self._knee_dlam = None
            return out
        lk = self.linkage
        torque = term._asset.data.applied_torque
        tau_h = torque[:, term._pitch_joint_ids]
        tau_k = torque[:, term._knee_joint_ids] * term._knee_sign
        f_h, f_k = rod_forces(lk, theta_h_live, theta_k_live, tau_h, tau_k, knee_mount)
        f_h = torch.nan_to_num(f_h, nan=0.0, posinf=0.0, neginf=0.0)
        f_k = torch.nan_to_num(f_k, nan=0.0, posinf=0.0, neginf=0.0)
        out = []
        for typ, rod, f, lo, hi in (("hip", term._hip_rod_len, f_h, lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M),
                                    ("knee", term._knee_rod_len, f_k, lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M)):
            eps = 1e-6
            dx = self.laws[typ].step(dt, force=f, at_lower=rod <= lo + eps, at_upper=rod >= hi - eps)
            out.append((rod + dx).clamp(lo, hi) - rod)
        self._knee_dlam = out[1]
        return out[0]

    def cam_velocity(self, term, dt: float) -> torch.Tensor:
        """The cam shafts' velocity target (rad/s) for this substep: the yaw law's mean speed at no load. Also latches
        any cam off its long arc (the live angle, read before this substep's physics)."""
        theta = term._asset.data.joint_pos[:, term._cam_shaft_joint_ids]
        self.off_arc |= (wrap_pi(torch.nan_to_num(theta)).abs() > self.arc_limit).any(dim=1)
        dx = self.laws["yaw"].step(dt)
        return dx / dt

    def off_arc_now(self, term) -> torch.Tensor:
        """``(N,)`` bool: a cam left its long arc during this step, or is off it now."""
        theta = term._asset.data.joint_pos[:, term._cam_shaft_joint_ids]
        now = (wrap_pi(torch.nan_to_num(theta)).abs() > self.arc_limit).any(dim=1)
        return self.off_arc | now


# ------------------------------------------------------------------------------------------------ build / terminate
def build_duty_actuator(action_cfg, term, env, linkage) -> DutyActuator | None:
    """A :class:`DutyActuator` for an action cfg carrying :data:`DUTY_ACTUATOR_ATTR`, else None (the position path:
    nothing is built). Refuses every knob that slews toward a position command or reshapes the slew or the cam
    command (they have no meaning on duty): the rod-speed DR, the stress rod-speed and cam scales, the rod low-pass,
    leg slop's dead zone / breakaway gate, and fault injection."""
    spec = getattr(action_cfg, DUTY_ACTUATOR_ATTR, None)
    if not spec:
        return None
    spec = dict(spec)
    if spec.get("mode") != "duty" or set(spec) - {"mode"}:
        raise ValueError(f"actions.joint_pos.{DUTY_ACTUATOR_ATTR} must be {{'mode': 'duty'}}, got {spec!r}")
    refused = []
    if getattr(action_cfg, "rod_speed_dr", None):
        refused.append("rod_speed_dr (KRABBY_DR_ROD_SPEED)")
    if getattr(action_cfg, "stress_rod_speed_scale", None) is not None:
        refused.append("stress_rod_speed_scale (the stress rod-speed knob)")
    if getattr(action_cfg, "stress_cam_scale", None) is not None:
        refused.append("stress_cam_scale (the stress cam knob)")
    lpf = getattr(action_cfg, "lpf_hz", None)
    if lpf is not None and float(lpf) > 0.0:
        refused.append("lpf_hz (KRABBY_ACTION_LPF_HZ)")
    slop = getattr(action_cfg, "slop_dr", None) or {}
    gate = [k for k in ("deadzone_counts", "breakaway_s", "ramp_s") if slop.get(k) is not None]
    if gate:
        refused.append(f"slop_dr {gate} (the leg-slop slew gate; the duty law has its own breakaway)")
    if getattr(getattr(env, "cfg", None), "fault_inject", None) is not None:
        refused.append("fault_inject (the fault knobs act on the position slew)")
    if refused:
        raise ValueError("KRABBY_ACTION_MODE=duty refuses " + "; ".join(refused))
    n_legs = len(term._pitch_joint_ids)
    if not (n_legs == len(term._knee_joint_ids) == len(term._cam_shaft_joint_ids)):
        raise ValueError("KRABBY_ACTION_MODE=duty needs a hip, a knee and a cam per leg")
    return DutyActuator(term.num_envs, term.device, getattr(env.cfg, "seed", None), linkage,
                        float(env.physics_dt), n_legs=n_legs)


def cam_off_arc(env, action_name: str = "joint_pos") -> torch.Tensor:
    """Termination: a cam left its long arc this step (duty mode; all False without it)."""
    term = env.action_manager.get_term(action_name)
    duty = getattr(term, "_duty", None)
    if duty is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return duty.off_arc_now(term)
