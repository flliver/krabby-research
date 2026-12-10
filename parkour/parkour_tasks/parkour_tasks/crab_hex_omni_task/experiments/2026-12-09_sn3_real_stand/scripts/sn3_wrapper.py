#!/usr/bin/env python3
"""sn3 step 4: the SIM-MATCH L1 action wrapper (rows 4-10) -- the robot's lead servo, in count space, vectorised.

Pure torch (no Isaac): ``N`` envs x 12 joints, columns in the stand action's order 6-17 (hips FL FR ML MR RL RR, then
knees FL FR ML MR RL RR; :data:`JOINTS`). Positions are the robot's ``out`` counts (hips out from the curl switch,
knees out from the curl stop); a knee's map input is ``k = out + 785 - S[leg]`` (:data:`S_KNEE`, climb_file.py's S).

What it models (SIM-MATCH rows 4-10, PLAN section 3; every number cites its row):

* GOALS arrive as T lines (the caller decides when: ~9.2 Hz in step N, once per increment in the scripted replay).
  Each goal is clamped to the envelope (row 4: hips 175..650, knees 175..380, a rising hip's goal <= 755 - L).
* A new goal for a resting joint within ``SKIP`` (6) counts is skipped (row 4: every step-N / step-S move is loaded).
* A started move waits its START DELAY (row 8: T write to motion; loaded fitted to the robot's breakaway times, air
  U(0.2, 0.35) s), then moves at the joint's speed (rows 5-6: interpolated between the air speed and the loaded speed by
  the leg's toe-load fraction, rising and lowering separately), is CUT at its coast estimate before the goal (row 4: the
  per-joint-direction median of stand_drive's COAST_LOADED_SEED, capped at half the distance), then COASTS a drawn real
  coast (row 9: end error spans the air / toes-down / lifted / down regimes), then HOLDS (self-locking rods, row 4).
* A same-direction goal update while driving only moves the goal; a reversed one stops the joint and starts a new move.
* NO-PROGRESS PAUSE (row 10, PLAN section 3): a driven joint showing < 3 counts in its window (0.75 s for a loaded
  breakaway, 0.5 s for a loaded hip starting past 558, 0.5 s otherwise) is paused (PWM 0); it re-drives to its latest
  goal at L every 1.0 s with a fresh delay; it clears when it moves, or when its goal comes back within SKIP; a joint not
  cleared 10 s after its first trip raises ``stop_flag`` (a plant-driven stop). The L1 plant has no force stall: only
  the delay draws can trip (PLAN's known gap).
* The modelled DRIVE PWM for current sense (row 20): 0 before the T write, then a 5-per-10-ms ramp to L
  (row 8) after a T-write latency, L while driven, 0 from the stop; ``driven`` = the T write + DRIVEN_AFTER_S
  (0.234 s, the robot's measured delay; row 20 said 0.12 s, Nick 2026-12-10) to the stop.

It also books the statistics the gates read: per-move drive time (T write to the cut: stand_drive's drive_s), skips,
clamps, pauses (with the far-hip share), re-drives, starts, end errors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MAPS_JSON = HERE.parent / "exports" / "step4" / "maps.json"

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")                 # the sim's leg order (action cols 6-11 / 12-17)
JOINTS = tuple(f"{l}HL" for l in LEGS) + tuple(f"{l}KL" for l in LEGS)
IS_HIP = torch.tensor([True] * 6 + [False] * 6)
LEG_OF_COL = tuple(range(6)) * 2
SIDE = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)                    # right knees: obs / action = -left
BOARD_OF_LEG = {"FL": "FRONT", "FR": "FRONT", "RL": "LEFT", "ML": "LEFT", "RR": "RIGHT", "MR": "RIGHT"}
#: knee strokes S (climb_file.py S, r3_common.S): k = out + 785 - S
S_KNEE = {"FL": 777, "FR": 790, "ML": 792, "MR": 807, "RL": 797, "RR": 812}
KNEE_SWITCH = 785

# ---------------------------------------------------------------------------------------------- row 4: the envelope
HIP_ENV = (175.0, 650.0)
KNEE_ENV = (175.0, 380.0)
HIP_RISE_TOP = 755.0           # a rising hip needs goal + L <= 755 (SD:224-227, 248)
SKIP = 6.0                     # NEAR_LOADED (SD:334): every step-N / step-S move is loaded
L_MAX = 150.0                  # T_L_MAX (SD:377), the cap on the robot and in the sim (Q4)
LOADED_STOP_FRAC = 0.5         # SD:366

# ---------------------------------------------------------------------------------------------- rows 5-6: speeds
HIP_RATED_CPS = 26.6 * 5.27336    # 140.3 counts/s (hw1124 rated rod speed x counts/mm)
KNEE_RATED_CPS = 33.5 * 5.33      # 178.6
#: training ranges, fractions of rated (SIM-MATCH rows 5-6)
LOADED_UP_FRAC = {"hip": (0.08, 0.65), "knee": (0.15, 0.45)}
#: loaded lowering (row 5: hips 60-98 c/s at L 110; knees 64-82, moves.csv RUN-SU downs)
LOADED_DOWN_FRAC = {"hip": (0.43, 0.70), "knee": (0.36, 0.46)}
AIR_FRAC_L110 = (0.5, 0.75)
AIR_FRAC_L150 = {"hip": (0.75, 0.9), "knee": (0.6, 0.75)}

# ---------------------------------------------------------------------------------------------- row 8: start delays
#: loaded, L 110 (and every knee): 0.18 + lognormal(median 0.09, sigma 0.62) -> median 0.27, p90 0.38 s, P1:17-21
LOADED_DELAY_110 = (0.18, 0.09, 0.62)
#: loaded hips at L 150: 0.30 + lognormal(median 0.16, sigma 0.30) -> median 0.46, ~0.39-0.53 (n 4, P1)
LOADED_DELAY_150_HIP = (0.30, 0.16, 0.30)
AIR_DELAY = (0.20, 0.35)
LOAD_FRAC_LOADED = 0.15        # toe-load fraction at or above which a start counts as loaded

# ---------------------------------------------------------------------------------------------- row 9: coast
#: stand_drive COAST_LOADED_SEED (SD:359-365), verbatim; the estimate = median of the last 3
COAST_LOADED_SEED = {
    "FLHL+": [1, 1, 1, 1, 0], "FLHL-": [5, 5, 4, 5, 5], "FLKL+": [0, 0, 0], "FLKL-": [15],
    "FRHL+": [2, 1, 0, 1, 1], "FRHL-": [5, 5, 6, 7, 7], "FRKL+": [0, -1, -1, -2], "FRKL-": [12],
    "MLHL+": [7, 3, 3, 5, 4], "MLHL-": [8, 10, 7, 7, 7], "MLKL+": [1, 0, 1, 2, 1], "MLKL-": [11],
    "MRHL+": [2, 4, 2, 3, 3], "MRHL-": [7, 8, 8, 7, 8], "MRKL+": [1, 1, 1, 1], "MRKL-": [13],
    "RLHL+": [0, 1, 1, 0, 0], "RLHL-": [7, 8, 8, 7, 7], "RLKL+": [2, 2, 3], "RLKL-": [14],
    "RRHL+": [1, 2, 1, 1, 0], "RRHL-": [9, 8, 10, 8, 10], "RRKL+": [4, 6, 6, 3, 3], "RRKL-": [7, 13]}
COAST_LOADED_CLIP = (0.0, 9.0)   # SD's COAST_LOADED_CLIP (loaded 0-9, the docstring at SD:2241); ASSUMED value
#: end error (real coast - estimate) per regime, uniform (row 9, IO-MAP section 3 item 5)
END_ERR_AIR_UP = (4.0, 13.0)       # up 1 in the air: +4..+13 over
END_ERR_TOUCH_UP = (-3.0, 9.0)     # toes down, belly still on the table: -3..+9
END_ERR_LIFT_UP = (-4.0, 3.0)      # lifted: -4..+3
END_ERR_DOWN = {"hip": (-2.0, 5.0), "knee": (1.0, 11.0)}   # downs: knees mostly 1-11 past
LOAD_FRAC_LIFTED = 0.7

# ---------------------------------------------------------------------------------------------- row 10: the pause rule
NP_MIN = 3.0
NP_WINDOW = 0.5
NP_WINDOW_LOADED_BREAKAWAY = 0.75
NP_WINDOW_HIP_FAR = 0.5
HIP_C_MAX = 558.0
REDRIVE_S = 1.0
CLEAR_S = 10.0

# ---------------------------------------------------------------------------------------------- row 20: drive PWM
PWM_RAMP_PER_S = 500.0         # 5 PWM per 10 ms (row 8)
#: driven = |PWM| >= 60 = from the T write + this delay to the stop. Row 20 says 0.12 s; Nick 2026-12-10: use the robot's
#: measured delay -- fw3 frames_joint, T write (record t0) to the joint's first EN 1 and |pwm_fw| >= 60 frame, median
#: 0.234 s (n 414 moves, p10 0.203, p90 0.281; front 0.218, LEFT/RIGHT 0.235). Modelled as a T-write latency before
#: the 5-per-10-ms ramp, so the ramp still crosses 60 exactly at DRIVEN_AFTER_S.
DRIVEN_AFTER_S = 0.234
PWM_LATENCY_S = DRIVEN_AFTER_S - 60.0 / PWM_RAMP_PER_S

IDLE, WAIT, MOVE, COAST, PAUSED = 0, 1, 2, 3, 4
STATE_NAMES = ("idle", "wait", "move", "coast", "paused")


def coast_est_table() -> torch.Tensor:
    """(12, 2) coast estimates, column 0 = rising (+), 1 = lowering (-): median of the seed's last 3, clipped."""
    out = torch.zeros(12, 2)
    for c, j in enumerate(JOINTS):
        for d, s in enumerate(("+", "-")):
            xs = sorted(COAST_LOADED_SEED[j + s][-3:])
            med = xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
            out[c, d] = min(max(float(med), COAST_LOADED_CLIP[0]), COAST_LOADED_CLIP[1])
    return out


# ============================================================================================== count <-> action maps
class CountMaps:
    """Torch interpolation of the step-4 export maps (``maps.json``: hip counts 0..1069, knee k 0..785, 1-count rows).
    ``out_to_action``: (N, 12) out counts -> (N, 12) raw stand actions (right knees negated, as the env takes them);
    ``out_to_obs``: (N, 12) -> joint-position obs columns (angle - default; right knees negated)."""

    def __init__(self, device="cpu", maps_json: Path = MAPS_JSON):
        m = json.loads(Path(maps_json).read_text())
        if m.get("schema") != "sn3-maps-v0":
            raise ValueError(f"{maps_json}: schema {m.get('schema')!r}")
        hip = torch.tensor([r[1] for r in m["hip"]["rows"]], dtype=torch.float64)
        knee = torch.tensor([r[1] for r in m["knee"]["rows"]], dtype=torch.float64)
        self.hip_tab = hip.to(device)
        self.knee_tab = knee.to(device)
        self.hip_default = float(m["hip"]["default_rad"])
        self.knee_default_left = float(m["knee"]["default_left_rad"])
        self.device = device
        self.k_shift = torch.tensor([0.0] * 6 + [KNEE_SWITCH - S_KNEE[l] for l in LEGS], dtype=torch.float64,
                                    device=device)
        self.side = torch.tensor([1.0] * 6 + list(SIDE), dtype=torch.float64, device=device)
        self.is_hip = IS_HIP.to(device)

    @staticmethod
    def _interp(tab, x):
        n = tab.numel() - 1
        x = x.clamp(0.0, float(n))
        i0 = x.floor().clamp(max=n - 1).long()
        f = x - i0.to(x.dtype)
        return tab[i0] * (1.0 - f) + tab[i0 + 1] * f

    def angles_left(self, out):
        """(N, 12) out -> (N, 12) joint angles, rad (hips; knees LEFT convention)."""
        out = out.to(torch.float64)
        hip = self._interp(self.hip_tab, out)
        knee = self._interp(self.knee_tab, out + self.k_shift)
        return torch.where(self.is_hip, hip, knee)

    def out_to_action(self, out):
        a = self.angles_left(out)
        default = torch.where(self.is_hip, torch.full_like(a, self.hip_default), torch.full_like(a, self.knee_default_left))
        return ((a - default) / 0.25 * self.side).to(torch.float32)

    def out_to_obs(self, out):
        a = self.angles_left(out)
        default = torch.where(self.is_hip, torch.full_like(a, self.hip_default), torch.full_like(a, self.knee_default_left))
        return ((a - default) * self.side).to(torch.float32)

    def action_to_out(self, act):
        """(N, 12) raw stand actions -> out counts (inverse by bisection on the monotone tables)."""
        act = act.to(torch.float64) * self.side
        default = torch.where(self.is_hip, torch.full_like(act, self.hip_default),
                              torch.full_like(act, self.knee_default_left))
        target = default + 0.25 * act
        lo = torch.zeros_like(target)
        hi_h = torch.full_like(target, float(self.hip_tab.numel() - 1))
        hi_k = torch.full_like(target, float(self.knee_tab.numel() - 1))
        hi = torch.where(self.is_hip, hi_h, hi_k)
        # hips: angle rises with counts; knees: left angle falls with k
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            hip_a = self._interp(self.hip_tab, mid)
            knee_a = self._interp(self.knee_tab, mid)
            below = torch.where(self.is_hip, hip_a < target, knee_a > target)
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        x = 0.5 * (lo + hi)
        return (x - self.k_shift).to(torch.float32)


# ============================================================================================== the wrapper
class LeadServo:
    """The lead servo for ``n`` envs x 12 joints. All per-env-joint parameters are (n, 12) tensors the caller sets
    (``set_params``); ``reset(ids, out0)`` starts an episode; ``set_goals`` writes a T line; ``step(dt, load_frac)``
    advances one tick and returns the position (continuous out counts; the caller quantises for the obs)."""

    def __init__(self, n: int, device="cpu", seed: int = 0):
        self.n = int(n)
        self.device = device
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed) + 0x736E3377)        # b"sn3w"
        z = lambda: torch.zeros((self.n, 12), dtype=torch.float32, device=device)  # noqa: E731
        zb = lambda: torch.zeros((self.n, 12), dtype=torch.bool, device=device)    # noqa: E731
        self.is_hip = IS_HIP.to(device).expand(self.n, 12)
        self.leg_of_col = torch.tensor(LEG_OF_COL, device=device)
        self.ce_tab = coast_est_table().to(device)
        # parameters (per episode)
        self.L = torch.full((self.n, 12), 110.0, device=device)
        self.v_air = z()
        self.v_up = z()
        self.v_down = z()
        # state
        self.out = z()
        self.goal = z()
        self.has_goal = zb()
        self.state = torch.zeros((self.n, 12), dtype=torch.long, device=device)
        self.dir = z()
        self.delay = z()
        self.window = z()
        self.t_wait = z()
        self.t_drive = z()
        self.coast_est = z()
        self.coast_left = z()
        self.start_out = z()
        self.t_pause = z()          # time since the joint's first trip (pause episode), < 0 = not paused
        self.t_retry = z()
        self.pwm = z()
        self.stop_flag = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.reset_stats()

    # ------------------------------------------------------------------ parameters
    def set_params(self, ids, *, L=None, v_air=None, v_up=None, v_down=None):
        for name, val in (("L", L), ("v_air", v_air), ("v_up", v_up), ("v_down", v_down)):
            if val is not None:
                getattr(self, name)[ids] = torch.as_tensor(val, dtype=torch.float32, device=self.device)
        if L is not None and bool((self.L > L_MAX).any()):
            raise ValueError(f"L above the cap {L_MAX}")

    def draw_params(self, ids, *, L=150.0):
        """Training draws (SIM-MATCH rows 5-7): per env x joint, loaded up / down and air speeds, counts/s."""
        k = int(torch.as_tensor(ids).numel()) if not isinstance(ids, slice) else self.n
        u = torch.rand((k, 12, 3), generator=self.gen).to(self.device)
        hip = IS_HIP.to(self.device).expand(k, 12)
        rated = torch.where(hip, torch.full((k, 12), HIP_RATED_CPS, device=self.device),
                            torch.full((k, 12), KNEE_RATED_CPS, device=self.device))

        def rng(r_hip, r_knee, x):
            lo = torch.where(hip, torch.full_like(x, r_hip[0]), torch.full_like(x, r_knee[0]))
            hi = torch.where(hip, torch.full_like(x, r_hip[1]), torch.full_like(x, r_knee[1]))
            return lo + (hi - lo) * x

        v_up = rated * rng(LOADED_UP_FRAC["hip"], LOADED_UP_FRAC["knee"], u[..., 0])
        v_down = rated * rng(LOADED_DOWN_FRAC["hip"], LOADED_DOWN_FRAC["knee"], u[..., 1])
        if float(L) >= 150.0:
            v_air = rated * rng(AIR_FRAC_L150["hip"], AIR_FRAC_L150["knee"], u[..., 2])
        else:
            v_air = rated * rng(AIR_FRAC_L110, AIR_FRAC_L110, u[..., 2])
        self.set_params(ids, L=torch.full((k, 12), float(L)), v_air=v_air, v_up=v_up, v_down=v_down)
        return {"v_up": v_up, "v_down": v_down, "v_air": v_air}

    # ------------------------------------------------------------------ episode
    def reset_stats(self):
        n, d = self.n, self.device
        self.stats = {
            "starts": torch.zeros((n, 12), dtype=torch.long, device=d),
            "starts_loaded": torch.zeros((n, 12), dtype=torch.long, device=d),
            "skips": torch.zeros((n, 12), dtype=torch.long, device=d),
            "clamps": torch.zeros((n, 12), dtype=torch.long, device=d),
            "pauses": torch.zeros((n, 12), dtype=torch.long, device=d),
            "pauses_far_hip": torch.zeros((n, 12), dtype=torch.long, device=d),
            "redrives": torch.zeros((n, 12), dtype=torch.long, device=d),
            "drive_s_sum": torch.zeros((n, 12), device=d),
            "cuts": torch.zeros((n, 12), dtype=torch.long, device=d),
            "delay_sum": torch.zeros((n, 12), device=d),
            # AUDIT-TRAIL 21 diagnostics (no effect on the plant): driven ticks, and those where fw3's ramp target
            # min(|error|, L) would sit below the modelled PWM / below 60
            "driven_ticks": torch.zeros((n, 12), dtype=torch.long, device=d),
            "driven_ticks_err_lt_pwm": torch.zeros((n, 12), dtype=torch.long, device=d),
            "driven_ticks_err_lt_60": torch.zeros((n, 12), dtype=torch.long, device=d),
        }

    def reset(self, ids, out0):
        ids = torch.as_tensor(ids, device=self.device).long() if not isinstance(ids, slice) else ids
        out0 = torch.as_tensor(out0, dtype=torch.float32, device=self.device)
        self.out[ids] = out0
        self.goal[ids] = out0
        self.has_goal[ids] = False
        for name in ("state",):
            getattr(self, name)[ids] = IDLE
        for name in ("dir", "delay", "window", "t_wait", "t_drive", "coast_est", "coast_left", "start_out",
                     "t_retry", "pwm"):
            getattr(self, name)[ids] = 0.0
        self.t_pause[ids] = -1.0
        self.stop_flag[ids] = False
        for v in self.stats.values():
            v[ids] = 0

    # ------------------------------------------------------------------ draws
    def _lognormal(self, shape, base, median, sigma):
        z = torch.randn(shape, generator=self.gen)
        return (base + median * torch.exp(sigma * z)).to(self.device)

    def _draw_delay(self, mask, loaded):
        """Start delays for the joints in ``mask`` (row 8): loaded ones from the fitted lognormals (hips at L 150 their
        own class), air ones U(0.2, 0.35)."""
        shape = (self.n, 12)
        d110 = self._lognormal(shape, *LOADED_DELAY_110)
        d150 = self._lognormal(shape, *LOADED_DELAY_150_HIP)
        air = AIR_DELAY[0] + (AIR_DELAY[1] - AIR_DELAY[0]) * torch.rand(shape, generator=self.gen).to(self.device)
        hip150 = self.is_hip & (self.L >= 150.0)
        loaded_d = torch.where(hip150, d150, d110)
        d = torch.where(loaded, loaded_d, air)
        return torch.where(mask, d, self.delay)

    def _window(self, loaded):
        far = self.is_hip & loaded & (self.out > HIP_C_MAX)
        w = torch.where(loaded, torch.full_like(self.out, NP_WINDOW_LOADED_BREAKAWAY), torch.full_like(self.out, NP_WINDOW))
        return torch.where(far, torch.full_like(w, NP_WINDOW_HIP_FAR), w)

    def _start(self, mask, loaded):
        """Start a move (T write) on ``mask``: direction, delay, window, coast estimate (capped at half the distance)."""
        err = self.goal - self.out
        d = torch.sign(err)
        self.dir = torch.where(mask, d, self.dir)
        self.delay = self._draw_delay(mask, loaded)
        self.window = torch.where(mask, self._window(loaded), self.window)
        col = (d < 0).long()
        ce = torch.gather(self.ce_tab.expand(self.n, 12, 2), 2, col.unsqueeze(-1)).squeeze(-1)
        ce = torch.minimum(ce, LOADED_STOP_FRAC * err.abs())
        self.coast_est = torch.where(mask, ce, self.coast_est)
        self.t_wait = torch.where(mask, torch.zeros_like(self.t_wait), self.t_wait)
        self.t_drive = torch.where(mask, torch.zeros_like(self.t_drive), self.t_drive)
        self.start_out = torch.where(mask, self.out, self.start_out)
        self.state = torch.where(mask, torch.full_like(self.state, WAIT), self.state)
        self.stats["starts"] += mask.long()
        self.stats["starts_loaded"] += (mask & loaded).long()
        self.stats["delay_sum"] += torch.where(mask, self.delay, torch.zeros_like(self.delay))

    # ------------------------------------------------------------------ T lines
    def clamp_goals(self, goal):
        """Row 4's envelope, per joint with its L; returns (clamped, was_clamped)."""
        goal = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
        lo = torch.where(self.is_hip, torch.full_like(goal, HIP_ENV[0]), torch.full_like(goal, KNEE_ENV[0]))
        hi = torch.where(self.is_hip, torch.full_like(goal, HIP_ENV[1]), torch.full_like(goal, KNEE_ENV[1]))
        rising_hip = self.is_hip & (goal > self.out)
        hi = torch.where(rising_hip, torch.minimum(hi, HIP_RISE_TOP - self.L), hi)
        g = torch.maximum(torch.minimum(goal, hi), lo)
        return g, (g != goal)

    def set_goals(self, goal, env_mask, loaded_now):
        """One T line for the envs in ``env_mask`` (N,): the 12 goals (out counts), clamped. ``loaded_now`` (N, 12)
        bool: the joint's leg carries load (decides the delay class and window of a start)."""
        em = torch.as_tensor(env_mask, device=self.device).bool().unsqueeze(-1).expand(self.n, 12)
        g, clamped = self.clamp_goals(goal)
        self.stats["clamps"] += (clamped & em).long()
        self.goal = torch.where(em, g, self.goal)
        self.has_goal |= em
        err = self.goal - self.out
        far = err.abs() > SKIP
        driving = (self.state == WAIT) | (self.state == MOVE)
        same_dir = torch.sign(err) == self.dir
        beyond_cut = (err * self.dir) > self.coast_est
        # a driving joint: same direction and still beyond its cut -> keep going (only the goal moved)
        keep = em & driving & same_dir & beyond_cut
        # a driving joint reversed or inside its cut -> stop now (no coast), then maybe a new start below
        stop = em & driving & ~keep
        self.state = torch.where(stop, torch.full_like(self.state, IDLE), self.state)
        self.pwm = torch.where(stop, torch.zeros_like(self.pwm), self.pwm)
        # a paused joint: goal back within the skip zone clears it
        paused = self.state == PAUSED
        clear = em & paused & ~far
        self.state = torch.where(clear, torch.full_like(self.state, IDLE), self.state)
        self.t_pause = torch.where(clear, torch.full_like(self.t_pause, -1.0), self.t_pause)
        # resting joints (idle, or coasting: the next T line re-plans from where it is)
        resting = em & ((self.state == IDLE) | stop)
        skip = resting & ~far
        self.stats["skips"] += (skip & (err.abs() > 0.5)).long()
        start = resting & far
        self._start(start, loaded_now)

    # ------------------------------------------------------------------ one tick
    def step(self, dt: float, load_frac):
        """Advance ``dt`` s. ``load_frac`` (N, 6) per leg, toe load / (body weight / 6), clamped 0..1. Returns ``out``."""
        lf = torch.as_tensor(load_frac, dtype=torch.float32, device=self.device).clamp(0.0, 1.0)
        lf12 = lf[:, self.leg_of_col]
        loaded = lf12 >= LOAD_FRAC_LOADED
        dt = float(dt)
        st = self.state
        # --- WAIT: the start delay (driven: the PWM ramps); no progress inside its window -> pause
        wait = st == WAIT
        self.t_wait = torch.where(wait, self.t_wait + dt, self.t_wait)
        go = wait & (self.t_wait >= self.delay) & (self.delay <= self.window)
        trip = wait & (self.t_wait >= self.window) & (self.delay > self.window)
        self.state = torch.where(go, torch.full_like(st, MOVE), self.state)
        # --- MOVE
        move = self.state == MOVE
        v_load = torch.where(self.dir > 0, self.v_up, self.v_down)
        # SIM-MATCH row 5: the loaded speed applies once the leg carries load; between first touch and the lifted
        # regime (the coast regimes' bounds, row 9) the speed ramps from the air speed to the loaded one
        w = ((lf12 - LOAD_FRAC_LOADED) / (LOAD_FRAC_LIFTED - LOAD_FRAC_LOADED)).clamp(0.0, 1.0)
        v = self.v_air + (v_load - self.v_air) * w
        step = torch.where(move, self.dir * v * dt, torch.zeros_like(v))
        # the cut: J0 at the coast estimate before the goal
        rem = (self.goal - self.out) * self.dir - self.coast_est
        step = torch.where(move, self.dir * torch.minimum(v * dt, rem.clamp(min=0.0)), step)
        self.out = self.out + step
        cut = move & (((self.goal - self.out) * self.dir - self.coast_est) <= 1e-4)
        # --- the real coast (row 9), drawn at the cut from the leg's load regime
        u = torch.rand((self.n, 12), generator=self.gen).to(self.device)
        up = self.dir > 0

        def U(r, x):
            return r[0] + (r[1] - r[0]) * x

        e_up = torch.where(lf12 < LOAD_FRAC_LOADED, U(END_ERR_AIR_UP, u),
                           torch.where(lf12 < LOAD_FRAC_LIFTED, U(END_ERR_TOUCH_UP, u), U(END_ERR_LIFT_UP, u)))
        e_down = torch.where(self.is_hip, U(END_ERR_DOWN["hip"], u), U(END_ERR_DOWN["knee"], u))
        end_err = torch.where(up, e_up, e_down)
        coast = self.coast_est + end_err
        self.coast_left = torch.where(cut, coast, self.coast_left)
        self.stats["drive_s_sum"] += torch.where(cut, self.t_drive + dt, torch.zeros_like(self.t_drive))
        self.stats["cuts"] += cut.long()
        self.state = torch.where(cut, torch.full_like(self.state, COAST), self.state)
        # --- COAST: forward at the move speed until the drawn coast is used up; a negative coast steps back at once
        coast_m = (self.state == COAST) & ~cut
        fwd = coast_m & (self.coast_left > 0)
        c_step = torch.minimum(v * dt, self.coast_left.clamp(min=0.0))
        self.out = self.out + torch.where(fwd, self.dir * c_step, torch.zeros_like(c_step))
        self.coast_left = torch.where(fwd, self.coast_left - c_step, self.coast_left)
        back = coast_m & (self.coast_left < 0)
        self.out = self.out + torch.where(back, self.dir * self.coast_left, torch.zeros_like(self.out))
        self.coast_left = torch.where(back, torch.zeros_like(self.coast_left), self.coast_left)
        done = coast_m & (self.coast_left <= 1e-6)
        self.state = torch.where(done, torch.full_like(self.state, IDLE), self.state)
        # --- the pause (row 10)
        first = trip & (self.t_pause < 0)
        self.stats["pauses"] += first.long()
        self.stats["pauses_far_hip"] += (first & self.is_hip & (self.start_out > HIP_C_MAX)).long()
        self.stats["redrives"] += (trip & ~first).long()
        self.t_pause = torch.where(first, torch.zeros_like(self.t_pause), self.t_pause)
        self.state = torch.where(trip, torch.full_like(self.state, PAUSED), self.state)
        self.t_retry = torch.where(trip, torch.zeros_like(self.t_retry), self.t_retry)
        paused = self.state == PAUSED
        self.t_pause = torch.where(self.t_pause >= 0, self.t_pause + dt, self.t_pause)
        self.t_retry = torch.where(paused, self.t_retry + dt, self.t_retry)
        cleared = (self.state == MOVE) & (self.t_pause >= 0)
        self.t_pause = torch.where(cleared, torch.full_like(self.t_pause, -1.0), self.t_pause)
        self.stop_flag |= (paused & (self.t_pause >= CLEAR_S)).any(dim=1)
        retry = paused & (self.t_retry >= REDRIVE_S)
        self._start(retry, torch.ones_like(retry))      # a re-drive is a loaded breakaway move (PLAN section 3)
        self.stats["starts"] -= retry.long()            # re-drives are counted apart
        self.stats["starts_loaded"] -= retry.long()
        # --- time and the modelled drive PWM
        driving = (self.state == WAIT) | (self.state == MOVE)
        self.t_drive = torch.where(driving, self.t_drive + dt, self.t_drive)
        self.pwm = torch.where(driving, torch.minimum(self.L, (PWM_RAMP_PER_S * (self.t_drive - PWM_LATENCY_S)).clamp_min(0.0)), torch.zeros_like(self.pwm))
        dv = self.driven()
        e_abs = (self.goal - self.out).abs()
        self.stats["driven_ticks"] += dv.long()
        self.stats["driven_ticks_err_lt_pwm"] += (dv & (e_abs < self.pwm)).long()
        self.stats["driven_ticks_err_lt_60"] += (dv & (e_abs < 60.0)).long()
        return self.out

    def driven(self):
        """(N, 12) EN 1 and |PWM| >= 60: the T write + DRIVEN_AFTER_S to the stop."""
        return ((self.state == WAIT) | (self.state == MOVE)) & (self.t_drive >= DRIVEN_AFTER_S)

    def quantised(self):
        return torch.round(self.out)
