#!/usr/bin/env python3
"""Leg-slop campaign (``2026-11-30_leg_slop``) D4: the stand net's inputs built the way the ROBOT RUNNER builds them.

SOURCE OF TRUTH (read only; not on this branch): commit ``f8699f9f`` (branch ``stand-net-robot-runner``),

* ``parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/obs.py``
  (``Pins``, ``PRIV_TAIL``, ``ObsBuilder.frame / priv / heights / build``),
* ``.../runner/snr/layout.py`` (the 1149-wide column map),
* ``.../runner/config/runner_settings.json`` (``imu_mode`` "zeros", ``joint_vel`` "zero", ``last_action_cams`` "net",
  ``action_delay`` 0, ``tile_flags`` [0, 1]),
* ``.../runner/snr/runner.py`` (``net_step``: the row is built from ``h_prev`` = the limiter state BEFORE this step's
  limiter update; ``reset_net`` resets the limiter and the builder together = an episode start).

Every constant below is frozen from those files at that commit; ``tests/unit/test_sh_runner_obs.py`` compares this
module column by column with rows the runner's own ``ObsBuilder`` produced (fixture
``tests/unit/fixtures/sh_runner_obs_parity.npz``, made once by ``tests/unit/fixtures/gen_sh_runner_obs_parity.py``
from a ``git archive f8699f9f`` extraction; the runner is never imported at test time).

WHAT :class:`RunnerObs` WRITES (a NEW tensor; the caller's obs is never written), on every row:

* in the current frame (cols 0-88) AND in each of the 10 history frames (cols ``259 + 89 j + c``):
  IMU 0-4 = 0 when ``imu_mode == "zeros"`` (untouched when ``"live"``); commands 5-10 = 0; tile flags 11-12 = (0, 1);
  lin vel 13-14 = 0; 15-16 = 0 (``sh_core.stand_net_input`` then writes the CURRENT frame's col 15 as today); hip-yaw
  and cam positions 17-28 = 0; all 24 joint velocities 41-64 = 0; the contact proxy 83-88 = -0.5 (the runner's raw
  ``Pins.proxy``; the stand mask writes the same -0.5 after the estimate, so with mask 1 it is a no-op, with mask 0 it
  is the runner's row);
* heights 89-196 = ``clip(h_body - 0.3, -1, 1)``, all 108 equal, per env, refreshed at an env's episode start and every
  5 steps of that episode after it (the runner's ``ObsBuilder.step_count % 5``, counted from ``reset``), held between;
* priv_explicit 197-205 = 0 (the runner's lin vel x 2, lin vel z x 2, zeros);
* priv_latent 206-258 = mass 88.5, CoM (0, 0, 0), friction 1.0, ``PRIV_TAIL`` (48 values).
  (``sn_common.stand_net_input`` then writes the estimate over ``[p0, p1)`` -- [207, 216) on the stand net's estimator
  cfg -- on the runner's row and here alike.)

Left as the env gives them: hip / knee angles 29-40, last action 65-82 (frame and history).

Idempotent within a step: the per-env heights state advances only when ``step_id`` changes, so a harness that builds
the stand-net input twice in one env step gets the same synthesized values both times.

Stdlib at import (``sh_core`` loads this lazily, post-Kit); torch inside the methods.
"""
from __future__ import annotations

#: the runner commit these constants are frozen from
SOURCE = "f8699f9f"
RUNNER_DIR = "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner"
SOURCE_FILES = (f"{RUNNER_DIR}/snr/obs.py", f"{RUNNER_DIR}/snr/layout.py", f"{RUNNER_DIR}/config/runner_settings.json",
                f"{RUNNER_DIR}/snr/runner.py")

#: the arming variable (unset / blank = off)
ENV_VAR = "SH_RUNNER_OBS"
IMU_MODES = ("zeros", "live")

# ------------------------------------------------------------------ layout.py @ f8699f9f
OBS_BUF = 89
N_HEIGHTS = 108
HEIGHTS0 = OBS_BUF                       # 89..196
PRIV_EXPLICIT0 = HEIGHTS0 + N_HEIGHTS    # 197..205
PRIV_LATENT0 = PRIV_EXPLICIT0 + 9        # 206..258
HIST0 = PRIV_LATENT0 + 53                # 259
N_HIST = 10
NUM_OBS = HIST0 + N_HIST * OBS_BUF       # 1149
ANG_VEL = (0, 1, 2)
ROLL_PITCH = (3, 4)
COMMANDS = (5, 6, 7, 8, 9, 10)           # yaw-rate cmd, facing x2, command x3
TILE_FLAGS = (11, 12)
LIN_VEL = (13, 14)
CLOCK = (15, 16)
HIP_YAW_POS = tuple(17 + 2 * i for i in range(6))
CAM_POS = tuple(18 + 2 * i for i in range(6))
HIP_POS = tuple(29 + i for i in range(6))
KNEE_POS = tuple(35 + i for i in range(6))
JOINT_VEL0 = 41                          # 41..64
LAST_ACTION0 = 65                        # 65..82
PROXY0 = 83                              # 83..88
assert NUM_OBS == 1149

# ------------------------------------------------------------------ obs.py Pins defaults @ f8699f9f
#: priv_latent cols 211..258 (stiffness / damping ratios), obs.py ``PRIV_TAIL``
PRIV_TAIL = tuple([-1.0, 0.0] * 6 + [0.0] * 12 + [-1.0] * 12 + [0.0] * 12)
assert len(PRIV_TAIL) == 48
PINS = {"height_offset": -0.3, "height_bias": 0.0, "lin_vel": (0.0, 0.0), "lin_vel_z": 0.0, "mass_kg": 88.5,
        "com": (0.0, 0.0, 0.0), "friction": 1.0, "tile_flags": (0.0, 1.0), "commands": (0.0,) * 6,
        "hist_col15": 0.0, "proxy": -0.5, "yaw_cam_pos": 0.0}
#: runner_settings.json @ f8699f9f (the keys ObsBuilder reads; imu_mode is the one D4 lets a run choose)
SETTINGS = {"imu_mode": "zeros", "joint_vel": "zero", "last_action_cams": "net", "action_delay": 0,
            "tile_flags": [0.0, 1.0]}
HEIGHT_REFRESH_STEPS = 5
HEIGHT_CLIP = 1.0


def frame_values(imu_mode: str) -> dict:
    """``{frame column: value}`` the runner synthesizes in a CURRENT frame (col 15 included as the runner's 0)."""
    if imu_mode not in IMU_MODES:
        raise ValueError(f"imu_mode must be one of {IMU_MODES}, got {imu_mode!r}")
    p = PINS
    v = {}
    if imu_mode == "zeros":
        for c in ANG_VEL + ROLL_PITCH:
            v[c] = 0.0                                   # imu None -> f[0:5] stay 0
    for c, x in zip(COMMANDS, p["commands"]):
        v[c] = float(x)
    for c, x in zip(TILE_FLAGS, p["tile_flags"]):
        v[c] = float(x)
    for c, x in zip(LIN_VEL, p["lin_vel"]):
        v[c] = float(x) * 2.0
    v[CLOCK[0]] = 0.0
    v[CLOCK[1]] = 0.0
    for c in HIP_YAW_POS + CAM_POS:
        v[c] = float(p["yaw_cam_pos"])
    for c in range(JOINT_VEL0, JOINT_VEL0 + 24):         # joint_vel "zero": all 24 (cams, yaws, hips, knees)
        v[c] = 0.0
    for c in range(PROXY0, PROXY0 + 6):
        v[c] = float(p["proxy"])
    return v


def history_frame_values(imu_mode: str) -> dict:
    """The same for a HISTORY frame: the runner pushes the frame with col 15 = ``hist_col15``."""
    v = frame_values(imu_mode)
    v[CLOCK[0]] = float(PINS["hist_col15"])
    return v


def priv_values() -> dict:
    """``{row column: value}`` for priv_explicit (197-205) and priv_latent (206-258), obs.py ``ObsBuilder.priv``."""
    p = PINS
    pe = [float(p["lin_vel"][0]) * 2.0, float(p["lin_vel"][1]) * 2.0, float(p["lin_vel_z"]) * 2.0] + [0.0] * 6
    pl = [float(p["mass_kg"])] + [float(x) for x in p["com"]] + [float(p["friction"])] + [float(x) for x in PRIV_TAIL]
    assert len(pe) == 9 and len(pl) == 53
    out = {PRIV_EXPLICIT0 + i: x for i, x in enumerate(pe)}
    out.update({PRIV_LATENT0 + i: x for i, x in enumerate(pl)})
    return out


def constant_columns(imu_mode: str) -> dict:
    """Every row column :class:`RunnerObs` writes with a constant (heights excluded), ``{column: value}``."""
    out = dict(frame_values(imu_mode))
    hv = history_frame_values(imu_mode)
    for j in range(N_HIST):
        base = HIST0 + j * OBS_BUF
        out.update({base + c: x for c, x in hv.items()})
    out.update(priv_values())
    return out


HEIGHT_COLUMNS = tuple(range(HEIGHTS0, HEIGHTS0 + N_HEIGHTS))
#: the frame columns the runner takes from the robot (never written here)
PASS_THROUGH_FRAME = HIP_POS + KNEE_POS + tuple(range(LAST_ACTION0, LAST_ACTION0 + 18))


def check_mode(value) -> str | None:
    """``SH_RUNNER_OBS`` value -> ``"zeros"`` / ``"live"`` / None (unset or blank); anything else raises ValueError."""
    if value is None or not str(value).strip():
        return None
    v = str(value).strip()
    if v not in IMU_MODES:
        raise ValueError(f"{ENV_VAR}={value!r}: want one of {IMU_MODES} (the runner's imu_mode) or unset")
    return v


#: NOTE(leg slop review M3): belt and braces for D4 -- the same rule as ``sn_dagger_spec.rod_obs_reasons``, stdlib here
ROD_OBS_KNOB = "KRABBY_DR_SLOP_ROD_OBS"
_SLOP_PREFIX = "KRABBY_DR_SLOP_"


def rod_obs_reasons(environ) -> list[str]:
    """A physics slop knob (any non-blank ``KRABBY_DR_SLOP_*`` but ROD_OBS) in ``environ`` without
    ``KRABBY_DR_SLOP_ROD_OBS=1`` -> one reason (D4 armed on top would still feed the net the PHYSICAL joint)."""
    phys = sorted(str(k) for k, v in environ.items() if str(k).startswith(_SLOP_PREFIX) and str(k) != ROD_OBS_KNOB
                  and str(v).strip())
    if phys and str(environ.get(ROD_OBS_KNOB, "")).strip() != "1":
        return [f"{ENV_VAR} with {phys} but no {ROD_OBS_KNOB}=1: the stand net would read the physical joint"]
    return []


def mode_from_env(environ=None) -> str | None:
    import os  # noqa: PLC0415

    env = os.environ if environ is None else environ
    return check_mode(env.get(ENV_VAR))


def record(mode: str | None) -> dict | None:
    """The run-record entry: ``{mode, source}`` or None (off)."""
    if mode is None:
        return None
    return {"mode": mode, "source": SOURCE, "settings": dict(SETTINGS, imu_mode=mode),
            "height_rule": "clip(h_prev - 0.3, -1, 1); h_prev = the limiter state before this step's update; "
                           "refreshed at episode start and every 5 episode steps",
            "proxy_raw": PINS["proxy"]}


class RunnerObs:
    """Per-process D4 construction for ``n`` envs (see the module docstring)."""

    def __init__(self, imu_mode: str = "zeros"):
        self.imu_mode = check_mode(imu_mode)
        if self.imu_mode is None:
            raise ValueError("RunnerObs needs an imu_mode")
        cols = constant_columns(self.imu_mode)
        self._cols = sorted(cols)
        self._vals = [cols[c] for c in self._cols]
        self._cache = {}
        self.step_id = None
        self.k = None              # (n,) int64: steps since this env's episode start
        self.h_hold = None         # (n,) float64: the held heights value (already offset + clipped)
        self.steps = 0
        self.calls = 0

    def _index(self, device, dtype):
        import torch  # noqa: PLC0415

        key = (str(device), dtype)
        if key not in self._cache:
            idx = torch.as_tensor(self._cols, dtype=torch.long, device=device)
            val = torch.as_tensor(self._vals, dtype=dtype, device=device)
            hidx = torch.as_tensor(HEIGHT_COLUMNS, dtype=torch.long, device=device)
            self._cache[key] = (idx, val, hidx)
        return self._cache[key]

    def advance(self, step_id, episode_start, h_body) -> None:
        """Advance the per-env heights state to ``step_id`` (no-op when it is the current step)."""
        import torch  # noqa: PLC0415

        if self.step_id is not None and step_id == self.step_id:
            return
        h = torch.as_tensor(h_body).to(torch.float64).reshape(-1)
        n = int(h.shape[0])
        start = torch.as_tensor(episode_start, device=h.device).reshape(-1).bool()
        if int(start.shape[0]) != n:
            raise ValueError(f"RunnerObs: episode_start has {start.shape[0]} rows, h_body {n}")
        if self.k is None or int(self.k.shape[0]) != n or self.k.device != h.device:
            if self.k is not None:
                raise ValueError(f"RunnerObs: {n} rows on {h.device}, armed for {self.k.shape[0]} on {self.k.device}")
            start = torch.ones_like(start)          # the first step: every env starts (the runner's reset)
            self.k = torch.zeros(n, dtype=torch.int64, device=h.device)
            self.h_hold = torch.zeros(n, dtype=torch.float64, device=h.device)
        else:
            self.k = torch.where(start, torch.zeros_like(self.k), self.k + 1)
        refresh = start | (self.k % HEIGHT_REFRESH_STEPS == 0)
        v = (h + PINS["height_offset"] + PINS["height_bias"]).clamp(-HEIGHT_CLIP, HEIGHT_CLIP)
        self.h_hold = torch.where(refresh, v, self.h_hold)
        self.step_id = step_id
        self.steps += 1

    def apply(self, obs):
        """A NEW tensor: ``obs`` with the runner's synthesized columns (the state of the current step)."""
        if self.h_hold is None:
            raise RuntimeError("RunnerObs.apply before advance()")
        if obs.dim() != 2 or int(obs.shape[1]) != NUM_OBS:
            raise ValueError(f"RunnerObs: obs must be (N, {NUM_OBS}), got {tuple(obs.shape)}")
        if int(obs.shape[0]) != int(self.h_hold.shape[0]):
            raise ValueError(f"RunnerObs: obs has {obs.shape[0]} rows, the state {self.h_hold.shape[0]}")
        idx, val, hidx = self._index(obs.device, obs.dtype)
        out = obs.clone()
        out[:, idx] = val.expand(out.shape[0], -1)
        out[:, hidx] = self.h_hold.to(device=obs.device, dtype=obs.dtype)[:, None].expand(-1, N_HEIGHTS)
        self.calls += 1
        return out

    def __call__(self, obs, *, h_body, step_id, episode_start):
        self.advance(step_id, episode_start, h_body)
        return self.apply(obs)


class ArmedRunnerObs:
    """:class:`RunnerObs` bound to an env: ``step_id`` = ``env.common_step_counter``, episode start =
    ``env.episode_length_buf == 0``, ``h_body`` = the limiter state before this step's update (noted by
    ``sh_core.HeightLimiter.step``; falls back to the caller's ``h_cmd_limited`` when no limiter stepped this env step,
    e.g. a pre-loop call -- counted)."""

    def __init__(self, env, mode: str):
        if not hasattr(env, "common_step_counter") or not hasattr(env, "episode_length_buf"):
            raise RuntimeError("arm_runner_obs: the env has no common_step_counter / episode_length_buf (pass the "
                               "unwrapped ManagerBasedRLEnv)")
        self.env = env
        self.mode = mode
        self.ro = RunnerObs(mode)
        self._noted = None
        self.fallbacks = 0
        self.notes = 0

    def step_id(self) -> int:
        return int(self.env.common_step_counter)

    def note_h_prev(self, state) -> None:
        self._noted = (self.step_id(), state.detach().clone())
        self.notes += 1

    def input(self, obs, h_cmd_limited):
        import torch  # noqa: PLC0415

        sid = self.step_id()
        n = int(obs.shape[0])
        start = self.env.episode_length_buf.reshape(-1) == 0
        noted = self._noted
        if noted is not None and noted[0] == sid and int(noted[1].numel()) == n:
            h = noted[1]
        else:
            h = torch.as_tensor(h_cmd_limited, dtype=torch.float64, device=obs.device).reshape(-1)
            if h.numel() == 1 and n > 1:
                h = h.expand(n)
            if self.ro.step_id != sid:
                self.fallbacks += 1
        return self.ro(obs, h_body=h, step_id=sid, episode_start=start.to(obs.device))

    def record(self) -> dict:
        r = record(self.mode)
        r.update({"steps": self.ro.steps, "calls": self.ro.calls, "limiter_notes": self.notes,
                  "h_prev_fallback_steps": self.fallbacks})
        return r
