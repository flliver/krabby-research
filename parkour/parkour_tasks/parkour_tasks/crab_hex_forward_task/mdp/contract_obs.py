# SPDX-License-Identifier: BSD-3-Clause
"""The observation contract in sim (P6a2 PR C, 2026-12-18): DESIGN decision 2's deployable input, sampled the way the
robot's boards and IMUs deliver it and built the way the Orin builds it. DEFAULT OFF.

The contract is ``firmware/stm/obs_contract.json`` (fields, order, units, offsets and scales, history, rates, stale
bounds, stop rules, decision 3's trained-range slots, the sim's bands and their sources). The Orin's builder is
``firmware/stm/obs_contract.py`` (numpy); this module is the sim's twin, and ``tests/unit/test_obs_contract.py`` holds
the two builders equal to 1e-6 on the same inputs.

Armed only by ``crab_hex_omni_task/config/crab_hex/contract_knobs.py`` (``KRABBY_OBS_CONTRACT=1``, which needs
``KRABBY_ACTION_MODE=duty``): it writes the action-cfg attribute :data:`CONTRACT_ATTR`, an observation group
``contract`` with :func:`contract_observation`, and the termination :func:`contract_stop`. The crab action term
(``parkour_actions.py``) then builds one :class:`ContractSampler` and calls it from guarded hooks: ``reset`` (after the
duty actuator's: draws, calibration, primed frames), the end of ``apply_actions`` (every physics substep: the sensors,
the board frames and IMU samples due in it, the board's travel-limit flags for the motor law) and the end of
``process_actions`` (the bus owner's tick: a missed tick sends no SET_DUTY).

THE BOARDS. Each board sends one frame (STATUS + TELEMETRY) every 50 ms at its own drawn phase; the frame arrives after
the board's drawn receive delay plus a per-frame jitter, or is dropped. Hips read the SLA08 pot (12-bit): a play
follower (direction-dependent error, exact at each end approached from its own side), a run-to-run drift that vanishes
at the ends, a dead zone reading 0 over the rod's last mm, the board's 1 ms IIR (``sensors.hip.adc_filter``: 7 ms behind
at a steady speed; the board's flags read it too), noise, rounding. Knees and yaws read hall counts (scale and
home or centre error, rounding). The drawn truth differs from the nominal calibration the builder converts with
(``nominal_calibration``); the per-robot constants a calibration holds (travel limits, stall readings, long-arc ends)
come from the drawn robot. The board's LOWER / UPPER flags are its own counts against its limits (pot 0 counts as
lower: the firmware's pot-0 rule), and the motor law refuses duty into them a substep later. The calibration's VREF is
the law's current limit, at most the board's settable 3266 mV (:data:`VREF_MAX_MV`); its hip pins are the drawn robot's
offsets from the geometry's pins (``hip_pin_dr``, P6a2 PR D; 0 while the draws are off) and its crank K the contract's.
The builder still converts with the contract's maps (the nominal pins), as the Orin's runtime does: the pins are
calibration data for decision 3's range check, not an input. Duty is the law's applied
duty; current is the law's STATUS reading. The rod length is the action term's rod state (the actuator's own position,
upstream of the leg's slop); values between substeps are interpolated in time before quantization.

THE IMUs (the ZED's and the LSM6DSO): each samples at its own drawn rate and phase and arrives after its drawn age. Each
reads the body's rates and specific force (the velocity change since its last sample, a box filter at its own period)
in its own frame (the body frame turned by a drawn mount error), with gyro and accel noise and bias, and runs a
complementary filter for roll and pitch at its own rate, so body acceleration shows as sway. The builder turns them
back with the nominal mount.

THE BUS OWNER ticks at 50 Hz with the env step: a missed tick (drawn runs of 1..7 ticks, each followed by a sent one)
sends no SET_DUTY, so the boards keep their last duty and the watchdog keeps counting; the command delay is PR B's. The
frame built for a missed tick stays out of the history, as on the Orin, where a late tick builds nothing.

STOPS: a board whose newest frame is older than ``stale_s.board``, an IMU whose newest sample is older than
``stale_s.imu`` or invalid, a joint not calibrated, a hip pot invalid or in its dead zone. Each ends the episode
(:func:`contract_stop`), never reaches the input.

Pure (torch / math / json / hashlib / pathlib): runs on CPU without Isaac. The linkage maps in the JSON come from
:func:`contract_maps` on the SLA08 plant; the test regenerates them.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

#: The action-cfg attribute the contract knob writes (absent / None = off).
CONTRACT_ATTR = "obs_contract"
#: The hip's pin slots in the calibration view, and the drawn offsets' columns in ``hip_pin_dr.HipPinDR.offsets``
#: (``hip_pin_dr.DRAW_COLS``: du, dd, dr in, dphase deg), in the same order.
PIN_SLOTS = ("pin_u_in", "pin_d_in", "pin_r_in", "pin_phase_deg")
PIN_DRAW_COLS = ((0, 6), (6, 12), (12, 18), (18, 24))
#: ``b"obscon"``: the private generators' salt, apart from every other private stream.
CONTRACT_SEED_SALT = 0x6F6273636F6E
CONTRACT_PATH = Path(__file__).resolve().parents[5] / "firmware" / "stm" / "obs_contract.json"
TYPES = ("hip", "knee", "yaw")
IMU_SLOTS = ("zed", "separate")
GRAVITY = 9.81
#: The board's STATUS current scale (``duty_actuator.MA_NUM / MA_DEN``, checked by the test) and the nominal VREF limit.
MA_NUM, MA_DEN, ADC_MAX = 3300 * 1000000, 4095 * 1430 * 212, 4095
VREF_MA_PER_MV = 3.3
#: The highest VREF the board sets (``board_pins_stm32.c`` ``stm32_set_current_limit``: the DAC code
#: ``(mV * 4096 * 101 + 165000) / 330000`` must stay at or under 4095, so 3266 mV, under its 3300 mV bound).
VREF_MAX_MV = 3266.0

#: Stop reasons, as bits.
STOP_BITS = {"board_stale": 1, "uncalibrated": 2, "pot_invalid": 4, "hip_pot_dead_zone": 8, "imu_invalid": 16,
             "imu_stale": 32}
#: The raw board frame's columns.
BOARD_FIELDS = ("pot", "hall_k", "hall_y", "duty_h", "duty_k", "duty_y", "ma_h", "ma_k", "lo_h", "hi_h", "lo_k", "hi_k")
BF = {name: i for i, name in enumerate(BOARD_FIELDS)}
#: The raw IMU sample's columns (its own frame).
IMU_FIELDS = ("roll", "pitch", "gx", "gy", "gz", "ax", "ay", "az")
#: Contract body frame from the sim's root frame: turned 180 deg about z.
SIM_TO_BODY = (-1.0, -1.0, 1.0)


def load_contract(path=None) -> dict:
    with open(CONTRACT_PATH if path is None else path, encoding="utf-8") as fh:
        contract = json.load(fh)
    if contract.get("contract") != "krabby-obs-contract":
        raise ValueError(f"{path or CONTRACT_PATH}: not an observation contract")
    return contract


def contract_maps(linkage, n: int = 801) -> dict:
    """The rod -> joint angle maps of the active plant (``linkage``: ``crab_hex_linkage``), ``n`` uniform points over
    each rod window, float64: the hip's, and the knee's on the femur mount (left-leg convention)."""
    out = {}
    for typ, lo, hi in (("hip", linkage.HIP_LEN_MIN_M, linkage.HIP_LEN_MAX_M),
                        ("knee", linkage.KNEE_LEN_MIN_M, linkage.KNEE_LEN_MAX_M)):
        xs = torch.linspace(float(lo), float(hi), n, dtype=torch.float64)
        if typ == "hip":
            ys = linkage.hip_angle_from_length(xs)
        else:
            ys = linkage.knee_angle_from_length(xs, torch.zeros_like(xs), mount=linkage.KNEE_MOUNT_FEMUR)
        out[typ] = {"x0": float(lo), "x1": float(hi), "n": int(n), "x_unit": "m", "y_unit": "rad",
                    "y": [float(v) for v in ys]}
    return out


def triangular(u: torch.Tensor, lo: float, mode: float, hi: float) -> torch.Tensor:
    """Inverse CDF of the triangular distribution (the duty actuator's), float64."""
    lo, mode, hi = float(lo), float(mode), float(hi)
    if hi <= lo:
        return torch.full_like(u, lo)
    c = (mode - lo) / (hi - lo)
    left = lo + torch.sqrt(u * (hi - lo) * (mode - lo))
    right = hi - torch.sqrt((1.0 - u) * (hi - lo) * (hi - mode))
    return torch.where(u < c, left, right)


def _band(u, b) -> torch.Tensor:
    return triangular(u, b["lo"], b["centre"], b["hi"])


# ------------------------------------------------------------------------------------------------ the builder (torch)
def interp_map(x: torch.Tensor, table: dict, y: torch.Tensor) -> torch.Tensor:
    """``obs_contract.interp_map``: linear on the uniform grid, clamped to its ends (``y`` the table's values)."""
    x0, x1, n = float(table["x0"]), float(table["x1"]), int(table["n"])
    dx = (x1 - x0) / (n - 1)
    # a NaN reading (a stop) must not become an index: it reads the map's first point
    s = (torch.nan_to_num(x, nan=x0).clamp(x0, x1) - x0) / dx
    i = torch.floor(s).clamp(0, n - 2).to(torch.long)
    w = s - i.to(s.dtype)
    return y[i] * (1.0 - w) + y[i + 1] * w


def rpy_matrix(rpy: torch.Tensor) -> torch.Tensor:
    """``(..., 3)`` roll, pitch, yaw -> ``(..., 3, 3)`` ``Rz Ry Rx`` (sensor axes in the body frame)."""
    r, p, y = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = torch.cos(r), torch.sin(r), torch.cos(p), torch.sin(p), torch.cos(y), torch.sin(y)
    rows = [torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
            torch.stack([-sp, cp * sr, cp * cr], -1)]
    return torch.stack(rows, -2)


def imu_to_body(roll, pitch, gyro, mount) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``obs_contract.imu_to_body``, batched: roll, pitch ``(...)``, gyro ``(..., 3)``, mount ``(..., 3, 3)``."""
    up = torch.stack([-torch.sin(pitch), torch.sin(roll) * torch.cos(pitch), torch.cos(roll) * torch.cos(pitch)], -1)
    ub = (mount @ up.unsqueeze(-1)).squeeze(-1)
    roll_b = torch.atan2(ub[..., 1], ub[..., 2])
    pitch_b = torch.atan2(-ub[..., 0], torch.sqrt(ub[..., 1] * ub[..., 1] + ub[..., 2] * ub[..., 2]))
    return roll_b, pitch_b, (mount @ gyro.unsqueeze(-1)).squeeze(-1)


def build_raw(contract: dict, maps_y: dict, board: torch.Tensor, cal: dict, imu: torch.Tensor, imu_ok: torch.Tensor,
              mount: torch.Tensor) -> dict:
    """The contract's fields in their units from the latest board frames ``(N, 6, len(BOARD_FIELDS))``, the
    calibration view ``cal`` (``{(type, key): (N, 6)}``), the IMU samples ``(N, 2, len(IMU_FIELDS))`` (``imu_ok``
    ``(N, 2)`` bool: zeros where not) and the mounts ``(N, 2, 3, 3)``. float64 throughout: ``obs_contract.ContractBuilder
    .raw``'s maths, batched."""
    sen, maps = contract["sensors"], contract["maps"]
    k = float(sen["yaw"]["crank_k"])
    f = {name: board[..., i] for i, name in enumerate(BOARD_FIELDS)}

    def hip_rod(c):
        return sen["hip"]["rod_at_lower_switch_m"] + (c - cal[("hip", "pot_lo")]) * (
            sen["hip"]["stroke_m"] / (cal[("hip", "pot_hi")] - cal[("hip", "pot_lo")]))

    def knee_rod(c):
        return sen["knee"]["rod_at_home_m"] + (c - cal[("knee", "home_count")]) / (cal[("knee", "counts_per_mm")]
                                                                                  * 1000.0)

    def crank(c):
        return 2.0 * math.pi * (c - cal[("yaw", "centre")]) / cal[("yaw", "period")]

    def crank_to_joint(theta):
        return torch.atan2(k * torch.sin(theta), 1.0 + k * torch.cos(theta))

    raw = {}
    raw["hip_rod"] = hip_rod(f["pot"])
    raw["hip_angle"] = interp_map(raw["hip_rod"], maps["hip"], maps_y["hip"])
    raw["knee_rod"] = knee_rod(f["hall_k"])
    raw["knee_angle"] = interp_map(raw["knee_rod"], maps["knee"], maps_y["knee"])
    raw["yaw_crank"] = crank(f["hall_y"])
    raw["yaw_angle"] = crank_to_joint(raw["yaw_crank"])
    raw["hip_duty"], raw["knee_duty"], raw["yaw_duty"] = f["duty_h"], f["duty_k"], f["duty_y"]
    raw["hip_current"] = (torch.sign(f["duty_h"]) * f["ma_h"] / cal[("hip", "stall_ma")]).clamp(-1.0, 1.0)
    raw["knee_current"] = (torch.sign(f["duty_k"]) * f["ma_k"] / cal[("knee", "stall_ma")]).clamp(-1.0, 1.0)
    raw["hip_at_lower"], raw["hip_at_upper"] = f["lo_h"], f["hi_h"]
    raw["knee_at_lower"], raw["knee_at_upper"] = f["lo_k"], f["hi_k"]
    for typ, conv in (("hip", hip_rod), ("knee", knee_rod)):
        for end in ("lo", "hi"):
            rod = conv(cal[(typ, f"limit_{end}")])
            raw[f"{typ}_limit_{end}_rod"] = rod
            raw[f"{typ}_limit_{end}_angle"] = interp_map(rod, maps[typ], maps_y[typ])
    for end in ("lo", "hi"):
        c = crank(cal[("yaw", f"arc_{end}")])
        raw[f"yaw_limit_{end}_crank"] = c
        raw[f"yaw_limit_{end}_angle"] = crank_to_joint(c)
    roll_b, pitch_b, gyro_b = imu_to_body(imu[..., 0], imu[..., 1], imu[..., 2:5], mount)
    ok = imu_ok.unsqueeze(-1)
    for i, slot in enumerate(IMU_SLOTS):
        raw[f"imu_{slot}_gyro"] = torch.where(ok[:, i], gyro_b[:, i], torch.zeros_like(gyro_b[:, i]))
        rp = torch.stack([roll_b[:, i], pitch_b[:, i]], -1)
        raw[f"imu_{slot}_rp"] = torch.where(ok[:, i], rp, torch.zeros_like(rp))
    return raw


def assemble_fields(fields: list, raw: dict) -> torch.Tensor:
    """``(x - offset) * scale`` of each listed field, concatenated in order (``(N, sum n)``)."""
    parts = []
    for fld in fields:
        x = raw[fld["name"]]
        x = x.reshape(x.shape[0], -1)
        parts.append((x - float(fld["offset"])) * float(fld["scale"]))
    return torch.cat(parts, dim=-1)


def frame_dim(contract: dict) -> int:
    return sum(int(f["n"]) for f in contract["layout"]["frame"])


def obs_dim(contract: dict, kind: str = "walker") -> int:
    lay = contract["layout"]
    return (frame_dim(contract) * (1 + int(contract["history_ticks"])) + sum(int(f["n"]) for f in lay["limits"])
            + sum(int(f["n"]) for f in lay["command"][kind]))


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``v`` (world) in the frame of the unit quaternion ``q`` (``w, x, y, z``): ``R(q)^T v``."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def stall_reading_ma(p: dict) -> torch.Tensor:
    """The board's STATUS reading (mA) at stall at full duty, for law params ``p`` (the duty actuator's): ``min(I_lim,
    I_idle + F_stall / k_f)`` read through ``read_scale`` and the 12-bit ADC."""
    i_stall = torch.minimum(p["i_lim"], p["i_idle"] + p["f_stall"] / p["k_f"].clamp_min(1e-9))
    ma = i_stall.double() * 1000.0 * p["read_scale"].double()
    adc = torch.clamp(torch.round(ma * MA_DEN / MA_NUM), 0, ADC_MAX).to(torch.int64)
    return torch.div(adc * MA_NUM, MA_DEN, rounding_mode="floor").double()


def _sha16(values: torch.Tensor) -> str:
    raw = values.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()[:16]


def contract_seed(env_seed) -> int:
    base = 0 if env_seed is None else int(env_seed)
    return (base + CONTRACT_SEED_SALT) % (1 << 63)


# ------------------------------------------------------------------------------------------------ the sensors
def pot_analog(rod: torch.Tensor, follower: torch.Tensor, tr: dict, hip: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The SLA08 pot (analog counts) at rod lengths ``rod`` (m), and the play follower's new position (mm).

    The wiper rides on a follower ``p`` that the rod position ``x`` (mm from the - switch) drags through a play of
    ``+-play``: ``p = clamp(p, x - play, x + play)``; the wiper reads ``p - play`` plus the run's drift ``drift *
    sin(pi x / stroke)``. Going down it reads the rod exactly, going up ``2 play`` low, so each switch end, approached
    from its own side, reads the same count. ``pot_lo + gain * wiper`` with the gain that puts ``pot_hi`` at the +
    switch approached going up; 0 while the wiper is under the dead zone ``dz``."""
    stroke_mm = hip["stroke_m"] * 1000.0
    x = (rod - hip["rod_at_lower_switch_m"]) * 1000.0
    p = torch.maximum(torch.minimum(follower, x + tr["play"]), x - tr["play"])
    wiper = p - tr["play"] + tr["drift"] * torch.sin(math.pi * x.clamp(0.0, stroke_mm) / stroke_mm)
    gain = (tr["pot_hi"] - tr["pot_lo"]) / (stroke_mm - 2.0 * tr["play"])
    return torch.where(wiper < tr["dz"], torch.zeros_like(wiper), tr["pot_lo"] + gain * wiper), p


def hall_analog(rod: torch.Tensor, home_count: torch.Tensor, tr: dict, knee: dict) -> torch.Tensor:
    """The knee's hall (analog counts): from home at the drawn counts per mm, home off by ``home_err`` mm."""
    x = (rod - knee["rod_at_home_m"]) * 1000.0
    return home_count + tr["cpm"] * (x - tr["home_err"])


def yaw_analog(theta: torch.Tensor, centre: torch.Tensor, tr: dict) -> torch.Tensor:
    """The yaw's hall (analog counts) at crank angle ``theta``: the drawn period, the centre off by ``centre_err``."""
    return centre + tr["period"] * (theta - tr["centre_err"]) / (2.0 * math.pi)


# ------------------------------------------------------------------------------------------------ the sampler
def draw_columns(n_legs: int = 6) -> list[tuple]:
    """Per-env draw columns, fixed whatever the bands (a reset always draws the same number of uniforms)."""
    cols = []
    for name in ("pot_lo", "pot_hi", "play_mm", "drift_mm", "dead_zone_mm", "noise_counts", "limit_lo_inset_mm",
                 "limit_hi_inset_mm", "stall_ma_error", "follower"):
        cols += [("hip", name, leg) for leg in range(n_legs)]
    for name in ("counts_per_mm_error", "home_error_mm", "limit_lo_inset_mm", "limit_hi_inset_mm", "stall_ma_error"):
        cols += [("knee", name, leg) for leg in range(n_legs)]
    for name in ("period", "centre_error_rad"):
        cols += [("yaw", name, leg) for leg in range(n_legs)]
    for name in ("phase_s", "rx_delay_s"):
        cols += [("board", name, leg) for leg in range(n_legs)]
    cols += [("board", "jitter_s", 0), ("board", "drop_p", 0), ("tick", "miss_p", 0)]
    for slot in IMU_SLOTS:
        for name in ("rate_hz", "phase", "age_s", "gyro_noise", "accel_noise", "filter_tau_s"):
            cols.append(("imu", name, slot))
        for name in ("gyro_bias", "accel_bias", "mount_error"):
            cols += [("imu", name, slot, axis) for axis in range(3)]
    return cols


class ContractSampler:
    """The contract's sensors, bus and builder for one batch of envs. Internal tensors are in board order (legs
    ``contract["legs"]``, leg ids 1..6); ``perm[type]`` takes the action term's columns of that type to it."""

    def __init__(self, contract: dict, num_envs: int, device, env_seed, linkage, physics_dt: float, step_dt: float,
                 leg_names: dict):
        self.contract = contract
        self.num_envs, self.device = int(num_envs), device
        self.linkage = linkage
        self.dt, self.step_dt = float(physics_dt), float(step_dt)
        self.legs = list(contract["legs"])
        self.perm = {typ: torch.tensor([list(leg_names[typ]).index(leg) for leg in self.legs], device=device)
                     for typ in TYPES}
        self.inv_perm = {typ: torch.argsort(self.perm[typ]) for typ in TYPES}
        self.sen, self.sim = contract["sensors"], contract["sim"]
        self.nom = contract["nominal_calibration"]
        self.stale_board, self.stale_imu = float(contract["stale_s"]["board"]), float(contract["stale_s"]["imu"])
        self.imu_ahead = float(contract["stale_s"]["imu_ahead"])
        self.period = float(contract["rates"]["board_period_s"])
        self.history_ticks = int(contract["history_ticks"])
        self.maps_y = {typ: torch.tensor(contract["maps"][typ]["y"], dtype=torch.float64, device=device)
                       for typ in ("hip", "knee")}
        imu_lo_period = min(1.0 / float(self.sim["imu"][s]["rate_hz"]["hi"]) for s in IMU_SLOTS)
        imu_age_hi = max(float(self.sim["imu"][s]["age_s"]["hi"]) for s in IMU_SLOTS)
        if imu_lo_period <= self.dt:
            raise ValueError("contract sim.imu rates: one sample per physics substep at most")
        max_rx = float(self.sim["board"]["rx_delay_s"]["hi"]) + float(self.sim["board"]["jitter_s"]["hi"])
        if max_rx >= self.period:
            raise ValueError("contract sim.board: the receive delay plus jitter must stay under one period")
        self.k_board = 2
        self.k_imu = int(math.ceil(imu_age_hi / imu_lo_period)) + 2
        N, B, d64 = self.num_envs, len(self.legs), torch.float64
        z = torch.zeros((N, B), dtype=d64, device=device)
        self.columns = draw_columns(B)
        self.seed = contract_seed(env_seed)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self.seed)
        self.gen_dev = torch.Generator(device=device)
        self.gen_dev.manual_seed((self.seed + 1) % (1 << 63))
        # truth (drawn per episode)
        self.truth = {key: z.clone() for key in ("pot_lo", "pot_hi", "play", "drift", "dz", "noise", "cpm", "home_err",
                                                 "period", "centre_err", "phase", "rx_delay")}
        self.jitter = torch.zeros(N, dtype=d64, device=device)
        self.drop_p = torch.zeros(N, dtype=d64, device=device)
        self.miss_p = torch.zeros(N, dtype=d64, device=device)
        zi = torch.zeros((N, 2), dtype=d64, device=device)
        self.imu_truth = {key: zi.clone() for key in ("period", "phase", "age", "gyro_noise", "accel_noise", "tau")}
        self.imu_gbias = torch.zeros((N, 2, 3), dtype=d64, device=device)
        self.imu_abias = torch.zeros((N, 2, 3), dtype=d64, device=device)
        self.imu_mount_true = torch.eye(3, dtype=d64, device=device).expand(N, 2, 3, 3).clone()
        # the calibration view the builder converts with
        self.cal = {(typ, key): z.clone() for typ in TYPES for key in contract["calibration_fields"][typ]}
        # nominal until the first reset draws the robot: the observation manager calls the term once at build time
        for typ in TYPES:
            for key, value in self.nom[typ].items():
                if (typ, key) in self.cal:
                    self.cal[(typ, key)][:] = float(value)
        for typ in ("hip", "knee"):
            self.cal[(typ, "stall_ma")][:] = 1.0
        self.cal[("yaw", "crank_k")][:] = float(self.sen["yaw"]["crank_k"])
        nom_mount = torch.stack([torch.tensor(self.nom["imu"][s]["mount_rpy_rad"], dtype=d64) for s in IMU_SLOTS])
        self.mount_cal = rpy_matrix(nom_mount).to(device).expand(N, 2, 3, 3).clone()
        # sensor state
        self.follower = z.clone()
        self.prev_analog = torch.zeros((N, 3, B), dtype=d64, device=device)
        filt = self.sen["hip"]["adc_filter"]
        self.n_ms = max(1, int(round(physics_dt / float(filt["period_s"]))))
        self.pot_alpha = 1.0 / float(1 << int(filt["shift"]))
        self.pot_filt = z.clone()  # the board's filtered pot (counts) at the substep's end
        self.law_flags = torch.zeros((N, 4, B), dtype=torch.bool, device=device)
        self.t = torch.zeros(N, dtype=d64, device=device)
        self.next_emit = z.clone()
        self.next_imu = zi.clone()
        self.filter_rp = torch.zeros((N, 2, 2), dtype=d64, device=device)
        self.v_last = torch.zeros((N, 2, 3), dtype=d64, device=device)
        self.t_last = zi.clone()  # the data time of the velocity each IMU's last sample differenced against
        # rings
        self.board_vals = torch.zeros((N, B, self.k_board, len(BOARD_FIELDS)), dtype=d64, device=device)
        self.board_arrive = torch.full((N, B, self.k_board), -math.inf, dtype=d64, device=device)
        self.board_emit = torch.full((N, B, self.k_board), -math.inf, dtype=d64, device=device)
        self.board_pos = torch.zeros((N, B), dtype=torch.long, device=device)
        self.imu_vals = torch.zeros((N, 2, self.k_imu, len(IMU_FIELDS)), dtype=d64, device=device)
        self.imu_sample = torch.full((N, 2, self.k_imu), -math.inf, dtype=d64, device=device)
        self.imu_arrive = torch.full((N, 2, self.k_imu), -math.inf, dtype=d64, device=device)
        self.imu_pos = torch.zeros((N, 2), dtype=torch.long, device=device)
        # injections (tests, the smoke): cleared by reset
        self.board_starved = torch.zeros((N, B), dtype=torch.bool, device=device)
        self.imu_starved = torch.zeros((N, 2), dtype=torch.bool, device=device)
        self.imu_valid = torch.ones((N, 2), dtype=torch.bool, device=device)
        self.homed = torch.ones((N, 2, B), dtype=torch.bool, device=device)  # knee, yaw
        # the bus owner's ticks
        self.miss_left = torch.zeros(N, dtype=torch.long, device=device)
        self.last_missed = torch.zeros(N, dtype=torch.bool, device=device)
        self.miss_max = int(self.sim["tick"]["miss_ticks_max"]["value"])
        self.ticks = 0
        self.missed = 0
        self.frames = 0
        self.dropped = 0
        # history
        fd = frame_dim(contract)
        self.hist = torch.zeros((N, self.history_ticks, fd), dtype=d64, device=device)
        self.last_frame = torch.zeros((N, fd), dtype=d64, device=device)
        self.last_t = torch.full((N,), -1.0, dtype=d64, device=device)
        self.need_fill = torch.ones(N, dtype=torch.bool, device=device)
        self.filled_last = torch.zeros(N, dtype=torch.bool, device=device)
        self.stop_bits = torch.zeros(N, dtype=torch.long, device=device)
        self.resets = 0

    # -- the sensors
    def _analog(self, rows, rod_h, rod_k, cam) -> torch.Tensor:
        """``(k, 3, 6)`` analog counts (hip pot, knee hall, yaw hall) of the rows ``rows`` (a slice or ids) at rod
        lengths ``rod_h`` / ``rod_k`` (m) and crank ``cam`` (rad), board order; steps their pot followers."""
        tr = {key: v[rows] for key, v in self.truth.items()}
        pot, self.follower[rows] = pot_analog(rod_h, self.follower[rows], tr, self.sen["hip"])
        hall_k = hall_analog(rod_k, self.cal[("knee", "home_count")][rows], tr, self.sen["knee"])
        hall_y = yaw_analog(cam, self.cal[("yaw", "centre")][rows], tr)
        return torch.stack([pot, hall_k, hall_y], 1)

    def _flags(self, pot, hall_k):
        """The board's LOWER / UPPER on its own counts (``safety.c``: pot 0 counts as lower)."""
        c = self.cal
        return ((pot <= c[("hip", "limit_lo")]) | (pot <= 0.0), pot >= c[("hip", "limit_hi")],
                hall_k <= c[("knee", "limit_lo")], hall_k >= c[("knee", "limit_hi")])

    def _set_law_flags(self, term, analog) -> None:
        """The flags on the board's filtered pot and its hall at the substep's end, for the motor law's next substep."""
        lo_h, hi_h, lo_k, hi_k = self._flags(torch.round(self.pot_filt), torch.round(analog[:, 1]))
        self.law_flags = torch.stack([lo_h, hi_h, lo_k, hi_k], 1)
        duty = getattr(term, "_duty", None)
        if duty is not None:
            ih, ik = self.inv_perm["hip"], self.inv_perm["knee"]
            duty.limit_flags = {"hip": (lo_h[:, ih], hi_h[:, ih]), "knee": (lo_k[:, ik], hi_k[:, ik])}

    # -- draws
    def redraw(self, ids: torch.Tensor, law_params: dict, duty_cap, arc_limit,
               pin_offsets: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw every column for ``ids`` and fill their truth and calibration (``law_params``: ``{type: {name: (k, 6)
        board order}}``; ``duty_cap`` ``(k, 3)``; ``arc_limit`` ``(k, 6)`` rad, board order; ``pin_offsets``: ``{slot:
        (k, 6) board order}`` for the hip slots ``pin_u_in`` .. ``pin_phase_deg``, the drawn robot's, or None = 0, the
        geometry's own pins). Returns the uniforms and the pot followers' starting uniforms ``(k, 6)``."""
        k = int(ids.numel())
        u = torch.rand((k, len(self.columns)), generator=self.gen, dtype=torch.float64)
        col = {c: i for i, c in enumerate(self.columns)}
        dev = self.device

        def cols(*key):
            return u[:, [col[key + (leg,)] for leg in range(len(self.legs))]].to(dev)

        sim, tr, cal, nom = self.sim, self.truth, self.cal, self.nom
        hp, kh, yh = sim["hip_pot"], sim["knee_hall"], sim["yaw_hall"]
        tr["pot_lo"][ids] = _band(cols("hip", "pot_lo"), hp["pot_lo"])
        tr["pot_hi"][ids] = _band(cols("hip", "pot_hi"), hp["pot_hi"])
        tr["play"][ids] = _band(cols("hip", "play_mm"), hp["play_mm"])
        tr["drift"][ids] = _band(cols("hip", "drift_mm"), hp["drift_mm"])
        tr["dz"][ids] = _band(cols("hip", "dead_zone_mm"), hp["dead_zone_mm"])
        tr["noise"][ids] = _band(cols("hip", "noise_counts"), hp["noise_counts"])
        tr["cpm"][ids] = nom["knee"]["counts_per_mm"] * (1.0 + _band(cols("knee", "counts_per_mm_error"),
                                                                     kh["counts_per_mm_error"]))
        tr["home_err"][ids] = _band(cols("knee", "home_error_mm"), kh["home_error_mm"])
        tr["period"][ids] = _band(cols("yaw", "period"), yh["period"])
        tr["centre_err"][ids] = _band(cols("yaw", "centre_error_rad"), yh["centre_error_rad"])
        tr["phase"][ids] = cols("board", "phase_s") * self.period
        tr["rx_delay"][ids] = _band(cols("board", "rx_delay_s"), sim["board"]["rx_delay_s"])
        one = lambda *key: u[:, col[key]].to(dev)  # noqa: E731
        self.jitter[ids] = _band(one("board", "jitter_s", 0), sim["board"]["jitter_s"])
        self.drop_p[ids] = _band(one("board", "drop_p", 0), sim["board"]["drop_p"])
        self.miss_p[ids] = _band(one("tick", "miss_p", 0), sim["tick"]["miss_p"])
        it = self.imu_truth
        for i, slot in enumerate(IMU_SLOTS):
            si, sc = sim["imu"][slot], sim["imu"]
            it["period"][ids, i] = 1.0 / _band(one("imu", "rate_hz", slot), si["rate_hz"])
            it["phase"][ids, i] = one("imu", "phase", slot) * it["period"][ids, i]
            it["age"][ids, i] = _band(one("imu", "age_s", slot), si["age_s"])
            it["gyro_noise"][ids, i] = _band(one("imu", "gyro_noise", slot), sc["gyro_noise"])
            it["accel_noise"][ids, i] = _band(one("imu", "accel_noise", slot), sc["accel_noise"])
            it["tau"][ids, i] = _band(one("imu", "filter_tau_s", slot), sc["filter_tau_s"])
            for a in range(3):
                self.imu_gbias[ids, i, a] = _band(one("imu", "gyro_bias", slot, a), sc["gyro_bias"])
                self.imu_abias[ids, i, a] = _band(one("imu", "accel_bias", slot, a), sc["accel_bias"])
            err = torch.stack([_band(one("imu", "mount_error", slot, 0), sc["mount_rp_error_rad"]),
                               _band(one("imu", "mount_error", slot, 1), sc["mount_rp_error_rad"]),
                               _band(one("imu", "mount_error", slot, 2), sc["mount_yaw_error_rad"])], -1)
            nominal = torch.tensor(self.nom["imu"][slot]["mount_rpy_rad"], dtype=torch.float64, device=dev)
            self.imu_mount_true[ids, i] = rpy_matrix(nominal) @ rpy_matrix(err)
        # the calibration: nominal scales, the drawn robot's limits, stall readings and arc ends
        stroke_mm = self.sen["hip"]["stroke_m"] * 1000.0
        cal[("hip", "pot_lo")][ids] = float(nom["hip"]["pot_lo"])
        cal[("hip", "pot_hi")][ids] = float(nom["hip"]["pot_hi"])
        cal[("knee", "counts_per_mm")][ids] = float(nom["knee"]["counts_per_mm"])
        cal[("knee", "home_count")][ids] = float(nom["knee"]["home_count"])
        cal[("yaw", "period")][ids] = float(nom["yaw"]["period"])
        cal[("yaw", "centre")][ids] = float(nom["yaw"]["centre"])
        gain = (tr["pot_hi"][ids] - tr["pot_lo"][ids]) / (stroke_mm - 2.0 * tr["play"][ids])
        lo_in = _band(cols("hip", "limit_lo_inset_mm"), hp["limit_lo_inset_mm"])
        hi_in = _band(cols("hip", "limit_hi_inset_mm"), hp["limit_hi_inset_mm"])
        # the pot at the inset, reached moving toward that end (going down reads exact; going up, 2 x play low)
        cal[("hip", "limit_lo")][ids] = torch.round(tr["pot_lo"][ids] + gain * lo_in)
        cal[("hip", "limit_hi")][ids] = torch.round(tr["pot_lo"][ids] + gain * (stroke_mm - hi_in
                                                                               - 2.0 * tr["play"][ids]))
        k_lo, k_hi = self.sen["knee"]["window_m"]
        k_stroke_mm = (k_hi - k_lo) * 1000.0
        lo_in = _band(cols("knee", "limit_lo_inset_mm"), kh["limit_lo_inset_mm"])
        hi_in = _band(cols("knee", "limit_hi_inset_mm"), kh["limit_hi_inset_mm"])
        home = cal[("knee", "home_count")][ids]
        cal[("knee", "limit_lo")][ids] = torch.round(home + tr["cpm"][ids] * (lo_in - tr["home_err"][ids]))
        cal[("knee", "limit_hi")][ids] = torch.round(home + tr["cpm"][ids] * (k_stroke_mm - hi_in
                                                                              - tr["home_err"][ids]))
        for typ, err_key in (("hip", hp["stall_ma_error"]), ("knee", kh["stall_ma_error"])):
            e = _band(cols(typ, "stall_ma_error"), err_key)
            cal[(typ, "stall_ma")][ids] = stall_reading_ma(law_params[typ]) * (1.0 + e)
        for typ in TYPES:
            # the VREF the bus owner would set for the law's current limit, at most the board's settable VREF
            vref = law_params[typ]["i_lim"].double() * 1000.0 / VREF_MA_PER_MV
            cal[(typ, "vref_mv")][ids] = vref.clamp(max=VREF_MAX_MV)
        # the hip pins: the drawn robot's offsets from the geometry's (P6a2 PR D; 0 = the pins the maps describe)
        for key in PIN_SLOTS:
            cal[("hip", key)][ids] = 0.0 if pin_offsets is None else pin_offsets[key].double()
        cal[("yaw", "crank_k")][ids] = float(self.sen["yaw"]["crank_k"])
        for t, typ in enumerate(TYPES):
            cal[(typ, "duty_cap")][ids] = duty_cap[:, t:t + 1].double().expand(k, len(self.legs))
        centre = cal[("yaw", "centre")][ids]
        for end, sign in (("lo", -1.0), ("hi", 1.0)):
            theta = sign * arc_limit.double()
            cal[("yaw", f"arc_{end}")][ids] = torch.round(centre + tr["period"][ids]
                                                          * (theta - tr["centre_err"][ids]) / (2.0 * math.pi))
        return u, cols("hip", "follower")

    # -- hooks
    def _board_order(self, x: torch.Tensor, typ: str) -> torch.Tensor:
        return x[:, self.perm[typ]]

    def reset(self, term, env_ids) -> None:
        """Redraw the reset envs, fill their calibration, and prime their buses from the reset pose: each board's last
        two frames (sent one and two periods before its phase) and each IMU's last samples, as a running robot's."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return
        duty = term._duty
        law_params = {typ: {name: self._board_order(duty.laws[typ].p[name][ids], typ)
                            for name in ("i_lim", "i_idle", "f_stall", "k_f", "read_scale")} for typ in TYPES}
        arc = self._board_order(duty.arc_limit[ids], "yaw")
        # the hip pin draws (P6a2 PR D; None while off): reset before this (the action term's reset order)
        pin_dr = getattr(term, "_hip_pin_dr", None)
        pin_offsets = None
        if pin_dr is not None:
            off = pin_dr.offsets[ids].to(self.device)
            pin_offsets = {key: self._board_order(off[:, a:b], "hip")
                           for key, (a, b) in zip(PIN_SLOTS, PIN_DRAW_COLS)}
        u, follower_u = self.redraw(ids, law_params, duty.duty_cap[ids], arc, pin_offsets)
        tr = self.truth
        self.t[ids] = 0.0
        self.next_emit[ids] = tr["phase"][ids]
        self.next_imu[ids] = self.imu_truth["phase"][ids]
        self.board_starved[ids] = False
        self.imu_starved[ids] = False
        self.imu_valid[ids] = True
        self.homed[ids] = True
        self.miss_left[ids] = 0
        self.last_missed[ids] = False
        self.need_fill[ids] = True
        self.last_t[ids] = -1.0
        # the reset pose (the rod state is synced from it at the first substep)
        lk = self.linkage
        data = term._asset.data
        th = torch.nan_to_num(data.joint_pos[ids][:, term._pitch_joint_ids]).double()
        tk = torch.nan_to_num(data.joint_pos[ids][:, term._knee_joint_ids] * term._knee_sign).double()
        rod_h = self._board_order(lk.hip_actuator_length(th) if pin_dr is None
                                  else lk.hip_actuator_length(th, pins=pin_dr.rows(ids)).double(), "hip")
        rod_k = self._board_order(lk.knee_actuator_length(th, tk, mount=lk.KNEE_MOUNT_FEMUR), "knee")
        cam = self._board_order(torch.nan_to_num(data.joint_pos[ids][:, term._cam_shaft_joint_ids]).double(), "yaw")
        x = (rod_h - self.sen["hip"]["rod_at_lower_switch_m"]) * 1000.0
        self.follower[ids] = x + tr["play"][ids] * (2.0 * follower_u - 1.0)
        analog = self._analog(ids, rod_h, rod_k, cam)
        self.prev_analog[ids] = analog
        self.pot_filt[ids] = analog[:, 0]  # settled: the robot was standing at the reset pose
        self._set_law_flags(term, self.prev_analog)
        # board rings: two frames, oldest in slot 0
        counts = self._quantize(analog, noise=None)
        frame = self._frame_values(counts, torch.zeros((ids.numel(), 3, len(self.legs)), dtype=torch.float64,
                                                       device=self.device),
                                   torch.zeros((ids.numel(), 2, len(self.legs)), dtype=torch.float64,
                                               device=self.device), ids)
        for slot, back in ((0, 2), (1, 1)):
            emit = tr["phase"][ids] - back * self.period
            self.board_vals[ids, :, slot] = frame
            self.board_arrive[ids, :, slot] = emit + tr["rx_delay"][ids]
            self.board_emit[ids, :, slot] = emit
        self.board_pos[ids] = 0
        # IMUs: the filter settled on the reset attitude, the ring full of still samples
        q = data.root_quat_w[ids].double()
        up_c = self._sim_to_body(quat_rotate_inverse(q, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64,
                                                                     device=self.device).expand(q.shape[0], 3)))
        m_true = self.imu_mount_true[ids]
        up_s = (m_true.transpose(-1, -2) @ up_c[:, None, :, None]).squeeze(-1)
        roll = torch.atan2(up_s[..., 1], up_s[..., 2])
        pitch = torch.atan2(-up_s[..., 0], torch.sqrt(up_s[..., 1] ** 2 + up_s[..., 2] ** 2))
        self.filter_rp[ids] = torch.stack([roll, pitch], -1)
        still = torch.cat([torch.stack([roll, pitch], -1), self.imu_gbias[ids],
                           GRAVITY * up_s + self.imu_abias[ids]], -1)
        it = self.imu_truth
        for j in range(self.k_imu):
            back = self.k_imu - j
            sample = it["phase"][ids] - back * it["period"][ids]
            self.imu_vals[ids, :, j] = still
            self.imu_sample[ids, :, j] = sample
            self.imu_arrive[ids, :, j] = sample + it["age"][ids]
        self.imu_pos[ids] = 0
        v = data.root_lin_vel_w[ids].double()
        self.v_last[ids] = v[:, None, :].expand(-1, 2, -1)
        self.t_last[ids] = 0.0
        self.stop_bits[ids] = 0
        if self.resets == 0:
            print(f"[CONTRACT] n={int(ids.numel())} seed={self.seed} contract v{self.contract['version']} "
                  f"({self.contract['leg_geometry']}): hip play mean {float(tr['play'][ids].mean()):.2f} mm, board rx "
                  f"delay mean {1e3 * float(tr['rx_delay'][ids].mean()):.2f} ms, IMU rates mean "
                  f"{float((1.0 / it['period'][ids]).mean(0)[0]):.1f} / {float((1.0 / it['period'][ids]).mean(0)[1]):.1f}"
                  f" Hz; obs dim {obs_dim(self.contract)} sha16={_sha16(u)} module={__file__}", flush=True)
        self.resets += 1

    def _quantize(self, analog: torch.Tensor, noise) -> torch.Tensor:
        """Counts from ``analog`` (its pot the board's filtered value): a filtered pot under half a count (the dead
        zone's zeros through the filter) reads 0 without noise."""
        pot = analog[:, 0] if noise is None else analog[:, 0] + noise
        pot = torch.where(analog[:, 0] < 0.5, torch.zeros_like(pot), torch.round(pot).clamp(0.0, float(ADC_MAX)))
        return torch.stack([pot, torch.round(analog[:, 1]), torch.round(analog[:, 2])], 1)

    def _frame_values(self, counts, duty, ma, ids) -> torch.Tensor:
        """``(k, 6, len(BOARD_FIELDS))`` from counts ``(k, 3, 6)``, applied duty ``(k, 3, 6)``, STATUS mA ``(k, 2, 6)``."""
        c = {key: v[ids] for key, v in self.cal.items()}
        pot, hall_k = counts[:, 0], counts[:, 1]
        lo_h = (pot <= c[("hip", "limit_lo")]) | (pot <= 0.0)
        hi_h = pot >= c[("hip", "limit_hi")]
        lo_k, hi_k = hall_k <= c[("knee", "limit_lo")], hall_k >= c[("knee", "limit_hi")]
        cols = [pot, hall_k, counts[:, 2], duty[:, 0], duty[:, 1], duty[:, 2], ma[:, 0], ma[:, 1],
                lo_h.double(), hi_h.double(), lo_k.double(), hi_k.double()]
        return torch.stack(cols, -1)

    @staticmethod
    def _sim_to_body(v: torch.Tensor) -> torch.Tensor:
        return v * torch.tensor(SIM_TO_BODY, dtype=v.dtype, device=v.device)

    def on_tick(self, term) -> None:
        """The bus owner's tick (once per env step, after the duty actuator took this step's duty): a missed tick sends
        no SET_DUTY. Runs of 1..``miss_ticks_max`` ticks start with each env's drawn chance, never on the tick right
        after a run (the longest gap between SET_DUTYs is ``miss_ticks_max + 1`` ticks)."""
        u = torch.rand(self.num_envs, generator=self.gen_dev, device=self.device, dtype=torch.float64)
        length = torch.randint(1, self.miss_max + 1, (self.num_envs,), generator=self.gen_dev, device=self.device)
        start = (self.miss_left == 0) & ~self.last_missed & (u < self.miss_p)
        self.miss_left = torch.where(start, length, self.miss_left)
        miss = self.miss_left > 0
        self.miss_left = (self.miss_left - 1).clamp_min(0)
        duty = getattr(term, "_duty", None)
        if duty is not None and bool(miss.any()):
            duty.skip(miss)
        self.ticks += self.num_envs
        self.missed += int(miss.sum())
        self.last_missed = miss
        # a history filled from a frame whose tick is now missed never existed on the robot: fill again next tick
        self.need_fill |= miss & self.filled_last

    def on_substep(self, term) -> None:
        """One physics substep, after the motor law stepped (rods at the substep's end; joint and root data at its
        start, the cam extrapolated with its speed)."""
        data = term._asset.data
        duty = term._duty
        cam_ids = term._cam_shaft_joint_ids
        theta = torch.nan_to_num(data.joint_pos[:, cam_ids]).double()
        omega = torch.nan_to_num(data.joint_vel[:, cam_ids]).double()
        inputs = {
            "rod_h": self._board_order(term._hip_rod_len.double(), "hip"),
            "rod_k": self._board_order(term._knee_rod_len.double(), "knee"),
            "cam": self._board_order(theta + omega * self.dt, "yaw"),
            "duty": torch.stack([self._board_order(duty.laws[typ].applied.double(), typ) for typ in TYPES], 1),
            "ma": torch.stack([self._board_order(duty.laws[typ].reading_ma.double(), typ) for typ in ("hip", "knee")],
                              1),
            "quat": torch.nan_to_num(data.root_quat_w).double(),
            "v_w": torch.nan_to_num(data.root_lin_vel_w).double(),
            "w_b": torch.nan_to_num(data.root_ang_vel_b).double(),
        }
        self.substep(inputs)
        self._set_law_flags(term, self.prev_analog)

    def substep(self, x: dict) -> None:
        """The sensors over one substep from ``x`` (board order): ``rod_h``, ``rod_k`` (m), ``cam`` (rad) at its end;
        ``duty`` ``(N, 3, 6)`` applied, ``ma`` ``(N, 2, 6)`` STATUS; ``quat`` / ``v_w`` / ``w_b`` the root's."""
        dt = self.dt
        t_prev = self.t.clone()
        self.t = self.t + dt
        analog = self._analog(slice(None), x["rod_h"], x["rod_k"], x["cam"])
        # -- the board's pot filter, once per ms on the pot interpolated across the substep
        n = self.n_ms
        pot0, pot1 = self.prev_analog[:, 0], analog[:, 0]
        f = [self.pot_filt]
        for m in range(1, n + 1):
            f.append(f[-1] + self.pot_alpha * (pot0 + (m / n) * (pot1 - pot0) - f[-1]))
        self.pot_filt = f[-1]
        # -- board frames due in (t_prev, t]
        due = self.next_emit <= self.t[:, None] + 1e-12
        if bool(due.any()):
            tau = self.next_emit
            w = ((tau - t_prev[:, None]) / dt).clamp(0.0, 1.0)
            a_tau = self.prev_analog + w[:, None, :] * (analog - self.prev_analog)
            fs = torch.stack(f, -1)                                            # (N, 6, n + 1) at the ms points
            pos = w * n
            i0 = torch.floor(pos).clamp(0, n - 1).to(torch.long)
            f0 = torch.gather(fs, 2, i0[..., None]).squeeze(-1)
            f1 = torch.gather(fs, 2, (i0 + 1)[..., None]).squeeze(-1)
            a_tau[:, 0] = f0 + (pos - i0) * (f1 - f0)
            r = torch.rand((self.num_envs, len(self.legs), 3), generator=self.gen_dev, device=self.device,
                           dtype=torch.float64)
            noise = torch.randn((self.num_envs, len(self.legs)), generator=self.gen_dev, device=self.device,
                                dtype=torch.float64) * self.truth["noise"]
            counts = self._quantize(a_tau, noise)
            frame = self._frame_values(counts, x["duty"], x["ma"], slice(None))
            arrive = tau + self.truth["rx_delay"] + r[..., 0] * self.jitter[:, None]
            dropped = due & (r[..., 1] < self.drop_p[:, None])
            push = due & ~dropped & ~self.board_starved
            self.frames += int(due.sum())
            self.dropped += int(dropped.sum())
            if bool(push.any()):
                e, b = push.nonzero(as_tuple=True)
                k = self.board_pos[e, b]
                self.board_vals[e, b, k] = frame[e, b]
                self.board_arrive[e, b, k] = arrive[e, b]
                self.board_emit[e, b, k] = tau[e, b]
                self.board_pos[e, b] = (k + 1) % self.k_board
            self.next_emit = torch.where(due, self.next_emit + self.period, self.next_emit)
        self.prev_analog = analog
        # -- IMU samples due in (t_prev, t]
        due = self.next_imu <= self.t[:, None] + 1e-12
        if bool(due.any()):
            self._imu_samples(due, x, t_prev)

    def _imu_samples(self, due: torch.Tensor, x: dict, t_data: torch.Tensor) -> None:
        """The IMU samples due this substep, from the root data ``x`` (time ``t_data``, the substep's start). The
        acceleration is the root velocity's change since the IMU's last sample over the data's own time span (a box
        filter at the IMU's rate: contact spikes average out as in a real sensor's anti-alias filter)."""
        it = self.imu_truth
        q, v_w, w_b = x["quat"], x["v_w"], x["w_b"]
        n = self.num_envs
        span = (t_data[:, None] - self.t_last).clamp_min(self.dt)  # (N, 2)
        a_w = (v_w[:, None, :] - self.v_last) / span[..., None]
        g = torch.tensor([0.0, 0.0, GRAVITY], dtype=torch.float64, device=self.device)
        f_sim = quat_rotate_inverse(q[:, None, :].expand(n, 2, 4), a_w + g)
        f_c = self._sim_to_body(f_sim)
        w_c = self._sim_to_body(w_b)[:, None, :].expand(n, 2, 3)
        mt = self.imu_mount_true.transpose(-1, -2)
        f_s = (mt @ f_c.unsqueeze(-1)).squeeze(-1)
        w_s = (mt @ w_c.unsqueeze(-1)).squeeze(-1)
        nz = torch.randn((n, 2, 6), generator=self.gen_dev, device=self.device, dtype=torch.float64)
        gyro = w_s + self.imu_gbias + nz[..., :3] * it["gyro_noise"][..., None]
        acc = f_s + self.imu_abias + nz[..., 3:] * it["accel_noise"][..., None]
        # the complementary filter at the IMU's own rate
        period = it["period"]
        r, p = self.filter_rp[..., 0], self.filter_rp[..., 1]
        r_a = torch.atan2(acc[..., 1], acc[..., 2])
        p_a = torch.atan2(-acc[..., 0], torch.sqrt(acc[..., 1] ** 2 + acc[..., 2] ** 2))
        tp = torch.tan(p)
        rd = gyro[..., 0] + torch.sin(r) * tp * gyro[..., 1] + torch.cos(r) * tp * gyro[..., 2]
        pd = torch.cos(r) * gyro[..., 1] - torch.sin(r) * gyro[..., 2]
        alpha = it["tau"] / (it["tau"] + period)
        r_new = alpha * (r + rd * period) + (1.0 - alpha) * r_a
        p_new = alpha * (p + pd * period) + (1.0 - alpha) * p_a
        self.filter_rp = torch.where(due[..., None], torch.stack([r_new, p_new], -1), self.filter_rp)
        sample = torch.cat([torch.stack([r_new, p_new], -1), gyro, acc], -1)
        push = due & ~self.imu_starved
        if bool(push.any()):
            e, s = push.nonzero(as_tuple=True)
            k = self.imu_pos[e, s]
            self.imu_vals[e, s, k] = sample[e, s]
            self.imu_sample[e, s, k] = self.next_imu[e, s]
            self.imu_arrive[e, s, k] = self.next_imu[e, s] + it["age"][e, s]
            self.imu_pos[e, s] = (k + 1) % self.k_imu
        self.v_last = torch.where(due[..., None], v_w[:, None, :].expand(n, 2, 3), self.v_last)
        self.t_last = torch.where(due, t_data[:, None].expand(n, 2), self.t_last)
        self.next_imu = torch.where(due, self.next_imu + period, self.next_imu)

    # -- the bus owner's view at this tick
    def latest(self) -> dict:
        """What the bus owner holds now: each board's newest arrived frame and its age, each IMU's newest arrived
        sample, its sample time and validity."""
        t = self.t
        ok_b = self.board_arrive <= t[:, None, None] + 1e-12
        key = torch.where(ok_b, self.board_arrive, torch.full_like(self.board_arrive, -math.inf))
        kb = key.argmax(-1)
        board = torch.gather(self.board_vals, 2, kb[..., None, None].expand(-1, -1, 1, len(BOARD_FIELDS))).squeeze(2)
        arrive = torch.gather(self.board_arrive, 2, kb[..., None]).squeeze(-1)
        emit = torch.gather(self.board_emit, 2, kb[..., None]).squeeze(-1)
        has_b = ok_b.any(-1)
        ok_i = self.imu_arrive <= t[:, None, None] + 1e-12
        key = torch.where(ok_i, self.imu_arrive, torch.full_like(self.imu_arrive, -math.inf))
        ki = key.argmax(-1)
        imu = torch.gather(self.imu_vals, 2, ki[..., None, None].expand(-1, -1, 1, len(IMU_FIELDS))).squeeze(2)
        sample = torch.gather(self.imu_sample, 2, ki[..., None]).squeeze(-1)
        receive = torch.gather(self.imu_arrive, 2, ki[..., None]).squeeze(-1)
        has_i = ok_i.any(-1)
        return {"board": board, "board_age": torch.where(has_b, t[:, None] - arrive, torch.full_like(arrive, math.inf)),
                "has_board": has_b, "board_emit": emit, "board_arrive": arrive, "imu": imu, "imu_sample": sample, "imu_receive": receive,
                "imu_ok": has_i & self.imu_valid, "now": t.clone()}

    def evaluate(self) -> tuple[dict, torch.Tensor, dict]:
        """``(raw fields, stop bits (N,), latest)`` at the current time."""
        lt = self.latest()
        raw = build_raw(self.contract, self.maps_y, lt["board"], self.cal, lt["imu"], lt["imu_ok"], self.mount_cal)
        bits = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        def mark(name, cond):
            nonlocal bits
            bits = bits | (cond.long() * STOP_BITS[name])

        mark("board_stale", ((~lt["has_board"]) | (lt["board_age"] > self.stale_board)).any(-1))
        mark("uncalibrated", (~self.homed).any(-1).any(-1))
        pot = lt["board"][..., BF["pot"]]
        inval = pot >= float(self.sen["hip"]["invalid_counts"])
        mark("pot_invalid", inval.any(-1))
        mark("hip_pot_dead_zone", ((pot <= float(self.sen["hip"]["dead_zone_counts"])) & ~inval).any(-1))
        mark("imu_invalid", (~lt["imu_ok"]).any(-1))
        age = self.t[:, None] - lt["imu_sample"]
        mark("imu_stale", (lt["imu_ok"] & ((age > self.stale_imu) | (age < -self.imu_ahead))).any(-1))
        self.stop_bits = bits
        return raw, bits, lt

    def stops(self) -> torch.Tensor:
        """``(N,)`` bool: a stale, invalid or uncalibrated input now (the episode ends; it never reaches the input)."""
        return self.evaluate()[1] != 0

    def observe(self, command: torch.Tensor, kind: str = "walker", dtype=torch.float32) -> torch.Tensor:
        """This tick's observation ``(N, obs_dim)`` (float32 for the env; the builder computes in float64);
        ``command`` in the contract body frame (``(N, 3)`` for the walker). Pushes the history once per tick: the
        previous tick's frame, unless the bus owner missed that tick (the robot built no frame for it)."""
        raw, _, _ = self.evaluate()
        lay = self.contract["layout"]
        start = 0
        command = command.double()
        for fld in lay["command"][kind]:
            raw[fld["name"]] = command[:, start:start + int(fld["n"])]
            start += int(fld["n"])
        frame = assemble_fields(lay["frame"], raw)
        fill = self.need_fill
        if bool(fill.any()):
            self.hist[fill] = frame[fill][:, None, :].expand(-1, self.history_ticks, -1)
        # the frame built for a tick the bus owner then missed never existed on the robot (a late tick builds
        # nothing): it is not pushed, so the history has the gap the Orin's has
        push = (~fill) & (self.t > self.last_t) & ~self.last_missed
        if bool(push.any()):
            self.hist[push] = torch.cat([self.hist[push][:, 1:], self.last_frame[push][:, None, :]], 1)
        self.last_frame = frame
        self.last_t = self.t.clone()
        self.filled_last = fill.clone()
        self.need_fill[:] = False
        obs = torch.cat([frame, assemble_fields(lay["limits"], raw), assemble_fields(lay["command"][kind], raw),
                         self.hist.reshape(self.num_envs, -1)], -1)
        return obs.to(dtype)

    # -- injections (tests, the smoke); a reset clears them
    def starve_board(self, env_ids, legs) -> None:
        for leg in legs:
            self.board_starved[env_ids, self.legs.index(leg)] = True

    def starve_imu(self, env_ids, slot: str) -> None:
        self.imu_starved[env_ids, IMU_SLOTS.index(slot)] = True

    def invalidate_imu(self, env_ids, slot: str) -> None:
        self.imu_valid[env_ids, IMU_SLOTS.index(slot)] = False

    def unhome(self, env_ids, leg: str, letter: str) -> None:
        self.homed[env_ids, {"K": 0, "Y": 1}[letter], self.legs.index(leg)] = False

    # -- the Orin's view of one env (the golden test)
    def robot_state(self, env: int) -> dict:
        """Env ``env``'s bus as ``firmware.stm.robot_state.robot_state()`` shapes it (the fields the builder reads)."""
        lt = self.latest()
        now = float(lt["now"][env])
        boards = []
        for b, leg_id in enumerate(self.contract["leg_ids"]):
            v = lt["board"][env, b].tolist()
            age = float(lt["board_age"][env, b])
            age = None if not math.isfinite(age) else age
            f = dict(zip(BOARD_FIELDS, v))
            joints = [
                {"joint_id": 1, "name": "Y", "hall": int(f["hall_y"]), "pot": 0, "duty": f["duty_y"], "current_ma": 0,
                 "lower": False, "upper": False, "homed_this_boot": bool(self.homed[env, 1, b])},
                {"joint_id": 2, "name": "H", "hall": 0, "pot": int(f["pot"]), "duty": f["duty_h"],
                 "current_ma": int(f["ma_h"]), "lower": bool(f["lo_h"]), "upper": bool(f["hi_h"]),
                 "homed_this_boot": "unknown"},
                {"joint_id": 3, "name": "K", "hall": int(f["hall_k"]), "pot": 0, "duty": f["duty_k"],
                 "current_ma": int(f["ma_k"]), "lower": bool(f["lo_k"]), "upper": bool(f["hi_k"]),
                 "homed_this_boot": bool(self.homed[env, 0, b])},
            ]
            boards.append({"leg_id": leg_id, "present": bool(lt["has_board"][env, b]), "telemetry_age_s": age,
                           "status_age_s": age, "joints": joints})
        imu = {}
        for i, slot in enumerate(IMU_SLOTS):
            v = lt["imu"][env, i].tolist()
            imu[slot] = {"valid": bool(self.imu_valid[env, i]), "frame": self.nom["imu"][slot]["frame"],
                         "values": {"roll_rad": v[0], "pitch_rad": v[1], "gyro_rad_s": v[2:5], "accel_m_s2": v[5:8]},
                         "sample_time": float(lt["imu_sample"][env, i]), "receive_time": float(lt["imu_receive"][env, i])}
        return {"v": 1, "now": now, "boards": boards, "imu": imu}

    def calibration(self, env: int) -> dict:
        """Env ``env``'s calibration view (``obs_contract.ContractBuilder``'s input)."""
        letters = {"hip": "H", "knee": "K", "yaw": "Y"}
        joints = {}
        for b, leg_id in enumerate(self.contract["leg_ids"]):
            joints[str(leg_id)] = {letters[typ]: {key: float(self.cal[(typ, key)][env, b])
                                                  for key in self.contract["calibration_fields"][typ]}
                                   for typ in TYPES}
        imu = {slot: {"frame": self.nom["imu"][slot]["frame"],
                      "mount_rpy_rad": list(self.nom["imu"][slot]["mount_rpy_rad"])} for slot in IMU_SLOTS}
        return {"joints": joints, "imu": imu, "leg_geometry": self.contract["leg_geometry"]}


# ------------------------------------------------------------------------------------------------ build / terms
def build_obs_contract(action_cfg, term, env, linkage) -> ContractSampler | None:
    """A :class:`ContractSampler` for an action cfg carrying :data:`CONTRACT_ATTR`, else None (nothing is built).
    Needs the duty action mode (duty, current and the limit flags are the motor law's) and the contract's leg geometry
    (its linkage maps and the SLA08 pot are that plant's)."""
    spec = getattr(action_cfg, CONTRACT_ATTR, None)
    if not spec:
        return None
    spec = dict(spec)
    contract = load_contract()
    if spec != {"version": contract["version"]}:
        raise ValueError(f"actions.joint_pos.{CONTRACT_ATTR} must be {{'version': {contract['version']}}} (the "
                         f"contract file's), got {spec!r}")
    if not getattr(action_cfg, "duty_actuator", None):
        raise ValueError("KRABBY_OBS_CONTRACT needs KRABBY_ACTION_MODE=duty (its duty, current and limit flags are the "
                         "motor law's)")
    geometry = getattr(linkage, "LEG_GEOMETRY", None)
    if geometry != contract["leg_geometry"] or linkage.DEFAULT_KNEE_MOUNT != linkage.KNEE_MOUNT_FEMUR:
        raise ValueError(f"KRABBY_OBS_CONTRACT: the contract's maps are the {contract['leg_geometry']!r} plant's "
                         f"(femur-mounted knee); this plant is {geometry!r} ({linkage.DEFAULT_KNEE_MOUNT})")
    names = term._joint_names
    leg_names = {"hip": [names[c].split("_")[0] for c in term._pitch_action_cols],
                 "knee": [names[c].split("_")[0] for c in term._knee_action_cols],
                 "yaw": [names[c].split("_")[0] for c in term._cam_action_cols]}
    for typ, legs in leg_names.items():
        if sorted(legs) != sorted(contract["legs"]):
            raise ValueError(f"KRABBY_OBS_CONTRACT: the action term's {typ} legs {legs} are not {contract['legs']}")
    return ContractSampler(contract, term.num_envs, term.device, getattr(env.cfg, "seed", None), linkage,
                           float(env.physics_dt), float(env.step_dt), leg_names)


def walker_command(env, command_name: str = "base_velocity") -> torch.Tensor:
    """The walker's ``(vx, vy, wz)`` command term, in the contract body frame (the sim body turned 180 deg about z)."""
    cmd = env.command_manager.get_command(command_name)[:, :3]
    return cmd * torch.tensor([-1.0, -1.0, 1.0], dtype=cmd.dtype, device=cmd.device)


def contract_observation(env, action_name: str = "joint_pos", command_name: str = "base_velocity") -> torch.Tensor:
    """Observation term: the contract's vector (``obs_dim``, float32), the walker's command."""
    term = env.action_manager.get_term(action_name)
    return term._contract.observe(walker_command(env, command_name))


def contract_stop(env, action_name: str = "joint_pos") -> torch.Tensor:
    """Termination: a stale, invalid or uncalibrated input (all False without the contract)."""
    term = env.action_manager.get_term(action_name)
    contract = getattr(term, "_contract", None)
    if contract is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return contract.stops()
