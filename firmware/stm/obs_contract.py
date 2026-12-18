"""The observation contract's builder on the Orin (P6a2 PR C, 2026-12-18): robot state in, network input out.

``obs_contract.json`` (next to this file) is the contract: DESIGN decision 2's fields, their order, units, offsets and
scales, the history length, the rates and stale bounds, the stop rules and decision 3's trained-range slots. This
module reads it and turns one ``firmware.stm.robot_state.robot_state()`` snapshot, the robot's calibration and the
command into the observation vector a network reads, or into a stop. The sim builds the same vector with its own torch
builder (``parkour_tasks/crab_hex_forward_task/mdp/contract_obs.py``); ``tests/unit/test_obs_contract.py`` holds the
two equal to 1e-6 on the same inputs.

Nothing here sends on CAN or opens a bus: it reads plain dicts. numpy, json and math only (numpy is in the HAL's lock;
torch is never imported).

The calibration it reads is the contract's calibration view (``calibration_fields`` in the JSON), one dict per robot::

    {"joints": {"1": {"H": {"pot_lo", "pot_hi", "limit_lo", "limit_hi", "stall_ma", "vref_mv", "duty_cap",
                            "pin_u_in", "pin_d_in", "pin_r_in", "pin_phase_deg"},
                      "K": {"counts_per_mm", "home_count", "limit_lo", "limit_hi", "stall_ma", "vref_mv", "duty_cap"},
                      "Y": {"period", "centre", "arc_lo", "arc_hi", "vref_mv", "duty_cap", "crank_k"}}, ... "6": {...}},
     "imu": {"zed": {"frame", "mount_rpy_rad"}, "separate": {"frame", "mount_rpy_rad"}},
     "leg_geometry": "hw_2026_11_24_sla08"}

Limits and long-arc ends are in the joint's own counts, as the board and P3 hold them; the trained ranges compare
them from their frame's origin (``home_count``, ``centre``), and the yaw's ``period`` is signed: positive when the
hall count rises as the crank turns counter-clockwise from above (the contract's + crank), negative when it falls.
P3b-d's calibration file does not carry all of these yet (P3b's pairs and position frame, P3d's period, centre and
long-arc ends); mapping it into this view is P6f's.

Stops (decision 2: "an invalid or stale IMU, a stale board or an uncalibrated joint is a stop, never an input"; the
names are the contract's ``stops``): a board missing, or its TELEMETRY or STATUS older than ``stale_s.board``; a knee or
yaw not homed this boot (``homed_this_boot`` must be ``True``: their hall zero dies with a reboot, P3 decision 7); a hip
pot at or above ``invalid_counts`` (the board's invalid-wiper rule) or at or below ``dead_zone_counts`` (see the hip
pot note in the JSON); an IMU slot invalid, in another frame than its calibration's, missing values, or with a sample
older than ``stale_s.imu`` or stamped more than ``stale_s.imu_ahead`` after ``now`` (another clock); and a value in
the observation that is not finite.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_PATH = Path(__file__).resolve().parent / "obs_contract.json"
TYPES = ("hip", "knee", "yaw")
LETTER = {"hip": "H", "knee": "K", "yaw": "Y"}
IMU_SLOTS = ("zed", "separate")


class ContractRefused(RuntimeError):
    """The runtime refuses to start: the calibration lies outside the contract's trained ranges (decision 3), a
    trained range was never recorded, or the calibration is incomplete."""


def load_contract(path: str | Path | None = None) -> dict:
    with open(CONTRACT_PATH if path is None else path, encoding="utf-8") as fh:
        contract = json.load(fh)
    if contract.get("contract") != "krabby-obs-contract":
        raise ValueError(f"{path or CONTRACT_PATH}: not an observation contract")
    return contract


# ---------------------------------------------------------------------------------------------------- the maths
def interp_map(x, table: dict) -> np.ndarray:
    """The contract's map (``x0``, ``x1``, ``n`` uniform points, ``y``) at ``x``, linear, clamped to its ends."""
    x0, x1, n = float(table["x0"]), float(table["x1"]), int(table["n"])
    y = np.asarray(table["y"], dtype=np.float64)
    dx = (x1 - x0) / (n - 1)
    # a NaN reading (a stop) must not become an index: it reads the map's first point
    s = (np.clip(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=x0), x0, x1) - x0) / dx
    i = np.clip(np.floor(s), 0, n - 2).astype(np.int64)
    w = s - i
    return y[i] * (1.0 - w) + y[i + 1] * w


def hip_rod_m(pot, cal_lo, cal_hi, sensors: dict) -> np.ndarray:
    """Pot counts -> rod length (m): the calibration's two switch-end counts span the stroke."""
    s = sensors["hip"]
    pot, lo, hi = (np.asarray(v, dtype=np.float64) for v in (pot, cal_lo, cal_hi))
    return s["rod_at_lower_switch_m"] + (pot - lo) * (s["stroke_m"] / (hi - lo))


def knee_rod_m(hall, counts_per_mm, home_count, sensors: dict) -> np.ndarray:
    """Hall counts -> rod length (m): counts from home (the retracted end) at the calibration's counts per mm."""
    hall, cpm, home = (np.asarray(v, dtype=np.float64) for v in (hall, counts_per_mm, home_count))
    return sensors["knee"]["rod_at_home_m"] + (hall - home) / (cpm * 1000.0)


def crank_rad(hall, period, centre) -> np.ndarray:
    """Hall counts -> the yaw motor's crank angle (rad), 0 at the calibration's centre."""
    hall, period, centre = (np.asarray(v, dtype=np.float64) for v in (hall, period, centre))
    return 2.0 * math.pi * (hall - centre) / period


def crank_to_joint(theta, k: float) -> np.ndarray:
    """The crank map: ``theta_hip = atan2(K sin(theta), 1 + K cos(theta))``."""
    theta = np.asarray(theta, dtype=np.float64)
    return np.arctan2(k * np.sin(theta), 1.0 + k * np.cos(theta))


def rpy_matrix(rpy) -> np.ndarray:
    """``Rz(yaw) Ry(pitch) Rx(roll)``: the mount, sensor axes in the body frame."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]], dtype=np.float64)


def imu_to_body(roll, pitch, gyro, mount) -> tuple[float, float, np.ndarray]:
    """A slot's roll, pitch (its own frame) and gyro -> the body frame through the calibration's mount: the up vector
    ``(-sin p, sin r cos p, cos r cos p)`` turned by the mount gives the body's roll and pitch; the gyro turns with it."""
    r, p = float(roll), float(pitch)
    up = mount @ np.array([-math.sin(p), math.sin(r) * math.cos(p), math.cos(r) * math.cos(p)], dtype=np.float64)
    roll_b = math.atan2(up[1], up[2])
    pitch_b = math.atan2(-up[0], math.sqrt(up[1] * up[1] + up[2] * up[2]))
    return roll_b, pitch_b, mount @ np.asarray(gyro, dtype=np.float64)


def assemble(contract: dict, raw: dict, history: np.ndarray, kind: str) -> np.ndarray:
    """The observation vector: frame | limits | command | history (oldest first), each field ``(x - offset) * scale``."""
    frame = frame_vector(contract, raw)
    rest = [((np.asarray(raw[f["name"]], dtype=np.float64) - f["offset"]) * f["scale"]).reshape(-1)
            for f in contract["layout"]["limits"] + contract["layout"]["command"][kind]]
    return np.concatenate([frame] + rest + [history.reshape(-1)])


def frame_vector(contract: dict, raw: dict) -> np.ndarray:
    return np.concatenate([((np.asarray(raw[f["name"]], dtype=np.float64) - f["offset"]) * f["scale"]).reshape(-1)
                           for f in contract["layout"]["frame"]])


def frame_dim(contract: dict) -> int:
    return sum(int(f["n"]) for f in contract["layout"]["frame"])


def obs_dim(contract: dict, kind: str = "walker") -> int:
    lay = contract["layout"]
    return (frame_dim(contract) * (1 + int(contract["history_ticks"])) + sum(int(f["n"]) for f in lay["limits"])
            + sum(int(f["n"]) for f in lay["command"][kind]))


# ---------------------------------------------------------------------------------------------------- decision 3
def _frame_value(typ: str, key: str, joint: dict, value):
    """A count in its joint's own frame (the trained ranges' convention, ``trained_ranges.note``): knee limits from
    ``home_count``; the yaw's arc ends from ``centre`` in the + crank sense; the yaw's period as ``|period|``."""
    try:
        if typ == "knee" and key in ("limit_lo", "limit_hi"):
            return float(value) - float(joint["home_count"])
        if typ == "yaw" and key in ("arc_lo", "arc_hi"):
            return (float(value) - float(joint["centre"])) * math.copysign(1.0, float(joint["period"]))
        if typ == "yaw" and key == "period":
            return abs(float(value))
    except (KeyError, TypeError, ValueError):
        return value
    return value


def calibration_values(calibration: dict) -> dict:
    """``{slot name: [values over the robot]}`` for every trained-range slot the calibration fills, each count in its
    joint's own frame (:func:`_frame_value`; P6e's export of the trained ranges uses this function too)."""
    out: dict[str, list] = {}
    for leg in calibration["joints"].values():
        for typ in TYPES:
            joint = leg[LETTER[typ]]
            for key, value in joint.items():
                out.setdefault(f"{typ}.{key}", []).append(_frame_value(typ, key, joint, value))
    for slot in IMU_SLOTS:
        for axis, value in zip(("roll", "pitch", "yaw"), calibration["imu"][slot]["mount_rpy_rad"]):
            out.setdefault(f"imu.{slot}.mount_{axis}_rad", []).append(value)
    return out


def missing_fields(contract: dict, calibration: dict) -> list[str]:
    """Every calibration value the builder reads and this calibration lacks (each leg's joints, each IMU slot)."""
    problems = []
    joints = calibration.get("joints") if isinstance(calibration, dict) else None
    for leg in contract["leg_ids"]:
        leg_cal = (joints or {}).get(str(leg)) or {}
        for typ in TYPES:
            joint = leg_cal.get(LETTER[typ]) or {}
            gone = [key for key in contract["calibration_fields"][typ] if not isinstance(joint.get(key), (int, float))]
            if gone:
                problems.append(f"calibration incomplete: leg {leg} {LETTER[typ]} lacks {gone}")
    imu = calibration.get("imu") if isinstance(calibration, dict) else None
    for slot in IMU_SLOTS:
        s = (imu or {}).get(slot) or {}
        mount = s.get("mount_rpy_rad")
        if not isinstance(s.get("frame"), str) or not (isinstance(mount, (list, tuple)) and len(mount) == 3):
            problems.append(f"calibration incomplete: imu {slot} needs a frame and a 3-value mount_rpy_rad")
    return problems


def check_calibration(contract: dict, calibration: dict) -> list[str]:
    """Every reason the runtime refuses this calibration (decision 3): a trained range never recorded (P6e fills the
    slots from a training run), a value outside its range, a missing value, or another leg geometry. Empty = start."""
    problems = missing_fields(contract, calibration)
    if problems:
        return problems
    if calibration.get("leg_geometry") != contract["leg_geometry"]:
        problems.append(f"leg_geometry {calibration.get('leg_geometry')!r} is not the contract's "
                        f"{contract['leg_geometry']!r} (its linkage maps)")
    values = calibration_values(calibration)
    for name, slot in contract["trained_ranges"].items():
        if not isinstance(slot, dict) or slot.get("origin") or "lo" not in slot:
            continue  # a count frame's origin is not range-checked (trained_ranges.note)
        lo, hi = slot.get("lo"), slot.get("hi")
        if lo is None or hi is None:
            problems.append(f"{name}: trained range not recorded (P6e fills it from the training run)")
            continue
        got = values.get(name)
        if not got:
            problems.append(f"{name}: missing from the calibration")
            continue
        bad = [v for v in got if not (isinstance(v, (int, float)) and math.isfinite(v) and lo <= v <= hi)]
        if bad:
            problems.append(f"{name}: {bad} outside the trained range [{lo}, {hi}]")
    return problems


# ---------------------------------------------------------------------------------------------------- the builder
class BuildResult:
    __slots__ = ("obs", "stop", "reasons", "raw")

    def __init__(self, obs, stop, reasons, raw):
        self.obs, self.stop, self.reasons, self.raw = obs, stop, reasons, raw


def _num(value) -> float:
    return float("nan") if value is None else float(value)


class ContractBuilder:
    """One robot's builder: ``build(state, command)`` per bus-owner tick.

    ``check_ranges`` (default True) refuses a calibration outside the contract's trained ranges, or a contract whose
    ranges were never recorded (:class:`ContractRefused`); tests and the desk rig may pass False. The history holds the
    last ``history_ticks`` frames: a new ``state["now"]`` pushes the previous frame, a repeated one does not, and the
    first build fills it with its own frame (the sim's reset does the same). A stop clears it, so the first build
    after one starts afresh (the sim's next episode does), and a tick the bus owner skips pushes nothing (the sim
    pushes nothing for a missed tick either)."""

    def __init__(self, contract: dict, calibration: dict, *, check_ranges: bool = True):
        self.contract = contract
        problems = check_calibration(contract, calibration) if check_ranges else missing_fields(contract, calibration)
        if problems:
            raise ContractRefused("the runtime refuses this calibration: " + "; ".join(problems))
        self.cal = calibration
        self.sensors = contract["sensors"]
        self.k = float(contract["sensors"]["yaw"]["crank_k"])
        self.legs = [str(i) for i in contract["leg_ids"]]
        self._col = {}
        for typ in TYPES:
            for key in contract["calibration_fields"][typ]:
                self._col[(typ, key)] = np.array([float(calibration["joints"][leg][LETTER[typ]][key])
                                                  for leg in self.legs], dtype=np.float64)
        self._mount = {slot: rpy_matrix(calibration["imu"][slot]["mount_rpy_rad"]) for slot in IMU_SLOTS}
        self.history = None
        self._last_now = None
        self._last_frame = None

    def reset(self) -> None:
        self.history = None
        self._last_now = None
        self._last_frame = None

    def c(self, typ: str, key: str) -> np.ndarray:
        return self._col[(typ, key)]

    def raw(self, state: dict[str, Any], command) -> tuple[dict, list[str]]:
        """The contract's fields in their units (before offset and scale), and the stop reasons (empty = none)."""
        con, sen = self.contract, self.sensors
        stale = con["stale_s"]
        reasons: list[str] = []
        boards = {int(b["leg_id"]): b for b in state.get("boards", [])}
        n = len(self.legs)
        f = {name: np.zeros(n) for name in ("pot", "hall_k", "hall_y", "duty_h", "duty_k", "duty_y", "ma_h", "ma_k")}
        flags = {name: np.zeros(n) for name in ("hip_at_lower", "hip_at_upper", "knee_at_lower", "knee_at_upper")}
        for i, leg in enumerate(self.legs):
            board = boards.get(int(leg))
            if board is None or not board.get("present", False):
                reasons.append(f"board_stale:{leg}")
                continue
            age, s_age = board.get("telemetry_age_s"), board.get("status_age_s")
            if age is None or not age <= stale["board"] or s_age is None or not s_age <= stale["board"]:
                reasons.append(f"board_stale:{leg}")
            joints = {str(j["name"]): j for j in board.get("joints", [])}
            h, k, y = joints.get("H", {}), joints.get("K", {}), joints.get("Y", {})
            f["pot"][i], f["hall_k"][i], f["hall_y"][i] = _num(h.get("pot")), _num(k.get("hall")), _num(y.get("hall"))
            f["duty_h"][i], f["duty_k"][i], f["duty_y"][i] = (_num(j.get("duty")) for j in (h, k, y))
            f["ma_h"][i], f["ma_k"][i] = _num(h.get("current_ma")), _num(k.get("current_ma"))
            flags["hip_at_lower"][i], flags["hip_at_upper"][i] = float(bool(h.get("lower"))), float(bool(h.get("upper")))
            flags["knee_at_lower"][i], flags["knee_at_upper"][i] = float(bool(k.get("lower"))), float(bool(k.get("upper")))
            for name, joint in (("K", k), ("Y", y)):
                if joint.get("homed_this_boot") is not True:
                    reasons.append(f"uncalibrated:{leg}{name}")
            pot = f["pot"][i]
            if not math.isfinite(pot) or pot >= sen["hip"]["invalid_counts"]:
                reasons.append(f"pot_invalid:{leg}")
            elif pot <= sen["hip"]["dead_zone_counts"]:
                reasons.append(f"hip_pot_dead_zone:{leg}")
            if not all(math.isfinite(v) for v in (f["hall_k"][i], f["hall_y"][i], f["duty_h"][i], f["duty_k"][i],
                                                  f["duty_y"][i], f["ma_h"][i], f["ma_k"][i])):
                reasons.append(f"board_stale:{leg}")
        raw: dict[str, np.ndarray] = {}
        maps = con["maps"]
        raw["hip_rod"] = hip_rod_m(f["pot"], self.c("hip", "pot_lo"), self.c("hip", "pot_hi"), sen)
        raw["hip_angle"] = interp_map(raw["hip_rod"], maps["hip"])
        raw["knee_rod"] = knee_rod_m(f["hall_k"], self.c("knee", "counts_per_mm"), self.c("knee", "home_count"), sen)
        raw["knee_angle"] = interp_map(raw["knee_rod"], maps["knee"])
        raw["yaw_crank"] = crank_rad(f["hall_y"], self.c("yaw", "period"), self.c("yaw", "centre"))
        raw["yaw_angle"] = crank_to_joint(raw["yaw_crank"], self.k)
        raw["hip_duty"], raw["knee_duty"], raw["yaw_duty"] = f["duty_h"], f["duty_k"], f["duty_y"]
        raw["hip_current"] = np.clip(np.sign(f["duty_h"]) * f["ma_h"] / self.c("hip", "stall_ma"), -1.0, 1.0)
        raw["knee_current"] = np.clip(np.sign(f["duty_k"]) * f["ma_k"] / self.c("knee", "stall_ma"), -1.0, 1.0)
        raw.update(flags)
        # limits: the calibration's counts through the same conversions
        for typ, conv in (("hip", lambda c: hip_rod_m(c, self.c("hip", "pot_lo"), self.c("hip", "pot_hi"), sen)),
                          ("knee", lambda c: knee_rod_m(c, self.c("knee", "counts_per_mm"),
                                                        self.c("knee", "home_count"), sen))):
            for end in ("lo", "hi"):
                rod = conv(self.c(typ, f"limit_{end}"))
                raw[f"{typ}_limit_{end}_rod"] = rod
                raw[f"{typ}_limit_{end}_angle"] = interp_map(rod, maps[typ])
        for end in ("lo", "hi"):
            crank = crank_rad(self.c("yaw", f"arc_{end}"), self.c("yaw", "period"), self.c("yaw", "centre"))
            raw[f"yaw_limit_{end}_crank"] = crank
            raw[f"yaw_limit_{end}_angle"] = crank_to_joint(crank, self.k)
        # IMUs
        now = float(state["now"])
        imus = state.get("imu") or {}
        for slot in IMU_SLOTS:
            s = imus.get(slot) or {}
            cal = self.cal["imu"][slot]
            values = s.get("values") or {}
            gyro = values.get("gyro_rad_s")
            roll, pitch = values.get("roll_rad"), values.get("pitch_rad")
            sample = s.get("sample_time")
            ok = (bool(s.get("valid")) and s.get("frame") == cal["frame"] and roll is not None and pitch is not None
                  and isinstance(gyro, (list, tuple)) and len(gyro) == 3 and all(g is not None for g in gyro)
                  and all(math.isfinite(float(v)) for v in [roll, pitch, *gyro]))
            if not ok:
                reasons.append(f"imu_invalid:{slot}")
                raw[f"imu_{slot}_gyro"], raw[f"imu_{slot}_rp"] = np.zeros(3), np.zeros(2)
                continue
            age = None if sample is None else now - float(sample)
            # a sample stamped after now beyond stale_s.imu_ahead is on another clock: a stop, never a fresh sample
            if age is None or not -float(stale["imu_ahead"]) <= age <= float(stale["imu"]):
                reasons.append(f"imu_stale:{slot}")
            r_b, p_b, g_b = imu_to_body(roll, pitch, gyro, self._mount[slot])
            raw[f"imu_{slot}_gyro"], raw[f"imu_{slot}_rp"] = g_b, np.array([r_b, p_b])
        raw["command"] = np.asarray(command, dtype=np.float64).reshape(-1)
        return raw, reasons

    def build(self, state: dict[str, Any], command, kind: str = "walker") -> BuildResult:
        """This tick's observation (float64), or a stop. ``command``: the walker's ``(vx, vy, wz)`` in the contract's
        body frame, or the stand nets' ``(h_lim, q(h_lim) x 12)``."""
        cmd_fields = self.contract["layout"]["command"][kind]
        want = sum(int(f["n"]) for f in cmd_fields)
        raw, reasons = self.raw(state, command)
        if raw["command"].size != want:
            raise ValueError(f"command for {kind!r} has {raw['command'].size} values, the contract {want}")
        start = 0
        for fld in cmd_fields:
            raw[fld["name"]] = raw["command"][start:start + int(fld["n"])]
            start += int(fld["n"])
        frame = frame_vector(self.contract, raw)
        now = float(state["now"])
        ticks = int(self.contract["history_ticks"])
        if self.history is None:
            self.history = np.repeat(frame[None, :], ticks, axis=0)
        elif now != self._last_now:
            self.history = np.concatenate([self.history[1:], self._last_frame[None, :]], axis=0)
        self._last_now, self._last_frame = now, frame
        obs = assemble(self.contract, raw, self.history, kind)
        if not reasons and not bool(np.isfinite(obs).all()):
            reasons.append("nonfinite")  # a value no other stop explains (a calibration that divides by zero)
        stop = bool(reasons)
        if stop:
            self.reset()  # the next build after a stop starts the history afresh, as the sim's episode after one
        return BuildResult(None if stop else obs, stop, reasons, raw | {"_obs": obs})


__all__ = ["CONTRACT_PATH", "ContractRefused", "ContractBuilder", "BuildResult", "load_contract", "check_calibration",
           "missing_fields", "calibration_values", "interp_map", "hip_rod_m", "knee_rod_m", "crank_rad", "crank_to_joint", "rpy_matrix",
           "imu_to_body", "assemble", "frame_vector", "frame_dim", "obs_dim"]
