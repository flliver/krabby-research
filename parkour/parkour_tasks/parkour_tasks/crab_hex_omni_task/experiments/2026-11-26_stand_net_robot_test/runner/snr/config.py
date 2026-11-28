"""Runner settings (JSON) and the per-session file (the six knee strokes from B1, results of earlier steps).

Every threshold PLAN sets from B2, B3 or B5 is a setting listed in :data:`PROVISIONAL` (REPORT.md lists them too).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import layout as L

MODEL_1500 = ("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs/"
              "SH_HW1124_FT_s19/model_1500.pt")
MODEL_1500_SHA = "57d8e8bbb58982ce14d762f9cccf0423b6cbb248b08dd8baa65799648f899816"

STROKE_REFUSE = (745, 825)      # the runner refuses a stroke outside this
STROKE_WARN = (765, 801)        # and warns outside this


@dataclass
class Settings:
    # the net (D1: H19's net drops in by changing these two)
    ckpt_path: str = MODEL_1500
    ckpt_sha256: str = MODEL_1500_SHA
    deadband: float = 0.25                     # the action deadband the net was trained with (must be 0.25)
    floor_residual_trigger: float = 0.25       # the floor residual abort, |r| >= this (<= deadband)
    # the port
    port: str = "COM6"
    baud: int = 250000
    expected_version: object = "hallcal-1125"  # one string for all three boards, or [FRONT, LEFT, RIGHT]
    expected_commit: object = "6cb51640"       # (the host build answers dev-local|-|-: a setting, CARD "V")
    # rate (B3 sets these)
    net_hz: float = 10.0
    max_step_counts: float = 25.0              # per-send change limit, counts (hip counts / knee c)
    # monitor
    follower_age_s: float = 0.150
    front_age_s: float = 0.5
    loop_stall_extra_s: float = 0.100
    prestall_pwm: int = 60
    prestall_window_s: float = 0.5
    prestall_edges: int = 3
    stop_band_edges: float = 20.0              # B2 measures it; firmware drive-off band until then
    wrong_way_margin_edges: float = 6.0
    target_still_s: float = 0.3
    leg_spread_edges: float = 60.0             # B5 sets it from the unloaded spread
    tilt_rad: float = 0.1
    post_h_watch_s: float = 1.0                # after every H: telemetry must show every joint undriven
    imu_max_age_s: float = 0.5
    table_hip_max: float = 560.0
    table_hip_abort_margin: float = 20.0
    floor_hip_band: tuple = (337.0, 594.0)     # D6: posture map 0.80-0.91 m (397-534) + 60
    # settled rows
    settle_frames: int = 3
    settle_timeout_s: float = 20.0
    # IMU (D3): "zeros" or "live"
    imu_mode: str = "zeros"
    # observation choices (A2 sweeps them)
    joint_vel: str = "zero"
    last_action_cams: str = "net"
    action_delay: int = 0
    tile_flags: tuple = (0.0, 1.0)
    # step tools
    b2_steps_edges: tuple = (60, 120, 200)
    b3_rates_hz: tuple = (5.0, 10.0, 20.0)
    b3_seconds: float = 60.0
    b3_step_edges: int = 80                    # latency probe: >= the 60-80 breakaway, or nothing moves
    b4_seconds: float = 300.0
    b5_hold_s: float = 120.0
    b5_low_m: float = 0.80
    b5_cycles: int = 3
    b5_dwell_s: float = 10.0
    b5_knee_expect_deg: tuple = (79.0, 68.0)
    b5_knee_lr_tol_deg: float = 3.0
    b5_knee_abs_tol_deg: float = 5.0
    c1_pwms: tuple = (80, 100, 128, 150)
    c1_push_s: float = 0.5
    c1_still_s: float = 0.25
    c1_still_edges: int = 3
    c1_max_tries: int = 3
    c1_backdrive_s: float = 3.0
    c1_hip_counts: float = 534.0
    c1_knee_c: float = 390.0
    d1_sag_edges: int = 12
    d2_shadow_s: float = 300.0
    d2_run_s: float = 600.0
    d3_knee_range_edges: float = 83.0
    d3_upstep_force_kg: float = 26.0
    # recorder
    out_dir: str = "runner_logs"

    @classmethod
    def load(cls, path=None, **overrides) -> "Settings":
        data = {}
        if path is not None:
            data = json.loads(Path(path).read_text())
        data.update(overrides)
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names - {"_comment", "provisional"})
        if unknown:
            raise ValueError(f"unknown settings: {unknown}")
        kw = {}
        for f in fields(cls):
            if f.name in data:
                v = data[f.name]
                kw[f.name] = tuple(v) if isinstance(v, list) else v
        return cls(**kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def problems(self, *, rehearsal: bool = False) -> list[str]:
        """Range checks (S11, C5): a slip in the JSON must not lengthen a jog, switch a PLAN trigger off or move the
        observation off A2's checked choices. ``rehearsal`` (A3's harness only, never a settings file) allows A3's
        shortened D2."""
        out = []

        def rng(name, lo, hi):
            v = getattr(self, name)
            try:
                ok = lo <= float(v) <= hi
            except (TypeError, ValueError):
                ok = False
            if not ok:
                out.append(f"{name}={v!r} outside [{lo}, {hi}]")
        if self.deadband != 0.25:
            out.append(f"deadband={self.deadband!r}: model_1500 was trained at 0.25")
        rng("floor_residual_trigger", 0.0, self.deadband)
        rng("net_hz", 5.0, 20.0)
        rng("max_step_counts", 5.0, 50.0)
        rng("follower_age_s", 0.05, 0.3)
        rng("front_age_s", 0.1, 1.0)
        rng("loop_stall_extra_s", 0.05, 0.2)
        if self.prestall_pwm != 60 or self.prestall_edges != 3 or self.prestall_window_s != 0.5:
            out.append("the pre-stall rule is PLAN's: PWM 60, 3 edges, 0.5 s")
        rng("stop_band_edges", 5.0, 40.0)
        rng("wrong_way_margin_edges", 2.0, 30.0)
        rng("leg_spread_edges", 10.0, 150.0)
        rng("tilt_rad", 0.02, 0.2)
        rng("imu_max_age_s", 0.1, 1.0)
        rng("post_h_watch_s", 0.5, 3.0)
        if self.table_hip_max != 560.0:
            out.append("table_hip_max is PLAN's 560")
        rng("table_hip_abort_margin", 0.0, 40.0)
        try:
            lo, hi = (float(x) for x in self.floor_hip_band)
            band_ok = 337.0 <= lo < hi <= 594.0
        except (TypeError, ValueError):
            band_ok = False
        if not band_ok:
            out.append(f"floor_hip_band {self.floor_hip_band} outside PLAN D6's 337-594")
        rng("target_still_s", 0.1, 1.0)
        if rehearsal:
            rng("d2_shadow_s", 1.0, 600.0)
            rng("d2_run_s", 1.0, 1200.0)
        else:
            rng("d2_shadow_s", 300.0, 600.0)           # PLAN D2: 5 min shadow, 10 min run
            rng("d2_run_s", 600.0, 1200.0)
        rng("b4_seconds", 60.0, 900.0)
        rng("b5_hold_s", 30.0, 600.0)
        rng("b5_dwell_s", 2.0, 60.0)
        rng("b5_cycles", 1, 5)
        rng("b3_seconds", 10.0, 300.0)
        rng("b5_knee_lr_tol_deg", 1.0, 5.0)
        rng("b5_knee_abs_tol_deg", 1.0, 10.0)
        rng("d3_knee_range_edges", 20.0, 200.0)
        for name in ("expected_version", "expected_commit"):
            v = getattr(self, name)
            vals = [v] if isinstance(v, str) else list(v) if isinstance(v, (list, tuple)) else [None]
            if (not isinstance(v, str) and len(vals) != 3) or not all(isinstance(x, str) and x.strip() for x in vals):
                out.append(f"{name}={v!r}: a non-empty string, or three ([FRONT, LEFT, RIGHT])")
        # the observation choices A2 checked (the start self-check also catches a moved residual)
        if (self.joint_vel, self.last_action_cams, int(self.action_delay)) != ("zero", "net", 0) \
                or tuple(float(x) for x in self.tile_flags) != (0.0, 1.0):
            out.append(f"observation choices joint_vel={self.joint_vel!r} last_action_cams={self.last_action_cams!r} "
                       f"action_delay={self.action_delay!r} tile_flags={self.tile_flags!r}: A2 checked zero / net / 0 "
                       "/ (0, 1) only")
        if not all(60 <= int(p) <= 150 for p in self.c1_pwms):
            out.append(f"c1_pwms {self.c1_pwms}: each 60-150 (+ = extend)")
        rng("c1_push_s", 0.2, 1.0)
        rng("c1_still_s", 0.1, 0.5)
        rng("c1_backdrive_s", 0.0, 10.0)
        rng("settle_timeout_s", 3.0, 60.0)
        if not all(10 <= int(x) <= 300 for x in self.b2_steps_edges):
            out.append(f"b2_steps_edges {self.b2_steps_edges}: each 10-300")
        rng("b3_step_edges", 20, 150)
        rng("c1_hip_counts", 300.0, 560.0)
        rng("c1_knee_c", 100.0, 600.0)
        rng("d3_upstep_force_kg", 5.0, 30.0)
        rng("d1_sag_edges", 2.0, 20.0)
        rng("settle_frames", 2, 10)
        rng("c1_still_edges", 1, 10)
        rng("c1_max_tries", 1, 5)
        rng("b5_low_m", 0.75, 0.9134)
        if not all(1.0 <= float(x) <= 25.0 for x in self.b3_rates_hz):
            out.append(f"b3_rates_hz {self.b3_rates_hz}: each 1-25")
        if self.imu_mode not in ("zeros", "live"):
            out.append(f"imu_mode {self.imu_mode!r}: zeros or live")
        return out


#: thresholds PLAN leaves to the robot steps (AUDIT "Still set provisionally on the robot")
PROVISIONAL = {
    "follower_age_s": "B3 (PLAN 150 ms; 2026-11-24 FRONT gaps p99 218 ms, max 391 ms; follower gaps unmeasured)",
    "front_age_s": "B3 (runner addition, not in PLAN)",
    "loop_stall_extra_s": "B3 (PLAN 100 ms: the absolute gap between runner service passes)",
    "net_hz": "B3 (command rate)",
    "max_step_counts": "B2/B3 (per-step change limit)",
    "stop_band_edges": "B2 (stop band; firmware drive-off band 20 until then)",
    "wrong_way_margin_edges": "B2",
    "leg_spread_edges": "B5 (unloaded hip spread)",
    "table_hip_abort_margin": "runner choice",
    "d3_knee_range_edges": "P3 (0.9134 -> 0.80 m); B2's reliable knee step sizes D3",
}


@dataclass
class Session:
    """Per-session values. ``strokes`` = the six ``KNEE ... travel=`` values of B1's full C (required)."""
    strokes: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    path: str | None = None

    @classmethod
    def load(cls, path) -> "Session":
        p = Path(path)
        d = json.loads(p.read_text()) if p.exists() else {}
        return cls(strokes={k: float(v) for k, v in d.get("strokes", {}).items() if v is not None},
                   results=d.get("results", {}), path=str(p))

    def save(self) -> None:
        if self.path:
            Path(self.path).write_text(json.dumps({"strokes": self.strokes, "results": self.results}, indent=1,
                                                  sort_keys=True) + "\n")

    def stroke_problems(self) -> tuple[list, list]:
        """``(refuse, warn)`` messages: refuse if a stroke is missing or outside 745-825, warn outside 765-801."""
        refuse, warn = [], []
        for k in L.KNEES:
            v = self.strokes.get(k)
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                refuse.append(f"{k}: no stroke")
                continue
            if not STROKE_REFUSE[0] <= v <= STROKE_REFUSE[1]:
                refuse.append(f"{k}: stroke {v:g} outside {STROKE_REFUSE[0]}-{STROKE_REFUSE[1]}")
            elif not STROKE_WARN[0] <= v <= STROKE_WARN[1]:
                warn.append(f"{k}: stroke {v:g} outside {STROKE_WARN[0]}-{STROKE_WARN[1]}")
        extra = sorted(set(self.strokes) - set(L.KNEES))
        if extra:
            refuse.append(f"unknown joints in strokes: {extra}")
        return refuse, warn
