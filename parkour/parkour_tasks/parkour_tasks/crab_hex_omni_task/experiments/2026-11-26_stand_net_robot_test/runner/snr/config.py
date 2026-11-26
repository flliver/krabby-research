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
    deadband: float = 0.25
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


#: thresholds PLAN leaves to the robot steps (AUDIT "Still set provisionally on the robot")
PROVISIONAL = {
    "follower_age_s": "B3 (PLAN 150 ms; 2026-11-24 FRONT gaps p99 218 ms, max 391 ms; follower gaps unmeasured)",
    "front_age_s": "B3 (runner addition, not in PLAN)",
    "loop_stall_extra_s": "B3 (PLAN 100 ms, here on top of the loop period)",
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
