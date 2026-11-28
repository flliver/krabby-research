"""The abort monitor: every trigger of PLAN "Abort rules". The action (send H, disarm) is the runner's.

All stages: any ERR line; a hip / knee SENS code leaving E; a NaN position; a boot banner or role line (armed only
after the connect-time FRONT reset and C SEEK); LEFT or RIGHT telemetry older than ``follower_age_s`` (150 ms);
the runner loop stalled more than ``loop_stall_extra_s`` (PLAN's 100 ms, absolute); the pre-stall rule (telemetry PWM >= 60
with < 3 edges of progress over 0.5 s); a joint moving the wrong way; a measured hip outside the stage envelope.
Floor only: a hip / knee residual past the deadband (either sign, read on the net output before the step is sent),
leg spread, tilt (only with a live IMU). Joint current is logged, never a trigger.

Additions beyond PLAN, marked provisional in the settings: FRONT's own telemetry age (``front_age_s``, default
0.5 s: the 2026-11-24 traces show FRONT gaps of p99 218 ms, max 391 ms), UNKWN-role telemetry as a role trigger,
and a per-joint age (C11): an armed hip / knee whose own segment is older than its board's limit (a segment that
stops parsing would otherwise go stale for 2 s behind a fresh line).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import layout as L


@dataclass
class Trigger:
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.detail}"


class JointTrack:
    __slots__ = ("target", "t_change", "anchor_target", "anchor_meas", "still", "e_min")

    def __init__(self, target: float, now: float, meas: float | None):
        self.target = target
        self.t_change = now
        # a new track (first target after arming) plans its travel from where the joint is
        self.anchor_target = target if meas is None else float(meas)
        self.anchor_meas = meas
        self.still = False
        self.e_min = None


class Monitor:
    def __init__(self, s):
        self.s = s
        self.armed = False           # the full rule set (after Neutral)
        self.boot_armed = False      # after the connect-time reset and C SEEK
        self.stage = "table"
        self.imu_live = False
        self.prestall_exempt: set = set()      # C1: the jogged hip (fires by design; logged, not an abort)
        self.tracks: dict[str, JointTrack] = {}
        self.last_loop_t: float | None = None
        self.logged: list[Trigger] = []

    # ------------------------------------------------------------------ targets (wrong-way, leg spread)
    def clear_targets(self) -> None:
        self.tracks.clear()

    def set_targets(self, fw_counts: dict, now: float, measured: dict) -> None:
        for k, v in fw_counts.items():
            tr = self.tracks.get(k)
            if tr is None:
                self.tracks[k] = JointTrack(float(v), now, measured.get(k))
                continue
            if float(v) != tr.target:
                if tr.still:
                    tr.anchor_target = tr.target
                    tr.anchor_meas = measured.get(k)
                tr.target = float(v)
                tr.t_change = now
                tr.still = False
                tr.e_min = None

    def any_moving(self) -> bool:
        return any(not tr.still for tr in self.tracks.values())

    # ------------------------------------------------------------------ line events
    def on_event(self, ev) -> list[Trigger]:
        out = []
        if ev.kind == "err":
            out.append(Trigger("err_line", ev.line))
        elif ev.kind == "sens" and self.armed:
            for name, (old, new) in ev.data.get("changes", {}).items():
                if name in L.HIPS_KNEES and new != "E":
                    out.append(Trigger("sens_left_E", f"{name} {old}->{new}"))
        elif ev.kind == "boot" and self.boot_armed:
            out.append(Trigger("boot_or_role", ev.line))
        elif ev.kind == "telemetry":
            if ev.role == "UNKWN" and self.boot_armed:
                out.append(Trigger("boot_or_role", "UNKWN-role telemetry: " + ev.line[:80]))
        return out

    def on_joints(self, state, names) -> list[Trigger]:
        if not self.armed:
            return []
        out = []
        for n in names:
            if n in L.HIPS_KNEES:
                jr = state.joints[n]
                if not math.isfinite(jr.pos):
                    out.append(Trigger("nan_position", n))
        return out

    # ------------------------------------------------------------------ periodic
    def loop_tick(self, now: float, period_s: float) -> list[Trigger]:
        """Called on every runner service pass (every few ms): a gap above ``loop_stall_extra_s`` (PLAN's 100 ms,
        absolute) is a stall. The tick-lateness check, relative to the net period, is the runner's."""
        out = []
        if self.last_loop_t is not None and self.armed:
            gap = now - self.last_loop_t
            if gap > self.s.loop_stall_extra_s:
                out.append(Trigger("loop_stall", f"{gap * 1e3:.0f} ms between runner loop passes "
                                                 f"(limit {self.s.loop_stall_extra_s * 1e3:.0f} ms)"))
        self.last_loop_t = now
        return out

    def periodic(self, now: float, state, strokes: dict) -> list[Trigger]:
        if not self.armed:
            return []
        out = []
        s = self.s
        for role in ("LEFT", "RIGHT"):
            age = state.age(role, now)
            if age > s.follower_age_s:
                out.append(Trigger("telemetry_age", f"{role} {age * 1e3:.0f} ms old (limit {s.follower_age_s * 1e3:.0f})"))
        age = state.age("FRONT", now)
        if s.front_age_s and age > s.front_age_s:
            out.append(Trigger("telemetry_age", f"FRONT {age * 1e3:.0f} ms old (limit {s.front_age_s * 1e3:.0f})"))
        out += self.joint_age(now, state)
        out += self.prestall(state)
        meas, _ = state.positions(strokes)
        out += self.wrong_way(now, meas)
        out += self.envelope(meas)
        if self.stage == "floor":
            driving = any(abs(state.joints[h].pwm) >= 20 for h in L.HIPS if h in state.joints)
            out += self.leg_spread(meas, driving=driving)
            if self.imu_live:
                imu = state.imu
                if imu is None or not imu.valid or now - imu.t > self.s.imu_max_age_s:
                    out.append(Trigger("imu_lost", "imu_mode is live but the IMU sample is missing, invalid or "
                                                   f"older than {self.s.imu_max_age_s:g} s: the tilt rule cannot run"))
                else:
                    out += self.tilt(imu)
        return out

    def joint_age(self, now: float, state) -> list[Trigger]:
        """C11: every hip / knee segment within its board's age limit (followers 150 ms, FRONT ``front_age_s``).
        Only joints of a board whose own line is fresh (a stale board is the telemetry_age rule already)."""
        s = self.s
        old = []
        for n in L.HIPS_KNEES:
            board = L.board_of(n)
            lim = s.front_age_s if board == "FRONT" else s.follower_age_s
            jr = state.joints.get(n)
            age = math.inf if jr is None else now - jr.t
            if lim and age > lim and state.age(board, now) <= lim:
                old.append(f"{n} {age * 1e3:.0f} ms (limit {lim * 1e3:.0f})")
        return [Trigger("joint_age", "hip / knee segment too old: " + ", ".join(old))] if old else []

    def prestall(self, state) -> list[Trigger]:
        s = self.s
        out = []
        for n in L.HIPS_KNEES:
            dq = state.samples.get(n)
            if not dq:
                continue
            samples = list(dq)
            t_new = samples[-1][0]
            run_start = None
            for (t, raw, pwm, en, pos) in reversed(samples):
                if abs(pwm) >= s.prestall_pwm:
                    run_start = t
                else:
                    break
            if run_start is None or t_new - run_start < s.prestall_window_s - 1e-6:
                continue
            raws = [raw for (t, raw, *_r) in samples if t >= t_new - s.prestall_window_s - 1e-6]
            if max(raws) - min(raws) < s.prestall_edges:
                trig = Trigger("pre_stall", f"{n} PWM >= {s.prestall_pwm} with {max(raws) - min(raws)} edges "
                                            f"over {t_new - run_start:.2f} s")
                if n in self.prestall_exempt:
                    self.logged.append(trig)
                else:
                    out.append(trig)
        return out

    def wrong_way(self, now: float, meas: dict) -> list[Trigger]:
        s = self.s
        out = []
        for k, tr in self.tracks.items():
            m = meas.get(k)
            if m is None:
                continue
            e = abs(tr.target - m)
            if not tr.still and now - tr.t_change >= s.target_still_s:
                tr.still = True
                tr.e_min = e
            if not tr.still:
                travel = abs(tr.target - tr.anchor_target)
                if e > travel + s.stop_band_edges + s.wrong_way_margin_edges:
                    out.append(Trigger("wrong_way", f"{k} error {e:.0f} > planned travel {travel:.0f} + stop band "
                                                    f"{s.stop_band_edges:g} + margin {s.wrong_way_margin_edges:g}"))
            else:
                tr.e_min = e if tr.e_min is None else min(tr.e_min, e)
                if e > s.stop_band_edges and e > tr.e_min + s.wrong_way_margin_edges:
                    out.append(Trigger("wrong_way", f"{k} error grew to {e:.0f} (min {tr.e_min:.0f}) past the stop "
                                                    f"band {s.stop_band_edges:g} with the target still"))
        return out

    def envelope(self, meas: dict) -> list[Trigger]:
        s = self.s
        out = []
        for k in L.HIPS:
            m = meas.get(k)
            if m is None:
                continue
            if self.stage == "table" and m > s.table_hip_max + s.table_hip_abort_margin:
                out.append(Trigger("envelope", f"{k} measured {m:.0f} > table limit {s.table_hip_max:g} + "
                                               f"{s.table_hip_abort_margin:g}"))
            if self.stage == "floor" and not s.floor_hip_band[0] <= m <= s.floor_hip_band[1]:
                out.append(Trigger("envelope", f"{k} measured {m:.0f} outside the floor band {s.floor_hip_band}"))
        return out

    def leg_spread(self, meas: dict, *, driving: bool = False) -> list[Trigger]:
        """During a step -- from the first target change until every hip has stopped driving (the hips lag the
        command by about a second) -- any hip more than ``leg_spread_edges`` ahead of the slowest hip."""
        s = self.s
        leads = []
        moving = driving
        for k in L.HIPS:
            tr = self.tracks.get(k)
            m = meas.get(k)
            if tr is None or m is None or tr.anchor_meas is None:
                continue
            if not tr.still:
                moving = True
            d = tr.target - tr.anchor_target
            sign = 1.0 if d >= 0 else -1.0
            leads.append((sign * (m - tr.anchor_meas), k))
        if not moving or len(leads) < 2:
            return []
        hi, lo = max(leads), min(leads)
        if hi[0] - lo[0] > s.leg_spread_edges:
            return [Trigger("leg_spread", f"{hi[1]} {hi[0] - lo[0]:.0f} edges ahead of {lo[1]} "
                                          f"(limit {s.leg_spread_edges:g})")]
        return []

    def tilt(self, imu) -> list[Trigger]:
        ax, ay, az = imu.accel
        roll = math.atan2(ay, az)
        pitch = math.atan2(-ax, math.hypot(ay, az))
        if max(abs(roll), abs(pitch)) > self.s.tilt_rad:
            return [Trigger("tilt", f"roll {roll:+.3f} pitch {pitch:+.3f} rad (limit {self.s.tilt_rad})")]
        return []

    def net_output(self, mu18) -> list[Trigger]:
        """Floor: any hip / knee residual past the deadband, either sign, on the clamped net output."""
        if not (self.armed and self.stage == "floor"):
            return []
        r = [max(-1.0, min(1.0, float(x))) for x in list(mu18)[6:18]]
        lim = self.s.floor_residual_trigger
        bad = [(L.ACTION_JOINTS[6 + i], round(v, 3)) for i, v in enumerate(r) if abs(v) >= lim]
        if bad:
            return [Trigger("residual", f"at or past the {lim} floor residual limit: {bad}")]
        return []
