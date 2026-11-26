"""Line parser and robot state from FRONT's USB stream, with host timestamps (no firmware timestamps exist).

Per line it classifies: telemetry (``FRONT;`` / ``LEFT ;`` / ``RIGHT;`` / ``UNKWN;`` joint segments, FRONT's IMU
and BATT), ``SENS``, ``ERR``, ``CAL``, ``VER``, boot / role-election evidence, and other text.

Joint fields (firmware/interfaces/joint_telemetry.py): ``pos`` is the frame position 0-1 (NaN without a home),
``current`` the smoothed IS count, ``en``, PWM as ``pwmL`` (retract) / ``pwmR`` (extend) -> one signed value
(+ = extend), ``raw`` = the RAW signed hall edge count since boot (retract counts up; it carries a home offset
telemetry never reports: hip x = home - raw, knee c = raw - home).
"""
from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass, field

from . import layout as L

ROLE_TAGS = ("FRONT", "UNKWN", "LEFT", "RIGHT")
#: lines that only a booting board or a role election prints (arduino.ino setup / determineRole, actuator_manager
#: loadCalibration, imu / OLED setup). Armed after the connect-time FRONT reset and C SEEK (AUDIT 13).
BOOT_PATTERNS = (
    re.compile(r"Krabby Ready"),
    re.compile(r"\bROLE_HINT\b"),
    re.compile(r"\bROLE:(LEFT|RIGHT|FRONT)\b"),
    re.compile(r"^(LEFT |RIGHT|FRONT)?;?\s*SYNC\s*$"),
    re.compile(r"^SYNC\b"),
    re.compile(r"^(No calibration record|Calibration v\d+ (loaded|ignored)|Calibration record corrupt|"
               r"Calibration from a build without halls)"),
    re.compile(r"LSM6DSO not detected"),
    re.compile(r"^OLED: initialization failed"),
)
KNEE_TRAVEL_RE = re.compile(r"^CAL (\w+) KNEE (\w+KL) .*\btravel=(\d+)")


@dataclass
class JointRecord:
    name: str
    pos: float
    pot: int
    current: int
    en: int
    pwm: int          # signed: + extend, - retract
    raw: int
    conn: int
    t: float          # host time of the line


@dataclass
class ImuRecord:
    accel: tuple
    gyro: tuple
    temp_c: float
    valid: bool
    t: float


@dataclass
class Event:
    kind: str          # telemetry | sens | err | cal | ver | boot | other
    t: float
    line: str
    role: str | None = None
    data: dict = field(default_factory=dict)


def role_of(line: str) -> str | None:
    role, sep, _ = line.partition(";")
    if not sep:
        return None
    role = role.strip()
    return role if role in ROLE_TAGS else None


def parse_joint_segment(tokens, t: float) -> JointRecord | None:
    if len(tokens) not in (9, 10):
        return None
    try:
        name = tokens[0]
        pos = float(tokens[1])
        pwm_l, pwm_r = int(tokens[6]), int(tokens[7])
        return JointRecord(name=name, pos=pos, pot=int(tokens[2]), current=int(tokens[3]), en=int(tokens[4]),
                           pwm=pwm_r - pwm_l, raw=int(tokens[8]), conn=int(tokens[9]) if len(tokens) == 10 else 0,
                           t=t)
    except ValueError:
        return None


def parse_imu_segment(tokens, t: float) -> ImuRecord | None:
    if len(tokens) != 9 or tokens[0] != "IMU":
        return None
    try:
        acc = tuple(float(x) for x in tokens[1:4])
        gyr = tuple(float(x) for x in tokens[4:7])
        temp = float(tokens[7])
    except ValueError:
        return None
    if tokens[8] not in ("0", "1") or not all(math.isfinite(v) for v in acc + gyr):
        return None
    return ImuRecord(acc, gyr, temp, tokens[8] == "1", t)


def classify(line: str, t: float) -> Event:
    s = line.strip()
    role = role_of(s)
    if role is not None:
        return Event("telemetry", t, s, role)
    if s.startswith("SENS "):
        return Event("sens", t, s)
    if s.startswith("ERR "):
        return Event("err", t, s)
    if s.startswith("CAL "):
        return Event("cal", t, s)
    if s.startswith("VER "):
        return Event("ver", t, s)
    for pat in BOOT_PATTERNS:
        if pat.search(s):
            return Event("boot", t, s)
    return Event("other", t, s)


class RobotState:
    """The latest record per joint, per-board line times, SENS codes, IMU, and raw-count windows."""

    def __init__(self, *, window_s: float = 2.0):
        self.joints: dict[str, JointRecord] = {}
        self.board_t: dict[str, float] = {}
        self.board_gaps: dict[str, list] = {b: [] for b in ROLE_TAGS}
        self.sens: dict[str, str] = {}
        self.sens_roles: set = set()
        self.imu: ImuRecord | None = None
        self.window_s = float(window_s)
        self.samples: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self.frames: dict[str, int] = collections.defaultdict(int)
        self.knee_travel: dict[str, int] = {}
        self.cal_lines: list[str] = []
        self.ver_line: str | None = None
        self.n_lines = 0

    def feed(self, line: str, t: float) -> Event:
        ev = classify(line, t)
        self.n_lines += 1
        if ev.kind == "telemetry":
            self._telemetry(ev)
        elif ev.kind == "sens":
            self._sens(ev)
        elif ev.kind == "cal":
            self.cal_lines.append(ev.line)
            m = KNEE_TRAVEL_RE.match(ev.line)
            if m:
                self.knee_travel[m.group(2)] = int(m.group(3))
                ev.data["knee_travel"] = (m.group(2), int(m.group(3)))
        elif ev.kind == "ver":
            self.ver_line = ev.line
        return ev

    def _telemetry(self, ev: Event) -> None:
        role = ev.role
        prev = self.board_t.get(role)
        if prev is not None:
            self.board_gaps[role].append(ev.t - prev)
            del self.board_gaps[role][:-20000]
        self.board_t[role] = ev.t
        names = []
        for seg in ev.line.split(";")[1:]:
            toks = seg.split()
            if not toks:
                continue
            if toks[0] == "IMU":
                imu = parse_imu_segment(toks, ev.t)
                if imu is not None:
                    self.imu = imu
                continue
            if toks[0] == "BATT":
                continue
            jr = parse_joint_segment(toks, ev.t)
            if jr is None:
                continue
            self.joints[jr.name] = jr
            self.frames[jr.name] += 1
            names.append(jr.name)
            dq = self.samples[jr.name]
            dq.append((ev.t, jr.raw, jr.pwm, jr.en, jr.pos))
            while dq and ev.t - dq[0][0] > self.window_s:
                dq.popleft()
        ev.data["joints"] = names

    def _sens(self, ev: Event) -> None:
        toks = ev.line.split()
        changes = {}
        for tok in toks[2:]:
            name, sep, code = tok.partition(":")
            if not sep or len(code) != 1:
                continue
            if self.sens.get(name) != code:
                changes[name] = (self.sens.get(name), code)
            self.sens[name] = code
        ev.role = toks[1] if len(toks) > 1 else None
        if ev.role:
            self.sens_roles.add(ev.role)
        ev.data["changes"] = changes

    # ------------------------------------------------------------------ queries
    def age(self, role: str, now: float) -> float:
        t = self.board_t.get(role)
        return math.inf if t is None else now - t

    def boards_seen(self) -> set:
        return set(self.board_t)

    def sens_ok(self, names=L.HIPS_KNEES) -> bool:
        return all(self.sens.get(n) == "E" for n in names)

    def positions(self, strokes: dict) -> tuple[dict, list]:
        """``(counts, missing)``: hip counts / knee c from pos for every hip and knee; missing = no finite pos."""
        from .bridge import counts_from_pos  # noqa: PLC0415

        out, missing = {}, []
        for n in L.HIPS_KNEES:
            jr = self.joints.get(n)
            if jr is None or not math.isfinite(jr.pos):
                missing.append(n)
                continue
            out[n] = counts_from_pos(n, jr.pos, strokes.get(n))
        return out, missing

    def settled(self, names=L.HIPS_KNEES, frames: int = 3, since: float | None = None) -> bool:
        """Every joint's last ``frames`` telemetry samples show EN 0 and |PWM| < 20 (PLAN B5 settled rows).
        ``since``: only samples at or after this host time count (frames from before a command never do)."""
        for n in names:
            dq = self.samples.get(n)
            if dq is None:
                return False
            last = list(dq)[-frames:]
            if len(last) < frames or (since is not None and last[0][0] < since):
                return False
            for (_, _, pwm, en, _) in last:
                if en != 0 or abs(pwm) >= 20:
                    return False
        return True

    def raw_counts(self) -> dict:
        return {n: jr.raw for n, jr in self.joints.items()}

    def gap_stats(self, role: str, since_index: int = 0) -> dict:
        g = sorted(self.board_gaps.get(role, [])[since_index:])
        if not g:
            return {"n": 0}
        def q(p):
            return g[min(len(g) - 1, int(p * (len(g) - 1) + 0.5))]
        return {"n": len(g), "p50": q(0.5), "p99": q(0.99), "max": g[-1]}
