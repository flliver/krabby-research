"""Line parser and robot state from FRONT's USB stream, with host timestamps (no firmware timestamps exist).

Host receipt times are NOT board times: on the laptop the reads arrive in batches (2026-11-30: median 0.156 s
apart, max 0.36-0.41 s), so a frame received now may be up to one batch gap old. The board-time measures here
are counts in the stream (HOST_REVIEW_3 B1): FRONT's own frames (about 19.5 per second; FRONT relays about one
line per follower per FRONT frame), each board's line count, and the per-joint taps (every frame, not the latest
record per service pass). Receipt batches are tracked too (lines received within ``BATCH_JOIN_S`` of the previous
one), for the soak, B3's report and the post-H watch's "after H": every sample carries its batch number.

Per line it classifies: telemetry (``FRONT;`` / ``LEFT ;`` / ``RIGHT;`` / ``UNKWN;`` joint segments, FRONT's IMU
and BATT), ``SENS``, ``ERR``, ``CAL``, ``VER``, boot / role-election evidence, and other text.

Joint fields (firmware/interfaces/joint_telemetry.py): ``pos`` is the frame position 0-1 (NaN without a home),
``current`` the smoothed IS count, ``en``, PWM as ``pwmL`` (retract) / ``pwmR`` (extend) -> one signed value
(+ = extend), ``raw`` = the RAW signed hall edge count since boot (retract counts up; it carries a home offset
telemetry never reports: hip x = home - raw, knee c = raw - home).
"""
from __future__ import annotations

import collections
import heapq
import itertools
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
#: FRONT's relay-loss line (arduino.ino: more than 337 B of follower data without a newline; the whole follower
#: line is dropped; printed at most once a second per follower). HOST_REVIEW_3 B4: one lost follower line.
ERR_FWD_RE = re.compile(r"^ERR FWD (LEFT|RIGHT): line overflow")
#: two lines received within this of each other belong to one read batch, for the STATISTICS only (the soak, B3's
#: report). Lines of one batch are stamped one by one as readline returns them (~0.4-1 ms apart), so a batch chains;
#: an undelayed stream (a line every ~17 ms) stays separate lines. With ``time.monotonic()`` on Windows before
#: Python 3.13 (15.6 ms ticks) a batch read across a tick splits in two here: the soak stamps with perf_counter.
#: The post-H watch does not chain batches (an undelayed stream would be one endless batch): see Runner._post_h_frames.
BATCH_JOIN_S = 0.005
#: about one FRONT frame (~19.5 frames a second): only to size the undrained-stretch limit below
FRAME_S = 0.05


def starts_a_line(text: str) -> bool:
    """HOST_REVIEW_5 E: whether ``text`` can be the start of a firmware line (a role tag, SENS / ERR / CAL / VER, or
    a boot line): the tail of a line whose head was dropped cannot, and is discarded up to its newline."""
    return classify(text, 0.0).kind != "other"


class LineJoiner:
    """R4-3 / HOST_REVIEW_5 E: whole lines from the port's reads, for the tee (``link.TeeSerial``) and the soak's reader
    alike. A read without a newline (the 0.5 s read timeout inside a line) is held and joined to the next read, never
    handed on alone. A held partial older than ``max_age_s`` (counted from its first fragment) is dropped; the line
    its tail completes is then delivered only if it starts a line (:func:`starts_a_line`: a reset mid-line leaves the
    boot banner, possibly behind a glitch fragment) -- a bare tail is dropped. A partial over ``max_len`` bytes is
    dropped up to its newline. :meth:`feed` returns the whole line (bytes, newline included) or None."""

    def __init__(self, max_age_s: float = 1.0, max_len: int = 4096):
        self.max_age_s, self.max_len = float(max_age_s), int(max_len)
        self.buf = b""
        self.t0 = 0.0
        self.dropped = 0
        self.discard = False                     # dropping the rest of an over-long line, up to its newline
        self.after_aged = False                  # the next whole line follows a dropped (aged) head

    def feed(self, raw: bytes, now: float):
        joined = False
        if self.buf:
            if now - self.t0 > self.max_age_s:
                self.dropped += 1
                self.after_aged = True
            else:
                raw = self.buf + raw
                joined = True
            self.buf = b""
        if self.discard:
            if raw.endswith(b"\n"):
                self.discard = False
            return None
        if not raw.endswith(b"\n"):
            if len(raw) > self.max_len:
                self.dropped += 1
                self.discard = True
                self.after_aged = False
                return None
            if not joined:
                self.t0 = now                    # the age counts from the line's first fragment
            self.buf = raw
            return None
        if self.after_aged:
            self.after_aged = False
            if not starts_a_line(raw.decode("utf-8", errors="replace").strip()):
                return None                      # the tail of the dropped head
        return raw


def post_h_drain_cap_s(s) -> float:
    """HOST_REVIEW_5 A2: how long after the first line after an H the post-H watch waits to see the port drain
    before it judges STILL DRIVEN on the frames past the ``post_h_first_batch_s`` window instead (anchored at that
    first line, which can come up to a batch gap after the write). It stays above the slow read-outs the backlog
    rule exists for (0.17 s at 20 us/byte, 0.28 s at 40).

    HOST_REVIEW_6 C (R6T-1): the cap is not only for slow readers. A batch that ends mid-line is reported as a
    drain only when the next delivery's first line completes (the previous line is then the drain), 0.09-0.36 s
    later on the laptop's 11-30 logs, so the cap also passes with an instant reader, on about 5 % of watches. That
    is harmless: no frame is past the first-batch window then, so nothing reads as STILL DRIVEN (0 re-sends on those
    logs), and the drain, once reported, places the frames as usual."""
    return max(3.0 * float(s.post_h_first_batch_s), 0.3)


def undrained_limit_s(s) -> float:
    """HOST_REVIEW_5 B1: the longest stretch without a drain a post-H watch tolerates and still verifies: the watch
    (``post_h_watch_s``), less the frames it needs after the drain (``post_h_skip_frames`` plus two to judge). The
    soak's never-drained note uses it; it is derived from the settings that bound the runner's own watch (whose
    verdict is per joint: a joint with no frame placed after the H is unverified), so the two move together."""
    return float(s.post_h_watch_s) - (int(s.post_h_skip_frames) + 2) * FRAME_S


class Series:
    """An append-only series that keeps the last ``cap`` values and counts every append (HOST_REVIEW_4 B2).

    ``m = s.mark()`` then ``s.since(m)``: the values appended after the mark, however long the connection has run.
    (A plain list capped at 20000 and sliced at ``len(list)`` came back empty once full: about 17 minutes of
    follower lines, which made B3's gate FAIL every rate.) If more than ``cap`` values were appended since the
    mark, the oldest are gone and ``since`` returns the last ``cap``."""

    def __init__(self, cap: int = 20000):
        self._d: collections.deque = collections.deque(maxlen=int(cap))
        self.total = 0

    def append(self, v) -> None:
        self._d.append(v)
        self.total += 1

    def mark(self) -> int:
        return self.total

    def since(self, mark: int = 0) -> list:
        n = self.total - int(mark)
        if n <= 0:
            return []
        return list(itertools.islice(self._d, max(0, len(self._d) - n), None))

    def lost(self, mark: int = 0) -> int:
        """Values appended since ``mark`` that are no longer kept (HOST_REVIEW_5 E: ``since`` then returns a
        truncated window; a caller that needs the whole window checks this)."""
        return max(0, self.total - int(mark) - len(self._d))

    def __len__(self) -> int:
        return len(self._d)

    def __iter__(self):
        return iter(self._d)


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
    kind: str          # telemetry | sens | err | err_fwd | cal | ver | boot | other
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
        m = ERR_FWD_RE.match(s)
        if m:
            return Event("err_fwd", t, s, data={"follower": m.group(1)})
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
    """The latest record per joint, per-board line times and counts, SENS codes, IMU, raw-count windows (samples
    are ``(t, raw, pwm, en, pos, batch)``), and the stream counts that stand in for board time (see the module docstring)."""

    def __init__(self, *, window_s: float = 2.0):
        self.joints: dict[str, JointRecord] = {}
        self.board_t: dict[str, float] = {}
        self.board_gaps: dict[str, Series] = {b: Series() for b in ROLE_TAGS}
        self.sens: dict[str, str] = {}
        self.sens_roles: set = set()
        self.imu: ImuRecord | None = None
        self.imu_front_at: int | None = None                   # front_frames when the IMU segment last parsed
        self.window_s = float(window_s)
        self.samples: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self.frames: dict[str, int] = collections.defaultdict(int)
        self.knee_travel: dict[str, int] = {}
        self.cal_lines: list[str] = []
        self.ver_line: str | None = None
        self.n_lines = 0
        # board time: counts in the stream
        self.front_frames = 0                                  # FRONT telemetry lines so far
        self.board_lines: dict[str, int] = collections.defaultdict(int)
        self.board_front_at: dict[str, int] = {}               # front_frames at each board's last line
        self.joint_line_at: dict[str, int] = {}                # its board's line count at each joint's last segment
        #: per follower: FRONT frames between consecutive lines of that follower (1 = every FRONT frame)
        self.follower_front_gaps: dict[str, Series] = {"LEFT": Series(), "RIGHT": Series()}
        self.err_fwd: dict[str, int] = {"LEFT": 0, "RIGHT": 0}
        # receipt batches (host side)
        self.last_rx_t: float | None = None
        self.batch_t0: float | None = None                     # receipt time of the current batch's first line
        self.batches = 0
        self.batch_gaps = Series()                             # first line to first line of consecutive batches
        self.batch_sizes = Series()
        self._batch_n = 0
        #: per-joint taps: lists that receive every new JointRecord (see :meth:`tapping`)
        self.taps: dict[str, list] = collections.defaultdict(list)

    def feed(self, line: str, t: float) -> Event:
        ev = classify(line, t)
        self.n_lines += 1
        self._batch(t)
        if ev.kind == "err_fwd":
            self.err_fwd[ev.data["follower"]] += 1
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

    def _batch(self, t: float) -> None:
        if self.last_rx_t is None or t - self.last_rx_t > BATCH_JOIN_S:
            if self.batch_t0 is not None:
                self.batch_gaps.append(t - self.batch_t0)
                self.batch_sizes.append(self._batch_n)
            self.batch_t0 = t
            self.batches += 1
            self._batch_n = 0
        self._batch_n += 1
        self.last_rx_t = t

    def _telemetry(self, ev: Event) -> None:
        role = ev.role
        prev = self.board_t.get(role)
        if prev is not None:
            self.board_gaps[role].append(ev.t - prev)
        self.board_t[role] = ev.t
        self.board_lines[role] += 1
        if role == "FRONT":
            self.front_frames += 1
        elif role in self.follower_front_gaps:
            if role in self.board_front_at:
                self.follower_front_gaps[role].append(self.front_frames - self.board_front_at[role])
        self.board_front_at[role] = self.front_frames
        names = []
        for seg in ev.line.split(";")[1:]:
            toks = seg.split()
            if not toks:
                continue
            if toks[0] == "IMU":
                imu = parse_imu_segment(toks, ev.t)
                if imu is not None:
                    self.imu = imu
                    self.imu_front_at = self.front_frames
                continue
            if toks[0] == "BATT":
                continue
            jr = parse_joint_segment(toks, ev.t)
            if jr is None:
                continue
            self.joints[jr.name] = jr
            self.frames[jr.name] += 1
            board = L.board_of(jr.name) if jr.name in L.HIPS_KNEES else role
            self.joint_line_at[jr.name] = self.board_lines[board]
            names.append(jr.name)
            for tap in self.taps.get(jr.name, ()):
                tap.append(jr)
            dq = self.samples[jr.name]
            dq.append((ev.t, jr.raw, jr.pwm, jr.en, jr.pos, self.batches))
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

    def follower_frames_behind(self, role: str) -> float:
        """Board time without a line from ``role``: FRONT frames received since its last line (inf if none yet)."""
        at = self.board_front_at.get(role)
        return math.inf if at is None else self.front_frames - at

    def imu_frames_behind(self) -> float:
        """FRONT frames since the IMU segment last parsed (inf if never): board time, as the followers."""
        return math.inf if self.imu_front_at is None else self.front_frames - self.imu_front_at

    def joint_lines_behind(self, n: str) -> float:
        """Lines of the joint's own board received since its segment last parsed (inf if never)."""
        at = self.joint_line_at.get(n)
        return math.inf if at is None else self.board_lines[L.board_of(n)] - at

    def tapping(self, *names):
        """``with state.tapping("FLHL") as taps: ... taps["FLHL"]``: every frame of each joint received inside the
        block, in stream order (a batch of 3-8 frames is 3-8 records, not the latest one per service pass)."""
        state = self

        class _Tap:
            def __enter__(self_inner):
                self_inner.lists = {n: [] for n in names}
                for n, lst in self_inner.lists.items():
                    state.taps[n].append(lst)
                return self_inner.lists

            def __exit__(self_inner, *exc):
                for n, lst in self_inner.lists.items():
                    state.taps[n] = [x for x in state.taps[n] if x is not lst]     # by identity, never by equality
                return False
        return _Tap()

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
            for (_, _, pwm, en, *_) in last:
                if en != 0 or abs(pwm) >= 20:
                    return False
        return True

    def raw_counts(self) -> dict:
        return {n: jr.raw for n, jr in self.joints.items()}

    def marks(self) -> dict:
        """Marks on every series, for :meth:`gap_stats` / :meth:`follower_frame_gap_stats` / :meth:`batch_stats`
        over a window (B3's rates): ``m = state.marks()`` ... ``state.batch_stats(m)``."""
        return {"board": {b: s.mark() for b, s in self.board_gaps.items()},
                "follower": {b: s.mark() for b, s in self.follower_front_gaps.items()},
                "batch": self.batch_gaps.mark(), "batch_size": self.batch_sizes.mark()}

    def gap_stats(self, role: str, marks: dict | None = None) -> dict:
        s = self.board_gaps.get(role)
        return quantiles(s.since(marks["board"].get(role, 0) if marks else 0) if s is not None else [])

    def follower_frame_gap_stats(self, role: str, marks: dict | None = None) -> dict:
        """FRONT frames between consecutive lines of ``role`` (board time; batch-immune)."""
        s = self.follower_front_gaps.get(role)
        return quantiles(s.since(marks["follower"].get(role, 0) if marks else 0) if s is not None else [])

    def batch_stats(self, marks: dict | None = None) -> dict:
        """The host's receipt batches (lines within ``BATCH_JOIN_S`` of the previous one): gaps between them (s) and
        lines per batch. HOST_REVIEW_5 B3: no span here: on ``time.monotonic`` stamps (15.6 ms ticks on the laptop)
        or with a reader slower than 5 ms a line, a batch splits and its span reads 0; the read-out span is
        measured from the port's backlog instead (``Link.readouts``, perf_counter)."""
        return {"gaps_s": quantiles(self.batch_gaps.since(marks["batch"] if marks else 0), p95=True),
                "lines_per_batch": quantiles(self.batch_sizes.since(marks["batch_size"] if marks else 0), p95=True)}

    def lost(self, marks: dict) -> int:
        """Values dropped from any series since ``marks`` (HOST_REVIEW_5 E: a window longer than a series' cap)."""
        n = self.batch_gaps.lost(marks["batch"]) + self.batch_sizes.lost(marks["batch_size"])
        n += sum(self.board_gaps[b].lost(m) for b, m in marks["board"].items())
        n += sum(self.follower_front_gaps[b].lost(m) for b, m in marks["follower"].items())
        return n


class GapHist:
    """A constant-memory distribution of host gaps (s): 0.5 ms bins up to 2 s, the rest kept exactly. For the
    runner's service-pass gaps (HOST_REVIEW_4 B1: how close the host runs to PLAN's 100 ms loop-stall limit)."""

    BIN_S = 0.0005
    NBINS = 4000

    def __init__(self, limit_s: float | None = None):
        self.bins = [0] * self.NBINS
        self.over: list = []
        self.n = 0
        self.max = 0.0
        self.limit_s = limit_s
        self.n_over_limit = 0
        self._top: list = []                     # HOST_REVIEW_5 C3: the TOP_N largest gaps, exactly (a min-heap)

    #: the largest gaps kept exactly (A3 drops its own injected stalls from the top, then reads the true max)
    TOP_N = 16

    def add(self, g: float) -> None:
        self.n += 1
        if len(self._top) < self.TOP_N:
            heapq.heappush(self._top, g)
        elif g > self._top[0]:
            heapq.heapreplace(self._top, g)
        if g > self.max:
            self.max = g
        if self.limit_s is not None and g > self.limit_s:
            self.n_over_limit += 1
        i = int(g / self.BIN_S)
        if 0 <= i < self.NBINS:
            self.bins[i] += 1
        elif len(self.over) < 10000:
            self.over.append(g)

    def _q(self, p: float):
        k = min(self.n - 1, int(p * (self.n - 1) + 0.5))
        acc = 0
        for i, c in enumerate(self.bins):
            acc += c
            if acc > k:
                return round((i + 1) * self.BIN_S, 4)       # the bin's upper edge: never under-reports
        return round(self.max, 4)

    def stats(self, top: bool = False) -> dict:
        """The distribution; with ``top`` the exact largest gaps too (the runner's exit event: A3 reads them)."""
        if not self.n:
            return {"n": 0}
        out = {"n": self.n, "p50": self._q(0.5), "p99": self._q(0.99), "p999": self._q(0.999),
               "max": round(self.max, 4)}
        if top:
            out["top"] = [round(x, 4) for x in sorted(self._top, reverse=True)]
        if self.limit_s is not None:
            out["over_limit"] = self.n_over_limit
            out["limit_s"] = self.limit_s
        return out


def quantiles(values, *, p95: bool = False) -> dict:
    g = sorted(values)
    if not g:
        return {"n": 0}

    def q(p):
        return g[min(len(g) - 1, int(p * (len(g) - 1) + 0.5))]
    out = {"n": len(g), "p50": q(0.5), "p99": q(0.99), "max": g[-1]}
    if p95:
        out["p95"] = q(0.95)
    return out
