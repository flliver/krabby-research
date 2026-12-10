import atexit
import math
import os
import queue
import re
import struct
import sys
import serial
import time
import threading
import logging
from collections import deque
from numbers import Integral
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
from firmware.interfaces.battery_telemetry import BatteryTelemetry
from firmware.interfaces.imu_telemetry import ImuTelemetry
from firmware.interfaces.joint_telemetry import JointTelemetry
from firmware.interfaces.telemetry_frame import TelemetryFrame
from firmware.mcu_port import McuSerialTarget, default_target

# Must match the firmware BAUD_RATE used for the telemetry link.
DEFAULT_BAUD = 250000

# --- LOGGING SETUP ---
# When run as `python -m firmware --debug`, __main__.py calls basicConfig(DEBUG) before this import.
# If krabby_mcu is imported alone, ensure a default handler exists.
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
logger = logging.getLogger("KrabbySDK")

# The SDK's own monotonic clock: connect()'s frame wait, FRONT's frame age, the resync
# pause and the requested-run window use it unless an instance sets _clock (tests).
_real_monotonic = time.monotonic


# --- A console that never blocks the reader (round 6, item 9) ----------------
# A Windows console with a QuickEdit selection blocks every write to it. The reader
# logs every CAL, ERR and WARN line, so one selection froze the reader while the
# keep-alive kept feeding the boards. Console output therefore goes through a queue
# and one writer thread: a blocked console stalls only that thread.
class _ConsoleQueue:
    def __init__(self) -> None:
        self._queue: "queue.SimpleQueue" = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def put(self, handler: logging.Handler, record: logging.LogRecord) -> None:
        self._ensure_thread()
        self._queue.put((handler, record))

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, daemon=True, name="krabby-console"
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if isinstance(item, threading.Event):
                item.set()
                continue
            handler, record = item
            try:
                handler.handle(record)
            except Exception:  # a console error must never stop the writer
                pass

    def drain(self, timeout: float = 1.0) -> bool:
        """Wait until everything queued so far has been written (True), or the timeout."""
        if self._thread is None or not self._thread.is_alive():
            return True
        done = threading.Event()
        self._queue.put(done)
        return done.wait(timeout)


_CONSOLE = _ConsoleQueue()
atexit.register(_CONSOLE.drain, 1.0)


class _QueuedConsoleHandler(logging.Handler):
    """Stands in for a console handler on the root logger: formats nothing itself, hands
    each record to the console writer thread, which calls the real handler."""

    def __init__(self, inner: logging.Handler) -> None:
        super().__init__(level=inner.level)
        self.inner = inner

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # Freeze the message now (as logging.handlers.QueueHandler does): the args
            # may change before the writer thread formats the record.
            message = record.getMessage()
            frozen = logging.makeLogRecord(record.__dict__)
            frozen.msg = message
            frozen.args = None
            if record.exc_info and not record.exc_text:
                frozen.exc_text = logging.Formatter().formatException(record.exc_info)
            frozen.exc_info = None
            _CONSOLE.put(self.inner, frozen)
        except Exception:
            self.handleError(record)


class _RawStderrHandler(logging.Handler):
    """The raw-RX print: the bare line to whatever sys.stderr is when it is written."""

    def emit(self, record: logging.LogRecord) -> None:
        stream = sys.stderr
        stream.write(record.getMessage() + "\n")
        stream.flush()


_RAW_STDERR = _RawStderrHandler()


def install_nonblocking_console() -> None:
    """Put a queue in front of every console handler on the root logger (a plain
    ``logging.StreamHandler``, as ``basicConfig`` makes), so no thread that logs ever
    blocks on the console. Idempotent; file handlers and other handler types (pytest's
    capture handlers among them) are left as they are."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if type(handler) is logging.StreamHandler:
            root.removeHandler(handler)
            root.addHandler(_QueuedConsoleHandler(handler))


def _console_print(text: str) -> None:
    """Print one line to stderr through the console writer thread (the raw-RX switch)."""
    _CONSOLE.put(
        _RAW_STDERR, logging.makeLogRecord({"msg": text, "levelno": logging.INFO, "levelname": "INFO"})
    )


install_nonblocking_console()

# QuickEdit (round 6, item 9): a selection in a Windows console blocks its writers.
# The menu, the GUI and single_joint_t switch it off at start. Windows API values:
# SetConsoleMode's ENABLE_QUICK_EDIT_MODE is 0x0040, and ENABLE_EXTENDED_FLAGS (0x0080)
# must be set for the change to take; STD_INPUT_HANDLE is (DWORD)-10.
ENABLE_QUICK_EDIT_MODE = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080
STD_INPUT_HANDLE = -10


def disable_console_quick_edit(kernel32=None, platform: Optional[str] = None) -> bool:
    """Switch QuickEdit off on this process's console input (win32 only).

    Returns True when the mode was changed. A no-op (False) off win32, without a
    console, or when a call fails. ``kernel32`` is for tests (ctypes.windll.kernel32
    otherwise).
    """
    if (sys.platform if platform is None else platform) != "win32":
        return False
    try:
        import ctypes

        if kernel32 is None:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return False  # not really Windows (a test that fakes sys.platform)
            kernel32 = windll.kernel32
        handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
        if not handle or handle == -1:
            return False
        mode = ctypes.c_uint32(0)
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False  # not a console (redirected input)
        new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
        return bool(kernel32.SetConsoleMode(handle, new_mode))
    except Exception:
        logger.debug("QuickEdit could not be switched off", exc_info=True)
        return False


def parse_ver_reply(line: str) -> Optional[list[tuple[str, str, str]]]:
    """Parse a VER reply line. Returns None if not a VER line."""
    if not line.startswith("VER "):
        return None
    parts = line[4:].split()
    if not parts:
        return None
    versions = parts[0].split("|")
    branches = parts[1].split("|") if len(parts) > 1 else []
    commits = parts[2].split("|") if len(parts) > 2 else []
    result = []
    for i, v in enumerate(versions):
        b = branches[i] if i < len(branches) else "-"
        c = commits[i] if i < len(commits) else "-"
        result.append((v, b, c))
    return result


def commit_token_matches(token: str, commit: str) -> bool:
    """True when a VER commit token is ``commit`` or ``commit`` plus a pin suffix.

    fw3 prints ``<sha>-REV3`` (``dev-local-REV3`` for a dev build) where hallcal-1125
    printed ``<sha>``: compare by prefix, never by equality. A bare prefix test would
    also accept ``abc1234`` for ``abc12`` -- that is intended (a short sha).
    """
    return bool(commit) and str(token).startswith(commit)


def pin_revision(commit_token: str) -> Optional[int]:
    """The board's pin revision from a VER commit token (``...-REV3`` -> 3), else None.

    None for firmware that predates fw3 (no suffix) and for a malformed suffix.
    """
    head, sep, tail = str(commit_token).rpartition("-REV")
    if not sep or not head or not tail.isascii() or not tail.isdigit():
        return None
    return int(tail)


def parse_wdog_line(line: Optional[str]) -> Optional[Dict[str, object]]:
    """Parse the ``C WDOG`` answer. Returns None for any other line.

    ``WDOG <ROLE> on timeout_ms=750 state=<idle|armed|stopped> cal=<on|exempt> fw=<v> pins=REV<n>``
    ``WDOG <ROLE> off fw=<version> pins=REV<n>``  (watchdog compiled out)

    The result has ``role``, ``enabled`` (bool), ``timeout_ms`` (int or None), ``state``,
    ``cal``, ``fw``, ``pins`` (str or None when absent) and ``extra`` (any other
    ``key=value`` token). Extra tokens never make a line unparsable; a line whose third
    word is neither ``on`` nor ``off`` is None.
    """
    if not line:
        return None
    words = line.split()
    if len(words) < 3 or words[0] != "WDOG" or words[2] not in ("on", "off"):
        return None
    fields: Dict[str, str] = {}
    for word in words[3:]:
        key, sep, value = word.partition("=")
        if sep and key:
            fields[key] = value
    timeout_ms: Optional[int] = None
    raw_timeout = fields.pop("timeout_ms", None)
    if raw_timeout is not None and raw_timeout.isascii() and raw_timeout.isdigit():
        timeout_ms = int(raw_timeout)
    result: Dict[str, object] = {
        "role": words[1],
        "enabled": words[2] == "on",
        "timeout_ms": timeout_ms,
        "state": fields.pop("state", None),
        "cal": fields.pop("cal", None),
        "fw": fields.pop("fw", None),
        "pins": fields.pop("pins", None),
        "extra": fields,
    }
    return result


def wdog_notice_role(line: Optional[str]) -> Optional[str]:
    """The board named by an ``ERR WDOG <ROLE> ...`` line (a trip or a latched refusal),
    else None. FRONT, LEFT or RIGHT."""
    if not line:
        return None
    words = line.split()
    if len(words) >= 3 and words[0] == "ERR" and words[1] == "WDOG" and words[2] in WATCHDOG_ROLES:
        return words[2]
    return None


def cut_short_command(line: Optional[str]) -> Optional[str]:
    """``"T"``, ``"B"``, ``"J"`` or ``"C"`` for an ``ERR <x> refused (line cut short): ...``
    line (a line whose bytes had a gap of 100 ms or more), else None."""
    if not line:
        return None
    words = line.split()
    if (
        len(words) >= 3
        and words[0] == "ERR"
        and words[1] in ("T", "B", "J", "C")
        and words[2] == "refused"
        and line.startswith(f"ERR {words[1]} refused (line cut short)")
    ):
        return words[1]
    return None


def query_watchdog_retrying(query, tries: int = 3) -> Dict[str, Dict[str, object]]:
    """Call ``query()`` (an SDK's ``query_watchdog``) until FRONT, LEFT and RIGHT have all
    answered or ``tries`` calls were made; returns the last call's records.

    One lost ``WDOG`` line must not leave the keep-alive off and the motion ungated. The
    last result is returned, not the best: every ``query_watchdog`` clears the SDK's
    records first, so the last one is what ``watchdog_ready()`` will see. A result that
    is not a dict counts as an empty answer.
    """
    status: Dict[str, Dict[str, object]] = {}
    for _ in range(max(1, int(tries))):
        got = query()
        status = got if isinstance(got, dict) else {}
        if all(role in status for role in WATCHDOG_ROLES):
            break
    return status


def _raw_rx_to_stderr() -> bool:
    """When True, every non-empty decoded line is printed to stderr (see __main__.py --debug)."""
    v = os.environ.get("KRABBY_MCU_RAW_RX", "").strip().lower()
    return v in ("1", "true", "yes", "on")

# Joint names by board for readable debug output (FRONT / LEFT / RIGHT)
JOINT_GROUP_NAMES = (
    ("FRONT", ["FLHY", "FLHL", "FLKL", "FRHY", "FRHL", "FRKL"]),
    ("LEFT", ["RLHY", "RLHL", "RLKL", "MLHY", "MLHL", "MLKL"]),
    ("RIGHT", ["RRHY", "RRHL", "RRKL", "MRHY", "MRHL", "MRKL"]),
)

# --- Auto-calibration -------------------------------------------------------
# These mirror firmware/arduino/src/actuator/calibration_constants.h. A unit test
# (tests/unit/firmware/test_krabby_mcu_calibration.py) parses that header and fails
# if any value below drifts from it.
# firmware CAL_PWM_MIN: slowest accepted calibration speed. Owner decision F4
# (2026-11-24): PWM 80 stalls mid-stroke with no current signature (FLHL stopped 229
# edges short of its curl switch), so nothing below 110 is accepted.
CAL_PWM_MIN = 110
CAL_PWM_MAX = 150  # firmware CAL_PWM_MAX: fastest accepted calibration speed
CAL_DEFAULT_PWM = 128  # firmware CAL_DEFAULT_PWM: speed used when none is given
# The hosts' own default calibration speed (round 6, item 11, H7): every C on this robot
# has run at 150, so the GUI dialog and single_joint_t --pwm default to it and the wire
# text is "C SEEK 150". CAL_DEFAULT_PWM above stays 128: it mirrors the firmware header
# (a test parses it). Menu key 9 still sends a bare C (the firmware's 128).
HOST_CAL_DEFAULT_PWM = 150
CAL_PASS_SEEK = "SEEK"  # curl every leg (knee, hip, knee again); saves nothing
# Exercise each leg and save its limits. A hall leg runs the table-safe order: knee
# curl, hip curl, knee uncurl, knee park CAL_KNEE_PARK_EDGES out, hip sweep to
# CAL_HIP_SWEEP_EDGES with the knee parked, hip back to its curl switch, knee curl.
CAL_PASS_SWEEP = "SWEEP"
CAL_PASS_NAMES = (CAL_PASS_SEEK, CAL_PASS_SWEEP)  # run order when both are requested
# Table-safe sweep of a hall leg (PROVISIONAL: only FL was modelled, every leg uses
# FL's values). The knee parks CAL_KNEE_PARK_EDGES out of its curl stop (firmware
# position -264), inside CAL_KNEE_PARK_BAND_MIN_EDGES..CAL_KNEE_PARK_BAND_MAX_EDGES
# out. With the knee held there the hip sweeps by count to CAL_HIP_SWEEP_EDGES and
# returns to its curl switch. The hip's extend switch is never sought on a solid
# stand: at 1069 no knee setting keeps the leg clear of belly, table and floor.
# The hip's saved range is [0, CAL_HIP_STROKE_EDGES] (FL's switch-to-switch stroke,
# derived, not switch-verified). Pot hips still sweep end to end.
CAL_KNEE_PARK_EDGES = 264
CAL_KNEE_PARK_BAND_MIN_EDGES = 244
CAL_KNEE_PARK_BAND_MAX_EDGES = 280
# (For a knee travel S above 817 the park is S - 296 from the switch, not 521: at most
# 304 edges out of the knee's home.)
# The knee parks in its switch frame: CAL_KNEE_SWITCH_PARK_EDGES toward curl
# from the uncurl switch its own uncurl proved (at FL's 785 stroke the -264 above),
# inside CAL_KNEE_SWITCH_BAND_EDGES of it. Its travel S (home to switch) is quiet
# while S - 521 lies in the 244-280 band (CAL_KNEE_TRAVEL_QUIET), WARNs out to
# CAL_KNEE_TRAVEL_LIMITS (T and Neutral off by 785 - S) and fails beyond, before
# the park.
# fw3 changes the judging, not these values (they still mirror the firmware header,
# and CAL_KNEE_TRAVEL_LIMITS is still FL's absolute FAIL window): each knee is judged
# against its own nominal N (its saved stroke, else FL 777, FR 790, RL 797, ML 792,
# RR 812, MR 807) with a quiet band of N +- 12, and (F2, the default) a travel outside
# that band FAILs at the knee's uncurl switch before the park, instead of the WARN.
# The park drive now stops 8 edges short of its target (PARK lines read ~513).
CAL_KNEE_STROKE_EDGES = 785
CAL_KNEE_SWITCH_PARK_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_EDGES
CAL_KNEE_SWITCH_BAND_EDGES = (
    CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_BAND_MAX_EDGES,
    CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_BAND_MIN_EDGES,
)
CAL_KNEE_TRAVEL_QUIET = (
    CAL_KNEE_SWITCH_PARK_EDGES + CAL_KNEE_PARK_BAND_MIN_EDGES,
    CAL_KNEE_SWITCH_PARK_EDGES + CAL_KNEE_PARK_BAND_MAX_EDGES,
)
CAL_KNEE_TRAVEL_LIMITS = (CAL_KNEE_STROKE_EDGES - 40, CAL_KNEE_STROKE_EDGES + 40)
CAL_HIP_SWEEP_EDGES = 840
CAL_HIP_STROKE_EDGES = 1069
# Verification nudge bounds in hall edges. A curled knee springs out a few more
# edges after its nudge stops (5-9 measured), so a knee nudge ends about 18-21 out.
CAL_HIP_NUDGE_EDGES = 24
CAL_KNEE_NUDGE_EDGES = 12
# Bounds a measured hall knee stroke must fall inside (PROVISIONAL: one knee, FLKL,
# measured 776 edges).
CAL_HALL_MIN_STROKE_EDGES = 450
CAL_HALL_MAX_STROKE_EDGES = 1500

# Curl direction, confirmed on the robot and identical on all six legs: the HIP
# curls by RETRACTING (-PWM) and the KNEE curls by EXTENDING (+PWM). The firmware
# keeps +PWM = extend, -PWM = retract. Source of truth:
# CAL_HIP_CURL_PWM_SIGN / CAL_KNEE_CURL_PWM_SIGN in calibration_constants.h.
CAL_HIP_CURL_PWM_SIGN = -1
CAL_KNEE_CURL_PWM_SIGN = +1
# Joint-name suffix -> curl PWM sign. Names end HY (yaw), HL (hip), KL (knee). Yaw is
# deliberately absent: calibration never moves it, so it has no curl direction.
JOINT_CURL_PWM_SIGN = {
    "HL": CAL_HIP_CURL_PWM_SIGN,
    "KL": CAL_KNEE_CURL_PWM_SIGN,
}
# How many recent CAL lines the SDK keeps for UIs.
CAL_RECENT_LINES = 512  # a whole 6-leg SEEK+SWEEP run (HOST-2: the GUI keeps all of it)
CAL_LINE_PREFIX = "CAL "
# EEPROM load/save messages printed by the firmware (no "CAL " prefix, so they never
# enter the CAL deque). Logged at info level so an ignored record is visible.
EEPROM_LINE_PREFIXES = ("Calibration ", "No calibration record", "Limits saved")

# --- Per-joint sensor state (SENS lines) ------------------------------------
# "SENS <ROLE> <NAME>:<c> ..." comes from quadrature-hall firmware (design 6.4):
#   ? unknown   P pot   e encoder, not homed   x encoder, home lost
#   s encoder homed, no stroke known (needs a full calibration)
#   E encoder homed with a stroke (ready for T)
# Old firmware and Rev 2 boards never print it; sensor_state() is then None.
SENS_LINE_PREFIX = "SENS "
SENSOR_STATE_CODES = "?PexsE"
# States in which a hip or knee has a usable position (pot, or encoder homed with a stroke).
SENSOR_READY_STATES = ("P", "E")
# States only a full calibration (SEEK + SWEEP) gives a position: "s" (homed, no saved
# stroke) and "?" (no sensor kind yet: a fresh flash, or an ignored, corrupt or invalid
# record). Curl only homes an encoder but never saves a stroke or a kind.
FULL_CALIBRATION_STATES = ("s", "?")
# Joint-name suffixes that Neutral may move: hips (HL) and knees (KL), never yaw (HY).
NEUTRAL_JOINT_SUFFIXES = ("HL", "KL")

# --- fw3: legs, host-silence watchdog, keep-alive, hip envelope -------------
# Leg names in the order the firmware and every host list them (C's LEGS token).
LEG_NAMES = ("FL", "FR", "RL", "ML", "RR", "MR")

# Host-silence watchdog (fw3). Every board has one: when a joint of the board has a
# T target or a nonzero jog (or a calibration pass runs on it) and no host line has
# fed it for WATCHDOG_TIMEOUT_MS, the board sets PWM 0 and EN low on all six joints,
# clears every T target and jog, keeps every home, and prints
#   ERR WDOG <ROLE> no host command for <ms> ms: motors off, homes kept; send H to re-arm
# It then stays latched until an H reaches the board: T is refused ("ERR WDOG <ROLE>
# stopped: T refused, send H"), a nonzero jog is refused ("... jog refused, send H")
# and a C run is refused ("CAL ROBOT ERROR watchdog stopped: send H first"). A
# calibration run is covered (cal=on); a trip fails it: "CAL ROBOT FAIL <ROLE>: ABORTED W".
#
# What feeds it: every T, B, J and H line and every C line (any C subcommand, errors
# included). V and unknown letters do not. The keep-alive below is the line for a host
# with nothing else to say.
#
# Stop latency, last host line to motors off: about 0.9-1.0 s typical (leader 750 ms +
# one loop pass + a command port's 100 ms Stream timeout when a partial line is
# pending; a follower the same from the last line its leader relayed, up to ~0.97 s
# after the host's last line). It is a typical figure, not a bound: FRONT's loop pass
# is the unbounded term (the follower sum is 0.92 s). A host that hangs with the SDK's
# heartbeat-gated keep-alive stops feeding after the heartbeat age (0.5 s) and the
# boards stop about 1.25-1.45 s after the hang. A host that dies (its keep-alive with it):
# motors off about 0.75 s + the 0.1 s read timeout + one loop pass after its last write,
# plus up to 0.6 s on ALL THREE boards if that write was a C KA queued behind a V (FRONT
# dispatches it, which feeds its own watchdog too, only after the V wait; measured: FRONT
# trips at 770 ms after a lone C KA, 1370 ms after "V\nC KA\n").
# A "V" makes FRONT block up to 2 x 300 ms in readVerLine and relay nothing meanwhile, so
# NEVER send V while any joint is live or a calibration runs (read_version is for connect
# time).
#
# T ALONE IS NOT A SAFE FEED. The laptop's logged T gaps with a target held reach
# 0.641 s (runs 114016 and 140421): a T stream plus the boards' own 50-100 ms of loop
# and relay latency can pass 0.75 s, and two of the logged batch gaps (0.36 + 0.36 or
# 0.41 + 0.33) add up past it. Every host must run the own-thread keep-alive (C KA,
# below) whenever a joint is live, not only during C.
#
# TERMINALS. A serial terminal that sends each keystroke cannot drive anything: a line
# whose bytes arrive 100 ms or more apart is cut short (below), and nothing moves from a
# terminal for more than 0.75 s without a keep-alive. A terminal must send whole lines
# (line mode), and a terminal C needs a "C KA" every 250 ms or less. Never send C unless
# the robot is on the table: HipOut refuses a knee move only when a hip is KNOWN past 560
# edges, so at the 11-30 stand pose (hips 434) or at 535 a stray C curls a loaded knee
# (hallcal-1125 did).
WATCHDOG_TIMEOUT_MS = 750
WATCHDOG_STATUS_COMMAND = "C WDOG"
WATCHDOG_ROLES = ("FRONT", "LEFT", "RIGHT")
WDOG_LINE_PREFIX = "WDOG "

# Keep-alive: the exact line ``C KA`` (one write, newline-terminated). It feeds the
# watchdog on the leader and, relayed, on both followers; it answers nothing and
# never stops a calibration run (unlike T/B/J/H, which abort one). Send it at least
# every KEEPALIVE_PERIOD_S from its own thread, and never let more than
# KEEPALIVE_MAX_GAP_S pass between any two lines while a joint is live or a
# calibration runs. Margin (laptop, measured): worst batch gap 0.41 s + 0.1 s period
# + ~0.1 s loop/relay latency = ~0.6 s < 0.75 s. The thread is needed whenever a joint
# is live (a T target held, a jog), not only during C: a T stream alone has gaps of
# 0.641 s (see above).
#
# ONLY SEND IT AFTER A WDOG LINE: firmware before fw3 (hallcal-1125) answers any
# unknown C subcommand with "CAL ROBOT ERROR usage...", which is a calibration end
# line. KrabbyMCUSDK.start_keepalive() therefore refuses unless watchdog_ready().
KEEPALIVE_COMMAND = "C KA"
KEEPALIVE_PERIOD_S = 0.1
KEEPALIVE_MAX_GAP_S = 0.25
# A keep-alive thread must not outlive the host loop it stands for. By default
# start_keepalive() is gated: the host calls keepalive_heartbeat() from its own
# control loop (a GUI event loop, a menu loop, a stand driver's tick) at least
# every KEEPALIVE_HEARTBEAT_MAX_AGE_S, and the thread sends only while it does,
# so a hung host lets the boards' watchdogs stop the motors (about 0.5 + 0.1 +
# 0.75 s, plus loop and relay latency, after the hang) instead of feeding them
# forever. heartbeat_max_age_s=None (a free-running thread) is the looser
# option, for a caller whose loop cannot hang.
KEEPALIVE_HEARTBEAT_MAX_AGE_S = 0.5

# Round 6, item 1: a write that raised or came back short may have left part of a line
# in the board's buffer, and the next line would run on into it (a torn C followed by
# "H\n" reads "CH", a usage error: the Hold is swallowed). Every next write starts with
# RESYNC_LINE in the same single write: "~" is an unknown first letter, which the frozen
# sketch reads to its newline and drops, and which does not feed the watchdog. It goes
# out no sooner than RESYNC_PAUSE_S after the torn write returned: the J handler reads a
# joint name up to a space, so a J torn before its space ("JFL") would swallow
# "~\nH\n" and the next line into the name; after 100 ms the firmware judges the torn
# line cut short instead.
RESYNC_LINE = b"~\n"
RESYNC_PAUSE_S = 0.15

# Round 6, item 3: FRONT's telemetry decides whether anything automatic may be written.
# The keep-alive, the jog re-sends and the watchdog re-checks pause while FRONT's last
# telemetry frame is older than FRONT_FRAME_MAX_AGE_S (on time.monotonic, so a wall-clock
# step cannot make stale frames look fresh), and while the reader is not running. 0.7 s:
# FRONT prints a frame every loop pass, the laptop's RX batch gaps reach 0.41 s (1.7x
# margin), and the stand-net runner's own bound is 0.6 + 0.3 s; with the boards' 750 ms
# watchdog, a silent FRONT's followers stop about 1.45 s after its last frame.
# A FRONT that reset sits in its bootloader while bytes keep arriving and starts the
# sketch only about 9 s after the last one (computed from the shipped stk500v2 hex, not
# measured): a keep-alive every 100 ms would hold it there for ever.
FRONT_FRAME_MAX_AGE_S = 0.7
FRONT_FRAME_ROLES = ("FRONT", "UNKWN")
# connect(): the minimum wait after the open before the first write (it clears the
# bootloader's first-byte window), then the bound on waiting for a FRONT frame
# received after it: 9.0 s bootloader + up to 3 s election + 1.2-2.9 s IMU init,
# plus margin.
CONNECT_MIN_WAIT_S = 5.0
CONNECT_FRAME_TIMEOUT_S = 18.0
FRONT_SILENT_TEXT = (
    "FRONT silent: keep-alive and re-checks paused so a reset board can boot "
    "(an H now restarts FRONT's 9 s bootloader wait)"
)

# Round 6, item 2: a calibration this process did not ask for. A bare "C" runs a full
# SEEK+SWEEP of every leg, and C KA feeds it without ending it. Outside a requested-run
# window, a line that shows a run going triggers one automatic "~\nH\n". PASS_DONE,
# FAIL, ABORTED, ERROR and BUSY never match: a follower repeats its result line about
# 1 s later. PASS and the first MOVE can be lost, so the wider set matches too.
UNREQUESTED_CAL_RE = re.compile(
    r"^CAL ROBOT START\b"
    r"|^CAL (FRONT|LEFT|RIGHT|UNKWN) (PASS (SEEK|SWEEP)\b|MOVE |END |SENSOR |HOME |KNEE |PARK |JOINT )"
)
# The requested-run window closes this long after the run's end line, after an ERROR or
# BUSY before START, or after the C write when no START has come.
CAL_REQUEST_GRACE_S = 2.0
# A run that keeps going gets another automatic hold this long after the last one.
AUTO_HOLD_REARM_S = 1.0
UNREQUESTED_CAL_NOTICE = "ERR HOST unrequested calibration, H sent"
# Round 8, item 6: an automatic H that raised, came back short or found the port closed.
UNREQUESTED_CAL_FAILED_NOTICE = (
    f"ERR HOST unrequested calibration, H failed (retried after {AUTO_HOLD_REARM_S:g} s)"
)

# A host queries C WDOG a few times before it believes a board has no watchdog: one lost
# line (a relay loss, a late follower) would otherwise leave the keep-alive off and the
# motion ungated. Each try waits up to its timeout (1 s), so old firmware costs ~3 s.
WATCHDOG_QUERY_TRIES = 3  # also the default of start_keepalive_if_watchdog()

# Stand-tool checklist (SETUP.md, watchdog section): C WDOG only after the first telemetry
# frame that follows a port-open reset; one "WDOG <ROLE> on" per role, counted from the
# lines after its own query; up to 3 tries; then C KA for the whole session (idle KA is
# free; it must cover the whole C SEEK), with keepalive_heartbeat() beaten at least every
# 0.5 s and around any blocking wait (or heartbeat_max_age_s=None, knowingly: without a
# heartbeat the gated thread sends no C KA at all); one write lock shared by every thread and one
# write() per whole line; no V while a joint is live (pause the KA from the V write until
# the VER reply plus 0.2 s); "J<joint> 0" clears that joint's T target, while a cut J line
# stops the whole board with an ERR line. A whole "C KA" (or "C WDOG") is never refused as
# cut short: a late one is accepted and still relayed to LEFT and RIGHT (it still feeds the
# followers). "ERR C refused (line cut short)" (a run or a malformed C) prints at most once
# per second, so treat no "CAL ROBOT START" within about 2 s of a C write as "not started",
# wait a second and send it again, and never wait for an end line without having seen the
# start. WARN lines are reports, and the quiet-stop line is advisory (parse_quiet_stop_line).
# Check V's commit against MANIFEST.md on all three boards. A dead host: motors off about
# 0.75 s + the 0.1 s read timeout + one loop pass after its last write, plus up to 0.6 s on
# all three boards if that write was a C KA queued behind a V. After a FRONT reset the
# bootloader holds while bytes keep arriving and starts the sketch only about 9 s after
# the last one (computed from the shipped hex, not measured; F10), so write nothing
# automatic while FRONT is silent and wait for its lines: meanwhile the followers trip,
# and FRONT's boot H re-arms them (arduino.ino:655-660). SETUP.md's list (13 items)
# is the canonical one.

# FRONT's loop must be back at its work before the next C line arrives: a board decides
# that a C line was CUT SHORT (refused, see below) when it is dispatched 100 ms or more
# after its last loop work, and a V keeps FRONT out of its loop for up to 600 ms. So V is
# sent alone: read_version stops the keep-alive thread while it waits and then lets
# FRONT settle this long before any other line, and no host may batch a V with a C.
VER_SETTLE_S = 0.2

# Hip T envelope (X1). A T that would put a hall hip more than X1_HIP_LIMIT_EDGES
# edges from its curl switch (fraction > ~0.711 of its 1069-edge range) is refused and
# that hip's target stopped: ``ERR T refused <names> (hip limit 760)``. The older
# stand limit, HIP_STAND_LIMIT_EDGES = 560 edges (T 0.524), is still C's HipOut rule
# (no knee moves with its hip past it) and the host's "hip is home" bound. Pose A
# (hip 591) and the first-stand PLAN.md (hips to 755) pass X1; hallcal-1125 let T
# reach 1059. Compile-time alternative in the firmware: 1059.
X1_HIP_LIMIT_EDGES = 760
HIP_STAND_LIMIT_EDGES = 560
# CAL_HIP_STROKE_EDGES is defined with the calibration constants above.
X1_HIP_LIMIT_FRACTION = X1_HIP_LIMIT_EDGES / 1069
HIP_STAND_LIMIT_FRACTION = HIP_STAND_LIMIT_EDGES / 1069

# VER (fw3, F8): the commit token carries the pin revision, a tagged hex reads
#   VER hallcal-<MMDD>|hallcal-<MMDD>|hallcal-<MMDD> <branch>|... <sha>-REV3|<sha>-REV3|<sha>-REV3
# and a dev build ``dev-local-REV3``. The version token stays exactly the tag, so
# match the commit token by PREFIX (commit_token_matches), never by equality. Rev 2
# hexes read -REV2. fw3 is Rev 3 on all three boards.
EXPECTED_PIN_REVISION = 3

# Lines a host may see that start with ERR, and what each means:
#   STOPS (a board stopped something; the host must react):
#     ERR WDOG <ROLE> no host command ...   watchdog trip: motors off, send H to re-arm
#     ERR WDOG <ROLE> stopped: T|jog refused, send H   still latched after a trip. On
#       FRONT a refused T, J or B line also holds LEFT and RIGHT (FRONT writes a bare H
#       to both links ahead of the line the frozen sketch forwards).
#     ERR WDOG FRONT stopped: follower watchdog, motors off, homes kept; send H to re-arm
#       a follower's watchdog tripped: FRONT stopped too, sent both followers H and
#       latched, so the robot stops as one. FRONT's own trip also sends them H.
#       After a trip only FRONT stays latched (N-1): FRONT's H re-arms both followers
#       (holdRobotForWatchdog, actuator_manager.h:1460; noteHostCommand, :917), so C WDOG
#       shows state=stopped on FRONT and state=idle on LEFT and RIGHT. Use FRONT's state,
#       or always send H. There is no "one trip line per board" (F4): with two boards
#       armed and the host silent a host can see FRONT's line only, both lines, or LEFT's
#       (or RIGHT's) line followed by this FRONT line, in either order. Treat any
#       ERR WDOG line as robot stopped and send H.
#     ERR T refused <names> (hip limit 760)            X1: that hip's target stopped
#     ERR T refused <KNEE> (hip <HIP> left out at <x>: jog it home)   HOST-1 interlock
#     ERR J refused <KNEE> (hip <HIP> left out at <x>: jog it home)   (the knee stops)
#     ERR T refused <names> (no position)
#     ERR T refused (line cut short): send each line in one write   a T whose bytes had a
#       gap of 100 ms or more (the command ports' Stream timeout). FRONT refuses it whole,
#       stops its six joints and writes a bare H to each follower link just before the
#       frozen sketch forwards the cut payload, so LEFT and RIGHT read it as an H line and
#       hold (stopped, targets cleared, homes kept, watchdog re-armed). No board applies a
#       cut-short T as another target; the late rest of the line is dropped as unknown.
#       A host seeing this line must treat EVERY board as held: re-send targets only after
#       an H, or abort. Every send_* writes a full line in one write (_write_line).
#       Also printed for a T cut before its first complete name/value pair.
#     ERR B refused (line cut short): send each line in one write
#     ERR J refused (line cut short): send each line in one write
#       the same refusal for a B or J line: the board stops all six of its joints and
#       FRONT holds LEFT and RIGHT (bare-H prefix). A B cut short BEFORE ITS FIRST
#       COMPLETE name/pwm pair (the stop "B FLKL" with its " 0" arriving late) has
#       already been forwarded when FRONT knows it is cut, so no prefix can precede it:
#       it is refused at the end of that loop pass instead. The board stops all six
#       joints, sends LEFT and RIGHT an H line (not the bare-H prefix) and prints this
#       ERR B line. So a cut stop line can never leave a joint jogging (every board ends
#       held, at the end of that loop pass, not at once) and a cut jog never runs at a
#       wrong PWM.
#     ERR C refused (line cut short): send each line in one write
#       a C line cut short: nothing starts and nothing stops (a running calibration
#       continues). It is NOT a "CAL ROBOT" line, so it never ends a host's calibration
#       wait (cal_robot_finished is false for it), but it starts with ERR, so a host that
#       aborts on any ERR line aborts. A board decides a C was cut when the C is
#       dispatched 100 ms or more after its last loop work: a V sent just before a C in
#       the same batch makes that C look cut, so send V alone (see VER_SETTLE_S). A C
#       dispatched before the board has finished its first loop pass after boot is
#       refused the same way: wait for the boot lines before sending C. The OLED write
#       is stamped like the other loop work, so a C right after an OLED frame is not
#       falsely refused. A "C PWR_SENSE ..." line cut short is NOT refused: the frozen
#       sketch applies it truncated (bench-only power calibration), so send it whole.
#       A terminal that sends each keystroke can no longer start a calibration by typing
#       "C WDOG" (the C is refused), but it still cannot drive anything. A host that
#       waits for the run's end line must stop waiting on this line when no CAL line has
#       followed its C (nothing started, nothing moved, no HOST-1 hip check to arm); the
#       GUI and the menu do (calibration_logic.refused_c_line).
#     ERR STALL <name>, ERR HOME <name> lost (x=<frame>)
#   REPORT (log it and carry on):
#     WARN T clamped <names> (to its limits)   a T outside [0, 1] or a Hall inset moved it
#     WARN T quiet stop <JOINT> err <n> tgt <t>   the T stall guard's quiet stop (PWM
#       under 60, less than 3 edges in 3 s) cleared that joint's target; <n> is the signed
#       error left (target - position) and <t> the target, in edges from home on the Hall
#       hip and knee joints and in raw pot ADC counts on a pot joint (the yaws). One line
#       per stop, from the board that stopped it; a re-sent identical T prints none.
#       ADVISORY: a follower's line can be lost or spliced in FRONT's receive ring during
#       a T hold. Parse it with parse_quiet_stop_line (anchored at both ends), accept it
#       only for a joint the host holds with tgt within 1 of expected_quiet_stop_tgt (the
#       board's float32 targetFor and clamp; match on the joint and PWM 0 alone when the
#       knee's stroke or the yaw's limits are unknown), |err| 4-59 on a Hall joint (rarely
#       3 or 60-61 on hardware) and 10-29 on a pot yaw (rarely 9 or 30-31), confirm with
#       telemetry (PWM 0), and never assume every stop gets a line (SETUP.md's stand-tool
#       checklist, item 10).
#     ERR FWD LEFT|RIGHT: line overflow (>337 B), discarded -- see below
# Every WARN line is a report: the SDK logs it (warning level) and records it for UIs,
# and no host aborts on it.
# A host that aborts on any ERR line (the stand-net runner, the laptop's C SEEK tool)
# should treat ERR FWD overflow DURING C as a relay loss in FRONT (its 256-B receive
# ring dropped bytes and fused two lines), not a board fault. Recommended policy:
# during C, log it and carry on -- the follower repeats its result line about 1 s
# later and the leader's 135 s silence watchdog still fails a run that really lost
# one. The root fix needs an arduino.ino or Makefile change.
# Which follower lines repeat, and which are lost for good (SETUP.md "Stopping it"):
#   F6: a follower's "CAL <ROLE> ABORTED <cause>" repeats about 1 s later when exactly one
#   H reached it (a robot abort by T, B or J, FRONT's watchdog hold, a robot failure). It
#   does not repeat after a host H, because FRONT sends that follower two; a new run's
#   START sends H first, which cancels a pending repeat. Hosts ignore follower result
#   lines outside a run. (The laptop's finding 6 says the old line can arrive inside the
#   next C; the host's cross-check refutes that on the normal path, only an H lost on the
#   UART allows it. These notes follow the cross-check. By code reading, not run.)
#   F1/N-3: HOME, both WARN home-moved lines, "WARN <j> stroke", "nudged out", "left out",
#   the KNEE travel line and JOINT are printed ONCE (HOME at leg_calibration.h:2239). Only
#   PASS_DONE, FAIL and ABORTED repeat: once, at least CAL_RESULT_REPEAT_MS (1000)
#   later (calibration_constants.h:207; leg_calibration.h:2405-2409). A lost home can be
#   derived from telemetry: home = raw + min + pos*(max - min); for a hip that is
#   raw + 1069*pos, for a knee raw - S*(1 - pos). Expect +-1 edge while the joint moves,
#   and for a hip at rest too (pos has three decimals). With no stored stroke (pos NaN)
#   the formula gives nothing. S comes from the KNEE travel line, from -min in the JOINT
#   line, or from two frames. A HOME line can legitimately be absent: a full C after a
#   C SEEK in the same boot printed no knee HOME in the cross-check's sim.
ERR_LINE_PREFIX = "ERR "
WARN_LINE_PREFIX = "WARN "
# The quiet-stop report, matched whole: a line spliced with another in FRONT's relay ring
# does not match (host review round 4, S3-2).
QUIET_STOP_LINE_RE = re.compile(r"^WARN T quiet stop ([A-Z]{4}) err (-?\d+) tgt (-?\d+)$")


def parse_quiet_stop_line(line: Optional[str]) -> Optional[Tuple[str, int, int]]:
    """(joint, err, tgt) from a whole ``WARN T quiet stop <JOINT> err <n> tgt <t>`` line,
    else None (any other line, a cut or spliced one, a trailing character).

    The line is advisory: accept it only for a joint this host holds, with ``tgt`` within
    1 of :func:`expected_quiet_stop_tgt` for the T it sent (when the joint's range is
    unknown, match on the joint and PWM 0 alone), ``|err|`` in range (a Hall hip or knee
    4-59, rarely 3 or 60-61 on hardware; a pot yaw 10-29, rarely 9 or 30-31), confirmed
    with telemetry (PWM 0); never assume every quiet stop gets a line.
    """
    if not isinstance(line, str):
        return None
    match = QUIET_STOP_LINE_RE.match(line.rstrip("\r\n"))
    if match is None:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


# The board's T insets (actuator_constants.h): a Hall target stays this far inside its
# retracted end (the curl switch: a hip's 0, a knee's -S), its hip extend end and its
# knee leg-stop end.
ENC_SWITCH_INSET_EDGES = 8
ENC_HIP_EXTEND_INSET_EDGES = 10
ENC_KNEE_STOP_INSET_EDGES = 25


def _float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def expected_quiet_stop_tgt(
    joint: str,
    val: float,
    *,
    stroke: Optional[int] = None,
    pot_limits: Optional[Sequence[int]] = None,
) -> Optional[int]:
    """The ``tgt`` a board prints in ``WARN T quiet stop`` for ``T <joint> <val>`` sent by
    this SDK, or None when the joint's range is not known (then match the line on the joint
    and PWM 0 alone).

    It replicates the board's ``targetFor`` (actuator_manager.h): the wire value is
    ``f"{val:.3f}"``, parsed to float32 and clamped to [0, 1]; then
    ``tgt = lo + (long)(float32(val) * float32(hi - lo))`` (the product rounded to float32,
    truncated toward zero), and a Hall target is clamped inside its insets:

    - a hip (``..HL``): lo 0, hi ``stroke`` (default CAL_HIP_STROKE_EDGES, 1069; a
      hollow-stand SWEEP's switch-verified stroke otherwise), clamp [8, hi - 10];
    - a knee (``..KL``): lo -S, hi 0 with S = ``stroke``, its travel from its last SWEEP
      (``CAL <ROLE> JOINT <knee> min=<-S> max=0 edges`` or ``CAL <ROLE> KNEE <knee> ...
      travel=<S>``), clamp [-S + 8, -25]; None without it;
    - a pot joint (``..HY``, the yaws): lo, hi = ``pot_limits`` (its SWEEP's ``CAL <ROLE>
      JOINT <yaw> min=<lo> max=<hi>``), no clamp; None without them.

    A FRONT reset loads the saved ranges from EEPROM without printing them, so a tool that
    did not see the SWEEP has no S. Accept a line when ``|tgt - expected| <= 1`` (the AVR's
    float parsing and arithmetic may differ by an ulp at a truncation edge).
    """
    name = str(joint).upper()
    v = _float32(float(f"{float(val):.3f}"))
    v = min(max(v, 0.0), 1.0)
    if name.endswith("HL"):
        lo, hi = 0, CAL_HIP_STROKE_EDGES if stroke is None else int(stroke)
        clamp = (lo + ENC_SWITCH_INSET_EDGES, hi - ENC_HIP_EXTEND_INSET_EDGES)
    elif name.endswith("KL"):
        if stroke is None:
            return None
        lo, hi = -abs(int(stroke)), 0
        clamp = (lo + ENC_SWITCH_INSET_EDGES, hi - ENC_KNEE_STOP_INSET_EDGES)
    elif name.endswith("HY"):
        if pot_limits is None:
            return None
        lo, hi = int(pot_limits[0]), int(pot_limits[1])
        clamp = None
    else:
        raise ValueError(f"not a joint name: {joint!r}")
    target = lo + math.trunc(_float32(v * _float32(float(hi - lo))))
    if clamp is not None:
        target = min(max(target, clamp[0]), clamp[1])
    return target

# How many recent ERR/WARN lines the SDK keeps for UIs.
NOTICE_RECENT_LINES = 64

# The T law (fw3; no host change, but measured coasts must be redone), the constants:
#   - the PWM ramp is paced by time: 5 PWM per 10 ms (0 to 150 in 0.3 s) however slow a
#     loop pass is;
#   - an error of 60 edges or more drives at PWM = error x 1.0, capped at 150;
#   - the small zone, an error under 60: a correction starts at PWM 30 and ramps to at
#     most 59 (under the 60 ERR STALL band); stop band 4 (inside it the drive is cut
#     at once, no ramp down); hold band 8 (a joint stopped inside 4 restarts only from
#     an error of 8, or of 4 right after the target moved by 8 or more);
#   - a T at the current position cuts a joint's PWM at once (EN low) instead of ramping
#     it down over ~0.2 s, so coast after a stop is smaller than hallcal-1125's:
#     re-measure any coast estimate (such as the host's "skip any move within
#     max(coast, 12)");
#   - 1 reversal per target: after one reversal for the same target the joint holds
#     rather than chases a coast; a rest of 0.5 s and a push of 4 edges restores the
#     budget (at most 3 restores per target);
#   - the small-error law: a target gets at most 3 small-correction starts. After
#     that the joint holds silently (drive off, target kept) until the target moves by 8
#     edges or more, or a push of 4 or more after a 0.5 s rest restores the budget (at
#     most 3 restores per target). This stops a spring-back buzz. The budget also
#     refills slowly: once the starts are spent the joint regains ONE start every 2 s
#     (ACTUATOR_ENC_CORRECTION_REFILL_MS = 2000), so a long hold under occasional sag
#     is corrected again at most once per 2 s, and a joint that relaxes back after each
#     stop makes at most one short drive per 2 s instead of buzzing at 2-3 Hz. The hold
#     still prints no line. A host re-arms the full budget by moving the target by 8 or
#     more edges;
#   - ERR STALL at about 1.00-1.05 s (less than 3 edges in 1 s at PWM 60 or more); a
#     joint driven at PWM 59 or less that moves less than 3 edges in 3 s ends in the
#     quiet stop (target cleared, home kept, no ERR line; one WARN T quiet stop line).
# The spent budget in numbers (round 3): 3 starts, then one per 2 s. A joint that springs
# back after every stop makes 12 starts in 20 s, a permanent 0.5 Hz tick (PWM 59 or less,
# energised about 11-20 % of the time, no line): EXPECTED behaviour, not a fault, so a
# stand tool must not abort on it. Once the budget is spent a held target with an error of
# 8-59 edges sits at PWM 0 for up to 2 s, and a target move of 8 edges or more re-arms the
# full budget. A creep of 20 edges/s under partial load leaves up to about 30 edges
# between refills (owner decision before partial-load holds: the 2 s refill against creep).
# Item 9 (a correction of an error under 60) is done in the AIR only. Under load, an
# error under 60 edges on a joint that needs PWM 60 or more to break away (run 7:
# 60-100) is not corrected: it is driven at PWM 59 for 3 s and the quiet stop then
# clears its target with no ERR line (one WARN T quiet stop line reports it). A host that needs that joint to arrive must send a
# target 60 or more edges away, or accept the quiet stop.
#
# HOST-1 scope: while a hip is marked left out, a knee T and a knee UNCURL jog are
# refused, but a knee CURL jog is not, and a FRONT reset clears the mark. After a failed
# sweep, bring the hip home first and do not jog that knee at all.


def curl_pwm_sign(joint_name: str) -> Optional[int]:
    """-1 / +1 = sign of the PWM that curls this joint; None for yaw or unknown."""
    return JOINT_CURL_PWM_SIGN.get(str(joint_name).strip().upper()[-2:])


def is_hip_or_knee(joint_name: str) -> bool:
    """True for names ending HL (hip) or KL (knee); yaw (HY) and anything else are False."""
    return str(joint_name).strip().upper()[-2:] in NEUTRAL_JOINT_SUFFIXES


def curl_button(joint_name: str) -> Optional[str]:
    """Which jog button curls this joint: "retract" (hip), "extend" (knee) or None."""
    sign = curl_pwm_sign(joint_name)
    if sign is None:
        return None
    return "retract" if sign < 0 else "extend"


def validate_calibration_pwm(pwm: object) -> int:
    """Return ``pwm`` as an int in [CAL_PWM_MIN, CAL_PWM_MAX] or raise ValueError.

    Only real integers are accepted (no bool, no float, no string), so a bad value
    can never be silently turned into a different speed.
    """
    if isinstance(pwm, bool) or not isinstance(pwm, Integral):
        raise ValueError(
            f"calibration speed must be an integer {CAL_PWM_MIN}-{CAL_PWM_MAX}, got {pwm!r}"
        )
    value = int(pwm)
    if not CAL_PWM_MIN <= value <= CAL_PWM_MAX:
        raise ValueError(
            f"calibration speed must be {CAL_PWM_MIN}-{CAL_PWM_MAX}, got {value}"
        )
    return value


def parse_calibration_pwm(text: str) -> int:
    """Parse text typed by a person (GUI field). Digits only, then the same range check."""
    stripped = str(text).strip()
    if not stripped.isascii() or not stripped.isdigit():
        raise ValueError(
            f"calibration speed must be a whole number {CAL_PWM_MIN}-{CAL_PWM_MAX}"
        )
    return validate_calibration_pwm(int(stripped))


def _normalize_calibration_passes(
    passes: Union[None, str, Iterable[str]],
) -> tuple:
    if passes is None:
        return CAL_PASS_NAMES
    if isinstance(passes, str):
        items = [passes]
    else:
        try:
            items = list(passes)
        except TypeError:
            raise ValueError(
                f"calibration passes must be SEEK and/or SWEEP, got {passes!r}"
            ) from None
    chosen = set()
    for item in items:
        name = item.strip().upper() if isinstance(item, str) else None
        if name not in CAL_PASS_NAMES:
            raise ValueError(
                f"unknown calibration pass {item!r}; use {' or '.join(CAL_PASS_NAMES)}"
            )
        chosen.add(name)
    if not chosen:
        raise ValueError("calibration needs at least one pass (SEEK and/or SWEEP)")
    return tuple(name for name in CAL_PASS_NAMES if name in chosen)


def normalize_calibration_legs(
    legs: Union[None, str, Iterable[str]],
) -> Optional[tuple]:
    """The LEGS of ``C [LEGS] ...``: a tuple in FL,FR,RL,ML,RR,MR order, or None for all.

    ``legs`` is None, a comma/space separated string (``"fl,rr"``) or an iterable of
    leg names. Names are case-insensitive and deduplicated. None, an empty selection
    and all six legs give None (no LEGS token on the wire). An unknown name raises
    ValueError.
    """
    if legs is None:
        return None
    if isinstance(legs, str):
        items = [part for part in legs.replace(",", " ").split()]
    else:
        try:
            items = list(legs)
        except TypeError:
            raise ValueError(
                f"calibration legs must be names from {','.join(LEG_NAMES)}, got {legs!r}"
            ) from None
    chosen = set()
    for item in items:
        name = item.strip().upper() if isinstance(item, str) else None
        if name not in LEG_NAMES:
            raise ValueError(
                f"unknown leg {item!r}; use {', '.join(LEG_NAMES)}"
            )
        chosen.add(name)
    if not chosen or len(chosen) == len(LEG_NAMES):
        return None
    return tuple(name for name in LEG_NAMES if name in chosen)


def build_calibrate_command(
    pwm: Optional[int] = None,
    passes: Union[None, str, Iterable[str]] = None,
    legs: Union[None, str, Iterable[str]] = None,
) -> str:
    """Wire text (no newline) for the firmware ``C [LEGS] [SEEK|SWEEP] [pwm]`` command.

    ``C`` / ``C 128`` run SEEK then SWEEP; ``C SEEK 128`` / ``C SWEEP 128`` run one pass.
    ``legs`` selects legs (a comma list in FL,FR,RL,ML,RR,MR order with no spaces, e.g.
    ``C FL,RR SWEEP 150``); None, empty or all six legs add no LEGS token, so the wire
    text is exactly what it was before fw3. Unselected legs never move, and a SWEEP
    saves only the selected legs' EEPROM records.
    Raises ValueError for a speed outside 110-150, an unknown pass or an unknown leg.
    """
    parts = ["C"]
    selected = normalize_calibration_legs(legs)
    if selected is not None:
        parts.append(",".join(selected))
    chosen = _normalize_calibration_passes(passes)
    if len(chosen) == 1:
        parts.append(chosen[0])
    if pwm is not None:
        parts.append(str(validate_calibration_pwm(pwm)))
    return " ".join(parts)


def cal_robot_finished(line: Optional[str]) -> bool:
    """True for the leader's end-of-run lines: CAL ROBOT DONE / FAIL / ABORTED / ERROR.

    BUSY is not an end: it means another run is still going. Per-board lines
    (``CAL FRONT PASS_DONE ...``) are never an end either.
    """
    words = line.split() if line else []
    return (
        len(words) >= 3
        and words[0] == "CAL"
        and words[1] == "ROBOT"
        and words[2] in ("DONE", "FAIL", "ABORTED", "ERROR")
    )


def _robot_event(line: Optional[str]) -> str:
    words = line.split() if line else []
    if len(words) >= 3 and words[0] == "CAL" and words[1] == "ROBOT":
        return words[2]
    return ""


def calibration_run_end(lines: Sequence[str]) -> Optional[str]:
    """The line that ended the wait for a run, reading ``lines`` in order (round 6, item 7).

    Before a ``CAL ROBOT START``, ``CAL ROBOT ERROR`` (a refused or malformed C), DONE,
    FAIL or ABORTED ends the wait. After START only DONE, FAIL or ABORTED does: a damaged
    keep-alive during a run is a malformed C, and the leader answers it with ``CAL ROBOT
    ERROR <usage>`` while the run goes on. A later START begins a new run. None while
    the wait goes on.
    """
    started = False
    end: Optional[str] = None
    for line in lines:
        event = _robot_event(line)
        if event == "START":
            started = True
            end = None
        elif event in ("DONE", "FAIL", "ABORTED"):
            end = line
            started = False
        elif event == "ERROR" and not started:
            end = line
    return end


def cal_status_line(lines: Sequence[str]) -> Optional[str]:
    """The line a UI should show for a run: its robot end line once there is one, else the newest.

    The leader prints ``CAL ROBOT FAIL|ABORTED ...`` after sending H to the followers,
    so a follower's ``CAL <ROLE> ABORTED H`` can arrive after it; the robot line is
    still the run's result. With a ``CAL ROBOT START`` in the list, only an end line
    after the newest START counts (an earlier run's DONE must not show while a new run
    goes on; round 6, BC-5), and an ERROR after that START is not an end (item 7).
    """
    lines = list(lines)
    starts = [i for i, line in enumerate(lines) if _robot_event(line) == "START"]
    if starts:
        end = calibration_run_end(lines[starts[-1]:])
        return end if end is not None else lines[-1]
    for line in reversed(lines):
        if cal_robot_finished(line):
            return line
    return lines[-1] if lines else None


DAMAGED_LINE_TEXT = "damaged line, the run goes on: "


def cal_status_view(lines: Sequence[str]) -> Tuple[Optional[str], str]:
    """(text, state) for a UI's run label (round 7, item 11): cal_status_line's line and
    cal_line_state's class, except that while the newest ``CAL ROBOT START`` has no end
    line after it, a ``CAL ROBOT ERROR`` is a damaged line (a malformed C during the run,
    which the leader answers while the run goes on): its text says so and its state is
    "running", not "fail". cal_status_line itself is unchanged."""
    lines = list(lines)
    line = cal_status_line(lines)
    if _robot_event(line) == "ERROR":
        starts = [i for i, item in enumerate(lines) if _robot_event(item) == "START"]
        if starts and calibration_run_end(lines[starts[-1]:]) is None:
            return DAMAGED_LINE_TEXT + str(line), "running"
    return line, cal_line_state(line)


def cal_line_state(line: Optional[str]) -> str:
    """Classify a CAL line for display: "fail", "done" or "running" ("" for None)."""
    if not line:
        return ""
    words = line.split()
    event = words[2] if len(words) > 2 else ""
    if event in ("FAIL", "ABORTED", "ERROR", "BUSY"):
        return "fail"
    if words[1:3] == ["ROBOT", "DONE"]:
        return "done"
    return "running"


_WRITE_LOCK_INIT = threading.Lock()


class KrabbyMCUSDK:
    def __init__(self, target: McuSerialTarget | None = None, baud=DEFAULT_BAUD):
        self.target = target if target is not None else default_target()
        self.baud = baud
        self.ser = None
        self.running = False

        # Structured telemetry per joint
        self.joints: Dict[str, Optional[JointTelemetry]] = {}

        #   imu is None          — no IMU segment ever seen. Normal for
        #                          followers and for firmware that predates
        #                          the IMU segment
        # imu distinguishes unseen, invalid, and valid samples.
        self.imu: Optional[ImuTelemetry] = None
        # Latest BATT frame, emitted every leader telemetry tick. Each monitor
        # carries its own validity flag; None means no frame this session.
        self.battery: Optional[BatteryTelemetry] = None

        self.last_feedback_ts = None
        self.thread = None
        self._last_debug_log_ts = 0.0
        self.last_error = None
        self.last_cmd: Dict[str, Optional[float]] = {}
        self._last_ver_line: Optional[str] = None
        # Recent "CAL <ROLE> ..." status lines from the calibration routine. Written by
        # the reader thread, read by UIs, so every access holds _cal_lock. These lines
        # never reach the telemetry parser.
        self._cal_lock = threading.Lock()
        self._cal_lines: deque = deque(maxlen=CAL_RECENT_LINES)
        self._cal_line_count = 0
        # Latest SENS state code per joint name; empty until a SENS line arrives.
        # Written by the reader thread, read by UIs, so every access holds _sensor_lock.
        self._sensor_lock = threading.Lock()
        self.joint_sensor_state: Dict[str, str] = {}
        # Last time a telemetry line was seen per role prefix (FRONT/UNKWN/LEFT/RIGHT).
        self.role_last_seen: Dict[str, float] = {}
        # One lock around every write of a full line, so the keep-alive thread and the
        # send_* methods can never interleave the bytes of two lines (a T line that
        # arrives in pieces 100 ms apart is refused by the firmware).
        self._write_lock = threading.Lock()
        # Latest "WDOG <ROLE> ..." record per role (parse_wdog_line dicts). Written by
        # the reader thread, read by UIs and query_watchdog, so every access holds _wdog_lock.
        self._wdog_lock = threading.Lock()
        self._wdog: Dict[str, Dict[str, object]] = {}
        # Recent ERR and WARN lines (newest last) for UIs; not CAL lines.
        self._notice_lock = threading.Lock()
        self._notice_lines: deque = deque(maxlen=NOTICE_RECENT_LINES)
        self._notice_count = 0
        # Keep-alive thread (start_keepalive / stop_keepalive).
        self._keepalive_thread: Optional[threading.Thread] = None
        self._keepalive_stop = threading.Event()
        self._keepalive_heartbeat_max_age: Optional[float] = None
        self._keepalive_heartbeat_at = 0.0
        # Round 6, item 1: after a torn write the next write resyncs (RESYNC_LINE).
        self._resync_pending = False
        self._resync_not_before = 0.0
        # Round 6, item 10: what set last_error. "write" (a failed write) clears on the
        # next whole write or a keep-alive restart; "reader" (the reader is dead) stays.
        self._last_error_kind: Optional[str] = None
        # Every H this process writes (Hold All, the automatic hold). UIs end their jog
        # holds when it changes (round 6, items 2 and 4).
        self.hold_count = 0
        self.auto_hold_count = 0
        # Round 6, item 3: FRONT's last telemetry frame, on the monotonic clock.
        self.front_frame_monotonic: Optional[float] = None
        self._front_frame_seq = 0
        # Round 6, item 2: the requested-run window (None when closed) and the live run.
        self._cal_request: Optional[Dict[str, object]] = None
        self._cal_live = False
        self._last_auto_hold_at: Optional[float] = None
        # Round 7, item 10: False from connect()'s start until its first post-wait FRONT
        # frame; meanwhile a matching CAL line draws no automatic hold. True otherwise:
        # connect() restores it on every exit, an exception or a KeyboardInterrupt inside
        # its wait included (round 8, item 4).
        self._connect_ready = True
        # Test hooks for the monotonic clock and sleep (None: the real ones).
        self._clock = None
        self._sleep = None

    # --- clock -------------------------------------------------------------------
    def _now(self) -> float:
        clock = getattr(self, "_clock", None)
        return clock() if clock is not None else _real_monotonic()

    def _pause(self, seconds: float) -> None:
        sleep = getattr(self, "_sleep", None)
        # time.sleep looked up at call time, so a test that shortens connect()'s one
        # 5 s boot wait (as the pty tests do) still can.
        (sleep if sleep is not None else time.sleep)(seconds)

    def connect(self):
        """Open the port, start the reader, wait for FRONT, then send H. True on success.

        Nothing is written for at least CONNECT_MIN_WAIT_S (5 s) after the open, which
        clears a reset FRONT's bootloader first-byte window; then nothing until a FRONT
        (or lone-board UNKWN) telemetry frame has arrived that was received after those
        5 s. Boot lines and the "--- SYNC ---" banner do not count: they come before
        setup() ends. A FRONT that reset is held in its bootloader while bytes arrive and
        starts the sketch only about 9 s after the last one, so a host must stay silent
        until FRONT talks (round 6, item 3, F10). With no frame within
        CONNECT_FRAME_TIMEOUT_S of the open, nothing is written: the reader stops, the
        port closes, last_error says why and this returns False, as a failed open does.
        """
        try:
            # Open without toggling DTR so the leader board is not reset on connect.
            # A DTR reset would break three-board role election (followers stay in
            # their assigned roles and stop broadcasting SYNC, so a newly-reset
            # leader can never hear from them).
            self.ser = self.target.open(baud=self.baud)
        except Exception:
            logger.exception("Connection Failed")
            return False
        try:
            install_nonblocking_console()
            opened_at = self._now()
            self.last_error = None
            self._last_error_kind = None
            # Drop any sample cached from a prior connection. This connect()
            # deliberately does not reset the board, so the hardware may well
            # still be fine - but a sample held across a disconnect is of
            # unknown age, and None has to keep meaning "nothing read this
            # session" rather than "something, once".
            self.imu = None
            self.battery = None
            # The board counters (and so every homed state) may have reset, so telemetry
            # and SENS states from a prior connection are not trusted either.
            self.joints.clear()
            with self._sensor_lock:
                self.joint_sensor_state.clear()
            self.clear_wdog()  # a board may have been re-flashed or reset since
            self.front_frame_monotonic = None
            self._resync_pending = False
            self._end_run_state()  # a new connection: no run of ours, none known live
            # Round 7, item 10: no automatic hold until FRONT's first post-wait frame. A
            # CAL line in the first seconds may be stale bytes from a FRONT the open just
            # reset, and an H then would land in its bootloader's first-byte window (F10);
            # a run that really is going ends at connect's own H below.
            self._connect_ready = False
            try:
                self.running = True
                self.thread = threading.Thread(target=self._reader_loop, daemon=True)
                self.thread.start()
                self._pause(CONNECT_MIN_WAIT_S)  # one wait, as before round 6
                boot_seq = self._front_frame_seq
                deadline = opened_at + CONNECT_FRAME_TIMEOUT_S
                while self._front_frame_seq == boot_seq:
                    if not self.running or self._now() >= deadline:
                        reason = (
                            f"no telemetry from FRONT within {CONNECT_FRAME_TIMEOUT_S:.0f} s "
                            "of opening the port: nothing was sent (a reset FRONT may still "
                            "be in its bootloader, or the board is not running the sketch)"
                        )
                        self._abandon_connect(reason)
                        return False
                    self._pause(0.02)
                self._connect_ready = True
                logger.info("Connected to %s", self.target)

                # On startup, immediately command the MCU to hold all joints
                # at their current positions so the legs don't drift or move
                # unexpectedly before the user issues a command.
                self.send_command_joints_hold()

                return True
            finally:
                # Round 8, item 4: on every exit, an exception or a KeyboardInterrupt
                # inside the wait included. Left False, this SDK would never send an
                # automatic hold again (its reader keeps running).
                self._connect_ready = True
        except Exception:
            logger.exception("Connection Failed")
            return False

    def _abandon_connect(self, reason: str) -> None:
        """A connect that heard no FRONT frame: write nothing, stop the reader, close."""
        logger.error("Connection failed: %s", reason)
        self.running = False
        ser = self.ser
        if ser is not None:
            try:
                cancel_read = getattr(ser, "cancel_read", None)
                if callable(cancel_read):
                    cancel_read()
            except Exception:
                logger.debug("cancel_read failed", exc_info=True)
            try:
                ser.close()
            except Exception:
                logger.debug("Serial close failed", exc_info=True)
        thread = self.thread
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=1.0)
        self.last_error = TimeoutError(reason)
        self._last_error_kind = "connect"
        self._connect_ready = True

    # --- FRONT's frames (round 6, item 3) -----------------------------------------
    def front_frames_fresh(self) -> bool:
        """True while the reader runs and FRONT's (or a lone board's UNKWN) last telemetry
        frame is at most FRONT_FRAME_MAX_AGE_S old, on the monotonic clock. While it is
        False nothing automatic may be written: the keep-alive pauses, C WDOG and V wait,
        and the GUI's jog hold ends with no re-send. Three writes still go out: an
        operator's H; the GUI's one ``J<name> 0`` at the moment a hold ends on stale
        frames (round 7, item 1: round 6's "nothing sent" was the host's spec error; the
        firmware keeps the last J, and the keep-alive resumes on the first new frame, so a
        silent end left the joint driving); and the menu's one whole zero frame when a
        joint is still driven (round 7, item 6: a held or just-released jog key, or a live
        Neutral). The GUI's zero is owed and paid again, with its 150 ms repeat, on the
        first fresh call; a pending second zero waits for it."""
        thread = getattr(self, "thread", None)
        if not getattr(self, "running", False) or thread is None or not thread.is_alive():
            return False
        at = getattr(self, "front_frame_monotonic", None)
        return at is not None and self._now() - at <= FRONT_FRAME_MAX_AGE_S

    def _reader_loop(self):
        while self.running and self.ser.is_open:
            try:
                raw = self.ser.readline()
                try:
                    line = raw.decode("utf-8").strip()
                except UnicodeDecodeError as e:
                    logger.warning(
                        "Decode error on serial line (target=%s, len=%d): %s raw=%s",
                        self.target,
                        len(raw),
                        e,
                        raw.hex(),
                    )
                    line = raw.decode("utf-8", errors="ignore").strip()
                except Exception:
                    logger.exception("Decode error")
                    continue
                if not line:
                    continue
                if _raw_rx_to_stderr():
                    _console_print(f"[serial rx] {line}")  # never blocks on the console
                elif logger.isEnabledFor(logging.DEBUG):
                    logger.debug("serial rx: %s", line)
                if line.startswith(CAL_LINE_PREFIX):
                    # Calibration status, not telemetry: keep it away from the parser.
                    self._record_cal_line(line)
                    logger.info("[MCU] %s", line)
                    self._on_cal_line(line)
                    continue
                if line.startswith(WDOG_LINE_PREFIX):
                    # "C WDOG" answer or a board's boot line: not telemetry.
                    self._record_wdog_line(line)
                    continue
                role = TelemetryFrame.role_from_line(line)
                if role is not None:
                    self._parse_telemetry_line(line)
                    self.last_feedback_ts = time.time()
                    self.role_last_seen[role] = self.last_feedback_ts
                    if role in FRONT_FRAME_ROLES:
                        self.front_frame_monotonic = self._now()
                        self._front_frame_seq += 1
                elif line.startswith(SENS_LINE_PREFIX):
                    self._record_sensor_line(line)
                elif line.startswith("VER "):
                    self._last_ver_line = line
                elif line.startswith(ERR_LINE_PREFIX):
                    # Firmware error lines (e.g. ERR FWD LEFT: line overflow, ERR WDOG ...,
                    # ERR T refused ...). See the policy note at ERR_LINE_PREFIX: an ERR
                    # line is logged and recorded for UIs, never acted on here.
                    self._record_notice_line(line)
                    logger.error("[MCU] %s", line)
                elif line.startswith(WARN_LINE_PREFIX):
                    # Reports (e.g. WARN T clamped ...): log and carry on.
                    self._record_notice_line(line)
                    logger.warning("[MCU] %s", line)
                elif (
                    "Krabby" in line
                    or "CAL" in line
                    or "Saved" in line
                    or line.startswith(EEPROM_LINE_PREFIXES)
                ):
                    logger.info(f"[MCU] {line}")

            except (serial.SerialException, AttributeError) as e:
                if self.running:
                    logger.exception("Reader loop error")
                else:
                    logger.debug("Reader loop stopped: %s", e)
                self.last_error = e
                self._last_error_kind = "reader"
                self.running = False
                break
            except Exception as exc:
                logger.exception("Reader loop error")
                self.last_error = exc
                self._last_error_kind = "reader"
                self.running = False
                break

    def _record_cal_line(self, line: str) -> None:
        with self._cal_lock:
            self._cal_lines.append(line)
            self._cal_line_count += 1

    def _on_cal_line(self, line: str) -> None:
        """The requested-run window, the live run and the automatic hold (round 6, items
        2 and 7). Never writes while holding _cal_lock."""
        now = self._now()
        event = _robot_event(line)
        hold = False
        damaged = False
        waiting = False
        with self._cal_lock:
            request = getattr(self, "_cal_request", None)
            if request is not None and request["close_at"] is not None and now >= request["close_at"]:
                request = self._cal_request = None
            requested = request is not None
            closing = request is not None and bool(request.get("closing"))
            if event == "START":
                self._cal_live = True
                if request is not None and not closing:
                    # The C's own window: open until the run's end line. A START inside a
                    # CLOSING window (after our H or the run's end line) does not re-open
                    # it (round 7, item 7): another run, or one that survived our H, gets
                    # the automatic hold at its first matching line after the 2 s.
                    request["started"] = True
                    request["close_at"] = None
            elif event in ("DONE", "FAIL", "ABORTED"):
                self._cal_live = False
                if request is not None:
                    request["started"] = False
                    request["close_at"] = now + CAL_REQUEST_GRACE_S
                    request["closing"] = True
            elif event == "ERROR":
                if getattr(self, "_cal_live", False):
                    damaged = True  # a malformed line during a run: not its end (item 7)
                elif request is not None and not request["started"] and not closing:
                    request["close_at"] = now + CAL_REQUEST_GRACE_S
            elif event == "BUSY":
                if request is not None and not request["started"] and not closing:
                    request["close_at"] = now + CAL_REQUEST_GRACE_S
            if not requested and UNREQUESTED_CAL_RE.match(line):
                if not getattr(self, "_connect_ready", True):
                    # Round 7, item 10: inside connect()'s wait. No H, no notice, and the
                    # 1 s re-arm clock does not start: the hold goes after the first
                    # post-wait frame if the run is still printing (connect's own H
                    # ends a run that is really going).
                    waiting = True
                else:
                    last = getattr(self, "_last_auto_hold_at", None)
                    if last is None or now - last > AUTO_HOLD_REARM_S:
                        self._last_auto_hold_at = now
                        hold = True
        if waiting:
            logger.error(
                "[MCU] %s: a calibration line during connect()'s boot wait: no H yet "
                "(stale bytes, or a run connect's own H ends)", line,
            )
        if damaged:
            logger.warning(
                "[MCU] %s: a damaged line during a calibration run, not its end (the run goes on)",
                line,
            )
        if hold:
            self._automatic_hold(line)

    def _automatic_hold(self, line: str) -> None:
        """A calibration this process did not ask for: one "~\nH\n" (round 6, item 2).
        The keep-alive keeps running: the H ends the run, and a stopped keep-alive would
        also latch the boards (BC-9).

        The "H sent" notice is recorded only after a whole write (round 8, item 6). A
        raised or short write, or a closed port, records UNREQUESTED_CAL_FAILED_NOTICE
        instead. auto_hold_count counts attempts."""
        self.auto_hold_count = getattr(self, "auto_hold_count", 0) + 1
        logger.error("Unrequested calibration (%s): sending H", line)
        whole = False
        if not self.ser or not self.ser.is_open:
            logger.error("The automatic H was not sent: the port is closed")
        else:
            try:
                whole = self._write_hold(resync=True)
            except Exception as exc:
                logger.error("The automatic H failed: %s", exc)
            else:
                if not whole:
                    logger.error("The automatic H came back short: the H may not have reached the boards")
        # A failed H moved nothing (round 7, item 5). The reader set _last_auto_hold_at
        # before this call, so the retry comes at the run's first matching line more
        # than AUTO_HOLD_REARM_S after this one (round 8, item 6).
        notice = UNREQUESTED_CAL_NOTICE if whole else UNREQUESTED_CAL_FAILED_NOTICE
        self._record_notice_line(f"{notice} ({line})")

    def _write_hold(self, resync: bool = False) -> bool:
        """Write one H from this process (round 7, items 5 and 7). True when it went out
        whole.

        The live run ends at once (an H aborts any run). ``hold_count``, the hold epoch
        that send_command_jog checks, rises only after the H's write returned whole,
        inside the same _write_lock hold, so no jog line checked against the old epoch can
        follow it. A requested window then becomes a CLOSING one: CAL_REQUEST_GRACE_S more
        for the run's lines in flight, and a START does not re-open it. A write that
        raised or came back short moves nothing and drops the window at once. After a
        failed operator H, the run's next progress line draws the automatic hold, the lost
        H's retry; after a failed automatic H, the retry waits for AUTO_HOLD_REARM_S (round
        8, item 6). An exception
        propagates. Only the counter moves under _write_lock (the window and the live
        state take _cal_lock, never inside it).
        """
        self._end_live()
        whole = False
        try:
            with self._get_write_lock():
                whole = self._write_locked(b"H\n", resync)
                if whole:
                    self.hold_count = getattr(self, "hold_count", 0) + 1
        finally:
            if whole:
                self._close_window_after_hold()
            else:
                self._drop_window()
        return whole

    def _end_live(self) -> None:
        lock = getattr(self, "_cal_lock", None)
        if lock is None:
            self._cal_live = False
            return
        with lock:
            self._cal_live = False

    def _drop_window(self) -> None:
        lock = getattr(self, "_cal_lock", None)
        if lock is None:
            self._cal_request = None
            return
        with lock:
            self._cal_request = None

    def _close_window_after_hold(self) -> None:
        """A whole H with a requested window open: the window becomes a closing one."""
        lock = getattr(self, "_cal_lock", None)
        if lock is None:
            return
        now = self._now()
        with lock:
            request = getattr(self, "_cal_request", None)
            if request is None:
                return
            if request["close_at"] is not None and now >= request["close_at"]:
                self._cal_request = None  # already over
                return
            request["started"] = False
            request["close_at"] = now + CAL_REQUEST_GRACE_S
            request["closing"] = True

    def _end_run_state(self) -> None:
        lock = getattr(self, "_cal_lock", None)
        if lock is None:
            self._cal_request = None
            self._cal_live = False
            return
        with lock:
            self._cal_request = None
            self._cal_live = False

    @property
    def calibration_live(self) -> bool:
        """True from a ``CAL ROBOT START`` (whoever sent the C) until the run's DONE, FAIL
        or ABORTED, an H written by this process, connect() or close(). An ERROR after
        START is not an end (round 6, items 2 and 7)."""
        lock = getattr(self, "_cal_lock", None)
        if lock is None:
            return bool(getattr(self, "_cal_live", False))
        with lock:
            return bool(getattr(self, "_cal_live", False))

    def recent_cal_lines(self, limit: Optional[int] = None) -> List[str]:
        """Newest-last copy of the recent ``CAL ...`` lines (at most ``limit`` of them)."""
        with self._cal_lock:
            lines = list(self._cal_lines)
        if limit is not None:
            lines = lines[-limit:] if limit > 0 else []
        return lines

    @property
    def latest_cal_line(self) -> Optional[str]:
        """The newest ``CAL ...`` line, or None if none arrived since the last clear."""
        with self._cal_lock:
            return self._cal_lines[-1] if self._cal_lines else None

    @property
    def cal_line_count(self) -> int:
        """Total CAL lines seen this session (keeps rising after the buffer wraps)."""
        with self._cal_lock:
            return self._cal_line_count

    def clear_cal_lines(self) -> None:
        with self._cal_lock:
            self._cal_lines.clear()

    def _record_notice_line(self, line: str) -> None:
        with self._notice_lock:
            self._notice_lines.append(line)
            self._notice_count += 1

    def recent_notice_lines(self, limit: Optional[int] = None) -> List[str]:
        """Newest-last copy of the recent ``ERR ...`` and ``WARN ...`` lines."""
        with self._notice_lock:
            lines = list(self._notice_lines)
        if limit is not None:
            lines = lines[-limit:] if limit > 0 else []
        return lines

    @property
    def notice_line_count(self) -> int:
        """Total ERR/WARN lines seen this session (keeps rising after the buffer wraps)."""
        with self._notice_lock:
            return self._notice_count

    # --- watchdog status (WDOG lines) ----------------------------------------
    def _record_wdog_line(self, line: str) -> None:
        parsed = parse_wdog_line(line)
        if parsed is None:
            logger.info("[MCU] %s", line)
            return
        with self._wdog_lock:
            self._wdog[str(parsed["role"])] = parsed
        logger.info("[MCU] %s", line)

    def clear_wdog(self) -> None:
        """Forget every recorded WDOG line."""
        with self._wdog_lock:
            self._wdog.clear()

    def watchdog_status(self) -> Dict[str, Dict[str, object]]:
        """Copy of the latest parsed WDOG record per role (empty on old firmware)."""
        with self._wdog_lock:
            return {role: dict(rec) for role, rec in self._wdog.items()}

    def query_watchdog(
        self, timeout: float = 1.0, beat_heartbeat: bool = False
    ) -> Dict[str, Dict[str, object]]:
        """Send ``C WDOG`` and return the WDOG records that arrive within ``timeout``.

        ``beat_heartbeat`` (default False) beats ``keepalive_heartbeat()`` while the query
        waits. Pass True only from the host's own blocking control loop (the keyboard
        menu at connect time and on its re-check keys): its loop is waiting in here, not
        hung. Never from a worker thread: a worker that beats would mask a hung UI loop,
        and the gated keep-alive would keep feeding the boards' watchdogs.

        Clears the old records first, then waits until FRONT, LEFT and RIGHT have each
        answered or the time is up; whatever arrived is returned (a board missing from
        the result has no watchdog, i.e. old firmware, or is not forwarding). Query
        only while no calibration runs: on an old leader the query itself prints
        ``CAL ROBOT ERROR`` (a calibration end line). An empty dict without an open port.
        """
        if not self.ser or not self.ser.is_open:
            return {}
        if not self.front_frames_fresh():
            logger.warning("%s not sent: %s", WATCHDOG_STATUS_COMMAND, FRONT_SILENT_TEXT)
            return {}
        self.clear_wdog()
        self._write_line((WATCHDOG_STATUS_COMMAND + "\n").encode("utf-8"))
        deadline = time.time() + timeout
        while time.time() < deadline:
            status = self.watchdog_status()
            if all(role in status for role in WATCHDOG_ROLES):
                return status
            if beat_heartbeat:
                # The caller's own loop is waiting in here, not hung: keep a
                # heartbeat-gated keep-alive from logging a false "paused" error while
                # the query runs.
                self.keepalive_heartbeat()
            time.sleep(0.02)
        return self.watchdog_status()

    def watchdog_ready(self, roles: Sequence[str] = WATCHDOG_ROLES) -> bool:
        """True when every role in ``roles`` has reported its watchdog ``on``.

        The gate for the keep-alive: ``C KA`` is only safe to send once every board has
        shown it understands the watchdog (old firmware answers an unknown C line with
        a calibration end line).
        """
        status = self.watchdog_status()
        return bool(roles) and all(
            role in status and status[role].get("enabled") is True for role in roles
        )

    # --- keep-alive ----------------------------------------------------------
    def send_keepalive(self) -> bool:
        """Write exactly ``C KA\n`` in one write. False without an open port.

        Feeds the watchdog of all three boards, answers nothing and never stops a
        calibration run. Only call it after watchdog_ready() (see KEEPALIVE_COMMAND).
        Not logged: it is sent every KEEPALIVE_PERIOD_S.
        """
        if not self.ser or not self.ser.is_open:
            return False
        self._write_line((KEEPALIVE_COMMAND + "\n").encode("utf-8"))
        return True

    def _send_keepalive_unless_quiet(self) -> bool:
        """``send_keepalive`` for the keep-alive thread: the quiet flag is read under the
        write lock that also guards the writes, so a ``C KA`` that was waiting for the
        lock while ``read_version`` wrote its ``V`` is dropped, not written behind it.
        False without an open port (the thread stops)."""
        if not self.ser or not self.ser.is_open:
            return False
        with self._get_write_lock():
            if getattr(self, "_keepalive_quiet", False):
                return True  # V owns the line until its settle ends
            self._write_locked((KEEPALIVE_COMMAND + "\n").encode("utf-8"))
        return True

    @property
    def keepalive_running(self) -> bool:
        thread = self._keepalive_thread
        return thread is not None and thread.is_alive()

    def keepalive_heartbeat(self) -> None:
        """Tell a heartbeat-gated keep-alive (start_keepalive(heartbeat_max_age_s=...))
        that the host's own loop is alive. Call it from that loop at least every
        heartbeat_max_age_s."""
        self._keepalive_heartbeat_at = time.monotonic()

    def start_keepalive(
        self,
        period_s: float = KEEPALIVE_PERIOD_S,
        heartbeat_max_age_s: Optional[float] = KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    ) -> bool:
        """Start the daemon thread that sends ``C KA`` every ``period_s`` while the port is open.

        Gated by default: the thread sends only while keepalive_heartbeat() was called
        within ``heartbeat_max_age_s`` (KEEPALIVE_HEARTBEAT_MAX_AGE_S), so a hung host loop
        lets the watchdogs trip. Call keepalive_heartbeat() from your control loop.
        ``heartbeat_max_age_s=None`` makes it free-running (looser: it feeds the boards
        even while your loop hangs).

        Refuses (returns False, logs a warning) unless watchdog_ready(): firmware without
        the watchdog answers ``C KA`` with ``CAL ROBOT ERROR usage...``. Returns True when
        the thread is running (also when it already was). ``period_s`` must be in
        (0, KEEPALIVE_MAX_GAP_S]; the default is KEEPALIVE_PERIOD_S (100 ms). The first
        keep-alive is sent at once. The thread ends on stop_keepalive(), close(), a closed
        port or a failed write.
        """
        if not 0 < period_s <= KEEPALIVE_MAX_GAP_S:
            raise ValueError(
                f"keep-alive period must be in (0, {KEEPALIVE_MAX_GAP_S}] s, got {period_s!r}"
            )
        if heartbeat_max_age_s is not None and not heartbeat_max_age_s > 0:
            raise ValueError(f"heartbeat age must be > 0 s, got {heartbeat_max_age_s!r}")
        if self.keepalive_running:
            return True
        if not self.ser or not self.ser.is_open:
            return False
        if not self.watchdog_ready():
            logger.warning(
                "keep-alive not started: not every board reported a WDOG line "
                "(old firmware?); %s first",
                WATCHDOG_STATUS_COMMAND,
            )
            return False
        self._keepalive_heartbeat_max_age = heartbeat_max_age_s
        self._keepalive_heartbeat_at = time.monotonic()
        if getattr(self, "_last_error_kind", None) == "write":
            # A restarted keep-alive clears the old write failure (round 6, item 10).
            self.last_error = None
            self._last_error_kind = None
        stop = threading.Event()
        self._keepalive_stop = stop
        thread = threading.Thread(
            target=self._keepalive_loop, args=(period_s, stop), daemon=True,
            name="krabby-keepalive",
        )
        self._keepalive_thread = thread
        thread.start()
        logger.info("Keep-alive started (%s every %d ms)", KEEPALIVE_COMMAND, round(period_s * 1000))
        return True

    def _keepalive_loop(self, period_s: float, stop: threading.Event) -> None:
        next_at = time.monotonic()
        stalled = False
        front_silent = False
        while not stop.is_set():
            max_age = getattr(self, "_keepalive_heartbeat_max_age", None)
            age = time.monotonic() - getattr(self, "_keepalive_heartbeat_at", 0.0)
            if getattr(self, "_keepalive_quiet", False):
                pass  # read_version is running: V goes alone, so send nothing for now
            elif not self.front_frames_fresh():
                # No live reader, or FRONT silent (reset, in its bootloader, unplugged):
                # every C KA would restart a reset FRONT's 9 s bootloader wait. Resumes
                # when frames come back (round 6, item 3).
                if not front_silent:
                    logger.warning("Keep-alive paused: %s", FRONT_SILENT_TEXT)
                front_silent = True
            elif max_age is not None and age > max_age:
                # The host loop stopped checking in: stop feeding, so the boards'
                # watchdogs trip. Resumes if the loop comes back.
                if not stalled:
                    logger.error(
                        "Keep-alive paused: no host-loop heartbeat for %.2f s "
                        "(the boards' watchdogs will stop the motors)", age,
                    )
                stalled = True
            else:
                if stalled:
                    logger.warning("Keep-alive resumed: the host loop is back")
                if front_silent:
                    logger.info("Keep-alive resumed: FRONT's telemetry is back")
                stalled = False
                front_silent = False
                try:
                    if not self._send_keepalive_unless_quiet():
                        break  # port closed
                except Exception as exc:
                    if not stop.is_set():
                        logger.error("Keep-alive write failed, stopping it: %s", exc)
                        self.last_error = exc
                        self._last_error_kind = "write"
                    break
            next_at += period_s
            delay = next_at - time.monotonic()
            if delay < 0:  # fell behind (host stall): do not burst, resume the period
                next_at = time.monotonic()
                delay = 0.0
            if stop.wait(delay):
                break

    def stop_keepalive(self) -> None:
        """Stop the keep-alive thread (a no-op when it is not running)."""
        self._keepalive_stop.set()
        thread = self._keepalive_thread
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=1.0)
        self._keepalive_thread = None

    def start_keepalive_if_watchdog(
        self,
        timeout: float = 1.0,
        heartbeat_max_age_s: Optional[float] = KEEPALIVE_HEARTBEAT_MAX_AGE_S,
        tries: int = WATCHDOG_QUERY_TRIES,
    ) -> Dict[str, Dict[str, object]]:
        """Query the watchdog and start the keep-alive when every board reports ``on``.

        What every host does once after connecting (no calibration may be running), and
        again whenever it re-checks the watchdog. Up to ``tries`` queries (default
        WATCHDOG_QUERY_TRIES = 3, as SETUP documents; pass ``tries=1`` only to accept one
        lost line leaving the keep-alive off) run until all three boards have answered. Returns the WDOG records
        that arrived; check keepalive_running for the outcome. A host that moves anything
        must call this after connecting and beat keepalive_heartbeat() from its own loop.
        """
        status = query_watchdog_retrying(lambda: self.query_watchdog(timeout), tries)
        if self.watchdog_ready():
            self.start_keepalive(heartbeat_max_age_s=heartbeat_max_age_s)
        return status

    def _record_sensor_line(self, line: str) -> None:
        """Store the state of every well-formed ``NAME:c`` token of a SENS line.

        Format: ``SENS <ROLE> <NAME>:<c> ...``. A token whose name is not alphanumeric
        or whose code is not one of ``?PexsE`` is skipped; the rest of the line is kept.
        """
        tokens = line.split()
        if len(tokens) < 3 or tokens[0] != SENS_LINE_PREFIX.strip():
            return
        parsed: Dict[str, str] = {}
        for token in tokens[2:]:  # tokens[1] is the board role
            name, sep, code = token.partition(":")
            if not sep or not name.isascii() or not name.isalnum():
                continue
            if len(code) != 1 or code not in SENSOR_STATE_CODES:
                continue
            parsed[name] = code
        if not parsed:
            return
        with self._sensor_lock:
            changed = {
                name: (self.joint_sensor_state.get(name), code)
                for name, code in parsed.items()
                if self.joint_sensor_state.get(name) != code
            }
            self.joint_sensor_state.update(parsed)
        for name, (old, new) in changed.items():
            logger.info("[MCU] sensor %s: %s -> %s", name, old or "-", new)

    def sensor_state(self, name: str) -> Optional[str]:
        """Latest SENS code for a joint, or None when no SENS line named it."""
        with self._sensor_lock:
            return self.joint_sensor_state.get(str(name).strip().upper())

    def sensor_states(self) -> Dict[str, str]:
        """Copy of every joint's latest SENS code (empty on firmware without SENS)."""
        with self._sensor_lock:
            return dict(self.joint_sensor_state)

    def position_ready(self, name: str) -> bool:
        """True when T may be sent to this joint: a hip or knee with a finite position.

        With no SENS line seen for the joint (old firmware, Rev 2 boards) the finite
        position decides. Otherwise the state must also be pot (P) or encoder ready (E).
        """
        name = str(name).strip().upper()
        if not is_hip_or_knee(name):
            return False
        jt = self.joints.get(name)
        if jt is None or not math.isfinite(jt.pos):
            return False
        state = self.sensor_state(name)
        return state is None or state in SENSOR_READY_STATES

    def neutral_targets(self, value: float = 0.5) -> tuple[Dict[str, float], List[str]]:
        """(targets, skipped): ``value`` for every ready hip and knee, and the hips and
        knees left out because they have no position yet. Yaws are in neither."""
        targets: Dict[str, float] = {}
        skipped: List[str] = []
        for _, names in JOINT_GROUP_NAMES:
            for name in names:
                if not is_hip_or_knee(name):
                    continue
                if self.position_ready(name):
                    targets[name] = value
                else:
                    skipped.append(name)
        return targets, skipped

    def _parse_telemetry_line(self, line: str):
        parsed = TelemetryFrame.parse_line(line)
        if parsed.battery is not None:
            self.battery = parsed.battery
        if parsed.imu is not None:
            self.imu = parsed.imu
        if not parsed.joints:
            return
        for jt in parsed.joints:
            self.joints[jt.name] = jt

        # Debug Log: FRONT / LEFT / RIGHT each on its own line
        now = time.time()
        if (
            logger.isEnabledFor(logging.DEBUG)
            and (now - self._last_debug_log_ts) >= 0.25
        ):
            for group_name, names in JOINT_GROUP_NAMES:
                parts = []
                for name in names:
                    jt = self.joints.get(name)
                    if jt:
                        parts.append(jt.format_compact(self.last_cmd.get(name)))
                if parts:
                    logger.debug("JOINTS %s %s", group_name, "; ".join(parts))
            if self.imu is not None:
                logger.debug("IMU %s", self.imu.format_compact())
            self._last_debug_log_ts = now

    def send_command_joints(self, cmds_by_joint: Dict[str, float]):
        """
        Send commands keyed by joint name.
        """
        if not self.ser or not self.ser.is_open:
            return

        seq = []
        for key, raw_val in cmds_by_joint.items():
            val = max(0.0, min(1.0, raw_val))
            seq.append((key, val))
            self.last_cmd[key] = val

        parts = ["T"]
        for name, val in seq:
            parts.append(name)
            parts.append(f"{val:.3f}")

        cmd = " ".join(parts) + "\n"
        self._write_line(cmd.encode("utf-8"))

        logger.info("CMD -> %s", " ".join(parts))

    def send_commands_jog(self, cmds_by_joint: Dict[str, int]):
        """
        Send all jog commands in one batch (B name pwm name pwm ...) so the leader
        can forward one line to followers instead of 18 separate J lines.
        """
        if not self.ser or not self.ser.is_open:
            return
        parts = ["B"]
        for name, raw_pwm in cmds_by_joint.items():
            pwm = max(-255, min(255, int(raw_pwm)))
            parts.append(name)
            parts.append(str(pwm))
        cmd = " ".join(parts) + " \n"
        self._write_line(cmd.encode("utf-8"))

    def send_command_jog(self, joint_name: str, pwm: int, hold_epoch: Optional[int] = None) -> bool:
        """Send J<name> <pwm> (-255 to 255). True when it was written.

        ``hold_epoch`` (round 7, item 5): the ``hold_count`` a GUI jog hold saw when it
        began. A nonzero line whose epoch is older than the current one is dropped (False):
        an H was written since, and a J after it would drive the joint again. The check and
        the write happen under one _write_lock hold, and an H's count moves under that lock
        too, so no such J can follow the H on the wire. A 0, or no epoch (every other
        caller), is always written.
        """
        if not self.ser or not self.ser.is_open:
            return False
        pwm = max(-255, min(255, int(pwm)))
        cmd = f"J{joint_name} {pwm}\n"
        with self._get_write_lock():
            if hold_epoch is not None and pwm != 0 and hold_epoch < getattr(self, "hold_count", 0):
                logger.debug("CMD dropped (an H since its hold began): %s", cmd.strip())
                return False
            self._write_locked(cmd.encode("utf-8"))
        logger.debug("CMD -> %s", cmd.strip())
        return True

    def _write_line(self, data: bytes, resync: bool = False) -> bool:
        """Write one full line in one write call, under the write lock. True when whole."""
        with self._get_write_lock():
            return self._write_locked(data, resync)

    def _write_locked(self, data: bytes, resync: bool = False) -> bool:
        """The one ``write()`` behind every line (the caller holds the write lock).

        After a torn write (round 6, item 1: a write() or flush() that raised, or a
        write() that returned an int other than the length) the next write of any kind
        starts with RESYNC_LINE in the same single write, no sooner than RESYNC_PAUSE_S
        after the torn one returned; then the flag clears. A write() returning None
        counts as whole. ``resync`` puts RESYNC_LINE in front anyway (the automatic
        hold), once. An exception still propagates. Returns True when the write was
        whole, False when it came back short.
        """
        if getattr(self, "_resync_pending", False):
            wait = getattr(self, "_resync_not_before", 0.0) - self._now()
            if wait > 0:
                self._pause(wait)
            data = RESYNC_LINE + data
        elif resync:
            data = RESYNC_LINE + data
        try:
            written = self.ser.write(data)
            self.ser.flush()
        except Exception:
            self._mark_torn()
            raise
        if isinstance(written, int) and not isinstance(written, bool) and written != len(data):
            self._mark_torn()
            logger.error(
                "Serial write came back short (%d of %d bytes): the next write resyncs",
                written, len(data),
            )
            return False
        self._resync_pending = False
        if getattr(self, "_last_error_kind", None) == "write":
            # A whole write after a failed one: the error is history (round 6, item 10).
            self.last_error = None
            self._last_error_kind = None
        return True

    def _mark_torn(self) -> None:
        self._resync_pending = True
        self._resync_not_before = self._now() + RESYNC_PAUSE_S

    def _get_write_lock(self) -> threading.Lock:
        # Normally made in __init__; created on first use for an instance built
        # without it (object.__new__ in tests).
        lock = self.__dict__.get("_write_lock")
        if lock is None:
            with _WRITE_LOCK_INIT:
                lock = self.__dict__.setdefault("_write_lock", threading.Lock())
        return lock

    def read_version(self, timeout: float = 1.0) -> Optional[str]:
        """Send ``V`` and return the VER reply line (or None after ``timeout``).

        NEVER call this while a joint is live or a calibration runs: ``V`` makes FRONT
        block up to 2 x 300 ms reading the version text and relay nothing meanwhile,
        which can trip a follower's host-silence watchdog (``V`` does not feed it).
        Connect time only. Each board's commit token ends ``-REV<n>``: see pin_revision.
        The keep-alive thread pauses while it runs (and for VER_SETTLE_S after the reply),
        so no ``C KA`` is dispatched right behind the ``V``: send V alone, never batched
        with a C. The pause flag is set and cleared under the same write lock as the
        writes, and the thread reads it under that lock, so even a ``C KA`` that was
        waiting for the lock when the ``V`` was written is dropped, not written behind
        it. Never use it as a way to feed the watchdog.
        """
        if not self.ser or not self.ser.is_open:
            return None
        if not self.front_frames_fresh():
            logger.warning("V not sent: %s", FRONT_SILENT_TEXT)
            return None
        self._last_ver_line = None
        # V goes alone. FRONT is out of its loop for up to 600 ms while it reads the
        # version text and relays nothing meanwhile, and a C line dispatched 100 ms or
        # more after its last loop work is refused as cut short. A whole C KA is never
        # refused that way (it is accepted and relayed late), but any other C behind the
        # V would be, and a KA queued behind the V reaches the followers only after it.
        # The thread pauses (no heartbeat complaint) until the reply is in and FRONT has
        # had VER_SETTLE_S to get back to its loop.
        # The quiet flag is set and cleared under the same write lock as the writes, and
        # the keep-alive thread reads it under that lock (_send_keepalive_unless_quiet):
        # no C KA can be written after the V until the settle ends.
        try:
            with self._get_write_lock():
                self._keepalive_quiet = True
                self._write_locked(b"V\n")
            deadline = time.time() + timeout
            while time.time() < deadline:
                reply = self._last_ver_line
                if reply is not None:
                    time.sleep(VER_SETTLE_S)
                    return reply
                self.keepalive_heartbeat()
                time.sleep(0.02)
            return None
        finally:
            with self._get_write_lock():
                self._keepalive_quiet = False

    def send_command_calibrate(
        self,
        pwm: Optional[int] = None,
        passes: Union[None, str, Iterable[str]] = None,
        legs: Union[None, str, Iterable[str]] = None,
    ) -> Optional[str]:
        """Start robot calibration: ``C``, ``C 128``, ``C SEEK 128``, ``C FL,RR SWEEP 150``, ...

        ``pwm`` is the calibration speed (integer 110-150; None = firmware default 128).
        ``passes`` is None (SEEK then SWEEP), "SEEK", "SWEEP", or an iterable of those.
        ``legs`` is None (every leg) or a selection from FL, FR, RL, ML, RR, MR; the
        unselected legs never move. Invalid values raise ValueError before anything is
        written, even when the port is closed. Returns the command text sent, or None
        if there is no open port.

        A run is ended by ``CAL ROBOT DONE|FAIL|ABORTED``, and by ``CAL ROBOT ERROR`` only
        before its ``CAL ROBOT START`` (calibration_run_end): an ERROR during a run is a
        damaged line, and the run goes on.
        The watchdog covers it: keep the keep-alive running (start_keepalive) or send
        something every 250 ms. Never send V or a T/B/J line meanwhile (T/B/J/H abort it).
        """
        command = build_calibrate_command(pwm, passes, legs)
        if not self.ser or not self.ser.is_open:
            return None
        self.clear_cal_lines()  # so a UI never shows a previous run's line as current
        # The requested-run window (round 6, item 2): this run's lines get no automatic
        # hold. It closes CAL_REQUEST_GRACE_S after the run's end line, after an ERROR or
        # BUSY before START, or after this write when no START comes.
        with self._cal_lock:
            self._cal_request = {
                "started": False,
                "close_at": self._now() + CAL_REQUEST_GRACE_S,
                "closing": False,  # the C's own window: its START opens it to the end line
            }
        self._write_line((command + "\n").encode("utf-8"))
        logger.info("CMD -> AUTO-CALIBRATE (%s)", command)
        return command

    def send_command_joints_hold(self) -> bool:
        """
        Send the 'H' command to hold all joints at their current positions.

        Returns True only when the H went out whole (round 8, item 1). False when the
        write came back short (no exception): the H may not have reached the boards, so
        hold_count did not move and the firmware may keep the last J. False too when the
        port is closed: no H was written. A raising write raises.
        """
        if not self.ser or not self.ser.is_open:
            logger.error("CMD -> H not sent: the port is closed")
            return False
        # Round 7, items 5 and 7: the live run ends at once; hold_count moves only on a
        # whole H, under the write lock; the requested window closes 2 s later (a whole
        # H) or at once (a failed or short one). An exception propagates.
        whole = self._write_hold()
        if whole:
            logger.info("CMD -> H")
        else:
            logger.error("CMD -> H did not go out whole (a short write): the H may not have reached the boards")
        return whole

    def wait_for_move(self, seconds):
        time.sleep(seconds)

    def close(self):
        self.running = False
        self.stop_keepalive()
        self._end_run_state()
        if self.ser:
            try:
                # Interrupt any blocking read so the reader thread can exit cleanly
                cancel_read = getattr(self.ser, "cancel_read", None)
                if callable(cancel_read):
                    cancel_read()
            except Exception:
                logger.debug("cancel_read failed during close", exc_info=True)
            try:
                self.ser.close()
            except Exception:
                logger.debug("Serial close failed", exc_info=True)
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
