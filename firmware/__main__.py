"""
Interactive MCU menu. Run with: python -m firmware [--debug]
Works over SSH / headless — uses termios + select (msvcrt on Windows), no X11 required.
"""
import argparse
import select
import sys
import logging
import time
from typing import Dict, NamedTuple, NoReturn, Optional

from firmware.gui.calibration_logic import (
    ARM_HOLD_ALL,
    ARM_JOG_ABORT,
    C_REFUSED_NOTE,
    HOLD_WHILE_FRONT_SILENT_NOTE,
    NeutralDecision,
    apply_watchdog_notices,
    arming_reason,
    calibrate_gate,
    front_silent,
    jog_gate,
    knee_guard_from_joints,
    neutral_decision_from_sdk,
    neutral_gate,
    new_notice_lines,
    recheck_watchdog,
    refused_c_line,
    version_summary,
    watchdog_summary,
)
from firmware.krabby_mcu import (
    FRONT_SILENT_TEXT,
    FULL_CALIBRATION_STATES,
    KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    LEG_NAMES,
    KrabbyMCUSDK,
    cal_robot_finished,
    calibration_run_end,
    cut_short_command,
    disable_console_quick_edit,
    logger,
    normalize_calibration_legs,
    parse_ver_reply,
    query_watchdog_retrying,
)

# Joint order per leg pair: LKL, LHL, LHY, RHY, RHL, RKL
JOINTS_FRONT = ["FLKL", "FLHL", "FLHY", "FRHY", "FRHL", "FRKL"]
JOINTS_LEFT = ["RLKL", "RLHL", "RLHY", "MLHY", "MLHL", "MLKL"]
JOINTS_RIGHT = ["RRKL", "RRHL", "RRHY", "MRHY", "MRHL", "MRKL"]
# Extend: Q W E R T Y  |  Retract: A S D F G H
# Other keys: 1 2 3 4 (board select, latched: 1 LEFT, 2 RIGHT, 3 FRONT, 4 all 18), 0 Neutral,
# 9 calibrate, V version, K re-check the watchdog, SPACE hold (H) and re-check, ESC hold (H)
# and quit. H is a jog key, so the hold key is SPACE.
HOLD_KEY = " "
RECHECK_KEY = "k"
EXTEND_KEYS = ["q", "w", "e", "r", "t", "y"]
RETRACT_KEYS = ["a", "s", "d", "f", "g", "h"]
# analogWrite is 0-255 duty; 200 is ~78% -> ~18.8 V average from a 24 V rail. 255 is ~100% duty.
JOG_PWM = 255

# Tracks the last time each key was seen; is_pressed() uses a 150ms recency
# window so auto-repeat (≈33ms) keeps keys "held" while release lets them expire.
_last_seen: dict[str, float] = {}
_quit = False
_HOLD_WINDOW = 0.15  # seconds
_BOARD_ROLES = ("front  ", "left   ", "right  ")  # padded for log column alignment


# Board select is a latch, not a held key (round 6, H3): only the last-pressed key
# auto-repeats, so a held "1" lapsed within the 150 ms hold window while a jog key was
# held. Each select key is idempotent (it sets, it never toggles), so a repeat of it can
# never flip the selection. Start-up default: FRONT.
BOARD_SELECT_KEYS = {"1": "left", "2": "right", "3": "front", "4": "all"}
BOARD_SELECT_NAMES = {
    "left": "LEFT (RLKL..MLKL)",
    "right": "RIGHT (RRKL..MRKL)",
    "front": "FRONT (FLKL..FRKL)",
    "all": "ALL 18 joints",
}
_board_select = "front"

# On Windows msvcrt.getwch() returns a function or arrow key (Up, Del, F7, F10, Home,
# PgDn, Ins, Left...) as TWO characters: a '\x00' or '\xe0' prefix, then a scan code.
# The scan code is an ordinary letter ('H' for Up, 'S' for Del, 'D' for F10, ...), so
# recording it would make Up a jog key.
WIN32_KEY_PREFIXES = ("\x00", "\xe0")


def decode_win32_keys(getwch, kbhit) -> list[str]:
    """Drain the pending Windows console keys into the characters to act on.

    A '\x00' or '\xe0' prefix and the scan-code character after it are both consumed
    and nothing is returned for the pair. Takes the msvcrt functions as arguments so
    it can be tested on any OS."""
    keys: list[str] = []
    while kbhit():
        ch = getwch()
        if ch in WIN32_KEY_PREFIXES:
            getwch()  # the scan code: not a key
            continue
        keys.append(ch)
    return keys


if sys.platform == "win32":
    import msvcrt

    def _pending_keys() -> list[str]:
        return decode_win32_keys(msvcrt.getwch, msvcrt.kbhit)
else:
    def _next_key() -> Optional[str]:
        if not select.select([sys.stdin], [], [], 0)[0]:
            return None
        ch = sys.stdin.buffer.read(1)
        return ch.decode("utf-8", errors="ignore") if ch else None

    def _pending_keys() -> list[str]:
        keys: list[str] = []
        while (ch := _next_key()) is not None:
            keys.append(ch)
        return keys


def _select_board(ch: str) -> bool:
    """Latch the board a select key names. True when the selection changed."""
    global _board_select
    choice = BOARD_SELECT_KEYS.get(ch)
    if choice is None or choice == _board_select:
        return False
    _board_select = choice
    return True


def _reset_board_select() -> None:
    """Back to FRONT: the menu starts every session on the front board."""
    global _board_select
    _board_select = "front"


def _read_keys() -> None:
    """Drain all pending keypresses and refresh _last_seen timestamps."""
    global _quit
    for ch in _pending_keys():
        if ch == "\x1b":
            _quit = True
        elif ch:
            _last_seen[ch.lower()] = time.monotonic()
            if _select_board(ch):
                print(f"Board select: {BOARD_SELECT_NAMES[_board_select]}")


def is_pressed(k: str) -> bool:
    return time.monotonic() - _last_seen.get(k, 0.0) < _HOLD_WINDOW


KEY_DEBOUNCE_S = 0.3  # how long a handled key press is ignored (a held key repeats)


def _debounce(heartbeat=None, seconds: float = KEY_DEBOUNCE_S) -> None:
    """Sleep after a handled key, never longer than the keep-alive heartbeat age limit
    allows, and beat the heartbeat before and after: a wait as long as the age limit
    (the old 0.5 s after key 9) made the keep-alive thread skip a tick and log a false
    "Keep-alive paused" error as a calibration started."""
    if callable(heartbeat):
        heartbeat()
    time.sleep(min(seconds, KEEPALIVE_HEARTBEAT_MAX_AGE_S - 0.2))
    if callable(heartbeat):
        heartbeat()


def _log_jog(jog_cmds):
    active = {k: v for k, v in jog_cmds.items() if v != 0}
    if active:
        parts = "  ".join(f"{k} {v:+d}" for k, v in active.items())
        logger.info("JOG  %s", parts)
    else:
        logger.info("JOG  (hold)")


NEUTRAL_NEEDS_FULL_RUN = (
    "Neutral: no hip or knee has a position yet - run auto-calibrate (9) with the "
    "robot on its stand"
)
# Key 0 during a calibration run started here: refused, as the GUI's Neutral is. A T
# command would abort the run on the firmware and then drive joints the run has out
# (a hip mid-sweep, its knee parked).
NEUTRAL_DURING_CALIBRATION = (
    "Neutral: a calibration run is in progress - wait for it to end, or press ESC to "
    "stop it (ESC sends H and quits the menu), or SPACE to hold (H) without quitting"
)
# HOST-5: ESC is the only stop that moves nothing. A jog key also aborts a run (it
# sends a B frame), but drives that joint at PWM 255 for as long as it is held.
STOP_A_RUN_TEXT = (
    "Press ESC to stop a run: it sends H and quits the menu. (A jog key also aborts "
    "it, but drives that joint at PWM 255, so do not use one to stop a run.)"
)
# Round-3 review F1: a held jog key sends its whole 18-joint frame every pass, and each
# zero pair in it clears that joint's T target and stall window, so a Neutral T sent
# beside it would restart every pass and never reach ERR STALL.
NEUTRAL_REFUSED_WHILE_JOGGING = (
    "Neutral refused while a jog key is held: release the jog key, then press 0 "
    "(a jog frame clears every T target, so a stuck joint would never stop with ERR STALL)"
)
# Round-4 review F4: 9 with a jog key held (or within the hold window after one) sent C
# with the jog still running; a refused C left it running on the keep-alive.
CALIBRATE_REFUSED_WHILE_JOGGING = (
    "Calibrate (9) refused while a jog key is held: release the jog key, then press 9"
)
V_REFUSED_WHILE_LIVE = (
    "V refused: never send it while a joint is live or a calibration runs "
    "(it makes FRONT stop relaying and can trip a follower's watchdog)"
)
NEUTRAL_NEEDS_CURL_ONLY = (
    "Neutral: no hip or knee has a position yet - home them with Calibrate > Curl only "
    "in the GUI (the menu has no Curl only key; 9 is the full run, on the stand only)"
)


def neutral_message(sent: int, skipped: list, states: Optional[dict] = None) -> str:
    """What to tell the person after key 0; empty when every hip and knee was sent.

    ``states`` are the SENS codes. When nothing was sent and every skipped joint only
    needs homing (e or x), the advice is Curl only, never the full run of key 9.
    """
    if sent == 0:
        states = states or {}
        if states and not any(states.get(n) in FULL_CALIBRATION_STATES for n in skipped):
            return NEUTRAL_NEEDS_CURL_ONLY
        return NEUTRAL_NEEDS_FULL_RUN
    if skipped:
        return f"Neutral sent to {sent} joints; no position, skipped: {', '.join(skipped)}"
    return ""


def neutral_decision(mcu, armed: bool, reason: str) -> NeutralDecision:
    """HOST-1, the same decision as the GUI's: after a failed or aborted run or a jog
    that aborted one, Neutral waits until every hall hip is known home (pos finite and
    <= 560/1069). A hip with no position counts as not home; test doubles without
    telemetry therefore block it while armed."""
    return neutral_decision_from_sdk(mcu, armed, reason)


class MenuSession(NamedTuple):
    """What the connect-time check found: the WDOG records, the V reply, and whether the
    SDK could be asked at all (a test double or the STM adapter has no such methods)."""

    status: Dict[str, dict]
    ver_reply: Optional[str]
    checked: bool


WATCHDOG_TRIPPED_HINT = (
    "Watchdog tripped: motors are off and the board is latched. Press SPACE (hold, H) to "
    "re-arm it and re-check the watchdog."
)
HOLD_AND_RECHECK_TEXT = (
    "SPACE sends H (hold, re-arms a tripped board) and re-checks the watchdog without "
    "quitting; K re-checks it; ESC sends H and quits."
)
RECHECK_REFUSED_TEXT = (
    "Re-check refused: a calibration run is in progress or a jog key is held "
    "(C WDOG is for a quiet robot); press SPACE to hold first"
)
# Round 9, item 2: K, V, 0 and 9 after a SPACE whose H did not go out whole.
HOLD_NOT_WHOLE_REFUSED_TEXT = (
    "Refused: the last Hold (H) did not go out whole. Press SPACE again first."
)
VERSION_OVERRIDE_TEXT = (
    "WARNING: --allow-version-mismatch is set: Calibrate and Neutral are NOT blocked "
    "on a version set that is not all the same -REV3"
)


def start_watchdog_keepalive(mcu) -> MenuSession:
    """Once after connecting (no joint live, no run): query the watchdog (three tries),
    read V, and start the SDK keep-alive thread when every board reports its watchdog on.

    Returns what it found. Does nothing for an SDK without these methods (test doubles,
    the STM adapter): ``checked`` is False and nothing is gated.
    """
    query = getattr(mcu, "query_watchdog", None)
    if not callable(query):
        return MenuSession({}, None, False)
    # The menu blocks its own loop here, so the query may beat the heartbeat.
    status = query_watchdog_retrying(lambda: query(beat_heartbeat=True))
    reply = mcu.read_version() if callable(getattr(mcu, "read_version", None)) else None
    if mcu.watchdog_ready():
        # Gated on the menu loop's heartbeat: a hung menu lets the watchdogs
        # stop the motors.
        mcu.start_keepalive(heartbeat_max_age_s=KEEPALIVE_HEARTBEAT_MAX_AGE_S)
    text, _ = watchdog_summary(status, _keepalive_running(mcu))
    print(text)
    print(version_summary(reply)[0])
    return MenuSession(status if isinstance(status, dict) else {}, reply, True)


def _keepalive_running(mcu) -> bool:
    running = getattr(mcu, "keepalive_running", False)
    return running if isinstance(running, bool) else False


def _sensor_states(mcu) -> dict:
    """SENS codes by joint name; empty for firmware or test doubles without them."""
    getter = getattr(mcu, "sensor_states", None)
    states = getter() if callable(getter) else None
    return states if isinstance(states, dict) else {}


class CalibrationWatch:
    """Tracks a calibration started from the menu so the key loop does not break it.

    The loop streams a ``B`` jog frame every 40 ms, and the firmware aborts calibration
    on every ``B`` (also an all-zero one). While a run is active the loop therefore
    sends no jog frames; it resumes when the leader reports the run over
    (``CAL ROBOT DONE|FAIL|ABORTED``, or ``CAL ROBOT ERROR`` before the run's START:
    calibration_run_end; an ERROR after START is a damaged line and the run goes on),
    when no ``CAL`` line answers the start
    command within ``NO_REPLY_S`` (firmware that predates the CAL lines), when the
    board answers ``ERR C refused (line cut short)`` (nothing started), or when the
    person presses a jog key (which then deliberately aborts the run).
    """

    NO_REPLY_S = 10.0

    def __init__(self, mcu, clock=None):
        self._mcu = mcu
        self._clock = clock if clock is not None else time.monotonic
        self.active = False
        self._started_at = 0.0
        self._count_at_start = 0
        self._notices_at_start = 0

    def start(self) -> None:
        self.active = True
        self._started_at = self._clock()
        self._count_at_start = self._mcu.cal_line_count
        count = getattr(self._mcu, "notice_line_count", 0)
        self._notices_at_start = count if isinstance(count, int) and not isinstance(count, bool) else 0

    def stop(self) -> None:
        self.active = False

    def poll(self) -> Optional[str]:
        """Return a message when the run has ended (and mark it inactive), else None."""
        if not self.active:
            return None
        # ``ERR C refused (line cut short)``: nothing started, nothing moved, no CAL line
        # will follow, so the run is over now (no 10 s wait, and the hip check is not
        # armed: the message is an ERR line, which arming_reason ignores).
        if (line := refused_c_line(self._mcu, self._count_at_start, self._notices_at_start)) is not None:
            self.active = False
            return line
        # Every line since start(), not just the newest: the leader prints its
        # end line after sending H, so a still-running follower's
        # "CAL <ROLE> ABORTED H" can arrive right after "CAL ROBOT FAIL ...".
        count = self._mcu.cal_line_count
        new_lines = count - self._count_at_start
        if new_lines > 0:
            end = calibration_run_end(self._mcu.recent_cal_lines(new_lines))
            if end is not None:
                self.active = False
                return end
        if (
            count == self._count_at_start
            and self._clock() - self._started_at > self.NO_REPLY_S
        ):
            self.active = False
            return f"no CAL reply within {self.NO_REPLY_S:.0f} s; resuming jog control"
        return None


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        print(f"krabby-firmware: {message}\n", file=sys.stderr)
        self.print_help(sys.stderr)
        sys.exit(2)


def main():
    # A QuickEdit selection in a Windows console blocks every write to it, the SDK's log
    # lines included (round 6, item 9). A no-op off win32 and without a console.
    disable_console_quick_edit()
    parser = _Parser(
        prog="krabby-firmware",
        description="Krabby firmware tools. With no subcommand, launches the interactive MCU key-control menu.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging (interactive menu only)")
    parser.add_argument(
        "--legs",
        default=None,
        metavar="LEGS",
        help=(
            "Legs key 9 calibrates (interactive menu only): a comma list of "
            f"{','.join(LEG_NAMES)}, e.g. FL,RR. Default: all six."
        ),
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help=(
            "Let keys 9 (calibrate) and 0 (Neutral) run although the three boards do not "
            "all report the same version and -REV3 (a Rev 2 hex, a build older than fw3, a "
            "mixed set, or the same version tag on different commits). Without it they are "
            "refused. Interactive menu only."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("help", help="Show this help message and exit.")
    subparsers.add_parser("install", help="Set up host udev rules and serial permissions.")
    show_p = subparsers.add_parser(
        "show",
        help="List attached boards and firmware versions; `show <branch>` lists that branch's builds.",
    )
    show_p.add_argument(
        "branch", nargs="?", default=None, metavar="BRANCH",
        help="Optional branch (e.g. release/0.2.9) — list all its builds newest-first, paged.",
    )
    update_p = subparsers.add_parser("update", help="Flash firmware from S3 channel to board(s).")
    update_p.add_argument("channel", nargs="?", default=None, metavar="CHANNEL")
    update_p.add_argument("port", nargs="?", default=None, metavar="PORT")

    args = parser.parse_args()

    if args.command == "help":
        parser.print_help()
        return

    if args.command == "install":
        from firmware.install import run_install
        run_install()
        return

    if args.command == "show":
        from firmware.cli import cmd_show
        cmd_show(args.branch)
        return

    if args.command == "update":
        from firmware.cli import cmd_update
        cmd_update(args.channel, args.port)
        return

    if args.debug:
        logger.setLevel(logging.DEBUG)
    try:
        cal_legs = normalize_calibration_legs(args.legs)  # None = every leg
    except ValueError as exc:
        parser.error(str(exc))

    mcu = KrabbyMCUSDK()
    if not mcu.connect():
        return

    _reset_board_select()
    posix = sys.platform != "win32"
    if posix:
        import tty
        import termios
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)

    try:
        if posix:
            tty.setcbreak(fd)

        print("\n=== Krabby MCU — Direct key control (18 joints) ===")
        print("Extend: Q W E R T Y  |  Retract: A S D F G H")
        print("Board select (stays until you press another): 1 LEFT  |  2 RIGHT  |  3 FRONT (start-up default)  |  4 all 18")
        print("0: Neutral (0.5)  |  9: Auto-calibrate  |  V: firmware version  |  K: re-check watchdog")
        print("SPACE: Hold (H) and re-check the watchdog  |  ESC: Hold (H) and quit")
        session = start_watchdog_keepalive(mcu)
        wdog_status = dict(session.status)
        ver_reply, ver_checked = session.ver_reply, session.checked
        version_override = bool(args.allow_version_mismatch)
        if version_override:
            print(VERSION_OVERRIDE_TEXT)
        print(HOLD_AND_RECHECK_TEXT)
        print("Calibrate (9), Neutral (0) and jogs are refused while a board reports its watchdog on and")
        print("the keep-alive is not running, or while a board is stopped (press SPACE); 9 and 0 are")
        print("also refused unless all three boards report the same version and -REV3.")
        print("Never press 9 unless the robot is on its stand (a stray C curls a loaded knee).")
        print("0 (Neutral) sends every hip to about 534 counts and every knee to mid-stroke; on a")
        print("solid stand keep hip targets at or below 560 counts until a stand envelope is decided.")
        print("0 moves only hips and knees that have a position (never yaw); it names the")
        print("ones it skips. Encoder joints must be homed after every power-up with")
        print("Calibrate > Curl only in the GUI (this menu has no Curl only key), then use")
        print("Neutral there: reopening the port can reset FRONT and lose its homes.")
        print("9 is the FULL calibration: it curls the whole robot (per leg: knee, hip, knee")
        print("again), then sweeps one joint at a time (yaw is not moved) and saves the")
        print("limits. Each leg: knee curl, hip curl, knee curl, knee uncurl (its travel checked),")
        print("knee park 521 counts in from its switch (264 out on the front-left leg),")
        print("hip sweep to 840 with the knee parked, hip back to its curl switch, knee curl.")
        print("The hip's extend limit (1069) is derived, not switch-verified. Flash all three")
        print("boards together with the same firmware. It runs at PWM 128 (range 110-150).")
        print("9 calibrates every leg; start the menu with --legs FL,RR to calibrate only")
        print("those legs (the others never move and keep their saved limits).")
        print("A drive into a limit switch ends only with the switch-open current signature;")
        print("a stall without it is reported as stuck mid-stroke.")
        print("Before 9, jog every hip to its curl end (retract until its switch stops it) and")
        print("every knee to its curl end. After any reset or port reopen, do this again for")
        print("any hip that may be out.")
        print("Run 9 only with the robot on its stand; a hip or knee resting fully curled is")
        print("nudged out a little and straight back first. " + STOP_A_RUN_TEXT)
        print("After a failed or aborted run, 0 (Neutral) is refused until every hip is home.")
        print()

        prev_jog = {}
        front_note = False  # the FRONT-silent note was printed (once per silent spell)
        knee_note = None  # the last knee-guard note printed (round 6, item 8)
        # Round 4 (S3-1): a Neutral T went out and no whole jog frame or H has cleared it
        # since. Its 12 targets stay live after 0 is released until such a frame goes.
        neutral_live = False
        neutral_note = None  # last "0" message, so holding the key does not repeat it
        cal_watch = CalibrationWatch(mcu)
        hip_check_armed = False  # HOST-1: set by a failed/aborted run or a jog abort
        hip_check_reason = ""
        refusal_note = None  # last gate refusal printed, so a held key prints it once
        calibrate_note = None  # the 9-while-jogging refusal, printed once per press of 9
        notice_seen = getattr(mcu, "notice_line_count", 0)
        notice_seen = notice_seen if isinstance(notice_seen, int) else 0
        trip_hinted = False
        # Round 9, item 2 (a host decision): an H is owed. A SPACE whose H answered False
        # sets it; a later SPACE whose H went out whole (True, or None from the STM
        # adapter) clears it. While it is set, K, V, 0 and 9 are refused and their pass
        # sends only what an idle pass sends: stopping comes first, and nothing but a stop
        # goes out while the H is lost. Jog keys and ESC are unchanged.
        h_owed = False
        h_owed_note_key = None  # the refused key whose note was printed, once per press

        def send_jog_frame(only_if_needed: bool = False, stop_neutral: bool = False) -> None:
            """Send the jog frame for the keys held right now (zeros for released keys).

            Every pass of the loop ends in one of these, including the passes that
            handle K, V, 0 or 9 and ``continue``: a jog key released while one of those
            is held must stop its joint, not leave the last nonzero frame running.
            Never called while a calibration run is active (any B aborts it). While an H
            is owed (round 9, item 2), a refused K, V, 0 or 9 calls it with no arguments,
            as an idle pass does.

            ``only_if_needed`` is what those ``continue`` branches pass: they send a
            frame only when it changes something, because a B pair runs manualDrive(0)
            on every joint it names, which clears that joint's T target and its stall
            window. An idle zero frame before each Neutral T (every ~0.3 s while 0 is
            held) restarted the 1 s stall window each time, so a blocked joint was
            pulsed with no ERR STALL. With a jog key held, the whole frame goes (a held
            key keeps its frame); with a key just released, only the joints the last
            frame drove get a zero; with nothing held and nothing to stop, nothing goes.

            ``stop_neutral`` (the V, K and 9 branches, and a refused 0): when Neutral's
            targets are still live, the whole zero frame goes first, so Neutral stops
            before a V or a C WDOG goes out (round 4, S3-1). The accepted 0 branch never
            passes it: Neutral goes on while 0 is held, and a zero frame before each of
            its T lines would restart the stall window (round 3, A1).
            """
            nonlocal prev_jog, refusal_note, neutral_live, front_note, knee_note
            if front_silent(mcu):
                # Round 6, item 3: while FRONT's telemetry is stale nothing automatic goes
                # out (any byte restarts a reset FRONT's 9 s bootloader wait). SPACE and
                # ESC still send H.
                # Round 7, item 6: silence is on the host's receive side; FRONT may still
                # hear the host, so the last frame (a released key's, or Neutral's 12 T
                # targets) would stay in force. One whole zero frame goes when a joint is
                # still driven: prev_jog has a nonzero entry, or Neutral is live and this
                # is not the accepted 0's call (its zero frame would restart the stall
                # window each pass, round 3 A1). The trigger is that state, not the first
                # silent pass: a Neutral re-sent during silence stops on the first pass
                # after 0 is released. On the frozen firmware a zero B frame clears the T
                # targets (manualDrive(0) drops hasTarget).
                accepted_zero = only_if_needed and not stop_neutral
                if any(prev_jog.values()) or (neutral_live and not accepted_zero):
                    zero_frame = {name: 0 for name in JOINTS_FRONT + JOINTS_LEFT + JOINTS_RIGHT}
                    _log_jog(zero_frame)
                    mcu.send_commands_jog(zero_frame)
                    prev_jog = zero_frame.copy()
                    neutral_live = False
                if not front_note:
                    print(FRONT_SILENT_TEXT)
                front_note = True
                return
            front_note = False
            # The latched board select (keys 1 2 3 4), never a held key. Every frame
            # names all 18 joints, so the first frame after a change zeroes the joints
            # of the board just left.
            drive_front = _board_select in ("front", "all")
            drive_left = _board_select in ("left", "all")
            drive_right = _board_select in ("right", "all")
            jog_cmds = {}
            for i in range(6):
                if is_pressed(EXTEND_KEYS[i]):
                    pwm = JOG_PWM
                elif is_pressed(RETRACT_KEYS[i]):
                    pwm = -JOG_PWM
                else:
                    pwm = 0
                jog_cmds[JOINTS_FRONT[i]] = pwm if drive_front else 0
                jog_cmds[JOINTS_LEFT[i]] = pwm if drive_left else 0
                jog_cmds[JOINTS_RIGHT[i]] = pwm if drive_right else 0

            if any(jog_cmds.values()):
                gate = jog_gate(
                    JOG_PWM,
                    status=wdog_status,
                    keepalive_running=_keepalive_running(mcu),
                )
                if not gate.allowed:
                    # Nothing nonzero reaches the boards: a jog now would run 0.75 s and
                    # latch FRONT. Zero frames are always accepted.
                    if gate.message != refusal_note:
                        print(gate.message)
                    refusal_note = gate.message
                    jog_cmds = {name: 0 for name in jog_cmds}
                else:
                    refusal_note = None
                # Round 6, item 8: no knee uncurl while its leg's hip reads past 560 (on
                # FRONT key "a" is FLKL retract, an uncurl); a curl jog passes.
                joints = getattr(mcu, "joints", {})
                sens_states = _sensor_states(mcu)  # a pot hip is not judged as a hall hip
                for name, pwm in list(jog_cmds.items()):
                    note = knee_guard_from_joints(name, joints, pwm, states=sens_states) if pwm else None
                    if note:
                        jog_cmds[name] = 0
                        if note != knee_note:
                            print(note)
                        knee_note = note

            if only_if_needed and not any(jog_cmds.values()) and not (stop_neutral and neutral_live):
                stop = {name: 0 for name, pwm in prev_jog.items() if pwm}
                if not stop:
                    return  # no key held and nothing running: a frame would clear targets
                if jog_cmds != prev_jog:
                    _log_jog(jog_cmds)
                    prev_jog = jog_cmds.copy()
                mcu.send_commands_jog(stop)  # zero only the joints the last frame drove
                return

            if jog_cmds != prev_jog:
                _log_jog(jog_cmds)
                prev_jog = jog_cmds.copy()

            mcu.send_commands_jog(jog_cmds)
            neutral_live = False  # a whole frame clears every joint's T target

        heartbeat = getattr(mcu, "keepalive_heartbeat", None)

        def refuse_while_h_owed(key: str) -> None:
            """K, V, 0 or 9 while an H is owed (round 9, item 2): the note once per press
            of ``key``, then what an idle pass sends, and the debounce."""
            nonlocal h_owed_note_key
            if h_owed_note_key != key:
                print(HOLD_NOT_WHOLE_REFUSED_TEXT)
            h_owed_note_key = key
            send_jog_frame()  # an idle pass's frame: no C WDOG, V, T or C goes out
            _debounce(heartbeat)

        while True:
            if callable(heartbeat):
                heartbeat()  # the keep-alive feeds only while this loop runs
            _read_keys()
            if h_owed_note_key is not None and not is_pressed(h_owed_note_key):
                h_owed_note_key = None  # released: its next press prints the note again

            if _quit:
                # ESC always sends H: it stops a run, re-arms a tripped board and leaves
                # every joint held, whether or not a run is active.
                logger.info("ESC — hold (H) and quit")
                if front_silent(mcu):
                    print(HOLD_WHILE_FRONT_SILENT_NOTE)
                mcu.send_command_joints_hold()
                break

            # A trip or a latched refusal: the gates below see the board as stopped.
            lines, notice_seen = new_notice_lines(mcu, notice_seen)
            if lines and wdog_status:
                wdog_status = apply_watchdog_notices(wdog_status, lines)
                if not trip_hinted and any(l.startswith("ERR WDOG") for l in lines):
                    print(WATCHDOG_TRIPPED_HINT)
                    trip_hinted = True

            if is_pressed(HOLD_KEY) or is_pressed(RECHECK_KEY):
                holding = is_pressed(HOLD_KEY)
                if holding:
                    # Hold (H): stops everything, re-arms a tripped board, ends a run. Never
                    # refused, even while FRONT is silent (round 6, item 3).
                    if front_silent(mcu):
                        print(HOLD_WHILE_FRONT_SILENT_NOTE)
                    whole = mcu.send_command_joints_hold()
                    cal_watch.stop()
                    hip_check_armed, hip_check_reason = True, ARM_HOLD_ALL
                    if whole is False:
                        h_owed = True
                        # Round 8, item 1: the H did not go out whole (a short write). It may
                        # not have reached the boards (a short write can still deliver the H
                        # byte), so the menu treats it as lost: prev_jog and neutral_live
                        # stay, and this pass sends nothing more (no C WDOG behind a live
                        # joint, S3-1). Round 9, item 2: until a later SPACE's H goes out
                        # whole, K, V, 0 and 9 are refused and their pass sends what an idle
                        # pass sends. With fresh frames and no jog key held that is the whole
                        # zero frame: it stops a jogged joint and Neutral, and aborts a run
                        # (the watch is stopped above). While FRONT is silent it is the one
                        # zero frame for a jogged joint or a live Neutral, and nothing for a
                        # run. The SDK also answers a run's next progress line with its own
                        # H. None (an STM adapter) counts as whole.
                        print("Hold (H) did not go out whole. Press SPACE again.")
                        _debounce(heartbeat)
                        continue
                    h_owed = False
                    prev_jog = {}
                    neutral_live = False  # H clears every target
                elif h_owed:
                    refuse_while_h_owed(RECHECK_KEY)
                    continue
                elif cal_watch.active or any(is_pressed(k) for k in EXTEND_KEYS + RETRACT_KEYS):
                    if refusal_note != RECHECK_REFUSED_TEXT:
                        print(RECHECK_REFUSED_TEXT)
                    refusal_note = RECHECK_REFUSED_TEXT
                    if not cal_watch.active:
                        send_jog_frame(only_if_needed=True)  # a held jog key keeps its frame
                    _debounce(heartbeat)
                    continue
                if not holding and not cal_watch.active:
                    # K: a jog key released meanwhile stops its joint, and a live Neutral stops
                    send_jog_frame(only_if_needed=True, stop_neutral=True)
                if front_silent(mcu):
                    # Round 6, item 3: no C WDOG while FRONT is silent.
                    print(FRONT_SILENT_TEXT)
                elif callable(getattr(mcu, "query_watchdog", None)):
                    wdog_status = recheck_watchdog(mcu, beat_heartbeat=True)
                    print(watchdog_summary(wdog_status, _keepalive_running(mcu))[0])
                    trip_hinted = False
                refusal_note = None
                _debounce(heartbeat)
                continue
            if is_pressed("0"):
                if h_owed:
                    refuse_while_h_owed("0")
                    continue
                if cal_watch.active and (message := cal_watch.poll()) is not None:
                    logger.info("CAL  run over: %s", message)
                    if cut_short_command(message) == "C":
                        print(C_REFUSED_NOTE)
                    if reason := arming_reason(message):
                        hip_check_armed, hip_check_reason = True, reason
                if cal_watch.active:
                    # Refused (once per press) until the run's end line, a jog key or ESC.
                    if neutral_note != NEUTRAL_DURING_CALIBRATION:
                        print(NEUTRAL_DURING_CALIBRATION)
                    neutral_note = NEUTRAL_DURING_CALIBRATION
                    _debounce(heartbeat)
                    continue
                if any(is_pressed(k) for k in EXTEND_KEYS + RETRACT_KEYS):
                    # Refused (once per press), as K and V are: the jog keeps its frame.
                    if neutral_note != NEUTRAL_REFUSED_WHILE_JOGGING:
                        print(NEUTRAL_REFUSED_WHILE_JOGGING)
                    neutral_note = NEUTRAL_REFUSED_WHILE_JOGGING
                    send_jog_frame(only_if_needed=True)  # the held jog key keeps its frame
                    _debounce(heartbeat)
                    continue
                gate = neutral_gate(
                    mcu,
                    armed=hip_check_armed,
                    arm_reason=hip_check_reason,
                    status=wdog_status,
                    keepalive_running=_keepalive_running(mcu),
                    ver_reply=ver_reply,
                    ver_checked=ver_checked,
                    version_override=version_override,
                )
                if not gate.allowed:
                    if gate.message != neutral_note:
                        print(gate.message)
                    neutral_note = gate.message
                    send_jog_frame(only_if_needed=True, stop_neutral=True)
                    _debounce(heartbeat)
                    continue
                hip_check_armed = False  # every hall hip is home: the check is satisfied
                send_jog_frame(only_if_needed=True)  # a released jog key stops; with none, the T goes alone
                targets, skipped = mcu.neutral_targets(0.5)
                if targets:
                    mcu.send_command_joints(targets)
                    neutral_live = True
                note = neutral_message(len(targets), skipped, _sensor_states(mcu))
                if note and note != neutral_note:
                    print(note)
                neutral_note = note
                _debounce(heartbeat)
                continue
            neutral_note = None
            if is_pressed("9") and not cal_watch.active:
                if h_owed:
                    refuse_while_h_owed("9")
                    continue
                if any(is_pressed(k) for k in EXTEND_KEYS + RETRACT_KEYS):
                    # Refused (once per press), as V, K and 0 are: the jog keeps its frame.
                    if calibrate_note != CALIBRATE_REFUSED_WHILE_JOGGING:
                        print(CALIBRATE_REFUSED_WHILE_JOGGING)
                    calibrate_note = CALIBRATE_REFUSED_WHILE_JOGGING
                    send_jog_frame(only_if_needed=True)  # the held jog key keeps its frame
                    _debounce(heartbeat)
                    continue
                gate = calibrate_gate(
                    status=wdog_status,
                    keepalive_running=_keepalive_running(mcu),
                    ver_reply=ver_reply,
                    ver_checked=ver_checked,
                    version_override=version_override,
                )
                if not gate.allowed:
                    if gate.message != refusal_note:
                        print(gate.message)
                    refusal_note = gate.message
                    send_jog_frame(only_if_needed=True, stop_neutral=True)
                    _debounce(heartbeat)
                    continue
                refusal_note = None
                # A jog key released just before 9 stops its joints, and a live Neutral
                # stops, before the C goes out (nothing is sent when nothing runs).
                send_jog_frame(only_if_needed=True, stop_neutral=True)
                print("WARNING: This moves the hips and knees to find their limits, one")
                print("joint at a time (curl first, then a sweep; yaw is not moved).")
                print("Run it with the robot on its stand. A hip or knee resting fully curled")
                print("is nudged out a little and straight back so its sensor can be checked")
                print("(at most 24 hall counts for a hip, 12 for a knee; a curled knee then")
                print("springs out a little more, to about 20). A joint that still")
                print("shows no movement stops the run, and the run names it.")
                print("Hips sweep out 840 counts and back with the knee parked. If it stops")
                print("with 'no SENS', flash all three boards with the same firmware, or wait")
                print("a few seconds after connecting and press 9 again. If a knee stops with")
                print("'curled back only', press 9 again (do not re-curl it first).")
                print(STOP_A_RUN_TEXT)
                if cal_legs is not None:
                    print("Legs: " + ",".join(cal_legs) + " (the other legs never move).")
                cal_watch.start()  # before sending, so an instant reply is counted
                sent = (
                    mcu.send_command_calibrate()
                    if cal_legs is None
                    else mcu.send_command_calibrate(legs=cal_legs)
                )
                if sent is None:
                    cal_watch.stop()
                # 0.3 s with the heartbeat beaten around it: a 0.5 s wait equalled the
                # heartbeat age limit and could log a false "Keep-alive paused" error.
                _debounce(heartbeat)
                continue
            calibrate_note = None
            if is_pressed("v"):
                if h_owed:
                    refuse_while_h_owed("v")
                    continue
                if cal_watch.active or any(is_pressed(k) for k in EXTEND_KEYS + RETRACT_KEYS):
                    print(V_REFUSED_WHILE_LIVE)
                    if not cal_watch.active:
                        send_jog_frame(only_if_needed=True)  # a held jog key keeps its frame
                    _debounce(heartbeat)
                    continue
                # zeros if a jog ran or Neutral is live: V never goes behind a live joint
                send_jog_frame(only_if_needed=True, stop_neutral=True)
                reply = mcu.read_version()
                if boards := (parse_ver_reply(reply) if reply else None):
                    for i, (v, b, c) in enumerate(boards):
                        role = _BOARD_ROLES[i] if i < len(_BOARD_ROLES) else f"board{i}"
                        if v != "-":
                            logger.info("VER  %s  %s  %s  %s", role, v, b, c)
                    print(version_summary(reply)[0])
                else:
                    logger.warning("VER  no response from MCU")
                _debounce(heartbeat)
                continue

            if cal_watch.active:
                if any(is_pressed(k) for k in EXTEND_KEYS + RETRACT_KEYS):
                    # The jog frame sent below aborts the run on the firmware.
                    cal_watch.stop()
                    hip_check_armed, hip_check_reason = True, ARM_JOG_ABORT
                    logger.warning("CAL  jog key pressed: calibration aborted")
                else:
                    # No jog frames while it runs: any B would abort calibration.
                    if (message := cal_watch.poll()) is not None:
                        logger.info("CAL  run over: %s", message)
                        if cut_short_command(message) == "C":
                            print(C_REFUSED_NOTE)
                        if reason := arming_reason(message):
                            hip_check_armed, hip_check_reason = True, reason
                    time.sleep(0.04)
                    continue

            send_jog_frame()

            time.sleep(0.04)  # ~25 Hz

    except KeyboardInterrupt:
        mcu.send_command_joints_hold()
    finally:
        if posix:
            termios.tcflush(fd, termios.TCIFLUSH)
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        mcu.close()


if __name__ == "__main__":
    main()
