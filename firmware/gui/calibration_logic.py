"""Decisions of the Calibrate dialog, the CAL log, the watchdog readout and the Neutral
interlock, with no tkinter import, so tests (and the keyboard menu) can use them.

``firmware/gui/app.py`` and ``firmware/__main__.py`` call these; they hold no state of
their own except the plain data they return.

HOST-1 (the Neutral interlock)
    After a failed or aborted calibration run, after Hold All, or after a jog that
    aborted a run, a hip may still be out past 560 edges (T 0.524 of its 1069-edge
    range). Neutral would then drive its knee to mid-stroke with the hip still out, outside
    the table-safe envelope. ``decide_neutral`` refuses Neutral until every hall hip
    is known home: telemetry ``pos`` finite and <= 560/1069. A hip with no position
    (nan: its home was lost) counts as NOT home. Hold All is not a way out of the
    refusal: jog each named hip to its curl end.

Motion gates (B1, B4, U03)
    ``calibrate_gate``, ``neutral_gate`` and ``jog_gate`` hold every reason the GUI or
    the keyboard menu refuses to send a command, in one place and with no tkinter:
    the connect-time check is still running, a calibration run is in progress, a board
    reports its watchdog on while the keep-alive is not running (or a board is stopped),
    a hip may still be out (HOST-1, Neutral only), and the three boards do not all report
    the same version and ``-REV3`` (an explicit override is allowed). The call sites
    only act on the ``Gate`` they return.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from firmware.krabby_mcu import (
    CAL_HIP_STROKE_EDGES,
    EXPECTED_PIN_REVISION,
    FRONT_SILENT_TEXT,
    HIP_STAND_LIMIT_EDGES,
    HIP_STAND_LIMIT_FRACTION,
    JOINT_CURL_PWM_SIGN,
    JOINT_GROUP_NAMES,
    KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    LEG_NAMES,
    WATCHDOG_QUERY_TRIES,
    WATCHDOG_ROLES,
    build_calibrate_command,
    cal_line_state,
    cal_robot_finished,
    cut_short_command,
    parse_calibration_pwm,
    parse_ver_reply,
    pin_revision,
    query_watchdog_retrying,
    wdog_notice_role,
)

# --- Calibrate dialog: leg boxes and the command ----------------------------------

NO_LEGS_MESSAGE = "tick at least one leg to calibrate"


class NoLegsSelected(ValueError):
    """No leg box is ticked: a calibration of nothing is never started."""


class CalibrationChoice(NamedTuple):
    """What the Calibrate dialog returns: speed, pass(es) and legs."""

    pwm: int
    passes: Optional[str]  # "SEEK" for curl only; None for the full SEEK + SWEEP run
    legs: Optional[Tuple[str, ...]] = None  # None = every leg (no LEGS token on the wire)


def legs_from_checks(checks: Mapping[str, bool]) -> Optional[Tuple[str, ...]]:
    """Ticked legs in FL,FR,RL,ML,RR,MR order; None when all six are ticked.

    A leg missing from ``checks`` counts as unticked. Raises NoLegsSelected when none
    is ticked.
    """
    ticked = tuple(leg for leg in LEG_NAMES if checks.get(leg))
    if not ticked:
        raise NoLegsSelected(NO_LEGS_MESSAGE)
    return None if len(ticked) == len(LEG_NAMES) else ticked


def choice_from_dialog(
    speed_text: str, curl_only: bool, checks: Mapping[str, bool]
) -> CalibrationChoice:
    """The dialog's Start press: parse the speed, apply Curl only, read the leg boxes.

    Raises ValueError (NoLegsSelected for no leg) with the text the dialog shows.
    """
    pwm = parse_calibration_pwm(speed_text)
    legs = legs_from_checks(checks)
    return CalibrationChoice(pwm, "SEEK" if curl_only else None, legs)


def choice_command(choice: CalibrationChoice) -> str:
    """Wire text the firmware receives for ``choice`` (``C``, ``C SEEK 128``, ``C FL,RR 150``...)."""
    return build_calibrate_command(choice.pwm, choice.passes, choice.legs)


def choice_summary(choice: CalibrationChoice) -> str:
    """One line for the CAL log naming what was started."""
    legs = ",".join(choice.legs) if choice.legs else "all legs"
    passes = "curl only (SEEK)" if choice.passes == "SEEK" else "SEEK + SWEEP"
    return f"started: {choice_command(choice)}  ({passes}, {legs}, PWM {choice.pwm})"


# --- CAL log: which lines, how highlighted ----------------------------------------


def is_cal_line(line: Optional[str]) -> bool:
    return bool(line) and line.startswith("CAL ")


def filter_cal_log(lines: Iterable[str]) -> List[str]:
    """Only the ``CAL ...`` lines, in order (anything else in the feed is dropped)."""
    return [line for line in lines if is_cal_line(line)]


def cal_log_class(line: Optional[str]) -> str:
    """Highlight class of a CAL line: "fail", "warn", "done" or "" (plain).

    FAIL, ABORTED, ERROR and BUSY are "fail"; a ``WARN`` event (travel outside the quiet
    band, a joint left out or nudged out, a home that moved) is "warn"; the robot's
    DONE is "done". KNEE, PARK, END, MOVE, HOME and every other progress line is plain.
    """
    if not line:
        return ""
    words = line.split()
    event = words[2] if len(words) > 2 else ""
    if cal_line_state(line) == "fail":
        return "fail"
    if event == "WARN":
        return "warn"
    if cal_line_state(line) == "done":
        return "done"
    return ""


class LeftOut(NamedTuple):
    """A joint a run left off its curl end (``CAL <ROLE> WARN <j> left out at <x> ...``)."""

    role: str
    joint: str
    kind: str  # "left out" or "nudged out"
    edges: Optional[int]  # the position in edges for "left out"; None for "nudged out"


def parse_left_out(line: Optional[str]) -> Optional[LeftOut]:
    """Parse ``CAL <ROLE> WARN <j> left out at <x> edges: ...`` and
    ``CAL <ROLE> WARN <j> nudged out, not driven back: ...``; None for any other line."""
    if not line:
        return None
    words = line.split()
    if len(words) < 6 or words[0] != "CAL" or words[2] != "WARN":
        return None
    role, joint = words[1], words[3]
    if words[4:6] == ["left", "out"]:
        edges: Optional[int] = None
        if len(words) > 7 and words[6] == "at":
            try:
                edges = int(float(words[7]))
            except ValueError:
                edges = None
        return LeftOut(role, joint, "left out", edges)
    if words[4] == "nudged" and words[5].rstrip(",") == "out":
        return LeftOut(role, joint, "nudged out", None)
    return None


def left_out_joints(lines: Iterable[str]) -> Dict[str, LeftOut]:
    """The joints named by the run's left-out WARN lines (the latest line per joint)."""
    found: Dict[str, LeftOut] = {}
    for line in lines:
        item = parse_left_out(line)
        if item is not None:
            found[item.joint] = item
    return found


def left_out_text(items: Iterable[LeftOut]) -> str:
    parts = []
    for item in items:
        if item.edges is not None:
            parts.append(f"{item.joint} at {item.edges} edges")
        else:
            parts.append(f"{item.joint} {item.kind}")
    return ", ".join(parts)


# --- HOST-1: the Neutral interlock -------------------------------------------------

HIP_NAMES: Tuple[str, ...] = tuple(
    name for _, names in JOINT_GROUP_NAMES for name in names if name.endswith("HL")
)
HIP_RANGE_EDGES = CAL_HIP_STROKE_EDGES  # 1069

ARM_RUN_FAILED = "a failed calibration run"
ARM_RUN_ABORTED = "an aborted calibration run"
ARM_HOLD_ALL = "Hold All"
ARM_JOG_ABORT = "a jog that aborted a calibration run"


def arming_reason(line: Optional[str]) -> Optional[str]:
    """The reason to arm the interlock for a robot end line, else None.

    ``CAL ROBOT FAIL ...`` and ``CAL ROBOT ABORTED ...`` arm it (a hip may be left out).
    DONE, BUSY and ERROR do not: ERROR is a refusal before anything moved.
    """
    if not cal_robot_finished(line):
        return None
    event = line.split()[2]
    if event == "FAIL":
        return ARM_RUN_FAILED
    if event == "ABORTED":
        return ARM_RUN_ABORTED
    return None


def hip_is_home(pos: Optional[float]) -> bool:
    """True when ``pos`` (T fraction) is finite and at most 560/1069 (about 0.524)."""
    if pos is None:
        return False
    try:
        value = float(pos)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value <= HIP_STAND_LIMIT_FRACTION


def hip_positions(joints: object) -> Dict[str, Optional[float]]:
    """Each hip's telemetry ``pos`` from an SDK's ``joints`` dict; None when unknown."""
    result: Dict[str, Optional[float]] = {}
    getter = getattr(joints, "get", None)
    for name in HIP_NAMES:
        pos: Optional[float] = None
        if callable(getter):
            try:
                jt = getter(name)
                pos = float(jt.pos) if jt is not None else None
            except (TypeError, ValueError, AttributeError):
                pos = None
        if pos is not None and not math.isfinite(pos):
            pos = None
        result[name] = pos
    return result


class HipStatus(NamedTuple):
    name: str
    pos: Optional[float]  # T fraction, None = no position
    home: bool

    @property
    def edges(self) -> Optional[int]:
        return None if self.pos is None else round(self.pos * HIP_RANGE_EDGES)


def hip_report(
    positions: Mapping[str, Optional[float]],
    states: Optional[Mapping[str, str]] = None,
) -> List[HipStatus]:
    """Every hall hip with its home verdict. A pot hip (SENS state P) is not checked."""
    states = states or {}
    report = []
    for name in HIP_NAMES:
        if states.get(name) == "P":
            continue
        pos = positions.get(name)
        report.append(HipStatus(name, pos, hip_is_home(pos)))
    return report


# --- Round 6, item 8 (F9): a host guard on knees while a hip is out ---------------------
# The firmware's HOST-1 mark is set only by a failed or aborted C, so a hip that was merely
# jogged past 560 is never marked and its knee is not refused. The hosts refuse a knee T or
# a knee UNCURL jog (the firmware's own HOST-1 refuses uncurl only) while that leg's hall
# hip reads past HIP_STAND_LIMIT_EDGES, compared in edges as HipStatus.edges does (T 0.524
# is 560 edges, inside). A curl jog passes, and a hip with no position does not block.


def hip_edges(pos: Optional[float]) -> Optional[int]:
    """round(pos x 1069), or None for no position (None, NaN, not a number)."""
    if pos is None:
        return None
    try:
        value = float(pos)
    except (TypeError, ValueError):
        return None
    return round(value * HIP_RANGE_EDGES) if math.isfinite(value) else None


def is_knee_uncurl_jog(joint: str, pwm: int) -> bool:
    """A nonzero knee jog whose sign is opposite to the knee's curl sign."""
    name = str(joint).strip().upper()
    if not name.endswith("KL") or not pwm:
        return False
    return (pwm > 0) != (JOINT_CURL_PWM_SIGN["KL"] > 0)


def knee_guard_note(joint: str, hip_pos: Optional[float], pwm: Optional[int] = None) -> Optional[str]:
    """The refusal note for a knee ``T`` (``pwm`` None) or a knee uncurl jog while its
    leg's hip reads past 560 edges; None when it may go (not a knee, a curl jog or a 0,
    the hip home or with no position)."""
    name = str(joint).strip().upper()
    if not name.endswith("KL"):
        return None
    if pwm is not None and not is_knee_uncurl_jog(name, pwm):
        return None
    edges = hip_edges(hip_pos)
    if edges is None or edges <= HIP_STAND_LIMIT_EDGES:
        return None
    hip = name[:2] + "HL"
    what = "T" if pwm is None else "uncurl jog"
    return (
        f"{name} {what} refused: its hip {hip} reads {edges} counts, past "
        f"{HIP_STAND_LIMIT_EDGES}. Jog {hip} to its curl end first (a knee curl jog still works)."
    )


def knee_guard_from_joints(
    joint: str,
    joints: object,
    pwm: Optional[int] = None,
    states: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """knee_guard_note with the leg's hip position read from an SDK's ``joints`` dict.

    ``states`` is the SENS state by joint name (``sensor_states()``): a hip whose state is
    ``P`` (a pot hip, which has no Hall edge count) is skipped, as hip_report skips it
    (round 7, item 2, M-3)."""
    name = str(joint).strip().upper()
    if not name.endswith("KL"):
        return None
    hip = name[:2] + "HL"
    if states and states.get(hip) == "P":
        return None
    return knee_guard_note(name, hip_positions(joints).get(hip), pwm)


def knee_guard_from_targets(
    targets: Iterable[Tuple[str, float]],
    states: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Refusal notes for a list of ``(joint, T value)`` targets, judged before any is sent
    (round 7, item 2): a knee target is refused when the LAST hip target of the same leg
    before it in the list is past 560 edges (``round(v x 1069)``, as the guard compares:
    0.524 passes, 0.525 does not). A hip target further back is not looked at, and a pot
    hip (SENS state ``P``) is skipped. A knee with no earlier hip target is the live
    guard's business."""
    last_hip: Dict[str, float] = {}
    notes: List[str] = []
    for joint, value in targets:
        name = str(joint).strip().upper()
        if name.endswith("HL"):
            last_hip[name] = value
        elif name.endswith("KL"):
            hip = name[:2] + "HL"
            if hip not in last_hip or (states and states.get(hip) == "P"):
                continue
            note = knee_guard_note(name, last_hip[hip])
            if note:
                notes.append(note + f" (the list's earlier target {hip}={last_hip[hip]:g} puts it there)")
    return notes


class NeutralDecision(NamedTuple):
    allowed: bool
    message: str  # empty when allowed
    blocking: Tuple[str, ...]  # hips that are not home


def neutral_refusal_message(
    blocking: Sequence[HipStatus],
    left_out: Iterable[LeftOut] = (),
    reason: str = "",
) -> str:
    """The refusal text. It never offers Hold All as the way to get Neutral."""
    where = ", ".join(
        f"{h.name} no position" if h.pos is None else f"{h.name} at {h.edges} counts"
        for h in blocking
    )
    after = f" after {reason}" if reason else ""
    text = (
        f"Neutral refused{after}: a hip may still be out. Not home: {where}. "
        f"Jog each to its curl end (Retract until its switch stops it); a hip with no "
        f"position then needs Calibrate > Curl only. Neutral works again once every hall hip "
        f"reads {HIP_STAND_LIMIT_EDGES} counts or less."
    )
    named = left_out_text(left_out)
    if named:
        text += f" The run left out: {named}."
    return text


def decide_neutral(
    armed: bool,
    positions: Mapping[str, Optional[float]],
    states: Optional[Mapping[str, str]] = None,
    left_out: Optional[Mapping[str, LeftOut]] = None,
    reason: str = "",
) -> NeutralDecision:
    """May Neutral be sent now?

    Whole refusal, armed or not, while any hall hip reads past 560 edges (round 6, item 8:
    Neutral sends knee targets, and a knee must not move while its hip is out; a hip with
    no position does not block this check). Otherwise not armed: yes. Armed (see ARM_*):
    only when every hall hip is known home (a hip with no position still blocks). A
    refusal names the hips that block it and the joints the run's WARN lines said to jog
    home.
    """
    report = hip_report(positions, states)
    out = [h for h in report if h.edges is not None and h.edges > HIP_STAND_LIMIT_EDGES]
    if out and not armed:
        return NeutralDecision(
            False,
            neutral_refusal_message(out, list((left_out or {}).values()), reason),
            tuple(h.name for h in out),
        )
    if not armed:
        return NeutralDecision(True, "", ())
    blocking = [h for h in hip_report(positions, states) if not h.home]
    if not blocking:
        return NeutralDecision(True, "", ())
    items = list((left_out or {}).values())
    return NeutralDecision(
        False,
        neutral_refusal_message(blocking, items, reason),
        tuple(h.name for h in blocking),
    )


# --- Watchdog and version readouts ---------------------------------------------------


def watchdog_summary(
    status: Mapping[str, Mapping[str, object]], keepalive_running: bool
) -> Tuple[str, str]:
    """(text, level) for the watchdog readout; level is "ok", "warn" or "bad".

    ``status`` is the SDK's per-role WDOG records. Nothing at all means old firmware
    (no watchdog and no keep-alive). A board that did not answer, a board with the
    watchdog compiled out, or boards on different firmware are called out by name.
    """
    if not status:
        return (
            "Watchdog: none (old firmware): no keep-alive; a frozen host or pulled USB "
            "leaves a driving joint driving",
            "warn",
        )
    missing = [r for r in WATCHDOG_ROLES if r not in status]
    off = [r for r in WATCHDOG_ROLES if r in status and not status[r].get("enabled")]
    stopped = [r for r in WATCHDOG_ROLES if r in status and status[r].get("state") == "stopped"]
    firmware = {str(status[r].get("fw")) for r in status}
    pieces: List[str] = []
    level = "ok"
    if missing:
        pieces.append(
            "no answer from " + ", ".join(missing) + " (old firmware, or not forwarding)"
        )
        level = "warn"
    if off:
        pieces.append("watchdog compiled out on " + ", ".join(off))
        level = "warn"
    if len(firmware) > 1:
        detail = ", ".join(f"{r} {status[r].get('fw')}" for r in WATCHDOG_ROLES if r in status)
        pieces.append("boards run different firmware: " + detail)
        level = "warn"
    if stopped:
        pieces.append(", ".join(stopped) + " STOPPED: press Hold All")
        level = "bad"
    if not pieces:
        timeouts = {status[r].get("timeout_ms") for r in WATCHDOG_ROLES}
        timeout = timeouts.pop() if len(timeouts) == 1 else "?"
        pieces.append(f"on, {timeout} ms, FRONT LEFT RIGHT")
    if keepalive_running:
        pieces.append("keep-alive running")
    elif not missing and not off:
        pieces.append("keep-alive NOT running")
        level = "bad"
    else:
        pieces.append("no keep-alive")
    return "Watchdog: " + "; ".join(pieces), level


def commit_without_rev(commit_token: str) -> str:
    """A VER commit token without its ``-REVn`` pin suffix (``c7f305fe-REV3`` ->
    ``c7f305fe``); a token with no suffix is returned unchanged."""
    token = str(commit_token)
    if pin_revision(token) is None:
        return token
    return token.rpartition("-REV")[0]


def version_summary(reply: Optional[str]) -> Tuple[str, str]:
    """(text, level) for the V reply: each board's firmware, commit and pin revision
    (``FRONT hallcal-1130 53f2788a REV3``).

    "ok" only when FRONT, LEFT and RIGHT all answered with the same version, the same
    commit (the token without its ``-REVn`` suffix: a round-2 hex reuses the version
    tag with a different commit) and ``-REV3`` commit tokens. A board on an older build
    (no ``-REV`` suffix), a Rev 2 hex, a missing board, mixed versions or mixed commits
    are "warn".
    """
    boards = parse_ver_reply(reply) if reply else None
    if not boards:
        return "Version: no reply to V", "warn"
    roles = WATCHDOG_ROLES
    cells: List[str] = []
    problems: List[str] = []
    versions = set()
    commits = set()
    for i, role in enumerate(roles):
        if i >= len(boards) or boards[i][0] == "-":
            cells.append(f"{role} -")
            problems.append(f"{role} not reporting")
            continue
        version, _branch, commit = boards[i]
        rev = pin_revision(commit)
        versions.add(version)
        commits.add(commit_without_rev(commit))
        # The commit (the token without -REVn) rides in the line: a superseded build
        # reuses the version tag, so only the commit tells this round's hex from an old one.
        commit_id = commit_without_rev(commit)
        cells.append(
            f"{role} {version} {commit_id} REV{rev}"
            if rev is not None
            else f"{role} {version} {commit_id} (no -REV)"
        )
        if rev is None:
            problems.append(f"{role} has no -REV suffix (build older than fw3?)")
        elif rev != EXPECTED_PIN_REVISION:
            problems.append(f"{role} is Rev {rev}, expected Rev {EXPECTED_PIN_REVISION}")
    if len(versions) > 1:
        problems.append("boards run different versions")
    if len(commits) > 1:
        problems.append(
            "boards run different commits ("
            + ", ".join(sorted(commits))
            + "): the version tag alone does not tell two builds apart"
        )
    text = "Version: " + " | ".join(cells)
    if problems:
        return text + "  -  " + "; ".join(problems), "warn"
    return text, "ok"


# --- ERR / WARN notices -----------------------------------------------------------------


def is_relay_loss(line: Optional[str]) -> bool:
    """``ERR FWD LEFT|RIGHT: line overflow (>337 B), discarded``: FRONT's relay dropped
    bytes. During C it is a relay loss, not a board fault."""
    return bool(line) and line.startswith("ERR FWD") and "overflow" in line


def is_watchdog_trip(line: Optional[str]) -> bool:
    """``ERR WDOG <ROLE> no host command for <ms> ms: motors off, homes kept; send H to re-arm``."""
    return bool(line) and line.startswith("ERR WDOG") and "no host command" in line


def classify_notice(line: Optional[str], calibrating: bool = False) -> str:
    """"stop", "report" or "" for an ERR or WARN line.

    "stop": a board stopped something (watchdog trip or latch, X1 / HOST-1 refusals,
    ERR STALL / HOME, a cut-short T, B, J or C: a cut C starts with ERR, so hosts abort
    on it, but it is not a ``CAL ROBOT`` line and never ends a calibration wait).
    "report": log it and carry on (WARN T clamped,
    and ERR FWD overflow during C, the recommended policy for a relay loss).
    """
    if not line:
        return ""
    if line.startswith("WARN "):
        return "report"
    if not line.startswith("ERR "):
        return ""
    if is_relay_loss(line) and calibrating:
        return "report"
    return "stop"


def notice_text(line: Optional[str], calibrating: bool = False) -> Tuple[str, str]:
    """(text, level) for the newest ERR/WARN line; level "bad", "warn" or ""."""
    kind = classify_notice(line, calibrating)
    if not kind:
        return "", ""
    text = str(line)
    if is_watchdog_trip(line):
        text += "  -  press Hold All (H) to re-arm"
    elif line.startswith("ERR WDOG") and "stopped" in line:
        text += "  -  press Hold All (H) to re-arm"
    elif cut_short_command(line) == "C":
        text += (
            "  -  a C line arrived in pieces: nothing started and nothing stopped "
            "(a running calibration carries on); send each line in one write"
        )
    elif cut_short_command(line) is not None:
        text += "  -  every board is held: re-send targets only after Hold All (H)"
    elif is_relay_loss(line) and calibrating:
        text += "  -  relay loss, not a board fault: the run carries on"
    return text, ("bad" if kind == "stop" else "warn")


# --- Watchdog state kept by the hosts (B1) -----------------------------------------


def apply_watchdog_notices(
    status: Mapping[str, Mapping[str, object]], lines: Iterable[str]
) -> Dict[str, Dict[str, object]]:
    """The watchdog records after the ERR lines in ``lines``: a board named by an
    ``ERR WDOG <ROLE> ...`` line (a trip, or a latched refusal) is ``stopped``.

    Returns a new dict (the input is not changed). A role with no record is not
    invented: an empty status stays empty (old firmware has no watchdog to trip). The
    next ``C WDOG`` query replaces the records, so Hold All and the re-check button
    are how the readout turns green again.
    """
    result = {role: dict(rec) for role, rec in status.items()}
    for line in lines:
        role = wdog_notice_role(line)
        if role is not None and role in result:
            result[role]["state"] = "stopped"
    return result


def new_notice_lines(mcu: object, seen: int) -> Tuple[List[str], int]:
    """(the ERR / WARN lines that arrived since ``seen``, the new count) from an SDK.

    ``seen`` is the count returned last time (0 at first). An SDK without the notice
    buffer, or a count that went backwards, gives ([], seen).
    """
    count = getattr(mcu, "notice_line_count", None)
    recent = getattr(mcu, "recent_notice_lines", None)
    if not isinstance(count, int) or isinstance(count, bool) or not callable(recent):
        return [], seen
    new = count - seen
    if new <= 0:
        return [], seen
    lines = recent(new)
    if not isinstance(lines, (list, tuple)):
        return [], seen
    return [str(x) for x in lines], count


C_REFUSED_NOTE = (
    "C refused: the line arrived in pieces, so nothing started and nothing moved. "
    "Send Calibrate again (one write per line; wait for the boot lines after a reset)"
)


def refused_c_line(
    mcu: object, cal_count_at_send: int, notice_count_at_send: int
) -> Optional[str]:
    """The ``ERR C refused (line cut short): ...`` line that answered the C a host just
    sent, else None.

    A refused C starts nothing and stops nothing, so no ``CAL`` line follows it: a host
    that waits for the run's end line would wait for ever (the GUI until Hold All, the
    menu for its 10 s no-reply timeout). It counts only when no ``CAL`` line has arrived
    since the send (``cal_count_at_send`` is ``cal_line_count`` just before the write):
    a ``CAL`` line means a run is live, and a cut-short C while one runs is a second,
    refused C that changes nothing. ``notice_count_at_send`` is ``notice_line_count``
    just before the write. Never arms the HOST-1 hip check: nothing moved.
    """
    cal_count = getattr(mcu, "cal_line_count", None)
    if isinstance(cal_count, int) and not isinstance(cal_count, bool) and cal_count != cal_count_at_send:
        return None
    count = getattr(mcu, "notice_line_count", None)
    recent = getattr(mcu, "recent_notice_lines", None)
    if not isinstance(count, int) or isinstance(count, bool) or not callable(recent):
        return None
    new = count - notice_count_at_send
    if new <= 0:
        return None
    lines = recent(new)
    if not isinstance(lines, (list, tuple)):
        return None
    for line in lines:
        if cut_short_command(str(line)) == "C":
            return str(line)
    return None


def recheck_watchdog(
    mcu: object,
    tries: int = WATCHDOG_QUERY_TRIES,
    heartbeat_max_age_s: Optional[float] = KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    beat_heartbeat: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Query ``C WDOG`` (up to ``tries`` times, until all three boards answer), and start
    the keep-alive when every board reports the watchdog on and it is not running.

    ``beat_heartbeat`` (default False) makes the query beat the keep-alive heartbeat while
    it waits: True only from a caller that blocks its own control loop (the keyboard
    menu); the GUI's worker-thread re-check leaves it False so it cannot mask a hung
    Tk loop.

    What a host does at connect time, on Hold All and from its re-check button. Run it
    only while no calibration runs (on an old leader the query itself prints
    ``CAL ROBOT ERROR``) and from a worker thread (it waits up to ``tries`` seconds).
    The records are returned; an SDK without ``query_watchdog`` gives {}.
    """
    query = getattr(mcu, "query_watchdog", None)
    if not callable(query):
        return {}
    if beat_heartbeat:
        status = query_watchdog_retrying(lambda: query(beat_heartbeat=True), tries)
    else:
        status = query_watchdog_retrying(query, tries)
    ready = getattr(mcu, "watchdog_ready", None)
    start = getattr(mcu, "start_keepalive", None)
    if callable(ready) and callable(start) and ready():
        if getattr(mcu, "keepalive_running", False) is not True:
            start(heartbeat_max_age_s=heartbeat_max_age_s)
    return status


# --- Motion gates: Calibrate, Neutral and jogs (B1, B4, U03) --------------------------

STARTUP_NOTE = "Checking the watchdog and firmware version - wait a moment, then try again"
CHECKING_NOTE = "Re-checking the watchdog - wait a moment, then try again"
CALIBRATION_RUNNING_NOTE = (
    "Calibrate: a run is still in progress - wait for it to end, or press Hold All"
)
NEUTRAL_DURING_CALIBRATION_NOTE = (
    "Neutral: a calibration run is in progress - wait for it to end (Hold All stops it, "
    "but Neutral then stays refused until every hip is home)"
)

REASON_STARTUP = "startup"
REASON_CHECKING = "checking"
REASON_RUNNING = "running"
REASON_KEEPALIVE = "keepalive"
REASON_STOPPED = "stopped"
REASON_HIP = "hip"
REASON_VERSION = "version"


class Gate(NamedTuple):
    """May this command be sent now? ``message`` says why not; ``reason`` is one of the
    REASON_* codes; ``overridable`` is True only for a version refusal."""

    allowed: bool
    message: str = ""
    reason: str = ""
    overridable: bool = False


GATE_OK = Gate(True)


def keepalive_gate(
    status: Optional[Mapping[str, Mapping[str, object]]], keepalive_running: bool, what: str
) -> Gate:
    """Refuse ``what`` ("Calibrate", "Neutral", "Jog") when a board's watchdog would
    stop the motors, or has.

    - a board is ``stopped`` (it tripped, or a notice said so): press Hold All (H);
    - a board reports the watchdog ``on`` and the keep-alive is not running: the board
      would stop the motors 0.75 s after the command (a jog 0.75 s into the hold, a
      Calibrate at once as ABORTED W), and a trip then latches FRONT;
    - no status at all (old firmware, or the check has not finished): allowed.
    """
    if not status:
        return GATE_OK
    stopped = [r for r in WATCHDOG_ROLES if r in status and status[r].get("state") == "stopped"]
    if stopped:
        return Gate(
            False,
            f"{what} refused: {', '.join(stopped)} STOPPED (watchdog). Press Hold All (H) to "
            "re-arm it, then send the command again",
            REASON_STOPPED,
        )
    watching = [r for r in WATCHDOG_ROLES if r in status and status[r].get("enabled") is True]
    if watching and not keepalive_running:
        return Gate(
            False,
            f"{what} refused: {', '.join(watching)} report the watchdog on but the keep-alive "
            "is not running, so the board would stop the motors 0.75 s after the command. "
            "Re-check the watchdog (button, key K, or Hold All); if it stays off, restart "
            "the tool",
            REASON_KEEPALIVE,
        )
    return GATE_OK


def versions_match(reply: Optional[str]) -> bool:
    """True when FRONT, LEFT and RIGHT all answered V with the same version, the same
    commit (``-REVn`` suffix ignored) and a ``-REV3`` commit token
    (``version_summary``'s "ok")."""
    return version_summary(reply)[1] == "ok"


def version_gate(
    reply: Optional[str],
    checked: bool = True,
    override: bool = False,
    what: str = "Calibrate and Neutral",
) -> Gate:
    """B4: block ``what`` unless all three boards report the same version, the same commit
    and ``-REV3``.

    ``checked`` False (the connect-time V has not been read yet: the caller's startup
    gate covers that) allows. ``override`` is the operator's explicit "send it anyway"
    (the GUI's confirm dialog, the menu's ``--allow-version-mismatch``). A refusal is
    ``overridable``: a Rev 2 hex, a build older than fw3, a mixed set, a board that did
    not answer V, or no reply at all (nothing confirms the set).
    """
    if not checked or override or versions_match(reply):
        return GATE_OK
    text = version_summary(reply)[0]
    return Gate(
        False,
        f"{what} blocked: all three boards must report the same version and -REV3. "
        f"{text}. Flash all three with the same Rev 3 build, or override on purpose",
        REASON_VERSION,
        True,
    )


def neutral_decision_from_sdk(
    mcu: object, armed: bool, reason: str = "", logged_lines: Iterable[str] = ()
) -> NeutralDecision:
    """HOST-1 for an SDK (or a test double): hip positions, SENS codes and the WARN
    lines (``logged_lines`` first, then the SDK's recent CAL lines) through
    ``decide_neutral``. A double without telemetry counts every hip as not home."""
    lines: List[str] = list(logged_lines)
    recent = getattr(mcu, "recent_cal_lines", None)
    if callable(recent):
        got = recent()
        if isinstance(got, (list, tuple)):
            lines.extend(got)
    getter = getattr(mcu, "sensor_states", None)
    states = getter() if callable(getter) else None
    return decide_neutral(
        armed,
        hip_positions(getattr(mcu, "joints", None)),
        states if isinstance(states, dict) else {},
        left_out_joints(lines),
        reason,
    )


def calibrate_gate(
    *,
    startup_busy: bool = False,
    checking: bool = False,
    calibrating: bool = False,
    status: Optional[Mapping[str, Mapping[str, object]]] = None,
    keepalive_running: bool = False,
    ver_reply: Optional[str] = None,
    ver_checked: bool = False,
    version_override: bool = False,
) -> Gate:
    """Every reason Calibrate is refused, first match wins: the connect-time check is
    running, a re-check is running, a run is in progress, the watchdog/keep-alive gate,
    then the version gate (overridable)."""
    if startup_busy:
        return Gate(False, STARTUP_NOTE, REASON_STARTUP)
    if checking:
        return Gate(False, CHECKING_NOTE, REASON_CHECKING)
    if calibrating:
        return Gate(False, CALIBRATION_RUNNING_NOTE, REASON_RUNNING)
    gate = keepalive_gate(status, keepalive_running, "Calibrate")
    if not gate.allowed:
        return gate
    return version_gate(ver_reply, ver_checked, version_override, "Calibrate")


def neutral_gate(
    mcu: object,
    *,
    armed: bool,
    arm_reason: str = "",
    startup_busy: bool = False,
    checking: bool = False,
    calibrating: bool = False,
    status: Optional[Mapping[str, Mapping[str, object]]] = None,
    keepalive_running: bool = False,
    ver_reply: Optional[str] = None,
    ver_checked: bool = False,
    version_override: bool = False,
    logged_lines: Iterable[str] = (),
) -> Gate:
    """Every reason Neutral is refused, first match wins: the connect-time check, a
    re-check, a run in progress, the watchdog/keep-alive gate, HOST-1 (armed and a hall
    hip not known home: ``REASON_HIP``, the message names the hips and the joints the
    run left out), then the version gate (overridable).

    This is the whole call-site decision of the GUI's Neutral button and the menu's key
    0: they send nothing unless ``allowed``.
    """
    if startup_busy:
        return Gate(False, STARTUP_NOTE, REASON_STARTUP)
    if checking:
        return Gate(False, CHECKING_NOTE, REASON_CHECKING)
    if calibrating:
        return Gate(False, NEUTRAL_DURING_CALIBRATION_NOTE, REASON_RUNNING)
    gate = keepalive_gate(status, keepalive_running, "Neutral")
    if not gate.allowed:
        return gate
    decision = neutral_decision_from_sdk(mcu, armed, arm_reason, logged_lines)
    if not decision.allowed:
        return Gate(False, decision.message, REASON_HIP)
    return version_gate(ver_reply, ver_checked, version_override, "Neutral")


# --- Round 6: the live run (item 2), a silent FRONT (item 3), the notice (item 10) -----


def run_live(awaiting_end: bool, mcu: object) -> bool:
    """A calibration run is live (item 2): this window's own C still waits for its end
    line, or the SDK saw a ``CAL ROBOT START`` with no end line, no H from this process,
    no connect and no close since, whoever started it. While it is live, Calibrate and
    Neutral are refused, and a nonzero jog aborts it and arms the hip check."""
    return bool(awaiting_end) or bool(getattr(mcu, "calibration_live", False))


def front_silent(mcu: object) -> bool:
    """FRONT's telemetry is stale (item 3): nothing automatic may be written. False for
    an SDK without the check (old adapters)."""
    fresh = getattr(mcu, "front_frames_fresh", None)
    if not callable(fresh):
        return False
    try:
        return not fresh()
    except Exception:
        return False


HOLD_WHILE_FRONT_SILENT_NOTE = (
    "Hold (H) sent while FRONT is silent: this H restarts a reset FRONT's 9 s bootloader "
    "wait. Wait for FRONT's telemetry before anything else."
)


def notice_clears_after_recheck(status: Optional[Mapping[str, Mapping[str, object]]]) -> bool:
    """Hold All's re-check answered and no board reports ``stopped`` (item 10): the old
    ERR/WARN notice may go. An empty answer (old firmware, FRONT silent) keeps it."""
    if not status:
        return False
    return all(rec.get("state") != "stopped" for rec in status.values())


def jog_gate(
    pwm: int,
    *,
    startup_busy: bool = False,
    status: Optional[Mapping[str, Mapping[str, object]]] = None,
    keepalive_running: bool = False,
) -> Gate:
    """A jog of 0 (a release) always passes. A nonzero jog is refused during the
    connect-time check and by the watchdog/keep-alive gate."""
    if not pwm:
        return GATE_OK
    if startup_busy:
        return Gate(False, STARTUP_NOTE, REASON_STARTUP)
    return keepalive_gate(status, keepalive_running, "Jog")
