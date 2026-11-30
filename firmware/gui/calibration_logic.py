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
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from firmware.krabby_mcu import (
    CAL_HIP_STROKE_EDGES,
    EXPECTED_PIN_REVISION,
    HIP_STAND_LIMIT_EDGES,
    HIP_STAND_LIMIT_FRACTION,
    JOINT_GROUP_NAMES,
    LEG_NAMES,
    WATCHDOG_ROLES,
    build_calibrate_command,
    cal_line_state,
    cal_robot_finished,
    parse_calibration_pwm,
    parse_ver_reply,
    pin_revision,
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

    Not armed: yes. Armed (see ARM_*): only when every hall hip is known home. A refusal
    names the hips that block it and the joints the run's WARN lines said to jog home.
    """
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


def version_summary(reply: Optional[str]) -> Tuple[str, str]:
    """(text, level) for the V reply: each board's firmware and pin revision.

    "ok" only when FRONT, LEFT and RIGHT all answered with the same version and
    ``-REV3`` commit tokens. A board on an older build (no ``-REV`` suffix), a Rev 2
    hex, a missing board or mixed versions are "warn".
    """
    boards = parse_ver_reply(reply) if reply else None
    if not boards:
        return "Version: no reply to V", "warn"
    roles = WATCHDOG_ROLES
    cells: List[str] = []
    problems: List[str] = []
    versions = set()
    for i, role in enumerate(roles):
        if i >= len(boards) or boards[i][0] == "-":
            cells.append(f"{role} -")
            problems.append(f"{role} not reporting")
            continue
        version, _branch, commit = boards[i]
        rev = pin_revision(commit)
        versions.add(version)
        cells.append(f"{role} {version} REV{rev}" if rev is not None else f"{role} {version} (no -REV)")
        if rev is None:
            problems.append(f"{role} has no -REV suffix (build older than fw3?)")
        elif rev != EXPECTED_PIN_REVISION:
            problems.append(f"{role} is Rev {rev}, expected Rev {EXPECTED_PIN_REVISION}")
    if len(versions) > 1:
        problems.append("boards run different versions")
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
    ERR STALL / HOME, a cut-short T). "report": log it and carry on (WARN T clamped,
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
    elif line.startswith("ERR T refused (line cut short)"):
        text += "  -  every board is held: re-send targets only after Hold All (H)"
    elif is_relay_loss(line) and calibrating:
        text += "  -  relay loss, not a board fault: the run carries on"
    return text, ("bad" if kind == "stop" else "warn")
