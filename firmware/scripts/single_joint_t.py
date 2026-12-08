#!/usr/bin/env python3
"""Single-joint ``T`` check with the keep-alive running (SETUP.md, acceptance step 5).

The GUI has no single-joint ``T`` control and a serial terminal cannot drive the robot
(a terminal that sends each keystroke has its lines cut short, and nothing moves from a
terminal for more than 0.75 s without a keep-alive). This script is the supported way:
it connects, queries ``C WDOG`` (three tries), starts the SDK's heartbeat-gated
keep-alive and beats it from its own wait loops, optionally homes the robot with
``C SEEK``, sends each ``NAME=value`` target as one ``T`` line, watches the joint settle,
and sends ``H`` at the end (and on Ctrl-C).

    python -m firmware.scripts.single_joint_t --on-table --seek FLHL=0.1 FLHL=0.03 FLKL=0.9 FLKL=1

``--seek`` sends ``C SEEK`` first and waits for ``CAL ROBOT DONE`` (opening the port
resets FRONT and clears every home, so a run needs it after each start). Never send
``C`` unless the robot is on the table: ``--seek`` is refused without ``--on-table``.
Keep Hold All (or Ctrl-C here) ready: encoder ``T`` drives at up to PWM 150.

Gates (nothing moves unless they pass; ``H`` is still sent at the end):

- all three boards must report the watchdog on (``C WDOG``) so the keep-alive can run.
  No answer at all is *not* taken as old firmware any more: it refuses, unless
  ``--allow-old-firmware`` says so on purpose. Boards that answer but are not all on
  (a partly covered robot) are always refused;
- ``V`` must show the same version, the same commit and ``-REV3`` on FRONT, LEFT and
  RIGHT (the GUI's and the menu's B4 gate); ``--allow-version-mismatch`` overrides it;
- a knee target is refused while its leg's hall hip reads past 560 edges
  (knee_guard_from_joints; a hip with no position does not block, nor does a pot hip,
  SENS state P): the knee would uncurl with the hip out. Jog the hip to its curl end
  first. The check runs three times (round 7, item 2): up front on the live hips, up
  front on the list (a knee after the LAST earlier hip target of its leg, when that
  target is past 560 edges: nothing is sent, exit 1), and again on the live hips just
  before each target's ``T``, so a hip that moved during an earlier target stops the run
  there ("no further target is sent", ``H`` still goes);
- the exit status is nonzero when any ``ERR`` line arrived during the run (a watchdog
  trip, a refused line, a stall), also when every target was sent. The one exception is
  a tolerated relay loss (``ERR FWD ... overflow`` before the first target, see below):
  it is printed as its own count and does not set the exit status;
- while waiting for the ``C SEEK`` end, an ``ERR FWD ... overflow`` line (a relay loss)
  is logged and the wait carries on; any other ``ERR`` line aborts it. In the target
  loop the first ``ERR`` line of any kind stops the run, a relay loss included (after a
  ``T`` it may be a lost line): no further target is sent (``H`` still goes out).
  ``WARN`` lines (``WARN T clamped``, ``WARN T quiet stop``) are reports: logged, never
  a stop.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from firmware.gui.calibration_logic import (
    is_relay_loss,
    knee_guard_from_joints,
    knee_guard_from_targets,
    version_gate,
    version_summary,
)
from firmware.krabby_mcu import (
    DEFAULT_BAUD,
    WATCHDOG_QUERY_TRIES,
    KrabbyMCUSDK,
    HOST_CAL_DEFAULT_PWM,
    calibration_run_end,
    disable_console_quick_edit,
)
from firmware.mcu_port import McuSerialDevice, McuSerialTarget, McuSerialUrl

BEAT_STEP_S = 0.1  # how often a wait loop beats the keep-alive heartbeat (limit 0.5 s)
TELEMETRY_WAIT_S = 12.0
SEEK_TIMEOUT_S = 300.0
HIP_EDGES = 1069  # a hall hip's T range, for the edge readout


class UsageError(ValueError):
    """A bad command line: nothing was sent."""


def parse_targets(items: Sequence[str]) -> List[Tuple[str, float]]:
    """``["FLHL=0.1", "FLKL=0.9"]`` -> [("FLHL", 0.1), ("FLKL", 0.9)]. Raises UsageError."""
    targets: List[Tuple[str, float]] = []
    for item in items:
        name, sep, raw = item.partition("=")
        name = name.strip().upper()
        if not sep or len(name) != 4 or not name.isalnum():
            raise UsageError(f"target {item!r}: use NAME=value, e.g. FLHL=0.1")
        try:
            value = float(raw)
        except ValueError:
            raise UsageError(f"target {item!r}: {raw!r} is not a number") from None
        if not 0.0 <= value <= 1.0:
            raise UsageError(f"target {item!r}: value must be between 0 and 1")
        targets.append((name, value))
    return targets


def wait_beating(
    mcu, seconds: float, sleep: Callable[[float], None] = time.sleep, step: float = BEAT_STEP_S
) -> None:
    """Wait ``seconds``, beating the keep-alive heartbeat every ``step`` seconds."""
    left = max(0.0, seconds)
    while left > 0:
        mcu.keepalive_heartbeat()
        chunk = min(step, left)
        sleep(chunk)
        left -= chunk
    mcu.keepalive_heartbeat()


def start_keepalive(mcu, allow_old_firmware: bool = False) -> bool:
    """Query the watchdog (three tries) and start the heartbeat-gated keep-alive.

    True when the keep-alive is running (all three boards report the watchdog on).
    Raises RuntimeError when only some boards answered, a board reports it off, or the
    keep-alive refused to start: a half-watched robot must not be driven. Raises
    RuntimeError too when no board answered at all (old firmware, or boards not
    forwarding: either way nothing feeds a watchdog, and a motor could be left to run on
    a board whose answer was lost), unless ``allow_old_firmware``: then False is returned
    (no watchdog, no keep-alive).
    """
    status = mcu.start_keepalive_if_watchdog(tries=WATCHDOG_QUERY_TRIES)
    if mcu.keepalive_running:
        return True
    if status:
        raise RuntimeError(
            "the watchdog answered from "
            + ", ".join(sorted(status))
            + " only (or a board reports it off): not every board is covered, so nothing is sent. "
            "Flash all three boards with the same Rev 3 build and run again"
        )
    if not allow_old_firmware:
        raise RuntimeError(
            "no board answered C WDOG (old firmware, or the boards are not forwarding): "
            "nothing is sent. Flash all three boards with the same Rev 3 build, or pass "
            "--allow-old-firmware to move with no keep-alive on purpose"
        )
    return False


def wait_for_seek(
    mcu,
    timeout_s: float,
    sleep: Callable[[float], None] = time.sleep,
    notices_before: Optional[int] = None,
    out: Callable[[str], None] = print,
) -> str:
    """Wait for the run's end line (calibration_run_end) and return it.

    The end is read over the CAL lines in order (the C cleared them): before a ``CAL
    ROBOT START``, ``ERROR`` (a refused or malformed C), DONE, FAIL or ABORTED ends it;
    after START only DONE, FAIL or ABORTED does. A ``CAL ROBOT ERROR`` after START is a
    damaged keep-alive line the leader answered while the run went on: it is logged to
    ``out`` and the wait carries on.

    Raises RuntimeError on an ``ERR`` line that arrived after ``notices_before`` (the
    notice count read before the ``C`` was sent; a stop: abort, as the laptop's tool
    does) and on the timeout. One kind of ERR line is skipped and logged to ``out``
    instead: ``ERR FWD ... overflow`` (is_relay_loss), FRONT's relay dropping bytes
    during C. It is not a board fault and the run carries on (SETUP and D10; the GUI's
    classify_notice does the same). Raising on it would send H and abort the SEEK.
    """
    deadline = time.monotonic() + timeout_s
    seen_notices = mcu.notice_line_count if notices_before is None else notices_before
    logged_errors = 0
    while time.monotonic() < deadline:
        cal_lines = list(mcu.recent_cal_lines())
        end = calibration_run_end(cal_lines)
        if end is not None:
            return end
        errors_now = [x for x in cal_lines if x.startswith("CAL ROBOT ERROR")]
        for line in errors_now[logged_errors:]:
            out(f"damaged line during the run, it carries on: {line}")
        logged_errors = max(logged_errors, len(errors_now))
        if mcu.notice_line_count != seen_notices:
            fresh = [x for x in mcu.recent_notice_lines(mcu.notice_line_count - seen_notices) if x.startswith("ERR ")]
            seen_notices = mcu.notice_line_count
            for line in fresh:
                if is_relay_loss(line):
                    out(f"relay loss during C, the run carries on: {line}")
            stops = [x for x in fresh if not is_relay_loss(x)]
            if stops:
                raise RuntimeError("stopped by " + stops[0])
        wait_beating(mcu, BEAT_STEP_S, sleep)
    raise RuntimeError(f"no CAL ROBOT end line within {timeout_s:.0f} s")


def _sensor_states(mcu) -> Dict[str, str]:
    """SENS state by joint name from the SDK (``sensor_states()``); empty for a double or
    firmware without it. A pot hip (state P) is not judged as a hall hip."""
    getter = getattr(mcu, "sensor_states", None)
    states = getter() if callable(getter) else None
    return states if isinstance(states, dict) else {}


def _position(value) -> Optional[float]:
    """A telemetry position, or None for "no position". A joint whose home was just
    cleared (ERR STALL on a Hall joint, a range guard) reports NaN; arithmetic on it
    crashed the report (round 4, DP3-1), so NaN, an infinity and a non-number all read
    as no position."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def settle_target(
    mcu, name: str, value: float, settle_s: float, sleep: Callable[[float], None] = time.sleep
) -> Dict[str, object]:
    """Send one ``T``, watch the joint for ``settle_s`` seconds, report where it ended."""
    before = mcu.joints.get(name)
    start_pos = None if before is None else _position(before.pos)
    seen_notices = mcu.notice_line_count
    mcu.send_command_joints({name: value})
    samples = []
    t_end = time.monotonic() + settle_s
    while time.monotonic() < t_end:
        wait_beating(mcu, BEAT_STEP_S, sleep)
        jt = mcu.joints.get(name)
        if jt is not None:
            samples.append(jt.pos)
    notices: List[str] = []
    if mcu.notice_line_count != seen_notices:
        notices = list(mcu.recent_notice_lines(mcu.notice_line_count - seen_notices))
    end_pos = _position(samples[-1]) if samples else None
    return {
        "joint": name,
        "target": value,
        "start": start_pos,
        "end": end_pos,
        "notices": notices,
    }


def format_result(result: Dict[str, object]) -> str:
    def cell(value) -> str:
        value = _position(value)
        return "no position" if value is None else f"{value:.3f}"

    end = _position(result["end"])
    text = f"{result['joint']}: T {result['target']:.3f}  start {cell(result['start'])}  end {cell(end)}"
    if result["joint"].endswith("HL") and end is not None:
        text += f" (hip {round(end * HIP_EDGES)} edges, target {round(result['target'] * HIP_EDGES)})"
    for line in result["notices"]:
        text += f"\n    {line}"
    return text


def run(
    mcu,
    targets: Sequence[Tuple[str, float]],
    *,
    seek: bool,
    pwm: Optional[int],
    settle_s: float,
    out: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    allow_old_firmware: bool = False,
    allow_version_mismatch: bool = False,
) -> int:
    """The whole check on a connected SDK.

    Returns the exit status: 0 only when every step ran and no ``ERR`` line arrived
    meanwhile, 1 when a gate refused, a step stopped, or an ``ERR`` line was seen. A
    tolerated relay loss (``ERR FWD ... overflow`` before the first target) is the one
    ``ERR`` line that does not set it: it is printed as a separate count.
    """
    deadline = time.monotonic() + TELEMETRY_WAIT_S
    while time.monotonic() < deadline and not any(v is not None for v in mcu.joints.values()):
        sleep(0.05)
    errors: List[str] = []
    seen_notices = mcu.notice_line_count

    def poll_errors() -> None:
        # Every ERR line of the run, taken as it arrives (the SDK keeps only the last 64).
        nonlocal seen_notices
        count = mcu.notice_line_count
        if count != seen_notices:
            fresh = mcu.recent_notice_lines(count - seen_notices)
            seen_notices = count
            errors.extend(str(x) for x in fresh if str(x).startswith("ERR "))

    try:
        if start_keepalive(mcu, allow_old_firmware):
            out("keep-alive running (C KA every 100 ms, gated on this script's heartbeat)")
        else:
            out("no board answered C WDOG: old firmware, no keep-alive (--allow-old-firmware)")
        poll_errors()
        reply = mcu.read_version()
        poll_errors()
        # B4 / round-3 review F6: the commit token, to check against MANIFEST.md (step 0).
        out(version_summary(reply)[0] + " (check the commit against MANIFEST.md)")
        gate = version_gate(reply, True, allow_version_mismatch, "Moving")
        if not gate.allowed:
            raise RuntimeError(gate.message + " (or pass --allow-version-mismatch)")
        if seek:
            before = mcu.notice_line_count
            if mcu.send_command_calibrate(pwm, "SEEK") is None:
                raise RuntimeError("the port is not open: C SEEK was not sent")
            out("C SEEK sent; waiting for the robot's end line (Ctrl-C holds)")
            try:
                end = wait_for_seek(mcu, SEEK_TIMEOUT_S, sleep, before, out)
            finally:
                poll_errors()
            out(end)
            if not end.startswith("CAL ROBOT DONE"):
                raise RuntimeError("calibration did not finish: " + end)
        # An overflow line during C or V is a tolerated relay loss; any other ERR line, or
        # any ERR line at all once the first target is sent, stops the run: no further T.
        tolerated = len(errors)
        # Round 6, item 8 (F9): no T at all while a knee's hip reads past 560 edges.
        # Round 7, item 2: also when an earlier hip target of the list puts it there, and
        # again on the live hips before each T (below); a pot hip is not judged.
        refused = [
            n
            for n in (knee_guard_from_joints(name, mcu.joints, states=_sensor_states(mcu)) for name, _ in targets)
            if n
        ]
        refused += knee_guard_from_targets(targets, _sensor_states(mcu))
        if refused:
            for note in refused:
                out(note)
            raise RuntimeError("a knee target is refused while its hip is out: no target is sent")

        def stopping_line() -> Optional[str]:
            for i, line in enumerate(errors):
                if i < tolerated and is_relay_loss(line):
                    continue
                return line
            return None

        for name, value in targets:
            poll_errors()
            if (line := stopping_line()) is not None:
                raise RuntimeError(f"stopped by {line}: no further target is sent")
            if note := knee_guard_from_joints(name, mcu.joints, states=_sensor_states(mcu)):
                out(note)
                raise RuntimeError(f"{name} refused: its hip is out: no further target is sent")
            out(format_result(settle_target(mcu, name, value, settle_s, sleep)))
            poll_errors()
    except RuntimeError as exc:
        out(f"stopped: {exc}")
        return 1
    finally:
        mcu.send_command_joints_hold()
        poll_errors()
    relay = [line for line in errors[:tolerated] if is_relay_loss(line)]
    others = [line for line in errors[:tolerated] if not is_relay_loss(line)] + errors[tolerated:]
    if relay:
        out(f"{len(relay)} tolerated relay loss(es) before the first target (not an error, exit status unchanged):")
        for line in relay:
            out(f"    {line}")
    if others:
        out(f"{len(others)} ERR line(s) arrived during the run, so the exit status is 1:")
        for line in others:
            out(f"    {line}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="single_joint_t",
        description="Send single-joint T targets with the keep-alive running (see the module docstring).",
    )
    parser.add_argument("targets", nargs="*", metavar="NAME=value", help="e.g. FLHL=0.1 FLKL=0.9")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--device", default=None, help="Serial device path")
    dest.add_argument("--serial-url", default=None, help="Pyserial URL")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--seek", action="store_true", help="Send C SEEK first and wait for its end line")
    parser.add_argument(
        "--pwm", type=int, default=HOST_CAL_DEFAULT_PWM,
        help=f"C SEEK speed, 110-150 (default {HOST_CAL_DEFAULT_PWM}: the speed every C on this robot "
        "has run at; the firmware's own default is 128)",
    )
    parser.add_argument(
        "--on-table", action="store_true",
        help="Required with --seek: the robot is on the table (a stray C curls a loaded knee)",
    )
    parser.add_argument(
        "--allow-old-firmware", action="store_true",
        help="Move although no board answered C WDOG (old firmware: no watchdog, no keep-alive)",
    )
    parser.add_argument(
        "--allow-version-mismatch", action="store_true",
        help="Move although the boards do not all report the same version, commit and -REV3",
    )
    parser.add_argument("--settle", type=float, default=6.0, help="Seconds to watch each target (default 6)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    disable_console_quick_edit()  # a click in the console must not freeze the reader (round 6, item 9)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        targets = parse_targets(args.targets)
    except UsageError as exc:
        parser.error(str(exc))
    if not targets and not args.seek:
        parser.error("nothing to do: give NAME=value targets and/or --seek")
    if args.seek and not args.on_table:
        parser.error("--seek sends C: refused unless --on-table (never send C unless the robot is on the table)")
    if args.settle <= 0:
        parser.error("--settle must be positive")
    target: Optional[McuSerialTarget] = None
    if args.device is not None:
        target = McuSerialDevice(path=args.device)
    elif args.serial_url is not None:
        target = McuSerialUrl(url=args.serial_url)
    mcu = KrabbyMCUSDK(target=target, baud=args.baud)
    if not mcu.connect():
        print("could not connect", file=sys.stderr)
        return 2
    try:
        return run(
            mcu, targets, seek=args.seek, pwm=args.pwm, settle_s=args.settle,
            allow_old_firmware=args.allow_old_firmware,
            allow_version_mismatch=args.allow_version_mismatch,
        )
    except KeyboardInterrupt:
        mcu.send_command_joints_hold()
        print("Ctrl-C: H sent", file=sys.stderr)
        return 130
    finally:
        mcu.close()


if __name__ == "__main__":
    sys.exit(main())
