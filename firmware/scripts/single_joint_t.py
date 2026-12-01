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
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from firmware.krabby_mcu import (
    DEFAULT_BAUD,
    WATCHDOG_QUERY_TRIES,
    KrabbyMCUSDK,
    cal_robot_finished,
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


def start_keepalive(mcu) -> bool:
    """Query the watchdog (three tries) and start the heartbeat-gated keep-alive.

    True when the keep-alive is running. False on old firmware (no board answered: no
    watchdog, nothing to feed). Raises RuntimeError when only some boards answered or
    the keep-alive refused to start: a half-watched robot must not be driven.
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
    return False


def wait_for_seek(
    mcu, timeout_s: float, sleep: Callable[[float], None] = time.sleep, notices_before: Optional[int] = None
) -> str:
    """Wait for ``CAL ROBOT DONE|FAIL|ABORTED|ERROR`` (cal_robot_finished) and return it.

    Raises RuntimeError on an ``ERR`` line that arrived after ``notices_before`` (the
    notice count read before the ``C`` was sent; a stop: abort, as the laptop's tool
    does) and on the timeout.
    """
    deadline = time.monotonic() + timeout_s
    seen_notices = mcu.notice_line_count if notices_before is None else notices_before
    while time.monotonic() < deadline:
        for line in reversed(mcu.recent_cal_lines()):
            if cal_robot_finished(line):
                return line
        if mcu.notice_line_count != seen_notices:
            fresh = [x for x in mcu.recent_notice_lines(mcu.notice_line_count - seen_notices) if x.startswith("ERR ")]
            seen_notices = mcu.notice_line_count
            if fresh:
                raise RuntimeError("stopped by " + fresh[-1])
        wait_beating(mcu, BEAT_STEP_S, sleep)
    raise RuntimeError(f"no CAL ROBOT end line within {timeout_s:.0f} s")


def settle_target(
    mcu, name: str, value: float, settle_s: float, sleep: Callable[[float], None] = time.sleep
) -> Dict[str, object]:
    """Send one ``T``, watch the joint for ``settle_s`` seconds, report where it ended."""
    before = mcu.joints.get(name)
    start_pos = None if before is None else before.pos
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
    end_pos = samples[-1] if samples else None
    return {
        "joint": name,
        "target": value,
        "start": start_pos,
        "end": end_pos,
        "notices": notices,
    }


def format_result(result: Dict[str, object]) -> str:
    def cell(value) -> str:
        return "no position" if value is None else f"{value:.3f}"

    text = f"{result['joint']}: T {result['target']:.3f}  start {cell(result['start'])}  end {cell(result['end'])}"
    if result["joint"].endswith("HL") and result["end"] is not None:
        text += f" (hip {round(result['end'] * HIP_EDGES)} edges, target {round(result['target'] * HIP_EDGES)})"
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
) -> int:
    """The whole check on a connected SDK. Returns the exit status (0 = every step ran)."""
    deadline = time.monotonic() + TELEMETRY_WAIT_S
    while time.monotonic() < deadline and not any(v is not None for v in mcu.joints.values()):
        sleep(0.05)
    try:
        if start_keepalive(mcu):
            out("keep-alive running (C KA every 100 ms, gated on this script's heartbeat)")
        else:
            out("no board answered C WDOG: old firmware, no keep-alive")
        if seek:
            before = mcu.notice_line_count
            if mcu.send_command_calibrate(pwm, "SEEK") is None:
                raise RuntimeError("the port is not open: C SEEK was not sent")
            out("C SEEK sent; waiting for the robot's end line (Ctrl-C holds)")
            end = wait_for_seek(mcu, SEEK_TIMEOUT_S, sleep, before)
            out(end)
            if not end.startswith("CAL ROBOT DONE"):
                raise RuntimeError("calibration did not finish: " + end)
        for name, value in targets:
            out(format_result(settle_target(mcu, name, value, settle_s, sleep)))
    except RuntimeError as exc:
        out(f"stopped: {exc}")
        return 1
    finally:
        mcu.send_command_joints_hold()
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
    parser.add_argument("--pwm", type=int, default=None, help="C SEEK speed, 110-150 (default 128)")
    parser.add_argument(
        "--on-table", action="store_true",
        help="Required with --seek: the robot is on the table (a stray C curls a loaded knee)",
    )
    parser.add_argument("--settle", type=float, default=6.0, help="Seconds to watch each target (default 6)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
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
        return run(mcu, targets, seek=args.seek, pwm=args.pwm, settle_s=args.settle)
    except KeyboardInterrupt:
        mcu.send_command_joints_hold()
        print("Ctrl-C: H sent", file=sys.stderr)
        return 130
    finally:
        mcu.close()


if __name__ == "__main__":
    sys.exit(main())
