"""The commanders' messages (P2 B4b, decision 2): one schema for the local page's data channels,
the HAL's control socket and the SSH tool. Standard library only, so the tool can import it on
any Python 3.10 or later without the HAL's packages.

Commander to robot: on ``krabby-control-v1`` beside main's ``control`` frames (the page), or one
JSON object a line on the control socket (the tool):

- ``cmd``: ``{"type": "cmd", "v": 1, "id": <str>, "name": <str>, "sent_ms": <number>, ...}``.
  The names are ``stop``, ``release``, ``routine_start`` (with ``routine``, ``args`` and
  ``limit_s``), ``routine_stop``, ``state`` (with ``on``, default true: the 10 Hz ``state``
  message, sent to this commander only), and the calibration file's two (P3a A6):
  ``calibration`` (its ack's ``data`` holds the file as loaded) and ``calibration_void`` (with
  ``leg`` and ``joint``: remove that joint's record, written through the file's propose and
  confirm; acked once the write is done), and P3a's record and strokes' two (A8):
  ``calibration_record`` (with ``section`` ``types`` or ``units``, ``key`` and ``record``: write that
  record, replacing any there, through the same propose and confirm; the tool sends it only after
  the operator's yes) and ``routine_results`` (with ``runs``, a list of run numbers: its ack's
  ``data.results`` holds how each of those routines ended, from the bus owner's last 64).
  ``sent_ms`` is the sender's own clock in ms; any epoch
  will do, since only differences count. ``release`` and ``routine_start`` are refused without a
  usable ``sent_ms``; when it is stale by main's freshness rule (more than 250 ms past the
  running minimum of arrival minus send time); and with "no baseline yet" until the connection's
  first timed message (a heartbeat, a control frame, or a ``release`` or ``routine_start`` with a
  send time, this one included) arrived at least 250 ms before them. Once the transport reports a
  commander gone (its connection closed, or a page replaced by a newer offer), its commands other
  than ``stop`` and ``routine_stop`` are refused with "owner gone". STOP is never gated.
- ``heartbeat`` (the tool): ``{"type": "heartbeat", "v": 1, "sent_ms": <number>}`` every 0.1 s.
  The page's liveness frames are its 50 Hz ``control`` frames (``sent_browser_ms``).
- ``hello`` (the tool, first on its connection): ``{"type": "hello", "v": 1, "pid", "tty",
  "host", "via"}``, where ``via`` is ``relay`` (through ``ssh <host> ... relay``) or ``local``.

Robot to commander: on ``krabby-telemetry-v1`` (the page) or the socket (the tool):

- ``ack``, for every ``cmd``, unknown names and versions included:
  ``{"type": "ack", "v": 1, "id", "name", "ok", "reason", "warnings", "seq"}``, and ``data`` when
  the command answers with some (``routine_start``: ``{"run": n}``, the routine's run number in
  the state's ``core.routine`` and ``core.last_routine``; ``calibration``: the file).
- ``state``, every 0.1 s once asked: ``{"type": "state", "v": 1, "you", "core", "robot", "log",
  "owners", "freshness_dropped"}``. ``core`` is the bus owner's status (None with the control
  core off), ``robot`` the robot state, ``log`` the run log's health, ``owners`` each connected
  commander's liveness (its worst gap among them).

Liveness (decision 3): a commander that owns a routine is gone when nothing on time has arrived
from it for ``WINDOW_S``. A frame is on time when its arrival minus its send time is no more than
``WINDOW_S`` past the running minimum of that difference since the routine started; a frame with
no usable send time never counts.
"""

from __future__ import annotations

import json
import math
from typing import Any

VERSION = 1
WINDOW_S = 0.5  # decision 3: the liveness window
FRESHNESS_MS = 250.0  # main's CONTROL_MAX_AGE_MS (hal/server/teleop_portal_signaling.py)
STATE_PERIOD_S = 0.1  # the state message's 10 Hz
HEARTBEAT_PERIOD_S = 0.1  # the tool's heartbeat: five in each window
MAX_LINE_BYTES = 64 * 1024  # one socket line

COMMANDS = (
    "stop", "release", "routine_start", "routine_stop", "state", "calibration", "calibration_void",
    "calibration_record", "routine_results",
)
RECORD_SECTIONS = ("types", "units")
MAX_RESULT_RUNS = 4  # a seek search's result is about 5 KB: four fit one socket line  # calibration_record writes these; joints are commissioning's
NEEDS_SEND_TIME = ("release", "routine_start")


def send_time(value: Any) -> float | None:
    """*value* as a usable send time in ms (a finite number, not a bool), or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def check_cmd(msg: dict[str, Any]) -> str | None:
    """Why a ``cmd`` is refused before it reaches the bus owner, or None if it is well formed."""
    v = msg.get("v")
    if v != VERSION or isinstance(v, bool):
        return f"unsupported version {v!r} (this HAL speaks {VERSION})"
    name = msg.get("name")
    if name not in COMMANDS:
        return f"unknown cmd {name!r}"
    if name == "routine_start":
        if not isinstance(msg.get("routine"), str):
            return "malformed: routine_start needs a routine name"
        if not isinstance(msg.get("args", {}), dict):
            return "malformed: routine_start args must be an object"
    if name == "state" and not isinstance(msg.get("on", True), bool):
        return "malformed: state's on must be true or false"
    if name == "calibration_void":
        for key, top in (("leg", 6), ("joint", 3)):
            value = msg.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= top:
                return f"malformed: calibration_void's {key} must be an integer 1..{top}"
    if name == "calibration_record":
        if msg.get("section") not in RECORD_SECTIONS:
            return f"malformed: calibration_record's section must be one of {list(RECORD_SECTIONS)}"
        if not isinstance(msg.get("key"), str) or not msg["key"]:
            return "malformed: calibration_record's key must be a non-empty string"
        if not isinstance(msg.get("record"), dict):
            return "malformed: calibration_record's record must be an object"
    if name == "routine_results":
        runs = msg.get("runs")
        if not isinstance(runs, list) or not runs or len(runs) > MAX_RESULT_RUNS or any(
            isinstance(r, bool) or not isinstance(r, int) for r in runs
        ):
            return f"malformed: routine_results' runs must be a list of 1 to {MAX_RESULT_RUNS} run numbers"
    return None


def cmd(name: str, cmd_id: str, sent_ms: float | None = None, **fields: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"type": "cmd", "v": VERSION, "id": cmd_id, "name": name}
    if sent_ms is not None:
        msg["sent_ms"] = sent_ms
    msg.update(fields)
    return msg


def heartbeat(sent_ms: float) -> dict[str, Any]:
    return {"type": "heartbeat", "v": VERSION, "sent_ms": sent_ms}


def hello(*, pid: int, tty: str | None, host: str, via: str) -> dict[str, Any]:
    return {"type": "hello", "v": VERSION, "pid": pid, "tty": tty, "host": host, "via": via}


def ack(
    cmd_id: Any,
    name: Any,
    ok: bool,
    reason: str | None = None,
    warnings: Any = (),
    seq: int | None = None,
    data: Any = None,
) -> dict[str, Any]:
    msg = {
        "type": "ack",
        "v": VERSION,
        "id": cmd_id,
        "name": name,
        "ok": bool(ok),
        "reason": reason,
        "warnings": list(warnings),
        "seq": seq,
    }
    if data is not None:
        msg["data"] = data
    return msg


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def dumps(msg: dict[str, Any]) -> str:
    """Compact JSON a browser's ``JSON.parse`` reads: a non-finite number goes out as null."""
    try:
        return json.dumps(msg, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(msg), separators=(",", ":"), allow_nan=False)
