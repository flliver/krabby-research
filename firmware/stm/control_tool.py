"""The SSH tool (P2 B5): a commander for the HAL's control socket, from a terminal.

    python -m firmware.stm.control_tool [--host ALIAS] status
    python -m firmware.stm.control_tool [--host ALIAS] watch
    python -m firmware.stm.control_tool [--host ALIAS] stop
    python -m firmware.stm.control_tool [--host ALIAS] release
    python -m firmware.stm.control_tool [--host ALIAS | --local] run zero-hold --duration S
    python -m firmware.stm.control_tool [--host ALIAS] log
    python -m firmware.stm.control_tool relay [--socket PATH]      (what ssh runs; not typed by hand)

Standard library and ``firmware.stm.control_msgs`` only, so it runs from a checkout on any Python
3.10 or later without the HAL's packages. The messages are ``control_msgs``'s; the HAL's side is
``control_socket.py``.

``--host ALIAS`` runs ``ssh -T -o BatchMode=yes ALIAS 'cd <checkout> && exec <python> -m
firmware.stm.control_tool relay --socket <path>'`` and talks through its stdin and stdout; the
relay only pipes bytes to the HAL's socket. ssh runs in a session of its own, so a Ctrl-C reaches
only this tool. Without ``--host`` the tool opens the socket itself (``--socket``, else
``$KRABBY_CONTROL_SOCKET``, else the bench's), and ``run`` then needs ``--local``: nothing watches
the link, and the routine ends at its time limit. ``--remote-checkout``, ``--remote-python`` and
``--socket`` override the bench's defaults for the remote command; ``$KRABBY_CONTROL_SSH``
replaces the ssh command (``ssh -T -o BatchMode=yes``) the alias and remote command are added to.

On connecting the tool sends ``hello``, then a ``heartbeat`` every ``HEARTBEAT_PERIOD_S`` from a
thread for the connection's whole life. ``release`` and ``run`` first send a ``state`` command,
wait for its ack, then wait 0.3 s more: the stream is ordered, so the HAL has the first heartbeat
before that command, and a command sent 0.3 s after the ack reaches it more than 0.3 s after the
first heartbeat on any link (the HAL's 250 ms baseline, measured on its own clock).

Exit codes: 0 success; 1 a refusal, a lost link, or a routine that ended other than by its
planned end; 2 a usage error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from firmware.stm import control_msgs as msgs

# The bench Orin's (CLAUDE.md, the bench runbook): the defaults the remote command is built from.
DEFAULT_CHECKOUT = "/home/nicks-bench-orin/krabby-hal/krabby-research"
DEFAULT_PYTHON = "/home/nicks-bench-orin/krabby-hal/venv/bin/python"
DEFAULT_SOCKET = "/run/krabby-bench-hal/control.sock"
SOCKET_ENV = "KRABBY_CONTROL_SOCKET"
SSH_ENV = "KRABBY_CONTROL_SSH"
SSH_DEFAULT = ("ssh", "-T", "-o", "BatchMode=yes")

BASELINE_WAIT_S = 0.3  # after the state ack, before the first release or routine_start
ACK_TIMEOUT_S = 5.0
CTRL_C_ACK_S = 1.0  # how long Ctrl-C waits for routine_stop's ack
ZERO_HOLD_MAX_LIMIT_S = 900.0  # routines.ZeroHold.max_limit_s
LIMIT_MARGIN_S = 2.0  # the bus owner's time limit sits this far past the planned end
REDRAW = "\x1b[H\x1b[J"  # watch: home the cursor, clear below

NODE_FAULT_FLAGS = ("NO_CONFIG", "CMD_TIMEOUT", "FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID")
JOINT_FAULT_KEYS = ("fault", "driver_fault", "pot_stuck")


# --- the ssh command -------------------------------------------------------------------------


def ssh_argv(
    host: str,
    checkout: str | None,
    python: str | None,
    socket_path: str | None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """The command that reaches *host*'s relay: the ssh command (``$KRABBY_CONTROL_SSH`` or
    ``ssh -T -o BatchMode=yes``), the alias, and the remote command as one argument."""
    environ = os.environ if environ is None else environ
    prefix = shlex.split(environ[SSH_ENV]) if environ.get(SSH_ENV) else list(SSH_DEFAULT)
    remote = (
        f"cd {shlex.quote(checkout or DEFAULT_CHECKOUT)} && exec {shlex.quote(python or DEFAULT_PYTHON)} "
        f"-m firmware.stm.control_tool relay --socket {shlex.quote(socket_path or DEFAULT_SOCKET)}"
    )
    return [*prefix, host, remote]


# --- the connection --------------------------------------------------------------------------


class Link:
    """One connection to the HAL's control socket (directly, or through an ssh relay): the reader
    thread, the heartbeat thread, and commands that wait for their ``ack``."""

    def __init__(
        self,
        reader: Any,
        write: Callable[[bytes], None],
        close: Callable[[], None],
        via: str,
    ) -> None:
        self.via = via
        self._reader = reader
        self._write = write
        self._close = close
        self._send_lock = threading.Lock()
        self._cv = threading.Condition()
        self._acks: dict[str, dict[str, Any]] = {}
        self._state: dict[str, Any] | None = None
        self._state_seq = 0
        self._state_rx = 0.0
        self.closed = False
        self._stop = threading.Event()
        self._ids = itertools.count(1)

    # -- opening --

    @classmethod
    def open_socket(cls, path: str) -> "Link":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
        except OSError:
            sock.close()
            raise

        def close() -> None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

        return cls(sock.makefile("rb"), sock.sendall, close, "local").start()

    @classmethod
    def open_ssh(cls, argv: Sequence[str]) -> "Link":
        # Its own session: a Ctrl-C at the terminal reaches this tool only, which then ends the
        # routine itself (routine_stop) instead of leaving it to the link's death.
        proc = subprocess.Popen(
            list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
        )

        def write(data: bytes) -> None:
            proc.stdin.write(data)
            proc.stdin.flush()

        def close() -> None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()

        return cls(proc.stdout, write, close, "relay").start()

    def start(self) -> "Link":
        """Send ``hello`` and the first heartbeat, then start reading and heartbeating."""
        threading.Thread(target=self._read, name="control-tool-read", daemon=True).start()
        try:
            tty = os.ttyname(0)
        except (OSError, ValueError):
            tty = None
        self.send(msgs.hello(pid=os.getpid(), tty=tty, host=socket.gethostname(), via=self.via))
        self.send(msgs.heartbeat(time.time() * 1000.0))  # before any command: see the module docstring
        threading.Thread(target=self._beat, name="control-tool-heartbeat", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._close()

    # -- the threads --

    def _read(self) -> None:
        try:
            while True:
                line = self._reader.readline(msgs.MAX_LINE_BYTES + 1)
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                now = time.monotonic()
                with self._cv:
                    if msg.get("type") == "ack":
                        msg["_rx"] = now
                        self._acks[str(msg.get("id"))] = msg
                    elif msg.get("type") == "state":
                        self._state = msg
                        self._state_seq += 1
                        self._state_rx = now
                    else:
                        continue
                    self._cv.notify_all()
        except (OSError, ValueError):
            pass
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def _beat(self) -> None:
        next_at = time.monotonic() + msgs.HEARTBEAT_PERIOD_S
        while not self._stop.wait(max(0.0, next_at - time.monotonic())):
            if not self.send(msgs.heartbeat(time.time() * 1000.0)):
                return
            next_at += msgs.HEARTBEAT_PERIOD_S
            if next_at < time.monotonic():  # fell behind: no catch-up burst
                next_at = time.monotonic() + msgs.HEARTBEAT_PERIOD_S

    # -- sending --

    def send(self, msg: dict[str, Any]) -> bool:
        data = (msgs.dumps(msg) + "\n").encode()
        with self._send_lock:
            try:
                self._write(data)
            except (OSError, ValueError):  # a closed pipe or socket
                with self._cv:
                    self.closed = True
                    self._cv.notify_all()
                return False
        return True

    def request(self, name: str, timeout: float = ACK_TIMEOUT_S, **fields: Any) -> dict[str, Any] | None:
        """Send one command and wait for its ack: the ack, or None (no answer in time, or the
        connection closed)."""
        cmd_id = f"t{next(self._ids)}"
        if not self.send(msgs.cmd(name, cmd_id, time.time() * 1000.0, **fields)):
            return None
        with self._cv:
            self._cv.wait_for(lambda: cmd_id in self._acks or self.closed, timeout)
            return self._acks.pop(cmd_id, None)

    def timed(self, name: str, **fields: Any) -> dict[str, Any] | None:
        """*name* (``release`` or ``routine_start``) once the HAL's baseline is old enough: a
        ``state`` command first, its ack, then 0.3 s more. A "no baseline yet" refusal is
        retried once after 0.3 s."""
        ack = self.request("state")
        if ack is None or not ack.get("ok"):
            return ack
        time.sleep(BASELINE_WAIT_S)
        ack = self.request(name, **fields)
        if ack is not None and not ack.get("ok") and str(ack.get("reason")).startswith("no baseline yet"):
            time.sleep(BASELINE_WAIT_S)
            ack = self.request(name, **fields)
        return ack

    def wait_state(self, after_seq: int, timeout: float) -> tuple[int, dict[str, Any], float] | None:
        """The newest ``state`` newer than *after_seq*: ``(seq, state, monotonic arrival)``."""
        with self._cv:
            self._cv.wait_for(lambda: self._state_seq > after_seq or self.closed, timeout)
            if self._state_seq > after_seq and self._state is not None:
                return self._state_seq, self._state, self._state_rx
        return None


# --- what the tool prints --------------------------------------------------------------------


def _num(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def board_line(board: Mapping[str, Any]) -> str:
    """One board: its bus, its health (a board not heard, or not heard from lately, says so with
    its age), a reboot, any fault, and each joint's position, applied duty and current."""
    present = board.get("present")
    age = board.get("telemetry_age_s")
    if not present:
        health = "ABSENT"
    elif board.get("stale"):
        health = "STALE" if age is None else f"STALE {age:.1f}s"
    else:
        health = "ok"
    flags = board.get("node_flags") or {}
    joints = board.get("joints") or []
    faults = [name for name in NODE_FAULT_FLAGS if flags.get(name)]
    for joint in joints:
        faults += [f"{joint.get('name')}:{key}" for key in JOINT_FAULT_KEYS if joint.get(key)]
    if present and flags.get("READY") is False and not faults:
        faults.append("not READY")
    parts = [f"  leg {board.get('leg_id')} {board.get('bus') or '-':<6} {health:<12}"]
    uptime = board.get("uptime_ms")
    parts.append(f"up {_num(None if uptime is None else uptime / 1000.0, '.0f')}s")
    for joint in joints:
        parts.append(
            f"{joint.get('name')} {_num(joint.get('position'), '.2f')} "
            f"{_num(joint.get('duty'), '+.2f')} {_num(joint.get('current_ma'), 'd')}mA"
        )
    if board.get("rebooted"):
        parts.append(f"REBOOTED x{board.get('reboots')}")
    if faults:
        parts.append("FAULT " + " ".join(faults))
    return "  ".join(parts)


def _board_lines(state: Mapping[str, Any]) -> list[str]:
    robot = state.get("robot")
    if not robot:
        return ["  no robot state (the HAL has no board SDK)"]
    return [board_line(b) for b in robot.get("boards") or []]


def planned_left_s(routine: Mapping[str, Any]) -> float | None:
    """Seconds to the routine's planned end, for a routine with a ``hold_s``; None otherwise."""
    hold = (routine.get("args") or {}).get("hold_s")
    limit, left = routine.get("limit_s"), routine.get("time_left_s")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (hold, limit, left)):
        return None
    return max(0.0, hold - (limit - left))


def _routine_text(routine: Mapping[str, Any] | None, you: Any) -> str:
    if not routine:
        return "none"
    owner = routine.get("owner")
    text = f"{routine.get('name')} {json.dumps(routine.get('args') or {})} owner {owner}"
    if owner == you:
        text += " (you)"
    planned = planned_left_s(routine)
    if planned is not None:
        text += f", {planned:.1f} s left"
    return text + f", {_num(routine.get('time_left_s'), '.1f')} s to its {_num(routine.get('limit_s'), 'g')} s limit"


def _latch_text(core: Mapping[str, Any]) -> str:
    latch = core.get("latch")
    if core.get("mode") != "stopped" or not latch:
        return "none"
    return f"Stopped by {latch.get('source')}: {latch.get('reason')} ({_num(latch.get('age_s'), '.1f')} s ago)"


def _confirmed_text(core: Mapping[str, Any]) -> str:
    confirmed = core.get("confirmed_off") or {}
    text = str(confirmed.get("state"))
    if confirmed.get("warning"):
        text += f" - {confirmed['warning']}"
    return text


def _log_text(state: Mapping[str, Any]) -> str:
    log = state.get("log") or {}
    if not log:
        return "none"
    text = str(log.get("state"))
    if log.get("reason"):
        text += f" ({log['reason']})"
    if log.get("dir"):
        text += f", dir {log['dir']}"
    if log.get("events_written") is not None:
        text += f", {log.get('events_written')} events written, {log.get('events_dropped', 0)} dropped"
    return text


def status_lines(state: Mapping[str, Any]) -> list[str]:
    """What ``status`` prints for one ``state`` message."""
    core = state.get("core")
    lines = []
    if core is None:
        lines.append("mode: control core off (the HAL runs without --control-core: every command but state is refused)")
    else:
        lines.append(f"mode: {core.get('mode')}")
        if core.get("failed"):
            lines.append(f"failed: {core['failed']}")
        lines.append(f"routine: {_routine_text(core.get('routine'), state.get('you'))}")
        lines.append(f"latch: {_latch_text(core)}")
        lines.append(f"confirmed-off: {_confirmed_text(core)}")
    boards = (state.get("robot") or {}).get("boards") or []
    absent = sum(1 for b in boards if not b.get("present"))
    stale = sum(1 for b in boards if b.get("present") and b.get("stale"))
    lines.append(f"boards: {len(boards) - absent} of {len(boards)} present, {stale} stale")
    lines += _board_lines(state)
    lines.append(f"log: {_log_text(state)}")
    return lines


def grid_lines(state: Mapping[str, Any], state_age_s: float | None = None) -> list[str]:
    """What ``watch`` redraws for one ``state`` message: a header and a row for every board."""
    core = state.get("core")
    log = state.get("log") or {}
    age = "" if state_age_s is None else f"  |  state {state_age_s:.1f} s old"
    if state_age_s is not None and state_age_s > 1.0:
        age += " (no state from the HAL)"
    if core is None:
        head = "control core off"
        lines = [f"{head}  |  log: {log.get('state')}{age}"]
    else:
        lines = [
            f"mode: {core.get('mode')}  |  confirmed-off: {_confirmed_text(core)}  |  log: {log.get('state')}{age}",
            f"routine: {_routine_text(core.get('routine'), state.get('you'))}  |  latch: {_latch_text(core)}",
        ]
    return lines + _board_lines(state)


# --- the commands ----------------------------------------------------------------------------


def _say(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    try:
        stream.write(text + "\n")
        stream.flush()
    except (OSError, ValueError):
        pass


def report_ack(name: str, ack: dict[str, Any] | None) -> int:
    """Print an ack as the command's result; the exit code (0 accepted, 1 refused or no answer)."""
    if ack is None:
        _say(f"{name}: no answer from the HAL (the connection closed or timed out)", err=True)
        return 1
    warnings = "".join(f" (warning: {w})" for w in ack.get("warnings") or [])
    if ack.get("ok"):
        _say(f"{name}: ok{warnings}")
        return 0
    _say(f"{name}: refused: {ack.get('reason')}{warnings}", err=True)
    return 1


def _first_state(link: Link) -> dict[str, Any] | None:
    """Ask for ``state`` and return the first one; None (after printing why) if none comes."""
    ack = link.request("state")
    if ack is None or not ack.get("ok"):
        report_ack("state", ack)
        return None
    got = link.wait_state(0, ACK_TIMEOUT_S)
    if got is None:
        _say("state: the HAL sent no state", err=True)
        return None
    return got[1]


def cmd_status(link: Link) -> int:
    state = _first_state(link)
    if state is None:
        return 1
    _say("\n".join(status_lines(state)))
    return 0


def cmd_log(link: Link) -> int:
    state = _first_state(link)
    if state is None:
        return 1
    directory = (state.get("log") or {}).get("dir")
    if not directory:
        _say(f"log: the HAL has no run log directory ({_log_text(state)})", err=True)
        return 1
    _say(str(directory))
    return 0


def cmd_watch(link: Link) -> int:
    """A live grid from the 10 Hz state. It owns nothing, so Ctrl-C sends nothing."""
    ack = link.request("state")
    if ack is None or not ack.get("ok"):
        return report_ack("state", ack)
    seq, last, last_rx = 0, None, 0.0
    try:
        while True:
            got = link.wait_state(seq, 0.5)
            if got is not None:
                seq, last, last_rx = got
            elif link.closed:
                _say("watch: the connection closed", err=True)
                return 1
            if last is not None:
                _say(REDRAW + "\n".join(grid_lines(last, time.monotonic() - last_rx)))
    except KeyboardInterrupt:
        _say("")
        return 0


def cmd_run_zero_hold(link: Link, duration_s: float) -> int:
    """Start zero-hold and stay with it. Ctrl-C sends ``routine_stop`` (which latches Stopped)."""
    limit_s = duration_s + LIMIT_MARGIN_S
    try:
        ack = link.timed("routine_start", routine="zero_hold", args={"hold_s": duration_s}, limit_s=limit_s)
        if ack is None or not ack.get("ok"):
            return report_ack("run zero-hold", ack)
        acked_at = ack["_rx"]
        _say(f"zero_hold started: {duration_s:g} s planned, its time limit {limit_s:g} s")
        seq, seen_running, last_said = 0, False, 0.0
        while True:
            got = link.wait_state(seq, 0.5)
            if got is None:
                if link.closed:
                    _say("run: the connection closed; the HAL ends the routine within 0.5 s of its last heartbeat", err=True)
                    return 1
                continue
            seq, state, rx = got
            if rx < acked_at:
                continue
            core = state.get("core") or {}
            routine = core.get("routine")
            if routine and routine.get("owner") == state.get("you"):
                seen_running = True
                now = time.monotonic()
                if now - last_said >= 1.0:
                    left = planned_left_s(routine)
                    _say(f"zero_hold: {'?' if left is None else format(left, '.0f')} s left")
                    last_said = now
                continue
            # No routine of ours in this state. One built before the routine started and sent
            # after its ack would say the same, so it only counts once we saw the routine, or
            # a second has passed.
            if not seen_running and rx - acked_at < 1.0:
                continue
            if core.get("mode") == "teleop":
                _say("zero_hold: planned end")
                return 0
            _say(f"zero_hold ended: {_end_reason(core)}", err=True)
            return 1
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C doesn't cut the stop short
        return _ctrl_c(link)


def _end_reason(core: Mapping[str, Any]) -> str:
    latch = core.get("latch")
    if core.get("mode") == "stopped" and latch:
        return f"Stopped: {latch.get('reason')}"
    if core.get("failed"):
        return f"failed: {core['failed']}"
    return f"mode {core.get('mode')}"


def _ctrl_c(link: Link) -> int:
    ack = link.request("routine_stop", timeout=CTRL_C_ACK_S)
    if ack is None:
        _say("run: Ctrl-C: no answer to routine_stop; the HAL ends the routine when this connection does", err=True)
        return 1
    if not ack.get("ok"):
        _say(f"run: Ctrl-C: routine_stop refused: {ack.get('reason')}", err=True)
        return 1
    reason = "routine_stop from this tool"
    # Further Ctrl-Cs are ignored here, so the wait for the ended state has a deadline: if a
    # release follows at once, no state ever shows the routine stopped.
    deadline = time.monotonic() + CTRL_C_ACK_S
    got = link.wait_state(0, 0.3)
    while got is not None and time.monotonic() < deadline:
        core = got[1].get("core") or {}
        if got[2] > ack["_rx"] and not core.get("routine") and core.get("mode") == "stopped":
            reason = _end_reason(core)
            break
        got = link.wait_state(got[0], 0.3)
    _say(f"run: Ctrl-C: routine_stop accepted; the routine ended, {reason}", err=True)
    return 1


# --- the relay -------------------------------------------------------------------------------


def _write_all(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data) :]


def relay(socket_path: str) -> int:
    """Pipe stdin to the HAL's socket and the socket to stdout, byte for byte, adding nothing.
    stdin's EOF (ssh went away) closes the socket at once; the socket closing ends the relay."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(socket_path)
    except OSError as exc:
        sock.close()
        _say(f"relay: cannot connect to {socket_path}: {exc}", err=True)
        return 1

    def hang_up() -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def up() -> None:
        try:
            while True:
                data = os.read(0, 65536)
                if not data:
                    break
                sock.sendall(data)
        except OSError:
            pass
        hang_up()

    threading.Thread(target=up, name="relay-up", daemon=True).start()
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            _write_all(1, data)
    except OSError:
        pass
    hang_up()
    sock.close()
    return 0


# --- the command line ------------------------------------------------------------------------


def _add_common(parser: argparse.ArgumentParser, *, sub: bool) -> None:
    """The connection options, accepted before or after the command (the command's copies don't
    set a default, so they can't overwrite what came first)."""
    unset = argparse.SUPPRESS if sub else None
    parser.add_argument("--host", metavar="ALIAS", default=unset, help="reach the HAL through ssh to ALIAS")
    parser.add_argument("--socket", metavar="PATH", default=unset, help="the control socket (on the remote side with --host)")
    parser.add_argument("--remote-checkout", metavar="DIR", default=unset, help=f"default {DEFAULT_CHECKOUT}")
    parser.add_argument("--remote-python", metavar="PYTHON", default=unset, help=f"default {DEFAULT_PYTHON}")
    parser.add_argument("--local", action="store_true", default=argparse.SUPPRESS if sub else False,
                        help="run: talk to the socket directly, with no link watch")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m firmware.stm.control_tool", description=__doc__.split("\n\n")[0])
    _add_common(parser, sub=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, text in (
        ("status", "print one state: mode, owner, routine, latch, confirmed-off, boards, log"),
        ("watch", "a live grid of every board, from the 10 Hz state (Ctrl-C exits)"),
        ("stop", "STOP: end any routine and latch Stopped"),
        ("release", "release the Stopped latch, to teleop"),
        ("log", "print the run log's directory"),
    ):
        _add_common(commands.add_parser(name, help=text, description=text), sub=True)
    run = commands.add_parser("run", help="run a routine in the foreground (Ctrl-C stops it, latched)")
    _add_common(run, sub=True)
    run.add_argument("routine", choices=["zero-hold"])
    run.add_argument("--duration", type=float, required=True, metavar="S", help="seconds to hold zero")
    relay_parser = commands.add_parser("relay", help="what ssh runs: pipe stdin and stdout to the socket")
    relay_parser.add_argument("--socket", metavar="PATH", default=argparse.SUPPRESS)
    return parser


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "relay":
        return args
    if args.host and args.local:
        parser.error("--host and --local exclude each other")
    if args.command == "run":
        if not (math.isfinite(args.duration) and args.duration > 0):
            parser.error(f"--duration must be a finite number of seconds above 0, got {args.duration!r}")
        if args.duration + LIMIT_MARGIN_S > ZERO_HOLD_MAX_LIMIT_S:
            parser.error(
                f"--duration {args.duration:g} s is too long: its time limit ({LIMIT_MARGIN_S:g} s past it) "
                f"may not pass zero-hold's maximum, {ZERO_HOLD_MAX_LIMIT_S:g} s"
            )
        if not args.host and not args.local:
            parser.error(
                "run needs --host ALIAS (through ssh, whose link the HAL watches) or --local "
                "(straight to the socket, with no link watch: the routine ends at its time limit)"
            )
    return args


def socket_path_for(args: argparse.Namespace) -> str:
    if args.socket:
        return args.socket
    if getattr(args, "host", None):
        return DEFAULT_SOCKET  # the remote side's; this machine's environment says nothing about it
    return os.environ.get(SOCKET_ENV) or DEFAULT_SOCKET


def connect(args: argparse.Namespace) -> Link | None:
    try:
        if args.host:
            return Link.open_ssh(ssh_argv(args.host, args.remote_checkout, args.remote_python, args.socket))
        return Link.open_socket(socket_path_for(args))
    except OSError as exc:
        where = f"ssh to {args.host}" if args.host else socket_path_for(args)
        _say(f"control_tool: cannot connect ({where}): {exc}", err=True)
        return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "relay":
        return relay(socket_path_for(args))
    if args.command == "run" and args.local:
        _say("local: no link watch, ends at its time limit")
    link = connect(args)
    if link is None:
        return 1
    try:
        if args.command == "status":
            return cmd_status(link)
        if args.command == "watch":
            return cmd_watch(link)
        if args.command == "log":
            return cmd_log(link)
        if args.command == "stop":
            return report_ack("stop", link.request("stop"))
        if args.command == "release":
            return report_ack("release", link.timed("release"))
        return cmd_run_zero_hold(link, args.duration)
    except KeyboardInterrupt:
        return 1
    finally:
        link.close()


if __name__ == "__main__":
    raise SystemExit(main())
