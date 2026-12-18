"""The SSH tool (P2 B5): a commander for the HAL's control socket, from a terminal.

    python -m firmware.stm.control_tool [--host ALIAS] status
    python -m firmware.stm.control_tool [--host ALIAS] watch
    python -m firmware.stm.control_tool [--host ALIAS] stop
    python -m firmware.stm.control_tool [--host ALIAS] release
    python -m firmware.stm.control_tool [--host ALIAS | --local] run zero-hold --duration S
    python -m firmware.stm.control_tool [--host ALIAS] log
    python -m firmware.stm.control_tool [--host ALIAS | --local] commission LEG JOINT --type sla08|yh8 [--vref MV]
    python -m firmware.stm.control_tool [--host ALIAS] cal show
    python -m firmware.stm.control_tool [--host ALIAS] cal void LEG JOINT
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

Every write has a deadline (a heartbeat's is its period; a command's is its ack timeout): a
stalled ssh or socket never holds the tool, its Ctrl-C or its exit.

``run`` reads every ``state`` in order on the reader thread, so a burst after a stall can't hide
one: the routine has ended at the first state after its start with no routine of ours, or with
the bus owner failed (a failed owner's state can still show the routine). A return
to teleop there is the planned end only if the last state that showed the routine had it due
within ``PLANNED_END_SLACK_S``: a stop and a release between two states the tool saw (or states
the HAL dropped while the tool wasn't reading) end in teleop too. Ctrl-C sends ``routine_stop``
only once ``routine_start`` was accepted and while the routine hasn't ended (the HAL takes it only
from the routine's owner); before that the tool sends nothing more and closes its link, which ends
this connection's routine if it started. If ``routine_stop`` is refused because the routine had
just ended, the tool waits up to ``CTRL_C_ACK_S`` for the state that shows it and reports that end
(exit 0 for the planned end). With no state for ``NO_STATE_S`` it says so, and once
the routine's time limit has passed with no state it gives up (exit 1).

``commission`` (P3a A6) runs the ``commission`` routine's pulse phase, prints the pot, hall and
current through each pulse, asks which joint moved and whether + extended (a + that retracted
pulses again with reversal 1), and on a confirm runs its save phase, which saves the board's
config, reads it back and writes the joint's record. It refuses to ask when a pulse left the
count still, and stops when + extends but the count falls. ``cal show`` prints the calibration
file as the HAL loaded it; ``cal void`` removes one joint's record, after a confirm, so the
joint gets zero until it is commissioned again.

Exit codes: 0 success; 1 a refusal, a lost link, or a routine that ended other than by its
planned end; 2 a usage error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import select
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
PLANNED_END_SLACK_S = 0.5  # run: a return to teleop is the planned end only this near it
NO_STATE_S = 1.0  # run: no state for this long is said
GIVE_UP_S = 3.0  # run: with no state, give up this long after the routine's time limit
CLOSE_LOCK_S = 1.0  # close() waits this long for a write in flight
REDRAW = "\x1b[H\x1b[J"  # watch: home the cursor, clear below

# A board's faults are the HAL's (bus_owner._FAULT_FLAGS, _JOINT_FAULTS). NO_CONFIG is shown, not
# as a fault; CMD_TIMEOUT is set whenever no stream runs, so it isn't shown.
NODE_FAULT_FLAGS = ("FAULT_LATCHED", "SENSOR_ERROR", "NODE_INVALID")
NODE_NOTE_FLAGS = ("NO_CONFIG",)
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


def deadline_writer(
    write_some: Callable[[memoryview], int], wait_writable: Callable[[float], Any]
) -> Callable[[bytes, float], bool]:
    """A write with a deadline over a non-blocking pipe or socket: True once all of the data is
    out; False if none of it went by the deadline (the link is stalled, and the message is
    dropped). A message cut part-way would break the line protocol, so that raises OSError, and
    the link counts as closed."""

    def write(data: bytes, deadline: float) -> bool:
        view = memoryview(data)
        while True:
            try:
                view = view[write_some(view) :]
            except BlockingIOError:
                pass
            if not view:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if len(view) == len(data):
                    return False
                raise OSError("the link stalled part-way through a message")
            wait_writable(remaining)

    return write


class Link:
    """One connection to the HAL's control socket (directly, or through an ssh relay): the reader
    thread, the heartbeat thread, and commands that wait for their ``ack``."""

    def __init__(
        self,
        reader: Any,
        write: Callable[[bytes, float], bool],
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
        self._watch: Callable[[dict[str, Any], float], None] | None = None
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
        return cls.over_socket(sock, "local").start()

    @classmethod
    def over_socket(cls, sock: socket.socket, via: str) -> "Link":
        """A link over a connected stream socket (not started)."""

        def close() -> None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

        write = deadline_writer(
            lambda view: sock.send(view, socket.MSG_DONTWAIT),
            lambda timeout: select.select([], [sock], [], timeout),
        )
        return cls(sock.makefile("rb"), write, close, via)

    @classmethod
    def open_ssh(cls, argv: Sequence[str]) -> "Link":
        # Its own session: a Ctrl-C at the terminal reaches this tool only, which then ends the
        # routine itself (routine_stop) instead of leaving it to the link's death.
        proc = subprocess.Popen(
            list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
        )
        return cls.over_process(proc, "relay").start()

    @classmethod
    def over_process(cls, proc: subprocess.Popen, via: str) -> "Link":
        """A link over a process's stdin and stdout (not started). Writes go straight to its stdin's
        descriptor, made non-blocking, never through the file object's buffer."""
        fd = proc.stdin.fileno()
        os.set_blocking(fd, False)

        def close() -> None:
            try:
                proc.stdin.close()  # its buffer is never used, so this doesn't block
            except OSError:
                pass
            try:
                proc.wait(1.0)
            except subprocess.TimeoutExpired:
                proc.kill()  # a stopped ssh doesn't see its stdin close
                proc.wait()
            proc.stdout.close()

        write = deadline_writer(
            lambda view: os.write(fd, view),
            lambda timeout: select.select([], [fd], [], timeout),
        )
        return cls(proc.stdout, write, close, via)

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
        # A write in flight holds the send lock for at most its deadline (a heartbeat's: its period).
        locked = self._send_lock.acquire(timeout=CLOSE_LOCK_S)
        try:
            self._close()
        finally:
            if locked:
                self._send_lock.release()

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
                    if self._watch is not None:
                        self._watch(msg, now)
                    self._cv.notify_all()
        except (OSError, ValueError):
            pass
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def _beat(self) -> None:
        next_at = time.monotonic() + msgs.HEARTBEAT_PERIOD_S
        while not self._stop.wait(max(0.0, next_at - time.monotonic())):
            # A stalled link drops the beat (the HAL judges the gap); a closed one ends the thread.
            self.send(msgs.heartbeat(time.time() * 1000.0), timeout=msgs.HEARTBEAT_PERIOD_S)
            if self.closed:
                return
            next_at += msgs.HEARTBEAT_PERIOD_S
            if next_at < time.monotonic():  # fell behind: no catch-up burst
                next_at = time.monotonic() + msgs.HEARTBEAT_PERIOD_S

    # -- sending --

    def send(self, msg: dict[str, Any], timeout: float = ACK_TIMEOUT_S) -> bool:
        """Write *msg* within *timeout*: False if it couldn't be (the link is stalled or closed)."""
        data = (msgs.dumps(msg) + "\n").encode()
        deadline = time.monotonic() + timeout
        if not self._send_lock.acquire(timeout=max(0.0, timeout)):
            return False
        try:
            if self._stop.is_set():
                return False
            return self._write(data, deadline)
        except (OSError, ValueError):  # a closed pipe or socket
            with self._cv:
                self.closed = True
                self._cv.notify_all()
            return False
        finally:
            self._send_lock.release()

    def request(self, name: str, timeout: float = ACK_TIMEOUT_S, **fields: Any) -> dict[str, Any] | None:
        """Send one command and wait for its ack: the ack, or None (it couldn't be sent, no
        answer in time, or the connection closed)."""
        deadline = time.monotonic() + timeout
        cmd_id = f"t{next(self._ids)}"
        if not self.send(msgs.cmd(name, cmd_id, time.time() * 1000.0, **fields), timeout):
            return None
        with self._cv:
            self._cv.wait_for(lambda: cmd_id in self._acks or self.closed, max(0.0, deadline - time.monotonic()))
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

    # -- reading --

    def watch(self, feed: Callable[[dict[str, Any], float], None] | None) -> None:
        """Have *feed* see every ``ack`` and ``state`` in order, with its arrival, on the reader
        thread (under the link's lock: it must not call the link)."""
        with self._cv:
            self._watch = feed

    def wait_for(self, predicate: Callable[[], bool], timeout: float) -> bool:
        """Wait until *predicate* (checked under the link's lock) holds or the link closes; its
        value then."""
        with self._cv:
            self._cv.wait_for(lambda: predicate() or self.closed, timeout)
            return bool(predicate())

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
    notes = [name for name in NODE_NOTE_FLAGS if flags.get(name)]
    if present and flags.get("READY") is False:
        notes.append("not READY")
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
    if notes:
        parts.append("(" + ", ".join(notes) + ")")
    return "  ".join(parts)


def owner_text(owner: Mapping[str, Any], you: Any) -> str:
    """One commander the HAL knows: who and where, its link's worst gap, and for a local tool
    that nothing watches its terminal's link (answer 3)."""
    name = owner.get("owner")
    info = owner.get("info") or {}
    text = f"{name}{' (you)' if name == you else ''}"
    where = [str(info["via"])] if info.get("via") else []
    where += [f"{key} {info[key]}" for key in ("host", "pid", "tty") if info.get(key) is not None]
    where += [f"{key} {value}" for key, value in info.items() if key not in ("via", "host", "pid", "tty") and value is not None]
    if where:
        text += ": " + ", ".join(where)
    text += f"; connected {_num(owner.get('connected_s'), '.0f')} s, worst gap {_num(owner.get('worst_gap_s'), '.2f')} s"
    if info.get("via") == "local":
        text += "; local: no link watch, ends at its time limit"
    return text


def _owner_lines(state: Mapping[str, Any]) -> list[str]:
    owners = state.get("owners") or []
    if not owners:
        return ["owners: none"]
    return [f"owner {owner_text(o, state.get('you'))}" for o in owners]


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
    lines += _owner_lines(state)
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
    return lines + _owner_lines(state) + _board_lines(state)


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


class RoutineWatch:
    """What ``run`` needs from the stream, fed every ``ack`` and ``state`` in order on the reader
    thread (``Link.watch``), so a burst after a stall can't hide a state: routine_start's accepted
    ack, the newest state that shows our routine, and the first state after the start with no
    routine of ours, or with the bus owner failed (its end)."""

    def __init__(self) -> None:
        self.started_rx: float | None = None  # routine_start's accepted ack's arrival
        self.running: dict[str, Any] | None = None  # the newest state that shows our routine
        self.end: dict[str, Any] | None = None  # the first state after the start with none
        self.last_state_rx: float | None = None

    def feed(self, msg: dict[str, Any], rx: float) -> None:
        if msg.get("type") == "ack":
            if msg.get("name") == "routine_start" and msg.get("ok") and self.started_rx is None:
                self.started_rx = rx
            return
        self.last_state_rx = rx
        if self.started_rx is None or self.end is not None:
            return
        core = msg.get("core") or {}
        routine = core.get("routine")
        if core.get("mode") == "failed":  # the bus owner failed: the routine is over, whatever it shows
            self.end = msg
            return
        if routine and routine.get("owner") == msg.get("you"):
            self.running = msg
            return
        # A state built just before the routine started can follow its ack. Until the routine
        # shows, only a Stopped state counts (routines start only in teleop), or one a second on.
        if self.running is None and core.get("mode") != "stopped" and rx - self.started_rx < 1.0:
            return
        self.end = msg


def run_outcome(watch: RoutineWatch, duration_s: float) -> tuple[bool, str]:
    """``(planned, what to print)`` once *watch* has seen the routine end."""
    core = (watch.end or {}).get("core") or {}
    if core.get("mode") != "teleop":
        return False, _end_reason(core)
    if watch.running is None:
        left: float | None = duration_s
    else:
        left = planned_left_s((watch.running.get("core") or {}).get("routine") or {})
    if left is not None and left <= PLANNED_END_SLACK_S:
        return True, "planned end"
    early = "" if left is None else f" {left:.1f} s before its planned end"
    return False, (
        f"it ended{early}, and the HAL is in teleop again: it was stopped and released between "
        "the states this tool saw (status or the run log says how)"
    )


def cmd_run_zero_hold(link: Link, duration_s: float) -> int:
    """Start zero-hold and stay with it until it ends (the module docstring says how that's read,
    and what Ctrl-C does)."""
    limit_s = duration_s + LIMIT_MARGIN_S
    watch = RoutineWatch()
    link.watch(watch.feed)
    started = False
    try:
        ack = link.timed("routine_start", routine="zero_hold", args={"hold_s": duration_s}, limit_s=limit_s)
        if ack is None or not ack.get("ok"):
            return report_ack("run zero-hold", ack)
        started = True
        _say(f"zero_hold started: {duration_s:g} s planned, its time limit {limit_s:g} s")
        if not _follow(link, watch, limit_s, ack["_rx"]):
            return 1
        planned, text = run_outcome(watch, duration_s)
        if planned:
            _say(f"zero_hold: {text}")
            return 0
        _say(f"zero_hold ended: {text}", err=True)
        return 1
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C doesn't cut the stop short
        if not started:
            _say(
                "run: Ctrl-C before routine_start was answered: nothing more is sent; the link "
                "closes, which ends this connection's routine if it started",
                err=True,
            )
            return 1
        return _ctrl_c(link, watch, duration_s)


def _follow(link: Link, watch: RoutineWatch, limit_s: float, acked_at: float) -> bool:
    """Wait for *watch* to see the routine end, printing the time left each second: True once it
    has; False (after saying why) if the connection closed, or the routine's time limit has
    passed without its end."""
    last_said, quiet_said = 0.0, False
    give_up_at = acked_at + limit_s + GIVE_UP_S
    while not link.wait_for(lambda: watch.end is not None, 0.25):
        if link.closed:
            _say("run: the connection closed; the HAL ends the routine within 0.5 s of its last heartbeat", err=True)
            return False
        now = time.monotonic()
        quiet = now - max(acked_at, watch.last_state_rx or 0.0)
        if now >= give_up_at:
            if quiet >= NO_STATE_S:
                _say(
                    f"run: no state from the HAL for {quiet:.0f} s, and the routine's time limit has "
                    "passed: the HAL has ended it (status or the run log says how)",
                    err=True,
                )
            else:
                _say("run: the HAL still shows the routine past its time limit", err=True)
            return False
        if quiet >= NO_STATE_S:
            if not quiet_said:
                _say(f"run: no state from the HAL for {quiet:.0f} s (the link may be stalled)", err=True)
                quiet_said = True
            continue
        quiet_said = False
        running = watch.running
        if running is not None and now - last_said >= 1.0:
            routine = (running.get("core") or {}).get("routine") or {}
            left = planned_left_s(routine)
            if left is not None:
                _say(f"{routine.get('name')}: {left:.0f} s left")
            last_said = now
    return True


def _end_reason(core: Mapping[str, Any]) -> str:
    latch = core.get("latch")
    if core.get("mode") == "stopped" and latch:
        return f"Stopped: {latch.get('reason')}"
    if core.get("failed"):
        return f"failed: {core['failed']}"
    return f"mode {core.get('mode')}"


def _ctrl_c(link: Link, watch: RoutineWatch, duration_s: float) -> int:
    """Ctrl-C once routine_start was accepted: ``routine_stop``, unless the routine has already
    ended, then how it ended. The wait for the state
    that shows that has a deadline: further Ctrl-Cs are ignored, and if a release follows at once
    no state shows the routine stopped."""
    if watch.end is not None:
        planned, text = run_outcome(watch, duration_s)
        _say(f"run: Ctrl-C after the routine ended: {text}", err=not planned)
        return 0 if planned else 1
    ack = link.request("routine_stop", timeout=CTRL_C_ACK_S)
    if ack is None:
        _say(
            "run: Ctrl-C: no answer to routine_stop (the link is stalled or closed); the link now "
            "closes, and the HAL ends the routine when it does, or 0.5 s after its last heartbeat",
            err=True,
        )
        return 1
    if not ack.get("ok"):
        # The routine may have ended just before routine_stop arrived, its state still on the
        # way: wait for it, and report that end instead of the refusal.
        if link.wait_for(lambda: watch.end is not None, CTRL_C_ACK_S):
            planned, text = run_outcome(watch, duration_s)
            _say(f"run: Ctrl-C after the routine ended: {text}", err=not planned)
            return 0 if planned else 1
        _say(f"run: Ctrl-C: routine_stop refused: {ack.get('reason')}", err=True)
        return 1
    link.wait_for(lambda: watch.end is not None, CTRL_C_ACK_S)
    core = (watch.end or {}).get("core") or {}
    reason = _end_reason(core) if core.get("mode") == "stopped" else "routine_stop from this tool"
    _say(f"run: Ctrl-C: routine_stop accepted; the routine ended, {reason}", err=True)
    return 1


# --- commissioning and the calibration file (P3a A6) -----------------------------------------

COMMISSION_TYPES = {"sla08": "pot", "yh8": "hall"}  # routines.COMMISSION_TYPES' feedback
COMMISSION_VREF_DEFAULT_MV = 500  # routines.COMMISSION_VREF_DEFAULT_MV
COMMISSION_VREF_MAX_MV = 1000  # routines.COMMISSION_VREF_MAX_MV
PULSE_LIMIT_S = 15.0  # the pulse phase's time limit (about 2 s of config and pulses)
SAVE_LIMIT_S = 30.0  # the save phase's (about 20 config requests and the file's write)
CAL_WRITE_ACK_S = 15.0  # calibration_void's ack comes once the file is written
M2_LEADS = "On M2 the agreed remedy is swapping the encoder's A and B leads, with Nick at the bench."

Ask = Callable[[str], str]


class CommissionWatch(RoutineWatch):
    """``RoutineWatch`` that also keeps the run number routine_start's ack carried."""

    def __init__(self) -> None:
        super().__init__()
        self.run: Any = None

    def feed(self, msg: dict[str, Any], rx: float) -> None:
        if msg.get("type") == "ack" and msg.get("name") == "routine_start" and msg.get("ok") and self.run is None:
            self.run = (msg.get("data") or {}).get("run")
        super().feed(msg, rx)

    def last_routine(self) -> dict[str, Any] | None:
        """The end state's ``last_routine`` if it is this run's, else None."""
        last = ((self.end or {}).get("core") or {}).get("last_routine")
        if not last or self.run is None or last.get("run") != self.run:
            return None
        return last


def run_commission_phase(link: Link, args: dict[str, Any], limit_s: float) -> tuple[int | None, dict[str, Any] | None]:
    """Start one commission phase and stay with it until it ends: ``(None, last_routine)`` at its
    planned end; ``(exit code, None)`` otherwise, after saying why. Ctrl-C sends routine_stop, as
    ``run`` does."""
    phase = args["phase"]
    watch = CommissionWatch()
    link.watch(watch.feed)
    started = False
    try:
        ack = link.timed("routine_start", routine="commission", args=args, limit_s=limit_s)
        if ack is None or not ack.get("ok"):
            return report_ack(f"commission {phase}", ack), None
        started = True
        if not _follow(link, watch, limit_s, ack["_rx"]):
            return 1, None
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if not started:
            _say("commission: Ctrl-C before routine_start was answered: nothing more is sent", err=True)
            return 1, None
        if watch.end is None:
            ack = link.request("routine_stop", timeout=CTRL_C_ACK_S)
            link.wait_for(lambda: watch.end is not None, CTRL_C_ACK_S)
            _say(f"commission: Ctrl-C: routine_stop {'accepted' if ack and ack.get('ok') else 'not accepted'}", err=True)
        return 1, None
    finally:
        link.watch(None)
    last = watch.last_routine()
    if last is None:
        _say(f"commission {phase}: it ended ({_end_reason((watch.end or {}).get('core') or {})}), "
             "but the state doesn't say how: status or the run log does", err=True)
        return 1, None
    if not last.get("planned"):
        _say(f"commission {phase} ended: {last.get('reason')}", err=True)
        return 1, None
    return None, last


def _fmt(value: Any) -> str:
    return "-" if value is None else str(value)


def pulse_lines(result: dict[str, Any]) -> list[str]:
    """Pot, hall and current through each pulse, from the pulse phase's result."""
    lines = []
    columns = result.get("trace_columns") or ["t_s", "pot", "hall", "current_ma", "duty"]
    for pulse in result.get("pulses") or []:
        start, end, delta = pulse.get("start") or {}, pulse.get("end") or {}, pulse.get("delta") or {}
        lines.append(
            f"{pulse.get('duty'):+.1f} pulse: pot {_fmt(start.get('pot'))} -> {_fmt(end.get('pot'))} "
            f"({delta.get('pot', 0):+d}), hall {_fmt(start.get('hall'))} -> {_fmt(end.get('hall'))} "
            f"({delta.get('hall', 0):+d}), peak {_fmt(pulse.get('peak_ma'))} mA"
            f"{'' if pulse.get('moved') else '  STILL'}"
        )
        lines.append("    " + "  ".join(f"{c:>10}" for c in columns))
        last = None
        for row in pulse.get("trace") or []:
            if last is not None and row[1:] == last[1:]:
                continue  # unchanged since the last row shown (TELEMETRY comes every 50 ms)
            lines.append("    " + "  ".join(f"{_fmt(v):>10}" for v in row))
            last = row
    return lines


def _ask_choice(ask: Ask, prompt: str, choices: dict[str, Any]) -> Any:
    """Ask until the answer is one of *choices* (case and spaces ignored); its value."""
    while True:
        answer = ask(prompt).strip().lower()
        if answer in choices:
            return choices[answer]
        _say(f"  answer one of: {', '.join(choices)}")


def _seek_vref(link: Link, type_name: str) -> int | None | str:
    """The type's recorded seek VREF from the calibration file, None if none is recorded, or
    a string saying why the file couldn't be read."""
    ack = link.request("calibration")
    if ack is None or not ack.get("ok"):
        return f"the calibration file couldn't be read ({(ack or {}).get('reason')})"
    record = (((ack.get("data") or {}).get("doc") or {}).get("types") or {}).get(type_name) or {}
    return record.get("seek_vref_mv")


def cmd_commission(link: Link, leg: int, joint: int, type_name: str, vref_mv: int, ask: Ask = input) -> int:
    """A6: the pulse phase, the operator's answers, then on a confirm the save phase."""
    key = f"{leg}.{joint}"
    feedback = COMMISSION_TYPES[type_name]
    reversed_ = 0
    while True:
        args = {"phase": "pulse", "leg": leg, "joint": joint, "type": type_name, "vref_mv": vref_mv, "reversed": reversed_}
        _say(f"commission {key} ({type_name}, {feedback}): pulsing at {vref_mv} mV, reversal {reversed_}")
        code, last = run_commission_phase(link, args, PULSE_LIMIT_S)
        if code is not None:
            return code
        result = last.get("result") or {}
        _say("\n".join(pulse_lines(result)))
        if not result.get("ok"):
            _say(f"commission: the pulse refused: {result.get('reason')}", err=True)
            return 1
        if result.get("still"):
            which = " and ".join("+" if s > 0 else "-" for s in result["still"])
            _say(
                f"commission: the {which} pulse left the {feedback} count still, so there is nothing to ask. "
                f"An SLA08 may not move at 500 mV (its no-load current is 1.8 A): re-run with a higher "
                f"--vref, up to {COMMISSION_VREF_MAX_MV}. Nothing saved.",
                err=True,
            )
            return 1
        moved = ask(f"Which joint moved? (leg.joint, e.g. {key}; 'none' if none did) ").strip()
        if moved != key:
            _say(f"commission: you saw {moved or 'nothing'} move, not {key}: a swapped motor plug or board? Stopping; nothing saved.", err=True)
            return 1
        extends = _ask_choice(ask, "Did + extend it? [y/n] ", {"y": True, "yes": True, "n": False, "no": False})
        if not extends:
            if reversed_ == 0:
                _say("+ retracted: setting reversal 1 and pulsing again")
                reversed_ = 1
                continue
            _say("commission: + still retracts with reversal 1. Stopping: ask Nick. Nothing saved.", err=True)
            return 1
        if result.get("plus_feedback") != "rises" or result.get("minus_feedback") != "falls":
            _say(
                f"commission: + extends but the {feedback} count {result.get('plus_feedback')} on + "
                f"(and {result.get('minus_feedback')} on -). No firmware field flips a sensor, and the board's "
                f"travel limits need + to raise the count. Stopping: ask Nick. {M2_LEADS} Nothing saved.",
                err=True,
            )
            return 1
        break
    seek = _seek_vref(link, type_name)
    if isinstance(seek, str):
        _say(f"commission: {seek}", err=True)
        return 1
    boot_vref = seek if seek is not None else vref_mv
    boot = f"{seek} mV (the {type_name} seek VREF)" if seek is not None else f"{vref_mv} mV (the commissioning VREF)"
    confirmed = _ask_choice(
        ask,
        f"Save joint {key}: {type_name}, feedback {feedback}, reversal {reversed_}, travel limits off, "
        f"boot VREF {boot}; then write its record? [y/n] ",
        {"y": True, "yes": True, "n": False, "no": False},
    )
    if not confirmed:
        _say("commission: not saved")
        return 1
    args = {**args, "moved": moved, "plus_extends": True, "boot_vref_mv": boot_vref}
    code, last = run_commission_phase(link, {**args, "phase": "save"}, SAVE_LIMIT_S)
    if code is not None:
        return code
    result = last.get("result") or {}
    if result.get("readback") is not None:
        _say("read back from the board's saved page: " + ", ".join(f"{k} {v}" for k, v in result["readback"].items()))
    if not result.get("ok"):
        _say(f"commission: the save refused: {result.get('reason')}", err=True)
        return 1
    _say(f"commission {key}: saved and recorded in {result.get('path')} (previous file kept as {result.get('backup')})")
    return 0


def cmd_cal_show(link: Link) -> int:
    ack = link.request("calibration")
    if ack is None or not ack.get("ok"):
        return report_ack("cal show", ack)
    data = ack.get("data") or {}
    file = data.get("file") or {}
    _say(f"calibration file: {file.get('state')} {file.get('path') or '(KRABBY_CALIBRATION_FILE unset)'}")
    if file.get("warning"):
        _say(f"warning: {file['warning']}")
    _say(f"commissioned: {', '.join(file.get('commissioned') or []) or 'none'}")
    for joint, why in (data.get("masked") or {}).items():
        _say(f"masked {joint}: {why}")
    _say(json.dumps(data.get("doc"), indent=2, sort_keys=True))
    return 0


def cmd_cal_void(link: Link, leg: int, joint: int, ask: Ask = input) -> int:
    key = f"{leg}.{joint}"
    ack = link.request("calibration")
    if ack is None or not ack.get("ok"):
        return report_ack("cal void", ack)
    record = ((((ack.get("data") or {}).get("doc") or {}).get("joints")) or {}).get(key)
    if record is None:
        _say(f"cal void: joint {key} has no record", err=True)
        return 1
    _say(json.dumps({key: record}, indent=2, sort_keys=True))
    if not _ask_choice(ask, f"Void joint {key}'s record (it then gets zero until it is commissioned again)? [y/n] ",
                       {"y": True, "yes": True, "n": False, "no": False}):
        _say("cal void: not voided")
        return 1
    ack = link.request("calibration_void", timeout=CAL_WRITE_ACK_S, leg=leg, joint=joint)
    code = report_ack(f"cal void {key}", ack)
    if code == 0:
        _say(f"previous file kept as {((ack or {}).get('data') or {}).get('backup')}")
    return code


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
    commission = commands.add_parser(
        "commission", help="commission one joint: pulse it, ask what moved, save on your confirm"
    )
    _add_common(commission, sub=True)
    commission.add_argument("leg", type=int, choices=range(1, 7), metavar="LEG")
    commission.add_argument("joint", type=int, choices=range(1, 4), metavar="JOINT")
    commission.add_argument("--type", required=True, choices=sorted(COMMISSION_TYPES), dest="actuator")
    commission.add_argument("--vref", type=int, default=COMMISSION_VREF_DEFAULT_MV, metavar="MV",
                            help=f"the commissioning VREF, mV (default {COMMISSION_VREF_DEFAULT_MV}, at most {COMMISSION_VREF_MAX_MV})")
    cal = commands.add_parser("cal", help="the calibration file: show it, or void one joint's record")
    _add_common(cal, sub=True)
    cal_commands = cal.add_subparsers(dest="cal_command", required=True, metavar="CAL_COMMAND")
    _add_common(cal_commands.add_parser("show", help="print the calibration file as the HAL loaded it"), sub=True)
    void = cal_commands.add_parser("void", help="remove one joint's record (it gets zero until commissioned again)")
    _add_common(void, sub=True)
    void.add_argument("leg", type=int, choices=range(1, 7), metavar="LEG")
    void.add_argument("joint", type=int, choices=range(1, 4), metavar="JOINT")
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
    if args.command == "commission":
        if not 1 <= args.vref <= COMMISSION_VREF_MAX_MV:
            parser.error(f"--vref must be 1..{COMMISSION_VREF_MAX_MV} mV, got {args.vref}")
        if not args.host and not args.local:
            parser.error("commission needs --host ALIAS (through ssh, whose link the HAL watches) or --local")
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


def main(argv: Sequence[str] | None = None, ask: Ask = input) -> int:
    args = parse_args(argv)
    if args.command == "relay":
        return relay(socket_path_for(args))
    if args.command in ("run", "commission") and args.local:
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
        if args.command == "commission":
            return cmd_commission(link, args.leg, args.joint, args.actuator, args.vref, ask)
        if args.command == "cal":
            if args.cal_command == "show":
                return cmd_cal_show(link)
            return cmd_cal_void(link, args.leg, args.joint, ask)
        return cmd_run_zero_hold(link, args.duration)
    except (KeyboardInterrupt, EOFError):
        return 1
    finally:
        link.close()


if __name__ == "__main__":
    raise SystemExit(main())
