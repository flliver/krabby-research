"""The run log (P2 decision 6): one folder per HAL session, holding a manifest, every frame both
ways and the events.

``<root>/<NNNNNN>-<sha12>[-dirty]/``:

- ``manifest.json``: the commit and dirty flag, argv, the environment (secret-looking names
  left out), package versions, interfaces, the duty scale, the flush window, floor and cap, and
  the bus census taken just after the SDK connects. Written atomically and synced.
- ``frames.log``: every CAN frame received and sent, raw, one row each in candump's log layout
  (``(<t>) <bus> <ID>##<flags><DATA> R|T``), where ``<t>`` is the host monotonic stamp the SDK
  gave the frame (``mcu_can._monotonic``), never rewritten. Rows from different threads can be
  a few ms out of order; ``run_log_reader`` sorts them. Decode with ``run_log_reader``.
- ``events.jsonl``: one JSON object a line, ``{"seq", "mono", "wall", "ntp_synced", "kind",
  ...}``. ``seq`` counts every event asked for, so a gap is a lost event.

Nothing here blocks or raises into its callers. The frame sink, ``event()``, the logging handler
and ``note_signal`` only append to a pending list under a short lock. Two threads of the log's
own do every write and sync:

- the writer wakes at once for events (and for a signal, through ``wakeup_fd``), and every
  ``FLUSH_WINDOW_S`` for frames;
- the syncer ``fdatasync``s both files every ``SYNC_PERIOD_S``, and at once after an event
  marked ``sync=True`` (stops, faults, log down, signals) is written. Cutting the robot's main
  power also drops the Orin (Nick, 12-16), so unsynced rows die with it.

"Log down" is a warning only (Nick, 12-16): it never stops the robot or refuses a routine.
Frame logging pauses for the rest of the session when the disk falls below the floor, the
frames file would pass the cap, the pending queue overflows, or a write fails; every row lost
is counted, and an event says why. Opening never raises: a bad folder gives a log in state
``down`` that counts what it can't write.

``events.jsonl`` is bounded too (P2 B4a, Nick 12-16): it pauses for the rest of the session at
its cap (``events_cap_bytes``, 256 MB) or below the same disk floor, with one
``events_paused`` line, the log down, and every later event counted as dropped. ``log`` events
(the copied HAL warnings, which are what floods) stop earlier, at 7/8 of the cap, so the last
32 MB stay for stops, commands and routine events. The ``events_paused``, ``frames_paused`` and
``closed`` lines are written past either bound: each comes at most once a session.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from firmware.stm import can_transport, mcu_can

logger = logging.getLogger(__name__)

ENV_DIR = "KRABBY_RUN_LOG_DIR"
RUN_LOG_VERSION = 1

FLUSH_WINDOW_S = 0.2  # frames reach the page cache at least this often
SYNC_PERIOD_S = 1.0  # both files are fdatasync'd at least this often
STATE_POLL_S = 0.2  # board-change events: the robot state is read this often
CLOCK_EVENT_S = 60.0  # a ``clock`` event pairs mono and wall this often
CENSUS_MIN_S = 1.0  # the census waits at least this long after connect (every board heard)
CENSUS_MAX_S = 3.0  # and at most this long for every board's STATUS and BOARD_INFO
FLOOR_BYTES = 10 * 1000**3  # free space below this pauses frame logging (decision 6)
CAP_BYTES = 2 * 1000**3  # frames.log may not pass this per session (decision 6)
EVENTS_CAP_BYTES = 256 * 1000**2  # events.jsonl may not pass this per session (B4a)
LOG_EVENTS_SHARE = 7 / 8  # `log` events stop at this share of the events cap (B4a)
# Written past the events bound: each comes at most once a session.
_UNBOUNDED_EVENTS = ("events_paused", "frames_paused", "closed")
MAX_PENDING_FRAMES = 200_000  # about 10 minutes of the bench's frames
MAX_PENDING_EVENTS = 50_000

CAN_ERR_FLAG = 0x20000000
CANFD_BRS = 0x01

# Environment names left out of the manifest (matched without case). Their names are listed,
# never their values. A value with credentials in a URL is masked whatever its name.
_SECRET_MARKERS = (
    "TOKEN",
    "SECRET",
    "PASSW",
    "KEY",
    "CRED",
    "AUTH",
    "COOKIE",
    "SESSION",
    "WEBHOOK",
    "DSN",
    "PRIVATE",
)
_URL_CREDENTIALS = re.compile(r"://[^/@\s:]+:[^/@\s]*@")

_PACKAGES = ("python-can", "cantools", "numpy", "pyzmq", "aiortc", "aiohttp")

_ENVELOPE = ("seq", "mono", "wall", "ntp_synced", "kind")

_FOLDER = re.compile(r"^(\d{6})(?:-|$)")

# Test hooks: every file write and sync goes through these, so a test can make the disk slow
# or failing without touching the callers' own syscalls.
_file_write = os.write
_fsync = os.fsync
_fdatasync = getattr(os, "fdatasync", os.fsync)
_statvfs = os.statvfs


def _mono() -> float:
    return mcu_can._monotonic()  # noqa: SLF001 - the SDK's own stamp clock


def format_frame(
    direction: str,
    channel: str | None,
    can_id: int,
    data: bytes,
    is_fd: bool,
    brs: bool,
    is_error: bool,
    mono: float,
) -> str:
    """One ``frames.log`` row (candump's log layout, with python-can's R/T direction)."""
    bus = channel or "unknown"
    payload = bytes(data).hex().upper()
    if is_error:
        # As candump writes it: the error class with CAN_ERR_FLAG, classic frame, no direction.
        return f"({mono:.6f}) {bus} {CAN_ERR_FLAG | (can_id & 0x1FFFFFFF):08X}#{payload}\n"
    ident = f"{can_id:08X}" if can_id > 0x7FF else f"{can_id:03X}"
    if is_fd:
        body = f"{ident}##{CANFD_BRS if brs else 0:X}{payload}"
    else:
        body = f"{ident}#{payload}"
    return f"({mono:.6f}) {bus} {body} {'R' if direction == 'rx' else 'T'}\n"


def filtered_environment(environ: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """The environment for the manifest: secret-looking names left out (returned apart)."""
    environ = dict(os.environ if environ is None else environ)
    kept: dict[str, str] = {}
    dropped: list[str] = []
    for name in sorted(environ):
        upper = name.upper()
        if any(marker in upper for marker in _SECRET_MARKERS):
            dropped.append(name)
            continue
        kept[name] = _URL_CREDENTIALS.sub("://***@", environ[name])
    return kept, dropped


def _package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except Exception:  # noqa: BLE001
            versions[name] = None
    return versions


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def commit_info(repo: Path | None = None, timeout_s: float = 2.0) -> dict[str, Any]:
    """The checkout's commit and whether its tree is dirty; ``"unknown"`` when git can't say."""
    repo = _repo_root() if repo is None else repo
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    info: dict[str, Any] = {"repo": str(repo), "commit": "unknown", "dirty": None}
    try:
        head = subprocess.run(
            git + ["rev-parse", "HEAD"], capture_output=True, text=True, timeout=timeout_s
        )
        if head.returncode == 0 and head.stdout.strip():
            info["commit"] = head.stdout.strip()
        status = subprocess.run(
            git + ["status", "--porcelain"], capture_output=True, text=True, timeout=timeout_s
        )
        if status.returncode == 0:
            lines = [line for line in status.stdout.splitlines() if line.strip()]
            info["dirty"] = bool(lines)
            info["dirty_files"] = len(lines)
    except Exception as exc:  # noqa: BLE001 - git missing or hung: the log still opens
        info["error"] = repr(exc)
    return info


_STA_UNSYNC = 0x0040
_TIMEX_STATUS_OFFSET = 40  # struct timex on LP64 Linux: int modes; long offset..esterror; int status


def ntp_synced() -> bool | None:
    """Whether the kernel says the clock is NTP-synchronised (adjtimex, read-only); None if unknown."""
    if not sys.platform.startswith("linux") or struct.calcsize("l") != 8:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        buf = ctypes.create_string_buffer(512)  # zeroed: modes = 0 reads, changes nothing
        if libc.adjtimex(buf) < 0:
            return None
        status = struct.unpack_from("i", buf.raw, _TIMEX_STATUS_OFFSET)[0]
        return not status & _STA_UNSYNC
    except Exception:  # noqa: BLE001
        return None


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except Exception:  # noqa: BLE001
        return repr(value)


class _EventHandler(logging.Handler):
    """Copies the HAL's warnings and errors into the run log as ``log`` events (enqueue only)."""

    def __init__(self, run_log: RunLog) -> None:
        super().__init__(level=logging.WARNING)
        self._run_log = run_log
        # A filter runs before Handler.handle takes the handler's lock, so the log's own
        # records never get that far (no re-entry, no lock-order deadlock).
        self.addFilter(lambda record: not record.name.startswith(__name__))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            try:
                message = record.getMessage()
            except Exception:  # noqa: BLE001
                message = str(record.msg)
            fields: dict[str, Any] = {
                "level": record.levelname,
                "logger": record.name,
                "message": message,
                "thread": record.threadName,
            }
            if record.exc_info:
                fields["exception"] = "".join(traceback.format_exception(*record.exc_info))
            self._run_log.event("log", **fields)  # synced with the next periodic sync
        except Exception:  # noqa: BLE001 - never raise into the code that logged
            pass

    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802
        pass


class RunLog:
    """One session's run log. Use ``open_run_log`` (or ``from_env``); never raises after that.

    ``state``: ``up`` (writing), ``down`` (a write failed, frame logging paused, or the folder
    couldn't be made: a warning only) or ``off`` (no folder configured).
    """

    def __init__(
        self,
        directory: Path | None,
        *,
        state: str = "up",
        reason: str | None = None,
        floor_bytes: int = FLOOR_BYTES,
        cap_bytes: int = CAP_BYTES,
        events_cap_bytes: int = EVENTS_CAP_BYTES,
        flush_window_s: float = FLUSH_WINDOW_S,
        sync_period_s: float = SYNC_PERIOD_S,
        max_pending_frames: int = MAX_PENDING_FRAMES,
        max_pending_events: int = MAX_PENDING_EVENTS,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.dir = directory
        self._state = state
        self._reason = reason
        self.floor_bytes = int(floor_bytes)
        self.cap_bytes = int(cap_bytes)
        self.events_cap_bytes = int(events_cap_bytes)
        self.flush_window_s = float(flush_window_s)
        self.sync_period_s = float(sync_period_s)
        self._max_frames = int(max_pending_frames)
        self._max_events = int(max_pending_events)
        self._manifest: dict[str, Any] = dict(manifest or {})
        self._manifest_dirty = False

        self._lock = threading.Lock()
        self._frames: list[tuple] = []
        self._events: list[tuple[int, dict[str, Any], bool]] = []
        self._seq = 0
        self._frames_paused: str | None = None
        self._pause_announced = False
        self._frames_dropped = 0
        self._frames_written = 0
        self._frames_bytes = 0
        self._events_dropped = 0
        self._events_written = 0
        self._events_bytes = 0
        self._events_paused: str | None = None  # every event but _UNBOUNDED_EVENTS
        self._log_events_paused: str | None = None  # `log` events only (7/8 of the cap)
        self._sink_errors = 0
        self._free_bytes: int | None = None
        self._ntp: bool | None = ntp_synced()
        self._noted_signal: int | None = None
        self._closed = False
        self._stopping = False
        self._sync_failed = False
        self._writer_failed = False
        self._events_overflowed = False
        self._events_overflow_announced = False
        # Signals logged from one source and not yet matched by the other (each signal arrives
        # by the wakeup fd and by the Python handler; it is logged once, whichever is first).
        self._signals_by_pipe: dict[int, int] = {}
        self._signals_by_handler: dict[int, int] = {}
        # The writer's timers (attributes so one failed pass can't lose them).
        self._next_frames = 0.0
        self._next_state = 0.0
        self._next_second = 0.0
        self._next_clock = 0.0

        self._frames_fd: int | None = None
        self._events_fd: int | None = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._sig_r: int | None = None
        self._sig_w: int | None = None
        self._writer: threading.Thread | None = None
        self._syncer: threading.Thread | None = None
        self._sync_now = threading.Event()
        self._handler: _EventHandler | None = None

        # Sources the writer polls (set by ``attach_sdk``).
        self._state_fn: Callable[[], dict[str, Any]] | None = None
        self._foreign_fn: Callable[[int], Any] | None = None
        self._sink_errors_fn: Callable[[], int] | None = None
        self._census_from: float | None = None
        self._census_done = False

    # -- public, never blocking, never raising --

    @property
    def state(self) -> str:
        return self._state

    @property
    def wakeup_fd(self) -> int | None:
        """A non-blocking pipe for ``signal.set_wakeup_fd``: the writer sees a signal at once."""
        return self._sig_w

    def frame_sink(
        self,
        direction: str,
        channel: str | None,
        can_id: int,
        data: bytes,
        is_fd: bool,
        brs: bool,
        is_error: bool,
        mono: float,
    ) -> None:
        """``KrabbyMCUCANSDK.set_frame_sink``'s sink: queue one frame for ``frames.log``."""
        with self._lock:
            if self._frames_paused is not None or self._closed or self._frames_fd is None:
                self._frames_dropped += 1
                return
            if len(self._frames) >= self._max_frames:
                # The writer is stuck: say so now (no I/O here); the writer announces it.
                self._frames_dropped += 1
                self._frames_paused = "pending frames queue full"
                self._mark_down_locked("pending frames queue full")
                return
            self._frames.append((direction, channel, can_id, data, is_fd, brs, is_error, mono))

    def event(self, kind: str, /, *, sync: bool = False, **fields: Any) -> int:
        """Queue one event; returns its ``seq``. ``sync=True`` syncs both files once it's written.

        Never blocks on the disk and never raises. An event that can't be kept still uses its
        ``seq``, so the gap shows in the file. A field named like the envelope (``seq``, ``mono``,
        ``wall``, ``ntp_synced``, ``kind``) is kept as ``field_<name>``; ``sync`` is reserved.
        """
        return self._event(kind, sync, fields, force=False)

    def _event(self, kind: str, sync: bool, fields: dict[str, Any], *, force: bool) -> int:
        """``event``. The log's own threads (and ``force``) write past ``close()`` and past the
        pending bound: the writer drains the queue on every pass, and its own announcements of
        trouble must not be the rows that are lost."""
        try:
            own = force or threading.current_thread() in (self._writer, self._syncer)
            record: dict[str, Any] = {
                "seq": 0,
                "mono": _mono(),
                "wall": time.time(),
                "ntp_synced": self._ntp,
                "kind": str(kind),
            }
            for key, value in fields.items():
                record[f"field_{key}" if key in _ENVELOPE else key] = value
            with self._lock:
                self._seq += 1
                record["seq"] = self._seq
                if self._events_fd is None or (self._closed and not own):
                    self._events_dropped += 1
                    return self._seq
                if len(self._events) >= self._max_events and not own:
                    self._events_dropped += 1
                    if not self._events_overflowed:
                        self._events_overflowed = True
                        self._mark_down_locked("pending events queue full")
                    return self._seq
                self._events.append((self._seq, record, bool(sync)))
                seq = self._seq
            self._wake()
            return seq
        except Exception:  # noqa: BLE001
            return -1

    def note_signal(self, signum: int) -> None:
        """For a signal handler: a plain store, no lock, no I/O."""
        self._noted_signal = int(signum)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "reason": self._reason,
                "dir": None if self.dir is None else str(self.dir),
                "frames_paused": self._frames_paused,
                "frames_written": self._frames_written,
                "frames_dropped": self._frames_dropped,
                "frames_bytes": self._frames_bytes,
                "free_bytes": self._free_bytes,
                "events_written": self._events_written,
                "events_dropped": self._events_dropped,
                "events_bytes": self._events_bytes,
                "events_paused": self._events_paused or self._log_events_paused,
                "sink_errors": self._sink_errors,
                "floor_bytes": self.floor_bytes,
                "cap_bytes": self.cap_bytes,
                "events_cap_bytes": self.events_cap_bytes,
            }

    def update_manifest(self, **fields: Any) -> None:
        """Add fields to ``manifest.json``; the writer rewrites it atomically and syncs it."""
        with self._lock:
            for key, value in fields.items():
                self._manifest[key] = _jsonable(value)
            self._manifest_dirty = True
        self._sync_now.set()  # the sync thread rewrites it, off the writer's path

    def attach_sdk(self, sdk: Any) -> None:
        """Tap an SDK's frames, and watch its robot state and foreign frames (call before connect)."""
        from firmware.stm.robot_state import robot_state

        sdk.set_frame_sink(self.frame_sink)
        self._state_fn = lambda: robot_state(sdk)
        self._foreign_fn = sdk.foreign_frames_since
        self._sink_errors_fn = lambda: sdk.rx_snapshot().sink_errors

    def sdk_connected(self, interfaces: tuple[str, ...] | list[str] | None = None) -> None:
        """The SDK just connected: record its interfaces and start the census clock."""
        if interfaces is not None:
            self.update_manifest(interfaces=list(interfaces))
        self._census_from = _mono()
        self._wake()

    def install_log_handler(self) -> None:
        """Copy the process's WARNING and ERROR records in as ``log`` events."""
        if self._handler is None and self._state != "off":
            self._handler = _EventHandler(self)
            logging.getLogger().addHandler(self._handler)

    def close(self) -> None:
        """Write what's pending, a ``closed`` event with the totals, sync, and stop. Idempotent."""
        try:
            with self._lock:
                if self._stopping:
                    return
                # From here every new frame and event is counted as dropped; the writer's last
                # pass writes what was already queued, then ``closed`` with exact totals.
                self._stopping = True
                self._closed = True
            if self._handler is not None:
                logging.getLogger().removeHandler(self._handler)
            self._wake()
            if self._writer is not None:
                self._writer.join(timeout=10.0)
            self._sync_now.set()
            if self._syncer is not None:
                self._syncer.join(timeout=10.0)
            alive = any(t is not None and t.is_alive() for t in (self._writer, self._syncer))
            with self._lock:
                fds = [self._frames_fd, self._events_fd, self._wake_r, self._wake_w]
                self._frames_fd = self._events_fd = self._wake_r = self._wake_w = None
            if alive:
                return  # a thread outlived its join: leave its fds open rather than reuse them
            for fd in fds:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            # The signal pipe stays open: a wakeup fd may still point at it until exit.
        except Exception:  # noqa: BLE001
            pass

    # -- opening --

    def _open_files(self) -> None:
        assert self.dir is not None
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        self._frames_fd = os.open(self.dir / "frames.log", flags, 0o640)
        self._events_fd = os.open(self.dir / "events.jsonl", flags, 0o640)
        self._wake_r, self._wake_w = os.pipe()
        self._sig_r, self._sig_w = os.pipe()
        for fd in (self._wake_r, self._wake_w, self._sig_r, self._sig_w):
            os.set_blocking(fd, False)

    def _start_threads(self) -> None:
        self._writer = threading.Thread(target=self._writer_main, name="run-log-writer", daemon=True)
        self._syncer = threading.Thread(target=self._syncer_main, name="run-log-sync", daemon=True)
        self._writer.start()
        self._syncer.start()

    def _wake(self) -> None:
        fd = self._wake_w
        if fd is None:
            return
        try:
            os.write(fd, b"\0")
        except (BlockingIOError, OSError):
            pass  # already full: the writer is waking anyway

    # -- the writer thread --

    def _writer_main(self) -> None:
        now = time.monotonic()
        self._next_frames = now + self.flush_window_s
        self._next_state = now
        self._next_second = now
        self._next_clock = now + CLOCK_EVENT_S
        while True:
            try:
                done = self._writer_pass()
            except Exception as exc:  # noqa: BLE001 - the writer must never die silently
                done = self._writer_failure(exc)
            if done:
                return

    def _writer_failure(self, exc: BaseException) -> bool:
        """A pass raised: put the log down once, and keep going (or finish when stopping)."""
        try:
            if not self._writer_failed:
                self._writer_failed = True
                self._go_down(f"run log writer error: {exc!r}", warn=True)
            if self._stopping:
                self._event("closed", True, self._totals(), force=True)
                self._write_events()
                self._sync_now.set()
                return True
        except Exception:  # noqa: BLE001
            return bool(self._stopping)
        time.sleep(0.05)
        return False

    def _signal_seen(self, signum: int, via: str) -> bool:
        """Log *signum* from *via* unless the other source already logged this one."""
        mine, other = (
            (self._signals_by_pipe, self._signals_by_handler)
            if via == "wakeup_fd"
            else (self._signals_by_handler, self._signals_by_pipe)
        )
        if other.get(signum, 0) > 0:
            other[signum] -= 1
            return False
        mine[signum] = mine.get(signum, 0) + 1
        self.event("signal", sync=True, signum=signum, via=via)
        return True

    def _writer_pass(self) -> bool:
        """One wake of the writer; True when it is done (stopping)."""
        timeout = max(0.0, min(self._next_frames, self._next_state) - time.monotonic())
        force_frames = False
        try:
            ready, _, _ = select.select(
                [fd for fd in (self._wake_r, self._sig_r) if fd is not None], [], [], timeout
            )
        except (OSError, ValueError):
            ready = []
            time.sleep(min(timeout, 0.05))
        if self._wake_r is not None and self._wake_r in ready:
            self._drain(self._wake_r)
        if self._sig_r is not None and self._sig_r in ready:
            for signum in self._drain(self._sig_r):
                force_frames |= self._signal_seen(signum, "wakeup_fd")
        noted = self._noted_signal
        if noted is not None:
            self._noted_signal = None
            force_frames |= self._signal_seen(noted, "handler")
        if self._events_overflowed and not self._events_overflow_announced:
            self._events_overflow_announced = True
            with self._lock:
                dropped = self._events_dropped
            self._go_down("pending events queue full", warn=True, events_dropped=dropped)

        now = time.monotonic()
        if now >= self._next_state:
            self._next_state = now + STATE_POLL_S
            self._poll_sources()
        if now >= self._next_second:
            self._next_second = now + 1.0
            self._once_a_second()
        if now >= self._next_clock:
            self._next_clock = now + CLOCK_EVENT_S
            self.event("clock")

        stopping = self._stopping
        if force_frames or stopping or time.monotonic() >= self._next_frames:
            self._write_frames()
            self._next_frames = time.monotonic() + self.flush_window_s
        sync = self._write_events()
        if stopping:
            # After the last batch, so its totals count what the bound dropped from it.
            self._event("closed", True, self._totals(), force=True)
            sync = self._write_events() or sync
        if sync or force_frames:
            self._sync_now.set()
        return stopping

    @staticmethod
    def _drain(fd: int | None) -> list[int]:
        out: list[int] = []
        if fd is None:
            return out
        while True:
            try:
                chunk = os.read(fd, 4096)
            except (BlockingIOError, OSError):
                return out
            if not chunk:
                return out
            out.extend(chunk)

    def _totals(self) -> dict[str, Any]:
        with self._lock:
            return {
                "frames_written": self._frames_written,
                "frames_dropped": self._frames_dropped,
                "frames_bytes": self._frames_bytes,
                "events_dropped": self._events_dropped,
                "sink_errors": self._sink_errors,
                "state": self._state,
                "reason": self._reason,
            }

    def _mark_down_locked(self, reason: str) -> bool:
        """With the lock held: state ``down`` with *reason* if it was up. No I/O, no logging."""
        first = self._state == "up"
        if first:
            self._state = "down"
            self._reason = reason
        return first

    def _go_down(
        self,
        reason: str,
        *,
        kind: str = "log_trouble",
        sync: bool = True,
        warn: bool = False,
        **fields: Any,
    ) -> None:
        """Down, a WARNING (first time, or *warn*), and an event. Only from the log's threads."""
        with self._lock:
            first = self._mark_down_locked(reason)
        if first or warn:
            logger.warning("run log down: %s (%s)", reason, self.dir)
        self._event(kind, sync, dict(fields, reason=reason), force=False)

    def _drop_and_pause(self, batch: list[tuple], reason: str | None) -> None:
        """Count *batch* as dropped, latch the pause (first reason wins), and announce it once."""
        with self._lock:
            self._frames_dropped += len(batch)
            if reason is not None and self._frames_paused is None:
                self._frames_paused = reason
            reason = self._frames_paused
            announce = reason is not None and not self._pause_announced
            if announce:
                self._pause_announced = True
            dropped = self._frames_dropped
        if announce:
            self._go_down(str(reason), kind="frames_paused", warn=True, frames_dropped=dropped)

    def _write_frames(self) -> None:
        with self._lock:
            batch = self._frames
            self._frames = []
            paused = self._frames_paused
            fd = self._frames_fd
            # The sink pauses on a full queue but keeps what it queued: write those rows.
            queued_before_pause = paused == "pending frames queue full" and not self._pause_announced
        if paused is not None and not queued_before_pause:
            self._drop_and_pause(batch, None)
            return
        if not batch or fd is None:
            if paused is not None:
                self._drop_and_pause(batch, None)
            return
        try:
            data = "".join(format_frame(*row) for row in batch).encode("ascii")
        except Exception as exc:  # noqa: BLE001 - a malformed row must not stop the log
            self._drop_and_pause(batch, f"frame formatting failed: {exc!r}")
            return
        try:
            stats = _statvfs(self.dir)
            free = stats.f_bavail * stats.f_frsize
            with self._lock:
                self._free_bytes = free
        except OSError:
            free = None
        if free is not None and free < self.floor_bytes:
            self._drop_and_pause(batch, f"disk below floor ({free} < {self.floor_bytes} bytes free)")
            return
        if self._frames_bytes + len(data) > self.cap_bytes:
            self._drop_and_pause(batch, f"frames cap reached ({self.cap_bytes} bytes)")
            return
        try:
            self._write_all(fd, data)
        except OSError as exc:
            self._drop_and_pause(batch, f"frames write failed: {exc}")
            return
        with self._lock:
            self._frames_written += len(batch)
            self._frames_bytes += len(data)
        if paused is not None:
            self._drop_and_pause([], None)  # announce the overflow, after its queued rows

    def _write_events(self) -> bool:
        with self._lock:
            batch = self._events
            self._events = []
            fd = self._events_fd
        if not batch:
            return False
        if fd is None:
            with self._lock:
                self._events_dropped += len(batch)
            return False
        lines, dropped, sync = self._bounded_events(batch)
        if dropped:
            with self._lock:
                self._events_dropped += dropped
        if not lines:
            return False
        data = b"".join(lines)
        try:
            self._write_all(fd, data)
        except OSError as exc:
            with self._lock:
                self._events_dropped += len(lines)
                self._events_fd = None
                first = self._state == "up"
                self._state = "down"
                self._reason = self._reason or f"events write failed: {exc}"
            if first:
                logger.warning("run log down: events write failed: %s (%s)", exc, self.dir)
            try:
                os.close(fd)
            except OSError:
                pass
            return False
        with self._lock:
            self._events_written += len(lines)
            self._events_bytes += len(data)
        return sync

    def _bounded_events(self, batch: list[tuple]) -> tuple[list[bytes], int, bool]:
        """Apply the events bound to *batch* (writer thread only): the lines to write, how many
        events were dropped, and whether a kept line asks for a sync. A pause that begins here
        puts the log down and writes its ``events_paused`` line in place, so the file passes the
        cap by that one line at most."""
        lines: list[bytes] = []
        dropped = 0
        sync = False
        total = self._events_bytes
        log_cap = int(self.events_cap_bytes * LOG_EVENTS_SHARE)
        for _seq, record, want_sync in batch:
            line = (_event_line(record) + "\n").encode("utf-8")
            kind = record.get("kind")
            if kind not in _UNBOUNDED_EVENTS:
                if self._events_paused is None:
                    free = self._free_bytes
                    reason = None
                    if free is not None and free < self.floor_bytes:
                        reason = f"events paused: disk below floor ({free} < {self.floor_bytes} bytes free)"
                    elif total + len(line) > self.events_cap_bytes:
                        reason = f"events cap reached ({self.events_cap_bytes} bytes)"
                    if reason is not None:
                        with self._lock:
                            self._events_paused = reason
                        lines.append(self._pause_line("all", reason, dropped))
                        total += len(lines[-1])
                        sync = True
                if self._events_paused is not None:
                    dropped += 1
                    continue
                if kind == "log":
                    if self._log_events_paused is None and total + len(line) > log_cap:
                        reason = f"log events stopped at 7/8 of the events cap ({log_cap} bytes)"
                        with self._lock:
                            self._log_events_paused = reason
                        lines.append(self._pause_line("log", reason, dropped))
                        total += len(lines[-1])
                        sync = True
                    if self._log_events_paused is not None:
                        dropped += 1
                        continue
            lines.append(line)
            total += len(line)
            sync = sync or bool(want_sync)
        return lines, dropped, sync

    def _pause_line(self, scope: str, reason: str, dropped_here: int) -> bytes:
        """The ``events_paused`` line for a pause that begins now; puts the log down."""
        with self._lock:
            first = self._mark_down_locked(reason)
            self._seq += 1
            seq = self._seq
            dropped = self._events_dropped + dropped_here
        logger.warning("run log %s: %s (%s)", "down" if first else "still down", reason, self.dir)
        record = {
            "seq": seq,
            "mono": _mono(),
            "wall": time.time(),
            "ntp_synced": self._ntp,
            "kind": "events_paused",
            "scope": scope,
            "reason": reason,
            "events_dropped": dropped,
        }
        return (_event_line(record) + "\n").encode("utf-8")

    @staticmethod
    def _write_all(fd: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            written = _file_write(fd, view)
            view = view[written:]

    def _write_manifest_now(self) -> None:
        with self._lock:
            manifest = dict(self._manifest)
            self._manifest_dirty = False
        if self.dir is None:
            return
        try:
            write_manifest(self.dir, manifest)
        except Exception as exc:  # noqa: BLE001
            self._go_down(f"manifest write failed: {exc!r}")

    # -- sources polled by the writer --

    def _poll_sources(self) -> None:
        state_fn = self._state_fn
        if state_fn is None:
            return
        try:
            state = state_fn()
        except Exception as exc:  # noqa: BLE001
            if not getattr(self, "_state_error_logged", False):
                self._state_error_logged = True
                self.event("log_trouble", reason=f"robot state read failed: {exc!r}")
            return
        self._board_changes(state)
        self._foreign_frames()
        if self._census_from is not None and not self._census_done:
            self._maybe_census(state)

    def _board_changes(self, state: dict[str, Any]) -> None:
        current = board_summary(state)
        previous = getattr(self, "_last_summary", None)
        self._last_summary = current
        if previous is None:
            return
        for event in summary_changes(previous, current):
            kind = event.pop("kind")
            sync = event.pop("sync", False)
            self.event(kind, sync=sync, **event)

    def _foreign_frames(self) -> None:
        fn = self._foreign_fn
        if fn is None:
            return
        try:
            result = fn(getattr(self, "_foreign_seq", 0))
        except Exception:  # noqa: BLE001
            return
        self._foreign_seq = result.last_seq
        if result.dropped:
            self.event("foreign_frame", sync=True, dropped=result.dropped)
        for frame in result.events:
            self.event(
                "foreign_frame",
                sync=True,
                frame=frame.name,
                leg_id=frame.leg_id,
                bus=frame.channel,
                frame_mono=frame.mono,
                foreign_seq=frame.seq,
            )

    def _maybe_census(self, state: dict[str, Any]) -> None:
        elapsed = _mono() - (self._census_from or 0.0)
        if elapsed < CENSUS_MIN_S:
            return
        present = [b for b in state.get("boards", []) if b.get("present")]
        complete = bool(present) and all(
            b["counts"].get("status", 0) > 0 and b["counts"].get("board_info", 0) > 0 for b in present
        )
        if not complete and elapsed < CENSUS_MAX_S:
            return
        self._census_done = True
        census = census_of(state)
        census["waited_s"] = round(elapsed, 3)
        self.update_manifest(census=census)
        self.event("census", sync=True, **census)

    def _once_a_second(self) -> None:
        # Free space for the events' floor, even while frame logging is paused.
        try:
            stats = _statvfs(self.dir)
            with self._lock:
                self._free_bytes = stats.f_bavail * stats.f_frsize
        except (OSError, TypeError):
            pass
        synced = ntp_synced()
        if synced and self._ntp is False:
            self._ntp = synced
            self.event("ntp_sync", sync=True)
        else:
            self._ntp = synced
        fn = self._sink_errors_fn
        if fn is not None:
            try:
                count = int(fn())
            except Exception:  # noqa: BLE001
                count = self._sink_errors
            if count > self._sink_errors:
                with self._lock:
                    self._sink_errors = count
                self.event("sink_error", sync=True, sink_errors=count)

    # -- the sync thread --

    def _syncer_main(self) -> None:
        while True:
            self._sync_now.wait(timeout=self.sync_period_s)
            self._sync_now.clear()
            stopping = self._stopping and (self._writer is None or not self._writer.is_alive())
            try:
                if self._manifest_dirty:
                    self._write_manifest_now()
                with self._lock:
                    fds = [fd for fd in (self._frames_fd, self._events_fd) if fd is not None]
                for fd in fds:
                    try:
                        _fdatasync(fd)
                    except OSError as exc:
                        if not self._sync_failed:  # once: a sync event here would loop
                            self._sync_failed = True
                            self._go_down(f"sync failed: {exc}", sync=False)
            except Exception as exc:  # noqa: BLE001 - never die silently
                if not self._sync_failed:
                    self._sync_failed = True
                    self._go_down(f"run log sync error: {exc!r}", sync=False, warn=True)
            if stopping:
                return


def _event_line(record: dict[str, Any]) -> str:
    """One ``events.jsonl`` line; never raises (a field JSON can't hold is kept as its repr)."""
    try:
        return json.dumps(record, default=repr, allow_nan=False)
    except ValueError:
        pass
    except Exception:  # noqa: BLE001 - e.g. non-string dict keys
        pass
    try:
        return json.dumps(_nan_free(record), default=repr)
    except Exception:  # noqa: BLE001 - e.g. a self-referencing field
        envelope = {k: record.get(k) for k in _ENVELOPE if k in record}
        fields = {k: v for k, v in record.items() if k not in _ENVELOPE}
        try:
            text = repr(fields)
        except Exception:  # noqa: BLE001
            text = "<unrepresentable>"
        return json.dumps(dict(envelope, fields_repr=text, serialization_failed=True), default=repr)


def _nan_free(value: Any) -> Any:
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, dict):
        return {k if isinstance(k, (str, int, float, bool)) or k is None else repr(k): _nan_free(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nan_free(v) for v in value]
    return value


# --- board changes and the census, from B1's robot state ---------------------------------

_JOINT_FLAGS = ("fault", "driver_fault", "pot_stuck")
_FAULT_NODE_FLAGS = ("FAULT_LATCHED", "SENSOR_ERROR")


def board_summary(state: dict[str, Any]) -> dict[str, Any]:
    """The robot-state fields whose changes become events."""
    boards = {}
    for board in state.get("boards", []):
        boards[board["leg_id"]] = {
            "present": board.get("present"),
            "stale": board.get("stale"),
            "reboots": board.get("reboots", 0),
            "bus": board.get("bus"),
            "node_flags": dict(board.get("node_flags") or {}),
            "joints": {
                j["joint_id"]: {flag: j.get(flag) for flag in _JOINT_FLAGS}
                for j in board.get("joints", [])
            },
        }
    buses = {
        name: (info or {}).get("receive_alive") for name, info in (state.get("buses") or {}).items()
    }
    return {"boards": boards, "buses": buses}


def summary_changes(previous: dict[str, Any], current: dict[str, Any]) -> list[dict[str, Any]]:
    """Events for every change from *previous* to *current* (``board_summary`` results)."""
    events: list[dict[str, Any]] = []
    for leg, now in current["boards"].items():
        before = previous["boards"].get(leg)
        if before is None:
            continue
        for key in ("present", "stale"):
            if now[key] != before[key]:
                events.append(
                    {"kind": "board", "leg_id": leg, "what": key, "old": before[key], "new": now[key],
                     "bus": now["bus"], "sync": key == "stale" and bool(now[key])}
                )
        if now["reboots"] > before["reboots"]:
            events.append(
                {"kind": "board", "leg_id": leg, "what": "reboot", "old": before["reboots"],
                 "new": now["reboots"], "bus": now["bus"], "sync": True}
            )
        for flag, value in now["node_flags"].items():
            old = before["node_flags"].get(flag)
            if value != old:
                events.append(
                    {"kind": "board", "leg_id": leg, "what": "node_flag", "flag": flag, "old": old,
                     "new": value, "bus": now["bus"], "sync": flag in _FAULT_NODE_FLAGS and bool(value)}
                )
        for joint_id, flags in now["joints"].items():
            for flag, value in flags.items():
                old = before["joints"].get(joint_id, {}).get(flag)
                if value != old:
                    events.append(
                        {"kind": "board", "leg_id": leg, "what": "joint_flag", "joint_id": joint_id,
                         "flag": flag, "old": old, "new": value, "bus": now["bus"], "sync": bool(value)}
                    )
    for bus, alive in current["buses"].items():
        if previous["buses"].get(bus) is not False and alive is False:
            events.append({"kind": "receive_dead", "bus": bus, "sync": True})
    return events


def census_of(state: dict[str, Any]) -> dict[str, Any]:
    """Each present board's bus, firmware, node flags and uptime; ``missing`` names what wasn't seen."""
    boards = []
    for board in state.get("boards", []):
        if not board.get("present"):
            continue
        counts = board.get("counts") or {}
        missing = [kind for kind in ("telemetry", "status", "board_info") if not counts.get(kind)]
        boards.append(
            {
                "leg_id": board["leg_id"],
                "bus": board.get("bus"),
                "firmware": board.get("firmware"),
                "node_flags": board.get("node_flags"),
                "uptime_ms": board.get("uptime_ms"),
                "stale": board.get("stale"),
                "missing": missing,
            }
        )
    return {"boards": boards, "buses": sorted((state.get("buses") or {}).keys())}


# --- opening --------------------------------------------------------------------------


def write_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    """Write ``manifest.json`` atomically: temp file, fsync, rename, fsync the folder."""
    tmp = directory / "manifest.json.tmp"
    clean = _nan_free(manifest)
    try:
        text = json.dumps(clean, indent=2, sort_keys=True, default=repr)
    except TypeError:  # keys of mixed types don't sort
        text = json.dumps(clean, indent=2, default=repr)
    data = text.encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0), 0o640)
    try:
        RunLog._write_all(fd, data)  # noqa: SLF001
        _fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, directory / "manifest.json")
    _fsync_dir(directory)


def _fsync_dir(directory: Path) -> None:
    dfd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        _fsync(dfd)
    finally:
        os.close(dfd)


def _claim_folder(root: Path, name_suffix: str) -> Path:
    """Make ``<root>/<NNNNNN>-<suffix>``, the number one past every number used, race-safe.

    The number is reserved by ``mkdir`` of ``<root>/.claims/<NNNNNN>`` (atomic), so two HALs
    sharing a root never take the same number even with different commits.
    """
    claims = root / ".claims"
    claims.mkdir(exist_ok=True)
    used = [0]
    for entry in list(os.scandir(root)) + list(os.scandir(claims)):
        match = _FOLDER.match(entry.name)
        if match:
            used.append(int(match.group(1)))
    number = max(used) + 1
    for _ in range(1000):
        try:
            (claims / f"{number:06d}").mkdir()
        except FileExistsError:
            number += 1
            continue
        folder = root / f"{number:06d}-{name_suffix}"
        folder.mkdir()
        return folder
    raise OSError(f"no free run-log number under {root}")


def open_run_log(
    root: str | os.PathLike[str],
    *,
    argv: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    repo: Path | None = None,
    environ: dict[str, str] | None = None,
    floor_bytes: int = FLOOR_BYTES,
    cap_bytes: int = CAP_BYTES,
    events_cap_bytes: int = EVENTS_CAP_BYTES,
    flush_window_s: float = FLUSH_WINDOW_S,
    sync_period_s: float = SYNC_PERIOD_S,
    max_pending_frames: int = MAX_PENDING_FRAMES,
    max_pending_events: int = MAX_PENDING_EVENTS,
) -> RunLog:
    """Open a new run log under *root*. Never raises: on any failure the log is ``down``."""
    kwargs = dict(
        floor_bytes=floor_bytes,
        cap_bytes=cap_bytes,
        events_cap_bytes=events_cap_bytes,
        flush_window_s=flush_window_s,
        sync_period_s=sync_period_s,
        max_pending_frames=max_pending_frames,
        max_pending_events=max_pending_events,
    )
    try:
        commit = commit_info(repo)
        env, dropped = filtered_environment(environ)
        manifest: dict[str, Any] = {
            "run_log_version": RUN_LOG_VERSION,
            "commit": commit,
            "argv": list(sys.argv if argv is None else argv),
            "environment": env,
            "environment_dropped": dropped,
            "packages": _package_versions(),
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "log_level": logging.getLevelName(logging.getLogger().getEffectiveLevel()),
            "can": {
                "interfaces_env": os.environ.get("KRABBY_CAN_INTERFACES") if environ is None
                else environ.get("KRABBY_CAN_INTERFACES"),
                "brs": can_transport.brs_enabled(),
            },
            "flush_window_s": flush_window_s,
            "sync_period_s": sync_period_s,
            "floor_bytes": floor_bytes,
            "cap_bytes": cap_bytes,
            "events_cap_bytes": events_cap_bytes,
            "started_mono": _mono(),
            "started_wall": time.time(),
            "ntp_synced_at_start": ntp_synced(),
            "census": None,
        }
        manifest.update({k: _jsonable(v) for k, v in (extra or {}).items()})
        sha = commit["commit"][:12] if commit["commit"] != "unknown" else "unknown"
        # Dirty unless git said clean: a status that timed out may hide local changes.
        suffix = sha + ("" if commit.get("dirty") is False else "-dirty")
        root_path = Path(root).expanduser()
        root_path.mkdir(parents=True, exist_ok=True)
        folder = _claim_folder(root_path, suffix)
        manifest["dir"] = str(folder)
        write_manifest(folder, manifest)
        run_log = RunLog(folder, manifest=manifest, **kwargs)
        run_log._open_files()  # noqa: SLF001
        _fsync_dir(folder)  # the new files' entries
        run_log._start_threads()  # noqa: SLF001
    except Exception as exc:  # noqa: BLE001 - a bad folder must never stop the HAL
        reason = f"run log not opened under {root!s}: {exc!r}"
        logger.warning("%s", reason)
        return RunLog(None, state="down", reason=reason, **kwargs)
    run_log.event("start", sync=True, dir=str(folder), commit=commit["commit"], dirty=commit.get("dirty"))
    return run_log


def off() -> RunLog:
    """The log when no folder is configured: state ``off``, writes nothing."""
    return RunLog(None, state="off", reason=f"{ENV_DIR} not set")


def from_env(**kwargs: Any) -> RunLog:
    """``open_run_log`` under ``$KRABBY_RUN_LOG_DIR``, or ``off()`` when it isn't set."""
    root = os.environ.get(ENV_DIR, "").strip()
    if not root:
        return off()
    return open_run_log(root, **kwargs)
