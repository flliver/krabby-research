"""The serial link: the firmware SDK (``firmware/krabby_mcu.py``) with a tee on its port.

The SDK opens the port without toggling DTR (``mcu_port``), runs its reader thread, formats T / H / J / C / V and
parses telemetry for its own state. The tee wraps the pyserial object the SDK reads and writes, so every RX line
and every TX write is recorded with a host timestamp and every RX line is queued for the runner's own parser
(the SDK's reader drops boot banners and other text). Every motion command goes through :meth:`Link._send_motion`,
which checks the armed latch INSIDE the link lock (C6) and refuses while the runner is disarmed; H, ``J<joint> 0``
and V go through :meth:`Link._write_stop` (allowed while disarmed). Those two helpers are the only places a
command reaches the port, so fw3's periodic keep-alive can go in one place later.

Every H -- :meth:`Link.send_h` and the emergency H (:meth:`Link.emergency_h`: signal handlers, the console-close
thread) -- writes straight to the underlying port, never through the tee, so it never waits on the recorder (M2:
an interrupted frame may hold the recorder's lock; C2: a slow log disk must not space out H #1-#3). The rows are
recorded afterwards from :attr:`Link.deferred_tx` / :attr:`Link.emergency_tx`, on the runner's next service pass.
Two writes bypass the send helpers: the emergency H, and the SDK's own H inside ``connect()``.

SDK quirks handled here (CARD "SDK quirks"): ``connect()`` sends H and sleeps 5 s; ``close()`` sends nothing, so
:meth:`Link.close` sends H first; the SDK clamps NaN to 1.0, so the bridge's finite check runs before
:meth:`send_t` and this method checks again; every T is logged at INFO by the SDK, so its logger is set to WARNING
(the recorder has every TX line).
"""
from __future__ import annotations

import collections
import logging
import math
import queue
import threading
import time

from . import layout
from .telemetry import Series, quantiles, starts_a_line


class Disarmed(RuntimeError):
    """A motion command while the runner is disarmed (after any H, until the operator re-arms)."""


class TeeSerial:
    """Proxy over a pyserial ``Serial``: ``readline`` and ``write`` are recorded; everything else is delegated.

    ``on_backlog(t, in_waiting)``, if given, gets the port's input backlog right after each line is read (HOST_REVIEW_4
    B3): 0 means the reader has drained what the driver had, so the next line was read after that."""

    def __init__(self, ser, on_rx, on_tx, on_backlog=None):
        object.__setattr__(self, "_ser", ser)
        object.__setattr__(self, "_on_rx", on_rx)
        object.__setattr__(self, "_on_tx", on_tx)
        object.__setattr__(self, "_on_backlog", on_backlog)

    #: a partial line longer than this without a newline is dropped (never fed as a line), up to its next newline
    PARTIAL_MAX = 4096
    #: a held partial older than this is dropped (a reset mid-line must not glue the boot banner onto it)
    PARTIAL_MAX_AGE_S = 1.0

    def _get(self, name, default=None):
        return self.__dict__.get(name, default)

    def _put(self, name, value) -> None:
        object.__setattr__(self, name, value)

    def readline(self, *a, **kw):
        """One line, stamped as it returns.

        R4-3: a read that ends without a newline (the 0.5 s read timeout hit inside a line: a stall of 0.5-0.6 s
        sits under ``link_silence_s``) is held and joined to the next read, never handed on as a line of its own;
        the SDK skips the empty read in between. A held partial older than ``PARTIAL_MAX_AGE_S`` is dropped, and an
        over-long one is dropped together with the rest of its line (up to the next newline).

        HOST_REVIEW_4 B3 (with ``on_backlog``): the port's input backlog is read BEFORE each read and after it. After
        the read, 0 means this line drained the driver. Before the read, fewer bytes waiting than the line turned out
        to have means the driver ran dry inside this line (a driver batch that ends mid-line, review r5 M1): the
        PREVIOUS line was the last whole line of its batch, so it is reported as the drain."""
        w0 = None
        if self._on_backlog is not None:
            try:
                w0 = int(self._ser.in_waiting)
            except Exception:  # noqa: BLE001  -- a port without in_waiting: the time window alone
                w0 = None
        raw = self._ser.readline(*a, **kw)
        if not raw:
            return raw
        now = time.monotonic()
        pc = time.perf_counter()
        part = self._get("_partial_buf")
        joined = False
        if part:
            if now - self._get("_partial_t", now) > self.PARTIAL_MAX_AGE_S:
                self._put("_partial_dropped", self._get("_partial_dropped", 0) + 1)
                # HOST_REVIEW_5 E: the aged head is gone; its tail is no line of its own unless it starts one (a
                # reset mid-line: the boot banner, a role tag, SENS / ERR / CAL / VER)
                if not starts_a_line(raw.decode("utf-8", errors="replace").strip()):
                    self._put("_discard_to_nl", True)
            else:
                raw = part + raw
                joined = True
            self._put("_partial_buf", b"")
        if self._get("_discard_to_nl"):        # the rest of an over-long or aged line
            if raw.endswith(b"\n"):
                self._put("_discard_to_nl", False)
            return b""
        if not raw.endswith(b"\n"):
            if len(raw) > self.PARTIAL_MAX:
                self._put("_partial_dropped", self._get("_partial_dropped", 0) + 1)
                self._put("_discard_to_nl", True)
                return b""
            if not joined:
                self._put("_partial_t", now)    # the age counts from the line's first fragment
            self._put("_partial_buf", raw)
            return b""
        t = now
        waiting = None
        if self._on_backlog is not None:
            try:
                waiting = int(self._ser.in_waiting)
            except Exception:  # noqa: BLE001
                waiting = None
            prev = self._get("_prev_t")
            try:
                if prev is not None and w0 is not None and w0 < len(raw) and not self._get("_prev_drained"):
                    # the driver ran dry inside this line: the previous one drained it
                    self._on_backlog(prev, 0, self._get("_prev_pc"))
                if waiting is not None:        # before the line is queued: the runner sees the drain with it
                    self._on_backlog(t, waiting, pc)
            except Exception:  # noqa: BLE001
                pass
            self._put("_prev_t", t)
            self._put("_prev_pc", pc)
            self._put("_prev_drained", waiting is not None and waiting <= 0)
        try:
            self._on_rx(t, raw)
        except Exception:  # noqa: BLE001  -- recording must never kill the SDK's reader thread
            pass
        return raw

    def write(self, data):
        """The port write FIRST; recording after it, and it can never raise (S1: a full disk must not block H)."""
        n = self._ser.write(data)
        try:
            self._on_tx(time.monotonic(), bytes(data))
        except Exception:  # noqa: BLE001
            pass
        return n

    def flush(self):
        """A no-op for the session. pyserial's flush() waits for physical transmission: tcdrain on Linux (on A3's
        PTY, until the host sim has read the line), and on Windows serialwin32.flush() is ``while self.out_waiting:
        time.sleep(0.05)``, so every SDK send (krabby_mcu.py flushes after each T, J and H write) would block the
        runner's service loop up to 50 ms, delay an abort's H and trip PLAN's 100 ms loop-stall rule on its own.
        write() alone hands the bytes to the driver (write_timeout 0.5 s). :meth:`drain` is the real flush."""
        return None

    def drain(self):
        """The real flush: only in Link.close(), after the final H."""
        return self._ser.flush()

    def __getattr__(self, name):
        return getattr(self._ser, name)

    def __setattr__(self, name, value):
        setattr(self._ser, name, value)


class TeeTarget:
    """An ``McuSerialTarget`` whose ``open`` returns the tee-wrapped port."""

    def __init__(self, target, on_rx, on_tx, on_backlog=None):
        self.target, self.on_rx, self.on_tx, self.on_backlog = target, on_rx, on_tx, on_backlog

    def open(self, *, baud, **kw):
        return TeeSerial(self.target.open(baud=baud, **kw), self.on_rx, self.on_tx, self.on_backlog)

    def __str__(self) -> str:
        return str(self.target)


def target_for(port: str):
    layout.ensure_repo_on_path()
    from firmware.mcu_port import parse_krabby_mcu_port_env  # noqa: PLC0415

    return parse_krabby_mcu_port_env(port)


class Link:
    #: the backlog record (B3): receipt times of lines after which the port's input backlog read 0
    backlog_known = False
    _drained = None
    #: HOST_REVIEW_5 B3: each read-out's span (s, perf_counter): from the first line read after a drain to the line
    #: that drained the driver; and the perf_counter stamp of the current read-out's first line
    readouts = None
    _ro_t0 = None

    def __init__(self, port: str, recorder, *, baud: int = 250000, connect_sleep_s: float | None = None):
        layout.ensure_repo_on_path()
        from firmware import krabby_mcu  # noqa: PLC0415  (imports pyserial)

        self.krabby_mcu = krabby_mcu
        logging.getLogger("KrabbySDK").setLevel(logging.WARNING)
        self.recorder = recorder
        self.rx: "queue.Queue[tuple[float, str]]" = queue.Queue()
        self.port = port
        self.armed = False
        self._lock = threading.RLock()      # reentrant: the Ctrl-C handler's H may run inside a send
        self._drained = collections.deque(maxlen=4096)
        self.sdk = krabby_mcu.KrabbyMCUSDK(target=TeeTarget(target_for(port), self._on_rx, self._on_tx,
                                                            self._on_backlog), baud=baud)
        self.connect_sleep_s = connect_sleep_s
        self.n_tx_t = 0
        self.last_h_t: float | None = None
        #: monotonic times of emergency H writes, recorded later by the runner outside the signal handler (M2)
        self.emergency_tx: list = []
        #: ``(time, line)`` of H writes made by :meth:`send_h`, recorded later by the runner (C2)
        self.deferred_tx: list = []

    # ---------------------------------------------------------------- tee callbacks (reader thread / main thread)
    def _on_rx(self, t: float, raw: bytes) -> None:
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            self.rx.put((t, line))
        self.recorder.raw("RX", t, line)

    def _on_backlog(self, t: float, waiting: int, pc: float | None = None) -> None:
        """Reader thread: the input backlog right after the line stamped ``t`` (and ``pc``, perf_counter) was read
        (stamps arrive in order; a mid-line drain reports the previous line's stamps, still the newest)."""
        if self._drained is None:
            self._drained = collections.deque(maxlen=4096)
        if self.readouts is None:
            self.readouts = Series()
        self.backlog_known = True
        if waiting <= 0 and (not self._drained or t > self._drained[-1]):
            self._drained.append(t)
        if pc is not None:
            if self._ro_t0 is None:
                self._ro_t0 = pc
            if waiting <= 0:
                self.readouts.append(pc - self._ro_t0)
                self._ro_t0 = None

    def readout_stats(self, mark: int = 0) -> dict:
        """HOST_REVIEW_5 B3: the read-out spans since ``mark`` (``self.readouts.mark()``), perf_counter-stamped; a note
        when the port reports no backlog."""
        if not self.backlog_known or self.readouts is None:
            return {"n": 0, "note": "no backlog reported"}
        return {**quantiles(self.readouts.since(mark), p95=True), "clock": "perf_counter"}

    def readout_mark(self) -> int:
        return self.readouts.mark() if self.readouts is not None else 0

    def first_drain_after(self, t: float):
        """The receipt time of the first line read after ``t`` that left the port's backlog empty (the last line of
        the first read-out after ``t``), or None if none yet. ``None`` too when the port reports no backlog."""
        d = self._drained
        if d is None:
            return None
        best = None
        for x in reversed(tuple(d)):         # a C-level copy (safe against the reader's appends); newest first
            if x <= t:
                break
            best = x
        return best

    def _on_tx(self, t: float, data: bytes) -> None:
        for line in data.decode("utf-8", errors="replace").splitlines():
            self.recorder.raw("TX", t, line)
            if line.strip() == "H":
                self.last_h_t = t

    # ---------------------------------------------------------------- connection
    def connect(self) -> bool:
        if self.connect_sleep_s is not None:
            real_sleep = time.sleep
            krabby_time = self.krabby_mcu.time

            class _T:  # the SDK sleeps 5 s after opening; the A3 harness shortens that
                def __getattr__(self, n):
                    return getattr(krabby_time, n)

                def sleep(self, s, _sleep=real_sleep, _cap=self.connect_sleep_s):
                    _sleep(min(s, _cap))

            self.krabby_mcu.time = _T()
            try:
                return bool(self.sdk.connect())
            finally:
                self.krabby_mcu.time = krabby_time
        return bool(self.sdk.connect())

    @property
    def is_open(self) -> bool:
        ser = self.sdk.ser
        return bool(ser is not None and ser.is_open and self.sdk.running)

    def close(self) -> None:
        """H first, three times 50 ms apart (the SDK's close sends none), then the drain (the bytes leave before
        the port closes), then close: in that order (M3 / N16)."""
        try:
            for i in range(3):               # S3-7: each H on its own, so one failed write never skips the rest
                if i:
                    time.sleep(0.05)
                try:
                    self.send_h()
                except Exception:  # noqa: BLE001
                    pass
            drain = getattr(self.sdk.ser, "drain", None)
            if callable(drain):
                try:
                    drain()                      # let the final H leave before the port closes
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self.sdk.close()

    # ---------------------------------------------------------------- commands
    #: every H goes out with a LEADING newline: it ends any half-read line first (the firmware's readStringUntil
    #: would otherwise append "H" to a line that lost its newline -- "150H" -> toInt 150 -- and consume the H);
    #: an empty line is a no-op in the firmware's command loop (arduino.ino:718-835)
    H_BYTES = b"\nH\n"

    # ---- the two send helpers: every command reaches the port through one of them
    def _write_stop(self, data: bytes, *, required: bool = True, record_later: bool = False) -> None:
        """H, ``J<joint> 0`` and V: allowed while disarmed (never a motion). ``record_later`` (H): the write goes
        straight to the underlying port and its row to :attr:`deferred_tx` (never waits on the recorder)."""
        with self._lock:
            ser = self.sdk.ser
            if ser is None:
                if required:
                    raise RuntimeError("refused: the port is not open")
                return
            if record_later:
                port = ser._ser if isinstance(ser, TeeSerial) else ser
                port.write(data)
                t = time.monotonic()
                self.last_h_t = t
                self.deferred_tx.append((t, data.decode("ascii", errors="replace").strip()))
                return
            ser.write(data)                  # write() is enough (see TeeSerial.flush)

    def _send_motion(self, what: str, fn):
        """T, J and C: the armed latch is checked inside the lock, so an H from another thread (the console-close
        handler) can never land between the check and the write (C6)."""
        with self._lock:
            self._require_armed(what)
            return fn()

    def send_h(self) -> None:
        """Hold All. Disarms FIRST (the latch: no T, jog or C until the operator re-arms), then writes."""
        self.armed = False
        self._write_stop(self.H_BYTES, record_later=True)

    def emergency_h(self) -> bool:
        """H for signal handlers and the console-close thread (M2): disarm, then write ``H_BYTES`` straight to the
        underlying port -- never through the tee, so never into the recorder, whose lock the interrupted frame may
        hold. The link lock is taken with a timeout (it is reentrant for the main thread's signal handler; another
        thread waits at most 0.2 s, then writes anyway: the leading newline ends any torn line). Recorded later
        from :attr:`emergency_tx`. Returns True when the bytes were written."""
        self.armed = False
        ser = self.sdk.ser
        if ser is None:
            return False
        port = ser._ser if isinstance(ser, TeeSerial) else ser
        got = self._lock.acquire(timeout=0.2)
        try:
            port.write(self.H_BYTES)
            t = time.monotonic()
            self.last_h_t = t
            self.emergency_tx.append(t)
            return True
        finally:
            if got:
                self._lock.release()

    def send_jog_stop(self, joint: str) -> None:
        """``J<joint> 0``: stops one jogged joint; allowed while disarmed (a stop, never a motion)."""
        if joint not in layout.HIPS_KNEES:
            raise ValueError(f"jog stop of {joint} refused")
        self._write_stop(f"\nJ{joint} 0\n".encode("ascii"), required=False)

    def _require_armed(self, what: str) -> None:
        if not self.armed:
            raise Disarmed(f"{what} refused: disarmed (send no motion until the operator re-arms)")

    def send_t(self, t_values: dict) -> None:
        self._require_armed("T")
        bad = {k: v for k, v in t_values.items() if not (isinstance(v, (int, float)) and math.isfinite(v))
               or not 0.0 <= v <= 1.0}
        if bad:
            raise ValueError(f"T values must be finite and in [0, 1] before the SDK: {bad}")
        unknown = [k for k in t_values if k not in layout.HIPS_KNEES]
        if unknown:
            raise ValueError(f"T to non hip/knee joints refused: {unknown}")
        def _send():
            self.sdk.send_command_joints(dict(t_values))
            self.n_tx_t += 1
        self._send_motion("T", _send)

    JOG_PWM_MAX = 150

    def send_jog(self, joint: str, pwm: int) -> None:
        self._require_armed("jog")
        if joint not in layout.HIPS_KNEES:
            raise ValueError(f"jog of {joint} refused")
        if not -self.JOG_PWM_MAX <= int(pwm) <= self.JOG_PWM_MAX:
            raise ValueError(f"jog PWM {pwm} outside +-{self.JOG_PWM_MAX}")
        self._send_motion("jog", lambda: self.sdk.send_command_jog(joint, int(pwm)))

    def send_seek(self) -> str | None:
        self._require_armed("C SEEK")
        return self._send_motion("C SEEK", lambda: self.sdk.send_command_calibrate(passes="SEEK"))

    def request_version(self) -> None:
        ser = self.sdk.ser
        if ser is not None and ser.is_open:
            self._write_stop(b"V\n", required=False)
