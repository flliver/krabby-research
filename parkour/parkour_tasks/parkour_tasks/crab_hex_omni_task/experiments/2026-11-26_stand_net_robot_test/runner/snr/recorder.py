"""Recorder: raw RX / TX with host timestamps, a per-step file and an event file (PLAN A1 "Monitor and recorder").

``raw.log``     ``<wall time>\\t<monotonic time>\\t<RX|TX>\\t<line>`` for every line read from or written to the port;
``steps.jsonl`` one record per net step: the observation (float32, base64), the raw net output, the routed action,
                the T values, the telemetry snapshot (current included), the height command, mode and stage;
``events.jsonl`` every operator entry and confirmation, mode change, abort, gate result, with host timestamps.

No H path may ever block on the recorder (M2): every acquire of its lock is timed (``LOCK_TIMEOUT_S``); on a
timeout the row is dropped and counted (:attr:`Recorder.dropped`, shown by ``status`` and in the exit event), and
fsync runs outside the lock. A write that fails sets :attr:`Recorder.logging_failed` (never raised).

raw.log rows never take the lock on the caller's thread (HOST_REVIEW_4 B3): :meth:`Recorder.raw` appends the row to a
queue and returns; the recorder's own writer thread writes them in order every ~20 ms (and ``flush`` / ``close``
drain it). The SDK's reader thread records every RX line, and a timed wait there (up to 50 ms while an H path
flushed) stamped every later line of the batch late, which the post-H watch read as frames made after the H. RX and
TX rows go through the one queue, so raw.log is in the order the rows were recorded.
"""
from __future__ import annotations

import base64
import collections
import json
import math
import os
import threading
import time
from pathlib import Path


LOCK_TIMEOUT_S = 0.05
#: raw rows waiting for the writer thread; past this (a disk stalled for many seconds) rows are dropped and counted
RAW_QUEUE_MAX = 200000
RAW_WRITE_PERIOD_S = 0.02

#: folder names of sync clients: a write there can block for seconds (C7)
SYNCED_DIR_NAMES = ("onedrive", "dropbox", "google drive", "googledrive", "icloud drive", "iclouddrive", "box sync")


def out_dir_problem(path, *, os_name: str | None = None, drive_type=None) -> str | None:
    """Why the recorder must not write to ``path``, or None (C7: a log write that blocks stalls the loop).

    Refused: a network path (UNC), a drive Windows does not report as a local fixed disk (removable stick, network
    or RAM drive: ``GetDriveTypeW`` != DRIVE_FIXED), and any folder of a sync client (OneDrive, Dropbox, ...).
    Off Windows only the sync-folder rule applies: there is no portable drive-type query (the desktop and A3 write
    to local disk)."""
    os_name = os.name if os_name is None else os_name
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError:
        pass
    parts = [x.lower() for x in p.parts]
    for x in parts:
        if x in SYNCED_DIR_NAMES or x.startswith("onedrive"):
            return f"out_dir {str(p)!r} is inside a sync-client folder ({x!r}): pick a local folder outside it"
    if os_name != "nt":
        return None
    s = str(p)
    if s.startswith("\\\\") or s.startswith("//"):
        return f"out_dir {s!r} is a network path: pick a folder on a local fixed disk"
    root = p.anchor or s[:3]
    if drive_type is None:
        try:
            import ctypes  # noqa: PLC0415

            drive_type = ctypes.windll.kernel32.GetDriveTypeW
        except Exception:  # noqa: BLE001
            return None
    try:
        kind = int(drive_type(root))
    except Exception:  # noqa: BLE001
        return None
    if kind != 3:                                       # DRIVE_FIXED
        names = {2: "removable", 4: "network", 5: "CD-ROM", 6: "RAM disk"}
        return f"out_dir {s!r} is on a {names.get(kind, f'type-{kind}')} drive: pick a folder on a local fixed disk"
    return None


def _clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


class Recorder:
    def __init__(self, out_dir, *, tag: str = "session"):
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = Path(out_dir) / f"{stamp}_{tag}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._raw = open(self.dir / "raw.log", "a", encoding="utf-8", buffering=1)
        self._steps = open(self.dir / "steps.jsonl", "a", encoding="utf-8", buffering=1)
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8", buffering=1)
        self.n_steps = 0
        self.events: list[dict] = []          # in memory too (gates, the A3 harness)
        #: set (never raised) when a write fails: the runner's service loop turns it into a stop-and-ask (S1)
        self.logging_failed: str | None = None
        self.dropped = 0                       # rows dropped on a lock timeout (M2) or a full raw queue
        self.lock_timeout_s = LOCK_TIMEOUT_S
        self._raw_q: collections.deque = collections.deque()
        self._raw_stop = threading.Event()
        self._raw_thread = threading.Thread(target=self._raw_loop, name="recorder-raw", daemon=True)
        self._raw_thread.start()

    def _locked(self) -> bool:
        if self._lock.acquire(timeout=self.lock_timeout_s):
            return True
        self.dropped += 1
        return False

    def _write(self, fh, text: str) -> None:
        if self.logging_failed is not None:
            return
        try:
            if not fh.closed:
                fh.write(text)
        except Exception as exc:  # noqa: BLE001  -- a full disk or a removed drive never reaches an H path
            self.logging_failed = f"{type(exc).__name__}: {exc}"

    def _locked_write(self, fh, text: str) -> None:
        """The timed acquire sits inside the try, so an exception from a signal handler right after it (Ctrl-C)
        still releases the lock."""
        got = False
        try:
            got = self._locked()
            if got:
                self._write(fh, text)
        finally:
            if got:
                self._lock.release()

    def raw(self, direction: str, t: float, line: str) -> None:
        """``<wall time>\t<monotonic time>\t<RX|TX>\t<line>`` (the runner's timers all run on the monotonic one).
        Never blocks and never takes the lock (B3): queued for the writer thread."""
        if len(self._raw_q) >= RAW_QUEUE_MAX:
            self.dropped += 1
            return
        self._raw_q.append(f"{time.time():.6f}\t{t:.6f}\t{direction}\t{line}\n")

    def _drain_raw(self) -> None:
        """Write every queued raw row; the caller holds the lock."""
        rows = []
        while True:
            try:
                rows.append(self._raw_q.popleft())
            except IndexError:
                break
        if rows:
            self._write(self._raw, "".join(rows))

    def _raw_loop(self) -> None:
        while not self._raw_stop.wait(RAW_WRITE_PERIOD_S):
            if not self._raw_q:
                continue
            got = self._lock.acquire(timeout=1.0)   # its own thread: waiting here delays nothing but the log
            try:
                if got:
                    self._drain_raw()
            except Exception:  # noqa: BLE001
                pass
            finally:
                if got:
                    self._lock.release()

    def event(self, kind: str, **data) -> dict:
        rec = {**_clean(data), "t": time.time(), "kind": kind}      # a field never overwrites the timestamp
        try:
            line = json.dumps(rec) + "\n"
        except Exception as exc:  # noqa: BLE001
            line = json.dumps({"t": rec["t"], "kind": kind, "unserialisable": repr(exc)}) + "\n"
        self.events.append(rec)               # in memory even when the file row is dropped
        self._locked_write(self._events, line)
        return rec

    def step(self, *, obs=None, **data) -> None:
        rec = {"t": time.time(), **_clean(data)}
        if obs is not None:
            import numpy as np  # noqa: PLC0415

            rec["obs_f32_b64"] = base64.b64encode(np.asarray(obs, dtype=np.float32).tobytes()).decode("ascii")
        try:
            line = json.dumps(rec) + "\n"
        except Exception as exc:  # noqa: BLE001
            line = json.dumps({"t": rec["t"], "unserialisable": repr(exc)}) + "\n"
        self.n_steps += 1
        self._locked_write(self._steps, line)

    def flush(self, *, fsync: bool = True) -> None:
        """Flush under the (timed) lock; fsync after it is released, so a slow disk never holds the lock."""
        fds = []
        got = False
        try:
            got = self._locked()
            if not got:
                return
            self._drain_raw()
            for fh in (self._raw, self._steps, self._events):
                try:
                    if not fh.closed:
                        fh.flush()
                        fds.append(fh.fileno())
                except Exception as exc:  # noqa: BLE001
                    if self.logging_failed is None:
                        self.logging_failed = f"{type(exc).__name__}: {exc}"
        finally:
            if got:
                self._lock.release()
        if fsync:
            for fd in fds:
                try:
                    os.fsync(fd)
                except Exception as exc:  # noqa: BLE001
                    if self.logging_failed is None:
                        self.logging_failed = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        self._raw_stop.set()
        self._raw_thread.join(2.0)
        self.flush()
        got = self._lock.acquire(timeout=1.0)
        try:
            if got:
                self._drain_raw()
            for fh in (self._raw, self._steps, self._events):
                try:
                    fh.close()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if got:
                self._lock.release()
