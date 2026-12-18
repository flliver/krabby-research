"""Shared checks for the run-log tests: an independent capture, and log-vs-capture matching.

The capture is a second python-can virtual bus on each rig channel. It sees every frame on the
channel, the SDK's sends and the boards' frames, and stamps each with ``time.monotonic()``
itself (python-can's virtual stamps are wall time). It can't see direction, so it takes the
ids only a host sends (SET_DUTY, CALIBRATE_n, CONFIG_REQUEST_n) as the SDK's ``tx``.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import IO, Iterable

from firmware.stm import ids

_HOST_IDS = {ids.CAN_ID_SET_DUTY}
_HOST_IDS.update(range(ids.CAN_ID_CALIBRATE_BASE, ids.CAN_ID_TELEMETRY_BASE))
_HOST_IDS.update(range(ids.CAN_ID_CONFIG_REQUEST_BASE, ids.CAN_ID_CONFIG_REPLY_BASE))


def direction_of(can_id: int) -> str:
    return "tx" if can_id in _HOST_IDS else "rx"


@dataclass(frozen=True)
class CapRow:
    mono: float
    bus: str
    direction: str
    can_id: int
    data: bytes


def cap_line(row: CapRow) -> str:
    return f"{row.mono:.6f} {row.bus} {row.direction} {row.can_id:X} {row.data.hex()}\n"


def parse_cap_line(text: str) -> CapRow:
    mono, bus, direction, can_id, data = text.split()
    return CapRow(float(mono), bus, direction, int(can_id, 16), bytes.fromhex(data))


class Capture:
    """Listens on every rig channel; keeps rows, and optionally writes each one unbuffered.

    The file is written from a thread of its own: a write can block for hundreds of ms on a busy
    disk, and the receive threads, which stamp the rows, must not wait behind it.
    """

    def __init__(self, rig, *, out: IO[str] | None = None, exclude: Iterable[bytes] = ()) -> None:
        import can

        from firmware.sim.desk_rig import _open_virtual

        self.rows: list[CapRow] = []
        self._lock = threading.Lock()
        self._out = out
        self._exclude = set(exclude)
        self._buses = []
        self._notifiers = []
        self._lines: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._writer = None
        if out is not None:
            self._writer = threading.Thread(target=self._write_lines, name="capture-writer", daemon=True)
            self._writer.start()
        for name, channel in rig.channels.items():
            bus = _open_virtual(channel)
            self._buses.append(bus)
            self._notifiers.append(can.Notifier(bus, [lambda msg, name=name: self._on(name, msg)]))

    def _on(self, bus: str, msg) -> None:
        now = time.monotonic()
        data = bytes(msg.data)
        if data in self._exclude:
            return
        row = CapRow(now, bus, direction_of(int(msg.arbitration_id)), int(msg.arbitration_id), data)
        with self._lock:
            self.rows.append(row)
        if self._out is not None:
            self._lines.put(cap_line(row))

    def _write_lines(self) -> None:
        while (line := self._lines.get()) is not None:
            self._out.write(line)
            self._out.flush()

    def snapshot(self) -> list[CapRow]:
        with self._lock:
            return list(self.rows)

    def stop(self) -> None:
        for notifier in self._notifiers:
            notifier.stop()
        for bus in self._buses:
            bus.shutdown()
        if self._writer is not None:
            self._lines.put(None)  # the receive threads have stopped: every row is queued
            self._writer.join()


def by_key(rows) -> dict[tuple[str, str], list]:
    out: dict[tuple[str, str], list] = {}
    for row in sorted(rows, key=lambda r: r.mono):
        out.setdefault((row.bus, row.direction), []).append(row)
    return out


# The capture is a thread in the same process as the log, so a row's two stamps differ by that
# thread's scheduling lag: ~0.3 ms idle, ~10 ms on two loaded cores. (It wrote its file in that
# thread until 12-18, so a blocked write made its stamps late: 288 ms once on CI.) 100 ms clears
# the lag and still fails a log that stamps at write time (up to the 200 ms flush window late).
MATCH_TOL_S = 0.100


def match_log_to_capture(log_rows, cap_rows, *, tol_s: float = MATCH_TOL_S) -> dict[tuple[str, str], int]:
    """Assert the log's rows are the capture's, per (bus, direction), in order and within *tol_s*.

    For each key, the log's rows must equal an unbroken run of the capture's (same id and data,
    stamps within *tol_s*); capture rows before that run must be older than the log's first row
    and rows after it newer than its last (so nothing in the logged span is missing). Returns
    the matched count per key.
    """
    logs = by_key(log_rows)
    caps = by_key(cap_rows)
    matched = {}
    for key, logged in logs.items():
        captured = caps.get(key, [])
        first = logged[0]
        # Same-payload capture rows in the window, nearest first; idle telemetry repeats byte for byte
        # every ~50 ms, so take the nearest whose following rows carry the log's payloads too.
        candidates = sorted(
            (
                i
                for i, c in enumerate(captured)
                if c.can_id == first.can_id and c.data == first.data and abs(c.mono - first.mono) <= tol_s
            ),
            key=lambda i: abs(captured[i].mono - first.mono),
        )
        payloads = [(lg.can_id, lg.data) for lg in logged]
        start = next(
            (i for i in candidates if [(c.can_id, c.data) for c in captured[i : i + len(logged)]] == payloads),
            candidates[0] if candidates else None,
        )
        assert start is not None, f"{key}: first logged row not in the capture"
        block = captured[start : start + len(logged)]
        assert len(block) == len(logged), f"{key}: capture shorter than the log ({len(block)} < {len(logged)})"
        for n, (lg, cp) in enumerate(zip(logged, block)):
            assert (lg.can_id, lg.data) == (cp.can_id, cp.data), f"{key}: row {n} differs: {lg} vs {cp}"
            assert abs(lg.mono - cp.mono) <= tol_s, f"{key}: row {n} stamps {lg.mono} vs {cp.mono}"
        for c in captured[:start]:
            assert c.mono <= first.mono + tol_s, f"{key}: capture row before the log's first is missing: {c}"
        for c in captured[start + len(logged) :]:
            assert c.mono >= logged[-1].mono - tol_s, f"{key}: capture row inside the logged span is missing: {c}"
        matched[key] = len(logged)
    return matched


def wait_for(predicate, timeout_s: float = 5.0, period_s: float = 0.005):
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        value = predicate()
        if value:
            return value
        time.sleep(period_s)
    raise AssertionError("condition not met before timeout")


def repo_env() -> dict[str, str]:
    """The environment for a child process that imports this checkout, not an installed wheel."""
    from pathlib import Path

    repo = str(Path(__file__).resolve().parents[4])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop("KRABBY_RUN_LOG_DIR", None)
    return env
