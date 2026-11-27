"""Recorder: raw RX / TX with host timestamps, a per-step file and an event file (PLAN A1 "Monitor and recorder").

``raw.log``     ``<wall time>\\t<monotonic time>\\t<RX|TX>\\t<line>`` for every line read from or written to the port;
``steps.jsonl`` one record per net step: the observation (float32, base64), the raw net output, the routed action,
                the T values, the telemetry snapshot (current included), the height command, mode and stage;
``events.jsonl`` every operator entry and confirmation, mode change, abort, gate result, with host timestamps.
"""
from __future__ import annotations

import base64
import json
import math
import os
import threading
import time
from pathlib import Path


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

    def _write(self, fh, text: str) -> None:
        if self.logging_failed is not None:
            return
        try:
            if not fh.closed:
                fh.write(text)
        except Exception as exc:  # noqa: BLE001  -- a full disk or a removed drive never reaches an H path
            self.logging_failed = f"{type(exc).__name__}: {exc}"

    def raw(self, direction: str, t: float, line: str) -> None:
        """``<wall time>\t<monotonic time>\t<RX|TX>\t<line>`` (the runner's timers all run on the monotonic one)."""
        with self._lock:
            self._write(self._raw, f"{time.time():.6f}\t{t:.6f}\t{direction}\t{line}\n")

    def event(self, kind: str, **data) -> dict:
        rec = {**_clean(data), "t": time.time(), "kind": kind}      # a field never overwrites the timestamp
        try:
            line = json.dumps(rec) + "\n"
        except Exception as exc:  # noqa: BLE001
            line = json.dumps({"t": rec["t"], "kind": kind, "unserialisable": repr(exc)}) + "\n"
        with self._lock:
            self.events.append(rec)
            self._write(self._events, line)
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
        with self._lock:
            self.n_steps += 1
            self._write(self._steps, line)

    def flush(self, *, fsync: bool = True) -> None:
        with self._lock:
            for fh in (self._raw, self._steps, self._events):
                try:
                    if not fh.closed:
                        fh.flush()
                        if fsync:
                            os.fsync(fh.fileno())
                except Exception as exc:  # noqa: BLE001
                    if self.logging_failed is None:
                        self.logging_failed = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        self.flush()
        with self._lock:
            for fh in (self._raw, self._steps, self._events):
                try:
                    fh.close()
                except Exception:  # noqa: BLE001
                    pass
