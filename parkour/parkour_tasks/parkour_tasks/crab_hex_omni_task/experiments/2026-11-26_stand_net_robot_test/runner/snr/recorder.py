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

    def raw(self, direction: str, t: float, line: str) -> None:
        """``<wall time>\t<monotonic time>\t<RX|TX>\t<line>`` (the runner's timers all run on the monotonic one)."""
        with self._lock:
            if not self._raw.closed:
                self._raw.write(f"{time.time():.6f}\t{t:.6f}\t{direction}\t{line}\n")

    def event(self, kind: str, **data) -> dict:
        rec = {**_clean(data), "t": time.time(), "kind": kind}      # a field never overwrites the timestamp
        with self._lock:
            self.events.append(rec)
            if not self._events.closed:
                self._events.write(json.dumps(rec) + "\n")
        return rec

    def step(self, *, obs=None, **data) -> None:
        rec = {"t": time.time(), **_clean(data)}
        if obs is not None:
            import numpy as np  # noqa: PLC0415

            rec["obs_f32_b64"] = base64.b64encode(np.asarray(obs, dtype=np.float32).tobytes()).decode("ascii")
        with self._lock:
            self.n_steps += 1
            if not self._steps.closed:
                self._steps.write(json.dumps(rec) + "\n")

    def flush(self) -> None:
        with self._lock:
            for fh in (self._raw, self._steps, self._events):
                if not fh.closed:
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass

    def close(self) -> None:
        self.flush()
        with self._lock:
            for fh in (self._raw, self._steps, self._events):
                fh.close()
