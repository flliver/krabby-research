"""Shared fakes for SDK tests after round 6 (HOST_REVIEW_5 items 1-3).

Round 6 gates every automatic write on FRONT's telemetry: the keep-alive, ``C WDOG`` and
``V`` go out only while the reader runs and FRONT's last frame is fresh, and ``connect()``
writes nothing until a FRONT frame arrives after its 5 s boot wait. Tests written before
that drive SDKs with no reader or no frames; these helpers give them a live FRONT.
"""

import threading
import time

FRONT_FRAME = "FRONT; "  # a frame with no joint segments: the role is what counts


class AliveThread:
    """Stands in for the reader thread: alive, and join() returns at once."""

    def is_alive(self):
        return True

    def join(self, timeout=None):
        return None


def keep_front_fresh(sdk, now=1000.0):
    """Make ``sdk.front_frames_fresh()`` True for the whole test: a running reader (a
    stub unless a real one is already alive) and a frame stamped at a frozen clock."""
    sdk.running = True
    thread = getattr(sdk, "thread", None)
    if thread is None or not thread.is_alive():
        sdk.thread = AliveThread()
    sdk._clock = lambda: now
    sdk.front_frame_monotonic = now
    return sdk


class FakeBootClock:
    """A monotonic clock for connect(): each sleep advances it and yields to the reader."""

    def __init__(self, start=100.0):
        self.now = start

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        # In steps, so the reader sees each scripted line at its own time.
        left = max(seconds, 0.0)
        while True:
            step = min(left, 0.05)
            self.now += step
            left -= step
            time.sleep(0.001)  # let the reader thread run
            if left <= 0:
                break


def use_fake_boot_clock(sdk, start=100.0):
    clock = FakeBootClock(start)
    sdk._clock = clock
    sdk._sleep = clock.sleep
    return clock


class BootingPort:
    """A port whose board is up: every readline() returns a FRONT telemetry frame (after a
    short real pause), so connect() hears FRONT after its boot wait. Records writes."""

    def __init__(self, frame=FRONT_FRAME):
        self.is_open = True
        self.written = []
        self._frame = frame.encode() + b"\n"
        self._lock = threading.Lock()

    def readline(self):
        time.sleep(0.002)
        return self._frame if self.is_open else b""

    def write(self, data):
        with self._lock:
            self.written.append(bytes(data))

    def flush(self):
        pass

    def cancel_read(self):
        pass

    def close(self):
        self.is_open = False
