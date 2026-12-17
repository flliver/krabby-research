"""The run log under SIGTERM and SIGKILL, in a process of its own (P2 B3's Done when).

``run_log_child.py`` runs the rig, an SDK with the log, a 50 Hz stream of distinct SET_DUTY
payloads, steady acknowledged events and an independent capture. Both processes stamp with
CLOCK_MONOTONIC (``time.monotonic``), which is shared across processes, so the parent's kill
stamp and the child's rows are on one clock.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from firmware.stm.run_log import FLUSH_WINDOW_S
from firmware.stm.run_log_reader import read_run
from tests.unit.firmware.stm.run_log_helpers import (
    MATCH_TOL_S,
    by_key,
    match_log_to_capture,
    parse_cap_line,
    repo_env,
    wait_for,
)

CHILD = Path(__file__).with_name("run_log_child.py")
WRITE_SLACK_S = 0.05  # a frame batch's own write time, on top of the flush window
EVENT_BOUND_S = 0.05  # an event reaches the file within this of event() returning


class Child:
    def __init__(self, tmp_path: Path, mode: str) -> None:
        self.capture = tmp_path / "capture.txt"
        self.proc = subprocess.Popen(
            [sys.executable, str(CHILD), str(tmp_path / "logs"), str(self.capture), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=repo_env(),
        )
        self.lines: list[tuple[float, str]] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append((time.monotonic(), line.strip()))

    def wait_line(self, prefix: str, timeout_s: float = 20.0) -> str:
        def found():
            return next((t for _, t in self.lines if t.startswith(prefix)), None)

        try:
            return wait_for(found, timeout_s=timeout_s, period_s=0.01)
        except AssertionError:
            self.proc.kill()
            raise AssertionError(f"child never said {prefix!r}: {self.proc.stderr.read()}")

    @property
    def dir(self) -> Path:
        return Path(self.wait_line("dir ").split(" ", 1)[1])

    def acks(self) -> list[tuple[int, float]]:
        return [(int(t.split()[1]), float(t.split()[2])) for _, t in self.lines if t.startswith("ack ")]

    def capture_rows(self):
        rows = []
        for text in self.capture.read_text().splitlines():
            try:
                rows.append(parse_cap_line(text))
            except ValueError:
                pass  # a torn last capture line after SIGKILL
        return rows

    def finish(self, timeout_s: float = 20.0) -> int:
        try:
            return self.proc.wait(timeout=timeout_s)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()


def _start(tmp_path: Path, mode: str) -> Child:
    child = Child(tmp_path, mode)
    child.wait_line("ready")
    child.wait_line("ack ")
    time.sleep(1.5)  # a stretch of stream, telemetry and events
    return child


def test_after_sigterm_the_log_is_complete(tmp_path) -> None:
    child = _start(tmp_path, "plain")
    log_dir = child.dir
    child.proc.send_signal(signal.SIGTERM)
    assert child.finish() == 0, child.proc.stderr.read()
    run = read_run(log_dir)
    events = run.events()
    assert run.event_gaps() == [] and not run.torn["events"] and not run.torn.get("frames")
    assert events[-1]["kind"] == "closed" and events[-1]["frames_dropped"] == 0
    assert any(e["kind"] == "signal" and e["signum"] == signal.SIGTERM for e in events)
    acked = {seq for seq, _ in child.acks()}
    assert acked <= {e["seq"] for e in events}
    frames = run.frames()
    matched = match_log_to_capture(frames, child.capture_rows())
    assert matched[("can0", "tx")] > 50 and matched[("can1", "rx")] > 20
    # Through the closing zero SET_DUTY: the last row sent on each bus is the all-zero grid.
    for bus in ("can0", "can1"):
        last_tx = by_key(frames)[(bus, "tx")][-1]
        assert set(last_tx.data) == {0}


def test_after_sigkill_events_are_complete_and_frames_lost_only_within_the_flush_window(tmp_path) -> None:
    child = _start(tmp_path, "plain")
    log_dir = child.dir
    killed_at = time.monotonic()
    os.kill(child.proc.pid, signal.SIGKILL)
    child.finish()
    run = read_run(log_dir)

    # Events: every one acknowledged comfortably before the kill is on disk, with no gap.
    events = run.events()
    on_disk = {e["seq"] for e in events}
    acks = child.acks()
    assert sum(1 for _, t in acks if t > killed_at - 0.2) >= 5, "events were flowing up to the kill"
    early = [seq for seq, t in acks if t < killed_at - EVENT_BOUND_S]
    assert early and set(early) <= on_disk, sorted(set(early) - on_disk)[:5]
    assert run.event_gaps() == []
    assert not any(e["kind"] == "closed" for e in events)

    # Frames: an unbroken prefix of the capture, ending inside the flush window.
    frames = run.frames()
    capture = child.capture_rows()
    match_log_to_capture(frames, capture)  # in order, distinct payloads, stamps within MATCH_TOL_S
    for key, captured in by_key(capture).items():
        assert captured[-1].mono > killed_at - 0.1, f"{key}: the capture was live up to the kill"
    bound = killed_at - FLUSH_WINDOW_S - WRITE_SLACK_S
    for key, logged in by_key(frames).items():
        assert logged[-1].mono >= bound, f"{key}: last logged row {killed_at - logged[-1].mono:.3f} s before the kill"
    logged_from = frames[0].mono + MATCH_TOL_S  # the capture started before the SDK connected
    missing_early = [
        c for c in capture if logged_from < c.mono < bound and not any(
            f.can_id == c.can_id and f.data == c.data and abs(f.mono - c.mono) <= MATCH_TOL_S for f in frames
        )
    ]
    assert missing_early == []


def test_a_slow_close_still_has_every_frame_up_to_the_signal_on_disk(tmp_path) -> None:
    child = _start(tmp_path, "delay-close")
    log_dir = child.dir
    sent_at = time.monotonic()
    child.proc.send_signal(signal.SIGTERM)
    child.wait_line("signal-handled")
    time.sleep(0.6)  # the close waits 3 s more; read the log meanwhile
    assert child.proc.poll() is None
    run = read_run(log_dir)
    events = run.events()
    assert any(e["kind"] == "signal" for e in events)
    assert not any(e["kind"] == "closed" for e in events)
    frames = run.frames()
    capture = [c for c in child.capture_rows() if c.mono <= sent_at]
    logged = by_key(frames)
    for key, captured in by_key(capture).items():
        if key[1] == "tx":
            # The stream's SET_DUTY payloads are distinct: the last one sent before the signal is in
            # the log by its bytes, with no stamp tolerance for the capture thread's lag to widen.
            last = captured[-1]
            assert any((f.can_id, f.data) == (last.can_id, last.data) for f in logged[key]), (key, last)
        else:
            assert logged[key][-1].mono >= captured[-1].mono - MATCH_TOL_S, key
    assert child.finish() == 0


def test_a_signal_during_a_c_wait_is_on_disk_before_the_handler_runs(tmp_path) -> None:
    child = _start(tmp_path, "block")
    log_dir = child.dir
    # Land inside a 400 ms C wait: just after an ack, which follows a wait's end.
    acks = len(child.acks())
    wait_for(lambda: len(child.acks()) > acks, timeout_s=2.0, period_s=0.001)
    time.sleep(0.05)
    sent_at = time.monotonic()
    child.proc.send_signal(signal.SIGTERM)

    def signal_on_disk():
        return [e for e in read_run(log_dir).events() if e["kind"] == "signal"]

    seen = wait_for(signal_on_disk, timeout_s=0.3, period_s=0.01)
    seen_at = time.monotonic()
    assert seen[0]["via"] == "wakeup_fd"
    handled = float(child.wait_line("signal-handled").split()[1])
    assert seen_at < handled, "the event was on disk before the Python handler ran"
    assert seen[0]["mono"] - sent_at < 0.3
    assert child.finish() == 0
