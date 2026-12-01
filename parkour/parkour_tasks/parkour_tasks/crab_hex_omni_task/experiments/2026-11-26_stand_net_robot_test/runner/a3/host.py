"""A3's firmware-in-loop host: the hallcal-1125 sketch (libkrabby_host, copied from fw2's worktree) on three boards,
:class:`~plant.Plant18`, and FRONT's USB on a PTY -- one thread does relay + firmware loop + plant, paced to wall
time (``speed`` = sim seconds per wall second; up to 2x in the rehearsal, faster only while C runs).

It is the existing three-board PTY host (``firmware/sim/three_board_mcu_host.ThreeBoardMcuHost``: SYNC election,
``enable_three_board_firmware_loop``, FRONT's USB on a PTY), with the plant stepped inside the same loop and the
relay inline (the stock host runs its tick and its PTY relay on two threads against one ctypes library).

Rehearsal controls: inject a line into the stream the runner reads, rewrite FRONT's lines (tilt / NaN at the
parser), silence a follower's telemetry, pause the whole host, change the pace. Every line the runner sends and
every line the firmware prints is logged with its wall time.

Batched delivery (``batched=True``, HOST_REVIEW_3 B5): the runner-bound lines are held and released in batches at
the laptop's measured read-batch gaps (run 4 of 2026-11-30, replayed in order from ``batch_gaps_run4.json`` from a
random offset per session, the 11-29 max of 0.41 s spliced in at the 50th batch and then every 300th), so the runner sees what the laptop's reader saw: 3-20 lines at
once, the newest up to a gap old. The runner's own writes reach the firmware at once either way.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from firmware.sim.host_bridge import HostActuatorBridge

from plant import Plant18

LIB = Path(__file__).resolve().parents[8] / "build" / "native-firmware-tests" / "krabby_sim_host" / "libkrabby_host.so"
KNEE_RE = re.compile(r"^CAL (\w+) KNEE (\w+KL) .*\btravel=(\d+)")
GAPS_JSON = Path(__file__).resolve().parent / "batch_gaps_run4.json"


class BatchGaps:
    """The laptop's read-batch gaps in seconds, in order, cyclically, with the max spliced in.

    HOST_REVIEW_4 F3: each session starts at a random offset into run 4 (``seed``: the session's own, printed in its
    results), so the sessions together see the whole run, not only its first minutes; the 0.41 s max is spliced at
    the ``first_splice``-th batch (default 50, so even the short exit sessions see it) and then every ``every``-th."""

    def __init__(self, path=GAPS_JSON, *, seed: int | None = None, first_splice: int = 50):
        import random  # noqa: PLC0415

        d = json.loads(Path(path).read_text())
        self.gaps = [g / 1000.0 for g in d["gaps_ms"]]
        self.max_s = d["max_spliced_ms"] / 1000.0
        self.every = int(d["splice_every"])
        self.first_splice = int(first_splice)
        self.seed = random.SystemRandom().randrange(1 << 30) if seed is None else int(seed)
        self.offset = random.Random(self.seed).randrange(len(self.gaps))
        self.i = 0

    def next(self) -> float:
        self.i += 1
        if self.i == self.first_splice or (self.i > self.first_splice and (self.i - self.first_splice) % self.every == 0):
            return self.max_s
        return self.gaps[(self.offset + self.i) % len(self.gaps)]


class Host:
    def __init__(self, strokes: dict, *, lib=LIB, speed_per_pwm=2 * 82.0 / 150.0, seed=7, breakaway_pwm=60,
                 batched: bool = False):
        self.b = HostActuatorBridge(Path(lib))
        self.strokes_in = dict(strokes)
        self.speed_per_pwm = speed_per_pwm
        self.seed = seed
        self.breakaway_pwm = breakaway_pwm
        self.plant: Plant18 | None = None
        self.lock = threading.RLock()
        self.rx_log: list[tuple[float, str]] = []       # runner -> firmware
        self.tx_log: list[tuple[float, str]] = []       # firmware -> runner
        self.inject: list[str] = []
        self.drop_h_until = 0.0                         # S2 rehearsal: drop the runner's H lines until then
        self.rx_dropped: list[tuple[float, str]] = []
        self.rewrite = None                             # callable(line) -> line or None (drop)
        self.speed = 1.0
        self.paused_until = 0.0
        self._stop = threading.Event()
        self._thread = None
        self.master = None
        self.slave_path = ""
        self._rx_buf = b""
        self._tx_buf = b""
        self.batches = BatchGaps() if batched else None
        self._held = b""
        self._out = b""                                 # bytes for the runner the PTY has not taken yet
        self._release_at = 0.0
        self.batch_log: list[tuple[float, int]] = []     # (release time, bytes) in batched mode

    # ---------------------------------------------------------------- boot + B1's full C, direct (no pacing)
    def boot(self) -> None:
        b = self.b
        b.reset()
        for bid in (0, 1, 2):
            b.board_set_hall_quadrature(bid, True)
        roles = b.run_three_board_role_election()
        if sorted(roles) != [1, 2, 3]:
            raise RuntimeError(f"role election gave {roles}")
        b.enable_three_board_firmware_loop(True)
        b.firmware_setup()
        self.plant = Plant18(b, self.strokes_in, speed_per_pwm=self.speed_per_pwm, seed=self.seed,
                             breakaway_pwm=self.breakaway_pwm)
        self.plant.write_counts()
        self.plant.apply_offsets()
        self.direct(300)

    def direct(self, n: int, *, until=None) -> list[str]:
        out = []
        for i in range(n):
            self.plant.sync_inputs()
            self.b.advance_millis(10)
            self.b.firmware_loop_once()
            now = self.plant.sim_ms / 1000.0
            lines = self.b.drain_board_usb_lines(0)
            while self.b.serial_usb_tx_available() > 0:      # the USB byte stream too: no backlog for the PTY
                if self.b.serial_usb_tx_read() < 0:
                    break
            for ln in lines:
                self.plant.note_telemetry_line(ln, now)
            self.plant.advance(0.01, now)
            out += lines
            if until is not None and any(until(ln) for ln in lines):
                break
        return out

    def full_calibration(self, max_s: float = 900.0) -> dict:
        """B1's full C (SEEK + SWEEP): returns the six KNEE travel values the runner's session needs."""
        self.b.serial_usb_rx_write(b"C\n")
        lines = self.direct(int(max_s * 100), until=lambda ln: ln.startswith(("CAL ROBOT DONE", "CAL ROBOT FAIL")))
        if not any(ln.startswith("CAL ROBOT DONE") for ln in lines):
            raise RuntimeError("full C did not finish: " + " | ".join(lines[-10:]))
        trav = {}
        for ln in lines:
            m = KNEE_RE.match(ln)
            if m:
                trav[m.group(2)] = int(m.group(3))
        self.direct(250)
        self.cal_lines = [ln for ln in lines if ln.startswith("CAL")]
        return trav

    # ---------------------------------------------------------------- the PTY phase
    def start_pty(self) -> str:
        master, slave = os.openpty()
        os.set_blocking(master, False)
        self.master, self._slave = master, slave
        self.slave_path = os.ttyname(slave)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="a3-host", daemon=True)
        self._thread.start()
        return self.slave_path

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        for fd in (self.master, getattr(self, "_slave", None)):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def delay_rx(self, start_in: float, length: float, delay: float) -> None:
        """Review r5 follow-up (forcing a branch once): the runner's bytes written in [now + start_in, now + start_in
        + length] reach the firmware ``delay`` s late, in order (later bytes queue behind them); each line is logged
        when it is delivered. Nothing is dropped."""
        t = time.time() + start_in
        self.delay_window = (t, t + length, float(delay))

    def _read_runner(self, now: float) -> None:
        try:
            data = os.read(self.master, 4096)
        except (BlockingIOError, OSError):
            data = b""
        w = getattr(self, "delay_window", None)
        q = self.__dict__.setdefault("_rx_delayed", [])
        if data:
            if w is not None and w[0] <= now <= w[1]:
                q.append((now + w[2], data))
            elif q:
                q.append((max(now, q[-1][0]), data))      # behind the delayed bytes: order kept
            else:
                self._deliver(now, data)
        while q and q[0][0] <= now:
            self._deliver(now, q.pop(0)[1])

    def _deliver(self, now: float, data: bytes) -> None:
        if now < self.drop_h_until and b"\nH\n" in data:
            self.rx_dropped.append((now, "H"))
            data = data.replace(b"\nH\n", b"\n")
        self.b.serial_usb_rx_write(data)
        self._rx_buf += data
        while b"\n" in self._rx_buf:
            line, self._rx_buf = self._rx_buf.split(b"\n", 1)
            self.rx_log.append((now, line.decode("ascii", "replace").strip()))

    def _write_runner(self, data: bytes) -> None:
        """Queue ``data`` for the runner and write as much as the PTY takes now; the rest goes out on the next loop
        passes (review r4 #2: a non-blocking write takes at most ~9.7 kB, and dropping the remainder tore and fused
        lines). Bytes are never dropped."""
        self._out += data
        self._flush_out()

    def _flush_out(self) -> None:
        while self._out:
            try:
                n = os.write(self.master, self._out)
            except BlockingIOError:
                return
            except OSError:
                return
            if n <= 0:
                return
            self._out = self._out[n:]

    def _loop(self) -> None:
        self._t0 = time.time()
        self._sim = 0.0
        while not self._stop.is_set():
            now = time.time()
            if now < self.paused_until:
                time.sleep(0.002)
                self._t0 = time.time() - self._sim / max(self.speed, 1e-6)
                continue
            with self.lock:
                self._flush_out()
                self._read_runner(now)
                self.plant.sync_inputs()
                self.b.advance_millis(10)
                self.b.firmware_loop_once()
                tx = bytearray()
                while self.b.serial_usb_tx_available() > 0:
                    v = self.b.serial_usb_tx_read()
                    if v < 0:
                        break
                    tx.append(v)
                self._tx_buf += bytes(tx)
                out = []
                while b"\n" in self._tx_buf:
                    raw, self._tx_buf = self._tx_buf.split(b"\n", 1)
                    line = raw.decode("ascii", "replace").rstrip("\r")
                    self.plant.note_telemetry_line(line, now)
                    if self.rewrite is not None:
                        line = self.rewrite(line)
                    if line is None:
                        continue
                    self.tx_log.append((now, line))
                    out.append(line)
                while self.inject:
                    line = self.inject.pop(0)
                    self.tx_log.append((now, "<inj> " + line))
                    out.append(line)
                if out:
                    data = ("\n".join(out) + "\n").encode("ascii", "replace")
                    if self.batches is None:
                        self._write_runner(data)
                    else:
                        self._held += data
                if self.batches is not None and now >= self._release_at:
                    if self._held:
                        self._write_runner(self._held)
                        self.batch_log.append((now, len(self._held)))
                        self._held = b""
                    self._release_at = now + self.batches.next()
                self.plant.advance(0.01, now)
            self._sim += 0.01
            target = self._t0 + self._sim / max(self.speed, 1e-6)
            dt = target - time.time()
            if dt > 0:
                time.sleep(dt)
            elif dt < -0.5:        # fell behind: re-anchor rather than burst
                self._t0 = time.time() - self._sim / max(self.speed, 1e-6)

    # ---------------------------------------------------------------- controls
    def drop_h_for(self, seconds: float) -> None:
        self.drop_h_until = time.time() + seconds

    def set_speed(self, speed: float) -> None:
        with self.lock:
            self.speed = float(speed)
            if hasattr(self, "_sim"):        # re-anchor the pace, or a slower speed would sleep the loop
                self._t0 = time.time() - self._sim / self.speed

    def inject_line(self, line: str) -> None:
        with self.lock:
            self.inject.append(line)

    def silence(self, *, left: bool = True, right: bool = True) -> None:
        with self.lock:
            self.b.set_three_board_follower_telemetry(left=left, right=right)

    def pause(self, seconds: float) -> None:
        self.paused_until = time.time() + seconds

    def runner_lines(self, since: float = 0.0, prefix: str | None = None) -> list[tuple[float, str]]:
        with self.lock:
            return [(t, ln) for t, ln in self.rx_log if t >= since and (prefix is None or ln.startswith(prefix))]
