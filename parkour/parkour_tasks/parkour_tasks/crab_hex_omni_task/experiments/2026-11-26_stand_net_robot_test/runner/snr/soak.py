"""The receive-only port soak (HOST_REVIEW_3 B1): the laptop runs it first at A4, before anything moves.

    python stand_runner.py soak --seconds 60 [--port COM6] [--settings ...] [--out ...]

It opens the port exactly as the SDK does (``firmware.mcu_port``: DTR untouched, read timeout 0.5 s) and reads it
with the SDK reader's own loop (``ser.readline()`` on a thread), so it sees the same delivery the runner will. It
SENDS NOTHING: no H, no V, no T (the SDK's ``connect()``, which sends H, is not used). Opening the port may reset
FRONT; nothing moves either way.

It logs every line with its receipt time (``time.perf_counter``, written as it goes) and prints, from the moment
all three boards stream (the start-up -- a FRONT reset, the role election -- is reported apart):
  * the read batches (lines received within ``BATCH_JOIN_S`` of each other): gaps p50 / p95 / p99 / max, lines per
    batch and each batch's span (first to last line), plus the clock resolution of ``time.monotonic`` (the
    runner's clock: 15.6 ms on Windows before Python 3.13);
  * frames per second per board, and the FRONT frames between consecutive LEFT / RIGHT lines;
  * the limits they imply for ``link_silence_s`` and ``follower_stale_frames``, against the settings in force. If
    the reader does not batch, the limits simply stay tight. ``post_h_skip_frames`` is not implied by a receive-only
    soak (it covers FRONT's relay of an H); it stays 2 unless the post-H watch false-trips.

Limit: this reader is lighter than the runner's (no recorder row and no parser queue per line, an idle main thread),
so the runner's own delivery can only batch more, never less: the runner's B3 report repeats the measurement.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .telemetry import BATCH_JOIN_S, RobotState, quantiles

#: fw3's planned host-silence watchdog is about 0.75-1.0 s; the runner's own dead-link limit stays below it
FW3_WATCHDOG_MIN_S = 0.75


def _start(rx) -> int:
    """Index of the first line after which all three boards have sent telemetry (0 if they never all do)."""
    seen = set()
    for i, (_t, line) in enumerate(rx):
        role = line.split(";", 1)[0].strip() if ";" in line[:7] else None
        if role in ("FRONT", "LEFT", "RIGHT"):
            seen.add(role)
            if len(seen) == 3:
                return i
    return 0


def analyse(rx, settings=None) -> dict:
    """``rx``: ``[(receipt time, line), ...]`` in order. Returns the soak's numbers and the implied limits, from the
    moment all three boards stream."""
    i0 = _start(rx)
    startup_s = rx[i0][0] - rx[0][0] if rx else 0.0
    rx = rx[i0:]
    st = RobotState()
    spans, b0, last = [], None, None
    for t, line in rx:
        st.feed(line, t)
        if last is None or t - last > BATCH_JOIN_S:
            if b0 is not None:
                spans.append(last - b0)
            b0 = t
        last = t
    dur = (rx[-1][0] - rx[0][0]) if len(rx) > 1 else 0.0
    try:
        res = time.get_clock_info("monotonic").resolution
    except Exception:  # noqa: BLE001
        res = None
    out = {"lines": len(rx), "seconds": dur, "startup_s": startup_s, "batch_join_s": BATCH_JOIN_S,
           "monotonic_resolution_s": res, **st.batch_stats(), "batch_span_s": quantiles(spans, p95=True),
           "board_hz": {b: (st.board_lines[b] / dur if dur > 0 else None) for b in ("FRONT", "LEFT", "RIGHT")},
           "follower_front_frame_gaps": {b: st.follower_frame_gap_stats(b) for b in ("LEFT", "RIGHT")},
           "err_fwd": dict(st.err_fwd)}
    gmax = out["gaps_s"].get("max")
    fg = [g.get("max") for g in out["follower_front_frame_gaps"].values() if g.get("n")]
    implied = {
        # a dead link: the batch max with a margin, never below the default floor
        "link_silence_s": None if gmax is None else round(max(0.45, 1.3 * gmax + 0.05), 3),
        "follower_stale_frames": (max(fg) + 1) if fg else None,
        "batched": bool(out["gaps_s"].get("p50") is not None and out["gaps_s"]["p50"] > 0.03),
    }
    notes = []
    if implied["link_silence_s"] is not None and implied["link_silence_s"] >= FW3_WATCHDOG_MIN_S:
        notes.append(f"the batch max {gmax:.3f} s needs a dead-link limit near fw3's ~{FW3_WATCHDOG_MIN_S} s "
                     "watchdog: stop and ask before any armed step")
    if res is not None and res > 0.005:
        notes.append(f"time.monotonic ticks at {res * 1e3:.1f} ms here (Python before 3.13 on Windows): host-time "
                     "limits are quantised; the board-time rules are counts and do not care")
    if settings is not None:
        if implied["link_silence_s"] is not None and settings.link_silence_s < implied["link_silence_s"]:
            notes.append(f"link_silence_s {settings.link_silence_s:g} is below the implied "
                         f"{implied['link_silence_s']:g}: raise it (range 0.45-0.7) or stop and ask")
        if implied["follower_stale_frames"] is not None and settings.follower_stale_frames < implied[
                "follower_stale_frames"] - 1:
            notes.append(f"a follower went {implied['follower_stale_frames'] - 1} FRONT frames without a line: "
                         f"follower_stale_frames {settings.follower_stale_frames} would trip on it")
    out["implied"] = implied
    out["notes"] = notes
    return out


def soak(target, *, baud: int, seconds: float, out_dir, settings=None, say=print) -> dict:
    """Open ``target`` (an ``McuSerialTarget``), read for ``seconds``, close. Never writes to the port."""
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    d = Path(out_dir) / f"{stamp}_soak"
    d.mkdir(parents=True, exist_ok=True)
    rx: list = []
    stop = threading.Event()
    log = open(d / "raw.log", "w", encoding="utf-8", buffering=1)      # written as it goes: a Ctrl-C keeps the run
    say(f"soak: opening {target} (receive only: nothing is sent; opening may reset FRONT) for {seconds:g} s")
    ser = target.open(baud=baud)
    err: list = []

    def reader():
        while not stop.is_set():
            try:
                raw = ser.readline()                 # the SDK reader's own call
            except Exception as exc:  # noqa: BLE001
                err.append(f"{type(exc).__name__}: {exc}")
                return
            if raw:
                t = time.perf_counter()
                line = raw.decode("utf-8", errors="replace").strip()
                rx.append((t, line))
                try:
                    log.write(f"{t:.6f}\tRX\t{line}\n")
                except Exception:  # noqa: BLE001
                    pass

    th = threading.Thread(target=reader, name="soak-reader", daemon=True)
    th.start()
    try:
        end = time.monotonic() + float(seconds)
        while time.monotonic() < end and th.is_alive():
            time.sleep(0.2)
    finally:
        stop.set()
        try:
            cancel = getattr(ser, "cancel_read", None)
            if callable(cancel):
                cancel()
        except Exception:  # noqa: BLE001
            pass
        th.join(2.0)
        ser.close()
        log.close()
    rx = [x for x in rx if x[1]]
    res = analyse(rx, settings) if rx else {"lines": 0, "notes": ["no line received"]}
    res["reader_error"] = err[0] if err else None
    res["target"] = str(target)
    (d / "soak.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    g = res.get("gaps_s", {})
    say(f"soak: {res['lines']} lines in {res.get('seconds', 0):.1f} s after a {res.get('startup_s', 0):.1f} s "
        f"start-up; read batches p50 / p95 / p99 / max {g.get('p50')} / {g.get('p95')} / {g.get('p99')} / "
        f"{g.get('max')} s; lines per batch {res.get('lines_per_batch')}; batch span {res.get('batch_span_s')}; "
        f"monotonic resolution {res.get('monotonic_resolution_s')} s; board Hz {res.get('board_hz')}; FRONT frames between follower lines "
        f"{res.get('follower_front_frame_gaps')}; ERR FWD {res.get('err_fwd')}")
    say(f"soak: implied {res.get('implied')}")
    for n in res["notes"]:
        say("soak: NOTE " + n)
    say(f"soak: written to {d}")
    return res
