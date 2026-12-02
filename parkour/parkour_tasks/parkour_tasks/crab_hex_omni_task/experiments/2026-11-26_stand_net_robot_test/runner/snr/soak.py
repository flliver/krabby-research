"""The receive-only port soak (HOST_REVIEW_3 B1): the laptop runs it first at A4, before anything moves.

    python stand_runner.py soak --seconds 60 [--port COM6] [--settings ...] [--out ...]

It opens the port exactly as the SDK does (``firmware.mcu_port``: DTR untouched, read timeout 0.5 s) and reads it
with the SDK reader's own loop (``ser.readline()`` on a thread), so it sees the same delivery the runner will. It
SENDS NOTHING: no H, no V, no T (the SDK's ``connect()``, which sends H, is not used). Opening the port may reset
FRONT; nothing moves either way.

It logs every line with its receipt time (``time.perf_counter``, written as it goes) and prints, from the moment
all three boards stream (the start-up -- a FRONT reset, the role election -- is reported apart):
  * the receipt batches (lines received within ``BATCH_JOIN_S`` of each other, labelled "5 ms join"): gaps p50 /
    p95 / p99 / max and lines per batch, plus the clock resolution of ``time.monotonic`` (the runner's clock: 15.6 ms
    on Windows before Python 3.13). HOST_REVIEW_5 B3: no span from this join (a reader slower than 5 ms a line splits
    every batch, and the span then reads 0); the read-out spans below come from the port's backlog;
  * frames per second per board, and the FRONT frames between consecutive LEFT / RIGHT lines;
  * the limits they imply for ``link_silence_s`` and ``follower_stale_frames``, against the settings in force. If
    the reader does not batch, the limits simply stay tight. ``post_h_skip_frames`` is not implied by a receive-only
    soak (it covers FRONT's relay of an H); it stays 2 unless the post-H watch false-trips;
  * HOST_REVIEW_4 B3: the port's input backlog (``in_waiting``) after every line, and each READ-OUT's span (the lines
    read from a non-empty backlog until it reads 0: one driver batch, however slowly the reader drains it), against
    ``post_h_first_batch_s``; a NOTE when its p99 is above it (the runner's post-H watch also waits for that drain).
    HOST_REVIEW_5 B1: the stretches between successive drains, with a NOTE for any longer than a post-H watch
    tolerates (``undrained_limit_s``, the runner's own limit); B2: each row carries the line's raw byte length, so
    a driver fill that ends between a CRLF's ``\r`` and ``\n`` still counts as a drain;
  * HOST_REVIEW_4 B1: the main thread runs the runner's own service cadence (``time.sleep(0.003)`` per pass) and
    reports the gaps between passes (p50 / p99 / p99.9 / max) against PLAN's 100 ms loop-stall limit (``loop_stall_
    extra_s``; the limit is Nick's decision, this is the data for it);
  * T4-6: a NOTE when the most FRONT frames between follower lines equals ``follower_stale_frames`` (zero margin).

Limit: this reader is lighter than the runner's (no recorder row and no parser queue per line, an idle main thread),
so the runner's own delivery can only batch more, never less: the runner's B3 report repeats the measurement.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .telemetry import BATCH_JOIN_S, GapHist, RobotState, quantiles, starts_a_line, undrained_limit_s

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


def drains(rx) -> list:
    """Per row ``(t, line, in_waiting after[, in_waiting before[, raw bytes]])``: True where that line drained the
    driver -- the backlog read 0 after it, or the NEXT line was not all there when its read began (the driver ran dry
    inside it: a batch that ends mid-line, review r5 M1). HOST_REVIEW_5 B2: "all there" is against the line's raw byte
    length (CRLF included) when the row carries it, else the stripped line plus its newline. None where the port
    reports no backlog."""
    out = []
    for i, row in enumerate(rx):
        if len(row) < 3 or row[2] is None:
            out.append(None)
            continue
        d = row[2] <= 0
        if not d and i + 1 < len(rx) and len(rx[i + 1]) >= 4 and rx[i + 1][3] is not None:
            nxt = rx[i + 1]
            nbytes = nxt[4] if len(nxt) >= 5 and nxt[4] is not None else len(nxt[1]) + 1
            d = nxt[3] < nbytes
        out.append(d)
    return out


def readout_spans(rx) -> list:
    """The span (s) of each read-out: from the first line read after a drain to the line that drained the driver.
    Rows without a backlog reading are skipped."""
    spans, t0 = [], None
    for row, d in zip(rx, drains(rx)):
        if d is None:
            continue
        if t0 is None:
            t0 = row[0]
        if d:
            spans.append(row[0] - t0)
            t0 = None
    return spans


def drain_intervals(rx) -> list:
    """HOST_REVIEW_5 B1: the time (s) between successive drains. An H sent just after one drain is placed by the
    next, so the longest of these is the longest a post-H watch can wait for its drain. Derived from the drains
    themselves, never from the 5 ms receipt join (a slow reader splits every join)."""
    ts = [row[0] for row, d in zip(rx, drains(rx)) if d]
    return [b - a for a, b in zip(ts, ts[1:])]


def undrained(rx, limit_s: float) -> dict:
    """The drain-to-drain stretches against ``limit_s`` (``undrained_limit_s``): how many a post-H watch could not
    verify through, and the longest; plus the time from the last drain to the end of the soak."""
    iv = drain_intervals(rx)
    dr = drains(rx)
    if not any(d is not None for d in dr):
        return {"n": 0, "note": "the port reports no backlog"}
    last = max((row[0] for row, d in zip(rx, dr) if d), default=None)
    tail = (rx[-1][0] - last) if (last is not None and rx) else None
    return {"n": len(iv), "max_s": round(max(iv), 4) if iv else None, "limit_s": round(limit_s, 4),
            "over_limit": sum(1 for x in iv if x > limit_s), "tail_s": None if tail is None else round(tail, 4)}


def analyse(rx, settings=None, svc=None) -> dict:
    """``rx``: ``[(receipt time, line[, in_waiting]), ...]`` in order. Returns the soak's numbers and the implied
    limits, from the moment all three boards stream. ``svc``: the main thread's service-pass gap stats."""
    rx = [tuple(x) for x in rx]
    i0 = _start([x[:2] for x in rx])
    startup_s = rx[i0][0] - rx[0][0] if rx else 0.0
    rx = rx[i0:]
    st = RobotState()
    for row in rx:
        st.feed(row[1], row[0])
    dur = (rx[-1][0] - rx[0][0]) if len(rx) > 1 else 0.0
    try:
        res = time.get_clock_info("monotonic").resolution
    except Exception:  # noqa: BLE001
        res = None
    out = {"lines": len(rx), "seconds": dur, "startup_s": startup_s, "batch_join_s": BATCH_JOIN_S,
           "monotonic_resolution_s": res, **st.batch_stats(),
           "board_hz": {b: (st.board_lines[b] / dur if dur > 0 else None) for b in ("FRONT", "LEFT", "RIGHT")},
           "follower_front_frame_gaps": {b: st.follower_frame_gap_stats(b) for b in ("LEFT", "RIGHT")},
           "err_fwd": dict(st.err_fwd)}
    ro = readout_spans(rx)
    has_backlog = any(len(x) >= 3 and x[2] is not None for x in rx)
    out["readout_span_s"] = quantiles(ro, p95=True) if ro else {
        "n": 0, "note": "the port reports no backlog" if not has_backlog else "the backlog never read 0"}
    if settings is None:
        from .config import Settings  # noqa: PLC0415
        lim_s = undrained_limit_s(Settings())
    else:
        lim_s = undrained_limit_s(settings)
    out["undrained"] = undrained(rx, lim_s)
    di = drain_intervals(rx)
    out["drain_interval_s"] = quantiles(di, p95=True) if di else {"n": 0}
    if svc is not None:
        out["service_gaps_s"] = svc
    gmax = out["gaps_s"].get("max")
    fg = [g.get("max") for g in out["follower_front_frame_gaps"].values() if g.get("n")]
    rs = out["readout_span_s"]
    if di:                                   # B3: batched = the drains come apart, not the 5 ms receipt join
        batched, src = bool(out["drain_interval_s"]["p50"] > 0.03), "drain intervals p50"
    else:
        batched, src = bool(out["gaps_s"].get("p50") is not None and out["gaps_s"]["p50"] > 0.03), \
            "receipt batches (5 ms join) gap p50: the port reports no backlog"
    implied = {
        # a dead link: the batch max with a margin, never below the default floor
        "link_silence_s": None if gmax is None else round(max(0.45, 1.3 * gmax + 0.05), 3),
        "follower_stale_frames": (max(fg) + 1) if fg else None,
        "batched": batched, "batched_from": src,
        # the first-batch window must cover a read-out (the runner also waits for its drain): 1.5 x p99 + 15 ms
        # (B2: p99, not the max: one split fill must not set it), never below the settable 0.03
        "post_h_first_batch_s": (round(max(0.03, 1.5 * rs["p99"] + 0.015), 3) if rs.get("n") else None),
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
        elif implied["follower_stale_frames"] is not None and settings.follower_stale_frames == implied[
                "follower_stale_frames"] - 1:
            notes.append(f"a follower went exactly {settings.follower_stale_frames} FRONT frames without a line: "
                         f"follower_stale_frames {settings.follower_stale_frames} has zero margin over it (T4-6: a "
                         "relay loss is a gap of 3; if the armed ERR FWD policy changes, raise it to 4)")
        ud = out["undrained"]
        if has_backlog and not ro:
            notes.append("the port reports a backlog but it never read 0: the runner's post-H watch would never "
                         "verify (every H ends 'H NOT VERIFIED'): stop and ask")
        elif ud.get("over_limit"):
            notes.append(f"{ud['over_limit']} of {ud['n']} stretches between drains were longer than "
                         f"{ud['limit_s']:g} s (max {ud['max_s']:g} s): an H sent in one ends its post-H watch "
                         "unverified ('frames arrived after the H but could not be placed'): stop and ask")
        ip = implied["post_h_first_batch_s"]
        if ip is not None and ip > 0.15:
            notes.append(f"the read-outs imply post_h_first_batch_s {ip:g}, outside the settable 0.03-0.15: stop "
                         "and ask")
        if rs.get("n") and rs["p99"] > settings.post_h_first_batch_s:
            notes.append(f"read-out span p99 {rs['p99']:.3f} s is above post_h_first_batch_s "
                         f"{settings.post_h_first_batch_s:g}: the reader drains a batch slowly; the post-H watch "
                         "waits for the drain, but stop and ask before C1 / B5 hands-on steps")
        if svc and svc.get("n"):
            if svc["max"] > settings.loop_stall_extra_s:
                notes.append(f"a service pass came {svc['max'] * 1e3:.0f} ms after the last one (limit "
                             f"{settings.loop_stall_extra_s * 1e3:.0f} ms, PLAN): armed, that is a loop_stall abort; "
                             "Nick decides the limit")
            elif svc["max"] > 0.5 * settings.loop_stall_extra_s:
                notes.append(f"service-pass gap max {svc['max'] * 1e3:.0f} ms is above half the "
                             f"{settings.loop_stall_extra_s * 1e3:.0f} ms loop-stall limit")
    out["implied"] = implied
    out["notes"] = notes
    return out


def soak(target, *, baud: int, seconds: float, out_dir, settings=None, say=print) -> dict:
    """Open ``target`` (an ``McuSerialTarget``), read for ``seconds``, close. Never writes to the port."""
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    d = Path(out_dir) / f"{stamp}_soak"
    d.mkdir(parents=True, exist_ok=True)
    rx: list = []
    dropped = [0]
    stop = threading.Event()
    log = open(d / "raw.log", "w", encoding="utf-8", buffering=1)      # written as it goes: a Ctrl-C keeps the run
    say(f"soak: opening {target} (receive only: nothing is sent; opening may reset FRONT) for {seconds:g} s")
    ser = target.open(baud=baud)
    err: list = []
    part = [b"", 0.0]                        # a held partial line and when its first fragment came
    discard = [False]                        # dropping the rest of a line up to its newline
    before = [None]                          # the backlog just before each read (a batch ending mid-line)

    def reader():
        while not stop.is_set():
            try:
                before[0] = int(ser.in_waiting)
            except Exception:  # noqa: BLE001
                before[0] = None
            try:
                raw = ser.readline()                 # the SDK reader's own call
            except Exception as exc:  # noqa: BLE001
                err.append(f"{type(exc).__name__}: {exc}")
                return
            if raw:
                # R4-3 / HOST_REVIEW_5 E: the tee's rules (link.TeeSerial.readline): a read without a newline is held
                # and joined to the next; one held over 1 s, or over 4096 B, is dropped with the rest of its line
                # (an aged head's tail is kept only when it starts a line: a boot banner, a role tag, SENS/ERR/...)
                w_before = before[0]
                now = time.perf_counter()
                joined = False
                if part[0]:
                    if now - part[1] > 1.0:
                        dropped[0] += 1
                        if not starts_a_line(raw.decode("utf-8", errors="replace").strip()):
                            discard[0] = True
                    else:
                        raw = part[0] + raw
                        joined = True
                    part[0] = b""
                if discard[0]:
                    if raw.endswith(b"\n"):
                        discard[0] = False
                    continue
                if not raw.endswith(b"\n"):
                    if len(raw) > 4096:
                        dropped[0] += 1
                        discard[0] = True
                        continue
                    if not joined:
                        part[1] = now
                    part[0] = raw
                    continue
                t = time.perf_counter()
                try:
                    waiting = int(ser.in_waiting)
                except Exception:  # noqa: BLE001
                    waiting = None
                line = raw.decode("utf-8", errors="replace").strip()
                rx.append((t, raw.decode("utf-8", errors="replace").rstrip("\r\n"), waiting, w_before, len(raw)))
                try:
                    log.write(f"{t:.6f}\tRX\t{w_before}\t{waiting}\t{line}\n")
                except Exception:  # noqa: BLE001
                    pass

    th = threading.Thread(target=reader, name="soak-reader", daemon=True)
    th.start()
    svc = GapHist(getattr(settings, "loop_stall_extra_s", None))
    try:
        end = time.monotonic() + float(seconds)
        last = time.monotonic()
        while time.monotonic() < end and th.is_alive():
            time.sleep(0.003)                    # the runner's service cadence (Runner.wait poll_s)
            now = time.monotonic()
            svc.add(now - last)
            last = now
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
    res = analyse(rx, settings, svc.stats()) if rx else {"lines": 0, "notes": ["no line received"],
                                                          "service_gaps_s": svc.stats()}
    res["reader_error"] = err[0] if err else None
    res["partials_dropped"] = dropped[0]
    res["target"] = str(target)
    (d / "soak.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    g = res.get("gaps_s", {})
    say(f"soak: {res['lines']} lines in {res.get('seconds', 0):.1f} s after a {res.get('startup_s', 0):.1f} s "
        f"start-up; receipt batches (5 ms join) gap p50 / p95 / p99 / max {g.get('p50')} / {g.get('p95')} / "
        f"{g.get('p99')} / {g.get('max')} s; lines per batch {res.get('lines_per_batch')}; "
        f"monotonic resolution {res.get('monotonic_resolution_s')} s; board Hz {res.get('board_hz')}; FRONT frames between follower lines "
        f"{res.get('follower_front_frame_gaps')}; ERR FWD {res.get('err_fwd')}; read-out span (backlog) "
        f"{res.get('readout_span_s')} (perf_counter); drain-to-drain {res.get('drain_interval_s')}; undrained "
        f"stretches {res.get('undrained')}; service-pass gaps {res.get('service_gaps_s')}")
    say(f"soak: implied {res.get('implied')}")
    for n in res["notes"]:
        say("soak: NOTE " + n)
    say(f"soak: written to {d}")
    return res
