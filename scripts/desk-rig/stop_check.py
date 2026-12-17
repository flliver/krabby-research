"""P2 B5: how fast each stop reaches the bus. Two steps.

    python scripts/desk-rig/stop_check.py capture --iface vcan0 --out FILE --duration S
    python scripts/desk-rig/stop_check.py report --capture FILE --run-log DIR

``capture`` listens on the interface and never sends: it opens it to receive, and nothing here
calls a send. It stamps each frame with ``time.monotonic()`` when it is received (python-can's
socketcan stamps are wall clock; the HAL's run log is on the monotonic clock, which is one clock
across processes on this host), and writes ``run_log_helpers.cap_line``'s format, one line a frame:
``<mono> <bus> <tx|rx> <id hex> <data hex>``.

``report`` reads the HAL's run log (``firmware.stm.run_log_reader``) and, for each ``stop`` event
(the end of a stream: its cause is the event's reason, and the ``owner`` and ``liveness`` events
before it say what the HAL saw), prints:

- the cause;
- the HAL's stamp: the stop's ``arrival``, which is the trigger's arrival, the liveness deadline
  (last on-time heartbeat + 0.5 s) or the time limit's start + limit, as the cause says; and when
  the HAL logged sending the stop's zero (the event's ``sent``);
- the time from that stamp to the stream's last SET_DUTY on the capture, and whether that frame is
  zero. The stream's end is the first SET_DUTY from 0.2 s before the stamp, or before ``sent`` if
  that is later, that is followed by 0.6 s with no SET_DUTY. Searching from ``sent`` keeps a stall
  of the HAL's before its zero from passing for the stream's end;
- the bound, 40 ms from the stamp, and PASS or FAIL. A stop passes only if its last SET_DUTY is
  zero, at most 40 ms after the stamp and not before it (the stop's own zero is sent after the
  stamp, so a last frame before it means the capture lacks it), and the capture shows the 0.6 s of
  quiet after it (from the next SET_DUTY, or from the capture's last line: the boards' telemetry,
  or the end line ``capture`` writes). It also fails if the HAL logged sending its zero (``sent``)
  more than 40 ms after the stamp, whatever the capture shows.

Exit 0 if every stop passes, 1 if one fails or the run log has no stop. The stamps in the capture
and the run log are microsecond-rounded, so the bound has 1 us of slack. A second stop less than
0.6 s after the first makes the first one's stream run to the second's zero (FAIL): one stop each.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from firmware.stm import codec, ids  # noqa: E402

BOUND_S = 0.040  # P2's stop bound: two 20 ms ticks
GAP_S = 0.6  # a gap this long ends a stream
LOOKBACK_S = 0.2  # the stream is searched from this long before the stamp
SLACK_S = 1e-6  # the stamps are rounded to a microsecond
END_MARK = "# end"  # capture's last line: "# end <mono>"

# The ids only a host sends: the capture can't see direction, so it reads it from the id.
_HOST_IDS = {ids.CAN_ID_SET_DUTY}
_HOST_IDS.update(range(ids.CAN_ID_CALIBRATE_BASE, ids.CAN_ID_TELEMETRY_BASE))
_HOST_IDS.update(range(ids.CAN_ID_CONFIG_REQUEST_BASE, ids.CAN_ID_CONFIG_REPLY_BASE))


def direction_of(can_id: int) -> str:
    return "tx" if can_id in _HOST_IDS else "rx"


def cap_line(mono: float, bus: str, can_id: int, data: bytes) -> str:
    """One capture line, in ``tests/unit/firmware/stm/run_log_helpers.cap_line``'s format."""
    return f"{mono:.6f} {bus} {direction_of(can_id)} {can_id:X} {data.hex()}\n"


# --- capture ----------------------------------------------------------------------------------


def _open_socketcan(iface: str) -> Any:
    import can

    # Receive only: python-can sends nothing unless asked, and nothing below asks.
    return can.interface.Bus(interface="socketcan", channel=iface, fd=True, receive_own_messages=False)


def capture(
    iface: str,
    out: str | Path,
    duration_s: float,
    bus_factory: Callable[[str], Any] | None = None,
) -> int:
    """Listen on *iface* for *duration_s* seconds, writing a line per frame (unbuffered, so a
    killed capture leaves what it saw). Returns the number of frames. *bus_factory* is for tests."""
    bus = (bus_factory or _open_socketcan)(iface)
    count = 0
    deadline = time.monotonic() + duration_s
    try:
        with open(out, "w", buffering=1) as f:
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    msg = bus.recv(min(0.1, remaining))
                    stamp = time.monotonic()
                    if msg is None or getattr(msg, "is_error_frame", False):
                        continue
                    f.write(cap_line(stamp, iface, int(msg.arbitration_id), bytes(msg.data)))
                    count += 1
            finally:
                f.write(f"{END_MARK} {time.monotonic():.6f}\n")  # the report's proof of quiet runs to here
    except KeyboardInterrupt:
        pass
    finally:
        bus.shutdown()
    return count


# --- report -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class DutyRow:
    mono: float
    data: bytes


@dataclass(frozen=True)
class StopReport:
    cause: str  # the stop event's reason
    kind: str  # owner silent / owner late / owner <transport detail> / time limit / stop / routine_stop / ...
    stamp: float | None  # the HAL's stamp (its monotonic clock)
    stamp_how: str  # what the stamp is
    last_mono: float | None  # the stream's last SET_DUTY on the capture
    elapsed_s: float | None  # last_mono - stamp
    last_is_zero: bool | None
    bound_s: float
    sent: float | None = None  # when the HAL logged sending the stop's zero
    quiet_s: float | None = None  # how long the capture shows no SET_DUTY after last_mono

    @property
    def sent_late(self) -> bool:
        """The HAL logged sending the stop's zero later than the bound. (``sent`` is stamped after
        the send returns, so a capture can show the zero a little before it: the capture's frame
        isn't compared with it. Judging by it alone means a capture that missed the zero can't pass
        a stop the HAL logged as late.)"""
        return self.sent is not None and self.stamp is not None and self.sent - self.stamp > self.bound_s + SLACK_S

    @property
    def passed(self) -> bool:
        return (
            self.elapsed_s is not None
            and -SLACK_S <= self.elapsed_s <= self.bound_s + SLACK_S
            and not self.sent_late
            and self.last_is_zero is True
            and self.quiet_s is not None
            and self.quiet_s >= GAP_S
        )


def read_capture(path: str | Path) -> tuple[list[DutyRow], float | None]:
    """The capture's SET_DUTY rows, oldest first, and the last time it shows (its end line, or
    its latest frame of any kind). A torn or unparsable line is skipped."""
    rows, last = [], None
    for text in Path(path).read_text().splitlines():
        parts = text.split()
        if text.startswith(END_MARK) and len(parts) == 3:
            try:
                last = max(last or 0.0, float(parts[2]))
            except ValueError:
                pass
            continue
        if len(parts) not in (4, 5):
            continue
        try:
            mono, can_id = float(parts[0]), int(parts[3], 16)
            data = bytes.fromhex(parts[4]) if len(parts) == 5 else b""
        except ValueError:
            continue
        last = mono if last is None else max(last, mono)
        if can_id == ids.CAN_ID_SET_DUTY:
            rows.append(DutyRow(mono, data))
    return sorted(rows, key=lambda r: r.mono), last


def read_duty_rows(path: str | Path) -> list[DutyRow]:
    """The capture's SET_DUTY rows, oldest first."""
    return read_capture(path)[0]


def quiet_after(rows: Sequence[DutyRow], end: DutyRow, capture_last: float | None) -> float | None:
    """How long the capture shows no SET_DUTY after *end*: to the next one, else to its last line."""
    later = [r.mono for r in rows if r.mono > end.mono]
    if later:
        return min(later) - end.mono
    return None if capture_last is None else capture_last - end.mono


def stream_end(rows: Sequence[DutyRow], since: float) -> DutyRow | None:
    """The last SET_DUTY of the stream running at *since*: the first row at or after it that is
    followed by a gap of ``GAP_S`` or more, else the last row. None if there is no row."""
    rows = [r for r in rows if r.mono >= since]
    for a, b in zip(rows, rows[1:]):
        if b.mono - a.mono >= GAP_S:
            return a
    return rows[-1] if rows else None


def _is_zero(row: DutyRow) -> bool:
    try:
        decoded = codec.decode_frame(ids.CAN_ID_SET_DUTY, row.data)
    except Exception:  # noqa: BLE001 - not a SET_DUTY we can read: not shown to be zero
        return False
    return decoded is not None and all(v == 0 for v in decoded[1].values())


_OWNER_GONE = re.compile(r"^owner gone: (\S+) \((.*)\)$")


def classify(reason: str) -> tuple[str, str | None]:
    """The kind of a stop's reason, and the owner it names (for an owner gone)."""
    found = _OWNER_GONE.match(reason)
    if found:
        owner, detail = found.groups()
        if detail.startswith("silent"):
            return "owner silent", owner
        if detail.startswith("late"):
            return "owner late", owner
        return f"owner {detail}", owner
    if reason.startswith("time limit"):
        return "time limit", None
    return re.split(r" from |: | \(", reason)[0], None


def report(capture_path: str | Path, run_log_dir: str | Path) -> list[StopReport]:
    """One ``StopReport`` for each ``stop`` event in the run log."""
    from firmware.stm.run_log_reader import read_run

    events = read_run(run_log_dir).events()
    duty, capture_last = read_capture(capture_path)
    reports = []
    for index, event in enumerate(events):
        if event.get("kind") != "stop":
            continue
        reason = str(event.get("reason"))
        kind, owner = classify(reason)
        stamp = event.get("arrival")
        how = "the trigger's arrival"
        if kind == "time limit":
            how = "time limit: the routine's start + limit"
        elif owner is not None:
            before = [
                e for e in events[:index] if e.get("kind") == "liveness" and e.get("owner") == owner
            ]
            if before and kind in ("owner silent", "owner late"):
                live = before[-1]
                window = float(live["gone_at"]) - float(live["last_on_time"])
                how = f"liveness deadline: last on-time {float(live['last_on_time']):.6f} + {window:g} s"
            else:
                how = "the transport's arrival stamp for the owner going"
        elif kind in ("stop", "routine_stop"):
            how = "the command's arrival"
        sent = event.get("sent")
        sent = None if sent is None else float(sent)
        end = None
        if stamp is not None:
            anchor = float(stamp) if sent is None else max(float(stamp), sent)
            end = stream_end(duty, anchor - LOOKBACK_S)
        reports.append(
            StopReport(
                cause=reason,
                kind=kind,
                stamp=None if stamp is None else float(stamp),
                stamp_how=how,
                last_mono=None if end is None else end.mono,
                elapsed_s=None if end is None or stamp is None else end.mono - float(stamp),
                last_is_zero=None if end is None else _is_zero(end),
                bound_s=BOUND_S,
                sent=sent,
                quiet_s=None if end is None else quiet_after(duty, end, capture_last),
            )
        )
    return reports


def format_report(r: StopReport, number: int, total: int) -> str:
    stamp = "none" if r.stamp is None else f"{r.stamp:.6f}"
    if r.sent is None:
        sent = "not logged"
    elif r.stamp is None:
        sent = f"{r.sent:.6f}"
    else:
        sent = f"{r.sent:.6f} ({(r.sent - r.stamp) * 1000.0:.1f} ms after the stamp)"
        if r.sent_late:
            sent += ": later than the bound"
    if r.elapsed_s is None:
        last = "none on the capture near the stamp"
    else:
        last = f"{r.last_mono:.6f} ({r.elapsed_s * 1000.0:.1f} ms after the stamp)"
        if r.elapsed_s < -SLACK_S:
            last += ": before the stamp, so the stop's own zero isn't on the capture"

    zero = {None: "n/a", True: "yes", False: "NO"}[r.last_is_zero]
    if r.quiet_s is None:
        quiet = "n/a"
    elif r.quiet_s >= GAP_S:
        quiet = f"yes ({r.quiet_s * 1000.0:.0f} ms with no SET_DUTY after it)"
    else:
        quiet = f"NOT SHOWN: the capture has only {r.quiet_s * 1000.0:.0f} ms after it ({GAP_S * 1000.0:.0f} ms needed)"
    verdict = "PASS" if r.passed else "FAIL"
    return "\n".join(
        [
            f"stop {number} of {total}: {r.kind}",
            f"  cause:         {r.cause}",
            f"  HAL stamp:     {stamp} ({r.stamp_how})",
            f"  HAL zero sent: {sent}",
            f"  last SET_DUTY: {last}",
            f"  last is zero:  {zero}",
            f"  stream ended:  {quiet}",
            f"  bound:         {r.bound_s * 1000.0:.0f} ms from the stamp: {verdict}",
        ]
    )


# --- command line -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture", help="listen-only capture of an interface")
    cap.add_argument("--iface", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--duration", type=float, required=True, metavar="S")
    rep = commands.add_parser("report", help="each stop's time from the HAL's stamp to the last SET_DUTY")
    rep.add_argument("--capture", required=True)
    rep.add_argument("--run-log", required=True)
    args = parser.parse_args(argv)
    if args.command == "capture":
        if not args.duration > 0:
            parser.error("--duration must be above 0")
        count = capture(args.iface, args.out, args.duration)
        print(f"captured {count} frames on {args.iface} into {args.out}")
        return 0
    reports = report(args.capture, args.run_log)
    if not reports:
        print("no stop events in the run log")
        return 1
    for n, r in enumerate(reports, start=1):
        print(format_report(r, n, len(reports)))
    failed = sum(1 for r in reports if not r.passed)
    print(
        f"{len(reports) - failed} of {len(reports)} stops within {BOUND_S * 1000.0:.0f} ms, ending in zero, "
        f"with the stream's end shown"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
