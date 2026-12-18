"""Read and decode a run log (``firmware.stm.run_log``): the manifest, events and frames.

Frames are kept raw on disk and decoded here with the repo's DBC (``codec.decode_frame``), plus
the desk rig's IMU frames (``imu_slots``). An unknown id stays raw. A torn last line (the
process was killed mid-write) and any unparsable line are reported, never silently dropped.
Rows are sorted by their monotonic stamp (rows from different threads can be written a few ms
out of order).

    python -m firmware.stm.run_log_reader <dir> summary
    python -m firmware.stm.run_log_reader <dir> frames [--decode] [--since S] [--until S]
    python -m firmware.stm.run_log_reader <dir> events [--since S] [--until S]
    python -m firmware.stm.run_log_reader <dir> stroke [--run N]

``--since``/``--until`` are seconds on the log's monotonic clock. ``stroke`` (P3a A7) reads each
``stroke`` routine's legs back from the frames (every one, or run ``--run N``'s): per leg, its
count at each end from the board's TELEMETRY, its end current from STATUS (the median over the
leg's last 0.3 s), the end class that current gives against the threshold the routine printed,
and the largest duty sent to the joint; and whether they agree with what the routine reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from firmware.stm import ids, imu_slots

CAN_ERR_FLAG = 0x20000000

# A board whose TELEMETRY rows are further apart than this is listed in the summary
# (``robot_state.STALE_AFTER_S``: three 50 ms periods).
GAP_S = 0.150


@dataclass(frozen=True)
class FrameRow:
    mono: float
    bus: str
    direction: str  # "rx" or "tx"
    can_id: int
    data: bytes
    is_fd: bool
    brs: bool
    is_error: bool
    line: int
    name: str | None = None
    fields: dict[str, Any] | None = None


def parse_frame_line(text: str, line: int = 0) -> FrameRow:
    """One ``frames.log`` row; raises ``ValueError`` if it isn't one."""
    parts = text.split()
    if len(parts) not in (3, 4) or not (parts[0].startswith("(") and parts[0].endswith(")")):
        raise ValueError(f"not a frame row: {text!r}")
    mono = float(parts[0][1:-1])
    bus = parts[1]
    frame = parts[2]
    direction = "rx"
    if len(parts) == 4:
        if parts[3] not in ("R", "T"):
            raise ValueError(f"bad direction in {text!r}")
        direction = "rx" if parts[3] == "R" else "tx"
    ident, sep, rest = frame.partition("#")
    if not sep:
        raise ValueError(f"no '#' in {text!r}")
    can_id = int(ident, 16)
    is_fd = rest.startswith("#")
    brs = False
    if is_fd:
        flags = int(rest[1], 16)
        brs = bool(flags & 0x01)
        rest = rest[2:]
    data = bytes.fromhex(rest)
    is_error = bool(can_id & CAN_ERR_FLAG)
    if is_error:
        can_id &= ~CAN_ERR_FLAG
    return FrameRow(mono, bus, direction, can_id, data, is_fd, brs, is_error, line)


def decode(row: FrameRow) -> FrameRow:
    """*row* with ``name`` and ``fields`` filled from the DBC (unknown ids keep ``fields=None``)."""
    from dataclasses import replace

    from firmware.stm import codec

    if row.is_error:
        return replace(row, name="ERROR_FRAME")
    slot = imu_slots.RIG_IMU_IDS.get(row.can_id)
    if slot is not None:
        try:
            return replace(row, name=f"RIG_IMU_{slot}", fields=imu_slots.decode_rig_imu(row.data))
        except Exception:  # noqa: BLE001
            return replace(row, name=f"RIG_IMU_{slot}")
    try:
        decoded = codec.decode_frame(row.can_id, row.data)
    except Exception:  # noqa: BLE001 - undecodable payload: keep it raw
        decoded = None
    if decoded is None:
        return row
    name, fields = decoded
    return replace(row, name=name, fields=fields)


def _lines(path: Path) -> tuple[list[tuple[int, str]], bool]:
    """Complete lines (1-based numbers) and whether the last one was torn (no newline)."""
    if not path.exists():
        return [], False
    raw = path.read_bytes()
    torn = bool(raw) and not raw.endswith(b"\n")
    text = raw.decode("utf-8", errors="replace").split("\n")
    if text and text[-1] == "":
        text.pop()
    lines = list(enumerate(text, start=1))
    if torn:
        lines.pop()
    return lines, torn


@dataclass
class Run:
    """One run log, read from its folder."""

    dir: Path
    manifest: dict[str, Any] | None
    torn: dict[str, bool] = field(default_factory=dict)
    bad_lines: dict[str, list[int]] = field(default_factory=dict)
    _events: list[dict[str, Any]] | None = None
    _frames: list[FrameRow] | None = None

    def events(self) -> list[dict[str, Any]]:
        if self._events is None:
            lines, torn = _lines(self.dir / "events.jsonl")
            self.torn["events"] = torn
            events, bad = [], []
            for number, text in lines:
                try:
                    events.append(json.loads(text))
                except ValueError:
                    bad.append(number)
            self.bad_lines["events"] = bad
            events.sort(key=lambda e: e.get("seq", 0))
            self._events = events
        return self._events

    def event_gaps(self) -> list[tuple[int, int]]:
        """``(first missing seq, last missing seq)`` for each gap in the events' seq."""
        gaps = []
        expected = 1
        for event in self.events():
            seq = event.get("seq", 0)
            if seq > expected:
                gaps.append((expected, seq - 1))
            expected = max(expected, seq + 1)
        return gaps

    def frames(
        self, decode_rows: bool = False, since: float | None = None, until: float | None = None
    ) -> list[FrameRow]:
        if self._frames is None:
            lines, torn = _lines(self.dir / "frames.log")
            self.torn["frames"] = torn
            rows, bad = [], []
            for number, text in lines:
                try:
                    rows.append(parse_frame_line(text, number))
                except (ValueError, IndexError):
                    bad.append(number)
            self.bad_lines["frames"] = bad
            rows.sort(key=lambda r: r.mono)  # stable: equal stamps keep file order
            self._frames = rows
        rows = [
            r
            for r in self._frames
            if (since is None or r.mono >= since) and (until is None or r.mono <= until)
        ]
        return [decode(r) for r in rows] if decode_rows else rows


def read_run(directory: str | Path) -> Run:
    directory = Path(directory)
    manifest = None
    path = directory / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
    return Run(directory, manifest)


def summary(run: Run) -> dict[str, Any]:
    frames = run.frames(decode_rows=True)
    events = run.events()
    counts: Counter[str] = Counter()
    telemetry_times: dict[int, list[float]] = defaultdict(list)
    for row in frames:
        counts[f"{row.name or hex(row.can_id)} {row.direction}"] += 1
        if row.direction == "rx" and not row.is_error:
            leg = ids.telemetry_leg_id_from_frame(row.can_id)
            if leg is not None:
                telemetry_times[leg].append(row.mono)
    gaps = {}
    span = (frames[0].mono, frames[-1].mono) if frames else None
    for leg, times in sorted(telemetry_times.items()):
        # Also a board heard late, or one that stopped and never came back (to the log's end).
        edges = [span[0], *times, span[1]] if span else times
        found = [
            {"after": round(a, 6), "gap_s": round(b - a, 4)}
            for a, b in zip(edges, edges[1:])
            if b - a > GAP_S
        ]
        if found:
            gaps[leg] = found
    closed = [e for e in events if e.get("kind") == "closed"]
    return {
        "dir": str(run.dir),
        "commit": (run.manifest or {}).get("commit"),
        "census": (run.manifest or {}).get("census"),
        "frames": len(frames),
        "span_s": round(frames[-1].mono - frames[0].mono, 6) if frames else 0.0,
        "first_mono": frames[0].mono if frames else None,
        "last_mono": frames[-1].mono if frames else None,
        "frame_counts": dict(sorted(counts.items())),
        "telemetry_gaps": gaps,
        "events": len(events),
        "event_kinds": dict(sorted(Counter(e.get("kind") for e in events).items())),
        "event_seq_gaps": run.event_gaps(),
        "closed": bool(closed),
        "closed_totals": closed[-1] if closed else None,
        "torn": dict(run.torn),
        "bad_lines": {k: v for k, v in run.bad_lines.items() if v},
    }


STROKE_STALL_S = 0.3  # routines.STALL_S: an end's current is read over the leg's last 0.3 s
STROKE_COUNT = {"pot": "POT", "hall": "HALL"}


def _median(values: list[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def stroke_legs(result: dict[str, Any]) -> list[tuple[dict[str, Any], float | None, Any]]:
    """``(leg, threshold_ma, seek step VREF or None)`` for each leg of a stroke routine's result."""
    if result.get("mode") == "seek":
        return [
            (leg, step.get("threshold_ma"), step.get("vref_mv"))
            for step in result.get("steps") or []
            for leg in step.get("legs") or []
        ]
    return [(leg, result.get("threshold_ma"), None) for leg in result.get("legs") or []]


def stroke_trace(run: Run, leg_id: int, joint_id: int, feedback: str, leg: dict[str, Any], threshold: float | None) -> dict[str, Any]:
    """One stroke leg read back from the frames between its ``t0`` and ``t1``."""
    t0, t1 = float(leg["t0"]), float(leg["t1"])
    counts, currents, duties = [], [], []
    count_key, current_key, duty_key = f"J{joint_id}_{STROKE_COUNT[feedback]}", f"J{joint_id}_CURRENT_MA", f"L{leg_id}_J{joint_id}"
    for row in run.frames(decode_rows=True, since=t0, until=t1):
        if row.is_error or row.fields is None:
            continue
        if row.direction == "rx" and ids.telemetry_leg_id_from_frame(row.can_id) == leg_id and count_key in row.fields:
            counts.append((row.mono, int(row.fields[count_key])))
        elif row.direction == "rx" and ids.status_leg_id_from_frame(row.can_id) == leg_id and current_key in row.fields:
            currents.append((row.mono, float(row.fields[current_key])))
        elif row.direction == "tx" and row.can_id == ids.CAN_ID_SET_DUTY and duty_key in row.fields:
            duties.append(float(row.fields[duty_key]))
    end_ma = _median([i for t, i in currents if t >= t1 - STROKE_STALL_S])
    end_class = None
    if end_ma is not None and threshold is not None:
        end_class = "switch" if end_ma <= threshold else "mechanical"
    out = {
        "sign": leg.get("sign"),
        "t0": t0,
        "t1": t1,
        "telemetry": len(counts),
        "status": len(currents),
        "start": counts[0][1] if counts else None,
        "end": counts[-1][1] if counts else None,
        "end_ma": None if end_ma is None else round(end_ma, 1),
        "end_class": end_class,
        "max_duty_sent": max((abs(d) for d in duties), default=None),
        "routine": {k: leg.get(k) for k in ("outcome", "start", "end", "end_class", "stall_class", "end_ma")},
    }
    routine_class = leg.get("end_class") or leg.get("stall_class")
    asked = abs(float(leg.get("duty") or 0.0))
    sent = out["max_duty_sent"]
    if sent is None:  # nothing sent: only a leg that ended on its first reading (a count already reached)
        out["duty_agrees"] = t1 - t0 < 0.1
    else:
        out["duty_agrees"] = abs(sent - asked) <= 0.002  # the wire's 0.001 steps
    out["agrees"] = (
        out["end"] == leg.get("end") and (routine_class is None or end_class == routine_class) and out["duty_agrees"]
    )
    return out


def stroke_summary(run: Run, run_no: int | None = None) -> list[dict[str, Any]]:
    """Every ``stroke`` routine end in the log (or only run *run_no*), its legs read back."""
    out = []
    for event in run.events():
        if event.get("kind") != "routine_end" or event.get("name") != "stroke":
            continue
        if run_no is not None and event.get("run") != run_no:
            continue
        result = event.get("result") or {}
        joint = str(result.get("joint") or "")
        if "." not in joint or result.get("feedback") not in STROKE_COUNT:
            continue
        leg_id, joint_id = (int(v) for v in joint.split("."))
        legs = []
        for leg, threshold, vref in stroke_legs(result):
            if leg.get("t0") is None or leg.get("t1") is None:
                continue
            trace = stroke_trace(run, leg_id, joint_id, result["feedback"], leg, threshold)
            trace["threshold_ma"] = threshold
            if vref is not None:
                trace["vref_mv"] = vref
            legs.append(trace)
        out.append({
            "run": event.get("run"), "joint": joint, "mode": result.get("mode"), "type": result.get("type"),
            "feedback": result.get("feedback"), "reason": event.get("reason"), "latched": event.get("latched"),
            "result": result.get("reason"), "legs": legs,
        })
    return out


def stroke_lines(strokes: list[dict[str, Any]]) -> list[str]:
    lines = []
    for stroke in strokes:
        lines.append(
            f"run {stroke['run']}: stroke {stroke['joint']} ({stroke['type']}, {stroke['feedback']}) {stroke['mode']}, "
            f"ended: {stroke['reason']}{' (latched)' if stroke['latched'] else ''}; {stroke['result']}"
        )
        for leg in stroke["legs"]:
            step = f"{leg['vref_mv']} mV " if "vref_mv" in leg else ""
            side = "-" if (leg["sign"] or 0) < 0 else "+"
            routine = leg["routine"]
            lines.append(
                f"  {step}{side} leg {leg['t0']:.3f}-{leg['t1']:.3f}: count {leg['start']} -> {leg['end']}, "
                f"end current {leg['end_ma']} mA (threshold {leg['threshold_ma']}) = {leg['end_class']}; "
                f"routine: {routine['outcome']}, {routine['start']} -> {routine['end']}, "
                f"{routine['end_class'] or routine['stall_class']}; max duty sent {leg['max_duty_sent']}"
                f"{'' if leg['duty_agrees'] else ' (NOT the duty the routine asked for: the routine ceiling?)'}; "
                f"{leg['telemetry']} TELEMETRY, {leg['status']} STATUS; {'agrees' if leg['agrees'] else 'DIFFERS'}"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m firmware.stm.run_log_reader", description=__doc__.splitlines()[0])
    parser.add_argument("dir", type=Path)
    parser.add_argument("what", choices=("summary", "frames", "events", "stroke"))
    parser.add_argument("--run", type=int, default=None, help="stroke: only this routine run")
    parser.add_argument("--decode", action="store_true", help="decode frames with the DBC")
    parser.add_argument("--since", type=float, default=None)
    parser.add_argument("--until", type=float, default=None)
    args = parser.parse_args(argv)
    run = read_run(args.dir)
    out = sys.stdout
    if args.what == "summary":
        out.write(json.dumps(summary(run), indent=2, default=repr) + "\n")
    elif args.what == "stroke":
        strokes = stroke_summary(run, args.run)
        if not strokes:
            print("no stroke routine ended in this log" + (f" as run {args.run}" if args.run is not None else ""), file=sys.stderr)
            return 1
        out.write("\n".join(stroke_lines(strokes)) + "\n")
    elif args.what == "events":
        for event in run.events():
            mono = event.get("mono", 0.0)
            if (args.since is None or mono >= args.since) and (args.until is None or mono <= args.until):
                out.write(json.dumps(event, default=repr) + "\n")
    else:
        for row in run.frames(decode_rows=args.decode, since=args.since, until=args.until):
            head = f"{row.mono:.6f} {row.bus} {row.direction} {row.can_id:03X}"
            if args.decode:
                fields = "" if row.fields is None else " " + json.dumps(row.fields, default=repr)
                out.write(f"{head} {row.name or '?'}{fields}\n")
            else:
                out.write(f"{head} {row.data.hex().upper()}\n")
    torn = [k for k, v in run.torn.items() if v]
    if torn:
        print(f"note: torn last line in {', '.join(torn)} (process killed mid-write)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
