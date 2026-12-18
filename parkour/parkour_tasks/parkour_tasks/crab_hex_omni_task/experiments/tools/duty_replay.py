#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Replay a board log's duty through the duty actuator's motor law, at no load (P6a2 PR B). NOT A FIT.

Reads a P2 run log folder (``firmware/stm/run_log_reader.read_run``) or a ``candump -L`` capture, takes the SET_DUTY
the joint was sent (50 Hz) and runs it through the CPU law (``crab_hex_forward_task/mdp/duty_actuator.py``) with the
firmware's watchdog, wake delay and (if given) travel limits, at 1 ms, at no load; the current limit comes from the
VREF the board reported (STATUS DAC code). It does that at the prior band's centre, at its slow and fast speed corners
and at the reading scale's two ends, and writes, beside the logged TELEMETRY counts and STATUS current:

* ``<name>.png``: commanded duty, counts and current against time, logged and modelled;
* ``<name>.json``: per pulse (a run of nonzero SET_DUTY), the logged and modelled count change and mean current,
  where the log sits against the band, with the numbers (below the slow corner / between slow and centre / between
  centre and fast / above the fast corner; a corner that predicts no motion says so), and whether the logged count
  moved the way the model's does (``sign_agrees``: the model's counts use ``--count-sign``, else +1, the law's
  convention, never the log's). Paths in it are repo-relative, or the file name for a file outside the repo (its
  sha256 is in ``input``); a count scale given on the command line is marked unverified.

Nothing here touches a CAN interface: it reads files. ``--make-synthetic DIR`` writes a desk-rig-style run log (a
stroke on an SLA08 on its pot and a YH8 on hall, P3a's sitting-1 shape) from a board model on the desktop: the duty
law itself at its prior centre (``--board law``, a known answer) or the desk rig's ``JointModel`` (``--board
desk-rig``).

Examples (from the repo root, any Python with torch, cantools and matplotlib)::

    python .../duty_replay.py --candump plans/.../2026-12-17-yaw-m1-pulses.candump --joint 2.1 --role yaw \
        --motor z5d120 --feedback hall --counts-per-turn 981 --name yaw_m1_2026-12-17
    python .../duty_replay.py --run-log <P3a run log> --joint <leg>.<joint> --role hip --motor sla08 \
        --feedback pot --calibration <calibration.json> --cal-type sla08 --name p3a_sla08
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
TASKS = HERE.parents[3]
REPO = HERE.parents[6]
FWD_MDP = TASKS / "crab_hex_forward_task" / "mdp"
DUTY_PY = FWD_MDP / "duty_actuator.py"
DEFAULT_OUT = HERE.parents[1] / "2026-12-18_p6a2_duty_plant" / "results" / "replay"

#: The VREF limit's current per mV: nominal 3.3 (DESIGN), a +-20% stand-in band for the driver's regulation.
VREF_FACTOR = (3.3, 2.64, 3.96)
#: How long after a pulse's last SET_DUTY its count change is read (the watchdog's 250 ms plus the coast).
SETTLE_S = 0.4
#: STATUS readings in a pulse's first 0.1 s are left out of its mean current (the filter's rise, the wake).
CURRENT_SKIP_S = 0.1


def _load(name: str, path: Path):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


def _repo_imports():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from firmware.stm import codec, run_log_reader  # noqa: PLC0415

    return codec, run_log_reader


# ------------------------------------------------------------------------------------------------ reading a log
def read_rows(candump: str | None, run_log: str | None):
    """Every decoded frame row, by time. A candump capture's rows carry no direction; ids tell the frames apart."""
    _, rlr = _repo_imports()
    if run_log:
        return rlr.read_run(run_log).frames(decode_rows=True)
    rows = []
    for number, line in enumerate(Path(candump).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        rows.append(rlr.decode(rlr.parse_frame_line(line, number)))
    rows.sort(key=lambda r: r.mono)
    return rows


def joint_series(rows, leg: int, joint: int, feedback: str) -> dict:
    """The joint's SET_DUTY ``[(t, duty)]``, TELEMETRY counts ``[(t, count)]``, STATUS ``[(t, mA)]``, the DAC codes
    and the STATUS flags seen."""
    duty_key = f"L{leg}_J{joint}"
    count_key = f"J{joint}_{'POT' if feedback == 'pot' else 'HALL'}"
    out = {"duty": [], "count": [], "current": [], "dac": [], "flags": set()}
    for r in rows:
        if r.is_error or not r.fields:
            continue
        if r.name == "SET_DUTY" and duty_key in r.fields:
            out["duty"].append((r.mono, float(r.fields[duty_key])))
        elif r.name == f"TELEMETRY_{leg}" and count_key in r.fields:
            out["count"].append((r.mono, int(r.fields[count_key])))
        elif r.name == f"STATUS_{leg}" and f"J{joint}_CURRENT_MA" in r.fields:
            out["current"].append((r.mono, float(r.fields[f"J{joint}_CURRENT_MA"])))
            out["dac"].append(int(r.fields.get(f"J{joint}_DAC_CODE", 0)))
            for k in ("NO_CONFIG", "CMD_TIMEOUT", "FAULT_LATCHED", f"J{joint}_DRIVER_FAULT", f"J{joint}_LOWER",
                      f"J{joint}_UPPER", f"J{joint}_INHIBITED"):
                if r.fields.get(k):
                    out["flags"].add(k)
    out["flags"] = sorted(out["flags"])
    return out


def pulses(duty: list, gap_s: float = 0.1) -> list[tuple[float, float, float]]:
    """``(t0, t1, duty)`` for each run of equal nonzero SET_DUTY (a zero frame, a change or a gap ends it)."""
    out, cur = [], None
    for t, d in duty:
        if d != 0.0 and cur is not None and d == cur[2] and t - cur[1] <= gap_s:
            cur[1] = t
            continue
        if cur is not None:
            out.append(tuple(cur))
            cur = None
        if d != 0.0:
            cur = [t, t, d]
    if cur is not None:
        out.append(tuple(cur))
    return out


def _at(series: list, t: float, default=None):
    """The last ``(time, value)`` value at or before ``t``."""
    best = default
    for ts, v in series:
        if ts <= t + 1e-9:
            best = v
        else:
            break
    return best


# ------------------------------------------------------------------------------------------------ the replay
def corner_params(da, priors: dict, corner: str) -> dict:
    """``{param: value}`` at the band's centre or a speed corner: ``slow`` = the slowest no-load stroke (low ``v_max``,
    high dead band, long breakaway and ramp, short coast, high idle current); ``fast`` the opposite; the rest at
    their centres."""
    slow_hi = {"dead_band", "t_brk", "t_ramp", "i_idle"}
    slow_lo = {"v_max", "tau_coast"}
    out = {}
    for name in da.LAW_PARAMS:
        centre, lo, hi, _ = priors[name]
        if corner == "centre" or name not in slow_hi | slow_lo:
            out[name] = centre
        elif corner == "slow":
            out[name] = hi if name in slow_hi else lo
        elif corner == "fast":
            out[name] = lo if name in slow_hi else hi
        else:
            raise ValueError(corner)
    return out


def simulate(da, values: dict, duty: list, t_start: float, t_end: float, i_lim_a: float, read_scale: float,
             unit_per_count: float, sign: int, count0: int, limits=None, dt: float = 0.001) -> dict:
    """The joint at 1 ms from ``t_start`` to ``t_end``: the logged SET_DUTY delivered at their stamps, the law at no
    load. Returns per-ms times, counts (float, logged convention), true current (A), STATUS reading (mA), commanded
    and applied duty."""
    import torch  # noqa: PLC0415

    params = {k: torch.tensor([[float(v)]], dtype=torch.float64) for k, v in values.items()}
    params["i_lim"] = torch.tensor([[float(i_lim_a)]], dtype=torch.float64)
    params["read_scale"] = torch.tensor([[float(read_scale)]], dtype=torch.float64)
    law = da.DutyLaw(params, travel_limits=limits is not None)
    x = 0.0  # law units (+ = the law's positive direction)
    out = {"t": [], "count": [], "current": [], "reading": [], "cmd": [], "applied": []}
    k = 0
    n = int(math.floor((t_end - t_start) / dt)) + 1
    for i in range(n):
        t = t_start + i * dt
        while k < len(duty) and duty[k][0] <= t + 1e-9:
            law.command(torch.tensor([[duty[k][1]]], dtype=torch.float64))
            k += 1
        count = count0 + sign * x / unit_per_count
        at_lower = at_upper = None
        if limits is not None:
            lo, hi = limits  # in counts, logged convention; the law's lower end is the logged one times sign
            c_lo, c_hi = (lo, hi) if sign > 0 else (hi, lo)
            at_lower = torch.tensor([[(count <= c_lo) if sign > 0 else (count >= c_lo)]])
            at_upper = torch.tensor([[(count >= c_hi) if sign > 0 else (count <= c_hi)]])
        x += float(law.step(dt, at_lower=at_lower, at_upper=at_upper))
        out["t"].append(t + dt)
        out["count"].append(count0 + sign * x / unit_per_count)
        out["current"].append(float(law.current))
        out["reading"].append(float(law.reading_ma))
        out["cmd"].append(float(law.cmd))
        out["applied"].append(float(law.applied))
    return out


def _sample(sim: dict, key: str, times: list) -> list:
    """``sim[key]`` at each logged time (the last ms step at or before it)."""
    t0, dt = sim["t"][0], (sim["t"][1] - sim["t"][0]) if len(sim["t"]) > 1 else 0.001
    out = []
    for t in times:
        i = int(math.floor((t - t0) / dt + 1e-9))
        out.append(sim[key][min(max(i, 0), len(sim[key]) - 1)])
    return out


def where_it_sits(logged: float, slow: float, centre: float, fast: float, zero: str = "predicts no motion") -> str:
    """Where a logged magnitude sits against the modelled slow / centre / fast magnitudes, with the numbers; a model
    value of 0 is named (``zero``), so a log "between the centre and the fast corner" whose centre is 0 says so."""
    def at(name, v):
        return f"the {name} ({v:g}{', ' + zero if v == 0 else ''})"

    if logged < slow:
        where = f"below {at('slow corner', slow)}"
    elif logged <= centre:
        where = f"between {at('slow corner', slow)} and {at('centre', centre)}"
    elif logged <= fast:
        where = f"between {at('centre', centre)} and {at('fast corner', fast)}"
    else:
        where = f"above {at('fast corner', fast)}"
    return f"{logged:g}: {where}"


def portable(path) -> str:
    """``path`` relative to the repo, or its file name if it lies outside (no machine's absolute path in a result)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return p.name


def observed_sign(series: dict) -> int:
    """+1 if the count rose with positive duty in the log, -1 if it fell (0: no motion seen)."""
    acc = 0.0
    counts = series["count"]
    for (ta, ca), (tb, cb) in zip(counts, counts[1:]):
        d = _at(series["duty"], ta, 0.0)
        acc += (cb - ca) * (1 if d > 0 else -1 if d < 0 else 0)
    return 1 if acc > 0 else -1 if acc < 0 else 0


def replay(args) -> dict:
    da = _load("duty_actuator__replay", DUTY_PY)
    rows = read_rows(args.candump, args.run_log)
    leg, joint = (int(v) for v in args.joint.split("."))
    s = joint_series(rows, leg, joint, args.feedback)
    if not s["duty"] or not s["count"]:
        raise SystemExit(f"no SET_DUTY or TELEMETRY for joint {args.joint} in the log")
    if args.since is not None or args.until is not None:
        lo = -math.inf if args.since is None else args.since
        hi = math.inf if args.until is None else args.until
        for key in ("duty", "count", "current"):
            s[key] = [(t, v) for t, v in s[key] if lo <= t <= hi]
    # the scale: counts per law unit (m for the rods, rad for the yaw)
    unverified = ", given on the command line, unverified (no calibration file)"
    if args.counts_per_turn:
        counts_per_unit = args.counts_per_turn / (2.0 * math.pi)
        scale_src = f"--counts-per-turn {args.counts_per_turn:g}{unverified}"
    elif args.counts_per_mm:
        counts_per_unit = args.counts_per_mm * 1000.0
        scale_src = f"--counts-per-mm {args.counts_per_mm:g}{unverified}"
    elif args.calibration:
        doc = json.loads(Path(args.calibration).read_text())
        rec = doc.get("types", {}).get(args.cal_type) or {}
        if "counts_per_mm" not in rec:
            raise SystemExit(f"{args.calibration}: types.{args.cal_type}.counts_per_mm missing")
        counts_per_unit = float(rec["counts_per_mm"]) * 1000.0
        scale_src = f"{portable(args.calibration)} types.{args.cal_type}.counts_per_mm = {rec['counts_per_mm']}"
    else:
        raise SystemExit("give --counts-per-turn, --counts-per-mm or --calibration")
    unit_per_count = 1.0 / counts_per_unit
    # the motor's priors (from its label: duty_actuator.MOTOR_PRIORS)
    priors = da.motor_priors(args.motor, args.role)
    # VREF from the board's STATUS (or given)
    dac = sorted(set(s["dac"]))
    if args.vref_mv is not None:
        vref_mv, vref_src = float(args.vref_mv), "--vref-mv"
    elif dac:
        code = max(set(s["dac"]), key=s["dac"].count)
        vref_mv, vref_src = da.vref_mv_from_dac(code), f"STATUS J{joint}_DAC_CODE {code} (codes seen {dac})"
    else:
        raise SystemExit("no STATUS DAC code in the log: give --vref-mv")
    sign_seen = observed_sign(s)
    sign = args.count_sign if args.count_sign is not None else 1
    t_start = min(s["duty"][0][0], s["count"][0][0]) - 0.05
    t_end = max(s["duty"][-1][0], s["count"][-1][0]) + 0.05
    count0 = _at(s["count"], t_start + 0.05, s["count"][0][1])
    limits = tuple(int(v) for v in args.travel_limits.split(":")) if args.travel_limits else None
    runs = {}
    for name, corner, read, factor in (("centre", "centre", "centre", 0), ("slow", "slow", "centre", 1),
                                       ("fast", "fast", "centre", 2), ("read_lo", "centre", "lo", 0),
                                       ("read_hi", "centre", "hi", 0)):
        values = corner_params(da, priors, corner)
        rs = {"centre": priors["read_scale"][0], "lo": priors["read_scale"][1], "hi": priors["read_scale"][2]}[read]
        i_lim = VREF_FACTOR[factor] * vref_mv / 1000.0
        runs[name] = {"values": values, "read_scale": rs, "i_lim_a": i_lim,
                      "sim": simulate(da, values, s["duty"], t_start, t_end, i_lim, rs, unit_per_count, sign, count0,
                                      limits)}
    # per pulse
    count_times = [t for t, _ in s["count"]]
    pulse_rows = []
    for t0, t1, d in pulses(s["duty"]):
        before = t0 - 1e-6
        after = t1 + SETTLE_S
        logged = _at(s["count"], after) - _at(s["count"], before, count0)
        cur_log = [v for t, v in s["current"] if t0 + CURRENT_SKIP_S <= t <= t1]
        frames = sum(1 for t, _ in s["duty"] if t0 <= t <= t1)
        row = {"t0": round(t0, 4), "t1": round(t1, 4), "duty": d, "frames": frames,
               "logged_counts": logged,
               "logged_mean_reading_ma": round(sum(cur_log) / len(cur_log), 1) if cur_log else None}
        for name, run in runs.items():
            sim = run["sim"]
            m_after, m_before = _sample(sim, "count", [after])[0], _sample(sim, "count", [before])[0]
            row[f"model_counts_{name}"] = round(m_after - m_before, 2)
            cur_m = [_sample(sim, "reading", [t])[0] for t, _ in s["current"] if t0 + CURRENT_SKIP_S <= t <= t1]
            row[f"model_mean_reading_ma_{name}"] = round(sum(cur_m) / len(cur_m), 1) if cur_m else None
        row["sign_agrees"] = None if logged == 0 else (logged > 0) == (d * sign > 0)
        row["counts_sits"] = where_it_sits(abs(logged), abs(row["model_counts_slow"]), abs(row["model_counts_centre"]),
                                          abs(row["model_counts_fast"])) + " (magnitudes" + (
            "; the logged count moved AGAINST the model's sign)" if row["sign_agrees"] is False else ")")
        if row["logged_mean_reading_ma"] is not None:
            lo_r, c_r, hi_r = (row[f"model_mean_reading_ma_{k}"] for k in ("read_lo", "centre", "read_hi"))
            row["reading_sits"] = where_it_sits(row["logged_mean_reading_ma"], lo_r, c_r, hi_r,
                                                zero="no current").replace(
                "slow corner", "low read scale").replace("fast corner", "high read scale")
        pulse_rows.append(row)
    src = Path(args.candump or args.run_log)
    digest = hashlib.sha256(src.read_bytes()).hexdigest() if src.is_file() else \
        hashlib.sha256((src / "frames.log").read_bytes()).hexdigest()
    summary = {
        "what": "logged duty replayed through the duty law at no load; NOT a fit (P6a2 PR B)",
        "command": "python " + str(HERE.relative_to(REPO)) + " " + " ".join(
            shlex.quote(portable(a) if Path(a).is_absolute() else a) for a in args.argv),
        "input": {"path": portable(src), "sha256": digest, "kind": "candump -L" if args.candump else "run log",
                  "joint": args.joint, "role": args.role, "motor": args.motor, "feedback": args.feedback,
                  "count_scale": scale_src, "counts_per_unit": counts_per_unit,
                  "run_log_kind": (json.loads((src / "manifest.json").read_text()).get("kind")
                                   if args.run_log and (src / "manifest.json").is_file() else None)},
        "board": {"vref_mv": round(vref_mv, 2), "vref_source": vref_src, "flags_seen": s["flags"],
                  "set_duty_frames": len(s["duty"]), "telemetry": len(s["count"]), "status": len(s["current"])},
        "sign": {"observed": sign_seen, "used": sign,
                 "note": ("the law's + duty extends / turns up; the model's counts are drawn with sign "
                          + f"{sign:+d} ({'--count-sign' if args.count_sign is not None else 'the law convention'}"
                          + ", never taken from the log); the log's count ran "
                          + ("with" if sign_seen > 0 else "against" if sign_seen < 0 else "without motion vs")
                          + " the duty sign (each pulse's sign_agrees)")},
        "runs": {name: {"params": {k: round(float(v), 6) for k, v in run["values"].items()},
                        "read_scale": run["read_scale"], "i_lim_a": round(run["i_lim_a"], 4),
                        "moves": run["i_lim_a"] > float(run["values"]["i_idle"]),
                        "note": (None if run["i_lim_a"] > float(run["values"]["i_idle"]) else
                                 f"the VREF current limit ({run['i_lim_a']:.3f} A at {vref_mv:.0f} mV) is at or under "
                                 f"the idle current ({float(run['values']['i_idle']):g} A): no motion at any duty")}
                 for name, run in runs.items()},
        "priors": {k: {"centre": v[0], "lo": v[1], "hi": v[2], "source": v[3]} for k, v in priors.items()},
        "vref_factor_ma_per_mv": {"centre": VREF_FACTOR[0], "lo": VREF_FACTOR[1], "hi": VREF_FACTOR[2],
                                  "source": "nominal 3.3 mA/mV (DESIGN); +-20% stand-in"},
        "pulses": pulse_rows,
        "settle_s": SETTLE_S, "current_skip_s": CURRENT_SKIP_S,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    plotted = plot(out / f"{args.name}.png", s, runs, summary, count_times)
    summary["plot"] = plotted
    return summary


def plot(path: Path, s: dict, runs: dict, summary: dict, count_times) -> str | None:
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return None
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    t0 = runs["centre"]["sim"]["t"][0]
    ax[0].step([t - t0 for t, _ in s["duty"]], [d for _, d in s["duty"]], where="post", color="k", lw=1,
               label="SET_DUTY (logged)")
    sim = runs["centre"]["sim"]
    ax[0].plot([t - t0 for t in sim["t"]], sim["applied"], color="C0", lw=1, label="applied (model: watchdog, limits)")
    ax[0].set_ylabel("duty")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot([t - t0 for t, _ in s["count"]], [c for _, c in s["count"]], "k.", ms=4, label="TELEMETRY (logged)")
    for name, colour in (("centre", "C0"), ("slow", "C1"), ("fast", "C2")):
        sim = runs[name]["sim"]
        ax[1].plot([t - t0 for t in sim["t"]], sim["count"], color=colour, lw=1, label=f"model, {name}")
    ax[1].set_ylabel("counts")
    ax[1].legend(loc="best", fontsize=8)
    ax[2].plot([t - t0 for t, _ in s["current"]], [c for _, c in s["current"]], "k.", ms=4, label="STATUS (logged)")
    for name, colour in (("centre", "C0"), ("read_lo", "C3"), ("read_hi", "C4")):
        sim = runs[name]["sim"]
        times = [t for t, _ in s["current"]]
        ax[2].plot([t - t0 for t in times], _sample(sim, "reading", times), color=colour, lw=1, marker=".", ms=2,
                   label=f"model reading at STATUS times, {name}")
    ax[2].set_ylabel("current reading (mA)")
    ax[2].set_xlabel(f"s from {t0:.3f}")
    ax[2].legend(loc="best", fontsize=8)
    inp = summary["input"]
    fig.suptitle(f"{Path(inp['path']).name}: joint {inp['joint']} ({inp['motor']}, {inp['role']}), VREF "
                 f"{summary['board']['vref_mv']:.0f} mV; count sign: model {summary['sign']['used']:+d}, log "
                 f"{summary['sign']['observed']:+d}; no load, not a fit", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


# ------------------------------------------------------------------------------------------------ a synthetic log
SYN_LEG = 1
#: The synthetic joints: (joint id, role, motor, feedback, counts per mm, start count, the duty schedule).
SYN_JOINTS = (
    (2, "hip", "sla08", "pot", 16.5, 1500, ((0.5, 0.0), (1.0, 0.5), (1.5, 0.0), (1.0, -0.8), (1.5, 0.0))),
    (3, "knee", "yh8", "hall", 5.33, 500, ((1.0, 0.0), (2.5, -0.6), (1.5, 0.0), (2.0, 0.3), (2.0, 0.0))),
)
_FD_LENGTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)


def _pad(data: bytes) -> bytes:
    n = next(k for k in _FD_LENGTHS if k >= len(data))
    return bytes(data) + bytes(n - len(data))


def frame_row(direction: str, bus: str, can_id: int, data: bytes, mono: float) -> str:
    """One ``frames.log`` row, as ``firmware/stm/run_log.format_frame`` writes a CAN FD frame with BRS off."""
    ident = f"{can_id:08X}" if can_id > 0x7FF else f"{can_id:03X}"
    return f"({mono:.6f}) {bus} {ident}##0{bytes(data).hex().upper()} {'R' if direction == 'rx' else 'T'}\n"


def _encode(db, name: str, values: dict) -> tuple[int, bytes]:
    msg = db.get_message_by_name(name)
    full = {sig.name: 0 for sig in msg.signals}
    full.update(values)
    return msg.frame_id, _pad(msg.encode(full, strict=False))


def _schedule(steps, t: float) -> float:
    acc = 0.0
    for dur, d in steps:
        if t < acc + dur:
            return d
        acc += dur
    return 0.0


def make_synthetic(out_dir: str, board: str = "law", vref_mv: int = 3000) -> dict:
    """A desk-rig-style run log (``frames.log`` + ``manifest.json``) and a ``calibration.json`` beside it: SET_DUTY
    at 50 Hz, TELEMETRY and STATUS every 50 ms (at their own phases), from a board model stepped at 1 ms."""
    import torch  # noqa: PLC0415

    codec, _ = _repo_imports()
    da = _load("duty_actuator__replay", DUTY_PY)
    db = codec.load_database()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    boards = {}
    for jid, role, motor, feedback, cpm, c0, steps in SYN_JOINTS:
        if board == "law":
            pri = da.motor_priors(motor, role)
            params = {k: torch.tensor([[float(pri[k][0])]], dtype=torch.float64) for k in da.LAW_PARAMS}
            params["i_lim"] = torch.tensor([[VREF_FACTOR[0] * vref_mv / 1000.0]], dtype=torch.float64)
            boards[jid] = {"law": da.DutyLaw(params, travel_limits=False), "x": 0.0}
        elif board == "desk-rig":
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            from firmware.sim import desk_rig  # noqa: PLC0415

            jm = desk_rig.JointModel(desk_rig.PRESETS[motor], x=0.5)
            boards[jid] = {"jm": jm, "acc": None, "reading": 0}
        else:
            raise ValueError(board)
    lines = []
    total = max(sum(d for d, _ in steps) for *_, steps in SYN_JOINTS) + 0.5
    n = int(round(total / 0.001))
    t_base = 1000.0
    cmd = {jid: 0.0 for jid, *_ in SYN_JOINTS}
    last_cmd_ms = 0
    code = (vref_mv * 4096 * 101 + 165000) // 330000
    for ms in range(n):
        t = ms * 0.001
        if ms % 20 == 0:  # SET_DUTY, 50 Hz
            duties = [0.0] * 18
            for jid, *_rest, steps in SYN_JOINTS:
                cmd[jid] = round(_schedule(steps, t), 3)
                duties[(SYN_LEG - 1) * 3 + (jid - 1)] = cmd[jid]
            can_id, data = codec.encode_set_duty(codec.set_duty_values_flat(tuple(duties)))
            lines.append(frame_row("tx", "can0", can_id, _pad(data), t_base + t))
            last_cmd_ms = ms
        for jid, role, motor, feedback, cpm, c0, steps in SYN_JOINTS:
            b = boards[jid]
            applied = cmd[jid] if ms - last_cmd_ms < 250 else 0.0
            if board == "law":
                if ms % 20 == 0:
                    b["law"].command(torch.tensor([[cmd[jid]]], dtype=torch.float64))
                b["x"] += float(b["law"].step(0.001))
                b["count"] = int(round(c0 + b["x"] * cpm * 1000.0))
                b["reading"] = int(b["law"].reading_ma)
            else:
                jm = b["jm"]
                jm.step(applied, 0.001, vref_mv)
                b["count"] = int(jm.pot if feedback == "pot" else jm.hall)
                adc = min(4095, max(0, round(jm.current_ma / da.MA_PER_ADC))) * 256
                b["acc"] = adc if b["acc"] is None else b["acc"] + int((adc - b["acc"]) / 8)
                b["reading"] = ((b["acc"] + 128) // 256) * da.MA_NUM // da.MA_DEN
        if ms % 50 == 7:  # TELEMETRY
            vals = {}
            for jid, role, motor, feedback, *_ in SYN_JOINTS:
                vals[f"J{jid}_{'POT' if feedback == 'pot' else 'HALL'}"] = boards[jid]["count"]
                vals[f"J{jid}_DUTY"] = cmd[jid]
            can_id, data = _encode(db, f"TELEMETRY_{SYN_LEG}", vals)
            lines.append(frame_row("rx", "can0", can_id, data, t_base + t + 0.0014))  # sent after the 1 ms step
        if ms % 50 == 9:  # STATUS
            vals = {"uptime_ms": ms}
            for jid, *_ in SYN_JOINTS:
                vals[f"J{jid}_CURRENT_MA"] = boards[jid]["reading"]
                vals[f"J{jid}_DAC_CODE"] = code
            vals["J1_DAC_CODE"] = code
            can_id, data = _encode(db, f"STATUS_{SYN_LEG}", vals)
            lines.append(frame_row("rx", "can0", can_id, data, t_base + t + 0.0014))  # sent after the 1 ms step
    (out / "frames.log").write_text("".join(lines))
    manifest = {"kind": "synthetic desk-rig-style run log (P6a2 PR B duty_replay --make-synthetic)", "board": board,
                "vref_mv": vref_mv, "leg": SYN_LEG,
                "joints": [{"joint": f"{SYN_LEG}.{j}", "role": r, "motor": m, "feedback": f, "counts_per_mm": c,
                            "start_count": c0, "schedule": [list(s) for s in st]}
                           for j, r, m, f, c, c0, st in SYN_JOINTS]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    cal = {"schema": 1, "joints": {}, "units": {},
           "types": {"sla08": {"counts_per_mm": 16.5, "stroke_mm": 200.0, "date": "synthetic", "commit": None,
                               "run_log": None},
                     "yh8": {"counts_per_mm": 5.33, "stroke_mm": 203.2, "date": "synthetic", "commit": None,
                             "run_log": None}}}
    (out / "calibration.json").write_text(json.dumps(cal, indent=1) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--candump", help="a candump -L capture")
    src.add_argument("--run-log", help="a P2 run log folder")
    src.add_argument("--make-synthetic", metavar="DIR", help="write a desk-rig-style run log to DIR and stop")
    ap.add_argument("--board", choices=("law", "desk-rig"), default="law", help="--make-synthetic's board model")
    ap.add_argument("--joint", help="<leg>.<joint>, e.g. 2.1")
    ap.add_argument("--role", choices=("hip", "knee", "yaw"))
    ap.add_argument("--motor", choices=("sla08", "yh8", "z5d120"))
    ap.add_argument("--feedback", choices=("hall", "pot"), default="hall")
    ap.add_argument("--counts-per-turn", type=float, help="yaw: hall counts per cam turn")
    ap.add_argument("--counts-per-mm", type=float, help="rods: counts per mm")
    ap.add_argument("--calibration", help="a calibration file (types.<cal-type>.counts_per_mm)")
    ap.add_argument("--cal-type", help="the calibration file's actuator type (sla08, yh8)")
    ap.add_argument("--count-sign", type=int, choices=(-1, 1), default=None,
                    help="the log's count direction for + duty (default: as observed in the log)")
    ap.add_argument("--vref-mv", type=float, default=None, help="default: the STATUS DAC code")
    ap.add_argument("--travel-limits", help="LO:HI counts (the firmware refuses duty into them); default off")
    ap.add_argument("--since", type=float, default=None)
    ap.add_argument("--until", type=float, default=None)
    ap.add_argument("--name", default="replay")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    if args.make_synthetic:
        print(json.dumps(make_synthetic(args.make_synthetic, args.board), indent=1))
        return 0
    if not (args.candump or args.run_log) or not args.joint or not args.role or not args.motor:
        ap.error("--candump or --run-log, --joint, --role and --motor are required")
    summary = replay(args)
    for p in summary["pulses"]:
        print(f"pulse {p['t0']:.3f}-{p['t1']:.3f} duty {p['duty']:+.3f}: logged {p['logged_counts']:+d} counts, model "
              f"slow {p['model_counts_slow']:+.1f} / centre {p['model_counts_centre']:+.1f} / fast "
              f"{p['model_counts_fast']:+.1f} -> {p['counts_sits']}; reading logged {p['logged_mean_reading_ma']} mA, "
              f"model {p['model_mean_reading_ma_centre']} ({p.get('reading_sits')})")
    print(f"wrote {Path(args.out) / (args.name + '.json')}" + (f" and {summary['plot']}" if summary["plot"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
