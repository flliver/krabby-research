#!/usr/bin/env python3
"""P3a sitting 1's SLA08 strokes as run-log folders for PR B's replay harness (``experiments/tools/duty_replay.py``),
RECONSTRUCTED from the desktop's evidence, because the run logs themselves (``000007-6dbfcfacd4dd``,
``000008-6dbfcfacd4dd``) stay on the bench Orin, which this session doesn't reach (no SSH: PR D's rules).

Per stroke, from ``~/krabby/desk-e2e/p3a-s1-bench-20261218/`` (P3a-RESULTS.md's evidence):
* the SET_DUTY stream: each leg's duty between its ``t`` window as the stroke tool printed it (``y17-stroke.txt`` etc.:
  ``leg at duty -0.50 ... t 2961.129926 to 2962.449935``), 0 outside, at 50 Hz;
* TELEMETRY (M1's pot) and STATUS (its current; DAC code 1254 = 1000 mV): the trace the sitting extracted
  (``y17-trace.txt``: 4 Hz pot, duty and current; ``ps1-trace.txt``: 20 Hz pot and current), or, with no trace, only
  each leg's start and end counts from the tool's summary (``y18b``, ``y18c``); the summary's start and end counts
  are added to every stroke's.

So the counts the replay compares against are the log's at 4 Hz (run 11), 20 Hz (run 3 of ``000008``) or at the legs'
ends only. The SLA08's scale: P3a's ``record`` wrote none (held), so the replay runs at the measured 2.96-3.00
counts/mm (P3a-RESULTS.md: 592 counts switch to switch over the 200 mm stroke = 2.96; 3.002 by calipers), marked as
such on the command line.

  python p3a_strokes_runlog.py OUT_DIR      -> OUT_DIR/<name>/frames.log + manifest.json, and OUT_DIR/strokes.json
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
EVID = Path.home() / "krabby" / "desk-e2e" / "p3a-s1-bench-20261218"
LEG, JOINT = 1, 1          # node 1, M1: the SLA08 on its pot
DAC_1000MV = 1254          # STATUS J1_DAC_CODE at 1000 mV (the strokes' VREF)

STROKES = {   # name: (stroke summary, trace or None, run log it came from)
    "p3a_s1_run11_sla08_y17": ("y17-stroke.txt", "y17-trace.txt", "000007-6dbfcfacd4dd run 11"),
    "p3a_s1_run1_sla08_y18b": ("y18b-stroke.txt", None, "000008-6dbfcfacd4dd run 1"),
    "p3a_s1_run2_sla08_y18c": ("y18c-stroke.txt", None, "000008-6dbfcfacd4dd run 2"),
    "p3a_s1_run3_sla08_ps1": ("ps1-stroke.txt", "ps1-trace.txt", "000008-6dbfcfacd4dd run 3"),
}
LEG_RE = re.compile(r"^([-+]) leg at duty ([-+]?[0-9.]+): (-?\d+) -> (-?\d+) .*t ([0-9.]+) to ([0-9.]+)")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_legs(text: str) -> list[dict]:
    legs = []
    for ln in text.splitlines():
        m = LEG_RE.match(ln.strip())
        if m:
            legs.append({"duty": float(m.group(2)), "start": int(m.group(3)), "end": int(m.group(4)),
                         "t0": float(m.group(5)), "t1": float(m.group(6))})
    return legs


def parse_trace(text: str) -> tuple[list, list]:
    """``[(t, pot)]``, ``[(t, mA)]`` from a y17-style (``t pot N duty D mA,DAC,... (mA, DAC, ...)``) or ps1-style
    (``t cur MA  pot N``) trace."""
    pots, cur = [], []
    for ln in text.splitlines():
        m = re.match(r"^([0-9.]+) pot\s+(-?\d+) duty [-+0-9.]+\s+mA,DAC.*\((\d+), (\d+)", ln.strip())
        if m:
            pots.append((float(m.group(1)), int(m.group(2))))
            cur.append((float(m.group(1)), float(m.group(3))))
            continue
        m = re.match(r"^([0-9.]+) cur (\d+)\s+pot (-?\d+)", ln.strip())
        if m:
            pots.append((float(m.group(1)), int(m.group(3))))
            cur.append((float(m.group(1)), float(m.group(2))))
    return pots, cur


def build(out_dir: Path) -> dict:
    dr = _load("duty_replay__p3a", TOOLS / "duty_replay.py")
    codec, _ = dr._repo_imports()
    db = codec.load_database()
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, (summ, trace, source) in STROKES.items():
        legs = parse_legs((EVID / summ).read_text())
        if not legs:
            raise SystemExit(f"{summ}: no legs parsed")
        pots, cur = parse_trace((EVID / trace).read_text()) if trace else ([], [])
        # each leg's start and end counts from the tool's summary (the end read 0.3 s after the leg, or halfway to
        # the next leg), beside whatever the trace has
        for k, lg in enumerate(legs):
            gap = legs[k + 1]["t0"] - lg["t1"] if k + 1 < len(legs) else 1.0
            pots += [(lg["t0"] - 0.01, lg["start"]), (lg["t1"] + min(0.3, 0.5 * gap), lg["end"])]
        pots.sort()
        t_a = min(min(lg["t0"] for lg in legs), pots[0][0]) - 0.3
        t_b = max(max(lg["t1"] for lg in legs), pots[-1][0]) + 0.6
        lines = []

        def duty_at(t):
            for lg in legs:
                if lg["t0"] - 1e-6 <= t <= lg["t1"] + 1e-6:
                    return lg["duty"]
            return 0.0

        n = int((t_b - t_a) / 0.02) + 1
        for k in range(n):
            t = t_a + 0.02 * k
            duties = [0.0] * 18
            duties[(LEG - 1) * 3 + (JOINT - 1)] = duty_at(t)
            can_id, data = codec.encode_set_duty(codec.set_duty_values_flat(tuple(duties)))
            lines.append((t, dr.frame_row("tx", "can0", can_id, dr._pad(data), t)))
        for t, p in pots:
            can_id, data = dr._encode(db, f"TELEMETRY_{LEG}", {f"J{JOINT}_POT": p, f"J{JOINT}_DUTY": duty_at(t)})
            lines.append((t + 1e-4, dr.frame_row("rx", "can0", can_id, data, t + 1e-4)))
        for t, ma in cur:
            can_id, data = dr._encode(db, f"STATUS_{LEG}", {f"J{JOINT}_CURRENT_MA": ma, f"J{JOINT}_DAC_CODE": DAC_1000MV})
            lines.append((t + 2e-4, dr.frame_row("rx", "can0", can_id, data, t + 2e-4)))
        lines.sort(key=lambda x: x[0])
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "frames.log").write_text("".join(x[1] for x in lines))
        man = {"kind": "RECONSTRUCTED run log (P6a2 PR D p3a_strokes_runlog.py): SET_DUTY from the stroke tool's leg "
                       "windows, TELEMETRY / STATUS from the sitting's extracted trace (or the legs' end counts only)",
               "source_run": source, "evidence": [summ] + ([trace] if trace else []), "legs": legs,
               "telemetry_points": len(pots), "status_points": len(cur), "vref_mv": 1000}
        (d / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
        made[name] = man
    (out_dir / "strokes.json").write_text(json.dumps(made, indent=1) + "\n")
    return made


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), indent=1))
