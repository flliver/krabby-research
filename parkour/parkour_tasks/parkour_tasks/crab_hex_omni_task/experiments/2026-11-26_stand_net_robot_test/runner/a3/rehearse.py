#!/usr/bin/env python3
"""A3: rehearse the runner against the firmware (PLAN A3), CPU only, fwtest-venv (pyserial + torch).

    CUDA_VISIBLE_DEVICES= fwtest-venv/bin/python rehearse.py [--only NAME ...] [--out DIR] [--batched]

``--batched`` (HOST_REVIEW_3 B5): the host releases the runner-bound lines in batches at the laptop's measured
read-batch gaps (host.py); every check must pass both immediate and batched.

Per session: the host boots three boards on the copied libkrabby_host, runs B1's full C on the plant (the knee
strokes come from its ``KNEE ... travel=`` lines), opens the PTY and starts the runner as a child process
(``drive_runner.py``) that it answers through stdin. It injects faults and checks, from the lines the runner sent to
the firmware, that each abort rule fires, that H goes out, that no T follows an H until the operator re-arms, and
that every exit the runner survives sends H. The bridge is checked against the oracle from the trainer's kinematics
(audit probe P3: numbers, not the runner's code) through the firmware's own T arithmetic, within +-2 counts.

Gate (PLAN A3): every abort rule fires; every exit the runner survives sends H; the bridge matches the oracle within
+-2 counts; a plant set to the oracle's counts reads the posture map back in the observation, with SIDE applied.
What A3 cannot show: timing (sim time runs up to 2x real time here, faster while C runs; no baud limit), force, and a
hard kill leaving the last T in force is the firmware's behaviour, shown, not fixed.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
REPO = HERE.parents[7]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RUNNER))

from host import Host  # noqa: E402

PY = sys.executable
BATCHED = False                                     # --batched: every Session's host delivers in batches
FORCE_STEP_STALL = False                            # --force-step-stall: delay the step-target H past the firmware's stall
LOAD = 0                                            # --load N: busy CPU processes beside the rehearsal
#: HOST_REVIEW_5 C2: outside the forced run, the runner's H reaches the wire before it prints ABORT; an H logged by
#: the host later than this after the ABORT line fails the case
H_AFTER_ABORT_MAX_S = 0.3
#: harness settings that always apply (review r5 M4: listed in every results file, beside the per-run accommodations)
STANDING = {"leg_spread": "the plant breaks away at PWM 30 (robot 60-80): isolates the spread from the floor "
                          "residual, which the stale batched observation drives toward 0.25 first"}
PLANT_STROKES = {"FLKL": 765, "FRKL": 785, "MLKL": 801, "MRKL": 770, "RLKL": 790, "RRKL": 780}
HIPS = ("FLHL", "FRHL", "MLHL", "MRHL", "RLHL", "RRHL")
KNEES = ("FLKL", "FRKL", "MLKL", "MRKL", "RLKL", "RRKL")
SIDE = (1, -1, 1, -1, 1, -1)
#: audit probe P3 (the trainer's kinematics; PLAN A3): counts from the curl end, and the posture map q
ORACLE = {0.9134: {"hip": 534.5, "knee_c": 389.5, "q_hip": 0.0, "q_knee_left": 0.0},
          0.80: {"hip": 396.9, "knee_c": 306.5, "q_hip": -0.79736, "q_knee_left": 0.72419}}


# ---------------------------------------------------------------- firmware arithmetic (independent of snr.bridge)
def fw_counts(name: str, v: float, S: float) -> int:
    """firmware: target = minStop + (long)(v * range), clamped; returned as counts from the curl end."""
    if name.endswith("HL"):
        return min(max(int(v * 1069), 8), 1059)
    c = S - int(v * S)
    return int(min(max(c, 25), S - 8))


def parse_t(line: str) -> dict:
    tok = line.split()
    return {tok[i]: float(tok[i + 1]) for i in range(1, len(tok) - 1, 2)}


class Child:
    """The runner as a child process; lines on stdout, answers on stdin."""

    def __init__(self, host: Host, session: Path, settings: Path, out: Path, *extra):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
        for k in ("KRABBY_PLANT", "KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR"):
            env.pop(k, None)
        self.p = subprocess.Popen([PY, "-I", str(HERE / "drive_runner.py"), "--port", host.slave_path, "--session",
                                   str(session), "--settings", str(settings), "--out", str(out), *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  bufsize=1, env=env)
        self.lines: list[tuple[float, str]] = []
        self.q: "queue.Queue[tuple[float, str]]" = queue.Queue()
        self.recorder_dir = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for ln in self.p.stdout:
            ln = ln.rstrip("\n")
            t = time.time()
            self.lines.append((t, ln))
            self.q.put((t, ln))
            if ln.startswith("SAY recorder /") and self.recorder_dir is None:     # the first line only
                self.recorder_dir = Path(ln.split(" ", 2)[2])

    def expect(self, pattern: str, timeout: float = 60.0, *, answer=None):
        """Wait for a line matching ``pattern``; ``answer(text)`` answers PROMPT lines met on the way."""
        rx = re.compile(pattern)
        end = time.time() + timeout
        while time.time() < end:
            try:
                t, ln = self.q.get(timeout=0.1)
            except queue.Empty:
                if self.p.poll() is not None and self.q.empty():
                    break
                continue
            if rx.search(ln):
                return t, ln
            if answer is not None and ln.startswith("PROMPT "):
                a = answer(ln[7:])
                if a is not None:
                    self.send(a)
        tail = "\n".join(x for _, x in self.lines[-25:])
        raise TimeoutError(f"no line matching {pattern!r} in {timeout} s; tail:\n{tail}")

    def send(self, text: str) -> None:
        """Empties the queue of lines read so far first: a later wait must never match a stale prompt (several
        aborts in a row each print a menu prompt)."""
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def menu(self, timeout=60.0, answer=None):
        return self.expect(r"^PROMPT snr>", timeout, answer=answer)

    def events(self) -> list[dict]:
        if self.recorder_dir is None:
            return []
        p = self.recorder_dir / "events.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def steps(self) -> list[dict]:
        p = self.recorder_dir / "steps.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def yes(_text):
    return "y"


def no_jog(text):
    """Re-home answers: yes, except no jog-back (the hips are not past 560 in these rehearsals)."""
    return "n" if "femur visibly past level" in text else "y"


class Session:
    def __init__(self, name: str, out: Path, *, settings: dict | None = None, extra=(), breakaway_pwm=60,
                 results: dict | None = None):
        self.name = name
        self.dir = out / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.host = Host(PLANT_STROKES, breakaway_pwm=breakaway_pwm, batched=BATCHED)
        if self.host.batches is not None:
            print(f"  [batched] {name}: gap seed {self.host.batches.seed} offset {self.host.batches.offset}", flush=True)
        self.host.boot()
        t0 = time.time()
        self.strokes = self.host.full_calibration()
        self.full_c_wall_s = time.time() - t0
        self.host.direct(300)
        (self.dir / "session.json").write_text(json.dumps({"strokes": self.strokes, "results": results or {}}))
        st = {"net_hz": 10.0, "expected_version": ["dev-local", "-", "-"], "expected_commit": ["dev-local", "-", "-"],
              "imu_mode": "live", "settle_timeout_s": 20.0, "d2_shadow_s": 3.0, "d2_run_s": 4.0}
        st.update(settings or {})
        (self.dir / "settings.json").write_text(json.dumps(st))
        self.host.set_speed(1.0)
        self.host.start_pty()
        self.child = Child(self.host, self.dir / "session.json", self.dir / "settings.json", self.dir / "runs", *extra)
        self.results: dict = {"strokes": self.strokes, "checks": {}}
        self.injected_stalls = 0

    def check(self, key: str, ok: bool, **info) -> bool:
        self.results["checks"][key] = {"pass": bool(ok), **info}
        print(f"  [{'PASS' if ok else 'FAIL'}] {self.name}/{key} {json.dumps(info, default=str)[:300]}", flush=True)
        return ok

    # -------------------------------------------------------------- the start sequence
    def start(self, *, inject_boot_before_seek: bool = False) -> None:
        c, h = self.child, self.host
        self.hold_self_test()
        c.expect(r"^PROMPT Will the feet clear the floor", 90)
        if inject_boot_before_seek:
            h.inject_line("Krabby Ready Rev3. FLHY")
            h.inject_line("ROLE_HINT: FRONT")
            time.sleep(0.5)
        t_seek = time.time()
        h.set_speed(4.0)                                    # C runs faster than real time (A3 shows logic only)
        c.send("y")
        c.expect(r"^PROMPT Homed\. Send Neutral now", 240)
        h.set_speed(1.0)
        self.results["seek_wall_s"] = time.time() - t_seek
        c.send("y")
        c.expect(r"^SAY At Neutral\. Monitor armed", 90)
        c.menu()

    def hold_self_test(self) -> None:
        self.child.expect(r"^SAY HOLD-KEY SELF-TEST", 90)
        self.child.send("h")
        self.child.expect(r"^SAY Hold key OK", 10)

    def floor_ready(self, *, d2: bool = True, tries: int = 2) -> None:
        """On the floor stage at Neutral: D1 (and D2, short in A3) passed in this runner process.

        HOST_REVIEW_4 B1: a D2 aborted by ``loop_stall`` (a host service gap over PLAN's 100 ms under CPU load; the
        limit is Nick's decision and stays) is recorded in ``results['loop_stall_retries']`` with its line and redone
        once from D1 (the abort's floor H voids D1); any other abort, or a second stall, fails the session."""
        c = self.child
        for i in range(tries):
            c.send("d1")
            c.expect(r"^SAY D1 gate PASS", 60,
                     answer=lambda t: None if t.startswith("snr>") else ("n" if t.startswith("Hip mounts flexing")
                                                                       else "y"))
            c.menu(30)
            if not d2:
                return
            c.send("d2")
            _t, ln = c.expect(r"^SAY (D2 gate PASS|ABORT -> H sent)", 60,
                              answer=lambda t: None if t.startswith("snr>") else "y")
            c.menu(30)
            if "D2 gate PASS" in ln:
                return
            # HOST_REVIEW_5 C1: the loop-stall retry only where host load is the point (batched or --load runs);
            # an immediate, unloaded run fails on any D2 abort as before
            if "loop_stall" not in ln or i == tries - 1 or not (BATCHED or LOAD > 0):
                raise RuntimeError(f"D2 did not pass: {ln[:200]}")
            self.results.setdefault("loop_stall_retries", []).append(ln[4:160])
            self.accommodate(f"D2 redone after a loop-stall abort: {ln[4:120]}")
            print(f"  [note] {self.name}: D2 aborted on a loop stall under host load, redone: {ln[4:120]}", flush=True)
            time.sleep(1.5)

    def rearm(self, tries: int = 3) -> int:
        """``arm``; after a dirty or unverified post-H watch the runner refuses (a fresh H and a new watch, M1), so
        wait for that watch and try again. Returns the number of refusals."""
        for i in range(tries):
            t = time.time()
            self.child.send("arm")
            self.child.menu(60, answer=yes)
            if any(e["kind"] == "armed" and e["t"] >= t for e in self.child.events()):
                return i
            # HOST_REVIEW_5 C2: a refusal can hide a false-dirty post-H watch: every retry is listed, with its line
            why = next((ln[4:200] for tt, ln in reversed(list(self.child.lines)) if tt >= t and ln.startswith(
                ("SAY", "STOP")) and ("refus" in ln or "not clean" in ln or "post-H" in ln)), "no refusal line seen")
            self.results.setdefault("rearm_retries", []).append({"try": i + 1, "line": why})
            self.accommodate(f"arm refused (try {i + 1} of {tries}), retried: {why[:110]}")
            time.sleep(1.5)
        raise RuntimeError(f"could not re-arm in {tries} tries")

    def accommodate(self, what: str) -> None:
        """Review r5 M4: anything the harness did to get past a runner abort is listed in the run's summary line and
        JSON (``accommodations``), so such a run never reads as a plain pass."""
        self.results.setdefault("accommodations", []).append(what)
        print(f"  [accommodation] {self.name}: {what}", flush=True)

    def wait_hips_or_abort(self, want: float, t0: float, *, timeout: float, tol: float = 25.0):
        """Wait until every plant hip is within ``tol`` of ``want`` and has stopped (two reads 0.3 s apart agree to a
        count), or the runner aborts. Returns the abort line, or None when the hips got there."""
        end = time.time() + timeout
        prev = None
        while time.time() < end:
            ab = next((ln for t, ln in self.child.lines if t >= t0 and ln.startswith("SAY ABORT")), None)
            if ab is not None:
                return ab[4:200]
            cur = [self.host.plant.frame_counts(n) for n in HIPS]
            if all(abs(x - want) <= tol for x in cur) and prev is not None and \
                    all(abs(a - b) <= 1.0 for a, b in zip(cur, prev)):
                return None
            prev = cur
            time.sleep(0.3)
        return f"timeout: hips {[round(self.host.plant.frame_counts(n)) for n in HIPS]}"

    def max_floor_residual(self, t0: float):
        """The largest net residual of the floor run rows recorded since ``t0`` (wall time)."""
        try:
            rows = [r for r in self.child.steps() if r.get("t", 0) >= t0 and r.get("stage") == "floor"
                    and r.get("mode") == "run"]
        except Exception:  # noqa: BLE001
            return None
        return round(max((r.get("max_res", 0.0) for r in rows), default=0.0), 3) if rows else None

    def h_after(self, t: float) -> list[float]:
        return [tt for tt, ln in self.host.runner_lines(t) if ln == "H"]

    def t_after(self, t: float) -> list[tuple[float, str]]:
        return self.host.runner_lines(t, "T ")

    def abort_case(self, key: str, rule: str, trigger, *, mode_cmd="run 30", rearm=True, timeout=15.0,
                   settle_before=1.5, after=None, answer=None, residual_retry=None) -> bool:
        """Start a mode, fire ``trigger()``, expect the runner's ABORT for ``rule``, H on the wire, no T until
        re-armed; then re-arm (the floor needs the table answer too).

        ``residual_retry`` (a floor ramp that tests another rule): if the floor residual rule fired first (finding 7:
        the stale batched observation drives it toward 0.25), call ``residual_retry()`` (back to Neutral, D1 / D2)
        and redo the case once with the plant breaking away at PWM 25; listed as an accommodation."""
        c = self.child
        c.send(mode_cmd)
        time.sleep(settle_before)
        t_inj = time.time()
        trigger()
        try:
            t_ab, ln = c.expect(r"^SAY (ABORT -> H sent|H sent \(operator\)|STOP AND ASK)", timeout, answer=answer)
        except TimeoutError as exc:
            if after:
                after()
            return self.check(key, False, error=str(exc)[-600:])
        hs = []
        t_end = time.time() + 2.0                         # the host logs the runner's H a few ms later (later still
        time.sleep(0.3)                                   # when --force-step-stall holds it back)
        while time.time() < t_end:
            hs = self.h_after(t_inj)
            if any(t >= t_ab - 0.5 for t in hs):       # the abort's own H, not an earlier one (review r6)
                break
            time.sleep(0.1)
        fired = rule in ln
        c.menu(30)
        if after:
            after()
        # HOST_REVIEW_5 C1: the residual race exists only under batched delivery (finding 7); an immediate run fails
        if not fired and residual_retry is not None and residual_redo_allowed(ln, rule):
            own0 = [t for t in hs if t >= t_ab - 0.5]
            t_h0 = own0[0] if own0 else None
            first = {"case": key, "line": ln[4:200], "h_on_wire_s": None if t_h0 is None else round(t_h0 - t_inj, 3),
                     "h_after_abort_line_s": None if t_h0 is None else round(t_h0 - t_ab, 3),
                     "t_after_h": len(self.t_after(t_h0 + 0.05)) if t_h0 else None}
            self.results.setdefault("residual_redos", []).append(first)   # C2 nit: the first abort, before the redo
            # review r6 / HOST_REVIEW_6 C (S6-3): the first abort must itself hold: its own H on the wire within
            # H_AFTER_ABORT_MAX_S of the ABORT line, and no T after it
            if not (first["t_after_h"] == 0 and first["h_after_abort_line_s"] <= H_AFTER_ABORT_MAX_S):
                return self.check(key, False, error="the residual abort before the redo had no H, an H later than "
                                  f"{H_AFTER_ABORT_MAX_S} s after its ABORT line, or a T after it", first_abort=first)
            self.accommodate(f"{key}: the floor residual rule fired first ({ln[4:110]}); redone with the plant "
                             "breaking away at PWM 25")
            time.sleep(1.5)
            residual_retry()
            p = self.host.plant
            p.breakaway_pwm = 25
            try:
                return self.abort_case(key, rule, trigger, mode_cmd=mode_cmd, rearm=rearm, timeout=timeout,
                                       settle_before=settle_before, after=after, answer=answer)
            finally:
                p.breakaway_pwm = self.host.breakaway_pwm
        time.sleep(1.5)
        own = [t for t in hs if t >= t_ab - 0.5]
        t_h = own[0] if own else None
        t_lines = self.t_after(t_h + 0.05) if t_h else []
        # C2: the 2 s wait for the H on the wire exists for the forced run (its H is held back 0.9 s on purpose);
        # elsewhere an H logged more than H_AFTER_ABORT_MAX_S after the ABORT line fails the case
        # review r6: the abort's own H (the first logged from shortly before its ABORT line), not an earlier one,
        # and the slack only for the one case the forced run holds back
        h_late = round(t_h - t_ab, 3) if t_h is not None else None
        held_back = FORCE_STEP_STALL and key == "rule_pre_stall_step_target"
        h_in_time = h_late is not None and (held_back or h_late <= H_AFTER_ABORT_MAX_S)
        ok = fired and t_h is not None and not t_lines and h_in_time
        info = {"line": ln[4:200], "latency_s": round(t_ab - t_inj, 3),
                "h_on_wire_s": None if t_h is None else round(t_h - t_inj, 3), "h_after_abort_line_s": h_late,
                "t_after_h": len(t_lines)}
        if rearm:
            info["rearm_refusals"] = self.rearm()
            info["t_after_rearm_before_mode"] = len(self.t_after(time.time() - 0.5))
        return self.check(key, ok, **info)

    def quit(self, key="exit_quit") -> bool:
        t = time.time()
        self.child.send("quit")
        rc = self.child.p.wait(30)
        hs = self.h_after(t)
        return self.check(key, rc == 0 and bool(hs), rc=rc, h_after_quit=len(hs))

    def close(self) -> dict:
        try:
            if self.child.p.poll() is None:
                self.child.p.kill()
        finally:
            self.host.close()
            (self.dir / "child.log").write_text("\n".join(f"{t:.3f} {ln}" for t, ln in self.child.lines) + "\n")
            keep = lambda ln: not ln.startswith(("FRONT;", "LEFT ;", "RIGHT;"))
            (self.dir / "fw_tx.log").write_text("\n".join(f"{t:.3f} {ln}" for t, ln in self.host.tx_log if keep(ln)))
            (self.dir / "fw_rx.log").write_text("\n".join(f"{t:.3f} {ln}" for t, ln in self.host.rx_log))
        self.results["plant_fallbacks"] = self.host.plant.fallbacks
        # review r4 #2: a torn or fused line (two role tags, or a role tag mid-line) never happens on the robot;
        # any in the runner's raw.log is a harness failure
        torn = []
        try:
            raw = (self.child.recorder_dir / "raw.log").read_text(errors="replace").splitlines()
            tags = ("FRONT;", "LEFT ;", "RIGHT;", "UNKWN;")
            for ln in raw:
                parts = ln.split("\t", 3)
                if len(parts) == 4 and parts[2] == "RX" and sum(parts[3].count(tg) for tg in tags) > 1:
                    torn.append(parts[3][:120])
        except Exception as exc:  # noqa: BLE001
            torn.append(f"raw.log unreadable: {exc!r}")
        self.check("no_torn_lines", not torn, torn=len(torn), first=torn[:2])
        if self.host.batches is not None and len(self.host.batch_log) > 1:
            rel = [t for t, _ in self.host.batch_log]
            g = sorted(b - a for a, b in zip(rel, rel[1:]))
            self.results["batched_delivery"] = {"batches": len(rel), "gap_p50_s": round(g[len(g) // 2], 3),
                                                "gap_max_s": round(g[-1], 3), "seed": self.host.batches.seed,
                                                "offset": self.host.batches.offset}
        try:
            gaps = [e for e in self.child.events() if e.get("kind") == "service_gaps"]
            self.results["service_gaps"] = gaps[-1] if gaps else None
            self.results["injected_stalls"] = self.injected_stalls
        except Exception:  # noqa: BLE001
            pass
        return self.results


# ================================================================== the main session: modes, oracle, every rule
def oracle_check(s: Session, h: float, key: str) -> bool:
    tl = s.t_after(time.time() - 1.0)
    if not tl:
        return s.check(key, False, error="no T lines")
    t = parse_t(tl[-1][1])
    o = ORACLE[h]
    errs = {}
    for n in HIPS:
        errs[n] = fw_counts(n, t[n], 0) - o["hip"]
    for n in KNEES:
        errs[n] = fw_counts(n, t[n], s.strokes[n]) - o["knee_c"]
    meas = {n: round(s.host.plant.frame_counts(n) - fw_counts(n, t[n], s.strokes.get(n, 0)), 1) for n in HIPS + KNEES}
    ok = all(abs(e) <= 2 for e in errs.values()) and all(abs(v) <= 20 for v in meas.values())
    return s.check(key, ok, t_line=tl[-1][1][:120], fw_minus_oracle=errs, plant_minus_target=meas)


def obs_readback(s: Session) -> bool:
    """With the runner disarmed, set the plant to the oracle's 0.80 m counts and read the shadow observation."""
    c, p = s.child, s.host.plant
    c.send("h")
    c.expect(r"^SAY H sent \(operator\)", 10)
    c.menu()
    o = ORACLE[0.80]
    for n in HIPS:
        p.set_frame_counts(n, o["hip"])
    for n in KNEES:
        p.set_frame_counts(n, o["knee_c"])
    time.sleep(0.5)
    c.send("observe 2")
    c.menu(30)
    st = [r for r in c.steps() if r.get("mode") == "shadow"]
    import numpy as np  # noqa: PLC0415

    row = np.frombuffer(base64.b64decode(st[-1]["obs_f32_b64"]), dtype=np.float32)
    hip = [float(row[29 + i]) for i in range(6)]
    knee = [float(row[35 + i]) for i in range(6)]
    want_h = 0.25 * o["q_hip"]
    want_k = [0.25 * SIDE[i] * o["q_knee_left"] for i in range(6)]
    # pos is reported to 3 decimals (~1 count): about 1e-3 rad
    ok = all(abs(x - want_h) < 3e-3 for x in hip) and all(abs(x - w) < 3e-3 for x, w in zip(knee, want_k))
    signs = [int(math.copysign(1, x)) for x in knee]
    res = s.check("obs_readback_oracle_0.80", ok and signs == list(SIDE), hip=[round(x, 4) for x in hip],
                  knee=[round(x, 4) for x in knee], want_hip=round(want_h, 4), want_knee=[round(x, 4) for x in want_k])
    o9 = ORACLE[0.9134]
    for n in HIPS:
        p.set_frame_counts(n, o9["hip"])
    for n in KNEES:
        p.set_frame_counts(n, o9["knee_c"])
    time.sleep(0.5)
    s.rearm()
    return res


def recover(s: Session) -> None:
    """Back to Neutral after a fault: the plant is put at the oracle's Neutral counts, then the runner's ``neutral``
    (a joint at rest 20-59 edges off its target gets PWM 20-59, never breaks away and is quiet-stopped by the
    firmware -- a finding of its own, see REPORT -- so the rehearsal does not depend on small moves)."""
    o = ORACLE[0.9134]
    for n in HIPS:
        s.host.plant.set_frame_counts(n, o["hip"])
    for n in KNEES:
        s.host.plant.set_frame_counts(n, o["knee_c"])
    time.sleep(1.0)              # past one read batch (0.42 s max batched): the runner must see the new counts
    s.rearm()
    s.child.send("neutral")
    s.child.menu(60, answer=yes)


#: the runner's pre-stall must fire within its 0.5 s window plus one batch gap (0.42 s) plus a margin of the PWM
#: onset in a batch: later than this, a firmware win is the runner's fault, not T4-4's
STEP_STALL_LATE_MAX_S = 0.5 + 0.42 + 0.25


def step_stall_verdict(rule_check: dict, allowed: bool) -> tuple[bool, float | None]:
    """Review r5 follow-up: a firmware ERR STALL that beats the pre-stall H on the step target is accepted (as an
    accommodation) only when it may be (batched delivery, or the forced run), the runner's own ``pre_stall`` abort
    passed its check, and the abort's "over X s" (the PWM >= 60 run it saw) is within ``STEP_STALL_LATE_MAX_S``.
    Returns (accepted, X)."""
    m = re.search(r"pre_stall: \w+ PWM >= \d+ with \d+ edges over ([\d.]+) s", str(rule_check.get("line", "")))
    late = float(m.group(1)) if m else None
    ok = bool(allowed and rule_check.get("pass") and late is not None and late <= STEP_STALL_LATE_MAX_S)
    return ok, late


def residual_redo_allowed(abort_line, rule: str | None = None, batched: bool | None = None) -> bool:
    """HOST_REVIEW_5 C1 / HOST_REVIEW_6 B (N60): redo a floor case once after the floor residual rule fired first
    only under batched delivery (finding 7: the stale batched observation drives FLHL's residual toward 0.25); an
    immediate run fails it. Shared by S4's plain 0.80 ramp and ``abort_case`` (``rule``: the rule the case tests; a
    case that tests the residual rule itself is never redone)."""
    batched = BATCHED if batched is None else batched
    return bool(batched) and abort_line is not None and "residual:" in abort_line and rule != "residual"


def rehome(s: Session, tries: int = 3, *, case: str) -> None:
    """``seek`` (C 4x real time): after a firmware ERR STALL cleared a home, the only way back (arm refuses). When
    the last post-H watch was dirty (the joint drove on until the firmware's stall), ``seek`` refuses, sends a fresh
    H and watches again: then it is sent again once that watch has ended."""
    for i in range(tries):
        t = time.time()
        s.host.set_speed(4.0)
        s.child.send("seek")
        s.child.menu(240, answer=no_jog)
        s.host.set_speed(1.0)
        time.sleep(1.0)
        if any(e["kind"] == "homed" and e["t"] >= t for e in s.child.events()):
            s.results.setdefault("rehomes", []).append({"case": case, "tries": i + 1})
            return
        # HOST_REVIEW_5 C2: every re-home retry is listed, with the runner's refusal
        why = next((ln[4:200] for tt, ln in reversed(list(s.child.lines)) if tt >= t and ln.startswith(("SAY", "STOP"))
                    and ("not clean" in ln or "refus" in ln or "STOP AND ASK" in ln)), "no refusal line seen")
        s.results.setdefault("rehome_retries", []).append({"try": i + 1, "line": why})
        s.accommodate(f"re-home: seek did not home (try {i + 1} of {tries}), retried: {why[:110]}")
        time.sleep(1.0)
    raise RuntimeError(f"re-home did not complete in {tries} tries")


def summary_line(doc: dict) -> str:
    """The run's first summary line. HOST_REVIEW_6 C (S6-2): a ramped-target re-home is PLAN-expected (D4), not an
    accommodation, but it is named, so "accommodations none" never reads as "no home lost"."""
    ramped = any(x.get("case") == "ramped_blocked_joint_aborts" for v in doc.get("rehomes", {}).values() for x in v)
    return (f"A3: {doc['n_pass']}/{doc['n_checks']} checks pass; failed {doc['failed']}; accommodations "
            f"{doc['accommodations'] or 'none'}" + ("; ramped-target home lost (PLAN-expected, D4)" if ramped else "")
            + f"  ({doc['wall_s']} s)")


def main_session(out: Path) -> dict:
    s = Session("main", out)
    c, h, p = s.child, s.host, s.host.plant
    try:
        s.start(inject_boot_before_seek=True)
        ev = c.events()
        s.check("boot_lines_before_seek_ignored", not any(e["kind"] == "abort" for e in ev),
                note="a boot banner + ROLE_HINT injected before C SEEK did not abort")
        homes = next((e["homes"] for e in ev if e["kind"] == "homed"), {})
        s.check("homes_recovered_nonzero", len(homes) == 12 and all(abs(v) > 0 for v in homes.values()), homes=homes)
        s.check("version_line", any(e["kind"] == "version" and e["ok"] for e in ev))
        # ---- shadow sends nothing (0.3 s first: the host logs a line it reads a few ms after the runner wrote it,
        # and with no blocking flush the runner is at its menu before Neutral's last T is logged)
        time.sleep(0.3)
        t0 = time.time()
        c.send("observe 4")
        c.menu(30)
        s.check("shadow_sends_no_T", not s.t_after(t0), shadow_steps=len([r for r in c.steps() if r.get("mode") == "shadow"]))
        # ---- hold re-sends one fixed target set every period
        t0 = time.time()
        c.send("fixed 3")
        c.menu(30)
        tl = s.t_after(t0)
        s.check("hold_resends_fixed_targets", len(tl) >= 25 and len({ln for _, ln in tl}) == 1, n_T=len(tl))
        # ---- run: the bridge round trip against the oracle at 0.80 and 0.9134 m
        c.send("run 12 0.80")
        c.menu(60)
        oracle_check(s, 0.80, "bridge_oracle_0.80")
        c.send("run 12")
        c.menu(60)
        oracle_check(s, 0.9134, "bridge_oracle_0.9134")
        obs_readback(s)
        # ---- operator H in run mode, then no T until re-arm
        s.abort_case("operator_h", "H sent (operator)", lambda: c.send("h"))
        # ---- injected lines
        s.abort_case("rule_err_line", "err_line", lambda: h.inject_line("ERR STALL FLHL"))
        # ---- B4: ERR FWD (a relay-lost follower line) aborts only while armed; disarmed it is counted, no H
        s.abort_case("rule_err_fwd_armed", "err_fwd_armed",
                     lambda: h.inject_line("ERR FWD RIGHT: line overflow (>337 B), discarded"))
        c.send("h")
        c.expect(r"^SAY H sent \(operator\)", 10)
        c.menu(30)
        time.sleep(1.5)
        t0 = time.time()
        h.inject_line("ERR FWD LEFT: line overflow (>337 B), discarded")
        time.sleep(1.5)
        ev = [e for e in c.events() if e["t"] >= t0]
        s.check("err_fwd_disarmed_is_counted_not_an_h", not s.h_after(t0) and not any(e["kind"] == "abort" for e in ev)
                and any(e["kind"] == "line_err_fwd" for e in ev), h=len(s.h_after(t0)),
                events=[e["kind"] for e in ev][:8])
        s.rearm()
        s.abort_case("rule_boot_banner", "boot_or_role", lambda: h.inject_line("Krabby Ready Rev3. FLHY"))
        s.abort_case("rule_role_line", "boot_or_role", lambda: h.inject_line("ROLE:LEFT"))
        s.abort_case("rule_sens_left_E", "sens_left_E",
                     lambda: h.inject_line("SENS FRONT FLHY:? FLHL:x FLKL:E FRHY:? FRHL:E FRKL:E"),
                     after=lambda: time.sleep(2.5))

        def nan_on():
            h.rewrite = lambda ln: re.sub(r"FLHL \d\.\d{3} ", "FLHL nan ", ln) if ln.startswith("FRONT;") else ln
        s.abort_case("rule_nan_position", "nan_position", nan_on, after=lambda: setattr(h, "rewrite", None))
        s.abort_case("rule_follower_age", "telemetry_age", lambda: h.silence(left=False),
                     after=lambda: h.silence(left=True, right=True))

        def stall_runner():
            s.injected_stalls += 1                       # excluded from the reported service gaps (review r5)
            os.kill(c.p.pid, signal.SIGSTOP)
            time.sleep(0.35)
            os.kill(c.p.pid, signal.SIGCONT)
        s.abort_case("rule_loop_stall", "loop_stall", stall_runner)

        def reverse():
            p.joints["FLHL"].reversed = True
        def unreverse():
            p.joints["FLHL"].reversed = False
            p.set_frame_counts("FLHL", p.frame_counts("FRHL"))
        # ---- C1: with a hip measured at 570 (above 560, under the 580 abort) every command that sends its knee is
        # refused at the table, nothing sent (H first, so the hip can sit there without a wrong-way abort)
        c.send("h")
        c.expect(r"^SAY H sent \(operator\)", 10)
        c.menu(30)
        p.set_frame_counts("FLHL", 570.0)
        time.sleep(1.5)
        t0 = time.time()
        refused = 0
        for cmd in ("neutral", "fixed 1", "run 1"):
            c.send(cmd)
            _t, ln = c.expect(r"refused \(nothing sent\)|^PROMPT snr>", 30, answer=yes)
            if "refused" in ln and "hip measured above 560" in ln:
                refused += 1
                c.menu(10)
        time.sleep(0.5)
        s.check("c1_knee_t_refused_with_its_hip_out", refused == 3 and not s.t_after(t0), refusals=refused,
                t_lines=len(s.t_after(t0)))
        p.set_frame_counts("FLHL", p.frame_counts("FRHL"))
        time.sleep(0.5)
        recover(s)
        # wrong-way itself: from the 0.80 m posture (hips ~397) back up to Neutral, FLHL driven backwards (down)
        c.send("run 12 0.80")
        c.menu(60)
        s.abort_case("rule_wrong_way", "wrong_way", reverse, mode_cmd="run 30", settle_before=0.3, after=unreverse)
        recover(s)

        def teleport():
            p.set_frame_counts("FLHL", 595.0)
        s.abort_case("rule_envelope_table", "envelope", teleport, mode_cmd="observe 30",
                     after=lambda: p.set_frame_counts("FLHL", p.frame_counts("FRHL")))
        recover(s)
        # ---- a blocked joint on a STEP target: the pre-stall H comes first and the home is kept
        p.joints["FLHL"].blocked = True
        t0 = time.time()
        # B2's 60-edge step gets PWM < 60 (the hip rests ~19 short of Neutral): the firmware quiet-stops it and B2
        # asks the operator; answer y so B2 goes on to its 120-edge step, where PWM reaches 60+
        quiet = {"n": 0}

        def b2_answer(text):
            quiet["n"] += 1
            if FORCE_STEP_STALL:
                h.delay_rx(0.3, 1.5, 0.9)                # a quiet-stopped 60-edge step: force the 120-edge one
            return "y"

        def force():
            if FORCE_STEP_STALL:
                # the runner's bytes from 0.3 s after the step command reach the firmware 0.9 s late: its pre-stall
                # H (~0.75-0.9 s in) lands after the firmware's own 1 s ERR STALL
                h.delay_rx(0.3, 1.5, 0.9)
        s.abort_case("rule_pre_stall_step_target", "pre_stall", force, mode_cmd="b2 FLHL", settle_before=0.0,
                     timeout=60, answer=b2_answer, rearm=False)
        s.results["b2_blocked_quiet_stop_prompts"] = quiet["n"]
        time.sleep(1.5)
        stall_lines = [ln for t, ln in h.tx_log if t >= t0 and ln.startswith("ERR STALL")]
        s.results["step_blocked_home_lost"] = bool(stall_lines)
        sens = [ln for t, ln in h.tx_log if t >= t0 and ln.startswith("SENS FRONT")][-1:]
        rule = s.results["checks"].get("rule_pre_stall_step_target", {})
        ok_late, late_s = step_stall_verdict(rule, BATCHED or FORCE_STEP_STALL)
        if stall_lines and ok_late:
            # T4-4 (deferred to fw3 + D4, HOST_REVIEW_4 "Not this round"): under batching the pre-stall evidence
            # arrives up to a batch late and the firmware's 1 s ERR STALL can win, clearing the home. Accepted only
            # when the runner's own pre-stall abort fired in time (review r5 follow-up); reported, never silent: the
            # run lists the re-home as an accommodation.
            s.accommodate("T4-4 (deferred): on B2's blocked step target the firmware's ERR STALL beat the runner's "
                          f"pre-stall H (the runner fired after {late_s} s of PWM >= 60; home cleared); re-homed"
                          + (" [forced: --force-step-stall]" if FORCE_STEP_STALL else ""))
            s.check("step_target_pre_stall_before_firmware_stall", True, err_stall_lines=stall_lines, sens_FLHL=sens,
                    pre_stall_after_s=late_s, note="the firmware won (T4-4, deferred); listed under accommodations")
            p.joints["FLHL"].blocked = False
            rehome(s, case="step_target_pre_stall_before_firmware_stall")
            p.joints["FLHL"].blocked = True
        else:
            s.check("step_target_pre_stall_before_firmware_stall", not stall_lines, err_stall_lines=stall_lines,
                    sens_FLHL=sens)
        s.rearm()                                        # the ramped case below sends T without a prompt
        # ---- a blocked joint on a RAMPED target: which comes first?
        t0 = time.time()
        c.send("run 30 0.80")
        try:
            t_ab, ln = c.expect(r"^SAY (ABORT -> H sent|STOP AND ASK)", 20)
        except TimeoutError as exc:
            t_ab, ln = None, str(exc)[-300:]
        first = "err_line" if "err_line" in ln and "STALL" in ln else ("pre_stall" if "pre_stall" in ln else ln)
        c.menu(30)
        time.sleep(0.3)
        stall_lines = [ln2 for t, ln2 in h.tx_log if t >= t0 and ln2.startswith("ERR STALL")]
        s.results["ramped_blocked_first"] = first
        s.results["ramped_blocked_home_lost"] = bool(stall_lines)
        s.check("ramped_blocked_joint_aborts", t_ab is not None and bool(s.h_after(t0))
                and first in ("pre_stall", "err_line"), first=first, expected="ERR STALL first (PLAN)",
                err_stall_lines=stall_lines, line=ln[:200])
        p.joints["FLHL"].blocked = False
        if stall_lines:            # the firmware's 1 s stall won (batched: the pre-stall evidence came late): re-home
            rehome(s, case="ramped_blocked_joint_aborts")
        recover(s)
        # ---- S2: the host drops every H line for 0.3 s: the post-H watch must see the joints still driven,
        # re-send H and flag it, and the joints must end stopped
        t0 = time.time()
        c.send("run 30 0.80")
        time.sleep(1.1)                                   # mid-ramp: the hips are driving
        h.drop_h_for(0.3)
        c.send("h")
        c.expect(r"^SAY H sent \(operator\)", 10)
        c.menu(30)
        time.sleep(1.5)
        lost = [ln2 for t2, ln2 in h.rx_dropped if t2 >= t0]
        still = [ln2 for _t, ln2 in c.lines if "STILL DRIVEN" in ln2]
        driven_end = [n for n in HIPS + KNEES if p.joints[n].driven_pwm != 0]
        s.check("s2_lost_h_is_caught_and_resent", bool(lost) and bool(still) and not driven_end,
                dropped=len(lost), still_driven=still[:1], driven_at_end=driven_end,
                h_on_wire_after=len(s.h_after(t0)))
        # ---- M1: after that dirty watch, 'arm' with y to everything still refuses: a fresh H, a new watch, no T
        t_m1 = time.time()
        c.send("arm")
        try:
            _t, ln = c.expect(r"^SAY (STOP AND ASK \(H sent\): after the last H|arm refused|armed)", 20, answer=yes)
        except TimeoutError as exc:
            ln = str(exc)[-200:]
        c.menu(30, answer=yes)
        time.sleep(0.5)
        s.check("m1_arm_refused_after_a_dirty_watch", "STOP AND ASK" in ln and not s.t_after(t_m1)
                and bool(s.h_after(t_m1)) and not any(e["kind"] == "armed" and e["t"] >= t_m1 for e in c.events()),
                line=ln[:160], h_after=len(s.h_after(t_m1)), t_after=len(s.t_after(t_m1)))
        time.sleep(1.5)
        recover(s)
        # ---- C1's timed jog at each level, with the hip blocked as the scale does
        c1_session(s)
        # ---- the floor: tilt at the parser, leg spread, the commanded floor envelope
        c.send("stage floor")
        c.menu(30, answer=yes)
        s.floor_ready()

        def tilt_on():
            a = 9.81 * math.sin(0.15)
            b = 9.81 * math.cos(0.15)
            h.rewrite = lambda ln: re.sub(r"IMU \S+ \S+ \S+ ", f"IMU 0.000 {a:.3f} {b:.3f} ", ln) \
                if ln.startswith("FRONT;") else ln
        s.abort_case("rule_tilt_floor", "tilt", tilt_on, after=lambda: setattr(h, "rewrite", None))
        s.floor_ready()

        def slow():
            p.joints["FLHL"].speed_factor = 0.15
        # a badly lagging hip on the floor: which floor rule fires first (residual or leg spread)?
        t0 = time.time()
        s.abort_case("floor_lagging_hip_aborts", "ABORT", slow, mode_cmd="run 30 0.80", settle_before=0.2,
                     after=lambda: setattr(p.joints["FLHL"], "speed_factor", 1.0), rearm=False)
        ab = [e for e in c.events() if e["kind"] == "abort" and e["t"] >= t0]
        first = ab[0]["detail"] if ab else None
        s.results["floor_lagging_hip_first_rule"] = first
        s.check("floor_lagging_hip_rule_is_residual_or_leg_spread",
                bool(first) and all(x.split(":")[0] in ("residual", "leg_spread") for x in first), first=first)
        # ---- S4 / R1 (C9): run the floor to 0.80 m, H there; from that posture nothing may send a raw step
        # HOST_REVIEW_4 B1: no fixed sleep. Wait until the plant's hips settle near 0.80 m (or the run aborts), then
        # H. Under batching the plain 0.80 floor ramp can trip the floor residual rule (the stale observation drives
        # FLHL's residual to ~0.25: a finding, reported as floor_080_ramp); S4 tests the refusals after a floor H at
        # 0.80, not the residual, so after such an abort it is redone once with the plant breaking away at PWM 25
        # (the hips track the ramp ~0.5 s sooner), and the residual race is kept in the results.
        ramps = []
        for attempt in range(2):
            recover(s)
            s.floor_ready()
            if attempt:
                p.breakaway_pwm = 25
            t_run = time.time()
            c.send("run 30 0.80")
            ab = s.wait_hips_or_abort(ORACLE[0.80]["hip"], t_run, timeout=20.0)
            p.breakaway_pwm = s.host.breakaway_pwm
            ramps.append({"attempt": attempt, "plant_breakaway_pwm": 25 if attempt else s.host.breakaway_pwm,
                          "aborted": ab, "max_residual": s.max_floor_residual(t_run)})
            # review r5 M4: only the residual race is retried; HOST_REVIEW_5 C1: and only under batched delivery
            if not residual_redo_allowed(ab):
                break
            s.accommodate(f"S4: the 0.80 floor ramp aborted ({ab[:90]}); redone with the plant breaking away at "
                          "PWM 25")
            c.menu(30)
            time.sleep(1.5)
        s.results["floor_080_ramp"] = ramps
        c.send("h")
        _t, ln_h = c.expect(r"^SAY (H sent \(operator\)|ABORT -> H sent)", 10)
        c.menu(30)
        time.sleep(1.5)
        hips80 = [round(p.frame_counts(n)) for n in HIPS]
        at_080 = "operator" in ln_h and all(abs(x - ORACLE[0.80]["hip"]) <= 25 for x in hips80)
        t0 = time.time()
        refusals = 0
        for cmd in ("d1", "neutral", "fixed 1", "run 5", "run 5 0.85"):
            c.send(cmd)
            t_r, ln = c.expect(r"refused \(nothing sent\)|^PROMPT snr>", 30,
                               answer=lambda t: "y" if "28 in" in t else None)
            if "refused" in ln:
                refusals += 1
                c.menu(10)
        time.sleep(0.5)
        s.check("s4_floor_raw_step_refused_after_floor_h", at_080 and refusals == 5 and not s.t_after(t0),
                refusals=refusals, t_lines=len(s.t_after(t0)), hips_at_h=hips80, h_line=ln_h[4:80],
                want_hip_0_80=ORACLE[0.80]["hip"], ramps=ramps)
        recover(s)
        s.floor_ready()
        s.abort_case("rule_floor_envelope_commanded", "bridge", lambda: None, mode_cmd="run 30 0.62",
                     settle_before=0.0, timeout=30, rearm=False, residual_retry=lambda: (recover(s), s.floor_ready()))
        recover(s)
        # ---- re-home in the floor stage (the table at 34 in): the stage drops to table, homing completes
        h.set_speed(4.0)
        t0 = time.time()
        c.send("seek")
        c.expect(r"^SAY C SEEK sent", 60, answer=no_jog)
        time.sleep(1.0)
        t_fwd = time.time()                               # B4: a relay loss mid C SEEK: counted, no H, C goes on
        h.inject_line("ERR FWD RIGHT: line overflow (>337 B), discarded")
        c.menu(240, answer=no_jog)
        h.set_speed(1.0)
        ev = [e for e in c.events() if e["t"] >= t0]
        sens = [ln for t, ln in h.tx_log if ln.startswith("SENS FRONT")][-1]
        h_in_seek = [t for t in s.h_after(t_fwd) if not any(e["kind"] == "homed" and e["t"] < t for e in ev)]
        s.check("rehome_from_floor_stage", any(e["kind"] == "stage" and e.get("stage") == "table" for e in ev)
                and any(e["kind"] == "neutral" for e in ev) and not any(e["kind"] == "abort" for e in ev)
                and "FLHL:E" in sens, aborts=[e["detail"] for e in ev if e["kind"] == "abort"])
        s.check("err_fwd_during_c_seek_no_h", any(e["kind"] == "line_err_fwd" for e in ev) and not h_in_seek
                and any(e["kind"] == "homed" for e in ev), h_during_seek=len(h_in_seek))
        s.quit()
    except Exception as exc:  # noqa: BLE001
        s.check("main_session_completed", False, error=repr(exc)[-2000:])
    return s.close()


def c1_session(s: Session) -> None:
    c, h, p = s.child, s.host, s.host.plant
    t0 = time.time()
    c.send("c1 FL")
    c.expect(r"^PROMPT Scale display", 60)
    p.joints["FLHL"].blocked = True                        # the foot on the scale: the push cannot move the hip
    c.send("live")
    kg = iter([0.0, 9.0, 12.0, 15.0, 19.0, 21.0, 22.0, 23.0])

    def ans(text):
        if text.startswith("Scale reading before"):
            return "0"
        if text.startswith("Settled scale reading"):
            return str(next(kg))
        if text.startswith("Hip mount flexing"):
            return "n"
        if text.startswith("B2's reliable knee step"):
            return "30"
        if text.startswith("Send the loaded T step"):
            p.joints["FLHL"].blocked = False
            return "y"
        return "y"
    c.expect(r"^SAY C1 FL done|STOP AND ASK", 180, answer=ans)
    c.menu(30)
    p.joints["FLHL"].blocked = False
    lines = h.runner_lines(t0)
    jogs = []
    for i, (t, ln) in enumerate(lines):
        if ln.startswith("JFLHL "):
            nxt = next(((t2, l2) for t2, l2 in lines[i + 1:] if l2 == "H"), None)
            jogs.append({"pwm": int(ln.split()[1]), "h_after_s": None if nxt is None else round(nxt[0] - t, 3)})
    ev = [e for e in c.events() if e["kind"] in ("c1_push", "c1_loaded_step")]
    pwms = [j["pwm"] for j in jogs]
    timer_ok = all(j["h_after_s"] is not None and 0.45 <= j["h_after_s"] <= 0.75 for j in jogs)
    pre_logged = [e.get("pre_stall_logged") for e in ev if e["kind"] == "c1_push"]
    loaded = [e for e in ev if e["kind"] == "c1_loaded_step"]
    aborts = [e for e in c.events() if e["kind"] == "abort" and e["t"] >= t0]
    s.check("c1_timed_jogs", pwms == [80, 100, 128, 150] and timer_ok and not aborts, jogs=jogs,
            pre_stall_logged_not_aborted=pre_logged, aborts=[a["detail"] for a in aborts])
    s.check("c1_loaded_step_breaks_away", bool(loaded) and loaded[-1].get("broke_away"),
            loaded=loaded[-1] if loaded else None)
    recover(s)            # the loaded step left FLHL ~45 edges below Neutral: below the breakaway, never reached


# ================================================================== the other sessions
def leg_spread_session(out: Path) -> dict:
    """The leg-spread rule on its own: threshold 30 edges (provisional until B5), one hip at 40 % speed on the
    0.9134 -> 0.80 m ramp (a moderate lag, below what pushes the net's residual past the deadband).

    HOST_REVIEW_4 B1: the plant breaks away at PWM 30 here (the default 60 holds every hip ~0.7 s into the ramp):
    under batching the stale observation plus that hold drove FLHL's residual to the 0.25 floor limit before the
    spread reached 30 edges (the residual rule has its own session; this one isolates the spread)."""
    c1 = {"FL": {"scale_before_kg": 0.0, "pushes": [{"pwm": 128, "valid": True, "applied": True, "scale_kg": 20.0}]}}
    s = Session("leg_spread", out, settings={"leg_spread_edges": 30.0}, results={"c1": c1}, breakaway_pwm=30)
    c, p = s.child, s.host.plant
    try:
        s.start()
        c.send("stage floor")
        c.menu(30, answer=yes)
        s.floor_ready()

        def slow():
            p.joints["FLHL"].speed_factor = 0.4
        t_run = time.time()
        s.abort_case("rule_leg_spread_floor", "leg_spread", slow, mode_cmd="run 30 0.80", settle_before=0.2,
                     after=lambda: setattr(p.joints["FLHL"], "speed_factor", 1.0),
                     residual_retry=lambda: (recover(s), s.floor_ready()))
        s.results["leg_spread_ramp_max_residual"] = s.max_floor_residual(t_run)
        s.quit()
    except Exception as exc:  # noqa: BLE001
        s.check("leg_spread_session_completed", False, error=repr(exc)[-1500:])
    return s.close()


def residual_session(out: Path) -> dict:
    """The floor residual rule: with the threshold lowered to 0.015 (the net's ~0.02 neutral residual exceeds
    it), the first net step aborts before any T of that step is sent."""
    s = Session("residual", out, settings={"floor_residual_trigger": 0.015})
    c = s.child
    try:
        s.start()
        c.send("stage floor")
        c.menu(30, answer=yes)
        s.floor_ready(d2=False)
        time.sleep(0.3)                                  # the host logs D1's last T a few ms after the runner wrote it
        t0 = time.time()
        c.send("run 10")
        t_ab, ln = c.expect(r"^SAY ABORT -> H sent", 15)
        c.menu(30)
        time.sleep(0.3)
        s.check("rule_residual_floor_before_send", "residual" in ln and not s.t_after(t0) and bool(s.h_after(t0)),
                line=ln[:200], t_lines=len(s.t_after(t0)))
        s.quit()
    except Exception as exc:  # noqa: BLE001
        s.check("residual_session_completed", False, error=repr(exc)[-1500:])
    return s.close()


def exit_session(out: Path, how: str) -> dict:
    extra = ("--crash-after-start",) if how == "exception" else ()
    s = Session(f"exit_{how}", out, extra=extra)
    c = s.child
    try:
        if how == "exception":
            s.hold_self_test()
            c.expect(r"^PROMPT Will the feet clear the floor", 90)
            s.host.set_speed(4.0)
            c.send("y")
            c.expect(r"^PROMPT Homed\. Send Neutral now", 240)
            s.host.set_speed(1.0)
            c.send("y")
            t0 = time.time()
            rc = c.p.wait(120)
            s.check("exit_exception_sends_h", rc != 0 and bool(s.h_after(t0)), rc=rc, h=len(s.h_after(t0)))
            return s.close()
        s.start()
        if how == "kill":
            c.send("run 30 0.80")
            time.sleep(1.2)                               # mid-move: the hips break away ~0.9 s into the ramp
            t_kill = time.time()
            last_t = s.t_after(0)[-1]
            os.kill(c.p.pid, signal.SIGKILL)
            c.p.wait(10)
            x0 = s.host.plant.frame_counts("FLHL")
            time.sleep(3.0)
            x1 = s.host.plant.frame_counts("FLHL")
            target = fw_counts("FLHL", parse_t(last_t[1])["FLHL"], 0)
            s.check("kill_leaves_last_T_in_force", not s.h_after(t_kill) and abs(x1 - target) <= 20 and x1 != x0,
                    h_after_kill=len(s.h_after(t_kill)), flhl_at_kill=round(x0, 1), flhl_3s_later=round(x1, 1),
                    last_t_target=target)
            return s.close()
        t0 = time.time()
        os.kill(c.p.pid, signal.SIGTERM if how == "sigterm" else signal.SIGINT)
        rc = c.p.wait(30)
        s.check(f"exit_{how}_sends_h", bool(s.h_after(t0)), rc=rc, h=len(s.h_after(t0)))
    except Exception as exc:  # noqa: BLE001
        s.check(f"exit_{how}_completed", False, error=repr(exc)[-1500:])
    return s.close()


def breakaway_session(out: Path) -> dict:
    """AUDIT 10 in sim: with a 75-PWM breakaway a knee on the 0.08 m/s ramp reaches PWM 60 inside the firmware's 1 s
    window before it breaks free -> ERR STALL (home lost) first; the runner aborts on the ERR line."""
    s = Session("knee_breakaway75", out, breakaway_pwm=75)
    c = s.child
    try:
        s.start()
        t0 = time.time()
        c.send("run 20 0.80")
        t_ab, ln = c.expect(r"^SAY (ABORT -> H sent|STOP AND ASK)", 20)
        c.menu(30)
        time.sleep(0.5)                                   # the host loop logs the runner's H a few ms later
        stalls = sorted({l2.split()[2] for t, l2 in s.host.tx_log if t >= t0 and l2.startswith("ERR STALL")})
        s.results["stalled"] = stalls
        s.check("knee_ramp_stall_breakaway75", "err_line" in ln and bool(s.h_after(t0)), stalled=stalls,
                line=ln[:160], after_s=round(t_ab - t0, 2))
        time.sleep(2.5)
        lost = [ln2 for t2, ln2 in s.host.tx_log if t2 >= t0 and ln2.startswith("SENS") and "KL:x" in ln2]
        s.host.set_speed(4.0)
        t1 = time.time()
        c.send("seek")
        c.menu(240, answer=no_jog)
        s.host.set_speed(1.0)
        time.sleep(2.5)
        sens = {}
        for t2, ln2 in s.host.tx_log:
            if t2 >= t1 and ln2.startswith("SENS "):
                for tok in ln2.split()[2:]:
                    k, _, v = tok.partition(":")
                    sens[k] = v
        knees_e = {k: sens.get(k) for k in KNEES}
        s.check("rehome_after_a_real_stall", bool(lost) and all(v == "E" for v in knees_e.values()),
                home_lost_lines=lost[:2], knees_after=knees_e)
        s.quit()
    except Exception as exc:  # noqa: BLE001
        s.check("knee_breakaway75_completed", False, error=repr(exc)[-1500:])
    return s.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNNER / "results" / "a3_runs"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--batched", action="store_true", help="the laptop's batched delivery (HOST_REVIEW_3 B5)")
    ap.add_argument("--load", type=int, default=0,
                    help="HOST_REVIEW_4 B1: this many busy-loop CPU processes run beside the rehearsal")
    ap.add_argument("--tag", default="", help="a suffix for the results file (repeated runs)")
    ap.add_argument("--force-step-stall", action="store_true",
                    help="review r5: delay the step-target H past the firmware's 1 s stall, so the T4-4 branch runs")
    a = ap.parse_args()
    global BATCHED, FORCE_STEP_STALL, LOAD
    BATCHED = a.batched
    FORCE_STEP_STALL = a.force_step_stall
    LOAD = max(0, a.load)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load = [subprocess.Popen([PY, "-I", "-c", "while True: pass"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(max(0, a.load))]
    try:
        return _run(a, out)
    finally:
        for q in load:
            q.kill()
            q.wait(5)


def _service_gap_summary(sessions: dict) -> dict:
    """HOST_REVIEW_4 B1: each session's runner service-pass gaps (from its exit event), and the worst over all."""
    per = {}
    for name, res in sessions.items():
        ev = res.get("service_gaps") or {}
        k = int(res.get("injected_stalls") or 0)
        arm = ev.get("dist_armed") or {}
        # review r5: the deliberate SIGSTOP stalls (rule_loop_stall) are A3's, not the host's: drop the k largest.
        # HOST_REVIEW_5 C3: from the runner's exact top-16 armed gaps (no 30 ms floor), so this is the true max
        top = list(arm.get("top") or [])
        excl_max = top[k] if len(top) > k else (arm.get("max") if k == 0 and arm.get("n") else None)
        per[name] = {"armed": arm or None, "all": ev.get("dist_all"), "injected_stalls": k,
                     "armed_max_without_injected_s": excl_max,
                     "armed_over_limit_without_injected": max(0, int(arm.get("over_limit", 0)) - k) if arm else 0,
                     "loop_stall_retries": res.get("loop_stall_retries", [])}
    arm = [v for v in per.values() if v["armed"] and v["armed"].get("n")]
    worst = {"armed_max_without_injected_s": max((v["armed_max_without_injected_s"] or 0 for v in arm), default=None),
             "armed_p99_max_s": max((v["armed"]["p99"] for v in arm), default=None),
             "armed_p50_max_s": max((v["armed"]["p50"] for v in arm), default=None),
             "armed_over_limit_without_injected": sum(v["armed_over_limit_without_injected"] for v in arm),
             "injected_stalls": sum(v["injected_stalls"] for v in arm)}
    return {"per_session": per, "worst": worst}


def _run(a, out: Path) -> int:
    plan = {"main": lambda: main_session(out), "leg_spread": lambda: leg_spread_session(out),
            "residual": lambda: residual_session(out),
            "exit_sigterm": lambda: exit_session(out, "sigterm"), "exit_sigint": lambda: exit_session(out, "sigint"),
            "exit_exception": lambda: exit_session(out, "exception"), "exit_kill": lambda: exit_session(out, "kill"),
            "knee_breakaway75": lambda: breakaway_session(out)}
    doc = {"python": sys.version.split()[0], "delivery": "batched" if a.batched else "immediate", "load": a.load,
           "force_step_stall": a.force_step_stall, "sessions": {}}
    t0 = time.time()
    for name, fn in plan.items():
        if a.only and name not in a.only:
            continue
        print(f"=== A3 session {name}", flush=True)
        doc["sessions"][name] = fn()
    checks = {f"{k}/{c}": v["pass"] for k, sres in doc["sessions"].items() for c, v in sres.get("checks", {}).items()}
    doc["n_pass"] = sum(checks.values())
    doc["n_checks"] = len(checks)
    doc["failed"] = sorted(k for k, v in checks.items() if not v)
    doc["wall_s"] = round(time.time() - t0, 1)
    doc["service_gaps"] = _service_gap_summary(doc["sessions"])
    doc["floor_080_ramp"] = doc["sessions"].get("main", {}).get("floor_080_ramp")
    doc["accommodations"] = {k: v["accommodations"] for k, v in doc["sessions"].items() if v.get("accommodations")}
    # HOST_REVIEW_6 C (S6-2): every re-home, with its case; the ramped-target one is PLAN-expected (the firmware's
    # 1 s stall wins on a ramp: D4), so it is not an accommodation, but "no accommodation" must not read "no home lost"
    doc["rehomes"] = {k: v["rehomes"] for k, v in doc["sessions"].items() if v.get("rehomes")}
    doc["standing_harness_settings"] = STANDING
    name = ("a3_rehearsal" + ("_batched" if a.batched else "") + (f"_load{a.load}" if a.load else "")
            + ("_forcedstall" if a.force_step_stall else "")
            + (f"_{'_'.join(a.only)}" if a.only else "") + (f"_{a.tag}" if a.tag else "") + ".json")
    (RUNNER / "results" / name).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(summary_line(doc))
    print(f"A3: service-pass gaps (armed, worst session) {doc['service_gaps']['worst']}; floor 0.80 ramp "
          f"{doc['floor_080_ramp']}")
    return 0 if not doc["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
