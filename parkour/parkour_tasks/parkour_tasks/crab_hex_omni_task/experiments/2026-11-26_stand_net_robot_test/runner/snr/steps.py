"""The menu and the step tools for PLAN B2-D3: prompts, gate readers and stop-and-asks.

Every result lands in the session file (``session.results``) and the event log; later steps read earlier results
(B2's stop band and reliable knee step for D1 / D3, B5's ramp exits and hip spread, C1's foot force for D3).
"""
from __future__ import annotations

import math
import statistics
import time
import traceback

from . import layout as L
from .bridge import counts_from_pos, fw_target, t_from_counts
from .runner import Abort, BadArgs, HoldTicker, NetTicker, OperatorHold, Quit, Refused, StopAndAsk

HELP = """commands (no command contains an h: Esc, or h, is Hold All; h is text only after 'b2'):
  status | arm | stage table|floor | neutral | seek (re-home) | quit | ?
  observe <s> (shadow mode) | fixed <s> (hold mode) | run <s> [h_m]
  b2 [JOINT ...] [STEP ...] | b3 | b4 | b5 | c1 <LEG> | d1 | d2 | d3"""


def _num(args, i, default, *, lo=None, hi=None, what="value"):
    if len(args) <= i:
        return default
    try:
        v = float(args[i])
    except ValueError as exc:
        raise BadArgs(f"{what} must be a number, got {args[i]!r}") from exc
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadArgs(f"{what} {v:g} outside [{lo}, {hi}]")
    return v


def _no_args(cmd, args):
    if args:
        raise BadArgs(f"{cmd} takes no arguments")


# =========================================================================== menu
def menu(r) -> None:
    r.say(HELP)
    while True:
        try:
            line = r.prompt("snr>")
        except (Abort, StopAndAsk) as exc:
            r.say(f"  ({type(exc).__name__}: {exc})")
            continue
        parts = line.split()
        if not parts:
            continue
        cmd, args = parts[0].lower(), parts[1:]
        r.in_step = cmd
        try:
            if cmd in ("quit", "exit", "q"):
                r.emergency_h()                # C7: H first, before the finally's save
                raise Quit()
            elif cmd == "?":
                r.say(HELP)
            elif cmd == "status":
                status(r)
            elif cmd == "arm":
                _no_args(cmd, args)
                r.arm(why="operator")
            elif cmd == "stage":
                set_stage(r, args[0] if args else "")
            elif cmd == "neutral":
                _no_args(cmd, args)
                r.neutral()
            elif cmd == "seek":
                _no_args(cmd, args)
                r.home()
            elif cmd == "observe":
                r.run_mode(_num(args, 0, 60.0, lo=0.1, hi=3600, what="seconds"), send=False, label="shadow")
            elif cmd == "fixed":
                secs = _num(args, 0, 60.0, lo=0.1, hi=3600, what="seconds")
                t = r.posture_t(r.sh.H_SETTLED)
                r.refuse_floor_move(t, what="fixed")
                r.hold_mode(secs, t)
            elif cmd == "run":
                secs = _num(args, 0, 60.0, lo=0.1, hi=3600, what="seconds")
                h = _num(args, 1, None, lo=float(r.sh.H_MIN), hi=float(r.sh.H_MAX), what="height (m)")
                floor_run_gate(r, h)
                r.run_mode(secs, send=True, h_target=h, label="run")
            elif cmd in STEPS:
                STEPS[cmd](r, args)
            else:
                r.say(f"unknown command {cmd!r}\n{HELP}")
        except Quit:
            raise
        except (KeyboardInterrupt, SystemExit):
            r.emergency_h()                    # H first, before the finally's save and flush (S7)
            raise
        except OperatorHold:
            r.say("  stopped by the operator's H.")
        except Refused as exc:
            r.say(f"  {cmd} refused (nothing sent): {exc}")
        except (Abort, StopAndAsk) as exc:
            r.say(f"  {cmd} stopped: {exc}")
        except BadArgs as exc:
            r.say(f"  bad arguments (nothing sent): {exc}")
        except Exception as exc:  # noqa: BLE001  -- keep the one COM6 session; H first
            tb = traceback.format_exc()
            try:
                r._hold("internal_error", tb[-3000:])
                r.say(f"  INTERNAL ERROR in {cmd} -> H sent, disarmed (the session stays connected): "
                      f"{type(exc).__name__}: {exc}")
            except Exception as exc2:  # noqa: BLE001
                r.say(f"  !!! INTERNAL ERROR in {cmd} AND H FAILED ({exc2}): CUT POWER !!!")
        finally:
            r.in_step = None
            r.session.save()
            r.recorder.flush(fsync=False)      # no fsync here: a slow disk would read as a loop stall


def status(r) -> None:
    now = time.monotonic()
    r.say(f"stage {r.stage}  armed link={r.link.armed} monitor={r.monitor.armed} boot_rule={r.monitor.boot_armed}"
          f"  homed={r.homed}  net {r.s.net_hz:g} Hz")
    r.say("  telemetry age ms (host receipt): " + " ".join(f"{b} {1e3 * r.state.age(b, now):.0f}" for b in L.BOARDS)
          + "; FRONT frames behind: " + " ".join(f"{b} {r.state.follower_frames_behind(b)}" for b in ("LEFT", "RIGHT")))
    bs = r.state.batch_stats()
    ro = _readouts(r)
    r.say(f"  receipt batches (5 ms join): {r.state.batches} (gap p50 / p95 / max s: {bs['gaps_s'].get('p50')} / "
          f"{bs['gaps_s'].get('p95')} / {bs['gaps_s'].get('max')}); read-out span (backlog, perf_counter) "
          + (f"p99 / max s: {ro.get('p99')} / {ro.get('max')} (n {ro['n']})" if ro.get("n") else ro.get("note", "none yet"))
          + f"; ERR FWD relay losses {dict(r.state.err_fwd)}")
    sg = r.svc_gaps_armed.stats()
    r.say(f"  service-pass gaps while armed (s): p50 {sg.get('p50')} p99 {sg.get('p99')} max {sg.get('max')} "
          f"(loop-stall limit {r.s.loop_stall_extra_s:g}; all passes {r.svc_gaps.stats()})")
    meas, missing = r.state.positions(r.S)
    for n in L.HIPS_KNEES:
        jr = r.state.joints.get(n)
        if jr is None:
            r.say(f"  {n}: no telemetry")
            continue
        tgt = r.current_fw.get(n)
        r.say(f"  {n}: SENS {r.state.sens.get(n)} counts {meas.get(n, float('nan')):7.1f} raw {jr.raw:6d} "
              f"pwm {jr.pwm:4d} en {jr.en} cur {jr.current:3d} target {tgt}")
    imu = r.state.imu
    r.say("  IMU: none seen" if imu is None else f"  IMU: accel {imu.accel} gyro {imu.gyro} valid {imu.valid} "
          f"({1e3 * (now - imu.t):.0f} ms old; imu_mode {r.s.imu_mode}); boot / battery lines: raw.log in "
          f"{r.recorder.dir}")
    r.say(f"  strokes {r.S}  results keys {sorted(r.session.results)}  homes stale {r.homes_stale}")
    r.say(f"  recorder: rows dropped on a lock timeout {r.recorder.dropped}; logging failed "
          f"{r.recorder.logging_failed}; post-H watch {'running' if r.post_h else r.post_h_result}; session file "
          f"write error {getattr(r.session, 'write_error', None)}")


def set_stage(r, stage: str) -> None:
    """Any stage change asks its question, then sends H and disarms (S10)."""
    if stage not in ("table", "floor"):
        raise BadArgs("stage table|floor")
    if stage == "floor":
        r.require("FLOOR stage: belly on the table at its full 34 in, the runner homed there in this session?",
                  why="floor stage preconditions")
    else:
        r.require("TABLE stage: is the body carried by the table at its full 34 in, feet clear of the floor?",
                  why="table stage preconditions")
    if stage != r.stage:
        r._hold("stage_change", f"{r.stage} -> {stage}")
        r.proc_pass.clear()
    r.stage = stage
    r.monitor.stage = stage
    r.recorder.event("stage", stage=stage)
    r.say(f"stage = {stage}" + ("  (floor triggers armed: residual, leg spread, tilt if IMU)" if stage == "floor"
                                else ""))


def floor_run_gate(r, h) -> None:
    """``run`` on the floor (S4): the legs must already be at Neutral (no raw resume from a stale posture), D1
    passed in this process; a height other than 0.9134 m also needs D2's pass and C1's force check, as D3 does."""
    if r.stage != "floor":
        return
    h_now = float(r.limiter.state[0])
    r.refuse_floor_move(r.posture_t(h_now), what="run")            # legs where the limiter says, else no run
    if "d1" not in r.proc_pass:
        raise Refused("run on the floor needs D1 passed in this runner process")
    target = float(r.sh.H_SETTLED) if h is None else float(h)
    if abs(target - h_now) > 1e-6:                 # any height change on the floor: D3's gates
        if not r.proc_pass.get("d2"):
            raise Refused("run to another height on the floor needs D2 passed in this runner process")
        f128 = c1_force_at(r, 128)
        if f128 is None or f128 >= r.s.d3_upstep_force_kg:
            raise Refused(f"C1's foot force at PWM 128 is {f128} kg on the scale: stop and ask before height steps")
    r.reset_net(h_now)                                            # ramp from where the legs are


def _require_stage(r, stage: str) -> None:
    if r.stage != stage:
        raise Refused(f"this step runs in the {stage} stage (now {r.stage}): 'stage {stage}'")


def _readouts(r, mark: int = 0) -> dict:
    """HOST_REVIEW_5 B3: the read-out spans (backlog-based, perf_counter) since ``mark``."""
    fn = getattr(r.link, "readout_stats", None)
    return fn(mark) if fn is not None else {"n": 0, "note": "no backlog reported"}


def _readouts_lost(r, mark: int) -> int:
    ro = getattr(r.link, "readouts", None)
    return ro.lost(mark) if ro is not None else 0


def _readout_mark(r) -> int:
    fn = getattr(r.link, "readout_mark", None)
    return fn() if fn is not None else 0


def _results(r, key: str) -> dict:
    return r.session.results.setdefault(key, {})


# =========================================================================== B2
B2_EXPECT = {
    "HL": "the hip RETRACTS: femur up, foot rises (T down = fewer counts)",
    "KL": "the knee OPENS: the femur-tibia angle grows (T down = more c from the curl stop)",
}


def b2(r, args) -> None:
    """One joint at a time: T steps of ~60 / 120 / 200 edges down from Neutral and back (hips stay <= 560).
    ``b2 [JOINT ...] [STEP ...]``: e.g. ``b2 flhl 200`` resumes one joint at one step after an abort. A step that
    aborts (a pre-stall H on a joint that would not break away) is recorded, then B2 stops for the operator."""
    _require_stage(r, "table")
    names = [a.upper() for a in args if not a.isdigit()] or list(L.HIPS_KNEES)
    steps = [int(a) for a in args if a.isdigit()] or [int(x) for x in r.s.b2_steps_edges]
    for n in names:
        if n not in L.HIPS_KNEES:
            raise BadArgs(f"unknown joint {n}")
    for st in steps:
        if not 10 <= st <= 300:
            raise BadArgs(f"step {st} edges outside 10-300")
    res = _results(r, "b2")
    neutral = r.neutral_t or r.posture_t(r.sh.H_SETTLED)
    r.refuse_knee_with_hip_out(neutral, what="b2")
    try:
        for n in names:
            for step in steps:
                try:
                    res[f"{n}:{step}"] = b2_one(r, n, int(step), neutral)
                except (Abort, StopAndAsk) as exc:
                    res[f"{n}:{step}"] = {"joint": n, "step": step, "abort": str(exc)}
                    r.say(f"  B2 {n} {step}: stopped ({exc}); resume with 'b2 {n.lower()} <step>' after 'arm'")
                    raise
                finally:
                    r.session.save()
    finally:
        summarize_b2(r)


def b2_one(r, n: str, step: int, neutral: dict) -> dict:
    t0_counts = fw_target(n, neutral[n], r.S.get(n))
    # "down" in T: hips to fewer counts, knees to more c (both T - step / range)
    target_counts = t0_counts - step if n.endswith("HL") else t0_counts + step
    t_new = dict(neutral)
    t_new[n] = max(0.0, min(1.0, t_from_counts(n, target_counts, r.S.get(n))))
    r.say(f"B2 {n}: step {step} edges ({B2_EXPECT[n[2:]]}); others hold Neutral")
    out = {"joint": n, "step": step}
    for leg, tv in (("out", t_new), ("back", neutral)):
        meas0 = r.counts_from_raw(n)
        tk = HoldTicker(r, tv, label=f"b2_{n}_{leg}")
        if not r.link.armed:
            r.arm(why="B2")
        with r.state.tapping(n) as taps:     # every frame, not the latest record per pass (HOST_REVIEW_3 B3)
            r.ticker = tk
            t_send = time.monotonic()

            def watch():
                return time.monotonic() - t_send > 0.5 and r.state.settled(frames=r.s.settle_frames,
                                                                           since=t_send + 0.3)

            try:
                settled = r.wait(r.s.settle_timeout_s, until=watch)
            finally:
                r.ticker = None
        frames = taps[n]
        samples = [(jr.t, jr.raw, jr.pwm, jr.current, jr.en) for jr in frames]
        first_move, first_idx = None, None
        if meas0 is not None and n in r.homes:
            for i, jr in enumerate(frames):
                if abs(r.counts_of_raw(n, jr.raw) - meas0) >= 3:
                    first_move, first_idx = jr.t, i + 1
                    break
        err = r.tracking_errors({n: fw_target(n, tv[n], r.S.get(n))}).get(n)
        moved = None if meas0 is None or r.counts_from_raw(n) is None else r.counts_from_raw(n) - meas0
        dur = (samples[-1][0] - samples[0][0]) if len(samples) > 1 else None
        speed = speed_f = None
        if first_move is not None and dur:
            moving = [i for i, s in enumerate(samples) if abs(s[2]) >= 20]
            if len(moving) > 1:
                a, b = samples[moving[0]], samples[moving[-1]]
                speed = abs(b[1] - a[1]) / max(1e-3, b[0] - a[0])          # receipt time (batched on the laptop)
                speed_f = abs(b[1] - a[1]) / max(1, moving[-1] - moving[0])  # per board frame (~51 ms)
        cur_by_pwm = {}
        for (_, _, pwm, cur, en) in samples:
            if en and abs(pwm) >= 20:
                cur_by_pwm.setdefault(int(abs(pwm) // 10 * 10), []).append(cur)
        out[leg] = {"settled": settled, "final_error": err, "moved": moved,
                    "lag_s": None if first_move is None else first_move - t_send, "lag_frames": first_idx,
                    "speed_edges_s": speed, "speed_edges_per_frame": speed_f,
                    "current_by_pwm": {k: statistics.median(v) for k, v in sorted(cur_by_pwm.items())}}
        r.recorder.event("b2", joint=n, step=step, leg=leg, **out[leg])
        if leg == "out":
            ok = r.confirm(f"Did {n[:2]} move as expected ({B2_EXPECT[n[2:]]})? (a swapped follower cable drives "
                           "the wrong leg)")
            out["operator_ok"] = ok
            if not ok:
                r.stop_and_ask(f"B2 {n}: the named leg did not move the expected way")
        if not settled:
            r.say(f"  {n} {leg}: did not settle in {r.s.settle_timeout_s:g} s (quiet stop?) error {err}")
    r.say(f"  {n} {step}: out {out['out']['final_error']} back {out['back']['final_error']} lag "
          f"{out['out']['lag_s']} speed {out['out']['speed_edges_s']}")
    return out


def _moved(v, leg) -> bool:
    m = v[leg].get("moved")
    return m is not None and abs(m) >= 0.5 * v["step"]


def summarize_b2(r) -> None:
    """The stop band comes only from legs that settled AFTER MOVING at least half their step (a quiet-stopped joint
    that never broke away says nothing about the stop band); those that did not move are listed."""
    res = _results(r, "b2")
    errs = [abs(v[leg]["final_error"]) for v in res.values() if isinstance(v, dict) and "out" in v
            for leg in ("out", "back") if v[leg].get("final_error") is not None and v[leg].get("settled")
            and _moved(v, leg)]
    stuck = sorted(k for k, v in res.items() if isinstance(v, dict) and "out" in v and not _moved(v, "out"))
    aborted = sorted(k for k, v in res.items() if isinstance(v, dict) and "abort" in v)
    knee_ok = {}
    for key, v in res.items():
        if not isinstance(v, dict) or "out" not in v or not v["joint"].endswith("KL"):
            continue
        good = v["out"]["settled"] and v["back"]["settled"] and v["out"]["moved"] is not None \
            and abs(abs(v["out"]["moved"]) - v["step"]) <= max(20, 0.3 * v["step"])
        knee_ok.setdefault(v["step"], []).append(good)
    reliable = [s for s, oks in sorted(knee_ok.items()) if oks and all(oks) and len(oks) == 6]
    summary = {"stop_band_edges": max(errs) if errs else None,
               "reliable_knee_step_edges": min(reliable) if reliable else None,
               "did_not_move": stuck, "aborted": aborted}
    r.session.results["b2_summary"] = summary
    r.say(f"B2 summary: stop band {summary['stop_band_edges']} edges; reliable knee step "
          f"{summary['reliable_knee_step_edges']} (AUDIT 9: ask about knee steps now, before D1-D2); "
          f"did not move {stuck}; aborted {aborted}")
    if summary["reliable_knee_step_edges"] is None or summary["reliable_knee_step_edges"] > r.s.d3_knee_range_edges:
        r.say(f"  STOP AND ASK (D4): no reliable knee step within the {r.s.d3_knee_range_edges:g} edges D3 has")


# =========================================================================== B3
def b3(r, args=()) -> None:
    """12-joint T streams near Neutral at 5, 10, 20 Hz, 60 s each: gaps, loop slowdown, ERR FWD, latency. The
    staleness triggers stay armed (an abort IS a B3 fail -> D4); the gaps up to the abort are kept.

    The gate is in BOARD time (HOST_REVIEW_3 B1): the most FRONT frames between two lines of a follower must stay
    within ``follower_stale_frames``. Host receipt gaps are batched on the laptop, so they are reported apart (the
    batch distribution is the measured input for ``link_silence_s``), never gated on."""
    _no_args("b3", args)
    _require_stage(r, "table")
    neutral = r.neutral_t or r.posture_t(r.sh.H_SETTLED)
    r.refuse_knee_with_hip_out(neutral, what="b3")
    res = _results(r, "b3")
    for hz in r.s.b3_rates_hz:
        def board_report():
            el = max(1e-6, time.monotonic() - t0)
            return {"host_gaps_s": {b: r.state.gap_stats(b, marks) for b in L.BOARDS},
                    "follower_front_frame_gaps": {b: r.state.follower_frame_gap_stats(b, marks)
                                                  for b in ("LEFT", "RIGHT")},
                    "batches": r.state.batch_stats(marks),
                    "readout_span_s": _readouts(r, ro_mark),
                    "lost_values": r.state.lost(marks) + _readouts_lost(r, ro_mark),   # E: a truncated window
                    "board_hz": {b: (r.state.board_lines[b] - lines0[b]) / el for b in L.BOARDS},
                    "err_fwd": {b: r.state.err_fwd[b] - fwd0[b] for b in fwd0}}
        loop_gaps = []
        lat = []
        tk = HoldTicker(r, neutral, label=f"b3_{hz:g}", period=1.0 / float(hz))
        if not r.link.armed:
            r.arm(why="B3")
        # HOST_REVIEW_6 C (S6-6): the window starts after the arm prompt, just before t0 (B2: total-appended marks,
        # never len() of a capped list), so a slow answer neither fills the window nor eats the truncation headroom
        marks = r.state.marks()
        ro_mark = _readout_mark(r)
        lines0 = {b: r.state.board_lines[b] for b in L.BOARDS}
        fwd0 = dict(r.state.err_fwd)
        r.ticker = tk
        t0 = time.monotonic()
        last = [time.monotonic()]
        nudge_at = t0 + 10.0
        try:
            while time.monotonic() - t0 < r.s.b3_seconds:
                r.service()
                now = time.monotonic()
                loop_gaps.append(now - last[0])
                last[0] = now
                if now >= nudge_at:
                    lat.append(b3_latency(r, tk, neutral))
                    nudge_at = time.monotonic() + 10.0
                time.sleep(0.002)
        except OperatorHold:
            res[f"{hz:g}"] = {"gate": "operator H", "latency": lat, **board_report()}
            raise
        except Abort as exc:
            res[f"{hz:g}"] = {"gate": "FAIL", "abort": str(exc), "latency": lat, **board_report()}
            r.say(f"B3 {hz:g} Hz: GATE FAIL ({exc}) -> stop and ask (D4); so far {res[f'{hz:g}']}")
            raise StopAndAsk(f"B3 {hz:g} Hz gate fail: {exc}") from exc
        finally:
            r.ticker = None
        rep_ = board_report()
        fg = rep_["follower_front_frame_gaps"]
        follower_ok = all(fg[b].get("n", 0) > 0 and fg[b]["max"] <= r.s.follower_stale_frames for b in fg)
        if rep_["lost_values"]:               # E: never read a truncated window as whole
            follower_ok = False
        lg = sorted(loop_gaps)
        out = {**rep_, "loop_gap_p50_s": lg[int(0.5 * (len(lg) - 1))] if lg else None,
               "loop_gap_p99_s": lg[int(0.99 * (len(lg) - 1))] if lg else None,
               "loop_gap_max_s": lg[-1] if lg else None, "sends": tk.n, "latency": lat,
               "gate": "PASS" if follower_ok else "FAIL"}
        res[f"{hz:g}"] = out
        r.recorder.event("b3", hz=hz, **out)
        bg = rep_["batches"]["gaps_s"]
        ro_ = rep_["readout_span_s"]
        r.say(f"B3 {hz:g} Hz: follower FRONT-frame gaps max "
              + " ".join(f"{b} {g.get('max')}" for b, g in fg.items())
              + f" (limit {r.s.follower_stale_frames}); receipt batches (5 ms join) gap p50 / p95 / max "
                f"{bg.get('p50')} / {bg.get('p95')} / {bg.get('max')} s (link_silence_s {r.s.link_silence_s:g}); "
                + (f"read-out span (backlog, perf_counter) p99 / max {ro_.get('p99')} / {ro_.get('max')} s"
                   if ro_.get("n") else f"read-out span: {ro_.get('note', 'none')}")
                + f" (post_h_first_batch_s {r.s.post_h_first_batch_s:g}); service-pass gaps p50 / p99 / max "
                f"{out['loop_gap_p50_s']} / {out['loop_gap_p99_s']} / {out['loop_gap_max_s']} s (loop-stall limit "
                f"{r.s.loop_stall_extra_s:g}); board Hz {({b: round(v, 1) for b, v in rep_['board_hz'].items()})}; "
                f"latency {lat}; gate {out['gate']}")
        if not follower_ok:
            r.stop_and_ask(f"B3 {hz:g} Hz: a follower went more than {r.s.follower_stale_frames} FRONT frames "
                           f"without a line, or sent none ({fg})"
                           + (f", or {rep_['lost_values']} values fell out of the series' window" if rep_["lost_values"]
                              else "") + " (D4)")


def b3_latency(r, tk, neutral: dict) -> dict:
    """All 12 joints step down by ``b3_step_edges`` and back: T send -> the first FRAME that shows a 3-edge move,
    per joint, read from every frame (taps). Reported as a RANGE of frame counts (T4-8; board time, ~51 ms per frame):
    the upper bound counts every frame received after the send (it includes the frames already in flight in the
    first read batch, up to one batch); the lower bound counts only frames received after the post-H-style window
    (``post_h_first_batch_s`` after the first line received after the send). Also as host receipt time (inflated by
    the batching). Nothing is gated on it (the upper bound least of all)."""
    step = r.s.b3_step_edges
    t_new = {}
    for n, v in neutral.items():
        c = fw_target(n, v, r.S.get(n))
        t_new[n] = t_from_counts(n, c - step if n.endswith("HL") else c + step, r.S.get(n))
    raw0 = {n: r.state.joints[n].raw for n in L.HIPS_KNEES if n in r.state.joints}
    first = {}
    with r.state.tapping(*raw0) as taps:
        tk.t_values = t_new
        t_send = time.monotonic()

        def moved():
            for n, frames in taps.items():
                if n in first:
                    continue
                for i, jr in enumerate(frames):
                    if jr.t > t_send and abs(jr.raw - raw0[n]) >= 3:
                        first[n] = (i, jr.t)
                        break
            return len(first) == len(raw0)

        r.wait(3.0, until=moved)
        frames_of = {n: list(fr) for n, fr in taps.items()}
    tk.t_values = dict(neutral)
    r.settle()
    ts = [jr.t for fr in frames_of.values() for jr in fr if jr.t > t_send]
    t1 = min(ts) if ts else None
    after = None if t1 is None else t1 + float(r.s.post_h_first_batch_s)
    hi, lo, hs = [], [], []
    for n, (i, tm) in first.items():
        post = [jr for jr in frames_of[n][: i + 1] if jr.t > t_send]
        hi.append(len(post))
        lo.append(sum(1 for jr in post if after is not None and jr.t > after))
        hs.append(tm - t_send)
    hi.sort()
    lo.sort()
    hs.sort()
    med = lambda v: v[len(v) // 2] if v else None  # noqa: E731
    return {"n": len(hi), "median_frames": [med(lo), med(hi)], "max_frames": [lo[-1] if lo else None,
                                                                             hi[-1] if hi else None],
            "frames_range_note": "[lower: after the first-batch window, upper: from the send]",
            "median_receipt_s": med(hs), "max_receipt_s": hs[-1] if hs else None}


# =========================================================================== B4 / D2 gate reader
def shadow_gate(r, seconds: float, *, label: str) -> dict:
    neutral_fw = {n: fw_target(n, v, r.S.get(n)) for n, v in (r.neutral_t or r.posture_t(r.sh.H_SETTLED)).items()}
    worst = {"angle_err": 0.0, "res": 0.0, "late_ticks": 0}
    r.reset_net()

    tk = NetTicker(r, send=False, h_target=float(r.sh.H_SETTLED), label=label)
    r.ticker = tk
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds:
            r.service()
            errs = r.tracking_errors(neutral_fw)
            if errs:
                worst["angle_err"] = max(worst["angle_err"], max(abs(e) for e in errs.values()))
            time.sleep(0.003)
    finally:
        r.ticker = None
    rate = tk.n / max(1e-6, time.monotonic() - t0)
    gate = {"max_neutral_error_edges": worst["angle_err"], "max_residual": tk.stats["max_res"],
            "residual_exits": tk.stats["exits"], "steps": tk.n, "rate_hz": rate,
            "angles_ok": worst["angle_err"] <= r.s.stop_band_edges,
            "residual_ok": tk.stats["exits"] == 0, "rate_ok": rate >= 0.95 * r.s.net_hz,
            "obs_age_s": tk.age_stats(tk.ages)}
    gate["pass"] = gate["angles_ok"] and gate["residual_ok"] and gate["rate_ok"]
    return gate


def b4(r, args=()) -> None:
    """Shadow run, 5 min: the joints sit at Neutral, nothing is sent from the net."""
    _no_args("b4", args)
    _require_stage(r, "table")
    gate = shadow_gate(r, r.s.b4_seconds, label="b4_shadow")
    r.session.results["b4"] = gate
    r.recorder.event("b4", **gate)
    r.say(f"B4 gate {'PASS' if gate['pass'] else 'FAIL'}: {gate}")
    if not gate["pass"]:
        r.stop_and_ask(f"B4 gate failed: {gate}")


# =========================================================================== settled-row gate (B5, D3)
def settled_gate(r, tk: NetTicker, *, label: str, window_s: float = 1.0) -> dict:
    """PLAN B5 / D3 settled rows: wait for every joint EN 0 and PWM < 20, then read ``window_s`` more of net rows.
    Pass: settled, every hip / knee within 20 edges of its target, and NO row of the window (nor any row since
    ``tk.window_reset``) with a hip / knee residual past the deadband, either sign. No net row at all fails."""
    ok = r.settle()
    r.wait(window_s)
    errs = r.tracking_errors()
    worst = max((abs(e) for e in errs.values()), default=None)
    gate = {"label": label, "settled": ok, "max_error_edges": worst, "errors": {k: round(v, 1) for k, v in errs.items()},
            "rows": tk.win["rows"], "max_residual": tk.win["max_res"], "residual_exits": tk.win["exits"],
            "obs_age_s": tk.age_stats(tk.win_ages)}
    gate["pass"] = bool(ok and worst is not None and worst <= 20.0 and tk.win["rows"] > 0 and tk.win["exits"] == 0)
    r.recorder.event("settled_gate", **gate)
    tk.window_reset()
    return gate


def ramp_watch(r, tk: NetTicker, h_to: float, *, label: str) -> dict:
    """Run the net toward ``h_to`` until the limiter reaches it; log lag, hip spread and residual exits."""
    tk.h_target = float(h_to)
    tk.window_reset()
    hips0 = {h: r.counts_from_raw(h) for h in L.HIPS}
    lag, spread, exits = 0.0, 0.0, 0
    n0 = tk.stats["exits"]
    while abs(float(r.limiter.state[0]) - h_to) > 1e-9:
        r.service()
        errs = r.tracking_errors()
        if errs:
            lag = max(lag, max(abs(e) for e in errs.values()))
        prog = [abs((r.counts_from_raw(h) or 0) - (hips0[h] or 0)) for h in L.HIPS]
        spread = max(spread, max(prog) - min(prog))
        time.sleep(0.003)
    exits = tk.stats["exits"] - n0
    ages = list(tk.win_ages)
    tk.window_reset()          # the settled gate that follows reads only its own rows
    out = {"label": label, "h_to": h_to, "max_lag_edges": lag, "hip_spread_edges": spread, "residual_exits": exits,
           "obs_age_s": tk.age_stats(ages)}
    r.recorder.event("ramp", **out)
    return out


# =========================================================================== B5
def b5(r, args=()) -> None:
    """Closed loop unloaded: 2 min at zero height, then 0.9134 -> 0.80 -> 0.9134 m, three times. ``complete`` and
    ``ramp_residual_exits`` are written as it goes (D3 asks if B5 is incomplete or had exits)."""
    _no_args("b5", args)
    _require_stage(r, "table")
    hs, lo = float(r.sh.H_SETTLED), float(r.s.b5_low_m)
    res = {"ramps": [], "gates": [], "complete": False, "ramp_residual_exits": 0}
    r.refuse_knee_with_hip_out(L.KNEES, what="b5")
    r.session.results["b5"] = res
    if not r.link.armed:
        r.arm(why="B5")
    r.reset_net(hs)
    r.bridge.reset_limit(r.state.positions(r.S)[0])
    tk = NetTicker(r, send=True, h_target=hs, label="b5")
    r.ticker = tk
    try:
        r.wait(r.s.b5_hold_s)
        g = settled_gate(r, tk, label="b5_hold")          # its residual window covers the whole 2-minute hold
        res["gates"].append(g)
        if not g["pass"]:
            r.stop_and_ask(f"B5 settled tracking failure (D4): {g}")
        first_low = True
        for cyc in range(int(r.s.b5_cycles)):
            for h_to in (lo, hs):
                res["ramps"].append(ramp_watch(r, tk, h_to, label=f"b5_c{cyc}_{h_to:g}"))
                res["ramp_residual_exits"] = sum(x["residual_exits"] for x in res["ramps"])
                r.session.save()
                r.wait(r.s.b5_dwell_s)
                g = settled_gate(r, tk, label=f"b5_c{cyc}_{h_to:g}")   # the dwell's rows included
                res["gates"].append(g)
                if not g["pass"]:
                    r.stop_and_ask(f"B5 settled tracking failure (D4): {g}")
                if h_to == lo and first_low:
                    first_low = False
                    b5_inclinometer(r, res)
                    r.arm(why="B5 after the inclinometer check")
                    r.bridge.reset_limit(r.state.positions(r.S)[0])
                    tk = NetTicker(r, send=True, h_target=lo, label="b5")
                    r.limiter.reset(None, lo)
                    r.ticker = tk
                    r.wait(0.5)
                    tk.window_reset()
                r.session.save()
    finally:
        r.ticker = None
    exits = sum(x["residual_exits"] for x in res["ramps"])
    res["ramp_residual_exits"] = exits
    res["complete"] = True
    res["max_hip_spread_edges"] = max((x["hip_spread_edges"] for x in res["ramps"]), default=None)
    res["obs_age_s"] = {"ramps": [x.get("obs_age_s") for x in res["ramps"]],
                        "settled": [g.get("obs_age_s") for g in res["gates"]]}
    r.say(f"B5 done: ramp residual exits {exits}; max unloaded hip spread {res['max_hip_spread_edges']} edges "
          f"(leg-spread trigger now {r.s.leg_spread_edges:g}: set it from this, AUDIT 20)")
    if exits:
        r.say("  STOP AND ASK before D3: a ramp row left the deadband (PLAN B5)")


B5_KNEES = ("MLKL", "MRKL")                  # one LEFT and one RIGHT knee (PLAN B5)


def b5_inclinometer(r, res: dict) -> None:
    """Timing F7: a knee may sit up to 19 edges (about 2.4 deg) off its target with no correction, so each reading
    is compared with the interior angle at THAT knee's measured c at the H (+-``b5_knee_meas_tol_deg``, the phone),
    and with the posture map's angle at +-``b5_knee_abs_tol_deg`` (the sign catch)."""
    r.tool_h("B5 inclinometer check (H before hands near a leg)")
    if not r.wait_post_h():                 # C3: hands near a leg only after a clean watch
        r.stop_and_ask(f"after the B5 H a joint kept driving or was not verified ({r.post_h_result}): hands off, "
                       "power cut at hand")
    meas, _ = r.state.positions(r.S)
    want = {}
    for k in B5_KNEES:
        if k not in meas:
            r.stop_and_ask(f"B5: {k} has no position at the H")
        want[k] = float(r.kin.dims.hw_knee_interior_deg(float(meas[k])))
    exp = r.s.b5_knee_expect_deg[1]
    r.say("H sent. Measure the ML (left) and MR (right) knees with the phone inclinometer (interior angle: about "
          f"{r.s.b5_knee_expect_deg[0]:g} deg at 0.9134 m -> {exp:g} deg at 0.80 m; from telemetry now "
          + ", ".join(f"{k} {v:.1f}" for k, v in want.items()) + " deg).")
    left = r.prompt("ML (LEFT) knee interior angle (deg)?", kind="float")
    right = r.prompt("MR (RIGHT) knee interior angle (deg)?", kind="float")
    read = dict(zip(B5_KNEES, (left, right)))
    dev = {k: round(read[k] - want[k], 2) for k in B5_KNEES}
    res["inclinometer"] = {"left": left, "right": right, "expect": exp, "expected_at_measured": want,
                           "deviation": dev}
    off_meas = {k: d for k, d in dev.items() if abs(d) > r.s.b5_knee_meas_tol_deg}
    off_abs = {k: read[k] for k in B5_KNEES if abs(read[k] - exp) > r.s.b5_knee_abs_tol_deg}
    if off_meas or off_abs:
        r.stop_and_ask(f"B5 knees: read {read} deg; from telemetry {want} (tolerance {r.s.b5_knee_meas_tol_deg:g}); "
                       f"posture map {exp:g} (tolerance {r.s.b5_knee_abs_tol_deg:g}): a knee direction or SIDE sign "
                       "may be wrong")


# =========================================================================== C1
def c1(r, args) -> None:
    """Rod force and self-lock on one leg: T to the stand posture, four timed hip jogs, then the loaded T step."""
    if len(args) != 1 or args[0].upper() not in L.LEGS:
        raise BadArgs("c1 <LEG> (FL FR ML MR RL RR)")
    _require_stage(r, "table")
    leg = args[0].upper()
    hip, knee = f"{leg}HL", f"{leg}KL"
    res = {"pushes": []}
    # S3-9 / R4-2: a re-run replaces that leg's earlier result only once it has its own valid PWM-128 push (the push
    # D3's force gate reads) or completes; until then the old pushes stay. HOST_REVIEW_5 A1: every run of every leg
    # is kept in session.json ("c1_runs"), and a PWM tried on a leg without a valid push stays marked
    # ("c1_tried_unverified") until a valid push at that PWM on that leg, whichever run it is in
    old = _results(r, "c1").get(leg)
    t = dict(r.neutral_t or r.posture_t(r.sh.H_SETTLED))
    t[hip] = t_from_counts(hip, r.s.c1_hip_counts, None)
    t[knee] = t_from_counts(knee, r.s.c1_knee_c, r.S[knee])
    r.say(f"C1 {leg}: setting hip {r.s.c1_hip_counts:g} / knee {r.s.c1_knee_c:g} by T.")
    r.hold_mode(1.0, t, label="c1_pose")
    tk = HoldTicker(r, t, label="c1_pose")
    r.ticker = tk
    try:
        if not r.settle():
            r.stop_and_ask("C1 posture did not settle")
    finally:
        r.ticker = None
    r.tool_h("C1 posture set (self-lock holds)")
    if not r.wait_post_h():                    # S3-6 (C3): hands near the leg only after a clean watch
        r.stop_and_ask(f"after the C1 posture H a joint kept driving or was not verified ({r.post_h_result}): hands "
                       "off, power cut at hand")
    def adopt():
        _results(r, "c1")[leg] = res
    if old is None:
        adopt()
    # HOST_REVIEW_6 C (S6-4): c1_runs keeps every run without its frame samples or the replaced result (the samples
    # stay once, in the adopted result and its "replaced" chain; every frame is in the recorder's raw log), so
    # session.json -- saved on the runner thread at every C1 push and D3 step -- stays small
    runs = r.session.results.setdefault("c1_runs", {}).setdefault(leg, [])
    run_i = len(runs)
    runs.append(_c1_lean(res))

    def save():
        runs[run_i] = _c1_lean(res)
        r.session.save()
    r.say("Shim the scale to meet the foot, two plastic sheets under the foot. First press the scale by hand with a "
          "load rising over 2 s: does the display follow live or settle and lock?")
    res["scale_behaviour"] = r.prompt("Scale display: 'live' or 'locks'?", choices={"live", "locks"})
    res["scale_before_kg"] = r.prompt("Scale reading before the first push (kg)?", kind="float")
    r.monitor.prestall_exempt = {hip}
    try:
        for pwm in r.s.c1_pwms:
            for attempt in range(1, int(r.s.c1_max_tries) + 1):
                before = res["pushes"][-1]["scale_kg"] if res["pushes"] else res["scale_before_kg"]
                push = c1_push(r, hip, knee, int(pwm), attempt, scale_before=before)
                res["pushes"].append(push)
                c1_mark_try(r, leg, int(pwm), valid=bool(push["valid"]))
                if old is not None and push["valid"] and int(pwm) == 128 and _results(r, "c1").get(leg) is old:
                    res["replaced"] = dict(old)
                    adopt()
                save()
                if push["flex_or_lift"]:
                    r.stop_and_ask(f"C1 {leg}: mount flex beyond the passive test, or the body lifting")
                if push["valid"]:
                    break
            else:
                r.stop_and_ask(f"C1 {leg}: PWM {pwm} push never stood still over its last {r.s.c1_still_frames} "
                               f"driven frames in {r.s.c1_max_tries} tries")
    finally:
        r.monitor.prestall_exempt = set()
        runs[run_i] = _c1_lean(res)            # the menu's own save after a stop writes the run as it stands
    res["breakaway"] = c1_loaded_step(r, hip)
    if _results(r, "c1").get(leg) is not res:  # complete without a PWM-128 push in c1_pwms: replace now
        if old is not None:
            res["replaced"] = dict(old)
        adopt()
    save()
    r.say(f"C1 {leg} done: {res['breakaway']}. Repeat on a second leg ('c1 <LEG>').")


def c1_push(r, hip: str, knee: str, pwm: int, attempt: int, scale_before: float | None = None) -> dict:
    r.say(f"Push PWM {pwm} (try {attempt}): ~{r.s.c1_push_s:g} s +PWM hip jog, then H. Keep a hand on the power cut; "
          "cut it if a push runs past 2 s.")
    if not r.wait_post_h():
        r.stop_and_ask(f"the last H was not clean ({r.post_h_result}): no next push until checked")
    r.require(f"Hand on the power cut, ready for the PWM {pwm} push?", why="operator not ready for a C1 push")
    leg = hip[:2]
    had = pwm in r.session.results.get("c1_tried_unverified", {}).get(leg, [])
    try:
        c1_mark_durable(r, leg, pwm)
        r._arm_link("C1 push")
    except BaseException:
        if not had:                          # round 7 review: this push was never sent: take back its own mark
            c1_mark_try(r, leg, pwm, valid=True)
            r.session.save()
        raise
    r.monitor.armed = True
    with r.state.tapping(hip) as taps:          # every frame (HOST_REVIEW_3 B3): a read batch holds 3-8 of them
        r.jog_active = hip
        r.link.send_jog(hip, pwm)
        try:
            r.wait(r.s.c1_push_s, poll_s=0.002)
        finally:
            r.tool_h(f"C1 push PWM {pwm} done", jogged=[hip])
        t_h = time.monotonic()
        clean = r.wait_post_h()                # the push's last frames arrive with the batches after the H
    samples = [(jr.t, jr.raw, jr.pwm, jr.current, jr.en) for jr in taps[hip]]
    # S5: applied = any frame with EN 1 and |PWM| >= 0.9 x the command; still = the push's last N driven frames
    driven = [s for s in samples if s[4] == 1]
    applied = any(abs(s[2]) >= 0.9 * pwm for s in driven)
    last = driven[-int(r.s.c1_still_frames):]
    span = (max(s[1] for s in last) - min(s[1] for s in last)) if len(last) >= int(r.s.c1_still_frames) else None
    valid = applied and span is not None and span < r.s.c1_still_edges
    if not clean:
        r.stop_and_ask(f"{hip} kept driving after the push's H ({r.post_h_result}): CUT POWER, check")
    cur_before_h = [s[3] for s in driven[-3:]]
    pre_stall_logged = [str(x) for x in r.monitor.logged if hip in x.detail]
    r.monitor.logged.clear()
    back0 = {n: r.state.joints[n].raw for n in (hip, knee) if n in r.state.joints}
    scale = r.prompt("Settled scale reading after H (kg)?", kind="float")
    r.wait(max(0.0, r.s.c1_backdrive_s - (time.monotonic() - t_h)))
    back = {n: r.state.joints[n].raw - v for n, v in back0.items() if n in r.state.joints}
    flex = r.confirm("Hip mount flexing more than in the passive-stand test, or the body lifting off the table?")
    push = {"pwm": pwm, "attempt": attempt, "valid": valid, "applied": applied, "still_span_edges": span,
            "scale_before_kg": scale_before, "scale_kg": scale,
            "current_last_frames": cur_before_h, "backdrive_edges": back, "pre_stall_logged": pre_stall_logged,
            "flex_or_lift": flex, "samples": samples}
    r.recorder.event("c1_push", **{k: v for k, v in push.items() if k != "samples"})
    why = "valid" if valid else ("NOT APPLIED (telemetry never showed the jog) -> repeat" if not applied
                                 else f"NOT still over its last {r.s.c1_still_frames} driven frames -> repeat")
    r.say(f"  PWM {pwm}: {why}; scale {scale:g} kg; back-drive {back}")
    return push


def d3_plan(r) -> dict:
    """D3's step heights: each step's knee travel at least B2's reliable knee step (about 83 edges in all)."""
    hs, lo = float(r.sh.H_SETTLED), float(r.s.b5_low_m)
    summ = r.session.results.get("b2_summary", {})
    step = summ.get("reliable_knee_step_edges")
    while step is None or not step > 0:
        step = r.prompt("B2's reliable knee step (edges, > 0)?", kind="float")
        summ["reliable_knee_step_edges"] = step
        r.session.results["b2_summary"] = summ
    t_hi, t_lo = r.posture_t(hs), r.posture_t(lo)
    k_travel = min(abs(fw_target(k, t_lo[k], r.S[k]) - fw_target(k, t_hi[k], r.S[k])) for k in L.KNEES)
    if step > k_travel:
        return {"ok": False, "reliable_knee_step": step, "knee_range_edges": k_travel}
    n_steps = max(1, int(k_travel // step))
    while True:
        heights = _heights_by_knee_c(r, hs, lo, n_steps)
        cs = [min(fw_target(k, r.posture_t(h)[k], r.S[k]) for k in L.KNEES) for h in [hs] + heights]
        knee_steps = [abs(b - a) for a, b in zip(cs, cs[1:])]
        if n_steps == 1 or min(knee_steps) >= step:
            break
        n_steps -= 1
    hip_step = abs(fw_target(L.HIPS[0], r.posture_t(heights[0])[L.HIPS[0]]) - fw_target(L.HIPS[0], t_hi[L.HIPS[0]]))
    return {"ok": True, "reliable_knee_step": step, "knee_range_edges": k_travel, "down": heights,
            "hip_step_edges": hip_step}


def _heights_by_knee_c(r, hs: float, lo: float, n: int) -> list:
    """Heights whose knee c (FLKL's posture-map c_sim; every knee has the same c_sim) is evenly spaced (R8)."""
    def c_at(h):
        return r.bridge.desired_counts(r._posture_action(h))["FLKL"]
    c0, c1 = c_at(hs), c_at(lo)
    out = []
    for i in range(1, n + 1):
        want = c0 + (c1 - c0) * i / n
        a, b = lo, hs                                  # c falls monotonically as h falls (knee toward curl)
        for _ in range(30):
            r.service()                                # keep the loop alive (an armed D2 ends armed)
            m = 0.5 * (a + b)
            if (c_at(m) - want) * (c1 - c0) > 0:       # past the wanted c: move toward hs
                a = m
            else:
                b = m
        out.append(0.5 * (a + b))
    out[-1] = lo
    return out


def c1_loaded_step(r, hip: str) -> dict:
    plan = d3_plan(r)
    if not plan["ok"]:
        r.stop_and_ask(f"D3 cannot size a knee step: {plan} (decision D4)")
    step = plan["hip_step_edges"]
    x0 = r.counts_from_raw(hip)
    jr = r.state.joints.get(hip)
    if x0 is None or jr is None:
        r.stop_and_ask(f"{hip} has no position for the loaded step")
    target = max(0.0, x0 - step)
    r.say(f"Loaded T step: {hip} toward retract by D3's step ({step} edges: {x0:.0f} -> {target:.0f}), sent raw "
          "past the per-step limit, with the load still on the scale.")
    r.require("Send the loaded T step now?", why="operator stopped before the loaded T step")
    r._arm_link("C1 loaded step")
    r.monitor.armed = True
    r.monitor.clear_targets()
    r.service()
    raw0 = r.state.joints[hip].raw             # read after the prompt: back-drive during it is not a breakaway
    out = {"step_edges": step, "from": x0, "to": target, "broke_away": False, "pwm_at_breakaway": None}
    try:
        r.send_t({hip: t_from_counts(hip, target)}, label="c1_loaded_step")

        def broke():
            j = r.state.joints.get(hip)
            if j is not None and j.raw - raw0 >= 3:       # retract counts up
                out["broke_away"] = True
                out["pwm_at_breakaway"] = j.pwm
                return True
            return False
        r.wait(3.0, until=broke)
        r.settle(timeout=2.0, names=[hip])
        out["final_counts"] = r.counts_from_raw(hip)
    except Abort as exc:
        out["abort"] = str(exc)
    finally:
        if r.link.armed:
            r.tool_h("C1 loaded step done")
        clean = r.wait_post_h()
    r.recorder.event("c1_loaded_step", **out)
    if not clean:                            # C3: the next prompt puts hands near the leg
        r.stop_and_ask(f"{hip} kept driving after the loaded step's H ({r.post_h_result}): CUT POWER, check")
    if not out["broke_away"]:
        r.stop_and_ask(f"C1 loaded T step on {hip} did not break away: {out} (stop and ask before D)")
    return out


# =========================================================================== D1
def d1(r, args=()) -> None:
    """Stand up from the lift table: lower it until the legs carry the body, the table ~3 cm under the belly."""
    _no_args("d1", args)
    _require_stage(r, "floor")
    r.proc_pass.clear()
    r.require("Lift table no more than ~28 in across the legs, and it goes down to ~23 in?",
              why="lift table width / lowest height (PLAN D1)")
    if not r.homed:
        raise Refused("not homed in this session (home with the belly on the table at 34 in)")
    neutral = r.posture_t(r.sh.H_SETTLED)
    r.refuse_floor_move(neutral, what="d1")          # S4 / R1: never a raw step under the body
    if not r.link.armed:
        r.arm(why="D1")
    tk = HoldTicker(r, neutral, label="d1_hold")
    r.ticker = tk
    try:
        if not r.settle():
            r.stop_and_ask("D1: Neutral not settled before lowering")
        far = {k: round(e, 1) for k, e in r.tracking_errors().items() if abs(e) > r.s.stop_band_edges}
        if far:
            r.stop_and_ask(f"D1: joints outside the stop band before the snapshot: {far}")
        snap = {n: r.state.joints[n].raw for n in L.HIPS_KNEES}
        r.session.results["d1_snapshot"] = snap
        r.recorder.event("d1_snapshot", raw=snap)
        r.say("Hall counts snapshot taken. Lower the table until the legs carry the body and the table sits about "
              "3 cm under the belly (as in the passive-stand test). The joints hold Neutral; nothing moves.")
        r.require("Table lowered, legs carrying the body, table ~3 cm under the belly?", why="D1 table not lowered")
        gate = d1_gate(r, snap)
    finally:
        r.ticker = None
    flex = r.confirm("Hip mounts flexing more than in the passive-stand test?")
    gate["mount_flex"] = flex
    gate["pass"] = gate["pass"] and not flex
    r.session.results["d1"] = gate
    r.recorder.event("d1", **gate)
    r.say(f"D1 gate {'PASS' if gate['pass'] else 'FAIL'}: {gate}")
    if not gate["pass"]:
        r.stop_and_ask(f"D1 gate failed: {gate}")
    r.proc_pass["d1"] = {"snapshot": snap}


def d1_gate(r, snap: dict) -> dict:
    settled = r.settle()
    errs = r.tracking_errors()
    sag = {n: r.state.joints[n].raw - v for n, v in snap.items() if n in r.state.joints}
    en = {n: r.state.joints[n].en for n in L.HIPS_KNEES if n in r.state.joints}
    band = r.session.results.get("b2_summary", {}).get("stop_band_edges") or r.s.stop_band_edges
    gate = {"settled": settled, "stop_band_edges": band,
            "max_target_error": max((abs(e) for e in errs.values()), default=None),
            "max_sag_edges": max((abs(v) for v in sag.values()), default=None), "sag": sag,
            "en_all_zero": all(v == 0 for v in en.values())}
    gate["pass"] = bool(settled and gate["max_target_error"] is not None and gate["max_target_error"] <= band
                        and gate["max_sag_edges"] is not None and gate["max_sag_edges"] <= r.s.d1_sag_edges
                        and gate["en_all_zero"])
    return gate


# =========================================================================== D2
def d2(r, args=()) -> None:
    """Five minutes in shadow, then ten in run mode at zero height, floor triggers armed. Needs D1 passed in THIS
    process since the last re-home / floor H (raw counts reset with FRONT; a file from another run proves nothing)."""
    _no_args("d2", args)
    _require_stage(r, "floor")
    if "d1" not in r.proc_pass:
        raise Refused("D2 needs D1's gate passed in this runner process (since the last re-home or floor H)")
    snap = r.proc_pass["d1"]["snapshot"]
    if not r.link.armed:
        r.arm(why="D2")
    shadow = shadow_gate(r, r.s.d2_shadow_s, label="d2_shadow")
    r.say(f"D2 shadow: {shadow}")
    if not shadow["pass"]:
        r.stop_and_ask(f"D2 shadow gate failed: {shadow}")
    r.reset_net()
    r.bridge.reset_limit(r.state.positions(r.S)[0])
    tk = r.run_mode(r.s.d2_run_s, send=True, label="d2_run")
    end = d1_gate(r, snap)
    rate = tk.n / max(1e-6, r.s.d2_run_s)
    gate = {"shadow": shadow, "run_max_residual": tk.stats["max_res"], "run_exits": tk.stats["exits"],
            "run_rate_hz": rate, "run_rate_ok": rate >= 0.95 * r.s.net_hz, "d1_gate_at_end": end,
            "run_obs_age_s": tk.age_stats(tk.ages)}
    gate["pass"] = shadow["pass"] and tk.stats["exits"] == 0 and end["pass"] and gate["run_rate_ok"]
    r.session.results["d2"] = gate
    r.recorder.event("d2", **gate)
    r.say(f"D2 gate {'PASS' if gate['pass'] else 'FAIL'}: {gate}")
    if not gate["pass"]:
        r.stop_and_ask(f"D2 gate failed: {gate}")
    r.proc_pass["d2"] = True


# =========================================================================== D3
def _c1_lean(res: dict) -> dict:
    """A C1 run for ``c1_runs``: no frame samples, no replaced result (HOST_REVIEW_6 C, S6-4)."""
    out = {k: v for k, v in res.items() if k not in ("replaced", "pushes")}
    out["pushes"] = [{k: v for k, v in p.items() if k != "samples"} for p in res.get("pushes", [])]
    return out


def c1_mark_try(r, leg: str, pwm: int, valid: bool) -> None:
    """HOST_REVIEW_5 A1: a push at ``pwm`` on ``leg`` that is not (yet) valid marks the leg, and the mark sticks
    across runs and both adopt paths until a valid push at that PWM on that leg."""
    marks = r.session.results.setdefault("c1_tried_unverified", {})
    have = set(marks.get(leg, []))
    have.discard(pwm) if valid else have.add(pwm)
    if have:
        marks[leg] = sorted(have)
    else:
        marks.pop(leg, None)


#: HOST_REVIEW_6 A: how long c1_push waits (servicing the link, still disarmed) for the mark to reach session.json
C1_MARK_FLUSH_S = 2.0


def c1_mark_durable(r, leg: str, pwm: int) -> None:
    """HOST_REVIEW_6 A: mark ``pwm`` on ``leg`` tried-unverified and wait until session.json holds it, before the
    link is armed: a hard kill or power loss after the jog then never loses the mark (the write is fsynced and its
    rename written through: :func:`config.replace_durably`). The wait runs disarmed and services the link (no loop
    stall while armed). A failed write (``write_error``, e.g. a file held by antivirus) is retried within the same
    :data:`C1_MARK_FLUSH_S`; a write still pending or failing at its end stops the push with nothing of it sent (the
    caller takes the mark back). A session with no file (``path`` None: unit tests only; ``stand_runner.py`` and A3
    always load one) has nothing to wait for."""
    c1_mark_try(r, leg, pwm, valid=False)  # A1: a jog sent but never recorded (dirty watch, Hold) still counts
    r.session.save()
    if not getattr(r.session, "path", None):
        return
    deadline = time.monotonic() + C1_MARK_FLUSH_S
    tries = 1
    while True:
        landed = r.wait(max(0.0, deadline - time.monotonic()), until=lambda: r.session.flush(timeout=0),
                        poll_s=0.002)
        werr = getattr(r.session, "write_error", None)
        if landed and not werr:
            return
        if not landed or time.monotonic() + 0.15 >= deadline:     # room for the retry's write to land
            break
        r.wait(0.05)                           # a failed write: try again while the budget lasts
        r.session.save()
        tries += 1
    r.recorder.event("c1_mark_not_saved", leg=leg, pwm=pwm, landed=landed, error=werr, tries=tries)
    why = ("still writing" if not landed else "write failed") + (f", last error {werr}" if werr else "")
    raise StopAndAsk(f"C1 push PWM {pwm} on {leg} not sent: its tried-unverified mark did not reach the session "
                     f"file in {C1_MARK_FLUSH_S:g} s ({why}; {tries} tries). Fix the disk or file (antivirus, "
                     f"indexer, full disk), then re-run 'c1 {leg}'")


def c1_force_at(r, pwm: int) -> float | None:
    """The largest settled scale reading (kg, as read: PLAN's "about 26 kg on the scale") of a valid push at
    ``pwm`` on any C1 leg's adopted result; None when there is none.

    HOST_REVIEW_5 A1: None too while any leg holds a jog at ``pwm`` with no valid push at that PWM since (sent and
    never recorded, or recorded invalid, in any run of that leg): the gate stays shut until that leg is measured.
    HOST_REVIEW_6 C (S6-5): and None when the recorded pushes say so without the mark: a leg whose latest try at
    ``pwm`` over its ``c1_runs`` is not valid, or an adopted result with tries at ``pwm`` and no valid one."""
    if any(pwm in v for v in r.session.results.get("c1_tried_unverified", {}).values()):
        return None
    # HOST_REVIEW_6 C (S6-5): the evidence itself, not only the mark (a session.json written before round 6 has no
    # mark): a leg whose latest try at ``pwm``, over its runs in order, is not valid shuts the gate too
    for leg, runs in r.session.results.get("c1_runs", {}).items():
        tries = [p for run in runs for p in run.get("pushes", []) if p.get("pwm") == pwm]
        if tries and not tries[-1].get("valid"):
            return None
    best = None
    for leg, res in r.session.results.get("c1", {}).items():
        adopted = [p for p in res.get("pushes", []) if p.get("pwm") == pwm]
        if adopted and not any(p.get("valid") for p in adopted):     # e.g. a pre-round-6 first run never valid
            return None
        # a session file written before round 6 keeps an unfinished re-run under "rerun": its tries count too
        tried = [p for p in (res.get("rerun") or {}).get("pushes", []) if p.get("pwm") == pwm]
        if tried and not any(p.get("valid") for p in tried):
            return None
        for p in res.get("pushes", []):
            if p.get("pwm") == pwm and p.get("valid"):
                best = p["scale_kg"] if best is None else max(best, p["scale_kg"])
    return best


def d3(r, args=()) -> None:
    """Height steps under load, 0.9134 -> 0.80 m and back, each knee step >= B2's reliable step."""
    _no_args("d3", args)
    _require_stage(r, "floor")
    r.refuse_floor_move(r.posture_t(r.sh.H_SETTLED), what="d3")      # D3 starts at 0.9134 m: legs must be there
    if not r.proc_pass.get("d2"):
        raise Refused("D3 needs D2's gate passed in this runner process (since the last re-home or floor H)")
    b5 = r.session.results.get("b5", {})
    if not b5.get("complete"):
        r.require("B5 did not complete (or never ran) in this session file (PLAN: B5 before D). Has Nick decided "
                  "to go on?", why="B5 incomplete")
    if b5.get("ramp_residual_exits"):
        r.require(f"B5 had {b5['ramp_residual_exits']} ramp-row residual exits (PLAN: stop and ask before D3). "
                  "Has Nick decided to go on?", why="B5 ramp-row residual exits")
    f128 = c1_force_at(r, 128)
    if f128 is None or f128 >= r.s.d3_upstep_force_kg:     # checked before any step moves the robot
        raise Refused(f"C1's foot force at PWM 128 is {f128} kg on the scale (none, or >= "
                      f"{r.s.d3_upstep_force_kg:g} kg: the legs can lift): stop and ask before the up-steps")
    plan = d3_plan(r)
    r.session.results["d3_plan"] = plan
    if not plan["ok"]:
        r.stop_and_ask(f"D3: B2's reliable knee step {plan['reliable_knee_step']} exceeds the "
                       f"{plan['knee_range_edges']} knee edges available (decision D4)")
    hs = float(r.sh.H_SETTLED)
    downs = plan["down"]
    seq = [(h, "down") for h in downs] + [(h, "up") for h in list(reversed(downs[:-1])) + [hs]]
    r.say(f"D3 plan: {[(round(h, 4), d) for h, d in seq]}")
    res = r.session.results.setdefault("d3", {"steps": []})
    if not r.link.armed:
        r.arm(why="D3")
    r.reset_net(hs)
    r.bridge.reset_limit(r.state.positions(r.S)[0])
    tk = NetTicker(r, send=True, h_target=hs, label="d3")
    r.ticker = tk
    try:
        for h_to, kind in seq:
            r.require("Mount look: hip mounts no more flexed than in the passive test (and no permanent set)?",
                      why="hip mount flex before a D3 step")
            ramp = ramp_watch(r, tk, h_to, label=f"d3_{kind}_{h_to:.4f}")
            g = settled_gate(r, tk, label=f"d3_{kind}_{h_to:.4f}")
            res["steps"].append({"h": h_to, "kind": kind, "ramp": ramp, "gate": g})
            r.session.save()
            if not g["pass"]:
                r.stop_and_ask(f"D3 step gate failed at {h_to:.4f} m: {g}")
            if kind == "down":
                r.require("Belly settled onto the table? Lower the table until the legs carry the body again "
                          "(~3 cm under the belly). Done?", why="D3 table after a down-step")
            else:
                r.require("Raise the table back to ~3 cm under the belly. Done?", why="D3 table after an up-step")
    finally:
        r.ticker = None
    r.say("D3 done.")


STEPS = {"b2": b2, "b3": b3, "b4": b4, "b5": b5, "c1": c1, "d1": d1, "d2": d2, "d3": d3}
