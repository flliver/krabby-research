"""The runner: one process owns the port from homing to exit (PLAN A1, AUDIT 7).

Everything runs inside :meth:`Runner.service`, called every few ms by every wait, prompt and mode:
  RX lines -> the parser -> the monitor's line rules; the periodic rules; the operator console (an H key sends H
  at once, anywhere); the active mode's ticker (shadow / hold / run at the net rate).
Any trigger, any operator H and any stop-and-ask send H and disarm. While disarmed no T, jog or C goes out (the
:class:`~snr.link.Link` refuses it) until the operator re-arms; on the floor re-arming also needs the operator's
word that the table carries the body. An abort keeps the runner connected (a restart resets FRONT and costs a
re-home with the table at 34 in).

Start sequence (PLAN A1): connect; SENS from all three boards; version check; operator confirms the feet clear the
floor at Neutral; C SEEK; CAL ROBOT DONE and SENS E on all 12; homes recovered; operator confirms again; Neutral
(the posture map at 0.9134 m through the bridge); each knee stroke cross-checked; then the menu.
"""
from __future__ import annotations

import math
import time

from . import layout as L
from .bridge import Bridge, BridgeAbort, counts_from_pos, counts_from_t, fw_target
from .console import Console
from .kin import HIP_FULL_COUNTS, Kin
from .link import Disarmed, Link
from .monitor import Monitor, Trigger
from .obs import ImuSample, JointState, ObsBuilder, Pins
from .telemetry import GapHist, post_h_drain_cap_s


#: torch's own intra-op thread count before the first Runner pinned it (the unit tests restore it after each test)
TORCH_THREADS_BEFORE: int | None = None


def torch_threads(torch) -> dict:
    """One intra-op thread for the net (see Runner.__init__; a plain forward uses no inter-op pool). Returns what
    is in force."""
    global TORCH_THREADS_BEFORE
    if TORCH_THREADS_BEFORE is None:
        TORCH_THREADS_BEFORE = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    return {"intra": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}


class Abort(Exception):
    """H was sent by the monitor; the current step unwinds to the menu."""

    def __init__(self, triggers):
        self.triggers = list(triggers)
        super().__init__("; ".join(str(t) for t in self.triggers))


class OperatorHold(Abort):
    pass


class StopAndAsk(Exception):
    """A gate or check failed: H was sent; the operator (and Nick) decide before anything else runs."""


class Refused(StopAndAsk):
    """A step's precondition refused it before anything was sent: no H (nothing changed)."""


class BadArgs(ValueError):
    """A malformed menu command: nothing was sent."""


class Quit(Exception):
    pass


# --------------------------------------------------------------------------- mode tickers
class NetTicker:
    """shadow (send=False) or run (send=True): the net at the runner's rate, toward ``h_target``."""

    def __init__(self, runner, *, send: bool, h_target: float, label: str):
        self.r, self.send, self.h_target, self.label = runner, send, float(h_target), label
        self.period = runner.period
        self.next_t = time.monotonic()
        self.last_out = None
        self.n = 0
        self.stats = {"max_res": 0.0, "exits": 0, "rows": 0}
        self.ages: list = []                 # T4-7: the observation's age per step (s), the whole run (capped)
        self.window_reset()

    def window_reset(self) -> None:
        """Start a fresh window of rows (the settled gates read the rows since the last reset)."""
        self.win = {"max_res": 0.0, "exits": 0, "rows": 0}
        self.win_ages: list = []

    def tick(self, now: float) -> None:
        age = self.r.obs_age(time.monotonic())
        self.last_out = self.r.net_step(self.h_target, send=self.send, label=self.label)
        self.n += 1
        if age is not None:
            if len(self.ages) < 200000:
                self.ages.append(age)
            if len(self.win_ages) < 200000:
                self.win_ages.append(age)
        res = self.last_out["max_res"]
        for d in (self.stats, self.win):
            d["rows"] += 1
            d["max_res"] = max(d["max_res"], res)
            if res >= self.r.s.deadband:
                d["exits"] += 1

    @staticmethod
    def age_stats(ages) -> dict:
        """T4-7: p50 / p95 / max of the observation's age (s): how old the oldest hip / knee record in the row was
        (host receipt; on the laptop up to ~0.37 s, against the action_delay 0 that A2 checked)."""
        from .telemetry import quantiles  # noqa: PLC0415

        q = quantiles([round(a, 4) for a in ages], p95=True)
        return {k: q[k] for k in ("n", "p50", "p95", "max") if k in q}


class HoldTicker:
    """hold: one fixed target set, re-sent every period while armed (a T line carries no checksum).
    On the floor every send goes through the bridge (change limit from the measured positions, floor envelope):
    no raw target ever reaches a loaded leg (S4)."""

    def __init__(self, runner, t_values: dict, *, label: str, period: float | None = None):
        self.r, self.t_values, self.label = runner, dict(t_values), label
        self.period = period or runner.period
        self.next_t = time.monotonic()
        self.n = 0

    def tick(self, now: float) -> None:
        r = self.r
        if r.stage == "floor":
            counts = {k: counts_from_t(k, v, r.S.get(k)) for k, v in self.t_values.items()}
            try:
                bo = r.bridge.to_t(counts, stage="floor")
            except BridgeAbort as exc:
                r.abort([Trigger("bridge", str(exc))])
            r.send_t(bo.t_values, label=self.label)
        else:
            r.send_t(self.t_values, label=self.label)
        self.n += 1


class Runner:
    def __init__(self, settings, session, console: Console, *, link: Link | None = None, recorder=None,
                 net=None, connect_sleep_s: float | None = None, rehearsal: bool = False):
        """``rehearsal``: A3's harness only (never the laptop's stand_runner.py, never a settings file): allows
        A3's shortened D2 durations."""
        import torch  # noqa: PLC0415

        from . import netpath  # noqa: PLC0415
        from .recorder import Recorder, out_dir_problem  # noqa: PLC0415

        # round 5 (the A3 load run): one forward of the small MLP per step. With torch's default intra-op threads
        # (one per core) a forward beside other busy processes waited on starved worker threads: 65 ms median,
        # 109 ms p99 on the desktop with 28 busy processes, enough to trip PLAN's 100 ms loop-stall limit by itself;
        # one thread: 0.46 ms median, 2.7 ms p99. Set before the first forward (warm_up).
        self.torch_threads = torch_threads(torch)
        self.torch = torch
        self.s = settings
        self.session = session
        self.console = console
        bad_settings = settings.problems(rehearsal=rehearsal)
        if bad_settings:
            raise SystemExit("refusing to start: runner settings outside their allowed ranges: "
                             + "; ".join(bad_settings))
        bad_dir = out_dir_problem(settings.out_dir)
        if bad_dir:
            raise SystemExit("refusing to start: " + bad_dir)
        if getattr(session, "path", None):        # S3-3: the session file's folder gets the same check
            from pathlib import Path  # noqa: PLC0415

            bad_dir = out_dir_problem(str(Path(session.path).resolve().parent))
            if bad_dir:
                raise SystemExit("refusing to start: the session file's folder: " + bad_dir)
        refuse, warn = session.stroke_problems()
        if refuse:
            raise SystemExit("refusing to start: knee strokes (B1's KNEE ... travel= values): " + "; ".join(refuse))
        self.S = dict(session.strokes)
        self.recorder = recorder or Recorder(settings.out_dir)
        for w in warn:
            self.say("WARNING " + w)
            self.recorder.event("stroke_warning", detail=w)
        self.net = net or netpath.StandNet(settings.ckpt_path, settings.ckpt_sha256, deadband=settings.deadband)
        self.sh = self.net.sh
        self.kin = Kin(self.sh)
        self.period = 1.0 / float(settings.net_hz)
        self.bridge = Bridge(self.kin, self.S, table_hip_max=settings.table_hip_max,
                             floor_hip_band=settings.floor_hip_band, max_step_counts=settings.max_step_counts)
        self.pins = Pins(joint_vel=settings.joint_vel, last_action_cams=settings.last_action_cams,
                         action_delay=int(settings.action_delay), tile_flags=tuple(settings.tile_flags))
        self.builder = ObsBuilder(self.kin, self.pins, period_s=self.period)
        self.limiter = self.sh.HeightLimiter(1, "cpu", dt=self.period)
        from .telemetry import RobotState  # noqa: PLC0415

        self.state = RobotState()
        self.monitor = Monitor(settings)
        self.monitor.imu_live = settings.imu_mode == "live"
        self.link = link or Link(settings.port, self.recorder, baud=settings.baud, connect_sleep_s=connect_sleep_s)
        self.stage = "table"
        self.ticker = None
        self.homes: dict = {}
        self.homed = False
        self.neutral_t: dict = {}
        self.current_t: dict = {}            # the last T values sent per joint
        self.current_fw: dict = {}           # their firmware targets (counts from the curl end)
        self.last_service_t: float | None = None
        self.last_net: dict | None = None
        self.in_step: str | None = None
        self.checks_ok = {"boards": False, "version": False, "hold_key": False}
        #: gates passed in THIS process since the last re-home / floor H (D2 needs D1's, D3 needs D2's)
        self.proc_pass: dict = {}
        self.post_h = None                   # the post-H watch (S2), while it runs
        self.post_h_result: dict | None = None
        self.jog_active: str | None = None
        self.homes_stale = False             # any boot line or SENS change since the last C SEEK
        self._prompt_waiting = False
        self._hold_test = None
        self._logging_flagged = False
        self._drops_said = 0                 # S3-8: the recorder's dropped-row count last said on the console
        self._session_err_said = None
        self._gaps: list = []                # service-loop gaps above 30 ms (gap, armed, step): recorded at exit
        self.svc_gaps = GapHist(self.s.loop_stall_extra_s)         # every service-pass gap (B1)
        self.svc_gaps_armed = GapHist(self.s.loop_stall_extra_s)   # the same while the monitor is armed
        if self.torch_threads.get("intra") != 1:          # review r5 follow-up: never silent
            self.console.say(f"WARNING: torch would not run on one thread ({self.torch_threads}): a forward beside "
                             "other busy programs can take ~100 ms and trip the loop-stall rule; close other programs")
        self.self_check = self.warm_up()
        self.recorder.event("start", settings=settings.to_dict(), strokes=self.S, ckpt_sha256=self.net.ckpt_sha256,
                            rsl_rl=self.net.rsl_mode, h_settled=float(self.sh.H_SETTLED), period_s=self.period,
                            git_head=git_head(), self_check=self.self_check, console=self.console.kind,
                            torch_threads=self.torch_threads)

    # ======================================================================== console
    def say(self, text: str) -> None:
        self.console.say(text)

    def prompt(self, text: str, *, kind: str = "text", choices=None):
        """Wait for an answer while servicing everything (the H key stays live). ``kind``: text | yn | float.
        Input typed before the question is shown is discarded (an H in it still holds), so a double-tapped ``y``
        never answers the next question unread."""
        self.drain_input()
        self.console.prompt_kind = kind
        self.console.prompt_text(text + (" [y/n]" if kind == "yn" else ""))
        self.recorder.event("prompt", text=text, answer_kind=kind)
        while True:
            self._prompt_waiting = self.console.prompt_waiting = True
            try:
                self.service()
            finally:
                self._prompt_waiting = self.console.prompt_waiting = False
            if self._pending_line is None:
                time.sleep(0.003)
                continue
            line, self._pending_line = self._pending_line.strip(), None
            if kind == "yn":
                if line.lower() in ("y", "yes", "n", "no"):
                    ans = line.lower().startswith("y")
                    self.recorder.event("answer", text=text, answer=ans)
                    return ans
                self.say("  answer y or n (h = Hold All)")
                self.console.prompt_text(text + " [y/n]")
                continue
            if kind == "float":
                try:
                    v = float(line)
                except ValueError:
                    self.say("  a number, please (h = Hold All)")
                    self.console.prompt_text(text)
                    continue
                if not math.isfinite(v):
                    self.say("  a finite number, please")
                    self.console.prompt_text(text)
                    continue
                self.recorder.event("answer", text=text, answer=v)
                return v
            if choices is not None and line not in choices:
                self.say(f"  one of {sorted(choices)}")
                self.console.prompt_text(text)
                continue
            self.recorder.event("answer", text=text, answer=line)
            return line

    _pending_line = None

    def drain_input(self) -> None:
        stale = [] if self._pending_line is None else [self._pending_line]
        self._pending_line = None
        while True:
            key = self.console.poll()
            if key is None:
                break
            if key[0] == "interrupt":
                self.emergency_h()
                raise KeyboardInterrupt
            if key[0] == "hold":
                self.operator_hold()
            stale.append(key[1])
        partial = self.console.clear_partial()
        if partial:
            stale.append(partial)
        if stale:
            self.recorder.event("discarded_input", lines=stale)

    def confirm(self, text: str) -> bool:
        return self.prompt(text, kind="yn")

    def require(self, text: str, *, why: str) -> None:
        """A confirmation the step cannot go on without: 'n' is a stop-and-ask."""
        if not self.confirm(text):
            self.stop_and_ask(why)

    # ======================================================================== the service loop
    def service(self) -> None:
        now = time.monotonic()
        trig: list[Trigger] = list(self.monitor.loop_tick(now, self.period))
        if self.last_service_t is not None:
            g = now - self.last_service_t
            self.svc_gaps.add(g)                # B1: the whole distribution, for the 100 ms decision (Nick's)
            if self.monitor.armed:
                self.svc_gaps_armed.add(g)
            if g > 0.03 and len(self._gaps) < 500:
                self._gaps.append((round(g, 4), self.monitor.armed, self.in_step))
        self.last_service_t = now
        self._record_emergency_tx()
        self.console.motion_active = (self.ticker is not None or self.jog_active is not None) \
            and not self._prompt_waiting
        self._post_h_service(now)
        if self.recorder.dropped > self._drops_said and not self._drops_said:
            self._drops_said = self.recorder.dropped
            self.say(f"WARNING: the recorder dropped a log row on a lock timeout ({self.recorder.dropped} so far; the "
                     "total is in 'status' and printed at exit)")
        werr = getattr(self.session, "write_error", None)
        if werr and werr != self._session_err_said:
            self._session_err_said = werr
            self.say(f"WARNING: the session file could not be written ({werr}): results since the last good save "
                     "are only in the recorder's events; fix the disk or file, then 'status' (review r4 #4)")
            self.recorder.event("session_write_error", error=werr)
        if self.recorder.logging_failed and not self._logging_flagged:
            self._logging_flagged = True
            self.stop_and_ask(f"the recorder cannot write ({self.recorder.logging_failed}): fix the log disk, then "
                              "quit and restart (arm is refused while logging is down)")
        n = 0
        while n < 400:
            try:
                t, line = self.link.rx.get_nowait()
            except Exception:  # queue.Empty
                break
            n += 1
            ev = self.state.feed(line, t)
            ph = self.post_h
            if ph is not None and ph["t1"] is None and t > ph["t_w"]:
                ph["t1"] = t                   # the first line received after the H write (_post_h_frames)
            trig += self.monitor.on_event(ev)
            if ev.kind == "telemetry":
                trig += self.monitor.on_joints(self.state, ev.data.get("joints", ()))
            elif ev.kind in ("err", "err_fwd", "boot", "cal", "ver") or (ev.kind == "sens" and ev.data.get("changes")):
                self.recorder.event("line_" + ev.kind, line=ev.line)
                if self.homed and (ev.kind == "boot" or ev.kind == "sens"):
                    self.homes_stale = True
        if self.monitor.armed and not self.link.is_open:
            trig.append(Trigger("link_lost", f"the port is closed or the SDK reader stopped ({self.link.sdk.last_error})"))
        trig += self.monitor.periodic(now, self.state, self.S)
        key = self.console.poll()
        if key is not None:
            kind, text = key
            if kind == "interrupt":           # Ctrl-C read as a key (C7): H first, then the interrupt
                self.emergency_h()
                raise KeyboardInterrupt
            if kind == "hold" and self._hold_test == "waiting":
                self._hold_test = "ok"
                self._send_h()                 # harmless before homing; the self-test proves the key path
                self.recorder.event("hold_key_self_test", ok=True)
            elif kind == "hold":
                self.operator_hold()
            else:
                self._pending_line = text
        if trig:
            self.abort(trig)
        tk = self.ticker
        if tk is not None and now >= tk.next_t:
            if self.monitor.armed and now - tk.next_t > tk.period + self.s.loop_stall_extra_s and tk.n > 0:
                self.abort([Trigger("loop_stall", f"{tk.label} tick {1e3 * (now - tk.next_t):.0f} ms late "
                                                  f"(period {tk.period * 1e3:.0f} ms)")])
            tk.next_t += tk.period
            if tk.next_t < now:
                tk.next_t = now + tk.period
            tk.tick(now)

    def wait(self, seconds: float, *, until=None, poll_s: float = 0.003) -> bool:
        """Service for ``seconds``; with ``until`` (callable), return True as soon as it is true."""
        end = time.monotonic() + float(seconds)
        while True:
            self.service()
            if until is not None and until():
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(poll_s)

    # ======================================================================== H paths
    # ---- the post-H watch (S2): H is repeated, then verified on the joints' own telemetry
    def _send_h(self, jogged=()) -> None:
        """H, then H #2 and #3 inline 50 ms apart (C2 / S3-3: nothing that unwinds after an H -- a save, a flush, a
        prompt -- can delay them), then the post-H watch starts."""
        prev = self.post_h_result or {}
        carried = set(prev.get("jogged") or ()) if prev and not prev.get("clean", True) else set()
        try:
            self.link.send_h()
        except Exception:
            # the H write failed: never leave a clean result behind (a later arm must not go on), and a watch that
            # is running must not end clean either (J2). H #2 and #3 are still tried (as Link.close does, S3-7).
            self.post_h_result = {**prev, "clean": False, "note": "H write failed"}
            if self.post_h is not None:
                self.post_h["dirty"] = True
                self.post_h["note"] = "H write failed"
            for _ in range(2):
                time.sleep(0.05)
                try:
                    self.link.send_h()
                except Exception:  # noqa: BLE001
                    pass
            raise
        t_w = time.monotonic()
        jog = set(jogged) | carried | (self.post_h["jogged"] if self.post_h else set())
        self.post_h = {"t0": t_w, "t_w": t_w, "t1": None, "until": t_w + self.s.post_h_watch_s, "jogged": jog,
                       "dirty": False, "last_resend": t_w, "driven": [], "extended": False}
        self.post_h_result = None
        for _ in range(2):
            time.sleep(0.05)
            try:
                self.link.send_h()
            except Exception:  # noqa: BLE001  -- the first H is out; this watch can no longer end clean
                self.post_h["dirty"] = True
                self.post_h["note"] = "an H repeat write failed"

    def _post_h_frames(self, n: str, cut: tuple) -> list:
        """A joint's frames that show the board AFTER the H (HOST_REVIEW_3 B2: judged in the stream, never on host
        time). The first read batch after the write may hold frames from before the H (on the laptop a batch holds
        frames up to ~0.41 s old): it is every line received within ``post_h_first_batch_s`` of the first line
        received after the write (strictly after: a line stamped in the same clock tick as the write is older). A
        batch's lines are stamped one by one, so it spans up to ~22 ms (~38 ms with Windows' 15.6 ms tick); a later
        batch was read after that one drained the port, so its frames were made after the write. Then that joint's
        first ``post_h_skip_frames`` frames are skipped too (one board frame plus FRONT's relay). Under undelayed
        delivery the window costs about one frame. The window is fixed, never chained: a stream with a line every
        ~17 ms would chain into one endless "batch" and no watch would ever verify (review r4 follow-up).

        HOST_REVIEW_4 B3: where the port reports its input backlog (``in_waiting``, read after every line), the first
        batch also runs to the first line after the write that left the backlog empty: a slow reader (pyserial reads
        one byte at a time) can stretch one read-out's stamps past the 60 ms window, but every line before that drain
        was already waiting in the driver.

        HOST_REVIEW_5 A2: until that drain is seen, frames are not placed after the H. Past
        :func:`post_h_drain_cap_s` after the first line (or at the watch's end) with no drain seen, the frames past
        the fixed window are returned anyway with the cut's ``placed`` False: STILL DRIVEN (H and ``J<joint> 0`` re-sent)
        is judged on them, as before the backlog rule (a false re-send is harmless), but they never make the watch
        clean. The cut is taken once per service pass (:meth:`_post_h_cut`), so every joint is judged against the
        same drain (review r6: a drain landing between two joints' reads gave a mixed verdict)."""
        after, placed = cut
        if after is None:
            return []
        frames = [f for f in self.state.samples.get(n, ()) if f[0] > after]
        return frames[int(self.s.post_h_skip_frames):]

    def _post_h_cut(self, now: float | None = None, end: bool = False) -> tuple:
        """``(after, placed)`` for :meth:`_post_h_frames`: frames stamped after ``after`` are after the H (None: none
        yet); ``placed`` False when no drain was seen and the cap (or the watch's end) put them on the time window."""
        ph = self.post_h
        if ph is None or ph["t1"] is None:
            return None, True
        after = ph["t1"] + float(self.s.post_h_first_batch_s)
        placed = True
        if getattr(self.link, "backlog_known", False):
            td = ph.get("t_drain")
            if td is None:
                td = self.link.first_drain_after(ph["t_w"])
            if td is None:
                if not (end or (now is not None and now >= ph["t1"] + post_h_drain_cap_s(self.s))):
                    return None, False
                placed = False
            else:
                ph["t_drain"] = td
                after = max(after, td)
        return after, placed

    def _post_h_service(self, now: float) -> None:
        ph = self.post_h
        if ph is None:
            return
        cut = self._post_h_cut(now)
        driven = [n for n in L.HIPS_KNEES if self._driven_after(n, cut)]
        if driven and now - ph["last_resend"] >= 0.1:
            ph["dirty"] = True
            ph["last_resend"] = now
            ph["driven"] = sorted(set(ph["driven"]) | set(driven))
            self.link.send_h()
            for j in ph["jogged"]:
                self.link.send_jog_stop(j)
            ph["until"] = now + self.s.post_h_watch_s
            unplaced = not cut[1]
            self.say(f"!!! STILL DRIVEN - CUT POWER: {driven} still drive after H (H re-sent) !!!" if not unplaced else
                     f"!!! STILL DRIVEN? - CUT POWER: {driven} drive in frames that arrived after the H but could not "
                     "be placed after it (the port never drained): H re-sent !!!")
            self.recorder.event("still_driven", joints=driven)
        if now >= ph["until"]:
            cut = self._post_h_cut(now, end=True)
            post = {n: self._post_h_frames(n, cut) for n in L.HIPS_KNEES}
            placed = cut[1]
            # A2: frames that could not be placed after the H are judged for "still driven" but verify nothing
            unverified = [n for n in L.HIPS_KNEES if not post[n] or not placed]
            # the latest post-H frame of a joint still shows it driven: never clean, even on one frame (the two-frame
            # rule only spares the STILL DRIVEN re-send a single corrupt frame mid-watch)
            last_driven = [n for n in L.HIPS_KNEES if post[n] and (post[n][-1][3] != 0 or post[n][-1][2] != 0)]
            if last_driven:
                ph["dirty"] = True
                ph["driven"] = sorted(set(ph["driven"]) | set(last_driven))
                if not ph["extended"]:        # S3-5: re-send H (and J<joint> 0) once and watch on
                    ph["extended"] = True
                    ph["until"] = now + self.s.post_h_watch_s
                    self.link.send_h()
                    for j in ph["jogged"]:
                        self.link.send_jog_stop(j)
                    self.say(f"!!! H NOT VERIFIED: {last_driven} still showed EN / PWM in their last frame after the "
                             "H" + ("" if placed else " (frames that arrived after the H but could not be placed after "
                                    "it: the port never drained)") + ": H re-sent, watching on; power cut at hand !!!")
                    self.recorder.event("post_h_extended", joints=last_driven)
                    return
                self.say(f"!!! H NOT VERIFIED: {last_driven} still showed EN / PWM in their last frame after the H: "
                         "watch the legs, power cut at hand !!!")
            if unverified:
                ph["dirty"] = True
                # review r5 M1 / A2: telemetry flowed after the H, but the reader never emptied the port
                never_drained = not placed and any(post[n] for n in L.HIPS_KNEES)
                if never_drained:
                    ph["note"] = ph.get("note") or ("frames arrived after the H but could not be placed after it: the "
                                                    "reader never drained the port's backlog")
                self.say("!!! H NOT VERIFIED: " + (
                    f"frames arrived after the H but could not be placed after it (the reader never drained the "
                    f"port's backlog) for {unverified}" if never_drained else f"no telemetry after the H for {unverified}")
                    + ": watch the legs, power cut at hand !!!")
            self.post_h_result = {"clean": not ph["dirty"], "driven": ph["driven"], "unverified": unverified,
                                  "jogged": sorted(ph["jogged"])}
            if ph.get("note"):
                self.post_h_result["note"] = ph["note"]
            if ph.get("t1") is not None and ph.get("t_drain") is not None:     # B3: the first read-out's span
                self.post_h_result["first_readout_s"] = round(ph["t_drain"] - ph["t1"], 4)
            self.recorder.event("post_h_watch", **self.post_h_result)
            self.post_h = None

    def _driven_after(self, n: str, cut: tuple) -> bool:
        """Driven after the H: the joint's last TWO post-H frames (:meth:`_post_h_frames`) show EN 1 or PWM != 0
        (C11: one corrupted frame, which the parser can accept with a wrong PWM or EN, never reads as STILL DRIVEN)."""
        fr = self._post_h_frames(n, cut)
        if len(fr) < 2:
            return False
        a, b = fr[-2], fr[-1]                 # (t, raw, pwm, en, pos)
        return (a[3] != 0 or a[2] != 0) and (b[3] != 0 or b[2] != 0)

    def post_h_clean(self) -> bool:
        """No watch running and the last one (if any) ended clean."""
        return self.post_h is None and (self.post_h_result is None or bool(self.post_h_result.get("clean")))

    def wait_post_h(self) -> bool:
        """Service until the post-H watch has ended; True if it was clean."""
        if self.post_h is not None:
            self.wait(self.s.post_h_watch_s + 2.0, until=lambda: self.post_h is None)
        if self.post_h is not None:          # still driven after all that: never clean
            self.post_h_result = {"clean": False, "driven": self.post_h["driven"], "unverified": [],
                                  "note": "watch still active"}
            return False
        return self.post_h_result is None or bool(self.post_h_result.get("clean"))

    def emergency_h(self) -> None:
        """Best-effort H for Ctrl-C / Ctrl-Break / console close / exit paths, before any save or flush (S7). It goes
        straight to the port and never into the recorder (M2: a signal handler may interrupt a frame that holds the
        recorder's lock); :meth:`_record_emergency_tx` logs it later, outside the handler."""
        try:
            self.ticker = None
            self.link.emergency_h()
        except Exception:  # noqa: BLE001
            pass

    def _record_emergency_tx(self) -> None:
        """Record the H writes that went straight to the port (Link.send_h, Link.emergency_h), outside any H path."""
        tx = getattr(self.link, "deferred_tx", None)
        while tx:
            t, line = tx.pop(0)
            self.recorder.raw("TX", t, line)
        tx = getattr(self.link, "emergency_tx", None)
        while tx:
            t = tx.pop(0)
            self.recorder.raw("TX", t, "H (emergency path)")
            self.recorder.event("emergency_h", t_mono=t)

    def _hold(self, kind: str, detail) -> None:
        self.ticker = None
        self.jog_active = None
        try:
            self._send_h()
        finally:
            self.console.clear_partial()
            self.monitor.armed = False
            self.monitor.clear_targets()
            self.monitor.prestall_exempt.clear()
            self.current_t, self.current_fw = {}, {}
            self._pending_line = None
            if self.stage == "floor" and self.proc_pass:
                self.proc_pass.clear()     # the body is back on the table: D1 must stand it up again
            self.recorder.event(kind, detail=detail, step=self.in_step, stage=self.stage)
            self.recorder.flush(fsync=False)   # C2: no fsync on an H path (H #2 and #3 are already out)

    def abort(self, triggers) -> None:
        self._hold("abort", [str(t) for t in triggers])
        self.say("ABORT -> H sent: " + "; ".join(str(t) for t in triggers))
        if self.stage == "floor":
            self.say("  FLOOR: raise the table until it carries the body before re-arming. A stall cleared a home: "
                     "raise the table to its full 34 in and re-home.")
        raise Abort(triggers)

    def operator_hold(self) -> None:
        self._hold("operator_h", "operator H key")
        self.say("H sent (operator). Disarmed: 'arm' to re-arm.")
        raise OperatorHold([Trigger("operator", "H key")])

    def stop_and_ask(self, why: str) -> None:
        self._hold("stop_and_ask", why)
        self.say("STOP AND ASK (H sent): " + why)
        raise StopAndAsk(why)

    def tool_h(self, why: str, *, jogged=()) -> None:
        """An H the step itself sends (C1 after a push, B5 before the inclinometer check). Disarms as any H, and
        starts the post-H watch (``jogged``: joints to stop with ``J<joint> 0`` if they keep driving)."""
        self.ticker = None
        self.jog_active = None
        self._send_h(jogged=jogged)
        self.console.clear_partial()
        self.monitor.armed = False
        self.monitor.clear_targets()
        self.current_t, self.current_fw = {}, {}
        self.recorder.event("tool_h", detail=why, step=self.in_step)

    # ======================================================================== commands
    def knees_with_hip_out(self, knees) -> dict:
        """Table stage: the knees in ``knees`` whose leg's hip is above 560 (C1: the HOST-1 analogue; Curl only
        refuses a knee step there, the firmware has no such rule outside calibration). Fails closed (S3-2): a hip
        with no position, a NaN one or a stale segment counts as out."""
        if self.stage != "table":
            return {}
        meas, _ = self.state.positions(self.S)
        now = time.monotonic()
        out = {}
        for k in knees:
            if k not in L.KNEES:
                continue
            h = k[:2] + "HL"
            if h not in meas:
                out[k] = "no position (missing or NaN)"
            elif self.state.joint_lines_behind(h) > self.s.joint_stale_lines \
                    or self.state.age(L.board_of(h), now) > self.s.link_silence_s \
                    or (L.board_of(h) != "FRONT"
                        and self.state.follower_frames_behind(L.board_of(h)) > self.s.follower_stale_frames):
                out[k] = "stale"
            elif meas[h] > self.s.table_hip_max:
                out[k] = round(meas[h], 1)
        return out

    HIP_OUT_HELP = ("bring the hip back first (hips first): 'seek' offers a supervised jog-back for every hip above "
                    "540, then re-homes")

    def refuse_knee_with_hip_out(self, knees, *, what: str) -> None:
        """Before a command sends anything: refuse (nothing sent) a target set with a knee whose hip is out (C1)."""
        bad = self.knees_with_hip_out(knees)
        if bad:
            raise Refused(f"{what}: a knee T with its hip measured above {self.s.table_hip_max:g} counts, or with no "
                          f"fresh hip position (knee: hip {bad}): {self.HIP_OUT_HELP}")

    def send_t(self, t_values: dict, *, label: str = "") -> None:
        if not self.link.armed:
            raise Disarmed("T refused while disarmed")
        bad = self.knees_with_hip_out(t_values)
        if bad:                               # the backstop for every T path (C1)
            if not self.current_t:            # nothing of this command sent yet: refuse, nothing sent
                self.link.armed = False
                self.monitor.armed = False
                self.refuse_knee_with_hip_out(t_values, what=label or "T")
            self.abort([Trigger("hip_out_knee_t", f"a knee T with its hip above {self.s.table_hip_max:g}: {bad}")])
        self.link.send_t(t_values)
        self.current_t.update(t_values)
        fw = {k: fw_target(k, v, self.S.get(k)) for k, v in t_values.items()}
        self.current_fw.update(fw)
        meas, _ = self.state.positions(self.S)
        self.monitor.set_targets(fw, time.monotonic(), meas)

    def arm(self, *, why: str) -> None:
        """Re-arm after an H: the operator's word, on the floor the table's too; every joint ready."""
        if not (self.homed and self.checks_ok["boards"] and self.checks_ok["version"]
                and self.checks_ok.get("hold_key")):
            raise Refused("cannot arm: the start sequence (SENS from all boards, the version check, C SEEK) has not "
                          "completed in this process: use 'seek'")
        if self.recorder.logging_failed:
            raise Refused(f"cannot arm: the recorder cannot write ({self.recorder.logging_failed}); quit and restart")
        if not self.wait_post_h():           # M1: a hard refusal, no override
            res = self.post_h_result
            self.recorder.event("arm_refused_post_h", result=res)
            if self.post_h is not None:
                raise Refused(f"cannot arm: the post-H watch is still running (a joint keeps driving: {res}): CUT "
                              "POWER if a leg moves")
            self._hold("arm_refused_post_h", res)         # a fresh H and a new watch (stop-and-ask below)
            if res and res.get("jogged") and self.post_h is not None:
                self.post_h["jogged"] |= set(res["jogged"])
            self.say(f"STOP AND ASK (H sent): after the last H a joint kept driving or was not verified ({res}). A "
                     "fresh H went out and a new post-H watch started: 'arm' again once it ends clean. If telemetry "
                     "never returns, a restart ('seek' waits for the same clean watch).")
            raise StopAndAsk(f"post-H watch not clean: {res}")
        self.require(f"Re-arm ({why}): the runner will send targets again. Arm?", why="operator did not re-arm")
        if self.stage == "floor":
            self.require("FLOOR: is the table raised until it carries the body?",
                         why="the table must carry the body before the next target (PLAN Abort rules)")
        bad = [n for n in L.HIPS_KNEES if self.state.sens.get(n) != "E"]
        _, missing = self.state.positions(self.S)
        if bad or missing:
            raise Refused(f"cannot arm: SENS not E {bad}, no position {missing}: re-home ('seek')")
        self._arm_link(why)
        self.monitor.armed = True
        self.monitor.clear_targets()
        meas, _ = self.state.positions(self.S)
        self.bridge.reset_limit(meas)
        self.recorder.event("armed", why=why, stage=self.stage)

    def _arm_link(self, why: str) -> None:
        """The one place the link is armed (C4): never while logging is down or a post-H watch is running or ended
        dirty / unverified."""
        if self.recorder.logging_failed:
            raise Refused(f"{why}: the recorder cannot write ({self.recorder.logging_failed}); quit and restart")
        if not self.post_h_clean():
            raise Refused(f"{why}: the last post-H watch is running or was not clean ({self.post_h_result})")
        self.link.armed = True

    # ======================================================================== the net step
    def joint_state(self) -> JointState:
        counts, missing = self.state.positions(self.S)
        if missing:
            self.abort([Trigger("nan_position", f"no finite position for {missing}")])
        return JointState([counts[h] for h in L.HIPS], [counts[k] for k in L.KNEES])

    def imu_sample(self):
        imu = self.state.imu
        if self.s.imu_mode != "live" or imu is None or not imu.valid:
            return None
        ax, ay, az = imu.accel
        return ImuSample(imu.gyro, math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az)))

    def net_step(self, h_target: float, *, send: bool, label: str) -> dict:
        torch = self.torch
        js = self.joint_state()
        h_prev = float(self.limiter.state[0])
        h_lim = float(self.limiter.step(torch.tensor([float(h_target)], dtype=torch.float64))[0])
        row = self.builder.build(js, self.imu_sample(), h_prev)
        out = self.net.forward(torch.from_numpy(row)[None, :], torch.tensor([h_lim], dtype=torch.float64))
        mu = [float(x) for x in out.mu[0]]
        a = [float(x) for x in out.a_stand[0]]
        res = [max(-1.0, min(1.0, x)) for x in mu[6:18]]
        max_res = max(abs(x) for x in res)
        trig = self.monitor.net_output(mu)
        rec = dict(mode=label, stage=self.stage, h_target=h_target, h_lim=h_lim, mu=mu, a_stand=a,
                   q18=[float(x) for x in out.q18[0]], max_res=max_res, send=send,
                   telemetry=self.telemetry_snapshot())
        if trig:
            self.recorder.step(obs=row, **rec, aborted=[str(t) for t in trig])
            self.abort(trig)
        try:
            desired = self.bridge.desired_counts(a)
            bo = self.bridge.to_t(desired, stage=self.stage, commit=send)
        except BridgeAbort as exc:
            self.recorder.step(obs=row, **rec, aborted=str(exc))
            self.abort([Trigger("bridge", str(exc))])
        if send:
            self.send_t(bo.t_values, label=label)
        self.builder.note_action(a)
        rec.update(t_values=bo.t_values, sent_counts=bo.sent_counts, desired_counts=bo.counts,
                   clamped=bo.clamped, limited=bo.limited)
        self.recorder.step(obs=row, **rec)
        if bo.clamped:
            self.recorder.event("envelope_clamp", clamped=bo.clamped)
        self.last_net = dict(mu=mu, a=a, max_res=max_res, h_lim=h_lim, t_values=bo.t_values, fw=self.bridge.fw_targets(bo.t_values))
        return self.last_net

    def obs_age(self, now: float):
        """The age (s, host receipt) of the oldest hip / knee record an observation built now would use; None
        before every joint has a record."""
        ts = [jr.t for n, jr in self.state.joints.items() if n in L.HIPS_KNEES]
        if len(ts) < len(L.HIPS_KNEES):
            return None
        return max(0.0, now - min(ts))

    def telemetry_snapshot(self) -> dict:
        now = time.monotonic()
        js = {n: [jr.pos, jr.raw, jr.pwm, jr.en, jr.current, round(now - jr.t, 4)]
              for n, jr in self.state.joints.items() if n in L.HIPS_KNEES}
        return {"joints": js, "age": {r: round(self.state.age(r, now), 4) for r in L.BOARDS},
                "imu": None if self.state.imu is None else [self.state.imu.accel, self.state.imu.gyro,
                                                             self.state.imu.valid]}

    def warm_up(self) -> dict:
        """Three forwards on a synthetic Neutral row before anything is armed: the first forward on a fresh process
        is slow, and a loop stall on D2's first net step would put an H on a standing robot. Also the start-time
        numeric self-check of the net path (N5): the bridge's counts at 0.80 m against the oracle (hips 396.9,
        knee c 306.5, +-0.5) and the Neutral residual against A2's 0.0198 +- 0.002; refuse to start otherwise."""
        torch = self.torch
        a, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([float(self.sh.H_SETTLED)], dtype=torch.float64),
                                    deadband=self.s.deadband)
        c = self.bridge.desired_counts([float(x) for x in a[0]])
        b = ObsBuilder(self.kin, self.pins, period_s=self.period)
        row = b.build(JointState([c[h] for h in L.HIPS], [c[k] for k in L.KNEES]), None, float(self.sh.H_SETTLED))
        times = []
        res = None
        for _ in range(3):
            t0 = time.monotonic()
            out = self.net.forward(torch.from_numpy(row)[None, :], torch.tensor([float(self.sh.H_SETTLED)],
                                                                               dtype=torch.float64))
            times.append(time.monotonic() - t0)
            res = max(abs(max(-1.0, min(1.0, float(x)))) for x in out.mu[0][6:18])
        a80, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([0.80], dtype=torch.float64),
                                      deadband=self.s.deadband)
        c80 = self.bridge.desired_counts([float(x) for x in a80[0]])
        check = {"forward_s": times, "neutral_residual": res,
                 "hip_counts_0.80": [round(c80[h], 2) for h in L.HIPS],
                 "knee_c_0.80": [round(c80[k], 2) for k in L.KNEES]}
        check["ok"] = bool(all(abs(c80[h] - 396.9) <= 0.5 for h in L.HIPS)
                           and all(abs(c80[k] - 306.5) <= 0.5 for k in L.KNEES)
                           and abs(res - 0.0198) <= 0.002)
        self.recorder.event("warm_up", **check)
        if not check["ok"]:
            raise SystemExit(f"refusing to start: the net-path self-check failed on this machine: {check}")
        if times[-1] > 0.5 * self.period:
            self.say(f"WARNING: a net forward takes {times[-1] * 1e3:.0f} ms against a {self.period * 1e3:.0f} ms "
                     "period: lower net_hz")
        return check

    def reset_net(self, h: float | None = None) -> None:
        h = float(self.sh.H_SETTLED) if h is None else float(h)
        self.limiter.reset(None, h)
        self.builder.reset()

    # ======================================================================== modes
    def run_mode(self, seconds: float, *, send: bool, h_target: float | None = None, label: str = "run",
                 until=None) -> NetTicker:
        if send:
            self.refuse_knee_with_hip_out(L.KNEES, what=label)
        if send and not self.link.armed:
            self.arm(why=label)
        h = float(self.sh.H_SETTLED) if h_target is None else float(h_target)
        tk = NetTicker(self, send=send, h_target=h, label=label)
        self.ticker = tk
        try:
            self.wait(seconds, until=until)
        finally:
            if self.ticker is tk:
                self.ticker = None
        return tk

    def _posture_action(self, h: float) -> list:
        torch = self.torch
        a, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([float(h)], dtype=torch.float64),
                                    deadband=self.s.deadband)
        return [float(x) for x in a[0]]

    def posture_t(self, h: float) -> dict:
        """The posture map at ``h`` through the bridge (zero residual): T per hip / knee."""
        desired = self.bridge.desired_counts(self._posture_action(h))
        return self.bridge.to_t(desired, stage=self.stage, limit=False, commit=False).t_values

    def hold_mode(self, seconds: float, t_values: dict, *, label: str = "hold", until=None) -> HoldTicker:
        self.refuse_knee_with_hip_out(t_values, what=label)
        if not self.link.armed:
            self.arm(why=label)
        tk = HoldTicker(self, t_values, label=label)
        self.ticker = tk
        try:
            self.wait(seconds, until=until)
        finally:
            if self.ticker is tk:
                self.ticker = None
        return tk

    def settle(self, *, timeout: float | None = None, since: float | None = None, names=L.HIPS_KNEES) -> bool:
        """Wait for settled rows: every joint EN 0 and PWM < 20 for ``settle_frames`` frames, all at or after
        ``since`` (default: now + 0.3 s, so the frames are the command's, not those from before it)."""
        since = time.monotonic() + 0.3 if since is None else since
        return self.wait(self.s.settle_timeout_s if timeout is None else timeout,
                         until=lambda: time.monotonic() >= since and self.state.settled(
                             names=names, frames=self.s.settle_frames, since=since))

    def tracking_errors(self, fw: dict | None = None) -> dict:
        fw = self.current_fw if fw is None else fw
        meas, _ = self.state.positions(self.S)
        return {k: meas[k] - v for k, v in fw.items() if k in meas}

    # ======================================================================== start sequence
    def connect(self) -> None:
        self.say(f"connecting to {self.s.port} (the SDK sends H on connect; opening the port may reset FRONT)")
        if not self.link.connect():
            raise SystemExit(f"could not open {self.s.port}")
        self.recorder.event("connected", port=self.s.port)

    def wait_boards(self, timeout: float = 30.0) -> None:
        ok = self.wait(timeout, until=lambda: {"FRONT", "LEFT", "RIGHT"} <= self.state.sens_roles)
        if not ok:
            self.stop_and_ask(f"no SENS from every board in {timeout:.0f} s (seen {sorted(self.state.sens_roles)}): "
                              "FRONT forwards T and H only to followers that answered SYNC at its election")
        self.recorder.event("boards_ready", roles=sorted(self.state.sens_roles))
        self.checks_ok["boards"] = True

    def check_version(self, timeout: float = 6.0) -> None:
        self.state.ver_line = None
        self.link.request_version()
        self.wait(timeout, until=lambda: self.state.ver_line is not None)
        line = self.state.ver_line
        if line is None:
            self.stop_and_ask("no VER reply")
        parts = line[4:].split()
        vers = parts[0].split("|") if parts else []
        commits = parts[2].split("|") if len(parts) > 2 else []
        want_v = self.s.expected_version
        want_c = self.s.expected_commit
        want_v = [want_v] * 3 if isinstance(want_v, str) else list(want_v)
        want_c = [want_c] * 3 if isinstance(want_c, str) else list(want_c)
        ok = (len(vers) == 3 and vers == want_v
              and len(commits) == 3 and all(c.startswith(w) for c, w in zip(commits, want_c)))
        self.recorder.event("version", line=line, ok=ok)
        self.say(f"firmware: {line}")
        if not ok:
            self.stop_and_ask(f"firmware version line {line!r} is not {self.s.expected_version} / "
                              f"{self.s.expected_commit} on all three boards")
        self.checks_ok["version"] = True

    def seek(self, timeout: float = 900.0) -> None:
        """C SEEK, then CAL ROBOT DONE and SENS E on all 12, then the homes from stationary frames."""
        self.monitor.armed = False
        # the post-H watch re-sends H, and H aborts a calibration: C SEEK only after the watch has ended clean
        if not self.wait_post_h():
            self.stop_and_ask(f"the last H was not clean ({self.post_h_result}): no C SEEK until checked")
        self._arm_link("C SEEK")
        n0 = len(self.state.cal_lines)
        self.link.send_seek()
        self.link.armed = False
        self.recorder.event("seek_sent")
        self.say("C SEEK sent: curling every leg (h = Hold All) ...")

        finished = self.link.krabby_mcu.cal_robot_finished   # DONE, FAIL, ABORTED, ERROR, BUSY ... (the SDK's list)

        silent_said: set = set()

        def link_watch():
            """R4-4: C SEEK runs with every staleness rule off. Warn at once (no H: an H would not arrive, and the
            ERR FWD policy is unchanged) when the link closes or a board goes ``link_silence_s`` without a line."""
            now = time.monotonic()
            bad = []
            if not self.link.is_open:
                bad.append("link")
            bad += [b for b in L.BOARDS if self.state.age(b, now) > self.s.link_silence_s]
            for b in bad:
                if b not in silent_said:
                    what = "the link is closed" if b == "link" else (
                        f"{b} sent nothing for {self.state.age(b, now):.2f} s")
                    self.say(f"!!! WARNING: link silent during C SEEK ({what}): an H cannot reach the robot. Watch "
                             "the legs, power cut at hand; 'h' still sends H !!!")
                    self.recorder.event("seek_link_silent", board=b)
            silent_said.clear()                # said once per silence; again if it recurs after lines came back
            silent_said.update(bad)

        def done():
            link_watch()
            return any(finished(ln) for ln in self.state.cal_lines[n0:])

        if not self.wait(timeout, until=done):
            self.stop_and_ask("C SEEK did not finish")
        end = next(ln for ln in self.state.cal_lines[n0:] if finished(ln))
        if not end.startswith("CAL ROBOT DONE"):
            self.stop_and_ask("C SEEK did not succeed: " + end)
        if not self.wait(10.0, until=lambda: self.state.sens_ok() and not self.state.positions(self.S)[1]):
            self.stop_and_ask(f"after C SEEK not every hip / knee reads SENS E with a position: "
                              f"{ {n: self.state.sens.get(n) for n in L.HIPS_KNEES} }")
        self.wait(0.6)
        self.recover_homes()
        self.homed = True
        self.homes_stale = False             # C SEEK's own SENS changes are not a board reset
        self.monitor.boot_armed = True
        self.recorder.event("homed", homes=self.homes)

    def recover_homes(self) -> None:
        """home = raw + x (hip x = pos x 1069) / raw - c (knee c = S (1 - pos)), from the latest stationary frame."""
        homes = {}
        for n in L.HIPS_KNEES:
            jr = self.state.joints.get(n)
            if jr is None or not math.isfinite(jr.pos):
                continue
            dq = self.state.samples.get(n)
            raws = [s[1] for s in list(dq)[-3:]] if dq else []
            if raws and max(raws) - min(raws) > 1:
                self.recorder.event("home_not_stationary", joint=n, raws=raws)
            x = counts_from_pos(n, jr.pos, self.S.get(n))
            homes[n] = jr.raw + x if n.endswith("HL") else jr.raw - x
        self.homes = homes

    def counts_from_raw(self, n: str) -> float | None:
        jr = self.state.joints.get(n)
        if jr is None or n not in self.homes:
            return None
        return self.counts_of_raw(n, jr.raw)

    def counts_of_raw(self, n: str, raw: int) -> float:
        """Hip counts / knee c for a raw count, from the C SEEK home (needs ``n in self.homes``)."""
        return (self.homes[n] - raw) if n.endswith("HL") else (raw - self.homes[n])

    def neutral(self, *, after_seek: bool = False) -> None:
        """Neutral = the posture map at H_SETTLED (hips T 0.500, knees 1 - 389.5 / S), held until settled.
        From the menu it goes through :meth:`arm` (the re-arm prompt, the floor table question, SENS E); right after
        C SEEK the operator's "Send Neutral now?" is that confirmation."""
        t = self.posture_t(float(self.sh.H_SETTLED))
        self.refuse_knee_with_hip_out(t, what="neutral")
        if not after_seek:
            self.refuse_floor_move(t, what="neutral")
            if not self.link.armed:
                self.arm(why="neutral")
        if not self.link.armed:
            self._arm_link("neutral")
        self.monitor.armed = True
        self.monitor.clear_targets()
        self.bridge.reset_limit(self.state.positions(self.S)[0])
        self.neutral_t = t
        self.say("Neutral: " + " ".join(f"{k} {v:.3f}" for k, v in t.items()))
        tk = HoldTicker(self, t, label="neutral")
        self.ticker = tk
        try:
            ok = self.settle(timeout=max(self.s.settle_timeout_s, 30.0), since=time.monotonic() + 0.5)
            errs = self.tracking_errors()
        finally:
            self.ticker = None
        if not ok:
            self.stop_and_ask("Neutral did not settle")
        self.check_strokes_at_neutral()                 # a wrong S is the likelier cause of what follows (R11c)
        far = {k: round(e, 1) for k, e in errs.items() if abs(e) > self.s.stop_band_edges}
        if far:
            self.stop_and_ask(f"Neutral settled outside the stop band ({self.s.stop_band_edges:g} edges): {far}")
        self.bridge.reset_limit(self.state.positions(self.S)[0])
        self.reset_net()
        self.recorder.event("neutral", t_values=t, errors=self.tracking_errors())

    def refuse_floor_move(self, t_values: dict, *, what: str) -> None:
        """On the floor a fixed target set may only HOLD the legs where they are (S4 / R1): refuse (nothing sent)
        unless every hip and knee is already within the stop band of its target."""
        if self.stage != "floor":
            return
        meas, missing = self.state.positions(self.S)
        fw = {k: fw_target(k, v, self.S.get(k)) for k, v in t_values.items()}
        far = {k: round(meas[k] - v, 1) for k, v in fw.items() if k in meas and abs(meas[k] - v) > self.s.stop_band_edges}
        if far or missing:
            raise Refused(f"{what} on the floor would move loaded legs ({far or missing} edges off): raise the table to "
                          "its full 34 in (feet clear) and go back through the table stage: 'seek', or 'stage table' "
                          "-> 'neutral' -> 'stage floor' -> 'd1'")

    def check_strokes_at_neutral(self, tol: float = 3.0) -> None:
        """Each knee's S against pos and the raw-count change since the C SEEK home (CARD "Knee strokes S")."""
        bad = {}
        for k in L.KNEES:
            jr = self.state.joints.get(k)
            c_raw = self.counts_from_raw(k)
            if jr is None or c_raw is None:
                continue
            c_pos = counts_from_pos(k, jr.pos, self.S[k])
            if abs(c_pos - c_raw) > tol:
                bad[k] = (round(c_pos, 1), c_raw)
        self.recorder.event("stroke_check", bad=bad)
        if bad:
            self.stop_and_ask(f"knee stroke S does not match the firmware's at Neutral (c from pos, c from raw): "
                              f"{bad}: check the session's KNEE travel values")

    def hold_key_self_test(self, timeout: float = 120.0) -> None:
        """Before C SEEK (S6): the operator presses the hold key and the runner must see it."""
        self.say(f"Console: {self.console.kind}. Hold All = {self.console.hold_hint}.")
        self.say("HOLD-KEY SELF-TEST: press the hold key now (Esc; on a line console a line 'h' + Enter).")
        self._hold_test = "waiting"
        try:
            ok = self.wait(timeout, until=lambda: self._hold_test == "ok")
        finally:
            self._hold_test = None
        if not ok:
            self.stop_and_ask("the hold key did not register in the self-test: fix the console before going on")
        self.checks_ok["hold_key"] = True
        self.say("Hold key OK.")

    def start(self) -> None:
        self.connect()
        self.wait_boards()
        self.check_version()
        self.hold_key_self_test()
        self.say("The robot must hang on the lift table: feet clear the floor at Neutral (belly at least ~32 in up; "
                 "the table at its full 34 in gives ~5 in).")
        self.require("Will the feet clear the floor at Neutral?", why="feet may not clear the floor at Neutral")
        self.seek()
        self.require("Homed. Send Neutral now (feet still clear of the floor)?", why="operator stopped before Neutral")
        self.neutral(after_seek=True)
        self.say("At Neutral. Monitor armed.")

    # ======================================================================== re-home
    def home(self) -> None:
        """Re-home after a stall: table at its full 34 in (the feet hang clear, so the TABLE stage applies again),
        every hip above 540 counts (a 20-count margin below Curl only's 560, where it refuses a knee step) offered a
        supervised jog-back first."""
        if not (self.checks_ok["boards"] and self.checks_ok["version"]):
            self.wait_boards()
            self.check_version()
        if not self.checks_ok.get("hold_key"):
            self.hold_key_self_test()
        self.require("RE-HOME: is the table at its full 34 in, with the feet clear of the floor at Neutral?",
                     why="the table must be at 34 in to re-home")
        if self.stage != "table":
            self._hold("stage_change", "floor -> table for the re-home")
            self.stage = self.monitor.stage = "table"
            self.recorder.event("stage", stage="table", why="re-home with the feet clear")
            self.say("stage = table for the re-home (feet hang clear); 'stage floor' again before D1")
        self.proc_pass.clear()
        stale = self.homes_stale or not self.homes
        for h in L.HIPS:
            x = self.counts_from_raw(h)
            # after a board reset the estimate is arbitrary (R10 / S12): then ask for EVERY hip, by eye
            if stale or (x is not None and x > 540):
                est = "unknown (homes stale)" if stale or x is None else f"{x:.0f} counts"
                if self.confirm(f"{h} at {est}. Is its femur visibly past level (hip above 540 counts: 20 below "
                                "Curl only's 560, where it refuses the knee step)? Jog it back now, hand on the power "
                                "cut?"):
                    self.jog_back(h, target=None if stale else 540, max_s=1.0 if stale else 6.0)
        self.seek()
        self.require("Homed. Send Neutral now?", why="operator stopped before Neutral")
        self.neutral(after_seek=True)

    def jog_back(self, hip: str, *, target: float | None, pwm: int = -100, max_s: float = 6.0) -> None:
        """A supervised retract jog (no stall guard in the firmware): stops at ``target`` (from the homes), after
        0.5 s without 3 edges of progress, or after ``max_s`` (1 s per confirmation when the homes are stale);
        then H and the post-H watch, which must be clean."""
        if not self.wait_post_h():
            self.stop_and_ask(f"the last H was not clean ({self.post_h_result}): no jog until checked")
        self._arm_link("jog back")
        self.jog_active = hip
        try:
            self.link.send_jog(hip, pwm)
            t0 = time.monotonic()
            last = (t0, self.counts_from_raw(hip))
            while time.monotonic() - t0 < max_s:
                self.service()
                x = self.counts_from_raw(hip)
                if target is not None and x is not None and x <= target:
                    break
                if x is not None and last[1] is not None and abs(x - last[1]) >= 3:
                    last = (time.monotonic(), x)
                elif time.monotonic() - last[0] > 0.5:
                    break
                time.sleep(0.005)
        finally:
            self.tool_h(f"jog back {hip}", jogged=[hip])
        if not self.wait_post_h():
            self.stop_and_ask(f"{hip} kept driving after the jog-back H ({self.post_h_result}): CUT POWER, check")
        self.recorder.event("jog_back", hip=hip, counts=self.counts_from_raw(hip))

    # ======================================================================== top level
    def main(self, menu=True) -> None:
        from . import steps  # noqa: PLC0415

        try:
            try:
                self.start()
            except (Abort, StopAndAsk) as exc:
                self.say(f"start sequence stopped: {exc}. Use 'seek' (it re-runs the board and version checks, "
                         "then C SEEK) or 'quit'.")
            if menu:
                steps.menu(self)
        except Quit:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """H first (three times), before any save or flush; a second Ctrl-C / Ctrl-Break here is ignored (S7)."""
        import signal  # noqa: PLC0415

        for name in ("SIGINT", "SIGBREAK"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), signal.SIG_IGN)
                except (ValueError, OSError):   # not the main thread
                    pass
        try:
            self.ticker = None
            if self.link.sdk.ser is not None:
                self.link.close()        # H x3 first, then the drain, then the port closes
                self.recorder.event("exit_h")
        finally:
            self._record_emergency_tx()
            armed = sorted((g for g in self._gaps if g[1]), reverse=True)
            self.recorder.event("service_gaps", over_30ms=len(self._gaps), armed_over_30ms=len(armed),
                                max_armed=armed[0] if armed else None, top_armed=armed[:10],
                                recorder_rows_dropped=self.recorder.dropped, err_fwd=dict(self.state.err_fwd),
                                batches=self.state.batch_stats(), dist_all=self.svc_gaps.stats(top=True),
                                dist_armed=self.svc_gaps_armed.stats(top=True))
            try:
                self.say(f"recorder rows dropped on a lock timeout: {self.recorder.dropped}; ERR FWD relay losses: "
                         f"{dict(self.state.err_fwd)}; service-pass gaps s (armed) {self.svc_gaps_armed.stats()}")
            except Exception:  # noqa: BLE001
                pass
            flush = getattr(self.session, "flush", None)
            if callable(flush):
                ok = flush()
                werr = getattr(self.session, "write_error", None)
                if not ok or werr:
                    msg = f"the session file may not be saved (writer done: {ok}; last error: {werr})"
                    self.recorder.event("session_write_error", error=msg)
                    try:
                        self.say("WARNING: " + msg)
                    except Exception:  # noqa: BLE001
                        pass
            self.recorder.close()


def git_head() -> str | None:
    """The checkout's HEAD (start event); None where git is not available."""
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run(["git", "-C", str(L.RUNNER_DIR), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None
