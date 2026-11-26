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
from .bridge import Bridge, BridgeAbort, counts_from_pos, fw_target
from .console import Console
from .kin import HIP_FULL_COUNTS, Kin
from .link import Disarmed, Link
from .monitor import Monitor, Trigger
from .obs import ImuSample, JointState, ObsBuilder, Pins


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
        self.window_reset()

    def window_reset(self) -> None:
        """Start a fresh window of rows (the settled gates read the rows since the last reset)."""
        self.win = {"max_res": 0.0, "exits": 0, "rows": 0}

    def tick(self, now: float) -> None:
        self.last_out = self.r.net_step(self.h_target, send=self.send, label=self.label)
        self.n += 1
        res = self.last_out["max_res"]
        for d in (self.stats, self.win):
            d["rows"] += 1
            d["max_res"] = max(d["max_res"], res)
            if res >= self.r.s.deadband:
                d["exits"] += 1


class HoldTicker:
    """hold: one fixed target set, re-sent every period while armed (a T line carries no checksum)."""

    def __init__(self, runner, t_values: dict, *, label: str, period: float | None = None):
        self.r, self.t_values, self.label = runner, dict(t_values), label
        self.period = period or runner.period
        self.next_t = time.monotonic()
        self.n = 0

    def tick(self, now: float) -> None:
        self.r.send_t(self.t_values, label=self.label)
        self.n += 1


class Runner:
    def __init__(self, settings, session, console: Console, *, link: Link | None = None, recorder=None,
                 net=None, connect_sleep_s: float | None = None):
        import torch  # noqa: PLC0415

        from . import netpath  # noqa: PLC0415
        from .recorder import Recorder  # noqa: PLC0415

        self.torch = torch
        self.s = settings
        self.session = session
        self.console = console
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
        self.checks_ok = {"boards": False, "version": False}
        #: gates passed in THIS process since the last re-home / floor H (D2 needs D1's, D3 needs D2's)
        self.proc_pass: dict = {}
        self.warm_up()
        self.recorder.event("start", settings=settings.to_dict(), strokes=self.S, ckpt_sha256=self.net.ckpt_sha256,
                            rsl_rl=self.net.rsl_mode, h_settled=float(self.sh.H_SETTLED), period_s=self.period)

    # ======================================================================== console
    def say(self, text: str) -> None:
        self.console.say(text)

    def prompt(self, text: str, *, kind: str = "text", choices=None):
        """Wait for an answer while servicing everything (the H key stays live). ``kind``: text | yn | float.
        Input typed before the question is shown is discarded (an H in it still holds), so a double-tapped ``y``
        never answers the next question unread."""
        self.drain_input()
        self.console.prompt_text(text + (" [y/n]" if kind == "yn" else ""))
        self.recorder.event("prompt", text=text, answer_kind=kind)
        while True:
            self.service()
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
                continue
            if kind == "float":
                try:
                    v = float(line)
                except ValueError:
                    self.say("  a number, please (h = Hold All)")
                    continue
                if not math.isfinite(v):
                    self.say("  a finite number, please")
                    continue
                self.recorder.event("answer", text=text, answer=v)
                return v
            if choices is not None and line not in choices:
                self.say(f"  one of {sorted(choices)}")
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
            if key[0] == "hold":
                self.operator_hold()
            stale.append(key[1])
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
        self.last_service_t = now
        n = 0
        while n < 400:
            try:
                t, line = self.link.rx.get_nowait()
            except Exception:  # queue.Empty
                break
            n += 1
            ev = self.state.feed(line, t)
            trig += self.monitor.on_event(ev)
            if ev.kind == "telemetry":
                trig += self.monitor.on_joints(self.state, ev.data.get("joints", ()))
            elif ev.kind in ("err", "boot", "cal", "ver") or (ev.kind == "sens" and ev.data.get("changes")):
                self.recorder.event("line_" + ev.kind, line=ev.line)
        if self.monitor.armed and not self.link.is_open:
            trig.append(Trigger("link_lost", f"the port is closed or the SDK reader stopped ({self.link.sdk.last_error})"))
        trig += self.monitor.periodic(now, self.state, self.S)
        key = self.console.poll()
        if key is not None:
            kind, text = key
            if kind == "hold":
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
    def _hold(self, kind: str, detail) -> None:
        self.ticker = None
        try:
            self.link.send_h()
        finally:
            self.monitor.armed = False
            self.monitor.clear_targets()
            self.monitor.prestall_exempt.clear()
            self.current_t, self.current_fw = {}, {}
            self._pending_line = None
            if self.stage == "floor" and self.proc_pass:
                self.proc_pass.clear()     # the body is back on the table: D1 must stand it up again
            self.recorder.event(kind, detail=detail, step=self.in_step, stage=self.stage)
            self.recorder.flush()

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

    def tool_h(self, why: str) -> None:
        """An H the step itself sends (C1 after a push, B5 before the inclinometer check). Disarms as any H."""
        self.ticker = None
        self.link.send_h()
        self.monitor.armed = False
        self.monitor.clear_targets()
        self.current_t, self.current_fw = {}, {}
        self.recorder.event("tool_h", detail=why, step=self.in_step)

    # ======================================================================== commands
    def send_t(self, t_values: dict, *, label: str = "") -> None:
        if not self.link.armed:
            raise Disarmed("T refused while disarmed")
        self.link.send_t(t_values)
        self.current_t.update(t_values)
        fw = {k: fw_target(k, v, self.S.get(k)) for k, v in t_values.items()}
        self.current_fw.update(fw)
        meas, _ = self.state.positions(self.S)
        self.monitor.set_targets(fw, time.monotonic(), meas)

    def arm(self, *, why: str) -> None:
        """Re-arm after an H: the operator's word, on the floor the table's too; every joint ready."""
        self.require(f"Re-arm ({why}): the runner will send targets again. Arm?", why="operator did not re-arm")
        if self.stage == "floor":
            self.require("FLOOR: is the table raised until it carries the body?",
                         why="the table must carry the body before the next target (PLAN Abort rules)")
        bad = [n for n in L.HIPS_KNEES if self.state.sens.get(n) != "E"]
        _, missing = self.state.positions(self.S)
        if bad or missing:
            raise Refused(f"cannot arm: SENS not E {bad}, no position {missing}: re-home ('rehome')")
        self.link.armed = True
        self.monitor.armed = True
        self.monitor.clear_targets()
        meas, _ = self.state.positions(self.S)
        self.bridge.reset_limit(meas)
        self.recorder.event("armed", why=why, stage=self.stage)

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

    def telemetry_snapshot(self) -> dict:
        now = time.monotonic()
        js = {n: [jr.pos, jr.raw, jr.pwm, jr.en, jr.current, round(now - jr.t, 4)]
              for n, jr in self.state.joints.items() if n in L.HIPS_KNEES}
        return {"joints": js, "age": {r: round(self.state.age(r, now), 4) for r in L.BOARDS},
                "imu": None if self.state.imu is None else [self.state.imu.accel, self.state.imu.gyro,
                                                             self.state.imu.valid]}

    def warm_up(self) -> None:
        """Two forwards on a synthetic Neutral row before the monitor is armed: the first forward on a fresh
        process is slow, and a loop stall on D2's first net step would put an H on a standing robot."""
        torch = self.torch
        a, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([float(self.sh.H_SETTLED)], dtype=torch.float64),
                                    deadband=self.s.deadband)
        c = self.bridge.desired_counts([float(x) for x in a[0]])
        b = ObsBuilder(self.kin, self.pins, period_s=self.period)
        row = b.build(JointState([c[h] for h in L.HIPS], [c[k] for k in L.KNEES]), None, float(self.sh.H_SETTLED))
        times = []
        for _ in range(3):
            t0 = time.monotonic()
            self.net.forward(torch.from_numpy(row)[None, :], torch.tensor([float(self.sh.H_SETTLED)],
                                                                         dtype=torch.float64))
            times.append(time.monotonic() - t0)
        self.recorder.event("warm_up", forward_s=times)
        if times[-1] > 0.5 * self.period:
            self.say(f"WARNING: a net forward takes {times[-1] * 1e3:.0f} ms against a {self.period * 1e3:.0f} ms "
                     "period: lower net_hz")

    def reset_net(self, h: float | None = None) -> None:
        h = float(self.sh.H_SETTLED) if h is None else float(h)
        self.limiter.reset(None, h)
        self.builder.reset()

    # ======================================================================== modes
    def run_mode(self, seconds: float, *, send: bool, h_target: float | None = None, label: str = "run",
                 until=None) -> NetTicker:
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

    def posture_t(self, h: float) -> dict:
        """The posture map at ``h`` through the bridge (zero residual): T per hip / knee."""
        torch = self.torch
        a, _ = self.sh.stand_action(torch.zeros(1, 18), torch.tensor([float(h)], dtype=torch.float64),
                                    deadband=self.s.deadband)
        desired = self.bridge.desired_counts([float(x) for x in a[0]])
        return self.bridge.to_t(desired, stage=self.stage, limit=False, commit=False).t_values

    def hold_mode(self, seconds: float, t_values: dict, *, label: str = "hold", until=None) -> HoldTicker:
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
        self.link.armed = True
        n0 = len(self.state.cal_lines)
        self.link.send_seek()
        self.link.armed = False
        self.recorder.event("seek_sent")
        self.say("C SEEK sent: curling every leg (h = Hold All) ...")

        finished = self.link.krabby_mcu.cal_robot_finished   # DONE, FAIL, ABORTED, ERROR, BUSY ... (the SDK's list)

        def done():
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
        return (self.homes[n] - jr.raw) if n.endswith("HL") else (jr.raw - self.homes[n])

    def neutral(self, *, after_seek: bool = False) -> None:
        """Neutral = the posture map at H_SETTLED (hips T 0.500, knees 1 - 389.5 / S), held until settled.
        From the menu it goes through :meth:`arm` (the re-arm prompt, the floor table question, SENS E); right after
        C SEEK the operator's "Send Neutral now?" is that confirmation."""
        if not after_seek:
            if not self.link.armed:
                self.arm(why="neutral")
        self.monitor.armed = True
        self.link.armed = True
        self.monitor.clear_targets()
        self.bridge.reset_limit()
        t = self.posture_t(float(self.sh.H_SETTLED))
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
        far = {k: round(e, 1) for k, e in errs.items() if abs(e) > self.s.stop_band_edges}
        if far:
            self.stop_and_ask(f"Neutral settled outside the stop band ({self.s.stop_band_edges:g} edges): {far}")
        self.bridge.reset_limit(self.state.positions(self.S)[0])
        self.reset_net()
        self.check_strokes_at_neutral()
        self.recorder.event("neutral", t_values=t, errors=self.tracking_errors())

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

    def start(self) -> None:
        self.connect()
        self.wait_boards()
        self.check_version()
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
        hips past 560 jogged back first (Curl only refuses a knee step while its hip is past 560)."""
        if not (self.checks_ok["boards"] and self.checks_ok["version"]):
            self.wait_boards()
            self.check_version()
        self.require("RE-HOME: is the table at its full 34 in, with the feet clear of the floor at Neutral?",
                     why="the table must be at 34 in to re-home")
        if self.stage != "table":
            self.stage = self.monitor.stage = "table"
            self.recorder.event("stage", stage="table", why="re-home with the feet clear")
            self.say("stage = table for the re-home (feet hang clear); 'stage floor' again before D1")
        self.proc_pass.clear()
        for h in L.HIPS:
            x = self.counts_from_raw(h)
            if x is not None and x > 540:
                self.say(f"{h} estimated at {x:.0f} counts from the last homes (unreliable after a board reset).")
                if self.confirm(f"Is {h}'s femur visibly past level (hip past ~560): jog it back toward 540 now, "
                                "hand on the power cut?"):
                    self.jog_back(h, target=540)
        self.seek()
        self.require("Homed. Send Neutral now?", why="operator stopped before Neutral")
        self.neutral(after_seek=True)

    def jog_back(self, hip: str, *, target: float, pwm: int = -100, max_s: float = 6.0) -> None:
        self.link.armed = True
        try:
            self.link.send_jog(hip, pwm)
            t0 = time.monotonic()
            last = (t0, self.counts_from_raw(hip))
            while time.monotonic() - t0 < max_s:
                self.service()
                x = self.counts_from_raw(hip)
                if x is not None and x <= target:
                    break
                if x is not None and last[1] is not None and abs(x - last[1]) >= 3:
                    last = (time.monotonic(), x)
                elif time.monotonic() - last[0] > 0.5:
                    break
                time.sleep(0.005)
        finally:
            self.tool_h(f"jog back {hip}")
        self.recorder.event("jog_back", hip=hip, counts=self.counts_from_raw(hip))

    # ======================================================================== top level
    def main(self, menu=True) -> None:
        from . import steps  # noqa: PLC0415

        try:
            try:
                self.start()
            except (Abort, StopAndAsk) as exc:
                self.say(f"start sequence stopped: {exc}. Use the menu ('home', 'arm', 'quit').")
            if menu:
                steps.menu(self)
        except Quit:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        try:
            self.ticker = None
            if self.link.sdk.ser is not None:
                self.link.close()        # H first
                self.recorder.event("exit_h")
        finally:
            self.recorder.close()
