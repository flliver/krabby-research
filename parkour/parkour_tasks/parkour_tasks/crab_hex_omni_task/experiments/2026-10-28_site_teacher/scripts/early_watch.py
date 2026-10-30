#!/usr/bin/env python3
"""Step 8's early-read WATCHER: follow seed A's queue log, wait for site-stage iteration N, run the frozen read.

CPU only (stdlib + the venv's tensorboard / numpy); never launches Kit / Isaac, never runs ``pipeline.py run`` or
``continue``, never kills or signals anything, never uses ``pgrep``.

    early_watch.py --run A --spec chain/pipeline_site.yaml --read-it 3000     the live watcher (a background process)
    early_watch.py --dry-run                                                 the plumbing on pilot-2 (validation map)

WHAT IT DOES (live)
1. Refuses at start (and again right before the read) unless the frozen early lines validate:
   ``step8_early_lines.json`` sha256 = ``FROZEN_SHA256`` (CHARTER 2026-10-30), its ``sha256["early_read.py"]`` = the
   sha256 of ``scripts/early_read.py`` on disk, its ``tool`` is that file, the requested iteration is one of its
   ``read_its``, and ``early_read.py --check-frozen`` exits 0 (every dependency sha256 + the rule).
2. Follows ``<spec dir>/<runs[A].dir>/pipeline_queue.log`` (it may not exist yet: waits). Sentinels are TP's
   ``T4PIPE <KIND> run=<R> <key=value ...> <iso time>`` (``tp_lib.sentinel``). The site stage is the literal stage id
   ``p2a`` (pipeline_site.yaml header). Its run dir is the LAST ``T4PIPE LIVE run=A stage=p2a run_dir=<dir>`` line of
   the current p2a attempt (a later ``STAGE stage=p2a`` -- a retry -- starts a new attempt and waits for its LIVE).
3. Polls that run dir's tfevents every ``--poll-s`` (60 s) with tensorboard's EventAccumulator (the reader of
   ``readout.tf_scalars``), kept open between polls so each poll parses only the new records. The stage's first
   iteration is ``early_read.first_step`` (min step over the ``site_*`` tags, from one full ``readout.tf_scalars``
   read); the progress is ``n_its = last - first + 1`` with ``last`` the smaller of the latest steps of
   ``site_metres/trench`` and ``site_metres/ledge_down`` (the lagging tag). REACHED when ``n_its >= N + margin``
   (``--margin`` 10 its: tfevents is one sequential file, so any record of a later iteration means every record of
   iteration N - 1 is on disk), or ``n_its >= N`` once the stage / run has ended. Before reading, one full
   ``readout.tf_scalars`` read re-confirms ``n_its >= N`` with early_read's own first step.
4. Runs the read exactly as frozen (``step8_early_lines.json`` ``command``), as a subprocess:
   ``early_read.py --run <dir> --read-it N --out results/step8/early_<N>.json`` (CUDA_VISIBLE_DEVICES=""). The read
   truncates the telemetry to relative its < N itself, so iterations past N never change it.
5. Writes ``results/step8/early_<N>.watch.json`` (provenance: run dir, first step, progress, frozen checks, command,
   rc, the tool's action) and prints ONE final sentinel line, then exits 0:

       EARLY_READ it=<N> verdict=<STOP_AND_ASK|REPORT|RECORD_NOTIFY|OK|INCOMPLETE> json=<early_<N>.json>

   ``verdict`` is the tool's ``overall.action`` with CONTINUE_RECORDED written ``OK``. At a non-binding read
   (``read_its`` other than ``rule.read_it``: 6000, "the same computation is a REPORT only") a STOP_AND_ASK that comes
   only from the decision-4 NS line is written REPORT; B5 (PLAN_rev1 Step 8 changes: "At site iteration 3000 (and
   6000) ... One pre-registered line (B5) makes it a stop-and-ask") keeps STOP_AND_ASK. The raw action is kept in the
   watch record.

NOT REACHED. If the queue log shows the p2a stage ended (``GATE stage=p2a``, ``HALT stage=p2a``, or a ``STAGE`` of
another stage after p2a started) or the run ``PARKED`` / ``END`` / ``STOPPED`` before iteration N is reached (one
grace poll re-reads the tfevents after the event), it prints
``EARLY_READ it=<N> verdict=NOT_REACHED why=<...>`` and exits 0. A ``START`` after a run-level end clears it (the queue
was continued). ``--max-wait-h`` (72 h) also ends the watch NOT_REACHED.

OTHER FINAL LINES (exit != 0): ``verdict=REFUSED why=<...>`` (the frozen file does not validate, the out file exists,
another watcher holds the lock) and ``verdict=ERROR why=<...>`` (the read's rc != 0 or its output is missing).

DRY RUN (``--dry-run``): the same follow / poll / read code on pilot-2's run dir mapped as ``early_read.py --validate``
does (read_it 3000 -> 2000, calibration window [1000, 2000) -> [667, 1333), ``--validation``), driven by a synthetic
queue log under ``results/r7/early_watch_dry/`` that appears after one poll and gets its p2a LIVE line after two
(margin 0: the pilot is finished). It checks that the read reproduces ``results/stop1b/r6/early_line_validation.json``
``reads.pilot2`` (verdict, action, per-kind W / T / line / f / s) and prints ``EARLY_READ_DRY it=2000 verdict=...
json=... parity=PASS|FAIL frozen=OK|MISMATCH`` (a distinct prefix, so a grep for ``EARLY_READ it=`` never sees it).
The dry run REPORTS the frozen-file checks (``frozen=``) instead of refusing on them; the live watcher refuses.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                     # 2026-10-28_site_teacher/scripts
CAMP = HERE.parent
ER_PY = HERE / "early_read.py"
FROZEN = CAMP / "step8_early_lines.json"
#: CHARTER 2026-10-30 "Trench-rung decision; CPU deliverables done" / results/stop1b/r6/early_line.md
FROZEN_SHA256 = "3eef9e309aaad2d59c3a9786f56071b0593de0f2767e0021788fddd2bcf11957"
STEP8 = CAMP / "results" / "step8"
DRY_DIR = CAMP / "results" / "r7" / "early_watch_dry"
VALIDATION_RECORD = CAMP / "results" / "stop1b" / "r6" / "early_line_validation.json"
PY = "/home/nickmagus/krabby/isaac_venv/bin/python"
REPO = next(q for q in HERE.parents if (q / "parkour").is_dir() and (q / ".git").exists())

SENTINEL = "T4PIPE"
STAGE = "p2a"                                              # the site stage keeps F19's id (pipeline_site.yaml header)
RUN_ENDS = ("PARKED", "END", "STOPPED")
OUT_SENT, DRY_SENT = "EARLY_READ", "EARLY_READ_DRY"
WAIT, READ, NOT_REACHED = "WAIT", "READ", "NOT_REACHED"
REFUSED, ERROR = "REFUSED", "ERROR"
#: early_read.overall()'s precedence, reused for the non-binding downgrade
RANK = ("STOP_AND_ASK", "REPORT", "RECORD_NOTIFY")
NS_ITEM = "decision-4 NS line"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ER():
    """early_read.py (and through it readout.py as ``ER().RO``), loaded under the names the tests use."""
    return _load(ER_PY, "site_teacher_early_read")


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"early_watch {now_iso()} {msg}", flush=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean(why: str) -> str:
    """A ``why=`` value on one line, no spaces (the sentinel stays one ``key=value`` per token)."""
    return re.sub(r"\s+", "_", str(why).strip())[:300] or "unknown"


# ============================================================================ the queue log (pure)
_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(\S+)")


def parse_line(line: str) -> dict | None:
    """One ``T4PIPE <KIND> run=<R> key=value ... <iso>`` line -> {kind, run, f: {key: value}}; else None (tracebacks,
    blank lines). The FIRST occurrence of a key wins (a HALT's ``why=`` text may carry ``key=value`` words)."""
    tok = line.strip().split(None, 2)
    if len(tok) < 2 or tok[0] != SENTINEL or not re.fullmatch(r"[A-Z_]+", tok[1]):
        return None
    f = {}
    for k, v in _KV.findall(tok[2] if len(tok) > 2 else ""):
        f.setdefault(k, v)
    return {"kind": tok[1], "run": f.get("run"), "f": f}


def complete_lines(text: str) -> list:
    """The complete lines of a file being appended to (a trailing fragment without its newline is not read yet)."""
    if not text:
        return []
    lines = text.split("\n")
    return lines[:-1]                                      # the last element is "" (complete) or a fragment


def queue_state(lines, run: str, stage: str = STAGE) -> dict:
    """Fold the queue log into the watcher's state.

    * ``STAGE stage=<stage>`` starts an attempt (``started``; ``run_dir`` cleared until its LIVE; ``stage_end``
      cleared: a retry);
    * ``LIVE stage=<stage> run_dir=<d>`` sets the run dir (the last one wins);
    * ``GATE`` / ``HALT stage=<stage>``, or ``STAGE`` of another stage after ``stage`` started, end the stage;
    * ``PARKED`` / ``END`` / ``STOPPED`` end the run; a later ``START`` (the queue continued) clears that.
    Lines of another run (``run=`` differs) are counted and ignored."""
    st = {"started": False, "run_dir": None, "live_lines": 0, "stage_end": None, "run_end": None, "n_events": 0,
          "other_run_lines": 0, "last_event": None}
    for ln in lines:
        ev = parse_line(ln)
        if ev is None:
            continue
        if ev["run"] != run:
            st["other_run_lines"] += 1
            continue
        st["n_events"] += 1
        st["last_event"] = ln.strip()
        k, f = ev["kind"], ev["f"]
        sid = f.get("stage")
        if k == "START":
            st["run_end"] = None
        elif k in RUN_ENDS:
            st["run_end"] = f"{k} {ln.strip()}"
        elif k == "STAGE":
            if sid == stage:
                st.update(started=True, run_dir=None, stage_end=None)
            elif st["started"] and st["stage_end"] is None:
                st["stage_end"] = f"STAGE stage={sid} started after {stage}"
        elif k == "LIVE" and sid == stage:
            st["started"] = True
            st["run_dir"] = f.get("run_dir")
            st["live_lines"] += 1
        elif k == "GATE" and sid == stage:
            st["stage_end"] = f"GATE stage={stage} verdict={f.get('verdict')}"
        elif k == "HALT" and sid == stage:
            st["stage_end"] = f"HALT stage={stage} class={f.get('class')}"
    return st


def read_queue(path: Path, run: str, stage: str = STAGE) -> dict | None:
    """``queue_state`` of the log file, or None while the file does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return None
    return queue_state(complete_lines(text), run, stage)


def resolve_run_dir(d: str | None) -> Path | None:
    if not d:
        return None
    p = Path(d)
    return p if p.is_absolute() else REPO / p


# ============================================================================ the iteration logic (pure)
def decide(qs: dict | None, prog: dict | None, read_it: int, margin: int, *, grace_used: bool) -> tuple:
    """(action, why). READ when the run dir's progress has reached ``read_it`` (with ``margin`` while the stage is
    live; without it once the stage / run has ended, since nothing more will be written); NOT_REACHED once the stage /
    run has ended without reaching it AND the grace poll has been used; else WAIT."""
    n = None if prog is None else prog.get("n_its")
    ended = None
    if qs is not None:
        ended = qs.get("stage_end") or qs.get("run_end")
    if n is not None:
        if n >= read_it + margin:
            return READ, f"n_its {n} >= {read_it} + margin {margin}"
        if ended and n >= read_it:
            return READ, f"n_its {n} >= {read_it} and the stage / run ended ({ended})"
    if ended:
        if not grace_used:
            return WAIT, f"ended ({ended}); one grace poll of the tfevents first"
        got = "no run dir" if (qs or {}).get("run_dir") is None else f"n_its {n}"
        return NOT_REACHED, f"{ended}; {got} < {read_it}"
    if qs is None:
        return WAIT, "no queue log yet"
    if not qs.get("started"):
        return WAIT, f"stage {STAGE} not started"
    if qs.get("run_dir") is None:
        return WAIT, f"stage {STAGE} started, no LIVE run_dir yet"
    return WAIT, f"n_its {n} < {read_it} + margin {margin}"


def progress_from(first: int | None, lasts: dict, kinds) -> dict | None:
    """``n_its`` from the stage's first step and the latest step per tag: the lagging required tag when every
    required tag is present (``site_metres/<kind>``), else the latest ``site_*`` step."""
    if first is None or not lasts:
        return None
    req = [lasts[t] for t in kinds if t in lasts]
    last = min(req) if len(req) == len(kinds) and kinds else max(lasts.values())
    return {"first": int(first), "last": int(last), "n_its": int(last) - int(first) + 1,
            "lagging_tag_used": len(req) == len(kinds) and bool(kinds)}


# ============================================================================ tfevents
class Progress:
    """Incremental progress of one run dir: one EventAccumulator per events file, Reload()ed every poll (it parses
    only the records appended since; a partial tail record is picked up once complete). ``first`` comes from one full
    ``readout.tf_scalars`` read (``early_read.first_step``) the first time ``site_*`` tags exist."""

    def __init__(self, run_dir: Path, kinds=("trench", "ledge_down")):
        self.run_dir = Path(run_dir)
        self.pre = ER().RO.PRE + "site_"
        self.req = [ER().RO.PRE + f"site_metres/{k}" for k in kinds]
        self.acc = {}
        self.first = None

    def poll(self) -> dict | None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: PLC0415

        for f in sorted(self.run_dir.glob("events.out.tfevents.*")):
            if str(f) not in self.acc:
                self.acc[str(f)] = EventAccumulator(str(f), size_guidance={"scalars": 1, "tensors": 1,
                                                                           "histograms": 1, "images": 1,
                                                                           "audio": 1, "compressedHistograms": 1})
        lasts = {}
        for ea in self.acc.values():
            try:
                ea.Reload()
            except Exception as e:  # noqa: BLE001 -- a transient read error is a WAIT, said once per poll
                say(f"tfevents reload error ({type(e).__name__}: {e}); retrying next poll")
                continue
            for tag in ea.Tags().get("scalars", []):
                if tag.startswith(self.pre):
                    ev = ea.Scalars(tag)
                    if ev:
                        lasts[tag] = max(lasts.get(tag, -1), int(ev[-1].step))
        if lasts and self.first is None:
            self.first = full_first(self.run_dir)
        return progress_from(self.first, lasts, self.req)


def full_first(run_dir: Path) -> int | None:
    sc = ER().RO.tf_scalars(Path(run_dir), prefix=ER().RO.PRE + "site_")
    try:
        return ER().first_step(sc)
    except ValueError:
        return None


def confirm_reached(run_dir: Path, read_it: int) -> dict:
    """The full-read re-check before the read, with readout's reader and early_read's own first step / n_its
    (early_read returns INCOMPLETE when ``n_its < read_it``)."""
    sc = ER().RO.tf_scalars(Path(run_dir), prefix="Metrics/")
    first = ER().first_step(sc)
    n_its = max(int(max(s)) for s, _v in sc.values() if len(s)) - first + 1
    return {"first": first, "n_its": n_its, "ok": n_its >= read_it}


# ============================================================================ the frozen file
def frozen_problems(read_it: int, *, run_check: bool = True, validation: bool = False) -> tuple:
    """(problems, record): the watcher's checks of step8_early_lines.json before any read (``validation``: the dry
    run's mapped read_it is not a frozen read_its entry; every sha256 check still applies)."""
    pr, rec = [], {"file": str(FROZEN)}
    if not FROZEN.is_file():
        return [f"{FROZEN} missing"], rec
    rec["sha256"] = sha256_file(FROZEN)
    if rec["sha256"] != FROZEN_SHA256:
        pr.append(f"step8_early_lines.json sha256 {rec['sha256'][:12]} != pinned {FROZEN_SHA256[:12]}")
    try:
        doc = json.loads(FROZEN.read_text())
    except (OSError, ValueError) as e:
        return pr + [f"step8_early_lines.json unreadable: {e}"], rec
    want = (doc.get("sha256") or {}).get("early_read.py")
    rec["tool_sha256"] = sha256_file(ER_PY)
    rec["tool_sha256_frozen"] = want
    if want != rec["tool_sha256"]:
        pr.append(f"early_read.py sha256 {rec['tool_sha256'][:12]} != frozen {str(want)[:12]}")
    tool = doc.get("tool")
    if not tool or Path(tool).resolve() != ER_PY.resolve():
        pr.append(f"frozen tool {tool} is not {ER_PY}")
    if not validation and str(read_it) not in (doc.get("read_its") or {}):
        pr.append(f"read_it {read_it} not in the frozen read_its {sorted(doc.get('read_its') or {})}")
    rec["binding_read_it"] = (doc.get("rule") or {}).get("read_it")
    rec["read_its"] = doc.get("read_its")
    if run_check:
        r = subprocess.run([PY, "-B", str(ER_PY), "--check-frozen"], capture_output=True, text=True,
                           env=cpu_env(), cwd=str(CAMP))
        rec["check_frozen"] = {"rc": r.returncode, "stdout": r.stdout.strip()[-600:], "stderr": r.stderr.strip()[-600:]}
        if r.returncode != 0:
            pr.append(f"early_read.py --check-frozen rc {r.returncode}: {r.stdout.strip()[-200:]}")
    return pr, rec


def cpu_env() -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# ============================================================================ verdict mapping (pure)
def map_verdict(res: dict, *, binding: bool) -> tuple:
    """(verdict, note) from early_read's output: ``overall.action`` (CONTINUE_RECORDED -> OK); at a non-binding
    read, a STOP_AND_ASK that only the decision-4 NS line raised is REPORT (the frozen read_its)."""
    ov = res.get("overall") or {}
    act = ov.get("action")
    if act is None:
        return ERROR, "no overall.action in the read"
    if act == "INCOMPLETE":
        return "INCOMPLETE", ov.get("why") or res.get("why") or "INCOMPLETE"
    note = None
    if not binding and act == "STOP_AND_ASK":
        evs = []
        for e in ov.get("events") or []:
            a = e.get("action")
            if a == "STOP_AND_ASK" and str(e.get("item", "")).startswith(NS_ITEM):
                a = "REPORT"
            evs.append(a)
        act = next((a for a in RANK if a in evs), "CONTINUE_RECORDED")
        note = "non-binding read: the decision-4 NS line is a REPORT here (step8_early_lines.json read_its)"
    return ("OK" if act == "CONTINUE_RECORDED" else act), note


# ============================================================================ the watch
class Lock:
    """One watcher per output file (an flock; released when the process exits). Never pgrep."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fh = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(f"{os.getpid()} {now_iso()}\n")
        self.fh.flush()
        return True


def final(prefix: str, read_it: int, verdict: str, *, json_path=None, why=None, extra: str = "") -> str:
    s = f"{prefix} it={read_it} verdict={verdict}"
    if json_path is not None:
        s += f" json={json_path}"
    if why is not None:
        s += f" why={_clean(why)}"
    if extra:
        s += " " + extra
    print(s, flush=True)
    return s


def follow(qlog: Path, run: str, read_it: int, *, poll_s: float, margin: int, max_wait_s: float | None,
           heartbeat_s: float = 1800.0, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Follow the queue log and the p2a run dir until READ or NOT_REACHED. Returns {action, why, run_dir, prog,
    qs}. One poll per ``poll_s`` (no busy loop)."""
    t0 = clock()
    cur_rd, prog_obj, last_say, grace_used, last_hb = None, None, None, False, -1e18
    while True:
        qs = read_queue(qlog, run)
        rd = resolve_run_dir(qs.get("run_dir")) if qs else None
        if rd != cur_rd:                                   # a LIVE line, or a new attempt (STAGE p2a clears it)
            say(f"p2a run_dir {rd}" + ("" if cur_rd is None else f" (was {cur_rd})"))
            cur_rd, prog_obj, grace_used = rd, None, False
        if cur_rd is not None and prog_obj is None and cur_rd.is_dir():
            prog_obj = Progress(cur_rd)
        prog = prog_obj.poll() if prog_obj is not None else None
        action, why = decide(qs, prog, read_it, margin, grace_used=grace_used)
        if action != WAIT:
            return {"action": action, "why": why, "run_dir": None if rd is None else str(rd), "prog": prog, "qs": qs}
        grace_used = bool((qs or {}).get("stage_end") or (qs or {}).get("run_end"))
        if max_wait_s is not None and clock() - t0 > max_wait_s:
            return {"action": NOT_REACHED, "why": f"max wait {max_wait_s / 3600:.1f} h elapsed; last: {why}",
                    "run_dir": None if rd is None else str(rd), "prog": prog, "qs": qs}
        if why != last_say or clock() - last_hb >= heartbeat_s:
            say(f"WAIT {why}")
            last_say, last_hb = why, clock()
        sleep(poll_s)


def run_read(cmd: list, log_path: Path) -> int:
    say("read: " + " ".join(cmd))
    with open(log_path, "a") as lf:
        lf.write(f"# {now_iso()} {' '.join(cmd)}\n")
        lf.flush()
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=cpu_env(), cwd=str(CAMP))
    return r.returncode


def watch(a) -> int:
    prefix = DRY_SENT if a.dry_run else OUT_SENT
    R = a.read_it
    out = Path(a.out) if a.out else (STEP8 / f"early_{R}.json")
    rec_path = out.with_name(out.stem + ".watch.json")
    log_path = out.with_name(out.stem + ".read.log")
    lock = Lock(out.with_name(f".{out.stem}.watch.lock"))
    if not lock.acquire():
        final(prefix, R, REFUSED, why=f"another watcher holds {lock.path}")
        return 2
    if out.exists() and not a.overwrite:
        final(prefix, R, REFUSED, why=f"{out} exists (keep the record; pass --out or --overwrite)")
        return 2
    pr, frec = frozen_problems(R, validation=a.dry_run)
    if pr and not a.dry_run:
        final(prefix, R, REFUSED, why="frozen file: " + "; ".join(pr))
        return 2
    if pr:                             # the dry run proves the plumbing; the frozen state is reported, not enforced
        say("DRY RUN: the frozen file does NOT validate (a live watcher would refuse): " + "; ".join(pr))
    # the dry run maps the binding 3000 read onto pilot-2's 2000 (early_read --validate's mapping)
    binding = bool(a.dry_run) or R == frec.get("binding_read_it")
    say(f"start: run {a.run} qlog {a.qlog} read_it {R} ({'binding' if binding else 'non-binding'}) margin "
        f"{a.margin} poll {a.poll_s}s; frozen {'MISMATCH (dry run)' if pr else 'OK'} (sha256 "
        f"{str(frec.get('sha256'))[:12]}, tool {str(frec.get('tool_sha256'))[:12]})")
    rec = {"schema": "site_step8_early_watch_v1", "started": now_iso(), "pid": os.getpid(), "run": a.run,
           "spec": None if a.spec is None else str(a.spec), "queue_log": str(a.qlog), "read_it": R,
           "binding": binding, "margin": a.margin, "poll_s": a.poll_s, "dry_run": bool(a.dry_run),
           "frozen_at_start": frec, "out": str(out)}
    fol = follow(Path(a.qlog), a.run, R, poll_s=a.poll_s, margin=a.margin,
                 max_wait_s=None if a.max_wait_h is None else a.max_wait_h * 3600.0)
    rec.update(follow={k: fol[k] for k in ("action", "why", "run_dir", "prog")},
               queue_state=fol["qs"], followed_until=now_iso())
    if fol["action"] == NOT_REACHED:
        write_json(rec_path, {**rec, "verdict": NOT_REACHED})
        final(prefix, R, NOT_REACHED, why=fol["why"])
        return 0
    rd = Path(fol["run_dir"])
    conf = confirm_reached(rd, R)
    rec["confirm"] = conf
    if not conf["ok"]:                 # cannot happen when the incremental reader agrees with the full read
        write_json(rec_path, {**rec, "verdict": ERROR})
        final(prefix, R, ERROR, why=f"full re-read n_its {conf['n_its']} < {R} after the incremental read said "
                                    f"{fol['why']}")
        return 1
    pr, frec2 = frozen_problems(R, validation=a.dry_run)
    rec["frozen_at_read"] = frec2
    rec["frozen_problems_at_read"] = pr
    if pr and not a.dry_run:
        write_json(rec_path, {**rec, "verdict": REFUSED})
        final(prefix, R, REFUSED, why="frozen file at read time: " + "; ".join(pr))
        return 2
    cmd = [PY, "-B", str(ER_PY), "--run", str(rd), "--read-it", str(R)]
    if a.dry_run:
        cmd += ["--validation", "--window", "667", "1333", "--label", "early_watch_dry_pilot2"]
    cmd += ["--out", str(out)]
    t = time.time()
    rc = run_read(cmd, log_path)
    rec.update(command=cmd, rc=rc, read_s=round(time.time() - t, 1), read_log=str(log_path))
    if rc != 0 or not out.is_file():
        write_json(rec_path, {**rec, "verdict": ERROR})
        final(prefix, R, ERROR, why=f"early_read rc {rc}; out {'present' if out.is_file() else 'missing'}; see "
                                    f"{log_path}")
        return 1
    res = json.loads(out.read_text())
    verdict, note = map_verdict(res, binding=binding)
    rec.update(tool_action=(res.get("overall") or {}).get("action"), tool_events=(res.get("overall") or {}).get(
        "events"), ns_verdict=(res.get("ns_line") or {}).get("verdict"), verdict=verdict, verdict_note=note,
        out_sha256=sha256_file(out), finished=now_iso())
    extra = ""
    if a.dry_run:
        par = dry_parity(res)
        rec["dry_parity"] = par
        extra = f"parity={'PASS' if par['pass'] else 'FAIL'} frozen={'MISMATCH' if pr else 'OK'}"
    write_json(rec_path, rec)
    say(f"read done: tool action {rec['tool_action']}, NS {rec['ns_verdict']}, events "
        f"{[e.get('item') for e in rec['tool_events'] or []]}; watch record {rec_path}")
    final(prefix, R, verdict, json_path=out, extra=extra)
    return 0


def write_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    os.replace(tmp, p)


# ============================================================================ dry run
def dry_parity(res: dict) -> dict:
    """The dry read against the recorded validation read of pilot-2 (same tool, same mapping, deterministic seeds)."""
    want = json.loads(VALIDATION_RECORD.read_text())["reads"]["pilot2"]
    got_k = (res.get("ns_line") or {}).get("kinds") or {}
    diffs = []
    for k, w in want["kinds"].items():
        g = got_k.get(k) or {}
        for f in ("W_obs", "T_obs", "line_m", "flat_share", "s_fit", "status"):
            a, b = w.get(f), g.get(f)
            same = (a == b) if not (isinstance(a, float) and isinstance(b, float)) else math.isclose(a, b, rel_tol=0,
                                                                                                  abs_tol=1e-12)
            if not same:
                diffs.append({"kind": k, "field": f, "recorded": a, "dry": b})
    ok_v = (res.get("ns_line") or {}).get("verdict") == want["verdict"]
    ok_a = (res.get("overall") or {}).get("action") == want["overall"]["action"]
    return {"record": str(VALIDATION_RECORD), "verdict": [want["verdict"], (res.get("ns_line") or {}).get("verdict")],
            "action": [want["overall"]["action"], (res.get("overall") or {}).get("action")], "diffs": diffs,
            "pass": ok_v and ok_a and not diffs}


def dry_run(a) -> int:
    pilot2 = ER().PILOT2
    if not pilot2.is_dir():
        final(DRY_SENT, 2000, REFUSED, why=f"pilot-2 run dir {pilot2} missing")
        return 2
    DRY_DIR.mkdir(parents=True, exist_ok=True)
    qlog = DRY_DIR / "A" / "pipeline_queue.log"
    for p in (qlog, DRY_DIR / "early_2000.json", DRY_DIR / "early_2000.watch.json", DRY_DIR / "early_2000.read.log"):
        if p.exists():
            p.unlink()                                     # the dry run's own synthetic files only
    qlog.parent.mkdir(parents=True, exist_ok=True)

    def feeder():
        # the log does not exist for one poll, then the queue starts, then p2a's LIVE appears (TP's line format)
        time.sleep(1.5 * a.poll_s)
        with open(qlog, "a") as fh:
            fh.write(f"T4PIPE START run=A pid=0 {now_iso()}\n")
            fh.write(f"T4PIPE STAGE run=A stage=c6x kind=driver status=pending {now_iso()}\n")
            fh.write(f"T4PIPE LIVE run=A stage=c6x run_dir=/nonexistent/c6x {now_iso()}\n")
            fh.write(f"T4PIPE GATE run=A stage=c6x verdict=PASS halt_lines=[] {now_iso()}\n")
            fh.write(f"T4PIPE STAGE run=A stage=p2a kind=driver status=pending {now_iso()}\n")
        time.sleep(1.0 * a.poll_s)
        with open(qlog, "a") as fh:
            fh.write(f"T4PIPE LIVE run=A stage=p2a run_dir={pilot2} {now_iso()}\n")

    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    a.run, a.qlog, a.read_it, a.margin, a.out, a.overwrite = "A", qlog, 2000, 0, DRY_DIR / "early_2000.json", True
    a.max_wait_h = a.max_wait_h if a.max_wait_h is not None else 0.25
    return watch(a)


# ============================================================================ CLI
def spec_qlog(spec: Path, run: str, read_it: int) -> Path:
    import yaml  # noqa: PLC0415

    d = yaml.safe_load(Path(spec).read_text())
    runs = d.get("runs") or {}
    if run not in runs:
        raise SystemExit(f"no run {run!r} in {spec} (known: {sorted(runs)})")
    st = {s["id"]: s for s in d.get("stages") or []}
    if STAGE not in st or st[STAGE].get("kind") != "driver":
        raise SystemExit(f"{spec}: no driver stage {STAGE!r}")
    if int(st[STAGE].get("iters") or 0) < read_it:
        raise SystemExit(f"{spec}: stage {STAGE} trains {st[STAGE].get('iters')} its < read_it {read_it}")
    return Path(spec).resolve().parent / runs[run]["dir"] / "pipeline_queue.log"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=None, help="the chain run name (A)")
    ap.add_argument("--spec", type=Path, default=None, help="the chain spec (chain/pipeline_site.yaml)")
    ap.add_argument("--read-it", type=int, default=None, help="the read iteration, relative to the site stage (3000 "
                                                              "binding, 6000 report)")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--margin", type=int, default=10, help="its past read_it before reading while the stage is live")
    ap.add_argument("--max-wait-h", type=float, default=72.0)
    ap.add_argument("--out", type=Path, default=None, help="default results/step8/early_<it>.json")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="the plumbing on pilot-2 (validation mapping)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.dry_run:
        if a.poll_s == 60.0:
            a.poll_s = 1.0
        a.spec = None
        return dry_run(a)
    if not (a.run and a.spec and a.read_it):
        ap.error("--run, --spec and --read-it are needed (or --dry-run)")
    if a.read_it <= 0:
        ap.error("--read-it must be > 0")
    a.qlog = spec_qlog(a.spec, a.run, a.read_it)
    return watch(a)


if __name__ == "__main__":
    raise SystemExit(main())
