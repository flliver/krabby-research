"""Step 8's early-read watcher (site teacher ``scripts/early_watch.py``; CPU only, synthetic files only).

* the queue-log parser and fold: TP's ``T4PIPE <KIND> run=<R> key=value ... <iso>`` lines, the p2a LIVE run dir (last
  wins, a retry's STAGE clears it), the stage / run end rules, START after a run end, other runs and tracebacks ignored,
  a partial trailing line not read;
* the iteration logic: margin while live, no margin once ended, the grace poll, NOT_REACHED;
* the tfevents progress on synthetic event files (written with tensorboard's own RecordWriter): incremental reloads,
  a partial tail record, the lagging required tag, agreement with readout's full reader;
* ``follow`` end to end with an injected sleep that grows the log and the events file;
* the verdict mapping (CONTINUE_RECORDED -> OK; the 6000 read's NS-only STOP_AND_ASK -> REPORT; B5 kept);
* the frozen-file checks (a tampered copy is refused) and the no-pgrep / no-kill source rule.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("tensorboard")
yaml = pytest.importorskip("yaml")

from tensorboard.compat.proto import event_pb2  # noqa: E402
from tensorboard.summary.writer.record_writer import RecordWriter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CAMP = REPO / "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"
SCRIPTS = CAMP / "scripts"
PRE = "Metrics/base_parkour/"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture(scope="module")
def EW():
    return _load(SCRIPTS / "early_watch.py", "site_teacher_early_watch")


def L(kind, text, run="A"):
    return f"T4PIPE {kind} run={run} {text} 2026-10-30T12:00:00"


# ---------------------------------------------------------------------------- the queue log
def test_early_watch_parse_line(EW):
    ev = EW.parse_line(L("LIVE", "stage=p2a run_dir=/x/y_z"))
    assert ev == {"kind": "LIVE", "run": "A", "f": {"run": "A", "stage": "p2a", "run_dir": "/x/y_z"}}
    h = EW.parse_line(L("HALT", "stage=p2a class=LIVE record=halts/p2a.1.json line=None read=None why=x stage=p3a"))
    assert h["kind"] == "HALT" and h["f"]["stage"] == "p2a" and h["f"]["class"] == "LIVE"   # first key wins
    assert EW.parse_line("Traceback (most recent call last):") is None
    assert EW.parse_line("  File \"x.py\", line 3, in <module> stage=p2a") is None
    assert EW.parse_line("") is None and EW.parse_line("T4PIPE") is None
    assert EW.parse_line("T4PIPEX LIVE run=A stage=p2a") is None
    assert EW.parse_line(L("END", "every stage terminal"))["kind"] == "END"


def test_early_watch_complete_lines(EW):
    assert EW.complete_lines("") == []
    assert EW.complete_lines("a\nb\n") == ["a", "b"]
    assert EW.complete_lines("a\nT4PIPE LIVE run=A stage=p2a run_d") == ["a"]      # the fragment waits


def _chain_to_p2a():
    return [L("START", "pid=1"),
            L("STAGE", "stage=s1 kind=driver status=pending"), L("LIVE", "stage=s1 run_dir=/r/s1"),
            L("GATE", "stage=s1 verdict=PASS halt_lines=[]"),
            L("STAGE", "stage=c6x kind=driver status=pending"), L("LIVE", "stage=c6x run_dir=/r/c6x"),
            L("NOTIFY", "stage=c6x PASS with WATCH flags []"),
            L("GATE", "stage=c6x verdict=PASS halt_lines=[]")]


def test_early_watch_queue_state_before_and_during_p2a(EW):
    st = EW.queue_state(_chain_to_p2a(), "A")
    assert not st["started"] and st["run_dir"] is None and st["stage_end"] is None and st["run_end"] is None
    lines = _chain_to_p2a() + [L("STAGE", "stage=p2a kind=driver status=pending")]
    st = EW.queue_state(lines, "A")
    assert st["started"] and st["run_dir"] is None and st["stage_end"] is None
    lines += [L("LIVE", "stage=p2a run_dir=/r/p2a_1"), L("ROW", "stage=p2a row=suite name=x attempt=1"),
              L("NOTIFY", "stage=p2a live watch: x"), "Traceback (most recent call last):",
              L("LIVE", "stage=p2a run_dir=/r/other", run="B"), L("END", "every stage terminal", run="B")]
    st = EW.queue_state(lines, "A")
    assert st["run_dir"] == "/r/p2a_1" and st["stage_end"] is None and st["run_end"] is None
    assert st["other_run_lines"] == 2 and st["live_lines"] == 1


@pytest.mark.parametrize("tail,want", [
    ([L("GATE", "stage=p2a verdict=PASS halt_lines=[]")], "GATE stage=p2a verdict=PASS"),
    ([L("HALT", "stage=p2a class=LIVE record=r why=x")], "HALT stage=p2a class=LIVE"),
    ([L("STAGE", "stage=p3a kind=driver status=pending")], "STAGE stage=p3a started after p2a"),
])
def test_early_watch_queue_state_stage_end(EW, tail, want):
    base = _chain_to_p2a() + [L("STAGE", "stage=p2a kind=driver status=pending"),
                              L("LIVE", "stage=p2a run_dir=/r/p2a_1")]
    st = EW.queue_state(base + tail, "A")
    assert st["stage_end"] == want and st["run_dir"] == "/r/p2a_1"


def test_early_watch_queue_state_run_end_start_and_retry(EW):
    base = _chain_to_p2a() + [L("STAGE", "stage=p2a kind=driver status=pending"),
                              L("LIVE", "stage=p2a run_dir=/r/p2a_1")]
    for k in ("PARKED", "END", "STOPPED"):
        st = EW.queue_state(base + [L(k, "x")], "A")
        assert st["run_end"].startswith(k) and st["stage_end"] is None
    # a HALT on p2a, PARKED, then `continue --retry p2a`: START, STAGE p2a (new attempt), LIVE of the retry dir
    lines = base + [L("HALT", "stage=p2a class=INFRA record=r why=x"), L("PARKED", "open_halts=p2a"),
                    L("START", "pid=2"), L("STAGE", "stage=p2a kind=driver status=halt")]
    st = EW.queue_state(lines, "A")
    assert st["run_end"] is None and st["stage_end"] is None and st["run_dir"] is None and st["started"]
    st = EW.queue_state(lines + [L("LIVE", "stage=p2a run_dir=/r/p2a_2")], "A")
    assert st["run_dir"] == "/r/p2a_2"
    # a halt elsewhere BEFORE p2a starts parks the run: a run end (NOT_REACHED once read)
    st = EW.queue_state(_chain_to_p2a()[:4] + [L("HALT", "stage=c4 class=GATE record=r why=x"),
                                               L("PARKED", "open_halts=c4")], "A")
    assert st["run_end"].startswith("PARKED") and not st["started"]


def test_early_watch_read_queue_missing_and_partial(EW, tmp_path):
    p = tmp_path / "A" / "pipeline_queue.log"
    assert EW.read_queue(p, "A") is None
    p.parent.mkdir()
    p.write_text(L("START", "pid=1") + "\n" + L("STAGE", "stage=p2a kind=driver status=pending") + "\n"
                 + "T4PIPE LIVE run=A stage=p2a run_dir=/r/p2a_tr")
    st = EW.read_queue(p, "A")
    assert st["started"] and st["run_dir"] is None                  # the LIVE fragment is not read yet
    with open(p, "a") as fh:
        fh.write("uncated 2026-10-30T12:00:00\n")
    assert EW.read_queue(p, "A")["run_dir"] == "/r/p2a_truncated"


# ---------------------------------------------------------------------------- the iteration logic
def test_early_watch_decide(EW):
    live = {"started": True, "run_dir": "/r", "stage_end": None, "run_end": None}
    ended = {**live, "stage_end": "GATE stage=p2a verdict=PASS"}
    P = lambda n: {"first": 100, "last": 100 + n - 1, "n_its": n}  # noqa: E731
    W, R, N = EW.WAIT, EW.READ, EW.NOT_REACHED
    assert EW.decide(None, None, 3000, 10, grace_used=False)[0] == W
    assert EW.decide({**live, "started": False, "run_dir": None}, None, 3000, 10, grace_used=False)[0] == W
    assert EW.decide({**live, "run_dir": None}, None, 3000, 10, grace_used=False)[0] == W
    assert EW.decide(live, None, 3000, 10, grace_used=False)[0] == W
    assert EW.decide(live, P(3009), 3000, 10, grace_used=False)[0] == W
    assert EW.decide(live, P(3010), 3000, 10, grace_used=False)[0] == R
    assert EW.decide(live, P(2999), 3000, 0, grace_used=False)[0] == W
    assert EW.decide(live, P(3000), 3000, 0, grace_used=False)[0] == R
    # ended: no margin needed when reached; a grace poll before NOT_REACHED
    assert EW.decide(ended, P(3000), 3000, 10, grace_used=False)[0] == R
    assert EW.decide(ended, P(2999), 3000, 10, grace_used=False)[0] == W
    a, why = EW.decide(ended, P(2999), 3000, 10, grace_used=True)
    assert a == N and "2999" in why and "GATE" in why
    a, why = EW.decide({**ended, "run_dir": None}, None, 3000, 10, grace_used=True)
    assert a == N and "no run dir" in why
    run_end = {**live, "run_end": "PARKED x"}
    assert EW.decide(run_end, P(10), 3000, 10, grace_used=True)[0] == N
    assert EW.decide(run_end, P(3000), 3000, 10, grace_used=True)[0] == R


def test_early_watch_progress_from(EW):
    req = [PRE + "site_metres/trench", PRE + "site_metres/ledge_down"]
    lasts = {req[0]: 3099, req[1]: 3097, PRE + "site_level/flat": 3105}
    p = EW.progress_from(100, lasts, req)
    assert p == {"first": 100, "last": 3097, "n_its": 2998, "lagging_tag_used": True}
    p = EW.progress_from(100, {PRE + "site_level/flat": 3105, req[0]: 3000}, req)   # a required tag missing
    assert p["last"] == 3105 and p["lagging_tag_used"] is False
    assert EW.progress_from(None, lasts, req) is None and EW.progress_from(100, {}, req) is None


# ---------------------------------------------------------------------------- tfevents (synthetic)
def _rec(step, tag, val):
    e = event_pb2.Event(wall_time=1.0e9 + step, step=step)
    e.summary.value.add(tag=tag, simple_value=val)
    b = io.BytesIO()
    RecordWriter(b).write(e.SerializeToString())
    return b.getvalue()


class Events:
    """A synthetic rsl_rl-style events file: per iteration a few Metrics/ tags, site tags included."""

    TAGS = ("Metrics/base_velocity/stand_frac_actual", PRE + "site_metres/trench", PRE + "site_metres/ledge_down",
            PRE + "site_level/flat")

    def __init__(self, run_dir: Path, first: int):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "events.out.tfevents.1793322874.host.1.0"
        self.fh = open(self.path, "wb")
        hdr = io.BytesIO()
        RecordWriter(hdr).write(event_pb2.Event(wall_time=1.0e9, file_version="brain.Event:2").SerializeToString())
        self.fh.write(hdr.getvalue())
        self.next = first

    def write(self, n_its: int, *, partial_tail=False, flush=True):
        for _ in range(n_its):
            for t in self.TAGS:
                self.fh.write(_rec(self.next, t, 0.1))
            self.next += 1
        self.tail = None
        if partial_tail:                   # half of the next iteration's first record
            r = _rec(self.next, self.TAGS[0], 0.1)
            self.fh.write(r[:9])
            self.tail = r[9:]
        if flush:
            self.fh.flush()

    def complete_tail(self):
        self.fh.write(self.tail)
        for t in self.TAGS[1:]:
            self.fh.write(_rec(self.next, t, 0.1))
        self.next += 1
        self.fh.flush()


def test_early_watch_progress_incremental(EW, tmp_path):
    rd = tmp_path / "run"
    ev = Events(rd, first=14996)
    pr = EW.Progress(rd)
    assert pr.poll() is None                                           # header only: no site tags
    ev.write(50)
    p = pr.poll()
    assert p["first"] == 14996 and p["n_its"] == 50 and p["lagging_tag_used"]
    ev.write(25, partial_tail=True)
    assert pr.poll()["n_its"] == 75                                   # the partial record is not read
    ev.complete_tail()
    assert pr.poll()["n_its"] == 76
    full = EW.confirm_reached(rd, 76)
    assert full == {"first": 14996, "n_its": 76, "ok": True}
    assert EW.confirm_reached(rd, 77)["ok"] is False
    assert pr.first == 14996                                           # computed once (full read)


def test_early_watch_follow_reads_at_the_iteration(EW, tmp_path):
    q = tmp_path / "A" / "pipeline_queue.log"
    rd = tmp_path / "logs" / "2026-10-31_00-00-00_seed19_X06_p2a_A15pB"
    script = []

    def grow():
        n = len(script)
        if n == 1:
            q.parent.mkdir(parents=True)
            q.write_text("\n".join(_chain_to_p2a()) + "\n")
        elif n == 2:
            with open(q, "a") as fh:
                fh.write(L("STAGE", "stage=p2a kind=driver status=pending") + "\n")
        elif n == 3:
            grow.ev = Events(rd, first=14996)
            with open(q, "a") as fh:
                fh.write(L("LIVE", f"stage=p2a run_dir={rd}") + "\n")
        elif n >= 4:
            grow.ev.write(40)

    def sleep(s):
        assert s == 60.0
        script.append(s)
        grow()

    res = EW.follow(q, "A", 300, poll_s=60.0, margin=10, max_wait_s=None, sleep=sleep)
    assert res["action"] == EW.READ and res["run_dir"] == str(rd)
    assert res["prog"]["n_its"] >= 310 and res["prog"]["n_its"] - 40 < 310      # the first poll past N + margin
    assert res["prog"]["first"] == 14996


def test_early_watch_follow_not_reached_after_halt(EW, tmp_path):
    q = tmp_path / "A" / "pipeline_queue.log"
    rd = tmp_path / "logs" / "p2a_run"
    ev = Events(rd, first=500)
    ev.write(120)
    q.parent.mkdir(parents=True)
    q.write_text("\n".join(_chain_to_p2a() + [L("STAGE", "stage=p2a kind=driver status=pending"),
                                              L("LIVE", f"stage=p2a run_dir={rd}")]) + "\n")
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 2:                                             # the live kill: HALT + PARKED
            with open(q, "a") as fh:
                fh.write(L("HALT", "stage=p2a class=LIVE record=halts/p2a.1.json why=collapse") + "\n")
                fh.write(L("PARKED", "open_halts=p2a -- pipeline.py continue decides") + "\n")
        if len(calls) > 10:
            raise AssertionError("did not stop")

    res = EW.follow(q, "A", 3000, poll_s=60.0, margin=10, max_wait_s=None, sleep=sleep)
    assert res["action"] == EW.NOT_REACHED and "HALT stage=p2a class=LIVE" in res["why"] and "120" in res["why"]
    assert len(calls) == 3                                              # 2 live polls + 1 grace poll


def test_early_watch_follow_ended_but_reached(EW, tmp_path):
    """Launched late: the stage has already gated, but its tfevents pass N -> the read still happens."""
    q = tmp_path / "A" / "pipeline_queue.log"
    rd = tmp_path / "logs" / "p2a_done"
    Events(rd, first=500).write(305)
    q.parent.mkdir(parents=True)
    q.write_text("\n".join(_chain_to_p2a() + [L("STAGE", "stage=p2a kind=driver status=pending"),
                                              L("LIVE", f"stage=p2a run_dir={rd}"),
                                              L("GATE", "stage=p2a verdict=PASS halt_lines=[]"),
                                              L("STAGE", "stage=p3a kind=driver status=pending")]) + "\n")
    res = EW.follow(q, "A", 300, poll_s=60.0, margin=10, max_wait_s=None,
                    sleep=lambda s: (_ for _ in ()).throw(AssertionError("no sleep expected")))
    assert res["action"] == EW.READ and "ended" in res["why"]


def test_early_watch_follow_max_wait(EW, tmp_path):
    t = [0.0]

    def sleep(s):
        t[0] += s

    res = EW.follow(tmp_path / "nope.log", "A", 3000, poll_s=60.0, margin=10, max_wait_s=600.0, sleep=sleep,
                    clock=lambda: t[0])
    assert res["action"] == EW.NOT_REACHED and "max wait" in res["why"]


# ---------------------------------------------------------------------------- the verdict mapping
def _res(action, events):
    return {"overall": {"action": action, "events": [{"item": i, "action": a} for i, a in events]}}


def test_early_watch_map_verdict(EW):
    assert EW.map_verdict(_res("CONTINUE_RECORDED", []), binding=True) == ("OK", None)
    assert EW.map_verdict(_res("RECORD_NOTIFY", [("stall on trench", "RECORD_NOTIFY")]), binding=True)[0] == \
        "RECORD_NOTIFY"
    ns = _res("STOP_AND_ASK", [("decision-4 NS line", "STOP_AND_ASK"), ("stall on ledge_down", "RECORD_NOTIFY")])
    assert EW.map_verdict(ns, binding=True)[0] == "STOP_AND_ASK"
    v, note = EW.map_verdict(ns, binding=False)                         # the 6000 read: NS is a report
    assert v == "REPORT" and "non-binding" in note
    b5 = _res("STOP_AND_ASK", [("B5 fall line", "STOP_AND_ASK"), ("decision-4 NS line", "STOP_AND_ASK")])
    assert EW.map_verdict(b5, binding=False)[0] == "STOP_AND_ASK"      # B5 binds at 6000 too
    assert EW.map_verdict(_res("STOP_AND_ASK", [("decision-4 NS line", "STOP_AND_ASK")]), binding=False)[0] == \
        "REPORT"
    assert EW.map_verdict({"overall": {"action": "INCOMPLETE", "why": "frozen"}}, binding=True) == \
        ("INCOMPLETE", "frozen")
    assert EW.map_verdict({}, binding=True)[0] == EW.ERROR


def test_early_watch_final_line_format(EW, capsys):
    s = EW.final("EARLY_READ", 3000, "OK", json_path=Path("/a/b/early_3000.json"))
    assert s == "EARLY_READ it=3000 verdict=OK json=/a/b/early_3000.json"
    s = EW.final("EARLY_READ", 3000, "NOT_REACHED", why="HALT stage=p2a class=LIVE; n_its 120 < 3000")
    assert s == "EARLY_READ it=3000 verdict=NOT_REACHED why=HALT_stage=p2a_class=LIVE;_n_its_120_<_3000"
    assert re.fullmatch(r"EARLY_READ it=\d+ verdict=[A-Z_]+ (json|why)=\S+", s)
    assert capsys.readouterr().out.strip().splitlines()[-1] == s


# ---------------------------------------------------------------------------- frozen file, spec, source rules
def test_early_watch_frozen_checks(EW, tmp_path, monkeypatch):
    pr, rec = EW.frozen_problems(3000, run_check=False)
    assert rec["tool_sha256"] == rec["tool_sha256_frozen"]               # early_read.py is the frozen tool
    assert not [p for p in pr if "early_read.py" in p or "sha256" in p and "pinned" in p]
    assert "6000" in rec["read_its"] and rec["binding_read_it"] == 3000
    assert any("read_it 2000" in p for p in EW.frozen_problems(2000, run_check=False)[0])
    assert not any("read_it" in p for p in EW.frozen_problems(2000, run_check=False, validation=True)[0])
    doc = json.loads(EW.FROZEN.read_text())
    doc["sha256"]["early_read.py"] = "0" * 64
    bad = tmp_path / "step8_early_lines.json"
    bad.write_text(json.dumps(doc))
    monkeypatch.setattr(EW, "FROZEN", bad)
    pr, _ = EW.frozen_problems(3000, run_check=False)
    assert any("pinned" in p for p in pr) and any("early_read.py sha256" in p for p in pr)


def test_early_watch_spec_qlog(EW, tmp_path):
    spec = tmp_path / "chain" / "pipeline_site.yaml"
    spec.parent.mkdir()
    spec.write_text(yaml.safe_dump({"schema": 1, "runs": {"A": {"dir": "A"}},
                                    "stages": [{"id": "c6x", "kind": "driver", "iters": 4000},
                                               {"id": "p2a", "kind": "driver", "iters": 8000}]}))
    assert EW.spec_qlog(spec, "A", 3000) == spec.parent.resolve() / "A" / "pipeline_queue.log"
    with pytest.raises(SystemExit):
        EW.spec_qlog(spec, "B", 3000)
    with pytest.raises(SystemExit):
        EW.spec_qlog(spec, "A", 9000)
    real = CAMP / "chain" / "pipeline_site.yaml"
    if real.is_file():
        assert EW.spec_qlog(real, "A", 6000) == (CAMP / "chain" / "A" / "pipeline_queue.log").resolve()


def test_early_watch_lock_refuses_a_second_watcher(EW, tmp_path):
    a, b = EW.Lock(tmp_path / ".x.lock"), EW.Lock(tmp_path / ".x.lock")
    assert a.acquire() is True
    assert b.acquire() is False


def test_early_watch_source_never_pgreps_or_kills(EW):
    text = (SCRIPTS / "early_watch.py").read_text()
    assert re.search(r"""["']pgrep""", text) is None and "os.kill" not in text and "killpg" not in text
    assert "import signal" not in text and "send_signal" not in text and ".terminate(" not in text
    code = re.sub(r"#.*", "", re.sub(r'"""[\s\S]*?"""', "", text))
    assert "pipeline.py" not in code                                   # never runs TP (run / continue)
    assert "isaac" not in code.lower().replace("isaac_venv", "")       # never launches Kit / Isaac
    assert time is not None
