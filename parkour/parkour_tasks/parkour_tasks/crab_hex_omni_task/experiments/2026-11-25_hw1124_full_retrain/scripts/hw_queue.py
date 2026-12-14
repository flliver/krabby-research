#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 4: the ONE detached queue runner of the post-T* chain (GPU-queue-chaining rule:
one runner, log sentinels, never ``pgrep -f``). It decides only what PLAN "Rules" decide (``hw_chain.decide_*``),
writes every decision to ``results/<run>/decisions.json`` + one ``notify.jsonl`` line, and HOLDS on a stop (exit 4):
nothing restarts without the parent (``run --ack <stop id>``, optionally ``--resolve STAGE=ACTION``).

    hw_queue.py config --spec SPEC --run RUN [--dry-mode short]
                                                  build + write results/<run>/chain_config.json (once) and the envs;
                                                  --dry-mode short = CHARTER D16's short post-T* dry on RUN's own T*
                                                  (chain id <RUN>_sd: one row per family, every branch forced, the
                                                  reader verdicts one row cannot give injected and recorded)
    hw_queue.py init-dry                          write the dry pass's INJECT.json (dry configs only)
    hw_queue.py plan                              the stage list (nothing runs)
    hw_queue.py status                            the state, the last decision, a held stop
    hw_queue.py run [--ack ID] [--resolve STAGE=ACTION ...] [--only STAGE]   (detached: hw_queue_launch.sh)
    hw_queue.py control tctl                      while the queue is HELD at g1 only: the lazy TCTL arm (train +
                                                  policy add + rows, exactly st_tctl) as evidence for the parent's
                                                  answer; records no decision and leaves the held stop as it is
                                                  (detached: hw_queue_launch.sh CONFIG control tctl)

``$HWC_CONFIG`` names the config for ``run`` / ``plan`` / ``status`` / ``init-dry``. Every Isaac stage is a reused
launcher that caps its own memory (rsd_train / rt_train: systemd-run scope MemoryMax=48G; gate_row.sh / distill.sh /
the DAgger and row launchers: their own scopes) and waits while another Isaac process runs; the runner also waits
before each GPU stage (rsd_launch.busy: distill.sh's patterns over ``ps -ww``, never pgrep).

STAGES (PLAN step 4; PLAN Shape rows 2-5):
  tstar_check  D13: T* stable < 90 kg (or none) -> stop
  envs         hw_envs.py: TDR / TCTL / RT / distill envs from T*'s own stage env
  rsd_pin      rsd_gate.py pin (the chain's RSD results)                 refarm  T*'s G1 reference rows
  train_tdr    rsd_train.py --arm dr (T* + 3000 its, DR 0.6:1.35:12000) -> heads.tdr; the env it wrote == generated
  g1_rows      rsd_gate.py g1 + closing                                  g1     read -> decide_g1 (es3 / TCTL / stop)
  rt_prep      hw_rt.py rows-doc + pin                                   rt_baseline  TDR es3 kind rows + retention
  rt_freeze    make_thresholds.py on this TDR -> decide_rt_freeze (STOP-0, D10)
  rt_train     TDR + 1010 its on RT_train.env (rt_short_train.py)       rt_pool  +~500 / +~1000 candidates
  rt_screen    candidates + TDR at es1-2 on the D10 bands + suite        rt_pick  decide_pick (D14 -> TDR fallback)
  rt_confirm   fresh es5-8 rows (pick + TDR) -> readout.gates -> decide_rt_confirm (D11 fallback, HALT_R rule)
  distill      the teacher on its distill env, 5000 its, 192 envs, seed 19
  selection    rsd_gate.py sel (Task 4's rule) -> decide_selection (HALT -> stop)
  student_rows P2's N rows, student + teacher                           student_read  decide_student_n
  student_watch  slopes / ledge_down WATCH (main line, an RT teacher only; report)
  stand_*      p2_stand beside the teacher: preflight, REFS, controls (HOLD, R as R_h), lazy R_h rows, R_h table,
               SN train, SH train, SN rows, SH table, SH rows, SN read, SH read (decide_stand)
  fallback_*   DRY PASS ONLY (INJECT rt_confirm G_FAIL_ALSO): the TDR fallback line distill -> selection -> SN

SHORT DRY (CHARTER D16; ``dry_mode: short``): the stage list is the full dry's; every row launcher keeps ONE row per row
family; where the reader then gives no verdict (``hw_chain.not_a_verdict``) the queue (G1, the RT confirm, the student N,
the stand gate reads) or the reader wrapper (the RT freeze / pick: hw_rt.py; the selections: hw_p2.py) injects
``hw_chain.SHORT_INJECT``'s verdict and records it (``hw_chain.record_injected``) -- check D of hw_dry_check.py accepts
an injected verdict only through that record. INJECT.json's forced branches run on top, as in the full dry.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402
import hw_envs as E  # noqa: E402

RSD_SCRIPTS = H.RSD_CAMP / "scripts"
RSD_GATE = RSD_SCRIPTS / "rsd_gate.py"
RSD_TRAIN = RSD_SCRIPTS / "rsd_train.py"
HW_RT = HERE / "hw_rt.py"
HW_P2 = HERE / "hw_p2.py"
BUSY_POLL_S = 60
#: p2_stand's own dependency order (its QUEUE_ORDER) plus the chain's controls / R_h table up front: SH warm-starts from
#: the SN head and rsd_stand.step_sh_train needs the SN gate (PASS / WATCH / re-anchored / accepted), so sn_rows and
#: sn_read come before sh_train
STAND_STEPS = ("preflight", "refs", "controls", "rh_rows", "rh_table", "sn_train", "sn_rows", "sn_read", "sh_train",
               "sh_table", "sh_rows", "sh_read")
GPU_STAGES = {"refarm", "train_tdr", "g1_rows", "tctl", "rt_baseline", "rt_train", "rt_screen", "rt_confirm",
              "distill", "selection", "student_rows", "student_watch", "fallback_distill", "fallback_selection",
              *(f"stand_{s}" for s in STAND_STEPS if s not in ("preflight", "sn_read", "sh_read")),
              *(f"fallback_stand_{s}" for s in ("refs", "sn_train", "sn_rows"))}
DEFAULT_INJECT = {"g1": ["TCTL_DUE", "NOT_PASS"], "rt_confirm": ["G_FAIL_ALSO"],
                  "stand": {"sn_read": "HALT", "sh_read": "HALT"}}


class Hold(Exception):
    """A decide-record-notify stop: the queue holds (exit 4) until the parent acknowledges it. ``recorded``: the
    decision is already in decisions.json (a rule's stop); otherwise the handler records it (an infra stop)."""

    def __init__(self, stage: str, why: str, recorded: bool = False):
        super().__init__(why)
        self.stage, self.why, self.recorded = stage, why, recorded


# ============================================================================== the run context
class Ctx:
    def __init__(self, cfg_path: Path):
        self.cfg_path = Path(cfg_path)
        self.cfg = H.load_config(self.cfg_path, required=True)
        self.res = Path(self.cfg["results"]["root"])
        self.out = Path(self.cfg["out"]["queue"])
        self.state_path = self.res / "queue_state.json"
        self.state = H.read_json(self.state_path, {"run": self.cfg["run"], "done": {}, "stop": None, "overrides": {},
                                                   "injected": [], "events": []})
        self.out.mkdir(parents=True, exist_ok=True)
        self.res.mkdir(parents=True, exist_ok=True)
        self.log = self.out / "queue.log"

    def reload(self) -> dict:
        self.cfg = H.load_config(self.cfg_path, required=True)
        return self.cfg

    def save(self) -> None:
        H.write_json_atomic(self.state_path, self.state)

    def say(self, kind: str, msg: str) -> None:
        line = f"HWQ {kind} {msg} {H.now()}"
        with open(self.log, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    def env(self, **extra) -> dict:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "TP_", "RSD_", "RT_TP_", "RTQ_"))}
        env.update({"HWC_CONFIG": str(self.cfg_path), "PYTHONDONTWRITEBYTECODE": "1"})
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def run(self, stage: str, argv: list, **env) -> int:
        logd = self.out / "stages"
        logd.mkdir(parents=True, exist_ok=True)
        log = logd / f"{stage}.log"
        with open(log, "a") as fh:
            fh.write(f"### {H.now()} {' '.join(map(str, argv))}\n")
            fh.flush()
            rc = subprocess.run([str(a) for a in argv], env=self.env(**env), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=str(H.W)).returncode
        self.say("RC", f"{stage} rc={rc} log={log}")
        return rc

    def tail(self, stage: str, n: int = 4000) -> str:
        p = self.out / "stages" / f"{stage}.log"
        return p.read_text(errors="replace")[-n:] if p.is_file() else ""

    def last_line(self, stage: str, prefix: str) -> str | None:
        """The last line starting with ``prefix`` in the stage log's LATEST invocation (after its last ``### `` header),
        whole: a gate's END note lists its HALT lines and can run past any fixed tail (S5_stand_sh_read, 4473 chars)."""
        p = self.out / "stages" / f"{stage}.log"
        lines = p.read_text(errors="replace").splitlines() if p.is_file() else []
        start = max((i for i, ln in enumerate(lines) if ln.startswith("### ")), default=-1) + 1
        return next((ln for ln in reversed(lines[start:]) if ln.startswith(prefix)), None)

    # ---- decisions
    def decide(self, stage: str, dec: dict, inputs: dict | None = None) -> dict:
        ov = (self.state.get("overrides") or {}).get(stage)
        if ov:
            dec = dict(dec, action=ov, overridden=True, why=f"{dec.get('why')} -- RESOLVED BY THE PARENT: {ov}",
                       by="parent")
        ent = H.record(self.cfg, stage, dec, inputs=inputs)
        self.state.setdefault("decisions", []).append({"n": ent["n"], "stage": stage, "action": dec["action"]})
        self.save()
        self.say("DECIDE", f"{stage} {dec['action']} -- {dec.get('why')}")
        if dec["action"] == "stop":
            raise Hold(stage, dec.get("why") or "stop", recorded=True)
        return dec

    def injected(self, stage: str, kind: str) -> bool:
        """Dry configs only: results/<run>/INJECT.json forces a branch once per (stage, kind)."""
        if not self.cfg.get("dry"):
            return False
        inj = H.read_json(self.res / "INJECT.json", {}) or {}
        key = f"{stage}:{kind}"
        if kind in (inj.get(stage) or []) and key not in self.state["injected"]:
            self.state["injected"].append(key)
            self.save()
            self.say("INJECT", key)
            return True
        return False

    def inject_listed(self, stage: str, kind: str) -> bool:
        if not self.cfg.get("dry"):
            return False
        inj = H.read_json(self.res / "INJECT.json", {}) or {}
        return kind in (inj.get(stage) or [])


# ============================================================================== guards
def busy() -> list:
    sys.path.insert(0, str(RSD_SCRIPTS))
    import rsd_launch as RL  # noqa: PLC0415

    return RL.busy(exclude=(os.getpid(), os.getppid()))


def wait_idle(ctx: Ctx, stage: str) -> None:
    waited = 0
    while True:
        b = busy()
        if not b:
            return
        if waited % 1800 == 0:
            ctx.say("WAIT", f"{stage}: another Isaac process runs: {b[0][1][:160]}")
        if (ctx.res / "STOP_QUEUE").exists():
            raise Hold(stage, "STOP_QUEUE while waiting")
        time.sleep(BUSY_POLL_S)
        waited += BUSY_POLL_S


def elapsed_h(ctx: Ctx) -> float:
    st = H.read_json(Path(ctx.cfg["pipeline_dir"]) / "pipeline_state.json") or {}
    t0 = st.get("created")
    if not t0:
        return 0.0
    try:
        return (datetime.datetime.now() - datetime.datetime.fromisoformat(str(t0))).total_seconds() / 3600.0
    except ValueError:
        return 0.0


def budget(ctx: Ctx, stage: str) -> None:
    """PLAN Rules: stop when elapsed + the remaining stages (+ the lazy TCTL arm once G1 called it due) pass 90 h."""
    if ctx.cfg.get("dry"):
        return
    order = [s for s, _f in stage_list(ctx)]
    extra = H.TCTL_H if (ctx.state.get("tctl_due") and not (ctx.cfg.get("heads") or {}).get("tctl")) else 0.0
    dec = H.decide_budget(elapsed_h(ctx), stage, extra, order)
    if dec["action"] == "stop":
        ctx.decide(f"budget:{stage}", dec)


# ============================================================================== heads
def ckpt_head(path: Path, run_dir: Path | None = None, **extra) -> dict:
    f = H.checkpoint_facts(path)
    return {"ckpt": str(path), "sha256": H.sha256_file(path), "iter": f["iter"], "counter": f["counter"],
            "learning_rate": f["learning_rate"], "run_dir": str(run_dir or Path(path).parent), **extra}


def run_dir_of(name: str, experiment: str = "crab_hex_omni_teacher") -> Path | None:
    base = H.W / "parkour" / "logs" / "rsl_rl" / experiment
    hits = sorted(d for d in base.glob(f"*_{name}") if d.is_dir() and H.TAG_RE.match(d.name))
    return hits[-1] if len(hits) == 1 else None


def suite_slots(ctx: Ctx, sha: str, prefix: str) -> dict:
    return H.suite_slots(ctx.cfg, sha, prefix)


# ============================================================================== the stages
def st_tstar_check(ctx: Ctx) -> None:
    ctx.decide("tstar_check", H.decide_tstar(ctx.cfg), {"tstar": ctx.cfg["tstar"]})


def st_envs(ctx: Ctx) -> None:
    files = E.generate(ctx.cfg, write=True)
    ctx.say("DONE", f"envs {[str(p) for p, _t in files.values()]}")


def st_rsd_pin(ctx: Ctx) -> None:
    if ctx.run("rsd_pin", [H.PY, "-B", "-I", RSD_GATE, "pin"]) != 0:
        raise Hold("rsd_pin", f"rsd_gate pin refused: {ctx.tail('rsd_pin', 600)}")


def _gate(ctx: Ctx, stage: str, *args) -> None:
    rc = ctx.run(stage, [H.PY, "-B", "-I", RSD_GATE, *args])
    if rc != 0:
        raise Hold(stage, f"rsd_gate {' '.join(map(str, args))} rc={rc}: {ctx.tail(stage, 600)}")


def _train(ctx: Ctx, stage: str, arm: str, name: str, role_key: str) -> dict:
    cfg = ctx.cfg
    ts = cfg["tstar"]
    argv = [H.PY, "-I", "-B", RSD_TRAIN, "--arm", arm, "--name", name, "--checkpoint", ts["ckpt"], "--env-file",
            ts["distill_env"], "--iterations", cfg["iters"][role_key], "--num-envs", cfg["num_envs"], "--seed",
            cfg["seed"], "--wait-idle"]
    if arm == "dr":
        argv += ["--dr", cfg["tdr_dr"]]
    if cfg.get("dry"):
        argv.append("--hwc-dry")
    rc = ctx.run(stage, argv)
    if rc != 0:
        raise Hold(stage, f"rsd_train {name} rc={rc} (see {cfg['out']['rsd']}/train/{name}.log)")
    rd = run_dir_of(name)
    final = H.final_iteration(int(ts["iteration"]), int(cfg["iters"][role_key]))
    ck = rd / f"model_{final}.pt" if rd else None
    if ck is None or not ck.is_file():
        raise Hold(stage, f"no single run dir *_{name} with model_{final}.pt")
    # the env rsd_train composed and recorded must be the generator's (TDR / TCTL continue T*'s OWN stage env)
    got = Path(cfg["envs"]["rsd"]) / f"{name}.train.env"
    want = Path(cfg["envs"]["rsd"]) / f"{name}.expected.train.env"
    if not got.is_file() or not want.is_file() or got.read_text() != want.read_text():
        raise Hold(stage, f"{got} differs from the generated {want} (hw_envs.py)")
    return ckpt_head(ck, rd, name=name)


def st_train_tdr(ctx: Ctx) -> None:
    if (ctx.cfg.get("heads") or {}).get("tdr"):
        return
    head = _train(ctx, "train_tdr", "dr", ctx.cfg["names"]["tdr"], "tdr")
    _gate(ctx, "train_tdr", "policy", "add", "TDR", "--checkpoint", head["ckpt"], "--role", "teacher")
    H.set_head(ctx.cfg_path, "tdr", head)
    ctx.reload()


def st_g1_rows(ctx: Ctx) -> None:
    _gate(ctx, "g1_rows", "g1", "--policy", "TDR")
    _gate(ctx, "g1_rows", "closing", "--policy", "TDR")


def _read_g1(ctx: Ctx, tctl: bool) -> dict:
    args = ["read", "g1", "--tdr", "TDR"] + (["--tctl", "TCTL"] if tctl else [])
    _gate(ctx, "g1_read", *args)
    return H.read_json(Path(ctx.cfg["results"]["rsd"]) / "g1.json") or {}


def st_tctl(ctx: Ctx) -> None:
    heads = ctx.cfg.get("heads") or {}
    if not heads.get("tctl"):
        head = _train(ctx, "tctl", "ctl", ctx.cfg["names"]["tctl"], "tctl")
        _gate(ctx, "tctl", "policy", "add", "TCTL", "--checkpoint", head["ckpt"], "--role", "teacher")
        H.set_head(ctx.cfg_path, "tctl", head)
        ctx.reload()
    _gate(ctx, "tctl", "tctl", "--policy", "TCTL")


def st_g1(ctx: Ctx) -> None:
    """Read G1 and act on it until a terminal decision (PLAN Rules; rsd_lib.g1_read's verdict table)."""
    tctl_ran = bool((ctx.cfg.get("heads") or {}).get("tctl"))
    reran = False
    for _ in range(8):
        g1 = _read_g1(ctx, tctl_ran)
        if H.short_dry(ctx.cfg) and H.not_a_verdict(g1.get("verdict")):
            g1 = short_g1(ctx, g1)
        dec = H.decide_g1(g1, tctl_ran=tctl_ran)
        if not tctl_ran and dec["action"] not in ("tctl_due", "stop") and ctx.injected("g1", "TCTL_DUE"):
            dec = dict(dec, action="tctl_due", why=f"DRY-PASS INJECTED TCTL-DUE (read: {dec['why']})", injected=True)
        if dec["action"] == "feed_rt" and not dec.get("disclose") and ctx.injected("g1", "NOT_PASS"):
            g1x = dict(g1, verdict="FAIL-STRESS")
            dec = dict(H.decide_g1(g1x, tctl_ran=tctl_ran), injected=True)
            dec["why"] = f"DRY-PASS INJECTED a not-PASS verdict on a PASS read: {dec['why']}"
        dec = ctx.decide("g1", dec, {"g1": str(Path(ctx.cfg["results"]["rsd"]) / "g1.json"),
                                    "verdict": g1.get("verdict")})
        if dec["action"] == "feed_rt":
            # a parent's feed_rt over a stop keeps the not-PASS verdict disclosed (decide_g1's stop carries no flag)
            ctx.state["g1"] = {"verdict": g1.get("verdict"),
                               "disclose": bool(dec.get("disclose")) or g1.get("verdict") != "PASS"}
            ctx.save()
            return
        if dec["action"] == "tctl_due":
            ctx.state["tctl_due"] = True
            ctx.save()
            budget(ctx, "g1")
            wait_idle(ctx, "tctl")
            st_tctl(ctx)
            tctl_ran = True
            continue
        if dec["action"] == "es3_due":
            for cell in dec.get("cells") or []:
                wait_idle(ctx, "g1_es3")
                _gate(ctx, "g1_es3", "es3", cell, "--policy", "TDR", "--gate", "g1")
            continue
        if dec["action"] == "rows" and not reran:
            reran = True
            wait_idle(ctx, "g1_rows")
            st_g1_rows(ctx)
            continue
        raise Hold("g1", f"G1 unresolved after its actions: {dec['why']}")
    raise Hold("g1", "G1: too many read / act cycles")


def short_g1(ctx: Ctx, g1: dict) -> dict:
    """D16 short dry: one row per family gives G1 no verdict -- inject PASS with N and R passing (recorded), so the
    INJECT.json G1 paths (TCTL due, the not-PASS disclose path) run on it exactly as on a real read."""
    cells = list((g1.get("N") or {}).keys()) or [f"T00_nominal_{b}_A" for b in H.nominal_cells(ctx.cfg)["bases"]]
    H.record_injected(ctx.cfg, "G1", real=g1.get("verdict"), injected=H.SHORT_INJECT["G1"],
                      file=Path(ctx.cfg["results"]["rsd"]) / "g1.json",
                      why="one row per family: rsd_lib.g1_read has no complete cell set",
                      extra={"missing": (g1.get("missing") or [])[:12]})
    ctx.say("INJECT", f"g1 verdict {g1.get('verdict')} -> PASS (short dry, recorded)")
    return dict(g1, verdict="PASS", N={c: {"status": "pass"} for c in cells}, N_pooled={c: {"pass": True} for c in cells},
                R={"verdict": "PASS"}, tctl_due=False, injected={"real_verdict": g1.get("verdict")})


def _rt(ctx: Ctx, stage: str, *args) -> str:
    rc = ctx.run(stage, [H.PY, "-I", "-B", HW_RT, *map(str, args)])
    if rc != 0:
        raise Hold(stage, f"hw_rt {' '.join(map(str, args))} rc={rc}: {ctx.tail(stage, 600)}")
    return ctx.tail(stage)


def st_rt_prep(ctx: Ctx) -> None:
    _rt(ctx, "rt_prep", "rows-doc")
    _rt(ctx, "rt_prep", "pin")


def st_rt_baseline(ctx: Ctx) -> None:
    _rt(ctx, "rt_baseline", "run", "--block", "baseline")


def st_rt_freeze(ctx: Ctx) -> None:
    _rt(ctx, "rt_freeze", "freeze")
    fd = H.read_json(Path(ctx.cfg["results"]["rt"]) / "freeze_decision.json") or {}
    dec = {k: v for k, v in fd.items() if k not in ("thresholds", "sha256")}
    ctx.decide("rt_freeze", dec or {"action": "stop", "why": "no freeze decision written"},
               {"thresholds": fd.get("thresholds"), "sha256": fd.get("sha256")})


def st_rt_train(ctx: Ctx) -> None:
    _rt(ctx, "rt_train", "run", "--block", "train")


def st_rt_pool(ctx: Ctx) -> None:
    rc = ctx.run("rt_pool", [H.PY, "-I", "-B", HW_RT, "pool"])
    pool = H.read_json(Path(ctx.cfg["results"]["rt"]) / "pool.json") or {}
    if rc != 0 and not pool.get("candidates"):
        raise Hold("rt_pool", f"no RT candidates: {pool.get('problems')}")


def st_rt_screen(ctx: Ctx) -> None:
    _rt(ctx, "rt_screen", "run", "--block", "screen")


def _teacher(ctx: Ctx, kind: str, head: dict | None = None, why: str = "") -> None:
    tdr = ctx.cfg["heads"]["tdr"]
    if kind == "tdr":
        t = dict(tdr, role="teacher", source="TDR (fallback)",
                 suite_slots=suite_slots(ctx, tdr["sha256"], H.SUITE_PREFIX["tdr"]))
    else:
        t = dict(head, role="teacher", source="RT pick",
                 suite_slots=suite_slots(ctx, head["sha256"], H.SUITE_PREFIX["rt"]))
    H.set_head(ctx.cfg_path, "teacher", t)
    ctx.reload()
    ctx.state["teacher"] = {"kind": kind, "sha256": t["sha256"], "why": why}
    ctx.save()


def st_rt_pick(ctx: Ctx) -> None:
    rt = Path(ctx.cfg["results"]["rt"])
    if not (rt / "selection.json").is_file():
        _rt(ctx, "rt_pick", "pick")
    sel = H.read_json(rt / "selection.json") or {}
    dec = ctx.decide("rt_pick", H.decide_pick(sel), {"selection": str(rt / "selection.json"),
                                                     "sha256": H.sha256_file(rt / "selection.json")})
    if dec["action"] == "fallback_tdr":
        _teacher(ctx, "tdr", why=dec["why"])
        ctx.state["skip_confirm"] = True
        ctx.save()


def st_rt_confirm(ctx: Ctx) -> None:
    if ctx.state.get("skip_confirm"):
        ctx.say("SKIP", "rt_confirm (empty pick pool: the TDR fallback, D14)")
        return
    rt = Path(ctx.cfg["results"]["rt"])
    for attempt in (1, 2):
        wait_idle(ctx, "rt_confirm")
        _rt(ctx, "rt_confirm", "run", "--block", "confirm")
        _rt(ctx, "rt_confirm", "confirm-read")
        gates = H.read_json(rt / "gates_fresh.json") or {}
        dec = H.decide_rt_confirm(gates)
        real = (gates.get("verdict") or {}).get("verdict")
        if H.short_dry(ctx.cfg) and (dec["action"] == "rows" or H.not_a_verdict(real)):
            H.record_injected(ctx.cfg, "RT confirm", real=real, injected=H.SHORT_INJECT["RT confirm"],
                              file=rt / "gates_fresh.json", why="one row per family: readout.gates has no complete "
                              "fresh row set")
            dec = dict(H.decide_rt_confirm({"verdict": {"verdict": H.SHORT_INJECT["RT confirm"]}}), injected=True)
            dec["why"] = f"SHORT DRY INJECTED {H.SHORT_INJECT['RT confirm']} (read {real}): {dec['why']}"
        if dec["action"] == "rows" and attempt == 1:
            ctx.decide("rt_confirm", dec, {"gates": str(rt / "gates_fresh.json")})
            continue
        if dec["action"] == "rows":
            dec = {"action": "stop", "why": f"RT confirm still unread after a re-run: {dec['why']}"}
        dec = ctx.decide("rt_confirm", dec, {"gates": str(rt / "gates_fresh.json"),
                                             "verdict": (gates.get("verdict") or {}).get("verdict")})
        sel = H.read_json(rt / "selection.json") or {}
        w = sel["pick"]["winner"]
        if dec["action"] == "pick":
            pick = ckpt_head(Path(w["ckpt"]), None, cid=w["id"], its_after_tdr=w.get("its_after_tdr"))
            _teacher(ctx, "pick", pick, dec["why"])
        else:
            _teacher(ctx, "tdr", why=dec["why"])
        if ctx.injected("rt_confirm", "G_FAIL_ALSO"):
            ctx.state["fallback_line"] = True       # the dry pass also runs the TDR fallback line (distill -> sel -> SN)
            ctx.save()
            ctx.decide("rt_confirm:inject", {"action": "fallback_line_also",
                                             "why": "DRY-PASS INJECTED RT G FAIL: the TDR fallback line runs too "
                                                    "(distill -> selection -> SN beside TDR)", "injected": True})
        return


def st_distill(ctx: Ctx, line: str = "main") -> None:
    name = ctx.cfg["names"]["st" if line == "main" else "st_tdr"]
    rd = run_dir_of(name, "crab_hex_omni_student")
    last = None
    if rd is not None:
        t = ctx.cfg["heads"]["teacher" if line == "main" else "tdr"]
        last = rd / f"model_{H.final_iteration(int(t['iter']), int(ctx.cfg['iters']['distill']))}.pt"
    if last is not None and last.is_file():
        ctx.say("SKIP", f"distill {name}: {last} exists")
        return
    rc = ctx.run(f"distill_{line}", [H.PY, "-I", "-B", HW_P2, "distill", "--line", line, "--wait-idle"])
    if rc != 0:
        raise Hold(f"distill_{line}", f"distill {name} rc={rc} (a crashed distill is never resumed: a new name)")


def st_selection(ctx: Ctx, line: str = "main") -> None:
    res = Path(ctx.cfg["results"]["p2"]) / line
    rc = ctx.run(f"selection_{line}", [H.PY, "-I", "-B", HW_P2, "selection", "--line", line])
    sel = H.read_json(res / "sel.json") or {"verdict": f"no sel.json (rc {rc})"}
    dec = ctx.decide(f"selection_{line}", H.decide_selection(sel), {"sel": str(res / "sel.json")})
    if dec["action"] != "continue":
        raise Hold(f"selection_{line}", dec["why"])


def st_student_rows(ctx: Ctx) -> None:
    rc = ctx.run("student_rows", [H.PY, "-I", "-B", HW_P2, "n-rows", "--line", "main"])
    if rc != 0:
        raise Hold("student_rows", f"student N rows rc={rc}: {ctx.tail('student_rows', 600)}")


def st_student_read(ctx: Ctx) -> None:
    res = Path(ctx.cfg["results"]["p2"]) / "main"
    reran = relaunched = False
    for _ in range(4):
        ctx.run("student_read", [H.PY, "-I", "-B", HW_P2, "n-read", "--line", "main"])
        n = H.read_json(res / "student_n.json") or {"verdict": "INCOMPLETE"}
        dec = H.decide_student_n(n)
        if H.short_dry(ctx.cfg) and dec["action"] == "rows":
            H.record_injected(ctx.cfg, "student N", real=n.get("verdict"), injected=H.SHORT_INJECT["student N"],
                              file=res / "student_n.json", why="one row per family: the N read has no complete pair")
            dec = dict(H.decide_student_n({"verdict": H.SHORT_INJECT["student N"]}), injected=True)
            dec["why"] = f"SHORT DRY INJECTED PASS (read {n.get('verdict')}): {dec['why']}"
        if dec["action"] == "rows" and not reran:
            reran = True
            wait_idle(ctx, "student_rows")
            st_student_rows(ctx)
            continue
        if dec["action"] == "relaunch" and not relaunched:
            relaunched = True
            ctx.decide("student_read", dec, {"n": str(res / "student_n.json"), "verdict": n.get("verdict")})
            wait_idle(ctx, "student_rows")
            rc = ctx.run("student_rows", [H.PY, "-I", "-B", HW_P2, "n-rows", "--line", "main", "--relaunch"])
            if rc != 0:
                raise Hold("student_rows", f"student N relaunch rows rc={rc}")
            continue
        if dec["action"] in ("rows", "relaunch"):
            dec = {"action": "stop", "why": f"student N unresolved after its re-run / relaunch: {dec['why']}"}
        ctx.decide("student_read", dec, {"n": str(res / "student_n.json"), "verdict": n.get("verdict")})
        return
    raise Hold("student_read", "student N: too many read cycles")


def st_student_watch(ctx: Ctx) -> None:
    if (ctx.state.get("teacher") or {}).get("kind") != "pick":
        ctx.say("SKIP", "student_watch (the TDR teacher: terrain WATCH dropped, PLAN Rules)")
        return
    _rt(ctx, "student_watch", "run", "--block", "watch")
    _rt(ctx, "student_watch", "watch-read")


def st_stand(ctx: Ctx, step: str, line: str = "main") -> None:
    stage = f"stand_{step}" if line == "main" else f"fallback_stand_{step}"
    rc = ctx.run(stage, [H.PY, "-I", "-B", HW_P2, "stand", step, "--line", line])
    note = ctx.last_line(stage, f"P2ST {step} END") or f"rc={rc}"
    dec = H.decide_stand(rc, note)
    if H.short_dry(ctx.cfg) and step in ("sn_read", "sh_read"):
        sid = step.split("_")[0]
        gp = Path(ctx.cfg["results"]["stand"]) / line / "gates" / f"{sid}.json"
        v = (H.read_json(gp) or {}).get("verdict", "missing")
        if H.not_a_verdict(v) or "gate HALT" in note:
            H.record_injected(ctx.cfg, f"{sid.upper()} gate {line}", real=v, injected=f"HALT -> {dec['action']}",
                              file=gp, why="one row per family + INJECT.json stand HALT: the re-anchor / lazy R_h "
                              "reads run on the forced HALT; the gate's own read is not a verdict", extra={"note": note})
            dec = dict(dec, injected=True)
    inputs = {"note": note}
    if step.endswith("_read"):
        # the gate record this decision read (hw_p2_stand.gate_ok honours an accept_chance only on these bytes)
        gp = Path(ctx.cfg["results"]["stand"]) / line / "gates" / f"{step.split('_')[0]}.json"
        inputs.update(gate=str(gp), gate_sha256=H.sha256_file(gp) if gp.is_file() else None)
    if dec["action"] != "continue" or step.endswith("_read"):
        ctx.decide(stage, dec, inputs)


def stage_list(ctx: Ctx) -> list:
    """[(stage, callable)] in queue order (the fallback line only in a dry config with its injection)."""
    out = [("tstar_check", st_tstar_check), ("envs", st_envs), ("rsd_pin", st_rsd_pin), ("refarm",
           lambda c: _gate(c, "refarm", "refarm")), ("train_tdr", st_train_tdr), ("g1_rows", st_g1_rows),
           ("g1", st_g1), ("rt_prep", st_rt_prep), ("rt_baseline", st_rt_baseline), ("rt_freeze", st_rt_freeze),
           ("rt_train", st_rt_train), ("rt_pool", st_rt_pool), ("rt_screen", st_rt_screen), ("rt_pick", st_rt_pick),
           ("rt_confirm", st_rt_confirm), ("distill", st_distill), ("selection", st_selection),
           ("student_rows", st_student_rows), ("student_read", st_student_read),
           ("student_watch", st_student_watch)]
    out += [(f"stand_{s}", (lambda c, s=s: st_stand(c, s))) for s in STAND_STEPS]
    if ctx.cfg.get("dry") and (ctx.state.get("fallback_line") or ctx.inject_listed("rt_confirm", "G_FAIL_ALSO")):
        out += [("fallback_distill", lambda c: st_distill(c, "tdr")),
                ("fallback_selection", lambda c: st_selection(c, "tdr"))]
        out += [(f"fallback_stand_{s}", (lambda c, s=s: st_stand(c, s, "tdr")))
                for s in ("preflight", "refs", "sn_train", "sn_rows", "sn_read")]
    return out + [("done", lambda c: c.decide("done", {"action": "done", "why": "the chain ran to its end"}))]


# ============================================================================== run
def cmd_run(ctx: Ctx, ack: str | None, resolve: list, only: str | None) -> int:
    lock = open(ctx.res / "queue.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("HWQ refused: another runner holds the queue lock", flush=True)
        return 3
    stop = ctx.state.get("stop")
    if stop:
        if ack != stop.get("id"):
            ctx.say("HELD", f"stop {stop.get('id')} at {stop.get('stage')}: {stop.get('why')} (run --ack {stop.get('id')})")
            return 4
        ctx.state.setdefault("events", []).append({"at": H.now(), "ack": ack, "stop": stop})
        ctx.state["stop"] = None
    for r in resolve or []:
        st, _, act = r.partition("=")
        ctx.state.setdefault("overrides", {})[st] = act
        ctx.state["events"].append({"at": H.now(), "resolve": r, "by": "parent"})
    ctx.save()
    ctx.say("START", f"run {ctx.cfg['run']} dry={ctx.cfg.get('dry')} config {ctx.cfg_path}")
    try:
        for stage, fn in stage_list(ctx):
            if stage in ctx.state["done"] or (only and stage != only):
                continue
            if (ctx.res / "STOP_QUEUE").exists():
                raise Hold(stage, "STOP_QUEUE present")
            if stage in GPU_STAGES:
                budget(ctx, stage)
                wait_idle(ctx, stage)
            ctx.say("STEP", stage)
            t0 = time.time()
            fn(ctx)
            ctx.reload()
            ctx.state["done"][stage] = {"at": H.now(), "wall_s": round(time.time() - t0, 1)}
            ctx.save()
            ctx.say("DONE", f"{stage} ({time.time() - t0:.0f} s)")
            if only:
                break
    except Hold as h:
        sid = f"S{len(ctx.state.get('events') or []) + 1}_{h.stage}"
        ctx.state["stop"] = {"id": sid, "stage": h.stage, "why": h.why, "at": H.now()}
        ctx.save()
        if not h.recorded:
            H.record(ctx.cfg, h.stage, {"action": "stop", "why": h.why})
        ctx.say("STOP", f"{sid} {h.stage}: {h.why}")
        ctx.say("NOTIFY", f"hw1124 chain {ctx.cfg['run']} HELD at {h.stage}: {h.why[:300]}")
        return 4
    except Exception as e:  # noqa: BLE001 -- every exit leaves a sentinel
        ctx.say("CRASH", f"{type(e).__name__}: {e}")
        ctx.state["stop"] = {"id": f"CRASH_{int(time.time())}", "stage": "crash", "why": f"{type(e).__name__}: {e}"}
        ctx.save()
        ctx.say("NOTIFY", f"hw1124 chain {ctx.cfg['run']} crashed: {type(e).__name__}: {e}")
        return 1
    ctx.say("END", f"run {ctx.cfg['run']}")
    return 0


def cmd_control(ctx: Ctx, arm: str) -> int:
    """The lazy TCTL arm while the queue is HELD at g1 (H19 S1_g1, 2026-11-28: G1 FAIL-REGRESSION with DR null, so
    decide_g1 never calls TCTL due and the gate has no attribution). It is the PLAN's own control arm and costs GPU
    time only: it trains TCTL and runs its rows exactly as st_g1 would, records NO decision and leaves the held stop
    untouched, so a later ``run --ack`` re-reads G1 with TCTL present and the parent's answer decides."""
    lock = open(ctx.res / "queue.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("HWQ refused: another runner holds the queue lock", flush=True)
        return 3
    stop = ctx.state.get("stop")
    if arm != "tctl" or not stop or stop.get("stage") != "g1":
        ctx.say("CONTROL_REFUSED", f"{arm}: only the TCTL arm, only while the queue is held at g1 (stop: {stop})")
        return 2
    ctx.state.setdefault("events", []).append({"at": H.now(), "control": arm, "held": stop.get("id"), "by": "parent"})
    ctx.save()
    ctx.say("CONTROL", f"{arm} while held at {stop['id']} (evidence for the parent's answer; no decision recorded)")
    try:
        wait_idle(ctx, "tctl")
        st_tctl(ctx)
    except Hold as h:
        ctx.say("CONTROL_FAIL", f"{arm} {h.stage}: {h.why[:600]}")
        ctx.say("NOTIFY", f"hw1124 chain {ctx.cfg['run']} control {arm} failed at {h.stage}: {h.why[:300]}")
        return 4
    except Exception as e:  # noqa: BLE001 -- every exit leaves a sentinel
        ctx.say("CONTROL_FAIL", f"{arm} {type(e).__name__}: {e}")
        return 1
    head = (ctx.reload().get("heads") or {}).get("tctl") or {}
    ctx.say("CONTROL_END", f"{arm} head {str(head.get('sha256'))[:8]} rows done; still held at {stop['id']}")
    return 0


def cmd_config(spec: Path, run: str, dry_mode: str | None = None) -> int:
    cfg = H.build_config(spec, run, dry_mode=dry_mode)
    p = H.write_config(cfg)
    os.environ[H.CONFIG_VAR] = str(p)
    files = E.generate(H.load_config(p), write=True)
    print(f"HWQ CONFIG {p} tstar {cfg['tstar']['stage']} {Path(cfg['tstar']['ckpt']).name} max_stable "
          f"{cfg['top_kg']} rod_rated {cfg['rod_rated']} envs {len(files)} dry {H.dry_mode(cfg)}")
    return 0


def cmd_init_dry(ctx: Ctx) -> int:
    if not ctx.cfg.get("dry"):
        print("HWQ init-dry refused: not a dry config")
        return 2
    p = ctx.res / "INJECT.json"
    if not p.is_file():
        H.write_json_atomic(p, DEFAULT_INJECT)
    print(f"HWQ INJECT {p}: {json.dumps(H.read_json(p))}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--spec", type=Path, required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--dry-mode", choices=("short",), default=None,
                   help="CHARTER D16: the short post-T* dry on RUN's own T* (chain id RUN_sd); the full dry is the "
                        "spec's dry run")
    sub.add_parser("init-dry")
    sub.add_parser("plan")
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--ack", default=None)
    r.add_argument("--resolve", action="append", default=[])
    r.add_argument("--only", default=None)
    k = sub.add_parser("control")
    k.add_argument("arm", choices=("tctl",))
    a = ap.parse_args(argv)
    if a.cmd == "config":
        return cmd_config(a.spec, a.run, a.dry_mode)
    cp = H.config_path()
    if cp is None:
        print(f"HWQ: ${H.CONFIG_VAR} is not set")
        return 2
    ctx = Ctx(cp)
    if a.cmd == "init-dry":
        return cmd_init_dry(ctx)
    if a.cmd == "plan":
        for s, _f in stage_list(ctx):
            print(f"{'GPU' if s in GPU_STAGES else 'cpu'} {s}{'  (done)' if s in ctx.state['done'] else ''}")
        return 0
    if a.cmd == "status":
        print(json.dumps({"dry_mode": H.dry_mode(ctx.cfg), "stop": ctx.state.get("stop"), "done": list(ctx.state["done"]),
                          "teacher": ctx.state.get("teacher"), "g1": ctx.state.get("g1"),
                          "heads": {k: v.get("sha256", "")[:12] for k, v in (ctx.cfg.get("heads") or {}).items()},
                          "last_decision": (ctx.state.get("decisions") or [None])[-1]}, indent=1))
        return 0
    if a.cmd == "control":
        return cmd_control(ctx, a.arm)
    return cmd_run(ctx, a.ack, a.resolve, a.only)


if __name__ == "__main__":
    sys.exit(main())
