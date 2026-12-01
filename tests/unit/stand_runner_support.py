"""Shared helpers for ``test_stand_runner_*.py`` (the stand-net robot-test runner, PLAN A1-A3).

The runner package ``snr`` lives in the experiment folder; tests put that folder on ``sys.path``. The trainer code
is loaded once per session with the plant variables set by ``os.environ.setdefault``; the fixture puts the
environment back afterwards (CARD "Tests must restore the environment").
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = (ROOT / "parkour" / "parkour_tasks" / "parkour_tasks" / "crab_hex_omni_task" / "experiments"
              / "2026-11-26_stand_net_robot_test")
RUNNER = EXPERIMENT / "runner"
RUNS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs")
CAPTURE = RUNS / "SH_HW1124_FT_smoke3" / "smoke_capture.pt"
AGENT_YAML = RUNS / "SH_HW1124_FT_s19" / "params" / "agent.yaml"
STROKES = {"FLKL": 765.0, "FRKL": 785.0, "MLKL": 801.0, "MRKL": 770.0, "RLKL": 790.0, "RRKL": 780.0}
PLANT_KEYS = ("KRABBY_PLANT", "KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR")

if str(RUNNER) not in sys.path:
    sys.path.insert(0, str(RUNNER))
#: the plant variables as the test session found them (the fixture must leave them so)
ENV_BEFORE = {k: os.environ.get(k) for k in PLANT_KEYS}


def trainer_fixture():
    """Session fixture body: ``(dc, sh, policy_cls, est_cls, rsl_mode)`` with the environment restored after."""
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from snr import netpath

    saved = {k: os.environ.get(k) for k in PLANT_KEYS}
    try:
        out = netpath.load_trainer_code()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out


# --------------------------------------------------------------------------- M4: no runner test can hang
#: every runner test ends within this (the slowest takes a few seconds); then it FAILS, it never hangs the gate
TEST_WALL_S = 60.0


class WallClockHang(BaseException):
    """Raised in the main thread by :func:`wall_clock_guard` when a test outlives ``TEST_WALL_S``."""


@pytest.fixture(autouse=True)
def wall_clock_guard():
    """A watchdog thread per test (no pytest-timeout): after ``TEST_WALL_S`` it dumps every thread's stack
    (faulthandler) and raises :class:`WallClockHang` in the main thread through SIGUSR1, so the test fails and the run
    goes on. ``faulthandler.dump_traceback_later`` 30 s later is the hard backstop (it ends the process) in case the
    main thread cannot take the signal. POSIX only; elsewhere the guard is off."""
    import faulthandler
    import signal
    import sys
    import threading

    # round 5: the Runner pins torch to one intra-op thread (process-wide); restore torch's own count after each
    # runner test (snr.runner remembers it) so the rest of a full-suite run keeps its setting
    try:
        yield from _guarded(faulthandler, signal, threading)
    finally:
        runner_mod = sys.modules.get("snr.runner")
        orig = getattr(runner_mod, "TORCH_THREADS_BEFORE", None)
        torch = sys.modules.get("torch")
        if torch is not None and orig and torch.get_num_threads() != orig:
            torch.set_num_threads(orig)


def _guarded(faulthandler, signal, threading):
    if not hasattr(signal, "pthread_kill") or threading.current_thread() is not threading.main_thread():
        yield
        return
    main_id = threading.main_thread().ident
    done = threading.Event()
    fired = []

    def _raise(signum, frame):
        raise WallClockHang(f"the test ran past {TEST_WALL_S:g} s (stacks dumped to stderr)")

    old = signal.signal(signal.SIGUSR1, _raise)

    def _watch():
        if not done.wait(TEST_WALL_S):
            fired.append(True)
            faulthandler.dump_traceback(all_threads=True)
            signal.pthread_kill(main_id, signal.SIGUSR1)

    th = threading.Thread(target=_watch, name="test-wall-clock-guard", daemon=True)
    faulthandler.dump_traceback_later(TEST_WALL_S + 30.0, exit=True)
    th.start()
    try:
        yield
    finally:
        done.set()
        th.join(1.0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGUSR1, old)


def guard_service(r, limit_s: float = 30.0) -> None:
    """In the rig: ``service()`` raises after ``limit_s`` of test time (a wait for a line that never comes, such as
    seek()'s 900 s, ends the test instead of hanging it)."""
    import time

    orig = r.service
    deadline = time.monotonic() + limit_s

    def guarded():
        if time.monotonic() > deadline:
            raise WallClockHang(f"the runner serviced past {limit_s:g} s of test time")
        return orig()
    r.service = guarded
