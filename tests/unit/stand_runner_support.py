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
