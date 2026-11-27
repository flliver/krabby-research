"""snr: the laptop runner for the stand-net robot test (PLAN.md A1).

``snr`` is a namespace package (no ``__init__.py``: tests/unit/test_experiment_layout.py forbids package markers under
experiments/, so Isaac's import_packages never imports campaign code). Runtime imports are torch, numpy, pyserial and
the repo's own modules only (PLAN D5); every module here works on Windows; the PTY harness that rehearses the runner
lives in ``../a3`` and is not part of the runner path.

This module: the repo layout, the plant environment, joint names and the observation's column map.

The runner loads the trainer's own stand code by path from this checkout (CARD "Keep the repo layout"), so the
laptop needs the same tree. Nothing here imports torch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER_DIR = HERE.parent
EXPERIMENT_DIR = RUNNER_DIR.parent
TASK_DIR = EXPERIMENT_DIR.parents[1]            # .../crab_hex_omni_task
TASKS_PKG_DIR = TASK_DIR.parent                 # .../parkour_tasks/parkour_tasks
REPO_DIR = TASK_DIR.parents[3]                  # the repo root (firmware/, parkour/)

SH_SCRIPTS = TASK_DIR / "experiments" / "2026-10-13_stand_height" / "scripts"
SH_CORE_PATH = SH_SCRIPTS / "sh_core.py"
SH_DAGGER_CORE_PATH = SH_SCRIPTS / "sh_dagger_core.py"
FACTS_HW1124 = SH_SCRIPTS.parent / "facts_hw1124.json"
SN_COMMON_PATH = TASK_DIR / "experiments" / "2026-10-11_stand_network" / "scripts" / "sn_common.py"
RESTANCE_PATH = TASK_DIR / "mdp" / "crab_hex_omni_restance.py"
PHASES_PATH = TASKS_PKG_DIR / "crab_hex_forward_task" / "config" / "crab_hex" / "crab_hex_phases.py"
DIMS_PATH = TASKS_PKG_DIR / "crab_hex_forward_task" / "mdp" / "crab_hex_dimensions.py"
RSL_MODULES_DIR = REPO_DIR / "parkour" / "scripts" / "rsl_rl" / "modules"
CONFIG_DIR = RUNNER_DIR / "config"
AGENT_JSON = CONFIG_DIR / "agent_SH_HW1124_FT_s19.json"
DEFAULT_SETTINGS_JSON = CONFIG_DIR / "runner_settings.json"

REQUIRED_FILES = (SH_CORE_PATH, SH_DAGGER_CORE_PATH, FACTS_HW1124, SN_COMMON_PATH, RESTANCE_PATH, PHASES_PATH,
                  DIMS_PATH, RSL_MODULES_DIR / "crab_actor_critic_with_encoder.py",
                  RSL_MODULES_DIR / "actor_critic_with_encoder.py",
                  RSL_MODULES_DIR / "feature_extractors" / "estimator.py", AGENT_JSON)

#: the plant the stand net was trained on (CARD "Environment variables"). Set with setdefault in the runner process
#: only; crab_hex_phases.activate_phase is NOT called (it would also export KRABBY_HEX_USD_PATH).
PLANT_ENV = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"}
H_SETTLED_EXPECTED = 0.9134

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
SIDE = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
HIPS = tuple(f"{leg}HL" for leg in LEGS)
KNEES = tuple(f"{leg}KL" for leg in LEGS)
YAWS = tuple(f"{leg}HY" for leg in LEGS)
HIPS_KNEES = HIPS + KNEES
#: policy action columns 6-17 -> firmware joints (type-major, legs FL FR ML MR RL RR)
ACTION_JOINTS = {6 + i: HIPS[i] for i in range(6)} | {12 + i: KNEES[i] for i in range(6)}
BOARD_OF_LEG = {"FL": "FRONT", "FR": "FRONT", "RL": "LEFT", "ML": "LEFT", "RR": "RIGHT", "MR": "RIGHT"}
BOARDS = ("FRONT", "LEFT", "RIGHT")


def board_of(joint: str) -> str:
    return BOARD_OF_LEG[joint[:2]]


# ------------------------------------------------------------------ the env's 1149-wide row (observations.py:285-334)
OBS_BUF = 89
N_HEIGHTS = 108
HEIGHTS0 = OBS_BUF                       # 89..196
PRIV_EXPLICIT0 = HEIGHTS0 + N_HEIGHTS    # 197..205 (env priv_explicit: lin vel x2 + 6 zeros)
PRIV_LATENT0 = PRIV_EXPLICIT0 + 9        # 206..258 (mass, com 3, friction, stiffness 24, damping 24)
HIST0 = PRIV_LATENT0 + 53                # 259
N_HIST = 10
NUM_OBS = HIST0 + N_HIST * OBS_BUF       # 1149
MASS_COL = PRIV_LATENT0                  # 206
COM_COLS = (207, 208, 209)
FRICTION_COL = 210
PRIV_TAIL0 = 211                         # 211..258: stiffness / damping ratios, constant in training
# frame columns
ANG_VEL = (0, 1, 2)          # x 0.25
ROLL_PITCH = (3, 4)
YAW_RATE_CMD = 5
FACING = (6, 7)
COMMAND = (8, 9, 10)
TILE_FLAGS = (11, 12)        # (not-flat, flat)
LIN_VEL = (13, 14)           # x 2
CLOCK = (15, 16)             # col 15 = the height command (stand-net input, current frame only)
HIP_YAW_POS = tuple(17 + 2 * i for i in range(6))   # interleaved with the cams (the env's joint order)
CAM_POS = tuple(18 + 2 * i for i in range(6))
HIP_POS = tuple(29 + i for i in range(6))
KNEE_POS = tuple(35 + i for i in range(6))
JOINT_VEL0 = 41              # 41..64, same order as 17..40, x 0.05
LAST_ACTION0 = 65            # 65..82
PROXY0 = 83                  # 83..88
assert NUM_OBS == 1149


def apply_plant_env(environ=None) -> dict:
    """setdefault the plant variables; refuse a conflicting preset value. Returns what was set (for restore)."""
    env = os.environ if environ is None else environ
    set_now = {}
    for key, value in PLANT_ENV.items():
        cur = env.get(key)
        if cur is None:
            env[key] = value
            set_now[key] = None
        elif cur.strip() != value:
            raise RuntimeError(f"{key}={cur!r} is set in this environment; the stand net needs {value!r}")
    return set_now


def restore_env(set_now: dict, environ=None) -> None:
    env = os.environ if environ is None else environ
    for key, old in set_now.items():
        if old is None:
            env.pop(key, None)
        else:
            env[key] = old


def missing_files() -> list[str]:
    return [str(p) for p in REQUIRED_FILES if not p.exists()]


def ensure_repo_on_path() -> None:
    """The repo root on sys.path (for ``import firmware``)."""
    root = str(REPO_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
