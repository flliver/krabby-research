# SPDX-License-Identifier: BSD-3-Clause
"""Gait-metrics eval harness for the crab hexapod (Milestone 18, Task 0).

Plays a checkpoint over a **fixed** command schedule and writes per-episode gait metrics -- the
headline being a scalar tripod-phasing score that later milestone tasks gate on. Trains nothing,
adds no rewards, mutates no MDP semantics: the only env-cfg changes are determinism knobs (seeds,
frozen terrain levels, disabled command resampling).

Why this exists: training logs report ``crab_failure``, episode length, and reward terms, none of
which distinguish a healthy alternating-tripod walk from "tippy-tap" micro-stepping or from a foot
that stays planted and skates. Those distinctions are what Task 1's reward changes are scored on.

Mechanism: the env's own random command resampling is replaced by monkeypatching the *instance*
``compute`` on ``UniformParkourCommand`` (the pattern ``demo_crab_hex_student.py`` uses for teleop),
so every episode sees the identical command sequence and metrics are comparable run to run.

Scoring lives in ``gait_eval/`` (pure numpy, unit-tested without Isaac). This file only simulates
and logs.

Command routes (robot-frame velocity commands campaign, 2026-10-15; ``_route_check``): a v1 / v2 row
without ``--command-adapter`` is the ``legacy`` route -- the code path every recorded stamp ran,
unchanged. Manifest-v3 body rows go through the omni BODY command term's ``schedule_hook_body``
(route ``term``), or, for a world-trained head, through the named ``body_hold`` adapter; a body head
on v1 / v2 world rows needs ``world_rate``. Any other pairing is refused (gate 0 INVALID). v3 and
adapter runs add raw ``obs_cmd`` (+ the adapter's series) and a ``body`` block per hold; legacy runs
gain nothing.

M18 Task 4 pipeline, E1 (2026-10-16; ``crab_hex_omni_task/experiments/2026-10-16_task4_pipeline``): the
OMNI DEPTH STUDENT runs through the one shared step (``scripts/rsl_rl/modules/omni_student_step.py``, the
step the trainer / play.py / play_stream_video.py run; no second forward pass here), routed when the role
resolves to student AND the task's runner cfg marks ``depth_encoder.omni_student`` (cross-checked against the
checkpoint's own ``params/agent.yaml``, whose ``depth_encoder.zero_depth`` it honours); the forward student
branch is unchanged. Every row records ``run_meta["payload"]``: the payload reset event's per-env record read
after the reset that applied it (``null`` when the event is off), plus ``by_wave`` on suite rows; an omni
student run adds ``run_meta["student"]``.

Launch from ``krabby-research/parkour`` via ``isaaclab.sh -p`` -- see README section 4.1b.
"""

from __future__ import annotations

from os import environ as _ENVIRON  # module-level: main() has a later local `import os`
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

from isaaclab.app import AppLauncher

_SCRIPT_DIR = Path(__file__).resolve().parent
_TASK_DIR = _SCRIPT_DIR.parent
# scripts -> crab_hex_forward_task -> parkour_tasks -> parkour_tasks -> parkour
_PARKOUR_ROOT = _SCRIPT_DIR.parents[3]
_DEFAULT_MANIFEST = _TASK_DIR / "experiments" / "eval" / "scenarios_v1.yaml"

# Load cli_args without putting ``parkour/scripts`` on sys.path (it shadows pip ``rsl_rl``).
_cli_args_path = _PARKOUR_ROOT / "scripts" / "rsl_rl" / "cli_args.py"
_cli_spec = importlib.util.spec_from_file_location("parkour_rsl_rl_cli_args", _cli_args_path)
if _cli_spec is None or _cli_spec.loader is None:
    raise ImportError(f"Cannot load cli_args from {_cli_args_path}")
cli_args = importlib.util.module_from_spec(_cli_spec)
_cli_spec.loader.exec_module(cli_args)

parser = argparse.ArgumentParser(description="Crab-hex gait metrics eval harness (fixed command schedule).")
parser.add_argument("--manifest", type=str, default=None, help=f"Scenario manifest (default {_DEFAULT_MANIFEST}).")
parser.add_argument("--scenario", type=str, default=None, help="Scenario id within the manifest.")
parser.add_argument("--task", type=str, default=None, help="Gym task id (ad-hoc mode, overrides scenario).")
parser.add_argument(
    "--holds",
    type=str,
    default=None,
    help="Ad-hoc schedule 'vx:seconds[:label],...' e.g. '0.45:6:low,0.65:6:mid,0.85:6:high'.",
)
parser.add_argument("--episodes", type=int, default=None, help="Episodes == parallel envs.")
parser.add_argument("--episode-length-s", type=float, default=None)
parser.add_argument("--env-seed", type=int, default=None)
parser.add_argument(
    "--zero-actions",
    action="store_true",
    help="Send zero actions instead of loading a policy (pipeline smoke test; expects duty~1, tripod 0, slip~0).",
)
parser.add_argument("--freeze-friction", action="store_true", help="Disable friction randomization for low-variance A/B.")
parser.add_argument(
    "--policy-role",
    choices=["auto", "teacher", "student"],
    default="auto",
    help="Which head to run: 'auto' picks student (depth actor + encoder) when the task's runner is a "
         "distillation runner, else teacher. 'teacher' forces the privileged actor + estimator path even on "
         "a student task (diagnostic: is the student MDP walkable by the teacher?).",
)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--output-root", type=str, default=None, help="Default: parkour/logs/rsl_rl/gait_eval/v1.")
parser.add_argument("--save-raw", action="store_true", default=True, help="Write per-episode NPZ arrays.")
parser.add_argument("--no-save-raw", dest="save_raw", action="store_false")
parser.add_argument("--plot", action="store_true", default=True, help="Render gait diagrams after the run.")
parser.add_argument("--no-plot", dest="plot", action="store_false")
parser.add_argument(
    "--plant",
    type=str,
    default=None,
    help="Named plant (crab_hex_phases.PLANTS: A15+B|main = assets/crab.usda, legacy_golden|golden = "
         "assets/variants/crab_simple__splay00_axis5p5in.usda, B/A10/A15/A20/A10+B/A20+B variants). Exported as KRABBY_PLANT before "
         "the task package import (the USD is read at config-import time, so a manifest env block cannot "
         "select it). Default: whatever the environment selects, else the main asset.",
)
parser.add_argument(
    "--waves",
    type=int,
    default=None,
    help="Category-suite rows only: a consistency assertion on the manifest's derived wave count "
         "(one wave per category hold), never a configuration. Refused on any other row.",
)
parser.add_argument(
    "--trained-categories",
    type=str,
    default=None,
    help="Category-suite rows only: CSV of the categories the evaluated recipe trained (recorded in "
         "run_meta and aggregate.suite; scoring never reads it). Refused on any other row.",
)
parser.add_argument(
    "--sample-actions",
    action="store_true",
    help="DIAGNOSTIC ONLY (gait-motion-quality plan step 1): roll out with actions SAMPLED from the "
         "policy's training Gaussian (its learned std, clamped as in training) instead of the mean. "
         "Teacher policies only; recorded as run_meta.sample_actions. Never feed such a run to a gate "
         "or a ladder decision.",
)
parser.add_argument(
    "--canon",
    choices=["off", "wave", "cmd"],
    default="off",
    help="Omni tasks only (side-bisect ANALYSIS step 1): EVAL-TIME mirror canonicalization. When an "
         "env's flag is on, the policy is fed the exact left-right mirrored observation M_y(obs) and "
         "its action is mapped back with M_y (an involution). 'wave' = flag fixed per hold from the "
         "SCHEDULED body-lateral direction (a zero-lateral hold such as a settle takes the next "
         "lateral hold's flag); 'cmd' = flag from the live command's body vy with hysteresis "
         "--canon-hyst. 'off' (default) is the unchanged harness. Teacher (non-student) heads only.",
)
parser.add_argument(
    "--canon-hyst",
    type=float,
    default=0.08,
    help="--canon cmd only: flag turns on when vy < -h, off when vy > +h, else holds (m/s, default 0.08).",
)
parser.add_argument(
    "--command-adapter",
    choices=["none", "body_hold", "world_rate"],
    default="none",
    help="Omni tasks (robot-frame velocity commands campaign, 2026-10-15, PLAN D6): the NAMED adapter between "
         "the head's command frame and the rows' route. 'none' (default): v3 body rows on a body head, or "
         "v1/v2 world rows on a world head (the unchanged legacy path). 'body_hold': a WORLD head on v3 body "
         "rows (wz integrated into the facing target, +-0.6 rad anti-windup; dir = yaw + atan2(vy, vx)). "
         "'world_rate': a BODY head on v1/v2 world rows (the world relay's command shaped into the head's "
         "envelope). Any other pairing is refused (gate 0 INVALID). Recorded in run_meta.",
)
parser.add_argument(
    "--adapter-turns",
    choices=["on", "off"],
    default=None,
    help="--command-adapter world_rate only: 'off' zeroes the shaped yaw-rate command (a stage that trained "
         "no turn slot); default on. Refused with any other adapter.",
)
parser.add_argument(
    "--allow-checkpoint-sha-mismatch",
    action="store_true",
    help="Proceed even if the checkpoint sha256 differs from the manifest's pin.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.plant:
    _ENVIRON.setdefault("KRABBY_PLANT", args_cli.plant)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# Isaac / running from ``parkour/scripts`` can add paths that shadow pip ``rsl_rl`` (see zero_agent.py).
_parkour_scripts = _PARKOUR_ROOT / "scripts"
_KRABBY_RESEARCH = _PARKOUR_ROOT.parent
for _p in (str(_parkour_scripts), str(_parkour_scripts / "rsl_rl"), str(_PARKOUR_ROOT / "parkour_tasks")):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(_KRABBY_RESEARCH))
sys.path.insert(0, str(_PARKOUR_ROOT))
sys.path.insert(0, str(_PARKOUR_ROOT / "parkour_tasks"))
# gait_eval lives beside this script; keep its dir importable after the surgery above.
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import parkour_tasks  # noqa: F401,E402
from parkour_tasks.crab_hex_forward_task.config.crab_hex import crab_hex_phases as PH  # noqa: E402
from gait_eval import metrics as M  # noqa: E402
from gait_eval import report as R  # noqa: E402
from gait_eval import schedule as S  # noqa: E402
from isaaclab.sensors.ray_caster import RayCaster  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.warp import raycast_mesh  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from parkour_isaaclab.envs.mdp.parkour_commands.uniform_parkour_command import (  # noqa: E402
    UniformParkourCommand,
)
from parkour_tasks.crab_hex_forward_task.mdp.crab_contact_sensors import (  # noqa: E402
    CRAB_HEX_FOOTPAD_BODY_NAMES,
)
from scripts.rsl_rl.runner_factory import agent_cfg_to_train_dict, make_on_policy_runner  # noqa: E402
# Task 4 E1: the ONE omni depth-student step, its routing flag, its runner's knob policy and the payload record.
from scripts.rsl_rl.modules.omni_student_step import OmniStudentStep, is_omni_student  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_student_spec as _OMNI_STUDENT_SPEC  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    CrabHexOmniStudentPPORunnerCfg,
)
from parkour_tasks.crab_hex_omni_task.mdp.omni_events import PAYLOAD_EVENT_NAME, payload_run_meta  # noqa: E402
from scripts.rsl_rl.vecenv_wrapper import ParkourRslRlVecEnvWrapper  # noqa: E402

# Command channels the policy can actually observe. observations.py concatenates
# ``0 * commands[:, 0:2]`` then ``commands[:, 0:1]``: vy is explicitly zeroed and wz never enters
# the vector at all. Recorded into every report so an off-axis "tracking error" is never mistaken
# for a capability measurement. Derived at run time from the observation term when it declares
# ``OBSERVED_COMMAND_SLOTS`` (the omni term does: {8: 0, 9: 1, 5: 2}); this literal is the
# forward/sideways answer and the fallback.
POLICY_SEES_COMMAND_CHANNEL = {"vx": True, "vy": False, "wz": False}
OBS_IDX_DELTA_YAW = 6
OBS_IDX_DELTA_NEXT_YAW = 7
OBS_IDX_CMD_VX = 10
#: The gait clock's (sin, cos) observation dims (``observations.py`` ``_clock_channels``), recorded
#: as fed on world rows (``clock_obs``) -- the direct proof of what a clock-hidden policy saw.
OBS_IDX_CLOCK = slice(15, 17)
#: ``{observation slot -> vel_command_b channel}``. The end-to-end "the schedule reached the
#: policy" check runs over these pairs; today's single pair is obs dim 10 == commanded vx.
DEFAULT_OBSERVED_COMMAND_SLOTS = {OBS_IDX_CMD_VX: 0}
_CMD_CHANNEL_NAMES = ("vx", "vy", "wz")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_holds(spec: str) -> list[S.Hold]:
    holds: list[S.Hold] = []
    for i, part in enumerate(p for p in spec.split(",") if p.strip()):
        fields = part.split(":")
        if len(fields) < 2:
            raise ValueError(f"--holds entry {part!r} must be 'vx:seconds[:label]'")
        holds.append(
            S.Hold(
                vx=float(fields[0]),
                hold_s=float(fields[1]),
                label=(fields[2] if len(fields) > 2 else f"hold{i}"),
            )
        )
    return holds


def _resolve_scenario() -> S.Scenario:
    """Manifest scenario, or an ad-hoc one built from CLI flags."""
    if args_cli.scenario:
        manifest = Path(args_cli.manifest) if args_cli.manifest else _DEFAULT_MANIFEST
        scenarios, _ = S.load_manifest(manifest)
        matches = [s for s in scenarios if s.id == args_cli.scenario]
        if not matches:
            raise SystemExit(f"scenario {args_cli.scenario!r} not in {manifest} ({[s.id for s in scenarios]})")
        scenario = matches[0]
    else:
        if not args_cli.task:
            raise SystemExit("provide --scenario (with --manifest) or --task for an ad-hoc run")
        holds = _parse_holds(args_cli.holds) if args_cli.holds else [S.Hold(vx=0.45, hold_s=6.0, label="default")]
        scenario = S.Scenario(
            id=args_cli.scenario or "adhoc",
            task=args_cli.task,
            checkpoint=str(args_cli.checkpoint or ""),
            schedule=holds,
            episodes=args_cli.episodes or 4,
        )
    # CLI overrides win over the manifest so a scenario can be probed without editing it.
    if args_cli.task:
        scenario.task = args_cli.task
    if args_cli.checkpoint:
        scenario.checkpoint = str(args_cli.checkpoint)
    if args_cli.episodes:
        scenario.episodes = args_cli.episodes
    if args_cli.episode_length_s:
        scenario.episode_length_s = args_cli.episode_length_s
    if args_cli.env_seed is not None:
        scenario.env_seed = args_cli.env_seed
    if args_cli.freeze_friction:
        scenario.freeze_friction = True
    S.validate_scenario(scenario)
    return scenario


def _wrap_to_pi(angle: "torch.Tensor") -> "torch.Tensor":
    """Wrap to ``(-pi, pi]`` without importing isaaclab's math utils into the pure-ish helpers."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _observed_command_slots(unwrapped) -> tuple[dict[int, int], str]:
    """``({obs slot: vel_command_b channel}, source)`` for the override-reached-the-policy check.

    Read from the observation term's ``OBSERVED_COMMAND_SLOTS`` class attribute when it declares
    one (the omni observations do -- three command channels instead of one); otherwise today's
    single ``{10: 0}`` pair, so forward and sideways rows run the identical check.
    """
    candidates = []
    manager = getattr(unwrapped, "observation_manager", None)
    for terms in (getattr(manager, "_group_obs_term_cfgs", None) or {}).values():
        candidates.extend(getattr(term, "func", None) for term in terms)
    obs_cfg = getattr(getattr(unwrapped, "cfg", None), "observations", None)
    if obs_cfg is not None:
        for group in vars(obs_cfg).values():
            if hasattr(group, "__dict__"):
                candidates.extend(getattr(term, "func", None) for term in vars(group).values())
    for func in candidates:
        slots = getattr(func, "OBSERVED_COMMAND_SLOTS", None)
        if slots:
            name = getattr(func, "__name__", type(func).__name__)
            return {int(k): int(v) for k, v in dict(slots).items()}, f"{name}.OBSERVED_COMMAND_SLOTS"
    return dict(DEFAULT_OBSERVED_COMMAND_SLOTS), "default (obs dim 10 == cmd vx)"


def _policy_sees_command_channels(slots: dict[int, int]) -> dict[str, bool]:
    """``{"vx"/"vy"/"wz": bool}`` derived from the observed slots."""
    seen = set(slots.values())
    return {name: (k in seen) for k, name in enumerate(_CMD_CHANNEL_NAMES)}


# The derivation must reproduce the hand-written forward answer, or every forward report's
# ``policy_sees_command_channel`` silently changes meaning.
assert _policy_sees_command_channels(DEFAULT_OBSERVED_COMMAND_SLOTS) == POLICY_SEES_COMMAND_CHANNEL


def _apply_env_overrides(env_cfg, scenario: S.Scenario) -> dict:
    """Determinism knobs only -- no reward/MDP semantics are touched."""
    applied: dict[str, object] = {}
    env_cfg.seed = scenario.env_seed
    applied["seed"] = scenario.env_seed

    if scenario.episode_length_s:
        env_cfg.episode_length_s = scenario.episode_length_s
    else:
        # Leave headroom so the schedule always fits inside one episode.
        env_cfg.episode_length_s = float(scenario.total_duration_s + 2.0)
    applied["episode_length_s"] = env_cfg.episode_length_s

    # The override below fully replaces compute(), but disabling resampling too means a stray
    # reset-driven _resample_command can't leak a random command into a step we log.
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.debug_vis = False
    env_cfg.curriculum = None

    if getattr(env_cfg, "parkours", None) is not None:
        # Terrain levels otherwise advance on every reset, so episodes would not be comparable.
        env_cfg.parkours.base_parkour.freeze_terrain_levels = scenario.freeze_terrain_levels
        env_cfg.parkours.base_parkour.debug_vis = False
        applied["freeze_terrain_levels"] = scenario.freeze_terrain_levels

    terrain = getattr(env_cfg.scene, "terrain", None)
    tg = getattr(terrain, "terrain_generator", None) if terrain is not None else None
    if tg is not None and scenario.terrain_generator_seed is not None:
        tg.seed = scenario.terrain_generator_seed
        applied["terrain_generator_seed"] = scenario.terrain_generator_seed

    events = getattr(env_cfg, "events", None)
    if events is not None:
        if getattr(events, "push_by_setting_velocity", None) is not None:
            events.push_by_setting_velocity = None
            applied["push_by_setting_velocity"] = None
        if scenario.freeze_friction and getattr(events, "physics_material", None) is not None:
            events.physics_material = None
            applied["physics_material"] = None

    # World rows only: pin the spawn heading. The omni reset event samples a uniform yaw, so
    # without this the first hold's facing error is a different (random) number in every episode
    # and the whole facing block measures the spawn, not the policy. A v3 body-route row is pinned
    # the same way (``spawn_yaw: first_face`` = yaw 0; robot-frame velocity commands campaign).
    if scenario.command_frame == "world" or getattr(scenario, "command_route", None) == "term":
        face0 = scenario.spawn_yaw_rad()
        if face0 is not None:
            reset = getattr(events, "reset_root_state", None) if events is not None else None
            params = getattr(reset, "params", None)
            if params is None or "yaw_range" not in params:
                raise SystemExit(
                    f"scenario {scenario.id!r} sets spawn_yaw={scenario.spawn_yaw!r} but the env's "
                    "events.reset_root_state has no 'yaw_range' param to pin (the omni reset event "
                    "does; a forward/sideways task cannot run a world-frame scenario)."
                )
            params["yaw_range"] = (face0, face0)
            applied["spawn_yaw_pin"] = face0
            # The omni RSI reset (present whenever the preset carries KRABBY_RSI_FRAC > 0) draws
            # its OWN spawn yaw for the reference-state subset; pin it to the same value so no
            # episode starts at a random facing (2026-09-17 harness-smoke finding: 2/8 episodes
            # spawned at -1.40 / -0.40 rad through this event).
            rsi = getattr(events, "rsi_reference_reset", None)
            rsi_params = getattr(rsi, "params", None)
            if rsi_params is not None and "yaw_range" in rsi_params:
                rsi_params["yaw_range"] = (face0, face0)
                applied["spawn_yaw_pin_rsi"] = face0
    return applied


def _install_schedule_override(cmd_term: UniformParkourCommand, cmd_tensor: torch.Tensor) -> dict:
    """Replace ``compute`` so the fixed schedule wins over the env's own resampling.

    Mirrors ``demo_crab_hex_student.py``'s teleop override: call ``_update_metrics`` but never
    ``_update_command`` (it would overwrite ``vel_command_b[:, 2]`` from the absolute heading
    target) and never ``_resample_command``.
    """
    state = {"step": 0}
    n_steps = int(cmd_tensor.shape[0])

    def _schedule_compute(self: UniformParkourCommand, dt: float) -> None:
        idx = min(state["step"], n_steps - 1)
        self.vel_command_b[:] = cmd_tensor[idx]
        self._update_metrics()

    cmd_term.compute = types.MethodType(_schedule_compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    # CommandTerm.reset() resamples, and the wrapper's initial reset already ran before this
    # override existed -- so seed the tensor explicitly rather than trusting the first compute().
    cmd_term.vel_command_b[:] = cmd_tensor[0]
    return state


def _install_schedule_override_world(
    cmd_term: UniformParkourCommand, compiled: S.CompiledSchedule, device, hold_labels: list[str]
) -> dict:
    """World-frame rows: drive the command term through its own ``schedule_hook`` each step.

    The world -> body conversion and the facing P-control belong to the command term (plan D1), not
    to the harness: writing ``vel_command_b`` directly, the way body rows do, would freeze the body
    command while the robot turns and would bypass the yaw-rate control entirely. So each step
    hands the term a :class:`gait_eval.schedule.ScheduleRow` -- ``.speed`` / ``.dir`` / ``.face``,
    world-frame values -- and the term writes ``vel_command_b`` itself.

    Row fields are floats whenever every env is on the same hold (``compiled.world_uniform``,
    which is every committed omni scenario); a ``rotate_holds_by_env`` scenario needs per-env
    values instead and gets ``(num_envs,)`` tensors on the env's device.

    WHEN THE WRITE HAPPENS, and why the harness does not also write per step. ``vel_command_b``
    is here a function of the LIVE YAW (the held world direction is re-projected and the facing
    P-control re-evaluated on every call), so *when* the hook runs changes the numbers. Training
    calls it exactly once per control step, from ``command_manager.compute()`` -- after the
    physics, after any reset, immediately before the observation manager reads the command. The
    ``compute`` override below sits in that same slot, so the eval writes the command at the
    training instant and the observation the policy acts on is built from that write. The main
    loop therefore does NOT re-apply the row before each step (a second write, at the *pre*-physics
    yaw, whose value the following observation would never carry); it only advances ``step`` so
    this compute applies the row of the step whose observation it is about to produce.

    Returns a state dict with ``step`` (the row index the next ``compute`` applies), ``row(t)``
    (the compiled row, for the schedule-state check) and ``apply(t)``, used once before the loop to
    overwrite the random command the wrapper's own reset left behind.
    """
    if not callable(getattr(cmd_term, "schedule_hook", None)):
        raise SystemExit(
            f"world-frame scenario needs a command term with schedule_hook(row); {type(cmd_term).__name__} "
            "has none (only the omni command term does)."
        )
    n_steps = int(compiled.n_steps)
    state = {"step": 0}
    uniform = compiled.world_uniform
    if not uniform:
        speed = torch.from_numpy(compiled.world_speed).to(device)
        direction = torch.from_numpy(compiled.world_dir).to(device)
        face = torch.from_numpy(compiled.world_face).to(device)

    def _row(step: int) -> S.ScheduleRow:
        idx = min(max(int(step), 0), n_steps - 1)
        seg = int(compiled.segment_id[idx, 0])
        label = hold_labels[seg] if 0 <= seg < len(hold_labels) else "prologue"
        if uniform:
            return compiled.row(idx, label=label)  # floats
        return S.ScheduleRow(
            speed=speed[idx],  # (num_envs,) on the env's device
            dir=direction[idx],
            face=face[idx],
            label=label,
            step=idx,
        )

    def _schedule_compute(self: UniformParkourCommand, dt: float) -> None:
        # schedule_hook re-runs the term's own _update_command, so the yaw-rate slot tracks the
        # body's CURRENT heading -- the closed loop training uses. Never _resample_command.
        self.schedule_hook(_row(state["step"]))
        self._update_metrics()

    cmd_term.compute = types.MethodType(_schedule_compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    cmd_term.schedule_hook(_row(0))
    state["apply"] = lambda t: cmd_term.schedule_hook(_row(t))
    state["row"] = _row
    return state


# --------------------------------------------------------------------------------------------
# Command routes and adapters (robot-frame velocity commands campaign, 2026-10-15,
# ``crab_hex_omni_task/experiments/2026-10-15_body_cmd``: PLAN D5 / D6, STEP2_SPEC §2). Pure torch
# helpers, free of Isaac and of module globals other than these constants (``math`` / ``torch`` /
# ``types`` only), so the unit suite lifts them out of this file with ``ast``
# (tests/unit/test_crab_hex_omni_body_eval.py). The omni command math is passed in (``mm``), never
# imported here. NONE of this runs on a v1 / v2 row without an adapter (route ``legacy``): that path
# is the unchanged code above and below, line for line.
#
# WHY THE PER-ENV HOOK TWINS. Both adapters hand the term a DIFFERENT command per env every step (the
# body_hold facing target follows each env's own yaw; world_rate's relay output is a function of each
# env's yaw), but ``CrabHexOmniCommand.schedule_hook`` is scalar-only and its source is sha-pinned
# (``test_crab_hex_omni_command.py``: the suite runs one hold per wave so the hook "never changes"),
# and ``CrabHexOmniBodyCommand.schedule_hook_body`` takes floats. :func:`_world_hook_rows` /
# :func:`_body_hook_rows` are the two hooks' bodies for ``(N,)`` tensors -- pinned against the real
# hooks on uniform rows by the unit suite (bitwise for the world hook) -- so neither training-side
# hook moves. The world twin is the KNOB-OFF hook only: a term with the relay hysteresis, the slot
# latch or the stand hold armed is refused by the body_hold installer (none of the facing anchors
# carries one).
# --------------------------------------------------------------------------------------------
#: ``--command-adapter`` values (``none`` = the route the rows and the head share).
COMMAND_ADAPTERS = ("none", "body_hold", "world_rate")
ADAPTER_TURNS = ("on", "off")
#: The four routes a run can take; ``legacy`` is every v1 / v2 run without an adapter.
COMMAND_ROUTES_RUN = ("legacy", "term", "body_hold", "world_rate")
#: The body_hold adapter's anti-windup bound (rad): the facing target leads the yaw by at most this.
BODY_HOLD_WINDUP_RAD = 0.6
#: The observation's command channels, recorded as ``obs_cmd`` on every v3 / adapter run: col 5 = wz,
#: 6-7 = the facing error (0 under the body mode's ``none`` encoding), 8-9 = body vx / vy, 10 = |v|.
OBS_CMD_COLS = (5, 11)


def _env_command_frame(cmd_term):
    """``"body"`` for the omni body-frame command term (it holds a ``body_envelope``), ``"world"`` for
    the world omni term (``schedule_hook``), ``None`` for any other command term.

    NOT "has ``schedule_hook_body``": since the body mode landed the WORLD term defines it too, as a
    refusal (STEP2_SPEC §2 assumed otherwise).
    """
    if getattr(cmd_term, "body_envelope", None) is not None:
        return "body"
    if callable(getattr(cmd_term, "schedule_hook", None)):
        return "world"
    return None


def _route_check(rows: str, env_frame, adapter: str, *, grid: bool = False, adapter_turns=None) -> str:
    """The pairing of the rows' route and the head's frame -> the run's route; SystemExit otherwise.

    ``rows``: ``"v3"`` (body rows routed through the term), ``"world"`` (v1 / v2 world rows) or
    ``"body"`` (v1 / v2 forward / sideways body rows, written into ``vel_command_b``). ``env_frame``:
    :func:`_env_command_frame`. Allowed (gate 0 INVALID otherwise):

    ========  ==========  ==============  ==============
    rows      head frame  adapter         route
    ========  ==========  ==============  ==============
    v3        body        none            ``term``  (never on an ``envelope_grid`` row)
    v3        world       body_hold       ``body_hold``
    world     world/-     none            ``legacy``
    world     body        world_rate      ``world_rate``
    body      world/-     none            ``legacy``
    ========  ==========  ==============  ==============

    ``--adapter-turns off`` is meaningful for ``world_rate`` only and refused elsewhere.
    """
    if adapter not in COMMAND_ADAPTERS:
        raise SystemExit(f"--command-adapter {adapter!r}: expected one of {COMMAND_ADAPTERS}")
    if adapter_turns is not None and adapter_turns not in ADAPTER_TURNS:
        raise SystemExit(f"--adapter-turns {adapter_turns!r}: expected one of {ADAPTER_TURNS}")
    if adapter_turns == "off" and adapter != "world_rate":
        raise SystemExit(f"--adapter-turns off applies to --command-adapter world_rate only (got {adapter})")
    if rows == "v3":
        if env_frame == "body" and adapter == "none":
            if grid:
                raise SystemExit("INVALID EVAL (gate 0): a BODY head on the envelope grid is refused -- the grid "
                                 "probes beyond the yaw-rate envelope and is run by WORLD heads through body_hold")
            return "term"
        if env_frame == "world" and adapter == "body_hold":
            return "body_hold"
    elif rows == "world":
        if env_frame != "body" and adapter == "none":
            return "legacy"
        if env_frame == "body" and adapter == "world_rate":
            return "world_rate"
    elif rows == "body":
        if env_frame != "body" and adapter == "none":
            return "legacy"
    raise SystemExit(
        f"INVALID EVAL (gate 0): {rows} rows on a {env_frame or 'non-omni'} command term with --command-adapter "
        f"{adapter}. Allowed: v3 rows -> a body head (none) or a world head (body_hold); v1/v2 world rows -> a "
        "world head (none) or a body head (world_rate); v1/v2 body rows -> a non-body head (none)."
    )


def _world_hook_rows(cmd_term, speed, direction, face) -> None:
    """``CrabHexOmniCommand.schedule_hook`` for PER-ENV rows (``(N,)`` tensors), the knob-off hook.

    Statement for statement the hook's body with the relay hysteresis, the slot latch and the stand
    hold off (the installer refuses a term with any of them armed): the three world fields, the
    pool-less type, ``_write_command(apply_hold=False)``, then ``slot = moving + 2 turning`` from the
    RAW relay output.
    """
    ok = (torch.isfinite(speed).all() & (speed >= 0.0).all() & torch.isfinite(direction).all()
          & torch.isfinite(face).all())
    if not bool(ok):
        raise ValueError("body_hold: a per-env world row is non-finite or has a negative speed")
    cmd_term.travel_dir_w[:] = direction
    cmd_term.speed_cmd[:] = speed
    cmd_term.heading_target[:] = face
    cmd_term.type_id[:] = -1
    cmd_term._write_command(slice(None), apply_hold=False)
    moving = cmd_term.speed_cmd > 0.0
    turning = cmd_term.vel_command_b[:, 2] != 0.0
    cmd_term.slot_id[:] = moving.long() + 2 * turning.long()


def _body_hook_rows(cmd_term, vx, vy, wz, mm, ellipse, walk_floor: float) -> None:
    """``CrabHexOmniBodyCommand.schedule_hook_body`` for PER-ENV rows (``(N,)`` tensors).

    Validated against the term's own envelope by the ONE definition (``mm.body_cmd_violation_mask``;
    the first violating env is named), then: the held state, ``vel_command_b`` = the row verbatim,
    ``slot_id = slot_from_body_cmd``, ``type_id = -1`` and the legacy world fields.
    """
    bad = mm.body_cmd_violation_mask(vx, vy, wz, cmd_term.body_envelope, ellipse, walk_floor)
    if bool(bad.any()):
        i = int(torch.nonzero(bad)[0])
        why = mm.body_cmd_violations(float(vx[i]), float(vy[i]), float(wz[i]), cmd_term.body_envelope, ellipse,
                                     walk_floor)
        raise ValueError(f"world_rate: env {i} ({float(vx[i])}, {float(vy[i])}, {float(wz[i])}) is outside the "
                         f"body envelope: {why}")
    moving = (vx != 0.0) | (vy != 0.0)
    zero = torch.zeros_like(vx)
    cmd_term.body_phi[:] = torch.where(moving, torch.atan2(vy, vx), zero)
    cmd_term.body_speed[:] = torch.where(moving, torch.hypot(vx, vy), zero)
    cmd_term.body_wz[:] = wz
    cmd_term.slot_id[:] = mm.slot_from_body_cmd(vx, vy, wz)
    cmd_term.type_id[:] = -1
    cmd_term.vel_command_b[:, 0] = vx
    cmd_term.vel_command_b[:, 1] = vy
    cmd_term.vel_command_b[:, 2] = wz
    cmd_term._write_legacy(slice(None))


def _row_label(compiled, hold_labels, idx: int) -> str:
    seg = int(compiled.segment_id[idx, 0])
    return hold_labels[seg] if 0 <= seg < len(hold_labels) else "prologue"


def _angle_dev(a, b) -> float:
    d = a - b
    return float(torch.atan2(torch.sin(d), torch.cos(d)).abs().max().item())


def _install_schedule_override_body(cmd_term, compiled, device, hold_labels) -> dict:
    """v3 rows on a BODY head (route ``term``): the term's own ``schedule_hook_body`` every step.

    The same ``compute`` slot :func:`_install_schedule_override_world` uses (after physics and any
    reset, before the observation), so ``cmd_applied[t]`` is the command ``obs[t]`` carries. Rows are
    python floats (every v3 row is uniform). ``state_dev(t)`` is the schedule-state check: the term's
    held ``(body_speed, body_phi, body_wz)`` against the scheduled row, which a leaked reset-driven
    resample would change.
    """
    del device
    if getattr(cmd_term, "body_envelope", None) is None or not callable(getattr(cmd_term, "schedule_hook_body", None)):
        raise SystemExit(f"v3 rows need the omni BODY command term (schedule_hook_body); got {type(cmd_term).__name__}")
    n_steps = int(compiled.n_steps)
    state = {"step": 0}

    def _row(step: int):
        idx = min(max(int(step), 0), n_steps - 1)
        return compiled.body_row(idx, label=_row_label(compiled, hold_labels, idx))

    def _schedule_compute(self, dt: float) -> None:
        self.schedule_hook_body(_row(state["step"]))
        self._update_metrics()

    def _state_dev(t: int) -> float:
        r = _row(t)
        speed = math.hypot(r.vx, r.vy)
        phi = math.atan2(r.vy, r.vx) if speed > 0.0 else 0.0
        return max(float((cmd_term.body_speed - speed).abs().max().item()),
                   _angle_dev(cmd_term.body_phi, phi), float((cmd_term.body_wz - r.wz).abs().max().item()))

    cmd_term.compute = types.MethodType(_schedule_compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    cmd_term.schedule_hook_body(_row(0))
    state["apply"] = lambda t: cmd_term.schedule_hook_body(_row(t))
    state["row"] = _row
    state["state_dev"] = _state_dev
    state["record"] = {}
    return state


def _install_adapter_body_hold(cmd_term, compiled, device, hold_labels, *, mm, spawn_yaw: float,
                               windup: float = BODY_HOLD_WINDUP_RAD) -> dict:
    """v3 rows on a WORLD head (route ``body_hold``, PLAN D6): per env, per step,
    ``face = mm.body_hold_step(face, yaw, wz, dt, windup)`` then the world hook on
    ``mm.body_hold_world_row(vx, vy, wz, face, yaw)`` = ``(|v|, yaw + atan2(vy, vx), face)``.

    ``face`` starts at the spawn yaw (the ``first_face`` pin), is CARRIED across holds, and restarts
    at the spawn yaw on every env whose episode was just reset (``episode_length_buf == 0`` inside
    ``compute`` -- the reset runs before the command manager, and the env re-spawns at the pin). The
    pre-loop ``apply`` re-seeds it at the spawn yaw without integrating. Recorded per step as
    ``adapter_face`` (``state["record"]``). The term's world state against the last applied row is the
    schedule-state check.
    """
    del device
    if not callable(getattr(cmd_term, "schedule_hook", None)) or getattr(cmd_term, "body_envelope", None) is not None:
        raise SystemExit(f"--command-adapter body_hold needs the WORLD omni command term; got {type(cmd_term).__name__}")
    armed = [name for name, on in (("relay_hyst", getattr(cmd_term, "_relay_hyst", None) is not None),
                                   ("eval_slot_latch", bool(getattr(cmd_term, "_slot_latch", False))),
                                   ("stand_hold", bool(getattr(cmd_term, "_stand_hold", False)))) if on]
    if armed:
        raise SystemExit(f"--command-adapter body_hold drives the knob-off world hook only; this head arms {armed}")
    n_steps = int(compiled.n_steps)
    yaw0 = cmd_term.robot.data.heading_w
    spawn = torch.full_like(yaw0, float(spawn_yaw))
    state = {"step": 0, "face": spawn.clone()}
    applied: dict = {}

    def _row(step: int):
        idx = min(max(int(step), 0), n_steps - 1)
        return compiled.body_row(idx, label=_row_label(compiled, hold_labels, idx))

    def _apply(step: int, *, advance: bool, dt: float = 0.0) -> None:
        r = _row(step)
        yaw = cmd_term.robot.data.heading_w
        vx, vy, wz = (torch.full_like(yaw, float(v)) for v in (r.vx, r.vy, r.wz))
        if advance:
            reset = cmd_term._env.episode_length_buf == 0
            face = torch.where(reset, spawn, mm.body_hold_step(state["face"], yaw, wz, float(dt), float(windup)))
        else:
            face = spawn.clone()
        state["face"] = face
        wr = mm.body_hold_world_row(vx, vy, wz, face, yaw)
        _world_hook_rows(cmd_term, wr.speed, wr.dir, wr.face)
        applied.update(speed=wr.speed.clone(), dir=wr.dir.clone(), face=wr.face.clone())

    def _schedule_compute(self, dt: float) -> None:
        _apply(state["step"], advance=True, dt=dt)
        self._update_metrics()

    def _state_dev(t: int) -> float:
        del t
        return max(float((cmd_term.travel_dir_w - applied["dir"]).abs().max().item()),
                   float((cmd_term.speed_cmd - applied["speed"]).abs().max().item()),
                   _angle_dev(cmd_term.heading_target, applied["face"]))

    cmd_term.compute = types.MethodType(_schedule_compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    _apply(0, advance=False)
    state["apply"] = lambda t: _apply(t, advance=False)
    state["row"] = _row
    state["state_dev"] = _state_dev
    state["record"] = {"adapter_face": lambda: state["face"]}
    state["record_dtypes"] = {"adapter_face": torch.float32}
    return state


def _world_rate_cap(cmd_term, scenario) -> float:
    """The relay saturation ``world_rate`` reproduces: the HEAD's own ``cfg.ang_vel_max`` (what its world term would
    use), refused when the row manifest's ``ang_vel_max`` says otherwise (step-2 review, 2026-10-15: equal today at
    0.3; an overlay that moved ``KRABBY_OMNI_ANG_VEL_MAX`` would otherwise break "the world term's command" silently)."""
    head = float(cmd_term.cfg.ang_vel_max)
    man = getattr(scenario, "ang_vel_max", None)
    if man is not None and abs(float(man) - head) > 1e-9:
        raise SystemExit(f"INVALID EVAL (gate 0): world_rate relay cap mismatch -- head cfg ang_vel_max {head} vs "
                         f"manifest ang_vel_max {float(man)}")
    return head


def _install_adapter_world_rate(cmd_term, compiled, device, hold_labels, *, mm, ang_vel_max: float, turns: bool,
                                walk_floor: float) -> dict:
    """v1 / v2 WORLD rows on a BODY head (route ``world_rate``, PLAN D6).

    Per step, per env, the row becomes the body command the WORLD term would produce -- the world
    term's own math, ``mm.body_command_from_world`` (the head's ellipse) and ``mm.heading_rate_command``
    (the ROW MANIFEST's ``ang_vel_max``, the head's stiffness and dead band) -- then
    ``mm.shape_body_command(..., turns)`` into the head's OWN envelope (``turns=False``: wz = 0, a stage
    with no turn slots), then :func:`_body_hook_rows`. Recorded per step: ``adapter_clipped`` (the
    shaper changed the command) and ``adapter_wz_raw`` (the relay output before shaping); the world
    row's facing target is exposed as ``state["heading_target"]`` so the run's ``heading_err`` -- and
    every legacy facing metric -- is scored against the row's face, not the body term's (yaw-following)
    legacy field.
    """
    if getattr(cmd_term, "body_envelope", None) is None:
        raise SystemExit(f"--command-adapter world_rate needs the omni BODY command term; got {type(cmd_term).__name__}")
    cfg = cmd_term.cfg
    a, b, c = (float(x) for x in cfg.speed_ellipse)
    ellipse = (a, b, c)
    stiffness = float(cfg.heading_control_stiffness)
    clip = float(cfg.clips.ang_vel_clip)
    envelope = cmd_term.body_envelope
    n_steps = int(compiled.n_steps)
    uniform = compiled.world_uniform
    if not uniform:
        speed_t = torch.from_numpy(compiled.world_speed).to(device)
        dir_t = torch.from_numpy(compiled.world_dir).to(device)
        face_t = torch.from_numpy(compiled.world_face).to(device)
    yaw0 = cmd_term.robot.data.heading_w
    state = {"step": 0, "face": torch.zeros_like(yaw0), "clipped": torch.zeros_like(yaw0, dtype=torch.bool),
             "wz_raw": torch.zeros_like(yaw0)}
    applied: dict = {}

    def _row(step: int):
        idx = min(max(int(step), 0), n_steps - 1)
        return compiled.row(idx, label=_row_label(compiled, hold_labels, idx))

    def _fields(step: int, yaw):
        idx = min(max(int(step), 0), n_steps - 1)
        if uniform:
            r = compiled.row(idx)
            return tuple(torch.full_like(yaw, float(v)) for v in (r.speed, r.dir, r.face))
        return (speed_t[idx].to(yaw.dtype), dir_t[idx].to(yaw.dtype), face_t[idx].to(yaw.dtype))

    def _apply(step: int) -> None:
        yaw = cmd_term.robot.data.heading_w
        speed, direction, face = _fields(step, yaw)
        xy = mm.body_command_from_world(direction, speed, yaw, a, b, c)
        wz_raw = mm.heading_rate_command(face, yaw, stiffness, float(ang_vel_max), clip)
        vx, vy, wz, clipped = mm.shape_body_command(xy[:, 0], xy[:, 1], wz_raw, envelope, ellipse, walk_floor,
                                                    turns=bool(turns))
        _body_hook_rows(cmd_term, vx, vy, wz, mm, ellipse, walk_floor)
        state.update(face=face, clipped=clipped, wz_raw=wz_raw)
        applied.update(vx=vx.clone(), vy=vy.clone(), wz=wz.clone())

    def _schedule_compute(self, dt: float) -> None:
        _apply(state["step"])
        self._update_metrics()

    def _state_dev(t: int) -> float:
        del t
        vx, vy, wz = applied["vx"], applied["vy"], applied["wz"]
        moving = (vx != 0.0) | (vy != 0.0)
        phi = torch.where(moving, torch.atan2(vy, vx), torch.zeros_like(vx))
        speed = torch.where(moving, torch.hypot(vx, vy), torch.zeros_like(vx))
        return max(float((cmd_term.body_speed - speed).abs().max().item()), _angle_dev(cmd_term.body_phi, phi),
                   float((cmd_term.body_wz - wz).abs().max().item()))

    cmd_term.compute = types.MethodType(_schedule_compute, cmd_term)
    cmd_term.time_left[:] = 1.0e9
    _apply(0)
    state["apply"] = _apply
    state["row"] = _row
    state["state_dev"] = _state_dev
    state["heading_target"] = lambda: state["face"]
    state["record"] = {"adapter_clipped": lambda: state["clipped"], "adapter_wz_raw": lambda: state["wz_raw"]}
    state["record_dtypes"] = {"adapter_clipped": torch.bool, "adapter_wz_raw": torch.float32}
    return state


def _body_cmd_series(route: str, compiled, host: dict):
    """The ``(T, E, 3)`` BODY command each episode was asked for (scoring's ``body_cmd``), or ``None``.

    ``term`` / ``body_hold``: the v3 rows themselves (float64, as compiled). ``world_rate``: the shaped
    command the body head was handed, ``cmd_applied``. ``legacy``: ``None`` (no body block at all).
    """
    if route in ("term", "body_hold"):
        return np.stack([compiled.body_vx, compiled.body_vy, compiled.body_wz], axis=-1)
    if route == "world_rate":
        return np.asarray(host["cmd_applied"], dtype=np.float64)
    return None


def _body_run_meta(scenario, *, route: str, adapter: str, adapter_turns: str, env_frame, env_envelope, cmd_cfg,
                   applied_overrides: dict, max_sched_state_dev: float, walk_floor) -> dict:
    """The run_meta keys of a v3 / adapter run (STEP2_SPEC §2); a legacy run gains none of them."""
    v3 = getattr(scenario, "command_route", None) == S.COMMAND_ROUTE_TERM
    raw_series = ["obs_cmd"] + {"body_hold": ["adapter_face"],
                                "world_rate": ["adapter_clipped", "adapter_wz_raw"]}.get(route, [])
    meta: dict = {
        "command_route": S.COMMAND_ROUTE_TERM if v3 else "world_hook",
        "command_adapter": adapter,
        "adapter_turns": adapter_turns if adapter == "world_rate" else None,
        "route": route,
        "env_command_frame": env_frame,
        "envelope_manifest": (dict(scenario.envelope_block) if v3 and scenario.envelope_block else None),
        "envelope_env": (S.envelope_meta(env_envelope) if env_envelope is not None else None),
        "env_speed_ellipse": [float(x) for x in getattr(cmd_cfg, "speed_ellipse", ())],
        "env_walk_floor": walk_floor,
        "body_window_start_s": float(S.BODY_WINDOW_START_S),
        "obs_cmd_cols": list(range(OBS_CMD_COLS[0], OBS_CMD_COLS[1])),
        "raw_series_body": raw_series,
    }
    if v3:
        meta.update({
            "spawn_yaw_pin": applied_overrides.get("spawn_yaw_pin"),
            "spawn_yaw_pin_rsi": applied_overrides.get("spawn_yaw_pin_rsi"),
            "hold_body_cmds": S.body_hold_commands(scenario),
            "speed_ellipse": dict(zip(("fwd", "lat", "back"), scenario.get_speed_ellipse())),
            "travel_yaw_mode": "per_step",
            "schedule_state_max_deviation": max_sched_state_dev,
            "command_conversion": {
                "hook": ("cmd_term.schedule_hook_body(BodyScheduleRow(vx, vy, wz))" if route == "term" else
                         "body_hold: face = body_hold_step(face, yaw, wz, dt, windup); "
                         "schedule_hook(|v|, yaw + atan2(vy, vx), face) (per-env twin of the knob-off hook)"),
                "row_fields": ["vx (body m/s)", "vy (body m/s)", "wz (body rad/s)"],
                "travel_yaw_per_step": "atan2(vel_command_b[:, 1], vel_command_b[:, 0])",
                "written_at": "command_manager.compute() inside env.step(), once per step",
                "schedule_state_check": ("route term: the term's held (body_speed, body_phi, body_wz) vs the row; "
                                         "body_hold: the world term's (travel_dir_w, speed_cmd, heading_target) "
                                         "vs the adapter's last applied row"),
            },
        })
    if route == "body_hold":
        meta["adapter"] = {"name": "body_hold", "windup_rad": BODY_HOLD_WINDUP_RAD,
                           "rule": "face = yaw + clamp(wrap(face + wz dt - yaw), +-windup); face starts at the "
                                   "spawn yaw pin, is carried across holds and restarts at it on every reset; "
                                   "dir = yaw + atan2(vy, vx), speed = |v|",
                           "raw_series": ["adapter_face"]}
    elif route == "world_rate":
        meta["adapter"] = {"name": "world_rate", "turns": adapter_turns == "on",
                           "ang_vel_max": float(scenario.ang_vel_max),
                           "heading_control_stiffness": float(getattr(cmd_cfg, "heading_control_stiffness", 0.0)),
                           "ang_vel_clip": float(cmd_cfg.clips.ang_vel_clip),
                           "rule": "xy = body_command_from_world(row.dir, row.speed, yaw, head ellipse); wz = "
                                   "heading_rate_command(row.face, yaw, stiffness, manifest ang_vel_max, clip); "
                                   "shape_body_command(xy, wz, head envelope, turns) -> schedule_hook_body",
                           "heading_err": "wrap(row.face - heading_w): facing scored against the world row",
                           "raw_series": ["adapter_clipped", "adapter_wz_raw"]}
    return meta


def _terrain_z_under_feet(foot_pos_w: torch.Tensor, mesh, device) -> torch.Tensor:
    """Exact ground height under each footpad via a downward raycast. ``foot_pos_w`` is (E, 6, 3).

    Beats both the crude ``root_pos_w[2] - 1.0`` approximation used by ``reward_foot_clearance``
    and a height-scanner lookup: the scanner's grid is body-offset and does not cover the rear feet.
    """
    starts = foot_pos_w.clone()
    starts[..., 2] += 5.0
    dirs = torch.zeros_like(starts)
    dirs[..., 2] = -1.0
    hits = raycast_mesh(starts.reshape(-1, 3).contiguous(), dirs.reshape(-1, 3).contiguous(), mesh=mesh)[0]
    return hits.reshape(foot_pos_w.shape)[..., 2]


def _joint_groups(names) -> dict[str, list[int]]:
    """Map joint-name suffix -> column indices.

    Column order follows articulation order (``preserve_order`` is False on the action term), so the
    groups must be derived from the names rather than assumed to be contiguous blocks.
    """
    groups: dict[str, list[int]] = {"camshaft": [], "hip_femur": [], "femur_tibia": []}
    for i, name in enumerate(names):
        if "CamShaft" in name:
            groups["camshaft"].append(i)
        elif "Hip_Femur" in name:
            groups["hip_femur"].append(i)
        elif "Femur_Tibia" in name:
            groups["femur_tibia"].append(i)
    return {k: v for k, v in groups.items() if v}


# --------------------------------------------------------------------------------------------
# Mirror canonicalization (--canon; side-bisect ANALYSIS.md section 4 step 1). Pure torch/numpy
# helpers, kept free of Isaac and of module globals so the unit suite can lift them out of this
# file with ``ast`` (tests/unit/test_crab_hex_omni_canon_eval.py).
# --------------------------------------------------------------------------------------------
#: Substring every omni gym id carries (``Isaac-Crab-Hex-Omni-Walk-Play-v0``, ...).
CANON_TASK_TOKEN = "-Omni-"
CANON_MODES = ("off", "wave", "cmd")
#: |scheduled body-lateral speed| at or below this is "no lateral direction" (stand, fwd, back).
CANON_WAVE_EPS = 1.0e-6


def _canon_check_args(mode: str, hyst: float, task: str, *, zero_actions: bool) -> None:
    """Refuse a --canon run the hook cannot serve exactly (SystemExit with the reason)."""
    if mode not in CANON_MODES:
        raise SystemExit(f"--canon {mode!r}: expected one of {CANON_MODES}")
    if mode == "off":
        return
    if CANON_TASK_TOKEN not in str(task):
        raise SystemExit(
            f"--canon {mode} needs an omni task (id containing {CANON_TASK_TOKEN!r}); got {task!r}. "
            "The L/R canonicalization maps are the omni observation's (crab_hex_omni_mirror.build_mirrors)."
        )
    if zero_actions:
        raise SystemExit("--canon applies to the policy branch only; it is meaningless with --zero-actions")
    if not (float(hyst) >= 0.0):
        raise SystemExit(f"--canon-hyst must be >= 0 m/s, got {hyst!r}")


def _canon_hyst_update(prev, vy, hyst: float):
    """Per-env canonicalization flag from the live body-frame vy command, with hysteresis.

    ``prev is None`` (first step of an episode/wave) initializes from the command's sign: on iff
    ``vy < 0``. Afterwards: on when ``vy < -hyst``, off when ``vy > +hyst``, otherwise ``prev``.
    """
    if prev is None:
        return vy < 0.0
    on = torch.ones_like(prev)
    off = torch.zeros_like(prev)
    return torch.where(vy < -hyst, on, torch.where(vy > hyst, off, prev))


def _canon_lateral(compiled) -> "np.ndarray":
    """(T, E) scheduled BODY-lateral speed: ``speed * sin(dir - face)`` on world rows, cmd vy on body rows."""
    if getattr(compiled, "world_dir", None) is not None:
        return np.asarray(compiled.world_speed, dtype=np.float64) * np.sin(
            np.asarray(compiled.world_dir, dtype=np.float64) - np.asarray(compiled.world_face, dtype=np.float64)
        )
    return np.asarray(compiled.cmd, dtype=np.float64)[..., 1]


def _canon_wave_flags(lateral, eps: float = CANON_WAVE_EPS) -> "np.ndarray":
    """(T, E) bool 'wave' flags from the scheduled lateral speed.

    A step whose |lateral| > eps is decided by its sign (on iff lateral < 0, i.e. commanded -y).
    An undecided step (a stand / settle / fore-aft hold) takes the NEXT decided step's flag -- so
    a settle is mirrored exactly like the hold it precedes -- else the previous decided step's,
    else off. Holds are constant, so the result is constant per hold.
    """
    lat = np.asarray(lateral, dtype=np.float64)
    n_t, n_e = lat.shape
    decided = np.abs(lat) > eps
    val = lat < 0.0
    t_idx = np.broadcast_to(np.arange(n_t)[:, None], (n_t, n_e))
    nxt = np.where(decided, t_idx, n_t)
    nxt = np.minimum.accumulate(nxt[::-1], axis=0)[::-1]
    prv = np.maximum.accumulate(np.where(decided, t_idx, -1), axis=0)
    src = np.where(nxt < n_t, nxt, prv)
    cols = np.broadcast_to(np.arange(n_e)[None, :], (n_t, n_e))
    return np.where(src >= 0, val[np.clip(src, 0, max(n_t - 1, 0)), cols], False)


def _canon_policy_step(obs, flag, lr, estimator, policy, priv_start: int, priv_end: int, num_prop: int):
    """One canonicalized teacher step: ``M_y`` in, policy + estimator, ``M_y`` out, per env.

    ``obs`` (the RAW observation) is never written; every recorder keeps reading it. Rows whose
    flag is off see exactly the uncanonicalized computation.
    """
    m = flag.reshape(-1, 1)
    obs_c = torch.where(m, lr.mirror_obs(obs), obs)
    obs_c[:, priv_start:priv_end] = estimator.inference(obs_c[:, :num_prop])
    a = policy(obs_c, hist_encoding=True)
    return torch.where(m, lr.mirror_actions(a), a)


def _canon_flips(flags, n_steps) -> list:
    """Per-episode count of flag changes over each episode's recorded steps. ``flags`` is (T, E)."""
    f = np.asarray(flags, dtype=bool)
    out = []
    for e, n in enumerate(n_steps):
        col = f[: int(n), e]
        out.append(int(np.count_nonzero(col[1:] != col[:-1])) if col.size > 1 else 0)
    return out


# --------------------------------------------------------------------------------------------
# The omni depth student and the payload record (M18 Task 4 pipeline, E1, 2026-10-16;
# crab_hex_omni_task/experiments/2026-10-16_task4_pipeline DESIGN §4 E1). Pure helpers (``Path`` /
# ``hashlib`` / ``yaml`` only, no module globals but these constants), so the unit suite lifts them out
# of this file with ``ast`` (tests/unit/test_task4_eval.py). The student's per-step computation is NOT
# here: it is ``OmniStudentStep`` (the trainer's / play.py's), called from the policy branch of main().
# --------------------------------------------------------------------------------------------
#: ``run_meta["payload"]["by_wave"]`` (suite rows): the per-env fields a reset re-draws.
PAYLOAD_PER_DRAW_KEYS = ("resets_per_env", "payload_kg", "payload_com_m", "total_mass_kg", "total_com_m")
#: When ``run_meta["payload"]`` is read: after the reset that applied the episode's payload.
PAYLOAD_READ_AT = ("wave 0 (or the single pass), after the wrapper's initial reset -- the reset whose payload "
                   "draw every recorded episode runs with -- and before step 0; by_wave: the same instant of "
                   "every wave (after its env.reset())")


def _checkpoint_agent_yaml(resume_path) -> "Path | None":
    """The checkpoint's own ``params/agent.yaml`` (the trainer's dump beside ``model_*.pt``), or None."""
    path = Path(resume_path).resolve().parent / "params" / "agent.yaml"
    return path if path.is_file() else None


def _load_agent_params(path) -> dict:
    """A dumped Isaac Lab ``agent.yaml`` as plain data without executing anything: ``!!python/tuple`` -> list,
    every other ``!!python/...`` tag -> None."""
    import yaml  # noqa: PLC0415

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
    data = yaml.load(Path(path).read_text(), Loader=_Loader)  # noqa: S506 -- SafeLoader subclass
    return data if isinstance(data, dict) else {}


def _omni_student_route(*, role_student: bool, task_flag: bool, ckpt_params, ckpt_yaml=None) -> "dict | None":
    """The omni depth-student route of a run, or None (the forward student / a teacher / zero actions).

    The route is taken iff the role resolves to student AND the task's runner cfg marks
    ``depth_encoder.omni_student``. The checkpoint's own ``params/agent.yaml`` (``ckpt_params``; None when
    the checkpoint has none beside it) must agree on the flag -- an omni student checkpoint on a forward
    student task, or a forward one on the omni student task, is refused (gate 0 INVALID) -- and its
    ``depth_encoder.zero_depth`` (the step-8 zeroed-depth pilot) is honoured. ``--policy-role teacher`` on
    Student-Play never reaches the check (``role_student`` False): the teacher branch is unchanged.
    """
    if not role_student:
        return None
    de = ckpt_params.get("depth_encoder") if ckpt_params is not None else None
    de = de if isinstance(de, dict) else {}
    ckpt_flag = bool(de.get("omni_student", False))
    if ckpt_params is not None and ckpt_flag != bool(task_flag):
        raise SystemExit(
            f"INVALID EVAL (gate 0): the checkpoint's params/agent.yaml ({ckpt_yaml}) has depth_encoder.omni_student="
            f"{ckpt_flag} but the task's runner cfg has {bool(task_flag)} -- an omni depth student runs only on "
            "Isaac-Crab-Hex-Omni-Student(-Play)-v0, a forward student never does")
    if not task_flag:
        return None
    zero = bool(de.get("zero_depth", False))
    return {"zero_depth": zero,
            "zero_depth_source": (f"checkpoint params/agent.yaml depth_encoder.zero_depth ({ckpt_yaml})"
                                  if ckpt_params is not None else
                                  "default False (no params/agent.yaml beside the checkpoint)"),
            "checkpoint_agent_yaml": (str(ckpt_yaml) if ckpt_yaml is not None else None)}


def _student_runner_knob_check(rl_cfg_entry, student_runner_cls, refusals) -> None:
    """Gate 0 INVALID, before the agent cfg is built, when the task binds the omni student runner and the process
    environment sets a runner knob that runner refuses (``omni_student_spec.STUDENT_RUNNER_KNOBS_REFUSED``).

    The refusal itself is the runner cfg's (``apply_student_runner_knobs``, a ValueError from its
    ``__post_init__``); this names the remedy. The harness never strips them itself: writing the environment
    after Kit startup moves a same-seed eval into a different outcome class (the env-block note in main()),
    so the ROW RUNNER launches every Isaac-Crab-Hex-Omni-Student* row -- the student's AND T*'s
    ``--policy-role teacher`` row -- with those keys unset. All of them are runner-side training knobs (losses,
    optimizer, std clamp / reset, symmetry): none reaches the env cfg or either head's ``act_inference``.
    ``KRABBY_STD_PARAM`` / ``KRABBY_INIT_STD`` stay (the runner applies them; soft is needed to load std_raw).
    """
    if isinstance(rl_cfg_entry, type) and issubclass(rl_cfg_entry, student_runner_cls) and refusals:
        raise SystemExit(
            "INVALID EVAL (gate 0): this task binds the omni student runner, which applies only KRABBY_STD_PARAM / "
            f"KRABBY_INIT_STD and refuses {', '.join(refusals)}. Launch the row with those keys unset (env -u; the "
            "list is omni_student_spec.STUDENT_RUNNER_KNOBS_REFUSED) -- they are runner-side training knobs that "
            "never reach the env or act_inference.")


def _payload_check_read(meta, wave: int, armed: bool) -> None:
    """Refuse a payload record that would mislead: the env cfg arms the event but the live term gave no record
    (it would read as "no payload"), or the event has not run a reset yet (the pre-payload body)."""
    if armed and meta is None:
        raise SystemExit(f"payload record (wave {wave}): the env cfg arms the payload event but the live event "
                         "manager has no instantiated term to read -- the record would say 'no payload'")
    if meta is not None and not armed:
        raise SystemExit(f"payload record (wave {wave}): a live payload term exists but the env cfg does not arm it")
    if meta is not None and not meta.get("captured"):
        raise SystemExit(f"payload record (wave {wave}): the payload event is armed but has not run a reset yet "
                         "(captured=False) -- the read would describe the body without its payload")


def _payload_run_meta_record(reads: list, suite: bool) -> "dict | None":
    """``run_meta["payload"]``: the FIRST read (``omni_events.payload_run_meta`` after the reset that applied the
    payload), ``None`` when the payload event is off; on a suite row also ``by_wave`` (each wave's re-draw)."""
    if not reads or all(r is None for r in reads):
        return None
    if any(r is None for r in reads):
        raise SystemExit("payload record: the payload event is armed in some waves and not in others")
    out = dict(reads[0])
    out["read_at"] = PAYLOAD_READ_AT
    if suite:
        out["by_wave"] = [{"wave": k, **{key: r.get(key) for key in PAYLOAD_PER_DRAW_KEYS}} for k, r in enumerate(reads)]
    return out


def main() -> None:
    scenario = _resolve_scenario()
    canon_mode = args_cli.canon
    canon_on = canon_mode != "off"
    _canon_check_args(canon_mode, args_cli.canon_hyst, scenario.task, zero_actions=bool(args_cli.zero_actions))
    if canon_on and (getattr(scenario, "command_route", None) is not None or args_cli.command_adapter != "none"):
        raise SystemExit("--canon is defined on the legacy route only (v1/v2 rows, no --command-adapter)")
    # --waves / --trained-categories exist for category-suite rows only; on any other row either
    # flag is an error, so a legacy invocation's run_meta key set can never change.
    try:
        trained_categories = S.suite_cli_args(
            scenario, waves=args_cli.waves, trained_categories=args_cli.trained_categories
        )
    except S.ManifestError as exc:
        raise SystemExit(str(exc)) from exc
    suite_mode = S.uses_waves(scenario)
    started = datetime.now(timezone.utc)

    for key, value in scenario.env_vars.items():
        # Read inside the cfg's __post_init__, so this must happen before parse_env_cfg.
        # NOTE(reproducibility, 2026-09-09): writing ANY environment variable here -- i.e. after
        # Kit has started -- moves this process into a different, equally reproducible outcome
        # class for some scenario/policy pairs (measured: the depth student on slow__A15pB gives
        # 0.79/21 falls with an env block of any content and 0.75/25 without one; the obstacle
        # course and the privileged teacher were insensitive). Same-seed numbers are therefore
        # comparable only between runs with the same manifest shape; treat +-0.04 completion /
        # +-4 falls in 100 as the harness's resolution across manifests.
        import os

        os.environ[key] = value

    # NOTE(2026-09-18, the omni 1c eval defect): what the CONFIG actually saw is the whole
    # process KRABBY_* environment, not just the manifest's ``env:`` block -- the driver passes
    # most of it in the child's environment and the manifest rows that matter carry no block at
    # all, so ``run_meta["env_vars"]`` read ``{}`` for every campaign canary. The seed-3 1c gate
    # then recorded completion 0.00 / 100 falls because ``KRABBY_OMNI_FACING_OBS_CLIP`` was
    # missing from the eval process, and NOTHING in the run's own record said so: the defect was
    # only found by re-deriving the child env from the driver's source. Recording the real
    # environment here makes that class of failure legible in the artifact itself.
    # Scope: KRABBY_* only (the project's own namespace) -- never the whole environment, which
    # carries tokens, paths and machine identity into a file that gets bundled and shared.
    krabby_env = {k: v for k, v in sorted(_ENVIRON.items()) if k.startswith("KRABBY_")}

    env_cfg = parse_env_cfg(
        scenario.task,
        device=args_cli.device,
        num_envs=scenario.episodes,
        use_fabric=not args_cli.disable_fabric,
    )
    applied_overrides = _apply_env_overrides(env_cfg, scenario)

    # Task 4 E1: the omni student runner refuses runner knobs from its cfg's __post_init__; name the remedy
    # (the row runner strips them at launch; this process never writes the environment for it).
    _student_runner_knob_check(gym.spec(scenario.task).kwargs.get("rsl_rl_cfg_entry_point"),
                               CrabHexOmniStudentPPORunnerCfg,
                               _OMNI_STUDENT_SPEC.student_runner_knob_refusals(_ENVIRON))
    agent_cfg = cli_args.parse_rsl_rl_cfg(scenario.task, args_cli)
    print("[DEBUG] agent_cfg parsed, calling gym.make", flush=True)
    env = ParkourRslRlVecEnvWrapper(
        gym.make(scenario.task, cfg=env_cfg, render_mode=None),
        clip_actions=agent_cfg.clip_actions,
    )
    print("[DEBUG] env created", flush=True)
    unwrapped = env.unwrapped
    device = env.device
    dt = float(unwrapped.step_dt)
    num_envs = int(unwrapped.num_envs)
    # One harness serves both the forward task (travel_yaw absent -> 0.0) and the sideways task
    # (travel_yaw == +pi/2); see gait_eval.metrics / gait_eval.report for the rotation convention.
    travel_yaw = float(getattr(unwrapped.cfg, "travel_yaw", 0.0))

    robot = unwrapped.scene["robot"]
    usd_spawned = str(getattr(getattr(robot.cfg, "spawn", None), "usd_path", "<unknown>"))
    if args_cli.plant:
        # The plant is fixed at config-import time; make sure the requested one actually spawned.
        want = PH.plant_usd_path(args_cli.plant)
        spawned_name = Path(usd_spawned).name
        if (want is None and spawned_name not in PH.MAIN_ASSET_NAMES) or (want is not None and spawned_name != Path(want).name):
            raise SystemExit(f"--plant {args_cli.plant} requested {want or 'the main asset'} but the scene spawned {usd_spawned} "
                             "(KRABBY_HEX_USD_PATH set in the environment wins over --plant; unset it)")
    contact_sensor = unwrapped.scene.sensors["contact_forces"]
    action_term = unwrapped.action_manager.get_term("joint_pos")
    # NOTE(fault-injection sweep, 2026-11-15): the env's fault injector (crab_hex_forward_task/mdp/fault_inject.py,
    # attribute ``fault_inject.ENV_ATTR``), None unless KRABBY_FAULT armed a cell; then every wave start asserts its
    # wave count and the stamp gets the per-(wave, env) onset + dose-probe sidecar. None: nothing below touches it.
    fault_inj = getattr(unwrapped, "_fault_injector", None)

    # Foot order must match gait_eval.metrics.FOOT_ORDER exactly: getting it wrong silently swaps
    # the tripod sets and yields a plausible but wrong score.
    if tuple(M.FOOT_ORDER) != tuple(CRAB_HEX_FOOTPAD_BODY_NAMES):
        raise SystemExit(
            f"foot order mismatch: metrics.FOOT_ORDER={M.FOOT_ORDER} vs "
            f"CRAB_HEX_FOOTPAD_BODY_NAMES={CRAB_HEX_FOOTPAD_BODY_NAMES}"
        )
    foot_body_ids, foot_body_names = robot.find_bodies(list(CRAB_HEX_FOOTPAD_BODY_NAMES), preserve_order=True)
    if tuple(foot_body_names) != tuple(CRAB_HEX_FOOTPAD_BODY_NAMES):
        raise SystemExit(f"articulation returned feet in unexpected order: {foot_body_names}")
    sensor_foot_ids, sensor_foot_names = contact_sensor.find_bodies(
        list(CRAB_HEX_FOOTPAD_BODY_NAMES), preserve_order=True
    )
    # PLAN G (2026-09-02): leg-link net contact forces make leg-leg / leg-body interference
    # visible offline (reward_collision prices hip/femur only; tibias were invisible).
    sensor_leg_ids, sensor_leg_names = contact_sensor.find_bodies([".*_Hip", ".*_Femur", ".*_Tibia"])

    policy = None
    depth_encoder = None
    estimator = None
    is_student = False
    # Task 4 E1: the shared omni student step (None on every other run) and its checkpoint-derived settings.
    omni_step = None
    omni_student_settings = None
    sample_actions_std = None
    if args_cli.sample_actions and args_cli.zero_actions:
        raise SystemExit("--sample-actions and --zero-actions are mutually exclusive")
    checkpoint_sha = None
    num_prop = num_scan = num_priv_explicit = 0

    if not args_cli.zero_actions:
        if not scenario.checkpoint:
            raise SystemExit("no checkpoint given; pass --checkpoint or use --zero-actions")
        resume_path = retrieve_file_path(scenario.checkpoint)
        checkpoint_sha = _sha256(Path(resume_path))
        if scenario.checkpoint_sha256 and checkpoint_sha != scenario.checkpoint_sha256:
            msg = (
                f"checkpoint sha256 mismatch for scenario {scenario.id!r}:\n"
                f"  manifest: {scenario.checkpoint_sha256}\n  actual:   {checkpoint_sha}\n"
                "The manifest pins the checkpoint the committed baseline was produced from."
            )
            if not args_cli.allow_checkpoint_sha_mismatch:
                raise SystemExit(msg + "\nPass --allow-checkpoint-sha-mismatch to override.")
            print(f"[WARN] {msg}", flush=True)

        # Task 4 E1: the omni depth student route (the same role rule as ``is_student`` below), decided before the
        # runner is built so a zeroed-depth checkpoint's flag reaches the runner cfg exactly as its training
        # run's Hydra override put it there (``OmniStudentStep.from_runner`` reads it from ``runner.cfg``).
        _role_student = (args_cli.policy_role == "student" if args_cli.policy_role != "auto"
                         else agent_cfg.algorithm.class_name == "DistillationWithExtractor")
        _ckpt_yaml = _checkpoint_agent_yaml(resume_path) if _role_student else None
        omni_student_settings = _omni_student_route(
            role_student=_role_student, task_flag=is_omni_student(agent_cfg),
            ckpt_params=(_load_agent_params(_ckpt_yaml) if _ckpt_yaml is not None else None), ckpt_yaml=_ckpt_yaml)
        if omni_student_settings is not None and omni_student_settings["zero_depth"]:
            agent_cfg.depth_encoder.zero_depth = True
        runner = make_on_policy_runner(env, agent_cfg_to_train_dict(agent_cfg), log_dir=None, device=device)
        print(f"[INFO] loading checkpoint: {resume_path}", flush=True)
        runner.load(resume_path)
        # NOTE: unlike scripts/rsl_rl/play.py this deliberately does NOT export jit/onnx -- the
        # harness must never write next to a checkpoint it is measuring.
        estimator_paras = agent_cfg.to_dict()["estimator"]
        num_prop = int(estimator_paras["num_prop"])
        num_scan = int(estimator_paras["num_scan"])
        num_priv_explicit = int(estimator_paras["num_priv_explicit"])
        is_student = agent_cfg.algorithm.class_name == "DistillationWithExtractor"
        if args_cli.policy_role != "auto":
            is_student = args_cli.policy_role == "student"
            print(f"[INFO] policy role forced to {args_cli.policy_role}", flush=True)
        if canon_on and is_student:
            raise SystemExit("--canon is implemented for the teacher (estimator + policy) branch only; "
                             "this run resolved to the depth student (pass --policy-role teacher or drop --canon)")
        if is_student:
            policy = runner.get_inference_depth_policy(device=device)
            depth_encoder = runner.get_depth_encoder_inference_policy(device=device)
            if omni_student_settings is not None:
                # Task 4 E1: the ONE shared omni student step (play.py's construction: every network in eval
                # mode -- the estimator too, whose output the step writes -- then from_runner).
                runner.get_estimator_inference_policy(device=device)
                omni_step = OmniStudentStep.from_runner(runner, device=device)
        else:
            policy = runner.get_inference_policy(device=device)
            estimator = runner.get_estimator_inference_policy(device=device)
        if (omni_student_settings is not None) != (omni_step is not None):
            raise SystemExit("internal: the omni student route and the resolved role disagree")
        if args_cli.sample_actions:
            if is_student:
                raise SystemExit("--sample-actions: the depth student is a deterministic actor (no "
                                 "Gaussian to sample); teacher checkpoints only")
            if agent_cfg.to_dict().get("empirical_normalization"):
                raise SystemExit("--sample-actions: empirical_normalization is not supported here")
            _pol_module = runner.alg.policy
            # ``act`` = update_distribution (the training std, clamped exactly as in training by the
            # crab actor-critic) + a Normal sample. Diagnostic only; see the flag's help.
            policy = lambda _obs, hist_encoding=True: _pol_module.act(_obs, hist_encoding=hist_encoding)  # noqa: E731
            if getattr(_pol_module, "noise_std_type", None) == "soft":
                # KRABBY_STD_PARAM=soft (PPO-construction plan): the parameter is unconstrained;
                # record the sigma the distribution actually samples with.
                _std = _pol_module.effective_std()
            else:
                _std = getattr(_pol_module, "std", None)
                if _std is None and getattr(_pol_module, "log_std", None) is not None:
                    _std = torch.exp(_pol_module.log_std)
            sample_actions_std = [float(v) for v in _std.detach().cpu().reshape(-1)] if _std is not None else None
            print(f"[WARN] --sample-actions: SAMPLED rollout at the training std {sample_actions_std} "
                  "(diagnostic only, never a gate)", flush=True)

    if suite_mode:
        # Category suite (plan D2): one uniform two-hold schedule [settle, hold_k] per wave, every
        # wave the same length; wave 0's is installed below exactly as a single-pass row's is.
        wave_compiled = [S.compile_wave(scenario, k, dt=dt, num_envs=num_envs) for k in range(scenario.waves)]
        compiled = wave_compiled[0]
    else:
        compiled = S.compile_schedule(scenario, dt=dt, num_envs=num_envs)
    cmd_tensor = torch.from_numpy(compiled.cmd).to(device)
    delta_yaw_tensor = (
        torch.from_numpy(compiled.delta_yaw).to(device) if compiled.delta_yaw is not None else None
    )
    if omni_step is not None and delta_yaw_tensor is not None:
        raise SystemExit(f"scenario {scenario.id!r} injects delta_yaw into obs cols 6-7 (a forward yaw probe); the "
                         "omni depth student never takes that route (its facing command is cols 6-7 as the env built "
                         "them; the shared step never writes them)")
    T = compiled.n_steps

    cmd_term = unwrapped.command_manager.get_term("base_velocity")
    if not isinstance(cmd_term, UniformParkourCommand):
        raise SystemExit(f"base_velocity must be UniformParkourCommand, got {type(cmd_term)}")
    world_frame = scenario.command_frame == "world"
    # NOTE(robot-frame velocity commands campaign, 2026-10-15; STEP2_SPEC §2): the ROUTE CHECK -- the
    # rows' route (v3 body rows / v1-v2 world rows / v1-v2 body rows) x the head's command frame x the
    # named adapter (_route_check's table; anything else is gate 0 INVALID). Pure attribute reads:
    # nothing here touches the env, the RNG or the legacy path, which is route "legacy" (every v1/v2
    # row without an adapter) and runs exactly the code it always ran.
    env_frame = _env_command_frame(cmd_term)
    rows_kind = ("v3" if getattr(scenario, "command_route", None) == S.COMMAND_ROUTE_TERM
                 else ("world" if world_frame else "body"))
    route = _route_check(rows_kind, env_frame, args_cli.command_adapter, grid=(scenario.kind == S.GRID_KIND),
                         adapter_turns=args_cli.adapter_turns)
    adapter_turns = args_cli.adapter_turns or "on"
    # hook_driven: the command term writes vel_command_b itself through a hook (world rows, v3 rows,
    # either adapter) -- for every legacy row exactly ``world_frame``. body_run: a v3 or adapter run.
    hook_driven = world_frame or route in ("term", "body_hold")
    body_run = route != "legacy"
    omni_mm = None
    env_envelope = None
    body_walk_floor = None
    if body_run:
        omni_mm = S.omni_command_math()
        if env_frame == "body":
            from parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_command import omni_walk_floor  # noqa: PLC0415

            env_envelope = cmd_term.body_envelope
            body_walk_floor = float(omni_walk_floor(cmd_term.cfg))
        if route == "term":
            # Every row inside the HEAD's own envelope (the hook would raise mid-install otherwise).
            _ell = tuple(float(x) for x in cmd_term.cfg.speed_ellipse)
            _out = [(h.label, h.vx, h.vy, h.wz, list(_why)) for h in scenario.schedule
                    for _why in [omni_mm.body_cmd_violations(h.vx, h.vy, h.wz, env_envelope, _ell, body_walk_floor)]
                    if _why]
            if _out:
                raise SystemExit(f"INVALID EVAL (gate 0): rows outside the head's own envelope {tuple(env_envelope)}: "
                                 f"{_out}")
    if route == "term":
        override_state = _install_schedule_override_body(cmd_term, compiled, device, compiled.hold_labels)
    elif route == "body_hold":
        override_state = _install_adapter_body_hold(cmd_term, compiled, device, compiled.hold_labels, mm=omni_mm,
                                                    spawn_yaw=float(scenario.spawn_yaw_rad() or 0.0))
    elif route == "world_rate":
        override_state = _install_adapter_world_rate(cmd_term, compiled, device, compiled.hold_labels, mm=omni_mm,
                                                     ang_vel_max=_world_rate_cap(cmd_term, scenario),
                                                     turns=(adapter_turns == "on"), walk_floor=body_walk_floor)
    elif world_frame:
        override_state = _install_schedule_override_world(
            cmd_term, compiled, device, compiled.hold_labels
        )
    else:
        override_state = _install_schedule_override(cmd_term, cmd_tensor)

    heading_stiffness = float(getattr(env_cfg.commands.base_velocity, "heading_control_stiffness", 0.8))
    ang_vel_clip = float(getattr(env_cfg.commands.base_velocity.clips, "ang_vel_clip", 0.4))
    ang_vel_max = float(getattr(env_cfg.commands.base_velocity, "ang_vel_max", scenario.ang_vel_max))
    observed_command_slots, observed_slots_source = _observed_command_slots(unwrapped)
    policy_sees_command_channel = _policy_sees_command_channels(observed_command_slots)

    mesh = None
    try:
        scanner = unwrapped.scene.sensors.get("height_scanner")
        mesh_key = scanner.cfg.mesh_prim_paths[0] if scanner is not None else "/World/ground"
        mesh = RayCaster.meshes[mesh_key]
    except (KeyError, AttributeError) as exc:  # pragma: no cover - depends on scene
        print(f"[WARN] terrain raycast unavailable ({exc}); falling back to root-offset ground.", flush=True)

    n_joints = int(robot.num_joints)
    n_actions = int(unwrapped.action_manager.total_action_dim)
    buf = {
        "foot_force_norm": torch.zeros(T, num_envs, 6, device=device),
        "foot_pos_w": torch.zeros(T, num_envs, 6, 3, device=device),
        "foot_lin_vel_w": torch.zeros(T, num_envs, 6, 3, device=device),
        "foot_ang_vel_w": torch.zeros(T, num_envs, 6, 3, device=device),
        "terrain_z": torch.zeros(T, num_envs, 6, device=device),
        "root_pos_w": torch.zeros(T, num_envs, 3, device=device),
        "root_quat_w": torch.zeros(T, num_envs, 4, device=device),
        "root_lin_vel_b": torch.zeros(T, num_envs, 3, device=device),
        "root_ang_vel_b": torch.zeros(T, num_envs, 3, device=device),
        "cmd_applied": torch.zeros(T, num_envs, 3, device=device),
        "obs_cmd_vx": torch.zeros(T, num_envs, device=device),
        "actions": torch.zeros(T, num_envs, n_actions, device=device),
        "joint_vel": torch.zeros(T, num_envs, n_joints, device=device),
        "applied_torque": torch.zeros(T, num_envs, n_joints, device=device),
        "done": torch.zeros(T, num_envs, dtype=torch.bool, device=device),
        "crab_failure": torch.zeros(T, num_envs, dtype=torch.bool, device=device),
        # PLAN G additions: exact whole-body CoM (with run_meta body masses), FK cross-checks,
        # and leg-link contact visibility for the morphology campaign's offline metrics.
        "joint_pos": torch.zeros(T, num_envs, n_joints, device=device),
        "body_pos_w": torch.zeros(T, num_envs, int(robot.num_bodies), 3, device=device),
        "leg_contact_force": torch.zeros(T, num_envs, len(sensor_leg_ids), device=device),
    }
    # Gait-motion-quality plan step 1: the gait clock's running state (stopped -> running = a
    # restart) and the 12 linear-actuator rod speeds, both read off the action term after each
    # env.step (process_actions / apply_actions of THAT step). Absent on an action term without them.
    _clock_stop = None
    if hasattr(action_term, "clock_cmd_speed"):
        from parkour_tasks.crab_hex_forward_task.mdp import crab_hex_dimensions as _dims  # noqa: PLC0415

        _clock_stop = float(_dims.CLOCK_CMD_STOP_M_S)
        buf["clock_cmd_speed"] = torch.zeros(T, num_envs, device=device)
        buf["clock_running"] = torch.zeros(T, num_envs, dtype=torch.bool, device=device)
    _has_rods = hasattr(action_term, "hip_rod_speed") and hasattr(action_term, "knee_rod_speed")
    if _has_rods:
        _n_rods = int(action_term.hip_rod_speed.shape[1] + action_term.knee_rod_speed.shape[1])
        buf["rod_speed"] = torch.zeros(T, num_envs, _n_rods, device=device)
    if hook_driven:
        # Per-step travel frame (the direction of the body command) and facing error -- the two
        # series the omni scoring needs and a constant travel_yaw cannot express. They live in the
        # raw buffers, not run_meta: (T, E) floats are an npz column, not a JSON field.
        # (2026-10-15: every hook-driven route -- for a legacy row exactly the world rows. A BODY head
        # on v3 rows has no facing target, so it records no heading_err.)
        buf["travel_yaw"] = torch.zeros(T, num_envs, device=device)
        if route != "term":
            buf["heading_err"] = torch.zeros(T, num_envs, device=device)
    # NOTE(clock-deprecation 2026-09-23, plan step 3): world rows record the gait clock's phase
    # (radians, the action term's ``clock_phase``) and the observation's clock dims 15-16 exactly
    # as the policy was fed them, both at the instant the step's observation was built -- so
    # ``clock_obs`` is (sin, cos) of ``clock_phase`` while the clock is visible and (0, 0) under
    # KRABBY_OMNI_CLOCK_HIDE. Body rows (forward / sideways) record neither.
    _record_clock = hook_driven and hasattr(action_term, "clock_phase")
    if _record_clock:
        buf["clock_phase"] = torch.zeros(T, num_envs, device=device)
        buf["clock_obs"] = torch.zeros(T, num_envs, 2, device=device)
    # --canon only (so a canon-off npz key set is unchanged): the per-step canonicalization flag.
    canon_lr = None
    canon_flag = None
    canon_wave = None
    canon_mirror_files: dict[str, str] = {}
    if canon_on:
        buf["canon_flag"] = torch.zeros(T, num_envs, dtype=torch.bool, device=device)
    # v3 / adapter runs only (so a legacy npz key set is unchanged, STEP2_SPEC §2): the observation's
    # command channels 5-10 exactly as the policy consumed them, and the adapter's own series.
    if body_run:
        buf["obs_cmd"] = torch.zeros(T, num_envs, OBS_CMD_COLS[1] - OBS_CMD_COLS[0], device=device)
        for _key, _dtype in (override_state.get("record_dtypes") or {}).items():
            buf[_key] = torch.zeros(T, num_envs, dtype=_dtype, device=device)

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    n_steps_env = torch.zeros(num_envs, dtype=torch.long, device=device)
    term_reason = ["running"] * num_envs
    max_cmd_dev = 0.0
    # World rows only: the schedule-state check (see the loop). Body rows write the whole command
    # tensor on every compute, so "the scheduled row is the one in force" is true by construction
    # there and this stays 0.0.
    max_sched_state_dev = 0.0

    # Category-suite rows run W waves in this one process (plan D2); every other row runs ONE pass
    # of the loop below with none of the wave-only steps (no env.seed, no extra reset, no
    # re-install): configure_seed writes process state, and any env write after Kit startup can
    # flip a same-seed eval between two repeatable outcomes.
    n_waves = scenario.waves if suite_mode else 1
    wave_seeds: list[int] = []
    host_parts: list[dict] = []
    term_reason_all: list[str] = []
    n_steps_all: list[int] = []
    depth_latent = None
    yaw_pred = None
    # Task 4 E1: omni_events.payload_run_meta per wave (or the single pass), read after the reset that applied it.
    payload_reads: list = []
    payload_armed = getattr(getattr(env_cfg, "events", None), PAYLOAD_EVENT_NAME, None) is not None
    if fault_inj is not None:
        # a sensor / depth / anchor fault acts on the student's inputs only: refused for any other resolved role (the
        # teacher reads privileged state the injector never touches, so the fault would be silently bypassed)
        fault_inj.check_role("student" if is_student else ("none" if args_cli.zero_actions else "teacher"))
    print(f"[INFO] scenario={scenario.id} task={scenario.task} envs={num_envs} steps={T} dt={dt:.4f}", flush=True)

    for wave in range(n_waves):
        if suite_mode:
            print(f"[INFO] wave {wave + 1}/{n_waves} start ({wave_compiled[wave].hold_labels[wave + 1]})", flush=True)
            # Re-seed before EVERY wave (wave 0 included) so wave k's initial states do not depend on
            # how many envs fell in wave k-1 -- the precondition for pairing heads on env_index.
            _seed = S.wave_seed(scenario, wave)
            env.seed(_seed)
            wave_seeds.append(_seed)
            # Per-wave bookkeeping starts from scratch; a fallen env stays frozen for the rest of its
            # wave only.
            for _v in buf.values():
                _v.zero_()
            alive = torch.ones(num_envs, dtype=torch.bool, device=device)
            n_steps_env = torch.zeros(num_envs, dtype=torch.long, device=device)
            term_reason = ["running"] * num_envs
            depth_latent = None
            yaw_pred = None
        if omni_step is not None:
            # Task 4 E1: every wave (and the single pass) starts with no GRU state and no held latent.
            omni_step.reset()
        # Wave > 0 touches env state that the previous wave's inference-mode steps own, so its
        # prologue runs in inference mode too; the single pass keeps today's (no) context.
        with (torch.inference_mode() if suite_mode and wave > 0 else contextlib.nullcontext()):
            if suite_mode and wave > 0:
                env.reset()  # every env re-spawns at the pinned yaw
                compiled = wave_compiled[wave]
                if route == "term":
                    override_state = _install_schedule_override_body(cmd_term, compiled, device, compiled.hold_labels)
                elif route == "body_hold":
                    override_state = _install_adapter_body_hold(
                        cmd_term, compiled, device, compiled.hold_labels, mm=omni_mm,
                        spawn_yaw=float(scenario.spawn_yaw_rad() or 0.0))
                elif route == "world_rate":
                    override_state = _install_adapter_world_rate(
                        cmd_term, compiled, device, compiled.hold_labels, mm=omni_mm,
                        ang_vel_max=_world_rate_cap(cmd_term, scenario), turns=(adapter_turns == "on"),
                        walk_floor=body_walk_floor)
                else:
                    override_state = _install_schedule_override_world(
                        cmd_term, compiled, device, compiled.hold_labels
                    )
            obs, extras = env.get_observations()
            # The wrapper's own reset ran before the override existed, so the first observation can
            # carry a randomly resampled command. Re-apply and re-read before logging anything.
            if hook_driven:
                override_state["apply"](0)
            else:
                cmd_term.vel_command_b[:] = cmd_tensor[0]
            obs, extras = env.get_observations()
            # obs at this point reflects the command just seeded above -- track it so the deviation
            # check below always compares an observation against the command that actually produced
            # it, not whatever was written *after*. Getting this backwards produces a spurious
            # "deviation" of exactly the hold-to-hold jump size at every command change, since
            # obs[:, 10] necessarily lags one step behind vel_command_b (the policy acts on last
            # step's observation).
            obs_reflects_cmd = cmd_term.vel_command_b.clone() if hook_driven else cmd_tensor[0].clone()
            # Task 4 E1: the payload record of this wave's episodes. Its reset already ran (the wrapper's for wave
            # 0 / the single pass, env.reset() above for wave > 0); the read touches no sim state (CPU copies).
            payload_reads.append(payload_run_meta(unwrapped))
            _payload_check_read(payload_reads[-1], wave, payload_armed)
            if fault_inj is not None:
                # the injector's own wave count (full explicit resets) must be this wave: its onset-table row
                fault_inj.check_wave(wave)

        if canon_on:
            if canon_lr is None:
                from parkour_tasks.crab_hex_omni_task.mdp import crab_hex_omni_mirror as _omni_mirror  # noqa: PLC0415

                canon_lr, _ = _omni_mirror.build_mirrors(unwrapped, int(obs.shape[1]))
                if int(canon_lr.obs_dim) != int(obs.shape[1]):
                    raise SystemExit(f"--canon: mirror obs_dim {canon_lr.obs_dim} != observation width {obs.shape[1]}")
                for _mod in (_omni_mirror, _omni_mirror._fwd, _omni_mirror._side):
                    _mp = Path(_mod.__file__).resolve()
                    canon_mirror_files[str(_mp)] = _sha256(_mp)
            # Per wave (or the single pass): 'wave' flags come from THIS wave's compiled schedule;
            # 'cmd' re-initializes from the wave's first command.
            canon_flag = None
            canon_wave = (
                torch.from_numpy(_canon_wave_flags(_canon_lateral(compiled))).to(device)
                if canon_mode == "wave"
                else None
            )

        with torch.inference_mode():
            for t in range(T):
                override_state["step"] = t
                if hook_driven:
                    # NOTHING is written here. The term already holds this step's command: the
                    # ``env.step()`` before this one ran ``command_manager.compute()`` ->
                    # ``schedule_hook(row_t)`` -> ``_update_command`` at the post-physics yaw (the
                    # instant training writes at) and the observation manager read that write to build
                    # the ``obs`` this iteration acts on. Re-applying the row here would write it a
                    # SECOND time at the pre-physics yaw of the next step, and since the world -> body
                    # projection and the facing P-control both depend on the live yaw, that second
                    # value is not the one any observation carries. It differs by one control step of
                    # yaw: ~2e-3 m/s on the xy channels, but the yaw-rate channel is DISCONTINUOUS in
                    # yaw -- the dead band flips it between 0 and +-ang_vel_clip at
                    # |facing error| = ang_vel_clip / stiffness, and ``wrap_to_pi`` flips a saturated
                    # command between +-ang_vel_max at |facing error| = pi -- so a fallen robot whose
                    # yaw swept a threshold made obs and the recorded command disagree by up to
                    # 2 * ang_vel_max (0.6). Advancing ``step`` instead keeps ONE write per step, and
                    # obs, ``cmd_applied``, ``travel_yaw``, ``heading_err`` and the deviation check
                    # below all read that single value. ``_row`` clamps, so t + 1 == T is the last row.
                    override_state["step"] = t + 1
                    obs_reflects_cmd = cmd_term.vel_command_b.clone()
                    # The scheduled row must still be the one in force: ``CommandTerm.reset()`` calls
                    # ``_resample_command`` on every env that fell, which draws a RANDOM world
                    # direction / speed / facing. ``_reset_idx`` runs before ``command_manager.compute``
                    # (parkour_manager_based_rl_env.py:142 vs :153), so ``schedule_hook`` overwrites
                    # every env right after -- this asserts it, on the three scheduled world
                    # quantities themselves, which is what a leaked resample would change (the body
                    # path gets the same guarantee for free by writing the whole command tensor).
                    if route == "legacy":
                        _row_t = override_state["row"](t)
                        max_sched_state_dev = max(
                            max_sched_state_dev,
                            (cmd_term.travel_dir_w - _row_t.dir).abs().max().item(),
                            (cmd_term.speed_cmd - _row_t.speed).abs().max().item(),
                            _wrap_to_pi(cmd_term.heading_target - _row_t.face).abs().max().item(),
                        )
                    else:
                        # v3 / adapter routes: the same guarantee on the route's own held state
                        # (the body term's held command, or the world term against the adapter's
                        # last applied row) -- each installer's ``state_dev``.
                        max_sched_state_dev = max(max_sched_state_dev, override_state["state_dev"](t))
                else:
                    cmd_term.vel_command_b[:] = cmd_tensor[t]

                # Free end-to-end proof the override reaches the policy input: observations.py puts
                # commands[:, 0:1] at obs dim 10 (the omni observations put three channels at
                # OBSERVED_COMMAND_SLOTS instead). Check now, before this step's command overwrite
                # makes `obs_reflects_cmd` stale.
                for _slot, _channel in observed_command_slots.items():
                    dev = (obs[:, _slot] - obs_reflects_cmd[:, _channel]).abs().max().item()
                    max_cmd_dev = max(max_cmd_dev, dev)

                if delta_yaw_tensor is not None:
                    # wz cannot reach the policy; delta_yaw is the only steering channel it observes.
                    obs[:, OBS_IDX_DELTA_YAW] = delta_yaw_tensor[t]
                    obs[:, OBS_IDX_DELTA_NEXT_YAW] = delta_yaw_tensor[t]
                    wz_ref = torch.clamp(delta_yaw_tensor[t] * heading_stiffness, -1.0, 1.0)
                    wz_ref = wz_ref * (wz_ref.abs() > ang_vel_clip)
                    cmd_term.vel_command_b[:, 2] = wz_ref

                if args_cli.zero_actions:
                    actions = torch.zeros(num_envs, n_actions, device=device)
                elif is_student:
                    if omni_step is not None:
                        # Task 4 E1: the shared omni student step (tile flags -> field pair and the estimator
                        # write on ITS copy; encode every 5th step; the depth actor). ``obs`` is never written,
                        # so every recorder below reads the observation the env built.
                        actions = omni_step.act(obs, extras["observations"], unwrapped.common_step_counter)
                    else:
                        depth_camera = extras["observations"]["depth_camera"].to(device)
                        # Stay in phase with CrabHexParkourObservations' own 5-step refresh.
                        if unwrapped.common_step_counter % 5 == 0 or depth_latent is None:
                            obs_student = obs[:, :num_prop].clone()
                            obs_student[:, 6:8] = 0
                            latent_and_yaw = depth_encoder(depth_camera, obs_student)
                            depth_latent = latent_and_yaw[:, :-2]
                            yaw_pred = latent_and_yaw[:, -2:]
                        obs[:, 6:8] = 1.5 * yaw_pred
                        if delta_yaw_tensor is not None:
                            obs[:, OBS_IDX_DELTA_NEXT_YAW] = delta_yaw_tensor[t]
                        actions = policy(obs, hist_encoding=True, scandots_latent=depth_latent)
                elif canon_on:
                    # Mirror canonicalization: the flag NEVER comes from the observation (C / C_mo
                    # heads zero the command slots 8-9). 'cmd' reads the live body command -- on
                    # world rows exactly the value this step's obs was built from.
                    if canon_mode == "cmd":
                        canon_flag = _canon_hyst_update(
                            canon_flag, cmd_term.vel_command_b[:, 1], float(args_cli.canon_hyst)
                        )
                    else:
                        canon_flag = canon_wave[min(t, canon_wave.shape[0] - 1)]
                    actions = _canon_policy_step(
                        obs,
                        canon_flag,
                        canon_lr,
                        estimator,
                        policy,
                        num_prop + num_scan,
                        num_prop + num_scan + num_priv_explicit,
                        num_prop,
                    )
                    buf["canon_flag"][t] = canon_flag
                else:
                    obs[:, num_prop + num_scan : num_prop + num_scan + num_priv_explicit] = estimator.inference(
                        obs[:, :num_prop]
                    )
                    actions = policy(obs, hist_encoding=True)

                buf["obs_cmd_vx"][t] = obs[:, OBS_IDX_CMD_VX]
                if body_run:
                    # The command channels of the observation the policy just CONSUMED (read from the
                    # obs buffer, after every in-place write above -- never recomputed), and the
                    # adapter's own per-step series at the same instant as cmd_applied.
                    buf["obs_cmd"][t] = obs[:, OBS_CMD_COLS[0]:OBS_CMD_COLS[1]]
                    for _key, _fn in (override_state.get("record") or {}).items():
                        buf[_key][t] = _fn()
                if _record_clock:
                    # Before env.step: the phase the obs above was built from (process_actions
                    # advances it only inside the step).
                    buf["clock_phase"][t] = action_term.clock_phase
                    buf["clock_obs"][t] = obs[:, OBS_IDX_CLOCK]
                buf["cmd_applied"][t] = cmd_term.vel_command_b
                if hook_driven:
                    # Travel frame of THIS step = the direction of the body command the policy is
                    # about to act on; facing error = what the yaw-rate slot is steering to close.
                    # On a commanded stop the body command is (0, 0), atan2 gives 0.0, and the travel
                    # frame is the body frame -- the same convention a forward stop hold has.
                    buf["travel_yaw"][t] = torch.atan2(
                        cmd_term.vel_command_b[:, 1], cmd_term.vel_command_b[:, 0]
                    )
                    if route != "term":
                        # world_rate scores the facing against the WORLD ROW's face (its installer's
                        # ``heading_target``); every other route reads the term's own target.
                        _ht = override_state.get("heading_target")
                        buf["heading_err"][t] = _wrap_to_pi(
                            (cmd_term.heading_target if _ht is None else _ht()) - robot.data.heading_w
                        )
                buf["actions"][t] = actions
                buf["foot_force_norm"][t] = contact_sensor.data.net_forces_w_history[:, 0, sensor_foot_ids].norm(dim=-1)
                fp = robot.data.body_pos_w[:, foot_body_ids]
                buf["foot_pos_w"][t] = fp
                buf["foot_lin_vel_w"][t] = robot.data.body_lin_vel_w[:, foot_body_ids]
                buf["foot_ang_vel_w"][t] = robot.data.body_ang_vel_w[:, foot_body_ids]
                if mesh is not None:
                    buf["terrain_z"][t] = _terrain_z_under_feet(fp, mesh, device)
                else:
                    # NOTE(hw1124 retrain step 3): the root-offset fallback uses the plant's nominal ground, the
                    # training config's own GROUND_OFFSET_FROM_ROOT_M (crab_hex_phases.ground_offset_from_root_m;
                    # -1.05 on the legacy leg: root_z + (-1.05) is bitwise root_z - 1.05; -0.90 on the measured leg)
                    from parkour_tasks.crab_hex_forward_task.config.crab_hex.agents import (  # noqa: PLC0415
                        parkour_mdp_cfg as _mdp_cfg,
                    )

                    buf["terrain_z"][t] = (
                        robot.data.root_pos_w[:, 2] + _mdp_cfg.GROUND_OFFSET_FROM_ROOT_M
                    ).unsqueeze(1).expand(-1, 6)
                buf["root_pos_w"][t] = robot.data.root_pos_w
                buf["root_quat_w"][t] = robot.data.root_quat_w
                buf["root_lin_vel_b"][t] = robot.data.root_lin_vel_b
                buf["root_ang_vel_b"][t] = robot.data.root_ang_vel_b
                buf["joint_vel"][t] = robot.data.joint_vel
                buf["applied_torque"][t] = robot.data.applied_torque
                buf["joint_pos"][t] = robot.data.joint_pos
                buf["body_pos_w"][t] = robot.data.body_pos_w
                buf["leg_contact_force"][t] = contact_sensor.data.net_forces_w_history[:, 0, sensor_leg_ids].norm(dim=-1)

                # The command about to be reflected in the *next* obs is whatever vel_command_b holds
                # right before this step() call (this step's base command plus any yaw override above).
                obs_reflects_cmd = cmd_term.vel_command_b.clone()
                obs, _, dones, extras = env.step(actions)
                if omni_step is not None:
                    # Task 4 E1: the GRU state of every env the step just reset (the trainer's / play.py's call).
                    omni_step.reset(dones)
                if _clock_stop is not None:
                    # the same gate process_actions applies: the cadence is zero at or below the stop;
                    # a clock the stand-park knob holds at its touchdown (``clock_parked``, only with
                    # KRABBY_OMNI_STAND_PARK) is not running a gait either
                    buf["clock_cmd_speed"][t] = action_term.clock_cmd_speed
                    _running = action_term.clock_cmd_speed > _clock_stop
                    _parked = getattr(action_term, "clock_parked", None)
                    if _parked is not None:
                        _running = _running & ~_parked
                    buf["clock_running"][t] = _running
                if _has_rods:
                    buf["rod_speed"][t] = torch.cat(
                        [action_term.hip_rod_speed, action_term.knee_rod_speed], dim=1
                    )

                dones_b = dones.bool().reshape(-1)
                try:
                    failed = unwrapped.termination_manager.get_term("crab_failure").bool().reshape(-1)
                except (KeyError, AttributeError):
                    failed = torch.zeros_like(dones_b)
                buf["done"][t] = dones_b
                buf["crab_failure"][t] = failed

                n_steps_env = torch.where(alive, n_steps_env + 1, n_steps_env)
                newly_done = alive & dones_b
                for env_idx in torch.nonzero(newly_done).flatten().tolist():
                    # total_terminates conflates timeout / fall / goal-reached, so classify here.
                    if bool(failed[env_idx]):
                        term_reason[env_idx] = "fall"
                    elif int(n_steps_env[env_idx]) >= int(unwrapped.max_episode_length) - 1:
                        term_reason[env_idx] = "timeout"
                    else:
                        term_reason[env_idx] = "terminated_other"
                # env.step already reset the done envs in-place, so anything read after this point is
                # the *next* episode; freeze these envs out instead of recording garbage.
                alive = alive & ~dones_b
                # A suite wave always runs its full length: common_step_counter drives the 5-step
                # observation refresh and the action-delay update and is not reset by env.reset(), so
                # an early break would shift every later wave's phase between heads and break the
                # env_index pairing. Fallen envs are already frozen out.
                if not bool(alive.any()) and not suite_mode:
                    print(f"[INFO] all envs terminated by step {t}", flush=True)
                    break

        for env_idx in range(num_envs):
            if term_reason[env_idx] == "running":
                term_reason[env_idx] = "schedule_complete"
        if suite_mode:
            _falls = sum(1 for _r in term_reason if _r == "fall")
            print(f"[INFO] wave {wave + 1}/{n_waves} end at step {t} (falls {_falls}/{num_envs})", flush=True)
            # Copied: on a CPU device .numpy() aliases the buffer the next wave zeroes.
            host_parts.append({k: v.detach().cpu().numpy().copy() for k, v in buf.items()})
            term_reason_all.extend(term_reason)
            n_steps_all.extend(int(v) for v in n_steps_env.cpu().numpy())

    if suite_mode:
        # Episode axis = wave * num_envs + env; the stacked schedule labels every episode's wave and
        # own hold, and is what scoring, write_run and travel_yaw_by_hold read.
        host = {k: np.concatenate([part[k] for part in host_parts], axis=1) for k in host_parts[0]}
        compiled = S.stack_waves(wave_compiled)
        term_reason = term_reason_all
        n_steps_list = n_steps_all
    else:
        host = {k: v.detach().cpu().numpy() for k, v in buf.items()}
        n_steps_list = [int(v) for v in n_steps_env.cpu().numpy()]
    env.close()

    out_root = Path(args_cli.output_root) if args_cli.output_root else _PARKOUR_ROOT / "logs" / "rsl_rl" / "gait_eval" / "v1"
    run_dir = out_root / scenario.id / f"seed{scenario.env_seed:03d}" / started.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    # hw1124 retrain PLAN step 2: the realized-plant stamp, read here (long after plant activation at ``import
    # parkour_tasks``): plant / USD / leg geometry / hip actuator / spawn z + the import roots this process ran on.
    # Isaac-free helper loaded by path from this checkout; a missing helper fails the row (never a silent unstamped row).
    _rp_spec = importlib.util.spec_from_file_location(
        "_realized_plant",
        _SCRIPT_DIR.parents[1] / "crab_hex_omni_task" / "experiments" / "tools" / "realized_plant.py",
    )
    _rp_mod = importlib.util.module_from_spec(_rp_spec)
    _rp_spec.loader.exec_module(_rp_mod)

    run_meta = {
        "scenario_id": scenario.id,
        "task": scenario.task,
        "checkpoint": scenario.checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "zero_actions": bool(args_cli.zero_actions),
        "role": "student" if is_student else ("none" if args_cli.zero_actions else "teacher"),
        "started_utc": started.isoformat(),
        "dt": dt,
        "num_envs": num_envs,
        "n_steps_planned": T,
        "travel_yaw": travel_yaw,
        "env_overrides": applied_overrides,
        # The process's whole KRABBY_* environment as the config read it (manifest block already
        # merged in above). Every row, body-frame and world-frame alike; scoring is untouched.
        "env_vars": krabby_env,
        # ... and what the MANIFEST row itself asked for, kept separately so "the row's env block"
        # is still recoverable from the record (it used to BE ``env_vars``).
        "env_vars_manifest": dict(scenario.env_vars),
        "foot_body_names": list(foot_body_names),
        "foot_body_ids": [int(i) for i in foot_body_ids],
        "sensor_foot_ids": [int(i) for i in sensor_foot_ids],
        "action_joint_names": list(getattr(action_term, "_joint_names", [])),
        "robot_num_joints": n_joints,
        # PLAN G: exact-CoM / FK / leg-contact metadata for the raw buffers added 2026-09-02.
        "joint_names": list(robot.joint_names),
        "body_names": list(robot.body_names),
        "body_masses_kg": [float(m) for m in robot.root_physx_view.get_masses()[0].cpu()],
        "leg_link_names": list(sensor_leg_names),
        # the plant actually spawned (KRABBY_HEX_USD_PATH is read at config import time, so a
        # manifest env block cannot select it -- pass it in the process environment)
        "usd_path": usd_spawned,
        "usd_path_requested": scenario.env_vars.get("KRABBY_HEX_USD_PATH", _ENVIRON.get("KRABBY_HEX_USD_PATH", "<default>")),
        "plant": PH.plant_name_for_path(usd_spawned),
        "plant_requested": args_cli.plant or _ENVIRON.get("KRABBY_PLANT") or "<default>",
        "action_dim": n_actions,
        "num_prop": num_prop,
        "obs_dim_actual": int(obs.shape[1]),
        "command_override_max_deviation": max_cmd_dev,
        "policy_sees_command_channel": policy_sees_command_channel,
        "observed_command_slots": {str(k): v for k, v in observed_command_slots.items()},
        "observed_command_slots_source": observed_slots_source,
        "command_frame": scenario.command_frame,
        "terrain_source": "raycast_mesh" if mesh is not None else "root_offset_fallback",
        "termination_reason": term_reason,
        "n_steps_per_env": list(n_steps_list),
        "hold_labels": compiled.hold_labels,
        "notes": scenario.notes,
        # Task 4 E1 (every row): the payload reset event's record (per-env kg / CoM / totals + its knob
        # values), read after the reset that applied it; None when the event is off.
        "payload": _payload_run_meta_record(payload_reads, suite_mode),
        # the plant this process realized (PLAN step 2; the readers refuse a stamp that is not the spec's plant)
        "realized_plant": _rp_mod.build(),
    }
    if omni_step is not None:
        # Omni depth-student runs only (a forward / teacher run's key set is unchanged).
        _step_mod = Path(sys.modules[OmniStudentStep.__module__].__file__).resolve()
        run_meta["student"] = {
            "route": "omni_student_step.OmniStudentStep.act (the trainer / play.py / play_stream_video step)",
            "module": str(_step_mod),
            "module_sha256": _sha256(_step_mod),
            "depth_groups": list(omni_step.groups),
            "encode_period_steps": int(omni_step.period),
            "depth_num_prop": int(omni_step.depth_num_prop),
            "zero_depth": bool(omni_step.zero_depth),
            "zero_depth_source": omni_student_settings["zero_depth_source"],
            "checkpoint_agent_yaml": omni_student_settings["checkpoint_agent_yaml"],
            "gru_reset": "reset() at every wave start, reset(dones) after every env step",
        }
    if args_cli.sample_actions:
        # Only when set, so a normal run's run_meta key set is unchanged.
        run_meta["sample_actions"] = True
        run_meta["sample_actions_std"] = sample_actions_std
    if canon_on:
        # Only when set, so a canon-off run's run_meta key set is unchanged.
        _flips = _canon_flips(host["canon_flag"], n_steps_list)
        run_meta["canon"] = {
            "mode": canon_mode,
            "hyst": float(args_cli.canon_hyst),
            "map": "M_y (crab_hex_omni_mirror.build_mirrors(env, obs_dim)[0]): obs_c = M_y(obs), actions = M_y(policy(obs_c))",
            "flag_rule": (
                "cmd: on iff vel_command_b[:,1] < -hyst, off iff > +hyst, else hold; initialized on "
                "vy < 0 at each wave's first step"
                if canon_mode == "cmd"
                else "wave: sign of scheduled speed*sin(dir - face) per hold (on iff < 0); a "
                "zero-lateral hold takes the next lateral hold's flag, else the previous, else off"
            ),
            "flips_per_episode": _flips,
            "flips_total": int(sum(_flips)),
            "episodes_flag_on_at_start": int(sum(bool(host["canon_flag"][0, e]) for e in range(len(_flips)))),
            # the omni module (first) + the two sibling modules it path-loads its constants from
            "mirror_module": next(iter(canon_mirror_files), None),
            "mirror_sha256": next(iter(canon_mirror_files.values()), None),
            "mirror_modules": dict(canon_mirror_files),
            "raw_series": "canon_flag",
        }
    if world_frame:
        # World-row provenance: what was commanded, how it became a body command, and where the
        # per-step series live. The (T, E) travel_yaw/heading_err arrays go in the raw npz, not
        # here -- a JSON field of 3500 x E floats would dwarf every other number in the file.
        run_meta.update(
            {
                "spawn_yaw_pin": applied_overrides.get("spawn_yaw_pin"),
                "spawn_yaw_pin_rsi": applied_overrides.get("spawn_yaw_pin_rsi"),
                "hold_speeds": [h.speed for h in scenario.schedule],
                "hold_dirs": [h.dir for h in scenario.schedule],
                "hold_faces": [h.face for h in scenario.schedule],
                "speed_ellipse": dict(zip(("fwd", "lat", "back"), scenario.get_speed_ellipse())),
                "ang_vel_max": ang_vel_max,
                "ang_vel_clip": ang_vel_clip,
                "heading_control_stiffness": heading_stiffness,
                "travel_yaw_mode": "per_step",
                "schedule_state_max_deviation": max_sched_state_dev,
                "command_conversion": {
                    "hook": "cmd_term.schedule_hook(ScheduleRow(speed, dir, face))",
                    "row_fields": ["speed (m/s)", "dir (world rad)", "face (world rad)"],
                    "body_command": "written by the command term's _update_command (world->body + facing P-control)",
                    "travel_yaw_per_step": "atan2(vel_command_b[:, 1], vel_command_b[:, 0])",
                    "heading_err_per_step": "wrap_to_pi(heading_target - heading_w)",
                    "raw_series": ["travel_yaw", "heading_err"],
                    # The world->body command depends on the live yaw, so the instant matters:
                    # it is written ONCE per step, by the term's own compute inside env.step()
                    # (post-physics, pre-observation -- training's instant), and every series
                    # above plus command_override_max_deviation reads that single value. So
                    # cmd_applied[t] IS the command obs[t] carries, bit for bit.
                    "written_at": "command_manager.compute() inside env.step(), once per step",
                    "cmd_applied_instant": "the command the step's own observation was built from",
                    "schedule_state_check": (
                        "max |travel_dir_w - row.dir| / |speed_cmd - row.speed| / "
                        "|wrap(heading_target - row.face)| over every step -- proves no "
                        "reset-driven _resample_command leaked a random command into an observation"
                    ),
                    "spawn_yaw_pin_note": (
                        "every reset (including mid-schedule falls) re-spawns at the pinned spawn "
                        "yaw, not at the current hold's face, so an env that falls during a turn "
                        "hold restarts facing face0 with the hold's facing error re-opened. The "
                        "COMMAND is still the scheduled row (schedule_state_max_deviation proves "
                        "it); only the body's starting yaw is the spawn pin."
                    ),
                },
            }
        )
        ty = host["travel_yaw"]
        run_meta["travel_yaw_by_hold"] = {
            label: float(np.arctan2(
                np.sin(ty[compiled.segment_id == i]).mean(), np.cos(ty[compiled.segment_id == i]).mean()
            ))
            for i, label in enumerate(compiled.hold_labels)
            if bool((compiled.segment_id == i).any())
        }
    if body_run:
        # v3 / adapter runs only (a legacy run's run_meta key set is unchanged; STEP2_SPEC §2): the
        # route, the adapter, both envelopes, the head's frame and -- on a v3 row, whose world block
        # above does not run -- the body-row provenance.
        run_meta.update(_body_run_meta(
            scenario, route=route, adapter=args_cli.command_adapter, adapter_turns=adapter_turns,
            env_frame=env_frame, env_envelope=env_envelope, cmd_cfg=cmd_term.cfg,
            applied_overrides=applied_overrides, max_sched_state_dev=max_sched_state_dev,
            walk_floor=body_walk_floor,
        ))
        if not world_frame:
            ty = host["travel_yaw"]
            run_meta["travel_yaw_by_hold"] = {
                label: float(np.arctan2(
                    np.sin(ty[compiled.segment_id == i]).mean(), np.cos(ty[compiled.segment_id == i]).mean()
                ))
                for i, label in enumerate(compiled.hold_labels)
                if bool((compiled.segment_id == i).any())
            }
    if suite_mode:
        # Suite rows only (a legacy row's key set is unchanged): the waves, their seeds, the
        # env_index -> (wave, env, own hold, category, hand) map and the suite's run-time geometry.
        run_meta.update(
            S.suite_run_meta(
                scenario,
                dt=dt,
                num_envs=num_envs,
                wave_seeds=wave_seeds,
                trained_categories=trained_categories,
            )
        )
    if num_prop and run_meta["obs_dim_actual"] != num_prop:
        run_meta["obs_dim_warning"] = (
            f"num_prop={num_prop} but observation width is {run_meta['obs_dim_actual']}; train and play "
            "share this slicing so it is self-consistent, but the 'scan' slice is not the height scan."
        )
    if max_cmd_dev > 1e-4:
        run_meta["command_override_warning"] = (
            f"observed command slots {dict(observed_command_slots)} deviated from the commanded "
            f"channel by {max_cmd_dev:.3e}; the schedule may not be reaching the policy."
        )
    if hook_driven and max_sched_state_dev > 1e-6:
        # A non-zero value means the term's world state (dir / speed / facing) was NOT the
        # scheduled row at an observation instant -- i.e. a reset-driven _resample_command's random
        # command survived into an observation. The deviation check above cannot see that (it
        # compares the observation against the term's own command), so it is reported separately.
        run_meta["schedule_state_warning"] = (
            f"the command term's scheduled world state (dir/speed/face) deviated from the hold row "
            f"by {max_sched_state_dev:.3e}; a resampled command may have reached the policy."
        )

    groups = _joint_groups(run_meta["action_joint_names"])
    jv_groups = _joint_groups(list(robot.joint_names))

    episode_metrics = R.score_run(
        host,
        compiled=compiled,
        scenario=scenario,
        dt=dt,
        term_reason=term_reason,
        n_steps_env=list(n_steps_list),
        action_groups=groups,
        joint_vel_groups=jv_groups,
        # World rows: the (T, E) per-step command direction replaces the constant travel frame
        # (and on every v3 row: hook_driven is world_frame on a legacy row).
        travel_yaw=(host["travel_yaw"] if hook_driven else travel_yaw),
        # Motion quality (suite rows only): rod / cam / actuated joint groups and the env's action clip.
        motion_groups=M.motion_joint_groups(list(robot.joint_names)),
        action_clip=(float(agent_cfg.clip_actions) if agent_cfg.clip_actions is not None else None),
        # Rigidity's swing_apex is mesh-terrain only (run_meta.terrain_source above).
        terrain_mesh=mesh is not None,
        # v3 / adapter runs only (None on a legacy run: the scoring is the unchanged one): the BODY
        # command each episode was asked for per step -- the v3 rows themselves, or on world_rate the
        # shaped command the body head was handed (cmd_applied).
        body_cmd=_body_cmd_series(route, compiled, host),
    )
    if fault_inj is not None:
        # Written before write_run, so complete.json stays the stamp's last file on a suite row.
        run_meta["fault_inject"] = fault_inj.write_sidecar_into(
            run_dir, {"scenario_id": scenario.id, "n_waves": int(n_waves), "n_steps_planned": int(T),
                      "suite": bool(suite_mode), "episode_axis": "wave * num_envs + env"})
    if suite_mode:
        print("[INFO] write_run start", flush=True)
    R.write_run(
        run_dir,
        run_meta=run_meta,
        episode_metrics=episode_metrics,
        raw=host if args_cli.save_raw else None,
        scenario=scenario,
        compiled=compiled,
        history_root=_PARKOUR_ROOT / "logs" / "rsl_rl" / "metrics_history",
    )
    if suite_mode:
        print("[INFO] write_run done", flush=True)
    print(f"\n[INFO] wrote {run_dir}", flush=True)
    print(R.summary_text(run_meta, episode_metrics), flush=True)

    if args_cli.plot and args_cli.save_raw:
        # Post-hoc and optional: a matplotlib import error must not destroy a finished GPU run.
        try:
            import subprocess

            subprocess.run(
                [sys.executable, str(_SCRIPT_DIR / "plot_crab_hex_gait.py"), "--run-dir", str(run_dir)],
                check=False,
            )
        except Exception as exc:  # noqa: BLE001 - plotting is never fatal
            print(f"[WARN] gait diagram not rendered: {exc}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
