#!/usr/bin/env python3
"""PLAN_rev1 C2 (dump part): env.yaml + agent.yaml of ONE env file's task cfgs, built the way the real launcher builds
them, inside ONE Kit process (no env built, no simulation stepped). A campaign script, outside code_sha.

Launch through kit_run.sh (its ENV_FILE's KRABBY_* lines are this process's whole KRABBY_* env)::

    isaac_gate.sh LOG kit_run.sh ENV_FILE <this> --mode train --task Isaac-Crab-Hex-Omni-Teacher-v0 --out DIR
    isaac_gate.sh LOG kit_run.sh ENV_FILE <this> --mode eval --task Isaac-Crab-Hex-Omni-Student-Play-v0 \
        --manifest MANIFEST --scenario SCENARIO --env-seed 1 --out DIR

ONE env file per process: the omni config package expands KRABBY_OMNI_PHASE / KRABBY_PLANT on its first import and
the env cfg class bodies read the reward / command knobs at import time (crab_hex_omni_task/config/crab_hex/
__init__.py), so a second env file in the same process would be built from the first file's class attributes.

--mode train  = parkour/scripts/rsl_rl/train.py up to its dump_yaml calls, minus gym.make / the runner: Hydra's
                register_task_to_hydra round trip (load_cfg_from_registry, spaces -> strings, to_dict, slices ->
                strings, OmegaConf container, strings -> slices, from_dict, strings -> spaces) without Hydra's own
                output dir, then cli_args.update_rsl_rl_cfg(--seed, --resume/--checkpoint/--run_name as given),
                num_envs, env_cfg.seed = agent_cfg.seed, sim.device.
--mode eval   = eval_crab_hex_gait.py main() up to gym.make: the manifest scenario (task / env_seed overridden as on
                the gate_row command line), the scenario's env block written to os.environ AFTER the task import,
                parse_env_cfg(task, device, num_envs=episodes, use_fabric=True), the harness's determinism overrides
                (_apply_env_overrides, copied verbatim below), cli_args.parse_rsl_rl_cfg(task). --policy-role teacher
                changes only the runner built from the cfg, never the cfg itself.
Writes OUT/env.yaml, OUT/agent.yaml (isaaclab dump_yaml, as train.py) and OUT/meta.json (KRABBY_* seen, module files
imported, so the dump proves which checkout's code it ran). Last line "C2DUMP END rc=<n>".
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[7]  # scripts -> campaign -> experiments -> omni task -> pkg -> pkg -> parkour -> root
PARKOUR = ROOT / "parkour"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("train", "eval"), required=True)
ap.add_argument("--task", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=None)          # train: train.py --seed
ap.add_argument("--num_envs", type=int, default=None)      # train: train.py --num_envs
ap.add_argument("--manifest", default=None)                # eval
ap.add_argument("--scenario", default=None)                # eval
ap.add_argument("--env-seed", type=int, default=None)      # eval
ap.add_argument("--resume", action="store_true", default=False)
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--run_name", default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

for p in (str(PARKOUR), str(PARKOUR / "parkour_tasks")):  # this checkout's code first (train.py's surgery)
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def _load_by_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _apply_env_overrides(env_cfg, scenario) -> dict:
    """Verbatim copy of eval_crab_hex_gait._apply_env_overrides (that file is unchanged between the two trees)."""
    applied: dict[str, object] = {}
    env_cfg.seed = scenario.env_seed
    applied["seed"] = scenario.env_seed
    if scenario.episode_length_s:
        env_cfg.episode_length_s = scenario.episode_length_s
    else:
        env_cfg.episode_length_s = float(scenario.total_duration_s + 2.0)
    applied["episode_length_s"] = env_cfg.episode_length_s
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.debug_vis = False
    env_cfg.curriculum = None
    if getattr(env_cfg, "parkours", None) is not None:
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
    if scenario.command_frame == "world" or getattr(scenario, "command_route", None) == "term":
        face0 = scenario.spawn_yaw_rad()
        if face0 is not None:
            reset = getattr(events, "reset_root_state", None) if events is not None else None
            params = getattr(reset, "params", None)
            if params is None or "yaw_range" not in params:
                raise SystemExit(f"scenario {scenario.id!r} sets spawn_yaw but events.reset_root_state has no yaw_range")
            params["yaw_range"] = (face0, face0)
            applied["spawn_yaw_pin"] = face0
            rsi = getattr(events, "rsi_reference_reset", None)
            rsi_params = getattr(rsi, "params", None)
            if rsi_params is not None and "yaw_range" in rsi_params:
                rsi_params["yaw_range"] = (face0, face0)
                applied["spawn_yaw_pin_rsi"] = face0
    return applied


def main() -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    environ_at_start = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}
    import gymnasium as gym  # noqa: F401
    from isaaclab.utils.io import dump_yaml
    import parkour_tasks  # noqa: F401  (registers every task package; omni activates its phase here)

    cli_args = _load_by_path(PARKOUR / "scripts" / "rsl_rl" / "cli_args.py", "c2_cli_args")
    meta: dict = {"root": str(ROOT), "mode": args.mode, "task": args.task, "environ_at_start": environ_at_start}
    ns = argparse.Namespace(seed=args.seed, resume=args.resume, load_run=None, checkpoint=args.checkpoint,
                            run_name=args.run_name, logger=None, log_project_name=None)
    if args.mode == "train":
        from isaaclab.envs.utils.spaces import replace_env_cfg_spaces_with_strings, replace_strings_with_env_cfg_spaces
        from isaaclab.utils import replace_slices_with_strings, replace_strings_with_slices
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
        from omegaconf import OmegaConf

        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env_cfg = replace_env_cfg_spaces_with_strings(env_cfg)
        cfg_dict = replace_slices_with_strings({"env": env_cfg.to_dict(), "agent": agent_cfg.to_dict()})
        hydra_cfg = OmegaConf.to_container(OmegaConf.create(cfg_dict), resolve=True)
        hydra_cfg = replace_strings_with_slices(hydra_cfg)
        env_cfg.from_dict(hydra_cfg["env"])
        env_cfg = replace_strings_with_env_cfg_spaces(env_cfg)
        agent_cfg.from_dict(hydra_cfg["agent"])
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, ns)
        if args.num_envs is not None:
            env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
        meta["train"] = {"seed": args.seed, "num_envs": args.num_envs, "device": env_cfg.sim.device}
    else:
        sys.path.insert(0, str(PARKOUR / "parkour_tasks" / "parkour_tasks" / "crab_hex_forward_task" / "scripts"))
        from gait_eval import schedule as S
        from isaaclab_tasks.utils import parse_env_cfg

        scenarios, _ = S.load_manifest(Path(args.manifest))
        sc = [s for s in scenarios if s.id == args.scenario]
        if not sc:
            raise SystemExit(f"scenario {args.scenario!r} not in {args.manifest}")
        scenario = sc[0]
        scenario.task = args.task
        if args.env_seed is not None:
            scenario.env_seed = args.env_seed
        S.validate_scenario(scenario)
        for k, v in scenario.env_vars.items():  # after the task import, before parse_env_cfg (the harness's order)
            os.environ[k] = v
        env_cfg = parse_env_cfg(scenario.task, device=args.device, num_envs=scenario.episodes, use_fabric=True)
        applied = _apply_env_overrides(env_cfg, scenario)
        try:
            from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_student_spec as OSS
            refusals = list(OSS.student_runner_knob_refusals(os.environ))
        except Exception as exc:  # noqa: BLE001
            refusals = [f"<not computed: {exc!r}>"]
        agent_cfg = cli_args.parse_rsl_rl_cfg(scenario.task, argparse.Namespace(
            resume=None, load_run=None, checkpoint=None, run_name=None, logger=None, log_project_name=None))
        meta["eval"] = {"scenario": scenario.id, "env_seed": scenario.env_seed, "episodes": scenario.episodes,
                        "scenario_env_block": dict(scenario.env_vars), "applied_overrides": applied,
                        "student_runner_knob_refusals": refusals}
    meta["environ_at_build"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}
    mods = {}
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if "krabby-research" in f or "/premove/" in f:
            mods[name] = f
    meta["modules_outside_root"] = sorted(n for n, f in mods.items() if not f.startswith(str(ROOT) + "/"))
    meta["n_checkout_modules"] = len(mods)
    meta["sample_modules"] = {n: mods[n] for n in mods if n.endswith(("crab_hex_omni_env_cfg", "site_terrains",
                                                                       "rsl_rl_ppo_cfg", "site_task_knobs"))}
    dump_yaml(str(out / "env.yaml"), env_cfg)
    dump_yaml(str(out / "agent.yaml"), agent_cfg)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    print(f"[c2_dump] wrote {out}/env.yaml, agent.yaml, meta.json (root {ROOT}; "
          f"{len(meta['modules_outside_root'])} checkout modules outside root)", flush=True)
    return 0 if not meta["modules_outside_root"] else 3


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except BaseException:  # noqa: BLE001 -- print before the Kit teardown can hang
        import traceback

        traceback.print_exc()
    finally:
        print(f"C2DUMP END rc={rc}", flush=True)
        simulation_app.close()
    sys.exit(rc)
