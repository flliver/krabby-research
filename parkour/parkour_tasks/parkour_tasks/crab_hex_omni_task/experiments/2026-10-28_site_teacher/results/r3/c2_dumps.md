# R3 / C2: default-off neutrality, dump and step-6 parts (2026-10-29)

**Verdict: PASS.** All 10 dump pairs are identical: 10 / 10 `agent.yaml` byte for byte, and 10 / 10 `env.yaml` after
one declared path normalisation (one line per file, `usd_path`). `step6_envs.py check`: `STEP6_CHECK PASS (0 failing)`.
C2's `chain/spec_audit.py` / `chain/offline_checks.sh` parts were not run. CHARTER 2026-10-29 decision 3 defers them to
R3b, after the spec edit. No `chain/` file was run or edited.

- New code: the R2 working tree (uncommitted) in `.claude/worktrees/sen0581-cameras`.
- Pre-move code: `git archive HEAD` (014b3a6b, code_sha f996a87d), 7067 / 7067 files, extracted to
  `/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/premove`.
- Kit: 20 dump launches plus 1 positive control, one at a time, each through `scripts/isaac_gate.sh` + that tree's own
  `scripts/kit_run.sh` (48 G cap, `KIT_TIMEOUT=3600`, SIGTERM only), between 16:10:59 and about 16:25. Each launch took
  about 10–15 s.

## Method

- **Dumper.** `scripts/c2_dump.py` (new; sha256 `6b6eba86…`, outside code_sha). The same file was copied into the
  export's `scripts/`. Each process derives its checkout root from its own location and puts that tree's `parkour/` and
  `parkour/parkour_tasks` first on `sys.path`. `meta.json` records every imported module under any krabby-research
  checkout: 134–137 modules per run, 0 outside the run's own root, in all 20 runs.
  - `--mode train`: `train.py` up to its `dump_yaml` calls. This is Hydra's `register_task_to_hydra` round trip
    without Hydra's output dir, then `cli_args.update_rsl_rl_cfg` (`--seed 19`), `num_envs 256`,
    `env_cfg.seed = agent.seed` and `sim.device`. No `gym.make` and no runner, as in `t4_dump_cfgs.py` /
    `bc_dump_cfgs.py`.
  - `--mode eval`: `eval_crab_hex_gait.main()` up to `gym.make`:
    - the manifest scenario, with `--task` and `--env-seed` overridden;
    - the scenario's env block written to `os.environ` after the task import;
    - `parse_env_cfg(task, device, num_envs=episodes, use_fabric=True)`;
    - the harness's `_apply_env_overrides` (a verbatim copy; that file is unchanged between the trees);
    - `cli_args.parse_rsl_rl_cfg`.

  `--policy-role teacher` changes only which runner is built, never the cfg.
- **One Kit process per env file, not one for all files.** The omni config package runs `activate_phase()` on first
  import, and the env-cfg class bodies read knobs at import time (`crab_hex_omni_task/config/crab_hex/__init__.py`).
  A second env file in the same process would therefore be built from the first file's class attributes. So each
  file is the ENV_FILE of its own `kit_run.sh` launch.
- **Task per file.** Each file uses its phase's `PhaseSpec.task`:
  - `KRABBY_OMNI_PHASE=1a/1b` (s1, c4, c5, c6, c6x) uses `Isaac-Crab-Hex-Omni-Walk-v0`;
  - `2a` (pilot, p2a, p3a, p3b) uses `Isaac-Crab-Hex-Omni-Teacher-v0`;
  - T* uses `Isaac-Crab-Hex-Omni-Student-Play-v0`, scenario `field_hard__omni`, es1.

  A first pass put the phase-1 stages on the Teacher task. All 10 of those runs (5 stages × 2 trees) were refused by
  the cfg (`KRABBY_HEX_TEACHER_MODE resolves to 'full'`). Their logs are kept as `logs/*.try1_teacher_task.log`, and
  the stages were re-run on the Walk task.
- **Inputs** (`c2_dumps/envs/`, written by `c2_mkenvs.py`; `inputs.json` has the sha256 of every source):
  - Each file's `^KRABBY_` lines are kept verbatim.
  - The one `$REPO/...` value (`KRABBY_RSI_BANK`, in the 8 chain files) is resolved to the worktree root, as the same
    literal for both trees. This is input-side; `kit_run.sh` refuses a `$` value.
  - None of the 10 inputs carries any of the six new knobs: `SITE_SLACK_GEOM`, `SITE_SLACK_HALFW`,
    `SITE_PROMOTE_RULE`, `SITE_LADDER`, `MAX_INIT_TERRAIN_LEVEL` and `SITE_CRITIC_OBS` (grep: 0 hits).

| input | source | KRABBY_ lines | task |
|---|---|---|---|
| pilot | `envs/pilot.train.env` (sha `c5e7214d…`) | 38 | Omni-Teacher |
| chainA_s1 | `chain/A/envs/s1.train.env` as committed (`c088b109…`) | 38 | Omni-Walk (1b) |
| chainA_c4 | `c4.train.env` (`a34a074a…`) | 40 | Omni-Walk (1a) |
| chainA_c5 | `c5.train.env` (`aead5091…`) | 40 | Omni-Walk (1a) |
| chainA_c6 | `c6.train.env` (`b35a6724…`) | 40 | Omni-Walk (1a) |
| chainA_c6x | `c6x.train.env` (`0ca1df59…`) | 41 | Omni-Walk (1a) |
| chainA_p2a | `p2a.train.env` (`77300d21…`) | 69 | Omni-Teacher (2a) |
| chainA_p3a | `p3a.train.env` (`28f8e321…`) | 73 | Omni-Teacher (2a) |
| chainA_p3b | `p3b.train.env` (`8e1d54cd…`) | 73 | Omni-Teacher (2a) |
| tstar_field_hard_es1 | `gate_row.sh` `TP_ROW_DRY=1` on F19 `p3b.field_hard.env` (sha `5cb44f36…`) with `queue_r4.sh`'s 19 strip keys (`# stripped: none`), + `scenarios_p2.yaml` `field_hard__omni` env block (8 keys) in-process | 34 | Omni-Student-Play, teacher role |

The chain files under `chain/A/envs/` are the stage training envs (`plan.json` `train_env`). Two kinds of env file
are not part of this row: the `*.distill.env` and per-row files, and `envs/pilot2.train.env`, which sets three of the
new keys on purpose.

## Results

| input | env.yaml bytes / lines | env raw | env normalised | agent.yaml bytes | agent raw | KRABBY_ at build | [KNOB] lines equal |
|---|---|---|---|---|---|---|---|
| pilot | 92693 / 3253 | differs (1 line) | identical | 2278 | identical | 65 | yes |
| chainA_s1 | 73081 / 2542 | differs (1 line) | identical | 2523 | identical | 38 | yes |
| chainA_c4 | 73147 / 2542 | differs (1 line) | identical | 2523 | identical | 40 | yes |
| chainA_c5 | 73152 / 2542 | differs (1 line) | identical | 2523 | identical | 40 | yes |
| chainA_c6 | 73172 / 2542 | differs (1 line) | identical | 2523 | identical | 40 | yes |
| chainA_c6x | 73201 / 2543 | differs (1 line) | identical | 2523 | identical | 41 | yes |
| chainA_p2a | 93158 / 3270 | differs (1 line) | identical | 2518 | identical | 69 | yes |
| chainA_p3a | 94164 / 3310 | differs (1 line) | identical | 2518 | identical | 73 | yes |
| chainA_p3b | 94165 / 3310 | differs (1 line) | identical | 2518 | identical | 73 | yes |
| tstar_field_hard_es1 | 86788 / 3044 | differs (1 line) | identical | 2578 | identical | 34 | yes |

**Normalisation (declared, non-semantic):**
- **`env.yaml`.** The single differing line in every file is `scene.robot.spawn.usd_path`. The asset path resolves
  inside each checkout, so the export's copy names the export dir. Normalisation replaces the export root string with
  the worktree root in the pre-move file. After that, all 10 files are byte-identical; `compare.json` has an empty
  `diffs`. The new dumps contain no export path.
- **Process environment.** One KRABBY_ value differed raw, in the pilot run only: `KRABBY_RSI_BANK`. `activate_phase`
  fills it from the phase preset and resolves it to its own checkout. After the same normalisation, the process env
  is equal in all 10 pairs. Before any import (`environ_at_start`) it is equal in all 10 pairs, raw.

**Expected-absence checks.** Each holds in both trees (new = pre-move):
- No `critic` observation group. The groups are `policy` (9 training files), or `policy` + `depth_front/left/rear/right`
  (T*).
- 0 `site_slack_*` attributes and 0 `site_promote_rule` attributes.
- The hazard functions are `omni_site_terrain` (plus `omni_site_field_terrain`) on the 4 site files. There are 0 `_b4`
  names. The 5 phase-1 files carry no site terrain.
- `max_init_terrain_level` is 2 on the 9 training files and `null` on T*'s eval cfg (curriculum is set to `None` by
  the harness overrides).
- No `critic_obs` key in `agent.yaml`. The only match is IsaacLab's existing `critic_obs_normalization`, present in
  both trees.
- T* eval meta is equal in both trees:
  - the overrides applied were seed 1, episode_length_s 80.0, freeze_terrain_levels true and spawn_yaw_pin 0.0;
  - the student-runner knob refusals list is `[]`.

**Positive control** (new code, `control/new_pilot_allknobs/`). This is the pilot env plus all six new knobs
(`corridor`, `1.4`, `loc`, `b4`, `9`, `1`). The same probes do see the knobs when they are set:
- groups become `critic` + `policy`;
- `site_slack_*` gives 2 hits and `site_promote_rule` 1;
- 11 hazard `function` lines change to `omni_site_terrain_b4`;
- `max_init_terrain_level` becomes 9;
- `agent.yaml` gains `critic_obs` (group `critic`, term `site_critic_obs`, columns `corridor_raw`, `corridor_latched`,
  `yaw_blocked`, `blocker_dist_m`, `extra_dim: 4`);
- 110 `env.yaml` lines and 9 `agent.yaml` lines differ from the blank-knob pilot dump.

## step6_envs.py check

`CUDA_VISIBLE_DEVICES= PYTHONPATH=<worktree> isaac_venv/bin/python scripts/step6_envs.py check`. The log has 91 lines:
90 `PASS` lines and 0 `FAIL` lines. The last line is **`STEP6_CHECK PASS (0 failing)`**. Log:
`c2_dumps/logs/step6_check.log`.

## Notes

- `kit_run.sh` reports `KITRUN END rc=0` even when the dumper fails (`C2DUMP END rc=1`). Kit's
  `simulation_app.close()` appears to end the process with status 0. The queue therefore judges success by `meta.json`
  plus `C2DUMP END rc=0` in the log, not by the exit code. Any other caller of `kit_run.sh` should do the same.
- Neither busy pattern matches the script name `c2_dump.py`: not `ISAAC_PAT` in `isaac_gate.sh` / `kit_run.sh`, and
  not the one in `gate_row.sh`. This campaign's launches still serialise on `isaac_gate.sh`'s flock. A `ps` check
  before the queue started showed no other Kit process; the only other Isaac-venv processes were CPU jobs (pytest, a
  replan script).
- **Not reproduced: `gym.make`-time cfg mutation.** In `train.py` and the harness, `dump_yaml` runs after the env is
  built. This check dumps the cfg as constructed, the same scope as `t4_dump_cfgs` / `bc_dump_cfgs`. Both trees went
  through the identical dumper.

## Files

All paths are under `results/r3/`:
- this report: `c2_dumps.md`;
- the dump pairs: `c2_dumps/{new,premove}/<input>/{env.yaml,agent.yaml,meta.json}`;
- the positive control: `c2_dumps/control/new_pilot_allknobs/`;
- inputs: `c2_dumps/envs/` (with `inputs.json` and `tstar_gate_row_dry.txt`);
- logs: `c2_dumps/logs/`;
- the comparison: `c2_dumps/compare.json`;
- the scripts: `c2_dumps/c2_queue.py`, `c2_compare.py`, `c2_mkenvs.py`.

The dumper itself is `scripts/c2_dump.py`.
