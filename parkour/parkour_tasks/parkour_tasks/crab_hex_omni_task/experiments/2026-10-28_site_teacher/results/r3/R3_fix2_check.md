# R3 fix 2 — independent check of the Student-Play load fix (distillation runner, critic-armed teacher)

Checked: the uncommitted diff on HEAD `1bdd3c6e` to `parkour/scripts/rsl_rl/modules/on_policy_runner_with_extractor.py`
(+24/−5, one hunk in `__init__`) and `tests/unit/test_site_critic_obs.py` (+282), against the implementer record
`results/r3/R3_fix2_distill_critic.md` and the CHARTER entry "PF2 PASS; the Student-Play load check FAILS".
CPU only (`CUDA_VISIBLE_DEVICES=`), `isaac_venv` python `-B`, no Kit, no GPU, no git writes. Scratch files under
`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/check/`.

**Verdict: PASS — no blocking defect.** The change is confined to the one intended path; every no-record path and the
RL branch call the same functions with the same arguments as before; the real critic-armed head `model_196.pt` loads
strictly through a distillation runner built from the student train dict and its actor forward equals both the RL
runner's and `teacher_load.py`'s reference bitwise; T* still loads through the same runner with the knob blank, bitwise
the pre-fix module. C1 reproduces with only the known pre-existing failures.

## (a) Behaviour changes only when training_type == "distillation" AND a record AND an env `critic` group

Read of the diff (the only product hunk):

- Before: `check_critic_obs_width(critic_obs_record(train_cfg), num_obs, num_privileged_obs if privileged_obs_type == "critic" else None)`
  then `policy_class(num_privileged_obs, ...)`.
- After: `num_policy_critic_obs = num_privileged_obs`; `critic_record = critic_obs_record(train_cfg)` (pure, no side
  effects, called once instead of once); **if** `training_type == "distillation" and critic_record is not None and "critic" in extras["observations"]`
  → `num_policy_critic_obs = extras["observations"]["critic"].shape[1]` and the width check against it; **else** the
  textually identical old call. The policy constructor gets `num_policy_critic_obs`.
- `privileged_obs_type`, `num_privileged_obs`, the normaliser construction, `init_storage`, `load()` and
  `check_checkpoint_critic_obs` are untouched (`git diff` shows no other hunk).

Case table (all verified by the pre-fix-vs-fixed bitwise test below):

| path | old | new |
|---|---|---|
| RL (`PPOWithExtractor`), any env / record | check(record, n, critic width or None); critic = num_privileged_obs | else-branch: identical call; `num_policy_critic_obs == num_privileged_obs` |
| distillation, no record, no critic group (T*, pilot-2 arm) | check no-op; critic = num_obs | identical |
| distillation, no record, env HAS a critic group | check no-op; critic = num_obs (group ignored) | identical (record is None → else) |
| distillation, record, NO critic group | ValueError "but the env has none" | identical (else branch, same message) |
| distillation, record, critic group of the wrong width | ValueError "but the env has none" | ValueError "...1924 + 4 = 1928" (now the width check; still a refusal) |
| **distillation, record, critic group policy+4** | ValueError (the PF2 defect) | critic sized 1928, strict load works |

The omni env declares no `teacher` group (grep of `crab_hex_omni_env_cfg.py`: policy + 4 depth groups, critic only
when armed), so `privileged_obs_type` is None on every omni distillation runner and there is no teacher/critic
interplay to worry about.

## (b) Storage / learning sizes

- `alg.init_storage(..., [num_privileged_obs], ...)` runs only under `depth_encoder_cfg is None` (RL branch). The
  student cfgs (`CrabHexStudentPPORunnerCfg` → base `parkour_rl_cfg.py` `class_name = "DistillationWithExtractor"`)
  set `depth_encoder`; `DistillationWithExtractor` (distillation_with_extractor.py) has no `init_storage` / storage;
  it deep-copies `policy.actor` only. So distillation never sizes storage and the RL storage is unchanged (the
  `rl-*` bitwise cases also compare `alg.storage` observation / action / value shapes).
- `privileged_obs_normalizer` keeps `num_privileged_obs`; it is `Identity` unless `empirical_normalization`
  (`crab_hex_rl_cfg.py:42` default False; PF2 p3a `agent.yaml` false). The only consumer is `learn_rl` (line ~445);
  `learn_vision` / `_learn_vision_omni` (536–980) and `omni_student_step.py` never touch `privileged_obs_normalizer`,
  `evaluate` or the critic (grep: zero hits). Passing the width to the policy constructor only is the right scope; the
  comment's justification is correct.

## (c) The new tests fail on the pre-fix code and pass now

Scratch package = the current `modules/` dir with `git show HEAD:…/on_policy_runner_with_extractor.py` dropped in
(`check/runner_prefix.py`, differs from the fixed file in 24 lines; the worktree file was not touched), loaded under a
private package name; the new test functions were run against both runner classes
(`check/run_prefix_check.py`):

| test | pre-fix | fixed |
|---|---|---|
| `test_distillation_runner_sizes_the_critic_from_the_critic_group` | FAIL (ValueError "env has none") | PASS |
| `test_distillation_runner_strictly_loads_a_critic_armed_teacher` | FAIL (same) | PASS |
| `test_distillation_runner_strictly_loads_the_real_pf2_p3a_head` | FAIL (same) | PASS |
| `test_record_without_a_critic_group_still_raises` | FAIL (2nd half: wrong-width group hit the "env has none" message, not the width message) | PASS |
| `test_distillation_with_a_critic_group_but_no_record_is_unchanged` | PASS | PASS |
| `test_distillation_without_the_record_loads_tstar_as_before` | PASS | PASS |

The file's own `test_pre_fix_module_reproduces_the_pf2_failure` (modules of `1bdd3c6e` via `git show`) and the
6-case `test_unchanged_paths_are_bitwise_the_pre_fix_runner` also pass. `tests/unit/test_site_critic_obs.py`: **39
passed, 0 skipped** (the real-head test ran, not skipped), 3.2 s.

Note (non-blocking): `PRE_FIX = "1bdd3c6e"` is a hard-coded SHA; if that commit ever disappears (squash / rewrite) the
two pre-fix tests `pytest.skip`, they do not fail.

## (d) Real checkpoints on CPU

Distillation runner from the student train dict (`DistillationWithExtractor` + K=4 depth encoder, `CrabHexActorCriticRMA`),
`KRABBY_SITE_CRITIC_OBS=1` record via the cfgs' own `_apply_critic_obs`, stand-in env with policy 1924 + critic 1928,
`runner.load(cpu copy)` (the eval's call, load_optimizer=True):

- `logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_18-05-28_seed19_X04_p3a_A15pB/model_196.pt` (omni_critic_obs +
  omni_obs_layout v2): strict load OK, `critic.0.weight` (512, 1928); harness-style teacher forward (estimator writes
  priv_explicit, `act_inference(hist_encoding=True)`) **== `teacher_load.harness_forward` reference, max |diff| 0**;
  the test additionally pins every policy / estimator tensor == checkpoint and actor forward == the RL runner's. The
  pre-fix runner on the same cfg/env raises the PF2 ValueError.
- T* `policy/f19_8_p3b_payload180/model_25992.pt` (v1, no records, knob blank): loads through the same distillation
  runner, `critic.0.weight` (512, 1149), forward == teacher_load reference (max |diff| 0) and == the pre-fix runner's
  forward (bitwise).

## (e) C1 reproduction (CPU, worktree PYTHONPATH, `-p no:cacheprovider`)

| suite | result |
|---|---|
| `tests/unit/test_site_*.py` (16 files) | 679 passed, 1 skipped |
| `test_task4_*.py` (6 files, incl. `test_task4_pipeline.py`) | 283 passed, 18 skipped |
| campaign tools: omni candidates / gate / phases / resolution, omni_phase2_tooling, policy_of_record_omni, sn_dagger, sn_dagger_loop | 943 passed, 29 skipped |
| whole `tests/unit --continue-on-collection-errors -rfE` (503 s) | 6219 passed, 212 skipped, **10 failed, 43 errors — exactly the known set**: 7 `firmware/test_mcu_port.py::TestDefaultPort::*` (no `serial`), 3 `test_crab_hex_omni_{formation,stroke_cat,stroke_cat_t3}_dose_smoke.py::test_stage_checkpoint_matches_the_manifest_and_the_file_on_disk` (checkpoint not in this worktree), 43 collection errors in hal/ firmware/ controller/ teleop/ data_collection/ + test_zero_copy / test_observation_types / test_compute_parkour_{policy,model_definition} (zmq / serial / aiortc). Nothing else failed (the implementer saw 6220/211: one environment-dependent skip, same failure set). Log `check/c1_whole_check.log`. |

## (f) Tree

`git status`: tracked modifications are exactly `CHARTER.md`, `on_policy_runner_with_extractor.py`,
`tests/unit/test_site_critic_obs.py`; no untracked file outside `experiments/`, `logs/`, `outputs/`. No other product
code changed. C2–C7 scripts (`scripts/*.py`, `results/replan/scripts/*.py`, `chain/*.py`): only `teacher_load.py`
(imports the `modules` package → crab actor-critic + estimator; builds no runner; the package `__init__` executes the
runner module's top level, whose definitions are unchanged) and `stand_audit.py` (string literals in a report dict)
mention the runner. No script constructs `OnPolicyRunnerWithExtractor`, so C2–C7 need no re-run; code_sha moves on
commit (CHARTER step 3 re-lock).
