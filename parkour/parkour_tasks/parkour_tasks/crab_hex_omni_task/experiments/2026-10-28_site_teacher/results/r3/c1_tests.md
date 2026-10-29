# R3 / C1 -- unit tests on the R2 working tree (CPU)

Verdict: **C1 FAIL.** Every named suite passes except one (`test_task4_student.py`, 1 stale assertion caused by R2);
the whole-directory run has a second R2-caused failure (an order-dependent R2-new test). Everything else that fails
is environmental and was shown to pre-date R2. Requirement map: all C1 requirements are covered by passing tests.

Tree under test: worktree sen0581-cameras, HEAD 014b3a6b + uncommitted R2. Env for every run:
`CUDA_VISIBLE_DEVICES=` and `PYTHONPATH=<worktree>/parkour/parkour_tasks:<worktree>/parkour`, `isaac_venv/bin/python -m pytest -q -p no:cacheprovider`.
Nothing edited, no git writes. Pre-move export: `git archive HEAD` extracted to
`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/premove`.

## 1. Suites

| suite | result |
|---|---|
| `tests/unit/test_site_*.py` (cwd tests/unit) | 665 passed, 1 skipped (68 s) |
| omni knob tests: field_knobs, body_cmd, observations, obst_telemetry, field_exposure, clock_hide, stroke_knobs, motion_knobs, stand_power_knobs, stand_support_knobs, terrain_knobs, ppo_construction_knobs, rsi_cam_stage, s81_cameras, exposure_knobs, omni_p2b_knobs (every test importing omni_knobs / omni_terrain_knobs, plus site ones above) | 857 passed, 8 skipped |
| TP: `test_task4_{eval,payload,pipeline,report,student,thresholds}.py` | 282 passed, 18 skipped, **1 failed** (`test_task4_student.py::test_agent_cfg_fills_the_layout_from_the_camera_knobs`) |
| campaign tools: candidates, gate, phases, resolution, policy_of_record_omni, sn_dagger, sn_dagger_loop, omni_phase2_tooling | 943 passed, 29 skipped |
| whole `tests/unit` (`--continue-on-collection-errors -rfE`, 582 s) | 6204 passed, 211 skipped, **12 failed, 43 collection errors** |

Note: `test_task4_pipeline.py` collects 96 tests (95 `def test_` plus parametrisation) on R2 and also 96 on the pre-move
export; the plan's "87" is stale, not a regression (count unchanged by R2; its one R2 edit adds `KRABBY_SITE_CRITIC_OBS=0` to the carry set).

A plain `pytest tests/unit` without `--continue-on-collection-errors` stops at 43 collection errors (below), so the
full-directory number needs that flag.

## 2. Failure triage

### 2a. Caused by R2 (2) -- block C1

1. **`tests/unit/test_task4_student.py::test_agent_cfg_fills_the_layout_from_the_camera_knobs`** (file unmodified by R2).
   Asserts `CrabHexOmniStudentPPORunnerCfg.__post_init__` body == `[apply_student_runner_knobs, _apply_camera_layout, _apply_obs_layout]`.
   R2 added `_apply_critic_obs(self, os.environ)` before `_apply_obs_layout` (rsl_rl_ppo_cfg.py, intended by PLAN_rev1 rec 7, see the
   cfg docstring "SEVENTH delta"), so the body is now four statements: diff at index 2 `_apply_critic_obs(...)` != `_apply_obs_layout(...)`.
   Same test passes on the pre-move export. Fix: update that expected list (R2 owner); no code defect.
2. **`tests/unit/test_site_curriculum.py::test_m1_unset_gives_2_and_9_draws_every_level`** (R2-new test; absent at HEAD).
   Passes alone and in `test_site_*.py` (it is in the 665). Fails in the whole-directory run with
   `ValueError: isaaclab.__spec__ is None` at `importlib.util.find_spec("isaaclab")`. Polluter bisected:
   `tests/unit/test_crab_hex_omni_rsi.py` (unmodified, pre-existing, line 79 `sys.modules.setdefault("isaaclab", types.ModuleType("isaaclab"))`);
   `test_rsi.py + this test` fails, `test_sh_table.py + this test` passes. On the pre-move export, running the polluter then
   `find_spec("isaaclab")` raises the same ValueError, so the polluter pre-dates R2 but the R2-new test does not guard against it.
   Fix: in `_isaaclab_curriculum_draw`, catch ValueError (stub module) and fall back to the real package location / skip.

### 2b. Environmental, proven pre-existing (10 failures + 43 errors)

- `tests/unit/firmware/test_mcu_port.py::TestDefaultPort` x7: `patch("serial.tools.list_ports.comports")` -> no module `serial` in isaac_venv.
  Same 7 fail on the pre-move export.
- Dose-smoke x3 (`test_crab_hex_omni_{formation,stroke_cat,stroke_cat_t3}_dose_smoke.py::test_stage_checkpoint_matches_the_manifest_and_the_file_on_disk`):
  `.../parkour/logs/rsl_rl/crab_hex_omni_flat_walk/2026-09-22_09-10-29_seed3_X08_t3_A15pB/model_2999.pt` is not on disk in this worktree
  (parkour/logs exists here but lacks it; it exists in the main checkout). The three tests, their experiment scripts and `policy/` have no diff against HEAD
  (`git status` empty for them). On the pre-move export with an empty `parkour/logs/rsl_rl` they fail identically (3 failed, 35 passed).
- 43 collection errors, all `ModuleNotFoundError` for third-party packages missing from isaac_venv: `zmq` (37), `serial` (5), `aiortc` (1); files are
  under hal/, firmware/, controller/, teleop/, data_collection/ and four top-level compute_parkour/observation/zero_copy tests. None import R2 code.

## 3. C1 requirement map (all run in this session and PASSED, `-v`, no skips)

| C1 requirement | test(s) |
|---|---|
| corridor truth table | `test_site_task_math.py::test_corridor_truth_table` (+ `test_corridor_constants_are_probe_s_gb`, `test_corridor_points_*`) |
| latch truth table | `test_site_task_math.py::test_latch_update_truth_table`, `test_latch_sequence_is_probe_s_latch`; `test_site_rewards.py::test_latch_sets_holds_and_clears_on_each_condition` |
| yaw truth table | `test_site_task_math.py::test_yaw_truth_table` |
| `loc` truth table with hold rows, B2 | `test_site_task_math.py::test_loc_truth_table_every_combination`, `::test_loc_hold_rows_and_b2`; `test_site_curriculum.py::test_loc_rule_in_the_term`, `test_loc_counts_*` |
| yaw twins bitwise on unblocked rows | `test_site_rewards.py::test_corridor_twins_bitwise_their_originals_on_unblocked_rows[0,1,2]`, `::test_corridor_twins_bitwise_on_unblocked_rows_of_a_blocked_batch`, `::test_blank_geometry_is_today_bitwise` |
| yaw-blocked turn hold (excess-feet and foot-idle twins 0 for a six-foot stand, facing twin 0.2 weighted) | `test_site_rewards.py::test_yaw_blocked_turn_hold_one_effective_command` (asserts `[0.0, 0.0]` for both penalties; `0.2 * reward_tracking_yaw == 0.2`; blank geometry charges 2.0; marching foot 5.0 unarmed vs 0.0 armed) |
| telemetry counts equal episode ends, stale-dict replay | `test_site_curriculum.py::test_counts_equal_episode_ends_under_a_stale_dict_replay` |
| M1 unset gives 2 | `test_site_curriculum.py::test_m1_unset_gives_2_and_9_draws_every_level` (passes alone / in the site suite; FAILS in the whole-directory run, 2a-2) |
| actor width 1149 / 1924 unchanged, critic + 4 | `test_site_critic_obs.py::test_actor_unchanged_critic_plus_four[v1,v2]` (critic.0.weight (512,1149)->(512,1153), (512,1924)->(512,1928), only that tensor differs), `::test_width_check` |
| strict save -> load and eval-runner load | `test_site_critic_obs.py::test_strict_save_load_round_trip[v1,v2]` (save, then `OnPolicyRunnerWithExtractor.load`, tensors equal), `::test_mismatched_records_are_refused_before_the_strict_load`, `::test_record_compares_as_plain_data`; `test_site_network_v2.py::test_load_matrix` |

Every requirement has a passing test; the C1 FAIL comes only from the two failures in 2a.

## 4. After fix (2026-10-29, R3 fix round 1)

Verdict after fix: **C1 PASS.** Both 2a failures were test defects; only two test files were edited (no product code,
no PLAN line, no frozen file). `tests/*` is in `CODE_DROP_GLOBS` (`experiments/tools/run_candidates.py:205`), so code_sha
does not move and C2-C7 need no re-run; no C2 dump re-run (no config-path file touched). No git writes, no Kit.

Edits (both uncommitted, in the worktree):

1. `tests/unit/test_task4_student.py:1143-1148` (`test_agent_cfg_fills_the_layout_from_the_camera_knobs`): the expected
   `CrabHexOmniStudentPPORunnerCfg.__post_init__` body is now `[apply_student_runner_knobs(self),
   _apply_camera_layout(self.depth_encoder, os.environ), _apply_critic_obs(self, os.environ), _apply_obs_layout(self, os.environ)]`,
   which is the R2 body (`rsl_rl_ppo_cfg.py:291-297`, CHARTER 2026-10-29 decision 5); comment cites `test_site_critic_obs.py`.
2. `tests/unit/test_site_curriculum.py:771-777` (`_isaaclab_curriculum_draw`): `importlib.util.find_spec("isaaclab")` is in
   `try/except ValueError`; on ValueError (a stub `sys.modules["isaaclab"]` with `__spec__` None, planted by
   `test_crab_hex_omni_rsi.py:79`) the spec comes from the first `sys.meta_path` finder that returns one (PathFinder alone
   returns None for the editable install). `sys` was already imported at module top.

Re-runs (same env as section 1, `isaac_venv/bin/python -m pytest -q -p no:cacheprovider`):

| run | result |
|---|---|
| `test_task4_student.py::test_agent_cfg_fills_the_layout_from_the_camera_knobs` + polluter `test_crab_hex_omni_rsi.py` + `test_site_curriculum.py::test_m1_unset_gives_2_and_9_draws_every_level` (that order) | 19 passed (1 + 17 + 1), 0 skipped |
| `test_site_curriculum.py` alone (`-rs`) | 33 passed, 0 skipped |
| `tests/unit/test_site_*.py` | 665 passed, 1 skipped (61 s) (= before) |
| TP: `test_task4_{eval,payload,pipeline,report,student,thresholds}.py` | **283 passed, 18 skipped, 0 failed** (155 s) |
| whole `tests/unit` (`--continue-on-collection-errors -rfE`) | 6206 passed, 211 skipped, **10 failed, 43 errors** (503 s); log `/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/r3fix_whole_unit.log` |

The 10 failures are exactly section 2b's environmental set (`firmware/test_mcu_port.py::TestDefaultPort` x7, the three
`*_dose_smoke.py::test_stage_checkpoint_matches_the_manifest_and_the_file_on_disk`); the 43 collection errors are the same
files, missing `zmq` / `serial` / `aiortc`. Before -> after: passed 6204 -> 6206, failed 12 -> 10 (the two 2a tests).

Correction to section 1 (from the R3 audit): the plan's "TP tests (87)" is `test_task4_pipeline.py` = 87 passed, 9 skipped;
96 is the collected count. The "87 is stale" note above is wrong; the count matches the plan.
