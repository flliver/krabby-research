# R3 audit: CPU acceptance C1–C7 (PLAN_rev1, binding)

Independent auditor, 2026-10-29. Tree under test: worktree sen0581-cameras, HEAD 014b3a6b plus uncommitted R2. CPU
only (`CUDA_VISIBLE_DEVICES=`, PYTHONPATH = worktree `parkour/parkour_tasks:parkour`, isaac_venv python). No Kit, no
git writes, no repo file edited except this one. Re-runs that write output wrote to the session scratchpad
(`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/audit_*`),
not over the runners' files. Lines are read against the PLAN_rev1 table "CPU acceptance (binding: a FAIL means no
GPU)" and the CHARTER entry "2026-10-29 — R2 done; review; four decisions" (C4 line 0.337; C7 with `--spec`; C2's
spec parts deferred to R3b).

**Verdict: C1 FAIL; C2 dump + step-6 parts, C3, C4, C5, C6a, C6b, C7 PASS; C2 spec_audit / offline_checks
DEFERRED (R3b). R3 as a whole is not passed: no GPU until C1 is fixed and re-run.** The C1 failures are test
defects only (no product-code defect). `tests/` is outside code_sha (`run_candidates.py` `CODE_DROP_GLOBS`
`"*/tests/*", "tests/*"`), so the fix does not move code_sha and C2–C7 need no re-run.

## Per line

| Line | Verdict | Value | Pass line (exact source) | Auditor re-run evidence |
|---|---|---|---|---|
| C1 | **FAIL** | named suites pass; 2 R2-caused failures in `tests/unit` | "unit tests: site_task_math, site_rewards, site_curriculum, site_terrain, knob tests; TP tests (87); campaign tool tests (50) — all pass" + new-test list | `test_task4_*.py` (6 files): **1 failed, 282 passed, 18 skipped** (`test_task4_student.py::test_agent_cfg_fills_the_layout_from_the_camera_knobs`). `test_task4_pipeline.py` alone: **87 passed, 9 skipped** (the plan's "TP tests (87)" is this passed count, so the runner's "87 is stale" note is wrong; 96 is the collected count). `test_site_teacher_tools.py` (campaign tool tests, 50 then): **67 passed**. `test_crab_hex_omni_rsi.py` then `test_site_curriculum.py::test_m1_unset_gives_2_and_9_draws_every_level`: **1 failed, 17 passed**, `ValueError: isaaclab.__spec__ is None`; the same test alone: 1 passed. |
| C2 dump (10 pairs) | PASS | agent.yaml byte-identical 10/10; env.yaml 1 differing line per pair, `scene.robot.spawn.usd_path` (line 134) | "config dump with every new knob blank vs the pre-move dump for `envs/pilot.train.env`, every chain stage and T*'s eval env — bit-identical (no `critic` group)" | Diffed the saved dumps myself (`cmp` / `diff` on `new/*` vs `premove/*`): every pair differs only at line 134, worktree vs export path of `assets/crab.usda`, and the two `crab.usda` files are byte-identical (`cmp`). Env inputs: each `envs/chainA_<st>.env` / `pilot.env` equals the committed `chain/A/envs/<st>.train.env` / `envs/pilot.train.env` KRABBY_ lines with `$REPO` resolved (9/9 same). `grep -ci critic` = 0, `site_slack_*|_b4|site_promote_rule` = 0 in new and premove (pilot, p3a, T*); `max_init_terrain_level` 2 / 2 / null in both trees. meta.json: `modules_outside_root []` in both, 136 checkout modules each. Positive control (all 6 knobs set): 11 `_b4` functions, `max_init_terrain_level: 9`, `critic.site_critic_obs` group, agent `critic_obs` present. |
| C2 step6 | PASS | `STEP6_CHECK PASS (0 failing)`, 0 FAIL lines | "`step6_envs.py check` — 0 failing" | Re-ran `scripts/step6_envs.py check`: rc 0, last line `STEP6_CHECK PASS (0 failing)`, 0 `FAIL` lines; includes `pilot2.train.env = pilot.train.env + exactly KRABBY_SITE_SLACK_GEOM=corridor, KRABBY_SITE_PROMOTE_RULE=loc, KRABBY_SITE_LADDER=b4`. |
| C2 spec parts | DEFERRED | not run | `chain/spec_audit.py`; `chain/offline_checks.sh` — 0 failing | CHARTER 2026-10-29 R2 entry, decision 3: they run right after the R3b spec edit and before PF2, and stay binding before any GPU. |
| C3 | PASS | crash body-steps 0.9610 / 0.9635 / 0.9633; first crash 0.9540 / 0.9651 / 0.9390; v1 0.8555 / 0.8616 / 0.8689; v2 0.9914 / 0.9964 / 0.9957; FP 0.0 on 9 rows; stop − push (moving, W −0.5) +1.213 / +1.140 / +1.133; stand − march min +0.1718; GB max diff 0.0; T4 pooled 0.99586 | ≥ 0.95; ≥ 0.93; ≥ 0.85; ≥ 0.98; exactly 0.000; ≥ +1.0; ≥ +0.15; ±0.005 | Re-ran `probe_slack.py --product --out <scratch>`: `PROBE_SLACK_PRODUCT max \|product - reference\| 0`, field pixel mismatches 0, max dist diff 2.52e-07 m, 502 s; every key of my output equals the runner's `probe_slack_product.json`. My own leaf diff vs `probe_slack.json`: 456 leaves (GB + GA × 3 rows), 0 missing, max 0.0. My leaf diff of the saved `probe_graded_product.json` vs `probe_graded.json` GB: 333 leaves, max 0.0. Probe_stand saved product: moving 0.2709 / 0.2961 / 0.2953, move_turn 0.1718 / 0.2074 / 0.1920, turn 0.2719 / 0.2968 / 0.2966. T4 rows 0.99762 (n 41933) / 0.99632 (44301) / 0.99351 (39905); step-weighted 0.99586 ≥ 0.90, so T4's line stays 0.80. |
| C4 | PASS | loc drift: trench −1.000 ×4, ledge_down −1.000 ×4, pits −0.995 / −1.000 (T* only); blocker drift chests +0.5208, walls +0.8222; F* min 0.3370 (4 dp); LOC − B3loc 0.0 | "`loc` drift ≤ −0.99 on trench, ledge_down and pits (T* and pilot); blocker drift > 0 on T*'s chests and walls; F* ≥ 0.337 (CHARTER decision 2) on every CROSS / VOID kind; within ±0.01 of probe C" | Re-ran `promo_replay.py --product --out <scratch>`: `C4 PASS {"loc_vs_b3loc_max_abs": 0.0}`; output equal to the saved `promo_replay_product.json`. Computed F* **unrounded** through `fstar_rules.py`'s own functions: pits / rubble / ramps LOC = B3loc = **0.336959235** (diff 0.0), terraces 0.338999582. See note 2. |
| C5 | PASS | 2475 / 2475; level-0 12 / 12, knee mismatches 0 | "2475 / 2475 equal at d ≥ 0.6; level-0 values equal the B4 table" | Re-ran `stamp_levels.py --eq-only`: `C5 PASS: 2475 / 2475 layers equal at d >= 0.6 (product ladder b4 vs blank, chests included); level-0 values equal the B4 table (12 / 12; knee mismatches 0)`. |
| C6a | PASS | 700 on pits, trench, straddle, terraces, ledge_down, ledge_up, chests, walls; 1000 on rubble; never on flat, field_sparse, field_dense, ramps; levels = metres | as written | Re-ran `readout.py --stall <SITE7_pilot run> --c6a`: 13 `C6A ok`, `C6A PASS`. Cross-check against the committed probe C output `results/replan/stall_monitor.json` (unmodified at HEAD, same run dir): identical fire iterations for all 14 kinds. |
| C6b | PASS | truth table + synthetic stream exact | "a unit truth table, and a synthetic windowed-count stream … whose fire / no-fire iterations are fixed in advance: exact match" | Re-ran `-k "vote_clause or c6b or stall"`: 3 passed (`test_stall_and_slope_rules`, `test_vote_clause_truth_table`, `test_c6b_rule_on_a_synthetic_windowed_count_stream`). Read the test: `C6B_FIRES = {trench 1300, ledge_down None, pits None, straddle None, walls 1800, snags None}` is hard-coded; the truth table covers share = 0.5 and rate = 0.3 boundaries, no-vote and no-end rows. |
| C7 | PASS | both unchanged; lowband loads 4 scenarios | "`make_site_manifest.py --check` byte-identical on `scenarios_site.yaml`; the lowband manifest validates" (with `--spec manifests/site_step6.spec.yaml`, CHARTER R2 entry note) | `--check --spec manifests/site_step6.spec.yaml`: `SITE_MANIFEST unchanged …/scenarios_site.yaml`, rc 0; `git diff --stat HEAD` on `scenarios_site.yaml` is empty. `--check --spec manifests/site_lowband.spec.yaml --out manifests/scenarios_site_lowband.yaml`: unchanged, rc 0. `gait_eval.schedule.load_manifest` on the lowband file: 4 scenarios (`site_trench_d00_03__omni`, `site_trench_d03_06__omni`, `site_ledge_down_d00_03__omni`, `site_ledge_down_d03_06__omni`); `test_lowband_manifest_is_generated_validates_and_leaves_the_site_manifest_alone` 1 passed. |

## C1 FAIL: class and exact fix (test defects; no product-code defect; code_sha unchanged)

1. **`tests/unit/test_task4_student.py::test_agent_cfg_fills_the_layout_from_the_camera_knobs`: stale assertion
   (test defect).** The file is unmodified by R2. Lines 1143–1145 pin the three-statement body of
   `CrabHexOmniStudentPPORunnerCfg.__post_init__`; R2 inserted `_apply_critic_obs(self, os.environ)`
   (`rsl_rl_ppo_cfg.py:296`), which CHARTER R2 entry decision 5 requires. Fix: replace the expected list with
   `["_student_spec.apply_student_runner_knobs(self)", "_apply_camera_layout(self.depth_encoder, os.environ)",
   "_apply_critic_obs(self, os.environ)", "_apply_obs_layout(self, os.environ)"]`, and update the comment above it
   to say the critic record runs before the layout. I checked by AST that this list equals the R2 body (True).
2. **`tests/unit/test_site_curriculum.py::test_m1_unset_gives_2_and_9_draws_every_level`: order-dependent
   (test defect, new in R2).** `_isaaclab_curriculum_draw` (line 771) calls `importlib.util.find_spec("isaaclab")`,
   which raises `ValueError` when an earlier test has put a stub `isaaclab` module in `sys.modules`
   (`test_crab_hex_omni_rsi.py:79`, pre-existing). `importlib.machinery.PathFinder` alone does not work here: it
   returns None, because isaaclab is an editable install found by a meta-path finder. Fix (`import sys` at the top
   if not already there):
   ```python
   try:
       spec = importlib.util.find_spec("isaaclab")      # located, not imported
   except ValueError:  # a test stubbed sys.modules["isaaclab"] (no __spec__): ask the finders directly
       spec = next((s for f in sys.meta_path if hasattr(f, "find_spec")
                    for s in [f.find_spec("isaaclab", None)] if s is not None), None)
   ```
   Verified on a scratch copy (repo untouched): a stub-polluter test, then the fixed test: 2 passed. The finder
   resolves `/home/nickmagus/krabby/IsaacLab/source/isaaclab/isaaclab`.
3. **Re-run C1 after both edits:** the named suites, `test_task4_*.py`, and the whole `tests/unit` with
   `--continue-on-collection-errors`. The pass condition is 0 failures beyond the 10 environmental ones the C1
   runner proved pre-date R2 (7 `test_mcu_port`: no `serial`; 3 dose-smoke: `model_2999.pt` not in this worktree's
   `parkour/logs`) and the 43 collection errors (`zmq` 37, `serial` 5, `aiortc` 1). I did not re-run the
   582-s whole-directory run. The C1 runner's classification of those 10 + 43 is unverified by me beyond its report.

## Notes on the passing lines (not failures)

1. **C3 stop − push is the moving read.** The line does not say "moving". Its source (PLAN_rev1 B1 probe S table,
   "+0.39 to +0.43 → +1.13 to +1.21") matches `e_payoff_moving_crash_steps_per_s` W −0.5 in `probe_slack.json`
   (G0 today: 0.4257 / 0.3918). The turn-hold read is +0.666 / +0.684 / +0.692 (today +0.480 / +0.490), and no line
   applies to it. The false-positive rows hold 0 blocker cells in the raster (`blocker_cells_in_raster` 0 on all 9),
   so 0.000 follows from the kind-raster design, as intended.
2. **C4 F\* passes only at 4-dp precision.** Unrounded, pits / rubble / ramps F\* = 0.336959235, which is 4.1e-5
   below 0.337. `fstar_rules.py` rounds F\* to 4 dp (line 240) before the `>= line - 1e-12` test (line 255). It
   passes on what decision 2 means: the line is defined as "the lowest B3loc F\*", and LOC equals B3loc exactly
   (unrounded difference 0.0 on every kind and q). So this is not a FAIL, and the step-8 early-read fall line (0.34)
   is unaffected. To remove the ambiguity, a CHARTER note (or the script) could state the comparison as LOC F\* ≥
   min B3loc F\* (0.33696 unrounded) instead of a rounded literal. That would not change the verdict.
3. **C4 pilot pits.** "(T* and pilot)" cannot be read on pits for the pilot: SITE7_pilot has no `site_pits` row
   (its rows: field_hard, site_blockers, site_ledge_down(_flat), site_trench(_flat), suite). The line's source,
   probe C's `promo_replay.json`, has none either. Read on the rows that exist: PASS.
4. **C7 lowband `--out`.** `make_site_manifest.py --check --spec manifests/site_lowband.spec.yaml` without `--out`
   compares against the default `scenarios_site.yaml` and exits 1. The spec does not carry its own output path. This
   is a usability trap in a campaign script, not a line failure. A future invocation must pass
   `--out manifests/scenarios_site_lowband.yaml`.
5. **C2 kit_run.sh exit status.** The C2 runner reports `KITRUN END rc=0` even when the dumper failed. Success was
   judged from meta.json plus `C2DUMP END rc=0`, and I confirmed that every pair's three files exist and diff as
   stated. This is worth fixing before R3b relies on `kit_run.sh`'s rc.

## Lines worker (pilot2_lines.json re-pin): verified

- sha256: `pilot2_lines.json` = `5762766fc332a28d9c1a6f3ee7c96236c40768ea013726405c858df71fb0cae7`; old frozen copy
  (scratchpad `pilot2_lines.frozen_v0.json`) = `565f146bf9a03fe2a08933c1155c3c0358db6606443c49dbd1002042c16e70af`.
- My recursive JSON diff (old → new) finds exactly five differences: `frozen_at` (15:16:30 → 16:01:18 −04:00),
  `provenance.v` (decision-1 clause appended), and three new keys `v.lead_s` 0.5, `v.statistic`, `v.decision`.
  `v.line` is 0.8 and `v.rect` is `v1`, both unchanged. The top-level key order is unchanged. Nothing outside the
  v block, frozen_at and V provenance differs.
- `readout.py --check-lines --lines pilot2_lines.json` → `LINES OK pilot2_lines.json sha256 5762766f…`.
- `early_read.fall_line` = 0.34 (`lowest_b3loc_fstar` 0.337 recorded beside it), unchanged.
- V on T*: re-ran `v_calibration.py --out <scratch>`: es1 1.000 (n 83, 83 counted, lead p10 / p50 / p90 1.688 /
  3.22 / 11.012 s, as-written 0.072), es2 1.000 (n 77, 77 counted, 1.752 / 3.24 / 6.544 s, as-written 0.052). My
  output's sha256 `3ad62e28…` equals the saved `results/replan/v_calibration.json`. The recorded readout sha256
  `cf26634c…` equals the current `scripts/readout.py`, so readout was not edited after the calibration.
- `thresholds_site_v1.json`: `git diff --stat HEAD` is empty.
- Still open (as the worker says): the new lines sha256 must be recorded in the next CHARTER entry before pilot-2
  trains.

## What gates the GPU now

1. Fix C1 (the two test edits above), then re-run C1.
2. Then the R3b spec edit, followed by C2's `spec_audit.py` / `offline_checks.sh` (deferred, binding), before PF2.
3. Then the CHARTER entry with the lines sha256 `5762766f…`.
