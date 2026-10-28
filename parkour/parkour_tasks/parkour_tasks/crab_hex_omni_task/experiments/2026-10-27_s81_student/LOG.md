# s81 student test training — execution log

Outputs: `/home/nickmagus/krabby/krabby-research/parkour/outputs/s81_student/` (rows, distill logs, frames); training
runs under `<worktree>/parkour/logs/rsl_rl/crab_hex_omni_student/`.

## 2026-10-27 — plan audited, code written

- PLAN audited in two passes (record: `AUDIT.md`); cap reached with the pass-2 fixes applied, not re-audited; a
  fix-only check (opus) found the fixes sound and five wording gaps in the decision rule, tightened in PLAN step 6.
- Code (uncommitted at this point): rig `M_ZED_S2_E1` (step 1) and the two-branch student (step 2) per `DESIGN.md`,
  written by two opus implementers on disjoint files; `student_layout` written first by the orchestrator. CPU tests:
  240 passed / 4 skipped (test_s81_cameras 161, test_task4_student 44, test_task4_eval). v0 export byte-identical
  (io json + both ONNX); TorchScript `.pt` archives cannot be byte-identical even for two exports of the same code
  (random serialization ids), so weights + outputs are compared instead.
- Implementer deviations accepted: `R_*` / `C0` rigs keep the v0 layout in the runner cfg (the campaign's T*
  teacher-role rows on Student-Play build this cfg); the mixed tripwire is a branch of `check_s81_scene_cameras`.
- `OmniStudentStep.from_runner` prints `[OMNI_STUDENT] step_module=... parkour_isaaclab=... rig=...` (PLAN §3 import
  check; the harness also records the step module path + sha in `run_meta["student"]["module"]`).
- Env files `envs/s81.{distill,field_hard,suite,holes}.env` = the F19 p3b files (`p3b.holes.env` from the campaign)
  + `envs/rig.block` (all nine camera knobs explicit); rig lines byte-identical across the four; the eval files carry
  no refused runner knob; distill.sh strips the same six keys as F19's run (dry run checked).
- Clean baseline checkout for step 3a: `git clone --shared` of this repo at main `ab390e6f` in the session
  scratchpad (`v0base`); tracked assets equal the worktree's.
- `scripts/v0_classes.py` validated on the campaign's four replay rows: it reproduces the recorded classes
  (A = saved = base2; B = base = edit = edit2) and passes.

## 2026-10-27 — early frame dump (GPU, 29 s; `scripts/run_frames.sh`, outputs `frames_early/`)

Student-Play, `M_ZED_S2_E1`, field_hard env, 16 envs, 300 steps of the smoke's sinusoid action. PASS (shapes,
finite, one frame per camera saved, every SEN0581 delivers).

| camera | obs shape | delivered (env-steps) | valid px of delivered | depth_norm p05 / p50 / p95 | age s p05–p95 |
|---|---|---|---|---|---|
| depth_front (ZED, v0) | (16, 58, 87) | every step | — | values −0.018…0.5 (v0 norm) | — |
| depth_s81_left (+y) | (16, 2, 100, 100) | 96.6 % | 83.6 % | 0.42 / 0.65 / 0.94 | 0.095–0.325 |
| depth_s81_right (−y) | (16, 2, 100, 100) | 97.0 % | 83.6 % | 0.45 / 0.65 / 0.94 | 0.080–0.320 |
| depth_s81_rear (−x) | (16, 2, 100, 100) | 96.6 % | 75.5 % | 0.58 / 0.71 / 0.95 | 0.085–0.310 |

## 2026-10-27 — code review, commit, step 3 launched

- Independent review (fable keystone + opus runtime lens, each finding adversarially verified): no blocking or major
  finding. Fable: v0 classes AST-identical to 88c89179, pins reproduce on the pre-change module, poses = cams.json,
  layout assert compares checkpoint vs the eval process cfg before any episode, eval_sha pathspecs untouched. Opus
  runtime: configclass / Hydra round trip keeps tuples and the knob dict's types (zero_depth override works); s81
  activations 1.2 GiB with grad checkpoint (55.9 GiB without); same RayCaster global-RNG draws as v0 (4 cameras
  either way); T* `model_25992` has no depth encoder state, so the load check skips it and the encoder starts from
  scratch. One minor finding, fixed: `parkour_isaaclab` is a namespace package, so the `[OMNI_STUDENT]` line printed
  the cwd; it now names a loaded submodule's file, and `queue_step3.sh` enforces both paths (plus the harness's
  `run_meta` module path; baselines under the clean checkout).
- Committed locally `810aaf90` (not pushed). `scripts/queue_step3.sh` launched detached.

## 2026-10-27 — step 3 results (`scripts/queue_step3.sh`, code `810aaf90`; all stages rc 0)

- **3a v0 neutrality: PASS.** F19 c28000, field_light__omni seed 1, interleaved base / edit / base / edit:
  base1 = base2 = class B; edit1 = edit2 = saved 2026-10-23 row = class A (every array of 100 episodes bitwise).
  Every edited launch equals a known v0 class. Module paths: baselines from the clean checkout (`v0base`, run_meta),
  edits from the worktree (run_meta + the `[OMNI_STUDENT]` line, both paths).
- **3b smoke distill** (`S81ST_smoke`, 20 its, 192 envs, BINN 1): rc 0, no NaN, GPU peak 11.8 GB of 16 (nvidia-smi
  sampler, whole card), **12.9 s/it** (F19 v0: 7.1) → ≈ 3.6 GPU-h per 1009-it run; BINN 1 kept. depth_actor_loss
  1.86 → 1.16 over 20 its. `[OMNI_STUDENT]` paths under the worktree.
- **Frames:** identical to the early dump (same seed): PASS; SEN0581 delivered 96.6 / 97.0 / 96.6 %, valid 83.6 /
  83.6 / 75.5 %.
- **Eval path:** a student field_hard@1 row on the smoke checkpoint (model_26011) with `envs/s81.field_hard.env`
  ran through gate_row.sh (rc 0): the cfg-driven layout, the load-time layout / knob assert and the mixed step all
  work in the harness.
- **T* anchor:** T* field_hard@1 on the new-rig env vs the saved F19 row: 100 episodes, every array bitwise equal
  except ONE float32 element (`leg_contact_force`, episode 49, step 1720, joint 11, |d| = 3.1e-5); scenario metrics
  identical. Not bitwise, so by PLAN step 6 T* field_hard@2 is run on the new env too (`--tstar-es2`); the pairing
  uses the new-env T* rows (es1 = this anchor row).

## 2026-10-27 — steps 4–6 launched; read-out pre-registered (before any result)

- `scripts/queue_train_eval.sh --tstar-es2` launched detached after step 3 (knob parity re-checked). `S81ST_rig`
  started 15:37 local: 12.3–12.8 s/it, `[OMNI_STUDENT]` paths under the worktree, no NaN.
- `scripts/readout.py` written (opus) and adversarially verified (opus): it reproduces F19's recorded `sel` numbers
  (per-checkpoint, windows, pooled c28000 = `gates/sel.json`, suite floors via `gate_read.floor_reads`) to ~1e-15.
  Accepted with 11 minor robustness items, fixed before any row was read.
- **Decision (pre-registered, 2026-10-27, before any step-6 row exists):** the no-regression verdict = the field_hard
  rule (window clears AND ≥ 2 of 3 checkpoints clear) AND the suite floors at +1008 (survival ≥ 0.9, tracking ratio
  ≥ 0.7 per translate category). PLAN step 6 lists the floors under "No regression (the result)" and PLAN v0 joined
  them with "and"; the step-6 pass sentence names only the field_hard rule, so this records the reading taken. A
  slot with more than one stamp is BAD (ambiguous), never "newest wins".

## 2026-10-27 — step 4 done (`S81ST_rig`, run `2026-10-27_15-37-30_S81ST_rig`)

rc 0, 1009 its (25992 → 27000), 12.83 s/it mean (3.60 GPU-h), no NaN, checkpoints every 100 incl. 26800 / 26900 /
27000. depth_actor_loss every 100 its: 1.83, 0.80, 0.71, 0.70, 0.70, 0.68, 0.66, 0.65, 0.64, 0.61, 0.62; last-100 mean
0.634 — F19's v0 student at the same offsets: 1.96, 0.78, 0.73, 0.68, 0.71, 0.70, 0.68, 0.65, 0.61, 0.62, 0.64;
last-100 mean 0.631 (context only: a different camera rig, same recipe). `S81ST_zero` started 19:15 with
`zero_depth: true`, `camera_rig: M_ZED_S2_E1` in its `params/agent.yaml`.

## 2026-10-28 — steps 5–6 done; read-out (`results/readout.md`)

- `S81ST_zero` (run `2026-10-27_19-16-05_S81ST_zero`): rc 0, 1009 its, 13.09 s/it, no NaN, last-100 loss 0.637.
- 14 eval rows, all rc 0, one stamp per slot, code_sha f1a7c68b / eval_sha 9fe964d7 on every row incl. both T\*
  rows. T\* field_hard es2 on the new env 0.86 (pooled T\* 0.870).
- **No regression: PASS** (pre-registered rule): new rig es1 0.900 / 0.930 / 0.860 (repeat 0.860) at +808 / +908 /
  +1008, all clear (lines 0.79–0.80); window 0.897 vs line 0.808; suite floors PASS (survival 1.0, ratios 0.98–1.05).
- **Camera use: not detectable** — window rig − zero −0.007 (SE 0.025); per checkpoint −0.02 / +0.03 / −0.03;
  readable_as_use NO (≤ 0.04, inside 2 SE, not in both launch pairs). Zero-depth also passes (window 0.903).
- holes@1: rig ≈ T\* (fraction survived 0.423 vs 0.421; falls 88 vs 89).
- Noise: both students' +1008 launches in two classes (26 / 21 episodes flip), completion unchanged.
- REPORT.md written; closed.

## Frame dump notes

The side frames show the three same-side legs as thin diagonal streaks over the ground, a far-range invalid band at
the top and sparse dropout; the rear frame is ground plus the far band. Undelivered steps = the reset / latency
window (ring cleared at reset).
