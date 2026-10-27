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

The side frames show the three same-side legs as thin diagonal streaks over the ground, a far-range invalid band at
the top and sparse dropout; the rear frame is ground plus the far band. Undelivered steps = the reset / latency
window (ring cleared at reset).
