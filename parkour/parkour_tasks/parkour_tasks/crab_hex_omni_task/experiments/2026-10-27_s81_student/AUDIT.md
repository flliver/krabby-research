# PLAN audit record and the list left for implementation

Snapshots, diffs and auditor outputs: session scratchpad `studentplan/` (PLAN_v0 → v1 → v2, pass1.diff, pass2.diff).

| Pass | Auditors | Blocking | Fixed in the plan |
|---|---|---|---|
| 1 | opus · high (+ sonnet inventory, opus premise probes P1–P5) | 5 | step-6 checkpoint window + repeat launch; camera-use read report-only with its detection limit; holes report-only (Student-Play scenario, fraction survived); worktree PYTHONPATH + `__file__` check; step 3a ≥ 2 + ≥ 2 replays, class-membership rule |
| 2 | opus · high + fable · high (independent) | 3 (2 the same) | the no-regression statistic stated once (first launch per checkpoint, straddle = miss, env_index-clustered window SE); knob parity (env-file diff + knobs in the layout dump, asserted at load); the eval path + T* anchor run in step 3b, before training |

Cap 2 reached; the pass-2 fixes were not re-audited by a full pass (a fix-only check ran). Decision (2026-10-27,
standing rule "decide, record, notify"): accept with the pass-2 fixes and proceed.

## Left for implementation (check each)

1. **3a baselines** run from a separate clean checkout (the campaign used origin/main `ab390e6f`, LOG.md:40–45) with
   that checkout's own `gate_row.sh` / PYTHONPATH; their `__file__` check expects the clean checkout's path, not this
   worktree's. The saved 2026-10-23 row is a known class (campaign: base2 = saved = class A). On a fail, launch up
   to two more baselines before reading it as code drift (two baselines can miss one class).
2. **3a covers the eval path only.** The v0 training path is covered by CPU tests: the v0 encoder class, its
   `state_dict` keys / shapes and a seeded forward are unchanged.
3. **Crash rule:** a distill that dies is rerun from T* (`model_25992`), never `--resume` mid-run (the resumed run
   is not the control's recipe). F19's first distill died at ≈ 7.5 h (rc 134, carb.tasking mutex).
4. **Holes row:** `eval_crab_hex_gait.py` lets `--task` / `--policy-role` override the manifest (:289–290), so
   `probe_isaac/manifests/scenarios_s81p8.yaml` `holes__omni` can run on Student-Play; a new manifest stays out of
   `experiments/eval/scenarios_omni*.yaml` (eval_sha pathspec, `run_candidates.py:181–189`). T* there needs
   `--policy-role teacher`.
5. **Student rows:** checked 2026-10-27 — the eval files (`envs/s81.{field_hard,suite,holes}.env`) carry none of
   `STUDENT_RUNNER_KNOBS_REFUSED` (F19's `sel` rows stripped 0); the distill file carries 6, which distill.sh strips.
6. **Layout / knob assert** lives in the runner's save / load (checkpoint payload), not in the harness (eval_sha
   frozen; the harness reads only `omni_student` / `zero_depth` from the checkpoint yaml).
7. **`__file__` on eval rows:** gate_row.sh sets its own PYTHONPATH from its location, and the harness already
   records the student step's module path + sha256 in `run_meta["student"]["module"]` (eval_crab_hex_gait.py:1909–1914);
   `OmniStudentStep.from_runner` also prints both paths (train and eval).
8. **Smoke frame:** save a frame whose `delivered_t_capture` is not NaN (D3 latency 0.05–0.30 s, ring cleared at
   reset) and record per-camera delivered-step fraction and valid-pixel fraction over the 20 iterations.
9. **Budget:** 3.9 GPU-h per 1009 its scales the campaign's 57 ms/step with four 100 × 100 s81 cameras; this rig
   has three plus a ground-only ZED, so it is an upper bound (3b measures it).
10. **Rotated S2:** yaws +70 (+y) / −70 (−y) = the campaign S2 pair rotated 180° about z; test against the
    probe's `cams.json` (copied to `probes/`).
11. **zero_depth** zeros both image inputs (ZED and SEN0581) in train, play, eval and export.
12. **Exporter** follows the layout (two image inputs); `omni_student_export.py` hard-codes `DEPTH_GROUPS` today.
13. A cheaper camera-use probe exists (CPU action sensitivity with images zeroed on recorded obs); not in the plan.
