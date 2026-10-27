# Depth student on the ZED + SEN0581 rig — test training (plan)

> Audit trail: pass 1 (opus) 5 blocking → fixed; pass 2 (opus + fable) 3 blocking (2 the same gate-statistic gap) →
> fixed; cap 2 reached, pass-2 fixes not re-audited (a fix-only check ran instead). Size: 7 steps, ~1,410 words vs
> ~900 reviewed — the growth is the audit's blocking fixes. Left for implementation: `AUDIT.md`.

Follows the SEN0581 placement campaign (`../2026-10-26_sen0581_cameras/REPORT.md`). Goal: train the omni depth student
(distilled from T*, as F19's student) with the new rig and show, at test scale, that it trains and holds up against
T*; with the zero-depth control, report whether it uses the cameras.

## 0. Settled (user, 2026-10-27)

- **ZED 2i restored fully** at its v0 pose: sim +x end (0.37, 0, 0.10), yaw 0, pitch 55, 58 × 87, 2 m, ground-only
  ray cast — bitwise the v0 front camera; depth + VIO (velocity columns 13–14 stay as in v0) + IMU.
- **Sides: SEN0581 at S2, rotated 180° to the gap away from the ZED**: lenses (−0.146, ±0.55, −0.184), yaw +70 on +y /
  −70 on −y (90 − toe 20, mirrored), pitch 60. Measured (CPU probe, step-7 walk frames): feet 99.37 → 99.84 %, worst
  foot 97.35 → 99.70 %, own-tibia 90.0 → 90.7 % (front 92.3 → 85.4, rear 77.8 → 86.6).
- **Back: one SEN0581 at E1** on the sim −x end face, lens (−0.381, 0, −0.133), yaw 180, pitch 60. Alone it sees
  valid ground in 71.6 % of walk frames (pooled E1 80.1 %; fwd 63.0, move_turn 58.3, where it trails).
- Hardware leg labels remain PENDING; the HAL / USD 180° frame question (campaign PLAN §8) is out of scope here.

## 1. Design

- **Rig `M_ZED_S2_E1`** (knob `KRABBY_OMNI_CAMERA_RIG`, default `v0` unchanged): keeps `depth_camera_front` /
  `depth_front` exactly (update period 0.02 s, v0 tripwire on the front camera), removes the v0 left / right / rear,
  adds three phased s81 cameras + `s81_depth_image` groups (`depth_s81_left / _right / _rear`), extrinsic jitter on
  those three only; own tripwire. Sensor: full D3 / D4 / D7 model, far 1.5 m, 100 × 100.
- **Encoder (two branches, shared tail):** the ZED keeps the existing 1-channel 58 × 87 conv; the three SEN0581 share
  one 2-channel (depth, valid) conv sized for their grid; 4 × 32-d features + 89 proprio → the same combination MLP →
  GRU 512 → 32-d latent (tail shape identical to F19). Encoder from scratch, actor from T*, exactly the F19 recipe.
- **Layout from the agent cfg** (`runner.cfg["depth_encoder"]`), dumped into `params/agent.yaml` and asserted on
  load (a same-shape group-order mix-up would otherwise load silently); `zero_depth` zeros both image inputs; the
  exporter follows it (two image inputs, per-input normalisation in `omni_student_io.json`). The eval harness is not
  edited (eval_sha stays 9fe964d7). The v0 path stays bitwise.
- **Training recipe = F19's** (`tools/pipeline/distill.sh`): T* `model_25992`, `F19/envs/p3b.distill.env` + the rig
  knobs, seed 19, 192 envs, DAgger distillation.

## 2. Steps

1. **Rig code** (`omni_camera_s81.py`, `omni_s81_rig.py`; `check_scene_cameras(names=)` default unchanged) + CPU tests:
   poses / axes against the probe's `cams.json` (lens error 0), v0 front untouched, knobs, tripwires.
   → opus · high — geometry and default-off guarantees
2. **Student code** (`depth_backbone.py`, `distillation_with_extractor.py`, `omni_student_step.py`, trainer / play
   call sites, `omni_student_export.py`, agent cfg) + CPU tests: mixed layout end to end, layout assert, zero_depth on
   both inputs, ONNX export round-trip, v0 layout unchanged.
   → opus · high — the encoder the result rests on
   ✓ fable · high — independent review of steps 1–2 (v0 neutrality, encoder wiring, export contract)
3. **GPU checks:**
   - (a) v0 F19 student replay: ≥ 2 clean-baseline and ≥ 2 edited-code launches, interleaved, same day, same env file.
     Pass = every edited launch is bitwise equal (root_pos_w, actions, joint_pos) to one of the baseline classes;
     fail = an edited launch matches neither. Each launch logs the `__file__` check (§3).
   - (b) 20-iteration new-rig distill smoke at 192 envs: s / iteration, peak CUDA memory (16 GB card), one saved
     frame per camera (direct tensor dump, no RecordVideo), no NaNs, `__file__` check. If memory or time does not
     fit: BINN 2 (50 × 50), recorded. Then the eval path on the smoke checkpoint: one gate_row.sh student
     field_hard@1 row with the step-6 env file, and the T* anchor (step 6) — both before any training run.
   → opus · medium — first Isaac run of the new path
4. **Test training:** 1009 iterations on the new rig (saves every 100). ≈ 3.9 GPU-h (step 3b measures it).
   → main
5. **Zero-depth control:** the same run with `agent.depth_encoder.zero_depth=true`. ≈ 3.9 GPU-h.
   → main
6. **Evaluation** (gate_row.sh, Student-Play, new-rig env files), one interleaved serial queue, same day:
   - each student (new-rig, zero-depth): field_hard@1 at +808, +908, +1008; field_hard@2 at +1008; a second
     field_hard@1 launch at +1008 (process-state class). New-rig only: suite@1 at +1008; holes@1 at +1008 on a new
     Student-Play holes scenario (role student; episode count, length and env block as `scenarios_s81p8.yaml`).
   - T* anchor (run in step 3b): field_hard@1 on the new-rig env, compared bitwise with the saved F19 row
     (`T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09`); if equal, the saved es1 / es2 rows are the
     pairing, else T* field_hard@2 is run too. T* holes@1 on the new Student-Play holes scenario.

   Read-out:
   - **No regression (the result):** checkpoint statistic = es1 completion of that checkpoint's first launch, paired
     on env_index with T* es1 (n = 100); it clears when ≥ T* − max(0.05, 2·SE_diff) (`thresholds.paired_completion_se`).
     At +1008 the repeat launch is held to the first launch's line, and if the two launches fall on opposite sides the checkpoint
     counts as a miss. Window statistic = per env_index, the mean completion over the three first launches, paired
     with T* es1, SE = `paired_completion_se` on the per-env_index means (default seed, equal key sets asserted; never 300
     independent episodes), against the same form of line. Pass =
     the window clears AND ≥ 2 of 3 checkpoints clear (F19's own c30000 es1 read 0.74). Report-only: +1008 pooled es1 + es2
     against T* es1 + es2 (the F19 `sel` line). Suite floors at +1008: survival ≥ 0.9, tracking ratio ≥ 0.7 per
     translate category.
   - **Noise:** if the two +1008 launches differ, both classes are reported and no difference ≤ 0.04 is read as an
     effect. Distillation run-to-run variance is unmeasured (C4.5: a same-seed student rerun is not a replay), so
     every between-run contrast understates its uncertainty.
   - **Uses the cameras (report-only):** new-rig vs zero-depth on the window statistic (es1, per env_index, SE as above).
     Detectable difference ≈ 0.07 (2·SE), ≈ 0.10 at 80 % power. A null does NOT show the cameras are unused: T* is
     itself barely scan-responsive and no omni row was perception-limited in the Task-4 diagnostic. A difference
     ≤ 0.04, or one seen in only one process-state class, is not read as camera use. Also reported: depth_actor_loss
     over the last 100 its, depth vs zero (the C4.7 statistic). C4.7 (0.830 vs 0.815) was an S1-distilled pilot pair,
     not F19; F19 has no zero-depth control.
   - **holes@1 (report-only):** paired schedule fraction survived (n_steps / 3675) and distance before fall, mean
     difference with SE; completion shown, no line (T* completes 0.11).

   ≈ 3.5–4.5 GPU-h (≈ 13–14 rows).
   → opus · high — the read-out
7. **Close:** REPORT.md, CHANGELOG, LOG; local commit, no push. → sonnet · medium

## 3. Budget and operations

- GPU ≈ 12–14 h with the control (3a ≈ 1 h, 3b ≈ 0.6 h, training 2 × 3.9 h, evaluation 3.5–4.5 h). Launch
  discipline as the campaign: env set before Kit, one detached serial queue + sentinel watcher, memory-capped,
  `isaac_gate.sh` with CHAIN_LOG set explicitly.
- **Imports:** every Isaac launch (distill.sh, play, the step-3a replays) exports
  `PYTHONPATH=<worktree>/parkour/parkour_tasks:<worktree>/parkour` in the queue script (the venv's editable installs
  point at the main checkout, and distill.sh adds none). Each launch logs
  `scripts.rsl_rl.modules.omni_student_step.__file__` and `parkour_isaaclab.__file__` and fails unless both are under
  the worktree.
- Rig knobs must be in every env file (distill.sh and gate_row.sh strip parent `KRABBY_*`), byte-identical: the queue
  script diffs the `KRABBY_OMNI_CAMERA_RIG` / `KRABBY_OMNI_S81_*` lines of the distill file and every eval file
  before any launch, and the layout dump (§1) carries the parsed knobs, which load asserts against the eval process's.
- Known limits: 1009 iterations shows "trains and holds up", not an F19-grade selection (≈ 17–19 GPU-h by scaling,
  plus 4.5–5 h evals); the suite is read at es1 / 0 kg only (F19 `sel` also used es2 floors, side22_fastfast and the
  90 kg rows); sim velocity columns 13–14 stay privileged-true (ZED VIO on hardware unproven).

## 4. Settled with the plan (user, 2026-10-27)

1. Audit before running, up to 2 passes. 2. The zero-depth control is included (step 5). 3. S2 facing: toe 20 /
pitch 60 (the Isaac-tested pose; mirrored for the rotated mount). 4. SEN0581 input 100 × 100 (BINN 1); 50 × 50 only
if the step-3 smoke shows it does not fit memory or time (decide-record).
