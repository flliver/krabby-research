# 2026-10-27_s81_student: experiment record

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch `worktree-sen0581-cameras` at
`2a3e3c51`, under `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-27_s81_student/`.

Tagged on origin 2026-12-14: `exp/sen0581-cameras-site-teacher-2026-10-31` (`2a3e3c51`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** worked, for what it tested. The pre-registered "no regression" test against T\* passed (3 of 3
  checkpoints, suite floors PASS); camera use was not detectable (zero-depth control as good, window difference
  −0.007, SE 0.025), and with this teacher that null does not show the cameras are unused (REPORT.md lines 3–6).
- **Question:** after the SEN0581 placement campaign (`../2026-10-26_sen0581_cameras/`), train the omni depth student
  (distilled from T\*, as F19's student) on the new rig and show at test scale that it trains and holds up against
  T\*; with a zero-depth control, report whether it uses the cameras (PLAN.md).
- **What ran:**
  - Rig `M_ZED_S2_E1` (`KRABBY_OMNI_CAMERA_RIG`; all nine camera knobs explicit in `envs/rig.block`), settled by
    Nick 2026-10-27: the v0 ZED 2i front camera kept bitwise (sim +x, depth 58 × 87 + VIO + IMU), the S2 side pair
    rotated 180° to the gap away from the ZED (lenses (−0.146, ±0.55, −0.184) m, yaw ±70, pitch 60) and one SEN0581 at
    E1 on the sim −x end ((−0.381, 0, −0.133) m, yaw 180, pitch 60); 100 × 100 (BINN 1), full D3 / D4 / D7 model,
    far 1.5 m.
  - Student: two-branch encoder (v0 1-channel conv for the ZED, one shared 2-channel stem for the three SEN0581) into
    F19's tail (MLP → GRU 512 → 32-d latent); encoder from scratch, actor from T\*.
  - F19's recipe (`tools/pipeline/distill.sh`): T\* `model_25992`, seed 19, 192 envs, DAgger, 1009 iterations
    (25992 → 27000); env files `envs/s81.{distill,field_hard,suite,holes}.env` (the F19 p3b files plus the rig block).
    Zero-depth control: the same run with `agent.depth_encoder.zero_depth=true`.
  - Code `810aaf90` (rig + student, default off) and `c180facb` (read-out); every eval row ran at code_sha
    `f1a7c68b`, eval_sha `9fe964d7`. Drivers: `scripts/queue_step3.sh` (GPU checks), `scripts/queue_train_eval.sh
    --tstar-es2` (training + 14 eval rows via gate_row.sh, Student-Play), `scripts/readout.py` (read-out).
  - Plant: not stated in the records.
- **Result:**
  - New-rig es1 completion 0.900 / 0.930 / 0.860 (repeat 0.860) at c26800 / c26900 / c27000 vs lines 0.792 / 0.799 /
    0.791; window 0.897 vs line 0.808 (T\* es1 0.880, n = 100 per row). Suite floors at c27000: survival 1.00 fwd /
    side / back / diag, tracking ratio 0.99 / 1.05 / 0.98 / 1.02.
  - Camera use: window rig − zero −0.007 (SE 0.025); per checkpoint −0.020 / +0.030 / −0.030 (−0.020 on the repeat
    launch); zero-depth window 0.903 also passes. depth_actor_loss last 100 its 0.634 (rig) vs 0.637 (zero).
  - holes@1 (report-only): schedule fraction survived 0.423 vs T\* 0.421; falls 88 vs 89.
  - Cost: 12.8 s/it (rig) and 13.1 s/it (zero) = 3.6 / 3.7 GPU-h; GPU peak 11.8 GB of 16.
  - Outputs: numbers in `results/readout.md` / `readout.json`; training runs
    `<worktree>/parkour/logs/rsl_rl/crab_hex_omni_student/2026-10-27_15-37-30_S81ST_rig` and
    `2026-10-27_19-16-05_S81ST_zero` (checkpoints every 100 its); rows, distill logs and frames under
    `/home/nickmagus/krabby/krabby-research/parkour/outputs/s81_student/` (REPORT.md "Artifacts").
- **How we know:** the verdict rule was pre-registered in LOG.md before any step-6 row existed: the field_hard rule
  (window clears AND ≥ 2 of 3 checkpoints clear, line = T\* − max(0.05, 2·SE_diff), paired on env_index) AND the suite
  floors at +1008 (survival ≥ 0.9, tracking ratio ≥ 0.7). `scripts/readout.py` was validated on F19's own `sel` rows
  to ~1e-15. The camera-use read was report-only: every difference is ≤ 0.04, inside 2 SE, and changes sign between
  checkpoints. Step 3a showed v0 unchanged (edited launches bitwise equal to a known F19 replay class).
- **What it means:** the rig and student pipeline work end to end (train, play, eval and export share one layout; a
  train / eval sensor-knob mismatch is refused at load; v0 untouched), and at test scale the new-rig student is as
  good as T\* on field_hard and the suite. Whether the SEN0581 views help cannot be shown with this teacher: T\*'s
  actions barely depend on the terrain under its feet, so the student has almost no camera-driven behaviour to copy.
- **Don't repeat / try instead:**
  - Don't expect a camera benefit from distilling T\*; it needs a terrain-responsive teacher (e.g. a foot-local
    privileged teacher) or a task where perception limits the teacher (REPORT.md "What this means").
  - Don't read differences ≤ 0.04 as effects: the two c27000 launches landed in different process-state classes
    (26 / 21 episodes flip), and distillation run-to-run variance is unmeasured, so between-run contrasts understate
    their uncertainty.
  - Export `PYTHONPATH=<worktree>/parkour/parkour_tasks:<worktree>/parkour` for every Isaac launch from a worktree and
    check the loaded module paths; put rig knobs byte-identical in every env file, since distill.sh and gate_row.sh
    strip parent `KRABBY_*` (PLAN.md §3).
  - 1009 iterations and one seed show "trains and holds up", not an F19-grade selection; the suite was read at es1 /
    0 kg only. Velocity columns 13–14 stayed privileged in sim (ZED VIO on hardware unproven).
- **Source records:** `REPORT.md`, `PLAN.md`, `DESIGN.md`, `AUDIT.md`, `LOG.md`, `CHANGELOG.md` (all under the branch
  path above).
