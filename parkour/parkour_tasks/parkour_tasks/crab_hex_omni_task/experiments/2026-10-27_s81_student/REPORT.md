# Depth student on the ZED + SEN0581 rig — test training: REPORT

**Result: the student trains on the new rig and holds up against T\* (pre-registered "no regression": PASS, 3 of 3
checkpoints, suite floors PASS). It shows no measurable use of the cameras: the zero-depth control is as good
(window difference −0.007, SE 0.025). With this teacher that null was expected-possible and does not show the cameras
are unused.**

Plan: `PLAN.md` (audited, `AUDIT.md`); design: `DESIGN.md`; execution record: `LOG.md`; numbers: `results/readout.md`
/ `readout.json` (from `scripts/readout.py`, validated on F19's own `sel` rows to ~1e-15). Code `810aaf90` (rig +
student, default off) and `c180facb` (read-out); every eval row ran at code_sha f1a7c68b, eval_sha 9fe964d7 (harness
unchanged). Nothing pushed.

## What was trained

- **Rig `M_ZED_S2_E1`** (`KRABBY_OMNI_CAMERA_RIG`): the v0 ZED 2i front camera kept bitwise (sim +x, depth 58 × 87 +
  VIO + IMU), plus three SEN0581 (100 × 100, 70 × 60°, full D3 timing / D4 corruption / D7 extrinsic-jitter model,
  far 1.5 m): the S2 belly-edge side pair rotated 180° to the gap away from the ZED (−0.146, ±0.55, −0.184 m, yaw ±70,
  pitch 60) and one at E1 on the sim −x end (−0.381, 0, −0.133 m, yaw 180, pitch 60).
- **Student**: a two-branch encoder — the v0 1-channel conv for the ZED, one shared 2-channel (depth, valid) stem for
  the three SEN0581 — into F19's tail (combination MLP → GRU 512 → 32-d latent). Encoder from scratch, actor from T\*;
  F19's recipe (T\* `model_25992`, seed 19, 192 envs, DAgger), 1009 iterations (25992 → 27000).
- **Zero-depth control**: the same run with both image inputs zeroed.

## Checks before training (PLAN step 3)

| check | result |
|---|---|
| v0 path unchanged (F19 student replay, 2 clean-baseline + 2 edited launches) | PASS — both edited launches bitwise equal to the saved F19 row (class A); baselines class B |
| cameras deliver (Isaac, 16 envs × 300 steps) | delivered 96.6–97.0 % of steps, valid pixels 84 / 84 / 76 % (left / right / rear) |
| 20-iteration smoke at 192 envs | no NaN; GPU peak 11.8 GB of 16; 12.9 s/it → kept 100 × 100 |
| eval path on the smoke checkpoint | ran; the load-time layout / camera-knob check passed |
| T\* on the new-rig env vs the saved F19 row | equal except one float32 contact-force element (|d| 3e-5) → T\* re-run on the new env for the pairing |

Training: 12.8 s/it (rig) and 13.1 s/it (zero) = 3.6 / 3.7 GPU-h; depth_actor_loss last-100 mean 0.634 (rig), 0.637
(zero); F19's own student at the same offsets 0.631.

## Result (PLAN step 6, pre-registered rule)

Line = T\* − max(0.05, 2·SE_diff), paired on env_index with T\* es1 = 0.880 (n = 100 per row).

| new rig | es1 completion | SE_diff | line | |
|---|---|---|---|---|
| +808 (c26800) | 0.900 | 0.044 | 0.792 | clear |
| +908 (c26900) | 0.930 | 0.041 | 0.799 | clear |
| +1008 (c27000), first / repeat launch | 0.860 / 0.860 | 0.045 | 0.791 | clear (both) |
| window (per-env_index mean of the three) | **0.897** | 0.036 | 0.808 | **clear** |
| report-only: +1008 pooled es1 + es2 vs T\* 0.870 | 0.850 | 0.033 | 0.804 | clear |

Suite floors at +1008 (es1): survival 1.00 in fwd / side / back / diag (floor 0.9); tracking ratio 0.99 / 1.05 / 0.98
/ 1.02 (floor 0.7) — PASS. Verdict: **no regression PASS** (field_hard rule PASS AND suite floors PASS).

For context only (different build, rig and run): F19's v0 student read 0.84 / 0.90 / 0.90 at c27000 / c28000 /
c29000 es1; the new-rig student's window (0.897) is in the same range.

### Uses the cameras? (report-only)

| read | new rig | zero depth | rig − zero | SE |
|---|---|---|---|---|
| +808 | 0.900 | 0.920 | −0.020 | 0.042 |
| +908 | 0.930 | 0.900 | +0.030 | 0.038 |
| +1008 (first / repeat launch pairs) | 0.860 | 0.890 | −0.030 / −0.020 | 0.045 |
| **window** | 0.897 | 0.903 | **−0.007** | 0.025 |
| depth_actor_loss, last 100 its | 0.634 | 0.637 | −0.003 | |

No effect: every difference is ≤ 0.04 and inside 2 SE, and the sign changes between checkpoints. The zero-depth
student also passes the no-regression rule (window 0.903). By the plan's own rules this null does **not** show the
cameras are unused: the teacher T\* barely responds to terrain perception (campaign PLAN §7: a 10 cm bump moves its
actions by 0.002–0.010) and no omni row was perception-limited in the Task-4 diagnostic, so a student distilled from
T\* has almost no camera-driven behaviour to learn. The test detects ≈ 0.05 (2 SE, window); distillation run-to-run
variance is unmeasured, so this contrast understates its uncertainty.

### holes@1 (report-only, Student-Play, new rig c27000 vs T\*, paired n = 100)

Schedule fraction survived 0.423 vs 0.421 (+0.001, SE 0.012); distance before fall 4.86 vs 4.86 m; completion 0.12 vs
0.11; falls 88 vs 89. The student matches T\* here too — T\* itself fails this row (0.11), so it says nothing about
foot-scale perception.

### Noise

The two +1008 launches landed in different process-state classes for both students (26 / 21 episodes flip) with the
same completion (0.860 / 0.860 rig, 0.890 / 0.880 zero); no verdict depends on which launch is read.

## What this means

1. **The rig and the student pipeline work end to end** on the new cameras — train, play, eval and export share one
   layout, a train/eval sensor-knob mismatch is refused at load, and v0 is untouched. 100 × 100 fits (11.8 GB) at
   1.8× F19's per-iteration cost.
2. **At test scale the new-rig student is as good as T\*** on field_hard and the suite — the same "trains and holds
   up" result F19 had with v0 cameras.
3. **Whether the SEN0581 views help cannot be shown with this teacher.** The student copies T\*, and T\*'s behaviour
   barely depends on what is under its feet. Showing a camera benefit needs a terrain-responsive teacher (e.g. the
   campaign's foot-local teacher follow-up) or a task where perception limits the teacher.

## Limits

1009 iterations ("trains and holds up", not an F19-grade selection); one seed; suite at es1 / 0 kg only (F19 `sel`
also used es2 floors, side22_fastfast and the 90 kg rows); sim velocity columns 13–14 privileged (ZED VIO on hardware
unproven); SEN0581 sensor model from the datasheet and the campaign's GUESS ranges (bench program pending); hardware
leg labels still PENDING.

## Artifacts

Training runs `<worktree>/parkour/logs/rsl_rl/crab_hex_omni_student/2026-10-27_15-37-30_S81ST_rig` and
`2026-10-27_19-16-05_S81ST_zero` (checkpoints every 100 its); rows, distill logs and frames under
`/home/nickmagus/krabby/krabby-research/parkour/outputs/s81_student/`.
