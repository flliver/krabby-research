# Phase C: the learned terrain-reconstruction probe (PLAN steps 11–12)

The code is built and shaken down. The pilot (holes) was collected and trained; every pilot net collapsed to the flat
prior, and the trainer was fixed on the pilot's train / validation episodes (see **Trainer fix (2026-10-27)**). The full
training has not been run.

## Files

| file | what |
|---|---|
| `recon_lib.py` | Pure torch / numpy. Camera lists, ring geometry, the uint8 image contract, student proprio, the net, splits, the STOP-C rule. |
| `s81_recon_collect.py` | Kit entry. A wrapper of `probe_isaac/s81_probe8.py`, which is imported and never edited: it subclasses `Probe` and rebinds `parse` / `Probe` before calling `s81_probe8.main()`. |
| `run_recon.sh` | The row launcher. It copies `probe_isaac/run_rows.sh`'s row spec, env discipline and file judging. Every Isaac launch goes through `scripts/isaac_gate.sh`. |
| `s81_recon_train.py` | Plain-torch trainer: rig nets, `ZERO`, the optional `SHUF` control, the resolution arm. |
| `s81_recon_read.py` | STOP-C read-out: writes `<out>/recon_read.json` and `<out>/summary.md`. |
| `manifests/scenarios_recon.yaml` | `recon_shake__omni` only: the hole field on a 575-step schedule, used by the shakedown. |
| `cameras/*.json` | Camera lists: the shakedown list (`R_S3_E1` + `C0`) and `finalists_TEMPLATE.json`. |
| `tests/test_recon_lib.py` | CPU pins (38 checks). |
| `tests/synth_smoke.py` | Trainer + reader on a planted synthetic dataset; must recover the plant. |

## Design decisions

- **Pose source.** By default (`pose_source: step8_set`) a rig name resolves through `probe_lib.build_rigs` on
  `probe_cpu/results/step8_camera_set.json`, so a finalist named from the step-8 tables (`R_<S>_<E>` nominal,
  `R*_<S>_<E>` CPU top-1 angles, `C0`) gets the exact pose step 8 measured.
  - Nominal names are cross-checked against `omni_camera_s81.rig_cameras`. They agree to 0 mm / 0° for `R_S3_E1` and
    `C0`.
  - `registry` and `explicit` pose sources also exist.
  - A camera shared by two rigs is attached once. The run is paired: one rollout, and every rig sees the same states.
- **Sensor.**
  - D4 is on, with per-episode draws (Probe's own private generators).
  - D7 extrinsic jitter is on: per wave and env, ±5 mm and ±2° per body axis, composed onto the nominal offset the
    same way `s81_extrinsic_jitter` does, from a private generator.
  - **D3 timing is omitted.** Each sample's images are cast at that step's state.
  - Far gate 1.5 m only (checklist 5).
  - The rollout stays RNG-neutral. The shakedown checked this: shake vs a camera-free rerun is bitwise equal.
- **50 × 50 image.** `omni_s81_math.bin2x2_masked` runs on the raw cast (a mean over the return pixels, with the
  incidence binned alongside), then the D4 stack runs at 50 × 50. This is the rig term's own BINN 2 path. Binning
  after D4 would average invalid sentinels and per-pixel noise, which the firmware's binning never sees
  (checklist 11).
- **Stored per sample** (uncompressed `part_w<wave>_<k>.npz`; per-wave draws in `draws_w<wave>.npz`).
  - Per camera:
    - `img100`: 100 × 100 uint8 (0 = invalid, `1 + round(254·depth_norm)` = valid);
    - `img50`: 50 × 50 uint8, same packing.
  - `prop`: 87 columns. This is `obs[:, :89]` with the tile flags 11–12 forced to the student's field pair (1, 0),
    since the true flags leak flat vs field. The privileged velocity columns 13–14 are removed.
  - `scan`: `obs[:, 89:197]`, the teacher's 108 cells, as the teacher sees them.
  - `ring`: 12 × 113 heights, float16.
  - `idx`, `cmd`, `joint_pos`, root pose, `zref`, `tz_feet`, extrinsic draws.
  - Labels (episode, category, stance bin, valid step) come at load time from `probe_isaac/p8_data.join`, which also
    checks `joint_pos` alignment bitwise.
- **Ground truth.**
  - The primary target is 12 patches of 113 points each: a 0.05 m grid inside a 0.30 m disk, body-yaw aligned.
  - The patches sit around the 6 realised footpads and the 6 fixed next-foothold anchors. Each anchor is
    `NOMINAL_STANCE_B[leg] + 0.15 m · u_cmd_b`, with `u_cmd_b` = 0 below 0.03 m/s. `NOMINAL_STANCE_B` is the T*
    field_hard mean body-frame foot xy.
  - Heights come from world-down casts on the ground mesh (target 0). They are relative to `zref`, the median
    terrain height under the 6 footpads.
  - The trainer checks `zref` against the harness's own `terrain_z` median on every row. It agreed to 7e-7 m on all
    shakedown rows, including the pits.
  - The secondary target is the scan, trained as an auxiliary output at weight 0.5.
- **Net.** It follows the student's `RecurrentMultiDepthBackbone`: a shared conv per camera, then
  `combination_mlp(32·4 + 87 → 128 → 32)`, then the head `32 → 256 → 1356 + 108`. It is trained from scratch.
  - Changes from the student:
    - 2 input channels instead of 1;
    - a fixed 21 × 21 adaptive pool before the conv's Linear, so 100 and 50 px use the same 4,053,528 parameters;
    - no GRU (single frames);
    - since the trainer fix: a centred input and a parameter-free LayerNorm on each camera's 32-d feature (no new
      parameters).
  - The pool is two fixed matmuls, because CUDA's adaptive-pool backward is non-deterministic.
  - Determinism: fixed seeds, `use_deterministic_algorithms(True)`, no TF32. A rerun was bitwise equal on CPU and on
    GPU (weights and test metrics). After the trainer fix, a GPU rerun was again bitwise equal (weights and `val.npz`).
- **Splits.** By episode, as a sha1 of `(row, episode)`: test 30 %, then validation 15 % of the rest (checkpoint
  selection: the best-validation epoch of 40), then train. The split is the same for every rig, seed and arm.
- **STOP-C rule** (`recon_lib.compare`).
  - Seeds pool per episode: `m_X(e)` is the mean over X's seeds, and `d(e) = m_Y(e) − m_X(e)`.
  - The decision statistic is the row-balanced mean (each row weighs equally). The CI is a 95 % bootstrap that
    resamples episodes within each row.
  - Seed spread = `|A_s1 − A_s2|`, where A is the same statistic for one seed.
  - X beats Y iff `ci_lo > 0` and `ci_lo > max(spread_X, spread_Y)`. This uses the conservative CI bound, not the
    point estimate.
  - A rig is useful iff it beats `ZERO@100` on the pooled statistic. If none is useful, the probe is uninformative.
  - Per-row verdicts and secondary targets (feet only, anchors only, hazard cells only) are reported but do not
    decide. Hazard cells are cells more than 5 cm off `zref`, about 2 % of hole-row cells.
- **Optional `SHUF` control** (`--shuffle-seeds 1,2`, off by default). The first rig's images go through the same
  net, but each sample reads another sample's images.
  - Why it exists: in the synthetic smoke, a pure-noise rig beat `ZERO` per row and on hazard cells. The CI was tight
    and the 2-seed spread small, so a systematic optimisation difference between "images in" and "zeros in" can pass
    the rule.
  - `SHUF` matches the input statistics. The reader reports rig vs `SHUF` separately, as `useful_vs_shuffled`.
- **Pilot.** `run_recon.sh --pilot` collects the holes row only. `s81_recon_train.py --pilot` trains the first rig
  plus `ZERO`, 2 seeds each, on holes only.
  - Collect the pilot with the **full** finalist camera list under the final tag. The full run then skips the done
    holes row and reuses its data.

## Shakedown (2026-10-27, RTX 5080, through isaac_gate.sh; `runs/shake/`, `results/shake/`)

**Rows.** All judged complete. One rig (`R_S3_E1`) plus `C0`: 8 cameras.

| row | what | envs | cadence | samples | gate wall |
|---|---|---|---|---|---|
| shake | `recon_shake__omni` (hole field, 575 steps) | 8 | 20 | 216 | 42 s |
| shake_stand | `hraise__omni` through the stand-height launcher; stand net engaged / completed 4 / 4 | 2 | 25 | 378 | 184 s |
| shake_off | shake, camera-free | 8 | — | — | — |
| holes8 | `holes__omni`, 8 episodes, full schedule | 8 | 10 | 1176 | 169 s |

- **Rollout neutrality.** shake vs shake_off is **bitwise equal** (`results/shake/rollout_neutrality_shake.json`).
- **Data checks.**
  - Join alignment had 0 mismatches.
  - Policy obs width 1149; prop 87, scan 108, ring 113 × 12.
  - No NaN in the rings.
  - `zref` vs the harness `terrain_z` median: max error 7e-7 m.
  - holes8 reaches the pits: ring heights go down to −0.396 m, and 2.3 % of ring cells are more than 5 cm deep.
    shake never reaches them: it stays inside the 1.7 m spawn pad, with |h| ≤ 3.5 cm.
  - Valid-pixel share at 100 px: S3 sides about 0.79, E1 ends 0.69–0.77, C0 sides about 0.53, C0 ends 0.37–0.43.
- **Bytes per sample.** 103.6 KB at 8 cameras, which is 3.55 KB + 12.5 KB per camera (10 KB for 100 px, 2.5 KB for
  50 px).
- **Collection cost per sampled step.**
  - 21.8 ms at 8 envs: cast 13.9 ms, ground truth 0.9 ms, images 6.6 ms.
  - holes8 fit: 21.4 ms fixed + 1.62 ms per env.
  - That is about 1 ms per policy step at cadence 20.
- **Training throughput** (fp32, deterministic, batch 256).

  | arm | GPU (samples/s) | CPU, 8 threads (samples/s) |
  |---|---|---|
  | 100 px rig net | ≈ 3.9 k | ≈ 165–220 |
  | 50 px rig net | ≈ 15.3 k | ≈ 600–900 |
  | `ZERO` | ≈ 130 k | — |

- **Pipeline smoke.** CPU training of all 8 nets, then the reader, ran on the shake rows. The nets were trained only
  4 epochs on 1.7 k samples, so the verdict is "UNINFORMATIVE". That is expected: they did not beat the flat prior.

## Projections

Assumptions:
- 3 finalists + C0, at most 16 distinct cameras: 203.6 KB per sample;
- cadence 20 everywhere except holes at 10; stride as in step 8;
- sample counts from the saved T* / stand rows and the step-8 hole stamp.

| | samples | disk | GPU time |
|---|---|---|---|
| Pilot (holes only) | about 15.2 k (100 episodes; T* falls in 89) | about 3.1 GB | collection about 6–9 min (step-8 hole row with 40 cameras at cadence 5: 508 s); training about 4 min (2 rig nets + 2 `ZERO`) |
| Full Phase C | suite 18.6 k + field_hard 17.1 k + holes 15.2 k + hwalkstop 18.6 k + hraise 11.9 k ≈ 81 k | about 16.6 GB (about 30 GB at cadence 10 everywhere) | collection about 0.7 GPU-h (harness base about 29 min + 5 Kit starts + sampling ≤ 8 min; upper bound = step-8's 69 min with 40 cameras); training ≤ 1.1 GPU-h at the 30-epoch cap |

Full-run training detail:
- about 48 k train samples per net;
- a 100 px net takes about 13 s per epoch, so ≤ 7 min per net;
- 8 rig nets + 2 `ZERO` + 2 res-arm nets (+ 2 optional `SHUF` ≤ 14 min);
- a third seed would add about 50 %.

The PLAN budget was 2–3 GPU-h for data and 3–4 GPU-h for training.

## Commands (for the orchestrator)

Run everything from `probe_recon/`, with `PY=/home/nickmagus/krabby/isaac_venv/bin/python`. Training is allowed only
while no Isaac process runs.

```bash
# 0. camera list: cp cameras/finalists_TEMPLATE.json cameras/phaseC.json and fill in the step-10 finalists + C0
# 1. pilot collection (holes only)
bash run_recon.sh --tag phaseC --cameras-json cameras/phaseC.json --pilot --cad holes=10
# 2. pilot training + read
CUDA_VISIBLE_DEVICES=0 $PY -B s81_recon_train.py --data runs/phaseC --out train/pilot --rigs <finalist 1> --pilot
CUDA_VISIBLE_DEVICES="" $PY -B s81_recon_read.py --train train/pilot --out results/pilot
# 3. full collection (the holes row is reused)
bash run_recon.sh --tag phaseC --cameras-json cameras/phaseC.json --cad holes=10
# 4. full training (fixed procedure = the defaults; SHUF on), read, then the resolution arm on the best rig.
#    Run with the GPU free: one rig's 100 px images (~3.3 GB at 81 k samples) sit on the device, so the
#    --gpu-mem-frac 0.25 cap used during the pilot fix does not fit.
CUDA_VISIBLE_DEVICES=0 $PY -B s81_recon_train.py --data runs/phaseC --out train/phaseC \
    --rigs R_S2_E1,R_S3_E1,R_S4_E1,C0 --shuffle-seeds 1,2 --res-seeds ""
CUDA_VISIBLE_DEVICES="" $PY -B s81_recon_read.py --train train/phaseC --out results
CUDA_VISIBLE_DEVICES=0 $PY -B s81_recon_train.py --data runs/phaseC --out train/phaseC --rigs <best> --seeds "" \
    --zero-seeds "" --res-rig <best>
CUDA_VISIBLE_DEVICES="" $PY -B s81_recon_read.py --train train/phaseC --out results
```

## Trainer fix (2026-10-27, LOG amendment step 1)

Everything here used the pilot's (holes) TRAIN (66 episodes, 9,853 samples) and VALIDATION (9 episodes, 1,252 samples)
episodes only. No test-split metric was computed: the development runs used `--skip-test`, which writes `val.npz`
(same per-sample layout as `test.npz`) and never evaluates the test split.

**Diagnosis.**
- *Target.* The val cells are bimodal. 67.5 % have |h| < 1 cm and 25.9 % have 1–2 cm (ripple). Only 3.8 % have
  |h| > 5 cm, almost all of them pits at about −34 cm, but those carry 62.5 % of the flat prior's MAE. Val flat-prior
  ring MAE: 1.946 cm (sample mean), 1.921 cm (episode mean). The per-cell median prior is the same (1.945); the
  per-cell mean prior is worse (2.229). Almost all the variance is per sample: 31.27 of 31.54 cm², with 0.28 cm²
  constant per cell. Under an L1-like loss the optimum for each cell is 0 unless P(pit | input) > 0.5, so the flat
  prior is a deep basin.
- *Inputs.* The images are fed and unpacked correctly, and they differ across samples. Valid share is 0.70–0.86 on
  the finalists and 0.35–0.54 on C0. The mean |code difference| between random sample pairs is 43. Simple image
  summaries correlate with the per-sample hazard share (|r| up to 0.49). A ridge regression on 10 × 10-pooled
  pixels plus proprio reaches val hazard MAE 18.4–22.9 cm, against 27.6 for proprio alone and 31.9 for flat. The
  terrain information is in the images.
- *Optimisation.*
  - At init, each camera's 32-d feature varies across samples with sd ≈ 0.01, while the standardised proprio has
    sd ≈ 1. The image pathway enters the combination MLP about 100× weaker than proprio.
  - The raw (depth, valid) input is all-positive (mean depth about 0.68, valid share about 0.8).
  - The pilot loss was smooth-L1 with beta 2 cm, which is L1 on every pit cell, and the run early-stopped with
    patience 4 at epoch 8.
  - Neither the image net nor ZERO could overfit 512 training samples in 150 epochs (300 steps): train ring MAE only
    fell to 1.59 and 1.65.
  - With early stopping removed, the pilot procedure's image net leaves the prior after about 10 epochs and reaches
    val 1.791 cm / hazard 23.7 cm at epoch 58 (ZERO: 1.882 / 29.3). The pilot failure was mostly the early stop at
    epoch 8, plus a slow, prior-bound loss.

**Variants tried** (R_S2_E1 seed 1, 40 epochs, val ring / hazard MAE in cm, sample means; ZERO under the same
procedure in brackets):

| variant | image net | ZERO |
|---|---|---|
| pilot procedure, 60 epochs, no early stop | 1.791 / 23.7 | 1.882 / 29.3 |
| + feature BatchNorm | 1.814 / 26.6 | breaks in eval (running variance of a constant feature) |
| + stem BatchNorm | 1.838 / 25.9 | not usable (same reason) |
| centred input + feature LayerNorm | 1.840 / 26.6 | — |
| + one-cycle LR 2e-3 | 1.798 / 26.0 | 1.874 / 28.3 |
| + MSE loss | 1.845 / 19.9 | 2.158 / 26.8 |
| + smooth-L1 beta 10 cm | 1.774 / 20.6 | 1.968 / 27.7 |
| beta 10 cm, raw input, no norm | 1.785 / 20.5 | 1.967 / 27.2 |
| beta 10 cm + AdamW wd 0.05 | 1.786 / 20.9 | 1.967 / 27.7 |
| **beta 10 cm + one-cycle 2e-3 + centred + LN (adopted)** | **1.712 / 20.1** | 1.949 / 27.5 |

**Adopted procedure** (the trainer's new defaults):
- `--loss-beta 1.0`: smooth-L1 beta 10 cm.
- `--lr 2e-3 --lr-sched onecycle`: cosine one-cycle, 10 % warm-up.
- `--max-epochs 40 --min-epochs 40`: no early stopping; the best-validation checkpoint is kept.
- `--input-norm centred`: valid depth to [−1, 1], invalid to 0, valid channel to ±1.
- `--feat-norm ln`: parameter-free LayerNorm per camera feature.
- `--micro-batch 64`: exact gradient accumulation.

Architecture, parameter count (4,053,528, equal at 100 and 50 px), from-scratch training, splits, seeds, and the
ZERO / SHUF construction are unchanged. ZERO's constant feature goes through the same LayerNorm.

The pre-fix procedure is
`--loss-beta 0.2 --lr 5e-4 --lr-sched none --max-epochs 30 --min-epochs 0 --input-norm none --feat-norm none
--micro-batch 0`. It reproduces the pilot's epoch 0 (loss 0.2217, val 1.97 cm).

**Acceptance on pilot validation** (`train/fix_val/`, holes only, `--skip-test`, 2 seeds per arm). Columns are
episode-mean val ring / hazard MAE in cm. The rule column is `recon_lib.compare` applied to the 9 validation
episodes.

| net | s1 | s2 | vs ZERO, ring D [CI95] → verdict | vs ZERO, hazard D [CI95] → verdict |
|---|---|---|---|---|
| R_S2_E1 | 1.673 / 19.8 | 1.728 / 19.5 | +0.227 [+0.119, +0.332] → X | +7.34 [+6.23, +8.57] → X |
| R_S3_E1 | 1.711 / 17.8 | 1.736 / 18.9 | +0.204 [+0.090, +0.327] → X | +8.59 [+7.27, +9.91] → X |
| R_S4_E1 | 1.713 / 17.8 | 1.752 / 18.7 | +0.195 [+0.086, +0.312] → X | +8.71 [+7.30, +9.96] → X |
| C0 | 1.711 / 18.7 | 1.734 / 18.6 | +0.205 [+0.082, +0.326] → X | +8.31 [+6.58, +9.91] → X |
| ZERO | 1.924 / 27.2 | 1.932 / 26.7 | — | — |
| SHUF | 1.959 / 27.4 | 1.946 / 27.6 | −0.025 → none | −0.55 → none |
| flat prior | 1.921 | | | |

- Every rig also beats SHUF on both metrics.
- The rigs do not separate from each other on 9 validation episodes.
- Caveats:
  - The procedure was chosen on these same 9 validation episodes, with about 10 variants on seed 1 of R_S2_E1, so
    some selection optimism is possible. Seed 2 and the other three rigs were never used to choose anything.
  - Under the adopted loss, ZERO is about 0.05 cm worse on ring MAE than ZERO under the pilot loss (1.93 vs best
    1.874–1.882), and slightly worse than the flat prior. Part of the rig-vs-ZERO ring gap is this handicap. Every rig
    still beats the best ZERO from any procedure tried, on ring (1.67–1.75 vs 1.874) and on hazard (17.8–20.0 vs 26.3).
  - Training is well below validation: train ring MAE is about 1.2 cm against 1.7 cm on validation. The pilot has 66
    training episodes; the full run has about 5× the data.
  - The 50 px resolution arm was not exercised under the new procedure.

**Cost.**
- Measured (100 px, micro-batch 64, GPU shared with the running Isaac collection, `--gpu-mem-frac 0.25`): about
  3.0 k samples/s. That is 3.3 s per pilot epoch, about 140 s per net.
- Full run, about 81 k samples, so about 48 k train and 8.5 k validation: about 13–17 s per epoch, so 9–11 min per
  100 px net.
- 8 rig nets + 2 SHUF + 2 ZERO (under 1 min each) ≈ **1.6–2.0 GPU-h**.
- The resolution arm adds 2 × 50 px nets, about 4× faster each (≈ 0.1 GPU-h).

## Caveats

- **Proprio carries some terrain information.** It includes the last action, and on T* rows that action is
  terrain-aware (T* sees the privileged scan). Every net gets it equally: the zero-depth net measures it, and
  "useful" means beyond it. §7 puts that action sensitivity at 0.002–0.010 for a 10 cm bump.
- **The hole row is short** (checklist 12, from the step-8 hole stamp). T* falls in 89 / 100 episodes; the median
  episode lasts 37 % of the planned 3,675 steps, and it first reaches a pit at about step 950. Samples stop at the
  first fall.
- **Ground-truth cells are mostly flat.** Even on the hole row, only about 2 % of cells are more than 5 cm deep, so
  the all-cell MAE is dominated by flat ground. `hazard_mae` is reported for that reason. The decision metric stays
  the planned foot-ring MAE.
- **Two seeds give a weak spread estimate**, and the spread does not capture systematic differences between arms
  (see `SHUF`).
- **Not verified:**
  - the full-length rows (suite, field_hard, hwalkstop) with this collector;
  - 16 cameras at 100 envs. The cost scaling is extrapolated from 8 cameras at ≤ 8 envs.
