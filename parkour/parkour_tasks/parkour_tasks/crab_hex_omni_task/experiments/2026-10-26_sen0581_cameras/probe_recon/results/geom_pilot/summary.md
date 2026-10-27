# SEN0581 Phase C: non-learned geometric baseline (secondary analysis, LOG.md amendment)

Data `runs/phaseC`, rows holes, image 100 px, splits train, val; written 2026-10-27T10:38:52.171012+00:00.

Per-episode MAE (cm), same definitions as `s81_recon_read.py`; pooled = row-balanced. Coverage = share of the 1356 ring cells with >= 1 point (%). PRIMARY variant = median of point heights per cell, reference = median FK footpad sole, n_min 1, no dead band (declared before any number). Cells without points predict 0.

## train split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 3.28 | 3.26 | 3.30 | 19.03 | 82.4 | 66 | -1.44 [-1.65, -1.23] | 12.51 [11.19, 13.87] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 3.32 | 3.29 | 3.34 | 20.01 | 83.6 | 66 | -1.47 [-1.67, -1.28] | 11.53 [10.23, 12.87] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 3.16 | 3.14 | 3.19 | 19.42 | 81.2 | 66 | -1.32 [-1.51, -1.13] | 12.12 [10.79, 13.47] |
| C0 | primary: median/median6/n1/tau0.0 | 2.97 | 2.90 | 3.05 | 26.18 | 58.3 | 66 | -1.13 [-1.25, -1.02] | 5.36 [4.57, 6.16] |
| flat prior | predict 0 | 1.84 | 1.80 | 1.88 | 31.54 | - | 66 | | |

## val split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 2.98 | 2.99 | 2.98 | 16.44 | 82.4 | 9 | -1.06 [-1.36, -0.78] | 15.49 [12.79, 18.11] |
| R_S2_E1 | train_best_tau0: median/low3/n3/tau0.0 | 2.38 | 2.41 | 2.36 | 20.16 | 82.4 | 9 | -0.46 [-0.75, -0.23] | 11.77 [9.33, 14.28] |
| R_S2_E1 | train_best: max/median6/n3/tau0.05 | 1.72 | 1.67 | 1.77 | 20.83 | 82.4 | 9 | 0.20 [0.06, 0.35] | 11.10 [9.06, 13.23] |
| R_S2_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.59 | 4.62 | 4.56 | 15.88 | 82.4 | 9 | -2.67 [-3.26, -2.14] | 16.05 [13.35, 18.56] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 3.00 | 3.00 | 3.01 | 17.55 | 83.6 | 9 | -1.08 [-1.30, -0.88] | 14.38 [11.79, 17.07] |
| R_S3_E1 | train_best_tau0: median/low3/n3/tau0.0 | 2.41 | 2.45 | 2.36 | 21.34 | 83.6 | 9 | -0.49 [-0.78, -0.24] | 10.60 [7.98, 13.44] |
| R_S3_E1 | train_best: median/low3/n3/tau0.05 | 2.06 | 2.10 | 2.02 | 21.39 | 83.6 | 9 | -0.14 [-0.46, 0.12] | 10.55 [7.94, 13.39] |
| R_S3_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.78 | 4.79 | 4.77 | 16.91 | 83.6 | 9 | -2.86 [-3.27, -2.41] | 15.02 [12.36, 17.77] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 3.02 | 3.01 | 3.03 | 16.88 | 81.5 | 9 | -1.10 [-1.43, -0.82] | 15.05 [12.71, 17.33] |
| R_S4_E1 | train_best_tau0: mean/low3/n3/tau0.0 | 2.26 | 2.30 | 2.22 | 20.72 | 81.5 | 9 | -0.34 [-0.67, -0.04] | 11.21 [8.88, 13.85] |
| R_S4_E1 | train_best: max/median6/n3/tau0.05 | 1.58 | 1.53 | 1.63 | 21.34 | 81.5 | 9 | 0.34 [0.21, 0.47] | 10.59 [8.74, 12.39] |
| R_S4_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.74 | 4.75 | 4.73 | 16.43 | 81.5 | 9 | -2.82 [-3.18, -2.48] | 15.50 [12.91, 18.02] |
| C0 | primary: median/median6/n1/tau0.0 | 3.05 | 2.96 | 3.14 | 27.16 | 57.6 | 9 | -1.13 [-1.41, -0.87] | 4.77 [3.60, 6.18] |
| C0 | train_best_tau0: median/low3/n3/tau0.0 | 2.39 | 2.31 | 2.48 | 29.79 | 57.6 | 9 | -0.47 [-0.62, -0.32] | 2.14 [1.50, 2.86] |
| C0 | train_best: median/low3/n3/tau0.05 | 2.11 | 2.02 | 2.19 | 29.84 | 57.6 | 9 | -0.19 [-0.34, -0.05] | 2.09 [1.45, 2.82] |
| C0 | train_best_hazard: min/median6/n1/tau0.0 | 4.26 | 4.15 | 4.37 | 26.36 | 57.6 | 9 | -2.34 [-2.68, -2.00] | 5.57 [4.43, 6.93] |
| flat prior | predict 0 | 1.92 | 1.86 | 1.99 | 31.93 | - | 9 | | |

D = MAE(flat) - MAE(geometric), > 0 = geometric better; paired per-episode bootstrap (one net, no seed spread: NOT the pre-registered two-seed rule). train_best* variants are selected on TRAIN and shown on validation only.

## Validation of the unprojection (oracle reference = true zref - root z; scoring only)

Flat cells = covered cells with |gt| < 1 cm; flat frames = samples with max |gt| < 3 cm (no pit in any ring). cm.

| rig | split | median err all covered | flat cells: median err / median abs / p90 abs | median abs err flat frames | p90 abs flat frames | hazard cells covered / total | hazard median abs err | hazard corr | ring MAE w/ oracle ref | + oracle D7 ext | flat-frame abs err oracle ext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | train | -0.20 | -0.21 / 1.06 / 2.66 | 1.05 | 2.64 | 351925 / 466985 | 1.56 | 0.847 | 1.70 | 1.23 | 0.60 |
| R_S2_E1 | val | -0.04 | -0.04 / 1.11 / 2.80 | 1.10 | 2.71 | 49731 / 64977 | 1.69 | 0.554 | 1.68 | 1.23 | 0.60 |
| R_S3_E1 | train | 0.02 | 0.02 / 1.10 / 2.80 | 1.08 | 2.76 | 350302 / 466985 | 1.65 | 0.805 | 1.86 | 1.40 | 0.67 |
| R_S3_E1 | val | 0.19 | 0.18 / 1.06 / 2.57 | 1.05 | 2.49 | 50197 / 64977 | 1.99 | 0.451 | 1.78 | 1.35 | 0.56 |
| R_S4_E1 | train | -0.11 | -0.11 / 1.09 / 2.68 | 1.08 | 2.66 | 349392 / 466985 | 1.41 | 0.844 | 1.63 | 1.21 | 0.64 |
| R_S4_E1 | val | -0.33 | -0.32 / 0.94 / 2.36 | 0.94 | 2.37 | 50045 / 64977 | 1.93 | 0.536 | 1.51 | 1.15 | 0.61 |
| C0 | train | 0.04 | 0.05 / 1.13 / 2.90 | 1.11 | 2.85 | 214926 / 466985 | 2.17 | 0.733 | 2.01 | 1.76 | 0.81 |
| C0 | val | -0.21 | -0.24 / 1.09 / 2.86 | 1.08 | 2.82 | 24480 / 64977 | 2.55 | 0.394 | 2.10 | 1.86 | 0.72 |

## Reference residual (FK sole reference - true zref, m; scoring only; the same for every rig)

| rig | ref | split | median | mean | median abs | p90 abs |
|---|---|---|---|---|---|---|
| R_S2_E1 | median6 | train | +0.0194 | +0.0262 | 0.0197 | 0.0578 |
| R_S2_E1 | median6 | val | +0.0177 | +0.0245 | 0.0177 | 0.0556 |
| R_S2_E1 | low3 | train | +0.0018 | -0.0071 | 0.0039 | 0.0140 |
| R_S2_E1 | low3 | val | +0.0018 | -0.0088 | 0.0040 | 0.0360 |

Other: R_S2_E1 valid px 0.774, self-hit share of valid 0.088; R_S3_E1 valid px 0.769, self-hit share of valid 0.075; R_S4_E1 valid px 0.800, self-hit share of valid 0.083; C0 valid px 0.464, self-hit share of valid 0.357

