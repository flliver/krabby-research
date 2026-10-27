# SEN0581 Phase C: non-learned geometric baseline (secondary analysis, LOG.md amendment)

Data `runs/phaseC`, rows field_hard, holes, hraise, hwalkstop, suite, image 100 px, splits train, val; written 2026-10-27T11:28:02.060032+00:00.

Per-episode MAE (cm), same definitions as `s81_recon_read.py`; pooled = row-balanced. Coverage = share of the 1356 ring cells with >= 1 point (%). PRIMARY variant = median of point heights per cell, reference = median FK footpad sole, n_min 1, no dead band (declared before any number). Cells without points predict 0.

## train split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 2.51 | 2.51 | 2.52 | 8.12 | 82.4 | 494 | -1.38 [-1.44, -1.31] | 6.46 [6.02, 6.92] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 2.70 | 2.71 | 2.70 | 9.53 | 83.3 | 494 | -1.56 [-1.63, -1.50] | 5.05 [4.61, 5.49] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 2.50 | 2.50 | 2.50 | 8.80 | 80.6 | 494 | -1.36 [-1.43, -1.29] | 5.79 [5.33, 6.24] |
| C0 | primary: median/median6/n1/tau0.0 | 2.25 | 2.23 | 2.26 | 12.37 | 56.3 | 494 | -1.11 [-1.15, -1.07] | 2.21 [1.94, 2.49] |
| flat prior | predict 0 | 1.14 | 1.13 | 1.15 | 14.58 | - | 494 | | |

## val split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 2.48 | 2.48 | 2.48 | 10.62 | 82.5 | 72 | -1.31 [-1.45, -1.15] | 8.93 [7.53, 10.30] |
| R_S2_E1 | train_best_tau0: mean/low3/n3/tau0.0 | 1.51 | 1.51 | 1.51 | 11.91 | 82.5 | 72 | -0.33 [-0.43, -0.24] | 7.64 [6.38, 8.92] |
| R_S2_E1 | train_best: median/low3/n3/tau0.05 | 1.15 | 1.15 | 1.15 | 12.26 | 82.5 | 72 | 0.02 [-0.05, 0.09] | 7.29 [6.04, 8.59] |
| R_S2_E1 | train_best_hazard: median/median6/n1/tau0.0 | 2.48 | 2.48 | 2.48 | 10.62 | 82.5 | 72 | -1.31 [-1.45, -1.15] | 8.93 [7.53, 10.30] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 2.50 | 2.51 | 2.49 | 10.95 | 83.1 | 72 | -1.32 [-1.45, -1.20] | 8.60 [7.29, 10.01] |
| R_S3_E1 | train_best_tau0: median/low3/n3/tau0.0 | 1.50 | 1.50 | 1.49 | 12.34 | 83.1 | 72 | -0.32 [-0.44, -0.20] | 7.21 [5.88, 8.66] |
| R_S3_E1 | train_best: median/low3/n3/tau0.05 | 1.17 | 1.17 | 1.16 | 12.73 | 83.1 | 72 | 0.01 [-0.06, 0.07] | 6.82 [5.49, 8.27] |
| R_S3_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.16 | 4.19 | 4.12 | 11.71 | 83.1 | 72 | -2.98 [-3.16, -2.80] | 7.84 [6.47, 9.29] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 2.45 | 2.45 | 2.44 | 10.81 | 80.7 | 72 | -1.27 [-1.45, -1.11] | 8.75 [7.55, 9.93] |
| R_S4_E1 | train_best_tau0: mean/low3/n3/tau0.0 | 1.43 | 1.44 | 1.43 | 12.26 | 80.7 | 72 | -0.26 [-0.35, -0.16] | 7.29 [6.10, 8.65] |
| R_S4_E1 | train_best: median/low3/n3/tau0.05 | 1.14 | 1.15 | 1.13 | 12.66 | 80.7 | 72 | 0.03 [-0.05, 0.10] | 6.89 [5.74, 8.21] |
| R_S4_E1 | train_best_hazard: mean/median6/n1/tau0.0 | 2.45 | 2.45 | 2.44 | 10.76 | 80.7 | 72 | -1.27 [-1.44, -1.11] | 8.79 [7.57, 10.02] |
| C0 | primary: median/median6/n1/tau0.0 | 2.25 | 2.23 | 2.27 | 16.30 | 55.8 | 72 | -1.08 [-1.17, -0.98] | 3.25 [2.63, 3.99] |
| C0 | train_best_tau0: median/low3/n3/tau0.0 | 1.50 | 1.49 | 1.52 | 17.36 | 55.8 | 72 | -0.33 [-0.40, -0.25] | 2.19 [1.84, 2.57] |
| C0 | train_best: median/low3/n3/tau0.05 | 1.22 | 1.20 | 1.24 | 17.65 | 55.8 | 72 | -0.05 [-0.09, -0.01] | 1.91 [1.55, 2.29] |
| C0 | train_best_hazard: mean/median6/n1/tau0.0 | 2.26 | 2.24 | 2.28 | 16.29 | 55.8 | 72 | -1.08 [-1.18, -0.99] | 3.26 [2.65, 4.00] |
| flat prior | predict 0 | 1.18 | 1.16 | 1.19 | 19.55 | - | 72 | | |

D = MAE(flat) - MAE(geometric), > 0 = geometric better; paired per-episode bootstrap (one net, no seed spread: NOT the pre-registered two-seed rule). train_best* variants are selected on TRAIN and shown on validation only.

## Validation of the unprojection (oracle reference = true zref - root z; scoring only)

Flat cells = covered cells with |gt| < 1 cm; flat frames = samples with max |gt| < 3 cm (no pit in any ring). cm.

| rig | split | median err all covered | flat cells: median err / median abs / p90 abs | median abs err flat frames | p90 abs flat frames | hazard cells covered / total | hazard median abs err | hazard corr | ring MAE w/ oracle ref | + oracle D7 ext | flat-frame abs err oracle ext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | train | -0.09 | -0.08 / 1.05 / 2.64 | 1.04 | 2.61 | 1338005 / 1680154 | 1.29 | 0.924 | 1.35 | 0.90 | 0.59 |
| R_S2_E1 | val | -0.10 | -0.10 / 1.05 / 2.69 | 1.03 | 2.63 | 233239 / 287462 | 1.24 | 0.924 | 1.34 | 0.94 | 0.61 |
| R_S3_E1 | train | -0.06 | -0.05 / 1.15 / 2.82 | 1.15 | 2.81 | 1350725 / 1680154 | 1.38 | 0.892 | 1.57 | 1.12 | 0.68 |
| R_S3_E1 | val | 0.16 | 0.16 / 1.03 / 2.64 | 1.02 | 2.61 | 236529 / 287462 | 1.08 | 0.877 | 1.48 | 1.07 | 0.59 |
| R_S4_E1 | train | -0.17 | -0.17 / 1.04 / 2.65 | 1.04 | 2.65 | 1307040 / 1680154 | 1.22 | 0.927 | 1.31 | 0.88 | 0.59 |
| R_S4_E1 | val | -0.23 | -0.23 / 1.01 / 2.55 | 1.01 | 2.52 | 231592 / 287462 | 1.20 | 0.928 | 1.25 | 0.91 | 0.64 |
| C0 | train | -0.05 | -0.05 / 1.13 / 2.91 | 1.13 | 2.90 | 920679 / 1680154 | 1.43 | 0.829 | 1.49 | 1.26 | 0.83 |
| C0 | val | 0.05 | 0.06 / 1.16 / 2.97 | 1.18 | 2.97 | 153355 / 287462 | 1.38 | 0.793 | 1.56 | 1.26 | 0.78 |

## Reference residual (FK sole reference - true zref, m; scoring only; the same for every rig)

| rig | ref | split | median | mean | median abs | p90 abs |
|---|---|---|---|---|---|---|
| R_S2_E1 | median6 | train | +0.0140 | +0.0220 | 0.0140 | 0.0536 |
| R_S2_E1 | median6 | val | +0.0165 | +0.0236 | 0.0165 | 0.0546 |
| R_S2_E1 | low3 | train | +0.0016 | +0.0000 | 0.0034 | 0.0102 |
| R_S2_E1 | low3 | val | +0.0016 | -0.0005 | 0.0034 | 0.0112 |

Other: R_S2_E1 valid px 0.786, self-hit share of valid 0.090; R_S3_E1 valid px 0.779, self-hit share of valid 0.078; R_S4_E1 valid px 0.809, self-hit share of valid 0.085; C0 valid px 0.472, self-hit share of valid 0.360

