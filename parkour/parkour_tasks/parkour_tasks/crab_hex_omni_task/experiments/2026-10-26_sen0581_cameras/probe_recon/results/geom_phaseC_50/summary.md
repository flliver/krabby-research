# SEN0581 Phase C: non-learned geometric baseline (secondary analysis, LOG.md amendment)

Data `runs/phaseC`, rows field_hard, holes, hraise, hwalkstop, suite, image 50 px, splits train, val; written 2026-10-27T12:26:34.204033+00:00.

Per-episode MAE (cm), same definitions as `s81_recon_read.py`; pooled = row-balanced. Coverage = share of the 1356 ring cells with >= 1 point (%). PRIMARY variant = median of point heights per cell, reference = median FK footpad sole, n_min 1, no dead band (declared before any number). Cells without points predict 0.

## train split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 2.81 | 2.82 | 2.80 | 8.92 | 78.9 | 494 | -1.67 [-1.73, -1.61] | 5.66 [5.24, 6.11] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 3.12 | 3.13 | 3.12 | 10.25 | 80.3 | 494 | -1.99 [-2.05, -1.92] | 4.33 [3.92, 4.76] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 2.71 | 2.72 | 2.70 | 8.97 | 78.1 | 494 | -1.57 [-1.64, -1.51] | 5.61 [5.16, 6.06] |
| C0 | primary: median/median6/n1/tau0.0 | 3.47 | 3.45 | 3.50 | 13.39 | 53.7 | 494 | -2.33 [-2.41, -2.26] | 1.19 [0.95, 1.44] |
| flat prior | predict 0 | 1.14 | 1.13 | 1.15 | 14.58 | - | 494 | | |

## val split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 2.81 | 2.82 | 2.80 | 11.69 | 79.0 | 72 | -1.63 [-1.75, -1.51] | 7.86 [6.57, 9.17] |
| R_S2_E1 | train_best_tau0: median/low3/n3/tau0.0 | 1.45 | 1.45 | 1.46 | 15.47 | 79.0 | 72 | -0.28 [-0.34, -0.22] | 4.08 [3.36, 4.84] |
| R_S2_E1 | train_best: median/low3/n3/tau0.05 | 1.21 | 1.20 | 1.22 | 15.72 | 79.0 | 72 | -0.04 [-0.08, 0.01] | 3.83 [3.10, 4.58] |
| R_S2_E1 | train_best_hazard: min/low3/n1/tau0.0 | 2.42 | 2.44 | 2.40 | 11.61 | 79.0 | 72 | -1.24 [-1.36, -1.12] | 7.94 [6.52, 9.43] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 2.96 | 2.97 | 2.95 | 12.33 | 80.0 | 72 | -1.78 [-1.90, -1.66] | 7.22 [6.10, 8.42] |
| R_S3_E1 | train_best_tau0: median/low3/n3/tau0.0 | 1.51 | 1.51 | 1.52 | 16.19 | 80.0 | 72 | -0.34 [-0.40, -0.27] | 3.36 [2.67, 4.14] |
| R_S3_E1 | train_best: median/low3/n3/tau0.05 | 1.28 | 1.28 | 1.29 | 16.44 | 80.0 | 72 | -0.11 [-0.15, -0.07] | 3.11 [2.41, 3.89] |
| R_S3_E1 | train_best_hazard: min/median6/n1/tau0.0 | 3.57 | 3.60 | 3.54 | 12.21 | 80.0 | 72 | -2.40 [-2.53, -2.26] | 7.34 [5.99, 8.77] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 2.69 | 2.71 | 2.67 | 11.77 | 78.3 | 72 | -1.52 [-1.67, -1.37] | 7.78 [6.58, 9.02] |
| R_S4_E1 | train_best_tau0: mean/low3/n3/tau0.0 | 1.44 | 1.44 | 1.44 | 15.49 | 78.3 | 72 | -0.26 [-0.33, -0.20] | 4.06 [3.23, 4.99] |
| R_S4_E1 | train_best: median/low3/n3/tau0.05 | 1.21 | 1.21 | 1.21 | 15.79 | 78.3 | 72 | -0.03 [-0.09, 0.02] | 3.76 [2.96, 4.65] |
| R_S4_E1 | train_best_hazard: median/median6/n1/tau0.0 | 2.69 | 2.71 | 2.67 | 11.77 | 78.3 | 72 | -1.52 [-1.67, -1.37] | 7.78 [6.58, 9.02] |
| C0 | primary: median/median6/n1/tau0.0 | 3.48 | 3.45 | 3.50 | 18.09 | 53.3 | 72 | -2.30 [-2.43, -2.17] | 1.46 [0.92, 1.98] |
| C0 | train_best_tau0: median/low3/n3/tau0.0 | 1.47 | 1.46 | 1.49 | 18.86 | 53.3 | 72 | -0.30 [-0.34, -0.26] | 0.70 [0.57, 0.83] |
| C0 | train_best: min/low3/n3/tau0.05 | 1.28 | 1.26 | 1.30 | 18.76 | 53.3 | 72 | -0.11 [-0.13, -0.08] | 0.79 [0.62, 0.97] |
| C0 | train_best_hazard: min/median6/n1/tau0.0 | 3.67 | 3.65 | 3.70 | 17.88 | 53.3 | 72 | -2.50 [-2.64, -2.37] | 1.67 [1.13, 2.18] |
| flat prior | predict 0 | 1.18 | 1.16 | 1.19 | 19.55 | - | 72 | | |

D = MAE(flat) - MAE(geometric), > 0 = geometric better; paired per-episode bootstrap (one net, no seed spread: NOT the pre-registered two-seed rule). train_best* variants are selected on TRAIN and shown on validation only.

## Validation of the unprojection (oracle reference = true zref - root z; scoring only)

Flat cells = covered cells with |gt| < 1 cm; flat frames = samples with max |gt| < 3 cm (no pit in any ring). cm.

| rig | split | median err all covered | flat cells: median err / median abs / p90 abs | median abs err flat frames | p90 abs flat frames | hazard cells covered / total | hazard median abs err | hazard corr | ring MAE w/ oracle ref | + oracle D7 ext | flat-frame abs err oracle ext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | train | -0.02 | -0.02 / 1.20 / 3.28 | 1.19 | 3.25 | 1261458 / 1680154 | 1.51 | 0.894 | 1.83 | n/a | n/a |
| R_S2_E1 | val | -0.04 | -0.04 / 1.21 / 3.32 | 1.19 | 3.27 | 220335 / 287462 | 1.46 | 0.877 | 1.85 | n/a | n/a |
| R_S3_E1 | train | 0.04 | 0.05 / 1.32 / 3.59 | 1.32 | 3.60 | 1280740 / 1680154 | 1.64 | 0.844 | 2.20 | n/a | n/a |
| R_S3_E1 | val | 0.25 | 0.26 / 1.24 / 3.46 | 1.22 | 3.42 | 224063 / 287462 | 1.38 | 0.814 | 2.14 | n/a | n/a |
| R_S4_E1 | train | -0.11 | -0.10 / 1.17 / 3.12 | 1.17 | 3.12 | 1249629 / 1680154 | 1.41 | 0.908 | 1.68 | n/a | n/a |
| R_S4_E1 | val | -0.16 | -0.15 / 1.15 / 3.08 | 1.15 | 3.05 | 221682 / 287462 | 1.46 | 0.901 | 1.66 | n/a | n/a |
| C0 | train | 0.27 | 0.27 / 1.48 / 5.75 | 1.48 | 5.62 | 872228 / 1680154 | 1.96 | 0.615 | 2.99 | n/a | n/a |
| C0 | val | 0.43 | 0.44 / 1.52 / 6.53 | 1.53 | 5.90 | 146815 / 287462 | 2.00 | 0.449 | 3.06 | n/a | n/a |

## Reference residual (FK sole reference - true zref, m; scoring only; the same for every rig)

| rig | ref | split | median | mean | median abs | p90 abs |
|---|---|---|---|---|---|---|
| R_S2_E1 | median6 | train | +0.0140 | +0.0220 | 0.0140 | 0.0536 |
| R_S2_E1 | median6 | val | +0.0165 | +0.0236 | 0.0165 | 0.0546 |
| R_S2_E1 | low3 | train | +0.0016 | +0.0000 | 0.0034 | 0.0102 |
| R_S2_E1 | low3 | val | +0.0016 | -0.0005 | 0.0034 | 0.0112 |

Other: R_S2_E1 valid px 0.761, self-hit share of valid 0.091; R_S3_E1 valid px 0.755, self-hit share of valid 0.073; R_S4_E1 valid px 0.779, self-hit share of valid 0.078; C0 valid px 0.466, self-hit share of valid 0.353

