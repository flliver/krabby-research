# SEN0581 Phase C: non-learned geometric baseline (secondary analysis, LOG.md amendment)

Data `runs/phaseC`, rows holes, image 50 px, splits train, val; written 2026-10-27T10:38:52.204683+00:00.

Per-episode MAE (cm), same definitions as `s81_recon_read.py`; pooled = row-balanced. Coverage = share of the 1356 ring cells with >= 1 point (%). PRIMARY variant = median of point heights per cell, reference = median FK footpad sole, n_min 1, no dead band (declared before any number). Cells without points predict 0.

## train split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 3.55 | 3.56 | 3.54 | 20.61 | 78.9 | 66 | -1.71 [-1.90, -1.51] | 10.93 [9.66, 12.24] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 3.71 | 3.71 | 3.72 | 21.63 | 80.4 | 66 | -1.87 [-2.06, -1.69] | 9.91 [8.66, 11.19] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 3.35 | 3.35 | 3.36 | 20.86 | 78.5 | 66 | -1.51 [-1.69, -1.33] | 10.67 [9.36, 12.01] |
| C0 | primary: median/median6/n1/tau0.0 | 4.10 | 4.02 | 4.17 | 28.13 | 55.5 | 66 | -2.26 [-2.39, -2.11] | 3.41 [2.72, 4.12] |
| flat prior | predict 0 | 1.84 | 1.80 | 1.88 | 31.54 | - | 66 | | |

## val split

| rig | variant | ring | feet | anchor | hazard | coverage % | episodes | ring D vs flat [CI95] | hazard D vs flat [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | primary: median/median6/n1/tau0.0 | 3.26 | 3.30 | 3.22 | 18.21 | 78.7 | 9 | -1.34 [-1.59, -1.09] | 13.72 [11.20, 16.23] |
| R_S2_E1 | train_best_tau0: median/low3/n3/tau0.0 | 2.32 | 2.29 | 2.36 | 26.12 | 78.7 | 9 | -0.40 [-0.59, -0.24] | 5.81 [4.45, 7.27] |
| R_S2_E1 | train_best: median/low3/n3/tau0.05 | 2.07 | 2.03 | 2.10 | 26.16 | 78.7 | 9 | -0.15 [-0.34, 0.03] | 5.77 [4.43, 7.22] |
| R_S2_E1 | train_best_hazard: min/median6/n1/tau0.0 | 3.98 | 4.02 | 3.93 | 17.26 | 78.7 | 9 | -2.06 [-2.44, -1.70] | 14.67 [11.93, 17.37] |
| R_S3_E1 | primary: median/median6/n1/tau0.0 | 3.51 | 3.54 | 3.48 | 19.81 | 80.3 | 9 | -1.59 [-1.81, -1.36] | 12.12 [9.91, 14.42] |
| R_S3_E1 | train_best_tau0: median/low3/n3/tau0.0 | 2.45 | 2.44 | 2.46 | 27.62 | 80.3 | 9 | -0.53 [-0.73, -0.36] | 4.31 [3.01, 5.82] |
| R_S3_E1 | train_best: min/low3/n3/tau0.05 | 2.15 | 2.12 | 2.17 | 26.33 | 80.3 | 9 | -0.23 [-0.40, -0.08] | 5.60 [3.83, 7.61] |
| R_S3_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.17 | 4.20 | 4.15 | 18.58 | 80.3 | 9 | -2.25 [-2.54, -1.93] | 13.35 [10.68, 16.12] |
| R_S4_E1 | primary: median/median6/n1/tau0.0 | 3.26 | 3.28 | 3.24 | 18.51 | 78.9 | 9 | -1.34 [-1.61, -1.10] | 13.42 [11.04, 15.85] |
| R_S4_E1 | train_best_tau0: median/low3/n3/tau0.0 | 2.34 | 2.34 | 2.33 | 26.32 | 78.9 | 9 | -0.42 [-0.66, -0.19] | 5.61 [4.06, 7.44] |
| R_S4_E1 | train_best: median/low3/n3/tau0.05 | 2.08 | 2.08 | 2.08 | 26.39 | 78.9 | 9 | -0.16 [-0.41, 0.05] | 5.55 [4.03, 7.34] |
| R_S4_E1 | train_best_hazard: min/median6/n1/tau0.0 | 4.12 | 4.14 | 4.10 | 17.61 | 78.9 | 9 | -2.20 [-2.50, -1.93] | 14.32 [11.58, 17.16] |
| C0 | primary: median/median6/n1/tau0.0 | 4.26 | 4.15 | 4.36 | 29.49 | 55.0 | 9 | -2.33 [-2.62, -2.10] | 2.45 [1.41, 3.42] |
| C0 | train_best_tau0: median/low3/n3/tau0.0 | 2.30 | 2.22 | 2.38 | 31.45 | 55.0 | 9 | -0.38 [-0.46, -0.29] | 0.48 [0.30, 0.71] |
| C0 | train_best: min/low3/n3/tau0.05 | 2.08 | 2.00 | 2.16 | 30.97 | 55.0 | 9 | -0.16 [-0.21, -0.11] | 0.96 [0.71, 1.21] |
| C0 | train_best_hazard: min/median6/n1/tau0.0 | 4.50 | 4.38 | 4.62 | 28.71 | 55.0 | 9 | -2.58 [-2.84, -2.35] | 3.22 [2.21, 4.16] |
| flat prior | predict 0 | 1.92 | 1.86 | 1.99 | 31.93 | - | 9 | | |

D = MAE(flat) - MAE(geometric), > 0 = geometric better; paired per-episode bootstrap (one net, no seed spread: NOT the pre-registered two-seed rule). train_best* variants are selected on TRAIN and shown on validation only.

## Validation of the unprojection (oracle reference = true zref - root z; scoring only)

Flat cells = covered cells with |gt| < 1 cm; flat frames = samples with max |gt| < 3 cm (no pit in any ring). cm.

| rig | split | median err all covered | flat cells: median err / median abs / p90 abs | median abs err flat frames | p90 abs flat frames | hazard cells covered / total | hazard median abs err | hazard corr | ring MAE w/ oracle ref | + oracle D7 ext | flat-frame abs err oracle ext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R_S2_E1 | train | -0.12 | -0.13 / 1.22 / 3.34 | 1.22 | 3.32 | 324771 / 466985 | 1.98 | 0.827 | 2.21 | n/a | n/a |
| R_S2_E1 | val | 0.05 | 0.04 / 1.23 / 3.35 | 1.21 | 3.27 | 45915 / 64977 | 2.30 | 0.475 | 2.15 | n/a | n/a |
| R_S3_E1 | train | 0.11 | 0.10 / 1.29 / 3.56 | 1.28 | 3.55 | 325389 / 466985 | 2.14 | 0.767 | 2.51 | n/a | n/a |
| R_S3_E1 | val | 0.28 | 0.27 / 1.25 / 3.45 | 1.24 | 3.36 | 45786 / 64977 | 2.74 | 0.386 | 2.54 | n/a | n/a |
| R_S4_E1 | train | -0.05 | -0.05 / 1.22 / 3.14 | 1.21 | 3.12 | 328029 / 466985 | 1.78 | 0.831 | 2.01 | n/a | n/a |
| R_S4_E1 | val | -0.29 | -0.29 / 1.08 / 2.85 | 1.09 | 2.85 | 46561 / 64977 | 2.50 | 0.511 | 1.96 | n/a | n/a |
| C0 | train | 0.34 | 0.33 / 1.50 / 5.16 | 1.48 | 4.97 | 203687 / 466985 | 3.48 | 0.577 | 3.48 | n/a | n/a |
| C0 | val | 0.14 | 0.08 / 1.43 / 5.61 | 1.41 | 5.00 | 24714 / 64977 | 13.50 | 0.187 | 3.64 | n/a | n/a |

## Reference residual (FK sole reference - true zref, m; scoring only; the same for every rig)

| rig | ref | split | median | mean | median abs | p90 abs |
|---|---|---|---|---|---|---|
| R_S2_E1 | median6 | train | +0.0194 | +0.0262 | 0.0197 | 0.0578 |
| R_S2_E1 | median6 | val | +0.0177 | +0.0245 | 0.0177 | 0.0556 |
| R_S2_E1 | low3 | train | +0.0018 | -0.0071 | 0.0039 | 0.0140 |
| R_S2_E1 | low3 | val | +0.0018 | -0.0088 | 0.0040 | 0.0360 |

Other: R_S2_E1 valid px 0.749, self-hit share of valid 0.088; R_S3_E1 valid px 0.746, self-hit share of valid 0.071; R_S4_E1 valid px 0.771, self-hit share of valid 0.076; C0 valid px 0.459, self-hit share of valid 0.350

