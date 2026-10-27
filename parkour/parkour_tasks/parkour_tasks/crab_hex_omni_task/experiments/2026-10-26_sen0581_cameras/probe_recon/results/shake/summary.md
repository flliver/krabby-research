# SEN0581 reconstruction probe (PLAN steps 11-12): STOP-C read-out

Training dir `train/shake`; written 2026-10-27T09:30:02.775633+00:00. Rows: holes8, shake, shake_stand. Held-out episodes per row: holes8 4, shake 3, shake_stand 1.

**Verdict: UNINFORMATIVE: no rig beats the zero-depth net by the STOP-C rule; the recommendation rests on Phase B.**

Foot-ring MAE = mean |height error| over the 12 rings x 113 points (6 foot rings + 6 fixed-anchor rings, 0.05 m grid within 0.30 m, heights relative to the median footpad terrain), per held-out episode, in cm. Pooled = row-balanced (each row weighs equally).

## Per net (cm)

| arm | seed | pooled | holes8 | shake | shake_stand | episodes | best epoch | wall s |
|---|---|---|---|---|---|---|---|---|
| C0@100 | 1 | 0.94 | 1.25 | 0.75 | 0.84 | 8 | 3 | 26 |
| C0@100 | 2 | 0.94 | 1.25 | 0.74 | 0.84 | 8 | 3 | 26 |
| R_S3_E1@100 | 1 | 0.94 | 1.25 | 0.75 | 0.84 | 8 | 3 | 26 |
| R_S3_E1@100 | 2 | 0.94 | 1.25 | 0.74 | 0.84 | 8 | 3 | 26 |
| R_S3_E1@50 | 1 | 0.94 | 1.25 | 0.75 | 0.83 | 8 | 3 | 7 |
| R_S3_E1@50 | 2 | 0.94 | 1.25 | 0.74 | 0.84 | 8 | 3 | 6 |
| ZERO@100 | 1 | 0.95 | 1.25 | 0.75 | 0.85 | 8 | 3 | 1 |
| ZERO@100 | 2 | 0.94 | 1.25 | 0.74 | 0.84 | 8 | 3 | 0 |
| flat prior (predict 0) | - | 0.90 | 1.22 | 0.72 | 0.77 | | | |

## The rule

Per episode, each net's MAE is averaged over its seeds; d = MAE(Y) - MAE(X) (> 0: X better). D = row-balanced mean of d; CI = 95 % bootstrap (episodes resampled within rows). X beats Y iff CI low > 0 AND CI low > max(seed spread X, seed spread Y), spread = |pooled MAE seed 1 - seed 2| (conservative: the CI bound, not the point estimate). Useful = beats ZERO pooled. Values in cm.

### Rig vs zero-depth (usefulness)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| C0@100 vs ZERO@100 | pooled (8 ep) | 0.001 | [0.000, 0.001] | 0.001 | 0.004 | none |
| C0@100 vs ZERO@100 | holes8 (4 ep) | -0.001 | [-0.002, -0.001] | 0.001 | 0.000 | **Y** |
| C0@100 vs ZERO@100 | shake (3 ep) | -0.001 | [-0.002, 0.001] | 0.007 | 0.007 | none |
| C0@100 vs ZERO@100 | shake_stand (1 ep) | 0.004 | [0.004, 0.004] | 0.004 | 0.006 | none |
| R_S3_E1@100 vs ZERO@100 | pooled (8 ep) | 0.003 | [0.002, 0.003] | 0.003 | 0.004 | none |
| R_S3_E1@100 vs ZERO@100 | holes8 (4 ep) | -0.001 | [-0.001, -0.000] | 0.001 | 0.000 | none |
| R_S3_E1@100 vs ZERO@100 | shake (3 ep) | -0.001 | [-0.002, 0.001] | 0.008 | 0.007 | none |
| R_S3_E1@100 vs ZERO@100 | shake_stand (1 ep) | 0.010 | [0.010, 0.010] | 0.001 | 0.006 | **X** |

### Rig vs rig (100 x 100)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| C0@100 vs R_S3_E1@100 | pooled (8 ep) | -0.002 | [-0.002, -0.002] | 0.001 | 0.003 | none |
| C0@100 vs R_S3_E1@100 | holes8 (4 ep) | -0.001 | [-0.001, -0.000] | 0.001 | 0.001 | none |
| C0@100 vs R_S3_E1@100 | shake (3 ep) | -0.000 | [-0.000, 0.000] | 0.007 | 0.008 | none |
| C0@100 vs R_S3_E1@100 | shake_stand (1 ep) | -0.006 | [-0.006, -0.006] | 0.004 | 0.001 | **Y** |

### Resolution arm (100 x 100 vs 50 x 50, same net)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| R_S3_E1@100 vs R_S3_E1@50 | pooled (8 ep) | -0.001 | [-0.001, -0.000] | 0.003 | 0.003 | none |
| R_S3_E1@100 vs R_S3_E1@50 | holes8 (4 ep) | -0.000 | [-0.000, 0.000] | 0.001 | 0.001 | none |
| R_S3_E1@100 vs R_S3_E1@50 | shake (3 ep) | -0.000 | [-0.001, 0.000] | 0.008 | 0.008 | none |
| R_S3_E1@100 vs R_S3_E1@50 | shake_stand (1 ep) | -0.001 | [-0.001, -0.001] | 0.001 | 0.000 | **Y** |

### Secondary targets vs zero-depth (pooled)

| rig | target | D | CI95 | verdict |
|---|---|---|---|---|
| C0@100 | feet_mae | 0.000 | [-0.000, 0.001] | none |
| C0@100 | anchor_mae | 0.001 | [0.001, 0.001] | none |
| C0@100 | hazard_mae | 0.011 | [0.003, 0.020] | none |
| R_S3_E1@100 | feet_mae | 0.003 | [0.002, 0.003] | none |
| R_S3_E1@100 | anchor_mae | 0.003 | [0.003, 0.003] | none |
| R_S3_E1@100 | hazard_mae | 0.011 | [0.004, 0.017] | none |

