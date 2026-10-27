# SEN0581 reconstruction probe (PLAN steps 11-12): STOP-C read-out

Training dir `train/read_ring_mae`; written 2026-10-27T13:44:48.967512+00:00. Rows: field_hard, holes, hraise, hwalkstop, suite. Held-out episodes per row: field_hard 30, holes 25, hraise 14, hwalkstop 15, suite 150.

**Verdict: useful rigs: C0@100, R_S2_E1@100, R_S3_E1@100, R_S4_E1@100; not separated from each other by the rule: C0@100, R_S2_E1@100, R_S3_E1@100, R_S4_E1@100.**

Foot-ring MAE = mean |height error| over the 12 rings x 113 points (6 foot rings + 6 fixed-anchor rings, 0.05 m grid within 0.30 m, heights relative to the median footpad terrain), per held-out episode, in cm. Pooled = row-balanced (each row weighs equally).

## Per net (cm)

| arm | seed | pooled | field_hard | holes | hraise | hwalkstop | suite | episodes | best epoch | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| C0@100 | 1 | 1.15 | 1.39 | 1.94 | 0.82 | 0.79 | 0.82 | 234 | 23 | 627 |
| C0@100 | 2 | 1.15 | 1.40 | 1.94 | 0.81 | 0.79 | 0.82 | 234 | 27 | 621 |
| R_S2_E1@100 | 1 | 1.13 | 1.35 | 1.87 | 0.81 | 0.79 | 0.81 | 234 | 24 | 635 |
| R_S2_E1@100 | 2 | 1.14 | 1.36 | 1.89 | 0.82 | 0.80 | 0.82 | 234 | 18 | 633 |
| R_S3_E1@100 | 1 | 1.14 | 1.35 | 1.91 | 0.81 | 0.80 | 0.81 | 234 | 23 | 634 |
| R_S3_E1@100 | 2 | 1.14 | 1.37 | 1.93 | 0.81 | 0.80 | 0.82 | 234 | 18 | 634 |
| R_S3_E1@50 | 1 | 1.14 | 1.39 | 1.87 | 0.81 | 0.80 | 0.83 | 234 | 17 | 163 |
| R_S3_E1@50 | 2 | 1.16 | 1.40 | 1.93 | 0.81 | 0.80 | 0.83 | 234 | 11 | 164 |
| R_S4_E1@100 | 1 | 1.13 | 1.35 | 1.88 | 0.80 | 0.79 | 0.81 | 234 | 24 | 635 |
| R_S4_E1@100 | 2 | 1.14 | 1.36 | 1.91 | 0.81 | 0.80 | 0.82 | 234 | 15 | 631 |
| SHUF@100 | 1 | 1.21 | 1.48 | 2.17 | 0.80 | 0.79 | 0.82 | 234 | 11 | 621 |
| SHUF@100 | 2 | 1.22 | 1.49 | 2.21 | 0.80 | 0.79 | 0.82 | 234 | 7 | 621 |
| ZERO@100 | 1 | 1.20 | 1.47 | 2.12 | 0.79 | 0.78 | 0.82 | 234 | 24 | 55 |
| ZERO@100 | 2 | 1.20 | 1.47 | 2.12 | 0.79 | 0.78 | 0.82 | 234 | 30 | 55 |
| flat prior (predict 0) | - | 1.23 | 1.52 | 2.23 | 0.79 | 0.78 | 0.81 | | | |

## The rule

Per episode, each net's MAE is averaged over its seeds; d = MAE(Y) - MAE(X) (> 0: X better). D = row-balanced mean of d; CI = 95 % bootstrap (episodes resampled within rows). X beats Y iff CI low > 0 AND CI low > max(seed spread X, seed spread Y), spread = |pooled MAE seed 1 - seed 2| (conservative: the CI bound, not the point estimate). Useful = beats ZERO pooled. Values in cm.

### Rig vs zero-depth (usefulness)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| C0@100 vs ZERO@100 | pooled (234 ep) | 0.043 | [0.026, 0.064] | 0.003 | 0.000 | **X** |
| C0@100 vs ZERO@100 | field_hard (30 ep) | 0.075 | [0.047, 0.105] | 0.010 | 0.000 | **X** |
| C0@100 vs ZERO@100 | holes (25 ep) | 0.182 | [0.100, 0.279] | 0.006 | 0.002 | **X** |
| C0@100 vs ZERO@100 | hraise (14 ep) | -0.023 | [-0.035, -0.009] | 0.001 | 0.001 | **Y** |
| C0@100 vs ZERO@100 | hwalkstop (15 ep) | -0.009 | [-0.016, -0.003] | 0.000 | 0.001 | **Y** |
| C0@100 vs ZERO@100 | suite (150 ep) | -0.008 | [-0.010, -0.005] | 0.000 | 0.000 | **Y** |
| R_S2_E1@100 vs ZERO@100 | pooled (234 ep) | 0.063 | [0.040, 0.091] | 0.010 | 0.000 | **X** |
| R_S2_E1@100 vs ZERO@100 | field_hard (30 ep) | 0.112 | [0.075, 0.150] | 0.009 | 0.000 | **X** |
| R_S2_E1@100 vs ZERO@100 | holes (25 ep) | 0.240 | [0.127, 0.372] | 0.018 | 0.002 | **X** |
| R_S2_E1@100 vs ZERO@100 | hraise (14 ep) | -0.020 | [-0.026, -0.013] | 0.008 | 0.001 | **Y** |
| R_S2_E1@100 vs ZERO@100 | hwalkstop (15 ep) | -0.013 | [-0.026, -0.004] | 0.007 | 0.001 | none |
| R_S2_E1@100 vs ZERO@100 | suite (150 ep) | -0.003 | [-0.005, -0.001] | 0.011 | 0.000 | none |
| R_S3_E1@100 vs ZERO@100 | pooled (234 ep) | 0.057 | [0.036, 0.081] | 0.008 | 0.000 | **X** |
| R_S3_E1@100 vs ZERO@100 | field_hard (30 ep) | 0.110 | [0.075, 0.147] | 0.014 | 0.000 | **X** |
| R_S3_E1@100 vs ZERO@100 | holes (25 ep) | 0.207 | [0.107, 0.318] | 0.020 | 0.002 | **X** |
| R_S3_E1@100 vs ZERO@100 | hraise (14 ep) | -0.016 | [-0.027, -0.003] | 0.002 | 0.001 | **Y** |
| R_S3_E1@100 vs ZERO@100 | hwalkstop (15 ep) | -0.014 | [-0.025, -0.004] | 0.001 | 0.001 | **Y** |
| R_S3_E1@100 vs ZERO@100 | suite (150 ep) | -0.003 | [-0.005, -0.001] | 0.007 | 0.000 | none |
| R_S4_E1@100 vs ZERO@100 | pooled (234 ep) | 0.063 | [0.039, 0.092] | 0.012 | 0.000 | **X** |
| R_S4_E1@100 vs ZERO@100 | field_hard (30 ep) | 0.113 | [0.081, 0.149] | 0.008 | 0.000 | **X** |
| R_S4_E1@100 vs ZERO@100 | holes (25 ep) | 0.228 | [0.111, 0.369] | 0.025 | 0.002 | **X** |
| R_S4_E1@100 vs ZERO@100 | hraise (14 ep) | -0.012 | [-0.023, 0.001] | 0.008 | 0.001 | none |
| R_S4_E1@100 vs ZERO@100 | hwalkstop (15 ep) | -0.012 | [-0.016, -0.007] | 0.006 | 0.001 | **Y** |
| R_S4_E1@100 vs ZERO@100 | suite (150 ep) | -0.003 | [-0.004, -0.001] | 0.012 | 0.000 | none |

### Rig vs shuffled-image control (optional SHUF arm; not part of the planned rule)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| C0@100 vs SHUF@100 | pooled (234 ep) | 0.062 | [0.035, 0.097] | 0.003 | 0.009 | **X** |
| C0@100 vs SHUF@100 | field_hard (30 ep) | 0.090 | [0.052, 0.133] | 0.010 | 0.005 | **X** |
| C0@100 vs SHUF@100 | holes (25 ep) | 0.248 | [0.118, 0.416] | 0.006 | 0.039 | **X** |
| C0@100 vs SHUF@100 | hraise (14 ep) | -0.016 | [-0.027, 0.002] | 0.001 | 0.001 | none |
| C0@100 vs SHUF@100 | hwalkstop (15 ep) | -0.005 | [-0.011, 0.002] | 0.000 | 0.001 | none |
| C0@100 vs SHUF@100 | suite (150 ep) | -0.006 | [-0.009, -0.004] | 0.000 | 0.001 | **Y** |
| R_S2_E1@100 vs SHUF@100 | pooled (234 ep) | 0.082 | [0.050, 0.120] | 0.010 | 0.009 | **X** |
| R_S2_E1@100 vs SHUF@100 | field_hard (30 ep) | 0.127 | [0.081, 0.178] | 0.009 | 0.005 | **X** |
| R_S2_E1@100 vs SHUF@100 | holes (25 ep) | 0.306 | [0.150, 0.494] | 0.018 | 0.039 | **X** |
| R_S2_E1@100 vs SHUF@100 | hraise (14 ep) | -0.012 | [-0.022, 0.000] | 0.008 | 0.001 | none |
| R_S2_E1@100 vs SHUF@100 | hwalkstop (15 ep) | -0.009 | [-0.021, -0.000] | 0.007 | 0.001 | none |
| R_S2_E1@100 vs SHUF@100 | suite (150 ep) | -0.001 | [-0.003, 0.001] | 0.011 | 0.001 | none |
| R_S3_E1@100 vs SHUF@100 | pooled (234 ep) | 0.076 | [0.046, 0.111] | 0.008 | 0.009 | **X** |
| R_S3_E1@100 vs SHUF@100 | field_hard (30 ep) | 0.125 | [0.081, 0.174] | 0.014 | 0.005 | **X** |
| R_S3_E1@100 vs SHUF@100 | holes (25 ep) | 0.273 | [0.130, 0.444] | 0.020 | 0.039 | **X** |
| R_S3_E1@100 vs SHUF@100 | hraise (14 ep) | -0.008 | [-0.023, 0.010] | 0.002 | 0.001 | none |
| R_S3_E1@100 vs SHUF@100 | hwalkstop (15 ep) | -0.009 | [-0.019, -0.001] | 0.001 | 0.001 | **Y** |
| R_S3_E1@100 vs SHUF@100 | suite (150 ep) | -0.001 | [-0.003, 0.001] | 0.007 | 0.001 | none |
| R_S4_E1@100 vs SHUF@100 | pooled (234 ep) | 0.082 | [0.049, 0.122] | 0.012 | 0.009 | **X** |
| R_S4_E1@100 vs SHUF@100 | field_hard (30 ep) | 0.128 | [0.086, 0.176] | 0.008 | 0.005 | **X** |
| R_S4_E1@100 vs SHUF@100 | holes (25 ep) | 0.294 | [0.133, 0.490] | 0.025 | 0.039 | **X** |
| R_S4_E1@100 vs SHUF@100 | hraise (14 ep) | -0.004 | [-0.020, 0.015] | 0.008 | 0.001 | none |
| R_S4_E1@100 vs SHUF@100 | hwalkstop (15 ep) | -0.007 | [-0.012, -0.002] | 0.006 | 0.001 | none |
| R_S4_E1@100 vs SHUF@100 | suite (150 ep) | -0.001 | [-0.003, 0.001] | 0.012 | 0.001 | none |
| (control) SHUF vs ZERO | pooled (234 ep) | -0.019 | [-0.040, -0.004] | 0.009 | 0.000 | none |
| (control) SHUF vs ZERO | field_hard (30 ep) | -0.015 | [-0.031, -0.003] | 0.005 | 0.000 | none |
| (control) SHUF vs ZERO | holes (25 ep) | -0.065 | [-0.172, 0.006] | 0.039 | 0.002 | none |
| (control) SHUF vs ZERO | hraise (14 ep) | -0.008 | [-0.015, -0.002] | 0.001 | 0.001 | **Y** |
| (control) SHUF vs ZERO | hwalkstop (15 ep) | -0.005 | [-0.007, -0.002] | 0.001 | 0.001 | **Y** |
| (control) SHUF vs ZERO | suite (150 ep) | -0.001 | [-0.002, -0.001] | 0.001 | 0.000 | none |

Rigs that also beat SHUF (pooled): C0@100, R_S2_E1@100, R_S3_E1@100, R_S4_E1@100.

### Rig vs rig (100 x 100)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| C0@100 vs R_S2_E1@100 | pooled (234 ep) | -0.020 | [-0.034, -0.008] | 0.003 | 0.010 | none |
| C0@100 vs R_S2_E1@100 | field_hard (30 ep) | -0.037 | [-0.051, -0.024] | 0.010 | 0.009 | **Y** |
| C0@100 vs R_S2_E1@100 | holes (25 ep) | -0.058 | [-0.128, -0.000] | 0.006 | 0.018 | none |
| C0@100 vs R_S2_E1@100 | hraise (14 ep) | -0.004 | [-0.016, 0.008] | 0.001 | 0.008 | none |
| C0@100 vs R_S2_E1@100 | hwalkstop (15 ep) | 0.004 | [-0.004, 0.015] | 0.000 | 0.007 | none |
| C0@100 vs R_S2_E1@100 | suite (150 ep) | -0.005 | [-0.007, -0.002] | 0.000 | 0.011 | none |
| C0@100 vs R_S3_E1@100 | pooled (234 ep) | -0.013 | [-0.025, -0.003] | 0.003 | 0.008 | none |
| C0@100 vs R_S3_E1@100 | field_hard (30 ep) | -0.035 | [-0.050, -0.021] | 0.010 | 0.014 | **Y** |
| C0@100 vs R_S3_E1@100 | holes (25 ep) | -0.025 | [-0.077, 0.020] | 0.006 | 0.020 | none |
| C0@100 vs R_S3_E1@100 | hraise (14 ep) | -0.007 | [-0.028, 0.010] | 0.001 | 0.002 | none |
| C0@100 vs R_S3_E1@100 | hwalkstop (15 ep) | 0.004 | [-0.005, 0.015] | 0.000 | 0.001 | none |
| C0@100 vs R_S3_E1@100 | suite (150 ep) | -0.005 | [-0.008, -0.002] | 0.000 | 0.007 | none |
| C0@100 vs R_S4_E1@100 | pooled (234 ep) | -0.020 | [-0.033, -0.008] | 0.003 | 0.012 | none |
| C0@100 vs R_S4_E1@100 | field_hard (30 ep) | -0.038 | [-0.053, -0.024] | 0.010 | 0.008 | **Y** |
| C0@100 vs R_S4_E1@100 | holes (25 ep) | -0.046 | [-0.110, 0.007] | 0.006 | 0.025 | none |
| C0@100 vs R_S4_E1@100 | hraise (14 ep) | -0.011 | [-0.032, 0.007] | 0.001 | 0.008 | none |
| C0@100 vs R_S4_E1@100 | hwalkstop (15 ep) | 0.002 | [-0.003, 0.008] | 0.000 | 0.006 | none |
| C0@100 vs R_S4_E1@100 | suite (150 ep) | -0.005 | [-0.007, -0.003] | 0.000 | 0.012 | none |
| R_S2_E1@100 vs R_S3_E1@100 | pooled (234 ep) | 0.006 | [-0.001, 0.015] | 0.010 | 0.008 | none |
| R_S2_E1@100 vs R_S3_E1@100 | field_hard (30 ep) | 0.002 | [-0.008, 0.013] | 0.009 | 0.014 | none |
| R_S2_E1@100 vs R_S3_E1@100 | holes (25 ep) | 0.033 | [-0.002, 0.074] | 0.018 | 0.020 | none |
| R_S2_E1@100 vs R_S3_E1@100 | hraise (14 ep) | -0.003 | [-0.015, 0.006] | 0.008 | 0.002 | none |
| R_S2_E1@100 vs R_S3_E1@100 | hwalkstop (15 ep) | 0.000 | [-0.005, 0.006] | 0.007 | 0.001 | none |
| R_S2_E1@100 vs R_S3_E1@100 | suite (150 ep) | -0.000 | [-0.002, 0.002] | 0.011 | 0.007 | none |
| R_S2_E1@100 vs R_S4_E1@100 | pooled (234 ep) | 0.000 | [-0.008, 0.008] | 0.010 | 0.012 | none |
| R_S2_E1@100 vs R_S4_E1@100 | field_hard (30 ep) | -0.001 | [-0.013, 0.012] | 0.009 | 0.008 | none |
| R_S2_E1@100 vs R_S4_E1@100 | holes (25 ep) | 0.012 | [-0.022, 0.048] | 0.018 | 0.025 | none |
| R_S2_E1@100 vs R_S4_E1@100 | hraise (14 ep) | -0.008 | [-0.019, 0.003] | 0.008 | 0.008 | none |
| R_S2_E1@100 vs R_S4_E1@100 | hwalkstop (15 ep) | -0.002 | [-0.014, 0.007] | 0.007 | 0.006 | none |
| R_S2_E1@100 vs R_S4_E1@100 | suite (150 ep) | -0.000 | [-0.002, 0.002] | 0.011 | 0.012 | none |
| R_S3_E1@100 vs R_S4_E1@100 | pooled (234 ep) | -0.006 | [-0.016, 0.002] | 0.008 | 0.012 | none |
| R_S3_E1@100 vs R_S4_E1@100 | field_hard (30 ep) | -0.004 | [-0.015, 0.010] | 0.014 | 0.008 | none |
| R_S3_E1@100 vs R_S4_E1@100 | holes (25 ep) | -0.021 | [-0.069, 0.012] | 0.020 | 0.025 | none |
| R_S3_E1@100 vs R_S4_E1@100 | hraise (14 ep) | -0.004 | [-0.012, 0.004] | 0.002 | 0.008 | none |
| R_S3_E1@100 vs R_S4_E1@100 | hwalkstop (15 ep) | -0.002 | [-0.013, 0.007] | 0.001 | 0.006 | none |
| R_S3_E1@100 vs R_S4_E1@100 | suite (150 ep) | -0.000 | [-0.002, 0.002] | 0.007 | 0.012 | none |

### Resolution arm (100 x 100 vs 50 x 50, same net)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| R_S3_E1@100 vs R_S3_E1@50 | pooled (234 ep) | 0.009 | [0.001, 0.015] | 0.008 | 0.017 | none |
| R_S3_E1@100 vs R_S3_E1@50 | field_hard (30 ep) | 0.037 | [0.027, 0.049] | 0.014 | 0.013 | **X** |
| R_S3_E1@100 vs R_S3_E1@50 | holes (25 ep) | -0.019 | [-0.053, 0.008] | 0.020 | 0.063 | none |
| R_S3_E1@100 vs R_S3_E1@50 | hraise (14 ep) | 0.004 | [-0.005, 0.015] | 0.002 | 0.004 | none |
| R_S3_E1@100 vs R_S3_E1@50 | hwalkstop (15 ep) | 0.006 | [-0.002, 0.013] | 0.001 | 0.001 | none |
| R_S3_E1@100 vs R_S3_E1@50 | suite (150 ep) | 0.015 | [0.013, 0.016] | 0.007 | 0.003 | **X** |

### Secondary targets vs zero-depth (pooled)

| rig | target | D | CI95 | verdict |
|---|---|---|---|---|
| C0@100 | feet_mae | 0.030 | [0.018, 0.043] | X |
| C0@100 | anchor_mae | 0.057 | [0.032, 0.087] | X |
| C0@100 | hazard_mae | 4.648 | [3.920, 5.391] | X |
| R_S2_E1@100 | feet_mae | 0.050 | [0.031, 0.072] | X |
| R_S2_E1@100 | anchor_mae | 0.076 | [0.046, 0.113] | X |
| R_S2_E1@100 | hazard_mae | 4.569 | [3.759, 5.345] | X |
| R_S3_E1@100 | feet_mae | 0.044 | [0.028, 0.063] | X |
| R_S3_E1@100 | anchor_mae | 0.070 | [0.043, 0.100] | X |
| R_S3_E1@100 | hazard_mae | 4.617 | [3.917, 5.320] | X |
| R_S4_E1@100 | feet_mae | 0.050 | [0.031, 0.071] | X |
| R_S4_E1@100 | anchor_mae | 0.076 | [0.045, 0.115] | X |
| R_S4_E1@100 | hazard_mae | 4.438 | [3.600, 5.217] | X |

