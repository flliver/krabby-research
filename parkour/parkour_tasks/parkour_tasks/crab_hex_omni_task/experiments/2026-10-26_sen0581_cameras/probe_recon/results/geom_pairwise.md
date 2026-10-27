# Geometric baseline: paired test-split comparisons (secondary)

D = MAE(Y) - MAE(X) in cm (> 0: X better), row-balanced, 95 % bootstrap over episodes within rows; one deterministic predictor per arm, so no seed spread. Hazard = cells with |gt| > 5 cm (field_hard and holes rows only).

## hazard_mae

| X vs Y | episodes | D | CI95 |
|---|---|---|---|
| R_S2_E1 vs R_S3_E1 (100 px) | 52 | +0.55 | [+0.13, +0.99] |
| R_S2_E1 vs R_S4_E1 (100 px) | 52 | +0.59 | [+0.19, +1.01] |
| R_S2_E1 vs C0 (100 px) | 52 | +4.02 | [+3.11, +4.95] |
| R_S3_E1 vs R_S4_E1 (100 px) | 52 | +0.04 | [-0.30, +0.41] |
| R_S3_E1 vs C0 (100 px) | 52 | +3.47 | [+2.63, +4.40] |
| R_S4_E1 vs C0 (100 px) | 52 | +3.43 | [+2.55, +4.36] |
| R_S2_E1: 100 vs 50 px | 52 | +0.84 | [+0.71, +0.97] |
| R_S3_E1: 100 vs 50 px | 52 | +1.05 | [+0.91, +1.21] |
| R_S4_E1: 100 vs 50 px | 52 | +0.75 | [+0.62, +0.87] |
| C0: 100 vs 50 px | 52 | +1.33 | [+1.13, +1.54] |

## ring_mae

| X vs Y | episodes | D | CI95 |
|---|---|---|---|
| R_S2_E1 vs R_S3_E1 (100 px) | 234 | +0.19 | [+0.07, +0.31] |
| R_S2_E1 vs R_S4_E1 (100 px) | 234 | -0.09 | [-0.22, +0.03] |
| R_S2_E1 vs C0 (100 px) | 234 | -0.25 | [-0.34, -0.16] |
| R_S3_E1 vs R_S4_E1 (100 px) | 234 | -0.28 | [-0.40, -0.16] |
| R_S3_E1 vs C0 (100 px) | 234 | -0.44 | [-0.55, -0.33] |
| R_S4_E1 vs C0 (100 px) | 234 | -0.16 | [-0.27, -0.04] |
| R_S2_E1: 100 vs 50 px | 234 | +0.30 | [+0.28, +0.33] |
| R_S3_E1: 100 vs 50 px | 234 | +0.40 | [+0.38, +0.43] |
| R_S4_E1: 100 vs 50 px | 234 | +0.21 | [+0.20, +0.23] |
| C0: 100 vs 50 px | 234 | +1.16 | [+1.07, +1.26] |

