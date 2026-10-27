# SEN0581 reconstruction probe (PLAN steps 11-12): STOP-C read-out

Training dir `train/pilot`; written 2026-10-27T10:13:10.978714+00:00. Rows: holes. Held-out episodes per row: holes 25.

**Verdict: UNINFORMATIVE: no rig beats the zero-depth net by the STOP-C rule; the recommendation rests on Phase B.**

Foot-ring MAE = mean |height error| over the 12 rings x 113 points (6 foot rings + 6 fixed-anchor rings, 0.05 m grid within 0.30 m, heights relative to the median footpad terrain), per held-out episode, in cm. Pooled = row-balanced (each row weighs equally).

## Per net (cm)

| arm | seed | pooled | holes | episodes | best epoch | wall s |
|---|---|---|---|---|---|---|
| R_S2_E1@100 | 1 | 2.22 | 2.22 | 25 | 4 | 27 |
| R_S2_E1@100 | 2 | 2.22 | 2.22 | 25 | 4 | 26 |
| ZERO@100 | 1 | 2.22 | 2.22 | 25 | 4 | 1 |
| ZERO@100 | 2 | 2.22 | 2.22 | 25 | 4 | 1 |
| flat prior (predict 0) | - | 2.23 | 2.23 | | | |

## The rule

Per episode, each net's MAE is averaged over its seeds; d = MAE(Y) - MAE(X) (> 0: X better). D = row-balanced mean of d; CI = 95 % bootstrap (episodes resampled within rows). X beats Y iff CI low > 0 AND CI low > max(seed spread X, seed spread Y), spread = |pooled MAE seed 1 - seed 2| (conservative: the CI bound, not the point estimate). Useful = beats ZERO pooled. Values in cm.

### Rig vs zero-depth (usefulness)

| X vs Y | scope | D | CI95 | spread X | spread Y | verdict |
|---|---|---|---|---|---|---|
| R_S2_E1@100 vs ZERO@100 | pooled (25 ep) | 0.000 | [-0.000, 0.001] | 0.001 | 0.000 | none |
| R_S2_E1@100 vs ZERO@100 | holes (25 ep) | 0.000 | [-0.000, 0.001] | 0.001 | 0.000 | none |

### Secondary targets vs zero-depth (pooled)

| rig | target | D | CI95 | verdict |
|---|---|---|---|---|
| R_S2_E1@100 | feet_mae | 0.000 | [-0.001, 0.001] | none |
| R_S2_E1@100 | anchor_mae | 0.001 | [-0.000, 0.002] | none |
| R_S2_E1@100 | hazard_mae | -0.014 | [-0.022, -0.005] | none |

