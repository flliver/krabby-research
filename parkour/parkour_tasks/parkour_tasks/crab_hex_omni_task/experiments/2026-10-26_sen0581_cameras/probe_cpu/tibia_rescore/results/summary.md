# Lower-tibia re-score: strict (step 7) vs own-tibia rule

CPU only. Scripts: `cast.py` (an XCaster over the step-8 camera set, built by the step-7 camera builder, on step 7's
saved 8928-frame manifest: walk = tstar + c28000 5399, stand net = s19 + s19z 3529; nominal sensor: near 0.20, far
1.5, radial, 70 × 60, 100 px), `analyze.py`, `make_tables.py` (generated tables: `tables.md`, CSVs here).

- **Strict rule** (step 7 / step 8): a tibia sample point (7 on the distal 0.30 m of the axis) is visible when the
  shadow ray's first hit lies within 4 cm of the point.
- **Own-tibia rule**: also visible when the first hit is that leg's own tibia or footpad at any depth. In practice the
  extra accepted hits lie 4.1–8.7 cm in front of the point (median 4.5, p99 6.0 cm): the tibia plate's surface (the
  mesh reaches 6.5 cm from its axis). For S3 / S4 the rejected hits sat a median ~0.2 cm past the 4 cm cut.

**Anchor:** the strict scores reproduce step 7 exactly — 0 of 2,571,264 per-frame camera values and 0 of 17 × 53,568
rig values differ; every tibia entry of `singles_nominal_variant.csv` and `rigs.csv` matches (max |diff| 0).
Independently reviewed (an independent per-link warp cast agreed on 44,430 / 44,430 points).

## Walking, lower tibia % (pair mean; F / M / R and mean)

| mount (angle) | strict F / M / R | strict mean | own F / M / R | own mean |
|---|---|---|---|---|
| S0 (t20 p70) | 16.8 / 2.2 / 5.3 | 8.1 | 17.0 / 100 / 94.1 | 70.4 |
| S1 (t20 p70) | 57.6 / 8.6 / 19.6 | 28.6 | 57.8 / 100 / 84.4 | 80.7 |
| S1 (t10 p60) | | | | 83.8 |
| S2 (t20 p60) | 90.6 / 43.9 / 52.3 | 62.3 | 92.3 / 100 / 77.8 | 90.0 |
| S2 (t10 p50) | 87.8 / 43.7 / 59.2 | 63.6 | 88.5 / 100 / 92.3 | 93.6 |
| S3 (t0 p60) | 68.2 / 63.2 / 67.8 | 66.4 | 94.5 / 97.6 / 90.5 | 94.2 |
| S3 (t0 p50) | | | | 94.8 |
| S4 (t0 p60) | 72.5 / 63.7 / 70.4 | 68.9 | 84.6 / 100 / 78.5 | 87.7 |
| S4 (t0 p50) | | | | 88.4 |
| C0 sides (t0 p54) | 22.0 / 0.6 / 1.4 | 8.0 | 22.8 / 100 / 100 | 74.3 |
| E1 / E2 / C0 ends | 0 | 0 | 0 | 0 |

Rig values equal their side pair's (end cameras never see a lower tibia; side cameras never see the other side's).

## Stance bins (stand-net frames, n = 527 / 2665 / 337; own-tibia mean %, strict in brackets)

| mount (angle) | 0.72 m | 1.09 m | 1.35 m |
|---|---|---|---|
| S1 (nominal) | 55.9 (35.3) | 81.9 (29.8) | 98.9 (32.3) |
| S2 (nominal) | 59.4 (54.8) | 91.3 (64.6) | 100 (35.4) |
| S2 (t10 p50) | 77.1 (71.9) | 94.5 (65.9) | 100 (35.4) |
| S3 (nominal) | 69.2 (69.0) | 95.3 (68.7) | 100 (22.1) |
| S3 (p40) | 80.0 (79.9) | | |
| S4 (nominal) | 52.2 (52.2) | 89.6 (73.0) | 100 (13.1) |
| S4 (p40) | 62.6 (62.6) | | |
| C0 | 70.2 (3.6) | 75.6 (9.3) | 70.3 (3.6) |

## What is left after the re-score

- Walking order S3 (94) > S2 (90; 94 at t10 p50) > S4 (88): the strict order S4 > S3 > S2 reverses. S3 leads S2 in
  every command category at nominal angles; at best angles by 0.2–2.9 points (tie on stand). S4 trails S3 by 6–7 and
  S2 by 2.3 (nominal) / 5.2 (best), purely out of frame (front / rear tibias 15 / 22 %).
- 1.35 m stance: S2 / S3 / S4 all 100 % (S4 p40 99.6), S1 99 %: the strict 1.35 m order was the plate artefact (CPU;
  expected for the Isaac strict numbers, not re-run).
- 0.72 m stance: S3 still leads; losses are front / rear tibias out of frame (S4 50–61 %, S3 8–25 %), S3's own
  hip / femur hiding its middle tibia (30–43 %), and the middle leg hiding S1's / S2's front tibia.
- Real occlusion by another leg occurs only on the far (front-row) tibia from side-face or high mounts, always the
  same-side middle leg's hip / femur (combined; the split between them is a coincident-surface tie): S0 83 %, C0 sides
  67.5 %, S1 28–39 %, S2 3–8 %, S3 / S4 0. Body occlusion, near-invalid and no-hit never occur.
- C0 is 74 %, not 8 %: middle / rear tibias 100 %, front 22.8 % (middle-leg occlusion 67.5 %, out of frame 9.7 %).

Geometric visibility on flat ground only (no pixel count, depth noise or mixed pixels).
