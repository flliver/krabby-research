# STOP 1b diagnosis, angle trench_regression: why pilot-2 is worse than T* on shallow trenches

CPU only (`CUDA_VISIBLE_DEVICES=""`, no Kit, no GPU). Written 2026-10-29. Files are written only under
`results/stop1b/diag/` (prefix `trench_`), plus one tfevents pickle in the session scratchpad. No product code, plan,
CHARTER, thresholds or lines file was touched.

Inputs:
- the es1 eval rows (raw episode npz, `site_rec/layers.npz`, `bank_w00.npz`, `scenario_metrics.json`) under
  `outputs/site_teacher/rows/lr/{SITE7b_pilot2,SITE9_tstar}` (trench and ledge_down at d 0–0.3 / 0.3–0.6 / full band,
  field_hard) and `{SITE7_pilot,SITE6_tstar}` (full-band trench es1 + es2, field_hard es1);
- the pilot-1 and pilot-2 tfevents;
- the product code `mdp/site_task_math.py`, `mdp/site_rewards.py`, `mdp/site_raster.py`,
  `terrains/omni/site_terrains.py`, the run's `params/env.yaml`, and IsaacLab's `terrain_generator.py`.

| script (`diag/scripts/`) | output (`diag/`) |
|---|---|
| `trench_tb_dump.py` | scratch pickle of every tfevents scalar (both pilots) |
| `trench_anatomy.py` | `trench_anatomy.json`: per-episode falls, void contacts, gait on clean ground, paired tables |
| `trench_crossing.py` | `trench_crossing.json`: end-of-fwd position, void touchdowns by hold, the fatal drop |
| `trench_void_events.py`, `trench_void_strata.py` | `trench_void_events.json`, `trench_void_strata.json`: per-drop fall hazard |
| `trench_cf_actions.py` | `trench_cf_actions.json`: both networks on identical bank states (CPU `teacher_load`) |
| `trench_ring_quantization.py` | `trench_ring_quantization.json`: realised trench gap / depth per ladder level |
| `trench_summary.py` | `trench_regression.json` (everything above + McNemar p + 250-it training bins) |

Definitions:
- **drop** (void interval): a run of steps in which one foot is loaded (> 1 N) on a `KIND_TRENCH` cell of the row's
  kind raster.
- **per-drop hazard**: the share of drops whose onset is ≤ 1.5 s before the episode ends in a fall.
- **clean-ground gait**: walking holds, `steady_mask`, every foot more than 0.45 m from the trench centre line.

## Bottom line

- **The −0.20 is real for this checkpoint and env seed.** Pilot-2 and T* get the same tile and d on all 100
  env_index. Pilot-2 falls where T* does not in 21 episodes; the reverse happens in 1. Exact McNemar p = 1.1e-5;
  paired SE 0.043. 37 of pilot-2's 38 falls have a loaded foot in the trench in the last second.
- **The loss sits in one band:** tile d 0.2–0.3, a 0.14–0.19 m wide, 0.12–0.17 m deep slot (falls 29 / 34 vs
  16 / 34). There is a smaller loss at d 0.1–0.2 (8 vs 2) and none below 0.1 (1 vs 0).
  - On deeper trenches (d 0.3–0.6, full band) the two teachers are equal, or pilot-2 is slightly better per drop.
  - Pilot-2 does **not** drop a foot into the trench more often: 12.1 vs 12.3 touchdowns on trench cells per
    episode.
  - What changed is survival after a drop. On d ≥ 0.2 tiles the per-drop hazard is 0.164 against 0.049. In lat_l
    on those tiles it is 0.227 against 0.075, and **it stays 5–8× higher when the onset state is matched** (same
    number of supporting feet, same body tilt).
  - Most of the fatal drops are rear feet during lat_l (RL / RR 27 of 38, against 7 of 18 for T*).
- **The corridor slack plays no part on trench tiles.** It cannot fire there in training or in eval:
  - the predicate reads only blocker kinds 7 / 8;
  - the eval trench rasters hold no blocker cell, and the eval env carries no slack key;
  - in training the trench column (10) is 6 columns, about 60 m, from the chests / walls columns (16 / 17), while
    the corridor reaches at most ≈ 2.4 m from the root.
- **Training changed the gait, not the stride.** On clean ground, pilot-2 against T*:
  - +8 % touchdowns per foot per second (0.96 vs 0.89);
  - a stride no longer (−0.007 m, not significant);
  - the body 1.6 cm higher, with less tilt (0.088 vs 0.107 rad);
  - duty 0.498 vs 0.506, and 3 % closer to the commanded speed.

  Pilot-1 shows the same taller, higher-cadence posture (+1.8 cm, +0.04 touchdowns / s), but walks 2 % slower.
  On identical states, the two networks do not differ more at a drop than on clean ground. The regression looks
  like a closed-loop effect of the shifted gait, not a different drop reflex.
- **B4 + loc never trained the band that regressed.**
  - The pilot-2 trench column's 250-it mean level stayed between 0.92 and 1.42, i.e. d ≤ 0.16: gaps ≤ 0.12 m and
    depths ≤ 0.10 m.
  - Its own failure share rose from 0.35 to 0.42 over the run, at a flat level.
  - The regressed band, d 0.2–0.3, is B4 level 2 and above. That is today's level-0 trench, the "plausible foot
    trap" B4 was built to step around.
- **Pilot-1 is not measured where pilot-2 regressed.** It has no low-band rows. On the full-band trench neither
  pilot regresses: both 0 / 100, and pilot-1 lasts +0.12 / +0.46 s and pilot-2 +0.24 s longer than T*. So it is
  not known whether this is a site-training effect (both pilots) or comes from pilot-2's three keys.
- **For continuing the pilot-2 config:**
  - the trench regression is not a corridor side effect, so it does not argue against the corridor;
  - but the pilot-2 trench curriculum gives no training signal at the depth where the skill was lost, and its
    trend is the wrong way. Continuing unchanged is not expected to repair it (medium-low confidence; no rollout
    beyond 2000 its exists);
  - a cheap eval-only check would separate the causes (§8).

## 1. Is the −0.20 robust?

Paired on env_index, es1 (`trench_anatomy.json` `pairs`, `trench_regression.json` `paired_falls`):

| row | pilot-2-only falls | T\*-only | both | neither | completion diff (paired SE) | McNemar p |
|---|---|---|---|---|---|---|
| trench d 0–0.3 | **21** | **1** | 17 | 61 | **−0.20 (0.043)** | **1.1e-5** |
| trench d 0.3–0.6 | 1 | 1 | 98 | 0 | 0.00 (0.014) | 1.0 |
| ledge_down d 0–0.3 | 6 | 2 | 1 | 91 | −0.04 (0.028) | 0.29 |
| ledge_down d 0.3–0.6 | 16 | 8 | 65 | 11 | −0.08 (0.049) | 0.15 |
| field_hard | 5 | 9 | 3 | 83 | +0.04 (0.037) | 0.42 |

- `same_tile_and_d` is 100 / 100 on every site pair. T*'s full-band trench row at code 525161a7 (SITE9) equals its
  step-6 row (SITE6) in every per-episode quantity (`t9_vs_t6`), so the T* baseline is stable.
- The memory note on eval class flips puts their effect at ≤ ±0.04 completion (a ULP-level force report). It cannot
  produce 21:1.
- **Not measured:**
  - es2 (only es1 low-band rows exist);
  - a second training seed;
  - any other pilot-2 checkpoint.

  So "robust" means robust for model_27991 on es1, not yet across seeds.
- **Ledge_down low band:** the same sign, but not significant on its own.
  - Pilot-2 approaches its fatal ledge faster: 0.34 vs 0.28 m/s over the 1 s ending 0.5 s before the fall on
    d 0.3–0.6, at a commanded 0.25.
  - It walks 4.4 % closer to command on ledge_down d 0–0.3 clean ground (paired +0.044, SE 0.003).
- **field_hard:** R1's +0.04 is 5:9 discordant, inside the noise.

**Where the falls are, by tile d** (trench d 0–0.3; `trench_anatomy.json` `by_d`):

| tile d | n | pilot-2 falls | T\* falls | design gap / depth (B4) |
|---|---|---|---|---|
| 0.0–0.1 | 33 | 1 | 0 | 0.05–0.10 / 0.03–0.08 m |
| 0.1–0.2 | 33 | 8 | 2 | 0.10–0.14 / 0.08–0.12 m |
| 0.2–0.3 | 34 | **29** | **16** | 0.14–0.19 / 0.12–0.17 m |

The realised gap on the 0.08 m grid matches the design on average. The ray-mean gap is 0.102 / 0.143 / 0.195 m at
d 0.1 / 0.2 / 0.3, and the dumped trench depths are within 6.7 mm of the B4 design on all 200 tiles
(`trench_ring_quantization.json`).

## 2. How the falls happen

Trench d 0–0.3, es1 (`trench_anatomy.json`, `trench_crossing.json`):

| | pilot-2 | T\* |
|---|---|---|
| falls / of which a loaded trench foot in the last 1 s | 38 / 37 | 18 / 16 |
| tilt at the end > 0.49 rad; hip force > 500 N | 33; 0 | 15; 0 |
| hold at the fall | lat_l 25, diag 8, fwd 2, back 2, turn 1 | diag 10, lat_l 6, back 1, turn 1 |
| the 21 pilot-2-only falls, by hold | lat_l 13, diag 5, back 2, turn_l90 1 (tile d mean 0.21) | – |
| foot of the last trench touchdown before the fall | RL 18, RR 9, MR 7, FL 2, ML 2 | RL 7, MR 6, FR 3, ML 2 |
| last trench touchdown → end (s), median | 0.67 | 0.73 |
| root speed over the 1 s before that touchdown (cmd) | 0.247 (0.224) m/s, SE 0.013 | 0.222 (0.220), SE 0.020 |
| trench touchdowns per episode, all / lat_l | 12.1 / 5.1 | 12.3 / 4.4 |
| lat_l steps with a loaded foot in the trench | 0.43 | 0.29 |
| lat_l trench drops by foot (RL, RR, MR, ML, FR) | 276, 124, 97, 75, 49 (rear 0.64) | 242, 23, 130, 29, 92 (rear 0.51) |
| root radius at the end of fwd (m) | 1.947 | 1.982 (paired −0.034, SE 0.011) |

**The mechanism.**
- At the end of fwd the front feet are already past the ring (lead foot radius 2.56 / 2.62 m, ring at 2.4 m).
- During lat_l the ring sweeps diagonally under the body, so the middle and then the rear legs meet it.
- Pilot-2's falls happen there, mostly when a rear foot goes in.
- T* drops its rear feet less often (RR 23 vs 124 in lat_l) and survives the drops it makes.
- The end-of-fwd position does not explain the gap. Within d ≥ 0.2, pilot-2's fall rate is 0.72–1.0 in every
  end-of-fwd radius bin, against 0.33–0.67 for T* (`trench_crossing.json` `pooled_by_fwd_end_r`).
- The approach speed is about 11 % higher for pilot-2, which is within its SE. It is not the main factor.

## 3. Same exposure, a higher hazard per drop

Per-drop hazard, trench d 0–0.3 es1 (`trench_void_events.json`, `trench_void_strata.json`):

| | pilot-2 | T\* |
|---|---|---|
| all drops: n, hazard | 1422, 0.063 | 1427, 0.026 |
| d ≥ 0.2: n, hazard | 433, **0.164** | 634, **0.049** |
| d ≥ 0.2, lat_l: n, hazard | 233, **0.227** | 228, **0.075** |
| d ≥ 0.2, lat_l: other loaded clean feet at onset (mean) | 2.04 | 2.47 |
| d ≥ 0.2, lat_l: body tilt at onset (rad) | 0.163 | 0.128 |
| d ≥ 0.2: loaded time in the trench (s), mean | 0.47 | 0.51 |
| d ≥ 0.2: pad below its stance height (m), mean | 0.114 | 0.108 |

**Hazard by tile d:**

| tile d | pilot-2 | T\* |
|---|---|---|
| 0.10–0.15 | 0.018 | 0.000 |
| 0.15–0.20 | 0.036 | 0.016 |
| 0.20–0.25 | 0.071 | 0.010 |
| 0.25–0.31 | **0.338** | **0.087** |

**Hazard with the onset state matched** (d ≥ 0.2, all holds):

| onset state | pilot-2 (n) | T\* (n) |
|---|---|---|
| 2 other feet loaded | 0.121 (182) | 0.016 (248) |
| 3 other feet loaded | 0.071 (113) | 0.019 (213) |
| tilt 0.12–0.20 rad | 0.097 (113) | 0.012 (168) |
| tilt 0.20–0.30 rad | 0.26 (104) | 0.045 (67) |
| tilt > 0.3 rad | 0.82 (39) | 0.79 (29) |

**On deeper trenches the gap closes or reverses.** Per-drop hazard pilot-2 / T*:
- d 0.3–0.6: 0.42 / 0.50;
- full band: 0.88 / 0.92;
- pilot-1 / T* on the full band: 0.97 / 0.92.

**Reading.** Pilot-2 does not find the trench more often. It recovers worse from a foot in a 12–17 cm slot, and
it starts each drop with slightly less support and more tilt. Below about 0.3 rad of tilt the matched hazards still
differ 5–8×, so the onset state is not the whole story. Above about 0.2 m depth both teachers fall regardless.

This matches `curriculum2.md` (same directory, another angle): it places the policy's fall cliff at 0.12–0.17 m
and moved shallower than T*'s.

## 4. Did training shift the gait toward faster or longer strides?

Clean-ground walking gait, paired on env_index (`trench_anatomy.json` `rows.*.gait_*`, `pairs.*.diff_*`):

| quantity | trench d 0–0.3: pilot-2 / T\* (paired diff, SE) | field_hard: pilot-2 − T\* | full-band trench: pilot-1 − T\*, es1 / es2 |
|---|---|---|---|
| touchdowns per foot per s | 0.959 / 0.888 (+0.071, 0.017) | +0.026 (0.009) | +0.047 / +0.041 (0.02) |
| stride (m) | 0.168 / 0.176 (−0.007, 0.006) | +0.000 (0.003) | +0.006 / +0.024 (0.007) |
| swing apex above the stance height (m) | 0.033 / 0.035 | −0.000 | +0.002 / +0.006 |
| duty (loaded share) | 0.498 / 0.506 | – | – |
| speed / command | 0.978 / 0.950 (+0.029, 0.004) | +0.015 (0.007) | −0.025 / −0.020 (0.005) |
| root height above the feet's terrain (m) | 1.113 / 1.097 (+0.016, 0.0007) | +0.009 | +0.018 / +0.018 (0.001) |
| body tilt (rad) | 0.088 / 0.107 | – | – |

- **Not longer strides.** Pilot-2 steps more often with the same stride, stands taller, tilts less, and follows the
  speed command more closely (slightly faster).
- **The taller posture and higher cadence are shared with pilot-1.** The faster walking is pilot-2's own (pilot-1
  is slower than T*).
- **Counterfactual on identical states** (`trench_cf_actions.json`). Both networks were run on both teachers' bank
  states; each network reproduces its own clipped bank action to ≤ 1.8e-6.
  - Mean |a_pilot2 − a_T\*| on drop states is 0.12–0.23 per joint group, against 0.14–0.25 on clean walking.
  - On drop states the dropped leg's signed difference (femur-tibia +0.08 / +0.11) equals the other legs'
    (+0.06 / +0.11) and the clean-ground offset (+0.06 / +0.12).
  - So the two policies differ by a global offset (femur-tibia, which fits the taller stance), not by a
    drop-specific reflex.
  - This is a one-step comparison; it cannot show the closed-loop recovery, which is where the hazard differs.

## 5. Does the corridor slack or its predicate trigger on trench rows?

**No, and it cannot.**

- **The predicate is blocker-only.** `site_task_math.corridor_flags` → `blocked_from_kinds` / `yaw_from_kinds` test
  `BLOCKER_KINDS = (7, 8)` only (`site_task_math.py:94-95, 403-408, 483-511`). No height, void or trench kind enters.
  The latch also needs a blocker cell within 1.96 m (`LATCH_RADIUS_M`).
- **Eval trench rows.**
  - The dumped kind rasters hold only kinds {0, 2}, with 0 blocker cells, on all three trench rows for both teachers
    (`site_rec/layers.npz`).
  - The rows' env (`site_rec/meta.json` `krabby_env`) carries only `KRABBY_SITE_DIFF`, `KRABBY_SITE_LADDER`
    (low band) and `KRABBY_SITE_MIX`: no SLACK, SLACK_GEOM, PROMOTE_RULE or CRITIC_OBS.
  - The policy observation does not read the slack anyway: the critic group is unarmed in pilot-2.
- **Training.**
  - `params/env.yaml` lists the sub-terrains in the default mix order. IsaacLab assigns column j to the first
    cumulative proportion above j / 20 + 0.001 (`terrain_generator.py:245`). So trench is column 10 (neighbours:
    pits 9, ledge_down 11), and chests / walls are columns 16 / 17.
  - The lookup is seam-aware (`site_raster.layer_under`), but the corridor samples reach at most knee radius
    (≤ 1.23 m) + 0.16 + 0.5 m lead along the command, and 1.4 m across. The yaw disc is 1.61 m.
  - A trench-tile robot would need to be about 50 m off its tile to sample a blocker cell. A 40 s episode at
    ≤ 0.35 m/s covers ≤ 14 m.
- **Not excluded:** the corridor's *global* effect on the shared policy through the blocker tiles (10 % of
  columns). Only an ablation, or pilot-1 low-band rows (§8), would separate it from B4 and loc.

## 6. What pilot-2's trench column trained on

250-it bins of the tfevents (`trench_regression.json` `training_bins_250its`). The first bin is depressed by the
resume's short episodes (mean episode length 793 → 1612 steps).

| | pilot-2 (B4 + loc) | pilot-1 (today's ladder, CROSS rule) |
|---|---|---|
| trench level | 1.00, 1.25, 1.38, 1.42, 1.32, 1.40, 1.14, 0.92 | 0.74, 0.48, 0.68, 0.38, 0.36, 0.44, 0.23, 0.21 |
| trench depth (`site_metres`) | 0.082 → 0.104 → 0.078 m | not logged (≈ 0.10–0.13 m from the level) |
| trench fail share | 0.348, 0.373, 0.377, 0.385, 0.397, 0.404, 0.418, **0.422** | 0.542, 0.579, …, 0.550 |
| trench crossed share | 0.222 → 0.385 | 0.137 → 0.323 |
| fail share, other kinds, first → last bin | flat 0.151 → 0.208, pits 0.160 → 0.331, snags 0.215 → 0.380, ramps 0.144 → 0.256, field_dense 0.169 → 0.394 | flat 0.121 → 0.226, snags 0.208 → 0.346, terraces 0.320 → 0.429, field_dense 0.188 → 0.310 |

Geometry per level (`trench_ring_quantization.json`):
- **B4:** L0 0.05 / 0.03 m, L1 0.10 / 0.08 m, L2 0.15 / 0.13 m, L3 0.21 / 0.19 m (gap / depth).
- **Today's ladder:** L0 0.15 / 0.10 m, L1 0.18 / 0.14 m.

What this means:
- The pilot-2 column trained at d ≤ 0.16 on average: gaps ≤ 0.12 m and depths ≤ 0.10 m. Per-env levels are not
  logged, so some envs could have touched L2.
- The regressed band (d 0.2–0.3) is B4 L2 and above, which equals today's L0 (0.15 / 0.10 m) and L1.
- That is where pilot-1's trench column spent its run (today's L0–L1). Pilot-1 then failed 54–58 % of those training
  episodes.
- Pilot-2's own-rung failure share rose by 0.05 from bin 2 to bin 8 while the level ended lower. Its trench skill
  did not improve even on its own rung.
- Rising fail shares on most kinds in both pilots are partly level-driven (flat and field levels climbed to 4.6–5.9),
  so they are not clean skill losses. The pilot-2 trench column is the clean case: its level did not rise, and its
  fail share did.

## 7. Is it a training-distribution effect also seen in pilot-1?

- **The full-band trench row (SITE7_pilot vs SITE6_tstar) cannot show it.** Both fail 100 / 100 on es1 and es2. Per
  drop, pilot-1 0.97 vs T* 0.92. Pilot-1 lasts +0.12 s (SE 0.12) / +0.46 s (SE 0.10) longer; pilot-2 vs T* on the
  same row: +0.24 s (SE 0.18) (`trench_crossing.json` `pairs`).
  - Hazard falls where only one teacher has one: pilot-1 14 / 15 vs T* 4 / 4; pilot-2 13 vs T* 4.
  - The full band sits beyond both teachers' cliff, so a shallow-band regression would not show there.
- **Pilot-1 on the low band: not measured** (no SITE7_pilot low-band row exists).
- **What the two pilots share:** the taller stance (+1.6 / +1.8 cm) and the higher cadence. The 2000 its of site
  training both started from T* seed 19.
- **What differs:**
  - pilot-2 walks 3–4 % closer to command; pilot-1 walks 2 % slower than T*;
  - pilot-1 trained on the regressed geometry (today's L0–L1); pilot-2 trained on shallower slots.
- **So whether pilot-1 also lost the 12–17 cm slot is open.**
  - If it did, the cause is site training in general (the posture / cadence shift, the hazard mix).
  - If not, the cause is in pilot-2's keys (B4's shallow rung, the loc rule, or the corridor's global effect).

## 8. What this implies for continuing with the pilot-2 config

- **Not a corridor defect.** The trench regression gives no reason to remove the corridor geometry; its predicate
  cannot touch trench tiles (§5).
- **The curriculum does not reach the lost band** (medium confidence).
  - Under B4 + loc the trench column sat at L0–L1 (d ≤ 0.16) for 2000 its, with no upward trend in the last
    1000 its (1.32 → 0.92).
  - Its own-rung failure share is rising.
  - The regressed geometry (B4 L2+, 0.12–0.17 m deep) gets little or no training under that rung.
  - So a longer run at the same config has no visible path back to T*'s shallow-trench skill, and the trend points
    the other way (medium-low confidence: no rollout past 2000 its exists).
- **The pattern is "blind drop tolerance down, field up".** Trench (significant) and ledge_down (two
  non-significant −0.04 / −0.08) moved against T*, with faster ledge approaches. field_hard moved +0.04, which is
  not significant either.
  - Under v1 the policy barely uses the scan on trenches (`results/stop1/diag/primary.md` §e: IG scan share 0.0071–0.0075
    on trench states; 0.3 m ray pitch). So this is blind gait robustness, not perception.
- **Cheap discriminators, all eval-only.** Each row records ≈ 3 min of rollout (`site_rec/meta.json`
  started → ended), plus Kit start. They are your call; none is run:
  1. pilot-1 `SITE7_pilot/model_27991.pt` on `site_trench_d00_03__omni` (and `ledge_down_d00_03`) at code_sha
     525161a7. This separates site training in general from pilot-2's three keys;
  2. es2 of the pilot-2 / T* d 0–0.3 trench pair (replication);
  3. pilot-2 `model_26500` / `model_27000` on the same row (does the gap grow with iterations?).
- **If the regression is site-generic,** a training-side remedy would have to put real 0.12–0.17 m slots back into
  the trench column's distribution. For example, B4 could stop flattening the trench below today's L0, or a share
  of envs could sit at fixed L2–L3. That is a spec / product decision for the re-plan, not taken here.

## Not checked / not measured

- es2 and any second training seed for the low-band rows; intermediate pilot-2 checkpoints.
- Pilot-1 low-band rows (they do not exist).
- Per-env trench levels in training (only per-kind means are logged).
- Per-kind fail shares at a fixed level.
- The closed-loop cause of the per-drop hazard gap. The one-step counterfactual rules out only a drop-specific
  reflex difference. Leg-extension reserve and joint limits at drop onset were not measured.
- The corridor's indirect effect on gait through the blocker tiles (needs an ablation).
