# STOP 1b diagnosis, curriculum angle: why trench and ledge_down did not climb

CPU only (`CUDA_VISIBLE_DEVICES=""`, no Kit). Written 2026-10-29. Files are written only under `results/stop1b/diag/`,
plus scratch npz dumps in the session scratchpad. Inputs:
- pilot-2 `logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2` and pilot-1 `..._03-14-29_SITE7_pilot`
  (tfevents);
- the es1 rows under `outputs/site_teacher/rows/lr/{SITE7b_pilot2,SITE9_tstar}`;
- `results/replan/t1_null_replay.json` and `fstar_rules_product.json`;
- `pilot2_lines.json` (`5762766f…`) and `results/stop1b/stop1b_read.json`.

Counts are A2's zero-filled tags, summed × 24 (`readout.Telemetry.count`). Up / down are the masks before the
level-0 clip.

| script (`diag/scripts/`) | output (`diag/`) |
|---|---|
| `cur2_tb_dump.py` | scratch npz files of every tfevents scalar |
| `cur2_telemetry.py`, `cur2_tables.py` | `curriculum2_telemetry.json` |
| `cur2_eval_depth.py` | `curriculum2_eval_depth.json` (fall against the episode's own tile depth) |
| `cur2_null_shift.py` | `curriculum2_null_shift.json` (the T1 null chain with the skill curve shifted) |
| `cur2_weight_change.py` | `curriculum2_weights.json` |

## Verdict

**Mostly skill, not mechanism.** The ladder and the promotion rule behave as replayed. Each column finds its frontier
and sits there. The frontier is shallow because the policy has a fall cliff at about 0.12–0.17 m. The policy did not
move that cliff deeper in 2000 iterations; it moved it shallower than T*'s. T1 was set behind that cliff: the pinned
null chain meets T1 in **0 / 4000** replicas on both kinds.

- **"M missed: trench" is a coin flip, not evidence that the mechanism failed.** Under the same null chain, M is met
  in only 0.53–0.54 of replicas on trench (0.92–0.94 on ledge_down). M's level ≥ 1.0 clause sits on the null's mean
  level of 1.02.
- **v1 obs is not the main limiter at the frontier.**
  - Ledge_down's frontier (0.06–0.15 m drops) is below the 0.21 m depth saturation, and an edge is visible at any ray
    pitch. Ledge_down still did not improve; it regressed.
  - Only the trench has a v1-specific argument: B4's level 0–2 slots are 0.05–0.15 m wide against a 0.3 m ray pitch.
- **Prediction for step 8.** The chain reaches its stationary state within the pilot, so 8000 its instead of 2000
  changes nothing by itself (null: 0.083 → 0.082 m on trench, 0.077 → 0.077 m on ledge_down).
  - The columns reach T1-type metres only if the hazard fall curve moves deeper by about 0.10 m (ledge_down) or
    0.13–0.15 m (trench).
  - They reach the primaries' band (≥ 0.33 m trench) only with about 0.25 m of skill gain.
  - The evidence that v2 from c6x can do that is not in this campaign.

## 1. Level and realised-metre trajectories (pilot-2 B4 / pilot-1 old ladder)

Window means of `site_level/<kind>` and `site_metres/<kind>` (`curriculum2_telemetry.json` → `trajectories`).
Pilot-1's metres are its mean level on the old ladder (`readout.level_to_m`).

| kind (envs) | level its 0–20 | 500–750 | 1000–1250 | 1500–1750 | 1900–2000 | max (it) | metres 0–20 | metres 1900–2000 | pilot-1 level end / metres end |
|---|---|---|---|---|---|---|---|---|---|
| trench (12) | 1.17 | 1.38 | 1.32 | 1.14 | **0.87** | 1.83 | 0.090 | **0.075** | 0.14 / 0.105 |
| ledge_down (13) | 1.44 | 1.45 | 1.31 | 0.65 | **1.11** | 2.08 | 0.076 | **0.063** | 1.20 / 0.090 |
| pits (26) | 0.80 | 0.79 | 0.56 | 0.55 | 0.63 | 1.00 | 0.067 | 0.059 | 0.01 / 0.100 |
| ledge_up (13) | 1.35 | 1.55 | 1.06 | 1.02 | 1.06 | 1.77 | 0.065 | 0.055 | 0.69 / 0.069 |
| terraces (12) | 1.00 | 0.66 | 0.68 | 0.55 | 0.55 | 1.15 | 0.042 | 0.032 | 0.21 / 0.054 |
| snags (13) | 1.08 | 1.26 | 1.01 | 0.88 | 0.89 | 1.62 | 0.042 | 0.038 | 0.71 / 0.043 |
| straddle (12) | 0.91 | 0.44 | 0.21 | 0.24 | 0.25 | 0.92 | 0.115 | 0.060 | 0.00 / 0.150 |
| rubble (13) | 0.85 | 1.45 | 1.02 | 1.21 | 1.06 | 1.85 | 0.044 | 0.049 | 0.82 / 0.068 |
| ramps (12) | 1.08 | 2.47 | 3.05 | 2.59 | 2.16 | 3.33 | – | – | 2.31 / – |
| chests (13) | 1.15 | 4.39 | 5.23 | 5.21 | 5.22 | 5.85 | – | – | 0.91 / – |
| walls (13) | 1.33 | 4.73 | 4.23 | 5.20 | 5.16 | 6.38 | – | – | 1.29 / – |
| flat (52) | 1.05 | 6.05 | 5.23 | 5.30 | 5.86 | 6.76 | – | – | 5.51 / – |

- **No hazard kind climbed.** Every CROSS / VOID column ends at levels 0.25–1.11. The exception is ramps, which
  peaked at 3.05 around its 1000–1250 and fell back to 2.16, ending below pilot-1's 2.31.
- **Blockers climbed** (B2), from ≈ 1 to a loop-back-saturated ≈ 5.2. They behave like flat / fields, as PLAN_rev1 B2
  predicted.
- **B4 / loc keep the hazard columns off the floor** in levels (pits 0.01 → 0.63, straddle 0.00 → 0.25, trench
  0.14 → 0.87). In metres every hazard column is **shallower than pilot-1's**: trench 0.075 vs 0.105 m, straddle
  0.060 vs 0.150 m. The old floor (trench 0.10 m) forced pilot-1 onto deeper geometry. B4's frontier is where
  pilot-2's own skill puts it.

## 2. Promotion counts (pilot-2, whole run and per 500-it window)

Rates are per episode end (`counts_pilot2`). "Clipped" is an estimate of the down votes that did not move a level.
It is computed as (level-sum change − net votes) over the run, from 5-it window edges, so it is approximate.

| kind | ends | fail | crossed | up | down | held | vote rate | up share | drift / ep | down per fall | clipped downs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trench | 382 | 0.42 | 0.38 | 0.31 | 0.33 | 0.36 | 0.64 | 0.49 | −0.016 | 0.78 | ≈ 4 of 126 |
| ledge_down | 424 | 0.42 | 0.35 | 0.33 | 0.40 | 0.27 | 0.73 | 0.45 | −0.068 | **0.95** | ≈ 24 of 170 |
| pits | 750 | 0.33 | 0.25 | 0.22 | 0.29 | 0.49 | 0.51 | 0.43 | −0.073 | 0.89 | ≈ 54 of 218 |
| ledge_up | 404 | 0.37 | 0.34 | 0.29 | 0.34 | 0.37 | 0.63 | 0.46 | −0.045 | 0.92 | ≈ 13 |
| terraces | 393 | 0.35 | 0.28 | 0.25 | 0.32 | 0.44 | 0.56 | 0.44 | −0.069 | 0.91 | ≈ 24 |
| snags | 404 | 0.38 | 0.31 | 0.24 | 0.33 | 0.43 | 0.57 | 0.43 | −0.084 | 0.86 | ≈ 33 |
| straddle | 386 | 0.46 | 0.30 | 0.22 | 0.37 | 0.41 | 0.59 | 0.38 | −0.148 | 0.80 | ≈ 50 of 143 |
| rubble | 377 | 0.31 | 0.27 | 0.23 | 0.28 | 0.49 | 0.51 | 0.45 | −0.053 | 0.91 | ≈ 22 |
| ramps | 331 | 0.26 | 0.27 | 0.23 | 0.20 | 0.56 | 0.44 | 0.53 | +0.030 | 0.79 | ≈ 5 |
| chests / walls | 376 / 356 | 0.35 / 0.29 | – | 0.63 / 0.70 | 0.35 / 0.29 | ≈ 0.01 | 0.98 / 0.99 | 0.64 / 0.70 | +0.28 / +0.40 | 1.00 | loop-backs |
| flat | 1397 | **0.21** | – | 0.75 | 0.21 | 0.04 | 0.96 | 0.78 | +0.54 | 1.00 | loop-backs |

**Per level band.** Hazard kinds have no per-level count tags, so exact up / down / held by band is **not measured**.
`ecological_level_bands_pilot2` instead bins iterations by the column's mean level; read it as low confidence.

| band | trench fail | ledge_down fail |
|---|---|---|
| 0.5–1 | 0.39 (n 67) | 0.44 (n 94) |
| 1–1.5 | 0.41 (n 258) | 0.40 (n 181) |
| 1.5–2 | 0.47 (n 57) | 0.44 (n 124) |

Columns sitting near level 0 still fail well above flat (0.21): pits 0.43 (n 142), straddle 0.46 (n 326), snags 0.40,
ledge_down 0.32, terraces 0.26. Blockers do have exact per-level tags (`blocker_by_level_pilot2`); the second half has
ends at every level 0–9.

**A fall rate that rises over the run.**

| | its 250–1000 | its 1000–2000 |
|---|---|---|
| flat column, fail per 250-it window | 0.13–0.18 | 0.21–0.34 |
| flat column, mean level | about 5–6 | about 5–6 |
| `Episode_Termination/crab_failure` | 0.25–0.30 | 0.35–0.39 |
| fields | 0.15–0.42 | 0.32–0.53 |

The rise is on every column, at constant level. It shows in the hazard columns as their late slide: trench 1.4 → 0.87,
ledge_down 1.5 → 0.65 → 1.1. Its cause is **not checked**. The noise std rises 0.802 → 0.813, and the applied LR is a
constant 1.9e-5.

## 3. Does loc behave as replayed? (null replay vs real telemetry)

The real columns sit inside the pinned null chain's band. The null chain is the PRODUCT loc rule on the PRODUCT B4
ladder with no skill gain (`results/replan/t1_null_replay.json`, `curriculum2_telemetry.json` → `null_vs_real`):

| | trench real | trench null (12 envs) mean (p05–p95) | ledge_down real | ledge_down null (13 envs) |
|---|---|---|---|---|
| last-100 metres | 0.075 | 0.083 (0.065–0.102); z −0.66 | 0.063 | 0.076 (0.058–0.095); z −1.15 |
| last-100 level | 0.87 | 1.02 (0.65–1.39) | 1.11 | 1.44 (0.98–1.94) |
| votes, its 1700–2000 | 40 | 36 (28–44) | 41 | 40 (32–49) |
| up share, its 1700–2000 | 0.50 | 0.48 (0.38–0.58) | 0.49 | 0.48 (0.38–0.59) |
| share of replicas meeting T1's line | **FAIL** | **0.000** | **FAIL** | **0.000** |
| share meeting M | missed | **0.525–0.543** | met | 0.92–0.94 |

Whole-run rates compared with the null's per-level table at the run's mean level (≈ 1.23–1.24):

| | trench real | trench null | ledge_down real | ledge_down null |
|---|---|---|---|---|
| fail | 0.42 | ≈ 0.47 | 0.42 | ≈ 0.38 |
| up | 0.31 | ≈ 0.29 | 0.33 | ≈ 0.33 |
| down | 0.33 | ≈ 0.34 | 0.40 | ≈ 0.29 |

So the trench sits where the null puts it. Ledge_down sits about one null SD lower, for two reasons:

- **Loc exempts fewer real falls than replayed.** Real ledge_down falls vote down 0.95 of the time, against ≈ 0.74 in
  the null at level 1. Ledge's vote zone is r_end ≥ 1.7 − 1.2 = 0.5 m (`site_task_math.L_REACH_M`,
  `HAZARD_INNER_R_M`), and real falls almost never come after a crossing (failed 0.42, down 0.40). The null's
  "hazard-independent fall at a uniform time" share overstates how many training falls hold. On the trench the
  numbers are 0.78 real against ≈ 0.70.
- **The late, policy-wide fall rise** (section 2).

At the null's ≈ 0.74, ledge_down would have had about +0.09 more held falls per episode, which is more than its
−0.068 drift. That is worth perhaps 0.5–1 level (0.02–0.04 m), not the 0.085 m T1 needed. This is arithmetic, not
replayed.

**F\* margins** (`fstar_loc`; loc, q 0.85, against pilot-2's whole-run flat fail of 0.211):

| kind | F\* | margin over flat |
|---|---|---|
| trench | 0.558 | +0.35 |
| ledge_down / ledge_up | 0.472 | +0.26 |
| straddle | 0.524 | +0.31 |
| snags | 0.456 | +0.25 |
| terraces | 0.339 | +0.13 |
| pits / rubble / ramps | 0.337 | +0.13 |

Every margin is positive, so the floor no longer pins the columns for hazard-independent falls (pilot-1's problem). The
columns stop where **hazard-caused** falls make p_up = p_down. F\* does not measure that (PLAN_rev1 P2-5).

**Stall monitor.** The vote-share clause is uninformative at a frontier. At an interior frontier p_up ≈ p_down, so
the "up share < 0.5" clause is a coin flip. Trench read 0.54 and did not fire; ledge_down read 0.33 and fired. Near the
floor, the clipped downs push the share below 0.5 at equilibrium (straddle 0.38, pits 0.43), so it fires there. The
metres clause carries the information (`stop1b_read.json` → `stall`).

## 4. Skill: the fall cliff on the eval rows, by the episode's own tile depth (pilot-2 vs T*, paired tiles)

The U2 rows give a per-episode tile d (`site_rec/layers.npz` `tile_d`; same seed, same tiles for both policies). This
reads skill at B4 levels 0–5 directly: 80-s eval schedule, 0 kg (`curriculum2_eval_depth.json`).

| row | depth / drop (m) | B4 level | T\* fall | pilot-2 fall | paired Δ (SE); pilot-2-only / T\*-only falls |
|---|---|---|---|---|---|
| trench d 0–0.1 | 0.031–0.074 | 0–0.9 | 0.00 | 0.03 | +0.03 (0.03); 1 / 0 |
| trench d 0.1–0.2 | 0.080–0.123 | 0.9–1.8 | 0.06 | **0.24** | **+0.18 (0.08); 7 / 1** |
| trench d 0.2–0.3 | 0.125–0.168 | 1.8–2.7 | 0.47 | **0.85** | **+0.38 (0.08); 13 / 0** |
| trench d 0.3–0.6 | 0.171–0.308 | 2.7–5.4 | 0.97–1.00 | 0.97–1.00 | 0 |
| ledge_down d 0–0.2 | 0.021–0.090 | 0–1.8 | 0.00–0.03 | 0.00 | ≈ 0 |
| ledge_down d 0.2–0.3 | 0.091–0.124 | 1.8–2.7 | 0.06 | **0.21** | **+0.15 (0.07); 6 / 1** |
| ledge_down d 0.3–0.4 | 0.126–0.158 | 2.7–3.6 | 0.30 | **0.58** | **+0.27 (0.11); 12 / 3** |
| ledge_down d 0.4–0.6 | 0.163–0.229 | 3.6–5.4 | 0.88–1.00 | 0.85–1.00 | ≈ 0 |
| primaries d 0.6–1 | trench ≥ 0.31; drop ≥ 0.23 | ≥ 5.4 | 1.00 | 1.00 | 0 |

- **There is a sharp cliff.** T* falls in under 10 % of episodes up to ≈ 0.12 m on both kinds, and in 97–100 % from
  ≈ 0.17 m (trench) or ≈ 0.20 m (ledge).
- **Pilot-2's cliff sits shallower** than T*'s, by roughly 0.03–0.04 m (trench) and 0.02–0.03 m (ledge), read from the
  bins. The regression is concentrated in exactly the band the columns trained on (B4 levels 1–3).
- So pilot-2's skill moved the wrong way over 2000 its.
- **The T1 lines sit at or behind T*'s cliff.** At trench 0.198 m T* falls 0.97; at ledge 0.148 m, 0.30–0.58. T1
  therefore demanded a cliff shift beyond T*.

**What skill shift would T1 have needed?** The pinned null chain was re-run with the fall-vs-depth curve shifted Δ m
deeper (`curriculum2_null_shift.json`, 400 replicas). Shares meeting T1 at 2000 its:

| Δ (m) | trench | ledge_down |
|---|---|---|
| 0 | 0 | 0 |
| 0.05 | 0 | 0.01 |
| 0.075 | 0 | 0.31 |
| 0.10 | 0.04 | 0.84 |
| 0.125 | 0.37 | 1.00 |
| 0.15 | 0.90 | 1.00 |

Every Δ gives the same result at 8000 its within ≤ 0.05 (the chain is stationary).

**Learning signal.**
- The scan encoder's first layer moved **3.4 %** on the true scan columns, against 3.2 % for pilot-1. The backbone
  moved 10.0 % against 10.1 % (`curriculum2_weights.json`). The pilot-2 changes did not make the warm start use its
  scan more.
- The applied LR is 1.9e-5 in both pilots (`context`).
- Training fail at matched (ecological) level bands is flat to rising from its 0–1000 to 1000–2000: trench band 1–1.5
  0.37 → 0.46, ledge_down 0.34 → 0.45.

## 5. B4's bottom rung: too easy or too hard?

- **Trench / ledge_down: about right.** In eval, levels 0–1.8 are easy for both teachers (0–6 % falls for T*, 0–24 %
  for pilot-2). In training the columns hover at levels 1–1.4, with up share ≈ 0.5 and few clipped downs (trench ≈ 4 of
  126). B4 did its job: there is a live frontier, not a floor. It cannot move the frontier, which is set by skill.
- **Pits, straddle, snags: still too hard at level 0 in training (ecological).** They fail 0.40–0.46 near level 0,
  against flat 0.21, and 25–35 % of their down votes are clipped at level 0. PLAN_rev1 "Not checked" predicted level 0
  "about the flat rate"; that prediction does not hold for these kinds. The cause (payload 0–180 kg, the random-command
  protocol, or the tile itself) is **not checked**. No eval row exists for those kinds at d < 0.6.

## 6. Mechanism, skill ceiling, or v1 obs?

| candidate | evidence | weight |
|---|---|---|
| promotion rule / ladder (mechanism) | real columns inside the null band on every M / T1 statistic; up share ≈ 0.5 with null vote counts; trench's M miss has null probability ≈ 0.47; loc exempts fewer falls than replayed on ledge_down (≤ ≈ 0.04 m effect, arithmetic) | **minor** |
| skill in 2000 its from T* (v1) | null meets T1 in 0 / 4000; eval cliff at 0.12–0.17 m for T*, pilot-2 shallower; training fail at matched level not falling; flat and field fall rate rising late; scan weights moved 3 % | **main** |
| v1 obs: scan pitch 0.3 m, depth saturates ≈ 0.21 m, look-ahead ≈ 0.6 m forward (`PLAN.md:25-27`), slicing leak (`diag/primary.md` §e) | saturation is above the frontier (0.06–0.17 m), so not binding there. Forward look-ahead is ≈ 2.7 s at 0.22 m/s (arithmetic). B4 trench slots at levels 0–3 are 0.05–0.21 m wide, below the 0.3 m pitch, so they are under-sampled (trench only). Ledge_down is resolvable in v1 at its frontier yet regressed too | **secondary; trench only** |

The v1 slicing leak (≈ 71 % of the scan encoder's effective input is prop-tail columns, STOP-1 `primary.md`) hits both
kinds. It cannot be separated from skill here.

## 7. What it predicts for the step-8 site stage (8000 its, v2, from c6x, no payload, site DR; PLAN step 8)

1. **Mechanism (high confidence).**
   - Blockers saturate at loop-back (≈ 5–5.5) while their training fail is ≲ 0.35.
   - Hazard columns reach their frontier within ≈ 10–20 decisions per env (pilot-2: ≈ 32 ends per env per 2000 its)
     and then track the policy's fall-vs-depth curve.
   - Stage length alone moves nothing: null 2000 vs 8000 its give 0.083 / 0.082 m (trench) and 0.077 / 0.077 m
     (ledge_down).
2. **Geometry.**
   - With no skill gain, trench and ledge_down sit at ≈ 0.06–0.10 m, and the primaries' band (levels ≥ 5.4) gets ≈ 0
     exposure.
   - T1-type metres need the fall curve ≈ 0.10 m (ledge) or 0.13–0.15 m (trench) deeper than pilot-1's.
   - Training on the primaries' band needs ≈ 0.25 m more (extrapolated ≈ 0.022–0.025 m per 0.025 m of Δ; not
     replayed).
   - Gate b at d 0.6–1 then reads 0 / 200 by floor unless v2 from c6x learns a skill neither pilot showed.
   - Confidence: medium. v2's 0.15 m pitch, the fixed slicing, no payload and a from-c6x start are all untested here,
     and the v1 warm start is a pessimistic proxy (`SYNTHESIS.md:150`).
3. **The early read (its 3000 / 6000).**
   - The informative statistic is the metres trajectory, and better still the U2-style fall-vs-depth curve.
   - M's up share will read ≈ 0.5 at any frontier, and the stall rule's vote clause is a coin flip there.
   - If the trench metres sit at ≤ 0.10 m at it 3000, the stationary chain says it will be there at 8000 unless the fall
     curve moves.
4. **Not predicted.** The site stage's baseline fall rate under site DR with no payload, which is the early-read fall
   line's job. The cause of pilot-2's late fall rise, and whether it recurs.

## Not checked / limits

- Exact per-level outcomes for hazard kinds (no per-level tags): the band table is ecological.
- Pilot-1 has no count tags. Its up shares come from the stale-averaged, pre-clip masks (shares only), and its fail /
  crossed values from the whole-run rings.
- No U2 rows exist for pilot-1 or for pits / straddle.
- The eval schedule (80 s, 0 kg) is not the training protocol (40 s, random commands, 0–180 kg), so the eval cliff is
  a skill read, not a training fall-rate model.
- The "clipped downs" column is an estimate from 5-it window edges.
- The null-shift sweep moves the whole null curve rigidly. Real gains could change its shape.
- Why pilot-2 regressed below T* on shallow trenches and ledges, and why every column's fall rate rose after it 1000:
  outside this angle.
