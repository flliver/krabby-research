# Probe C: promotion rule, bottom rung, level carry-over, stall monitor

CPU only, 2026-10-29. No Isaac, Kit or GPU work. No product code, campaign script, PLAN, CHARTER, thresholds file or
manifest was edited. The only outputs are in `results/replan/` (scripts in `results/replan/scripts/`).

| part | script | output |
|---|---|---|
| (1a) rule replay on eval episodes | `scripts/promo_replay.py` (+ `_patch_replay.py`, `table_replay.py`) | `promo_replay.json` |
| (1b) break-even fall rate F* | `scripts/fstar_rules.py` | `fstar_rules.json` |
| (1b) k-of-n window (B3') | `scripts/window_chain.py` | `window_chain.json` |
| (2) level-0/1 geometry, B4, byte equality | `scripts/stamp_levels.py`, `scripts/pits_count_seeds.py` | `stamp_levels.json`, `pits_count_seeds.json` |
| (2) blind footfall statistics | `scripts/gait_footfall.py` | `gait_footfall.json` |
| (4) stall monitor on the pilot | `scripts/stall_monitor.py` | `stall_monitor.json` |

## Bottom line

1. **B3 as worded is broken in a way the eval data shows directly.** Its causal form ("hold when the command never
   reached R") holds almost every real hazard fall. Robots fall at the rim (r 1.4-2.3 m) before the commanded path
   reaches R (3.1-4.1 m). On T*'s and the pilot's trench and ledge_down rows the vote fraction is 0.00, against 100 %
   falls. On pits it is 0.04 against 99.5 % falls. A column on a level it cannot do would **freeze** there: no
   promotion and no demotion. The level would neither sink to a learnable rung nor carry any signal.
2. **The fix is to localise the fall, not to test reach.** In **B3loc**, a fall votes down only if it ended within
   1.2 m (root to toe) of the hazard's inner radius and before crossing. On the eval rows it demotes every real
   hazard fall (drift −1.00 on trench, ledge_down and pits, the same as today). In the Monte Carlo it lifts the
   break-even rate for hazard-independent falls from **F* 0.25-0.44 (current) to 0.34-0.56 (q 0.85)**, against a
   flat fall rate of 0.227. F19's ratio-only rule is fall-blind: F* = 1, and it drifts **+0.94 to +1.00 on rows
   where 100 % of episodes fall**.
3. **A k-of-n window (B3') does not move F* when it is symmetric.** It only sharpens the response and costs about
   4× the episodes per level change (6.7-10.4 vs 1.6-2.4). An **asymmetric** window (up on 2 of the last 4 votes,
   down on 3 of 4) is a leniency dial: it adds about +0.11 to F* (B3loc: 0.45-0.67) and breaks even at an up-share
   of about 0.385.
4. **Level-0 trench is a plausible foot trap, and level-0 pits is the densest field on the ladder.** The trench
   slot is 0.16 m wide (p50 along rays) and 0.10 m deep, with vertical walls. The footpad is 0.057 m square, so it
   drops in fully. At T*'s flat-ground step (p50 0.46 m), ≈ 78 % of crossings put at least one pad fully in the
   slot. To get out, the foot must lift ≥ 0.10 m, and 48 % of T*'s real swings lift less than that. Pits level 0
   stamps **80-86 holes** (not 120), covering 0.25-0.27 of the band. 98 % of rays cross a pit, and the gaps are at
   the 0.16 m minimum.
5. **B4 (proposed) keeps every d ≥ 0.6 layer byte-identical.** It is a piecewise ladder: a new bottom value at
   d = 0, linear to the current value at d = 0.6, and the current expression verbatim above that. PIT_COVER goes
   from 0.05 at d 0 to 0.40 at d 0.6. On CPU, 2475 of 2475 layouts matched (11 kinds × 45 values of d in [0.6, 1]
   × 5 seeds, heights, all four layers and the tile record). Level-0 vertical features become 2-4 cm, inside the
   ±2.5 cm roughness the walker already handles at the flat fall rate.
6. **Terrain levels do not cross stage boundaries.** Every stage is a new process. Checkpoints hold no env state,
   and IsaacLab draws U{0,1,2} at construction. p3a and p3b therefore restart at the bottom with about 52 decisions
   per env. The minimal fix is a one-line knob for `max_init_terrain_level` (M1). M2, an exact per-column carry, is
   needed if a window is used.
7. **The stall monitor below would have fired at pilot iteration 700**, the first eligible read (≈ 0.42 GPU-h in).
   It fires on pits, trench, straddle, terraces, ledge_down, ledge_up, chests and walls, and on rubble at 1000. It
   never fires on flat, field_sparse, field_dense or ramps. Snags sits on the line (M = −0.002) and does not fire.

## 1. Promotion rules

### 1a. Replay on the per-episode eval data (indicative only)

Inputs: every site row of SITE6_tstar (T*) and SITE7_pilot with a `site_rec/layers.npz`, both env seeds, and the
`_flat` scan-ablated twins reported separately. The field and suite rows have no `tile_cross_r` or no layers dump,
so they were skipped. Episode quantities:

- **Tile:** the origin nearest the spawn, as in `readout.crossed_of`. R = `tile_cross_r`, d = `tile_d`.
- **failed:** `attribution.is_fall`. It agrees with `any(crab_failure)` on every episode: 0 mismatches.
- **crossed:** r_max ≥ R.
- **ratio:** the training formula. It sums clamp(v_b·ĉ, 0)·dt over ∑|cmd|·dt, with ĉ from `cmd_applied`
  (`omni_parkour_event.py:413-419`). active means cmd ≥ 1 m.
- **crash:** `attribution.crash_attribution` at 50 N.
- **Rules:** CUR is the product function `site_task_math.promotion_site` (`site_task_math.py:145-154`), path-loaded
  and called with up 0.7 / down 0.4 / min 1 m. F19 is `omni_exposure.promotion_mask` (ratio only).

**Caveat (required):** the eval schedules (80 s, fixed holds, site d 0.6-1 = levels 5.4-9) are not the training pool
(40 s, random 10-s segments, d = L/9). The signs below say what each rule does with these policies at the eval
band. They do not show the level-0 drift.

Columns: p_up / p_down, then the net drift (± SE).

| row (n) | F | crossed | CUR | B3 | B3loc | F19 |
|---|---|---|---|---|---|---|
| T* trench (200) | 1.00 | 0.00 | 0.00/1.00 **−1.00** | 0.00/0.00 **0.00** (no vote) | 0.00/1.00 **−1.00** | 1.00/0.00 **+1.00** |
| pilot trench (200) | 1.00 | 0.00 | **−1.00** | **0.00** | **−1.00** | **+1.00** |
| T* ledge_down (200) | 1.00 | 0.00 | **−1.00** | **0.00** | **−1.00** | **+0.94** |
| pilot ledge_down (200) | 1.00 | 0.00 | **−1.00** | **0.00** | **−1.00** | **+1.00** |
| T* pits (200) | 0.995 | 0.00 | **−0.99** | −0.04 ± 0.01 | **−0.99** | **+0.95** |
| T* terraces (200) | 0.64 | 0.00 | −0.65 ± 0.03 | −0.10 ± 0.02 | −0.64 ± 0.03 | +0.48 ± 0.04 |
| T* rubble (200) | 0.54 | 0.00 | −0.54 ± 0.04 | −0.32 ± 0.03 | −0.54 ± 0.04 | +0.14 ± 0.03 |
| T* snags (200) | 0.58 | 0.00 | −0.58 ± 0.03 | −0.54 ± 0.04 | −0.58 ± 0.03 | +0.04 ± 0.01 |
| T* ledge_up (200) | 0.51 | 0.00 | −0.51 ± 0.04 | −0.48 ± 0.04 | −0.48 ± 0.04 | −0.01 ± 0.01 |
| T* straddle (200) | 0.165 | 0.00 | −0.17 ± 0.03 | −0.14 ± 0.02 | −0.09 ± 0.02 | +0.01 ± 0.01 |
| T* ramps (200) | 0.13 | 0.775 | **+0.64 ± 0.05** | +0.65 | +0.65 | +1.00 |
| T* chests / walls (96 / 90) | 0.24 / 0.09 | - | −0.96 / −0.69 (crash 0.97 / 0.83) | same | same | **+0.70 / +0.49** |
| pilot chests / walls (52 / 43, es1 only) | 0.17 / 0.12 | - | −0.96 / −0.67 (crash 0.98 / 0.84) | same | same | +0.73 / +0.51 |

The twin rows match their primaries within the SEs (`promo_replay.json`). B3 and B3loc leave blockers on the
current rule; changing that is B2, not part of this probe.

What the replay shows:

- **B3 holds the very falls it should count.** The causal ghost (the command integrated in world frame from the
  spawn) reaches R in 0.00 of trench and ledge_down episodes and 0.04 of pits episodes. The robot falls at r
  1.4-2.3 m, 14-17 s in, before the schedule takes it out to R. So the vote fraction is about 0, and a hopeless
  column would hold its level. The **planned** reach (the full schedule) is 4.66 m ≥ R for every eval episode
  (`diag/curriculum_eval_rmax.json` `schedule_reach`). On eval rows, B3_plan is therefore exactly the VOID-lenient
  rule (trench drift −1.00). In training it would need the 4 segments drawn at reset, which is a change to the
  command term and its RNG stream (gate-a risk, not checked).
- **B3loc counts every hazard fall here** (drift equal to CUR on trench, ledge_down and pits). It holds only falls
  away from the hazard: straddle −0.17 → −0.09, ledge_up −0.51 → −0.48.
- **F19 is fall-blind and crash-blind.** The ratio integrates only until the fall
  (`omni_parkour_event.py:413-419`) and its p50 on the fallen trench rows is 1.07-1.10. So it promotes 94-100 % of
  episodes on rows where 100 % fall, and 70 % of blocker episodes that crash 97 % of the time. As a diagnostic run
  (the critic's §2 item 5) it would show exposure to the band, but its levels would mean nothing. It also stalls
  where tracking is poor even without falls: ledge_up −0.01, straddle +0.01.
- Only ramps drifts upward at the eval band under any fall-aware rule. This is consistent with both teachers'
  hazard columns sitting at levels 0-2.

### 1b. Break-even fall rate F* under each rule

`fstar_rules.py` uses the command protocol of `diag/scripts/critic_reach_mc.py` with the "facing" yaw model (the
critic's best estimate; iid and frozen bracket it). It adds hazard-independent ("flat") falls at a uniform time,
which truncate the episode. The robot path is 0.8 × the ghost, and q is P(ratio > 0.7). R and r_haz are the
level-0 values from `site_terrains.py`. F* is the flat fall rate at which up = down: a policy that treats the
hazard exactly like flat ground climbs if its fall rate is below F*. B3loc uses L_REACH = 1.2 m (spawn feet sit at
0.98-1.06 m, `diag/curriculum_spawn_feet.json`).

Cross-check against the diagnosis: CUR CROSS at R 3.2 gives 0.347 (critic 0.347), and at R 4.1 gives 0.255
(critic 0.254).

F* at q 0.85, facing model (q 0.7 and 1.0 and the iid / frozen models are in `fstar_rules.json`; iid / frozen
differ by ≤ 0.03 except B3loc on trench, +0.01):

| kind | R / r_haz (m) | CUR | B3 (causal ghost) | B3_plan | **B3loc** | F19 | pilot flat F |
|---|---|---|---|---|---|---|---|
| trench (VOID) | 2.98 / 2.33 | 0.44 | 0.78 | 0.51 | **0.56** | 1.0 | 0.227 |
| ledge_down / ledge_up | 3.2 / 1.7 | 0.35 | 0.80 | 0.50 | **0.47** | 1.0 | 0.227 |
| straddle | 3.28 / 2.43 | 0.34 | 0.81 | 0.50 | **0.52** | 1.0 | 0.227 |
| snags | 3.5 / 2.12 | 0.32 | 0.83 | 0.49 | **0.46** | 1.0 | 0.227 |
| terraces | 4.0 / 1.7 | 0.27 | 0.77 | 0.43 | **0.34** | 1.0 | 0.227 |
| pits (VOID) | 4.1 / 2.0 | 0.28 | 0.75 | 0.41 | **0.34** | 1.0 | 0.227 |
| rubble / ramps | 4.1 / 2.0 | 0.255 | 0.75 | 0.41 | **0.34** | 1.0 | 0.227 |

Notes on the table:

- **B3's high F* is the loophole seen in 1a, not a merit.** It holds most falls of any kind, hazard falls included.
- **B3loc's margin over the flat fall rate** is +0.11 (R 4.1) to +0.33 (trench). The q = 0.7 → 1.0 range moves
  B3loc by about ±0.04.
- **At the flat rate F = 0.227,** B3loc votes in 0.42-0.55 of episodes (B3: 0.29-0.48; CUR: 0.46-0.64).

**B3' (window), `window_chain.py`.** Per env, holds are not entered, and the window resets on every level change.
The table gives P(promote first) at F 0.227 and the episodes per level change at that rate.

| rule / window | trench | ledge_down | terraces | pits |
|---|---|---|---|---|
| CUR, single vote | F* 0.44 · P 0.73 · 1.7 ep | 0.35 · 0.64 · 1.6 | 0.27 · 0.56 · 2.0 | 0.28 · 0.57 · 2.2 |
| B3loc, single vote | **0.56** · 0.81 · 1.8 | **0.47** · 0.75 · 1.8 | **0.34** · 0.64 · 2.3 | **0.34** · 0.63 · 2.4 |
| B3loc, symmetric 3-of-4 | 0.56 · 0.96 · 6.8 | 0.47 · 0.91 · 7.2 | 0.34 · 0.75 · 9.8 | 0.34 · 0.75 · 10.4 |
| B3loc, asymmetric up 2-of-4 / down 3-of-4 | **0.67** · 0.98 · 4.5 | **0.59** · 0.95 · 4.7 | **0.45** · 0.86 · 6.5 | **0.45** · 0.86 · 6.9 |

- **Symmetric windows leave F* unchanged** (to 0.003). They turn a 0.6:0.4 vote odds into about 0.7:0.3 per level
  change, so the level becomes less noisy. The cost is about 4× fewer level changes per episode. With ≈ 190
  decisions per env in p2a there is room (20-28 level changes). In p3a / p3b (≈ 52 per env) there is not, unless
  levels are carried over (section 3).
- **The asymmetric window breaks even at an up-share of ≈ 0.385** (`window_chain.json` p_curve). It is an explicit
  leniency dial, worth +0.10-0.11 on F*. Because B3loc counts every localised hazard fall, a column whose hazard
  falls dominate still sinks.

**Recommended:** **B3loc, single vote**, as the minimal rule fix. It needs no command-term change, only r_haz per
column, which follows from the kind and `tile_cross_r` (trench and straddle) or from constants. A **symmetric
3-of-4 window is optional**, and only together with the M2 carry-over. The asymmetric window is the user's call on
leniency. B3 (causal) is rejected for the reason in 1a. B3_plan works but changes the command stream. F19 is
fall-blind.

## 2. Level-0/1 geometry and a B4 bottom rung

**Method.** `stamp_levels.py` loads `site_terrains.py` through the unit tests' inert stub loader
(`tests/unit/fixtures/gen_omni_ring_golden.load_terrain_modules`): pure numpy, no pxr. The cfg is the pilot's
sub-terrain cfg (env.yaml:570-612) at the reduced 9.92 m tile. Level L maps to d_site = L/9
(`parkour_terrain_generator.py:88-93`, `site_terrains.py:212-221`). Measurements are along 720 rays from the tile
centre at 0.01 m steps. The footpad is the 8-point sole ring of half-diagonal 0.04 m (`site_task_math.py:84`), so
the square side is 0.057 m and the diagonal 0.08 m. The robot's stance is ≈ 2.1 m across. Every tile carries
roughness of ±2.5 cm (p1/p99 of the stamped roughness; `noise_range (0.02, 0.02)` at vs 0.005).

### Current ladder at levels 0 and 1

| kind | L0 (d 0) | L1 (d 0.111) | vs the walker |
|---|---|---|---|
| pits | target 120, **stamped 80-86** (20 seeds), side 0.30, depth 0.10; band cover **0.25-0.27**; 98 % of rays cross a pit (p50 0.40 m of pit per ray); nearest-neighbour gap **0.16 m** (= the PIT_GAP_PX minimum) | target 95, stamped 62-71, side 0.34, depth 0.135, cover 0.26-0.29 | the densest field on the ladder. 0.30 m holes are 5× the pad. Cover is lower than the diag's "120 / 0.38" (the verifier's `n_placed` "not checked" item; the rejection loop drops ~1/3) |
| trench | w 0.15 → raster run **0.16 m p50** (p10-p90 0.09-0.18), depth 0.10, vertical walls, no ray clear | w 0.18 (raster 0.17), depth 0.14 | **foot trap** (below) |
| straddle | curb 0.15 m high, 0.36 m wide (p50 along rays) | 0.21 m | above 75 % of T*'s swing apexes |
| terraces | risers 0.05 m (levels 0 / 0.05 / 0.10) | 0.065 m | above 15 % of swings |
| ledge_down / ledge_up | 0.05 m drop / rise at r 1.7 | 0.085 / 0.08 | - |
| snags / rubble | 0.03 / ≤ 0.05 m | 0.05 / ≤ 0.07 | - |

**Blind footfall on flat ground** (`gait_footfall.py`). Steps are taken with the root within 0.85 m of the tile
centre on the ramps, rubble, pits and trench rows, so every foot is on the flat pad, under a moving command.
Real swings are those of ≥ 0.2 s; 61 % / 66 % of lift-off runs qualify, and the rest are < 0.2 s flicker taps
lifting ~0-1 cm.

| | T* (5483 swings) | pilot (1492) |
|---|---|---|
| step length p10 / p50 / p90 (m) | 0.22 / **0.46** / 0.66 | 0.23 / 0.56 / 0.64 |
| swing apex (foot origin above its stance height) p10 / p25 / p50 / p90 (m) | **0.039** / 0.072 / **0.102** / 0.185 | 0.060 / 0.084 / 0.114 / 0.167 |
| share of swings with apex < 0.05 / 0.08 / 0.10 / 0.15 m | 0.15 / 0.31 / **0.48** / 0.75 | 0.06 / 0.23 / 0.37 / 0.77 |

**Is level-0 trench a foot trap? Plausibly yes** (geometry and gait arithmetic; not simulated):

- **The pad falls in fully.** The slot is about 0.16 m wide, so the pad centre has ≈ 0.10 m of width in which the
  whole pad is inside. At a step of 0.46 m, each foot that crosses the ring lands fully in the slot with
  P ≈ 0.10 / 0.46 ≈ 0.22. With six feet, P(at least one) ≈ 1 − 0.78⁶ ≈ **0.78**.
- **Getting out is hard.** The far wall is a 0.10 m vertical riser (plus up to 2.5 cm of roughness), and **48 %**
  of T*'s real swings lift less than 0.10 m, before counting the flicker taps.
- **This matches the pilot,** which fails 0.556 on trench at levels 0-1 (diag), and the 1.8-2.0× flat fall rate on
  the 5-11 cm risers of terraces and ledges (15-31 % of swings lift < 5-8 cm).
- **The hs = 0.08 m raster sets a floor.** No slot can be narrower than 1 px = 0.08 m, which is wider than the pad,
  so "too narrow for a foot" is not available. Depth is the lever.

### B4: the proposed bottom rung (per kind)

Values at d = 0 run linearly to the **current** value at the knee d_k = 0.6. At d ≥ 0.6 the current expression is
used unchanged. Rationale for the numbers:

- **Level 0** is at or below T*'s p10 swing apex (3.9 cm), inside the ±2.5 cm roughness the walker already crosses
  at the flat fall rate, and with few, shallow holes. Predicted L0 fall rate ≈ the flat column's (≈ 0.23); this is
  a prediction, not measured.
- **Level 1** lands near T*'s p25-p50 apex (7-10 cm), so the gradient starts there.

| kind.param | current L0 / L1 / L2 / L5 | **B4 bottom (d 0)** | B4 L0 / L1 / L2 / L5 (stamped) | L6-L9 |
|---|---|---|---|---|
| pits.depth_m | 0.10 / 0.135 / 0.165 / 0.265 | **0.03** | 0.03 / 0.075 / 0.125 / 0.26 | unchanged |
| pits.side_m | 0.30 / 0.34 / 0.39 / 0.52 | 0.30 (kept) | same | unchanged |
| PIT_COVER (cover target) | 0.40 at every d | **0.05** | n 16 / 27 / 33 / 39 (stamped 16 / 27 / 33 / 32); band cover 0.05 / 0.11 / 0.18 / 0.32; rays clear 0.63 / 0.37 / 0.18 / 0.07 | unchanged |
| trench.depth_m | 0.10 / 0.14 / 0.18 / 0.295 | **0.03** | 0.03 / 0.08 / 0.135 / 0.29 | unchanged |
| trench.width_m | 0.15 / 0.18 / 0.22 / 0.32 | **0.05** (rasterises to 1 px; 26 % of rays clear at L0) | raster p50 0.07 / 0.09 / 0.16 / 0.32 | unchanged |
| straddle.height_m | 0.15 / 0.21 / 0.27 / 0.455 | **0.04** | 0.04 / 0.12 / 0.205 / 0.445 | unchanged |
| terraces.riser_m | 0.05 / 0.065 / 0.085 / 0.135 | **0.02** | 0.02 / 0.04 / 0.065 / 0.13 | unchanged |
| ledge_down / ledge_up.height_m | 0.05 / 0.085 / 0.115 / 0.215 | **0.02** | 0.02 / 0.06 / 0.10 / 0.215 | unchanged |
| snags.height_m | 0.03 / 0.05 / 0.07 / 0.125 | **0.02** | 0.02 / 0.04 / 0.06 / 0.125 | unchanged |
| rubble.height_max_m | 0.05 / 0.07 / 0.095 / 0.16 | **0.02** | 0.02 / 0.05 / 0.075 / 0.16 | unchanged |
| ramps, chests, walls | - | not changed (ramps already climb; blockers are B2's question) | - | unchanged |

**Byte equality at d ≥ 0.6: PASS.** `stamp_levels.py --eq-only` applied B4 by monkeypatching `ladder_value` and the
pits layout in-process. The global `np.random` roughness stream was seeded identically for both calls. It compared
2475 tiles: 11 kinds × (levels 6-9, d = 0.6, and 40 random d in [0.6, 1]) × seeds 0-4. Every comparison was equal
(`n_mismatch` 0) on `height_field_raw`, goals, goal_heights, riser, the kind / level / surface0 / material layers,
and the tile record (cross_r, d, centre level). So the eval band (d 0.6-1) and training levels 6-9 are unchanged.

Points to carry into the plan:

- **Training level 5 (d 0.556) changes slightly** (pits n 41 → 39; the others by ≤ 1 cm).
- **B4 changes the U2 lower-band rows.** The report-only trench / ledge_down rows at d 0-0.3 and 0.3-0.6 lie
  entirely below the knee. T*'s lower-band rows must be measured at the B4 code_sha (inside SITE9_tstar) to be
  comparable.
- **B4 moves code_sha** (`site_terrains.py`). The existing site terrain golden / unit tests that pin ladder values
  at d ∈ {0, 0.5} (`tests/unit/test_site_terrain.py`) would need new values; that count was not checked.
- **The linear trench ramp is steep** (3 → 8 → 13.5 cm over L0-L2). A convex profile is an option if L1 turns out
  to be the new wall (no evidence either way).

## 3. Terrain levels across stage resumes

| fact | source |
|---|---|
| Initial level per env = `randint(0, max_init_level + 1)`, max_init = min(cfg, rows − 1) | IsaacLab `terrain_importer.py:335-353` |
| `max_init_terrain_level` = 2 in the base cfg and in the pilot's and T*'s p3a / p3b env.yaml; no `KRABBY_*` knob sets it (only PLAY cfgs set it to None) | `parkour_tasks/default_cfg.py:48`; pilot env.yaml:1056; `X08_p3a`/`p3b` env.yaml:550; `crab_hex_env_cfg.py:741,760,843` (PLAY) |
| The checkpoint holds only model, estimator, optimizer, iter, alg_state and infos (callers pass none) | `scripts/rsl_rl/modules/on_policy_runner_with_extractor.py:904-936`, save calls :456 / :471 / :595 / :609 / :711 / :720 |
| Each pipeline driver stage is its own chain that resumes the previous head's checkpoint in a new process | `tools/pipeline/pipeline.py:398-415`; `pipeline_site.yaml` p2a :459 (resume c6x, iters 11000), p3a :568 and p3b :614 (`resume:` the previous stage) |
| The +3000 extension is already inside p2a's 11000 its (one process), so it is not a resume | `pipeline_site.yaml:100, 458, 677-738` |

**Answer: levels are not carried.** p3a and p3b (3000 its each, ≈ 52 decisions per env at the diag's ≈ 190 per
11000 its) restart at U{0,1,2}. Any kill-and-resume (`continue --accept-chance`) restarts them too. This is the
critic's C5, now confirmed from code.

**Minimal carry-over mechanisms:**

- **M1, knob only:** `KRABBY_MAX_INIT_TERRAIN_LEVEL=<n>` sets `scene.terrain.max_init_terrain_level`. This is one
  line in the omni / site cfg (product code, so it moves code_sha). Put `9` in the p3a / p3b overlays and the
  stage starts at U{0..9}, the loop-back distribution, after which each column re-sorts under its own rule.
  - With single votes, a column re-sorts in ≈ 2 episodes per level change, so ≈ 25 level changes fit in p3a.
  - It does not carry what was earned, and the early p3 episodes see levels above a column's competence.
  - **It is too slow with a window:** 7-10 episodes per change give only 5-7 changes in 52 decisions.
- **M2, exact:**
  - **Save:** at every checkpoint save, write the per-column level histogram (`terrain_levels` / `terrain_types`,
    or counts per column × level) into the checkpoint's `infos` (`on_policy_runner_with_extractor.save`) or a
    sidecar file.
  - **Load:** a knob `KRABBY_TERRAIN_LEVELS_FROM=<ckpt>` makes the parkour term draw each env's initial level from
    its column's saved histogram after `configure_env_origins`. This is robust to a change in env count.
  - **Pipeline:** `pipeline.py` must pass the previous head's path into the p3a / p3b overlay. Whether `pipeline.py`
    supports a per-stage computed overlay value was **not checked**; today's overlays are static strings in the
    spec.
  - Needed if a window is adopted, or if the earned levels must survive exactly.

**Recommendation:** M1 with `9` if the rule is single-vote B3loc; M2 if a window is adopted.

## 4. STOP-style stall monitor

`stall_monitor.py` reads the pilot's events file directly (EventAccumulator, as `readout.py`). It cross-checked
against `diag/curriculum_tb.json`: 2000 / 2000 steps, trench level max |diff| 0.0.

**Proposed rule** (per kind, at reads every 100 its after a 500-it warm-up from the stage start):

- **L:** the mean `site_level/<kind>` over the last 100 its.
- **M** (margin):
  - crossing kinds: mean(`site_crossed_frac` − `site_fail_frac`) over the last 100 its;
  - legacy kinds (flat, fields): 1 − 2·`site_fail_frac`;
  - blocker kinds: 1 − 2·max(`site_crash_frac`, `site_fail_frac`).
- **slope:** OLS slope of the level over the last 500 its.
- **cond:** L < 2.0 ∧ M < 0 ∧ slope ≤ 5e-4 per it (the frozen `stop1.slope_threshold`).
- **STALL:** cond holds at 3 consecutive reads (300 its).
- **SATURATED** (reported, not a stall): L ≥ 4.5. The loop-back stationary mean is ≈ 5.5
  (`diag/verify_chain.json`), so legacy 5.5-5.9 means saturated, not partial.

**Pilot replay** (rel it = iterations since the pilot start; values at the end of the run):

| kind | fires at rel it | share of reads with cond | L / crossed / failed / M at the end |
|---|---|---|---|
| pits | **700** | 1.00 | 0.008 / 0.094 / 0.638 / −0.54 |
| trench | **700** | 0.94 | 0.14 / 0.318 / 0.555 / −0.24 |
| straddle | **700** | 1.00 | 0.00 / 0.007 / 0.659 / −0.65 |
| terraces | **700** | 0.88 | 0.21 / 0.163 / 0.432 / −0.27 |
| ledge_down | **700** | 0.75 | 1.20 / 0.423 / 0.444 / −0.02 |
| ledge_up | **700** | 0.75 | 0.69 / 0.356 / 0.409 / −0.05 (end slope +5.6e-4: cond false at the last read) |
| rubble | **1000** | 0.69 | 0.82 / 0.257 / 0.293 / −0.04 |
| snags | no (borderline) | 0.19 | 0.71 / 0.352 / 0.354 / −0.002 |
| ramps | no | 0.00 | 2.31 / 0.329 / 0.278 / +0.05 |
| chests / walls | **700 / 700** | 0.69 / 0.25 | 0.91 / 1.29 levels; crash 0.551 / 0.472; M −0.10 / +0.06 |
| **flat / field_sparse / field_dense** | **no** (cond never true) | 0.00 | 5.51 / 5.91 / 5.94 (SATURATED); M +0.55 / +0.51 / +0.37 |

- **700 is the first eligible read** (warm-up 500 plus 3 reads), ≈ 700 × 2.148 s ≈ **0.42 GPU-h** into a 2000-it
  pilot.
- **Legacy columns never satisfy cond,** not even during warm-up, when flat was below level 2: their margin
  1 − 2F stays ≥ +0.37.

Caveats for the specification:

1. **The windows are cumulative.** For single-column kinds the per-kind `site_*_frac` rings (capacity 1024,
   `omni_exposure.py:686-700`) never fill (diag verify claim 4), so "last 100 its" is in practice a whole-run
   cumulative mean. Spec it on a **windowed** count. Either size the ring at about 100-200 episodes per kind, or
   log per-window crossed / failed / n counts. The fix touches `omni_exposure.py`, which moves code_sha.
2. **M = crossed − failed is the right stall test for the CURRENT rule only.** Under CUR, up ≤ crossed and
   down ≥ failed, so M < 0 implies a negative drift. Under B3loc a column can climb with M < 0, because only
   localised falls vote. With B3loc, read the **applied vote shares** instead: up / (up + down) < 0.5 (< 0.385
   with the asymmetric window). This needs the `site_promote` / `site_demote` tags fixed to count applied, not
   stale-averaged, decisions (`omni_parkour_event.py:634`, `parkour_manager_based_rl_env.py:256`; diag verify
   claim 12). Keep crossed − failed as a report-only co-read.
3. **Snags is noise-limited** (M −0.002). Add a margin (M < −0.02) only if false fires on near-zero margins become a
   problem; the rule above does not fire on it.
4. **Under PLAN rules the thresholds file's `stop1` block is frozen.** Replacing `stall_track` with this rule is a
   pre-registered re-specification and needs a CHARTER entry; the diagnosis named it as item 2.

## What the plan needs to ask or decide (from this probe)

1. **Rule.** B3loc, single vote (recommended), vs B3_plan (needs the command schedule pre-drawn at reset) vs adding
   a window. Reject literal causal B3: on the eval data it freezes columns.
2. **Leniency.** Whether to adopt the asymmetric window (F* +0.11, break-even up-share 0.385), or none.
3. **B4.** The bottom values in the table, the knee at 0.6, and the PIT_COVER ramp. It moves code_sha (the same
   move as B1-B3), and the d ≥ 0.6 byte-equality test belongs in the CPU gates.
4. **Carry-over.** M1 (`max_init` 9 in the p3a / p3b overlays) vs M2 (exact histogram carry), tied to the window
   choice.
5. **Stall monitor.** Adopt the rule above (vote-share form under B3loc) as a pre-registered re-specification of
   `stop1.stall_*`, plus windowed per-kind telemetry.

## Not checked

- Any simulated fall rate on B4 tiles. The "≈ flat fall rate at L0" claim is a prediction from roughness, swing
  apex and step statistics, not a measurement.
- Whether a foot in a level-0 trench actually traps in physics: tibia or knee contact with the rim, and the
  foot-to-wall collision geometry. The arithmetic uses foot-origin apex heights and the sole half-diagonal.
- Gait statistics were taken from 0-kg eval rows. The training pool has payload 0-180 kg and, in step 8, site DR,
  either of which can change apex and step length.
- B3loc's L_REACH = 1.2 m was not tuned. The training-time r_haz would need a per-column value: trench and
  straddle can be derived from `tile_cross_r`, the others are constants.
- The MC models flat falls only (uniform in time). The break-even for hazard-caused falls under B3loc was not
  computed; it counts them like CUR VOID does.
- Whether `pipeline.py` can pass a computed per-stage overlay value (needed by M2). Whether a split chain is
  allowed (the critic's open item).
- The number of existing unit-test values B4 would change.
- The B3' window was not replayable on eval data (one episode per env); it was analysed from the MC vote odds only.
