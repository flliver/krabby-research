# STOP-1 diagnosis C: why the hazard curriculum columns are stuck at the bottom

Pilot `2026-10-29_03-14-29_SITE7_pilot` (T* warm start, 2000 its, default site mix, `KRABBY_SITE_PROMOTE=1`).
CPU only. Nothing outside this `diag/` directory was written. Scripts are in `diag/scripts/curriculum_*.py`, and
their outputs are `diag/curriculum_*.json` / `.txt`.

## Verdict (short)

**(iii): both a biased rule and a policy that really fails, and the two add up.** Per kind:

* **pits, straddle, trench, terraces: mostly (ii), real failure.** On these columns the policy fails (falls, or
  hip contact above 500 N) in 0.43-0.66 of episodes at levels 0-1, against 0.23 on the flat column. Level 0 of
  **pits is not easy by construction.** The pit count goes as 1/side², so level 0 is the densest field on the
  ladder: 120 holes, 0.30 m wide and 0.10 m deep, cover 38 % of the 2.0-3.6 m band, with 0.16 m gaps.
* **The rule sets the bar too high (i) for every crossing kind.** "crossed" means the root gets ≥ R from the tile
  centre. Under the training command protocol (four 10-s random-direction segments in a 40-s episode, at most
  0.35 m/s) that is reachable in at most **39 % of episodes at R = 4.0-4.1 m** (pits, terraces, rubble, ramps) and
  61-65 % at R = 3.0-3.2 m, even on flat ground with no falls (Monte Carlo at the pilot's median tracking of 0.8).
  For the CROSS class, a fall anywhere in the 40 s demotes. The flat-ground fall rate in training is already
  0.22-0.23 per episode. Promotion and demotion therefore balance at a critical fall rate of about **0.21-0.29
  for R ≥ 4.0**. That is at the flat-ground baseline, so terraces, rubble and ramps cannot climb by more than a
  random walk, however well the policy handles the hazard itself.
* **The legacy columns are not at a partial 5.5-5.9 out of 9: they are saturated.** Every level-9 promotion loops
  back to U{0..9}, and a chain with up 0.65 / down 0.25 settles at a mean of 5.52 (simulated).
* **The STOP-1 stall rule could not see any of this.** It needs track p50 < 0.4, and the per-kind track ratio
  counts the distance walked until the fall, so it reads 0.70-0.84 on every kind.

**What step 8 inherits.** The level chain reaches its stationary distribution within tens of decisions, and that
distribution does not depend on iteration count. With 11000 site iterations (≈ 190 decisions per env) and the
same rule and protocol, the hazard columns will stay at levels 0-1 (d_site < 0.2) unless the new policy's
level-0 fall rate drops below the critical value. The from-scratch teacher would then see essentially no
d ≥ 0.6 geometry, which is the band the primary rows (trench, ledge_down; site d 0.6:1) evaluate.

---

## 1. The promotion code path (what is evaluated, when, how)

| item | value | source |
|---|---|---|
| when | once per **episode end** of each env (reset), on that episode's accumulators; no window, a single-episode vote | `omni_parkour_event.py:600-641` (`_resample_command`) |
| levels | 10 rows (0-9); `>= 10` → `randint(0, 10)` (loop-back); clip ≥ 0 | `omni_parkour_event.py:635-640`; `params/env.yaml:372` |
| initial level | `randint(0, max_init_terrain_level + 1)`, max_init = 2 → U{0,1,2} | `IsaacLab/.../terrain_importer.py:347`; `env.yaml:1056` |
| level → d | Isaac Lab: d_gen = 0.2 + 0.8·(row+U)/10; site: u = (d_gen−0.2)/0.8 → **d_site ∈ [L/10, (L+1)/10)** | `terrain_generator.py:261-262`; `site_terrains.py:212-221`; env.yaml `difficulty_range (0.2,1.0)`, `gen_d_range (0.2,1.0)`, `site_d_range (0,1)` |
| active | `ep_cmd_dist >= 1.0 m` (min_cmd_dist_m) | `env.yaml:3245` |
| ratio | `ep_track_dist / ep_cmd_dist` (progress along the command, clamped ≥ 0, integrated until the episode ends, **falls included**) | `omni_parkour_event.py:413-419` |
| crossed | `ep_r_max >= tile_cross_r`; r = **root** xy distance from the tile centre (`env_origins`), every step | `omni_parkour_event.py:397-400,509`; `site_task_math.py:105` |
| failed | `crab_failure` (tilt > 0.5 rad OR hip contact > 500 N) OR `site_impact` (not installed in the pilot). **Timeouts are not failures** (`crab_failure` is `time_out: false`; the timeout lives in `total_terminates`) | `parkour_event.py:148-152`, `omni_parkour_event.py:489-497`; `env.yaml:2929-2983`; `crab_hex_mdp_terminations.py:38-49` |
| LEGACY up / down | `active & ratio>0.7 & ~failed` / `failed \| (active & ratio<0.4)` | `site_task_math.py:153-154` |
| CROSS (ledges, terraces, snags, straddle, rubble, ramps) | up adds `& crossed`; down as LEGACY (a fall **anywhere**, before or after the hazard, demotes) | same |
| VOID (pits, trench) | up as CROSS; down `failed & ~crossed` | same |
| BLOCKER | up `active & ~failed & ~crash`; down `failed \| crash` | same |
| thresholds | `move_up_frac 0.7`, `move_down_frac 0.4` (`KRABBY_TERRAIN_PROMOTE=0.7:0.4`) | `env.yaml:3108-3109`; `pilot.train.env` |

Telemetry caveats, checked in code:
* `site_promote/<kind>` and `site_demote/<kind>` count the **decision masks before the clip**
  (`_site_count`, `omni_parkour_event.py:634`, runs before `clip(…, 0)`). A demotion at level 0 is therefore
  counted even though nothing moves.
* The tfevents values are means over the 24 `extras["log"]` entries of an iteration. `extras["log"]` is rebuilt
  only on steps that have a reset (`parkour_manager_based_rl_env.py:256`) and rsl_rl appends it on every step
  (`rsl_rl/utils/logger.py:107-109`), so a stale dict is re-counted. **The count tags can be used only as
  up/(up+down) shares, not as episode counts.**
* `site_*_frac` / `site_track_p50` are per-kind rolling windows (RingMean, capacity 1024 episodes;
  `omni_exposure.py:686-736`). By the end of the pilot they cover roughly the last 1024 episodes of that kind.

## 2. Telemetry over the 2000 iterations (including the first 100)

Script: `scripts/curriculum_tb_dump.py` (all 112 site / terrain tags → `curriculum_tb.json`), then
`scripts/curriculum_tb_table.py` (→ `curriculum_tb_table.txt`, which holds all tables including the
crossed / fail / track / crash windows). Windows are iterations since pilot start.

### site_level/<kind> (mean level of the envs currently on that kind; 10 levels, 0-9)

| kind | 0-1 | 1-5 | 5-20 | 20-100 | 100-300 | 300-600 | 600-1000 | 1000-1500 | 1500-1900 | 1900-2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| pits | 0.81 | 0.81 | 0.81 | 0.40 | 0.15 | 0.12 | 0.079 | 0.092 | 0.078 | 0.008 |
| trench | 1.17 | 1.17 | 1.16 | 0.83 | 0.62 | 0.54 | 0.49 | 0.40 | 0.24 | 0.14 |
| straddle | 0.92 | 0.92 | 0.84 | 0.72 | 0.25 | 0.15 | 0.011 | 0 | 0 | 0 |
| terraces | 1.00 | 1.00 | 0.97 | 0.72 | 0.59 | 0.55 | 0.35 | 0.45 | 0.19 | 0.21 |
| ledge_up | 1.38 | 1.38 | 1.37 | 1.02 | 0.95 | 0.79 | 0.89 | 0.62 | 0.50 | 0.69 |
| snags | 1.08 | 1.08 | 1.08 | 0.97 | 0.97 | 0.96 | 0.79 | 1.12 | 1.25 | 0.71 |
| rubble | 0.85 | 0.85 | 0.85 | 0.81 | 0.78 | 1.00 | 0.94 | 1.10 | 1.19 | 0.82 |
| ledge_down | 1.46 | 1.46 | 1.42 | 1.09 | 1.23 | 1.01 | 0.97 | 1.40 | 1.23 | 1.20 |
| ramps | 1.08 | 1.08 | 1.08 | 0.96 | 1.40 | 1.89 | 2.33 | 2.31 | 2.81 | 2.31 |
| walls | 1.31 | 1.31 | 1.34 | 1.16 | 1.00 | 1.00 | 1.16 | 1.26 | 1.19 | 1.29 |
| chests | 1.15 | 1.15 | 1.15 | 1.18 | 1.24 | 1.00 | 0.92 | 1.09 | 0.88 | 0.91 |
| flat | 1.00 | 1.00 | 1.05 | 1.47 | 2.71 | 4.33 | 5.84 | 5.59 | 5.70 | 5.51 |
| field_sparse | 1.16 | 1.16 | 1.24 | 1.34 | 2.41 | 4.54 | 6.09 | 5.60 | 5.47 | 5.91 |
| field_dense | 1.15 | 1.15 | 1.24 | 1.51 | 2.29 | 3.73 | 5.48 | 6.45 | 6.18 | 5.94 |

First 100 its: the start levels are U{0,1,2} (means 0.81-1.46). No decision comes before about it 5, because the
first episodes are randomly truncated (`init_at_random_ep_len`, `on_policy_runner.py:58-61`); Train/mean_episode_length
at it 0 is 7.3 steps. In its 20-100 every hazard column **drops** (pits 0.81 → 0.40, straddle 0.92 → 0.72,
ledge_up 1.38 → 1.02) while flat rises (1.0 → 1.47). The T*-initialised policy already fails level 1-2 hazards
on its first decisions.

### Rolling per-kind outcome windows at the end (its 1900-2000 mean of the 1024-episode ring) and applied-decision share

| kind | class | cross_r (m) | crossed | failed | not failed (= timed out at 40 s) | track p50 | up/(up+down) over 2000 its | last-100 level |
|---|---|---|---|---|---|---|---|---|
| pits | VOID | 4.1 | **0.094** | **0.638** | 0.362 | 0.78 | 0.104 | 0.008 |
| trench | VOID | 2.975-2.99 (L0) | 0.318 | **0.556** | 0.444 | 0.80 | 0.325 | 0.14 |
| straddle | CROSS | 3.23-3.32 | **0.007** | **0.659** | 0.341 | 0.70 | 0.000 | 0.0 |
| terraces | CROSS | 4.0 | 0.163 | 0.432 | 0.568 | 0.80 | 0.265 | 0.21 |
| ledge_up | CROSS | 3.2 | 0.356 | 0.409 | 0.591 | 0.78 | 0.427 | 0.69 |
| snags | CROSS | 3.5 | 0.353 | 0.354 | 0.646 | 0.79 | 0.467 | 0.71 |
| rubble | CROSS | 4.1 | 0.257 | 0.294 | 0.706 | 0.80 | 0.403 | 0.82 |
| ledge_down | CROSS | 3.2 | 0.424 | 0.444 | 0.556 | 0.84 | 0.430 | 1.20 |
| ramps | CROSS | 4.1 | 0.329 | 0.278 | 0.722 | 0.81 | 0.474 | 2.31 |
| walls / chests | BLOCKER | - | - | 0.241 / 0.236 | - | 0.80 / 0.79 | 0.387 / 0.323 | 1.29 / 0.91 |
| flat | LEGACY | - | - | **0.227** | 0.773 | 0.83 | 0.768 | 5.51 |
| field_sparse / dense | LEGACY | - | - | 0.246 / 0.314 | - | 0.82 / 0.80 | 0.740 / 0.674 | 5.91 / 5.94 |

"Not failed" equals the 40-s timeout. The only other terminations (`terminate_episode_no_goals`: roll/pitch > 1.5 rad,
root z < −0.25 m; `crab_hex_omni_rewards.py:796-807`) cannot fire before the 0.5-rad `crab_failure` tilt, and
level 0-1 pits and trench are 0.10-0.17 m deep. Not checked per episode.

**Trench and pits split into crossed / failed / timed out.** The ring stores the marginals, not the joint, so the
joint is bounded. **Pits:** crossed 0.094, failed 0.638, timed out 0.362; timed out without crossing is
0.268-0.362; crossed without failing is ≤ 0.094. **Trench:** crossed 0.318, failed 0.556, timed out 0.444;
timed out without crossing is 0.126-0.444; crossed without failing is ≤ 0.318. The VOID down mask
(`failed & ~crossed`) is therefore ≥ 0.544 for pits and ≥ 0.238 for trench per episode, while up is ≤ 0.094 and
≤ 0.318.

Episode counts per kind: the env split is 26 envs on pits (2 columns: proportion 0.1 in the default mix) and
12-13 envs on every other hazard kind (one column each). Flat has 52, the fields 25 / 26. Script: inline in this
session, Isaac Lab column rule `terrain_generator.py:244-246` + `torch.div(arange(256), 12.8)`. Exact episode counts
could not be recovered: `scripts/curriculum_ledger_counts.py` tries to read N from the exact k/N fractions, and
the stale-log averaging makes that unreliable (`curriculum_ledger_counts.json`, **inconclusive, not used**). An
estimate: the last-100 Train/mean_episode_length is 1514 steps; if the 115 non-hazard envs average ~1700 steps,
hazard-column episodes average ~1390 steps. That gives ≈ 34 decisions per env in the pilot and ≈ 190 in 11000
iterations (estimate, not measured per kind).

## 3. Level-0 geometry vs the robot (d_site ∈ [0, 0.1))

Script: `scripts/curriculum_level_geometry.py` (LADDERS / CAPS / CROSS_R parsed from `site_terrains.py:110-132`)
→ `curriculum_level_geometry.json`. Robot stance: on the eval rows, the feet sit at r = 0.98-1.06 m from the root
at spawn (`scripts/curriculum_spawn_feet.py`, p10/p50/p90 = 0.979/1.040/1.055), so the stance is ≈ 2.1 m across
and well inside the 1.7 m pad. The spawn is not on a hazard.

| kind | level 0 (d 0 → 0.1) | level 6-9 (eval band d 0.6-1.0) | level-0 verdict |
|---|---|---|---|
| pits | side 0.30-0.34 m, depth 0.10-0.13 m, **count 120 → 97** (cover 0.40 of the 2.0-3.6 band, ≥ 0.16 m apart, gap-seeking placement) | side 0.54-0.70, depth 0.28-0.40, count 34-23 | **not easy**: the densest trap field on the ladder (`site_terrains.py:137-138,320`); an 8-cm foot pad drops fully into a 0.30 m hole |
| trench | width 0.15-0.18 m, depth 0.10-0.135 m, ring at 2.4 m | width 0.33-0.45, depth 0.31-0.45 | narrow slot a foot fits into; vertical walls (`vertical_edges: true`) |
| straddle | curb 0.15-0.205 m high, 0.25-0.45 m wide, ring at 2.6 m | 0.48-0.70 m | a 15-20 cm step-over for every leg |
| ledge_down / ledge_up | 0.05-0.08 m drop / rise at the pad edge (1.7 m) | 0.23-0.35 / 0.20-0.30 m | trivially easy |
| terraces | 0.05-0.065 m risers | 0.14-0.20 m | trivially easy |
| snags | 0.03-0.047 m rings | 0.13-0.20 m | trivially easy |
| rubble | cells U(0, 0.05-0.07 m) | 0.17-0.25 m | easy |
| ramps | 5-6.5° | 14-20° | trivially easy |

Fall rates on the trivially easy kinds still run at 1.3-1.9× the flat column: terraces 0.43, ledge_down 0.44
and ledge_up 0.41 at mean levels 0.2-1.4 (5-11 cm features), against flat 0.23. All site feature edges are
vertical risers. Why a 5-11 cm vertical edge doubles the fall rate was **not checked**: there are no per-level or
per-episode training records. Hypothesis to test in an eval row at d 0:0.1: feet or tibias catching the risers,
under the v1 scan.

## 4. Can "crossed" be reached under the training command protocol? (mechanism (i))

Script: `scripts/curriculum_reach_mc.py` (200 000 episodes, flat ground, no falls) → `curriculum_reach_mc.json`.
Protocol as in the pilot: spawn at the tile centre, yaw U(−π, π); 40-s episode; command resample every 10 s
(`env.yaml:2988-2990`), so 4 segments; per segment one `KRABBY_OMNI_CMD_POOL` draw (stand 0.15, turn 0.10, moving
0.75); speed U[0.21, cap(φ)] on the 0.35/0.35/0.25 ellipse; the world direction is iid uniform per segment. Each
cell is P(r_max ≥ R).

| R (m) | kinds | ρ = 1.0, 40 s | **ρ = 0.8, 40 s (pilot)** | ρ = 0.8, 80 s | ρ = 0.8, 40 s, resample 20 s |
|---|---|---|---|---|---|
| 3.0 | trench (2.975-3.125) | 0.82 | **0.65** | 0.92 | 0.94 |
| 3.2 | ledge_down, ledge_up | 0.77 | **0.61** | 0.90 | 0.94 |
| 3.35 | straddle (3.23-3.32) | 0.74 | **0.58** | 0.88 | 0.94 |
| 3.5 | snags | 0.69 | **0.54** | 0.85 | 0.89 |
| 4.0 | terraces | 0.61 | **0.41** | 0.76 | 0.71 |
| 4.1 | pits, rubble, ramps | 0.60 | **0.39** | 0.74 | 0.68 |

Mean r_max in the MC at ρ = 0.8 is 3.81 m. The pilot's all-tile `r_max_mean` over the last 100 its is 3.06 m
(tfevents), which falls are expected to lower. The benign kinds sit close to the ceiling: ledge_down crosses 0.42
against a ceiling of 0.61, ramps 0.33 against 0.39. **Even a policy with no falls would fail to "cross" 61 % of
pits / rubble / ramps episodes** just because the commands never take it 4.1 m from the centre.

For comparison, the **eval** schedule (`scenarios_site.yaml`, 80 s) reaches r = 4.66 m at tracking 1.0
(`scripts/curriculum_eval_rmax.py`, `schedule_reach`). T* crosses on ramps in 0.76 / 0.79 of eval episodes, so
crossing is reachable in eval. The 0/200 on trench and ledge_down is genuine: 100 % falls for both T* and the
pilot, at root r 1.98-2.04 m (trench) and 1.45-1.65 m (ledge_down), 14-17 s in, i.e. at the hazard during the
fwd segment (`curriculum_eval_rmax.json`, `curriculum_spawn_feet.json`).

### Critical fall rate: when does a column drift up?

Assume falls are independent of crossing, q = P(ratio > 0.7 | crossed, not failed), and C = the ceiling above.
Then p_up ≈ C·q·(1−F). Down is F for CROSS (ignoring ratio < 0.4) and F·(1−C) for VOID. Setting p_up = p_down
gives F*_CROSS = Cq/(1+Cq) and F*_VOID = Cq/(Cq+1−C) (`scripts/curriculum_chain.py` → `curriculum_chain.json`):

| R | C (ρ 0.8) | F*_CROSS (q .7 / .85 / 1) | F*_VOID (q .7 / .85 / 1) | pilot F | flat-ground baseline F |
|---|---|---|---|---|---|
| 3.0 (trench) | 0.65 | - | 0.57 / 0.62 / 0.65 | 0.556 (crossed only 0.318: falls come **before** crossing, so the independence bound is optimistic) | 0.227 |
| 3.2 (ledges) | 0.61 | 0.30 / 0.34 / 0.38 | - | 0.44 / 0.41 | 0.227 |
| 3.5 (snags) | 0.54 | 0.28 / 0.32 / 0.35 | - | 0.35 | 0.227 |
| 4.0 (terraces) | 0.41 | **0.22 / 0.26 / 0.29** | - | 0.43 | 0.227 |
| 4.1 (rubble, ramps) | 0.39 | **0.21 / 0.25 / 0.28** | - | 0.29 / 0.28 | 0.227 |
| 4.1 (pits) | 0.39 | - | 0.31 / 0.35 / 0.39 | **0.638** | 0.227 |

* For the R ≥ 4.0 CROSS kinds, F* is at the **flat-ground** fall rate, so a policy that treats the hazard as flat
  ground would random-walk at best. That matches ramps (F 0.28 against F* ≈ 0.25), which drifted to 2.3 with an
  up share of 0.474.
* Ordering check: ranking the kinds by F − F* gives roughly the observed level order, with straddle, pits,
  terraces and trench at the bottom and ramps, ledge_down and rubble higher.
* Pits and straddle are far below even the lenient bar (F 0.64-0.66, crossed ≤ 0.09). That part is genuine
  failure (ii).

### Level chain (what the column does with constant p_up / p_down)

`scripts/curriculum_chain.py`: the exact level mechanics (start U{0,1,2}, ±1, clip 0, loop-back ≥ 10 → U{0..9}).

| case (p_up / p_down) | mean level after 34 decisions (pilot) | after 190 (≈ 11000 its) | share of decisions at level ≥ 6 (190) |
|---|---|---|---|
| legacy-like 0.65 / 0.25 | 5.52 | 5.52 | 0.52 |
| zero drift 0.30 / 0.30 | 3.01 | 3.39 | 0.20 |
| trench-like 0.20 / 0.42 | 0.89 | 0.88 | 0.010 |
| pits-like 0.07 / 0.56 | 0.14 | 0.14 | 0.000 |
| straddle-like 0.005 / 0.66 | 0.01 | 0.01 | 0.000 |

The legacy case reproduces the flat / field columns' 5.5-5.9, which is the loop-back stationary state:
**saturated, not partial**. Columns that drift down reach their geometric stationary distribution within the
pilot, and **running 5.5× longer does not change it**. The p values are illustrative and not fitted per kind;
the observed trench and pits levels sit below the trench-like / pits-like rows.

## 5. The stall rule could not fire

`readout.py:1191-1219` (`stall_and_slope`) flags a kind only when last-100 level < 2.0 **and** track p50 < 0.4.
`site_track_p50` pushes every valid episode's ratio, including falls (`omni_exposure.py:724`), and the ratio
integrates progress only until the episode ends. A robot that walks well for 15 s and then falls at the trench
scores ≈ 0.8. All 12 non-blocker kinds read `stalled: False` in `stop1_read.json` (curriculum block), while 9 of
them were below level 2. The level slopes are flat to negative (pits −5.6e-5/it, trench −2.7e-4, terraces
−3.9e-4, straddle 0.0; ramps +4.4e-4).

## 6. What step 8 inherits (from scratch, v2 obs, 11000 site its, same rule)

1. **The same ceiling.** Same command protocol (40 s, 10-s resample, same pool) and the same CROSS rule: for
   terraces / rubble / ramps, F* ≈ 0.21-0.29 sits at the flat-ground fall rate of this DR and payload setup
   (0.23 in the pilot). Pits needs level-0 falls below ≈ 0.31-0.39 (pilot 0.64); trench is near its bar but
   loses because falls precede crossing.
2. **No exposure to the evaluated band.** Over the pilot, the hazard columns' mean level never exceeded 1.46
   (ramps 2.81). The chain puts ≤ 1 % of decisions at level ≥ 6 for a trench-like column, and 0 for pits-like.
   The primary rows evaluate site d 0.6:1 (levels 6-9). The v2 fixes (scan resolution, slicing, foot patches)
   only help if the policy trains on that geometry, and under this rule it would not.
3. **Early demotion.** A from-scratch policy falls everywhere at first, so every hazard column goes to level 0
   in its first few decisions. A policy that is good on flat ground then keeps meeting only level-0 hazards,
   including the 120-pit trap field.
4. **Blind monitoring.** The STOP-1 stall rule cannot fire (§5), so step 8's own curriculum read would also
   report no stall.

## 7. Fixes, with cost

`code_sha` moves for any product-code edit (`parkour_isaaclab/**`, `crab_hex_omni_task/mdp/**`, configs), which
forces T*'s comparison rows to be re-run (≈ 3.4 GPU-h). Training-env knobs (`KRABBY_*` in the step-8 env file)
do not change `code_sha`, but they are dose changes against the plan, so they need a CHARTER decision.

| # | fix | product code? | expected effect | cost |
|---|---|---|---|---|
| F1 | **Rule fix** (`site_task_math.promotion_site`): CROSS down = `failed & ~crossed` (VOID-lenient, so a fall after crossing or away from the hazard does not demote), and **hold** episodes whose commanded radial reach could not get to R (e.g. integrated |cmd|·T < R, or no segment pointing outward ±60°) instead of letting them fail to cross | yes (`site_task_math.py`, `omni_parkour_event.py`) | removes both biases. The VOID-lenient half alone lifts F* to the VOID column above (0.31-0.39 at R 4.1, 0.52-0.65 at R 3.0-3.2). With unreachable episodes held, C → ~1 among the voting episodes, F* → ~q/(q + P(fall before crossing)), and a remaining stall measures the policy, not the protocol | code + unit tests ~0.5 day; T* rows ~3.4 GPU-h |
| F2 | **Window the vote**: promote / demote on a per-env (or per-tile) k-of-n window (e.g. last 8 episodes: up if ≥ 50 % successes, down if ≥ 50 % hazard falls) | yes | removes single-episode noise at F ≈ 0.2-0.3 | as F1 (pair with it) |
| F3 | **Make level 0 easy**: scale `PIT_COVER` with d (e.g. 0.10 → 0.40) so level 0 has few pits; lower the level-0 depth of pits / trench to ~0.03-0.05 m and straddle to ~0.05 m. Keep the d ≥ 0.6 values unchanged (piecewise ladder) so the eval-band geometry, and therefore T*'s rows, are geometrically identical | yes (`site_terrains.py`) | gives pits, trench and straddle a level that is actually learnable; preserving the d ≥ 0.6 values keeps the STOP-0 thresholds meaningful | code + golden / unit test updates; T* rows ~3.4 GPU-h (code_sha); verify layers byte-equal at d ≥ 0.6 |
| F4 | **Knob only: longer command segments** (`KRABBY_RESAMPLE_S=20:20`, honoured in `crab_hex_env_cfg.py:528`; **not verified** that the omni command term reads it) | no | C(4.1) 0.39 → 0.68 and C(3.0-3.35) 0.65 → 0.94 at the same 40-s episode, so the same fall exposure; F*_CROSS(4.1) ≈ 0.37 | free, but it changes the walker's command-switch statistics (gate a risk), so needs a CHARTER call |
| F5 | **Knob only: longer episodes** (`KRABBY_EPISODE_S=80`) | no | C(4.1) 0.39 → 0.74, but the per-episode fall exposure doubles. For CROSS (any fall demotes) F*_CROSS at 80 s ≈ 0.39, against a baseline F that also roughly doubles, **so no net gain for CROSS**; it helps VOID only | free; inferior to F4 |
| F6 | **Knob only: skip the curriculum for hazards**: train hazards at a fixed band (`KRABBY_SITE_DIFF` e.g. 0.3:1, or the eval band 0.6:1, so level 0 lands at d ≥ 0.3 / 0.6) | no | guarantees exposure to eval-band geometry; no ladder. Risk: at d 0.6 both T* and the pilot fall 100 % on trench / ledge_down, so learning may not start | free; high risk of no signal |
| F7 | **Monitoring fix** (campaign script, not product code): stall rule on `site_crossed_frac` / `site_fail_frac` and the level instead of `site_track_p50` (e.g. stalled = level < 2 and (crossed − failed) < 0) | no (readout.py + the thresholds' stop1 block) | step 8 would see the stall | thresholds are frozen, so this needs a CHARTER entry; no GPU |

Recommended minimum before step 8, if the from-scratch chain is meant to reach d ≥ 0.6: **F1 + F3 (+ F2)**
in one code_sha move (one ≈ 3.4 GPU-h T* re-run), plus F7. F4 alone is the only knob-level change that moves
the ceiling materially, but it does nothing for pits / straddle, whose level-0 failure is real and whose level-0
pit geometry is the densest on the ladder.

## Not checked

* Per-level and per-episode training outcomes (no per-episode training records exist). The fall / cross rates
  above are per-kind rolling windows over mixed levels 0-2.
* The joint crossed × failed distribution in training (only marginals are logged).
* Why 5-11 cm vertical-edged features double the fall rate (terraces, ledges).
* Whether `KRABBY_RESAMPLE_S` / `KRABBY_EPISODE_S` reach the omni command term (seen only in the forward cfg).
* Exact per-kind episode counts (`curriculum_ledger_counts.json` is inconclusive).

## Files

* `diag/scripts/curriculum_tb_dump.py` → `diag/curriculum_tb.json` (112 site / terrain tags, 2000 its)
* `diag/scripts/curriculum_tb_table.py` → `diag/curriculum_tb_table.txt`
* `diag/scripts/curriculum_reach_mc.py` → `diag/curriculum_reach_mc.json`
* `diag/scripts/curriculum_chain.py` → `diag/curriculum_chain.json`
* `diag/scripts/curriculum_level_geometry.py` → `diag/curriculum_level_geometry.json`
* `diag/scripts/curriculum_eval_rmax.py` → `diag/curriculum_eval_rmax.json` (all SITE6_tstar / SITE7_pilot rows)
* `diag/scripts/curriculum_spawn_feet.py` → `diag/curriculum_spawn_feet.json`
* `diag/scripts/curriculum_ledger_counts.py` → `diag/curriculum_ledger_counts.json` (inconclusive, not used)
