# STOP-1 diagnostic P: why the primary rows read 0/200 for both teachers

Question: the pilot (SITE7_pilot, model_27991) and T* (model_25992) both score 0/200 "completed AND crossed" on
`site_trench__omni` and `site_ledge_down__omni`. Did the pilot never train at that difficulty, or did it train there
and fail? What does that mean for step 8?

CPU only. Read-only on the rows, the run dir and the code. Scripts are in `diag/scripts/` (listed at the end).

## Verdict

**Mostly "never trained at that difficulty". Below that sits a second cause: the curriculum could not move the pilot
up even from the easiest level.**

- **Difficulty gap.** The primary rows draw site difficulty d in U(0.6, 1.0). That is training levels 5.4–9. The
  pilot's trench column fell from level 1.17 to 0.14 during the run. Its ledge_down column stayed between about 0.95
  and 1.46. Neither column's mean ever went above its starting value.
- **It fails at the easy end too.** At levels 0–1 the pilot still failed 56 % of trench episodes and crossed 32 %.
  On ledge_down it failed 44 % and crossed 42 %. Both level slopes are negative.
- **Same failure on the eval rows.** Both teachers walk into the hazard at the commanded speed and load a front
  foot over the void. The body then pitches to the 0.5 rad crab_failure limit, 0.3–1.2 s later.
- **The pilot does differ measurably**, on ledge_down most of all: it survives +0.87 s longer and gets the body off
  the pad in 81 of 200 episodes, against 7 of 200 for T*.
- **The difference is not perceptual.** The pilot does not slow at the rim. Its saliency, integrated-gradient (IG)
  share and flat-counterfactual response to the scan are equal to or below T*'s. About two thirds of the ledge
  gain survives scan ablation.
- **Step 8 will not reach the band as it stands.** Its site stage keeps this curriculum, this mix and these doses
  for 11000 iterations, and adds harder site DR. The pilot's slopes on these two kinds were negative. Reaching even
  the bottom of the eval band needs about +3.6e-4 to +3.8e-4 levels per iteration, sustained from the first
  iteration. No crossing kind managed that except ramps, and ramps is blind-traversable. So gate b is likely to read
  0/200 again, and gate c's ablation gap will again be 0 by floor.

## (a) Eval geometry against the levels the pilot trained at

**The ladder mapping, from code and config:**
- In curriculum mode the generator sets `difficulty = row/(num_rows-1)` when `random_difficulty` is False
  (`parkour_isaaclab/terrains/parkour_terrain_generator.py:88-93`).
- The pilot's `params/env.yaml` has `random_difficulty: false` (line 1035), `difficulty_range (0.2, 1.0)`
  (line 1028), `site_d_range (0.0, 1.0)` and `gen_d_range (0.2, 1.0)` (lines 560-565), and
  `max_init_terrain_level: 2` (line 1056).
- `site_difficulty` (`terrains/omni/site_terrains.py:212-221`) then gives `d_site = L/9` at level L.
- **Eval rows:** `KRABBY_SITE_DIFF 0.6:1` with random generation, so `d_site ~ U(0.6, 1.0)`
  (`manifests/scenarios_site.yaml`). The dumped `layers.npz` confirms `site_d_range [0.6, 1]` and `gen_d_range [0.2, 1]`.

**Ladders** (`site_terrains.py:110-129`):
- trench: width 0.15 + 0.30 d (cap 0.45), depth 0.10 + 0.35 d. The ring is centred at 2.4 m, and
  `cross_r = 2.4 + w/2 + 0.5`.
- ledge_down: the pad disc (r ≤ 1.7 m) is raised by h = 0.05 + 0.30 d (cap 0.35), with `cross_r = 1.7 + 1.5 = 3.2`.

| level L (d = L/9) | trench width (m) | trench depth (m) | ledge drop (m) |
|---|---|---|---|
| 0 | 0.150 | 0.100 | 0.050 |
| 1 | 0.183 | 0.139 | 0.083 |
| 2 | 0.217 | 0.178 | 0.117 |
| 3 | 0.250 | 0.217 | 0.150 |
| 5 | 0.317 | 0.294 | 0.217 |
| 6 | 0.350 | 0.333 | 0.250 |
| 9 | 0.450 | 0.450 | 0.350 |
| **eval rows, measured** (`layers.npz`, 100 episode tiles per seed, es1 / es2) | 0.33–0.45, mean 0.393 / 0.390 | 0.31–0.45, mean 0.383 / 0.380 | 0.23–0.35, mean 0.293 / 0.290 |

The eval rows also measure `tile_d` p10–p90 at 0.64–0.98, `cross_r` at 3.07–3.12 m (trench) and 3.2 m (ledge), and
the trench inner rim at 2.18–2.23 m. Both teachers get the same tile on all 100 env_index per row and seed (paired
check in `primary_episodes.json` → `pilot_vs_tstar.*.same_tile_and_d = 100`).

**What the pilot reached** (tfevents `Metrics/base_parkour/site_*`, `tf_site.json` and `promo_balance.json`):

| kind | level, first 10 its | mean of the last 100 its | max of the mean level | slope, all its / last 1000 its (levels/it) | crossed frac (last 1024 eps) | fail frac | promote / demote sums (index) |
|---|---|---|---|---|---|---|---|
| trench | 1.17 | 0.14 | 1.17 | −2.8e-4 / −2.7e-4 | 0.32 | 0.56 | 28 / 58 |
| ledge_down | 1.46 | 1.20 | 1.77 | +1.2e-4 / −2.3e-4 | 0.42 | 0.44 | 39 / 52 |
| ramps (best crossing kind) | 1.08 | 2.31 | 3.25 | +7.3e-4 / +4.4e-4 | 0.33 | 0.28 | 25 / 28 |
| flat (no crossing needed) | 1.00 | 5.51 | 6.31 | +1.6e-3 / +7e-6 | – | 0.23 | 302 / 91 |

**Trench level means by 250-iteration bin:** 0.74, 0.48, 0.68, 0.38, 0.36, 0.44, 0.23, 0.21.
**Ledge_down level means by 250-iteration bin:** 1.19, 1.12, 0.95, 0.97, 1.44, 1.36, 1.21, 1.23.

In metres:
- The pilot's trench column spent the run at about d ≤ 0.13: widths 0.15–0.19 m, depths 0.10–0.15 m.
- Its ledge column spent the run at about d 0.1–0.2: drops of roughly 0.08–0.12 m.
- The eval band starts at a 0.33 m wide, 0.31 m deep trench and a 0.23 m drop.

**Not checked: per-env level maxima.** Only per-kind means are logged. The env count per kind is about 13: 256 envs
(`params/env.yaml:86`) split contiguously over 20 columns (`IsaacLab terrain_importer.py:348`). So a few envs could
have touched level 2–3 early on. With a mean of 0.14 at the end and a negative slope throughout, none can have
trained at levels ≥ 5.

## (b) How the episodes end, pilot against T*

**The eval timeline:**
- prologue 0–1.5 s;
- stand 1.5–9.5 s;
- fwd (0.25 m/s, world +x) 9.5–17.5 s;
- lat_l 17.5–25.5 s.

On the nominal path, the robot crosses the trench ring and the pad edge once (fwd, then lat_l) and reaches
`cross_r` during diag. So success needs one crossing, then surviving to 80 s.

**Every one of the 1600 episodes ends in a fall:**
- 4 rows × 2 seeds × 2 teachers × 100 episodes, `scenario_metrics.json` `termination_reason`.
- The tilt at the last recorded step is 0.48–0.50 rad in every episode. The `crab_failure` `bad_orientation` limit is
  0.5 rad (`crab_hex_forward_task/config/crab_hex/agents/parkour_mdp_cfg.py:1372-1381`, inherited by the omni
  terminations at `crab_hex_omni_rewards.py:903`).
- Hip force over the last 3 steps is 0 N in all of them, so no fall is a 500 N hip-contact trigger.
- No episode crosses (`r_max < cross_r` everywhere). These are pitch-over falls at the near rim.

Medians are pooled per row, with [p10, p90]. The full per-seed tables come from `scripts/tables.py`.

**Trench** (rim at r ≈ 2.20 m, trench band 2.2–2.6 m):

| | pilot | pilot _flat | T* | T* _flat |
|---|---|---|---|---|
| fall time (s), es1 / es2 | 16.67 / 16.96 | 17.37 / 17.62 | 16.59 / 16.58 | 16.73 / 16.62 |
| hold at fall, pooled 200 | fwd 124, lat_l 76 | fwd 98, lat_l 102 | fwd 179, lat_l 21 | fwd 176, lat_l 23, diag 1 |
| root r_max (m), es1 | 1.98 [1.86, 2.30] | 2.06 | 2.04 [1.88, 2.19] | 2.06 |
| root past the far rim | 0 / 200 | 0 | 0 | 2 |
| lead foot r_max (m), es1 | 2.33 [2.25, 2.49] | 2.35 | 2.39 [2.27, 2.56] | 2.42 |
| episodes with a foot over trench cells | 200 / 200 | 200 | 200 | 200 |
| … with a loaded foot (> 1 N) on trench cells | 189 | 184 | 169 | 173 |
| … with that inside the last 1 s | 189 | 183 | 168 | 172 |
| lead foot passes the rim (s), es1 | 15.36 | 15.49 | 15.42 | 15.51 |
| first loaded void foot (s), es1 | 16.24 | 16.45 | 16.16 | 16.36 |
| fall − first loaded void foot (s), es1 / es2 | 0.40 / 0.47 | 0.46 / 0.36 | 0.36 / 0.30 | 0.34 / 0.26 |
| root z drop at the fall (m) | 0.10 | 0.10–0.11 | 0.09–0.10 | 0.10 |

**Ledge_down** (pad edge at 1.7 m; robot spawns on the raised pad):

| | pilot | pilot _flat | T* | T* _flat |
|---|---|---|---|---|
| fall time (s), es1 / es2 | 15.40 / 15.42 | 15.32 / 15.49 | 14.47 / 14.18 | 14.47 / 14.63 |
| hold at fall, pooled | fwd 199, lat_l 1 | fwd 199, lat_l 1 | fwd 200 | fwd 200 |
| root r_max (m), es1 / es2 | 1.65 / 1.67 | 1.58 / 1.61 | 1.45 / 1.42 | 1.53 / 1.51 |
| root off the pad (r > 1.7), pooled | **81 / 200** | 73 | **7** | 31 |
| first loaded foot on the lower level (s), es1 | 14.48 | 14.41 | 13.38 | 13.56 |
| fall − first loaded lower foot (s), es1 / es2 | 1.04 / 1.12 | 0.96 / 1.20 | 0.62 / 0.60 | 0.74 / 0.68 |

**Speed near the rim** (finite-difference root speed, `primary_episodes.json` `speed_vs_root_minus_rim`, from 1 s
into fwd):
- While the root is more than 0.8 m inside the rim, both teachers walk at 0.21–0.28 m/s against the commanded 0.25.
- The mean speed over the 1 s before the lead foot passes the rim is 0.24 m/s for both on the trench (pilot 0.238 /
  0.237, T* 0.240 / 0.242).
- On the ledge it is 0.25 m/s for the pilot against 0.22–0.23 for T*.
- The rise to 0.6–0.75 m/s in the last 0.8 m is the pitch-over itself.
- **Neither teacher slows or stops at a rim.** After the lead foot passes the rim, the minimum smoothed speed has p10
  0.19–0.20 for the pilot and 0.11–0.17 for T* on the trench, and 0.14–0.17 against 0.06 on the ledge. If anything,
  T* is the one that occasionally slows.

## (c) Where the pilot differs from T*

Pilot − T*, paired on env_index, pooled es1+es2 (n = 200), mean (SE). From `twin_paired.json`:

| row | fall time (s) | root r_max (m) | lead foot r_max (m) | first loaded void foot (s) | fall − void contact (s) | speed 1 s before the rim (m/s) | root past the rim (share) |
|---|---|---|---|---|---|---|---|
| trench | +0.29 (0.08) | +0.009 (0.013) | −0.042 (0.010) | +0.28 (0.09) | +0.08 (0.06) | −0.001 (0.002) | 0 |
| trench_flat | +0.33 (0.09) | +0.011 (0.011) | −0.051 (0.009) | +0.29 (0.09) | +0.17 (0.06) | −0.005 (0.002) | −0.01 |
| ledge_down | **+0.87 (0.07)** | **+0.20 (0.015)** | +0.062 (0.011) | +0.57 (0.06) | +0.31 (0.05) | +0.023 (0.003) | **+0.37 (0.04)** |
| ledge_down_flat | +0.58 (0.07) | +0.10 (0.016) | +0.034 (0.011) | +0.41 (0.06) | +0.16 (0.06) | +0.011 (0.002) | +0.21 (0.04) |

- **Trench.** The pilot lasts about 0.3 s longer: 38 % of its falls come after the fwd → lat_l switch, against
  10.5 % for T*. It reaches the same root radius and its front feet go about 4 cm less far into the trench. The
  mechanism and the fall location are the same.
- **Ledge_down.** The pilot gets the body about 0.2 m further down the step and off the pad 5× as often. It plants
  the first lower foot 0.57 s later and survives 0.3 s longer after that contact. This fits the curriculum: it trained
  on 0.08–0.12 m drops with 42 % crossings, so it learned a somewhat better blind step-down. It still pitches over on
  0.23–0.35 m drops.
- **None of these gains comes from the scan.** The pilot approaches faster, not slower. 0.58 s of the 0.87 s ledge
  gain remains when both teachers are scan-ablated.

## (d) The `_flat` twins: identical, or failing the same way?

**They are not identical.** Twin pairs (same teacher, seed and env_index) never stay together:
- 0 of 800 pairs are root-identical (`twins` in `primary_episodes.json`);
- every pair diverges by more than 1 mm within 0.06–0.30 s (median first divergence 0.08–0.30 s);
- the pairs end up a median of 0.23–0.35 m apart;
- end times differ by 0.47–0.98 s in mean absolute value;
- end steps match in only 0–6 of 100 per row.

**So the scan does change actions from the first steps.** On the pad the true scan carries the 2 cm roughness, and
on ledge_down the drop sits at the edge of the ±1.2 × ±1.7 m grid. The flat ablation writes the nominal-level
reading instead.

**Both twins fail every episode, so gate c's gap of 0.0 is a floor effect**, not identity: completion and success are
0 in both arms.

Paired normal − _flat, pooled es1+es2, mean (SE):

| teacher, row | fall time (s) | root r_max (m) | root past the rim (share) |
|---|---|---|---|
| pilot, trench | −0.155 (0.058) | −0.029 (0.012) | 0 |
| pilot, ledge_down | +0.023 (0.061) | +0.010 (0.016) | +0.04 (0.04) |
| T*, trench | −0.116 (0.106) | −0.028 (0.012) | −0.01 (0.01) |
| T*, ledge_down | **−0.273 (0.062)** | **−0.093 (0.013)** | **−0.12 (0.03)** |

Where the scan matters at all it slightly hurts. T* with its true scan falls 0.27 s sooner on the ledge than blind.
The pilot has lost that harmful response: its ledge normal − flat is +0.02 s. That loss accounts for about 0.3 s of
its ledge gain over T*. **The pilot unlearned a bad scan reaction; it did not learn a useful one.**

## (e) Could the pilot use the scan under obs layout v1?

**The scan does reach the network, but it is drowned out.**

**The true v1 blocks:** prop 0:89 | scan 89:197 | priv_explicit 197:206 | priv_latent 206:259 | history 259:1149
(`config/crab_hex/obs_layout.py:27-37`).

**The network slices** (75 / 132 / 9 / 41 / 10, `obs_layout.py:87`; `scripts/rsl_rl/modules/actor_critic_with_encoder.py:96-120`):
- prop 0:75;
- scan encoder 75:207;
- priv_explicit 207:216 (the estimator writes this slot, which holds true priv_latent columns);
- priv_latent 216:257;
- history = the last 750 columns, 399:1149, viewed as 10 × 75.

**So all 108 true scan columns are inside the encoder's input.** The bug does not hide the scan. It adds 24 other
columns to the encoder input: 14 prop-tail columns (actions, contacts, velocity), the 9 true priv_explicit columns
and column 206 (mass).

Measured on the pilot's and T*'s own es1 trench + ledge bank states (4000 states each, `scan_encoder_weights.json`):

| | T* | pilot |
|---|---|---|
| scan-encoder first layer, effective input share (column-weight norm × input std): 14 prop-tail columns | 0.709 | 0.723 |
| … 108 true scan columns | 0.250 | 0.233 |
| … 9 priv_explicit + mass | 0.041 | 0.044 |
| eval-forward gradient saliency Σ_j \|∂a_j/∂x\|, true scan block | 41.95 | 36.33 (−13 %) |
| … 14 prop-tail columns into the scan encoder | 31.12 | 29.14 |
| … whole true prop block | 1216 | 1073 |
| IG scan share, trench / ledge (`results/probes/*.json`) | 0.0075 / 0.0255 | 0.0071 / 0.0232 |
| flat-counterfactual mean \|Δa\| on hazard states, trench / ledge (`results/probes`) | 0.330 / 0.636 | 0.266 / 0.535 |
| relative weight change, pilot vs T*: scan-encoder layer 0 on the scan columns | – | 0.032 |
| … actor backbone layers | – | 0.084–0.115 |

- **The v1 scan is weak on two counts.**
  - Its input std on these rows is only 0.06, against 0.61 for the leaked prop-tail columns. The 0.3 m, 9 × 12 grid
    saturates on pits deeper than about 0.21 m (`PLAN.md:25-27`).
  - Inside the encoder, the 14 leaked columns carry about 71 % of the effective input.
- **The pilot's 2000 site iterations barely moved the encoder's scan weights (3 %).** The pilot is less
  scan-sensitive than T* on every probe, matching the STOP-1 contrast ratio of 1.01.
- **In principle, yes:** under v1 the pilot could have read the trench, since every eval fall is scan-visible (STOP-0
  `scan_visibility` share 1.0).
- **In practice, no:**
  - it never trained at a difficulty where reading it pays;
  - at levels 0–1 the trench is 0.15–0.18 m wide, near the 0.3 m ray pitch;
  - the encoder's input is dominated by non-scan columns.

**Aside: the history latent is constant under v1** (observed, not investigated further; `scripts/history_latent.py`,
`scripts/history_cols.py`).
- On the same bank states the history-encoder latent has std 0.0 across states for both teachers. The history input
  columns themselves have std 0.26.
- The encoder's first layer outputs std 0.002, so the 10-frame history contributes a near-constant to the actions.
- The eval-forward gradient on the history block is about 3e-4, and the probes' IG share is about 5e-7.
- So under v1 both T* and the pilot run effectively history-free. This matters as context for the history rule
  (settled 6) and for v2's history encoder.

## What this means for step 8

**Step 8's site stage** (`chain/pipeline_site.yaml:457-520`) runs 11000 iterations (8000 plus the +3000 spent up
front). It resumes from v2 c6x and keeps the default mix: one column each for trench and ledge_down, so about 13 of
256 envs per kind. It keeps the same cmd pool, the same promotion rule (`KRABBY_SITE_PROMOTE=1`) and the same doses,
and **adds** site DR (friction 0.25–1.25, delay 0–2, prop noise).

**Reaching the band needs a sustained climb.** The lower edge of the eval band (d = 0.6) is level 5.4. From the init
levels 0–2 (mean ≈ 1.2–1.5), that needs a net slope of at least (5.4 − 1.2..1.5)/11000 ≈ +3.6e-4 to +3.8e-4
levels/iteration, sustained from the first site iteration. Covering the band (levels 6–9) needs more.

**Measured slopes in the pilot:**
- trench −2.7e-4;
- ledge_down −2.3e-4;
- the best crossing kind, ramps (blind-traversable), +4.4e-4;
- every other crossing kind ≤ +1.6e-4.

**The pilot shows a structural limit on the crossing and void kinds:**
- **Promotion needs a crossing**, and only 32–42 % of training episodes cross even at levels 0–1. The command pool
  sends the rest standing, turning or sideways (`omni_exposure.promotion_mask_site`, `mdp/omni_exposure.py:600-628`).
- **Demotion fires on any failure** (cross kinds: failed or ratio < 0.4; void kinds: failed and not crossed). The
  flat column already fails 23 % of episodes, under 0–180 kg payload and 40 s episodes.
- **So these columns settle at low levels** unless the hazard failure rate drops sharply even at level 0.

**v2's finer scan could help at the easy end.** At 0.15 m pitch a 0.15 m trench is always sampled. But nothing in the
pilot shows the curriculum able to carry a kind about 5 levels up in 11000 iterations. Site DR makes falls more
likely, not less.

**Expected outcome of step 8 as specified:** primary-row success 0/200 again, from the same floor (never trained
there). Gate c's ablation gap will again be 0 by construction. The read will not tell a perception gain from no gain.

## Candidate fixes (for the main session to weigh; none applied)

1. **Report-only ladder rows.** Add rows for trench and ledge_down at site d 0.0–0.3 and 0.3–0.6 (manifest spec,
   report-only; gate lines untouched), and run them for T*, the pilot, and each step-8 stage read.
   - No product code.
   - Turns the 0/200 floor into a measurable curve, and shows whether v2 improves anywhere on the ladder.
   - Cost: about 1.3 min of GPU per 100-episode row (stamps 08:28:24 → 08:29:44), about 11 min per teacher for 8 rows.
2. **Pre-registered early read in step 8.** At site-stage iteration about 3000, fit the trench and ledge_down level
   slopes. If the level projected at 11000 is below 5.4, stop and ask.
   - No product code.
   - Saves up to about 8000 iterations: about 4.7 GPU-h at the pilot's 2.15 s/it (`pilot/summary.txt`).
3. **Curriculum change for the crossing and void kinds.** Three options:
   - on hazard columns, give a share of episodes an outward translation command long enough to reach `cross_r`;
   - demote only on a hazard-caused failure (attribution's fall-window rule), not on any failure;
   - do not require "crossed" when the episode's command never asked for that displacement.

   Each option:
   - Product code (`omni_exposure.py` / `site_task_math.py`, plus tests and a code_sha re-pin).
   - Raises the equilibrium level, so payload, turning or standing episodes no longer pin hazard columns at level 0.
   - Cost: code and tests, plus a pilot-length smoke of about 2000 iterations (about 1.2 GPU-h) to show a positive
     slope before step 8.
4. **More episodes per hazard kind.** Use `KRABBY_SITE_MIX` to give trench and ledge_down more columns (for example 3
   each instead of 1), and/or raise `num_envs` from 256. The memory note says a 256-env process is latency-bound, so
   more envs may cost almost nothing (untested).
   - No product code; a training-mix decision.
   - Triples the promotion decisions per iteration. Does not fix a negative drift.
   - Cost: about neutral GPU time per iteration.
5. **A user decision.** Either keep the frozen d 0.6–1 primary lines and accept a likely floor read, or pre-register
   a lower-band co-read before step 8 runs. The thresholds are frozen and not edited here.

## Files

**Scripts** (all CPU, `CUDA_VISIBLE_DEVICES=`), in
`/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/results/stop1/diag/scripts/`:
- `primary_episodes.py` → `diag/primary_episodes.json`: per-episode anatomy of 16 rows, twin and pair stats;
- `tables.py`: markdown tables from that JSON;
- `twin_paired.py` → `diag/twin_paired.json`: pooled paired normal − flat and pilot − T*;
- `tf_site.py` → `diag/tf_site.json`: pilot site tfevents, 250-iteration bins;
- `promo_balance.py` → `diag/promo_balance.json`: per-kind levels, slopes, promote / demote sums, projection;
- `scan_encoder_weights.py` → `diag/scan_encoder_weights.json`: v1 encoder input shares, saliency, weight change;
- `history_latent.py`, `history_cols.py`: the history-latent aside (prints only);
- `peek.py`: npz key dump.

**Inputs:**
- `rows/lr/{SITE7_pilot,SITE6_tstar}/site_{trench,ledge_down}__omni{,_flat}/seed00{1,2}/*`;
- pilot run `logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot` (tfevents and `params/env.yaml`);
- `results/probes/*.json`;
- `results/stop0/stop0_read.json`;
- `results/stop1/stop1_read.json`.
