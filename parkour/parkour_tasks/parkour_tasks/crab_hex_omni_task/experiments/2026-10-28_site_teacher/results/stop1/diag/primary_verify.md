# Adversarial verification of `primary.md` (question P: primary rows 0/200)

Verifier re-derived every number below from the primary data with its own scripts (CPU only, read-only on rows, run
dir and code). Scripts: `diag/scripts/verify_tf.py` → `diag/verify_tf.json` (tfevents), `verify_eps.py` →
`verify_eps.json` + `verify_eps.log` (own raster lookup and own geometry measurement, no `attribution.py`),
`verify_scan.py` → `verify_scan.json` (encoder shares, saliency, weight change, history latent), `verify_tables.py`,
`verify_diff.py`. "Theirs" = the investigator's numbers in `primary.md`; "mine" = re-derived.

## Verdict per claim

| # | claim | verdict | why |
|---|---|---|---|
| 1 | Primary rows sit at site d U(0.6, 1) = levels 5.4–9; pilot trench column 1.17 → 0.14, ledge_down 0.95–1.46 | **confirmed** | d_site = L/9: `parkour_terrain_generator.py:88-93` (`row/(num_rows-1)`, `random_difficulty: false` env.yaml:1035), `difficulty_range (0.2,1)` env.yaml:1028, `gen_d_range (0.2,1)` / `site_d_range (0,1)` env.yaml:560-565, `site_terrains.site_difficulty` → u = L/9, d_site = L/9. Eval `layers.npz` `site_d_range [0.6,1]`, tile_d p10–p90 0.636–0.979 (both seeds). Own raster measurement (36 radial lines through the kind / surface0 rasters, not the ladder formula): trench width mean 0.392 / 0.391 m (range 0.33–0.44), depth 0.384 / 0.380 m (0.31–0.45), inner rim p50 2.18 m, outer 2.60 m; ledge drop 0.293 / 0.290 m (level raster, pad edge 1.74 m); cross_r 3.07–3.12 (trench) / 3.20 (ledge). tfevents (`verify_tf.json`): trench first10 1.17, last100 0.14, max of mean 1.17; ledge_down 1.46 / 1.20 / 1.77; 250-it bins reproduce theirs exactly (trench 0.74, 0.48, 0.68, 0.38, 0.36, 0.44, 0.23, 0.21). Iterations whose per-kind mean ≥ 2: 0 for both kinds. |
| 2 | Even at levels 0–1 the pilot failed 56 % / 44 %, crossed 32 % / 42 %, slopes negative, promote/demote 28/58 and 39/52 | **confirmed** | `site_fail_frac` last value trench 0.559, ledge_down 0.440; `site_crossed_frac` 0.320 / 0.424; OLS slope last 1000 its −2.74e-4 / −2.34e-4; promote / demote sums 28 / 58 and 39 / 52 (index, logged once per it); flat column fail 0.232 at level 5.5. Column count: proportions env.yaml:570/616 = 0.05 × 20 cols = 1 column each (pits has 0.10 = 2 columns, env.yaml:524; "one column per kind" is slightly off for pits only); 256 envs / 20 cols = 12.8 envs. Caveat: `site_fail_frac` is a rolling ledger over the last ≤ 1024 episodes of the kind, not a per-level number; "at levels 0–1" is inferred from the column's mean level (0.14 / 1.2), not from per-env levels (not logged). |
| 3 | All 1600 primary + twin episodes end in a fall at the 0.5 rad tilt limit, hip force 0, r_max < cross_r, foot loads on a trench / lower cell 0.3–1.2 s before | **confirmed / partly** | Mine: `termination_reason` fall 100/100 in all 16 rows, `crab_failure` True on the last recorded step 100/100, tilt at last step 0.476–0.4998 rad (`limit_angle 0.5`, `parkour_mdp_cfg.py:1377`), crossed 0 / 100 everywhere, spawn r0 = 0.000 (tile centre). Trench root r_max p50 1.98–2.10 m (rim 2.18), lead foot 2.32–2.42 m; ledge root r_max 1.42–1.67 m. Fall − first loaded-void-foot: trench p50 0.32–0.49 s, ledge 0.60–1.20 s (theirs 0.26–0.47 / 0.60–1.20). **Partly**: the count "loaded foot on a trench cell in 169–189 of 200" depends on the pixel convention — `site_raster.world_pixel` rounds the pixel index, my lookup floors it (a 0.04 m shift), and under mine only 125 / 134 of 200 (pilot / T*) episodes have a loaded foot centre on a trench cell; a foot centre OVER a trench cell at some step is 95–100 / 100 under both. Hip force not re-checked (crab_failure flag + tilt 0.48–0.50 suffice). |
| 4 | Neither teacher slows or stops at a rim | **confirmed** | Mean root speed over the 1 s before the lead foot passes the rim: trench pilot 0.238 / 0.239, T* 0.240 / 0.243 m/s; ledge pilot 0.248 / 0.246, T* 0.223 / 0.232 (cmd 0.25). Speed with the root 0.8–1.6 m inside the rim 0.238–0.256. Minimum smoothed speed after the lead foot passes the rim, p10: pilot 0.14–0.20, T* 0.06–0.19 (T* occasionally slows, the pilot does not). The "0.6–0.75 m/s in the last 0.8 m is the pitch-over" statement not re-derived. |
| 5 | Pilot differs measurably: ledge fall time +0.87 s, r_max +0.20 m, root off the pad 81 vs 7 / 200, approach +0.023 m/s; trench +0.29 s, lead foot −0.042 m, 38 % vs 10.5 % falls after the lat_l switch | **confirmed** | Paired on env_index (same tile and d in 200/200), pooled es1–2: ledge t_end +0.874 (SE 0.066, 170 pos / 29 neg), r_max +0.201 (0.015), root past 1.7 m 81 (37+44) vs 7 (4+3), v_before_rim +0.023 (0.003); ledge_flat +0.579 (0.065), 73 vs 31; trench +0.289 (0.081), r_max +0.009 (0.013, n.s.), lead −0.042 (0.010); hold at fall trench pilot lat_l 76 / 200 (38 %), T* 21 / 200 (10.5 %; CHARTER's "179/200 in fwd" for T* reproduced). Per seed the trench fall-time gain is es1 +0.12 (0.12) / es2 +0.46 (0.10): es1 alone is n.s. |
| 6 | Twins are not episode-identical; gap 0.0 is a floor effect | **confirmed** | 0 / 800 root-identical pairs; first divergence > 1 mm p50 0.28–0.30 s (trench), 0.08–0.12 s (ledge); max separation p50 0.23–0.35 m; same end step 0–6 / 100. Paired normal − flat fall time: pilot trench −0.155 (0.058), pilot ledge +0.023 (0.061), T* trench −0.116 (0.106), T* ledge −0.273 (0.062); T* ledge r_max −0.093 (0.013), root past rim −0.12 (0.027). All identical to theirs. Both arms 0 completion, so the gate-c statistic cannot move. |
| 7 | Under v1 the whole true scan (89:197) is inside the encoder input (75:207); encoder input ≈ 71 % leaked prop-tail; pilot less scan-sensitive; scan weights moved 3 % | **confirmed** | `actor_critic_with_encoder.py:96` `obs[:, num_prop:num_prop+num_scan]` with 75 / 132 (agent.yaml:84-85, `obs_layout.V1_NETWORK_SIZES`); true blocks `obs_layout.blocks("v1")` = 89 / 108 / 9 / 53 / 890. On 3000 own es1 trench + ledge bank states: effective first-layer input share (col-norm × std) prop-tail 0.709 T* / 0.724 pilot, true scan 0.251 / 0.232; scan input std 0.062 / 0.057, prop-tail 0.61; 13 % of true-scan readings sit at the ±1 clip. Eval-forward gradient saliency on the scan block 41.9 (T*) vs 36.3 (pilot); prop 1216 vs 1074. Flat-counterfactual |Δa| from `results/probes`: 0.330 / 0.636 T*, 0.266 / 0.535 pilot (confirmed). IG shares (0.0075 / 0.0255 vs 0.0071 / 0.0232) not re-checked (key not located in the probe JSONs). Scan-column weight change 0.032; backbone 0.084–0.115. |
| 8 | Aside: the history latent is constant under v1 | **confirmed** | Across 3000 states the history latent's per-dim std is 1.5e-6 (both teachers), |mean| 0.009; history-block saliency 2.7e-4 / 3.3e-4 vs prop ≈ 1100. Added: `actor.history_encoder.encoder.0.weight` changed 134 % (relative) in the pilot's 2000 its while its output stayed constant — the module is being pushed by the optimiser yet contributes nothing, worth a look for v2's history encoder (not investigated). |
| 9 | 11000 site-stage iterations on v2 are very unlikely to reach level 5.4 under the current curriculum | **partly (unsupported as a quantitative projection)** | The arithmetic holds ((5.4 − 1.2..1.5)/11000 = 3.6e-4..3.8e-4 per it; pilot trench −2.7e-4, ledge −2.3e-4; ramps +4.4e-4 last 1000, +7.3e-4 overall; `pipeline_site.yaml` p2a: `iters: 11000`, `resume: c6x`, same cmd pool / mix / doses + site DR). But the extrapolation assumes a linear climb: the pilot's own flat column went 1.0 → 5.6 in ~750 its (slope ≈ 6e-3) once the skill existed, so a kind that becomes crossable climbs in hundreds of iterations, not thousands; and step 8 starts from a different policy (v2 c6x, from scratch) whose slopes the pilot does not measure. The qualitative point stands: nothing in the pilot shows trench / ledge_down climbing, and the promotion rule (`site_task_math.py:153-154`: CROSS/VOID up needs `crossed & ~failed & ratio > 0.7`; VOID down = `failed & ~crossed`, CROSS down = `failed | ratio < 0.4`) with a cmd pool that crosses in only ≈ 1/3 of episodes even on the blind-traversable ramps column (crossed 0.33) caps promotion at roughly 1/3 × (1 − fail) per episode, so any kind with fail ≳ 0.25 at level 0 drifts down. |

## What the investigation missed or under-weighted

1. **The cause ordering is backwards for the step-8 decision.** "Never trained at that difficulty" is the
   consequence; the primary fact in the data is that the pilot (and, by the same ledger, whatever step 8 produces
   under this rule) **fails the easiest trench and ledge it is ever shown**: fail 0.56 on a 0.15–0.19 m wide,
   0.10–0.15 m deep trench column vs 0.23 on the level-5.5 flat column, and 0.44 on 0.08–0.12 m drops. The eval rows
   at d 0.6–1 add nothing to that: they could not have read other than 0/200. So the step-8 question is not
   "will the curriculum climb 5 levels in 11000 its" but "can the policy learn level-0 crossing under these terms
   at all". Curriculum-pace fixes (more columns, more iterations, an early slope read) do not touch that; only a
   change in what the hazard columns reward / require does, and that should be tested at level 0 before step 8.
2. **Why level-0 trenches fail is unexamined.** A 0.15–0.20 m slot with vertical riser walls (`vertical_edges:
   true`, env.yaml:467) is a foot trap, not a gap: a footpad that lands in it is held against the wall, which is a
   trip mechanism independent of perception, and under v1's 0.3 m ray pitch the slot is sub-sampled. Nothing in
   the pilot's records resolves this (no per-episode training records; `site_fail_frac` is per column, not per
   cause). Not checked; it is the single most decision-relevant unknown, and it would make the ladder's "easy end"
   the hard end.
3. **The void penalty and the promotion rule pull against each other on the trench column**: `KRABBY_SITE_VOID_W
   = −1.0` (contact-gated) penalises the loaded foot-in-trench event that a 0.15 m slot makes nearly unavoidable,
   while promotion needs a crossing. Whether this term is why the trench column sank (pits, the other VOID kind,
   sank to 0.01 with crossed 0.09) is not separable from the pilot alone; the offline replay in `results/replay/`
   could be re-read for the per-column void income at level 0. Not checked here.
4. **Per-seed fragility of the trench gain**: the +0.29 s trench survival gain is es2-driven (es1 +0.12 ± 0.12).
   Only the ledge_down differences are robust per seed.
5. **The "loaded foot on a trench cell" counts are convention-sensitive** (round vs floor pixel, item 3 above);
   the report's 85–95 % should be read as "≥ 60 % under a strict foot-centre rule, ≥ 95 % for any foot over the
   void".
6. Minor: pits has two training columns (proportion 0.10), not one; the T*-side report numbers (CHARTER
   179/200 fwd falls) are reproduced.

## Corrected cause (two or three sentences)

Both teachers read 0/200 because the eval rows (trench 0.33–0.45 m wide and 0.31–0.45 m deep, ledge drop
0.23–0.35 m, levels 5.4–9) are 4–5 curriculum levels above anything the pilot saw, and both walk into the hazard at
the commanded speed and tilt past 0.5 rad within 0.3–1.2 s of loading a foot over it; the pilot is measurably more
robust on ledge_down (+0.87 s, root off the pad 81 vs 7 / 200) and that gain is blind, not perceptual (it survives
scan ablation; scan saliency and counterfactual response are at or below T*'s, and under v1 the scan encoder's
input is 71 % leaked proprio). The deeper cause is upstream of the difficulty gap: under the current task terms
and promotion rule the pilot fails 56 % / 44 % of episodes on the easiest trench / ledge it is given (vs 23 % on
level-5.5 flat), so the hazard columns drift down from level 1 and the "never trained there" state is
self-sustaining; step 8 as specified repeats that loop, and the fix to test first is level-0 learnability of the
crossing (foot-trap geometry of narrow vertical-walled trenches, the void penalty vs the crossing requirement,
and a command share that asks for the crossing), not the climb rate.

## Files written

- `diag/primary_verify.md` (this file), `diag/verify_tf.json`, `diag/verify_eps.json`, `diag/verify_eps.log`,
  `diag/verify_scan.json`; scripts under `diag/scripts/verify_*.py`.
