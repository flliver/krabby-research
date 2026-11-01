# Construction-site omni teacher (phase 1): REPORT

**Result: not accepted. At the step-9 gate read (seed A p3b `model_28992.pt` vs T\*, es1–2) gates a, b, c and d FAIL
and e PASSES. b: the hazard curriculum never trained near the pre-registered primary band, and both teachers read
0/200 completed-and-crossed on trench and on ledge_down. a: one line fails, the suite back hold, which overshoots to
1.135 × command (T\* 0.989). c: with 0/200 on both teachers there was nothing to ablate. d: the gradient contrast
(0.685 / 0.701 vs T\*'s 0.988 / 1.012) tracks how far the v2 scan is from its training mean, so it does not show scan
use either way. These rows hold: field_hard, field_light, ring_obst, field_turn, the shallow rows, side22 and payload
135 kg all pass gate a. On the report-only low band, ledge_down d 0.3–0.6 rises 0.29 → 0.59 (+0.30, CI 0.23–0.37),
which is real and not a speed effect. Blockers are at parity: both teachers crash in 86–90 % of episodes. T\* (F19
p3b `model_25992`) stays the comparison teacher and F19 the omni policy of record. Nothing was baked, bundled or
pushed. Gates b–d certify void and drop crossing only (the STOP-0 primaries); they say nothing about step-up or
clutter kinds.**

Plan: `PLAN.md` (audited, 3 passes) amended by `PLAN_rev1.md` (STOP-1 re-plan, audited, 3 passes); interface
`DESIGN.md`; decisions `CHARTER.md` (it wins over LOG wherever they differ); execution `LOG.md`; step-9 numbers
`results/step9/gates_es12.json`, `lowband_new.json`, `sitedr_report.json`, `classes.json` (from `scripts/readout_v1_2.py`
on `thresholds_site_v1_2_fill9.json`; an independent re-derivation reproduces every value, 0 diffs); diagnosis
`results/step9/b_fail_diagnosis.json` (`syn`) and `results/step9/diagnosis/`. Every step-9 row ran at code_sha
525161a7, eval_sha 4f04a278, clean tree. GPU ≈ 40.9 / 60 h. Literature: `../lit-review-construction-terrain-dr.md`,
`../lit-review-obstacle-avoidance.md`.

## What was built (all default off; v1 / T\* paths bitwise unchanged)

| Commit | Content |
|---|---|
| `5d5dcde2` | **Site terrain** on `KRABBY_FLAT_TERRAIN_GEOM=site`: ten height-field kinds (pits, trench, ledge_up, ledge_down, terraces, snags, rubble, ramps, straddle, blockers = walls / chests / tables) in forced-crossing rings, one curriculum column each, real-metre ladders (`KRABBY_SITE_MIX`, `KRABBY_SITE_DIFF`), a per-pixel kind raster (`site_raster.py`) and FK plant caps (`site_reach.py`, `fk_reach.json`). **Per-kind curriculum** (`promotion_mask_site`, `KRABBY_SITE_PROMOTE`). **Task terms**: void penalty, 5 cm edge term, blocker-contact penalty with crash threshold, blocked-path slack, impact termination. **Observation layout v2** (`KRABBY_OMNI_OBS_LAYOUT=v2`, `obs_layout.py`): blocks declared per section (fixes bug a, the 75 / 132 mis-slice), normalised true mass (fixes bug b, mass clipped at 100 for a 158.76 kg body), a finer symmetric scan, foot-local patches, reserved privileged channels, mirror v2, scan ablation `KRABBY_OMNI_SCAN_ABLATE`. **Site physics DR** (8 knobs: ground combine `multiply`, foot μs 0.25–1.25, μd ratio 0.7–1, restitution 0–0.5, action delay, proprioceptive noise, rod and cam scale). **Tooling**: `readout.py`, `site_rec.py` (observation-bank and crash recorder), `site_row.sh`, `probes.py`, `attribution.py`, `teacher_load.py`, `make_site_manifest.py`, pipeline row strip |
| `23e8d9e9` | PLAN_rev1 code move (R2): corridor slack from the kind raster (`KRABBY_SITE_SLACK_GEOM=corridor`, half-width 1.4 m), latched, with a yaw twin and one effective-command tensor that also intercepts `heading_target`; critic-only predicate group (`KRABBY_SITE_CRITIC_OBS`); locality promotion (`KRABBY_SITE_PROMOTE_RULE=loc`, B2 / B3loc); bottom rung B4 (`KRABBY_SITE_LADDER=b4`); initial-level cap M1 (`KRABBY_MAX_INIT_TERRAIN_LEVEL`); site telemetry; strip list 15 → 19. code_sha f996a87d → 794c4816 |
| `f38af425` | rsl_rl distillation runner sizes the critic from the critic group, so a critic-armed teacher loads on Student-Play (`--policy-role teacher`). code_sha → 525161a7 |
| `792c45fa` | `tools/launch_candidates.sh` passes PYTHONPATH into the systemd driver (it ran a mixed tree before; outside code_sha) |
| `557efc92`, `3d8441cc`, `6452916e` | Campaign scripts: `early_read.py` (557efc92, frozen with `step8_early_lines.json`), `readout_v1_2.py` (shallow gate), `early_watch.py`, `queue_step9.sh`, `build_check.py`, `step9_envs.py`, `make_step9_fill.py` |

## Timeline of stops and decisions

| When | Stop / step | Reading | Decision and outcome |
|---|---|---|---|
| 10-28 | PLAN approved | settled 1–10 (warm-start pilot then from-scratch v2 rebuild; 60 GPU-h cap; seed B required; gate e absolute line ≤ 10 %) | DESIGN rev 1; impact termination dropped (replay found no separating ω threshold) |
| 10-29 03:07 | **STOP 0** (45 T\* rows) | T\* completion trench 0.000, ledge_down 0.000, pits 0.005; every completion on ledge_up / terraces / snags / rubble / straddle is stuck before the first hazard. Only trench (0.995 / base 0.029) and ledge_down (1.000 / 0.068) qualify as hazard-caused | Primaries **trench + ledge_down**; `thresholds_site_v1.json` frozen (98f2ea0a); gate b on completed AND crossed, co-gate track line 0.70; gate e crash at 50 N; validity control PASS (T\* vs T\*-`flat` gap 0.000 on suite and field_light); history 10 frames |
| 10-29 05:00 | **STOP 1** (pilot, T\* + 2000 its, v1) | primaries 0/200 vs 0/200, ablation gap 0, saliency ratio 1.01; field_hard 0.935 vs 0.87; blocker crash 0.916 vs 0.905 (needed ≥ 0.10 below) | Pre-registered stop-and-ask fired. User: **full re-plan first**, report-only low-band rows yes, gate e and cap unchanged. Obstacle-avoidance lit review (12 / 12 claims), CPU probes G / K / F |
| 10-29 | **PLAN_rev1 approved** | B1 corridor slack, B2 / B3loc, B4, M1, telemetry, monitors, pilot-2 | Q1 (a) drop the +3000 site extension (site stage 8000 its); Q2 no promotion vote window; Q4 (a) pilot-2 = step 7 + 3 keys; Q5 (a) stop and ask if pilot-2 does not learn to stop |
| 10-29 23:07 | **STOP 1b** (pilot-2) | blocker crash 0.926 vs 0.905, V = 1.00 (86 / 86): **stopping not learned**; T1 trench 0.075 m vs 0.198, ledge_down 0.063 vs 0.148; shallow trench d 0–0.3 0.62 vs 0.82 (−0.20, SE 0.042) | User (all four recommended): **gate e relative lines only** (v1.1); pre-check rows; cap stays 60; **frozen site-it-3000 early line** (`step8_early_lines.json`). Pre-checks: pilot-1 keeps the shallow skill (0.81 vs 0.82), so pilot-2's three keys cause the loss (es1–2 0.64 vs 0.80, discordant 38 : 6). User: keep B4 + loc, **gate the shallow rows** (v1.2). R7's own margin rule: **M1 cap 3** |
| 10-30 13:57 | **Step 8 seed A** | s1 → c6x PASS; site it 3000 and 6000: RECORD_NOTIFY, NS line not fired, **stall monitor fired** on trench and ledge_down both times | The keep / kill question was not answered; the default (continue) stood |
| 10-31 05:12 | site gate | **PASS**, field_hard 0.725 pooled es1–4 (line 0.635) | p3a launched |
| 10-31 09:05 | p3a HALT | stable_at_90 45 (right-hand move_turn at 90 kg); zero_kg use 1.80 | **Decision 1: accept with disclosure, not chance**; run p3b. Decision 2: step 9 still runs if p3b misses 135 kg with a 0-kg PASS |
| 10-31 14:32 | p3b CEILING | max_stable 135; paired 0-kg **FAIL** use 2.08 (back overshoot 1.13 ×) | **Decision 3: override the step-9 precondition**, step 9 on p3b; es3–4 only if b and c pass at es1–2 |
| 10-31 21:05 | **Step 9** es1–2 | a / b / c / d FAIL, e PASS; es3–4 not allowed; seed B not launched | Decision row "b fails": not accepted, CPU diagnosis, HALT |
| 10-31 | close | — | **Decision 4: close now** (option 1; no low-band `_flat` twins, no follow-on launched) |

### Step 8 seed A stage results

| Stage (its) | Gate | Key reads | Head |
|---|---|---|---|
| s1 (6000) | PASS | survival 1.00 fwd / side / back, ratio 0.99 / 0.90 / 0.99, side22 FAST/FAST | `model_5999` |
| c4 (1500) / c5 (1500) | PASS / PASS | c5 watch: move_turn survival 0.45 (F19 0.885), cleared at c6 (0.965) | `model_7498` / `model_8997` |
| c6 (2000) | PASS | watch: translate ratios below F19 (back −0.12), cleared at c6x | `model_10996` |
| c6x (4000) | PASS | ratio 1.01 / 1.05 / 0.99 / 0.98; field_light 0.87 pooled (F19 0.965) watch, cleared at the site gate (0.98) | `model_14995` |
| site, id p2a (8000) | PASS | field_hard 0.725 es1–4 (0.71 / 0.77 / 0.68 / 0.74; F19 p2a 0.772); new watch: side ratio 1.14 | `model_22994` |
| p3a (3000) | HALT, accepted | stable_at_90 45; zero_kg use 1.80 | `model_25993` |
| p3b (3000) | CEILING | max_stable 135 (180 kg fails field_light 0.655); 0-kg FAIL use 2.08 | `model_28992` |

Early reads (site stage, frozen `step8_early_lines.json`): at 3000, trench 0.105 m vs null 0.078 m, ledge_down 0.049 m
vs 0.057 m, B5 0.189 < 0.34, levels trench 1.45 / ledge_down 0.76; at 6000, trench 0.110 m, ledge_down 0.062 m (both
above their nulls), B5 0.170, levels 1.54 / 1.08, while field kinds sat at 5.6–6.0.

## Step-9 gate read (es1–2, paired on env_index, n per row 100 per seed)

| Gate | new (SITE9_new) | T\* (SITE9_tstar) | Line | Verdict |
|---|---|---|---|---|
| a. field_hard es1–4 (n 400) | 0.895 | 0.8875 | ≥ T\* − 0.05 (SE 0.020) | pass |
| a. field_light / ring_obst / field_turn | 0.99 / 1.00 / 0.98 | 1.00 / 1.00 / 1.00 | ≥ 0.95 | pass |
| a. suite track_err **back** es1 | 0.1348 (ratio 1.135) | 0.0115 (0.989) | worse ≤ R 0.0617 | **FAIL** (worse 0.1233, SE 0.004) |
| a. suite track_err fwd / side / diag | worse +0.0479 / −0.0151 / −0.0061 | | ≤ 0.0508 / 0.0212 / 0.0291 | pass (fwd by 0.0029) |
| a. shallow trench d 0–0.3 (completion, n 200) | 0.885 | 0.80 | ≥ 0.737 | pass |
| a. shallow ledge_down d 0–0.3 | 0.995 | 0.98 | ≥ 0.93 | pass |
| a. side22 / payload | FAST/FAST / 135 kg | | / ≥ 135 | pass |
| b. primaries completed AND crossed (trench, ledge_down; n 200 each) | 0/200, 0/200 | 0/200, 0/200 | pooled ≥ +0.20 | **FAIL** |
| c. flat-ablation gap | 0 | 0 | ≥ 0.20 | **FAIL** (suite validity OK, −0.0005) |
| d. scan-saliency contrast trench / ledge_down | 0.685 / 0.701 | 0.988 / 1.012 | ≥ 2 × T\* | **FAIL** |
| e. blocker crash / falls (n 186) | 0.860 / 0.177 | 0.903 / 0.167 | ≤ T\* + max(0.04, 2·SE) / max(0.05, 2·SE) | pass |

Report-only rows. Secondary (pooled, n 200): terraces completion 0.27 vs 0.36 (−0.09, SE 0.037, **flagged**);
ledge_up 0.57 vs 0.49 (+0.08, SE 0.051, inside 2 SE); snags 0.43 vs 0.42; rubble 0.44 vs 0.46, success 0.045 vs 0
(SE 0.015); pits 0.02 vs 0.005. Site-DR rows (new teacher only, nominal vs site DR): primaries 0 / 0, falls 1.0 under
both. The secondary rows' success column understates every teacher (crossing radii 4.0–4.1 m need ≥ 0.86 tracking).

### Low band (report-only, pilot2_lines, completed AND crossed, es1–2 pooled, n 200)

| Row | new | T\* | diff [95 % CI] | es1 / es2 | Class (diagnosis) |
|---|---|---|---|---|---|
| ledge_down d 0.3–0.6 | 0.59 | 0.29 | **+0.30** [0.23, 0.37] | +0.33 / +0.27 | **real**; teacher logit 2.37 ± 0.41 with approach speed in the model, speed −0.09 ± 0.19 |
| trench d 0–0.3 | 0.885 | 0.785 | +0.10 [0.037, 0.163] | +0.05 / +0.15 | marginal (CI lower below the 0.04 resolution; es1 alone +0.05) |
| trench d 0.3–0.6 | 0.08 | 0.015 | +0.065 [0.027, 0.103] | +0.06 / +0.07 | marginal, tiny levels |
| ledge_down d 0–0.3 | 0.995 | 0.98 | +0.015 [−0.007, 0.037] | +0.02 / +0.01 | noise |

## Why gate b failed

- **The curriculum never reached the eval band.** Level L sets d = L / 9; the primaries read d 0.6–1.0 = levels
  5.4–9 (trench 0.31–0.45 m deep, ledge drop 0.23–0.35 m). Over all 14 000 hazard iterations no primary held a mean
  level above ≈ 2.0 (level 2 = a 0.134 m trench / a 0.098 m drop on the b4 ladder). Site head: trench 1.14, ledge 1.67–1.97. Step-9 head: trench 0.58–0.93, ledge
  1.81–1.86 (each resume restarted levels at U{0..3}; flat 5.59 → 1.90).
- **Promotion is a driftless walk at the floor.** Votes in the site stage: trench up 0.333 / down 0.350, ledge
  0.340 / 0.377, flat in seven of the eight 1000-it windows (the exception: ledge up 0.400 / down 0.337 in its
  7000–8000, when ledge rose to 1.97) and in p3a / p3b (flat column 0.76 / 0.19). The up-vote is capped
  near 0.33: a crossing needs the root ≥ 2.96–3.2 m from a centre spawn, reached in 0.40–0.45 of episodes under the
  4-slot command schedule. Exploration noise (std 0.81) drives down-votes: training fail 0.42–0.45 on the 9 cm rungs
  while the deterministic eval completes 0.885 / 0.995 at d 0–0.3. Each primary gets 1/20 of the columns (≈ 13 envs).
  `penalty_site_void` sums to ≈ −0.01 per episode against tracking ≈ 0.79.
- **Plant reach does not bind at the band bottom** (drop_max 0.46 m, gap 0.88–1.05 m); the limit is learned skill.
- **The stall was seen and not acted on.** The monitor fired at 3000 and 6000; the default "continue" let the rest of
  the site stage and both payload stages (≈ 8.5 GPU-h for p3a + p3b) run without any change in b.

**How episodes fail.** Both teachers walk blind into the hazard on the first fwd hold at or above command (new
0.279–0.293, T\* 0.244–0.255 m/s at cmd 0.25), one loaded front foot goes over the void or lower level, and pitch
reaches the 0.5 rad limit in a median 0.3 s (trench) / 0.6–0.8 s (ledge), with no chassis contact. 800 / 800
primary episodes fall at the hazard ring; stops at the rim 1 / 197 (new) vs 0 / 199 (T\*). The same tiles at
d 0–0.3 give 92–99 % crossings. The new teacher's only band edge is ledge d 0.6–0.7 (root off the pad 56 % vs 9 %).

**Perception: unknown.** The scan is visible in every causal state, yet neither teacher anticipates a hazard (stop
or slowdown share ≤ 0.5 % on every row). Gate d is not a usable instrument across layouts: its contrast falls as the
v2 scan leaves its training mean (Spearman −0.56 within the suite), and T\*'s clipped v1 scan holds its contrast near 1
by construction. On the trained band (report-only probes, `diagnosis/probes_*d00_03*`) new reads 0.974 / 0.882 vs
T\*'s 0.984 / 1.013. No measure shows hazard-specific scan use above T\* (IG ratio 1.83 vs 1.74 and 3.4 vs 3.6). No
low-band `_flat` twin exists, so the +0.30 ledge gain is neither shown blind nor shown perceptual.

**Blockers.** Gate e passes as parity: both teachers crash into blockers in 86–90 % of episodes without slowing (a
leg is involved at first contact in 143 / 160 and 152 / 168 crash episodes; the chassis alone in 17 and 16). At STOP 1b the incentive was verified on pilot-2 (stop beats push by +1.18 / s at contact, V 1.00) and the
policy still kept 0.956 of commanded speed while latched; the ranked cause was the PPO update (latched samples 3.5 %
of a batch).

## Disclosures the CHARTER requires

1. **p3a accepted with disclosure, not chance** (decision 1). p3a `model_25993` failed stable_at_90 (max_stable 45:
   move_turn survival es2 0.825, 165 / 200, vs 0.885; es1 exactly 0.885; pooled 0.855, 95 % CI 0.82–0.89;
   P(≤ 165 / 200 | 0.885) ≈ 0.008), all falls, in the right-hand move_turn hold (0.79 / 0.69 at 90 kg; left
   0.98 / 0.96); no precedent (F19 and R18 0.98 at 90 kg). zero_kg_paired use 1.80 (move_turn ratio 0.787 → 0.715 /
   0.791 → 0.732; facing_closed 0.73 → 0.59, unjudged). `pipeline.py continue --accept-chance` was the only accept
   path; its "as chance" text is overridden.
2. **p3b 0-kg FAIL and the override** (decision 3). zero_kg_paired use 2.08: `track_err back` worse by 0.118 / 0.128
   vs R 0.0617 (≈ 20 SE). Back hold 1.130 / 1.132 × command (≈ 0.249 m/s, the training back semi-axis 0.25), every
   episode > 1.0, survival 1.0, load-independent (1.127–1.145 from 0 to 180 kg), no precedent (earlier maximum
   back |r − 1| 0.061). fwd 1.064 / 1.062 passes against p2a. move_turn ratio 0.787 → 0.728 passed only because the
   scaled-drift margin doubled. Supported mechanism (not proven): the one-sided progress term pays for overshoot.
   The user overrode the "p3b 0-kg PASS before step 9" precondition; step 9 ran with no spec change.
3. **The tstar stage-read pick is reported only.** `chain/A/stage_reads/tstar.json` chose p3a (max_stable 45, text
   "accepted as chance") and excluded p3b (0-kg FAIL). It is not a head and not the step-9 teacher.
4. **Payload** is a CEILING at 135 kg. 135 kg is T\*'s budget-bound level; a T\*-equivalent fails it about 20 % of the
   time (PLAN item 15). Gate rows run at 0 kg; the robot as built weighs 230 kg (PLAN item 17).
5. **Gate d's T\* reference** was recomputed from the fresh SITE9_tstar suite bank and reproduces SITE6 bitwise
   (0.98785 / 1.01217): no reference move.
6. **Relaunch class check**: SITE9_newrl trench / ledge_down / field_hard es1 are bitwise equal to the originals; no
   relaunch differs by > 0.04 and no verdict is process-state sensitive. Eleven T\* slots the step-9 reads use are
   reused R4 / R6 stamps (2026-10-29/30, same build) rather than step-9 re-runs: field_hard, trench, ledge_down,
   ledge_up, trench and ledge_down d 0–0.3, trench and ledge_down d 0.3–0.6 at es1, and blockers and trench d 0–0.3 at
   es2 (so all of gate e's T\* side). Only trench / ledge_down / field_hard es1 have T\* class checks on record
   (`r4/classes.json`); the other eight are outside any class check.
7. **Thresholds file versions** (none edited after freezing; each built by a script from the previous one):
   v1 `98f2ea0a` (STOP 0) → v1.1 `dcb068d5` (only `gate_e.abs_line` 0.1 → null, STOP 1b decision 1) → v1.2
   `5ff06a2a` (adds `gate_a.shallow_rows`, the user's "gate them") → fill9 `0c983169` (only `names.tstar` SITE6_tstar →
   SITE9_tstar, the pre-registered TSTAR_RERUN, and `gate_a.payload.stage_read` → `chain/A/gates/p3b.json`).
8. **Gate e's absolute line was dropped** (crash ≤ 10 % of blocker-row episodes), which reopens settled 9. Under v1 the
   new teacher would fail it (0.860). Refusal is left to a later command / safety layer.
9. **Site-DR report**: 4 rows, not PLAN's "≈ 6" (two primaries, not three); 0 / 0 completion, falls 1.0.
10. **Site stage length**: 8000 iterations (PLAN_rev1 Q1 a). The 2026-10-29 pre-pin entry's unconditional 11000 was
    superseded before the pin; settled 10's +3000 extension never applied.
11. **Code_sha moved twice after STOP 0** (794c4816, then 525161a7), so T\*'s step-9 rows are SITE9_tstar re-runs at
    the new code. R4 neutrality failed by digest (1 float32 ULP in a reported contact force, episode 49 step 1720) and
    was cleared by the class rule: the clean 2bcc01ae checkout produced both classes the same day.
12. **Post-hoc tooling rules, both recorded before the numbers they govern**: the site_rec pair passed under a
    two-tier rule (rollout bitwise, reported force ≤ 4 ULP); V was redefined before pilot-2 (trigger in v1's
    rectangle ≥ 0.5 s before the crash; T\* 1.000 / 1.000). Banks were recorded at es1 only (like-for-like rule;
    PLAN item 7 said es1–2). The C4 line reads 0.337 (0.34 was the rounding).
13. **M1 = 3 was not GPU-smoked**; PF2 ran the same parse and draw path at 9.
14. **Pilot task terms**: the 5 cm edge term failed its replay and was not armed; the blocker term was armed although
    its fall-based replay read 0.70× (PLAN step 7 required it); impact termination was dropped in every stage.
15. **Watches carried**: side ratio 1.14 at the site gate (1.04 at p3b, the known one-sided artefact); fwd suite
    track_err passed by 0.0029 (worse 0.0479 vs R 0.0508).
16. **Known difference** (PLAN item 16): v2 routes true velocity into the estimator slot; T\*'s scan slice carried it.
17. **Hazard ranges** are typical construction numbers, not a survey of the user's sites.

## Budget (GPU-h; cap 60)

| Step | GPU-h | Running |
|---|---|---|
| Step 6: smokes, neutrality, 45 T\* rows | 3.4 | 3.4 |
| Step 7: pilot + STOP-1 rows | 1.8 | 5.2 |
| Preflight try 1 (mixed tree, hung eval) / try 2 | 1.05 / 0.62 | 6.9 |
| R3 config dumps | 0.1 | 7.0 |
| PF2 | 0.61 | 7.6 |
| Student-Play load check, try 1 (hung to 5400 s) / try 2 | 1.5 / 0.02 | 9.1 |
| R4 neutrality, class rule, T\* SITE9 rows | 0.85 | 10.0 |
| R5 pilot-2 + rows | 1.9 | 11.9 |
| R6 pre-check rows | 0.44 | 12.3 |
| Step 8 seed A: s1–c6x 7.6, site 7.6, p3a 3.9, p3b 4.6 | 23.75 | 36.1 |
| Step 9 es1–2 (78 rows + CPU tail) | 4.8 | **40.9** |

Not spent: es3–4, seed B (≈ 13.4 reserved), any add-on. About 19.1 GPU-h remain under the cap. The overruns against
plan were the hung rows (≈ 2.5 h, the harness's Kit-hang-after-exception behaviour) and the class rule.

## What this means

1. **The site stage produced a faster, slightly more capable walker on low hazard rungs, not a terrain-responsive
   teacher.** The no-regression rows hold; the hazard skill gained is on low rungs, mostly above the mean level the curriculum
   held (ledge d 0.3–0.6 = levels 2.7–5.4 against a mean ledge level that never exceeded ≈ 2.0: +0.30), never on the
   pre-registered band.
2. **The bottleneck is the curriculum, not the plant or the gates.** Up-vote ceiling ≈ down-vote rate, so levels
   wander at the floor; gate b and c could only read 0 / 0.
3. **Stopping for blockers was not learned** in pilot-1 (its FK-envelope slack was off at contact, so it had no incentive to
   stop), in pilot-2 (the one verified incentive, n = 1) or in the chain (GB latched on 0.998 of pointing-at-blocker
   steps); e passes only
   because the line is relative and T\* also crashes.
4. **Whether any gain uses the scan is unknown.** Gate d cannot answer it across layouts.

## Lessons for a follow-on (from `syn.lessons`)

1. **Gate on the band the curriculum reaches, or make reaching it a precondition**: e.g. "primary level ≥ band bottom
   − 1 by site it N, or stop". Make the stall monitor's default stop, not continue (it fired at 3000 and 6000).
2. **Promotion**: make crossing reachable on hazard tiles (command toward the hazard or spawn within one hold of the
   2.96–3.2 m cross radius; P(cross) 0.40–0.45 today); promote on a windowed success rate; demote only on
   hazard-caused falls (train fail 0.42–0.45 under std 0.81 vs eval completion 0.885 / 0.995).
3. **Exposure**: raise the primary column share above 1/20; carry terrain levels across resumes; read L ≥ 10 kinds
   as saturated (they wrap to a mean ≈ 5.5).
4. **Reward**: add hazard-progress or crossing income; the void penalty (≈ −0.01 / episode) does not count.
5. **Speed**: clamp the progress term or cap it per category before any new chain (back 1.135 ×, fwd 1.06; terraces-up
   approach 0.248 vs 0.213 m/s, completion 0.45 vs 0.68).
6. **Perception measurement**: drop the cross-layout gradient-contrast line; pre-register `_flat` twins with banks on
   rows off floor and ceiling for both teachers (here ledge d 0.3–0.6); add a behavioural anticipation measure
   (slowdown or stop before the rim; 0–0.5 % today).
7. **Task design**: no command rewards stopping or avoiding; a perception teacher needs hazards where the scan must
   change the action (stop / detour commands, rewarded foot placement on wide trenches).
8. **Change the config before any rerun**: same-seed training replays bitwise.

**Open items.** `penalty_foot_idle_when_forward` reads −0.96 at p3b (p3a −0.16, F19 −0.09), category unknown. The
recorder's hip force reads > 500 N where raw `leg_contact_force` reads 0 N at the same steps. The frozen ledge
attribution rule labels the new teacher's pooled ledge_down falls "not hazard-caused" (base 0.172) because it
survives longer on the lower level; do not reuse it on ledges. trench d 0–0.3 +0.10 is marginal (CI lower 0.037,
es1 +0.05). STOP 0's qualification rule cannot qualify step-up or clutter kinds (MIN_WINDOWS should count episodes).

## Limits

One training seed (seed B never ran); es3–4 never read; primaries certify void and drop crossing only; perception
use unmeasured (no low-band `_flat` twins, gate d confounded); the stall diagnosis is observational and its
extrapolations to the band are lower bounds; plant reach at L9 trench depth (0.45 m vs drop_max 0.46 m) is tight and
untested; sim plant with the force side not enforced; gate rows at 0 kg; hazard ranges not surveyed; differences
≤ 0.04 are not read as effects anywhere above.

## Artifacts

- **Seed-A lineage** (unbundled; the worktree must not be cleaned before any bundling):
  `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/crab_hex_omni_flat_walk/2026-10-30_{13-57-19_seed19_X01_s1,16-34-33_seed19_X02_c4,17-25-02_seed19_X03_c5,18-15-25_seed19_X04_c6,19-22-06_seed19_X05_c6x}_A15pB`
  and `.../crab_hex_omni_teacher/2026-10-30_21-33-45_seed19_X06_p2a_A15pB` (`model_22994`),
  `2026-10-31_05-12-20_seed19_X07_p3a_A15pB` (`model_25993`), `2026-10-31_09-56-26_seed19_X08_p3b_A15pB`
  (`model_28992`, sha256 26bef775…); pilots `2026-10-29_03-14-29_SITE7_pilot`, `2026-10-29_21-14-18_SITE7b_pilot2`.
  Heads in `chain/A/heads.json`; stage gates `chain/A/gates/*.json`, halt `chain/A/halts/p3a.1.json`.
- **Rows**: `/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/` (SITE6_tstar, SITE7_pilot,
  SITE7b_pilot2, SITE9_tstar, SITE9_new, SITE9_newrl, neutrality bases / edits); chain, preflight, r4 and logs beside
  it. Episode npz untracked.
- **Kept results**: `results/stop0/`, `results/stop1/` (+ `diag/`), `results/replan/`, `results/probes/` (gate-d probe jsons for SITE6_tstar / SITE7_pilot /
  SITE9_new / SITE9_tstar), `results/replay/`, `results/r3/`, `results/r3b/`,
  `results/stop1b/` (+ `diag/`, `r6/`), `results/r7/`, `results/step8/` (early reads, `p3a_halt_diagnosis.json`,
  `p3b_zero_kg_diagnosis.json`), `results/step9/` (+ `diagnosis/`, episode summaries included).
- **Frozen files** (sha256 verified at close): `thresholds_site_v1.json` 98f2ea0a…, `thresholds_site_v1_1.json`
  dcb068d5…, `thresholds_site_v1_2.json` 5ff06a2a…, `thresholds_site_v1_2_fill9.json` 0c983169…,
  `pilot2_lines.json` 5762766f…, `step8_early_lines.json` 3eef9e30…, `scripts/readout.py` d9d1ee7e…,
  `scripts/readout_v1_2.py` 7d68db67…, `scripts/early_read.py` 0df740ce…, `scripts/early_watch.py` fdf1389d…,
  `envs/site9_new.site_eval.env` c515782b….
- Chain spec `chain/pipeline_site.yaml`, lock `chain/pipeline_site.lock.json`; preflight `chain/preflight/` (PF, PF2,
  `PF.try1_mixedtree`).
