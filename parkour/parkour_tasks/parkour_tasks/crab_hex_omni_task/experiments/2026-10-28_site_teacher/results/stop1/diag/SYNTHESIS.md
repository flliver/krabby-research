# STOP-1 synthesis: blocker crashes, stuck hazard curriculum, primary rows 0/200

CPU only. Written 2026-10-29. Nothing outside `results/stop1/diag/` was written. No product code, campaign
script, threshold or CHARTER was edited. Inputs: the three investigations (`blockers.md`, `curriculum.md`,
`primary.md`), their adversarial verifications (`*_verify.md`), the JSON in this directory, PLAN steps 3-9 and
Gates, the CHARTER entries of 2026-10-29, and the code paths named below. Where an investigation and its verifier
disagreed, I re-checked the code or the numbers myself (section 1).

## Bottom line

- **All three problems are real behaviour, not read-out bugs.** Two read-outs add a floor effect (primary rows) or
  a criterion bias (curriculum) on top of the real failure.
- **Blocker crashes (~0.90 for both teachers).** Both policies follow the eval schedule, which steers them within
  knee reach of a chest or wall in 91-94 % of episodes. They walk and turn into it at command speed. The pilot
  could not learn to stop because the only income for stopping (the blocked-path slack) is ON only while the
  blocker is 1.5-2.8 m away and outside the scan. It is OFF at contact, never covers turns, and was trained only on
  easy blockers (level ~1, site d ≈ 0.11).
- **Stuck curriculum.** The CROSS promotion rule demotes on any fall in 40 s. Promotion also needs a crossing that
  the training commands reach in only ~40-65 % of episodes. So the break-even fall rate (~0.21-0.29) sits at the
  recipe's flat-ground fall rate (0.23). On top of that, pits, straddle, trench and terraces really fail their
  level-0/1 geometry (fail 0.43-0.66), with no improvement over the pilot.
- **Primary rows 0/200.** The eval band (site d 0.6-1, levels 5.4-9) is 4-5 levels above anything the pilot
  trained on. Both teachers walk off the rim at full speed and tilt past 0.5 rad. The identical 0/200 and the 0.0
  ablation gap are floor effects. They hide one real, blind gain: on ledge_down the pilot survives 0.87 s longer
  and gets the body off the pad in 81 vs 7 of 200 episodes.
- **Step 8 as specified inherits every cause.** Expect gate e to fail its 0.10 absolute line, gate b to read 0/200
  and gate c to read 0 by floor. That is a predictable HALT after ≈ 34-36 more GPU-h (seed A's chain and the
  step-9 read).
- **Recommendation: option B.** Fix the site task in one code_sha move (slack, blocker promotion, CROSS rule,
  level-0 rung, monitors). Prove it on CPU, then on a 2000-iteration v1 pilot replica. Run step 8 only after that,
  and only after the user rules on gate e's schedule and on a lower-band co-read for gates b/c.

## 1. Disagreements between investigations and verifiers, and what holds

| # | point | investigation | verifier | my check | holds |
|---|---|---|---|---|---|
| 1 | level → site d | curriculum.md and blockers_verify.md: d_site ∈ [L/10, (L+1)/10) (IsaacLab `terrain_generator.py:259-262`) | primary.md and primary_verify.md: d_site = L/9 | The pilot's importer is `ParkourTerrainImporter` (env.yaml:358), which builds `ParkourTerrainGenerator` (`parkour_terrain_importer.py:50`), not IsaacLab's generator. Its curriculum branch uses `difficulty = sub_row/(num_rows-1)` when `random_difficulty` is false (`parkour_terrain_generator.py:88-91`; env.yaml:1035 false). With difficulty_range and gen_d_range (0.2, 1), `site_difficulty` gives d_site = L/9 (`site_terrains.py:212-221`). | **L/9 (primary.md).** Level 1 = d 0.111: chests 0.67 m, walls 1.33 m long and 0.93 m high, trench 0.18 × 0.14 m, ledge 0.08 m. The eval band d 0.6-1 = levels 5.4-9. Each (level, column) tile is one fixed layout. No conclusion changes. |
| 2 | stop cost before contact | blockers.md: ~1.2 per s | 1.32 / 1.49 per s | Recomputed 1.25·(1 − exp(−v²/0.04)) + 2.0·v (weights env.yaml:1547-1553 and :2605): 1.317 at 0.22 m/s, 1.488 at 0.25 m/s | **Verifier.** It strengthens the case. |
| 3 | perception for blockers | "not the limiter": the v1 scan sees the blocker at contact | the slack TRIGGER is in view in only 3-6 % of blocked steps (v1), 37-40 % (v2) | `blk_verify_side.json`: v1 3.1 / 5.6 / 3.9 %, v2 37.2 / 39.8 / 39.4 %. Lateral probes start at 2.34 m, beyond v2's 2.25 m. | **Both are true of different things.** The verifier's point decides the design: there is no observable state in which stopping was paid. My arithmetic (not per episode): first-crash root distance p50 1.15-1.22 m against v1's ±1.2 m forward extent, so a forward blocker enters the v1 scan at about the moment of knee contact. |
| 4 | dose fix | "raise BLOCKER_W, uncertain" | expected to fail: `reward_collision` −2.0 on body/hip/femur was in T*'s 26k-iteration training, yet femur blocker contact is in 44-58 % of episodes | `blk_crash_diag.json` ep_rate_by_group femur 0.579 / 0.558 / 0.440, chassis 0.211 / 0.263 / 0.198 | **Verifier.** |
| 5 | what step 8's site stage starts from | curriculum.md: "from scratch, falls everywhere at first" | resumes the c6x ring/field walker and adds site DR | `chain/pipeline_site.yaml:459-464` (p2a, 11000 its, resume c6x); overlay :503-511 has site DR. **New:** the p2a overlay has no `KRABBY_PAYLOAD_KG`. `pipeline.py:223-233` adds payload only to `overlay_from` stages (p3a 0:90 at :589, p3b 0:180 at :635). The pilot trained with 0-180 kg (`pilot.train.env:26`). | **Verifier, with a correction.** The pilot's 0.23 flat fall rate was measured under payload. The step-8 site stage has no payload but has site DR. Its baseline fall rate is therefore unknown in both directions (not checked). F19's own c6x → p2a crab_failure at +300-500 its was 0.323 (CHARTER, pre-pin entry). |
| 6 | ledger window | "last ~1024 episodes per kind" | whole-pilot cumulative (single-column rings never fill), flat from it 500 to 2000 | not re-checked | Either way the pilot shows **no hazard learning** over 1500 its (verifier: pits fail 0.643 → 0.638, trench 0.560 → 0.555). |
| 7 | 11000-it projection | linear climb rate needed (+3.6e-4 levels/it), pilot negative | not quantitative: flat climbed 1.0 → 5.6 in ~750 its once the skill existed | — | **Verifier on the arithmetic.** The real question is the sign of the level-0 drift. The chain result (stationary within tens of decisions, `verify_chain.json`) makes iteration count irrelevant while the drift is negative. |
| 8 | "loaded foot on a trench cell" count | 169-189 / 200 | 125 / 134 under a floor-pixel lookup | not re-checked | Immaterial: any foot over a trench cell occurs in 95-100 % of episodes under both conventions. |
| 9 | crossing ceiling (MC) | ≤ 39 % at R 4.1, 61-65 % at R 3.0-3.2 | iid directions bias it low (axis-pinned commands follow a slowly turning yaw) | not re-run | The break-even numbers carry an unquantified error. The qualitative point survives: ramps (fall 0.28 ≈ flat) still only reached level 2.3. |

Also: `blk_crash_diag.json` key `ep_rate_crash_only_in_moving_holds` actually counts episodes with **at least one**
crash step in a moving hold (`blk_crash_diag.py:291`). The values are 0.863 / 0.832 / 0.835. So 5.3 / 7.4 / 6.6 % of
live episodes crash **only** during turn-in-place holds.

## 2. Causes

### 2.1 Blocker crashes (gate e row: pilot 0.916, T* 0.905 es1, T* 0.901 es2)

| | finding | source |
|---|---|---|
| real contact | Threshold-flat: 0.916 at 50 / 100 / 300 N. Median crash body-step force 512-591 N. Contact sustained over 13-15 % of the episode. No crash in the stand hold or prologue. \|F_xy\| > 50 N is ~100× more frequent near a blocker than away from one. | `blk_crash_diag.json`, `blockers_verify.md` §1 |
| who and where | Tibia (knee line, body \|y\| ≈ 1.1 m) carries 82-86 % of crash body-steps. Excluding the tibia still gives 0.54-0.63; chassis only 0.20-0.26. "Right-side" dominance is the leading side in lat_l (the *R_* legs sit at body +y). | `blk_crash_diag.json`, `blk_verify_side.json` |
| why it happens | The commanded path passes within 1.2 m of a blocker in 0.937 / 0.937 / 0.912 of episodes. Crash rate is 0.96 in those episodes and 0 / 13 when the path stays beyond 1.45 m. Speed before the first crash is 0.22-0.23 m/s against a 0.22-0.25 command. 22-24 % of crash body-steps are in the turn holds. | `blk_path_diag.json`, `blockers_verify.md` claim 4 |
| why training did not fix it | (1) The slack is blocked at only 6-8 % of crash body-steps; its trigger is in the v1 scan in 3-6 % of blocked steps; it is unlatched and has no yaw twin (`site_task_math.py:72-85,164-203`, `site_rewards.py:235-242`). (2) Stopping before contact costs 1.32-1.49 per s of tracking. Pushing costs ~0.6 per s only while in contact. (3) Blockers are 2 of 20 columns, held at level ~1 (d ≈ 0.11) by the crash-demoting promotion. (4) A 4× larger per-contact penalty (`reward_collision` −2.0) already failed in T*'s training. (5) 2000 warm-start iterations at an applied LR of ~2e-5. | `blk_payoff.json`, `blk_tf.json`, `blk_verify_tf.json`, env.yaml:2195-2224 |
| pilot vs T* | Paired es1: crash steps per episode −42 ± 32 SE. 86 episodes crash in both, 1 in the pilot only, 0 in T* only. Statistically indistinguishable. | `blockers.md` §3(d) |
| foreseen | The STOP-0 offline replay of the blocker term FAILED (0.70×). The term was armed anyway because PLAN step 7 requires it (CHARTER, STOP-0 entry). | CHARTER |

**Measurement artifact? No.** It is sustained, high-force, threshold-insensitive non-foot contact against blocker
faces. The origin-based near test undercounts if anything. The crash definition is sound: a robot stopped clear of
the blocker does not trip it. What the evidence questions is the **row**, not the definition (section 4, item 7).

### 2.2 Hazard curriculum stuck (pits 0.008, straddle 0.0, trench 0.14, terraces 0.21; legacy 5.5-5.9)

| | finding | source |
|---|---|---|
| rule | One vote per episode end. CROSS: up = ratio > 0.7 ∧ ¬failed ∧ crossed; down = failed ∨ ratio < 0.4 (any fall in 40 s). VOID: down = failed ∧ ¬crossed. BLOCKER: down = failed ∨ crash. Start U{0,1,2}; level ≥ 10 loops back to U{0..9}. | `site_task_math.py:145-154`, `omni_parkour_event.py:601-641` |
| criterion bias | "crossed" (root ≥ 3.0-4.1 m) is reachable in ≤ ~39 % (R 4.1) to ~65 % (R 3.0) of training episodes, even with no falls (40 s, 10-s random-direction segments). The break-even fall rate is F* ≈ 0.21-0.29 for R ≥ 4 m. That equals the flat fall rate of this recipe (0.23 in the pilot, 0.25 at the end of T*'s own p3b run). | `curriculum_reach_mc.json`, `verify_chain.json`, `curriculum_verify.md` item 5 |
| real failure | Fail fraction pits 0.638, straddle 0.659, trench 0.556, terraces 0.432 vs flat 0.227. Unchanged from it 500 to 2000. Level-0 pits is the densest field on the ladder: 120 holes, 0.30 m wide, 0.10 m deep, 38 % cover (`site_terrains.py:137-139,320`). Even 5-11 cm vertical edges (terraces, ledges) fail at 1.8-2.0× flat (cause not checked). | `curriculum_tb_table.txt`, `verify_tb_table.txt` |
| legacy 5.5-5.9 | This is loop-back saturation, not partial progress. A chain with up 0.65 / down 0.25 settles at 5.51. | `verify_chain.json` |
| monitor | The stall rule (level < 2 ∧ track p50 < 0.4) cannot fire: track p50 counts progress until the fall (≈ 0.8). 9 of 12 kinds sat below level 2 and none were flagged. | `readout.py:1191-1219`, `omni_exposure.py:706-725`, `stop1_read.json` |

**Measurement artifact? Partly.** The levels are real; the policy trained on that geometry. How low they sit reflects
the rule and the command protocol (a criterion bias) as well as real failure at levels 0-1. The tfevents
promote/demote tags are pre-clip and stale-averaged, so they are usable only as shares.

### 2.3 Primary rows 0/200 (trench and ledge_down, both teachers; gate c gap 0.0)

| | finding | source |
|---|---|---|
| difficulty gap | Eval d 0.6-1 = levels 5.4-9: trench 0.33-0.45 m wide and 0.31-0.45 m deep, ledge drop 0.23-0.35 m. Pilot trench column 1.17 → 0.14; ledge_down 1.46 → 1.20 (max of the mean 1.77). No iteration had a per-kind mean ≥ 2. | `verify_tf.json`, eval `layers.npz` |
| failure mode | All 1600 primary and twin episodes end in a tilt fall (0.476-0.4998 rad at the last step, limit 0.5), with no crossing. The fall comes 0.3-0.5 s (trench) or 0.6-1.2 s (ledge) after the first loaded foot over the void or lower level. Neither teacher slows at the rim: 0.22-0.25 m/s in the last 1 s against a 0.25 command. | `primary_episodes.json`, `verify_eps.json` |
| real but hidden difference | Pilot − T*, paired, n = 200. Ledge_down: fall time +0.874 s (SE 0.066), root off the pad 81 vs 7. Trench: +0.29 s, driven by es2 (es1 +0.12 ± 0.12, n.s.). About 0.58 s of the ledge gain survives scan ablation. The pilot's scan saliency, IG share and counterfactual response are at or below T*'s. | `twin_paired.json`, `primary_verify.md` |
| v1 network | The full scan reaches the encoder, but ~71 % of its effective input is 14 leaked prop-tail columns. The scan weights moved 3 % in 2000 its. Aside: the history latent is constant for both teachers (per-dim std 1.5e-6). | `scan_encoder_weights.json`, `verify_scan.json` |
| deeper cause | The pilot fails 56 % / 44 % of the easiest trench / ledge it is shown, against 23 % on flat. So "never trained there" sustains itself under the current rule. | `primary_verify.md` |

**Measurement artifact? Partly.** The falls are real hazard falls. The identical 0/200 and the 0.0 ablation gap are
floor effects at a difficulty neither teacher trained on. Twins diverge within 0.08-0.30 s and differ in fall
time, so the scan does act; the statistic cannot show it.

## 3. Step 8 exactly as specified: prognosis

What it keeps: the slack geometry, BLOCKER_W −0.5, the tibia gap in `reward_collision`, the crash-demoting blocker
promotion, the CROSS rule, the level-0 ladder, the default mix (one column per kind, 2 of 20 for blockers), the
40-s / 10-s command protocol and the blind stall monitor (`pipeline_site.yaml:459-519`). What it changes: obs v2
(slicing fix, 0.15 m scan to ±1.65 × ±2.25 m, foot patches), a from-scratch c6x walker, site DR, and no payload in
the site stage.

| gate | expected read | why | confidence |
|---|---|---|---|
| e (blockers) | crash ≈ 0.8-0.9; fails the 0.10 absolute line | v2 brings the slack trigger into view in ~40 % of blocked steps, but it stays off at contact, unlatched, with no yaw twin, and is trained at d ≈ 0.11 | high that it fails 0.10 (it needs ~85 % refusals); the exact value is a prediction |
| b (gain) | 0/200 on both primaries | Hazard columns drift to levels 0-1. A down-drifting column spends ≤ 1 % of decisions at level ≥ 6 (trench-like) or 0 % (pits-like) whatever the iteration count. | medium-high. Open: v2, no payload and site DR could change the level-0 fall rate (not checked). |
| c (perception) | 0 by floor | both arms 0 | high, given b |
| a (no regression) | plausible pass | the pilot's field_hard rose 0.87 → 0.935 (SE 0.031) | medium |
| STOP-style monitors | report "no stall" | the stall rule reads track p50 | high |

Decision table (PLAN Gates): "b fails → not accepted; HALT" and "e fails → HALT". Seed B launches only after seed A
passes, so it would not run. Spend would be ≈ 52.8-55.5 − 13.4 (seed B) ≈ 39-42 GPU-h of the 60 cap, ending in a
HALT whose result could have been predicted now.

## 4. Pre-registered rules and gates the evidence shows mis-specified (the user decides, before any new-teacher number)

1. **STOP-1 re-plan rule** ("all three below half"). Two of its statistics (primary gain and ablation gap on
   completed ∧ crossed at d 0.6-1) are floored at 0 for any policy that cannot cross. So it reduces to "saliency
   ratio < 1.0", and that half line is the no-effect value. It missed firing by 0.012 (CHARTER, STOP-1 entry): a
   coin flip. Re-specify before any re-use, for example a pilot-2 read.
2. **STOP-1 stall rule** (level < 2 ∧ track p50 < 0.4). It cannot fire, because track p50 includes fallen
   episodes (`omni_exposure.py:706-725`). It should read crossed and failed fractions and the level.
3. **Site-extension slope rule** (settled 10). It fires in 55 of 56 windows (CHARTER, pre-pin entry), so it is
   already applied unconditionally. It also cannot tell a stuck column from a saturated one.
4. **PLAN step 3, CROSS promotion.** Its break-even fall rate (~0.21-0.29 at R ≥ 4 m) equals the recipe's
   flat-ground fall rate, so hazard competence alone cannot raise the level. This is a product-code design rule.
5. **PLAN step 3, blocker promotion** (down on any crash). With a ~0.5 training crash fraction it pins blockers at
   level ~1 (d ≈ 0.11), against an eval band of d 0.6-1.
6. **PLAN step 4, slack geometry** ("~0.6 m beyond the leg envelope along the command"). It was implemented as
   written. It is off at contact, mostly outside the scan, unlatched and planar only, so no observable state pays
   for stopping.
7. **Gate e's frozen row** (field_hard schedule at d 0.6-1). The 0.10 absolute line is a "refuse the command"
   test: the path reaches knee range in 91-94 % of episodes, so a pass needs ~85 % refusals, including
   turn-in-place commands near a blocker (22-24 % of crash body-steps; 5-7 % of episodes crash only in turn holds).
   This is consistent with settled 8 ("stopping is acceptable"), but the training slack never pays for refusing a
   turn. The user should confirm it is intended. If so, the slack needs a yaw twin. If not, re-specify the row, for
   example by reading moving holds only.
8. **Gates b / c only at d 0.6-1.** These reads have no resolution below the band. They hid the pilot's real
   +0.87 s ledge gain. A pre-registered, report-only lower-band co-read (trench / ledge_down at d 0-0.3 and 0.3-0.6)
   would give a curve. Adding it means editing the frozen manifest, so it is the user's call.
9. **The offline replay gate was overridden.** The blocker term's replay FAILED (0.70×) and was armed anyway. The
   pilot confirmed the replay's warning. Make the replay binding for any redesigned term.

## 5. Options

| | what changes | product code | GPU-h (cap 60; spent ≈ 6.3) | main risk | user |
|---|---|---|---|---|---|
| **A. Step 8 as specified** | nothing; record gate e (and likely b/c) as expected to fail | no | +≈ 46-49, to 52.8-55.5 total on the success path; realistically ≈ 39-42 total, since seed B never launches | a predictable HALT; ≈ 34-36 more GPU-h spent to learn nothing new about the site task; no room for a remedy | yes (STOP-1 fired) |
| **B. Fix the task, prove it, then step 8** | One code_sha move (shared with any preflight-forced fix). B1 slack: predicate inside the scan (corridor from the chassis edge to knee reach + margin, half-width ≈ 1.2-1.4 m), latched for the hold while the blocker stays in reach, yaw twin, engagement telemetry. B2 blocker promotion off the crash flag (or a fixed eval-like d for blocker columns). B3 CROSS demotes only on failed ∧ ¬crossed; episodes whose command could not reach R hold; optional k-of-n window. B4 easy bottom rung for pits / trench / straddle, with d ≥ 0.6 layers byte-identical. Campaign scripts: stall and re-plan rules re-specified. CPU gates: unit tests, slack replay on T*'s blocker rows, layer byte-equality. GPU: pilot-2 = exact step-7 replica (T* start, seed 19, 2000 its, v1) with only these changes, read against lines the user sets first. Then T* re-run (SITE9_tstar), then step 8 with an early site-stage read. | yes | +3.4 (T* re-run) +1.5-1.8 (pilot-2 and rows): ≈ 57.7-60.7 on the success path; ≈ 55.6-58.6 if the unconditional +3000 extension is dropped for seed A (−2.06, CHARTER) | ~1-1.5 days of code and review; re-opens PLAN steps 3-4; v1 under-tests perception (forward blockers enter v1 at contact; 0.3 m rays under-sample level-0 slots), so pilot-2 is pessimistic for v2; no remedy iteration fits; nothing yet shows 0.33-0.45 m trench crossing is learnable | yes |
| **C. Knob-only re-dose** | `KRABBY_SITE_PROMOTE=0` (F19's ratio-only rule, `omni_exposure.py:525-573`): since track p50 is 0.70-0.84 even with falls, trench / ledge_down / pits should climb to the loop-back mix (prediction, not run). `KRABBY_SITE_MIX`: more trench / ledge_down / blocker columns. BLOCKER_W −1 to −2. Optional v1 smoke. | no (no code_sha move; CHARTER dose decision) | +0-1.8: ≈ 53-57 total | Gate e still expected to fail (the slack is untouched, and dose alone failed before). Ratio-only promotion is fall-blind, and it demotes a blocker policy that learns to stop. Training at d ≥ 0.6, where both teachers fall 100 %, may teach refusal or nothing. Reverses PLAN step 3's fall-aware design. | yes |
| **D. Stop at STOP 1 and re-plan** | Record STOP 1 as a re-plan. Write a revised PLAN (the B-type redesign plus the section 4 gate decisions), audit it (settled 4), then decide. | no (now) | 0 now | slower; but B already re-opens two PLAN-level designs and two gate rows, so it needs a plan revision anyway | yes |

Not recommended alone: raising BLOCKER_W, adding the tibia to `reward_collision`, more iterations, or relying on
v2. Each leaves the causes in section 2 untouched.

## 6. Recommendation

**Option B, run as a short formal re-plan (D's audit step folded in).**

1. Ask the user to rule on section 4 items 7 (gate e's row) and 8 (lower-band co-read). Ask them to approve the
   design changes to PLAN steps 3-4 (items 4-6) and the re-specified STOP rules (items 1-2). All before any
   new-teacher number.
2. Implement B1-B4 and the monitor fixes as one code_sha move. Pass the CPU gates: unit tests, the slack replay on
   T*'s blocker rows (blocked share at crash steps should rise from 0.06-0.08 toward ~1, with the trigger inside the
   v2 scan), and d ≥ 0.6 byte-equality.
3. Run pilot-2 (≈ 1.5-1.8 GPU-h). Pre-registered read, with lines the user sets: trench / ledge_down levels rising
   and crossed − failed rising; training crash fraction falling and slack telemetry non-zero at contact range; es1
   blocker crash ≥ 0.10 below T*'s; field_hard ≥ T* − 0.10. If it fails: stop and ask, with ≈ 8 GPU-h spent.
   Pairing caveat: pilot-2 runs at the new code_sha and T*'s rows at the old one, which the frozen pairing rule does
   not allow for a gate. Treat pilot-2 as a smoke read, and add one T* neutrality row (bitwise against the saved
   row, as in step 6) to show the default-off changes leave T* unchanged.
4. Re-run T*'s rows at the new code_sha. Then run step 8 with an early site-stage read. Drop the unconditional
   +3000 extension (a settled-10 change; the user decides) to keep the success path under the cap.

Why: A spends most of the cap on a predictable HALT. C leaves gate e failing and swaps one curriculum bias for
another. B is the only option that changes the incentive the pilot lacked, and it tests that cheaply first. Its
cost: the cap no longer fits a remedy iteration after step 9, and the pilot-2 test is pessimistic for v2.

## 7. Budget arithmetic (GPU-h)

| item | value | source |
|---|---|---|
| spent | ≈ 6.3 (step 6 3.4, step 7 1.8, preflight ≈ 0.7 and running) | brief; LOG.md; CHARTER |
| step 8 + seed B + step 9 as specified, total | 52.8-55.5 (worst 58.9) | CHARTER re-price |
| of which seed B | 13.4 | CHARTER |
| code_sha move (T* rows re-run) | ≈ 3.4 | brief; LOG.md step 6 |
| pilot-2 | 2000 × 2.148 s ≈ 1.19 h training + ≈ 0.3-0.6 h rows | `pilot/summary.txt`; LOG.md step 7 (1.8 total) |
| unconditional +3000 extension (seed A) | 2.06 | CHARTER pre-pin entry; seed B's share not checked |

## 8. Not checked

- The step-8 site stage's baseline fall rate (no payload, site DR, v2); its direction is unknown.
- Why 5-11 cm vertical edges fail at 1.8-2.0× flat, and whether narrow vertical-walled level-0 trenches act as foot
  traps.
- Whether the void penalty sank the trench column (the replay is at eval d, not level 0).
- Per-episode lead time of v1 / v2 blocker visibility before contact. Section 1 row 3 is arithmetic from extents and
  medians.
- Slack engagement inside training (no tag exists).
- Cause of the reset-frame deaths on blocker rows (es1 5, es2 9 envs), and whether training resets see them.
- The crossing-ceiling MC was not re-run.
- Why the history latent is constant under v1. Suggested cheap CPU check: history-latent variance on the v2 c6x head
  before the site stage.
- Seed B's share of the extension cost.

## Sources (this directory unless noted)

`blockers.md`, `blockers_verify.md`, `curriculum.md`, `curriculum_verify.md`, `primary.md`, `primary_verify.md`;
`blk_crash_diag.json`, `blk_path_diag.json`, `blk_payoff.json`, `blk_verify_side.json`, `blk_verify_tf.json`,
`curriculum_reach_mc.json`, `verify_chain.json`, `verify_tb_table.txt`, `twin_paired.json`, `verify_eps.json`,
`scan_encoder_weights.json`, `verify_scan.json`; campaign `PLAN.md` (steps 3-9, Gates, Budget), `CHARTER.md`
(2026-10-29 entries), `thresholds_site_v1.json` (stop1 :85-100, gate_e :244-250), `chain/pipeline_site.yaml`,
`envs/pilot.train.env`; code `parkour_isaaclab/terrains/parkour_terrain_importer.py:50`,
`parkour_terrain_generator.py:88-91`, `terrains/omni/site_terrains.py:110-139,212-221`,
`crab_hex_omni_task/mdp/site_task_math.py:112-154`, `mdp/omni_exposure.py:525-573`,
`mdp/omni_parkour_event.py:207-214,600-641`, `experiments/tools/pipeline/pipeline.py:223-233`; pilot
`params/env.yaml` (:358, :1035, :1547-1553, :2605).
