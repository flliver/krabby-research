# Independent critique of `SYNTHESIS.md` (STOP-1 diagnosis)

CPU only, 2026-10-29. Read: `SYNTHESIS.md`, the three investigations and their verifications, the JSON they cite,
PLAN.md (Settled, steps 3-9, Gates, Budget), CHARTER.md (2026-10-28 implementation decisions; 2026-10-29 STOP 0,
step 7, pre-pin, STOP 1), LOG.md, `envs/pilot.train.env`, `chain/pipeline_site.yaml`, `thresholds_site_v1.json`
(stop1 :85-100, gate_e :244-250), and the code the causes rest on (`parkour_terrain_generator.py:85-92`,
`site_terrains.py:212-221`, `site_task_math.py:66-85,145-156,164-203`, `site_rewards.py:235-250`,
`tools/pipeline/pipeline.py:223-233,395-420`, `readout.py:1191-1219`, `omni_exposure.py:706-725`). Two checks of my
own were run (scripts `scripts/critic_reach_mc.py`, `scripts/critic_tstar_lr.py`; outputs `critic_reach_mc.json`,
`critic_tstar_lr.json`). Nothing outside `results/stop1/diag/` was written; no product code, campaign script,
threshold or CHARTER was touched.

## Verdict in one paragraph

The three causes are real and, with the corrections below, supported. The synthesis is right that step 8 as
specified would HALT on gate e and read 0/200 on gate b, and right to recommend option B run as a short re-plan.
It over-asserts two sub-causes (the "4x dose already failed in T*'s training" argument and "low LR"), understates one
number (gate e needs ~89 % refusals, not ~85 %), carries an inconsistent "spent" figure, and misses that the gate
read is on the p3b head, whose last 6000 iterations are the pilot's own conditions (site terrain + payload,
curriculum levels restarted from the bottom). One of its "not checked" items (the correlated-yaw ceiling) is cheap
and is now checked: the crossing ceiling moves by ≤ 0.03, so cause 2 holds at higher confidence than stated.

## 1. Corrections to the causes

| # | synthesis claim | correction | evidence |
|---|---|---|---|
| C1 | Cause 1 reason (5): "a 4x larger per-contact penalty (`reward_collision` −2.0) was already in T*'s 26k-iteration training, yet femur contact still occurs in 44-58 % of episodes" (stated as fact) | **Over-asserted.** T*'s training had no site blockers; its only walls were field edges (`KRABBY_FIELD_EDGES=wall`), and whether T* was ever commanded into them is unchecked (`blockers_verify.md` §4). The pilot is the evidence that both terms together did not move behaviour, and it is 2000 iterations. Keep the point, label it "pilot evidence; T*'s wall exposure not checked". | `blockers_verify.md` §2.2, §4 |
| C2 | Cause 1 reason (5) in §2.1 of the synthesis: "2000 warm-start iterations at an applied LR of ~2e-5" (listed as a reason training could not teach stopping) | **Not a cause.** T*'s own p3b stage ran at the same LR: `Loss/learning_rate` last-200 mean 1.19e-5, `PPO/lr_applied` 1.90e-5, `PPO/kl_mean` 0.0126 (`critic_tstar_lr.json`), vs the pilot's 1.24e-5 / 2.08e-5. In that regime T*'s p3b moved `track_lin_vel_xy_exp` 0.53 → 0.89 and `r_max_mean` 1.55 → 3.47 over 3000 iterations. So the pilot's LR is the recipe's normal adaptive-KL value, and a 2000-iteration replica (pilot-2) is in the same learning regime: drop "LR low" from the causes and from the pilot-2 caveats. | `critic_tstar_lr.json`; `blk_verify_tf.json` |
| C3 | Cause 2 "confidence medium for the exact break-even values (MC iid assumption)"; §8 "the crossing-ceiling MC was not re-run" | **Now checked; the caveat is immaterial.** With the axis-pinned types body-relative to a yaw that moves ±U(0.2, 1.2) per segment (`KRABBY_OMNI_FACING=0.2:1.2`) the ceiling at ρ 0.8 is C(4.1) 0.400 (iid 0.387), and with the yaw frozen for the whole episode (the upper bound) 0.416; C(3.2) 0.626 / 0.614 / 0.618. F*_CROSS(R 4.1, q 0.85) = 0.248 / 0.254 / 0.261. The "break-even equals the flat fall rate (0.23-0.25)" conclusion stands under every yaw model; confidence can be "high". Supporting fact from T*'s own run: its legacy field columns saturated under the ratio-only rule at `crab_failure_obst` 0.414 (last 200 its), a fall rate the fall-aware CROSS rule would pin at the bottom. | `critic_reach_mc.json`; `critic_tstar_lr.json` |
| C4 | "a pass needs ~85 % refusals" (§2.1, §4 item 7) | 0.937 × 0.96 × (1 − r) ≤ 0.10 gives r ≥ 0.89 (es2: 0.912 × 0.96 → r ≥ 0.886). Say ~89 %. | `blk_path_diag.json` share_le_1.2m 0.937 / 0.912 |
| C5 | §3 and §1 row 5: "the step-8 site stage has no payload" (correct) | **Incomplete, and it matters more than stated.** p3a and p3b (`pipeline_site.yaml:573-650`) take `overlay_from: p2a`, so they keep `KRABBY_FLAT_TERRAIN_GEOM: site`, the site task doses and site DR, and add payload 0:90 / 0:180 (`pipeline.py:223-233`). The gate read is on the **p3b** head (CHARTER pre-pin: `SITE9_new` = seed A's p3b). So the evaluated teacher's last 6000 iterations run exactly the pilot's conditions (site mix, payload 0-180 kg, same rule), and every stage launch is a new process whose terrain levels start again at U{0,1,2} (IsaacLab `terrain_importer.py:347`, `max_init_terrain_level 2`; whether `pipeline.py` carries levels across stages: not checked, no knob found in `omni_terrain_knobs.py` / `crab_hex_env_cfg.py`). Consequences: (i) the prognosis for gate b is stronger than "medium-high"; (ii) option B's fix list is missing a level carry-over or a higher `max_init_terrain_level` for p3a / p3b, without which even a site stage that climbs hands p3b a bottom-level curriculum with ~50 decisions per env to re-climb (3000 its). | `pipeline_site.yaml:464,573,619` (`resume:`), :589 / :635 (`payload_kg`); `pipeline.py:223-233`; `verify_chain.json` |
| C6 | §2.3 "gate a plausibly passes; the pilot's field_hard rose 0.87 → 0.935" | The pilot is a T* warm start; a from-scratch v2 chain shares nothing with it. The right prior for gate a is F19's own chain (which passed its v1.2 stage floors) plus the unknowns the synthesis already lists (v2, site DR). Keep "medium", change the reason. | PLAN step 8; CHARTER pre-pin |
| C7 | §4 item 6 cites PLAN step 4 only | The probe geometry was also a **recorded implementation decision**: CHARTER 2026-10-28 "Slack envelope: kept on the FK toe envelope (+0.25 m swing margin …) it is about 0.4 m more conservative sideways than the measured walking envelope, which can only make stopping earlier, never a crash. Recorded, not changed." The diag overturns that reasoning (the probes start beyond the scan and switch off at contact). The re-plan should cite and reverse that entry, not only PLAN step 4. | CHARTER.md:52-55 |

Everything else in §2 I re-derived or found consistent: L/9 mapping (`parkour_terrain_generator.py:91`
`sub_row/(num_rows-1)`, env.yaml:1035 `random_difficulty: false`, `site_difficulty` linear in `gen_d_range` (0.2, 1));
the probe ladder (`site_task_math.py:72-85`: r_env + 0.1 … 0.6 m, lateral ±0.4 m, `BLOCKED_MIN_SPEED` 0.05);
`effective_command` replacing only cols 0-1 (`site_rewards.py:235-242`); the promotion truth table
(`site_task_math.py:150-155`); the stall rule (`readout.py:1191-1219`) reading a track p50 that includes fallen
episodes (`omni_exposure.py:706-725`: `ratio[m & valid]`, no failure filter); the 0 / 13 beyond-1.45 m count
(share_le_1.45m 0.958 → 4 + 4 + 5); crash-only-in-turn-holds 0.916 − 0.863 = 0.053 etc.

## 2. Cheaper or more decisive CPU checks

1. **Correlated-yaw ceiling: done** (item C3). It removes the main stated uncertainty of cause 2 at zero cost.
2. **B1 predicate replay on T*'s blocker rows** (the synthesis plans it): add two read-outs to the pass line, the
   share of crash body-steps at which the new predicate is TRUE (target: from 0.06-0.08 toward ~1) **and** the share
   of blocked steps whose trigger lies inside the v1 and v2 scan footprints (today 3-6 % / 37-40 %,
   `blk_verify_side.json`). Without the second number the replay cannot say whether pilot-2 (v1) can see the trigger.
3. **B3 rule replay on existing eval episodes**: per-episode `crossed`, `failed`, `ratio` exist in the raw npz of
   every site row of T* and the pilot (`verify_eval_rows.json` derives them). Replaying the current rule and B3 per
   kind gives the sign of the net drift change on real episodes before any code is written. Indicative only (the
   eval schedule is not the training pool), but it is the only per-episode joint (crossed × failed) the campaign
   has; the training ledger stores marginals.
4. **Level-0 trench foot-trap hypothesis** (`primary_verify.md` item 2, "the single most decision-relevant unknown"):
   the verifier could not stamp a level-0 tile on CPU because `site_terrains` imports `pxr`. Whether the raster
   stamping can be exercised with a `pxr` stub was not checked by anyone; if it can, the level-0 slot geometry vs
   the 8 cm footpad is a one-script check and should gate B4's design.
5. Not cheap, not CPU, but cheaper than pilot-2 for cause 2 alone: a knob-only `KRABBY_SITE_PROMOTE=0` replica
   (no code_sha move, T*'s rows keep pairing, ≈ 1.2-1.5 GPU-h). The synthesis dismisses it (option C) because gate e
   stays broken, which is true; but as a *diagnostic* it answers "does the policy learn anything at d 0.2-0.5 once a
   column is allowed up" (the ratio-only rule is F19's own, under which T*'s fields saturated at F 0.41), and that
   is the number B3 / B4 are being designed without. It only fits the cap if it replaces, not adds to, pilot-2's
   GPU.

## 3. Options vs settled decisions and pre-registered gates

- **A** overrides a fired pre-registered stop-and-ask: said.
- **B** changes PLAN step 3 (CROSS rule, blocker promotion), step 4 (slack geometry), settled 10 (extension), the
  frozen `stop1.stall_*` lines, and adds a stop point (the early site-stage read) that the PLAN does not have: the
  first four are said. Not said: (i) B2's "fixed eval-like d for blocker columns" also changes "kinds start at levels
  0-2" (PLAN step 3); (ii) the early site-stage read is read-only on tfevents, but *acting* on it mid-stage means a
  kill and a `continue --accept-chance` resume, which restarts the priv_reg ramp (memory: PPO counter resets on
  resume); it should be declared as a between-stage read or as a kill-and-restart with that cost; (iii) settled 4
  (audit before running) applies to the revised steps; the synthesis folds D's audit in without naming a pass cap.
- **B's "user decisions" on gate e's row and the b / c lower band are post hoc with respect to the pilot's
  numbers.** The PLAN froze the gates "before any new-teacher number" and the CHARTER logged "No new-teacher number
  exists" at STOP 0; the pilot's rows are new-teacher numbers. The lower-band co-read is report-only and harmless.
  Any change to gate e's *row or line* (settled 9) after seeing 0.916 vs 0.905 must be recorded as a user overrule of
  a frozen gate, not as a "re-specification". The synthesis's own evidence is that the gate is sound and consistent
  with settled 8; what is broken is the training slack. I would not ask the user to change gate e at all; I would
  ask only whether "stop in ~89 % of the row's approaches, turn holds included" is the intended behaviour (yes under
  settled 8), and then fix the slack, yaw twin included.
- **C** reverses PLAN step 3's fall-aware design: said.
- **D**: no conflict.

## 4. GPU-h arithmetic

Checked against CHARTER (pre-pin re-price 52.8-55.5, worst 58.9; seed B 13.4; extension 2.06), LOG (step 6 3.4,
step 7 1.8) and `pilot/summary.txt` (2.148 s/it → 1.19 h training):

- A: +46.9-49.6 to 52.8-55.5; without seed B 39.4-42.1; "34-36 more" = 39.4-42.1 − spent. Correct.
- B: 52.8 + 3.4 + 1.5 = 57.7; 55.5 + 3.4 + 1.8 = 60.7; minus 2.06 → 55.6-58.6. Correct. Note the 58.9 worst case
  already contains the T* re-run, so "preflight forces a fix" does not change B's upper bound (60.4-60.7).
- C: 52.8-57.3. Correct.
- **Inconsistent "spent":** the synthesis says ≈ 6.3 (3.4 + 1.8 + 0.7 = 5.9, not 6.3); the CHARTER pre-pin entry
  says 5.9 + preflight 0.7; the STOP-1 entry says 5.2 + 0.7. The spread is ≤ 0.7 GPU-h, but B's upper bound sits on
  the cap, so reconcile it before the re-plan prices itself.
- **The extension drop is a requirement of the cap on B's success path, not an option** (60.7 > 60 at the upper
  bound). Say so.
- Option B as written cannot add the diagnostic of §2 item 5 without exceeding the cap; it is a substitution.
- Missing from every option: the wall-clock cost of B (1-1.5 days) leaves the GPU idle after the preflight. The
  walker stages s1 → c6x (15 000 iterations ≈ 9.2 GPU-h at 2.211 s/it, plus stage rows) do not use site code and
  could run during those days, cap-neutral. `pipeline_site.yaml:740-767` already says `pipeline.py` cannot resume a
  run from another run's checkpoint and recommends a TP edit letting a spec's first driver stage take
  `{checkpoint, sha256, iteration}`, which seed B needs anyway. Whether a split chain (walker spec at the old code_sha,
  site spec at the new one) satisfies the lock and the pairing rules: not checked. Worth putting to the user as a
  scheduling choice; it does not change the decision.

## 5. Recommendation

Agree with option B as a short formal re-plan (D's audit folded in, pass cap 1-2), with these changes to its content:

1. Ask the user two confirmations, both labelled as overrules of frozen items if answered "change": (a) settled 8 /
   gate e: the intended behaviour is to stop in ~89 % of the gate row's approaches, turn holds included (if yes, the
   gate stays as frozen and the slack gets a yaw twin); (b) a report-only lower-band co-read for trench / ledge_down
   at d 0-0.3 and 0.3-0.6 (manifest addition, no gate change). Approve the PLAN step 3-4 design changes and the
   monitor re-specification (CHARTER entry; the frozen file's stop1 block is edited once, pre-registered).
2. One code_sha move: B1 (predicate inside the scan, latched, yaw twin, telemetry tag), B2, B3, B4, the monitor fix,
   **plus** a terrain-level carry-over or higher `max_init_terrain_level` for p3a / p3b (item C5). CPU gates: unit
   tests, B1 replay on T*'s blocker rows with the in-scan share read out (§2 item 2), B3 replay on the eval episodes
   (§2 item 3), d ≥ 0.6 byte-equality. Reverse the CHARTER 2026-10-28 "slack envelope" entry explicitly.
3. Pilot-2 (T* start, seed 19, 2000 its, v1): pre-set lines on **training telemetry**, which v1 can read: trench /
   ledge_down level rising over the run; crossed − failed > 0 on at least two hazard kinds; blocker-column crash
   fraction falling; the new slack tag non-zero at contact range; field_hard es1 ≥ T* − 0.10. The es1 blocker crash
   line (≥ 0.10 below T*) is informative only if the B1 trigger sits inside v1's footprint (x ±1.2, y −1.7..1.6 m);
   state the trigger distance in the design, and otherwise make the blocker read report-only and split by hold
   (lat_l / diag vs turn holds) so that a v1 visibility miss does not fire a false stop-and-ask. Also report the
   translate tracking ratio on the non-blocker site rows: a latched "stop near tall cells" slack could generalise to
   straddle (0.48-0.70 m) and ledge_up risers (PLAN deferred item 12 notes the chest / straddle overlap), and gate b's
   co-gate would catch that only at step 9.
4. Then the T* re-run (SITE9_tstar) and step 8 with the +3000 extension dropped (required by the cap) and the early
   site-stage read declared as read-only telemetry unless the user accepts a kill-and-resume.
5. If the user declines product-code changes: D, not A or C. A spends ~34-36 GPU-h on an outcome this diagnosis
   already predicts; C leaves gate e failing by construction.

## 6. Not checked by me

- Whether `pipeline.py` carries terrain levels across stage resumes (I found no knob; IsaacLab draws U{0..2} at
  construction).
- Whether a split chain (walker stages now, site stages after the code_sha move) passes the lock and pairing rules.
- Whether `site_terrains` can stamp a level-0 tile on CPU with a `pxr` stub.
- T*'s field-edge wall exposure in its own training (bears on C1).
- Per-episode slack engagement in training (no tag exists; B1 adds one).
