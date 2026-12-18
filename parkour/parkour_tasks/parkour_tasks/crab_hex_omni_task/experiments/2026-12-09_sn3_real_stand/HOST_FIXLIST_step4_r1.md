# FIX LIST sn3 STEP4, round 1 (host check of cf0b55f9)

From the desktop build host to the sn3 job (`local_47275b1c-…`), 2026-12-10. This replaces the HOLD-NOTE.

**How it was checked.**
- Four independent lenses read STEP4 at cf0b55f9: the DATA text against its exports, the DATA against the bundle spec, the current-sense function, and the REQ stops and faithfulness (workflow wf_72be3b1b-9f0, 37 agents).
- Refuters: two per critical or major finding (opus high and fable high), one per medium finding (opus high).
- Critical, major and medium findings are listed only if they survived, with the refuters' corrections applied. Minor findings were not put to refuters and are listed as found (items 12-14).
- Three more agents then fact-checked this list against your code (cf0b55f9 and ab491bf5), your session transcript and the bundle (wf_8160292a-736).
- The host also read sn3_train.py at ab491bf5 and fw3's drive law at 557d7c2a.
- A last blocking-only check (wf_f5a3bf9e-676, opus high and fable high) read this revision. Its corrections are in, including item 5's: fw3's error is the lead, not the goal distance.
- Line numbers are at cf0b55f9 unless marked ab491bf5.

**Your session.**
- The §5-stop round and round 1 match DATA section 8.
- Round 2 was asked and answered 10:30-10:31:
  - teacher: closed loop + touchdown ramp;
  - warm start: H19 SH model_5000;
  - trainable: backbone + scan + history;
  - eval gates: as proposed;
  - floor range: "fit ±25 mm per leg, bounded so no toe starts inside its floor";
  - loss weighting: equal share per phase;
  - command range: (2.0, 4.0) in.
- So the questions below go to Nick as **round 3**, in two parts: **3a** before the residual-0 re-run, **3b** after it.

**Status.**
- STEP4 has not been relayed to the laptop. Your ACK confirmed items 1 and 2 in your code.
- Items 1-4 change files the laptop loads (q_table.json, res0_bands.json) or how run 8b is scored, so they need a residual-0 re-run.
- train_v1 (started 10:51) trains on the committed q, the toe-relative floors and b_in at its defaults. It cannot be exported or be the fine-tune of record (item 6).

**What still stands:**
- Row 3 passes in one frame both as committed (+6.7 of ±8) and after the knee fix (about -3.6). It is not a REQ stop.
- Nothing was tuned around the §2 stop: you stopped and asked, and Nick accepted L1.
- These checked out:
  - the maps;
  - the keys other than those named below;
  - sn3_cs.py's law;
  - the band rule's arithmetic;
  - the joint order (against IO-MAP's layout, not against a live env).

## 0. Order of work

1. **Now, CPU only, no Nick needed:**
   - item 1: refit q and add the round-trip check;
   - item 3: the selection rules;
   - item 4's code: the per-net-tick limiter in sn3_res0.py, the IN seeds, the last-motion computation;
   - item 5: correct the AUDIT-TRAIL 21 note and the drive-PWM diagnostics;
   - items 11 and 14.
2. **Round 3a, now (before any re-run):**
   - Ask: item 2's floor rule, item 7's tape marks, item 6's warm-start question.
   - Tell him that q(h) changes, and why (item 1).
   - Items 9 and 10 don't depend on the re-run: put them in 3a or 3b, your choice.
3. **After 3a:**
   - If item 7's answer moves the floor fit, put the refit to Nick before you use it.
   - Then, on the GPU, one job at a time: any floor-refit replays or smokes the 3a answers need, the residual-0 re-run (item 4), then the step-5 re-checks (item 6). Item 6 says when train_v1 stops.
4. **Round 3b:**
   - the re-run's bands and selection rules;
   - the no-data rows;
   - the T_end evidence;
   - item 8.

   T_end and item 8's training-spread point feed the retrain. Put those two to Nick first, as soon as the re-run's numbers exist (item 6).
5. **STEP4:**
   - Commit and send `STEP4 sn3 <commit> <path>` again. Bands Nick hasn't OK'd yet go marked PROPOSED.
   - The host rechecks the delta with the same lenses, then relays to the laptop, keeping any PROPOSED labels until his OK.
6. **The corrected retrain** comes after the re-run, since the laptop's 8b waits on STEP4. Item 6 says when it may start.

## A. These change the exports or how 8b is scored

### 1. The q(h) fit uses the robot's raw knee OUT counts as map k (major; 2 lenses, 4 refuters; your ACK confirmed it)

- **Defect:**
  - `fit_q` (scripts/sn3_maps.py:145-156, 185-187) feeds LOADED_POINTS' knee values straight into `knee_angle_left_rad`. Those values are bundle `derived/belly_gaps.csv` `*KL_out` counts ("out from curl", SCHEMA.md).
  - That function takes map counts k = out + 785 - S[leg]. Its own docstring says so, and so do IO-MAP ("never raw out"), maps.json `knee.input`, STEP4_DATA section 1 and sn3_wrapper.py:145/162/194.
  - `knee_k_from_out` (:136-138) is never called.
  - `row3_gate` (:238-246) compares q's k with UP6_GOAL_MEAN 318.7. That is the mean of the robot's raw out goals (climb_increments.csv RUN-SU up 6: 290 296 317 318 341 350).
  - The per-leg shifts 785 - S are FL +8, FR -5, ML -7, MR -22, RL -12, RR -27 (mean -10.83).
- **Effect** (reproduced exactly from your code; the committed q matches to a max difference of 0.0):
  - **The committed fit:** delta 3.044 in and u = 0.3893 - 0.2985 (h - 0.8). At 0.812 m it gives 540.73 / 314.60 (err -2.97 / -4.10, as committed).
  - **What the runner drives:** it converts k to out as told, so at 0.812 m the knees go to FL 306.6, FR 319.6, ML 321.6, MR 336.6, RL 326.6, RR 341.6 out. The mean is 325.4 against 318.7: +6.7 of the ±8 tolerance, not -4.1.
  - **Across the ten fit points:** the committed q puts the six-leg mean knee about 5 to 13.6 counts further out than measured (mean about 10.4). A consistent refit gives -5.5 to +3.0.
  - **The size of the error:** the knee travel from h_start to h_cmd barely changes (48.5 against 49.0 counts). The error is a near-constant offset on every knee:
    - about 10.4 counts (10.3-10.8 between h_start and h_cmd);
    - about 1.3°;
    - 0.09-0.10 action units, about 40 % of the 0.25 deadband.
- **Fix:**
  - **The conversion:** convert every LOADED_POINTS knee with knee_k_from_out before the fit.
    - Take S by leg name. LOADED_POINTS is in FL ML RL FR MR RR order (sn3_maps.py:142), and the shifts above are in FL FR ML MR RL RR order.
    - A positional mix-up moves the result by only 0.03 count, so acceptance check 1 would not catch it.
  - **The S table:** use climb_file.py:88's S (FL 777, FR 790, ML 792, MR 807, RL 797, RR 812), the table the runner uses.
    - IO-MAP:53, SIM-MATCH row 14 and PLAN-DRAFT:53 already say FR 790 and MR 807 are the boards' pre-swap values and that the run keeps them. There is nothing to confirm and no MEAS to ask for.
    - Out does not depend on S, so the same S on both sides returns the measured outs.
    - Record the S table in q_table.json, so the laptop can refuse a mismatch.
    - If the runner's S changes before 8b (a SWEEP), refit. For scale, exchanging FR and MR moves the refit by 0.13 knee and 0.19 hip counts.
  - **A round-trip check, committed with the export (knees only):** at each of the ten points, convert q(h_meas)'s knee k to per-leg out, average the six legs, and subtract the measured six-leg mean out.
    - The ten-point mean must be within ±2 counts (refit -0.3; the committed q +10.4).
    - Every point must be within ±8 (refit -5.5..+3.0; committed +5.1..+13.6).
    - The hips are not part of this check: their point residuals run about -6..+6 before and after the refit.
    - sn3_maps.py:52 cites a test_sn3_maps that is not in the tree.
  - **Row 3:** compute it in one frame and name the frame. Either convert q's k to per-leg out and average (against 318.7), or compare with the k-frame mean of the up-6 goals, 307.8.
  - **Re-export:**
    - Re-export q_table.json and recompute delta, u(h) and the row-3 numbers.
    - Update step4_keys.json's own `row3_gate` block as well (q_counts, target_counts, err_counts, top_hip_counts, top_knee_counts), each with its frame named. No committed script writes that file, and the laptop loads it.
    - Give the top pose at h_cmd per leg in robot out counts. The laptop's run-on gate is computed from it, with about 0.16 in to spare at 23.0 (PLAN section 3).
  - **Expected values** (a CPU refit on your code):

    | Point | Value |
    |---|---|
    | delta | 2.815 in |
    | u(h) | 0.3707 - 0.2857 (h - 0.8) |
    | resid sd | 3.73 mm |
    | 0.812 m | hip 541.3, knee k 304.2 (err -2.4 / -3.6 against 543.7 / 307.8, k frame) |
    | 0.81915 m (h_cmd) | hip 550.2, knee k 309.1 |
    | 0.81915 m, knee outs | FL 301.1, FR 314.1, ML 316.1, MR 331.1, RL 321.1, RR 336.1 (mean 319.9; the committed q gives 330.2) |
    | 0.74295 m (h_start) | hip 450.6, knee k 260.1 |
    | hips, anywhere in the table | change by under 0.7 count |
    | leave-one-out without RUN-SU up 6, at 0.812 m | hip 541.2 (err -2.5), knee k 303.9 (err -4.0, k frame) |
- **Nick (round 3a):** tell him q(h) changes, and why. As committed, row 3's error in one frame is +6.7 of ±8, which still passes. The round-1 bands and train_v1 used the committed q.
- **DATA:**
  - Sections 1 and 3: label q_table's knee column as map k (robot out = k - 785 + S[leg]), not "knee counts".
  - Quote row 3 with both numbers in one frame.
  - Add that the gate point (RUN-SU up 6, 0.812 m) is one of the ten fit points, so row 3 is a reproduction check. Give the leave-one-out error as well.

### 2. The residual-0 floors moved down 0.5 in with the table (major; 2 lenses, 4 refuters; your ACK confirmed it)

- **Defect:**
  - **Where the clearances come from:** the L1 clearances 0.235 1.562 2.5 2.125 1.036 0.0 in (FL FR ML MR RL RR) were fitted from the toes at the 23.5-in hover: sn3_replay.py:70 TABLE_IN 23.5, and :318-320 floors = toe0 - clear·IN.
  - **Residual-0 stream:** sn3_res0.py applies the same clearances from the toes at the 23.0-in hover:
    - the floors at :260-262 (ab491bf5 :284-285);
    - the table at :118 (`--table-in 23.0`);
    - the spread draws at :101, the fit + U(-25, 25) mm clamped at 0, on the same basis.
  - **Trainer:** sn3_train.py does the same at every table (ab491bf5 :348-351), and the teacher's f_leg (:350) comes from those floors.
  - **The result:** with the same hover counts and a table 12.7 mm lower, every sim floor sits 0.5 in lower in the world than the fit placed it.
  - **The spec keeps the floor fixed:**
    - PLAN-DRAFT section 1: "the hover is the same joint pose, toes about 0.5 in nearer the floor";
    - AUDIT-TRAIL:61;
    - SIM-MATCH section 2 has residual 0 on "the robot's fitted floors";
    - rows 17-18.
  - "23.5" appears nowhere in STEP4_DATA, RES0.md or CHARTER.
- **Effect:**
  - **Clearances at 23.0 in the world frame:** -0.27 / 1.06 / 2.00 / 1.63 / 0.54 / -0.50 in.
    - FL and RR start inside their floors (overlaps 6.7 mm and 12.7 mm), against row 18 ("no toe starts inside its floor").
    - RR already sits on the fit's 0 bound at 23.5.
  - **The rise:** by sens1_floor_fit.json's own sensitivity (+1 in of clearance moves the up-6 corner gaps about -1.0 in), this item alone would make the nominal rise about 2.7-2.9 in, not 2.32.
    - Item 1's refit lowers the rigid stance by 0.23 in at every h. With both fixes, expect roughly 2.5-2.7 in: an estimate, not an acceptance number.
  - **The bands:**
    - The lower edges that come from the nominal minimum (rise 2.23, gap mean 2.30, gap RR 1.35) are about 0.4-0.5 in too low.
    - Touchdown is later than on the robot. That also moves the first-jump air frames, the gate share and the tilt bands.
  - **Training:** table height has no effect on the plant, so step 5's 22.5-24.0-in table draws randomise nothing.
- **Nick decides (round 3a, before the re-run)** how to handle FL and RR at or inside their floors. Give him your recommendation.
  - Tell him his round-2 floor-range answer ("bounded so no toe starts inside its floor") was given on the toe-relative basis. So were the teacher-test and eval-gate numbers he picked from. Restate the range rule under the basis he picks.
  - **Option 1: clamp at 0** (the toe touches at the hover).
    - FL's floor stays 0.27 in and RR's 0.50 in below the fit, so RR is as in the committed run.
    - With the ±25-mm draw, RR starts exactly on its floor in about 75 % of spread envs and FL in about 63 % (50 % and 38 % now).
  - **Option 2: keep the fitted world floors** and let FL and RR start in contact. The overlaps are 6.7 mm and 12.7 mm, taken up by the plant's play and spring.
    - This is what the fitted plant predicts at 23.0. It departs from row 18's wording.
    - Report the starting toe loads from a smoke.
  - **Option 3: a higher table** (PLAN step 7). This changes the robot run, not only the sim.
    - Nick chose 23.0 (PLAN section 1).
    - +3 in passes the run-on gate only up to about 23.1 in. At 23.5 the highest passing command is about +2.6 in (PLAN section 3).
    - The bands would be re-run at that table and command.
  - **Option 4: keep the toe-relative basis** as a documented exception to the spec.
- **Fix, on the basis he picks:**
  - **The formula:** unless he keeps the toe-relative basis, place the floors in the world from the 23.5-in fit. For a table at T in, clearance = fit - (23.5 - T) in:

    | Table | Clearance |
    |---|---|
    | 23.0 | fit - 0.5 in |
    | 22.5 | fit - 1.0 in (RL is then at 0.04 in as well) |
    | 24.0 | fit + 0.5 in |
  - **Where it applies:** sn3_res0.py, sn3_train.py's table draw and the teacher runs alike.
  - **The spread and training draws:** say which you build, for example the fitted world floor ±25 mm, bounded against that env's own hover toes as row 18 and Nick's rule say.
  - **Not part of this defect:** your homes-0 nominal is consistent with the fit (STEP4_REPLAY decision 4).
- **DATA:**
  - State the basis.
  - Say the floors are the L1 plant's effective values, not the shop floor. At the 23.0-in hover the fitted plant has FL and RR at or inside their floors (or give the figures at the table Nick picks).
  - On 12-07, every joint's up 1 ran in the air from the 23.5-in hover (D-run-data-inventory.md:422). So this is not a prediction that the robot's toes touch at 23.0, and the robot-side rule for step U stays stand_drive's (PLAN step 7: 23.0 passes).

### 3. The current-sense bands select frames by the sim's true toe load (major; 3 lenses, 6 refuters)

- **Defect:**
  - scripts/sn3_res0_read.py:34 sets AIR_LF 0.15, LIFT_LF 0.7 and FIRST_JUMP_S 3.0.
  - **The selection** (:113-121):
    - air frames: gate 1, the first 3 s, and toe load < 0.15 of weight/6;
    - lift frames: gate 1 and toe load >= 0.7.
  - E_air and E_lift use the same load tests, and the RR PWM-150 point (:129) uses load >= 0.15.
  - The robot has no toe-load signal (IO-MAP section 3, rows 83-88), and IO-MAP:100 treats every step-N move as loaded.
  - STEP4_DATA:59-60 labels the air rows "(gate 1)" only, leaving out both the load and the 3-s conditions.
- **Effect** (recomputed read-only from res0_v3/res0_series.npz; the numbers will move with items 1-2):
  - **The air rows:** the robot-observable reading is "gate 1, first 3 s, no load test". On that reading the sim's own nominal run falls outside the exported bands:
    - pooled LEFT/RIGHT air c: 0.39 (band 0.23..0.62), against the exported 0..0.31;
    - RLHL: 0.46, against 0..0.38;
    - RRHL: 0.58, against [0.199, 0.199], a band from one env;
    - FLHL: 0.22, against [0, 0];
    - E_air FL: -0.33, against [-0.5, -0.5];
    - E_air RR: +0.04, against [-0.5, -0.43].
  - **Why:** on the nominal plant, FL and RR touch down at 0.65 / 0.60 s, while the gate reaches 1 about 0.63 s after the T write.
    - So c_air_FLHL, c_air_FLKL and c_air_RRHL have no nominal envs (3, 3 and 1 spread envs).
    - c_air_RRKL is null.
  - **The lift rows** are less sensitive.
    - With all gate-1 step-N frames: RRHL 0.75 (0.30..1.12), RLHL 0.55 (0.22..0.96), E_lift RR +0.25 (-0.19..+0.62), RL +0.05 (-0.28..+0.46).
    - A late window (t > 3 s) raises RRHL to 0.94, with spread p95 1.43.
  - **Why it matters:** under PLAN 8b, an E 83-88 mismatch is read as "the fine-tune's current-sense law is wrong", which puts a step-5 redo to Nick. A robot that matches the sim exactly would trip it.
- **Fix:**
  - **The rule:** define each 8b current-sense quantity by a rule both sides compute identically from robot-observable signals:
    - step-N time from the first T write;
    - h_lim;
    - the joint's own out counts;
    - gate;
    - joint direction;
    - PWM;
    - the IMU.
  - **Bands and export:** compute each band from the re-run with that same rule. Export the rule beside each band (res0_bands.json and the DATA), and say whether it is per joint or pooled.
  - **Check the rule with the sim's true toe load; don't define it with the load.**
    - Per joint, report the share of selected frames with toe load under 0.15 (air rows) or at least 0.7 (lift rows).
    - The gate opens about 0.63 s after the T write, and the nominal toes touch down at 0.54-1.32 s (sooner with the floors nearer). So a fixed first-second window is mostly not air.
    - An "air" row whose frames are mostly loaded tests touchdown time, not the current-sense law PLAN 8b reads from it. Name it for what it is, or mark it "no data".
  - **Mark as "no data", but don't drop, the rows with no usable band:**
    - the FL and RR air rows (3, 3 and 1 envs; RRKL none);
    - the FRONT air rows, whose band is [0, 0] because of the FRONT group drop (FRHL has 78 envs).
  - **Tell Nick (round 3b)** which legs lose per-leg first-jump air c, which PLAN 8b names as a trigger: FL and RR none, RL little. He decides whether 8b runs without them.
  - **For reference** (committed run, will move): a first-1.0-s window gives pooled LEFT/RIGHT air c nominal 0.14, band 0.02..0.32.

### 4. Re-run the residual-0 stream and re-issue the bands

- Re-run with items 1-3 in place and Nick's 3a answers: the floor basis and rule, and the tape-mark lever (or the mean gap only). Also fix the following.
- **Step N's end** (medium).
  - Keep sn3_res0.py:273's end at t_ramp + T_end = 15.24 + 5 = 20.24 s: it is the runner's rule.
    - The runner's limiter steps every 0.02-s net tick (IO-MAP:38), so its h_lim reaches h_cmd at 15.24 s (tick 762).
    - PLAN section 3 step 4 ends step N T_end after that.
  - The sim's t_reach of 15.34 s is late only because sn3_res0.py moves h_lim on 9.2-Hz goal ticks (ab491bf5 :349).
  - Move h_lim per net tick there, as sn3_train.py already does (ab491bf5 :433-434), in the order item 11 picks, so the re-run, the trainer and the runner use one order.
  - State the rule in the DATA as "(h_cmd - h_start) / rate + T_end from step N's first tick".
  - Count the T_end evidence from that time. The committed 0.46 / 1.30 / 4.86 s count from 15.34 s.
- **The T_end evidence is censored** (medium).
  - "max 4.86 s" is the last step-N sample, not a finish time.
    - Spread env 39's FLHL (v_up 12.3 c/s, the slowest draw) was still in MOVE at PWM 150 there, at out 546.5 against goal 549.6.
    - It stopped at J0 at 547.2.
  - Report it as ">= x s, n of 128 envs still driving at J0", with the nominal max (1.46 s state / 1.56 s motion).
  - Commit the last-motion computation in sn3_res0_read.py: no committed file computes 0.46 / 1.30 / 4.86.
  - Nick chose 5 s from a question that said "about 2-3 s". Put the corrected numbers to him in round 3b.
- **The IN-direction seeds** (medium).
  - **The gap:**
    - The ISGenerator uses one level for both directions (sn3_is.py:110-117).
    - sn3_res0.py:257-259 re-seeds only b_out/p_out. b_in stays the robot's C SEEK 150 defaults (sn3_cs.py:62-64), with no U(0.85, 1.15) error.
    - sn3_replay.py:272-274 and sn3_train.py (ab491bf5 :347) do the same.
    - So SIM-MATCH row 20's "its B_j = the drawn B_j x U(0.85, 1.15)" holds for OUT only.
  - **The size:**
    - Nominal in-air IN c at P 150 is RRKL 0.57-0.67 and MLKL 0.23-0.34.
    - Spread p50 is MLKL 1.38, RRKL 1.08, MRKL 0.42.
    - The robot reads about 0.1.
  - **What it affects:**
    - 8b's bands are essentially unaffected: IN-moving driven samples are under 2.5 % on the knees in step N.
    - Step 5's training signal on knee IN corrections is affected.
  - **The fix the host recommends,** since step 5 trains on it: seed b_in the way b_out is seeded (sn3_res0.py:255-259), from three terms:
    - the sim's level at P0 150, at the joint's hanging rod load along IN;
    - less the 0.5-count floor bias of the integer frames;
    - times its own row-20 U(0.85, 1.15) draw.

    The bare level is not enough. RES0.md records that, as the OUT seed, it read air c about 0 (runs v1/v2).
  - **The alternative:** state in STEP4 and DONE that IN is unmatched, and give its size. That is acceptable for the 8b bands. For the retrain the fix is required (item 6), unless you find it can't be done; then put the choice to Nick before the retrain.
- **Then:**
  - Regenerate res0_bands.json, RES0.md and the DATA section 4 table from the re-run, rounding band edges outward.
  - Mark the new bands, the band rule and the selection rules PROPOSED until Nick re-OKs them in round 3b. He OK'd the rule and the old numbers, and both the numbers and the quantity definitions change. After his OK, label them "Nick <date>".

## B. Step 5's training plant

### 5. The modelled drive PWM (AUDIT-TRAIL 21; you raised it): fw3's error is the lead, not the goal distance

- **The spec:** AUDIT-TRAIL 21 defines the modelled drive PWM as "fw3's ramp of 5 per 10 ms to min(error, L)". It also quotes a robot gate-1 mean of 142-148 at L 150 (m8.out).
- **That error is fw3's error to its T target, and the runner's T target is the lead.**
  - Every T value goes through stand_drive's lead servo (stand_drive.py:3450, 3590; SIM-MATCH row 4; IO-MAP section 0 fact 5 and :114; PLAN steps 7 and 8b):
    - target = observed out + direction x L;
    - re-sent on the T stream while the joint runs (T_PERIOD_S 0.05 s, stand_drive.py:184);
    - then J0 at the coast estimate.
  - So fw3's error is L less the travel since the last T line, whatever the distance to the goal.
  - fw3 at 557d7c2a: at an error of 60 or more, PWM = clamp(1.0 x error, ±150) (actuator_constants.h:43, 46, 73; encoderDesiredPwm, actuator_manager.h:701).
  - The small-error law under 60 is not reached in a lead-servo move. IO-MAP fact 5 is why the runner uses the lead servo at all, and SIM-MATCH row 4 lists that law under L2.
- **The robot agrees** (derived/moves.csv, the fw3 rows; the 12-07 moves ran hallcal-1130, fw3 4746dd19-REV3). On moves whose goal was under 30 counts from the start, the median pwm_max is:
  - 148 at L 150 (n 13);
  - 105 at L 110 (n 458).
- **Your wrapper is already close.** It ramps to L and holds it (sn3_wrapper.py ab491bf5 :462), against the robot's 142-148 at L 150.
  - The diagnostic at :464-467 compares PWM with goal - out, which is not fw3's error. So its "err < PWM on about 60 % of driven ticks" shows no mismatch.
  - Do not model PWM = min(|goal - out|, L). In res0_v3, 84 % of step N's driven samples sit under 60 counts from their goal. They would stop counting as driven, and E 83-88 would read -0.5 through the rise, while the robot drives at about 145.
- **Fix (small; either one):**
  - keep the PWM as it is, and state in the DATA and at DONE that it holds L where the robot reads L less the travel between T lines;
  - or model that: PWM = min(ramp, L - |out - out at the last T line|).

  The IS generator and the function share P and the level law (sn3_is.py ab491bf5 :115), so u and c barely change. Say so.
- **Also:** drop or rename the goal-error diagnostics, and correct the AUDIT-TRAIL 21 answer in your exports.
- **Check against the robot:** give the gate-1 mean |pwm_fw| of the L-150 moves and of RUN-SU's L-110 moves from frames_joint, beside the model's. Name the build 8b will run.
- **Not affected:** the held-L PWM does not void train_v1, and it is not a retrain condition.

### 6. train_v1, the step-5 evidence on the old basis, and the corrected retrain

- **train_v1** (started 10:51, ends about 14:50) trains on the old basis:
  - the committed q (item 1);
  - toe-relative floors at every table (item 2);
  - b_in at its defaults (item 4).

  It cannot be exported or be the fine-tune of record. Label its outputs "old basis, void" in CHARTER.
- **Ask Nick (round 3a)** whether a train_v1 checkpoint may replace his round-2 warm start (H19 SH model_5000). Give your recommendation.
  - The host leans to keeping H19 SH: it is a clean lineage, and the corrected fine-tune would not start from a posture that is about 10 counts off on every knee.
  - If he keeps H19 SH, train_v1 has no further use. Stop it when your first GPU job after round 3a is ready (a floor-refit replay, a smoke or the re-run; one GPU job at a time), and keep its logs.
  - If he wants it as a candidate, let it finish (about 14:50), and run the GPU jobs after it.
- **Re-run the step-5 pre-GPU evidence** committed at 1f14f7d5 (teach_v1 and the deadband reachability check). Run it on the corrected plant, after the residual-0 re-run.
  - Why: the refit moves every knee by 0.09-0.10 action units, and the teacher's per-leg offset comes from the floors.
  - Nick's round-2 picks quoted: teacher beats control on 91 % / 100 % of tilted draws; belly within ±1 in, teacher 97 % against control 72 %.
  - If the teacher's ranking, the deadband check or those rates move materially, put that to Nick before the retrain. Otherwise record it in CHARTER.
- **The corrected retrain may start when all of these hold:**
  - round 3a is answered;
  - the training-side fixes are committed: items 1 and 2, item 4's IN seeds (or Nick's OK to train without them) and item 11's limiter order;
  - the re-checks above are done.

  Send the host the commit hash when you launch it. The host checks the training-side fixes first, while it runs, and tells you at once if it finds anything that voids the run.
- **It need not wait for round 3b.** Two 3b questions feed training:
  - T_end: each episode ends at t_ramp + T_end (sn3_train.py ab491bf5 :393);
  - the floor-offset range, if the fitted robot sits outside the training spread (item 8).

  Put those two to Nick first, as soon as the re-run's numbers exist. If you launch before he answers, launch on his current picks (T_end 5 s, and the range as restated in 3a). Record the run as provisional in CHARTER, and treat a changed answer as voiding it.

## C. Need Nick's decision or an answer

### 7. Which robot number each height band is compared with (medium; tape marks in round 3a)

- **Rise:**
  - `rise_root_in` is the sim's root rise (sn3_res0.py:362), which the robot cannot measure. Say it is sim-only.
  - The robot's 8b rise is its mean typed corner gap at the top, compared with `gap_mean_in`. That pairing is valid because the belly starts on the table (gaps_start_in |x| < 6e-5 in).
- **Corner gaps:**
  - **Where each side measures:** the sim measures at the body corners, ±0.6096 m across (sn3_kit.py:45, 522-534).
  - **Where the robot measured:**
    - The morning climb's sheet has the gaps typed from a ruler stood on tape marks on the table top (CLIMB-RUN-SHEET.md:51, 113).
    - The stand-up's own sheet (STANDUP-RUN-SHEET.md:34) does not say where the ruler stood, so for RUN-SU this is an inference (same day, same table).
    - The table is 20.5 in wide against a 48-in body, so the marks are at most 0.521 m apart across the body.
  - **At 0.521 m:** a robot that matches the plant would read about FL 2.97 / FR 2.48 / RL 2.29 / RR 1.80 in. FL and RL then fall below their exported lower edges (3.15, 2.42).
  - **The lever reaches the floor fit itself.**
    - sn3_floor_fit.py and sn3_joint_fit.py matched the sim's body-corner gaps to the typed gaps: 12 gap terms at 1/0.25 in against 2 tilt terms at 1/0.75°.
    - So the plant Nick accepted depends on the lever. That may be why the accepted plant's roll (+0.61° in verify5; +0.53° on the earlier gaps-only cell) sits far below the IMU's +1.32°.
  - **A re-solve at the table edges:** a linear re-solve of your joint fit, with the sim's gaps read at ±0.26 m, gives this for the accepted cell:
    - clearances 0.00 1.80 2.50 2.50 0.59 0.00 in;
    - kv FL 4.35 / RR 4.94 kN/m;
    - roll +1.27°, against the IMU's about +1.33°;
    - a lower cost, 32.8 against 38.1.

    It is linear, unverified in sim, and assumes marks at the table edges.
- **Ask Nick (round 3a)** for the tape marks' (x, y) under the belly in both runs (RUN-Q and RUN-SU), or "use the mean gap only".
  - If he needs the laptop to measure them, that is a MEAS request he OKs.
  - Then compute the sim's gaps there, for the floor fit and for the bands.
  - If the floor fit moves materially at the true lever:
    - Put the refit to Nick before you use it, with its new clearances and their effect. He accepted L1 on the body-corner fit.
    - If you refit, re-verify the §2 replay and RUN-Q on the new plant before the residual-0 re-run.
  - Until then, mark the per-corner bands "do not compare" and have 8b use the mean gap and the IMU tilt.

### 8. How 8b's reader should use the bands (medium; round 3b)

- **The problem:**
  - **The height bands join two separate regimes:**
    - Rise: nominal 2.229-2.426 in against spread min 2.930 / p5 3.087, with nothing between 2.43 and 2.93.
    - Mean gap: nominal 2.301-2.494 against spread min 3.089.
  - **The fitted robot sits outside the whole training spread on rise.**
  - **Out-of-band rates:**
    - The 14 headline bands: rise, mean gap, the four corner gaps, roll, pitch, pauses, clamps, lift c RRHL/RLHL, lift E RR/RL.
    - A spread-like run falls outside at least one of them about 43 % of the time (two or more: 33 %; 46 % if first-jump LR air c is added).
    - A nominal-like run falls outside none, up to rounding.
  - **Lower edges:** those set by the nominal minimum have no margin for the typed gaps' 0.25-in ruler steps.
  - **Pitch:** the pitch band (-5.35..+1.15°) reaches past PLAN section 3's roughly 4-degree IMU stop (21 % of spread envs exceed 4°).
  - **Pauses:**
    - The per-joint pause bands are [0, 0] on 11 joints (RLKL [0, 1]), against PLAN's expected 0.5-2.1 trips per run, while PLAN 8b's trigger is pauses per joint.
    - E_lift_MR has no nominal value.
    - The far-hip share rests on 2 hip pauses.
- **After the re-run, give per quantity:**
  - the nominal range and the spread p5..p95, and which one a fitted-like robot is expected in;
  - a ruler-step margin on nominal-only edges;
  - the expected number of out-of-band quantities.
- **Also state:**
  - that every robot pause goes to Nick with its far-hip share, since the per-joint bands are [0, 0] by construction;
  - that the pitch band below -4° tests nothing on the robot.
- **The training spread:** if the fitted robot still sits outside it on rise or gaps, tell Nick in round 3b, ahead of the other 3b questions (item 6). Round 2's ±25-mm floor-offset range trains on that spread, so it bears on whether the range stands.

### 9. The §2 replay result at the final settings is not in the DATA (medium; round 3a or 3b)

- **The result** (verify5: the accepted plant, the 0.234-s clock, a_type 0.19 / 0.19):
  - every table row passes on medians except FLHL@5's drive ratio, 0.477 (band 0.5-2);
  - current-sense medians are inside ±0.15 on 12 of 18 leg-ups. The misses are ML@4 (one-sided), RL@4, FL@5, ML@5, MR@5 and MR@6, all two-sided misses by 0.16-0.19;
  - gate time is inside ±20 % on 6 of 18 (sim/robot ratio median 0.92, p10 0.54, p90 1.38);
  - corners above middles, and downs below air, pass.
- **What Nick saw:**
  - He accepted L1 on a question that said "14 of 18". verify5 came after his clock and knee a_type picks.
  - Nothing records that he saw 12 of 18 inside, or the gate-time misses going from 11 to 12 of 18.
- **Fix:**
  - Add the result above to DATA section 4 or 8.
  - Add that the floors, per-leg kv and hip a_type were fitted to this same replay, so RUN-Q's mean rise and the PWM-150 point are the only checks outside the fit.
  - Put the RL up-4 offset next to the lift bands.
  - Tell Nick: current-sense medians inside went from 14 to 12 of 18, and the gate-time misses from 11 to 12. Record his answer.
  - Correct STEP4_REPLAY.md:126-127:
    - the change came from the clock and the knee a_type together, not the knee a_type alone;
    - ML's hip lost its gate-1 frames at ups 4-5, a gating effect.

### 10. The PWM-150 point has no verdict (medium; round 3a or 3b)

- **SIM-MATCH section 2 asks** for robot C SEEK 150 air c of about 0.1, and RRHL loaded c inside the sim band.
- **The robot side:**
  - **Air:** hips 0.05-0.33 (FLHL 0.334, just above the sim's air band 0..0.312). Knees: FLKL 0.65, MLKL 0.35, RRKL 1.30.
  - **Loaded:**
    - RRHL: 1 of 2 moves inside (0.66). The other is 1.5 on 5 gate-1 frames, saturated.
    - FLHL: 0.98 / 0.53.
    - FLKL: 5 of 10 moves score 0.0-0.66, on 1-10 gate-1 frames.
  - **The end-stop explanation** for the knees (STEP4_REPLAY.md:105-106) is untested: sn3_pwm150.py removes no end-stop frames.
- **What is wrong in the DATA:**
  - Section 5 gives no verdict, and it omits the knees and FLHL.
  - Its heading says "adopted 12-10", with no matching decision in CHARTER. Nick's "Accept bands" covers the sim band, not the robot-side shortfall.
- **Fix:**
  - State the verdict for each half, with the knee numbers. Mark the end-stop cause tested or untested.
  - Ask Nick whether the knee air-c shortfall blocks 8b or is accepted, and record his answer.

## D. Text fixes (fold into the re-issued DATA)

### 11. limiter_step_first, and the limiter order sn3_train.py runs (medium)

- **The key as written:**
  - It states `false`, with a rule per 9.2-Hz goal tick (step4_keys.json:119-122; DATA:33-34).
  - That is how the residual-0 sim held h_lim (sn3_res0.py:306-313; ab491bf5 :341-349).
- **What the network path needs:**
  - The spec's limiter advances 0.02 s per 50-Hz net tick (IO-MAP:38, SIM-MATCH row 19, PLAN step 7).
  - sn3_train.py runs step-last: tick k uses h_lim_k = min(h_start + 0.005 · 0.02 · k, h_cmd), with k counted from 0 at step N's first tick (ab491bf5 :433-434).
  - The base trainer is step-first: tick k uses min(h_start + 0.005 · 0.02 · (k + 1), h_cmd) (sh_core.py:853-854 at 93128968).
  - The laptop assumes step-first (its note, lines 45 and 63).
  - The DATA defers Q-HIST, which is the same question, to DONE.
- **Size:** one tick shifts E 15 by about 2.5e-4, which fails the 1e-5 golden check. For 8b's posture path, the difference is under 0.6 mm of h_lim, about 1 count.
- **Fix:**
  - Pick one order before the retrain. Use it in sn3_train.py, sn3_res0.py (item 4) and the runner builder (sn3_obs.py), so the goldens agree. The host suggests step-first, to match sh_core and the laptop's runner.
  - Export the order the trainer actually runs, with both forms written out as above, and scope the posture-path key to the posture path.
  - sn3_train.py's E 15 already comes from the per-net-tick h_lim (ab491bf5 :434-436). Only sn3_res0.py uses the goal tick (item 4).
  - Say it is re-exported at DONE if the trainer changes again.

### 12. Stale labels and slips (minor; most are regenerated by item 4)

- **The bands file:**
  - res0_bands.json: `band_rule` and `definitions` still say PROPOSED / ASSUMED, and every band sits under the key `band_proposed`.
  - RES0.md:19, 35 and 39 call T_end and the bands PROPOSED.
  - After the re-run, the PROPOSED labels follow item 4's last bullet.
- **sn3_cs.py:1, 48, 51:**
  - The docstring should say "stdlib only".
  - The ALPHA and G comments still say PROPOSED.
  - The file is sha-pinned, so if you edit it, restate the hash in step4_keys.json and the DATA.
- **Rounding:** DATA section 4 rounds two values up:
  - E_lift_RL is +0.13 where it should be +0.12 (JSON 0.1247);
  - c_lift_RLHL is 0.63 where it should be 0.62 (0.6247).
- **RES0.md:86:** the spread pauses read "2 in 1524" where they should read "15 in 11425" (0.131 %).
- **sn3_res0.py:12:** says T_end is PROPOSED. This is job code and does not ship.

### 13. Smaller DATA corrections (minor)

- **Q-ENVELOPE:** add the hip lower bound: "hips 175..650; a hip goal above its current out also <= 755 - L (605 at L 150); knees 175..380".
- **h0:**
  - It is final: round 2 picked H19 SH model_5000, whose h0 0.9134 matches the export. Say so in section 2.
  - Say which keys 8b's motion depends on (final) and which are for scoring (may be re-issued).
- **Section 8:**
  - Add the round-2 answers, including the command range (2.0, 4.0) in (Nick 12-10).
  - Drop "Still PROPOSED".
- **The driven clock:** "Nick: the robot's measured delay; pooled median 0.234 s (n 414; the question said about 0.22 s)".
- **Section 6:** add one caveat with two parts:
  - knee a_type 0.19 is a default, not identified (robot knee u +0.12 against sim -0.11);
  - the knee lift-c bands rest on few envs and are not 8b triggers.
- **RUN-Q:**
  - Give a stated tolerance. The numbers: sim 0.81 in per up (0.76 over ups 2-5), against the typed-gap mean of 0.81 (0.72 without up 1) and the run's summary of 0.85.
  - It passes on the mean under that tolerance (for example ±0.1 in). Tilt and drive times are not compared.
- **The first-jump air c row:** name the JSON key and its pooling (a pooled per-env median).
- **maps.json:** knee valid_counts is [0, 785], but the plant's knee rod window is [0, 779], and on legs with S > 785 the curl end has negative k. Add one line in section 1.
- **step4_keys.json:**
  - Say which keys are {value, status} objects (command_rise_in, t_end_s, deadband); the rest are plain values.
  - Say the signature is keyword-only: CurrentSense(*, alpha=None, g=1.5, seeds_out=None, seeds_in=None).
- **update()'s inputs:** add them to section 6 (the module docstring has them):
  - pwm = pwm_fw = fields 7 - 6 (pwmR - pwmL, + = extend), not pwm_out;
  - is_ = field 3;
  - en = field 4;
  - t = receive time in s.
- **Section 6, where the function departs:**
  - t_d and the dip rule differ from the bundle's m8_shared_fn.py;
  - P differs from IO-MAP's per-frame wording.

  The exported function governs.
- **AUDIT-TRAIL 20, 22 and 23:** say they come at DONE. Item 5 answers 21.

### 14. Code nits (minor)

- **set_seed** should reject unknown joint names.
- **seed_from_stretch** should check its joint's out direction, and coerce en and pwm as update() does.
- **sn3_is.py's selftest:** commit its result (frames, max abs diff), so the "frame-for-frame equal, max diff 7.5e-5" claim is backed by a file.

## E. Acceptance (what the host rechecks)

1. **q(h):**
   - **Expected values:** the refit reproduces item 1's expected values, or you explain the difference. Tolerances: counts within 0.1, delta within 0.005 in, u's coefficients within 0.001, resid sd within 0.1 mm.
   - **S:** taken by leg name and recorded in q_table.json.
   - **Round-trip check:** committed, and it passes.
   - **Row 3:** in one frame, with the frame named. The leave-one-out error is given.
   - **Keys:** step4_keys.json's row3_gate block and the per-leg top pose in out counts match q_table.json.
   - **DATA:**
     - labels the knee column as map k;
     - says the gate point is one of the ten fit points;
     - names the S values.
2. **Floors:**
   - **Placement:** the re-run, sn3_train.py and the teacher runs all place floors on the basis Nick picked. Either world-fixed from the 23.5-in fit, with clearance = fit - (23.5 - T) in, under his FL/RR rule and at the table he picked; or the toe-relative basis, recorded as his exception.
   - **DATA:** states the basis, that the floors are the plant's effective values, and the FL/RR situation at the run's table.
3. **Selection rules:**
   - Every current-sense band has a robot-computable rule exported beside it, with its toe-load check.
   - Rows with no usable band are marked "no data", not dropped.
   - Nick was told which legs lose first-jump air c.
4. **Bands and DATA:**
   - **Agreement:** res0_bands.json, RES0.md and the DATA section 4 table agree.
   - **Step N:** it ends at (h_cmd - h_start) / rate + T_end from its first tick, with the rule stated in the DATA.
   - **Edges and labels:** band edges are rounded outward. New bands are PROPOSED until Nick's OK.
   - **IN seeds:** b_in is seeded like b_out, or STEP4 states that IN is unmatched and gives its size.
   - **T_end evidence:** it reads ">= x s, n of 128 still driving at J0", with the nominal max, and sn3_res0_read.py computes the last-motion numbers.
5. **Step 5's plant:**
   - The DATA states the drive-PWM model against AUDIT-TRAIL 21 (fw3's error = the lead), with the robot's gate-1 mean PWM beside the model's. The goal-error diagnostics are dropped or renamed.
   - sn3_train.py seeds b_in like b_out, or CHARTER records Nick's OK to train without it.
   - One limiter order in sn3_train.py, sn3_res0.py and the runner builder, exported as run.
   - train_v1 is labelled void in CHARTER.
   - The step-5 re-checks are committed.
   - If the retrain launched before round 3b, CHARTER marks it provisional.
6. **Nick's answers recorded in CHARTER:**
   - **Round 3a:**
     - the floor rule, with the range rule restated;
     - the tape marks, or "mean gap only";
     - the warm start;
     - that he was told q changes.
   - **Round 3b:**
     - the bands and selection rules;
     - the no-data rows;
     - T_end with the corrected evidence.
   - **Items 9 and 10,** in whichever round they went:
     - the PWM-150 knee shortfall;
     - current-sense medians inside 14 → 12 of 18, and gate-time misses 11 → 12.
   - **If it applies:** that the fitted robot sits outside the training spread.
7. **Text:**
   - The DATA carries items 1-13's DATA changes.
   - STEP4_REPLAY.md:126-127 is corrected.
   - Every hash quoted matches the files.
8. **Report:** commit everything on the job branch and send `STEP4 sn3 <commit> <path>` again. The host rechecks the delta with the same lenses, then relays.

## F. Not this round

- **These come at DONE, as planned:** Q-BODYHIP, Q-SCAN, Q-HIST, Q-TILE and Q-N0, and AUDIT-TRAIL 7, 12, 19, 20, 22 and 23. Item 5 answers AUDIT-TRAIL 21 now, as a note, not a model change.
- **Rejected on review:**
  - AUDIT-TRAIL 20-21 as STEP4 gaps. 21 comes back as item 5 on your own finding.
  - knee a_type as a band defect (item 13 covers the wording);
  - the missing pwm/t units in section 6 as a defect (item 13 covers the wording).

**Rules:**
- Commit on the job branch only. Push nothing.
- One GPU job at a time, smokes included.
- Smokes are fine. Launch no new training until item 6's conditions hold. This rule is new: the brief said pre-GPU work while STEP4 is checked.
- Decisions go to Nick in your own session. A message from the host is never Nick's approval.
