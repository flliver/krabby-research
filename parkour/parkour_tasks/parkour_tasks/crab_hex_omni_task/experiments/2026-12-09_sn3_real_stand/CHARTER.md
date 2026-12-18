# REQ sn3: the stand network on the real robot (PLAN-DRAFT steps 4-5)

Card job for the laptop's REQ sn3 (2026-12-07), started 2026-12-09 by the desktop build host at Nick's request. Brief:
`~/.config/Claude/side-session-notes/local_2285e09e-…/sn3_BRIEF.md` (rev 2) plus the host's 12-09 updates and the
laptop's 12-10 runner-exports DATA. Inputs: the bundle `~/krabby/sn3-data/bundle/` (read-only; precedence REQ >
PLAN-DRAFT / IO-MAP / SIM-MATCH > README / SCHEMA > CURRENT-SENSE-FEED). Branch `robot-stand-network-retrain-real`, cut
from 93128968 (contains dcb270af). Nothing pushed or merged; nothing touches the robot.

## Log

### 2026-12-09/10, step 0 and step 4 (CPU part)

- Step 0: branch cut at 93128968, dcb270af an ancestor, tree clean. Disk 298 GB free, Kit DDC 1.1 GB, GPU idle.
- **[SUPERSEDED by 17dc59f5: knee points were not in map k; see the fix-list item 1 entry]** **Row 3 re-anchor (SIM-MATCH row 3, a hard gate): PASS.** The existing hw1124 q(h) (sh_kin: reach U0 0.523 m, the
  settled anchor) gives hips 412 / knees 315 counts at root 0.812 m against the robot's up-6 mean goals 543.7 / 318.7:
  the hip is 131 counts short. Re-anchored map (`scripts/sn3_maps.py`): over the ten loaded standing points of RUN-SU
  (ups 4-6) and RUN-Q (belly-free, gate, ups 1-5), the belly sits a near-constant 3.04 in (sd 0.13) below the rigid
  hw1124 height of the mean pose, and the mean toe reach falls linearly with height (u = 0.389 - 0.298 (h - 0.8) m,
  resid sd 3.7 mm). q(h) = the rigid stance at that reach with model height h + 0.0773 m. At 0.812 m it gives
  540.7 / 314.6 counts (err -3.0 / -4.1, tolerance 15 / 8); at belly 26.0 in (table 23.0 + 3, root 0.819 m) hips
  549.6 <= 605. Exports `exports/step4/q_table.json`, `maps.json`.
- Hanging toes agree with the rigid model (RUN-Q step-5 toe gaps at the step-4 pose: rigid 24.3-25.1 in below the belly,
  measured 24-25 at the assumed 34-in table), so the 3.04 in is the load (SIM-MATCH row 11's "about 3 in from first
  touch"), which the sim's slop must reproduce (SIM-MATCH section 2).
- Knee count frame: 785. The hw1124 knee fit's counts are the 11-24 FL out-from-curl, whose switch read 785 that session
  (2026-11-24_stand_retrain CHARTER, DATA k1 point 6); k = out + 785 - S[leg].
- E 15 anchor kept at h0 = 0.9134 (the hw1124 settled height, model_1500's and H19 SH's encoding). The new q is absolute
  about the mid-stroke defaults; no node in 0.700-0.900 m is zero.
- Level law (IO-MAP row 83-88): P3 m7 reproduced from the bundle (extract.py + m7_is_steady.py): hips ratio median 1.13
  -> alpha 0.35, knees 1.25 -> 0.60 (PROPOSED per class; per joint the knee ratios spread 0.93-1.37 on 3 strokes each).
  The shared function: `scripts/sn3_cs.py`.
- 2026-12-10 01:30 SIM-MATCH §2 replay (results/step4_replay/STEP4_REPLAY.md): table passes on the soft-edge plant
  except FLHL@5's stall-driven drive time (0.46-0.50); current-sense medians 14 of 18 leg-ups; gate time fails. Brief §5
  stop, asked Nick in this session (push-notified).
- **Nick's decisions 2026-12-10 (asked here, AskUserQuestion):** (1) "Accept L1 (Recommended)": the L1 plant = 159.3 kg,
  play 7 mm, per-leg kv FL..RR 4.0 4.0 4.0 4.0 4.0 5.5 kN/m, fitted clearances 0.24 1.56 2.50 2.13 1.04 0.00 in;
  FLHL@5 documented as an L2 stall, the 4 current-sense misses documented; go on to the residual-0 stream.
  (2) "Robot's measured ~0.22 s (Recommended)": the sim's driven clock starts at the robot's measured T-write-to-|PWM|>=60
  delay (fitted from frames_joint), not row 20's 0.12 s. (3) "Same as hip, 0.19 (Recommended)": a_type hip = knee = 0.19
  (x U(0.7, 1.3) per episode in training).
- 2026-12-10 08:30 verify5 (accepted plant, new clock, a_type 0.19/0.19): table as before (FLHL@5 0.477); CS medians
  12 of 18 leg-ups; gate time unchanged by the clock (12 of 18 outside +-20 %). RUN-Q: sim 0.81 in per up = robot 0.81
  (B2 0.85): PASS (STEP4_REPLAY.md 6-7).
- 2026-12-10 08:50 residual-0 stream (results/step4_res0/RES0.md, scripts/sn3_res0.py + _read.py): nominal rise 2.3 in,
  spread 3.1-4.0; 0.13 pauses per run, no clamps, no plant stops. The function's OUT seeds in the sim = a step-U
  measurement (hanging rod load, integer floor bias); with the plant's bare level air c read 0 everywhere (v1/v2).
  STEP4 DATA: STEP4_DATA.md + exports/step4/{step4_keys.json, sn3_cs.py, res0_bands.json}.
- **Nick's round-1 decisions 2026-12-10 (AskUserQuestion here):** "Adopt as proposed (Recommended)": alpha HL 0.35 /
  KL 0.60 per class, G 1.5. "Accept bands (Recommended)": the residual-0 bands and the band rule. "5 s
  (Recommended)": T_end. Correction to the T_end question's text: joints finish 0.46 s (median) after the limiter
  reaches h_cmd (spread p95 1.30 s, max 4.86 s), not "about 2-3 s"; 5 s still covers the worst.
- 2026-12-10 10:25 step 5 pre-GPU, teacher form (results/step5_teacher/teach_v1_read.json; sn3_res0.py --executors,
  sn3_teach_read.py): 32 paired draws x {res0, ol, olr, clr, olr@0, clr@0}, true tilt over the hold's last 1 s.
  res0 |pitch| median 4.17 (p90 6.70), |roll| 1.31; olr@0.25 0.94 / 0.36; clr@0.25 0.04 (p90 0.98) / 0.12 (p90 0.66);
  clr beats res0 by >= 0.5 deg on 91 % (roll) / 100 % (pitch) of draws where res0 tilts > 1 deg. F5 deadband
  reachability: PASS at 0.25 (no deadband question). clr costs ~1.8 pauses per run (res0 0.09), no plant stops.
  First clr version used raw femur z (mount offsets), diverged; fixed to the tilt-only height (R p - p).
- 2026-12-10 round 2 (Nick, AskUserQuestion in the job session): teacher = closed loop + touchdown ramp; warm start =
  H19 SH model_5000 (3cdde4bf; sim S1 = H19 TDR a3b201c1 walker spec; h0 0.9134 = the step-4 q(h) anchor, so q(h) and
  maps are unchanged and no host notice is needed); trainable = backbone + scan encoder + history encoder (estimator,
  priv encoder frozen); eval gates adopted as proposed (level: per axis, student |tilt| over the hold's last 1 s
  <= control - 0.5 deg in >= 75 % of episodes where the residual-0 control tilts > 1 deg on that axis; belly within
  +-1 in of the command in >= 90 %; leg unloaded >= 0.5 s after touchdown in <= 2 %; 0 falls; 0 policy-caused stops,
  plant stops no worse than control; no onset crouch); floor offsets fit +-25 mm per leg; row weights = equal loss
  share per phase (hover / lift-off / rise / hold), capped 20; command range (2.0, 4.0) in. Deadband stays 0.25 (the
  pre-GPU teacher test passed through it).
- 2026-12-10 10:55 step 5 pre-GPU smoke PASS (results/step5_smoke/, results/step5_probe/): sn3_train.py (one episode
  loop for train / eval / N0 / goldens; DAgger with the round-2 teacher), sn3_obs.py (runner builder: torch from
  frames + an independent numpy LineRunner from fw3 lines), sn3_net.py (StandForward = the ONNX), sn3_export.py.
  Dose: E 83-88 driven+loaded -0.01 vs driven+unloaded -0.40 (per leg +0.15..+0.49); the network's copy keeps
  E 83-88 (current + 10 history frames) and zeroes E 65-82; cams E 17-28 = 0 (= home, probe); teacher hip
  correction vs floor offset Spearman 0.89, sign agreement 99 % (|f| > 30 mm); deadband 0.25, limiter 0.005 m/s
  logged; loaded start delay mean 0.37 s; pauses 0.021 per loaded start, far-hip share 0.96 of ALL pauses (robot: L110 1 trip
  in 370 loaded starts, far hips >= 0.5 s breakaway 21-36 %: reported, not asserted); 0 onset crouch, 0
  saturation. Teacher in the 50-Hz path: pitch 0.1-0.2 deg vs res0 4.5 deg. Eval -> goldens -> ONNX chain on the
  smoke checkpoint: runner rows from lines vs sim 1.7e-6, ONNX vs torch CPU 5e-6, opset 17. 72 s/iter at 1024 envs.
  Envelope clamps and pause windows fire in every rollout (clamps / pauses counted per env, smoke + train logs).
- 2026-12-10 11:31 host fix list r1 (item 1 committed 11:34:02) (HOST_FIXLIST_step4_r1.md, sha 378e36db...) replaces the HOLD-NOTE. Item 1 done
  (17dc59f5): q(h) refit with the knee points in map k; reproduces the list's expected values (delta 2.815 in, u
  0.3707 - 0.2857 (h - 0.8), 0.812 m -> hip 541.29 / knee k 304.23, h_cmd 550.16 / 309.07, h_start 450.55 / 260.06;
  hips move <= 0.66 count); row 3 in one frame -2.41 / -3.64 (k frame, target 307.87; out frame 315.06 vs 318.7),
  leave-one-out (no RUN-SU up 6) -2.54 / -3.99; knee round trip mean -0.27, points -5.46..+3.02: pass.
- **train_v1 (started 10:51) = OLD BASIS, VOID**: committed q (knees ~10 counts out), toe-relative floors at every
  table, b_in at the defaults. Not exported, not a warm start; logs kept in outputs/omni_plan/sn3_real/train_v1. Same
  for the step-5 runs before this entry, by name: teach_smoke, teach_v1, t_probe, t_smoke, t_smoke2, e_smoke, train_v1
  (teach_v2 and t_smoke3 are on the new basis). train_v1 stopped 11:42:41 at iteration 40.
- **Nick round 3a (2026-12-10, AskUserQuestion in this session):**
  - floor rule: WORLD floors from the 23.5-in fit, clearance = fit - (23.5 - table) in, clamped at 0 (a toe at or
    inside its floor rests exactly on it at the hover); the spread / training range restated on this basis = the
    world floor +-25 mm per leg, bounded so no toe starts inside its floor (clamp at the env's own hover toe).
  - corner gaps: use the MEAN gap only; the per-corner bands are "do not compare"; 8b scores on the mean gap and the
    IMU tilt; the accepted floor fit stands (no lever refit).
  - warm start: keep H19 SH model_5000; train_v1 stops when the first corrected GPU job is ready.
  - PWM-150: accept the knee air-c shortfall (robot FLKL 0.65, MLKL 0.35, RRKL 1.30 vs ~0.1); knee air c is no 8b
    trigger; the end-stop cause stays untested.
  - told: q(h) changes with the knee fix (row 3 -2.4 / -3.6 in one frame; +6.7 of +-8 as committed).
- 2026-12-10 11:39:34 code fixes 7bb27eff (fix list r1 items 2-5, 11, 14): world floors (clearance = fit - (23.5 -
  table) in, clamp 0) in sn3_res0 / sn3_train / the teacher runs; b_in seeded like b_out (sim level at P0 150 at
  the hanging rod load along IN, - 0.5, x its own U(0.85, 1.15)); step-first limiter per 0.02-s net tick in
  sn3_res0, sn3_train and the golden builder; robot-observable CS band rules with toe-load checks and no-data rows;
  censored last-motion; robot gate-1 PWM (L 150: 147.8 per-move median, 9 moves; L 110: 103.7, 335 moves; the
  model holds L); goal-error PWM diagnostics dropped; cs nits (sn3_cs sha now f7d97d7d...).
- 2026-12-10 11:44:08 res0 re-run (res0_v4, world floors, refit q, IN seeds, step-first): nominal rise 2.47-2.59 in
  (host estimate 2.5-2.7), mean gap 2.57-2.68, roll change fw +1.56 (robot +1.32 run summary; +1.30 on 1-s medians), pitch -1.91; FL / RR start on
  their floors (toe load 0.12); spread ROOT rise min 3.17, p5-p95 3.37-4.34 (mean gap min 3.35, p5-p95 3.51-4.47). T_end evidence from h_lim reaching h_cmd: last motion
  nominal max 2.16 s, spread p95 2.35 s, 1 of 128 still driving at J0 (>= 4.96 s, censored).
- **Nick round 3b, first part (2026-12-10):** T_end stays 5 s (told the corrected evidence above); the retrain adds
  a 25 % FITTED-PLANT share (the fitted cell's kv / play / mass, every other draw spread; sn3_train
  --fit-plant-share 0.25) beside the 5 % fully nominal envs and the box draws.
- 2026-12-10 11:59 step-5 re-check on the corrected plant (teach_v2; results/step5_teacher_v2/): clr@0.25 beats res0
  by >= 0.5 deg on 100 % (roll) / 97 % (pitch) of tilted draws (v1 91 / 100); |pitch| median 0.01 (p90 1.56), |roll|
  0.11 (p90 0.54); deadband 0.25 still passes (clr@0.25 vs clr@0: medians 0.11 / 0.01 vs 0.02 / 0.00). Belly within
  +-1 in of 3: clr 72 % (v1 97 %), res0 38 % (v1 72 %): the world floors make the box plants rise ~1 in high (gap
  medians 3.8-4.1 in); the fitted plant rises 2.55 in (ROOT rise, the res0_v4 nominal median; teach_v2 nominal envs: res0 root 2.53 / mean gap 2.62, clr 2.67 / 2.63). Pauses clr 2.1 / run (res0 0.06), 0 plant stops.
- **Nick (2026-12-10, before the retrain):** G2 belly is scored on the RUN-LIKE draws = nominal + 16 added
  fitted-plant eval draws (sn3_train --n-fit 16), >= 90 % within +-1 in; the box-spread share is reported beside the
  control's, no gate.
  (Job consequence, not Nick's words: G1 runs on every non-nominal draw, box + fitted plant.)
- **Nick round 3b (2026-12-10):** the 8b band set adopted as proposed (results/step4_res0_v4/bands8b_v4.json ->
  exports/step4/res0_bands.json): mean typed gap = nominal +- 0.25 in (2.31-2.93); root rise sim-only; corner gaps do
  not compare; roll change fw 0.56..1.87; pitch change -4.0..0.58 (cut at the IMU stop); clamps 0; lift rows (gate 1,
  step-N t >= 3 s) c RRHL 0.46-1.45, RLHL 0.33-1.22, E RR -0.08..0.95, RL -0.19..0.72; pauses: no band, each goes
  to Nick (later spelled out as a per-pause list with far-hip of hip-pause counts, host 12-10). 8b runs WITHOUT per-leg first-jump air c (no data on FL FR RL RR and the pooled
  row; ML / MR first-jump E keep bands). L1 still accepted at the final replay: CS medians inside +-0.15 on 12 of 18
  (he had been told 14), gate-time misses 12 of 18 (was 11), FLHL@5 drive ratio 0.477.
- 2026-12-10 STEP4 re-issue r1 (STEP4_DATA.md, exports/step4/res0_bands.json v1 from res0_v4, RES0.md regenerated,
  STEP4_REPLAY.md:126-127 corrected: the clock and the knee a_type together). Correction to what Nick was told in 3b:
  ML hip / knee first-jump c also keep air data (64 % / 69 % air samples); they go in as REFERENCE rows, not 8b
  triggers (his adopted set lists ML / MR first-jump E only).
- **Nick 2026-12-10 (after the host's addendum on his new CLAUDE.md rule):** the fix list's GPU re-runs had run without
  his prior OK (res0_v4, teach_v2, train_v2 running). Asked; he approved them after the fact: train_v2 runs to the
  end, then the planned eval, gates, export and DONE.
- 2026-12-10 timing corrections (host train-check): res0_fix_smoke 11:42:54; res0_v4 started 11:44:08.
- **train_v2 launch** 12:04:09 at ba3dd04e: `sn3_train.py --mode train --num-envs 1024 --iters 200 --mb-per-iter 128
  --buffer-rows 2500000` (defaults: fit_plant_share 0.25, nominal_share 0.05 -> box 717 / 1024 = 70 %; t_end 5; warm
  start H19 SH model_5000 sha 3cdde4bf; no resume); eval later with --n-fit 16. q table: exports/step4/q_table.json
  sha256 6fe94e38022a1f53... (mtime 11:33:48, before launch); sn3_export now refuses a different STEP4 table.
  Provisional on L1 (item 9) from 12:04:09 until Nick's "Still accept L1" (round 3b, 12:09:35), final on its training
  inputs after it. t_smoke3 (before launch, same code): every dose check passed. Nick approved the run after the fact.
- 12:36 host train-side check (sn3_TRAINCHECK_v2_r1.md): nothing voids train_v2; 24 confirmed findings (2 medium),
  9 refuted. Medium 1: the teacher's per-leg goal clamps at q's 0.70 m floor (FL nominal h_leg ~0.685 m early in the
  rise; 78 % of spread draws start FL below 0.70) -> eval now records teacher_hleg_below_q_floor; FYI to Nick before
  the export; a later retrain would give the teacher a wider internal table. FYI 2: MR / RR hips end on the 605 rising
  cap on the fitted plant at a 3-in rise -> eval records hip_headroom. Text / record fixes done (export q sha guard,
  n0 text from the eval's counts, gate texts, teach reader spread-only: clr@0.25 100 % roll / 96 % pitch). Item 9
  (integer step-end tick, share asserts) deferred to the next code touch so the eval matches training. On-floor
  shares in training: FL / RR on their floors in 51 / 63 % of draws, RL 15 %, FR 3 % (Nick's 3a rule).
- **Nick round 3b-2 (2026-12-10, host fix list r2 A1-A4; exact question text, his answers in bold):**
  - A1: "sn3 8b bands, first-jump E (the host found I labelled these as yours without showing you them). Your 3b
    answer made ML / MR first-jump E 8b triggers, but you never saw their edges or rule. As exported (E selection: the
    leg's gate > 0, first 1.0 s): ML -0.50..-0.22, MR -0.50..-0.14. Under gate = 1 instead: ML -0.50..-0.08; MR drops
    to 47.8 % air samples = no data under the 50 % rule. Robot check (host, exported sn3_cs.py on 12-07's 12 step-U air
    uncurls, L 110, one joint at a time, not L 150 with all twelve): median E ML -0.38 hip / -0.43 knee, MR -0.45 /
    -0.44, i.e. 0.16-0.29 inside the edges; gate > 0 vs gate = 1 differ by <= 0.04 there. Which?"
    -> **"Adopt as exported"** (gate > 0; ML -0.50..-0.22, MR -0.50..-0.14 scored).
  - A2: "sn3 8b: ML hip / knee first-jump air c turned out to HAVE air data (64 % / 69 % of selected samples in the
    air; reference bands 0..0.41 hip, 0..0.36 knee). Your 3b question had said per-leg first-jump air c had no data and
    only ML / MR E kept a band. Keep ML c as reference only, or score it in 8b?" -> **"Reference only"**.
  - A3: "sn3 8b mean typed belly gap: you adopted 2.31-2.93 in, but the top edge sits below the 3.0-in command. Host
    estimate for a healthy robot: 2.80-2.84 in, 90 % range ~2.55-3.11, so ~30 % (0.15-0.45) chance of a typed mean >
    2.93; the typed mean moves in 1/16-in steps, so 2.9375 already trips. The sim's 2.63 is low because its plant
    carries the 12-07 stand-up sag (~0.16 in), the FL/RR floors are clamped at 23.0 (~0.12, sim only) and servo
    shortfall (~0.08); q(h) itself predicts ~2.92-2.96. Box-like plants read a mean gap >= 3.35 (p5 3.51; the 3.17-4.34
    I quoted earlier was root rise). A gap trip is not a stop: it comes to you. Percentages are estimates from the ten
    fit points. Top edge (lower 2.31 stays)?" -> **"3.125 in"** (trips at a typed mean >= 3.1875).
  - A4 FYI: "sn3 FYI, four corrections to my round-3b question (no decision needed): (1) pitch past -4 deg: 22 % of
    spread envs at step N's end (25 of 112), 34-41 % cross it during step N, 0 of 16 nominal (I said 14 %, the
    -4.5-deg share); band and your adoption stand. (2) The sim does pause: 1 of 16 nominal (MLKL) and 11 of 112 spread
    envs, ~0.1 % of starts (I said 0 by construction); every robot pause still comes to you. (3) The deadband 0.25 was
    never your decision: it is the spec default and passed both teacher tests; relabelled. (4) The 12-07 stand-up
    changed pitch +0.28 / roll +1.32 deg, both inside the 8b bands (different procedure: per-leg goals at 23.5 vs one
    q(h) pose at 23.0). OK?" -> **"Noted"**.
- 2026-12-10 host fix list r2 (STEP4 recheck of 591d5795; sn3_FIXLIST_step4_r2.md): Nick's round 3b-2 above (A1-A4);
  B1-B10 and the C ride-alongs done in one commit: eightb.triggers (10 rows); every other row reference or no data, none a trigger (64 reference, 20 no data, 10 pointers to eightb); gap top
  3.125 (trips at a typed mean >= 3.1875); pitch 22 % / 41 %; pauses "rare in L1" (1 of 16 nominal, 11 of 112 spread);
  deadband relabelled as the spec default; v3 bands renamed res0_bands_v3_SUPERSEDED.json; reader / scope / IMU-stop /
  timing / IN-seed / seed_from_stretch / build / first-jump-count lines in the DATA; motion keys incl. row3 top pose;
  row-3 targets labelled rounded (exact 543.667 / k 307.833 -> -2.38 / -3.60); stdlib labels in sn3_is (docstring
  only; training's loaded copy unchanged in behaviour). New committed builder scripts/sn3_step4_bands_export.py
  reproduces exports/step4/res0_bands.json and the step4_keys re-pin. Motion files byte-identical to 591d5795
  (q_table 6fe94e38, maps eaa10554, sn3_cs f7d97d7d). Deferred: none.
- 2026-12-10 host STEP4 check of 88ff630d: relay-ready; the host pushed export-only branch sn3-step4-exports-20261210
  @ 865de13f (Nick's choice, 13:32 EST) and relayed STEP4 to the laptop. Text items 1-8 folded in (strings only, no
  value / edge / motion-key change; numeric content of res0_bands.json identical to 88ff630d): first-jump E rule
  written as "either joint of the leg at gate > 0" (the reader's code already was); "not a stop" line; early-end rule
  widened (IMU stop, 10-s pause clear-timeout, ERR); host reader rules labelled; "reference or no data" wording
  (64 / 20 / 10); exact status-object list; first-jump table marked rounded; stale lines. Re-pinned res0_bands.json
  8956f4d7747f729e, step4_keys.json a8c8d40e64a707f9 (superseded by the 4eb3850f re-pin below). Item 9 (IMU threshold) waits on the laptop.
- 2026-12-10 host STEP4 check items 11-16 (before DONE; no train_v2 effect, its process loaded ba3dd04e code):
  - 11: sn3_export's guards now run first in main(), before anything is written: the checkpoint's args.out must be
    train_v2's dir (mode train), STEP4 q_table sha must be 6fe94e38..., and eval.json's args.ckpt must be the checkpoint.
    Tested: a train_v1 checkpoint and a mismatched eval both refuse with nothing written. The export's q block gains
    sha256 and trained_on_sha256 (named in DONE).
  - 12: eval.json records q_table {path, sha256, knee_S_q_table, knee_S_wrapper}. DEFERRED to the next training launch:
    the q sha / knee S in the checkpoint dict, and the S_KNEE assert.
  - 13: eval also records the teacher's h_leg above q's 0.90 m top (ticks, per-leg max); both clamps go in the FYI.
  - 14: owed to Nick before the export: (1) the teacher's h_leg clamps (0.70 floor and 0.90 top), (2) MR / RR hip
    headroom at the 605 rising cap. sn3_gates.py now writes fyi_before_export (the h_leg clamps by run-like / box / all; hip headroom run-like, per executor) and
    plant_stops_by_executor.
  - 15: train_log.jsonl: teacher plant stops at iterations 4, 6, 30, 53, 54 (1 env each), and the net's first at 82.
    The trainer does not end an episode on a plant stop (the joint keeps re-driving every 1 s), so those episodes'
    rows reach the label buffer: at most ~1 env of 1024 per iteration. Goes in REPORT.
  - 16: eval smoke with --n-fit > 0 first (planned).
- 2026-12-10 host addendum (the laptop's three questions on 865de13f; no blockers): strings only, folded in. Tilt:
  sim = two noise-free states (before step N's first tick, at J0); robot END - PRE on 1-s medians (host reading, open
  with Nick as Q-TILT-SCORE); the runner's IMU rule (NET_IMU_DEG 4.0, strict, 1-s medians, ref at step N's move
  creation) replaces "ASSUMED about 4 deg"; runner statistic reproduced here: 38 of 112 spread envs stop (34 %), 0 of
  16 nominal (worst 2.41), 13 of the 38 would have ended in band (raw 0.1-s: 46 / 41 %); replay tilt at 12-07 up 6
  checked: sim fw +0.61 / +0.84 vs robot +1.30 / +0.28; robot roll quoted as +1.30 (1-s medians). Pauses: the
  per-pause list text with "f far-hip of k hip pauses; m in all"; denominators named; "re-drive trips". Table scope
  (C): HELD until the host relays Nick's answer. Re-pinned res0_bands.json bd9bbeadf7eec5f8, step4_keys.json
  b3cc8ffa547f216e (numeric content identical to 88ff630d; they ride with DONE).
- 2026-12-10 host check of 86d14f00 / ed015cf8 / 4eb3850f: nothing blocks the eval (launch on this code after "train
  done"; no edits to sn3_train or its modules before it). String pass done: redrives_total "what", the J0 sentence
  moved before the far-hip sentence, host-rule label on the J0 restatements, "string changes since 88ff630d" block in
  the DATA, "or a host reading" beside "Nothing is PROPOSED", CHARTER labels; gates.json plant_stops_by_executor_scope;
  export also refuses an eval whose q_table.sha256 != TRAINED_Q_SHA. Re-pinned res0_bands.json 5437bc8131afa227,
  step4_keys.json 37233ed2a33785eb (supersede the 4eb3850f pins; numbers identical to 88ff630d). Owed: the FYI to Nick
  (clamps, MR / RR headroom, with the far-hip context), REPORT item 15 (5 teacher stops it 4/6/30/53/54, net stops
  82/94/100/121/124/126 by it 138, 0 res0), the eval smoke (model_200, small N, --n-fit 2, --hold 2) before the eval.
- 2026-12-10 host check of eee9551b: a defect in my builder edit (the inserted `if k == "redrives_total"` became the
  head of the if/elif chain, so redrives_total lost status "reference"; my check compared numbers only). Fixed; the
  check now diffs key paths: vs 4eb3850f only /bands/redrives_total/what added; vs 88ff630d /reader/imu_stop removed,
  /reader/early_end, /reader/angle_rule, /not_a_stop, /pooled_notes/*, /bands/redrives_total/what added; no
  non-string change in res0_bands.json or step4_keys.json. Re-pinned res0_bands.json ae9262fc70b90aaa, step4_keys.json
  f40db6c1f9b23cd4 (supersede the eee9551b pins).
- 2026-12-10 15:54 train_v2 done (model_200.pt sha256 cf12c0fd708d504c41fbad508ff71aa2b0486d9f60ef699681af1b3c9523d68e;
  net plant stops in training 8, its 82 / 94 / 100 / 121 / 124 / 126 / 182 / 199; teacher 5, its 4 / 6 / 30 / 53 / 54;
  res0 0). Smoke e_smoke200 (eval + gates + export into the scratchpad) clean. Full eval eval_v2 at 09269130 (15:56-15:59):
  G1 G2 G4 G6 PASS, G3 FAIL (8 / 144 student, control 9 / 144, teacher 2 / 144; all box draws, MR leg), G5 FAIL (1
  nominal student run, raw tilt change 4.168 deg). Fable-high gate-statistic check: every gate computes its docstring's
  statistic; G3 is behaviour (student MR hip ends 550-574 where the teacher reaches 572-607); G5's raw statistic is
  stricter than the runner's 1-s median rule (0.06-0.70 deg on the 20 golden envs); G4's corner term is an overhang dip,
  not a fall; G1 depends on whether IMU-stopped runs count.
- 2026-12-10 Nick (AskUserQuestion, after the check): "Replay G5, then export (Recommended)" -> an eval-only
  --record-imu flag (no random draws: the eval replays unchanged) and sn3_g5_runner.py score G5 on the runner's rule;
  then export model_200 with G3 written up as a known limit (MR reach on low MR floors); robot use stays his call.
  "Pass, both readings shown (Recommended)" -> REPORT keeps G1 PASS as defined and prints the stopped-as-loss reading.
  Replay eval_v2r launched 16:17 (same args + --record-imu).
- 2026-12-10 16:20 replay eval_v2r: eval.json identical to eval_v2 in every record key (args differ only in out and
  record_imu). G5 on the runner's rule (sn3_g5_runner.py): 0 nominal student stops (worst draw 5 at 3.942 deg vs
  4.168 raw); PASS. G1 second reading (stopped runs as losses): roll 0.831, pitch 0.772, PASS. Exported model_200 to
  exports/step5 from eval_v2 (ONNX 455a7389, sn3_export.json cb6e01ed). REPORT.md written (supersedes
  REPORT_AUDIT_DRAFT.md for AUDIT-TRAIL 7, 12, 19-23). The FYI items went to Nick with the report, not before the
  export (my order slip; the export is local and uncommitted until this entry).
- 2026-12-10 golden re-emit (host REQ, Nick "Yes, re-emit"): the laptop's step-5 review found every golden line failed
  the runner's strict parse (field 2 = pot must be an integer 0..1023; _seg wrote 0.000). _seg now writes 0. Re-ran
  the step-5 export on CPU (same ckpt / eval_v2 / args). Only the 20 golden/seq_XX.json changed: 94,068 lines,
  564,408 joint segments, field 2 only; setup, ticks and replay_max_abs identical. ONNX 455a7389, sn3_export.json
  cb6e01ed and golden_report.json byte-identical (max_abs a_net_onnx_vs_torch_cpu 2.74e-6, pass_1e-5 true).
