# REQ sn3: the stand network on the real robot (PLAN-DRAFT steps 4-5)

Card job for the laptop's REQ sn3 (2026-12-07), started 2026-12-09 by the desktop build host at Nick's request. Brief:
`~/.config/Claude/side-session-notes/local_2285e09e-…/sn3_BRIEF.md` (rev 2) plus the host's 12-09 updates and the
laptop's 12-10 runner-exports DATA. Inputs: the bundle `~/krabby/sn3-data/bundle/` (read-only; precedence REQ >
PLAN-DRAFT / IO-MAP / SIM-MATCH > README / SCHEMA > CURRENT-SENSE-FEED). Branch `robot-stand-network-retrain-real`, cut
from 93128968 (contains dcb270af). Nothing pushed or merged; nothing touches the robot.

## Log

### 2026-12-09/10, step 0 and step 4 (CPU part)

- Step 0: branch cut at 93128968, dcb270af an ancestor, tree clean. Disk 298 GB free, Kit DDC 1.1 GB, GPU idle.
- **Row 3 re-anchor (SIM-MATCH row 3, a hard gate): PASS.** The existing hw1124 q(h) (sh_kin: reach U0 0.523 m, the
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
