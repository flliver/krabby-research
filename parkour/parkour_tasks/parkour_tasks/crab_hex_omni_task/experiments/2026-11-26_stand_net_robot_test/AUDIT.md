# Audit of the stand-net robot test plan

**2026-11-26.** Three passes on `PLAN.md`: the cap of 2, plus the one extra pass you approved after pass 2. You stopped the audit after pass 3. Pass 3's fixes are applied but have not been re-audited. Nothing has been built, run or committed.

## Trail

Blocking findings per pass: 13, then 13, then 5. Pass 1's findings were all in the reviewed draft. Pass 2's and pass 3's were all in text that the previous pass or your answers had just written.

### Pass 1: 13 blocking

Two auditors read the whole plan: opus·xhigh on gates and decision rules, fable·high on safety and premises. They had two inventories and four premise probes.

- **A2's gate decided nothing.** The fix pins the synthesised inputs to their training values: body mass 88.5 kg, not the 159 kg plant; heights h − 0.3; cams and hip-yaws exactly 0. The gate is now max |residual| < 0.1. The sweep became a tolerance report.
- **Item 4 cited the wrong net.** It quoted SH_RT's deadband numbers; it now cites model_1500's own (0.02-0.03 at neutral).
- **Nothing checked the knee conventions before the floor.** At neutral every convention gives T 0.5, so a wrong knee direction or SIDE sign was invisible. The fixes:
  - A3's oracle is taken from the trainer's kinematics, not the runner's code.
  - B5 gets a knee expectation and a left/right inclinometer check.
- **B5's tracking gate could not pass during ramps.** The joints lag about 100 edges. The gate is now read on settled rows.
- **The floor trigger only saw negative hip residuals.** It now fires on any hip or knee exit, of either sign.
- **The tracking trigger could never beat the firmware's stall trip.** A pre-stall rule was added (see pass 2).
- **A relaunch with the feet down would curl the legs under load.** The runner now asks the operator to confirm clearance before Curl only.
- **C1 did not pin down force.** C1 now has a set posture, slip sheets under the foot and a jog the runner sends and times. The stated reason for "T and H only" was wrong: a B or J line cancels T only on the joints it names.
- **Hip mounts had no check.** C1 and the floor steps stop on visible flex (you chose to test the mounts as they are).
- **Hands near a held leg.** The rule is to send H first.

**Your answers then rewrote the floor stage.**
- There is no hoist. Your hydraulic lift table carries the body and stays about 3 cm under the belly as the catch.
- A passive six-leg stand is already known to hold.
- With one scale and no six, joint current, calibrated in C1, replaced the predicted-force stop rule.
- D4's force-aware write-up became a follow-up.

### Pass 2: 13 blocking, all in changed text

Same two auditors, with new probes: P5 checked joint current against the 2026-11-24 traces, and P6 checked the lift-table geometry.

- **The pre-stall rule loses the race on a ramped target.** The firmware's 1 s window starts when PWM passes 20. The rule now claims to save the home only on a step target. You chose to accept home loss on a loaded stall.
- **One current number cannot guard every joint.** Current depends on the joint and on PWM. The guard was narrowed to per-hip, per-PWM thresholds; pass 3 then made current log-only.
- **The tracking rule fired on every correct ramp.** It became a wrong-way rule.
- **Catch gap and re-homing.**
  - The 3 cm catch is kept on down-steps.
  - The table is raised after each up-step.
  - Re-homing needs the table at its full 34 in, because Neutral needs about 29 in under the belly.
- **D1's 20-edge gate failed a correct robot.** It now uses B2's stop band and a 12-edge sag check.
- **B5's ramp exits had no consequence.** Any exit now stops and asks before D3.
- **C1's readings could be wrong.** C1 now checks how the scale responds and makes one push per PWM level, reading the scale after H. You keep a hand on the power cut, and C1 stops if the body starts to lift. A loaded T-step breakaway check now runs before D.
- **Knees could fail to move and still pass.** Knee travel must reach B2's reliable step, or the stage stops and asks before any loaded step.
- **D2 overclaimed.** It cannot show that the net "keeps the robot standing"; its text now says what it does show.
- **Numbers and settled rows.** The A3 knee oracle names its convention, item 4's hip-yaw number was corrected (it was a probe artefact), and the settled-row definition was tightened (see pass 3).
- **Your choices after pass 2:**
  - accept home loss on loaded stalls;
  - add a leg-spread trigger;
  - keep 3 cm on down-steps;
  - run one more pass.

### Pass 3: 5 blocking, all in the newest text

Fixes applied, not re-audited.

- **D4's stall rule would have blamed the loop for every ramped stall.** A ramped stall trips at about PWM 117 on a hip and 79 on a knee, whatever the load. D4 now reads force from C1: a joint is force-limited if C1's foot force at PWM 150 is below that foot's share of the weight.
- **Two after-H rules disagreed.** The rule is now stated once, in the abort rules: the table carries the body before the next target.
- **D2 repeats B4 for the net.** With self-lock holding the halls and the IMU dead, the load barely reaches the net's inputs; D2 now says so.
- **The 3 cm catch fails on loaded up-steps.** You accepted the bigger gap. There is now a stop-and-ask before the first up-step if C1 shows the legs could lift.
- **C1 push validity.** A push counts only if the hip stood still for its last 0.25 s; otherwise C1 repeats the push, at most three times.
- **Spot-check corrections:**
  - settled rows now mean EN 0 with PWM under 20;
  - the 70 % travel gate became "settled within 20 edges of the target";
  - the A3 knee oracle is computed per knee from its own stroke;
  - a self-contradicting sentence in the wrong-way rule was deleted;
  - B5 sends H before the hands-on inclinometer check;
  - D1 checks the lift table's width and lowest height first.
- **Current guard.** The pass-3 safety auditor's scope finding said it cannot act before the firmware's stall trip, so current is now logged only (your choice).

## Gate check

About 30 gates, stops and triggers were checked. These changed:
- A2's residual gate;
- B5's tracking and settled-row gates;
- D1's gate;
- D2's reading;
- D3's per-step gate, its knee-step stop and its up-step stop;
- D4's reading rule;
- the tracking trigger, now the wrong-way trigger;
- the floor residual trigger, now either sign;
- the pre-stall rule's scope;
- the current guard, now log-only.

Still set provisionally on the robot:
- the 150 ms telemetry-age trigger and B3's pass mark, which are inside the measured laptop jitter;
- the 100 ms loop-stall trigger;
- the wrong-way and leg-spread thresholds, which come from B2 and B5.

## Premises and probes

- **P1: the fine-tune holds still.** model_1500's residual is 0.02-0.03 at a synthesised neutral, with inputs pinned to their training values. The smoke capture is a golden for the net path only.
- **P2: statics.** The hip rod needs 792-849 N at the net's neutral on six feet, vertical load only. A tripod in the net's posture needs 2.4-2.8 kN. Sideways foot forces add 6.6 N on the hip rod and 9.6 N on the knee rod per newton.
- **P3: posture to counts.** Hips go 534.5 → 396.9 counts over 0.9134 → 0.80 m, and knees 389.5 → 306.5. One deadband step is about 41 hip counts or 29 knee counts.
- **P4: code drift.** The runner must import the stand code from robot-stand-network-retrain. origin/main silently falls back to 1.064 m. H19 has the same input contract as model_1500.
- **P5: joint current.** It is a real signal: 0 with the drive off, 8-17 counts while driving. But it depends on the joint and on PWM, and it rises only with the speed collapse. It is not a usable guard.
- **P6: lift-table geometry.** At 34 in, the feet clear the floor at Neutral by about 5 in. The table must be no more than about 28 in across the legs and must go down to about 23 in.
- **Self-lock at full weight** rests on your passive stand. Moving joints under full load is untested; C1's loaded T step and D3's stops cover that.

## Left for implementation

These were not edited into the plan. They are checks for the A1-A3 card job and the operator sheet.

1. **Environment.** sh_core needs `KRABBY_PLANT=A15+B_hw1124`, `KRABBY_LEG_GEOMETRY=hw_2026_11_24` and `KRABBY_HIP_ACTUATOR=yh8_500` (or `crab_hex_phases.activate_phase`). Base the runner on robot-stand-network-retrain, never origin/main.
2. **Files on the laptop.** sh_core finds its files by path. The laptop needs:
   - `experiments/2026-10-13_stand_height/{scripts, facts_hw1124.json}`;
   - `2026-10-11_stand_network/scripts/sn_common.py`;
   - `mdp/crab_hex_omni_restance.py`;
   - `crab_hex_dimensions.py`.

   Check that the paths work on Windows.
3. **Golden tolerance.** Use about 1e-4 on cams and 1e-5 on hips and knees, plus an exact match of which outputs the deadband zeroes. The golden covers only the 570 stand rows and model_100. Unit-test what it cannot see: the history ring buffer, the 5-step height refresh, the limiter and restore.
4. **Limiter rate.** The limiter's dt must equal the runner's real net period. Otherwise the 0.08 m/s ramp, and the stall PWMs D4 reads, change.
5. **Timing triggers.** Set the loop-stall trigger relative to the loop period. Set the telemetry-age trigger and B3's pass mark from B3's measured gaps, with margin: the 2026-11-24 traces show p99 218 ms and a maximum of 391 ms. Parse follower lines as `LEFT ;` (with the space) and `RIGHT;`.
6. **A3 rehearsal.** Inject the tilt trigger at the parser. Rehearse C1's timed jog: each PWM level, the 0.5 s timer, then H.
7. **One COM6 session.** Shadow, run, D1-D3 and every abort all happen in one runner process. An abort sends H and keeps the runner connected, because a restart resets FRONT and needs a re-home at 34 in.
8. **C1's loaded T step** goes out as a raw step, past the bridge's per-step limit. A C1 pass does not guarantee a loaded down-step, because the floor carries about 260 N per foot.
9. **Ask about knee steps early.** Ask about the reliable knee step at B2-B3, decision D4's trigger point, before spending time on D1-D2.
10. **B2 and B5 stalls.** B2's 60-120-edge steps run at PWM 60-120, where unloaded stalls are recorded, so expect home-losing trips. B5's ramp can also stall a knee that needs PWM 80 or more.
11. **IMU.** It is likely dead: all 31 traces show `LSM6DSO not detected`. If it is alive, check that it reads about 0 on the level table and check its axes with gravity. With it dead, the floor has no tilt trigger and the operator watches tilt.
12. **Joint velocities.** Telemetry has none. Fill the current frame and the history the same way, zeros or finite differences, and add that choice to A2's sweep.
13. **Boot/ROLE trigger.** Arm it only after the connect-time FRONT reset and C SEEK.
14. **Laptop copies.** Check model_1500.pt's sha256 (57d8e8bb…) on the laptop. Compare firmware identity by git blob id, not by sha1 of the CRLF tree.
15. **Table envelope.** Say whether 560 is a command clamp or an abort; a +0.25 hip residual at neutral routes to 575. Add an H when a measured position leaves the envelope. D6 has no knee envelope.
16. **Re-home after a stall.** Curl only refuses a knee step while that leg's hip sits past 560. D6 allows hips up to 594, so the runner's jog or the operator sheet needs a jog back first.
17. **Hold mode** re-sends its targets every period. T lines carry no checksum.
18. **Follower reset.** Its EN/PWM pins sit in reset state for up to 3 s. Watch for a twitch.
19. **Rod speed.** The stand nets never saw rod-speed randomisation, and the real rods run at 0.58 of the sim's speed unloaded.
20. **Wrong-way and leg-spread thresholds.** Both are provisional until B2 and B5. The leg-spread trigger bounds divergence, not load, and may stop a healthy loaded step; that fails safe.
21. **D3's loaded part.** Only the first 3 cm of each down-step and the up-steps carry load. D4 should read loaded behaviour from those windows only.
22. **D1's sag gate.** Consider also requiring EN 0 on every joint. A joint resting 8-19 edges off could still be driving.
23. **The 3 cm gap.** Set it by eye on the real belly: the bare toe stands about 2.3 cm lower than the sim's pad heights.
24. **C1's range.** The body starts to tip at about 30 kg on the scale on a 20.5-in table. That is just above the 26.5 kg per-foot share that D3's up-step check reads.

## Size

The plan stays at 14 steps. The watch count grew from 2,565 words in the version you reviewed to 4,013 (+56 %):
- about 1,250 words are blocking fixes;
- about 200 are your changes.

Measured from the version after your last answers, it grew 7 %. No size flag tripped.

## Routing and cost

- **Pass 1:** 2 haiku·medium inventories, 4 sonnet·high probes, 1 opus·medium spot-check, 1 opus·xhigh auditor and 1 fable·high auditor (about 1.9 M subagent tokens).
- **Pass 2:** 2 sonnet·high probes, 1 opus·medium spot-check and the same two auditors (about 1.0 M tokens).
- **Pass 3:** 1 opus·medium spot-check and the two auditors (about 0.6 M tokens).
- Classification and fixes were done in the main session. Effort was set on each call.

The evidence files (fact digest, probe outputs and diffs) are in the build host's session scratchpad and are not durable.
