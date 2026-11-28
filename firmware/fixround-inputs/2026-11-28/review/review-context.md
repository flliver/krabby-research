# fw2 laptop review: shared context

SCRATCH = C:\Users\nickm\AppData\Local\Temp\claude\78c86551260afdf9\720ce176-f876-4a62-9959-4e2b88a4d5da\scratchpad
REPO    = C:\Users\nickm\krabby\krabby-research  (Git Bash path /c/Users/nickm/krabby/krabby-research)

## What is under review

- REPO is checked out at 0b2ccfe4, branch feat/hall-calibration-end-detection. It is a plain fast-forward of 26 commits from 7445ad78, which was the fix round's base and its input commit. `git log 7445ad78..0b2ccfe4` lists them; `git diff 7445ad78 0b2ccfe4` is the change under review.
- The firmware hexes in firmware/fixround-outputs/hallcal-1125/ were built from 6cb51640. MANIFEST.md there gives the build. firmware/arduino is unchanged from 6cb51640 to 0b2ccfe4.
- The brief the fix round worked to: firmware/fixround-inputs/2026-11-24/BRIEF.md. It holds the must-fix list (V1/R1, R3, R2, V3 and the lows), the table-safe sequence change, the owner decisions F3/F4/F5 and the gates. Read it first.
- Earlier review findings: firmware/fixround-inputs/2026-11-24/findings/*.json. The geometry/schedule inputs: firmware/fixround-inputs/2026-11-24/schedule/. Replay tools: firmware/fixround-inputs/2026-11-24/tools/.
- The robot procedure: firmware/SETUP.md (changed) and docs/GLOSSARY.md.

Main firmware files (firmware/arduino/src/actuator/):
- leg_calibration.h (the per-leg SEEK/SWEEP state machine, about 1000 lines changed);
- calibration_end_detector.h;
- calibration_constants.h;
- actuator_constants.h;
- robot_calibration.h (leader/follower robot run);
- calibration_command_dispatch.h.
Also firmware/arduino/actuator_manager.h.

Host side: firmware/gui/app.py, firmware/__main__.py (keyboard menu), firmware/krabby_mcu.py. Tests: tests/native/firmware/arduino/... and tests/unit/firmware/....

## What the desktop's DONE report says the firmware now does (claims to check, not facts)

- **Switch ends:** a switch end needs the switch-open signature. A stall is Stuck, never a home. A press with no edge is never accepted alone. Proven homes are kept through fail().
- **SEEK** (Curl only) runs knee, hip, knee. The hip's extend end is a switch. The V3 timing is fixed. The hip nudge is capped at 128 and stops blind after 1 s.
- **Table-safe SWEEP,** per hall leg:
  1. knee curl;
  2. hip curl (home);
  3. knee curl;
  4. knee uncurl to its switch, then a KNEE line and the travel check;
  5. knee park at switch + 521 (264 out on FL's 785), band switch + 505..541;
  6. hip sweep by count to 840, with the knee band watched every loop;
  7. hip curl back, re-homing within 10 of 0;
  8. knee curl.
  An early sweep end, or the knee leaving its band, retracts the hip to its curl switch and FAILs with no retry.
- **Hip range:** the hip saves [0, 1069] (derived, not switch-verified), so T reaches 8..1059.
- **HipOut:** a knee never moves while its hip is known to be past 560.
- **Extend switch:** never sought on a solid stand. The hollow-stand sweep is a build flag only.
- **Knee travel window,** S = home to switch:
  - silent 765-801;
  - WARN 745-764 or 802-825 (prints and continues: the park is right in the switch frame, but T and Neutral on that knee are off by 785-S);
  - FAIL below 745 or above 825, before the park.
- **F3/F4/F5:** knee nudge cap 128; CAL_PWM_MIN 110; the RAM floor applies to the compile-time figure.
- **New lines:**
  - `KNEE <j> home= sw= travel= park= pwm=`;
  - `PARK ... fromSwitch= target=`;
  - `KNEE <j> sweep fromSwitch=min..max`;
  - knee-curl Still/Stuck END lines gain `cur=/floor=`, plus `open=1` at switch-open;
  - `WARN <knee> home moved <n> edges deeper after its park`.
- **Neutral:** the GUI button and menu key 0 are refused during a calibration run.
- **Old records:** [0,700] hip records are rejected at boot, so every board needs a full C after flashing.
- **Rev 2 hex:** keeps the old SWEEP order (pots only), which is not table-safe. The hall robot gets the Rev 3 hex on all three boards.

Operator caveats in DONE, abridged:
1. Flash Rev 3 on all three boards and check V on each.
2. Run a full C at PWM 128 on every board. Before C, jog every hip to its curl end (inside 0-560) and curl every knee. After any reset or port reopen with a hip out, jog that hip home first: a fresh boot can't know it's out (F2).
3. Watch FL first, then each leg's first sweep. The other legs use FL's numbers.
4. Record all six KNEE travel lines. Treat any travel WARN as stop-and-inspect on the first run.
5. Every hip HOME should follow by=switch or open=. Sweeps should stop at about 840-849 and come back to 0 ± 10. Read the floor= and open= margins: the follower boards' currents are untraced.
6. After Hold All or a FAIL, press no Neutral and send no T until every left-out joint is jogged to its curl end. There is no hip/knee interlock outside calibration. Keep hip T at or below 560 on the stand. Neutral sends the hips to 534.
7. After "lost counts", "not back at its curl switch" or "left out", don't rerun until the hip is seen on its curl switch. After an abort with a hip beyond 560, the rerun refuses with HipOut.
8. Extend-switch knee: if a knee's curl ends on its actuator's extend switch, the result depends on how it got there.
   - A short press already on the switch ends Still, open=1, and is homed.
   - A long curl ends Stuck and FAILs.
   - In SWEEP, the final knee curl from the park FAILs, so nothing is saved.
9. A travel FAIL leaves the knee at its uncurl switch with the hip at 0.

Nick's open decisions:
- X1/F3: hip T reaches 8..1059, and there's no stand envelope.
- X4: no interlock after Hold All or a FAIL. Left as operator rules for the first run.
- F2: procedure after a reset.
- F6: PWM 110-127 is unvalidated.
- (i) The switch-frame premise. Expected: a knee angle of about 61° at the park (hip 0) on a second leg, with ±2° ≈ ±12 counts.
- (ii) Re-anchor the knee T frame to the switch.
- (iii) Curl only has no travel check.
- (iv) The extend-switch knee case.
- (v) The Isaac e2e test.

## Robot hardware facts (measured on the robot; not all in the repo)

- **Boards:** three Arduino Mega 2560 clones, all PIN_REV 3.
  - FRONT is the USB leader and drives legs FL and FR. Joints: FLHY/FLHL/FLKL and FRHY/FRHL/FRKL.
  - LEFT drives RL and ML; RIGHT drives RR and MR. Both are UART followers.
  - Joint suffixes: HY = yaw (no end switches), HL = hip, KL = knee.
  - Opening the USB port resets FRONT, and its counts with it. The followers keep running.
- **Actuators:** hips and knees use the same small linear actuator with quadrature hall encoders, at 5.26-5.33 counts/mm.
  - Firmware convention: +PWM extends a rod, -PWM retracts it.
  - The hip curls by retracting (-PWM); the knee curls by extending (+PWM).
- **Hip ends:** both ends are actuator limit switches. Curl end = count 0; extend end at 1069 counts, switch to switch (3/3).
  - At a switch the count stops dead and the current drops from the running level to a joint-specific switch-open level.
  - Running levels: FL 10-16, FR 15-17. Switch-open levels: FL 7-8, FRHL 11.
  - FRHL pulling back from 1070 at PWM 128, with the knee 175 out, stalled at 878 with RISING current (26-29). Hip returns may need PWM 150.
- **Knee ends:**
  - Uncurl end (rod retracted): a limit switch. The current drops to about 7 on FL. The switch count repeats within 0-1 in a boot.
  - Curl end: the leg's own mechanical stop, about 4 mm (about 21 counts) before the actuator's full extension. There the current RISES (FL +30%; FR +11% at PWM 80, +60% at 120, +80% at 150) and the speed collapses over about 0.5 s. Harder pushes end deeper, by up to about 20-24 counts.
  - Switch-ended travel from the curl stop: FL 775-789, FR 788-789.
  - At PWM 80 a full uncurl stalled just short of the switch (count 779) with current 10-12 and no drop.
- **PWM:** 80 stalls mid-stroke with no current signature on the 2026-11-24 supply; 128 reaches every end.
- **Speeds at PWM 200:** knee about 177-180 counts/s; hip about 146 extending and 134 retracting (about 73-76 at PWM 128).
- **Telemetry:** each joint's segment is `name pos pot current enL enR pwmL pwmR hallEdges state`.
  - current = field 4, an integer avgIS in raw units. hallEdges = field 9 = the hall count. pwm = pwmR - pwmL.
  - Log lines look like `<t> RX FRONT; seg;seg;...`, `<t> RX LEFT ; ...`, `<t> RX RIGHT; ...` and `<t> TX <cmd>`.
  - `J<joint> <pwm>` jogs at that PWM until the next J or H.
  - FRONT reports at about 20 Hz. The follower lines are forwarded by FRONT at a lower, bursty rate, with gaps up to about 0.4 s. The firmware samples its own current faster than the telemetry shows.
- **Test stand:** a SOLID table 20.5 in wide (across the leg rows) and 34 in tall, longer than the robot.
  - The robot sits centred on its belly, with about 13.75 in of body overhang on each side. The legs hang beside the table.
  - The femur pivot is about 3.0 in outboard of the side wall and about 2.65 in above the belly.
  - The hip extend switch is unreachable on a solid table at any knee: the toe meets the table, the belly or the floor.
- **Table-safe schedule** (FL model, geom3; files in firmware/fixround-inputs/2026-11-24/schedule/):
  - The knee sits at K = 264 counts out from the curl stop (switch + 521 at 785), band 244-280.
  - The hip goes by count to 840. The model allows 864, but at 866 (knee 264) the toe was measured about 5 in from the table side against about 8 modelled, and 8 in above the floor.
  - Move the knee only with the hip home or below 560.
  - Hollow-table option: knee about 192, band 157-232.
- **FL femur elevation by hip count:** +40.6° at 0, +8 at 478, -3.5 at 612, -30.5 at 846, -65 at 1069.
- **FL knee interior angle by counts out from the curl stop:**
  - about 19° at 0;
  - 40-44 at 157;
  - 65.6 (hip 482) / 69.25 (hip 0) at 296;
  - 100.25 at 508;
  - 111.25 at 608;
  - 123.25 at 706;
  - 132.75 at 785.
  - The knee actuator rides on the femur, so the knee is uncoupled from the hip.

## Laptop-only robot data (full logs, including the LEFT/RIGHT lines), in SCRATCH

- yawmanual-FL-171853.log and yawmanual-FL-172241.log (2026-11-24, about 17:18 and 17:22), with .json summaries.
  - At start-up, the yaw tool's curl checks pressed EVERY hip at PWM 150 in retract, into its curl switch. Each hip had to move less than about 15 counts.
  - They then pressed EVERY knee at PWM 128 in curl, into its mechanical stop, on all six legs.
  - Then FL was re-pressed: hip at 150, knee at 128, each moving less than 10.
  - The joints started at or near their curl ends.
  - These are the ONLY current data that exist for the follower legs (RL, ML on LEFT; RR, MR on RIGHT).
- endcur-111808.log (FL) and endcur-112315.log (FR): full-stroke end-current tests on the FRONT legs.
- clearance-FL-*.log, clearance-FR-115750.log and quicktest-*.log (2026-11-23).
- The trimmed copies in REPO firmware/fixround-inputs/2026-11-24/traces/*.log.gz have the LEFT/RIGHT lines removed.

## Rules for every reviewer

- This is a read-only review.
  - NEVER open a serial/COM port, never flash, and never run anything that can talk to the robot. That includes `python -m firmware.gui`, `python -m firmware` and any script that opens a port.
  - The robot is powered down anyway.
- Do NOT modify anything under REPO: a Docker test run is reading it. Do not run git commands that change it (no checkout, stash, reset or commit). Read-only git commands are fine.
- Put your scratch files under SCRATCH\fw2-review\<your-dimension>\.
- **Harnesses:** to compile or run C++ or Python harnesses you may use the Docker test image. Mount the repo read-only and your scratch dir, and do NOT mount the `krabby-fwtest-work` volume (another run is using it):
  `MSYS_NO_PATHCONV=1 docker run --rm -v "C:/Users/nickm/krabby/krabby-research:/src:ro" -v "C:/Users/nickm/AppData/Local/Temp/claude/78c86551260afdf9/720ce176-f876-4a62-9959-4e2b88a4d5da/scratchpad/fw2-review:/scratch" krabby-fwtest:latest sh '<cmd>'`
  It is python 3.12 with cmake and g++. Build in /tmp or /scratch.
  Host Python (`python` in Git Bash) is python.org 3.11 and may be used for log parsing.
- **Severity:**
  - critical: could drive a joint into the table, the belly or the floor, or damage hardware, on the first supervised run with the procedure followed;
  - high: a wrong home, limit or park, or a false PASS that the operator would not notice;
  - medium: a false FAIL that costs a robot session, or a misleading or wrong operator output or doc;
  - low: cosmetic.
- Every finding needs file:line, a concrete scenario (inputs/state → what goes wrong) and the evidence. Say what you checked and found correct, too.
