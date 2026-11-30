# fw3 inputs addendum (2026-11-30)

**Base:** `feat/hall-calibration-end-detection` at the commit that adds this folder. It is ab871677 (the 11-28 fw3 brief, `../2026-11-28/BRIEF.md`) plus this folder only.

Everything here was measured on the robot laptop on 2026-11-30, with Nick at the robot. All three boards run hallcal-1125 (Rev 3). Pushing this folder was Nick's OK; starting fw3 is still his decision.

## State

- Step 1 (yaw calibration) finished 11-29.
- Step 1.5 (stand, then move up and down) finished 11-30, in run 8:
  - the robot was lowered onto its legs from the table and stood on them;
  - it held 60 s at PWM 0 with drift 0-2 counts;
  - it did 5 loaded cycles of 1 in up and back. The host lead servo drove them at L 110, cap 130, through the hallcal-1125 T law.
- None of the 11-28 brief's §1 items 1-7 were done on the laptop. Every change since 11-28 is in the host tool, `robot-tools/stand_drive.py`, which is untracked and not in this folder.
- Step 2, standing at the sim default pose (pose A: hip 591, knee 451 from the switch), is being planned.

## Keep as briefed

§1 items 1-7 all still apply.
- **Item 2, the watchdog:** step 3 (the stand network) can't go live without it.
- **Item 3, knee strokes:** the strokes measured today by C were FL 777, ML 792, RL 797, FR 790, MR 807 and RR 812, the same as 11-28. RR and MR are still in the WARN band.

## Changes and new inputs

1. **Watchdog timeout (item 2).** On this laptop the host receives serial data in batches, so its T stream is paced by those batches.
   - Gaps between batches: median 0.156 s, p95 about 0.33 s, max 0.344-0.36 s (runs 2-4, 8). Once, 0.41 s (11-29).
   - Runs 2 and 3 had shorter gaps: medians of 0.047 s and 0.110 s.
   - A 300-500 ms timeout could therefore trip on host pacing alone. Either set N to about 750-1000 ms (ERR STALL is about 1.0 s), or have hosts send the keep-alive from their own thread.
2. **X1 / F7 / HOST-1 envelope (§2).** Step 2's pose A puts the hip at 591 with knee T live, which is past 560.
   - A literal "refuse knee T while the hip is past 560" rule would block step 2, so the stand envelope has to allow it.
   - C's HipOut stays as it is: the host brings every hip back to 535 by T before any C.
3. **PWM ramp under load.**
   - currentPwm steps +5 at most once per loop() pass, and only when 10 ms or more have passed; every H resets it to 0.
   - FRONT's loop is busier, so its ramp is slower: about 15 PWM per telemetry frame in the air, but only 5-10 under the robot's weight. LEFT and RIGHT manage 20-22.5 in the air.
   - Run 7, step 8, cycle 1 "up 1 in" (14:21:18-14:21:33):
     - FLHL, FLKL and FRHL were at PWM 60-100 0.5 s after their T and had moved only 1-7 counts.
     - The host's 0.5-s no-progress check tripped three times: FLHL at 110, then FLKL at 110 and at 130, ending in a FAIL.
   - The host now allows loaded moves 1.0 s to break away. That puts a stuck loaded joint at the firmware's ERR STALL, about T + 1.03 s.
   - Run 8 then passed 5 cycles. Its only trip: FLKL broke away but crawled at L 110 (14:45:29).
   - **Ask:** a ramp paced by time rather than by loop passes, or a faster ramp when the error is large, with ERR STALL kept consistent with it.
4. **Small moves.** Kp 1, deadband 12 and the floor of 20 mean corrections under about 12 counts never happen. The host skips any move within max(coast, 12).
   - After step 8's first cycle in run 8, FLKL (+9), MLKL (+12), RLKL (+12), MRKL (+11), RRHL (+11) and RRKL (+7) stayed off stand zero and never moved again.
   - This is the T retune that step 3's 20 Hz tracking needs anyway.
5. **Relay overflow.** "ERR FWD RIGHT/LEFT: line overflow (>337 B), discarded" aborts C SEEK on the host. It happened:
   - in run 2 at 11:08:06;
   - in run 7, right after a loaded stand, at 14:23:40 (RIGHT) and 14:24:12 (LEFT).

   The retries passed. **Ask:** a bigger FRONT relay buffer or line splitting, or report it without aborting C.
6. **I2C (optional).** On FRONT, the LSM6DSO, the OLED (0x3D) and both INA228 (0x40, 0x41) all fail at boot. That is probably wiring or power. A boot-time I2C scan line would help diagnose it.

## Files (`runs/`, gzipped)

Each run of the host tool writes four files:
- `.log`: every serial RX/TX line with host time in seconds since start;
- `.csv`: one row per host tick, with each joint's count, out, pos, pwm, en, sens, goal, target, L and state, then the yaw counts;
- `.json`: the run record (moves with stop errors, coast and frame gaps; trips; C results; answers; notes);
- `-events.txt`: wall-clock events.

| Run | Files | What it shows |
|---|---|---|
| 1 `094426` | json, events | first T moves; a host range-check bug |
| 2 `110713` | all four | the first relay overflow (11:08:06); 24 clean first T moves |
| 3 `111558` | json, events | air moves; the old stand pose 535/482 |
| 4 `114016` | all four | the raised stand pose 434/528; 5b's 12-joint move (11:56:48, FRHL tripped by host timing) |
| 5 `133534` | json, events | stopped by the host window's watchdog (host-side) |
| 6 `133742` | json, events | stopped by the host window's watchdog (host-side) |
| 7 `140421` | all four | first stand; step 8's loaded breakaway FAIL (14:21:18-33); relay overflows in C (14:23:40, 14:24:12) |
| 8 `143045` | all four | stand plus 5 loaded cycles (14:45:28-14:47:03); the small-move offsets |

Host tool versions (stand_drive.py md5; the `.json` names only the file):

| Runs | md5 | What changed |
|---|---|---|
| 1 | b056ee93 | the first version on the robot |
| 2-3 | 640b2f18 | the range-check fix |
| 4 | 53be3449 | raised stand pose 434/528 |
| 5-6 | 80c2e65f | step-5 form and clamp; no-progress clock taken after the poll |
| 7 | 3b280390 | the window watchdog relaxed to 2 s |
| 8 | 8ce23e69 | 1.0-s loaded breakaway window |
