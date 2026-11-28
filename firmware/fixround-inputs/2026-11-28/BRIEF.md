# fw3 fix round: brief and inputs (2026-11-28)

**Base:** `feat/hall-calibration-end-detection` at the commit that adds this folder. It is fw2's 0b2ccfe4, plus the laptop's Calibrate-dialog fit fix, plus these inputs.

**Job branch:** `feat/hall-calibration-end-detection-fw3`.

Everything here was measured or produced on the robot laptop on 2026-11-28, with Nick at the robot. The robot runs hallcal-1125 (Rev 3) on all three boards, and all six legs are calibrated (CAL ROBOT DONE at PWM 150). See `calibration-summary.md`.

## Hard rules

- Never flash and never open a serial port. The robot stays on the laptop.
- Keep `firmware/arduino/arduino.ino` (blob e7a9ad3c) and `firmware/arduino/src/telemetry.cpp` (blob d934e3e7) byte-identical.
- Merging into `feat/hall-calibration-end-detection`, and any push, needs Nick's OK.

## 1. Must do

1. **Leg-selectable calibration** (owner request).
   - `C [LEGS] [SEEK|SWEEP] [pwm]` on the leader. LEGS is a comma list of FL, FR, RL, ML, RR, MR; the default is all.
   - The leader runs only the boards that have a selected leg, in the usual order. Each board runs only its selected legs.
   - **Unselected legs never move**: no presses, nudges or returns.
   - Each board saves only its selected legs' records and keeps the other legs' saved records untouched (EEPROM merge).
   - The DONE line names what was calibrated.
   - Host side: six leg checkboxes in the GUI Calibrate dialog (default all, reset on every open), the keyboard menu's equivalent, `krabby_mcu.build_calibrate_command`, and SETUP.md / GLOSSARY.md.
   - Tests:
     - native: the parser; robot sequencing with masks; EEPROM merge; a skipped leg never driven; HipOut and every interlock still applied;
     - Python: the dialog and the command.
2. **Firmware host-silence watchdog**, from the stand-test safety review C1 (`stand-design/`).
   - Stop every motor (PWM 0, EN low) when no command or heartbeat has arrived for N ms while any joint is under J or T. Propose N, about 300-500 ms.
   - Add a keep-alive command for the GUI and host drivers.
   - Followers stop when their leader link goes silent.
   - Firmware-run calibration needs its own explicit policy.
   - Document the latency.
   - Without this, a frozen or crashed host, a pulled USB, or a FRONT reset while a follower joint moves leaves that joint driving to its last target. Under a loaded foot that is 700-1200 N on a 500 N rod.
3. **Per-leg knee travel.**
   - Today's home→switch travels: FL 777, FR 790, RL 797, ML 792, RR 810-812, MR 807. Before its fix MR read 834-837.
   - The window is FL-based: quiet 765-801, FAIL outside 745-825. RR and MR sit in the WARN band on every run.
   - **Premise (i) measured on MR:** its knee at its uncurl switch is 132.5° interior, against FL's 132.75°, so the switch frame holds on a second leg.
   - Give the owner both options with a safety analysis, using the geometry review's cleared park window of 224-304 home-frame counts:
     - (a) per-leg nominal S stored from a verified run, with the window centred per leg;
     - (b) a wider quiet band, keeping FAIL at 825 or raising it with per-leg evidence.
4. **Switch-chatter tolerance.**
   - After a knee uncurl reaches its switch (current drops to 6), one sample can spike to 13-15 with a 1-count tick. This is the actuator's limit switch bouncing.
   - The END then reads `by=stuck cur=60/1xx`, and the pass FAILs "stuck mid-stroke" although the knee is at its switch. It happened twice in 7 right-side switch ends today:
     - session3 RRKL at 15:19:32-42 (810→811 tick);
     - session3 MRKL at 15:24:43-52 (837→838 tick).
   - Accept the switch end when at most 1-2 samples spike and at most 2 counts of tick follow the drop, before Stuck can fire. Add both traces as goldens, and keep every V1/R1 stall golden Stuck.
5. **The laptop's fw2 review follow-ups**, from `review/laptop-fw2-review.json`: 6 dimensions, each with a Fable verifier. Every finding was confirmed; HOST-1 is the only critical.
   - **F1 (medium):** a crawling switch-end drive (hip curl back, obstacle retract) is never Stuck and is driven to the 120 s timeout. Add a hot-and-slow rule.
   - **F2 (medium):** a travel WARN runs straight into the sweep about 4 s later. Pause for confirmation, or FAIL before the park on first runs; owner decision.
   - **F3:** park overshoot. Aim the stop short.
   - **F4:** band test on the loop that reaches 840, and in finishSweep.
   - **F5:** retract on a sweep timeout.
   - **F6:** drop the kept home when NotRetracted ends at a switch.
   - **F7 / HOST-1 (critical) / X4:** Neutral and T after Hold All or a FAIL with a hip out.
     - Firmware: refuse knee T and Neutral while that leg's hip is known to be past 560.
     - GUI: refuse Neutral after a FAIL or Hold All until every hip is home.
   - **F8:** put the pin revision in VER.
   - **F9:** the "left out" WARN text.
   - **HOST-2:** the GUI shows only the latest CAL line. Add a scrolling CAL log or a WARN list.
   - HOST-3, HOST-5, HOST-6 and HOST-7.
   - **ED-1:** stall goldens with the firmware's own ramp.
   - **FC-2:** follower arrival data now exists in today's traces.
   - The verifiers' misses:
     - SETUP's full-stroke jog bullet;
     - a follower left on an old build passing the gate;
     - the `readStringUntil` 1 s loop block;
     - the FRHL return hard spot. In practice all six hips returned from 840-856 by=switch at PWM 128 and 150 today.
6. **The FL final-curl margin.** Since the mount change, FL's final curl from the park ends 19-28 short against the 30-count limit, and it FAILed once at 50 against a stale kept home. Give data and options: a knee-specific tolerance, or the Stop rule's threshold.
7. **Keep the Calibrate-dialog fit fix** (the commit before this folder): the explanation in a 14-line scrolling box, plus 2 tests.

## 2. Owner decisions (Nick)

- the per-leg travel approach (3a or 3b);
- F2's behaviour;
- the watchdog timeout and its calibration policy;
- X1: a stand envelope for hip T, which the stand test needs.

## 3. Gates

- Docker `all` on the laptop after the sync: native, coverage at least 90/88, and py including the tkinter GUI tests.
- AVR build-only for Rev 3 (and Rev 2), with free RAM at or above 3000 B compile-time.
- An independent review with a robot-readiness verdict.
- A hex tagged `hallcal-<MMDD>` of the build day, with a byte-identical rebuild on the desktop. A Windows-laptop rebuild differs only in `main`'s register allocation, which the laptop review verified; see `review/`.

## 4. Inputs in this folder

- `calibration-summary.md`: all 12 runs, the final per-leg table, the MR measurement and the observations.
- `traces/gui-1125-session2.log.gz` and `traces/gui-1125-session3.log.gz`: the full GUI logs, with every serial line from all three boards and every command. The format is in the summary.
- `review/laptop-fw2-review.json` (the workflow result with every finding and verdict), `review/sequence-review.txt` and `review/review-context.md`.
- `stand-design/`:
  - `PLAN.md`, the first table-assisted stand test plan;
  - `STAND-CONTEXT.md`;
  - `stand-design-result.json`, with both geometry/statics analyses, the control analysis and the safety review. Its verdict is SAFE-WITH-CHANGES: the powered load stages need the watchdog, item 2.
- `watch_gui_log.py` and `cal_alert.py`: the laptop's read-only log followers, as used today.
