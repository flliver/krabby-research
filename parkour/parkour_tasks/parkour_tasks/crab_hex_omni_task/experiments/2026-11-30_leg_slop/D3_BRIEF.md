# Leg slop: decision D3 (PLAN step 6)

Steps 1-5 are done on branch `robot-stand-network-retrain-leg-slop` (local commits only). The H19 stand net (SH) and
the scripted R_h were run zero-shot under slop, with the robot runner's own inputs (D4) and rod-side joint readings.
Numbers come from `results/step5_read.md` and the CHARTER's step 5 entry.

## What the sweep shows

1. **On the robot's inputs the stand net does nothing.** On rigid legs its output never leaves the 0.25 deadband
   (0 % of stand steps, against 15 % with sim inputs). The posture map q(h) alone stands and holds the robot: table
   400 / 400, rows 100 % within 2 cm, the same as the bake.
2. **Slop moves the standing height, not the ability to stand.** From a 0.635 m table (400 envs per cell, "stood"
   requires |h - h_cmd| <= 4 cm):

   | Cell | Stood | Falls | End height vs command |
   |---|---|---|---|
   | Rigid (SH / R_h) | 400 / 400 | 0 / 0 | -0.2 / -0.4 cm |
   | Centre slop (SH / R_h) | 64 / 71 | 1 / 0 | -5.5..-9.3 / -5.8..-9.5 cm |
   | Full range (SH / R_h) | 81 / 88 | **98 / 35** | -6..-8 / -6..-7 cm |
   | Soft springs only | 0 | 0 | -13 cm |
   | Stiff springs only | 16 | 0 | -6..-8 cm |
   | Hidden offsets at max (toe drop 4-5.5 in) | 0 | 0 | +11 cm |
   | Slowest actuators / yaw backlash max | 400 / 400 | 0 / 0 | -1.2 / -0.3 cm |

3. **The height error is not one number.** It spans -13 to +12 cm across draws, grows with height (at 1.28 m the
   centre draw puts every knee on its stop), and depends on the path: table starts sit 4-6 cm lower than stands
   walked into with the same springs.
4. **Nothing the stand net sees on the robot carries the height.** The scan is the commanded height minus 0.3 and the
   IMU is zeroed; a live IMU changed nothing. Retraining cannot teach it to correct the height. It might cut its extra
   falls at the full range (98 against R_h's 35 of 400).
5. **Outside this plan:** the H19 walker falls in 65-95 % of episodes with soft legs, while walking, before any stand.
   It is fine with stiff legs, offsets, actuators, yaw or light mass alone.

## Options

- **A. No training, no posture-map shift (recommended).** Run the robot stand test on the posture map as it is, and
  treat the standing height as uncalibrated: expect up to about +-10 cm from the command, depending on that day's
  slop. Command heights with margin; the table clearance rule matters more than the 4 cm gate.
- **B. Posture-map calibration (CPU, an hour).** Shift q(h) by the centre cell's mean offset. That offset is a sim
  guess (-6..-9 cm from tables, +2 cm walking in) of a spread wider than the gate, which is what you said not to rely
  on. A tape-measured robot height at 2-3 commands would be a better basis.
- **C. Fine-tune SH under slop + D4** (~4-6 GPU-h, plus ~2 GPU-h of rows). It cannot fix the height. The bar I would
  set before training:
  - full-range table falls <= R_h's 35 / 400, and stood >= 88 / 400;
  - centre table stood >= 64 / 400;
  - rigid rows unchanged (0 falls, 100 % within 2 cm) and rigid tables 400 / 400.
- **D. Run R_h instead of the stand net on the robot.** In the three cells where both ran (rigid, centre, full) it matched SH on height and stood counts, and fell less at
  the full range. It is a
  runner choice, so the laptop would need to know.

Q2 (whether a posture-map shift counts as the refit you ruled out) only matters for B.

## Decision (Nick, 2026-12-02)

**A: no training, no posture-map shift.** The CHARTER's step 6 entry records it, with the IMU question Nick
asked before deciding.
