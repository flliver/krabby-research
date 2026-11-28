# Krabby first stand test: shared design context

SCRATCH = C:/Users/nickm/AppData/Local/Temp/claude/78c86551260afdf9/720ce176-f876-4a62-9959-4e2b88a4d5da/scratchpad
REPO    = C:/Users/nickm/krabby/krabby-research  (checked out at 0b2ccfe4, firmware hallcal-1125 on all three boards)
STAND   = C:/Users/nickm/krabby/krabby-research-robot-stand  (branch robot-stand @ 5fb6439b; docs/leg-geometry-measurements-2026-11-24.md)

## Goal

Design the robot's FIRST standing test. The owner will set it up this way:

- The same SOLID table: 20.5 in wide across the leg rows, 34 in tall, and longer than the robot front to back.
- The table stands on the owner's DRIVEWAY outdoors. The surface is concrete or asphalt. The slope is unknown, and a driveway usually slopes for drainage.
- The robot rests centred on its belly on the table, with about 13.75 in of body overhang on each leg side. The six legs hang beside the table.

The idea is a **table-assisted stand**:
1. All six feet reach down to the driveway.
2. The legs take up the weight step by step.
3. At most, the belly lifts a little (0.5-2 in) off the table.
4. If a leg stalls, slips or loses power, the robot settles back onto the table. The table is the safety support.

The robot weighs about 194 lb (88 kg). That was the measured-plant mass used by the desktop's stand1 job.

## Known statics (desktop stand1 job, measured-leg plant)

- **Hip rod force with six feet loaded, by body height:** 493 N at 0.60 m, 557 N at 0.70 m, 639 N at 0.913 m, 692 N at 1.35 m. The hip actuators are rated 500 N.
- **Tripod:** 1.55-2.0 kN per hip rod.
- **Conclusion:** the hips are at or over their rating for any six-foot stance at table height. Measure how "body height" was defined (pivot height? belly height?) if you can infer it from STAND or REPO files.

## Leg geometry (FL, measured 2026-11-24; the other five legs are assumed the same)

- **Pivot:** the femur pivot is 3.0 in outboard of the side wall and about 2.65 in above the belly. On the table the hip pivot measured 36.5 in above the floor.
- **Links:** the femur is 23.0 in pivot to pivot. The tibia is 32.5 in (STAND docs); see the docs and the model for the toe point.
- **Hip actuator:** label stroke 203.2 mm, switch to switch over 1069 counts (5.26 counts/mm).
  - The rod eye is pinned 4.75 in from the femur pivot. The effective lever measured about 6.1 in: an unresolved conflict about the true hinge axis.
  - Hip plate: the A-P line runs 5.5° off vertical, with A inboard.
- **FL femur elevation by hip count:** +40.6° at 0, +8 at 478, -3.5 at 612, -30.5 at 846, -65 at 1069. The hip turns about 106° switch to switch.
- **Knee:** femur-mounted (uncoupled from the hip). Its uncurl switch is about 785 counts from the curl stop.
  - Knee interior angle by counts out: about 19° at 0; 40-44 at 157; 65.6-69.25 at 296; 100.25 at 508; 111.25 at 608; 123.25 at 706; 132.75 at 785.
- **Yaw:**
  - Each yaw is a cam/motor with no end switches and no calibration. Today's procedure never moves yaws, so each leg's plan-view angle is wherever it was stored.
  - FL measured: +13.2° forward of perpendicular at its start position; back extreme -10.6°; front extreme about +41-44°.
- **Model:** REPO/firmware/fixround-inputs/2026-11-24/schedule/leg_model_v3.py is the current fitted FL leg model, with geom3_inputs.md, k1_knee_angles.md, envelope.json, schedule_result.json and verify.json in the same folder.
  - It was built for the table-safe calibration. It treats the floor as an obstacle with a 3-in allowance.
  - For this test the floor contact is intended.
- **Model vs robot:** at hip 866 / knee 264 on the table, the real toe was about 2.8 in further inboard and about 1 in lower than the model, measured 5 in from the table side and 8 in above the floor.

## Actuators and control (firmware hallcal-1125)

- **Actuators:** hips and knees use the same small linear actuator with hall encoders, so assume the same 500 N rating for the knee unless a file says otherwise.
  - Whether it self-locks (holds a load at PWM 0) is unknown. Most lead-screw actuators do.
  - The yaw motor mount flexed at PWM 128 in an earlier test and was fixed by the owner.
- **Speeds at PWM 200:** knee about 177-180 counts/s; hip about 146 extending and 134 retracting (about 73-76 at PWM 128).
- **Commands, sent as ASCII lines over FRONT's USB at 250000 baud; the leader relays to LEFT/RIGHT:**
  - `J<joint> <pwm>` jogs. It persists until the next J or H for that joint, so a killed host leaves the motor running.
  - `H` stops every joint.
  - `T <joint> <fraction>` sends a position target over the calibrated range. It runs at up to PWM 150 under P control, and its stall guards latch.
  - Neutral = T 0.5 on all 12 hips and knees.
  - Calibration saves a hip range of [0, 1069], so T reaches 8..1059. Knee limits are [-S, 0] in the firmware frame (S about 785).
  - Read the firmware for the exact T semantics: firmware/arduino/actuator_manager.h, firmware/arduino/src/actuator/*.h and firmware/arduino/arduino.ino.
- **Telemetry:** about 20 Hz per board. Each joint's segment is `name pos pot current enL enR pwmL pwmR hallEdges state`.
  - current = an integer avgIS in raw units. hallEdges = the count. pwm = pwmR - pwmL.
  - Opening the USB port can reset FRONT and lose its homes. After every power-up the joints must be homed with Curl only.
- **Current as a load proxy (uncalibrated):**
  - running at no load: about 10-17;
  - at a limit switch (motor cut): 6-11;
  - stall at the knee's leg stop at PWM 128: about 17-22;
  - FRHL fighting a force shortfall at PWM 128: 26-29.
  - No current-versus-force calibration exists.
- **Host tool patterns** in SCRATCH: clearance_sweep.py (a guarded FL hip/knee/yaw driver with stop verification and a command-file interface), yaw_manual.py (a Tk tool with a supervisor thread, a heartbeat that releases jogs, and Hold-All semantics), robot_quicktest.py.
  - REPO/firmware/krabby_mcu.py is the host SDK, and REPO/firmware/gui/app.py the GUI.

## Rules

- This is a design-only task. NEVER open a serial or COM port, and never run anything that can talk to the robot. Don't modify REPO or STAND.
- Put your scratch files under SCRATCH/stand-design/<your-role>/.
- Python 3.11 is on the host (`python` in Git Bash). It's fine for running leg_model_v3.py and your own scripts.
- Be explicit about uncertainty. Mark every number as measured, modelled or assumed.
- Prefer conservative choices. A first test that ends with the robot unloading 30% of its weight safely beats one that risks a fall, a bent mount or a burnt actuator.
