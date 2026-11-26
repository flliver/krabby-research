# Stand net on the robot: provisional test plan

**Status:** provisional, 2026-11-26. Nick accepted the D1-D6 defaults the same day. The plan was audited in 3 passes, and Nick stopped the audit after the third; the trail is in AUDIT.md. Nothing has been built, run or committed.

Robot steps run in the laptop session with Nick present. The desktop never commands the robot.

**Goal.** Run the measured-leg stand net from the laptop on the real robot, safely, and learn three things:
- whether the sense → net → command pipeline works on hardware;
- whether the net, run on the robot's own sensors, leaves a passive stand alone on the floor;
- what limits height changes under load: force, the firmware position loop, or rod speed.

**Sources.** Six read-only fact-finding passes, each checked by an independent agent, plus a completeness critic (2026-11-26).
- Firmware facts: `0b2ccfe4`, the hallcal-1125 source.
- Stand-net facts: `robot-stand-network-retrain` @ `67ae0b89`.
- Checkpoints: the main checkout's `parkour/outputs/omni_plan/stand_height_stand1/runs/`.

## What shapes the plan

1. **Nothing in the repo can run this net on the robot.** The Jetson HAL path must not be used, and a new laptop runner is needed (`hal/server/jetson/krabby_mcusdk.py:16-30`, `compute/parkour/model_definition.py:110-131`). That path:
   - turns joint commands into raw PWM jogs, with no stroke limit and no stall guard;
   - orders joints leg-major, while the net is type-major;
   - feeds echoed commands back as joint positions;
   - cannot load the net.
2. **The net is a sim teacher, not a deployable student.**
   - Its 1149-wide input includes 108 ray-cast terrain heights, the true body velocity, the body mass and tile flags. The robot cannot measure these, so they must be synthesised (flat floor, standing still), which is untested.
   - It also needs IMU roll, pitch and angular velocity, all 24 sim joint angles and velocities (including the 6 cams and the 6 passive hip-yaws), the previous applied action, and a height command.
   - Its 6 cam outputs have nowhere to go: T and Neutral never move the yaws.
3. **Force limits motion, not a passive stand.**
   - You have already stood the robot passively on six legs: legs driven into position, table removed. The rods did not back-drive, and the joints flexed slightly.
   - Moving under load is different. At the plant's 159 kg, statics for the net's neutral posture need about 790-850 N per rod on six feet (two models; sideways foot forces add more), against actuators rated about 500 N that have never been bench-measured. A height change under load may therefore stall.
   - The fine-tune was trained without force limits. Its report calls it "a kinematic reference, not something to run on the robot as is" (`…/2026-11-24_stand_retrain/REPORT.md:8-12`).
   - The robot has never been weighed. The 159 kg is the plant model: a 194 lb body plus six 26 lb legs.
4. **The net will mostly hold still.**
   - At a synthesised homed neutral, model_1500's hip and knee residuals are 0.02-0.03 for heights 0.65-1.2 m, a tenth of the 0.25 deadband (desktop probe on CPU, 2026-11-26).
   - That margin needs the synthesised inputs at their training values. Mass 0, cams at +0.3 rad, or per-leg pose errors of sd 0.05 rad (2 % of rows) push a residual past the deadband. A mass of 159 puts it at the edge (0.24), and hip-yaws at +0.3 rad come close (0.19).
   - So a first run is effectively a Neutral hold. Any visible motion comes from height commands, which move a scripted posture map plus small residuals.
5. **The firmware position loop was not built to follow a policy** (`firmware/arduino/actuator_manager.h:428-491`).
   - T is a P loop: 1 PWM per edge of error, capped at 150.
   - The motor is off within about 20 edges of the target, so small errors may never move a joint.
   - A joint driven at PWM 60 or more that moves under 3 edges in 1 s trips ERR STALL. It then loses its home until a robot-wide Curl only.
   - PWM 80-128 has already stalled joints on the table.
   - Hip speed at the cap is 15.5 mm/s unloaded, 0.58 of the sim's.
   - Telemetry is 20 Hz per board, with no timestamps. Streaming 12-joint T above about 20 Hz is unmeasured and probably too much for FRONT.
6. **Safety is procedural.**
   - There is no host-link watchdog: the last T or jog stays in force.
   - Hold All de-energises; it does not hold position. Every settled T joint is also de-energised, so a stand rides on lead-screw self-lock.
   - No physical e-stop is documented.
   - A follower that resets probably comes back deaf to FRONT.
   - Opening COM6 reset FRONT (clearing its homes) in 30 of 31 laptop traces.
   - On 2026-11-24 the FRONT IMU, both battery monitors and the OLED all failed to start.

## Decisions (settled by Nick, 2026-11-26)

- **D1 Net.** Use the measured-leg fine-tune `SH_HW1124_FT_s19/model_1500.pt` (sha256 57d8e8bb…) now. H19's stand net drops in at A2 once it exists: same input contract, same force caveat. H19 started on 2026-11-26 and holds the desktop GPU for about 4 days.
- **D2 Support.** Your hydraulic lift table (up to 34 in) carries the body until the legs stand. On the floor it stays under the belly as the catch, about 3 cm below it. There is no hoist and no crane scale. A passive stand is known to hold (item 3).
- **D3 IMU.** FRONT's IMU if it works after the flash (raw 20 Hz accel and gyro; mount axes not yet checked). Otherwise zeros while the robot is supported, which turns off the net's tilt guard (it blocks leg lifts above 0.1 rad). The ZED on the Jetson is not used.
- **D4 Firmware.** Keep hallcal-1125 frozen unless B2-B3 show the T loop can't follow the runner. In that case, a small round: a host-silence timeout, a breakaway PWM floor for T, and no home loss on a stall in runner mode.
- **D5 Laptop Python.** The runner uses the trainer's own code on CPU torch, which carries the least porting risk. If the laptop has no torch, installing it is a download for you to approve. The alternative is a numpy-only export, checked against torch on the desktop.
- **D6 Floor envelope.** The 560-count hip rule is a table rule. On the floor, use the posture-map range for 0.80-0.91 m (hips about 397-534 counts) plus a 60-count margin, with H as the abort action.

## Plan

### A. Desktop, no robot

One card job in its own worktree. It is CPU-only, so it does not compete with H19 for the GPU.

**A1. Build the laptop runner.** One process that owns COM6 from homing until exit.
- **Sequence:** connect; wait for SENS from all three boards; the operator confirms the feet will clear the floor at Neutral (on the lift table, the belly at least about 32 in up); Curl only (`C SEEK`); the operator confirms again; Neutral; then a mode:
  - `shadow`: the net runs on live telemetry and nothing is sent;
  - `hold`: one fixed target set;
  - `run`: the net's targets.
- **Commands:** T and H, plus C1's timed jog. A B or J line cancels T only on the joints it names. The runner sends H on every exit path, since the SDK's `close()` sends none.
- **Observation:** the 1149 row in the env's own layout, built from:
  - hall positions through the refit-v4 maps (`crab_hex_dimensions.py` `hw_hip_deg` / `hw_knee_interior_deg`, stdlib only). Not the superseded first-fit tables, which are up to 26° off;
  - each knee's stroke, from its `KNEE … travel=` line, and the right-knee sign flip;
  - cams and hip-yaws held at their homed default, exactly 0;
  - D3's IMU, and the synthesised privileged columns at their training values: heights h − 0.3, body velocity 0, a body mass of 88.5 kg (the body alone, not the 159 kg plant) and the tile flags the training rows carry;
  - the previous applied action, fed to the estimator unmasked;
  - a 10-frame history, replicated on the first step;
  - column 15 = (h − 0.9134)/0.4.
- **Net:** the trainer's own `sh_core` (mask, estimator write, 0.25 deadband, posture map, clamps), with `KRABBY_PLANT=A15+B_hw1124` set before import. Without that variable, `sh_core` silently uses the legacy 1.064 m, so the runner refuses to start unless the settled height reads 0.9134 m.
- **Action bridge:**
  - policy columns 6-17 map to FLHL…RRKL, and each rod length to a T value; the cam columns are dropped;
  - a finite check runs before the SDK, whose clamp turns NaN into 1.0 (full extend);
  - the stage envelope applies (on the table: hip ≤ 560 counts), with a per-step change limit and the command rate set by B3.
- **Monitor and recorder:** the abort rules below. The recorder writes raw RX/TX with timestamps, plus a per-step file of the observation, raw net output, routed action, T values and telemetry.
- `opus·high`: keystone, cross-module and safety-critical. Then a `fable·high` review of the code before it leaves the desktop.

**A2. Check the port offline.** CPU only, no Isaac.
- `smoke_capture.pt` holds one step × 1024 envs on this plant, from the smoke checkpoint `model_100.pt`. Run through the runner's net path, it must reproduce its stored actions.
- Then run `model_1500` on neutral rows built by the runner's own observation builder, with the inputs pinned as in A1. Log the raw residual and the cam outputs. Then sweep each synthesised input (heights, velocity, mass, tile flags, IMU zeros) and per-joint pose errors of 20-59 edges, as a report of how far each can move before a residual leaves the deadband.
- **Gate:** the golden matches, and at the pinned values the largest hip or knee residual stays under 0.1 for heights 0.80-0.9134 m (the desktop probe measured 0.02-0.03). Otherwise stop and ask.
- `sonnet·high`: mechanical work against a precise spec; the golden and A3's bridge oracle catch a bad port.

**A3. Rehearse against the firmware.** CPU only.
- Ingredients:
  - the hallcal-1125 sketch built for the host. `libkrabby_host` at 0b2ccfe4 already exists, with cached sources, in worktree `jolly-boyd-84f42f`; copy it, no network needed;
  - the existing three-board PTY host;
  - a new 18-joint kinematic plant.
- Run the runner end to end, kill it mid-move, silence a follower and inject ERR lines.
- **Gate:** every abort rule fires, and every exit the runner survives sends H; a kill or a link loss leaves the last command in force. The action bridge also matches an oracle taken from the trainer's kinematics, not from the runner's code. At 0.9134 and 0.80 m every hip gets T 0.500 and 0.371 (534.5 and 396.9 counts). Every knee keeps the sim's rod length: its T is 1 − (its sim count from the curl stop) / S, using its own recorded stroke S, so about 0.50 and 0.61. A plant set to those counts reads back the posture map in the observation, with the right-knee sign flip. Sim timing is not the robot's (up to 2× real time, no baud limit), so this proves logic, not timing.
- `sonnet·high`: a bounded build on existing bridge calls.

**A4. Hand over.** `you`
- The runner, its tests and a one-page operator sheet go on a job branch, pushed on your yes.
- The laptop pulls them and copies `model_1500.pt`, which lives outside git.

### B. On the table, legs hanging

These steps run in the laptop session with you present.

**B1. Preconditions.** `laptop + you`
- **Firmware:**
  - Rev 3 hallcal-1125 on all three boards, with `V` reporting hallcal-1125 / 6cb51640. That is the hexes' source, and the sketch is identical to 0b2ccfe4.
  - REVIEW fw2 done.
  - A full `C` that ends CAL ROBOT DONE with no "wrong way" line. This is what proves the hall count sign on the 8 joints not yet observed. Record all six `KNEE … travel=` lines.
  - SETUP.md's T acceptance steps passed on all 12 joints.
- **Hardware:**
  - A power cut that kills the motor rail, located and within reach.
  - Supply under the drivers' 28 V maximum. A full 24 V LiFePO4 pair is about 29.2 V.
  - Hip mounts inspected; FL's bolts flex at 115-150 N.
- **Laptop:** sleep and USB power saving off. Record the IMU and battery-monitor status.

**B2. Check each joint.** `laptop + you`
- One joint at a time, T steps of about 60, 120 and 200 edges down from neutral and back, so hips stay at or under 560 on the table.
- Confirm that each named joint moves the named leg the expected way. A swapped follower cable passes every sign check but drives the wrong legs.
- Measure, unloaded: speed, lag, the stop band, where quiet stops and stall trips happen, and each joint's running current at each PWM.

**B3. Time the link.** `laptop + you`
- Stream 12-joint T near neutral at 5, 10 and 20 Hz, for 60 s each.
- Measure per-board telemetry gaps, loop slowdown, `ERR FWD`, and command-to-motion latency.
- **Gate:** no ERR line, and follower gaps under 150 ms. B2 and B3 together set the runner's rate and command scheme. If the frozen loop can't follow, stop and ask (D4).

**B4. Shadow run, 5 min.** `laptop + you`
- The net runs and the joints sit at Neutral; nothing is sent from the net.
- **Gate:** the observed joint angles match neutral, there are no NaNs, the residual stays inside the deadband, and the loop keeps its rate.

**B5. Closed loop, unloaded.** `laptop + you`
- A 2-minute hold at zero height, then three ramps 0.9134 → 0.80 → 0.9134 m. The hips go about 534 → 397 → 534 counts, all under 560. Every knee goes from T 0.50 to about 0.61, toward curl, left and right alike.
- At the first 0.80 m dwell, send H, then check one left and one right knee with the phone inclinometer (interior angle about 79° → 68°). Stop if they differ.
- **Gate**, read on settled rows (after the height command stops, once every joint has shown EN 0 and a PWM under 20 for a few frames): no ERR or SENS change, every hip and knee settled within 20 edges of its target (the firmware's drive-off band), and no hip or knee residual past the deadband in either direction. A settled-tracking failure goes to decision D4's stop-and-ask.
- During the ramps, log the lag, the spread between the six hips, and any residual exits. If any ramp row exits the deadband, stop and ask before D3.
- Feet off the ground is outside the net's training, so this tests the pipeline, not stand quality.

### C. Force, before any ground contact

**C1. Measure rod force and self-lock.** `laptop + you`
- With the robot on the table, the runner sets one leg to the stand posture by T (hip about 534, knee about 390 counts). Its foot rests on your bathroom scale, shimmed to meet the foot there, with two plastic sheets under the foot so the push stays vertical. First press the scale by hand with a load that rises over 2 s, to see whether its display follows live or settles and locks.
- The runner pushes the foot down with a jog of the hip rod: one push per PWM level (80, 100, 128, 150), each about 0.5 s, then H. A jog has no stall guard, stroke stop or timeout, so keep a hand on the power cut and cut it if a push runs past 2 s. The self-locked rod keeps the push on the scale after H: read (or film) the settled value then, with the current from the last frames before H. Use a jog because a T push would trip the stall guard and clear the home.
- Record the scale before the first push. A push counts only if the hip count stood still (under 3 edges) for its last 0.25 s. Otherwise push again at the same level, at most three times, then stop and ask.
- Stop and ask if that leg's hip mount flexes more than in your passive-stand test, or if the body starts to lift off the table.
- Then watch the hip and knee counts for back-drive under that load.
- With the load still on the scale, send that hip a T step toward retract of D3's step size, and record whether it breaks away and at what PWM. If it does not, stop and ask before D.
- Repeat on a second leg.
- This is the first measured rod force (MEAS f1, on hold since 11-24). It gives a table of foot force and current against PWM, for D3's up-step check and for D4. Your passive stand has already shown self-lock at full weight.
- Report each push as a foot force at the stand posture. The desktop converts it to rod force through the linkage (`opus·medium`).

### D. Standing on the floor

**D1. Stand up from the lift table.** `laptop + you`
- First check the lift table. It must be no more than about 28 in across the legs: a wider deck can stop a curling knee, and Curl only would take that as the knee's home. It must also go down to about 23 in for the 0.80 m step.
- The belly rests on the lift table at its full 34 in, where the feet clear the floor at Neutral by about 5 in (a 3 in gap needs the belly at about 32 in or more). The runner homes there (Curl only, then Neutral) in the session that runs the stand.
- Lower the table until the legs carry the body and the table sits about 3 cm under the belly, as in your passive-stand test. The joints hold their Neutral targets, so nothing moves.
- **Gate:** no ERR; every joint within B2's stop band of its target; each hall count within 12 edges of its value just before the table was lowered; and the hip mounts flexing no more than in your passive test.

**D2. Stand under the net.** `laptop + you`
- Five minutes in shadow, then ten in run mode at zero height.
- Self-lock holds the hall counts, so with the IMU reading zeros the load barely reaches the net's inputs, and D2 repeats B4 for the net. What D2 adds is the floor triggers and 15 minutes of passive stand. Only a live IMU would add a load-dependent input, the standing tilt.
- **Gate:** as B4, with the floor triggers armed, and D1's gate still holding at the end.

**D3. Height steps under load.** `laptop + you`
- Step the height command from 0.9134 m down toward 0.80 m and back. Size the steps so each knee's planned travel, not only each hip's, is at least B2's reliable knee step. The whole range gives a knee only about 83 edges; if B2's reliable step is larger, stop and ask (decision D4) before any loaded step.
- The table stays about 3 cm under the belly while the robot stands. On a down-step the belly settles onto it after 3 cm, and the rest of the step runs unloaded; then lower the table until the legs carry the body again.
- An up-step runs fully loaded, and the gap grows to 3 cm plus the rise until the table is raised after it. Before the first up-step, stop and ask if C1's foot force at PWM 128 reaches a foot's share of the weight (about 26 kg on the scale), because then the legs can lift.
- After an up-step that ends without H, raise the table back to about 3 cm under the belly. After any H, follow the abort rules.
- Steps may stall either way, and up-steps likely will: they lift about 159 kg on rods rated about 500 N. A stall on a moving target most likely trips the firmware's guard first, which clears that joint's home. D3 then ends with the table raised and a re-home. Uneven motion puts the body on the legs that lag.
- **Gate per step**, on settled rows as in B5: no ERR or stall trip, every hip and knee settled within 20 edges of its target, and the residuals stay inside the deadband. Before the next step, look at the hip mounts: stop at flex beyond your passive test, and check for a permanent set afterwards.

**D4. Analyse.** `opus·high`
- Compare the logs with the sim: tracking, lag, and current against the predicted rod force.
- A stall on a ramped target trips at a PWM set by the firmware's timer and the ramp, not by the load: about 117 on a hip and 79 on a knee at 0.08 m/s. So read force from C1. A joint is force-limited if C1's foot force at PWM 150 is below that foot's share of the weight (about 260 N at 159 kg on six feet, more on a lagging leg); otherwise the position loop limited it.

## Abort rules

These are the runner's monitor, active in every stage.

**Triggers:**
- any ERR line;
- a SENS code leaving E;
- a NaN position;
- a boot banner or ROLE line;
- LEFT or RIGHT telemetry older than 150 ms;
- the runner loop stalled for more than 100 ms;
- a joint that telemetry shows at PWM 60 or more with under 3 edges of progress over 0.5 s. H keeps homes, while the firmware's own stall trip clears them. But the firmware's 1 s window starts when PWM passes 20, so this rule saves the home only on a step target; on a ramped target the firmware usually trips first (a firmware fix is decision D4);
- a joint moving the wrong way. While its target moves, that is an error larger than the step's planned travel plus B2's stop band. Once the target is still, it is an error that grows past B2's stop band.

On the floor, three more triggers:
- any hip or knee residual past the deadband (|r| ≥ 0.25, either sign), read on the net output before the step is sent;
- leg spread: during a step, any hip more than a set number of edges ahead of the slowest hip, set from B5's unloaded spread;
- tilt over 0.1 rad, if there is an IMU.

Joint current is logged, not used as a trigger: on a ramp it rises too late and too little to act before the firmware's stall trip.

**Action:** send H. H de-energises the actuators; it does not hold position. On the table that is safe. On the floor the rods hold passively, as your passive stand showed, and the lift table under the belly is the catch.

A stall clears that joint's home, and only a robot-wide Curl only restores it. So on the floor, any stall ends the run: raise the table to its full 34 in, so the feet clear the floor at Neutral, then re-home.

After any H on the floor, raise the table until it carries the body before the runner sends another target. Otherwise a joint that has moved 20 edges or more off its old target would drive under load.

A follower whose link is cut cannot hear H. The power cut is the backstop.

After any runner exit with the feet on the ground (a crash, laptop sleep, a USB drop), raise the table to its full 34 in before restarting: a restart curls every leg and then drives Neutral.

Send H before hands go near a leg: a joint holding a T target drives back once it is pushed 20 edges off.

## Out of scope

- **Lifting the body with the legs** beyond what D3 shows. The net is force-free and the statics exceed the actuators' push. This needs a force-aware net or stronger rods.
- **The numbers a force-aware stand net needs:** a follow-up once D4 is done.
- **Walking**, and the Jetson HAL path.
- **The decided watchdog and sit-down (fault-injection 9.3-9.4).** The 2026-11-18 record ties hardware prerequisites to walking. Only 9.5 says so explicitly, so this is worth confirming. In this test, the runner's monitor and you stand in for them.

## Questions the laptop session can answer

- Does SDK connect, which holds DTR low, still reset FRONT on Windows?
- Are the IMU and the battery monitors alive after the flash?
- Does the laptop's Python have torch or numpy?
- Where is the recorder that wrote the 2026-11-24 traces?
- Are the yaw motors fitted, and are the cams at home?

---
Routing: 1× opus·high (A1), 1× fable·high (A1 code review), 2× sonnet·high (A2, A3), 1× opus·medium (C1 conversion), 1× opus·high (D4). Robot steps run in the laptop session; `you` for A4 and the decisions.
Effort enforcement: per call (the Agent or Workflow effort parameter).
