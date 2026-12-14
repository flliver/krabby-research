# REQ run1: the laptop runner for the stand-net robot test (A1-A3)

Today is 2026-11-26. Nick asked for this job from the build host session. You build and test, on the desktop, the laptop runner that will run the measured-leg stand net on the real robot. Then you report back for the host's check. You never command the robot.

**The spec is the audited plan.** Read both files in full, by absolute path, before you start. They are untracked in the main checkout:
- **PLAN:** `/home/nickmagus/krabby/krabby-research/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/PLAN.md`. Build A1-A3, implement the Abort rules exactly, and support every robot step from B1 to D3 with the modes, prompts, gate readers and stop-and-asks PLAN gives it.
- **AUDIT:** the `AUDIT.md` beside it.
  - "Left for implementation" is your checklist. Items 1-8, 10-13, 15-17 and 20-22 are code. Item 14 is a sha256 check at load. Items 9, 14 (the blob-id comparison), 18, 19, 23 and 24 go on the operator sheet.
  - "Premises and probes" gives the numbers you test against.
- **Where this brief and PLAN differ, PLAN wins.** Tell the host about the difference.

## Step 0: branch (in your own worktree)

```
git switch -c stand-net-robot-runner f6a19e90
git merge --no-ff 0b2ccfe4 -m "Merge feat/hall-calibration-end-detection (hallcal-1125) for the stand-net runner"
```

End the merge message, and every commit, with the attribution lines your session gives you.

- **f6a19e90** is robot-stand-network-retrain: the H19 spec lock 3394a0b4 plus a DATA log. Never base on origin/main: its sh_core silently uses the legacy 1.064 m.
  - Its stand-net path is byte-identical to 154cb54c: sh_core.py, sh_kin.py, sn_common.py and mdp/crab_hex_omni_restance.py. facts_hw1124.json only gained keys.
  - The audit found the path output-identical to model_1500's training code (22bd8a51 = 67ae0b89).
  - Since 67ae0b89, sh_core reads H_SETTLED from `crab_hex_phases.py` and checks it against facts_hw1124.json's `frozen.h_settled_m`. RESTORE_TIMEOUT_S on this plant is now 5.695 s, so test restore against f6a19e90's values.
- **0b2ccfe4** is feat/hall-calibration-end-detection (fw2 round 3). It carries the hallcal-1125 firmware, the SDK (`firmware/krabby_mcu.py`, `mcu_port.py`) and the host sim (`firmware/sim/three_board_mcu_host.py`, which runs the real sketch loop through libkrabby_host).
- **The merge is clean** (git merge-tree, tree 5eb2fafe). Afterwards firmware/ equals 0b2ccfe4 and parkour/ equals f6a19e90.
- Confirm HEAD and a clean status before anything else.
- **First commit:** copy PLAN.md and AUDIT.md unchanged into the same experiment folder on your branch. The laptop will pull this branch, so the spec travels with the runner.

## Rules

- **Git.** Commit to `stand-net-robot-runner` as you go; Nick starting this card is the OK for those commits. Never merge, rebase or push anything after step 0, and never touch another branch. Pushing is Nick's call at A4.
- **CPU only.** REQ stand1's H19 run holds the GPU for about 4 days. Set `CUDA_VISIBLE_DEVICES=""`. Never launch Isaac Sim or Kit, and never import isaacsim, omni or isaaclab.
- **Two desktop venvs, no installs.** Neither has everything:
  - `/home/nickmagus/krabby/isaac_venv/bin/python` (3.11): torch, rsl_rl and yaml, but no pyserial.
  - `/home/nickmagus/krabby/fwtest-venv/bin/python` (3.12): CPU torch 2.15, numpy 2.5, pyserial 3.5 and pytest 9.2, but no rsl_rl and no yaml.

  The runner's runtime imports must be torch, numpy, pyserial and the repo's own modules only, which is what the laptop will have (D5). That means:
  - read the run's `params/agent.yaml` once, on the desktop, into a committed JSON with a test that pins it to that file's sha256;
  - provide `rsl_rl.utils.resolve_nn_activation`, the one rsl_rl symbol the net's module files import, through a small shim the runner installs before import. Do not install rsl_rl.
  - Run A2 in both venvs: in isaac_venv with the real rsl_rl as the reference, and in fwtest-venv through the runner's shim path. Run A3 in fwtest-venv.
- **No downloads**, no pip/npm/apt installs, no network fetches. If something is missing, stop and ask the host.
- **No hardware.** Never open a serial port, flash firmware or talk to the robot. Use PTYs and the host sim only.
- **Other worktrees.** Read them only by absolute path or `git -C`, and never cd into them.
  - `.claude/worktrees/keen-bhaskara-c448d0` is REQ stand1's live H19 run: do not touch it.
  - From `.claude/worktrees/jolly-boyd-84f42f` (fw2's), copy only `build/native-firmware-tests/krabby_sim_host/libkrabby_host.so`. Never run cmake or make there or anywhere: the native build has a `_deps` tree that may fetch.
- **Environment variables.** Set `KRABBY_PLANT=A15+B_hw1124`, `KRABBY_LEG_GEOMETRY=hw_2026_11_24` and `KRABBY_HIP_ACTUATOR=yh8_500` with os.environ.setdefault before importing sh_core, in the runner process only.
  - Do not call `crab_hex_phases.activate_phase`: it also exports KRABBY_HEX_USD_PATH and KRABBY_HEX_SPAWN_Z, and the team rule is never to export KRABBY_HEX_USD_PATH globally.
  - Tests must restore the environment.
- **Routing.** Give every subagent an explicit model and effort:
  - the runner core is yours, at opus·high;
  - bounded A2/A3 building blocks may go to sonnet·high;
  - the code review is fable·high;
  - read-and-report helpers can run on haiku·medium.

  Every subagent brief forbids downloads and installs. Subagents return text; you write the files.
- **Finish.**
  - Commit everything.
  - Put the results, the branch and HEAD in the first 400 characters of your wrap-up recap.
  - Do not archive until the host confirms its check.

## Where things go

- The runner: `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/`.
- Its tests: `tests/unit/test_stand_runner_*.py`.
- Results and report: `runner/results/` and `runner/REPORT.md`.
- **The runner runs on Nick's Windows laptop** (COM6, CPU torch if installed). The runner path must use no POSIX-only API; PTYs belong to A3's harness only.
- **Keep the repo layout.** The runner loads these by path:
  - the 2026-10-13_stand_height scripts (sh_core, sh_kin, sh_dagger_core with load_strict and priv_cols) and `facts_hw1124.json`;
  - 2026-10-11_stand_network `scripts/sn_common.py`;
  - `crab_hex_omni_task/mdp/crab_hex_omni_restance.py`;
  - `crab_hex_forward_task/config/crab_hex/crab_hex_phases.py` (sh_core and sh_kin load it by path);
  - `parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp/crab_hex_dimensions.py`;
  - `parkour/scripts/rsl_rl/modules/crab_actor_critic_with_encoder.py` and `feature_extractors/estimator.py`. Import them without isaaclab, as audit probe P1 does: it builds a synthetic package over the modules folder and bypasses its `__init__.py`, which imports the PPO runner. Their only rsl_rl import is `resolve_nn_activation`; `depth_backbone` and `state_encoder` need only torch.
- **Runner config.** The checkpoint path and its sha256 are runner settings, so that H19's net can drop in later (D1). The laptop copies model_1500.pt and nothing else from outside git.

## Facts the audit verified (re-check at the source when you rely on one)

### Firmware (hallcal-1125, firmware/arduino at 0b2ccfe4)

- **T.** `T <NAME> <v>`, with v in 0..1, sent by the SDK to 3 decimals. The firmware sets target = minStop + (long)(v × range) and truncates.
  - Hip: frame 0..1069 from the curl switch; target clamped to 8..1059.
  - Knee: frame −S..0 from the curl stop. c = count from the curl stop, so v = 1 − c/S. The clamp is c in [25, S − 8].
- **H.** Hold All. It sets EN LOW and PWM 0 on all six joints, clears targets, aborts a calibration, and is forwarded to LEFT and RIGHT. It keeps homes.
- **C SEEK.** Curl only: the robot-wide re-home. It prints no KNEE travel line.
- **V.** FRONT replies `VER <fwF>|<fwL>|<fwR> <branchF>|… <commitF>|<commitL>|<commitR>`.
  - On the robot, expect hallcal-1125 and 6cb51640 on all three boards.
  - The host build answers dev-local, so the expected strings are a runner setting.
- **B and J.** Jogs. They cancel T only on the joints they name, and have no stall guard, no stroke stop and no timeout. A +PWM hip jog extends the hip: femur down, foot down.
- **Forwarding.** FRONT forwards T, B, J and H only to followers that answered SYNC at FRONT's election, so waiting for SENS from all three boards is load-bearing. There are no acks, checksums or sequence numbers.
- **Telemetry.** At most 20 Hz per board, with no timestamps.
  - The joint segment is `<name> <pos> <pot> <current> <enL> <enR> <pwmL> <pwmR> <hallEdges> <conn>`.
  - pos is the frame position, normalised 0-1 to 3 decimals (about 1 count), and NaN without a home. Hip counts = pos × 1069; knee c = S × (1 − pos).
  - hallEdges is the RAW signed edge count since boot. It rises on retract and carries a home offset that telemetry never reports: hip frame x = home − raw, knee c = raw − home.
    - Use the raw count for progress and stall checks.
    - Or recover home = raw + x from stationary frames right after C SEEK, and re-derive it after any ERR, SENS change or re-home.
  - current is a smoothed 10-bit IS count, with an EMA time constant of about 50 ms. It reads 0 with EN LOW.
  - There is no target, stall or quiet-stop flag. SENS lines (every 2 s, or on change) give only the sensor state: e unhomed, x home lost, s homed without stroke, E ready for T. A stall appears as an ERR STALL line followed by SENS x. A quiet stop prints nothing.
  - Follower lines arrive through FRONT, prefixed `LEFT ;` (with the space) and `RIGHT;`. FRONT appends IMU and BATT.
- **T loop.**
  - Kp is 1 PWM per edge, with a 12-edge error deadband.
  - PWM is capped at 150 and ramps 5 PWM per 10 ms.
  - EN goes LOW below PWM 20. A joint resting 12-19 edges off coasts at EN 0 while telemetry shows PWM 12-19.
- **Stall guard.**
  - The no-progress window starts when |PWM| ≥ 20.
  - At PWM ≥ 60 with under 3 edges of progress for 1000 ms: ERR STALL, the home is cleared, and T is refused until C SEEK.
  - At PWM 20-59 with no progress for 3000 ms: a silent quiet stop, latched for the same target.
- **SDK quirks.**
  - `max(0, min(1, NaN))` sends 1.0 (full extend), so run a finite check first.
  - connect() sends H; close() sends nothing.
  - Every T is logged at INFO.
  - Opening the port reset FRONT, whose homes live in RAM, in 30 of 31 laptop traces.

### Knee strokes S

C SEEK never prints a `KNEE … travel=` line; only B1's full C (the SWEEP pass) does. So:
- The six S values are a required runner input, from a per-session config file holding the travel values recorded at B1, or an operator entry.
- The runner refuses to start if an S is missing or outside 745-825, and warns outside 765-801.
- At Neutral it cross-checks each S against pos and the raw-count change since the C SEEK home.
- In A3 the plant supplies the S values (for example 765, 785 and 801 across the knees), and the oracle uses the same values.

### Stand net

- **Checkpoint.** `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs/SH_HW1124_FT_s19/model_1500.pt`, sha256 57d8e8bbb58982ce14d762f9cccf0423b6cbb248b08dd8baa65799648f899816.
  - It is a teacher-side net: a copy of walker c1's actor, with only actor_backbone trained.
  - Its config is in `…/SH_HW1124_FT_s19/params/agent.yaml` (policy, estimator, num_prop 75, the priv column ranges) and `env.yaml`.
  - Refuse to start unless sh_core's H_SETTLED reads 0.9134.
- **The 89-wide producer frame.** Check it against observations.py:285-334 and env.yaml:

  | Columns | Content |
  |---|---|
  | 0-2 | angular velocity × 0.25 |
  | 3-4 | roll and pitch |
  | 5 | yaw-rate command |
  | 6-7 | facing |
  | 8-10 | command |
  | 11-12 | tile flags |
  | 13-14 | velocity xy × 2 |
  | 15 | height command, (h_lim − 0.9134) / 0.4 |
  | 16 | 0 |
  | 17-40 | joint position minus default: cams 17-22, hip-yaws 23-28, hips 29-34, knees 35-40 |
  | 41-64 | joint velocity × 0.05 |
  | 65-82 | last action (18) |
  | 83-88 | current-sense proxy |

  - The stand mask sets 65-82 to 0 and 83-88 to −0.5, in the current frame and in every history frame.
  - History is oldest first, holds the frames before this step, and stores them raw (unmasked).
- **The 1149 row.** The env builds obs_buf 89 + heights 108 + priv_explicit 9 + priv_latent 53 + 10 × 89 history.
  - The net slices it as:
    - prop 75;
    - scan 132 (columns 75-206: the frame's tail plus heights, true velocity and mass);
    - priv_explicit 9 (columns 207-215, overwritten by the estimator);
    - priv_latent 41 (columns 216-256);
    - history: the last 750 columns, viewed as 10 × 75 (misaligned with the 89-wide frames).
  - The estimator runs on unmasked columns 0-74 and needs the previous applied action.
  - Build the env layout exactly, and use sh_core's own stand_net_input, mask and estimator write. Do not re-implement them.
  - Check the builder against smoke_capture stand rows: decode a row's joint and IMU state, rebuild the row, and compare every column except the pinned synthesised ones.
  - State, and add to A2's sweep, your choices for three things: the cam entries of the last action (the net's outputs or 0), how training's 1-step action delay maps onto the runner, and history column 15.
- **Joints.**
  - Hip counts and knee c come from pos, or from the raw count less the recovered home (see Telemetry).
  - They go through the refit-v4 maps `hw_hip_deg` and `hw_knee_interior_deg`, which are stdlib only. Hip 534 counts = −1.7°; knee 390 = 78.8°.
  - Right knees use SIDE = [+1, −1, +1, −1, +1, −1].
  - Cams and hip-yaws are exactly 0.
  - Telemetry has no velocities. Choose zeros or finite differences, fill the frame and the history the same way, and record the choice.
- **Pinned synthesised inputs.**
  - all 108 heights h − 0.3;
  - body velocity 0;
  - mass column = 88.5 kg (the body alone; training 87.5-89.5; never the 159 kg plant);
  - tile flags as the training rows carry them;
  - IMU per decision D3: FRONT's LSM6DSO if it works (all 31 laptop traces say not detected), else zeros;
  - a 10-frame history, replicated on the first step.
- **Rate.** Training runs at 50 Hz with a 1-step action delay. The height limiter moves rate × dt per step at 0.08 m/s, so pass dt = the runner's real net period.
- **Action.** 18 values, type-major: cams 0-5 (dropped), hips 6-11, knees 12-17; legs in the order FL FR ML MR RL RR.
  - The stand action is q18(h_lim) + deadband(clamp(a, ±1), 0.25) on hips and knees, with rods clamped to ±4.8 action units; 0.25 rad per unit.
  - Columns 6-17 map to FLHL, FRHL, MLHL, MRHL, RLHL, RRHL, FLKL, FRKL, MLKL, MRKL, RLKL, RRKL.
  - Hip T = counts / 1069. A knee keeps the sim's rod length: T = 1 − c_sim / S, using that knee's own S.
- **Oracle**, from the trainer's kinematics (audit probe P3), at 0.9134 m and 0.80 m:
  - hips: 534.5 and 396.9 counts (T 0.500 and 0.3713);
  - knees: c_sim 389.5 and 306.5 (T about 0.50 and 0.61 with S);
  - policy knee columns alternate sign by SIDE (at 0.80 m: +0.7242, −0.7242, …).

  Because of the 3-decimal T and the firmware's truncation, compare at ±2 counts.
- **Golden.** `…/runs/SH_HW1124_FT_smoke3/smoke_capture.pt` holds obs (1024, 1149) and actions_trainer (1024, 18) from model_100.pt.
  - Only the 570 stand_eff rows count.
  - Prefer the stand-net-only path (stand_net_input + act_inference + stand_action), which needs no S1. If you use `sh_dagger_core.launcher_actions`, read the capture's S1 checkpoint read-only by its absolute path (rough-terrain worktree, sha 6d1f29be…), and never copy it into the branch.
  - On CPU the capture reproduces to 1.5e-5, all of that on cam columns. Compare at about 1e-4 on cams and 1e-5 on hips and knees, plus an exact match of the deadband's zero pattern.
- **Residual at neutral.** model_1500 gives 0.02-0.03 at a synthesised homed neutral over 0.65-1.2 m.
  - It exits the deadband for mass 0, cams at +0.3 rad, or per-leg pose error of sd 0.05 rad (2 % of rows).
  - Hip-yaws at +0.3 rad give 0.19; a mass of 159 gives 0.24.

### Probe scripts

They are in the host scratchpad, which is not durable. Copy them into your tree at the start, for reference only. Re-point their S, TREE and E paths to your worktree: they were extracted from 67ae0b89.
- P1, the trainer forward path on CPU: `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run*.py`. run3.py's hip-yaw perturbation also writes the hip and knee columns, which is a bug. Use `…/audit/scratch2/gate_numbers/yaw.py` (hip-yaw columns only) for that sweep.
- P3, posture map to counts and T (the oracle): `…/audit/scratch/p3/calc*.py`.
- The lag probe: `…/audit/scratch/gatecheck/lag_probe.py`.
- P5, current from traces: `…/audit/scratch2/p5/`.
- The fact digest with source lines: `…/robot_test/facts_tight.md`.

## What to build

### A1: the runner (PLAN A1, Abort rules, every B-D step)

- **One process** owns the port from homing to exit, and every stage runs inside it: shadow, hold, run, B5's ramps, D1-D3. An abort sends H and keeps the runner connected. A restart resets FRONT and costs a re-home with the table at 34 in.
- **Start sequence:**
  1. connect;
  2. wait for SENS from all three boards;
  3. the operator confirms the feet will clear the floor at Neutral (the belly at least about 32 in up);
  4. `C SEEK`;
  5. wait for CAL ROBOT DONE and SENS E on all 12 joints;
  6. the operator confirms again;
  7. Neutral;
  8. a mode.
- **Operator H.** An H key is live in every mode and at every prompt. Use non-blocking console input that works on Windows, such as msvcrt, with no POSIX-only API.
  - After any H, from an abort or the operator, the runner sends no T in any mode until the operator re-arms.
  - On the floor, re-arming also needs the operator's confirmation that the table carries the body.
- **Modes:**
  - shadow: the net runs on live telemetry and nothing is sent;
  - hold: fixed targets, re-sent every period while armed, because a T line has no checksum;
  - run: the net's targets.
- **Step tools.** Each B-D step gets PLAN's prompts, gate readers and stop-and-asks:
  - **B2:** one-joint T steps down from neutral and back (hips ≤ 560 on the table). The operator confirms that the named leg moved the expected way (the swapped-cable check). Log each joint's running current at each PWM.
  - **B3:** 12-joint T streams near Neutral at 5, 10 and 20 Hz, 60 s each. Report per-board gaps, loop slowdown, ERR FWD and latency against B3's gate.
  - **B4 and D2:** the timed shadow and run phases with their gates.
  - **B5:**
    - a 2-minute hold, then the three ramps;
    - a pause at the first 0.80 m dwell: H, then prompts for one left and one right knee inclinometer angle (about 79° → 68°), stopping if they differ;
    - settled-row gates;
    - ramp-row residual exits flagged, which means stop and ask before D3.
  - **C1, for each of two legs:**
    1. Set the leg by T to hip 534 / knee 390.
    2. Prompt for the scale reading.
    3. Push with +PWM hip jogs at 80, 100, 128 and 150, each about 0.5 s, then H.
    4. After each H, prompt for the settled scale reading. A push counts only if the hip count stood still (under 3 edges) for its last 0.25 s; otherwise repeat it, at most three times, then stop and ask.
    5. Log back-drive after H.
    6. Send the loaded T step: toward retract, by D3's step size, as a raw step past the per-step change limit. Record whether it breaks away and at what PWM. If it does not break away, stop and ask before D.

    During a timed push the pre-stall rule fires on the jogged hip by design: log it, and do not count it as an abort.
  - **D1:** snapshot the hall counts before the table is lowered. The gate checks:
    - the stop band;
    - the 12-edge sag against the snapshot;
    - EN 0 on every joint (AUDIT 22).
  - **D3:**
    - the step-sizing rule: knee travel at least B2's reliable step, with about 83 edges available, otherwise stop and ask;
    - the up-step stop-and-ask on C1's force at PWM 128 (about 26 kg);
    - table prompts after each step;
    - a mount look before each step;
    - a floor stall ends the run at 34 in.
  - **Settled rows** mean that after the height command stops, every joint has shown EN 0 and a PWM under 20 for a few frames.
- **Bridge.**
  - Run a finite check before the SDK.
  - Apply the per-step change limit and the command rate that B3 sets.
  - Table envelope: hip ≤ 560. Say whether it clamps or aborts (AUDIT 15).
  - Floor envelope, settled by D6: hips 337-594 counts. A commanded or measured hip outside that band sends H. There is no knee envelope; say so in REPORT.
- **Monitor.** Every trigger in PLAN's Abort rules.
  - Thresholds PLAN sets from B2, B3 or B5 are runner settings, marked provisional.
  - The telemetry-age default is PLAN's 150 ms. B3 runs with it armed, and an age abort in B3 is a B3 gate fail, which goes to decision D4's stop-and-ask. The 2026-11-24 traces give FRONT line gaps of p99 218 ms and a maximum of 391 ms; follower gaps are unmeasured.
  - Set the loop-stall limit relative to the loop period.
  - Arm the boot-banner/ROLE trigger only after the connect-time FRONT reset and C SEEK.
  - **Floor triggers:**
    - a residual of either sign past the deadband, read on the net output before the step is sent;
    - leg spread;
    - tilt, if there is an IMU.
  - Current is logged, never a trigger.
- **Recorder.** Raw RX and TX with host timestamps, plus a per-step file:
  - the observation;
  - the raw net output;
  - the routed action;
  - the T values;
  - telemetry, current included;
  - every operator entry and confirmation, with host timestamps.

### A2: offline port check (PLAN A2), in both venvs

- **Golden.** Run the capture's rows through the runner's net path, at the tolerance above.
- **Neutral rows.** Feed model_1500 neutral rows built by the runner's own observation builder, from synthetic telemetry, with the pinned inputs. Run them at h 0.80, 0.85 and 0.9134 m, and log the raw residual and the cam outputs.
- **Gate.** The golden matches in both venvs, and the largest hip or knee residual stays under 0.1. If either fails, stop and ask the host.
- **Sweep report.** How far each synthesised input can move before a residual leaves the deadband:
  - heights, velocity, mass, tile flags and IMU zeros;
  - per-joint pose errors of 20-59 edges;
  - the joint-velocity, last-action-cam, action-delay and history-column-15 choices.
- **Unit tests:**
  - the history ring buffer;
  - the 5-step height refresh;
  - the limiter (dt);
  - restore (f6a19e90 values);
  - the observation builder's columns, against smoke_capture rows;
  - the agent.yaml pin;
  - the rsl_rl shim, against the real rsl_rl in isaac_venv.

### A3: firmware-in-loop rehearsal (PLAN A3), in fwtest-venv

- **Harness.**
  - the copied libkrabby_host.so;
  - the existing three-board PTY host;
  - a new 18-joint kinematic plant. Its raw counts follow the firmware's sign, with a nonzero home per joint. Counts follow PWM through a simple speed model with a breakaway near PWM 60-80, any joint can be blocked, and the plant supplies the knee S values.
- **Rehearse:**
  - homing and the operator prompts;
  - shadow, hold and run;
  - an operator H, after which no T may go out until re-arm;
  - a kill mid-move;
  - a silenced follower;
  - injected ERR, boot and ROLE lines;
  - tilt, injected at the parser;
  - C1's timed jog at each level, with its 0.5 s timer and then H;
  - a blocked joint on a ramped target (expect the firmware's ERR STALL to come first) and on a step target (expect the pre-stall H first);
  - the bridge round trip against the oracle.
- **Gate.**
  - Every abort rule fires.
  - Every exit the runner survives sends H.
  - The bridge matches the oracle within ±2 counts.
  - A plant set to the oracle's counts reads the posture map back in the observation, with SIDE applied.
- **Record what A3 cannot show.** Sim time runs up to 2× real time, a hard kill leaves the last T in force, and A3 proves no timing or force.

### For A4: the operator sheet

- **One page**, B1-D3, from PLAN.
- **Preconditions:**
  - the version line on all three boards;
  - a full C, with the six `KNEE … travel=` values written into the runner's config;
  - the supply under 28 V;
  - the power cut within reach;
  - the lift table no more than about 28 in across the legs and able to reach about 23 in;
  - model_1500.pt's sha256 checked on the laptop;
  - firmware identity compared by git blob id.
- **Every stop-and-ask**, with what to read.
- **The hand rules:**
  - H before hands near a leg, including the B5 inclinometer check;
  - a hand on the power cut during C1 pushes.
- **The table rules:**
  - full 34 in to re-home;
  - 3 cm catch;
  - the table carries the body after any H on the floor;
  - set the gap by eye on the real belly.
- **The re-home path after a stall.** Curl only refuses a knee step while that leg's hip is past 560, so jog the hip back first.

### Code review, before DONE

- One fable·high reviewer, unanchored. Give it the code plus PLAN's A1-A3 and Abort rules, not your own conclusions.
- Fix what it finds, or list it in the report.

## Report and DONE

`runner/REPORT.md` covers:
- what was built and where;
- A2's results in both venvs and A3's gate results, with numbers;
- the unit-test command and counts;
- any deviation from PLAN and why;
- your observation choices;
- every threshold left provisional;
- open questions for Nick or the laptop. Don't guess at anything only the laptop knows: torch on the laptop, the recorder's location, whether the yaw motors are fitted.

Then wrap up with the results, `stand-net-robot-runner` and HEAD in the first 400 characters, and wait for the host's check.
