# sn3 REPORT: the stand net on the simulated real robot (PLAN-DRAFT steps 4-5)

Job branch `robot-stand-network-retrain-real` (not pushed), experiment dir
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand/`. Plant A15+B_hw1124 +
L1. Step 4 (posture map, bands, STEP4 DATA) was relayed to the laptop at 88ff630d (export branch
`sn3-step4-exports-20261210` @ 865de13f, pushed by the host at Nick's choice). This report covers step 5 and what is
left from step 4.

## 1. Result

| | |
|---|---|
| Student | `train_v2/model_200.pt`, sha256 `cf12c0fd708d504c41fbad508ff71aa2b0486d9f60ef699681af1b3c9523d68e`, warm start H19 SH `model_5000` (3cdde4bf), DAgger with the closed-loop teacher, 200 iterations (12:04-15:54, code ba3dd04e) |
| Eval of record | `parkour/outputs/omni_plan/sn3_real/eval_v2` (code 09269130; 16 nominal + 16 fitted-plant + 112 box draws x res0 / teacher / net, 60-s hold) |
| IMU replay | `.../eval_v2r` (same args + `--record-imu`; eval.json identical to eval_v2 in every record key) |
| Gates | `results/step5_eval_v2/gates.json`; runner-rule G5 and G1's second reading: `results/step5_eval_v2/g5_runner.json` |
| Export | `exports/step5/` (ONNX sha256 455a7389c96258d8..., sn3_export.json cb6e01ed6f45746f...) |

Nick's decisions after the eval (12-10, this session): **"Replay G5, then export"**: G5 is scored on the runner's IMU
rule from a replay, model_200 is exported with G3 written up as a known limit, and robot use stays his call. **"Pass,
both readings shown"**: G1 stays PASS as defined, with the stopped-as-loss reading beside it.

## 2. Gates (student vs the res0 control on the same draws)

| Gate | Statistic (sn3_gates.py) | Student | Control | Verdict |
|---|---|---|---|---|
| G1 level | non-nominal draws with \|control\| > 1 deg; share with \|s\| <= \|c\| - 0.5; true tilt, hold's last 1 s; >= 0.75 per axis | roll 0.988 (82/83), pitch 1.000 (127/127) | abs median roll 1.25, pitch 4.58 deg (student 0.36 / 0.21) | **PASS** |
| G1, second reading | the same, the student runs the runner's IMU stop would have ended in step N counted as losses | roll 0.831 (13 such runs in the population), pitch 0.772 (29) | | PASS (shown, Nick) |
| G2 belly | run-like (nominal + fitted): mean corner-gap change step N start -> end within +-1 in of 3 in; >= 90 % | 30/32 = 0.9375 (misses: fitted draws 18 at -1.133, 26 at -1.002 in) | 32/32 | **PASS** |
| G3 loaded | longest stretch < 0.05 load after touchdown >= 0.5 s, step N + hold; <= 2 % of student runs | 8/144 = 5.6 % (all box draws) | 9/144 (teacher 2/144) | **FAIL** (known limit, section 3) |
| G4 falls | \|roll\| or \|pitch\| > 15 deg, or a corner > 0.5 in below the table plane | 0 (max tilt 7.29 deg, min corner -0.471 in) | 4 | **PASS** |
| G5, as coded | nominal draws: 0 policy stops (instantaneous true-tilt change > 4 deg vs one start sample; saturation > 1 s; NaN); plant stops <= control | 1 (draw 5: 4.168 deg) | 0 | FAIL |
| G5, runner's rule (eval_v2r) | the laptop's rule: 1-s trailing medians of the fired FRONT IMU frames vs the 1-s median before step N's first write, > 4.0 strictly, through J0 + 1 s | 0 (worst draw 5 at 3.942 deg; 16 nominal 2.68-3.94) | 0 (worst 2.42) | **PASS** (Nick: the gate of record) |
| G6 onset crouch | all six raw hip outputs <= -0.08 at one tick in the first 2 s | 0 | | **PASS** |

Notes from the fable-high gate-statistic check (every gate computes its docstring's statistic; gates.json reproduces
from eval.json):
- **Pairing:** draws pair across executors (floors, tilt, mass, table, rise), but actuator speeds, IMU bias and the
  current-sense draws are drawn per env on non-nominal draws. That is noise, not bias. The 16 nominal draws are 16
  noise replicates of one plant.
- **G5 margin:** levelling the 2.6-deg nominal table uses most of the 4-deg budget, so the nominal margin is thin by
  construction. The student's worst nominal run sits 0.06 deg under the runner's line. The raw statistic runs 0.19 deg
  (median) above the runner's on student runs; 7 of 144 classify differently.
- **G5 plant-stop half** is 0 vs 0 everywhere: a 10-s uncleared pause needs about 10 consecutive trips, and
  coast-over-40 and wrong-way are not modelled.
- **G4's corner term** measures an overhang dip, not a fall: the 1.22-m body overhangs the 0.52-m table, so any tilt
  relative to the table dips a corner. Every env's minimum is negative. The control's 4 "falls" all end standing.
- **G2** does not separate the student from the control (32/32). On all 144 draws the student reads 0.743 (box 0.69
  against the control's 0.35).
- **G1's population** is conditional (control > 1 deg). The unconditional roll share is 0.766. The IMU bias is not
  reported apart (not recorded).

## 3. Known limit: G3, the MR leg on low MR floors

- **Where it fails:** all 8 student failures are box draws; nominal and fitted are 0/32. Five are sustained (draws 54,
  95, 115, 132, 133: 4.9-66.5 s), with the MR leg at about 0 load at the hold's end in four. These draws have the MR
  floor 38-72 mm low (f_leg MR +38..+72 mm).
- **Why:** the student's MR hip ends at 550-574 counts with 0-11 clamps, where the teacher on the same draws drives it
  to 572-607 and keeps the leg loaded. So the failure is the student's behaviour, not the 605 rising cap.
- **Control and teacher:** the control fails the same way (9/144); the teacher fails 2/144.
- **On the robot:** an MR floor more than about 1.5 in below its neighbours would leave MR unloaded. Nick's 23.0-in
  table and the fitted floors don't reach it.

## 4. FYI items (host checks; these went to Nick with this report rather than before the export)

- **Teacher h_leg at the q table's ends:**
  - FL below the 0.70-m floor: 81 % of teacher run-like runs (13 % of ticks; min 0.668 m), box min 0.628 m.
  - MR above the 0.90-m top: 16 % of run-like runs (38 % box; max 0.956 m).
  - QMap clamps both, so the labels there are clamped.
- **Hip headroom at J0** (net, run-like): MR median 2.8 counts under the 605 cap and RR 2.4; MR spends 27 % of step-N
  ticks on the cap and RR 16 %; 80 clamps per run.
- **Pauses:**
  - Student 1.75 per nominal run against the control's 0.19.
  - 26 of 28 are far-hip, MRHL 14 and RRHL 12. Their hip starts sit past 558, so on the robot every such start runs on
    the 0.5-s far-hip window.
  - The robot has no record of a loaded hip start past 558 (PLAN-DRAFT:111), so the step-9 pause rate rests on the
    assumed law.
  - Robot reference: L110 tripped 1 in 370 loaded starts.

## 5. Plant stops in training, and their odds (host item 15)

- **Training counts:**
  - Student plant stops: 8, at iterations 82, 94, 100, 121, 124, 126, 182 and 199.
  - Teacher: 5, at iterations 4, 6, 30, 53 and 54. res0: 0.
  - From iteration 82 the student had 8 stops in 108,796 episodes (7.4e-5 per episode; 3.5e-5 per pause, 229,829 pauses).
- **Mechanism:** the wrapper's far-hip law trips a re-drive with P = 0.2285. A 10-s stop needs about 6-7 consecutive
  re-drive trips, giving 3e-5 to 1.4e-4 per far-hip pause (host estimate). The observed rate sits at the low end. It is
  the law's tail, not a wrapper fault.
- **Label buffer:** the trainer does not end an episode on a plant stop. The stopped joint keeps re-driving every 1 s,
  so those rows still reach the label buffer.
- **Odds:**
  - The eval's 16 nominal draws: P(at least one student stop) is about 1 - (1 - 7.4e-5)^16 = 1.2e-3. The eval saw 0
    in 432 runs.
  - A robot step-9 run: about 7e-5 per run on the sim's law. It rests on the assumed far-hip law (section 4).

## 6. Task 4 lock (not relocked)

Base 93128968 vs head: no file outside this experiment dir differs (`git diff --name-only 93128968 HEAD`), so every
pinned file is unchanged. `tests/unit/test_task4_pipeline.py` at head: 84 passed, 9 skipped, 3 failed:
- `test_the_lock_pins_every_out_of_hash_dependency`: the lock-file failure expected on the base (leg-slop CHARTER:173;
  sh_runner_obs.py not pinned).
- `test_student_full_block_records_the_tracking_watch` and `test_retarget_tstar_on_a_copy_of_the_recorded_f19_and_r18_runs`:
  both read R18 `raw/episode_*.npz` deleted on 11-07 (rod-speed-DR CHARTER:329). They are data, not code.

The leg-slop note counts two lock-file failures on the base. Only one is a lock failure here; the other two failures
are the R18 data tests above. Relocking is Nick's call at merge time.

## 7. Answers to the laptop's section 7 (also in `exports/step5/sn3_export.json -> answers_laptop_section7`)

- **Q-BODYHIP:** E 17-28 and E 41-52 are all 0. Body_Hip at its cam-0 crank value is 0 (crank atan2(K sin 0, 1 + K cos
  0) = 0), and every Body_Hip / CamShaft default is 0 (sn3_train --mode probe).
- **Q-SCAN:** clip(h_lim - 0.3, -1, 1) every tick, from the limited command (not the raw command, not held).
- **Q-HIST:** yes. Tick 0 sees zeros, and ticks 0 and 1 refill all 10 frames. limiter_step_first is TRUE: tick 0 uses
  h_lim = min(h_start + 0.005 x 0.02, h_cmd).
- **Q-TILE:** (0, 1), "flat". The sn3 env reads (0, 1) on every env, and the fine-tune fed (0, 1).
- **Q-RIGHTKNEE:** maps.json takes LEFT-convention knee angles for every leg. The runner negates the right knees (FR, MR,
  RR) in E 35-40 / E 59-64 and in action cols 13, 15, 17.
- **Q-N0:** with h_lim HELD at h_start (motors off), over the first 1 s from reset; then reset() before step N.
  - The exported N0 band is [0, 0] on all 12 joints: it is the post-deadband residual, and the student's N0 residual
    never crosses 0.25. The robot check reduces to "every residual inside the deadband for 1 s".
  - Raw N0 outputs are not stored. At step N's first tick, the 20 golden envs read max |a_net| 0.012-0.028.
- **Q-ENVELOPE:** rising is judged against the current out. A hip goal above the joint's current out is capped at
  755 - L (605 at L 150); otherwise the cap is 650 (sn3_wrapper.LeadServo.clamp_goals).

## 8. AUDIT-TRAIL items 7, 12, 19-23 (bundle `context/spec/AUDIT-TRAIL.md`, "left for implementation")

* **7, the +-1.5-deg tilt-change band's reference.** The robot's own value: the band is |sim change - robot change|
  <= 1.5 deg per axis. The robot's change over the lift (table -> after up 6) is roll +1.32 (run summary; +1.30 on 1-s
  medians) / pitch +0.28 deg (firmware frame; MEM-SU:100; re-computed from belly_gaps.csv's IMU columns: +1.33 / +0.25).
  Not absolute. `scripts/sn3_replay_read.py:91, :118`; STEP4_REPLAY.md section 2 (sim +0.53 / +0.23 and +0.51 / -0.21:
  pass).
* **12, the stale 23.5-in figures.** Everything in sn3 uses 23.0 in: h_start = 23.0 x 0.0254 + 0.15875 = 0.743 m, and
  the nominal 3-in rise ends at 0.819 m (SIM-MATCH row 19's corrected figures).
  - The scan input (E 89-196 = clip(h_lim - 0.3)) runs 0.443 -> 0.519 on the nominal run, and 0.430 -> 0.570 over the
    fine-tune's range (tables 22.5-24.0 in, rises 2-4 in).
  - E 15 = (h_lim - 0.9134) / 0.4 runs -0.426 -> -0.236 on the nominal run.
* **19, the shared current-sense function on the laptop.** Exported as `exports/step5/sn3_cs.py`, the same file as
  `exports/step4/sn3_cs.py` (sha f7d97d7d in `sn3_export.json`).
  - The fitted law's constants (alpha per class, G, K, the seeds rule) are in `sn3_export.json -> current_sense`, and
    step 4's stream bands in `exports/step4/res0_bands.json`.
  - The goldens drive it from fw3 lines (`golden/seq_XX.json`), so the laptop can check its copy tick by tick before
    step 9.
* **20, a joint still paused at T_end.** Counted as NOT cleared, and booked apart: per joint in `eval.json ->
  paused_at_T_end` and `gates.json -> G5_runlike.joints_paused_at_T_end_*` (student 0, control 0).
  - It is not a plant-driven stop: that needs 10 s of pause, and step N ends 5 s after the limiter reaches the command.
  - 8b books it the same way, as not cleared and not a stop (STEP4 DATA).
* **21, the "modelled drive PWM" for L1.** fw3's error is to its T target. The runner's lead servo sets that target to
  out + dir x L and re-sends it while the joint runs, so fw3 drives at about L.
  - The sim (sn3_wrapper, SIM-MATCH row 20, Nick's 0.234-s clock): 0 before the T write; after a latency of 0.114 s,
    fw3's ramp of 5 per 10 ms up to L (|PWM| crosses 60 at 0.234 s); L while driven, where the robot reads L less the
    travel since the last T line; 0 from the stop.
  - Robot gate-1 mean |pwm_fw| per move (fw3 runs, results/step4_fix_r1/pwm_robot_gate1.json): L 150 median 147.8 (n 9
    moves), L 110 103.7 (n 335). So held-L is close. The IS generator and the function share P and the level law, so u
    and c barely move.
* **22, the PWM-150 air half passes by construction.** Agreed: the IN seeds come from the same strokes, so the air half
  at 150 is not an independent test. The loaded law at 150 rests on RRHL's 2 loaded moves (sim lift band 0.46-1.45,
  nominal 0.87-1.01; RES0.md v4) and on 8b's first jump. Step 5 adds no robot evidence here.
* **23, the out-direction air speed at 150.** Still ASSUMED. The sim draws 0.75-0.90 x rated for hips (rated 26.6 mm/s
  x 5.273 = 140.3 counts/s) and 0.60-0.75 for knees (sn3_wrapper AIR_FRAC_L150).
  - The rated figures come from the hw1124 plant facts. No datasheet was checked (no network fetches from the desktop).
  - The in-direction hips' measured 0.89 x rated sits at the top of the drawn hip range.

## 9. Deferred (by agreement with the host)

- The checkpoint-dict copy of the q sha and knee S, and the S_KNEE assert: to the next training launch. The eval
  records both in `eval.json -> q_table`, and the export refuses an eval or checkpoint on another q table.
- Train note item 9: after this eval and export.
- Both sims run 1013 ticks of step N, where N_end = 1012: at the next code touch.
- Table scope (host addendum C) and Q-TILT-SCORE: open with Nick; not written into the exports.

## 10. Files

- **exports/step5:**
  - `stand_net.onnx`: opset 17, obs [batch, 1149], full forward to a_net [batch, 18].
  - `sn3_export.json`, with these keys:
    - joint names and action joint names; knee_switch_count 785 and knee_S;
    - command_rise_in [2.0, 4.0], deadband 0.25, t_end_s 5.0, input_contract.E206 100.0;
    - last action cols 10-17 zero (cams), N0 band, lowest hip label -1.0 with hip label percentiles;
    - `q.sha256` / `q.trained_on_sha256` 6fe94e38...;
    - `answers_laptop_section7`.
  - `q_table.json`, `maps.json`, `sn3_cs.py`, `bodyhip_cam_home.json`.
  - `golden/seq_00..19.json` (20 x 50 ticks), with `golden_report.json`: ONNX vs torch max 2.7e-6, runner obs vs sim
    1.3e-6.
- **Step 4, re-pinned since 88ff630d (strings only, numbers identical):**
  - `res0_bands.json` ae9262fc70b90aaa04a764932e43db0d002709b3157789abf3f1589382a4a015;
  - `step4_keys.json` f40db6c1f9b23cd46c75f3be52d573798dd2757da8f259602376cc994bc113e4.
- **New scripts:**
  - `scripts/sn3_g5_runner.py`.
  - `sn3_train.py --record-imu`: eval only. It draws no random numbers, and the replay is identical.
- **keen-bhaskara-c448d0:** the only absolute-path read is sn3_net's optional S1 estimator check (walker spec S1_CKPT).
  It records `s1_estimator_equal: null` when the file is missing and continues. Nothing in the exports or STEP4 reads it.
