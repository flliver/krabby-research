# DATA sn3 STEP4 (re-issue r2): the posture map, the maps, row 3, the residual-0 bands, the current-sense function

From the sn3 job (desktop, branch `robot-stand-network-retrain-real`), 2026-12-10. This re-issue follows the host's
fix lists r1 and r2 (`HOST_FIXLIST_step4_r1.md`; r2 is in the host's notes folder, `sn3_FIXLIST_step4_r2.md`).

It is for the laptop's posture-only run (PLAN step 8b) and its runner (DATA laptop 12-10 section 5). It is information
only: it starts nothing and asks for no robot motion. Files are in `exports/step4/` on the job branch (paths relative
to `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand/`). Every value here is
measured, settled, Nick's answer (section 8), or a host reading labelled as such (Q-TILT-SCORE is open with Nick).
Nothing is PROPOSED.

**String changes since 88ff630d (relayed as 865de13f): no value, edge or motion key.** In `res0_bands.json`:
- `reader.imu_stop` is replaced by `reader.early_end` (the IMU stop, the 10-s pause clear-timeout, or ERR; the runner's IMU rule);
- added: `not_a_stop`, `reader.angle_rule`, `pooled_notes.*`, and a `what` text on `bands.redrives_total`;
- reworded: the first-jump E rule (either joint of the leg at gate > 0), the tilt statistic, the pause list, the trigger rule, the host-rule labels, and the step4_keys status-object list.
The one computed addition is the runner statistic in the pitch note (`scripts/sn3_bands8b.py`).

**r2 changes from r1 (591d5795).** Scoring only: the motion files `q_table.json`, `maps.json` and `sn3_cs.py` are
byte-identical to r1.
- Nick's round 3b-2:
  - first-jump E ML / MR: adopted as exported;
  - ML first-jump c: reference only;
  - the gap band's top edge is now 3.125 in.
- There is an explicit trigger list. Every other row is reference or no data; none is a trigger.
- Pause, pitch and deadband labels are corrected.
- Reader, scope, IMU-stop and timing rules are added.

**r1 changes from the first issue (cf0b55f9):**
- q(h) is refit with the knee points in map k (section 3).
- The floors are fixed in the world (section 4).
- The current-sense selection rules are robot-observable, and there is a new 8b band set (section 4).
- The limiter steps first, once per net tick (section 2).
- The sim's IN seeds are matched, and the T_end evidence is corrected.
- The replay and PWM-150 verdicts are added (sections 5 and 9).

## 1. Files

| file | sha256 (first 16) | what |
|---|---|---|
| `exports/step4/q_table.json` | 6fe94e38022a1f53 | q(h), root h 0.700-0.900 m, on a 0.5-mm grid (401 rows): h, q_hip, q_knee_left (action units), **hip out counts, knee MAP k** (robot knee out = k - 785 + S[leg]). Clamp h to the range. Also holds the knee S table, the round-trip check, row 3 and the per-leg top pose |
| `exports/step4/maps.json` | eaa10554facf60f6 | count <-> angle per joint TYPE (hip 0..1069 out from the curl switch; knee k = out + 785 - S[leg]), defaults, local slopes. The knee's `valid_counts` is [0, 785], the map's frame. But the plant's knee rod window is [0, 779], and on legs with S > 785 (FR, ML, MR, RL, RR) the curl end has negative k. So clamp k to [0, 779] |
| `exports/step4/step4_keys.json` | 37233ed2a33785eb | section 5's keys (section 2) |
| `exports/step4/sn3_cs.py` | f7d97d7dda86e92d | the shared current-sense function (stdlib only), identical to `scripts/sn3_cs.py` that the sim runs |
| `exports/step4/res0_bands.json` | 5437bc8131afa227 | the residual-0 re-run's bands: the 8b set and its trigger list (`eightb`), the reader and selection rules, the no-data rows, the T_end evidence, the first-jump counts, the per-quantity reference bands. Built by `scripts/sn3_step4_bands_export.py` from `scripts/sn3_res0_read.py` + `scripts/sn3_bands8b.py` |
| `results/step4_res0/RES0.md` | | the re-run: what runs, the band table, the reading |
| `results/step4_replay/STEP4_REPLAY.md` | | the sim-real plant (L1) and the section 2 replay of 12-07, RUN-Q |
| `CHARTER.md`, `HOST_FIXLIST_step4_r1.md` | | the job log; the host's fix list r1 |

The v3 bands file is kept as `results/step4_res0/res0_bands_v3_SUPERSEDED.json`; it is not an export.

## 2. Section 5 keys (`step4_keys.json`)

Which keys carry a status, exactly:
- top level, `{value, status}`: `command_rise_in`, `t_end_s`, `deadband` (deadband also has `units`); `res0_bands` carries a status beside its file and sha;
- nested: `current_sense.G` `{value, status}`, `current_sense.alpha` `{HL, KL, status}`, `current_sense.sim_only.a_type` `{hip, knee, status}`, `current_sense.sim_only.driven_after_T_write_s` `{value, status}`.

Every other key is a plain value.

What each key is used for:
- **8b's motion depends on these (final):** q, maps, knee_switch_count, the knee S, h_start_rule, the limiter keys, goal_hz, command_rise_in, t_end_s, and `row3_gate.top_pose_out_per_leg` / `envelope_hip_max`, which feed the run-on gate.
- **Scoring only (may be re-issued):** res0_bands, the current-sense bands, and the rest of row3_gate.

The keys:
* `joint_names` (24, hw1124 env order) and `action_joint_names` (18): unchanged.
* `knee_switch_count`: **785**.
* Knee S by leg (climb_file.py:88, the runner's table): FL 777, FR 790, ML 792, MR 807, RL 797, RR 812. FR and MR are the boards' pre-swap values, which the run keeps.
  - q_table.json records S. Refuse a runner whose S differs, and refit then.
  - For scale: exchanging FR and MR would move the refit by 0.13 knee and 0.19 hip counts.
* `h0` 0.9134 m, `height_obs_scale` 0.4. h0 is **final**: round 2 kept H19 SH model_5000, and h0 is its encoding.
* `command_rise_in` (2.0, 4.0) (Nick, round 2). The run uses 3.0. Training tables run 22.5-24.0 in.
* `t_end_s` **5.0** (Nick 12-10, re-confirmed in round 3b on the corrected evidence; section 4).
* `limiter_step_first` **true**: the limiter steps once per 0.02-s net tick, with k = 0 at step N's first tick and h_lim_k = min(h_start + 0.005 x 0.02 (k + 1), h_cmd).
  - Posture path (8b): each 9.2-Hz goal tick sends q18 of that tick's h_lim.
  - The network path uses the same order (exported again at DONE).
  - Step-last, min(h_start + 0.005 x 0.02 k, h_cmd), is not used.
* `deadband` 0.25 action units: the spec default (IO-MAP section 2). It passed the pre-GPU teacher test and the corrected-plant re-check. No question to Nick was needed (brief); it was never his decision.
* `floors`: the floor basis (section 4). `drive_pwm_model`: section 6.

## 3. Row 3 (a hard gate): PASS, in one frame

**The fix.** The first issue fed the robot's raw knee OUT counts into the knee map, which takes k = out + 785 - S. q is now refit with every knee point converted, taking S by leg name.
- **Fit:** the belly sits 2.815 in below the rigid hw1124 height of the mean loaded pose (was 3.044). The mean toe reach is u = 0.3707 - 0.2857 (h - 0.8) m (resid sd 3.73 mm).
- **Change:** hips move by under 0.7 count anywhere. Knees move by -9.9..-11.1 k counts (about 1.3°, or 0.1 action units).

The results:
* **At root 0.812 m** (tolerance 15 for hips, 8 for knees). The targets are ROUNDED goal means. The exact means are 543.667 hip, 318.667 knee out, and k 307.833, which give errors of -2.38 / -3.60.
  - hip **541.29** out against the up-6 mean goal 543.7 (err -2.41);
  - knee **k 304.23** against the goals' k-frame mean 307.87 (err -3.64).
  - The same knee check in the OUT frame: the six legs' knee outs average 315.06 against 318.7 (-3.64).
  - The first issue's q read +6.7 in one frame, not the -4.1 it reported.
* **Reproduction check:** the gate point (RUN-SU up 6, 0.812 m) is one of the ten fit points. Refit without it, the errors are -2.54 / -3.99.
* **Knee round trip** (committed with the export): at each of the ten points, q(h)'s knee converted to per-leg outs and averaged, minus the measured six-leg mean.
  - mean -0.27 counts (tolerance ±2);
  - points -5.46..+3.02 (tolerance ±8);
  - pass.
* **At the run's top** (table 23.0 + 3 in, root 0.81915 m):
  - hips 550.16 out, under the 605 envelope;
  - knee k 309.07, giving outs FL 301.07, FR 314.07, ML 316.07, MR 331.07, RL 321.07, RR 336.07 (the run-on gate's input).
* **At h_start** (0.74295 m): hip 450.55, knee k 260.06.
* **First jump** (hover -> q(h_start), out counts; nominal, then the reference range):

  | | FL | FR | ML | MR | RL | RR |
  |---|---|---|---|---|---|---|
  | hip | 168 (159-177) | 125 (115-134) | 196 (186-204) | 108 (98-117) | 147 (137-156) | 96 (87-105) |
  | knee | 54 (45-63) | 41 (33-50) | 62 (53-71) | 36 (27-46) | 48 (39-57) | 32 (23-41) |

  These supersede PLAN section 3 step 3's ASSUMED ranges. The table is rounded; `res0_bands.json -> first_jump_counts` governs.

## 4. The residual-0 bands (re-run v4; Nick's 8b set, rounds 3b and 3b-2)

PLAN section 3's step N with residual 0 in the L1 plant: 16 nominal envs (the robot as fitted) and 112 spread envs (box draws; RES0.md).

**Scope.** The 8b bands hold only at table 23.0 in and a +3.0-in command. At any other table or command, 8b is either reported to Nick unscored or re-banded at the run's table and command. (host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07).)

* **Floor basis** (Nick, round 3a): the L1 fit's floors are fixed in the WORLD. The clearance below the hover toes at table T is fit - (23.5 - T) in, clamped at 0.
  - **At 23.0:** FL 0 (fit -0.27), FR 1.06, ML 2.00, MR 1.63, RL 0.54, RR 0 (fit -0.50). So FL and RR rest on their floors at the hover, with a starting toe load of 0.12 of weight/6.
  - **Spread floors:** the world floor ±25 mm, bounded at the env's own hover toes.
  - **What they are:** the L1 plant's EFFECTIVE floors, not the shop floor. On 12-07 every joint's up 1 ran in the air from the 23.5-in hover, so this does not predict that the robot's toes touch at 23.0. The robot-side rule for step U stays stand_drive's.
* **Step N timing** (step-first): driven ticks k = 0 .. N_end - 1, 0.02 s apart.
  - At 3 in, h_lim reaches h_cmd at tick 761 (15.22 s).
  - N_end = 762 + 250 = 1012, so J0 comes at 20.24 s from the first tick. The rule "(h_cmd - h_start) / rate + T_end from the first tick" (15.24 + 5) is T_end plus one tick after the reach. The T_end evidence counts from 15.24 s.
  - Both sims currently run one more tick (1013, J0 at 20.26 s). This is fixed at the next code touch, not mid-run.
* **Reader rules:**
  - **value:** each c / E row's value is the per-run median over the selected frames;
  - **t:** runs from step N's first T write to step N's end (J0);
  - **tilt change:** in the sim, the change between two single, noise-free states: the state before step N's first tick and the state at J0, in the firmware frame (= -sim). On the robot: END - PRE on 1-s medians, END the second ending at the J0 write, PRE the second ending at step N's first T write (also the runner's stop reference) (host reading, open with Nick (Q-TILT-SCORE));
  - **180-degree rule:** it applies to the network's E 0-4 only. The tilt rows are compared in firmware-frame degrees, not negated;
  - **gate:** sn3_cs.gate(t - the first driven frame of the stretch), the same as `CurrentSense.st[j].g`.
* **Selection rules.** They are robot-observable; the sim's toe load only checks them.
  - **LIFT rows:** gate = 1 and t >= 3.0 s, per joint. For E: either joint of the leg at gate = 1.
  - **FIRST-JUMP c rows:** gate = 1 and t <= 1.0 s. Pooled rows (`c_jump_leftright_pooled`, `c_jump_all_pooled`) take a per-env median over their joints' pooled samples.
  - **FIRST-JUMP E rows:** either joint of the leg at gate > 0 (max of the hip and knee gates > 0) and t <= 1.0 s (Nick 3b-2: adopted as exported).
  - Each row's toe-load check is in `exports/step4/res0_bands.json -> bands.<row>.toe_load_check`.

**8b scores only `eightb.triggers`. Rows under `bands` carry no 8b edges (reference, no data, or a pointer to `eightb.quantities`); none is a trigger.** The triggers (Nick 12-10):

| 8b trigger | nominal (16) | spread p5 .. p95 (112) | 8b band | rule |
|---|---|---|---|---|
| mean typed corner gap (in) | 2.57 .. 2.68 | 3.51 .. 4.47 (min 3.35, max 4.72) | **2.31 .. 3.125** (inclusive) | bottom: nominal min - 0.25 in (3b); top: Nick 3b-2 (the q(h) target + half a ruler step). The typed mean of four corners read to 0.25 in moves in 1/16-in steps: a typed mean <= 2.25 or >= 3.1875 (four-corner sum >= 12.75 in) trips |
| roll change, firmware frame (deg) | +1.47 .. +1.66 | +0.56 .. +1.86 | **+0.56 .. +1.87** | union rule |
| pitch change, firmware frame (deg) | -2.21 .. -1.44 | -5.38 .. +0.57 | **-4.0 .. +0.58** | union rule, cut at the 4° IMU stop (the stop fires first beyond it). 22 % of spread envs (25 of 112) are past -4° at step N's end. On the runner's statistic (1-s medians of max(\|droll\|, \|dpitch\|) > 4), 38 of 112 spread envs (34 %) stop, 0 of 16 nominal (worst d 2.41°); 13 of the 38 would have ended inside the band. Raw 0.1-s samples: 46 of 112 (41 %) cross -4° |
| clamps per run | 0 | 0 | **0** | union rule |
| lift c RRHL / RLHL | 0.87 .. 1.01 / 0.62 .. 0.75 | 0.46 .. 1.45 / 0.34 .. 1.21 | **0.46 .. 1.45 / 0.33 .. 1.22** | union rule, lift selection (loaded samples 100 % / 96 %) |
| lift E 83-88 RR / RL | +0.37 .. +0.51 / +0.12 .. +0.25 | -0.07 .. +0.95 / -0.18 .. +0.71 | **-0.08 .. +0.95 / -0.19 .. +0.72** | union rule, lift selection (loaded 100 % / 96 %) |
| first-jump E ML / MR | -0.50 .. -0.30 / -0.50 .. -0.35 | -0.50 .. -0.23 / -0.50 .. -0.14 | **-0.50 .. -0.22 / -0.50 .. -0.14** | union rule; selection: either joint of the leg at gate > 0 (max of the hip and knee gates > 0) and t <= 1.0 s (80 % / 68 % air samples) |

**The gap band's expected behaviour** (host estimates from the ten fit points, not measurements):
- A healthy robot should read about 2.80-2.84 in (90 % range about 2.55-3.11), so it stays inside about 97 % of the time.
- All 112 box envs are caught with 0.16 in to spare.
- The sim's nominal 2.63 sits low, for three reasons:
  - the plant carries the 12-07 stand-up sag (about 0.16 in);
  - the FL / RR floors are clamped at 23.0 (about 0.12; sim only);
  - servo shortfall (about 0.08).
- q(h) itself predicts about 2.92-2.96.
- A gap trip is not a stop: it goes to Nick (PLAN-DRAFT:77).

Not triggers (reported on the robot run):
- **root rise:** sim only (nominal 2.47-2.59 in; spread p5-p95 3.37-4.34, min 3.17, max 4.64). The robot cannot measure it.
- **corner gaps FL / FR / RL / RR:** do not compare. The tape-mark lever is unknown (Nick 3a: mean gap only).
- **pauses:** no band. Pauses are rare in L1 (no force stall; 0.09 % of starts). Envs with a pause: 1 of 16 nominal (MLKL) and 11 of 112 spread. The per-joint reference bands are [0, 0], except MLKL [0, 1]. Every robot pause goes to Nick as a per-pause list (joint, step-N time, start out -> goal, breakaway or creep, window, re-drives, how and when it cleared) with the counts 'f far-hip of k hip pauses; m pauses in all' ('n/a' when k = 0). Far-hip = a hip breakaway trip whose move started at out > 558 (the 0.5-s window; whole counts, so 559 or more), either direction. A creep trip is never far-hip. A joint still paused at J0 goes to Nick the same way. The sim's 3 far-hip pauses (res0_v4, host reading) are downward corrections at the top: start out 558.39-558.91, goal 550.16, at about 16 s; in whole counts at most 1 of them is far-hip; the hip delay law they trip on was fitted to upward L-150 breakaways only. (Joint at J0: AUDIT-TRAIL 20's 8b half; host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)).
- **first-jump c MLHL / MLKL:** reference only (Nick 3b-2).
  - MLHL: 64 % air; nominal 0.05-0.29, spread p95 0.41.
  - MLKL: 69 % air; nominal 0.00-0.18, spread p95 0.36.
- **the other first-jump rows have no data.** The laptop computes them on the robot run and reports them unscored (Nick 3b: 8b runs without per-leg first-jump air c).
  - FL / FR c and E: FRONT group drop (c ~ 0).
  - E_jump RL / RR: 29 % / 10 % air samples. These are E rows; the gate-1 c rows RLHL / RRHL have 5 % / 0 %.
  - Pooled LEFT/RIGHT: 31 % air (touchdown-dominated).
  - AUDIT-TRAIL 13 names 8b's first jump as the first measurement of the out-direction air law at 150.
- **knee lift-c rows** rest on few gate-1 samples. They are reference only.

**Any trigger out of band (clamps included) is not a stop.** Main reports it to Nick before step 9, and he decides (PLAN-DRAFT:77, which lists rise, tilt change, pauses and E 83-88; clamps are the host's reading).

**A step N that ends early** (the IMU stop, the 10-s pause clear-timeout of PLAN-DRAFT:109, or ERR) goes to Nick with its cause; an IMU stop also counts as an out-of-band tilt. Its gap, roll and lift rows are reported, not scored: the bands were built from full-length runs. The pitch cut follows the runner's step-N IMU rule: the laptop's runner rule of 12-10: NET_IMU_DEG = 4.0; it stops when d = max(|droll|, |dpitch|) > 4.0, strictly, on 1-s medians by time on the laptop's receive clock (at least 5 OK frames); the reference is the trailing 1-s median taken when step N's move is created, before the first T write (logged as step_N_start imu_ref); checked on every engine tick through J0 and the settle; per-joint pauses don't suspend it (stand_drive.py md5 915b0416, L408-410, L464, L2449-2461, L3276-3285, L4010, L4019, the laptop's build of record). (host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07).)

**Out-of-band expectations:** a nominal-like run falls outside none of the scored triggers. A box-like run misses at least the gap band.

**Full detail:** every quantity per joint and per leg, with nominal range, spread p5 / p50 / p95, status and toe-load check, is in `exports/step4/res0_bands.json -> bands`. Those are the reference bands, built by the round-1 rule [min(spread p5, nominal min), max(spread p95, nominal max)].

**T_end evidence** (0.1-s samples, from h_lim reaching h_cmd; `scripts/sn3_res0_read.py`, `last_motion`):
- the last joint motion ends by 2.16 s on the nominal plant (last driven state 1.96 s);
- spread p50 0.66 s, p95 2.35 s;
- 1 of 128 envs (the slowest FLHL draw) is still driving at J0: >= 4.96 s, censored.

Nick kept 5 s.

**IN seeds.** In the sim they now follow the OUT rule: the sim's level at P0 150 at the hanging rod load along IN, - 0.5, x its own U(0.85, 1.15). On the robot, the IN seeds stay at the module defaults (SEED_IN_DEFAULT: C SEEK 150 strokes, P0 150). Step U replaces only the OUT seeds; pass no seeds_in.

## 5. PWM-150 point (SIM-MATCH section 2): verdicts

* **Air half:**
  - **Hips PASS.** The robot's C SEEK 150 hips read 0.05-0.33 against SIM-MATCH's "about 0.1" (FLHL 0.334 the highest).
  - **Knees MISS.** FLKL 0.65, MLKL 0.35, RRKL 1.30.
  - **Cause untested.** The end-stop explanation (the stroke's gate-1 frames include the curl stop) is UNTESTED: `sn3_pwm150.py` removes no end-stop frames.
  - **Nick 12-10 (round 3a):** the knee shortfall is accepted, and knee air c is not an 8b trigger.
  - **Sim side:** the sim has no scored air-c band at 150. ML first-jump c is reference only, and the other first-jump c rows have no data (section 4). The air half passes by construction anyway (AUDIT-TRAIL 22).
* **Loaded half:**
  - **RRHL:** 1 of 2 robot moves is inside the sim lift band 0.46-1.45 (0.66). The other reads 1.5 on 5 gate-1 frames (saturated).
  - **FLHL:** 0.98 / 0.53, against the sim's reference lift band 0.26-1.00 (FLHL is not an 8b trigger).
  - The loaded law at 150 rests on these moves and on 8b's lift triggers (RRHL, RLHL; E RR, RL).

## 6. The shared current-sense function

`sn3_cs.py`, `CurrentSense(*, alpha=None, g=1.5, seeds_out=None, seeds_in=None)` (keyword-only). Its methods:
- `reset()`.
- `set_seed(joint, direction, B, P0)`: direction "out" or "in"; unknown joints raise.
- `update(joint, t, is_, pwm, en) -> float`, called on every frame of that joint's board. Its inputs:
  - **pwm** = pwm_fw = fields 7 - 6 (pwmR - pwmL, + = extend), not pwm_out;
  - **is_** = field 3;
  - **en** = field 4;
  - **t** = the frame's receive time in s.
- `joint_value(joint)`.
- `leg_values(legs=LEGS)` -> E 83 + i = max(hip, knee) - 0.5.
- `constants()`.
- `seed_from_stretch(t, is_, pwm, en, joint, min_frames=20) -> (B0, P0) | None`. It coerces en and pwm as update() does.
  - It raises ValueError on an IN stretch or an unknown joint. The runner then keeps the default OUT seed and logs it.
  - It returns None with fewer than 20 gate-1 frames.

The law:
* alpha HL 0.35, KL 0.60 per joint class; G 1.5 (Nick 12-10).
  - c = clip(0.1 + G u, 0, 1.5);
  - u = (IS_f - B(P)) / B(P);
  - B(P) = B0 (P / P0)^alpha.
* t_d starts at the stretch's first DRIVEN frame (EN 1 and |pwm| >= 60). The gate is g = clip((t_d - 0.10) / 0.30, 0, 1). A frame at |pwm| < 60 inside a move (or EN 0, or a sign flip) ENDS the stretch.
* P is the K-frame mean of |pwm| (the same window as IS_f), not per frame. K = 6, except 8 on RLKL MLKL RRKL MRKL.
* The step-U seed needs at least 20 gate-1 frames; otherwise the default stays. The function has no FRONT factor.
* **Where it departs from the bundle:** t_d's start and the dip rule differ from `m8_shared_fn.py`, and P differs from IO-MAP's per-frame wording. The exported function governs.

**Drive PWM (AUDIT-TRAIL 21).**
- **Robot:** fw3's error is to its T target. The runner's lead servo sets that target to out + dir x L and re-sends it while the joint runs, so fw3 drives at about L.
- **Sim:** it ramps 5 per 10 ms, crossing 60 at 0.234 s after the T write, then holds |PWM| = L where the robot reads L less the travel since the last T line.
- **Robot gate-1 mean |pwm_fw| per move** (fw3 runs, `results/step4_fix_r1/pwm_robot_gate1.json`):
  - L 150: median 147.8 (9 moves; RUN-SU 147.8 over 3 moves);
  - L 110: 103.7 (335 moves; RUN-SU 104.0 over 61 moves).
- **Build:** the robot numbers above are from hallcal-1130 (4746dd19-REV3), the build on the boards per README:21. If 8b runs another build, repeat the gate-1 PWM check on its frames.
- The IS generator and the function share P and the level law, so u and c barely move.

**Caveats.**
- Knee a_type 0.19 is a default, not identified (robot knee u +0.12 against sim -0.11).
- The knee lift-c bands rest on few envs and are not 8b triggers.

**Sim side only:**
- a_type 0.19 for hip and knee (Nick 12-10).
- The driven clock is the robot's measured delay, a pooled median of 0.234 s (n 414; the question said about 0.22 s; Nick 12-10).

## 7. Answers to DATA section 7 (the rest at DONE)

* **Q-RIGHTKNEE:** the maps take knee angles in the LEFT convention for every leg; the runner negates the right knees (FR, MR, RR) for the obs column and the action. They are not pre-negated.
* **Q-ENVELOPE:**
  - hips 175..650;
  - a hip goal above its current out is also <= 755 - L (605 at L 150);
  - knees 175..380.

  This is the sim wrapper's rule; "rising" is judged against the current out.
* **At DONE:** Q-BODYHIP, Q-SCAN, Q-HIST, Q-TILE and Q-N0 come with the golden sequences, and so do AUDIT-TRAIL 7, 12, 19, 20, 22 and 23.
* AUDIT-TRAIL 21 is answered in section 6.

## 8. Nick's decisions (asked in the sn3 job session, 2026-12-10)

* **Round 1:**
  - accept the L1 plant (FLHL@5's stall time and the current-sense residuals documented);
  - the sim's driven clock = the robot's measured 0.234 s;
  - a_type knee = hip = 0.19;
  - alpha HL 0.35 / KL 0.60 and G 1.5;
  - T_end 5 s;
  - the reference band rule [min(spread p5, nominal min), max(spread p95, nominal max)].
* **Round 2:**
  - teacher = closed loop + touchdown ramp;
  - warm start H19 SH model_5000;
  - trainable = backbone + scan + history encoders;
  - the step-5 eval gates;
  - floor offsets fit ±25 mm;
  - equal loss share per phase;
  - command range (2.0, 4.0) in.
* **Round 3a:**
  - world floors, clamped at 0; the range restated as the world floor ±25 mm, bounded at the env's hover toes;
  - corner gaps: mean gap only. Per-corner bands are "do not compare", and the accepted floor fit stands;
  - keep H19 SH;
  - the PWM-150 knee air-c shortfall is accepted and is not an 8b trigger;
  - he was told that q(h) changes (section 3).
* **Round 3b:**
  - T_end stays 5 s on the corrected evidence;
  - the retrain adds a 25 % fitted-plant share, because the fitted cell sits outside the box spread on rise;
  - the step-5 belly gate is scored on nominal + fitted-plant draws;
  - the 8b band set and its selection rules: the gap, tilt, clamp and lift rows above, with the gap top since revised;
  - 8b runs without per-leg first-jump air c, which makes ML / MR first-jump E triggers;
  - L1 is still accepted at the final replay (section 9).
* **Round 3b-2.** The exact question text is in CHARTER.md:
  - first-jump E ML / MR: **adopted as exported**. The rule is either joint of the leg at gate > 0; the edges are ML -0.50..-0.22, MR -0.50..-0.14.
    - He was shown the gate = 1 alternative: ML -0.50..-0.08, MR no data.
    - He was also shown the host's robot check on the 12-07 step-U air uncurls (L 110): median E ML -0.38 / -0.43, MR -0.45 / -0.44.
  - ML first-jump c: **reference only**.
  - gap band top edge: **3.125 in**; the bottom stays 2.31.
  - FYIs noted:
    - pitch past -4°: 22 %, not 14 %;
    - the sim pauses rarely (not "0 by construction");
    - the deadband was never his decision;
    - the 12-07 stand-up's pitch +0.28 / roll +1.30 (1-s medians) lie inside the 8b bands.
  - Told after 3b-2 (the host, 13:31 EST): the 12-07 pitch +0.28 sits 0.30° under the +0.58 top edge; the sim's nominal step N reads -1.9°.

## 9. The section 2 replay at the final settings (verify5) and RUN-Q

* **verify5** = the accepted plant, the 0.234-s clock, a_type 0.19 / 0.19 (`results/step4_replay/verify5_*.json`):
  - **Table rows:** every row passes on medians except FLHL@5's drive ratio, 0.477 (band 0.5-2).
  - **Current-sense medians:** inside ±0.15 on **12 of 18** leg-ups. The misses are ML@4 (one-sided) and RL@4, FL@5, ML@5, MR@5, MR@6 (two-sided, by 0.16-0.19).
  - **Gate time:** inside ±20 % on 6 of 18 (sim/robot ratio median 0.92, p10 0.54, p90 1.38).
  - **Ordering checks:** corners above middles and downs below air both pass.
  - **Nick:** he had accepted L1 on "14 of 18". Told 12 of 18, and gate-time misses 11 -> 12, he kept L1 (round 3b).
* **Independent checks:** the floors, per-leg kv and hip a_type were fitted to this same replay, so RUN-Q's mean rise and the PWM-150 point are the only checks outside the fit.
* **RL@4 miss:** sim -0.09 against robot +0.08, on the 12-07 replay (not a step-N row). RL's lift rows are 8b triggers, so an RL reading near a band edge should be read with this residual in mind.
* **Tilt on the robot's record:** the 12-07 stand-up moved roll +1.30 and pitch +0.28 (1-s medians; IMU pitch +0.25), both inside the 8b bands.
  - The replay does record tilt (replay.json increments d_roll_deg / d_pitch_deg). At 12-07's up 6 the sim reads firmware roll +0.61 / pitch +0.84 (replay_verify5, 8 envs) against the robot's +1.30 / +0.28: same signs, different sizes.
  - The robot's roll moved +0.29 and +0.54° at ups 2-3 with the belly typed on the table.
  - Pitch sits 0.30° under the +0.58 top edge, while the sim's nominal step N reads -1.9°.
  - The procedures differ: per-leg goals at 23.5 on 12-07, against one q(h) pose at 23.0 in 8b.
* **RUN-Q:** pass.
  - sim 0.81 in per up (0.76 over ups 2-5);
  - robot: the typed-gap mean is 0.81 (0.72 without up 1), and the run's summary says 0.85;
  - tolerance ±0.1 in on the mean.
  - Tilt and drive times are not gated.
