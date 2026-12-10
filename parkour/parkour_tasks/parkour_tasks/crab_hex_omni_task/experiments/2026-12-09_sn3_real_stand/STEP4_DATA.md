# DATA sn3 STEP4 (re-issue r1): the posture map, the maps, row 3, the residual-0 bands, the current-sense function

From the sn3 job (desktop, branch `robot-stand-network-retrain-real`), 2026-12-10, re-issued after the host's fix list
r1 (`HOST_FIXLIST_step4_r1.md`). For the laptop's posture-only run (PLAN step 8b) and its runner (DATA laptop 12-10
section 5). Information only: it starts nothing and asks for no robot motion. Files are in `exports/step4/` on the job
branch (paths relative to `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand/`).
Every value here is measured, settled, or Nick's answer (section 8); nothing is PROPOSED.

**What changed since the first issue (cf0b55f9):**
- q(h) is refit with the knee points in map k (section 3).
- The floors are fixed in the world (section 4).
- The current-sense selection rules are robot-observable, and there is a new 8b band set (section 4).
- The limiter steps first, once per net tick (section 2).
- The IN seeds are matched, and the T_end evidence is corrected.
- The replay and PWM-150 verdicts are added (sections 5 and 9).

Every file below changed except `maps.json`.

## 1. Files

| file | sha256 (first 16) | what |
|---|---|---|
| `exports/step4/q_table.json` | 6fe94e38022a1f53 | q(h), root h 0.700-0.900 m, 0.5-mm grid (401 rows): h, q_hip, q_knee_left (action units), **hip out counts, knee MAP k** (robot knee out = k - 785 + S[leg]); clamp h to the range. Also holds the knee S table, the round-trip check, row 3 and the per-leg top pose |
| `exports/step4/maps.json` | eaa10554facf60f6 | count <-> angle per joint TYPE (hip 0..1069 out from the curl switch; knee k = out + 785 - S[leg]), defaults, local slopes. Knee `valid_counts` is [0, 785] (the map's frame), but the plant's knee rod window is [0, 779], and on legs with S > 785 (FR, ML, MR, RL, RR) the curl end has negative k: clamp k to [0, 779] |
| `exports/step4/step4_keys.json` | f240aeb46f04bf8a | section 5's keys (section 2) |
| `exports/step4/sn3_cs.py` | f7d97d7dda86e92d | the shared current-sense function (stdlib only), identical to `scripts/sn3_cs.py` that the sim runs |
| `exports/step4/res0_bands.json` | 488f4e5193d8e5aa | the residual-0 re-run's bands: Nick's 8b set (`eightb`), the selection rules, the no-data rows, the T_end evidence, the per-quantity reference bands |
| `results/step4_res0/RES0.md` | | the re-run: what runs, the band table, the reading |
| `results/step4_replay/STEP4_REPLAY.md` | | the sim-real plant (L1) and the section 2 replay of 12-07, RUN-Q |
| `CHARTER.md`, `HOST_FIXLIST_step4_r1.md` | | the job log; the host's fix list |

## 2. Section 5 keys (`step4_keys.json`)

`command_rise_in`, `t_end_s` and `deadband` are `{value, status}` objects; every other key is a plain value.
- **8b's motion depends on** (final): q, maps, knee_switch_count, the knee S, h_start_rule, the limiter keys, goal_hz, command_rise_in and t_end_s.
- **Scoring only** (may be re-issued): res0_bands, the current-sense bands, row3_gate.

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
* `deadband` 0.25 action units (Nick, round 2; re-checked on the corrected plant).
* `floors`: the floor basis (section 4). `drive_pwm_model`: section 6.

## 3. Row 3 (a hard gate): PASS, in one frame

**The fix.** The first issue fed the robot's raw knee OUT counts into the knee map, which takes k = out + 785 - S. q is now refit with every knee point converted, taking S by leg name.
- **Fit:** the belly sits 2.815 in below the rigid hw1124 height of the mean loaded pose (was 3.044). The mean toe reach is u = 0.3707 - 0.2857 (h - 0.8) m (resid sd 3.73 mm).
- **Change:** hips move by under 0.7 count anywhere. Knees move by -9.9..-11.1 k counts (about 1.3°, or 0.1 action units).

The results:
* **At root 0.812 m** (tolerance 15 for hips, 8 for knees):
  - hip **541.29** out against the up-6 mean goal of 543.7 (err -2.41);
  - knee **k 304.23** against the goals' k-frame mean of 307.87 (err -3.64).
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

## 4. The residual-0 bands (re-run v4; Nick adopted the 8b set 12-10, round 3b)

PLAN section 3's step N with residual 0 in the L1 plant: 16 nominal envs (the robot as fitted) and 112 spread envs (RES0.md).

* **Floor basis** (Nick, round 3a): the L1 fit's floors are fixed in the WORLD. The clearance below the hover toes at table T is fit - (23.5 - T) in, clamped at 0.
  - **At 23.0:** FL 0 (fit -0.27), FR 1.06, ML 2.00, MR 1.63, RL 0.54, RR 0 (fit -0.50). So FL and RR rest on their floors at the hover, with a starting toe load of 0.12 of weight/6.
  - **Spread floors:** the world floor ±25 mm, bounded at the env's own hover toes.
  - **What they are:** the L1 plant's EFFECTIVE floors, not the shop floor. On 12-07 every joint's up 1 ran in the air from the 23.5-in hover, so this does not predict that the robot's toes touch at 23.0. The robot-side rule for step U stays stand_drive's.
* **Step N** ends (h_cmd - h_start) / rate + T_end after its first tick: 15.24 + 5 = 20.24 s.
* **Selection rules.** They are robot-observable; the sim's toe load only checks them. t = step-N time from its first T write; gate = the shared function's gate of the joint.
  - **LIFT rows:** gate = 1 and t >= 3.0 s, per joint or per leg. For E, either joint of the leg at gate 1.
  - **FIRST-JUMP rows:** gate = 1 (E: gate > 0) and t <= 1.0 s.
  - **Pooled rows** (`c_jump_leftright_pooled`, `c_jump_all_pooled`): a per-env median over their joints' pooled samples.
  - Each row's toe-load check is in `res0_bands.json -> bands.<row>.toe_load_check`.

**The 8b band set (Nick 12-10):**

| 8b quantity | nominal (16) | spread p5 .. p95 (112) | 8b band | rule |
|---|---|---|---|---|
| mean typed corner gap (in) | 2.57 .. 2.68 | 3.51 .. 4.47 | **2.31 .. 2.93** | nominal ±0.25 in (ruler step); the robot is expected nominal-like |
| root rise (in) | 2.47 .. 2.59 | 3.37 .. 4.34 | sim only | the robot cannot measure it |
| corner gaps FL / FR / RL / RR | | | do not compare | the tape-mark lever is unknown (Nick 3a: mean gap only) |
| roll change, firmware frame (deg) | +1.47 .. +1.66 | +0.56 .. +1.86 | **+0.56 .. +1.87** | union rule |
| pitch change, firmware frame (deg) | -2.21 .. -1.44 | -5.38 .. +0.57 | **-4.0 .. +0.58** | union rule cut at the 4° IMU stop (beyond it the stop fires first; 14 % of spread envs) |
| clamps per run | 0 | 0 | **0** | union rule |
| pauses | 0 | 0 .. 1 per run | none | L1 has no force stall, so the bands are [0, 0] by construction; every robot pause goes to Nick with its far-hip share |
| lift c RRHL / RLHL | 0.87 .. 1.01 / 0.62 .. 0.75 | 0.46 .. 1.45 / 0.34 .. 1.21 | **0.46 .. 1.45 / 0.33 .. 1.22** | union rule, lift selection (loaded samples 100 % / 96 %) |
| lift E 83-88 RR / RL | +0.37 .. +0.51 / +0.12 .. +0.25 | -0.07 .. +0.95 / -0.18 .. +0.71 | **-0.08 .. +0.95 / -0.19 .. +0.72** | union rule, lift selection (loaded 100 % / 96 %) |
| first-jump E ML / MR | -0.50 .. -0.30 / -0.50 .. -0.35 | -0.50 .. -0.23 / -0.50 .. -0.14 | **-0.50 .. -0.22 / -0.50 .. -0.14** | union rule, first-jump selection (80 % / 68 % air samples) |
| first-jump air c, per leg and pooled | | | **no data** | FL, FR: FRONT group drop (c ~ 0); RL 29 %, RR 10 %, pooled LEFT/RIGHT 31 % air samples: touchdown-dominated. Nick: 8b runs without per-leg first-jump air c |

Notes on the table:
- **Reference rows with air data** (not 8b triggers): first-jump c MLHL (64 % air; nominal 0.05-0.29, spread p95 0.41) and MLKL (69 %; nominal 0.00-0.18, spread p95 0.36).
- **Out-of-band expectations:** a nominal-like run falls outside none of the scored bands. A box-like run misses at least the gap band by construction, because the box rises about 1 in more.
- **Knee lift-c bands** rest on few gate-1 samples and are not 8b triggers.
- **Full detail:** every quantity per joint and per leg, with nominal range, spread p5 / p50 / p95, status and toe-load check, is in `res0_bands.json -> bands`. The reference rule there is [min(spread p5, nominal min), max(spread p95, nominal max)].

**T_end evidence** (from h_lim reaching h_cmd, 0.1-s samples; computed by `scripts/sn3_res0_read.py`, `last_motion`):
- the last joint motion ends by 2.16 s on the nominal plant (last driven state 1.96 s);
- spread p50 0.66 s, p95 2.35 s;
- 1 of 128 envs (the slowest speed draw) is still driving at J0: >= 4.96 s, censored.

Nick kept 5 s.

**IN seeds** now follow the OUT rule: the sim's level at P0 150 at the hanging rod load along IN, - 0.5, x its own U(0.85, 1.15). IN-moving driven samples are a small share of step N.

## 5. PWM-150 point (SIM-MATCH section 2): verdicts

* **Air half:**
  - **Hips PASS.** The robot's C SEEK 150 hips read 0.05-0.33 against SIM-MATCH's "about 0.1" (FLHL 0.334 the highest).
  - **Knees MISS.** FLKL 0.65, MLKL 0.35, RRKL 1.30.
  - **Cause untested.** The end-stop explanation (the stroke's gate-1 frames include the curl stop) is UNTESTED: `sn3_pwm150.py` removes no end-stop frames.
  - **Nick 12-10 (round 3a):** the knee shortfall is accepted, and knee air c is not an 8b trigger.
  - **Sim side:** the sim no longer has a robot-observable air band at 150, since the first-jump rows have no air data (section 4). The air half passes by construction anyway (AUDIT-TRAIL 22).
* **Loaded half:**
  - **RRHL:** 1 of 2 robot moves is inside the sim lift band 0.46-1.45 (0.66). The other reads 1.5 on 5 gate-1 frames (saturated).
  - **FLHL:** 0.98 / 0.53, against the sim's reference lift band 0.27-1.00.
  - The loaded law at 150 rests on these moves and 8b's first jump.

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
- `seed_from_stretch(t, is_, pwm, en, joint, min_frames=20) -> (B0, P0) | None`. It now checks that the stretch moves the joint OUT, and coerces en and pwm as update() does.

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
- 8b runs fw3 hallcal-1130 (4746dd19-REV3).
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
  - T_end 5 s.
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
  - the 8b band set and selection rules above;
  - 8b runs without per-leg first-jump air c;
  - L1 is still accepted at the final replay (section 9).

## 9. The section 2 replay at the final settings (verify5) and RUN-Q

* **verify5** = the accepted plant, the 0.234-s clock, a_type 0.19 / 0.19 (`results/step4_replay/verify5_*.json`):
  - **Table rows:** every row passes on medians except FLHL@5's drive ratio, 0.477 (band 0.5-2).
  - **Current-sense medians:** inside ±0.15 on **12 of 18** leg-ups. The misses are ML@4 (one-sided) and RL@4, FL@5, ML@5, MR@5, MR@6 (two-sided, by 0.16-0.19).
  - **Gate time:** inside ±20 % on 6 of 18 (sim/robot ratio median 0.92, p10 0.54, p90 1.38).
  - **Ordering checks:** corners above middles and downs below air both pass.
  - **Nick:** he had accepted L1 on "14 of 18". Told 12 of 18, and gate-time misses 11 -> 12, he kept L1 (round 3b).
* **Independent checks:** the floors, per-leg kv and hip a_type were fitted to this same replay, so RUN-Q's mean rise and the PWM-150 point are the only checks outside the fit.
* **RL up-4 offset:** sim -0.09 against robot +0.08. It sits next to the lift bands.
* **RUN-Q:** pass.
  - sim 0.81 in per up (0.76 over ups 2-5);
  - robot: the typed-gap mean is 0.81 (0.72 without up 1), and the run's summary says 0.85;
  - tolerance ±0.1 in on the mean.
  - Tilt and drive times are not compared.
