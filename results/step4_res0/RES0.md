# sn3 step 4 — the residual-0 stream and its bands (SIM-MATCH section 2), re-run v4

2026-12-10, after the host's fix list r1 (`../../HOST_FIXLIST_step4_r1.md`). Script `scripts/sn3_res0.py` at 7bb27eff,
readers `scripts/sn3_res0_read.py` and `scripts/sn3_bands8b.py`; run `res0_v4` (raw `parkour/outputs/omni_plan/
sn3_real/res0_v4/` in the main checkout, git-ignored); bands `../step4_res0_v4/res0_bands_v4.json`, 8b set
`../step4_res0_v4/bands8b_v4.json`, export `exports/step4/res0_bands.json`. **Supersedes the v3 run and its bands**
(old q, toe-relative floors, default IN seeds, goal-tick limiter); v3's text is in git history.

## What runs (changes from v3 in bold)

PLAN section 3's step N with the residual held at 0: goals = q18(h_lim) from the **refit q(h) (knee points in map k)**,
through the limiter and the L1 lead servo at L 150 on all twelve, the shared current-sense function on the sim's IS
(a_type 0.19 / 0.19, alpha HL 0.35 / KL 0.60, G 1.5, driven clock 0.234 s).

* Start: table 23.0 in, belly on it, joints at the measured hover; **floors fixed in the world from the 23.5-in fit**
  (clearance = fit - 0.5 in at 23.0, clamped at 0: FL and RR rest on their floors, toe load 0.12; Nick 3a); spread
  clearances = the world floor +- 25 mm, bounded at the env's own hover toes.
* Step N: h_start 0.7430 m -> h_cmd 0.8192 m at 0.005 m/s, **h_lim stepped per 0.02-s net tick, step-first**, goal
  ticks 9.2 Hz send q18 of that tick's h_lim; h_lim reaches h_cmd at tick 761 (15.22 s); step N ends
  **(h_cmd - h_start) / rate + T_end = 20.24 s from its first tick** (T_end 5 s, Nick, re-confirmed 3b); J0; 60-s hold.
* 16 nominal (the accepted L1 cell) + 112 spread (the L1 training draws), seed 11.
* Seeds: OUT as the robot's step U measures (v3); **IN seeded the same way** (the sim's level at P0 150 at the hanging
  rod load along IN, - 0.5, x its own U(0.85, 1.15)).
* Drive PWM: held at L once ramped (fw3's error is to the lead target; robot gate-1 means 147.8 at L 150, 103.7 at
  L 110, `../step4_fix_r1/pwm_robot_gate1.json`).

## Bands

Selection rules (robot-observable; the toe load only checks them): t = step-N time from its first T write; lift rows
gate = 1 (E: either joint) and t >= 3.0 s; first-jump c rows gate = 1, first-jump E rows either joint of the
leg at gate > 0 (max of the hip and knee gates > 0), t <= 1.0 s.
"8b band" = Nick's 12-10 set (rounds 3b / 3b-2); only the rows marked TRIGGER are scored in 8b; every other row is reference or no data, none is a trigger;
"reference" = the union rule [min(spread p5, nominal min), max(spread p95, nominal max)]. Units: in, deg
(firmware frame = -sim), counts per run, c and E dimensionless.

| quantity | nominal min .. max | spread p5 .. p95 | 8b band | role | toe-load check |
|---|---|---|---|---|---|
| rise_root_in | +2.47 .. +2.59 | +3.37 .. +4.34 (min 3.17, max 4.64) | sim only | reference |  |
| gap_mean_in | +2.57 .. +2.68 | +3.51 .. +4.47 | [2.31, 3.125] (Nick 3b-2 top) | TRIGGER |  |
| gap_FL_in | +3.63 .. +3.87 | +4.34 .. +5.84 | do not compare | reference |  |
| gap_FR_in | +2.32 .. +2.56 | +3.09 .. +5.06 | do not compare | reference |  |
| gap_RL_in | +2.68 .. +2.92 | +2.98 .. +4.79 | do not compare | reference |  |
| gap_RR_in | +1.41 .. +1.61 | +1.96 .. +3.70 | do not compare | reference |  |
| d_roll_fw_deg | +1.47 .. +1.66 | +0.56 .. +1.86 | [0.56, 1.87] | TRIGGER |  |
| d_pitch_fw_deg | -2.21 .. -1.44 | -5.38 .. +0.57 | [-4.0, 0.58] | TRIGGER |  |
| hold_imu_change_deg | +0.00 .. +0.05 | +0.00 .. +0.04 | reference only | reference |  |
| pauses_total | +0.00 .. +1.00 | +0.00 .. +1.00 | report every pause | reference |  |
| clamps_total | +0.00 .. +0.00 | +0.00 .. +0.00 | [0.0, 0.0] | TRIGGER |  |
| c_lift_RRHL | +0.87 .. +1.01 | +0.46 .. +1.45 | [0.46, 1.45] | TRIGGER | loaded 100% |
| c_lift_RLHL | +0.62 .. +0.75 | +0.34 .. +1.21 | [0.33, 1.22] | TRIGGER | loaded 96% |
| E_lift_RR | +0.37 .. +0.51 | -0.07 .. +0.95 | [-0.08, 0.95] | TRIGGER | loaded 100% |
| E_lift_RL | +0.12 .. +0.25 | -0.18 .. +0.71 | [-0.19, 0.72] | TRIGGER | loaded 96% |
| E_jump_ML | -0.50 .. -0.30 | -0.50 .. -0.23 | [-0.5, -0.22] | TRIGGER | air 80% |
| E_jump_MR | -0.50 .. -0.35 | -0.50 .. -0.14 | [-0.5, -0.14] | TRIGGER | air 68% |
| E_jump_RL | -0.49 .. -0.24 | -0.50 .. -0.02 | no data (air): touchdown_dominated, only 29 % air | no data, reported unscored | air 29% |
| E_jump_RR | -0.50 .. -0.22 | -0.46 .. +0.12 | no data (air): touchdown_dominated, only 10 % air | no data, reported unscored | air 10% |
| c_jump_leftright_pooled | +0.10 .. +0.26 | +0.07 .. +0.37 | no data (air): touchdown_dominated, only 31 % air | no data, reported unscored | air 31% |
| c_jump_all_pooled | +0.03 .. +0.20 | +0.00 .. +0.22 | no data (air): touchdown_dominated, only 23 % air | no data, reported unscored | air 23% |
| c_jump_RRHL | +0.19 .. +0.46 | +0.07 .. +0.77 | no data (air): 0 % air | no data | air 0% |
| c_jump_MLHL | +0.05 .. +0.29 | +0.00 .. +0.41 | reference only | reference | air 64% |
| c_jump_MLKL | +0.00 .. +0.18 | +0.00 .. +0.36 | reference only | reference | air 69% |
| E_lift_FL | +0.10 .. +0.20 | -0.28 .. +0.50 | reference only | reference | loaded 93% |
| E_lift_FR | -0.31 .. -0.08 | -0.50 .. +0.22 | reference only | reference | loaded 86% |
| E_lift_ML | -0.50 .. +0.18 | -0.37 .. +0.60 | reference only | reference | loaded 75% |
| E_lift_MR | -0.08 .. -0.07 | -0.44 .. +0.36 | reference only | reference | loaded 95% |

Pooled: pauses per start nominal 0.0006 / spread
0.0010; hip pauses nominal 0,
spread 4 (far-hip share of hip pauses 0.75; nominal 0 of 0 = n/a);
plant stops 0.

## Reading

* **Two regimes on height.** Nominal ROOT rise 2.47-2.59 in (the host's estimate 2.5-2.7); the box spread's root rise
  3.17-4.64 (p5-p95 3.37-4.34; none below 3.0); MEAN GAP nominal 2.57-2.68, box 3.35-4.72 (p5-p95 3.51-4.47). The
  fitted cell sits at the box's corner (kv at row 11's lower bound, play and mass at their maxima). 8b bands the mean
  typed gap on [nominal min - one ruler step, 3.125] (Nick 3b-2: the sim's nominal sits low by its plant's sag, the
  clamped FL / RR floors and servo shortfall; q(h) predicts ~2.92-2.96); the retrain adds a 25 % fitted-plant share.
* **Tilt.** Sim nominal at 23.0 with one q(h) pose: roll +1.56 / pitch -1.91 deg (v3 read roll +1.38 on the old
  floors). Robot 12-07 at 23.5 with per-leg goals: roll +1.30 / pitch +0.28 (1-s medians); different table and procedure, both inside
  the 8b bands. Pitch's union reached -5.38; below -4 deg the robot's IMU stop fires first: 25 of 112 spread envs (22 %)
  end step N past -4; on the runner's statistic (1-s medians) 38 (34 %) stop, 13 of them would have
  ended inside the band; raw 0.1-s samples: 41 % cross; 0 of 16 nominal (worst 2.41).
* **First jump has no air data.** With the world floors FL and RR start on their floors and the rest touch down near
  the gate's opening (~0.63 s after the T write): RL 29 %, RR 10 %, pooled LEFT/RIGHT 31 % of the selected samples are
  in the air (E rows; the gate-1 c rows RLHL / RRHL 5 % / 0 %); FRONT rows read ~0 (group drop). ML / MR first-jump E
  are triggers (either joint at gate > 0; Nick 3b-2 adopted them as exported); ML hip / knee first-jump c have air data (64 / 69 %)
  and stay reference only (Nick 3b-2). The no-data rows are computed on the robot run and reported unscored.
* **T_end evidence** (from h_lim reaching h_cmd): last motion nominal max 2.16 s
  (last driven state 1.96 s); spread p50 0.66,
  p95 2.35 s; 1 of 128
  envs still driving at J0 (censored at >= 4.96 s). Nick kept 5 s.
* **Pauses.** Rare in L1 (no force stall): about 0.1 % of starts; envs with a pause 1 of 16 nominal (MLKL) and 11 of
  112 spread; per-joint reference bands [0, 0] except MLKL [0, 1] (PLAN expects 0.5-2.1 trips per robot run). Every
  robot pause, including a joint paused at J0 (host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)), goes to Nick as a per-pause list with 'f far-hip of k hip pauses; m in all'.
* **IN seeds** now follow the OUT rule; IN-moving driven samples are a small share of step N, so the 8b bands barely
  move; the retrain's knee IN corrections get the matched level.
