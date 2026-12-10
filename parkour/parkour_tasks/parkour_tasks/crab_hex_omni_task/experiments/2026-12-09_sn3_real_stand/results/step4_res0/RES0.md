# sn3 step 4 — the residual-0 stream and its bands (SIM-MATCH section 2)

2026-12-10. Script `scripts/sn3_res0.py`, reader `scripts/sn3_res0_read.py`; run `res0_v3` (raw:
`parkour/outputs/omni_plan/sn3_real/res0_v3/` in the main checkout, git-ignored); bands `res0_bands.json` (also
`exports/step4/res0_bands.json`). Plant A15+B_hw1124 via the command env (realized in the run record), H19 env file.

## What runs

PLAN section 3's step N with the residual held at 0: goals = q18(h_lim) from the re-anchored hw1124 q(h)
(`exports/step4/q_table.json`), through the limiter, the L1 lead servo (envelope clamp, skip zone 6, row 8 delays,
row 9 coast, row 10's no-progress pause, re-drive 1.0 s, plant stop at 10 s) at L 150 on all twelve, the shared
current-sense function on the sim's IS (row 20, a_type 0.19 / 0.19, alpha HL 0.35 / KL 0.60, G 1.5, driven clock
0.234 s).

* Start: table 23.0 in, belly on it, joints at the measured hover (RUN-SU stand_zero), floors under the toes at the
  fitted clearances; settle 1.1 s.
* Step N: h_lim = h_start = table + 0.15875 m = 0.7430 m root, ramping 0.005 m/s to h_cmd = table + 3 in belly =
  0.8192 m (reached at 15.3 s); goal tick 9.2 Hz; tick k drives q18(h_lim) with h_lim before that tick's limiter step
  (**limiter_step_first = False**: tick 0 drives q18(h_start)); **T_end = 5 s** after h_lim reaches h_cmd (PROPOSED);
  then J0 and the 60-s hold at PWM 0.
* 128 envs: 16 nominal = the accepted L1 cell (159.3 kg, play 7 mm, kv 4.0 4.0 4.0 4.0 4.0 5.5 kN/m, clearances
  0.24 1.56 2.50 2.13 1.04 0.00 in, tilt 2.6 deg FL/FR up and 0 roll, homes 0, the hover exactly, the robot's own L-150
  loaded speeds); 112 spread = the L1 training draws (mass U(128, 159.3), kv U(4, 8) kN/m and play U(0, 7) mm per leg,
  clearance = fit + U(-25, 25) mm >= 0, hover + U(-10, 10) counts, homes U(-3, 3) hips / U(-20, 5) knees, tilt
  U(1.5, 3.5) pitch / U(-1, 1) roll, rows 5-6 speeds, B_j(100) U(6, 14), a_type x U(0.7, 1.3), seed error
  x U(0.85, 1.15)).
* The function's OUT seeds are what the robot's step U measures (PLAN section 3 step 2): the plant's level for a
  single-joint uncurl at L 110 with the legs hanging (the rod force at the hover through a_type), less the integer IS
  frames' floor bias (about 0.5 count), times the seed error; IN seeds default. With the plant's continuous level as
  the seed (runs v1/v2), air c read about 0 on every joint; with the step-U rule, LEFT/RIGHT air c reads about 0.1, as
  SIM-MATCH's PWM-150 point requires.

## Bands

PROPOSED band = [min(spread p5, nominal min), max(spread p95, nominal max)] (ASSUMED rule; Nick OKs). Units: inches,
degrees (firmware frame = -sim), counts; c and E unitless; gate share = fraction of step-N time with gate = 1.
Corner gaps in robot layout (the sim's corner order mapped by the measured front / left signs).

| quantity | nominal median | spread p5 / p50 / p95 | PROPOSED band |
|---|---|---|---|
| rise_root_in | 2.32 | 3.09 / 3.64 / 4.01 | 2.23 .. 4.01 |
| gap_mean_in | 2.39 | 3.26 / 3.76 / 4.13 | 2.30 .. 4.13 |
| gap_FL_in | 3.29 | 3.85 / 4.81 / 5.60 | 3.15 .. 5.60 |
| gap_FR_in | 2.16 | 2.77 / 3.87 / 4.78 | 2.06 .. 4.78 |
| gap_RL_in | 2.62 | 2.68 / 3.63 / 4.60 | 2.42 .. 4.60 |
| gap_RR_in | 1.47 | 1.74 / 2.69 / 3.50 | 1.35 .. 3.50 |
| d_roll_fw_deg | 1.38 | 0.49 / 1.16 / 1.82 | 0.49 .. 1.82 |
| d_pitch_fw_deg | -1.40 | -5.35 / -2.51 / 1.15 | -5.35 .. 1.15 |
| hold_imu_change_deg | 0.03 | 0.00 / 0.01 / 0.04 | 0.00 .. 0.07 |
| pauses_total | 0.00 | 0.00 / 0.00 / 1.00 | 0.00 .. 1.00 |
| redrives_total | 0.00 | 0.00 / 0.00 / 0.00 | 0.00 .. 0.00 |
| clamps_total | 0.00 | 0.00 / 0.00 / 0.00 | 0.00 .. 0.00 |
| starts_total | 102.50 | 89.55 / 102.00 / 114.00 | 89.55 .. 114.00 |
| gate_share_FL | 0.33 | 0.08 / 0.15 / 0.68 | 0.08 .. 0.68 |
| gate_share_FR | 0.08 | 0.04 / 0.06 / 0.28 | 0.04 .. 0.28 |
| gate_share_ML | 0.07 | 0.07 / 0.09 / 0.26 | 0.07 .. 0.26 |
| gate_share_MR | 0.04 | 0.02 / 0.04 / 0.31 | 0.02 .. 0.31 |
| gate_share_RL | 0.16 | 0.06 / 0.11 / 0.57 | 0.06 .. 0.57 |
| gate_share_RR | 0.17 | 0.03 / 0.08 / 0.37 | 0.03 .. 0.37 |
| E_air_ML | -0.40 | -0.50 / -0.46 / -0.24 | -0.50 .. -0.24 |
| E_air_MR | -0.40 | -0.50 / -0.46 / -0.22 | -0.50 .. -0.22 |
| E_air_RL | -0.47 | -0.50 / -0.50 / -0.39 | -0.50 .. -0.33 |
| E_lift_FL | 0.10 | -0.30 / -0.02 / 0.37 | -0.30 .. 0.37 |
| E_lift_FR | -0.21 | -0.50 / -0.28 / 0.15 | -0.50 .. 0.15 |
| E_lift_ML | 0.00 | -0.19 / 0.13 / 0.56 | -0.19 .. 0.56 |
| E_lift_MR | - | -0.31 / 0.01 / 0.32 | -0.31 .. 0.32 |
| E_lift_RL | 0.12 | -0.21 / 0.11 / 0.48 | -0.21 .. 0.48 |
| E_lift_RR | 0.31 | -0.18 / 0.20 / 0.64 | -0.18 .. 0.64 |
| c_lift_RRHL | 0.81 | 0.32 / 0.70 / 1.14 | 0.32 .. 1.14 |
| c_lift_RLHL | 0.62 | 0.29 / 0.62 / 0.98 | 0.29 .. 0.98 |
| pwm150_RRHL_loaded_c | 0.75 | 0.30 / 0.65 / 1.12 | 0.30 .. 1.12 |
| pwm150_air_c_leftright | 0.12 | 0.00 / 0.07 / 0.31 | 0.00 .. 0.31 |
| first_jump_FLHL_counts | 167.52 | 158.59 / 166.32 / 176.67 | 158.59 .. 176.67 |
| first_jump_FRHL_counts | 124.52 | 115.26 / 125.88 / 134.03 | 115.26 .. 134.03 |
| first_jump_MLHL_counts | 195.52 | 186.16 / 195.61 / 204.46 | 186.16 .. 204.46 |
| first_jump_MRHL_counts | 107.52 | 98.05 / 106.42 / 116.55 | 98.05 .. 116.55 |
| first_jump_RLHL_counts | 146.52 | 137.23 / 145.93 / 155.71 | 137.23 .. 155.71 |
| first_jump_RRHL_counts | 95.52 | 86.58 / 94.79 / 104.88 | 86.58 .. 104.88 |
| first_jump_FLKL_counts | 64.84 | 55.60 / 64.93 / 73.89 | 55.60 .. 73.89 |
| first_jump_FRKL_counts | 51.84 | 43.51 / 53.36 / 61.14 | 43.51 .. 61.14 |
| first_jump_MLKL_counts | 72.84 | 63.72 / 72.63 / 81.47 | 63.72 .. 81.47 |
| first_jump_MRKL_counts | 46.84 | 38.13 / 49.48 / 56.51 | 38.13 .. 56.51 |
| first_jump_RLKL_counts | 58.84 | 49.32 / 58.38 / 67.65 | 49.32 .. 67.65 |
| first_jump_RRKL_counts | 42.84 | 33.60 / 42.98 / 51.48 | 33.60 .. 51.48 |

Pooled: pauses per start 0.06 % nominal (1 in 1628 starts) / 0.13 % spread (2 in 1524); 16 pauses in 128 runs
(0.125 per run); far-hip share 0 nominal / 0.5 spread (1 of 2 hip pauses); re-drives 0; plant-driven stops 0;
clamps 0 (the top hip goal is 549.6 counts, under 605). Starts per run about 102, against P1's 87 loaded ramp starts
+ 12 for the first jump.

First-jump air c, pooled over gate-1 air frames (most toes touch down 0.5-1.2 s into step N, before the 0.4-s gate
opens, so few envs have air frames): MLHL 0.07 (119 envs), MRHL 0.13 (104), RLHL 0.11 (53), MLKL 0.06, MRKL 0.07,
RLKL 0.06; FRHL 0.00 (78 envs) and FRKL 0.00: the FRONT group drop with all twelve driven (row 20); FLHL, FLKL, RRHL,
RRKL have almost none (FL and RR touch down first).

## Reading

* **Nominal (the robot as fitted) rises 2.3 in, the spread 3.1-4.0 in.** The fitted plant sits at the soft, heavy edge
  of the L1 ranges (STEP4_REPLAY.md 3b), so the robot-like run sags most: PLAN section 0's "about 2-3 in".
* **Tilt:** the nominal body rolls +1.4 deg and pitches -1.4 deg (firmware frame) over step N; across the spread the
  pitch change spans -5.4..+1.1 deg, wider than PLAN section 3's 4-deg IMU stop on some draws: residual 0 does not
  level the body (the level gate's control, PLAN step 5). Hold: under 0.1 deg change over the 60 s.
* **Pauses:** the L1 plant has no force stall (PLAN's known gap); only the row 8 delay draws trip, so the sim pauses
  about 0.13 per run, against P1's 0.5-2.1 expected trips per run. The step-5 smoke reports the rate again.
* **Gate share:** FL is the most driven leg (median 0.33 nominal), MR the least (0.04).
* **PWM-150 point:** the sim's RRHL loaded c at L 150 spans 0.30-1.12 (nominal 0.75). The robot's two loaded L-150
  RRHL moves read 0.66 (inside) and 1.5 (above, at C_MAX). Air c at L 150 on LEFT/RIGHT: nominal 0.12, spread
  p50 0.07 (SIM-MATCH: about 0.1); the robot's C SEEK 150 hips read 0.05-0.33 (`../step4_replay/pwm150_robot.json`).
