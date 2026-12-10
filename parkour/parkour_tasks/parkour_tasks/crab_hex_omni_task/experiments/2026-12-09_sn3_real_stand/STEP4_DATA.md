# DATA sn3 STEP4: the posture map, the maps, row 3, the residual-0 bands, the current-sense function

From the sn3 job (desktop, branch `robot-stand-network-retrain-real`), 2026-12-10. For the laptop's posture-only run
(PLAN step 8b) and its runner (DATA laptop 12-10 section 5). Information only: it starts nothing and asks for no robot
motion. Files are in `exports/step4/` on the job branch (paths below relative to this experiment folder,
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand/`). PROPOSED = Nick has
not OK'd it yet; everything else is measured, settled, or Nick's 12-10 answer (section 8).

## 1. Files

| file | what |
|---|---|
| `exports/step4/q_table.json` | q(h): the re-anchored hw1124 posture map, root h 0.700-0.900 m on a 0.5-mm grid (401 rows: h, q_hip, q_knee_left in action units, hip and knee counts); clamp h to the range; covers h_start 0.743 m and h_cmd 0.819 m at the 23.0-in table (DATA section 6) |
| `exports/step4/maps.json` | count <-> angle per joint TYPE (hip 0..1069 counts out from the curl switch; knee k = out + 785 - S[leg], 0..785), defaults (hip 534.5 counts = -0.0289 rad; knee 389.5 = 0.1968 rad left), local slopes (counts per 0.25 rad) |
| `exports/step4/step4_keys.json` | section 5's keys under section 2's names (below) |
| `exports/step4/sn3_cs.py` | the shared current-sense function (numpy-free stdlib + math; sha256 9e8c63a0...), identical to `scripts/sn3_cs.py` that the sim runs |
| `exports/step4/res0_bands.json` | the residual-0 stream's bands (Nick OK'd 12-10), with definitions |
| `results/step4_res0/RES0.md` | the residual-0 stream: what runs, the band table, the reading |
| `results/step4_replay/STEP4_REPLAY.md` | the sim-real plant (L1) and the section 2 replay of 12-07, RUN-Q, Nick's decisions |
| `CHARTER.md` | the job log |

## 2. Section 5 keys (`step4_keys.json`)

* `joint_names` (24, hw1124 env order): FL/FR/ML/MR/RL/RR `_Body_Hip_RevoluteJoint` and `_Body_CamShaft_RevoluteJoint`
  interleaved per leg, then the six `_Hip_Femur_RevoluteJoint`, then the six `_Femur_Tibia_RevoluteJoint`.
* `action_joint_names` (18): the six `_Body_CamShaft_`, the six `_Hip_Femur_`, the six `_Femur_Tibia_`, legs FL FR ML
  MR RL RR.
* `knee_switch_count`: **785** (the 11-24 FL out-from-curl switch read; CHARTER).
* `h0` 0.9134 m, `height_obs_scale` 0.4: E 15 = (h_lim - h0) / 0.4. h0 lies above q's range; no node has q = 0.
* `command_rise_in`: (2.0, 4.0) PROPOSED (the runner's refusal band; the run uses 3.0). Training tables 22.5-24.0 in.
* `t_end_s`: **5.0** (Nick 12-10). Residual-0: the last joint motion ends 0.46 s (median) after h_lim reaches h_cmd;
  spread p95 1.30 s, max 4.86 s.
* `limiter_step_first`: **false**: tick k drives q18(h_lim) with h_lim = min(h_start + 0.005 x k / 9.2, h_cmd), the
  value before tick k's limiter step; tick 0 drives q18(h_start). `limiter_rate_m_s` 0.005; goal tick 9.2 Hz.
* `deadband`: 0.25 action units (changes only if step 5's pre-GPU smoke fails it).

## 3. Row 3 (a hard gate): PASS

At root 0.812 m q gives hips 540.7 / knees 314.6 counts against the robot's up-6 mean goals 543.7 / 318.7 (error -3.0 /
-4.1; tolerance 15 / 8). At the run's top (table 23.0 + 3 in, root 0.819 m) hips 549.6 / knees 319.4, under the
605 envelope. The map: belly 3.04 in (sd 0.13) below the rigid hw1124 height of the mean loaded pose over ten RUN-SU /
RUN-Q points; mean toe reach u = 0.389 - 0.298 (h - 0.8) m (resid sd 3.7 mm).

## 4. The residual-0 bands (Nick OK'd the bands and the rule 12-10; `res0_bands.json`, table in RES0.md)

PLAN section 3's step N with residual 0 in the sim-real plant (L1 as Nick accepted it 12-10), 16 nominal (the robot as
fitted) + 112 spread envs. Band rule: [min(spread p5, nominal min), max(spread p95, nominal max)].

| 8b trigger quantity | nominal | band |
|---|---|---|
| rise (root, in) | 2.32 | 2.23 .. 4.01 |
| mean corner gap (in) | 2.39 | 2.30 .. 4.13 |
| corner gaps FL / FR / RL / RR (in) | 3.29 / 2.16 / 2.62 / 1.47 | see table |
| top roll change, firmware frame (deg) | +1.38 | +0.49 .. +1.82 |
| top pitch change, firmware frame (deg) | -1.40 | -5.35 .. +1.15 |
| pauses per run | 0 | 0 .. 1 |
| far-hip share of hip pauses | 0 | 0 .. 0.5 (2 hip pauses in 112 spread runs) |
| clamps per run | 0 | 0 |
| first-jump air c, LEFT/RIGHT joints (gate 1) | 0.12 | 0 .. 0.31 |
| first-jump air c, FRONT joints | 0 | 0 (the FRONT group drop with all twelve driven) |
| lift c RRHL / RLHL (gate 1, toe load >= 0.7) | 0.81 / 0.63 | 0.32 .. 1.14 / 0.29 .. 0.98 |
| lift E 83-88 RR / RL | +0.31 / +0.13 | -0.18 .. +0.64 / -0.21 .. +0.48 |

Every quantity, per joint and per leg (pauses, clamps, gate share, air and lift c and E, the first jump in counts),
is in `res0_bands.json`. The L1 plant has no force stall, so the sim pauses about 0.13 per run, against P1's 0.5-2.1
expected trips: a robot run with more pauses than the band is the known gap, not by itself a plant mismatch.

## 5. PWM-150 point (SIM-MATCH section 2; shown to Nick with the level law, adopted 12-10)

Sim band, RRHL's loaded c at L 150: 0.30 .. 1.12 (nominal 0.75). The robot's two loaded L-150 RRHL moves read 0.66
(inside) and 1.5 (above, at C_MAX 1.5). Air c at L 150 (LEFT/RIGHT, gate 1): nominal 0.12, spread median 0.07
(SIM-MATCH: about 0.1); the robot's C SEEK 150 hips read 0.05-0.33.

## 6. The shared current-sense function (DATA section 4)

`sn3_cs.py`, class `CurrentSense(alpha=None, g=G, seeds_out=None, seeds_in=None)`: `reset()`;
`set_seed(joint, direction, B, P0)` (direction "out" / "in"); `update(joint, t, is_, pwm, en) -> float` on every
frame of that joint's board; `joint_value(joint)`; `leg_values(legs=LEGS)` -> E 83 + i = max(hip, knee) - 0.5;
`constants()`; and `seed_from_stretch(t, is_, pwm, en, joint, min_frames=20) -> (B0, P0) | None` for step U.

* alpha per joint CLASS: HL 0.35, KL 0.60 (Nick 12-10; P3 m7 reproduced: hip ratio median 1.13, knee 1.25). G 1.5
  (Nick 12-10). c = clip(0.1 + G u, 0, 1.5); u = (IS_f - B(P)) / B(P); B(P) = B0 (P / P0)^alpha.
* Where t_d starts: the stretch's first DRIVEN frame (EN 1 and |pwm| >= 60); the T write, start delay and ramp to 60
  are not counted. Gate g = clip((t_d - 0.10) / 0.30, 0, 1).
* A frame at |pwm| < 60 inside a move (or EN 0, or a sign flip) ENDS the stretch: filter and clock reset; a sign flip
  starts a new stretch on that frame.
* P is the K-frame mean of |pwm| (the same window as IS_f), not per frame.
* K = 6; 8 on the LEFT/RIGHT knees (RLKL, MLKL, RRKL, MRKL); the FRONT knees use 6.
* Step-U seed: at least 20 gate-1 frames (SEED_MIN_FRAMES), else the default stays.
* No FRONT factor in the function.
* Sim side only (not in the function): a_type 0.19 hip and knee (Nick 12-10); the drive PWM crosses 60 at 0.234 s
  after the T write (Nick 12-10: the robot's measured median, n 414 fw3 moves); the sim's OUT seeds are its own step-U
  measurement (RES0.md).

## 7. Answers to DATA section 7 (the rest at DONE)

* **Q-RIGHTKNEE:** the maps take knee angles in the LEFT convention for every leg; the runner negates the right knees
  (FR, MR, RR) for the obs column and the action. Not pre-negated.
* **Q-ENVELOPE:** "rising" is judged against the current out: a hip goal above its current out is capped at
  min(650, 755 - L) = 605 at L 150; otherwise 650; knees 175..380 (the sim wrapper's rule).
* Q-BODYHIP, Q-SCAN, Q-HIST, Q-TILE and Q-N0 depend on the fine-tune's setup: answered in DONE with the golden
  sequences.

## 8. Nick's decisions so far (asked in the sn3 job session, 2026-12-10)

Accept the L1 plant as fitted (FLHL@5's stall time and the current-sense residuals documented); the sim's driven clock
= the robot's measured 0.234 s; a_type knee = hip = 0.19; alpha HL 0.35 / KL 0.60 per class and G 1.5; the residual-0
bands and their rule; T_end 5 s. Still PROPOSED: the command range (2.0, 4.0) in (round 2 settles the training range).
