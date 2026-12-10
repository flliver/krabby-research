# sn3 step 4 — the sim-real plant (SIM-MATCH L1) and the §2 replay of the 12-07 stand-up

Status 2026-12-10 08:50: Nick accepted the L1 plant (section 5); RUN-Q passes (section 7). Earlier (01:35): **the §2 table passes at the soft edge of the stated ranges except one stall-driven joint-up on
the band edge (FLHL@5, 0.46-0.50 of the robot's time); with per-leg spring kv (inside row 11's 4-8 kN/m) the
current-sense medians match on 14 of 18 leg-ups, and gate time fails +-20 %. Brief §5 stop: Nick decides (section 6).**

Raw runs (git-ignored): `parkour/outputs/omni_plan/sn3_real/replay_*` in the main checkout (`replay.json`,
`cs_series.npz`, `kit.log`). Small results are copied here.

## 1. What was built (scripts/)

| file | what |
|---|---|
| `sn3_wrapper.py` | L1 lead servo in robot out counts (rows 4-10): envelope, skip bands, per-joint air / loaded speeds, start delays, coast regimes, no-progress pause rule, PWM ramp, `driven` = T write + 0.12 s (row 20) |
| `sn3_kit.py` | the Kit scene: H19 eval env on plant A15+B_hw1124 (this checkout's USD), tilted kinematic table, six per-leg floor pads, per-env mass, per-env slop override, encoder-exact start pose, corner gaps, F_m / F_rated |
| `sn3_replay.py` | the §2 replay (open loop, RUN-SU's CLIMB-SU goals and per-increment L), with the IS chain recorded |
| `sn3_replay_read.py` | §2 table scorer (rows on the median over reps) |
| `sn3_floor_fit.py`, `sn3_joint_fit.py` | the row-17 floor fit (gaps + tilt), and floors + a_type (gaps + tilt + per-leg hip load) |
| `sn3_is.py` | IS generator (row 20 / CS-FEED §4) + the shared function batched in torch (frame-for-frame equal to `sn3_cs.py`, max diff 7.5e-5, float32) |
| `sn3_cs_trace.py` | per-leg E 83-88 trace statistics, robot (frames_joint through `sn3_cs`) vs sim (npz), identical definitions |
| `sn3_pwm150.py` | the PWM-150 point, robot side |
| `kit_run.sh` | launcher: single-Isaac guard, disk / DDC rule, env stripped, MemoryMax 45G scope, timeout |

Import trap (host update 2): each run records `import_roots`; `parkour_isaaclab`, `parkour_tasks`, `parkour_actions` and
`slop_dr` all resolve to this worktree (the shared checkout's .pth entries are dropped from sys.path before import;
`verify2_run_record_head.txt`). Plant: realised env = the H19 eval env (31 keys) with KRABBY_HEX_USD_PATH -> this
checkout's byte-identical USD, plus the slop allocation knobs; the encoder round-trip at the start is exact (hip
6e-6 deg, knee 1.3e-5 deg).

L1 build decisions (mine, not in SIM-MATCH verbatim): (1) speed ramps from air to loaded between load fraction 0.15
and 0.7 (the coast regimes' bounds; row 5 says "when loaded"); (2) the replay feeds each joint the robot's own loaded
speed at the increment's L (median of RUN-SU ups 4-6 moves at that L) and its up-1 air speed, clamped into rows 5-6;
(3) per-leg floors are pads 1.0 in below each toe at the settled hover plus the fitted clearance; (4) home offsets 0 and
TOE off in the replay (the floors absorb toe height).

## 2. The §2 table

Robot (computed from the bundle by `sn3_replay_read.robot_reference`): lift-off up 4; top gap 2.1875 in; tilt change
roll +1.32 / pitch +0.28 deg (belly_gaps IMU: +1.33 / +0.25); skips up 2: 4, up 3: 1; drive_s per joint ups 4-6 with
the three H-stopped records replaced by SIM-MATCH's motor-on times.

Plant grid (sens1, 288 envs): kv {4,5,6,8} kN/m x mass {128, 143.6, 159.3} kg x play {0, 3.5, 7} mm, with flat 1.0 in
clearance and per-leg +1 in designs. **Only the soft cells can be fitted: kv 4000 (row 11's lower bound) with play
3.5-7 mm.** Stiffer cells (kv >= 6000 or play 0) put most floors at the 2.5 in bound and still miss the gaps (fit cost
>= 180 vs 2.7-17 for the soft cells). With the flat 1.0 in floors of the spec ("toes ~1 in clear") the sim lifts one
increment early (gap 1.38 in after up 4 vs 0.19) and pitches 2.65 deg where the robot moved 0.28.

Best cell, kv 4000 N/m, mass 159.3 kg, play 3.5 mm, fitted clearances FL FR ML MR RL RR = 1.84 2.26 2.50 0.88 0.84
1.83 in (mean 1.69; ML at the 2.5 bound I set):

| row | robot | band | verify2 (n 6) | verify3 (n 8, other seeds) |
|---|---|---|---|---|
| lift-off up | 4 | 3-5 | 4 (all reps) | 4 (all reps) |
| top mean gap | 2.19 in | 1.7-2.7 | 2.13 | 2.15 |
| drive ratio, every joint-up | | 0.5-2 | 0.50-1.73 | **0.46**-1.75 (FLHL@5) |
| tilt change roll / pitch | +1.32 / +0.28 | +-1.5 | +0.53 / +0.23 | +0.51 / -0.21 |
| skips per up | 0,4,1,0,0,0 | +-2 | 0,3,1,0,0,0 | 0,3,0.5,0,0,0 |

**FLHL@5 sits on the band edge (0.461-0.504).** The robot's 3.73 s is a merged time: record 16 aborted by RRHL's
no-progress trip, record 17 FLHL's own no-progress trip (breakaway > 0.75 s at L 110), record 18 the L 150 retry.
L1 has no mid-move stall (rows 7, 10: stalls are L2), so the sim cannot spend that time. Same story, inside the band,
for RRHL@5/6.

## 3. Current-sense traces (§2, CS-FEED §4)

Robot (RUN-SU frames through `sn3_cs` at its defaults), per-leg medians over gate-1 frames, ups 4 / 5 / 6:
FL +0.09 / -0.10 / +0.03, FR -0.40 / -0.24 / -0.23, ML none / -0.33 / -0.37, MR -0.36 / -0.46 / -0.40,
RL +0.08 / -0.02 / -0.06, RR +0.18 / +0.38 / +0.30. Hip u (ups 4-6): RR 0.39-0.52, FL / RL 0.2-0.33, FR 0-0.11,
ML / MR about 0. Robot loaded speeds agree (FLHL 12.7, RRHL 24.7, MLHL 82 c/s): FL and RR carry the load, the middles
little.

Sim: no floor set inside 0-2.5 in reproduces that contrast; the sim spreads load over all six legs (predicted u 0.1-0.3
everywhere, MR among the highest). Joint fit (sens2, floors + a_hip): cost 108 -> 48-64 only.

| criterion (ASSUMED in §2) | result |
|---|---|
| per leg and up 4-6, median within +-0.15 | **fails** (22-26 of 36 leg-ups per cell) |
| corners above middles | passes in 3 of 4 verify3 cells, both sides |
| downs below the air level | passes (sim); the robot's downs are too short to reach gate 1 |
| t_gate within +-20 % | **fails** on short moves; part of it is the spec: the robot's \|pwm\| reaches 60 about 0.22-0.27 s after the T write (frames_joint), row 20 says 0.12 s |

**a_type** (the sim-only knob fitted here): hip **0.19** (fitted on the function's own u: sim u = -0.064 + 1.347 a,
robot pooled 0.198; the F_m / F_rated shortcut gives 0.12 and reads 0.3 low through the FRONT factor, floor() and lag).
Knee: not identifiable from this replay (robot: 4 gated knee leg-ups; sim knee u does not respond: -0.07 at a 1,
-0.04 at 0.12).

## 3b. Per-leg spring kv (sens3 -> verify4)

Row 11's spring is per leg; kv was uniform above. Floors and per-leg kv (4-8 kN/m) fitted jointly (sens3: +2 kN/m and
+0.5 in per leg around two bases, 4 reps), verified with n 8 at a_type hip 0.19:

| plant (159.3 kg) | §2 table | CS medians outside +-0.15 (of 18) | t_gate fails |
|---|---|---|---|
| play 7, kv FL..RR 4.0 4.0 4.0 4.0 4.0 5.5 kN/m, clear 0.24 1.56 2.50 2.13 1.04 0.00 in | all rows but FLHL@5 0.477 | 4: MR@5 (-0.26 vs -0.46), RR@5 (+0.15 vs +0.38), MR@6 (-0.25 vs -0.40), ML@4 (robot never fully gated) | 11 |
| play 3.5, kv 4.25 4.0 4.0 4.0 5.8 7.3, clear 1.29 2.19 2.50 2.50 2.50 1.12 | all rows but FLHL@5 0.488 | 5 | 12 |
| play 3.5, kv 4.0 all, clear 1.84 2.26 2.50 0.88 0.84 1.83 (gaps-only fit) | all rows but FLHL@5 0.472 | 10 | 11 |

Per-leg medians sim / robot for the first row, ups 4 / 5 / 6: FL +0.16/+0.09, +0.02/-0.10, +0.08/+0.03; FR -0.41/-0.40,
-0.32/-0.24, -0.32/-0.23; ML -0.35/none, -0.33/-0.33, -0.27/-0.37; MR -0.34/-0.36, -0.26/-0.46, -0.25/-0.40;
RL -0.04/+0.08, -0.12/-0.02, -0.09/-0.06; RR +0.22/+0.18, +0.15/+0.38, +0.19/+0.30. Corners above middles on both
sides; downs below air.

## 4. PWM-150 point (robot side, `pwm150_robot.json`)

C SEEK at 150 (fw2, air, in): hips 0.05-0.33; knees 0.08-1.3 (the stroke's gate-1 frames include the curl end stop,
so the end-stop stall inflates some knees). Loaded L 150 on fw3: RRHL 1.5 (saturated, u 1.11) at RUN-SU up 6 and 0.66
on the 12-07 morning run; FLHL 0.98 / 0.53. L 110 loaded rises for comparison: RRHL 0.76, FLHL / RLHL 0.47, FRHL 0.26,
MLHL 0.0, MRHL 0.1. The sim side comes with the residual-0 stream.

## 5. Nick's decisions (2026-12-10, asked in the sn3 job session)

1. **Accept L1** = the first row of 3b (159.3 kg, play 7 mm, kv FL..RR 4.0 4.0 4.0 4.0 4.0 5.5 kN/m, clearances
   0.24 1.56 2.50 2.13 1.04 0.00 in). FLHL@5's drive time (0.46-0.50 of the robot's, band 0.5-2) is the robot's
   no-progress trips + L-150 retry, an L2 stall the L1 plant does not model; the current-sense misses are documented.
2. **Driven clock = the robot's measured delay.** fw3 frames_joint, T write to the joint's first EN 1 and
   |pwm_fw| >= 60 frame: median 0.234 s (n 414 moves, p10 0.203, p90 0.281; FRONT 0.218, LEFT/RIGHT 0.235). The
   wrapper now waits 0.114 s after the T write, then ramps 5 PWM per 10 ms, so |PWM| crosses 60 at 0.234 s
   (sn3_wrapper DRIVEN_AFTER_S, PWM_LATENCY_S). Row 20 said 0.12 s.
3. **a_type knee = hip = 0.19** (x U(0.7, 1.3) per episode in training).

## 6. Verify5: the accepted plant at the decisions (n 8, with downs)

`verify5_read.json`, `verify5_cs_cmp.json`. The table is unchanged by the clock (it moves PWM, not the rods): all
rows pass on medians except FLHL@5 0.477. Current sense at a_type 0.19 / 0.19: corners above the middles on both
sides, downs below air; medians outside +-0.15 on 6 of 18 leg-ups (ML@4 one-sided, RL@4 -0.09 vs +0.08, FL@5 +0.08 vs
-0.10, ML@5 -0.50 vs -0.33, MR@5 -0.29 vs -0.46, MR@6 -0.24 vs -0.40): the clock and the knee a_type 0.19 TOGETHER
add two misses against verify4 (4 misses at the 0.12-s clock with knee 1.0; corrected 12-10, fix list r1 item 9: not
the knee a_type alone). ML's hip lost its gate-1 frames at ups 4-5 (a gating effect, not a level change). Time with gate > 0: the sim/robot ratio median 0.92 (p10 0.54, p90 1.38); 12 of 18
outside +-20 %, against 11 at the 0.12-s clock: the clock was not what made gate time miss; per-move gate time follows
each move's own drive time (the robot's stalls and np retries stretch some, the sim's short skips shorten others).

## 7. RUN-Q's 0.85 in per up (SIM-MATCH section 2)

`runq1_read.json`. After RUN-SU's ups the table parks (RUN-Q stands belly-free), the joints go to RUN-Q's up-1 start
pose, then RUN-Q's five B2 ups and five downs at its L, n 8 on the accepted plant. Root rise per up, sim median:
0.99 0.78 0.77 0.73 0.77 in (mean 0.81); robot measured (typed gaps) 1.19 0.50 0.94 0.63 0.81 (mean 0.81); B2's model
0.83-0.85. Downs 0.89 0.72 0.78 0.80 0.82. **Pass** (mean 0.81 against the robot's 0.81 and B2's 0.85). No pauses on
the ups.

## 8. Not done here

The residual-0 stream and its bands, and the PWM-150 sim band: `results/step4_res0/`.
