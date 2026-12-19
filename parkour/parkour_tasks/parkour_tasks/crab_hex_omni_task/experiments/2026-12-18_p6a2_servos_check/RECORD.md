# 2026-12-18_p6a2_servos_check: experiment record

P6a2 PR D (branch `p6a2-servos-check`, cut from main @ `65168955`). No training. Phase 1: the servos and a pilot
(below). Phase 2, after Nick's 12-18 answers: the 256-draw table-rise check with both servos, the posture servo's
gains, and the replays ([The check](#the-check-phase-2), [Replays](#replays)). **The check runs without leg slop:**
slop's constants are the hw1124 leg's and refuse the SLA08 plant; SLA08 slop is its own PR after PR D (Nick 12-18).

- **Built** (PR D's first commit): duty mode takes the hip pin draws (rod window, load lever and damping arm read the
  drawn pins); the contract's calibration view carries the drawn pins; u's default half-width is 1.25 in, which covers
  the measured mount; `HipPinDR.set_offsets` sets a robot to given pins (`MEASURED_MOUNT_2026_12_18`: u -1.06 in,
  d +0.38 in); `mdp/duty_servo.py` holds the privileged servo (true rods, pins and law; the law inverted) and sn3's
  teacher rule, plus a posture-only stand-in that has not been run. Since round 2 the privileged servo has no
  force feed-forward and kp 35/s (`PRIV_FORCE_FF`, `PRIV_KP_PER_S`; `force_ff="measured"` keeps round 1's).
- **Pilot, round 1** (`scripts/pilot_rise.py` → `results/pilot_r1_measured_ff_kp5.json`): sn3's table rise on the SLA08 plant
  (`A15+B_hw1124_sla08`), duty mode, with the privileged servo following the teacher's heights. 24 envs: cases a, b,
  c and e at the 4 corners (table 22.5/24 in × rise 2/4 in), and d at 8 drawn robots over those corners. The table is
  pitched 2.6° front up; the floors are level pads (f_leg = 0); the robot starts 2 in over the table; the rise runs
  at 5 mm/s, holds 5 s, then duty 0 to the run's end (3-13 s). Every law parameter is at its prior centre, except
  b's hip creep (5e-5 m/s/N) and c's knee I_lim (3.3 A, from knee VREF 1000 mV, the sitting-1 strokes' VREF; P3 has no knee VREF of record yet). Nominal pins except d (drawn) and e
  (measured mount on all six legs). Seed 4242, 63 s of wall time.
- **Draft band table:** `scripts/band_table.py` → `results/bands_draft.md`, generated from the code that draws each
  part.

## Pilot, round 1: the servo fed forward the measured rod force (kp 5/s)

The yardstick is sn3's: G2 rise within ±1 in; G4 roll and pitch under 15° and no belly corner 0.5 in into the table;
G3 a leg unloaded (< 5 % load) for 0.5 s on at most 2 %; tilt change ≤ 4° on centre draws. Forces are the rod forces
the law reads; "stall" is each draw's force limit at the cap, min(F_stall share, k_f (I_lim - I_idle)): 1000 N for
the hip, and for the knee 1038 N at the centre (I_lim binds, not F_stall) or 494 N in case c.

| case | n | rise err at T_end (in) | worst roll/pitch (°) | min corner gap (in) | leg unloaded ≥ 0.5 s | tilt change (°) | hip F p50/p95/max (N) | hip F/stall p95, max | knee F p50/p95/max (N) | knee F/stall p95, max | duty saturated (ticks, longest s) | fell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a centre | 4 | -0.15 to -0.13 | 2.6 | -0.01 | 0/4 | 2.6 | 991/1034/1108 | 1.03, 1.11 | 486/1040/1295 | 1.00, 1.25 | 99 %, 25 | 0 |
| b high creep | 4 | -0.15 to -0.14 | 2.6 | -0.01 | 0/4 | 2.6 | 991/1040/1115 | 1.04, 1.11 | 490/1039/1274 | 1.00, 1.23 | 99 %, 21 | 0 |
| c knee VREF 1000 mV | 4 | -0.39 to -0.20 | 2.6 | -0.01 | 0/4 | 3.0 | 991/1018/1157 | 1.02, 1.16 | 495/516/658 | 1.04, 1.33 | 99 %, 25 | 0 |
| d drawn pins (u ±1.25) | 8 | -0.19 to -0.13 | 2.6 | -0.01 | 0/8 | 2.6 | 992/1032/1612 | 1.03, 1.61 | 583/1039/1281 | 1.00, 1.23 | 99 %, 25 | 0 |
| e measured mount | 4 | -0.15 to -0.14 | 2.6 | -0.01 | 0/4 | 2.6 | 992/1031/1092 | 1.03, 1.09 | 499/1039/1265 | 1.00, 1.22 | 99 %, 25 | 0 |

(Knee forces are magnitudes; the knee rods pull.) Lift-off came 4.6-4.9 s into the servo's run. At duty 0 the body
sank 4.6-5.9 mm in every case.

- **Every case passes G2, G3 and G4, and the tilt check.** The rise ends 0.13-0.19 in short, or up to 0.39 in for
  case c. The 2.6° tilt change is the body leaving the table's 2.6° pitch for level.
- **The duty saturates on 99 % of ticks.** The hips sit at their 1000 N stall, and in a, b, d and e the knees sit at
  their 1038 N current limit, through the whole rise and hold. This looks like the servo, not the stance's need. At
  duty 0 the same robots stand with the hips at their 600 N hold and the knees at 1000-1250 N. Six feet with friction
  form a closed chain, so the hip/knee split follows the toe shear the drive sets (PR A's REPORT: shear moves the hip
  force strongly). The servo feeds forward the rod force it reads, and that force is partly the motors' own push.
  Each joint then asks for the force it already has, plus kp, so the pair climbs until both are at their limits. The
  rise still tracks because the position term keeps the error under 1 mm. Round 2 drops the feed-forward and
  confirms it.
- **Case b (high creep):** no visible effect. At duty 0 the hip force drops to its 600 N hold and the knees take the
  rest, so little load passes the hold for creep to act on.
- **Case c (knee I_lim 3.3 A):** the knees cap at 494 N and the hips carry the stance. The rise falls up to 0.4 in
  short, still inside G2.
- **Case d (drawn pins):** hip force transients reach 1.6× stall. The p95 is unchanged.

## Pilot, round 2: no force feed-forward, kp 35/s (the servo's default now)

The coordinator's follow-up: drop the measured force feed-forward (position term only, its gain raised only if the
rise can't track), rerun a to e plus two corners of the SLA08 stall band, and report forces per phase. Cases added:

- **f:** F_stall at 450 N, the band's low end;
- **g:** F_stall at 3000 N with k_f at its centre, so the current limit's 1000 N binds;
- **g2:** F_stall at 3000 N with k_f following (F_stall / (10 A - I_idle), the prior's own relation).

Every case changes one thing from the centre. `scripts/pilot_table.py` makes the tables.

**The gain sweep** (no force feed-forward; rise error at T_end in inches; `results/pilot_r2_none_kp*.json`):

| kp (1/s) | a centre | c knee 1000 mV | f F_stall 450 | g2 F_stall 3000 | note |
|---|---|---|---|---|---|
| 5 | -2.83 to -2.00 | -4.00 to -2.00 | -4.00 to -2.00 | -1.04 to -1.02 | no lift-off in c and f |
| 15 | -0.97 to -0.94 | -1.97 to -1.28 | -4.00 to -1.99 | -0.44 to -0.43 | |
| 25 | -0.60 | -1.03 to -0.91 | -4.00 to -1.98 | -0.32 to -0.31 | c fails G2 at one corner |
| 35 | -0.47 to -0.46 | -0.78 to -0.68 | -4.00 to -1.98 | -0.26 | g2: one env's leg unloaded 0.50 s at lift-off |
| 50 | -0.38 to -0.36 | -0.58 to -0.50 | -4.00 to -1.97 | -0.22 to -0.21 | g2: all 4 envs unload a leg 0.60-0.68 s at lift-off |

35/s is the lowest tested gain that keeps every case that can rise inside ±1 in, so it is the default
(`duty_servo.PRIV_KP_PER_S`, with `PRIV_FORCE_FF = "none"`). No weight-share feed-forward was needed. The default
run (`results/pilot_r2_default_none_kp35.json`) is identical to the sweep's kp 35 run.

| case | n | rise err at T_end (in) | worst roll/pitch (°) | min corner gap (in) | leg unloaded ≥ 0.5 s | tilt change (°) | stall hip/knee (N) | sink at duty 0 (mm) | fell |
|---|---|---|---|---|---|---|---|---|---|
| a centre | 4 | -0.47 to -0.46 | 2.6 | -0.00 | 0/4 | 2.6 | 1000/1038 | 0.3-1.4 | 0 |
| b high creep | 4 | -0.47 to -0.46 | 2.6 | -0.00 | 0/4 | 2.6 | 1000/1038 | 0.4-1.4 | 0 |
| c knee VREF 1000 mV | 4 | -0.78 to -0.68 | 2.6 | -0.01 | 0/4 | 2.9 | 1000/494 | 4.6-5.4 | 0 |
| d drawn pins | 8 | -0.50 to -0.43 | 2.6 | -0.01 | 0/8 | 2.6 | 1000/1038 | 0.2-1.5 | 0 |
| e measured mount | 4 | -0.47 to -0.46 | 2.6 | -0.00 | 0/4 | 2.6 | 1000/1038 | 0.3-1.4 | 0 |
| f F_stall 450 N | 4 | -4.00 to -1.98 (never lifts off) | 2.6 | -0.00 | 0/4 | 0.1 | 450/1038 | -0.0-0.2 | 0 |
| g F_stall 3000 N, k_f centre | 4 | -0.26 to -0.25 | 2.6 | -0.00 | 0/4 | 2.6 | 1000/1038 | 1.2-2.3 | 0 |
| g2 F_stall 3000 N, k_f following | 4 | -0.26 | 2.6 | -0.00 | 1/4 (0.50 s) | 2.6 | 3000/1038 | 1.7-2.8 | 0 |

Rod forces per phase: the rise (h_lim ramping), the powered hold (5 s at h_cmd) and duty 0. Forces are magnitudes in
N, p50 (median over envs) / p95 / max (max over envs); saturation is the share of ticks either joint type's duty was
cut by the cap on any leg (max over envs).

| case | phase | hip F p50/p95/max | knee F p50/p95/max | hip duty saturated | knee duty saturated |
|---|---|---|---|---|---|
| a | rise | 672/1002/1249 | 1035/1072/1343 | 44 % | 35 % |
| a | powered hold | 652/732/746 | 1040/1048/1057 | 0 % | 0 % |
| a | duty 0 | 602/658/739 | 1106/1218/1221 | - | - |
| b | rise | 670/1000/1896 | 1035/1061/1313 | 44 % | 36 % |
| b | powered hold | 656/734/739 | 1039/1052/1056 | 0 % | 0 % |
| b | duty 0 | 596/615/731 | 1144/1223/1226 | - | - |
| c | rise | 961/1053/1283 | 495/542/799 | 99 % | 100 % |
| c | powered hold | 970/1009/1015 | 499/507/517 | 100 % | 100 % |
| c | duty 0 | 642/908/1005 | 1068/1114/1127 | - | - |
| d | rise | 662/1001/1346 | 1036/1074/1482 | 45 % | 35 % |
| d | powered hold | 655/742/751 | 1040/1056/1096 | 0 % | 0 % |
| d | duty 0 | 600/677/742 | 1114/1230/1238 | - | - |
| e | rise | 670/1001/1285 | 1035/1072/1347 | 44 % | 35 % |
| e | powered hold | 654/736/743 | 1039/1050/1054 | 0 % | 0 % |
| e | duty 0 | 602/659/725 | 1104/1219/1224 | - | - |
| f | rise | 457/818/1833 | 1049/1070/1471 | 100 % | 93 % |
| f | powered hold | 467/717/721 | 1051/1071/1072 | 100 % | 100 % |
| f | duty 0 | 473/626/718 | 1054/1103/1112 | - | - |
| g | rise | 787/1008/1923 | 899/1073/1899 | 29 % | 33 % |
| g | powered hold | 787/801/805 | 892/1050/1060 | 0 % | 0 % |
| g | duty 0 | 612/720/801 | 1018/1277/1279 | - | - |
| g2 | rise | 790/1376/1713 | 773/1069/1425 | 2 % | 8 % |
| g2 | powered hold | 797/840/843 | 789/1020/1030 | 0 % | 0 % |
| g2 | duty 0 | 617/745/841 | 1028/1272/1276 | - | - |

What round 2 shows:

- **The fight is gone at hold.** With no feed-forward, a powered hold at h_cmd saturates nothing in a, b, d, e, g
  and g2. In round 1 the hips were at stall on 100 % of hold ticks. The same cases rerun with round 1's servo
  (`results/pilot_r2_measured_ff_kp5.json`) confirm it: hip ~1010 N and knee ~470-600 N at hold, hip duty saturated
  on 99-100 % of ticks.
- **The stance needs, at the centre** (powered hold, then duty 0, a/b/d/e):
  - hip about 650 N (p95 730-750), settling to its 600 N hold at duty 0;
  - knee about 1040 N, rising to 1100-1220 N at duty 0.

  That is not PR A's zero-shear split (hip 731 N, knee about 530 N at these heights): Isaac's toe shear moves load
  onto the knees. The knee's hold need is at or past its centre current-limit force, k_f (I_lim - I_idle) =
  1038 N. The rise saturates the knees on 35 % of ticks and the hips on 44 %, and it ends 0.46 in short.
- **The rise is where the drive is spent.** Hip p95 reaches its 1000 N stall during the rise in every case that
  lifts. A stronger hip (g, g2) shortens the lag (-0.26 in) and offloads the knee.
- **f, F_stall 450 N: no lift-off in any env.** The hip saturates on 100 % of ticks; the hold carries the robot but
  the motor can't push it up. At the band's low end, this robot can't do the rise.
- **c, knee I_lim 3.3 A (VREF 1000 mV): the knees cap at 494 N.** Both joints saturate on 99-100 % of ticks and
  the hips carry about 970 N, at their stall. The rise passes, 0.68-0.78 in short, with little margin.
- **b, high creep: still no effect.** At duty 0 the hip sits at its 600 N hold, and the knees, which don't creep at
  the centre, carry the rest.
- **The duty-0 sink** is 0.3-1.5 mm (5 mm in c) against round 1's 5 mm. Round 1's hips were preloaded to stall and
  backed off to the hold.

## The check (phase 2)

**Nick's 12-18 answers** (after the pilot): keep sn3's pass numbers; the SLA08 stall band's low end goes from 450 to
700 N (`duty_actuator.STALL_FORCE["sla08"]` = 1000 / 700 / 3000 N; a 450 N hip never left the table in the pilot;
provisional until Denny measures it); the knee VREF band stays 1000-3000 mV; no slop in the check (its own PR after
this one). `results/bands_draft.md` is regenerated with the 700 N end and sn3's 23.0-in table as the scenario's centre.

**Setup** (`scripts/check_rise.py`; one env per draw, built once): sn3's scenario through `sn3_kit.compose` (its
table, start event and pads): the robot on its belly on the pitched table at **sn3's hover** (the real robot's hover
counts, `sn3_replay.HOVER`, plus sn3's U(-10, 10)-count draw per joint, through `sn3_wrapper.CountMaps` to joint
angles, set on the SLA08 plant as they are, without sn3's hanging-sag offsets since there is no slop); after 0.8 s
of settle, **sn3's floors**: pads at the hover toes minus `L1_CELL["clear"]` + U(-25, 25) mm, clamped at sn3's
`floor_clear_in` for the env's table, and the teacher's `f_leg` from them; then the rise at 5 mm/s to the drawn
rise, 5 s powered at the top, 3 s at duty 0. Plant `A15+B_hw1124_sla08` in duty mode with the hip pin draws and the
contract armed. Draws (seed 4242; both servos see the same 420 envs):

- 256 random draws from every provisional band (law, duty cap, delay, arc margin, pins, the contract's sensor and bus
  bands, and sn3's scenario: table 22.5-24 in, rise 2-4 in, pitch 1.5-3.5°, roll ±1°, clearance ±25 mm, mass
  128-159.3 kg, hover ±10 counts);
- the centre (every band at its centre; sn3's nominal scenario: 23.0-in table, 3-in rise, 2.6° pitch);
- 162 corners: the centre with one band at its low or high end, for each of the 81 drawn bands whose ends differ
  (`pins.d_in`'s low end is the window's own edge; the contract's board phase is uniform over a period and has no
  corner; creep's probability has no separate corner, its low end never creeps);
- the measured mount on all six legs.

The pass numbers (sn3's): **G2** the mean belly-corner gap's change over the ramp and the powered top within ±1 in of
the drawn rise on ≥ 90 % of the random draws; **G3** a leg below 5 % of its share of the load for ≥ 0.5 s after its
touchdown, over the rise and the powered top, on ≤ 2 % of the random draws; **G4** no env past 15° of roll or
pitch, nor a belly corner 0.5 in into the table plane; **tilt** change ≤ 4° from the rise's start on the centre draw.

**The posture servo's gain and dead band** (`results/posture_sweep.json`): the centre at the four table / rise
corners, gains 50-800 /m × bands 0.5-3 mm, on the same floors. No setting passed all four. 200 /m with a 3 mm band
(the sweep's widest) passed three, every rise within 1 in; the fourth (24-in table, 4-in rise) tilted 5.1° and
unloaded a leg 1.9 s. 50 /m stopped 1.2-1.8 in short; 400 /m and up unloaded legs at the 24-in table. Pinned in
`duty_servo.POSTURE_GAIN_PER_M` / `POSTURE_DEAD_BAND_M` and a test.

### Results (`results/check_summary.md`, from `results/check_{priv,posture}.json`)

| pass number | privileged servo (kp 35/s, no force feed-forward) | posture servo (200 /m, 3 mm) |
|---|---|---|
| G2 rise within ±1 in, ≥ 90 % | **NO**: 89.5 % (229 of 256; the 27 misses all short, 1.0-2.3 in) | **NO**: 67.2 % |
| G3 leg unloaded ≥ 0.5 s, ≤ 2 % | **NO**: 76.6 % (after lift-off only, not a gate: 12.9 %) | **NO**: 91.8 % (after lift-off: 59.4 %) |
| G4 no fall | yes: 0 of 420 | **NO**: 67 of 420, all random draws |
| tilt change ≤ 4° at the centre | yes: 2.6° | **NO**: 4.3° |
| corners passing every number | 2 of 162 | 71 of 162 |
| measured mount | misses G3 only (leg FL 2.7 s, before lift-off) | passes all |

**The privileged servo fails G2 by two draws and fails G3.** Its G3 failures are almost all one thing: the front-left
leg, whose floor sits highest (sn3's FL clearance is 0.235 in at the 23.5-in fit table, so at the centre's 23.0-in
table it clamps to 0: the hover toe rests on its pad). The servo's first ticks drive the legs from the hover to
q(h_start), which presses FL into its pad (load ≥ 15 % of its share at t = 0, so the teacher counts it touched down);
the teacher then ramps in FL's floor offset (-2.3 in at the centre) over 1 s and lifts the toe off, while the belly is
still on the pitched table. Lift-off (all four belly corners 0.1 in clear) takes 3.5 / 6.8 / 10.1 s (p10 / p50 /
p90): the rise is 5 mm/s, the tilt integral acts only once the belly is off, and the knees sit at their current limit
(at the centre the knee is saturated on every rise and hold tick, at about 1040 N, its 1038 N centre limit). So FL
waits 2.7 s unloaded at the centre and on the mount, and a leg (FL on all but one) waits 1.1-7.3 s on 160 of the 162
corners, all of it before lift-off. The two corners that pass are `pins.d_in` high and `scenario.clear_off_mm` low
(every floor 25 mm higher); why those two escape is not looked into here. Counted only once the belly is off the table,
12.9 % of the random draws still unload a leg ≥ 0.5 s (22 of the 33 on ML), which also fails 2 %. For scale, sn3's own
eval (`2026-12-09_sn3_real_stand/results/step5_eval_v2/gates.json`) also failed G3: 5.6 % of student episodes and
6.25 % of the control's. The G2 misses are all short, by 1.0-2.3 in, and no single band explains them (the corners'
only G2 misses: knee I_lim high, -1.36 in; clearance +25 mm, -1.11 in).

**The posture servo fails every pass number** except on the centre's rise (-0.33 in) and the measured mount (passes
all). It drives q(h_lim) on every leg whatever its floor, so on sn3's uneven floors (-1.4 to +2.4 in about the ground at the centre) the body
tilts and legs unload. Its 67 falls are all random draws: 64 with a belly corner 0.5-1.3 in below the table plane,
3 past 15° of roll or pitch; no corner falls. **The pot** (PR C's model, unchanged; decisions on it deferred, Nick
12-18): at the centre the hip rod reads 6.1 mm short on average (5 mm of play: going up reads 2 × play low), p95
7.4 mm; over the random draws the median env reads 5.0 mm short, p95 12.9 mm, worst 35 mm (drift ±12 mm and the
pot's end errors). The short reading keeps the hip outside its dead band, so the hips run at their cap through the
rise and the hold. 39 random envs raised a stop bit at some tick (`board_stale`, `hip_pot_dead_zone`); the posture
servo reports them and does not act on them.

**Superseded first run** (kept in the scratch evidence, not here): the first check run started every leg at a
uniform hover, q(h_start - 2 in). sn3's clearances were fitted from the real robot's per-leg hover toes, so with a
uniform hover the floors came out up to 2.7 in apart, and the robot rose 0.75 in too high at the centre (the mean
floor sat 1.13 in above the ground q's height is measured from); privileged: G2 85.9 %, G3 38.3 %, tilt 5.7° at the
centre. The runs above use sn3's hover.

## Replays

PR B's `experiments/tools/duty_replay.py` (no load; not a fit), `results/replay/`:

- **The 12-17 yaw capture** (`2026-12-17-yaw-m1-pulses.candump`, joint 2.1, z5d120, `--counts-per-turn 981`): the
  same result as PR B's replay (identical pulses and priors): at duty ±0.15 the model's centre predicts no motion
  (under its dead band) and the log moved 8-10 counts, against the model's sign. The other three 12-17 captures have
  no SET_DUTY for joint 2.1 (the harness refuses them).
- **P3a sitting 1's SLA08 strokes** (joint 1.1, pot, VREF 1000 mV, duty ±0.5), at **2.96 and 3.00 counts/mm, marked
  measured and unverified** (P3a's record held the SLA08's scale): run 11 (`000007`, Y17), runs 1-3 (`000008`: Y18b,
  Y18c, PS1). The run logs stay on the bench Orin, which this PR's sessions don't reach, so
  `scripts/p3a_strokes_runlog.py` **reconstructs** run-log folders (`results/replay/p3a_runlogs/`) from the desktop's
  evidence (`~/krabby/desk-e2e/p3a-s1-bench-20261218/`; the folders' `frames.log` are git-ignored, so the script rebuilds
  them from that evidence; their manifests are kept): SET_DUTY from the stroke tool's leg windows, TELEMETRY and
  STATUS from the sitting's extracted traces (4 Hz for run 11, 20 Hz for PS1) or the legs' end counts only (Y18b,
  Y18c). At 2.96 counts/mm:

  | stroke | leg | logged counts | model slow / centre / fast | logged current (mA) | model centre (mA) |
  |---|---|---|---|---|---|
  | run 11 | - | -155 | -129 / -162 / -168 | 960 | 1148 |
  | run 11 | + | +593 | +472 / +609 / +651 | 1084 | 1400 |
  | Y18b | - | -34 | -36 / -38 / -42 | - | - |
  | Y18b | + | +296 | +195 / +313 / +578 | - | - |
  | Y18c | - | -302 | -236 / -306 / -310 | - | - |
  | Y18c | + | +296 | +202 / +324 / +595 | - | - |
  | PS1 | - | -301 | -197 / -308 / -329 | 1139 | 1456 |

  Every leg's travel falls short of the centre's by 1-11 %, between the slow corner and the centre (Y18b's short
  minus leg, which ends at the switch, sits just under the slow corner); the current readings sit between the low read scale and the centre.
  3.00 counts/mm moves the model by under 1.5 %.
- **PR B's synthetic desk-rig SLA08** in `duty_replay.py` (16.5 counts/mm) is unchanged: P3a PR 4's desk rig (2-594
  counts over 200 mm, dead zone at the minus end) replaces it only once PR #49 merges, and #49 is still open.

## Same-seed checks

Main @ `65168955` against this branch, with every new knob unset. `Isaac-Crab-Hex-Omni-Walk-Play-v0`,
`student_play_hw1124.env`, H19 TDR `model_31990.pt`, seed 4242, 64 envs:

| run | branch obs hash | main's |
|---|---|---|
| 300 steps | `0dfcff5c5f566837` | `0dfcff5c5f566837` |
| 500 steps, `KRABBY_PLAY_EPISODE_S=4` (128 resets) | `0d492c58fd3379f5` | `0d492c58fd3379f5` |

Duty mode with the pins off (`KRABBY_ACTION_MODE=duty`, 150 steps) matches main's duty mode on every array: obs
`eea0b74c42c2720c`, 15 of 15 hashes equal.

Rechecked at the PR's head `2c44f0a5` (phase 2, with main @ `0f31dc3b` merged in; #48 changed only a CI workflow): the
three runs again match on every array, 15 of 15 hashes each (obs `0dfcff5c5f566837`, `0d492c58fd3379f5`,
`eea0b74c42c2720c`), every module imported from this worktree.
