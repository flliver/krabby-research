# 2026-12-18_p6a2_servos_check: experiment record

P6a2 PR D, phase 1 (branch `p6a2-servos-check`, cut from main @ `65168955`). No training. The pilot only: no 256-draw
check, and no pass numbers or bands are fixed here.

- **Built** (PR D's first commit): duty mode takes the hip pin draws (rod window, load lever and damping arm read the
  drawn pins); the contract's calibration view carries the drawn pins; u's default half-width is 1.25 in, which covers
  the measured mount; `HipPinDR.set_offsets` sets a robot to given pins (`MEASURED_MOUNT_2026_12_18`: u -1.06 in,
  d +0.38 in); `mdp/duty_servo.py` holds the privileged servo (true rods, pins and law; the law inverted) and sn3's
  teacher rule, plus a posture-only stand-in that has not been run.
- **Pilot** (`scripts/pilot_rise.py` → `results/pilot.json`): sn3's table rise on the SLA08 plant
  (`A15+B_hw1124_sla08`), duty mode, with the privileged servo following the teacher's heights. 24 envs: cases a, b,
  c and e at the 4 corners (table 22.5/24 in × rise 2/4 in), and d at 8 drawn robots over those corners. The table is
  pitched 2.6° front up; the floors are level pads (f_leg = 0); the robot starts 2 in over the table; the rise runs
  at 5 mm/s, holds 5 s, then duty 0 to the run's end (3-13 s). Every law parameter is at its prior centre, except
  b's hip creep (5e-5 m/s/N) and c's knee I_lim (3.3 A, from VREF 1000 mV). Nominal pins except d (drawn) and e
  (measured mount on all six legs). Seed 4242, 63 s of wall time.
- **Draft band table:** `scripts/band_table.py` → `results/bands_draft.md`, generated from the code that draws each
  part.

## Pilot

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
  rise still tracks because the position term keeps the error under 1 mm. A force feed-forward from the leg's share of
  the weight, or none, would separate the two readings (follow-up).
- **Case b (high creep):** no visible effect. At duty 0 the hip force drops to its 600 N hold and the knees take the
  rest, so little load passes the hold for creep to act on.
- **Case c (knee I_lim 3.3 A):** the knees cap at 494 N and the hips carry the stance. The rise falls up to 0.4 in
  short, still inside G2.
- **Case d (drawn pins):** hip force transients reach 1.6× stall. The p95 is unchanged.

## Same-seed checks

Main @ `65168955` against this branch, with every new knob unset. `Isaac-Crab-Hex-Omni-Walk-Play-v0`,
`student_play_hw1124.env`, H19 TDR `model_31990.pt`, seed 4242, 64 envs:

| run | branch obs hash | main's |
|---|---|---|
| 300 steps | `0dfcff5c5f566837` | `0dfcff5c5f566837` |
| 500 steps, `KRABBY_PLAY_EPISODE_S=4` (128 resets) | `0d492c58fd3379f5` | `0d492c58fd3379f5` |

Duty mode with the pins off (`KRABBY_ACTION_MODE=duty`, 150 steps) matches main's duty mode on every array: obs
`eea0b74c42c2720c`, 15 of 15 hashes equal.
