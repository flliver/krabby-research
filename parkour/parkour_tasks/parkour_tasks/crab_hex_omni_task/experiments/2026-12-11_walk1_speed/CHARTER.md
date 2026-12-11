# walk1 -- can the current robot take a few steps forward on a driveway? (CHARTER)

**Question (Nick, 2026-12-11, verbatim):** "is there a forward velocity at which the current robot (without depth) can
take a few steps with the current stand network on a slightly uneven stone driveway".

**Plan:** `/home/nickmagus/.claude/plans/purring-roaming-elephant-of-97aac745-343d-4984-85db-afebee1f4ce0.md`,
approved by Nick 2026-12-11. Eval only, in sim: no training, no robot, nothing to the laptop. Branch
`claude/walk1-1d285d`, cut from 4ed68eea. Nothing is pushed.

## What runs

- **Walker:** TDR, `policy/h19_10_p3c_rodspeed_dr/model_31990.pt` (sha256 `a3b201c1...0b572`), teacher step
  (estimator writes obs 207-215, then the policy), plant `KRABBY_PLANT=A15+B_hw1124`.
- **TDR's input layout (found in smoke attempt 2, 2026-12-11):** num_prop 75, num_scan 132, priv_explicit 9 over the
  env's 1149-wide obs. The network's "scan" slice is env cols 75-206: prop tail 75-88, heights 89-196, the env's
  priv_explicit 197-205 (= 2 x TRUE body velocity at 197-199, then zeros) and body mass at 206. History = the last
  750 cols. So the VXY_ZERO knob (cols 13-14 and the history only) leaves the true velocity visible at 197-199.
- **Env:** the H19 eval env file `2026-11-25_hw1124_full_retrain/results/H19/bake/student_play_hw1124.env` (sha in each
  run json) minus its four plant-expansion keys (the plant expands from this checkout) and minus
  `KRABBY_FLAT_TERRAIN_GEOM=ring`, plus the rough-terrain kind-row block of `rt_gravel_b1__omni`
  (`2026-11-10_rough_terrain/manifests/scenarios_rt.yaml`): geom site, ladder rt, diff 0:0.3, light mode.
  - **gravel b1:** mix `gravel=20` (roughness 0.020-0.029 m beyond the 1.7 m spawn pad; 0.020 m on the pad);
    `KRABBY_RT_FRICTION=gravel:0.8:1.5` = **normal** friction (the site code refuses gravel columns without the
    contract; 0.8-1.5 is TDR's own effective-mu range, (b+1)/2 for b ~ U(0.6, 2.0); the low-mu row value 0.2:0.5 is
    NOT used).
  - **flat:** mix `flat=20` (parkour_flat tiles: no blocks, the stock 0.02 m roughness, TDR's material event).
- **"The current robot"** (sweep cells): `KRABBY_STRESS_ROD_SPEED=0.7` (PWM cap 150; loaded slowdown not modelled);
  body link 87.997 -> 56.697 kg (total 128.0 kg, no batteries); height scan 89-196 = ONE flat value from the
  leg-encoder body height, clip(sensor_z - floor_enc - 0.3, -1, 1), floor_enc = mean of the three lowest foot-pad
  bottoms (perfect encoders + IMU, no slop); vxy slot (obs 13-14, also in the history):
  - **Z:** zeroed (`KRABBY_STRESS_VXY_ZERO=1`), AND cols 197-199 written 0 every step;
  - **C:** the body-frame command (the knob's StressObs object replaced in-process by a per-env wrapper), AND cols
    197-198 written 2 x the body-frame command, 199 = 0.
  - Hiding 197-199 is this run's reading of the plan's "no velocity sensor" (the plan named only the knob, on the
    premise that the knob removes velocity; it does not). Sent to the sn3 job as an FYI 2026-12-11 03:55; the
    knob-only variant would be an extra arm (Nick's OK). Smoke assert `vel3_hidden`. The anchor keeps 197-199 stock.
- **Start:** 2.0 s hold of the sn3 stand net's posture q(0.819) (`exports/step5/q_table.json`: hip 0.0942, knee-left
  0.7026 action units; cams 0) through the env's own action term at the knob's rod speed, command 0. Then TDR: 3 s
  at 0, 10 s at v forward (world dir 0 = the pinned spawn heading), 3 s at 0. Spawn: the env's own reset on the pad
  centre, yaw 0 (the RT row's start).
- **Cells:** v in {0.05, 0.10, 0.15, 0.20, 0.25} x {Z, C} x {gravel, flat}, 64 envs each (one Kit process per terrain,
  cells = env groups). **Anchor:** stock TDR (stock inputs, 159.3 kg, nominal rods, no hold) on flat at 0.15 m/s.

## Definitions (fixed before any sweep result)

- **Success ("a few steps"):** no fall (`crab_failure` in the hold or the walk), forward progress dx >= 0.3 m (root
  x, handover -> end), standing at the end (alive, tilt <= 20 deg, root >= 0.60 m above the surface under it).
- **Per cell:** success rate, falls, dx median / p10, speed ratio (median over envs of the mean root x-velocity over
  walk seconds 3-10, / v), tilt p95 (alive env-steps from handover), stance rod-force demand hip / knee p50 / p90
  (`sh_kin.rod_forces`, coupled, measured leg; walk phase, feet carrying > 50 N), flag hip p50 > 500 N. The sim does
  not enforce rod drive force.
- **Answer:** the gravel speeds with success >= 0.90 under Z and under C, each with its hip flag; then "yes at X m/s"
  (X = the fastest Z speed passing), "only with the command trick" (C passes, Z doesn't) or "no speed works".
- **Anchor check:** survival and speed ratio within the eval's resolution of TDR's stock flat forward row
  (RSDT_a3b201c1_T00_nominal_L000_A suite__omni, fwd at 0.25 m/s: surv 1.00, ratio 1.000 / 1.007 on es1 / es2; the
  rod-speed 0.7 row: ratio 0.976 / 0.974); resolution taken as +-0.04 survival, +-0.05 ratio.

## What this misses (say so in the answer)

- The stand net's own per-leg residuals (the start is its held posture only).
- Loaded rod slowdown; rod drive force (not enforced); leg slop; encoder / IMU noise; real gravel is loose and
  this is rigid; the tile flags (obs 11-12) are the env's own (gravel tiles read (1, 0) in the smoke; flat recorded
  per run as `tile_flags_t0`).
- Body mass at obs col 206 stays the env's (the robot's mass is known, so it is a fair input).

## Runs and commands

See [REPORT.md](REPORT.md) § Runs (results in `results/walk1_table.{md,json}`).
