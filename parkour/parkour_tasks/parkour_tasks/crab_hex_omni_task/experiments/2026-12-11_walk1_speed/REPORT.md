# walk1 -- REPORT (2026-12-11)

**Question (Nick):** "is there a forward velocity at which the current robot (without depth) can take a few steps
with the current stand network on a slightly uneven stone driveway".

**Answer (the plan's rule): yes at 0.15 m/s.** Gravel success was 1.00 at 0.05 and 0.10 m/s and 0.92 at 0.15 m/s,
with no velocity input (arm Z), and the hip flag was on in every cell.

Read it as **"yes at 0.05-0.10 m/s, marginal at 0.15"**:
- Z at 0.15 is 0.92 on gravel but only 0.59 on flat.
- Without velocity feedback the walker over-speeds: commanded 0.05 / 0.10 / 0.15 m/s, it walks about 0.13 / 0.19 /
  0.20 m/s.
- Above that it falls, typically 5-9 s into the walk.

The command trick (arm C, the velocity slots fed the command) gave 1.00 at every speed, 0.05-0.25 m/s, with the
commanded speed achieved.

**Added later: every arm drifts sideways.** At 0.05 under Z it goes about 1.3 m forward and about 0.6 m to
the left (see the drift section). The stock anchor walks straight.

**The big caveat: the hip flag.** Every cell (anchor included) needs a stance hip rod force p50 of 1.3-1.9 kN and a
p90 of 2.6-3.8 kN. The hip actuators are rated 500 N. The sim does not enforce rod force, so on the real robot the
hips, not balance, are the likely limit.

Setup, definitions and the "what this misses" list: [CHARTER.md](CHARTER.md). Full tables:
[results/walk1_table.md](results/walk1_table.md) and `results/walk1_table.json`.

## Gravel b1 (the answer table)

64 envs per cell. The robot has 128 kg total mass, rod speed 0.7, a flat height scan from leg encoders, no velocity
input, and starts from the stand net's q(0.819) posture. Each episode is 3 s at 0, 10 s at v, then 3 s at 0.

| arm | v (m/s) | success | falls | dx median (p10) m | walk vx mean m/s | tilt p95 deg | hip rod p50 / p90 N | knee rod p50 / p90 N |
|---|---|---|---|---|---|---|---|---|
| Z | 0.05 | **1.00** | 0/64 | 1.29 (1.16) | 0.131 | 4.9 | 1370 / 2931 | 1626 / 3736 |
| Z | 0.10 | **1.00** | 0/64 | 1.94 (1.63) | 0.188 | 7.9 | 1361 / 2882 | 1704 / 4035 |
| Z | 0.15 | **0.92** | 5/64 | 2.14 (1.69) | 0.200 | 12.7 | 1582 / 3303 | 1719 / 4097 |
| Z | 0.20 | 0.27 | 47/64 | 1.88 (0.80) | 0.232 | 19.7 | 1710 / 3402 | 1643 / 4190 |
| Z | 0.25 | 0.31 | 44/64 | 1.78 (0.75) | 0.238 | 20.4 | 1720 / 3554 | 1647 / 4261 |
| C | 0.05 | 1.00 | 0/64 | 0.60 (0.48) | 0.057 | 2.4 | 1409 / 3343 | 1693 / 4023 |
| C | 0.10 | 1.00 | 0/64 | 1.19 (1.04) | 0.113 | 2.3 | 1366 / 2992 | 1564 / 3913 |
| C | 0.15 | 1.00 | 0/64 | 1.82 (1.67) | 0.174 | 2.3 | 1390 / 2907 | 1499 / 3812 |
| C | 0.20 | 1.00 | 0/64 | 2.28 (2.15) | 0.222 | 2.6 | 1418 / 2984 | 1492 / 3838 |
| C | 0.25 | 1.00 | 0/64 | 2.61 (2.35) | 0.246 | 2.7 | 1475 / 3096 | 1480 / 3861 |

- **Hip flag:** hip rod p50 is over 500 N in every cell (it is also on in the flat and anchor tables).
- **Walk vx mean:** the mean forward body velocity over alive walk-phase steps.
- **When the falls happen:** Z falls are almost all in the walk phase, at a median of 9.5 / 6.9 / 4.9 s into the walk
  at 0.15 / 0.20 / 0.25. So even the failing Z cells usually take several steps first; they fail the plan's "whole
  10 s walk plus the stop" rule.
- **Distance:** dx is measured from the walk's start to its end, including the 3 s pre and post phases. With a 2.1 m
  walk the robot leaves the 1.7 m spawn pad (0.020 m roughness) and reaches the b1 band (0.020-0.029 m).

## Sideways drift (found after the first commit, from the same data)

Every cell of the simulated current robot drifts toward +y (the robot's left, +x being forward). The stock anchor,
which sees true velocity, walks straight: dy -0.02 m over 1.59 m.

| run | arm | v | pre (3 s at 0) dx / dy m | walk (10 s) dx / dy m | post (3 s at 0) dx / dy m |
|---|---|---|---|---|---|
| gravel | Z | 0.05 | 0.01 / 0.14 | 1.32 / 0.59 | -0.01 / 0.20 |
| gravel | Z | 0.15 | 0.02 / 0.11 | 2.10 / 0.57 | 0.02 / 0.17 |
| gravel | C | 0.05 | 0.01 / 0.11 | 0.56 / 0.71 | 0.01 / 0.23 |
| gravel | C | 0.15 | 0.01 / 0.13 | 1.74 / 0.42 | 0.05 / 0.19 |
| flat | Z | 0.05 | 0.00 / 0.12 | 1.23 / 0.49 | -0.02 / 0.15 |
| flat | C | 0.05 | -0.00 / 0.10 | 0.53 / 0.49 | 0.01 / 0.15 |
| anchor | A | 0.15 | -0.01 / 0.00 | 1.59 / -0.02 | 0.02 / -0.01 |

- **How the numbers were taken:** medians over envs alive at the end. Over the whole 16 s, the Z path angle at 0.05
  is p50 31-35 deg off straight.
- **What it is not:** the body-frame command is [v, ~0.003, 0], so it is not a command error.
- **Likely cause, not tested:** both arms hide the true lateral velocity (Z zeroes cols 197-199; C writes the command,
  vy = 0), so nothing tells the walker it is sliding sideways. The flat scan, the 128 kg mass, the rod speed and the
  start posture also differ from the anchor, so the cause is not isolated.
- **What else is missing:** yaw heading was not recorded, so heading change vs side-slip is not split.
- **What the success rule misses:** it counts only dx, so drift does not lower it. For a robot test this matters as
  much as the falls: at 0.05 under Z, the walk goes about 1.3 m forward and about 0.6 m sideways.

## Flat control

| arm | v | success | falls | walk vx mean | tilt p95 | hip rod p50 N |
|---|---|---|---|---|---|---|
| Z | 0.05 / 0.10 / 0.15 / 0.20 / 0.25 | 1.00 / 1.00 / 0.59 / 0.27 / 0.09 | 0 / 0 / 26 / 47 / 58 | 0.125 / 0.179 / 0.192 / 0.230 / 0.268 | 4.8 / 8.7 / 17.3 / 20.4 / 21.4 | 1304-1865 |
| C | 0.05 / 0.10 / 0.15 / 0.20 / 0.25 | 0.98 / 1.00 / 1.00 / 1.00 / 1.00 | 0 at every speed | 0.053 / 0.116 / 0.177 / 0.222 / 0.251 | 2.1-2.8 | 1256-1499 |

- **C at 0.05:** the 0.98 is one env with dx below 0.3 m; it did not fall.
- **Flat is not easier than this gravel:** Z at 0.15 scores 0.59 on flat against 0.92 on gravel. b1 gravel
  (0.020-0.029 m) barely differs from the flat tiles' 0.02 m roughness.
- **Friction differs between the two tile kinds:** gravel tiles take mu 0.8-1.5 through the friction contract, flat
  tiles TDR's material event (shape mu 0.64-2.0). Whether that or 64-env noise explains the 0.15 gap was not tested.
  Either way, 0.15 under Z is a cliff edge, not a safe speed.

## Anchor (stock TDR, flat, 0.15 m/s)

- **Result:** success 1.00 (0/64 falls), speed ratio 1.08, tilt p95 2.6 deg, hip rod p50 / p90 2042 / 3811 N.
- **Reference:** TDR's stock forward row (RSDT_a3b201c1_T00_nominal_L000_A, suite__omni) has survival 1.000 and ratio
  1.000, but at **0.25 m/s** and over its own window.
- **Verdict:** survival matches. The ratio is +0.08, outside the +-0.05 resolution, and was measured at a different
  speed. The C cells show the same low-speed over-speed (1.15-1.22 at 0.10-0.20, 1.04 at 0.25), so this looks like
  speed dependence, not a broken harness. Not verified: an anchor at 0.25 m/s (about 1 min) would settle it, but it
  is not in the plan.

## A finding the plan did not foresee: velocity reaches TDR twice

- **Where it enters:** TDR slices the env observation as prop 75 / "scan" 132 / priv_explicit 9. Its scan slice (env
  cols 75-206) includes the env's priv_explicit, so it carries **2 x the true body velocity at cols 197-199**.
- **What the knob misses:** `KRABBY_STRESS_VXY_ZERO` only clears the cols 13-14 slot (and the history), so it does
  not remove velocity from this walker.
- **What this run did:** it wrote cols 197-199 like the slot (Z: 0, C: 2 x command), checked by the `vel3_hidden`
  smoke assert. Without that, arm Z would have measured a robot that can still sense its velocity.
- **Status:** the knob-only variant was not run, since it would be an extra arm. The sn3 job got an FYI at 03:55.
- **Who else is affected:** any earlier "no velocity sensor" result that used only the knob on a 75-prop teacher.

## Checks (smoke: 4 envs, gravel; every production run re-asserts them)

All passed in the final smoke (attempt 4) and in all three production runs:
- the USD came from this checkout;
- rod speed knob 0.7;
- gravel mu_eff within 0.80-1.50;
- tiles `rt_gravel` with d <= 0.3 (flat: `parkour_flat`);
- VXY knob on;
- total mass 128.00 kg (anchor 159.3);
- start pose q(0.819): rod targets match to within 1e-7 rad, no falls in the 2 s hold (live joints lag the targets: p50 under 0.01 rad, worst env up to 0.23 rad on a knee in the 640-env runs);
- scan: one value per row that follows the encoder formula, with residual 0;
- vxy slot: Z = 0, C = 2 x cmd, in the current row and the newest history frame;
- `vel3_hidden`.

Tile flags (obs 11-12) read (1, 0) on gravel and (0, 1) on flat.

Smoke attempts 1-3 found bugs in the harness, not the data:
1. the gravel friction contract was missing;
2. the network layout was misread (75/132), and the Kit process then hung in `app.close()` with the env still open,
   so the script now closes the env first;
3. the history-frame check compared against the wrong step's command (the history is pushed after the observation
   is built).

**Exit codes:** `kit_run.sh`'s END line reports rc=0 even when asserts fail, because `app.close()` exits the
process. The run json's `all_asserts_pass` is the authority.

## What this misses (from the charter)

- The stand net's per-leg residuals: the start is its held posture only.
- Loaded rod slowdown.
- **Rod drive force is not enforced.** This is the biggest gap given the hip numbers above.
- Leg slop; encoder and IMU noise.
- Real gravel is loose; this gravel is rigid.
- b1 roughness is close to flat.
- Normal friction, not the low-mu gravel row.

## Runs

All runs used:
- outputs under `parkour/outputs/omni_plan/walk1/` (main checkout, git-ignored);
- seed 1;
- checkpoint sha256 `a3b201c1...0b572`;
- eval env file sha256 `35cae0a5...14a3e`;
- USD `crab_simple__splay15_axis2p5in_body194lb_hw1124.usda`, sha256 `a5d29d5d...997c0`.

| run | command (from `scripts/`, via `kit_run.sh`) | wall | asserts |
|---|---|---|---|
| smoke (attempt 4) | `walk1_sweep.py --terrain gravel --mode smoke --per-cell 2` | 16 s | pass |
| gravel | `walk1_sweep.py --terrain gravel --mode sweep --per-cell 64` | 50 s | pass |
| flat | `walk1_sweep.py --terrain flat --mode sweep --per-cell 64` | 59 s | pass |
| anchor | `walk1_sweep.py --terrain flat --mode anchor --per-cell 64` | 37 s | pass |
| table | `isaac_venv/bin/python -I walk1_read.py --root <outputs>/omni_plan/walk1 --out ../results` | CPU | - |

Earlier smoke logs are kept as `smoke/kit.attempt{1,2}.log` and `smoke/attempt3/`.

# walk1b -- sn3 stands, blind TDR walks 0.05 m/s, sn3 takes the stand back (2026-12-11/12)

Plan: approved by Nick and audited once (5 blocking fixes). Harness `scripts/walk1b_run.py`, read-out `scripts/walk1b_read.py`;
tables in `results/walk1b_table.{md,json}`; runs in `parkour/outputs/omni_plan/walk1b/{S,D}` (smokes in `smoke_*`).

**Directions.** The sim frame is the firmware frame turned 180° (sn3 eval `front`: front_sign −1, left_sign −1). TDR's
forward (sim +x) points toward the **RL/RR end**, which is the table's low end. "Toward FR side" is sim +y; a negative
value means toward the FL/ML/RL side.

## Answer for the robot test

On sn3's L1 plant (159.3 kg, slop, 23.0-in table, level floor), the sequence sn3 stand → TDR at 0.05 → sn3 hand-back
works in the sim without falls when TDR drives through the lead servo, as the robot would. But TDR barely walks:
- **Distance:** 0.04–0.10 m in 5–10 s at 0.05 m/s (0.25 / 0.5 m commanded).
- **The binding limit is the hip rising cap, 605 counts (755 − L150).** It is the firmware rule the robot also
  applies. TDR's hip goals are clamped on 22–71 % of T lines, and FR and MR sit on the cap 14–18 % of the walk.
  Knees never clamp in the 0..779 window.
- **Held cams are better through the servo:** success 0.89 (5 s) and 0.80 (10 s), against 0.52 / 0.42 with free cams.
- **Every failure is "sat on table"**, the belly touching the table; there are no falls. *Corrected 2026-12-12
  from the logs (the first version said "while TDR rocks"):*
  - no cell has any belly contact in TDR's opening 3 s at command 0;
  - in arm S, most contacts begin at sn3's **hand-back**: 25/30 envs (A free), 6/6 (A held), 17/37 (B free), 7/13
    (B held). The rest begin during the walk or its closing cmd-0 3 s;
  - in arm D with held cams over 10 s, 41/46 begin during the walk.

  Per-cell cams, yaw, root height and contact depth and timing are in `results/walk1b_extra.txt` (from the saved
  series, no new runs).
- **The hand-back is clean everywhere:** sn3 settles in its 5 s, the 60-s hold drifts 5–14 mm, no stop flags fire.

With direct targets (arm D, rods ×0.7), TDR goes further (0.10–0.31 m) and free cams are the better variant (0.89 / 0.78).
D with held cams over 10 s is the worst cell: 15 of 64 envs fall during TDR, and 46 touch the table.

## Cells (64 envs each; success = no fall, no belly–table contact after hand-in, standing at the end of the hold)

| cell | success | falls | sat on table | toward RL/RR m p50 (p10–p90) | toward FR side m p50 | root above floor m (walk p50) | hold-end tilt p50/max deg |
|---|---|---|---|---|---|---|---|
| S A free | 0.52 | 0 | 31 | 0.04 (0.01–0.10) | −0.06 | 0.834 | 1.2 / 5.7 |
| S A held | **0.89** | 0 | 7 | 0.10 (0.03–0.14) | +0.03 | 0.849 | 0.9 / 4.4 |
| S B free | 0.42 | 0 | 37 | 0.04 (−0.01–0.14) | −0.07 | 0.834 | 1.3 / 9.0 |
| S B held | 0.80 | 0 | 13 | 0.10 (0.04–0.14) | −0.02 | 0.848 | 0.8 / 5.4 |
| D A free | **0.89** | 0 | 7 | 0.10 (0.07–0.14) | −0.08 | 0.859 | 0.8 / 3.6 |
| D A held | 0.72 | 2 (TDR) | 18 | 0.16 (0.09–0.27) | −0.11 | 0.860 | 1.1 / 28.5 |
| D B free | 0.78 | 0 | 14 | 0.17 (0.12–0.23) | −0.16 | 0.862 | 1.0 / 6.1 |
| D B held | 0.28 | 15 TDR + 1 hand-back | 46 | 0.31 (0.11–0.44) | −0.42 | 0.849 | 20.5 / 90.4 |

Notes:
- The 64 envs of a cell share one plant and differ only by the servo's delay and coast draws, plus physics. Treat
  them as replays, not independent trials.
- Yaw over the walk is within ±2.3° (p50) in every cell.
- The walk1 sideways drift (+y on the ideal plant) does not carry over. Here the drift is small and toward the
  FL/ML/RL side.

## Walk vs stand rod force (Nick via the laptop: "Report walk vs stand")

Per leg: the stance rod force from sh_kin.rod_forces (feet > 50 N). Each leg's walk p50 / p90 is divided by the same
env's p50 in sn3's settled stand (the last 5 s of step N), and the table gives the median over envs. The sim enforces
no rod force.

| cell | FL hip | FR hip | ML hip | MR hip | RL hip | RR hip |
|---|---|---|---|---|---|---|
| S A held | ×0.82 / ×1.35 | ×0.36 / ×0.60 | ×0.47 / ×0.89 | ×0.63 / ×0.83 | ×0.65 / ×0.88 | ×0.96 / ×1.52 |
| S B held | ×0.61 / ×1.26 | ×0.30 / ×0.64 | ×0.50 / ×0.90 | ×0.62 / ×0.84 | ×0.60 / ×0.87 | ×0.72 / ×1.51 |
| S A free | ×0.49 / ×1.11 | ×0.77 / ×1.15 | ×0.56 / ×0.78 | ×0.52 / ×0.69 | ×0.71 / ×1.18 | ×0.92 / ×1.55 |
| D A free | ×0.87 / ×1.62 | ×0.36 / ×0.91 | ×0.58 / ×1.02 | ×0.68 / ×1.30 | ×0.58 / ×0.96 | ×0.52 / ×1.21 |
| D B free | ×0.91 / ×1.56 | ×0.49 / ×1.00 | ×0.55 / ×1.02 | ×0.67 / ×1.33 | ×0.58 / ×0.98 | ×0.58 / ×1.36 |

- **FR hip:** walking asks less of it than the stand. Its p50 is 0.30–0.77× the stand's, and its p90 is ≤ 1.15× in
  every cell (≤ 0.64× with held cams through the servo). In absolute terms: about 930 N in the settled stand, and
  295–706 N walk p50.
- **Hips that walking loads more:** FL and RR hips reach ×1.3–1.7 at p90.
- **Knees** reach ×1.4–5.3 at p50 and ×4–10 at p90 (stand 190–350 N → walk 280–1430 N p50). RL's knee carries
  ~0 N in the stand, so its ratio is undefined. Full per-leg tables, including absolute N, are in
  `results/walk1b_table.md`.
- The settled stand is on the level floor, where the load is spread differently than on sn3's pads. FR hip is
  929 N there against 829 N on the pads (K2 vs K1); RR hip is 727 N against 1117 N.

## Controls and checks

- **K1 gate (stand only on sn3's pads, 16 envs) vs eval_v2's 16 net-nominal envs: PASS.** Rise −0.19 mm, roll 0.00°,
  pitch +0.07° (lines ±3 mm, ±0.3°); 0 falls, 0 stop flags. The copied harness reproduces sn3's eval.
- **K2 (stand only, level floor): no falls, no stops.** Rise is 10.7 mm lower than eval_v2 and pitch differs by
  0.40°. This is what the level floor costs the stand.
- **The floor (Nick, after the S smoke).** The plane fitted through sn3's six L1 floor points sloped 3.2° down toward
  RL/RR and 1.1° sideways, and the env's terrain broke through it 0.9 m+ toward RL/RR. Nick chose a level floor at
  the fitted plane's height. Its residuals to sn3's floor points reach 2.34 in, and the terrain stays ≥ 35 mm below it.
- **Asserts.** Every plan assert passes in both arms: mass 159.3, L1 slop read-back, slab top = floor, env isolation
  (20 m spacing, filtered collisions), and the blind wiring (flat scan = clip(sensor − floor_enc − 0.3), vxy and
  197–199 zero, tile flags pinned). Also:
  - the last-action ring matches the env's own columns exactly, and TDR's rows carry its own actions (audit B4);
  - S goals change only on T lines, and the counts round trip is ≤ 2.4e-7;
  - D's rod scale is 0.7 only in the TDR phase;
  - held cams have 0 command;
  - the hand-back restarts a fresh runner row;
  - the phase timings hold.
- **One post-hoc change:** the full S run failed `enc_from_obs` (encoder counts from the joint obs vs servo.out) at
  3.68 counts against my 3-count line. Its median error was 6e-5 counts, so the mapping is exact, and the max is a
  joint mid-move. For D, whose hand-back resets the servo from it, the line became the servo's 6-count skip zone,
  and D passed. S's json keeps its FAIL on the old line; it does not affect S.

## What this misses

- **The runner's TDR observation.** TDR read the env's own row (blind wiring), not encoder frames at 19.5 Hz with
  current-sense contacts.
- **The firmware rule "no hip/knee target while a yaw turns."**
- **Rod-force limits.** The L1 plant has none, so the stance forces above are demand, not what the rods can deliver.
- **Floor geometry.** A level floor stands in for the shop's, not the driveway, and not sn3's per-leg pads (K2 vs K1
  above).
- **Plant spread.** Nominal L1 only.
- **The table raise.**

# walk1b, FL/FR end leading (Nick 2026-12-12: "walk forward" = the FL/FR end leads)

Same harness, plant, level floor and cells; only the walk command changes. Travel direction π, heading 0: TDR walks
backward in its own frame (body command vx −0.05, checked every run). Toward the FL/FR end is the table's **high**
end. Runs are in `outputs/omni_plan/walk1b_flfr`. Tables: `results/walk1b_flfr_table.{md,json}` and
`results/walk1b_flfr_extra.txt`. Every assert passes; K1 passes again (same stand).

| cell | success | falls | sat on table (first contact during the walk) | toward FL/FR m p50 (p10–p90) | toward FR side m p50 | yaw over walk deg p50 (max) | root above floor m p10/p50/p90 |
|---|---|---|---|---|---|---|---|
| S A free | 0.52 | 0 | 29 (7) | 0.03 (−0.01–0.06) | −0.06 | 0.1 (2.0) | 0.815/0.833/0.852 |
| S A held | 0.58 | 0 | 27 (23) | 0.09 (0.04–0.14) | +0.06 | 0.0 (0.8) | 0.830/0.847/0.858 |
| S B free | 0.20 | 0 | 51 (30) | 0.04 (0.00–0.11) | −0.03 | 0.2 (2.5) | 0.815/0.834/0.853 |
| S B held | 0.23 | 0 | 49 (49) | 0.12 (0.05–0.16) | +0.07 | 0.2 (1.2) | 0.828/0.842/0.856 |
| D A free | **0.89** | 0 | 7 (4) | 0.07 (0.03–0.13) | −0.16 | 0.5 (2.7) | 0.836/0.856/0.875 |
| D A held | 0.27 | 0 | 47 (43) | 0.12 (0.08–0.16) | −0.11 | −0.2 (0.9) | 0.844/0.859/0.875 |
| D B free | 0.39 | 0 | 39 (30) | 0.16 (0.09–0.23) | −0.20 | 1.0 (2.8) | 0.833/0.860/0.878 |
| D B held | 0.00 | 0 | 64 (64) | 0.13 (0.10–0.17) | −0.23 | −0.7 (1.4) | 0.844/0.859/0.875 |

Against RL/RR leading:
- **No falls in any cell.** RL/RR leading had 17 in D.
- **More belly–table contact, and it now starts during the walk itself.** RL/RR leading mostly started at the
  hand-back. Walking toward the table's high end, the belly meets the table; there is still no contact in TDR's
  opening 3 s at cmd 0.
- **Distances are similar,** 0.03–0.16 m. The servo still clamps TDR's hips at the 605 rising cap.
- **Held cams no longer help in S** (0.58 / 0.23 vs free 0.52 / 0.20). Only D with free cams over 5 s stays at 0.89.
- **FR hip walk/stand** (Nick's pick) rises to ×0.61–1.01 at p50 and ×1.22–1.64 at p90, against ≤ ×1.15 when RL/RR led.
  FL hip reaches ×1.9–2.0 at p90 in D with held cams. RR and RL hips unload (×0.2–0.5 at p50).

# walk1b, FL/FR leading, table lowered 6 in after the stand (laptop re-run, Nick's yes 2026-12-12)

Only arm S, with the cams held: the robot-feasible version, needing no firmware change and keeping Nick's yaw rule.
Everything else is as in the FL/FR section above. The one change: at the end of sn3's step N, before the hand to
TDR, the table drops 6.00 in (world z). It stays down through the walk, the hand-back and the hold, and is never
raised again. The `table_drop` assert confirms the move: the walk envs' minimum belly-corner gap goes from 1.20 to
7.20 in one tick after the drop. Every assert passes.

Runs: `outputs/omni_plan/walk1b_flfr_tabledown/S` (smoke in `smoke/`). Tables:
`results/walk1b_flfr_tabledown_table.{md,json}` and `results/walk1b_flfr_tabledown_extra.txt`.

| cell | success | falls | belly–table contact | toward FL/FR m p50 (p10–p90) | toward FR side m p50 | yaw over walk deg p50 (max) |
|---|---|---|---|---|---|---|
| S A held | **1.00** | 0 | 0 | 0.08 (0.03–0.15) | +0.06 | 0.0 (0.8) |
| S B held | **1.00** | 0 | 0 | 0.10 (0.05–0.15) | +0.05 | 0.1 (1.3) |

Root above the floor (m):

| cell | while walking p10/p50/p90 | minimum after hand-in p10/p50/min | hold end p10/p50/min |
|---|---|---|---|
| S A held | 0.831/0.846/0.859 | 0.803/0.810/0.788 | 0.813/0.817/0.811 |
| S B held | 0.824/0.842/0.857 | 0.803/0.809/0.778 | 0.813/0.818/0.808 |

- **The table was the whole failure.** With the table in place these same cells scored 0.58 / 0.23. With it down,
  every env walks, hands back and holds. The closest any belly corner came to the lowered table was 4.00 in (A) and
  1.76 in (B).
- **The hand-back to sn3 is clean.**
  - sn3's 5-s window runs to its end in every env (last servo move at 5.12 s, the window's end).
  - No stop flags fire; the servo is paused at the J0 in 7 envs (A) and 5 envs (B).
  - Over the 60-s hold, xy drift is 6 mm (p50) and z drift is 0.
  - Tilt at the hold end is 0.9° p50, 3.1° max (A) and 4.0° max (B).
- **The walk is still short,** 0.08–0.10 m toward FL/FR. TDR's hip goals are clamped on the servo's 605 rising cap
  (about 300 clamps per env over 11 s for A, about 440 over 16 s for B).

Stance rod force, settled stand → walk p50 (walk/stand at p50 / p90):

| cell | FR hip | FL hip | other hips p90 | knees p50 | knees p90 |
|---|---|---|---|---|---|
| S A held | 934 → 964 N (×1.05 / ×1.64) | ×0.64 / ×1.16 | ×0.81–1.10 | ×2.3–4.3 | ×4.9–5.6 |
| S B held | 922 → 689 N (×0.74 / ×1.54) | ×0.58 / ×1.11 | ×0.81–1.04 | ×2.3–5.4 | ×4.3–8.0 |

- Knee forces: stand 175–350 N, walk p50 430–1320 N.
- RL's knee carries 0 N in the stand, so its ratio is undefined; it walks at 730–750 N.

# walk1b, table down, corner cams at the robot's mid-travel (laptop request, Nick's yes 2026-12-12)

Same as the table-down section, except that the corner cams are held at mid-travel from the start: counts past
square FL −165.5, FR +150.5, RL +224.2, RR −125.5; ML and MR square. sn3's stand therefore runs on that layout too.
- **What each net reads.** TDR reads the true sim cam angles (env obs E 17-28 and 41-52). sn3 reads its constant cam
  home (E 17-28 = 0), so it never sees the yaws.
- **Sign check (smokes before the full run).** The settled-stand fore-aft foot spread is the mean x of the FL/FR toes
  to the mean x of the RL/RR toes, in the body frame. It grows from 32.3 in at square to 41.6 in at mid-travel
  (+9.3 in), against the robot's ≈ 23.0 → 31.5 in (+8.5 in), so the signs stand. The absolute values differ by about
  9 in. The laptop says its 23.0 / 31.5 in figures come from a model (12-02 mid-yaw work), with no recorded
  reference point or pose, so only the change is comparable. Closed.
- **Where the feet move** (body frame, in): front toes x ≈ −16.4 → −21.0, rear toes ≈ +16 → +19..+21.6. The left
  corner feet also move about 5 in inward; the right corner feet barely move sideways.
- Runs are in `outputs/omni_plan/walk1b_flfr_tabledown_mid/{S,smoke_square,smoke_mid}`. Tables:
  `results/walk1b_flfr_tabledown_mid_table.{md,json}` and `results/walk1b_flfr_tabledown_mid_extra.txt`. Every assert
  passes.

| cell | cams | success | falls | closest belly–table gap in | toward FL/FR m p50 (p10–p90) | drift toward FR side m p50 | yaw over walk deg p50 (max) | root walking p10/p50/p90 m | root min after hand-in m | root at hold end p50 (min) m | hold drift xy mm p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S A held | square | 1.00 | 0 | 4.00 | 0.08 (0.03–0.15) | +0.06 | 0.0 (0.8) | 0.831/0.846/0.859 | 0.788 | 0.817 (0.811) | 6 | 0.9/3.1 |
| S A held | **mid-travel** | 1.00 | 0 | 6.62 | **0.01 (0.00–0.02)** | −0.02 | 0.0 (0.4) | 0.849/0.865/0.873 | 0.802 | 0.824 (0.812) | 1 | 0.6/2.0 |
| S B held | square | 1.00 | 0 | 1.76 | 0.10 (0.05–0.15) | +0.05 | 0.1 (1.3) | 0.824/0.842/0.857 | 0.778 | 0.818 (0.808) | 6 | 0.9/4.0 |
| S B held | **mid-travel** | 1.00 | 0 | 6.77 | **0.01 (0.00–0.04)** | −0.02 | 0.0 (0.5) | 0.847/0.864/0.873 | 0.801 | 0.824 (0.813) | 1 | 0.6/1.1 |

- **At mid-travel, sn3 still stands and takes the stand back cleanly, but TDR does not walk.** It makes 1 cm in 5–10 s
  against 8–10 cm with square cams. It shuffles in place: lead-servo skips (goal moves inside the 6-count skip zone)
  rise from 78 / 103 to 181 / 259 per env, while hip clamps at the 605 cap stay about the same (300 / 423).
- **Hold:** paused at the hand-back J0 in 13 (A) and 14 (B) envs. One B env ends with a servo stop flag (raised after
  the hand to TDR); it still stands.
- **Loads move.** In sn3's settled stand the FL, FR and ML knees carry about 0 N (MR 100, RL 40–55, RR 155 N), and the
  hips take the load. Hip stand load (N), square → mid-travel: FL 695 → 555, FR 930 → 1105, ML 1200 → 1240,
  MR 1120 → 800, RL 1025 → 980, RR 725 → 970.
- **Walk p50, mid-travel (N; A / B).** Ratios to a ≈ 0 N stand knee mean nothing, so these are absolute values:
  - FR hip 439 / 357 (×0.41 / ×0.34 of its stand p50; p90 ×0.54 / ×0.55);
  - FL hip 744 / 705 (×1.34 / ×1.21; p90 ×1.55 / ×1.50);
  - knees: FL 1544 / 1620, FR 203 / 394, ML 313 / 275, MR 1625 / 1584, RL 1136 / 1156, RR 700 / 727.

# walk1b, mid-travel corner cams at a 0.10 command (laptop request, Nick's yes 2026-12-12)

Identical to the mid-travel section, except the walk command is vx −0.10 in TDR's frame (FL/FR leading), checked
every tick (`--speed 0.10`). Runs: `outputs/omni_plan/walk1b_flfr_tabledown_mid_v010/S`. Tables:
`results/walk1b_flfr_tabledown_mid_v010_*`. Every assert passes.

| cell | cmd | success | falls | toward FL/FR m p50 (p10–p90) | drift toward FR side m p50 | yaw over walk deg p50 (max) | root walking p10/p50/p90 m | root min m | root hold end p50 (min) m | closest belly–table gap in | skips / env | hip clamps (605) / env | hold drift xy mm | hold-end tilt p50/max deg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S A held | 0.05 | 1.00 | 0 | 0.01 (0.00–0.02) | −0.02 | 0.0 (0.4) | 0.849/0.865/0.873 | 0.802 | 0.824 (0.812) | 6.62 | 181 | 301 | 1 | 0.6/2.0 |
| S A held | 0.10 | 1.00 | 0 | 0.03 (0.02–0.05) | 0.00 | 0.0 (0.3) | 0.849/0.860/0.867 | 0.802 | 0.823 (0.814) | 6.73 | 225 | 299 | 1 | 0.6/3.2 |
| S B held | 0.05 | 1.00 | 0 | 0.01 (0.00–0.04) | −0.02 | 0.0 (0.5) | 0.847/0.864/0.873 | 0.801 | 0.824 (0.813) | 6.77 | 259 | 423 | 1 | 0.6/1.1 |
| S B held | 0.10 | 1.00 | 0 | 0.06 (0.03–0.09) | −0.02 | 0.0 (0.4) | 0.847/0.861/0.868 | 0.801 | 0.824 (0.812) | 6.37 | 341 | 431 | 1 | 0.6/1.0 |

- **Doubling the command buys 2–5 cm and does not clear the dead zone.** Skips rise further, from 181 / 259 to
  225 / 341 per env, and hip clamps at the 605 cap stay the same. TDR still makes ~6 % of the commanded distance:
  0.03 of 0.5 m (A) and 0.06 of 1.0 m (B).
- **Stand and hand-back are unchanged and clean.** No contact, no falls, sn3's window runs to its end, no stop flags.
  The servo is paused at the hand-back J0 in 11 / 11 envs.

Walk rod force, p50 / p90 (N; 0.05 → 0.10):

| cell | FR hip | FL knee | FR knee | ML knee | MR knee | RL knee | RR knee |
|---|---|---|---|---|---|---|---|
| A | 439/647 → 236/489 | 1544/1743 → 1625/1860 | 203/721 → 503/899 | 313/512 → 227/457 | 1625/1739 → 1635/1730 | 1136/1351 → 1190/1336 | 700/1042 → 459/684 |
| B | 357/643 → 200/554 | 1620/1961 → 1685/1967 | 394/848 → 685/1040 | 275/549 → 240/444 | 1584/1735 → 1606/1716 | 1156/1337 → 1211/1321 | 727/1233 → 440/797 |

Other hips at 0.10, p50/p90 (A; B):
- FL 658/838; 635/784
- ML 84/477; 265/664
- MR 851/984; 818/964
- RL 827/1038; 769/981
- RR 392/567; 422/592

The plant enforces no rod-force limit.

# walk1b long walks at 0.10, mid-travel, robot knee window 175..380 (laptop request, Nick's yes 2026-12-12)

Setup as in the 0.10 mid-travel section, with two changes:
- the walks last 30 s (A) and 60 s (B), then the 3-s cmd 0, the hand-back and the 60-s hold;
- in the TDR phase, knee goals are clamped to the robot runner's 175..380 out counts (Nick D1), not 0..779.

The harness gained `--walk-a/--walk-b`, `--tdr-knee-env`, a per-env count of knee goals beyond the window, and toe
positions in the series. The read-out is `scripts/walk1b_long.py`.
- Swing = toe more than 5 mm above its loaded-stance baseline.
- Stance slip = toe travel while the foot carries > 50 N.

Run: `outputs/omni_plan/walk1b_mid_v010_long/S`. Results: `results/walk1b_mid_v010_long_*`. Every assert passes.

**Result: with the robot's knee window, TDR does not walk at all.** Both cells are 1.00 with 0 falls, but the
distance toward FL/FR goes 4 mm at 10 s, −1 at 20, −4 at 30, −6 at 45, −8 mm at 60 s (B, p50). A matches. With
0..779 the same cells made 30 / 60 mm in 5 / 10 s.

- **Knees pinned.** TDR asks for FL, MR and RL knee goals above 380 on every T line (330 of 330 in A, 606 of 606 in
  B). FR is above on 126 / 214, ML on 72 / 145, RR on 202 / 346. None are ever below 175. So three knees sit at 380 the
  whole walk.
- **Stepping or sliding: neither.**
  - Only ML ever lifts (4 / 6 swings p50). ML carries about 0 N; its knee rod reads 0 N.
  - The other five feet never leave the ground. They wiggle 1–2 cm of stance path, with a net ≤ 0.5 mm toward FL/FR.
- **Loads move to the hips.**
  - Hip walk p50 / p90 (N): FL 1346/1437, MR 1327/1399, RL 1170/1225, RR 590/723, FR 171/368 (A); B is similar.
  - Knees stay under 0.9 kN all the time (share 0.00 for every knee); knee p50 0–682 N.
- **Servo.** Hip clamps are about 909 (A) and 1700 (B) per env, from total clamps minus knee clamps. Skips are 1739 /
  3191 per env.
- **Other.**
  - Yaw ≤ 0.3°; drift toward the FL/ML/RL side 5 / 12 mm.
  - Root while walking 0.833/0.837/0.841 (A) and 0.834/0.838/0.842 m (B); minimum 0.801 m.
  - Closest belly–table gap 6.18 / 6.24 in.
- **Hand-back and hold are clean.** Settle 4.97 / 5.03 s p50 and no stop flags; the servo is paused at the J0 in 6 /
  6 envs. Hold drift is 2 mm, end tilt 0.7° p50 and 1.3° max.

# walk1b free cams through the servo ("changed firmware": no yaw rule), knees 175..380 vs 0..779 (Nick, 2026-12-12)

Setup:
- S arm; FL/FR leading (travel dir π, 0.05); table down 6 in after step N; cams free and starting square (sn3's pose).
- Walks of 10 s (A) and 30 s (B); 64 envs per cell.
- Two Kit runs: TDR-phase knee window 175..380 (`k380`) and 0..779 (`k779`).
- The sim never modelled the yaw rule, so free cams = the changed firmware.
- Runs: `outputs/omni_plan/walk1b_freecam/{k380,k779}`. Results: `results/walk1b_freecam_*`. Every assert passes.

| cell | success | falls | belly contact envs (first in) | dist p50 (p10–p90) m, end of walk | swings per foot p50 (B) | knee > 0.9 kN share p50 |
|---|---|---|---|---|---|---|
| k380 A 10 s | 0.86 | 0 | 2 (hand-back) | 0.026 (−0.002–0.068) | — | FR/MR/RR 0.40–0.46 |
| k380 B 30 s | 0.62 | 0 | 11 (hold 6, hand-back 4, TDR post 1) | 0.038 (0.004–0.092) | 1–3 | FR/MR/RR 0.45–0.48 |
| k779 A 10 s | 0.80 | 1 (hold) | 5 (hand-back/hold) | 0.044 (−0.023–0.094) | — | 0.27–0.59, all legs |
| k779 B 30 s | 0.61 | 6 (TDR) | 25 (18 in the walk) | 0.076 (−0.017–0.281) | 3–6 | 0.34–0.58, all legs |

**Results:**
- **Free cams beat held cams, but it still isn't a walk.** At the robot's knee window it covers 2.6 cm in 10 s and
  3.8 cm in 30 s. Held cams gave 0.4 cm in 10 s and −8 mm at 60 s, at 0.10 with mid-travel cams, so not the same setup.
- **Mostly a shuffle.**
  - Each stance foot slides 0.2–0.46 m of path over 30 s, with feet sliding opposite ways (FL back, RL/RR forward).
  - Lifts are rare: 1–3 per foot in 30 s at 175..380.
  - The net foot travel (~0.3–1 cm mean) is much less than the body's 4–8 cm, so the body mostly shifts over planted
    feet.
- **The knee window still binds.** Knee goals are above 380 on ~70–90 % of T lines at k380.
- **Knee forces are high either way.** FR, MR and RR spend ~45 % of the walk above 0.9 kN at k380; all knees spend
  27–59 % at k779.
- **Failures mostly come after the walk, at the hand-back.** sn3 takes over with the cams wherever TDR left them,
  not square.
  - Hold-end tilt max 21–26° (k380), 29–180° (k779); min root 0.52 m (k380 B).
  - On the robot the runner would have to square the cams before sn3 takes back.
- **k779 B degenerates.** 18 envs put the belly on the table mid-walk, 6 fall in the TDR phase, and |yaw| reaches
  177° in one env. FR and MR cams make full turns in some envs (±1000 counts), so that cell's distance p90 (0.28 m)
  comes from unstable envs.
- **Cam rates.** Peak cam rate is 1.8–2.5 rad/s at k380 and up to 3.3 rad/s at k779. Whether the real yaw motors
  reach that is unchecked.

**Answer:** dropping the yaw rule alone does not give a robot walk with the untuned TDR through the servo. It buys a
few cm of shuffle instead of nothing, and opens a hand-back problem: the cams must be squared before sn3 takes over. It
does make the fine-tune easier, since TDR keeps the cam sweep it already relies on.

# walk1b arm V: the v0.3 boards' servo model (Nick, 2026-12-12)

Model (plan approved 12-12): the D arm, plus the plant's existing rod gate (`slop_dr.SlopDR.rod_gate`), in the TDR
phase only.
- TDR's hip and knee targets go every 0.02 s (host position loop); no PWM ramp; stop and restart on reversal.
- Gate settings: dead zone 3 counts, ramp 0.02 s, breakaway hips 0.23 s / knees 0.04 s. That is the measured loaded
  start delay minus fw3's 0.234-s T-write-to-drive.
- Rod speed × 0.7. Envelope hips 175..650, with no 605 cap. Cams free.

Setup: sn3 stands and takes back through the fw3 lead servo as before. The stand rise is 2.330 in, identical to the
fw3 free-cam run, so the gate is pass-through outside TDR. FL/FR leading at 0.05, table down 6 in, 64 envs per cell.
Every assert passes. Runs: `outputs/omni_plan/walk1b_v03/{V1,V2,V3}`.

| run | knees | breakaway | 10-s cell: success, falls (TDR) | dist at 10 s p50 (p10–p90) | 30-s cell: success, falls (TDR) | swings per foot in 30 s |
|---|---|---|---|---|---|---|
| fw3 servo (a0aeafb9) | 175..380 | measured fw3 | 0.86, 0 | 0.026 (−0.002–0.068) | 0.62, 0 | 1–3 |
| fw3 servo | 0..779 | measured fw3 | 0.80, 0 | 0.044 (−0.023–0.094) | 0.61, 6 | 3–6 |
| **V1** | 175..380 | 0.23 / 0.04 s | 0.36, 4 | 0.079 (0.004–0.131) | **0.00, 46** | 1–4 |
| **V2** | 0..779 | 0.23 / 0.04 s | 0.67, 8 | **0.231 (0.130–0.401)** | 0.34, 37 | 4–6 |
| **V3** | 175..380 | none | 0.19, 19 | 0.147 (0.062–0.395) | 0.00, 58 | 1–4 |

**Results:**
- **With the new boards TDR's commands get through, and it moves 3–5× farther in 10 s.** It covers 8–23 cm against
  3–4 cm through the fw3 servo (command 0.05 = 0.5 m in 10 s).
- **But the untuned gait becomes unstable, and most 30-s walks fall.** The falls are rolls and yaws of up to 180°,
  with the belly on the floor (root 0.36 m). The 30-s cells' distance p50s (−0.30, 1.36, 1.10 m) come from falling
  and sliding envs, not walking.
- **The fw3 servo's sluggishness was acting as a filter.** It hid an unstable gait. Removing the breakaway delay (V3)
  makes it worse.
- **The robot's knee window hurts most.** V1 falls far more than V2.
  - Pinned at 380, the FR, MR and RR knees carry about 1.0–2.2 kN p50 in V1 B.
  - Even at 0..779 the knees spend 20–53 % of the walk above 0.9 kN.
  - The v0.3 current limit, wherever it is set, would cap these forces; the sim doesn't.
- **Still mostly sliding.** Even in V2 A, stance slip toward FL/FR (10 cm) outweighs swing travel (1 cm) over 10 s.
- **The hand-back with the cams off square still fails** in the envs that survive the walk.
- **Cams peak at 3–4.8 rad/s.** Whether the real yaw motors reach that is unchecked.

**Answer:** the v0.3 boards remove the controller limits, and TDR then commands real motion, but this untuned TDR is
not a stable walker on the soft-leg, 159-kg, sn3-pose plant. Swapping the boards alone gives no robot walk. The
fine-tune is still needed, now against a controller that can actually track it: free cams, a host loop at 50 Hz, the
measured breakaway and leg slop, the knee window chosen with forces in mind, and a cam squaring step before the
hand-back.
