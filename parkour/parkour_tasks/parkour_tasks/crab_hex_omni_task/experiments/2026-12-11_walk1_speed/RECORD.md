# 2026-12-11_walk1_speed: experiment record

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch `claude/walk1-1d285d` at
`85a46a39`, under `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-11_walk1_speed/`.

Tagged on origin 2026-12-14: `exp/walk1-speed-2026-12-12` (`85a46a39`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** failed. The first sweep answered "yes at 0.15 m/s" by the plan's rule on an idealised current-robot plant,
  but on sn3's L1 plant through the robot's servo the untuned TDR walker does not walk: a few cm of shuffle through the fw3
  servo, and with a v0.3-boards model it goes farther but most 30-s walks fall.
- **Question (Nick, 2026-12-11):** "is there a forward velocity at which the current robot (without depth) can take a few
  steps with the current stand network on a slightly uneven stone driveway". Eval only, in sim: no training, no robot.
- **What ran:**
  - Branch `claude/walk1-1d285d`, cut from 4ed68eea; plan approved by Nick 2026-12-11.
  - walk1: walker TDR `policy/h19_10_p3c_rodspeed_dr/model_31990.pt` (sha256 a3b201c1...0b572), `KRABBY_PLANT=A15+B_hw1124`,
    H19's eval env file minus its plant-expansion keys, plus the `rt_gravel_b1__omni` row (gravel b1,
    `KRABBY_RT_FRICTION=gravel:0.8:1.5`) or flat tiles. "Current robot": `KRABBY_STRESS_ROD_SPEED=0.7`, 128.0 kg, a flat
    height scan from leg encoders, velocity hidden (arm Z: `KRABBY_STRESS_VXY_ZERO=1` plus obs cols 197-199 zeroed; arm C:
    velocity slots fed the command). Start: 2.0 s hold of sn3's q(0.819); then 3 s at 0, 10 s at v, 3 s at 0. Cells v in
    {0.05..0.25} x {Z, C} x {gravel, flat}, 64 envs each, seed 1; anchor = stock TDR on flat at 0.15 m/s.
    Command: `walk1_sweep.py --terrain {gravel,flat} --mode {sweep,anchor} --per-cell 64` via `scripts/kit_run.sh`.
  - walk1b (2026-12-11/12): sn3 stand -> blind TDR walk at 0.05 m/s -> sn3 hand-back, on sn3's L1 plant (159.3 kg, slop,
    23.0-in table, level floor), harness `scripts/walk1b_run.py`. Arms S (through the fw3 lead servo) and D (direct
    targets, rods x0.7), then follow-ups on Nick's or the laptop's requests: FL/FR end leading, table lowered 6 in, corner
    cams at mid-travel, a 0.10 command, 30/60-s walks with the robot knee window 175..380, free cams through the servo, and
    arm V (a v0.3 boards servo model: 50-Hz targets, no ramp, rod-gate breakaway, free cams).
- **Result:**
  - walk1 gravel, arm Z success 1.00 / 1.00 / 0.92 / 0.27 / 0.31 at 0.05 / 0.10 / 0.15 / 0.20 / 0.25 m/s; walked about
    0.13 / 0.19 / 0.20 m/s when commanded 0.05 / 0.10 / 0.15. Arm C 1.00 at every speed. Flat Z at 0.15 only 0.59. Every
    cell drifts toward +y (gravel Z at 0.05: about 1.3 m forward, 0.6 m left); the anchor walks straight. Hip rod demand
    p50 1.3-1.9 kN, p90 2.6-3.8 kN in every cell, against 500 N actuators (the sim does not enforce rod force).
  - walk1b, RL/RR leading through the servo: 0.04-0.10 m in 5-10 s, binding limit the 605-count hip rising cap; every
    failure "sat on table", no falls. Table lowered 6 in, FL/FR leading: success 1.00, 0.08-0.10 m. Mid-travel cams: 1 cm.
    Robot knee window 175..380 at 0.10: no walking (-8 mm at 60 s). Free cams: 2.6 cm in 10 s, 3.8 cm in 30 s.
  - Arm V: 8-23 cm in 10 s (3-5x the fw3 servo), but 30-s cells success 0.00 / 0.34 / 0.00 (V1 / V2 / V3) with 46 / 37 /
    58 falls in the TDR phase.
  - Tables: `results/walk1_table.{md,json}`, `results/walk1b_*`; run outputs under `parkour/outputs/omni_plan/walk1/` and
    `walk1b*/` in the main checkout (git-ignored).
- **How we know:** the success rule fixed in CHARTER.md before any sweep (no fall, dx >= 0.3 m, standing at the end; walk1b's
  rule in REPORT.md adds no belly-table contact after hand-in), the distance and fall columns of the walk1b tables, and the run jsons' `all_asserts_pass`: true for every run except
  walk1b's full arm-S run, whose json records an `enc_from_obs` FAIL (3.68 counts against the 3-count line). walk1b's K1 gate
  reproduced sn3's eval.
- **Corrections in the records:** `KRABBY_STRESS_VXY_ZERO` alone does not hide velocity from TDR (2 x true velocity also
  reaches it at obs cols 197-199), so this run zeroed those too; any earlier "no velocity sensor" result that used only the
  knob on a 75-prop teacher is affected. walk1b's failure text was corrected 2026-12-12 from the logs: belly contacts start
  mostly at sn3's hand-back, none in TDR's opening 3 s (not "while TDR rocks"). The `enc_from_obs` line was
  relaxed post hoc to the 6-count skip zone for arm D only; arm S's json keeps its FAIL on the old line (REPORT.md, "One
  post-hoc change").
- **What it means:** the REPORT's answer is that the v0.3 boards remove the controller limits, but this untuned TDR is not a
  stable walker on the soft-leg, 159-kg, sn3-pose plant; swapping the boards alone gives no robot walk, and a fine-tune is
  still needed. The hip rod forces, not balance, are the likely limit on the real robot.
- **Don't repeat / try instead:**
  - Don't take the first walk1 sweep as a robot answer: by its CHARTER it omits loaded rod slowdown, rod drive force, leg
    slop and sensor noise, and walk1b on the L1 plant through the servo did not walk.
  - Don't hide velocity with `KRABBY_STRESS_VXY_ZERO` alone on a 75-prop teacher.
  - Don't expect a doubled command, mid-travel cams, the robot's 175..380 knee window or dropping the yaw rule to produce
    a walk with the untuned TDR.
  - Try instead (from REPORT.md): fine-tune TDR against the v0.3 controller: free cams, a 50-Hz host loop, the measured
    breakaway and leg slop, a knee window chosen with forces in mind, and a cam-squaring step before sn3's hand-back.
- **Source records:** on `claude/walk1-1d285d` @ `85a46a39`, under the experiment dir: `CHARTER.md`, `REPORT.md`.
