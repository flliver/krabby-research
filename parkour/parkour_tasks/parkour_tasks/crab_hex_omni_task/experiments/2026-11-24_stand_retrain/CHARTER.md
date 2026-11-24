# Stand retrain on the measured leg — CHARTER (decision log)

Card job **REQ stand1 (train)**, posted by the desktop build host for the robot-laptop session on 2026-11-24.
Job branch `robot-stand-network-retrain`, cut from `robot-stand` @ 5fb6439b. Nick steers. Nothing is merged into
`robot-stand` or pushed from this job; those are Nick's sync points.

Goal: bring the sim leg in line with the 2026-11-24 robot measurements (`docs/leg-geometry-measurements-2026-11-24.md`,
fit `../2026-11-24_leg_geometry_fit/`) and retrain the stand network (campaign `2026-10-11_stand_network` /
`2026-10-13_stand_height` recipe) on it, compared with the stand nets of record `policy/rt_stand_net/` (SH_RT
model_5000, SN_RT model_4000).

## Log

- **2026-11-24 13:5x — branch.** `robot-stand-network-retrain` @ 5fb6439b. The branch's femur-mounted-knee unit tests
  re-run on the desktop: 183 passed (`test_crab_hex_knee_mount`, `test_crab_hex_linkage`, `test_rod_speed_dr`).
- **Measurement requests sent to the laptop** (MEAS k1 knee angle at 300/500/600/700/779 counts; h1 hip actuator body,
  pin-to-pin and anchor/pin positions; p1 femur pivot position; a1 rod speeds at PWM 128/200). ACKed; DATA pending.
  Why k1 first: standing at ~1.06 m needs the knee near 500 counts, where the fit is prior-only.
- **Nick, Q1: cherry-pick both hip commits** from `feat/plant-mass-500n-hip` → 194bcf87 (f406412e: body 350 → 194 lb
  on the main plant, `A15+B_350lb` / `A15+B_nobatt` / `A15+B_yh8hip` plants, `KRABBY_HIP_ACTUATOR`) and 4cbe9e00
  (0ad2f83e: sh_kin follows the hip anchor). One conflict in `crab_hex_linkage.py` (comment + knee-mount block),
  resolved keeping both. Crab-hex unit suite after the picks: 3054 passed, 20 skipped.
- **Nick, Q2: the measured geometry is a NEW NAMED PLANT** (`A15+B_hw1124`), opt-in; defaults stay bit-identical so the
  policies of record and the Task 4 lock replay unchanged.
- **Nick, Q3: the robot's hips are the YH8-523D with the plate anchor moved** (the 2026-11-16 re-drill). Consistent
  with the fit: moving the anchor along the rod line while shortening the rod leaves the angle map unchanged to ~1 mm,
  so the fit's 20.7-in anchor / 438-mm rod is the kinematic equivalent of the real layout. The sim uses the fit's
  numbers; MEAS h1 will give the real anchor (moment arm within a few percent).
- **Statics (scratch, numpy on the fitted leg; 159.3 kg = 194 lb body + 6 × 11.88 kg legs).** Best posture per body
  height, load even on 6 feet, foot friction allowed (μ ≤ 0.5): BOTH rods need ≥ ~600 N at a 0.70 m body-centre
  height, ~825 N at 1.064 m, ~1040 N at 1.35 m; a tripod doubles it. Friction barely helps (hip and knee torques move
  together with the horizontal foot force). Against a 500 N rating the robot cannot lift its body on 6 legs at any
  height, by these numbers; at 128 kg (no batteries) ~480–660 N, marginal at the lowest heights only.
- **Nick, Q4 (rod force): "Geometry now, measure force first".** Build the measured plant, the pose check and the fable
  geometry review now; get the real push force and the static hold (MEAS f1: stall push into a scale at PWM 128 / 200,
  powered-off creep under load) BEFORE choosing the force model and training. MEAS f1 sent; ACKed.
- **Measured plant built** (`KRABBY_LEG_GEOMETRY=hw_2026_11_24`, plant `A15+B_hw1124`): see `REPORT.md` §a once
  written; `results/geometry_table.json` has the before/after numbers.
