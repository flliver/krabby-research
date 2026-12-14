# 2026-11-24_leg_geometry_fit: experiment record

**Merged 2026-12-14:** the full tree is now on main in this directory (merge of `robot-stand-network-retrain` @ `0809db28`, branch `feat/hw1124-policy-of-record`); the record below was written before that merge.

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch
`robot-stand-network-retrain` at `0809db28`, under
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-24_leg_geometry_fit/`
(added in commit 5fb6439b, 2026-11-24).

Tagged on origin 2026-12-14: `exp/hw1124-full-retrain-2026-11-30` (`0809db28`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** inconclusive. The fit is a provisional first model of the front-left (FL) leg. It rested on the
  CAD femur pivot, which a measurement later the same day showed to be wrong, and it was superseded that day by the
  refits in `2026-11-24_stand_retrain` (final: refit v4).
- **Question:** what are the real leg's hip and knee angle maps, as functions of hall counts? Ruler measurements
  taken on the robot on 2026-11-24 were the input. The answer was needed to bring the sim leg model
  (`crab_hex_dimensions.py`, `crab_hex_linkage.py`, the generated `assets/crab.usda`) in line with the hardware.
  The same session found that the knee actuator rides on the femur, not on the hip plate. Commit 5fb6439b made the
  sim knee femur-mounted (uncoupled from the hip).
- **What ran:** a numpy-only fit of the FL leg, done during the 2026-11-24 robot session. There was no sim run and
  no training. The fit kept the repo's body, femur pivot (2.5 in outboard of the side wall, 3.25 in below the
  belly), 23.0 in femur, 32.5 in tibia and CAD outlines fixed. It fitted the hip linkage, the femur-mounted knee
  linkage, the leg-plane yaw and the toe point. The data were:
  - four ruler poses, A-D (hip/knee counts 0/0, 0/157, 475/157 and 1069/157);
  - the belly-contact fact (knee 0-24, hip 941-1003);
  - the no-contact fact (knee 157-175 over the full hip sweep);
  - the actuator scale, 5.33 counts per mm on both actuators.

  `fitted_leg.py` says it was fitted "by `fit_leg.py` in this directory". No `fit_leg.py` is in the branch tree, so
  the exact command is not stated in the records.
- **Result:** the primary fit's cost is 11.069, rounded (`fit_results.json`). The file also holds 13 variant fits
  and a 300-draw Monte Carlo.
  - Hip angle: -68.0 deg at count 0 to +70.7 deg at 1069. The repo had assumed about 45 deg up to 60 deg down.
  - Knee interior angle: 8.0 deg at count 0 to 133.7 deg at 779. Only counts 0 and 157 are pinned by data; above
    about 175 counts the angles come mostly from the priors.
  - Model minus ruler, in inches: A (-1.32, -2.38), B (+0.92, +0.29), C (-0.46, -1.46), D (+1.93, +0.28). The RMS
    is 1.35 in per coordinate.
  - Predictions: first belly contact at hip about 980 with the knee at 0. The minimum belly gap over the full sweep
    is about 4.6 in with the knee at 157 and about 5.7 in at 175.
  - Outputs: `fitted_leg.py` (the model, parameters in its `FITTED` dict), `fit_results.json` and `fit_poses.svg`.
    The write-up is `docs/leg-geometry-measurements-2026-11-24.md` on the same branch.
- **How we know:** the stand-retrain CHARTER records what happened to this fit.
  - Plant v1 (commit 70555412) was built from it. Isaac reproduced its kinematics to 0.01 in.
  - The knee-0 hip sweep did NOT reproduce the belly contact: the folded tibia met another link first.
  - The laptop's DATA p1 then put the femur pivot ABOVE the belly, not 3.25 in below it. The CHARTER puts the
    difference at 5.75 in higher. Its entry for plant v1 ends "Superseded by the measured pivot".
  - `docs/leg-geometry-measurements-2026-11-24.md` on the branch marks the measurements "provisional" and pose A
    suspect; the fit's README warns it is not a reviewed library, especially above about 1000 hip counts, where the hip
    linkage is near dead centre.
- **What it means:** this was the first step toward plant `A15+B_hw1124`. The femur-mounted knee and the
  5.33 counts/mm scale carried forward. The fitted linkage numbers and the CAD pivot did not. Use refit v4 instead
  (`2026-11-24_stand_retrain/results/refit_leg_v4.json`). Its ranges are hip -42.3 to +67.9 deg and knee interior
  19.5 to 132.8 deg.
- **Don't repeat / try instead:**
  - Don't build on this fit's linkage parameters or on the CAD pivot.
  - The robot's pivot, hip-plate height and knee anchor were later measured directly (stand-retrain DATA p1, p2,
    h3 and the hole check). Fit to those.
  - The open-questions list in the measurements doc: re-measure pose A, measure the pivot directly, and take
    knee angles at several counts, the toe at hip 1069, the anchor/pin positions and the actuator force/speed.
    Most of it was answered in `2026-11-24_stand_retrain`. Force (MEAS f1) was still open there.
- **Source records:** on `robot-stand-network-retrain` @ 0809db28,
  - `experiments/2026-11-24_leg_geometry_fit/README.md`
  - `experiments/2026-11-24_leg_geometry_fit/fitted_leg.py` (docstring)
  - `experiments/2026-11-24_leg_geometry_fit/fit_results.json`
  - `docs/leg-geometry-measurements-2026-11-24.md`
  - `experiments/2026-11-24_stand_retrain/CHARTER.md` (the plant v1, DATA p1 and refit entries)
  - `experiments/2026-11-24_stand_retrain/REPORT.md` §a-§b
  - commit message of 5fb6439b
